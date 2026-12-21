"""Upload an exported source to the public datasets bucket.

This replaces ``aws s3 sync <exports> s3://neuronpedia-datasets/v1 --delete``.
It only ever adds or replaces files under the source's own prefix
(``<bucket prefix>/<model>/<source>/``) and never deletes anything, so files
that exist only in the bucket (other sources, older runs) are left alone.
They are listed so you can see them.

A file is skipped when the bucket already has it with the same size and, for
files small enough to upload in one part, the same MD5. Nothing is uploaded
unless ``write`` is set: a dry run lists what would change.

Credentials come from boto3's usual chain (``AWS_PROFILE``,
``AWS_ACCESS_KEY_ID``, ``~/.aws``), never from the spec.
"""

from __future__ import annotations

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from sae_dashboard.neuronpedia.pipeline.exports import MANIFEST_FILE, record_stage
from sae_dashboard.neuronpedia.pipeline.spec import ReleaseSpec, SourceRef, SpecError

# Files the pipeline keeps for itself; they hold local paths and stay local.
LOCAL_ONLY = {MANIFEST_FILE}
# boto3 uploads files above this in several parts, whose ETag is not an MD5.
MULTIPART_THRESHOLD = 64 * 1024 * 1024


@dataclass
class UploadResult:
    source_id: str
    prefix: str
    write: bool
    uploaded: List[str] = field(default_factory=list)
    unchanged: List[str] = field(default_factory=list)
    only_in_bucket: List[str] = field(default_factory=list)
    bytes_uploaded: int = 0


def parse_s3_url(url: str) -> Tuple[str, str]:
    """``s3://bucket/some/prefix`` -> (``bucket``, ``some/prefix``)."""
    if not url.startswith("s3://"):
        raise SpecError(
            f"destinations.s3 must look like s3://bucket/prefix, not {url!r}"
        )
    bucket, _, prefix = url[len("s3://") :].partition("/")
    if not bucket:
        raise SpecError(f"destinations.s3 has no bucket: {url!r}")
    return bucket, prefix.strip("/")


def local_files(source_dir: str) -> List[str]:
    """Paths relative to the source directory, in a stable order."""
    out: List[str] = []
    for root, dirs, names in os.walk(source_dir):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for name in names:
            if name.endswith(".tmp") or name.startswith("."):
                continue  # partial writes, and hidden files such as .DS_Store
            rel = os.path.relpath(os.path.join(root, name), source_dir)
            if rel in LOCAL_ONLY:
                continue
            out.append(rel.replace(os.sep, "/"))
    return sorted(out)


def _md5(path: str) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def remote_objects(client: Any, bucket: str, prefix: str) -> Dict[str, Tuple[int, str]]:
    """Key (relative to ``prefix``) -> (size, ETag without quotes)."""
    out: Dict[str, Tuple[int, str]] = {}
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix + "/"):
        for obj in page.get("Contents", []) or []:
            rel = obj["Key"][len(prefix) + 1 :]
            out[rel] = (int(obj["Size"]), str(obj.get("ETag", "")).strip('"'))
    return out


def is_unchanged(path: str, remote: Optional[Tuple[int, str]]) -> bool:
    if remote is None:
        return False
    size, etag = remote
    if os.path.getsize(path) != size:
        return False
    if "-" in etag or size >= MULTIPART_THRESHOLD:
        return True  # a multipart ETag is not an MD5; the size has to do
    return _md5(path) == etag


def make_client() -> Any:
    try:
        import boto3
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "Uploading needs boto3: pip install 'sae-dashboard[neuronpedia]'"
        ) from e
    return boto3.client("s3")


def upload_source(
    spec: ReleaseSpec,
    ref: SourceRef,
    *,
    write: bool = False,
    client: Optional[Any] = None,
    workers: int = 16,
    log: Callable[[str], None] = print,
) -> UploadResult:
    if not spec.destinations.s3:
        raise SpecError(
            "set destinations.s3 (for example s3://neuronpedia-datasets/v1)"
        )
    bucket, base = parse_s3_url(spec.destinations.s3)
    rel_source = ref.rel_path(spec.model.id)
    prefix = f"{base}/{rel_source}" if base else rel_source
    source_dir = spec.source_dir(ref)
    if not os.path.isdir(source_dir):
        raise FileNotFoundError(f"{source_dir} does not exist")
    s3 = client if client is not None else make_client()

    result = UploadResult(ref.source_id, f"s3://{bucket}/{prefix}/", write)
    remote = remote_objects(s3, bucket, prefix)
    files = local_files(source_dir)
    to_upload: List[str] = []
    for rel in files:
        if is_unchanged(os.path.join(source_dir, rel), remote.get(rel)):
            result.unchanged.append(rel)
        else:
            to_upload.append(rel)
    result.only_in_bucket = sorted(set(remote) - set(files))
    size = sum(os.path.getsize(os.path.join(source_dir, r)) for r in to_upload)

    verb = "uploading" if write else "would upload"
    log(
        f"[{ref.source_id}] {result.prefix}: {verb} {len(to_upload)} files "
        f"({size / 1e6:.1f} MB), {len(result.unchanged)} already there"
    )
    if result.only_in_bucket:
        log(
            f"  {len(result.only_in_bucket)} files are only in the bucket and are left "
            f"alone, e.g. {result.only_in_bucket[:3]}"
        )
    if not write:
        for rel in to_upload[:10]:
            log(f"  + {rel}")
        if len(to_upload) > 10:
            log(f"  + ... {len(to_upload) - 10} more")
        log("  dry run: pass --write to upload")
        result.uploaded = to_upload
        return result

    def put(rel: str) -> str:
        s3.upload_file(os.path.join(source_dir, rel), bucket, f"{prefix}/{rel}")
        return rel

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for rel in pool.map(put, to_upload):
            result.uploaded.append(rel)
    result.bytes_uploaded = size
    record_stage(
        source_dir,
        "upload",
        ok=True,
        details={
            "destination": result.prefix,
            "uploaded": len(result.uploaded),
            "unchanged": len(result.unchanged),
            "bytes": size,
        },
    )
    log(f"[{ref.source_id}] uploaded {len(result.uploaded)} files")
    return result
