"""Reading and writing the Neuronpedia export layout, and the per-source manifest.

A source directory looks like::

    <exports_dir>/<model>/<source>/            (or <model>/neurons/<layer>/)
        release.jsonl model.jsonl sourceset.jsonl source.jsonl
        features/batch-N.jsonl.gz
        activations/batch-N.jsonl.gz
        explanations/batch-N.jsonl.gz          (written by auto-interp)
        explanation-scores/batch-N.jsonl.gz    (written by scoring, optional)
        token-lists/*.jsonl.gz                 (optional)
        manifest.json                          (written by this pipeline)
"""

from __future__ import annotations

import gzip
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Optional

import orjson

METADATA_FILES = ("release.jsonl", "model.jsonl", "sourceset.jsonl", "source.jsonl")
MANIFEST_FILE = "manifest.json"

_BATCH_RE = re.compile(r"batch-(\d+)\.jsonl\.gz")


def batch_files(folder: str) -> List[str]:
    """Every ``.jsonl.gz`` file directly in ``folder``: ``batch-N`` in numeric
    order, then any other names in alphabetical order (the order the webapp's
    admin import uses)."""
    if not os.path.isdir(folder):
        return []

    def key(name: str) -> tuple[int, int, str]:
        m = _BATCH_RE.fullmatch(name)
        return (0, int(m.group(1)), "") if m else (1, 0, name)

    names = [
        n
        for n in os.listdir(folder)
        if n.endswith(".jsonl.gz") and os.path.isfile(os.path.join(folder, n))
    ]
    return [os.path.join(folder, n) for n in sorted(names, key=key)]


def next_batch_number(folder: str) -> int:
    numbers = [
        int(m.group(1))
        for n in (os.listdir(folder) if os.path.isdir(folder) else [])
        if (m := _BATCH_RE.fullmatch(n))
    ]
    return max(numbers) + 1 if numbers else 0


def iter_jsonl_gz(path: str) -> Iterator[Dict[str, Any]]:
    with gzip.open(path, "rb") as f:
        for line in f:
            if line.strip():
                yield orjson.loads(line)


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    if not os.path.exists(path):
        return []
    with open(path, "rb") as f:
        return [orjson.loads(line) for line in f if line.strip()]


def write_jsonl_gz(path: str, rows: List[Dict[str, Any]]) -> None:
    """Write rows to ``path`` atomically, so a crash never leaves half a file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
    try:
        with (
            os.fdopen(fd, "wb") as raw,
            gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=5) as f,
        ):
            for row in rows:
                f.write(orjson.dumps(row, default=_json_default))
                f.write(b"\n")
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def _json_default(obj: Any) -> Any:
    if isinstance(obj, datetime):
        return obj.isoformat()
    raise TypeError(f"cannot serialize {type(obj).__name__}")


# A JSON \u0000 escape that is not preceded by an escaped backslash. Postgres
# text cannot hold the null character.
_NULL_ESCAPE = re.compile(r"(?<!\\)((?:\\\\)*)\\u0000")


def drop_json_nulls(line: str) -> str:
    return _NULL_ESCAPE.sub(r"\1 ", line)


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_manifest(source_dir: str) -> Dict[str, Any]:
    path = os.path.join(source_dir, MANIFEST_FILE)
    if not os.path.exists(path):
        return {"stages": {}}
    with open(path) as f:
        data = json.load(f)
    data.setdefault("stages", {})
    return data


def record_stage(
    source_dir: str, stage: str, ok: bool, details: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Record one stage's result in the source's ``manifest.json``."""
    manifest = read_manifest(source_dir)
    manifest["stages"][stage] = {"ok": ok, "at": utc_now(), **(details or {})}
    path = os.path.join(source_dir, MANIFEST_FILE)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True, default=str)
    os.replace(tmp, path)
    return manifest
