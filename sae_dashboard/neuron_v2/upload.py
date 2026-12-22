"""Upload a run's outputs to R2 (S3 API) under ``neuron-dashboards/v2/<model>/``.

Needs R2_S3_ENDPOINT, R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY in the environment.
Uploads meta.json (the served one, with the format notes), the model's corpus token files,
for each layer raw/layer_XX.npz and neurons/layer_XX.{json.gz,index.json,idx}, and the
act range table (neuron_act_range.safetensors) when the run has one.
``verify_run`` checks that every one of those files is in R2 with its size on disk.
It does not upload the shared corpus (docs.parquet): that is in R2 already.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from sae_dashboard.neuron_v2.constants import BUCKET, PREFIX
from sae_dashboard.neuron_v2.records import layer_ids_of


def r2() -> Any:
    """S3 client for R2."""
    import boto3  # type: ignore[import-not-found]

    return boto3.client(
        "s3",
        endpoint_url=os.environ["R2_S3_ENDPOINT"],
        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
        region_name="auto",
    )


def upload_run(
    run: str,
    corpus: str,
    corpus_model: str | None = None,
    dry_run: bool = False,
    include_raw: bool = True,
) -> list[tuple[str, str]]:
    """Upload a run; returns the (local path, key) pairs. dry_run only lists them."""
    with open(f"{run}/meta.json") as f:
        meta = json.load(f)
    model = meta["model"]
    files: list[tuple[str, str]] = [(f"{run}/meta_full.json", f"{model}/meta.json")]
    for name in ("tokens.npy", "offsets.npy", "vocab.json"):
        files.append(
            (f"{corpus}/{corpus_model or model}/{name}", f"{model}/corpus/{name}")
        )
    for li in layer_ids_of(meta):
        stem = f"layer_{li:02d}"
        for ext in ("json.gz", "index.json", "idx"):
            files.append(
                (f"{run}/neurons/{stem}.{ext}", f"{model}/neurons/{stem}.{ext}")
            )
        if include_raw:
            files.append((f"{run}/raw/{stem}.npz", f"{model}/raw/{stem}.npz"))
    table = f"{run}/neuron_act_range.safetensors"
    if os.path.exists(table):
        files.append((table, f"{model}/neuron_act_range.safetensors"))
    missing = [p for p, _ in files if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"missing: {missing[:5]}")
    if dry_run:
        return files
    from boto3.s3.transfer import TransferConfig  # type: ignore[import-not-found]

    cfg = TransferConfig(
        multipart_threshold=64 * 2**20,
        multipart_chunksize=64 * 2**20,
        max_concurrency=16,
    )
    client = r2()

    def put(pair: tuple[str, str]) -> None:
        client.upload_file(pair[0], BUCKET, f"{PREFIX}/{pair[1]}", Config=cfg)

    with ThreadPoolExecutor(4) as ex:
        list(ex.map(put, files))
    return files


def verify_run(
    run: str,
    corpus: str,
    corpus_model: str | None = None,
    include_raw: bool = True,
) -> list[str]:
    """Keys of the run's files that are missing from R2 or have another size there."""
    files = upload_run(run, corpus, corpus_model, dry_run=True, include_raw=include_raw)
    model = files[0][1].split("/", 1)[0]
    client = r2()
    have: dict[str, int] = {}
    for page in client.get_paginator("list_objects_v2").paginate(
        Bucket=BUCKET, Prefix=f"{PREFIX}/{model}/"
    ):
        for o in page.get("Contents", []):
            have[o["Key"][len(PREFIX) + 1 :]] = o["Size"]
    bad = [key for path, key in files if have.get(key) != os.path.getsize(path)]
    print(
        f"{model}: {len(files) - len(bad)}/{len(files)} files match, "
        f"{sum(have.values()) / 2**30:.1f} GiB in R2"
    )
    for key in bad[:20]:
        print("MISSING OR WRONG SIZE:", key)
    return bad
