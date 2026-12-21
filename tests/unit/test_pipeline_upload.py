import hashlib
import os
from typing import Any, Dict, Iterator, List

import pytest

from sae_dashboard.neuronpedia.pipeline.exports import read_manifest
from sae_dashboard.neuronpedia.pipeline.spec import SpecError, spec_from_dict
from sae_dashboard.neuronpedia.pipeline.upload import (
    local_files,
    parse_s3_url,
    upload_source,
)
from tests.pipeline_fixtures import MODEL_ID, SOURCE_ID, make_spec, write_fake_export


class FakeS3:
    """Just enough of boto3's S3 client: list_objects_v2 pages and upload_file."""

    def __init__(self, objects: Dict[str, bytes]):
        self.objects = dict(objects)
        self.uploads: List[str] = []

    def get_paginator(self, name: str) -> "FakeS3":
        assert name == "list_objects_v2"
        return self

    def paginate(self, Bucket: str, Prefix: str) -> Iterator[Dict[str, Any]]:
        keys = sorted(k for k in self.objects if k.startswith(Prefix))
        for start in range(0, max(len(keys), 1), 2):  # small pages
            yield {
                "Contents": [
                    {
                        "Key": k,
                        "Size": len(self.objects[k]),
                        "ETag": '"' + hashlib.md5(self.objects[k]).hexdigest() + '"',
                    }
                    for k in keys[start : start + 2]
                ]
            }

    def upload_file(self, path: str, bucket: str, key: str) -> None:
        assert bucket == "bucket"
        with open(path, "rb") as f:
            self.objects[key] = f.read()
        self.uploads.append(key)


def _spec(exports: str):  # type: ignore[no-untyped-def]
    spec = make_spec(exports)
    spec.destinations.s3 = "s3://bucket/v1"
    return spec


def test_parse_s3_url() -> None:
    assert parse_s3_url("s3://neuronpedia-datasets/v1/") == (
        "neuronpedia-datasets",
        "v1",
    )
    assert parse_s3_url("s3://b") == ("b", "")
    with pytest.raises(SpecError):
        parse_s3_url("neuronpedia-datasets/v1")


def test_dry_run_then_upload_then_nothing(tmp_path) -> None:  # type: ignore[no-untyped-def]
    exports = str(tmp_path)
    source_dir = write_fake_export(exports, n_features=4)
    spec = _spec(exports)
    (ref,) = spec.source_refs()
    prefix = f"v1/{MODEL_ID}/{SOURCE_ID}/"
    other = f"v1/{MODEL_ID}/other-source/features/batch-0.jsonl.gz"
    stale = prefix + "features/batch-9.jsonl.gz"
    s3 = FakeS3({other: b"x", stale: b"old", prefix + "model.jsonl": b"stale"})
    with open(os.path.join(source_dir, ".DS_Store"), "w") as f:
        f.write("junk")
    files = local_files(source_dir)
    assert ".DS_Store" not in files
    assert "model.jsonl" in files and "features/batch-0.jsonl.gz" in files

    dry = upload_source(spec, ref, write=False, client=s3, log=lambda _: None)
    assert s3.uploads == [] and sorted(dry.uploaded) == files
    assert dry.only_in_bucket == ["features/batch-9.jsonl.gz"]

    done = upload_source(spec, ref, write=True, client=s3, log=lambda _: None)
    assert sorted(done.uploaded) == files
    assert sorted(s3.uploads) == sorted(prefix + f for f in files)
    # Nothing is deleted: the other source and the stale file are still there.
    assert other in s3.objects and stale in s3.objects
    assert read_manifest(source_dir)["stages"]["upload"]["uploaded"] == len(files)
    # The manifest itself stays local.
    assert prefix + "manifest.json" not in s3.objects

    s3.uploads.clear()
    again = upload_source(spec, ref, write=True, client=s3, log=lambda _: None)
    assert s3.uploads == [] and len(again.unchanged) == len(files)

    # A changed file goes up again.
    with open(os.path.join(source_dir, "source.jsonl"), "a") as f:
        f.write("\n")
    upload_source(spec, ref, write=True, client=s3, log=lambda _: None)
    assert s3.uploads == [prefix + "source.jsonl"]


def test_neuron_sources_go_under_neurons(tmp_path) -> None:  # type: ignore[no-untyped-def]
    spec = spec_from_dict(
        {
            "release": {"id": "r", "title": "R"},
            "model": {"id": "m"},
            "sources": [{"kind": "neurons", "layers": [3]}],
            "destinations": {"exports_dir": str(tmp_path), "s3": "s3://bucket/v1"},
        }
    )
    (ref,) = spec.source_refs()
    folder = os.path.join(str(tmp_path), "m", "neurons", "3")
    os.makedirs(folder)
    with open(os.path.join(folder, "model.jsonl"), "w") as f:
        f.write("{}\n")
    s3 = FakeS3({})
    upload_source(spec, ref, write=True, client=s3, log=lambda _: None)
    assert s3.uploads == ["v1/m/neurons/3/model.jsonl"]
