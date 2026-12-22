"""The act range table, R2 verification and the CLI around them."""

from __future__ import annotations

import os
from typing import Any, Dict, List

import numpy as np
import pytest

from sae_dashboard.neuron_v2 import __main__ as cli
from sae_dashboard.neuron_v2 import upload
from sae_dashboard.neuron_v2.act_range import (
    TABLE_NAME,
    Records,
    build_table,
    check_table,
)
from sae_dashboard.neuron_v2.records import read_record, write_records
from tests.unit.neuron_v2.test_neuron_v2 import make_corpus, run


@pytest.fixture
def records_run(tmp_path: Any) -> str:
    """A finished dense run with records, under tmp_path/dense."""
    make_corpus(f"{tmp_path}/corpus", "fake")
    run(str(tmp_path), "dense")
    write_records(
        f"{tmp_path}/dense", f"{tmp_path}/corpus", workers=1, corpus_model="fake"
    )
    return f"{tmp_path}/dense"


def test_act_range_table_matches_the_records(records_run: str) -> None:
    from safetensors.numpy import load_file

    out = f"{records_run}/{TABLE_NAME}"
    build_table(Records(run=records_run), out, workers=1)
    t = load_file(out)
    n_layers, n = t["max"].shape
    assert t["quantiles"].shape[:2] == (n_layers, n)
    for layer, neuron in [(0, 0), (1, 5), (n_layers - 1, n - 1)]:
        rec = read_record(records_run, layer, neuron)
        assert t["max"][layer, neuron] == pytest.approx(rec["stats"]["max"])
        assert t["min"][layer, neuron] == pytest.approx(rec["stats"]["min"])
        np.testing.assert_allclose(
            t["quantiles"][layer, neuron],
            np.nan_to_num(np.array(rec["quantiles"]["v"], dtype=float)),
            rtol=1e-6,
        )
    np.testing.assert_allclose(t["quantile_levels"], rec["quantiles"]["q"])
    assert check_table(out, Records(run=records_run), n=20) == []

    # A wrong value is caught.
    from safetensors.numpy import save_file

    t["max"][:] += 1.0
    save_file(dict(t), out)
    assert len(check_table(out, Records(run=records_run), n=20)) == 20


def test_act_range_cli_and_upload(records_run: str, tmp_path: Any) -> None:
    cli.main(["act-range", "--run", records_run, "--workers", "2", "--check", "5"])
    assert os.path.exists(f"{records_run}/{TABLE_NAME}")
    files = upload.upload_run(records_run, f"{tmp_path}/corpus", "fake", dry_run=True)
    assert (f"{records_run}/{TABLE_NAME}", f"fake/{TABLE_NAME}") in files


class FakeR2:
    def __init__(self, sizes: Dict[str, int]) -> None:
        self.sizes = sizes

    def get_paginator(self, name: str) -> "FakeR2":
        return self

    def paginate(self, Bucket: str, Prefix: str) -> List[Dict[str, Any]]:
        return [{"Contents": [{"Key": k, "Size": v} for k, v in self.sizes.items()]}]


def test_verify_run(
    records_run: str, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus = f"{tmp_path}/corpus"
    files = upload.upload_run(records_run, corpus, "fake", dry_run=True)
    sizes = {f"{upload.PREFIX}/{key}": os.path.getsize(p) for p, key in files}
    monkeypatch.setattr(upload, "r2", lambda: FakeR2(sizes))
    assert upload.verify_run(records_run, corpus, "fake") == []
    first = files[0][1]
    sizes[f"{upload.PREFIX}/{first}"] += 1
    missing = files[-1][1]
    del sizes[f"{upload.PREFIX}/{missing}"]
    assert upload.verify_run(records_run, corpus, "fake") == [first, missing]
    with pytest.raises(SystemExit):
        cli.main(
            [
                "verify",
                "--run",
                records_run,
                "--corpus",
                corpus,
                "--corpus-model",
                "fake",
            ]
        )


def test_passthrough_commands_take_their_own_help(
    capsys: pytest.CaptureFixture[str],
) -> None:
    for cmd in ("corpus", "check-rank"):
        with pytest.raises(SystemExit):
            cli.main([cmd, "--help"])
        assert f"neuron_v2 {cmd}" in capsys.readouterr().out
