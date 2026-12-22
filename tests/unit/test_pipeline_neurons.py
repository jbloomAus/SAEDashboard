import json
import os
from typing import Any, Dict, List

import pytest

from sae_dashboard.neuronpedia.pipeline import cli
from sae_dashboard.neuronpedia.pipeline.exports import read_manifest
from sae_dashboard.neuronpedia.pipeline.neurons import (
    generate_neurons,
    settings,
    upload_dashboards,
)
from sae_dashboard.neuronpedia.pipeline.spec import SpecError, spec_from_dict


def _spec(tmp_path: Any, **neuron_v2: Any):  # type: ignore[no-untyped-def]
    return spec_from_dict(
        {
            "release": {"id": "r", "title": "R", "creator_id": "creator-1"},
            "model": {"id": "m", "hf_repo_id": "org/m", "display_name": "M"},
            "sources": [
                {
                    "kind": "neurons",
                    "layers": [0, 3],
                    "set_description": "MLP neurons",
                    "neuron_v2": {"corpus": str(tmp_path / "corpus"), **neuron_v2},
                }
            ],
            "destinations": {"exports_dir": str(tmp_path / "exports")},
        }
    )


class FakeNeuronV2:
    """Records neuron_v2 commands and writes the files each one would."""

    def __init__(self, spec: Any) -> None:
        self.spec = spec
        self.calls: List[List[str]] = []

    def __call__(self, argv: List[str]) -> None:
        self.calls.append(argv)
        opt: Dict[str, str] = {
            argv[i]: argv[i + 1]
            for i in range(1, len(argv) - 1)
            if argv[i].startswith("--")
        }
        cmd = argv[0]
        if cmd == "tokens":
            folder = os.path.join(opt["--corpus"], opt["--model"])
            os.makedirs(folder, exist_ok=True)
            open(os.path.join(folder, "tokens.npy"), "w").close()
        elif cmd == "run":
            os.makedirs(opt["--out"], exist_ok=True)
            with open(os.path.join(opt["--out"], "meta.json"), "w") as f:
                json.dump({"layers": 28, "neurons_per_layer": 3072}, f)
        elif cmd == "records":
            open(os.path.join(opt["--run"], "meta_full.json"), "w").close()
        elif cmd == "act-range":
            path = os.path.join(opt["--run"], "neuron_act_range.safetensors")
            open(path, "w").close()
        elif cmd == "export":
            with open(opt["--export-meta"]) as f:
                self.export_meta = json.load(f)
            for layer in opt["--layers"].split(","):
                os.makedirs(
                    os.path.join(opt["--out"], "m", "neurons", layer, "features"),
                    exist_ok=True,
                )


def test_generate_runs_each_step_once(tmp_path) -> None:  # type: ignore[no-untyped-def]
    spec = _spec(tmp_path, exclude_docs="/c/removed.json", stop_after_last=True)
    ref = spec.source_refs()[0]
    fake = FakeNeuronV2(spec)
    assert generate_neurons(spec, ref, log=lambda _: None, runner=fake)
    assert [c[0] for c in fake.calls] == [
        "tokens",
        "run",
        "records",
        "act-range",
        "export",
    ]
    run = fake.calls[1]
    assert run[run.index("--layers") + 1] == "0,3"
    assert run[run.index("--source") + 1] == "dense"
    assert run[run.index("--model-id") + 1] == "org/m"
    assert "--stop-after-last" in run and "/c/removed.json" in run
    model = fake.export_meta["models"]["m"]["model"]
    assert model["layers"] == 28 and model["neuronsPerLayer"] == 3072
    assert model["displayName"] == "M" and model["creatorId"] == "creator-1"
    assert fake.export_meta["models"]["m"]["sourceset"] == {
        "description": "MLP neurons"
    }
    for r in spec.source_refs():
        assert read_manifest(spec.source_dir(r))["stages"]["generate"]["ok"]

    # Everything is there now: only the export (which skips finished layers) runs.
    fake.calls.clear()
    assert generate_neurons(spec, ref, log=lambda _: None, runner=fake)
    assert [c[0] for c in fake.calls] == ["export"]


def test_settings_errors(tmp_path) -> None:  # type: ignore[no-untyped-def]
    spec = _spec(tmp_path, layer=3)
    with pytest.raises(SpecError, match="unknown neuron_v2 option"):
        settings(spec, spec.source_refs()[0])
    spec = _spec(tmp_path)
    spec.sources[0].neuron_v2 = {}
    with pytest.raises(SpecError, match="neuron_v2.corpus"):
        settings(spec, spec.source_refs()[0])


def test_upload_dashboards_is_a_dry_run_by_default(tmp_path) -> None:  # type: ignore[no-untyped-def]
    spec = _spec(tmp_path)
    ref = spec.source_refs()[0]
    calls: List[List[str]] = []
    upload_dashboards(spec, ref, log=lambda _: None, runner=calls.append)
    upload_dashboards(spec, ref, write=True, log=lambda _: None, runner=calls.append)
    assert calls[0][0] == "upload" and "--dry-run" in calls[0]
    assert "--dry-run" not in calls[1] and "--verify" in calls[1]


def test_cli_generate_makes_the_set_once(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    spec = _spec(tmp_path)
    fake = FakeNeuronV2(spec)
    monkeypatch.setattr(
        "sae_dashboard.neuronpedia.pipeline.neurons._default_runner", fake
    )
    path = tmp_path / "spec.yaml"
    path.write_text(
        json.dumps(
            {
                "release": {"id": "r", "title": "R", "creator_id": "creator-1"},
                "model": {"id": "m", "hf_repo_id": "org/m"},
                "sources": [
                    {
                        "kind": "neurons",
                        "layers": [0, 3],
                        "neuron_v2": {"corpus": str(tmp_path / "corpus")},
                    }
                ],
                "destinations": {"exports_dir": str(tmp_path / "exports")},
            }
        )
    )
    assert cli.main(["generate", str(path)]) == 0
    assert [c[0] for c in fake.calls].count("run") == 1
