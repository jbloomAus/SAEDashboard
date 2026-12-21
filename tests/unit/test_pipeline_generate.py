import os
from datetime import datetime
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

from sae_dashboard.neuronpedia.neuronpedia_export import (
    NeuronpediaExportConfig,
    build_model_row,
)
from sae_dashboard.neuronpedia.neuronpedia_runner import model_dims_from_config
from sae_dashboard.neuronpedia.pipeline.cli import main
from sae_dashboard.neuronpedia.pipeline.exports import read_manifest, write_jsonl_gz
from sae_dashboard.neuronpedia.pipeline.generate import (
    run_generate,
    runner_config,
    work_dir,
)
from sae_dashboard.neuronpedia.pipeline.spec import SpecError, spec_from_dict


def _spec(exports_dir: str, **generate: Any):  # type: ignore[no-untyped-def]
    return spec_from_dict(
        {
            "release": {
                "id": "gemmascope-2-res-16k",
                "title": "Gemma Scope 2",
                "url": "https://example.com/release",
                "creator_name": "Google DeepMind",
                "creator_id": "creator-1",
            },
            "model": {
                "id": "gemma-3-4b",
                "display_name": "Gemma 3 4B",
                "layers": 34,
                "instruct": False,
            },
            "sources": [
                {
                    "kind": "sae",
                    "set_name": "gemmascope-2-res-16k",
                    "set_description": "Residual, 16k",
                    "layers": [17],
                    "source_ids": ["22-gemmascope-2-res-16k__l0_20"],
                    "hf_repo_id": "google/gemma-scope-2-4b-pt",
                    "path_template": "resid_post/layer_{layer}_width_16k",
                    "converter": "gemma_3",
                },
                {"kind": "neurons", "layers": [3]},
            ],
            "generate": {
                "n_prompts_total": 64,
                "model_backend": "interp_engine",
                **generate,
            },
            "destinations": {"exports_dir": exports_dir},
        }
    )


def test_runner_config_from_spec(tmp_path) -> None:  # type: ignore[no-untyped-def]
    exports = str(tmp_path / "exports")
    spec = _spec(exports)
    plain, suffixed, _ = spec.source_refs()
    cfg = runner_config(spec, plain)
    assert cfg.sae_set == "google/gemma-scope-2-4b-pt"
    assert cfg.sae_path == "resid_post/layer_17_width_16k"
    assert cfg.np_set_name == "gemmascope-2-res-16k" and cfg.np_sae_id_suffix is None
    assert cfg.layer == 17 and cfg.sae_converter_name == "gemma_3"
    assert cfg.output_neuronpedia_exports and cfg.neuronpedia_exports_dir == exports
    assert cfg.neuronpedia_model_name == "gemma-3-4b"
    assert cfg.neuronpedia_release_url == "https://example.com/release"
    assert cfg.neuronpedia_source_set_description == "Residual, 16k"
    assert cfg.neuronpedia_model_fields == {
        "displayName": "Gemma 3 4B",
        "layers": 34,
        "instruct": False,
    }
    assert cfg.n_prompts_total == 64 and cfg.model_backend == "interp_engine"
    assert cfg.outputs_dir == os.path.join(
        str(tmp_path), "dashboard_outputs", "gemma-3-4b", "17-gemmascope-2-res-16k"
    )
    assert work_dir(spec) == os.path.join(str(tmp_path), "dashboard_outputs")

    other = runner_config(spec, suffixed)
    assert other.np_sae_id_suffix == "l0_20" and other.layer == 22


def test_runner_config_errors(tmp_path) -> None:  # type: ignore[no-untyped-def]
    exports = str(tmp_path)
    with pytest.raises(SpecError, match="unknown runner option"):
        runner_config(*_first(_spec(exports, n_prompt=3)))
    with pytest.raises(SpecError, match="come from the rest of the spec"):
        runner_config(*_first(_spec(exports, sae_path="x")))
    spec = _spec(exports)
    neurons = spec.source_refs()[-1]
    with pytest.raises(SpecError, match="SAE sources only"):
        runner_config(spec, neurons)


def _first(spec):  # type: ignore[no-untyped-def]
    return spec, spec.source_refs()[0]


def test_run_generate_records_the_stage(tmp_path) -> None:  # type: ignore[no-untyped-def]
    exports = str(tmp_path / "exports")
    spec = _spec(exports)
    ref = spec.source_refs()[0]
    ran: List[Any] = []

    class FakeRunner:
        def __init__(self, cfg: Any) -> None:
            self.cfg = cfg

        def run(self) -> None:
            ran.append(self.cfg)
            folder = os.path.join(exports, "gemma-3-4b", ref.source_id, "features")
            write_jsonl_gz(os.path.join(folder, "batch-0.jsonl.gz"), [{"index": "0"}])

    assert run_generate(spec, ref, log=lambda _: None, runner_factory=FakeRunner)
    assert ran[0].sae_path == "resid_post/layer_17_width_16k"
    stage = read_manifest(spec.source_dir(ref))["stages"]["generate"]
    assert stage["ok"] and stage["n_prompts_total"] == 64


def test_cli_generate_skips_existing_exports(tmp_path, capsys) -> None:  # type: ignore[no-untyped-def]
    exports = tmp_path / "exports"
    folder = exports / "m" / "1-s" / "features"
    write_jsonl_gz(str(folder / "batch-0.jsonl.gz"), [{"index": "0"}])
    spec_path = tmp_path / "spec.yaml"
    spec_path.write_text(
        "release: {id: r, title: R, url: 'https://x'}\n"
        "model: {id: m}\n"
        "sources:\n  - {kind: sae, set_name: s, layers: [1], hf_repo_id: h, path_template: p}\n"
        f"destinations: {{exports_dir: {exports}}}\n"
    )
    assert main(["generate", str(spec_path)]) == 0
    assert "already has an export" in capsys.readouterr().out


def _export_cfg(**model_fields: Any) -> NeuronpediaExportConfig:
    return NeuronpediaExportConfig(
        saedashboard_output_dir="in",
        exports_dir="out",
        creator_name="c",
        creator_id="cid",
        release_id="r",
        release_title="R",
        url="",
        model_name="gemma-3-4b-it",
        neuronpedia_source_set_id="s",
        neuronpedia_source_set_description="d",
        hf_weights_repo_id="h",
        hf_weights_path="p",
        hook_point="hook_resid_post",
        layer_num=1,
        prompts_huggingface_dataset_path="ds",
        n_prompts_total=1,
        n_tokens_in_prompt=1,
        model_fields=model_fields,
    )


def test_model_row() -> None:
    now = datetime(2026, 1, 1)
    plain = build_model_row(_export_cfg(), now)
    assert plain.instruct and plain.layers == 0 and plain.displayName == "gemma-3-4b-it"
    row = build_model_row(
        _export_cfg(layers=34, neuronsPerLayer=10240, displayName="Gemma 3 4B IT"), now
    )
    assert (row.layers, row.neuronsPerLayer, row.displayName) == (
        34,
        10240,
        "Gemma 3 4B IT",
    )
    with pytest.raises(ValueError, match="unknown Model column"):
        build_model_row(_export_cfg(layer=3), now)


def test_model_dims_from_config() -> None:
    tl = SimpleNamespace(cfg=SimpleNamespace(n_layers=12, d_model=768, d_mlp=3072))
    assert model_dims_from_config(tl) == {
        "layers": 12,
        "dimension": 768,
        "neuronsPerLayer": 3072,
    }
    hf: Dict[str, Any] = {
        "num_hidden_layers": 34,
        "hidden_size": 2560,
        "intermediate_size": 10240,
    }
    multimodal = SimpleNamespace(
        config=SimpleNamespace(text_config=SimpleNamespace(**hf))
    )
    assert model_dims_from_config(multimodal) == {
        "layers": 34,
        "dimension": 2560,
        "neuronsPerLayer": 10240,
    }
    # interp-engine's wrapper has no d_mlp on cfg; the HF config fills it in.
    wrapper = SimpleNamespace(
        cfg=SimpleNamespace(n_layers=34, d_model=2560),
        config=SimpleNamespace(intermediate_size=10240),
    )
    assert model_dims_from_config(wrapper)["neuronsPerLayer"] == 10240
    assert model_dims_from_config(None) == {}


def test_model_dims_inside_interp_engine_wrapper() -> None:
    inner = SimpleNamespace(config=SimpleNamespace(intermediate_size=8192))
    wrapper = SimpleNamespace(
        cfg=SimpleNamespace(n_layers=16, d_model=2048), model=inner
    )
    assert model_dims_from_config(wrapper) == {
        "layers": 16,
        "dimension": 2048,
        "neuronsPerLayer": 8192,
    }
