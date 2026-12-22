"""The vector runner's Neuronpedia export, and vector sources in the pipeline."""

import gzip
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pytest
import torch
from jaxtyping import Int
from safetensors.torch import save_file
from torch import Tensor
from transformer_lens import HookedTransformer

from sae_dashboard.components_config import SequencesConfig
from sae_dashboard.neuronpedia.neuronpedia_converter import NeuronpediaConverter
from sae_dashboard.neuronpedia.neuronpedia_runner_config import (
    NeuronpediaVectorRunnerConfig,
)
from sae_dashboard.neuronpedia.neuronpedia_vector_runner import NeuronpediaVectorRunner
from sae_dashboard.neuronpedia.pipeline.cli import main
from sae_dashboard.neuronpedia.pipeline.exports import read_manifest
from sae_dashboard.neuronpedia.pipeline.generate import (
    run_generate,
    vector_runner_config,
)
from sae_dashboard.neuronpedia.pipeline.spec import SpecError, spec_from_dict
from sae_dashboard.vector_set import VectorSet
from sae_dashboard.vector_vis_data import VectorVisConfig
from sae_dashboard.vector_vis_runner import VectorVisRunner

HOOK = "blocks.1.mlp.hook_post"


def _rows(path: Path) -> List[Any]:
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f]


def _export_cfg(outputs_dir: str, exports_dir: str, **kw: Any) -> Any:
    fields: Dict[str, Any] = dict(
        outputs_dir=outputs_dir,
        huggingface_dataset_path="roneneldan/TinyStories",
        n_prompts_total=2,
        n_tokens_in_prompt=24,
        np_set_name="probes",
        output_neuronpedia_exports=True,
        neuronpedia_exports_dir=exports_dir,
        neuronpedia_creator_name="Tester",
        neuronpedia_creator_id="creator-1",
        neuronpedia_release_id="test-release",
        neuronpedia_release_title="Test release",
        neuronpedia_release_url="https://example.com",
        neuronpedia_source_set_description="Probe vectors",
        neuronpedia_hf_weights_repo_id="org/vectors",
        neuronpedia_hf_weights_path="layer_1/vectors.pt",
    )
    fields.update(kw)
    return NeuronpediaVectorRunnerConfig(**fields)


def _vector_set(model: HookedTransformer, n: int = 3) -> VectorSet:
    torch.manual_seed(0)
    return VectorSet(
        vectors=torch.randn(n, model.cfg.d_mlp),  # type: ignore[arg-type]
        names=[f"v{i}" for i in range(n)],
        hook_point=HOOK,
        hook_layer=1,
        hook_head_index=None,
        prepend_bos=True,
        model_name="tiny-stories-1M",
    )


def _bare_runner(cfg: Any, vs: VectorSet, model: HookedTransformer) -> Any:
    """A runner without the model load and dataset that __init__ does."""
    runner = NeuronpediaVectorRunner.__new__(NeuronpediaVectorRunner)
    runner.cfg = cfg
    runner.vector_set = vs
    runner.model = model
    runner._check_export_cfg()
    return runner


def test_export_writes_vector_features(
    model: HookedTransformer, tokens: Int[Tensor, "batch seq"], tmp_path: Path
) -> None:
    vs = _vector_set(model)
    outputs = tmp_path / "out" / "tiny-stories-1M_" / HOOK
    outputs.mkdir(parents=True)
    cfg = _export_cfg(str(outputs), str(tmp_path / "exports"))
    runner = _bare_runner(cfg, vs, model)
    assert cfg.include_original_vectors_in_output
    assert cfg.neuronpedia_model_name == "tiny-stories-1M"

    vis_cfg = VectorVisConfig(
        hook_point=HOOK,
        vector_indices=[0, 1, 2],
        minibatch_size_features=3,
        minibatch_size_tokens=2,
        device="cpu",
    )
    vis_cfg.feature_centric_layout.seq_cfg = SequencesConfig(
        stack_mode="stack-all",
        buffer=None,
        compute_buffer=True,
        n_quantiles=2,
        top_acts_group_size=3,
        quantile_group_size=2,
    )
    vis = VectorVisRunner(vis_cfg).run(vs, model, tokens)
    vocab = {i: f"t{i}" for i in range(model.cfg.d_vocab)}
    cfg.model_id, cfg.layer = "tiny-stories-1M", 1
    batch = NeuronpediaConverter.convert_to_np_json(model, vis, cfg, vocab, vs.vectors)
    (outputs / "batch-0.json").write_text(batch)

    source_dir = Path(runner.export())
    assert source_dir == tmp_path / "exports" / "tiny-stories-1M" / "1-probes"
    source = json.loads((source_dir / "source.jsonl").read_text())
    assert source["id"] == "1-probes" and source["setName"] == "probes"
    assert source["hfRepoId"] == "org/vectors" and source["hfFolderId"] == "layer_1"
    model_row = json.loads((source_dir / "model.jsonl").read_text())
    assert model_row["layers"] == model.cfg.n_layers
    assert model_row["neuronsPerLayer"] == model.cfg.d_mlp
    features = _rows(source_dir / "features" / "batch-0.jsonl.gz")
    assert [f["index"] for f in features] == [0, 1, 2]
    for f, vec in zip(features, vs.vectors):
        assert f["hasVector"] and f["hookName"] == HOOK
        assert np.allclose(f["vector"], vec.tolist(), atol=1e-5)
        assert f["vectorDefaultSteerStrength"] == f["maxActApprox"]
    assert _rows(source_dir / "activations" / "batch-0.jsonl.gz")


def test_export_needs_release_metadata(
    model: HookedTransformer, tmp_path: Path
) -> None:
    cfg = _export_cfg(str(tmp_path), str(tmp_path), neuronpedia_release_url=None)
    with pytest.raises(ValueError, match="--neuronpedia-release-url"):
        _bare_runner(cfg, _vector_set(model), model)


@pytest.mark.parametrize("suffix", [".pt", ".safetensors", ".npy", "-dict.pt"])
def test_vector_set_from_tensor_file(tmp_path: Path, suffix: str) -> None:
    vectors = torch.randn(4, 8)
    path = str(tmp_path / f"v{suffix}")
    if suffix == ".safetensors":
        save_file({"vectors": vectors}, path)
    elif suffix == ".npy":
        np.save(path, vectors.numpy())
    elif suffix == "-dict.pt":
        torch.save({"w": vectors}, path)
    else:
        torch.save(vectors, path)
    vs = VectorSet.from_tensor_file(
        path, hook_point="blocks.2.hook_resid_post", hook_layer=2, model_name="m"
    )
    assert torch.allclose(vs.vectors, vectors)
    assert vs.cfg.d_vectors == 4 and vs.cfg.d_in == 8
    assert vs.names == ["vector_0", "vector_1", "vector_2", "vector_3"]


def test_vector_set_from_tensor_file_needs_a_key(tmp_path: Path) -> None:
    path = str(tmp_path / "two.pt")
    torch.save({"a": torch.zeros(2, 3), "b": torch.ones(2, 3)}, path)
    with pytest.raises(ValueError, match="key="):
        VectorSet.from_tensor_file(path, hook_point="h", hook_layer=0, model_name="m")
    vs = VectorSet.from_tensor_file(
        path, hook_point="h", hook_layer=0, model_name="m", key="b"
    )
    assert float(vs.vectors.sum()) == 6.0


def _spec(exports: str, **source: Any) -> Any:
    return spec_from_dict(
        {
            "release": {
                "id": "probes-release",
                "title": "Probes",
                "url": "https://example.com/probes",
                "creator_name": "Tester",
            },
            "model": {"id": "gemma-2-2b", "tlens_id": "gemma-2-2b", "layers": 26},
            "sources": [
                {
                    "kind": "vectors",
                    "set_name": "probes",
                    "set_description": "Probe vectors",
                    "layers": [12],
                    "hook_template": "blocks.{layer}.hook_resid_post",
                    "path_template": "layer_{layer}/vectors.pt",
                    "hf_repo_id": "org/vectors",
                    **source,
                }
            ],
            "generate": {
                "n_prompts_total": 64,
                "model_backend": "interp_engine",
                "huggingface_dataset_path": "monology/pile-uncopyrighted",
            },
            "destinations": {"exports_dir": exports},
        }
    )


def test_vector_runner_config_from_spec(tmp_path: Path) -> None:
    exports = str(tmp_path / "exports")
    spec = _spec(exports)
    ref = spec.source_refs()[0]
    cfg, skipped = vector_runner_config(spec, ref)
    assert skipped == ["model_backend"]
    assert cfg.n_prompts_total == 64
    assert cfg.huggingface_dataset_path == "monology/pile-uncopyrighted"
    assert cfg.np_set_name == "probes" and cfg.output_neuronpedia_exports
    assert cfg.neuronpedia_exports_dir == exports
    assert cfg.neuronpedia_model_name == "gemma-2-2b"
    assert cfg.neuronpedia_hf_weights_path == "layer_12/vectors.pt"
    assert cfg.neuronpedia_model_fields == {"layers": 26, "tlensId": "gemma-2-2b"}
    assert cfg.outputs_dir == os.path.join(
        str(tmp_path), "dashboard_outputs", "gemma-2-2b", "12-probes"
    )
    with pytest.raises(SpecError, match="hook_template"):
        vector_runner_config(*_first(_spec(exports, hook_template=None)))


def _first(spec: Any) -> Any:
    return spec, spec.source_refs()[0]


def test_run_generate_for_vectors(tmp_path: Path) -> None:
    exports = str(tmp_path / "exports")
    spec = _spec(exports)
    ref = spec.source_refs()[0]
    made: List[Any] = []

    class FakeVectorRunner:
        def __init__(self, vector_set: Any, cfg: Any) -> None:
            made.append((vector_set, cfg))

        def run(self) -> None:
            folder = os.path.join(exports, "gemma-2-2b", "12-probes", "features")
            os.makedirs(folder)
            with gzip.open(os.path.join(folder, "batch-0.jsonl.gz"), "wt") as f:
                f.write("{}\n")

    loaded = SimpleNamespace(cfg=SimpleNamespace(d_vectors=3, hook_name="h"))
    assert run_generate(
        spec,
        ref,
        log=lambda _: None,
        runner_factory=FakeVectorRunner,
        vector_set_loader=lambda s, r: loaded,
    )
    assert made[0][0] is loaded and made[0][1].np_set_name == "probes"
    assert read_manifest(spec.source_dir(ref))["stages"]["generate"]["ok"]


def test_cli_generates_vector_sources(tmp_path: Path, monkeypatch: Any) -> None:
    import yaml

    from sae_dashboard.neuronpedia.pipeline import generate

    calls: List[str] = []
    monkeypatch.setattr(
        generate, "run_generate", lambda spec, ref, log: calls.append(ref.kind) or True
    )
    spec_path = tmp_path / "spec.yaml"
    spec_path.write_text(
        yaml.safe_dump(
            {
                "release": {"id": "r", "title": "R", "url": "https://x"},
                "model": {"id": "m"},
                "sources": [
                    {
                        "kind": "vectors",
                        "set_name": "probes",
                        "layers": [1],
                        "hook_template": "blocks.{layer}.hook_resid_post",
                        "path_template": "v.pt",
                    }
                ],
                "destinations": {"exports_dir": str(tmp_path / "exports")},
            }
        )
    )
    assert main(["generate", str(spec_path)]) == 0
    assert calls == ["vectors"]
