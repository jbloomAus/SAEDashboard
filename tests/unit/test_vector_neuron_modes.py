import json
from pathlib import Path
from typing import Any, Dict

import pytest
import torch
from jaxtyping import Int
from torch import Tensor
from transformer_lens import HookedTransformer

from sae_dashboard.components_config import SequencesConfig
from sae_dashboard.hook_directions import (
    directions_to_resid,
    expected_hook_width,
    hook_kind,
    units_to_resid,
)
from sae_dashboard.neuron_set import NeuronSet
from sae_dashboard.neuronpedia.neuronpedia_converter import NeuronpediaConverter
from sae_dashboard.neuronpedia.neuronpedia_neuron_runner import (
    NeuronpediaNeuronRunner,
    parse_int_ranges,
)
from sae_dashboard.neuronpedia.neuronpedia_runner_config import (
    NeuronpediaNeuronRunnerConfig,
    NeuronpediaVectorRunnerConfig,
)
from sae_dashboard.transformer_lens_wrapper import (
    ActivationConfig,
    TransformerLensWrapper,
)
from sae_dashboard.vector_set import VectorSet
from sae_dashboard.vector_vis_data import VectorVisConfig, VectorVisData
from sae_dashboard.vector_vis_runner import VectorVisRunner


def make_vector_set(model: HookedTransformer, hook: str, d_in: int, n: int = 3):
    torch.manual_seed(0)
    layer = int(hook.split(".")[1])
    return VectorSet(
        vectors=torch.randn(n, d_in),
        names=[f"v{i}" for i in range(n)],
        hook_point=hook,
        hook_layer=layer,
        hook_head_index=None,
        prepend_bos=True,
        model_name="tiny-stories-1M",
    )


def vis_cfg(hook: str, indices: list[int], **kwargs: Any) -> VectorVisConfig:
    cfg = VectorVisConfig(
        hook_point=hook,
        vector_indices=indices,
        minibatch_size_features=len(indices),
        minibatch_size_tokens=2,
        device="cpu",
        **kwargs,
    )
    cfg.feature_centric_layout.seq_cfg = SequencesConfig(
        stack_mode="stack-all",
        buffer=None,  # type: ignore
        compute_buffer=True,
        n_quantiles=2,
        top_acts_group_size=5,
        quantile_group_size=2,
    )
    return cfg


def top_activation(vis: VectorVisData, idx: int) -> float:
    """Largest activation shown in the top-activations group (the view skips position 0)."""
    group = vis.vector_data_dict[idx].sequence_data.seq_group_data[0]
    seq = group.seq_data[0]
    return max(seq.feat_acts)


# ----------------------------------------------------------------------
# VectorSet
# ----------------------------------------------------------------------
def test_vector_set_encode_subset_and_weights():
    vs = VectorSet(
        vectors=torch.randn(4, 8),
        names=[],
        hook_point="blocks.0.hook_resid_post",
        hook_layer=0,
        hook_head_index=None,
        prepend_bos=True,
    )
    acts = torch.randn(2, 5, 8)
    out = vs.encode_subset(acts, [1, 3])
    assert out.shape == (2, 5, 2)
    torch.testing.assert_close(out, acts @ vs.vectors[[1, 3]].T)
    torch.testing.assert_close(vs.encode(acts)[..., [1, 3]], out)
    assert vs.W_enc.shape == (8, 4)
    assert vs.W_dec.shape == (4, 8)
    assert vs.default_feature_indices() == [0, 1, 2, 3]


def test_vector_set_json_roundtrip_and_shim(tmp_path: Path):
    from sae_dashboard.neuronpedia.vector_set import VectorSet as ShimVectorSet

    assert ShimVectorSet is VectorSet
    raw = tmp_path / "raw.json"
    raw.write_text(json.dumps({"vectors": [[1.0, 2.0], [3.0, 4.0]]}))
    a = VectorSet.from_json(raw, d_model=2, hook_point="blocks.0.hook_resid_pre", hook_layer=0, model_name="m")  # fmt: skip
    b = VectorSet.load_vector_json(raw, d_model=2, hook_point="blocks.0.hook_resid_pre", hook_layer=0, model_name="m")  # fmt: skip
    torch.testing.assert_close(a.vectors, b.vectors)
    assert a.names == ["vector_0", "vector_1"]

    saved = tmp_path / "set.json"
    a.save(saved)
    c = VectorSet.load(saved)
    torch.testing.assert_close(c.vectors, a.vectors)
    assert c.cfg.hook_name == "blocks.0.hook_resid_pre"


# ----------------------------------------------------------------------
# hook directions
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    "hook,kind",
    [
        ("blocks.3.hook_resid_pre", "resid"),
        ("blocks.3.hook_resid_post", "resid"),
        ("blocks.3.hook_mlp_out", "resid"),
        ("blocks.3.hook_attn_out", "resid"),
        ("blocks.3.ln2.hook_normalized", "resid"),
        ("blocks.3.mlp.hook_post", "mlp_post"),
        ("blocks.3.mlp.hook_pre", "mlp_pre"),
        ("blocks.3.mlp.hook_pre_linear", "mlp_pre"),
        ("blocks.3.attn.hook_z", "attn_z"),
        ("blocks.3.attn.hook_q", "other"),
        ("blocks.3.hook_attn_in", "other"),
    ],
)
def test_hook_kind(hook: str, kind: str):
    assert hook_kind(hook) == kind


def test_directions_to_resid(model: HookedTransformer):
    cfg = model.cfg
    v_resid = torch.randn(2, cfg.d_model)
    assert directions_to_resid(v_resid, "blocks.1.hook_resid_post", model) is v_resid

    v_mlp = torch.randn(2, cfg.d_mlp)  # type: ignore[arg-type]
    out = directions_to_resid(v_mlp, "blocks.1.mlp.hook_post", model)
    assert out is not None
    torch.testing.assert_close(out, v_mlp @ model.W_out[1])
    assert directions_to_resid(v_mlp, "blocks.1.mlp.hook_pre", model) is None

    v_z = torch.randn(2, cfg.n_heads * cfg.d_head)
    out_z = directions_to_resid(v_z, "blocks.1.attn.hook_z", model)
    assert out_z is not None
    torch.testing.assert_close(out_z, v_z @ model.W_O[1].flatten(0, 1))

    assert directions_to_resid(v_resid, "blocks.1.attn.hook_q", model) is None

    class NoWeights:
        W_out = None
        W_O = None

    assert directions_to_resid(v_mlp, "blocks.1.mlp.hook_post", NoWeights()) is None


def test_units_to_resid_and_expected_width(model: HookedTransformer):
    rows = units_to_resid([0, 7], "blocks.2.mlp.hook_post", model)
    assert rows is not None
    torch.testing.assert_close(rows, model.W_out[2][[0, 7]])
    one_hot = units_to_resid([3], "blocks.2.hook_resid_post", model)
    assert one_hot is not None and one_hot[0, 3] == 1 and one_hot.sum() == 1
    assert expected_hook_width("blocks.0.mlp.hook_post", model) == model.cfg.d_mlp
    assert (
        expected_hook_width("blocks.0.attn.hook_z", model)
        == model.cfg.n_heads * model.cfg.d_head
    )


# ----------------------------------------------------------------------
# NeuronSet
# ----------------------------------------------------------------------
def test_neuron_set_encode_subset_and_sign(model: HookedTransformer):
    acts = torch.randn(2, 3, 16)
    ns = NeuronSet("blocks.1.mlp.hook_post", neuron_indices=None, d_in=16)
    assert ns.default_feature_indices() == list(range(16))
    torch.testing.assert_close(ns.encode_subset(acts, [2, 9]), acts[..., [2, 9]])
    neg = NeuronSet("blocks.1.mlp.hook_post", [2], d_in=16, activation_sign=-1)
    torch.testing.assert_close(neg.encode_subset(acts, [2]), -acts[..., [2]])
    assert neg.input_directions([2]) is None

    pos_dirs = NeuronSet("blocks.1.mlp.hook_post", None, d_in=256).output_directions(
        [4], model
    )
    neg_dirs = NeuronSet(
        "blocks.1.mlp.hook_post", None, d_in=256, activation_sign=-1
    ).output_directions([4], model)
    assert pos_dirs is not None and neg_dirs is not None
    torch.testing.assert_close(pos_dirs, model.W_out[1][[4]])
    torch.testing.assert_close(neg_dirs, -pos_dirs)


def test_neuron_set_validates_indices():
    with pytest.raises(ValueError, match="out of range"):
        NeuronSet("blocks.0.mlp.hook_post", [0, 16], d_in=16)
    with pytest.raises(ValueError, match="activation_sign"):
        NeuronSet("blocks.0.mlp.hook_post", None, d_in=16, activation_sign=2)


# ----------------------------------------------------------------------
# End to end through VectorVisRunner
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    "hook,width_attr",
    [("blocks.1.hook_resid_post", "d_model"), ("blocks.1.mlp.hook_post", "d_mlp")],
)
def test_vector_runner_any_hook(
    model: HookedTransformer,
    tokens: Int[Tensor, "batch seq"],
    hook: str,
    width_attr: str,
):
    d_in = getattr(model.cfg, width_attr)
    vs = make_vector_set(model, hook, d_in)
    vis = VectorVisRunner(vis_cfg(hook, [0, 1, 2])).run(vs, model, tokens)
    assert set(vis.vector_data_dict) == {0, 1, 2}

    _, cache = model.run_with_cache(tokens, names_filter=hook)
    expected = cache[hook] @ vs.vectors.T
    for i in range(3):
        data = vis.vector_data_dict[i]
        assert len(data.logits_table_data.top_logits) > 0
        assert top_activation(vis, i) == pytest.approx(
            expected[:, 1:, i].max().item(), abs=1e-3
        )

    # logits use the mapped output direction (W_out for hook_post)
    resid_dir = directions_to_resid(vs.vectors[[0]], hook, model)
    assert resid_dir is not None
    top_tok = int((resid_dir @ model.W_U)[0].argmax())
    assert vis.vector_data_dict[0].logits_table_data.top_token_ids[0] == top_tok


def test_vector_runner_width_mismatch(
    model: HookedTransformer, tokens: Int[Tensor, "batch seq"]
):
    vs = make_vector_set(model, "blocks.1.mlp.hook_post", model.cfg.d_model)
    with pytest.raises(ValueError, match="Width mismatch"):
        VectorVisRunner(vis_cfg("blocks.1.mlp.hook_post", [0])).run(vs, model, tokens)


def test_vector_runner_no_logits_for_unprojectable_hook(
    model: HookedTransformer, tokens: Int[Tensor, "batch seq"]
):
    hook = "blocks.1.mlp.hook_pre"
    vs = make_vector_set(model, hook, model.cfg.d_mlp)  # type: ignore[arg-type]
    vis = VectorVisRunner(vis_cfg(hook, [0, 1])).run(vs, model, tokens)
    for i in (0, 1):
        assert vis.vector_data_dict[i].logits_table_data.top_logits == []
        assert len(vis.vector_data_dict[i].sequence_data.seq_group_data) > 0


def test_vector_dfa(model: HookedTransformer, tokens: Int[Tensor, "batch seq"]):
    hook = "blocks.1.attn.hook_z"
    vs = make_vector_set(model, hook, model.cfg.n_heads * model.cfg.d_head)
    vis = VectorVisRunner(vis_cfg(hook, [0, 1], use_dfa=True)).run(vs, model, tokens)
    for i in (0, 1):
        data = vis.vector_data_dict[i]
        assert data.dfa_data is not None
        assert set(data.dfa_data) == {0, 1}  # one entry per prompt
        entry = data.dfa_data[0]
        assert len(entry["dfaValues"]) == tokens.shape[1]
        assert data.decoder_weights_data is not None
        assert len(data.decoder_weights_data.allocation_by_head) == model.cfg.n_heads
        assert sum(data.decoder_weights_data.allocation_by_head) == pytest.approx(1.0)
        assert len(data.logits_table_data.top_logits) > 0

    # DFA target = position of the max activation in each prompt
    _, cache = model.run_with_cache(tokens, names_filter=hook)
    acts = cache[hook].flatten(-2, -1) @ vs.vectors.T
    dfa_data = vis.vector_data_dict[0].dfa_data
    assert dfa_data is not None
    assert dfa_data[1]["dfaTargetIndex"] == int(acts[1, :, 0].argmax())


def test_vector_dfa_requires_hook_z(
    model: HookedTransformer, tokens: Int[Tensor, "batch seq"]
):
    hook = "blocks.1.hook_resid_post"
    vs = make_vector_set(model, hook, model.cfg.d_model)
    with pytest.raises(ValueError, match="hook_z"):
        VectorVisRunner(vis_cfg(hook, [0], use_dfa=True)).run(vs, model, tokens)


def test_neuron_mode_end_to_end(
    model: HookedTransformer, tokens: Int[Tensor, "batch seq"]
):
    hook = "blocks.1.mlp.hook_post"
    indices = [0, 5, 7]
    ns = NeuronSet(hook, indices, d_in=model.cfg.d_mlp)  # type: ignore[arg-type]
    vis = VectorVisRunner(vis_cfg(hook, indices)).run(ns, model, tokens)
    assert set(vis.vector_data_dict) == set(indices)

    _, cache = model.run_with_cache(tokens, names_filter=hook)
    for idx in indices:
        data = vis.vector_data_dict[idx]
        assert top_activation(vis, idx) == pytest.approx(
            cache[hook][:, 1:, idx].max().item(), abs=1e-3
        )
        assert data.feature_tables_data.neuron_alignment_indices == [idx]
        top_tok = int((model.W_out[1][idx] @ model.W_U).argmax())
        assert data.logits_table_data.top_token_ids[0] == top_tok


class WrapperWithoutWeights:
    """A minimal non-TransformerLens wrapper: forward() only, no W_U / W_out."""

    def __init__(self, model: HookedTransformer, hook: str):
        self._inner = TransformerLensWrapper(
            model,  # type: ignore[arg-type]
            ActivationConfig(primary_hook_point=hook, auxiliary_hook_points=[]),
        )
        self.activation_config = self._inner.activation_config

    def forward(self, tokens: Tensor, return_logits: bool = True) -> Dict[str, Tensor]:
        return self._inner.forward(tokens, return_logits=return_logits)


def test_neuron_mode_with_generic_wrapper(
    model: HookedTransformer, tokens: Int[Tensor, "batch seq"]
):
    hook = "blocks.2.mlp.hook_post"
    wrapper = WrapperWithoutWeights(model, hook)
    ns = NeuronSet(hook, [1, 2], d_in=model.cfg.d_mlp)  # type: ignore[arg-type]
    vis = VectorVisRunner(vis_cfg(hook, [1, 2])).run(ns, wrapper, tokens)
    for idx in (1, 2):
        assert vis.vector_data_dict[idx].logits_table_data.top_logits == []
        assert len(vis.vector_data_dict[idx].sequence_data.seq_group_data) > 0


def test_negative_sign_gives_most_negative(
    model: HookedTransformer, tokens: Int[Tensor, "batch seq"]
):
    hook = "blocks.1.mlp.hook_pre"
    ns = NeuronSet(hook, [3], d_in=model.cfg.d_mlp, activation_sign=-1)  # type: ignore[arg-type]
    vis = VectorVisRunner(vis_cfg(hook, [3])).run(ns, model, tokens)
    _, cache = model.run_with_cache(tokens, names_filter=hook)
    assert top_activation(vis, 3) == pytest.approx(
        -cache[hook][:, 1:, 3].min().item(), abs=1e-3
    )
    # hook_pre uses the W_out row as an approximate output direction (negated here)
    top_tok = int((-model.W_out[1][3] @ model.W_U).argmax())
    assert vis.vector_data_dict[3].logits_table_data.top_token_ids[0] == top_tok


# ----------------------------------------------------------------------
# Converter + neuron runner
# ----------------------------------------------------------------------
def test_converter_outputs_for_vectors_and_neurons(
    model: HookedTransformer, tokens: Int[Tensor, "batch seq"]
):
    vocab = {i: f"t{i}" for i in range(model.cfg.d_vocab)}
    hook = "blocks.1.mlp.hook_post"
    ns = NeuronSet(hook, [4, 9], d_in=model.cfg.d_mlp)  # type: ignore[arg-type]
    vis = VectorVisRunner(vis_cfg(hook, [4, 9])).run(ns, model, tokens)
    ncfg = NeuronpediaNeuronRunnerConfig(outputs_dir="unused", model_id="m", layer=1)
    batch = json.loads(NeuronpediaConverter.convert_to_np_json(model, vis, ncfg, vocab))
    assert batch["sae_set"] == "neurons"
    assert batch["layer"] == 1
    assert [f["feature_index"] for f in batch["features"]] == [4, 9]
    for f in batch["features"]:
        assert len(f["activations"]) > 0
        assert len(f["pos_str"]) > 0

    vs = make_vector_set(model, hook, model.cfg.d_mlp)  # type: ignore[arg-type]
    vvis = VectorVisRunner(vis_cfg(hook, [0, 1])).run(vs, model, tokens)
    vcfg = NeuronpediaVectorRunnerConfig(outputs_dir="unused", model_id="m", layer=1)
    vbatch = json.loads(
        NeuronpediaConverter.convert_to_np_json(model, vvis, vcfg, vocab, vs.vectors)
    )
    assert vbatch["sae_set"] == "vector_set"
    assert len(vbatch["features"][0]["vector"]) == model.cfg.d_mlp


def test_neuron_runner_writes_batches_per_layer(
    model: HookedTransformer, tokens: Int[Tensor, "batch seq"], tmp_path: Path
):
    cfg = NeuronpediaNeuronRunnerConfig(
        outputs_dir=str(tmp_path),
        model_name="tiny-stories-1M",
        layers=[0, 1],
        neuron_start=0,
        neuron_end=10,
        n_neurons_at_a_time=4,
        n_prompts_in_forward_pass=2,
        n_quantiles=2,
        top_acts_group_size=5,
        quantile_group_size=2,
        neuron_device="cpu",
        model_device="cpu",
        activation_sign=-1,
    )
    runner = NeuronpediaNeuronRunner(cfg, model=model, tokens=tokens)
    out_dirs = runner.run()
    assert set(out_dirs) == {0, 1}
    for layer, out_dir in out_dirs.items():
        assert out_dir.endswith(f"tiny-stories-1M_blocks.{layer}.mlp.hook_post_neg")
        files = sorted(Path(out_dir).glob("batch-*.json"))
        assert [f.name for f in files] == [
            "batch-0.json",
            "batch-1.json",
            "batch-2.json",
        ]
        indices = []
        for f in files:
            batch = json.loads(f.read_text())
            assert batch["layer"] == layer
            indices += [feat["feature_index"] for feat in batch["features"]]
        assert sorted(indices) == list(range(10))


def test_parse_int_ranges():
    assert parse_int_ranges("0-3,6, 8-9") == [0, 1, 2, 3, 6, 8, 9]
    assert parse_int_ranges("5") == [5]


class FakeTokenStore:
    """Stands in for ActivationsStore: yields fixed token batches."""

    def __init__(self, batches: list[Tensor], context_size: int):
        self._batches = iter(batches)
        self.context_size = context_size
        self.store_batch_size_prompts = batches[0].shape[0]

    def get_batch_tokens(self) -> Tensor:
        return next(self._batches)


def test_generate_unique_tokens_dedupes_and_prepends_template():
    from sae_dashboard.neuronpedia.dashboard_runner_utils import generate_unique_tokens

    bos = 50
    batch1 = torch.tensor([[bos, 1, 2, 3], [bos, 1, 2, 3]])  # duplicate rows
    batch2 = torch.tensor([[bos, 4, 5, 6], [bos, 7, 8, 9]])
    store = FakeTokenStore([batch1, batch2], context_size=4)
    out = generate_unique_tokens(
        store,  # type: ignore[arg-type]
        n_prompts=3,
        shuffle=False,
        prepend_tokens=torch.tensor([90, 91]),
        replace_first_token=True,
    )
    assert out.tolist() == [[90, 91, 1, 2], [90, 91, 4, 5], [90, 91, 7, 8]]


def test_add_prefix_suffix_keeps_length(model: HookedTransformer):
    from sae_dashboard.neuronpedia.dashboard_runner_utils import (
        add_prefix_suffix_to_tokens,
    )

    tokens = torch.arange(20).reshape(2, 10)
    out = add_prefix_suffix_to_tokens(tokens, model.tokenizer, "Hi", " end")
    assert out.shape == tokens.shape
    prefix = model.tokenizer.encode("Hi")  # type: ignore[union-attr]
    assert out[0, : len(prefix)].tolist() == prefix


def test_neuron_runner_output_subdir_drops_org(
    model: HookedTransformer, tokens: Int[Tensor, "batch seq"], tmp_path: Path
):
    cfg = NeuronpediaNeuronRunnerConfig(
        outputs_dir=str(tmp_path), model_name="meta-llama/Llama-3.2-1B", layers=[3]
    )
    runner = NeuronpediaNeuronRunner(cfg, model=model, tokens=tokens)
    assert runner.output_subdir(3) == "Llama-3.2-1B_blocks.3.mlp.hook_post"
