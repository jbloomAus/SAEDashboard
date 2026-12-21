"""Unit tests for the interp-engine model backend.

Backend selection and the weight helpers are tested without interp-engine (its module is replaced
by a stub). Hook mapping and the end-to-end CPU comparison need the optional `interp-engine`
package and skip without it.
"""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from safetensors.torch import save_file

from sae_dashboard import interp_engine_wrapper as iew
from sae_dashboard.interp_engine_wrapper import (
    BackendChoice,
    HookPlan,
    UnsupportedHookError,
    load_checkpoint_out_projection,
    select_interp_engine_backend,
    to_resid_direction_ie,
)
from sae_dashboard.neuronpedia.neuronpedia_runner import resolve_model_backend
from sae_dashboard.neuronpedia.neuronpedia_runner_config import NeuronpediaRunnerConfig
from sae_dashboard.transformer_lens_wrapper import ActivationConfig

SERVED = frozenset({"resid_pre", "resid_post", "z", "mlp_act", "mlp_out_post"})


# ---------------------------------------------------------------------------
# Backend selection
# ---------------------------------------------------------------------------


def _fake_ie(monkeypatch: pytest.MonkeyPatch, selector_backend: str) -> list[Any]:
    """Replace interp_engine with a stub whose select_backend returns ``selector_backend``."""
    calls: list[Any] = []

    def select_backend(hf_model_id: str, **kwargs: Any) -> Any:
        calls.append((hf_model_id, kwargs))
        return SimpleNamespace(
            backend=selector_backend, reason=f"stub chose {selector_backend}"
        )

    stub = SimpleNamespace(
        select_backend=select_backend,
        vllm_installed=lambda: True,
        HOOK_CAPTURE_POINTS=SERVED,
    )
    monkeypatch.setattr(iew, "_ie", lambda: stub)
    return calls


def test_select_explicit_eager_needs_nothing():
    choice = select_interp_engine_backend("m", ["mlp_pre"], "eager")
    assert choice == BackendChoice("eager", "interp_engine_backend='eager' (explicit)")


def test_select_explicit_vllm():
    choice = select_interp_engine_backend(
        "m", ["resid_pre"], "vllm", vllm_available=True, served_on_vllm=SERVED
    )
    assert choice.backend == "vllm"


def test_select_explicit_vllm_refuses_eager_only_point():
    with pytest.raises(ValueError, match="mlp_pre"):
        select_interp_engine_backend(
            "m", ["mlp_pre"], "vllm", vllm_available=True, served_on_vllm=SERVED
        )


def test_select_explicit_vllm_without_vllm_installed():
    with pytest.raises(RuntimeError, match="not installed"):
        select_interp_engine_backend(
            "m", ["resid_pre"], "vllm", vllm_available=False, served_on_vllm=SERVED
        )


def test_select_auto_unresolved_qk_hook_is_eager():
    # hook_q / hook_k resolve against the eager module tree, so auto never puts them on vLLM.
    choice = select_interp_engine_backend(
        "m",
        ["blocks.2.attn.hook_q"],
        "auto",
        vllm_available=True,
        served_on_vllm=SERVED,
    )
    assert choice.backend == "eager"
    assert "blocks.2.attn.hook_q" in choice.reason


def test_select_rejects_unknown_backend():
    with pytest.raises(ValueError, match="not one of"):
        select_interp_engine_backend("m", ["resid_pre"], "tl")


def test_select_auto_without_vllm_is_eager():
    choice = select_interp_engine_backend(
        "m", ["resid_pre"], "auto", vllm_available=False, served_on_vllm=SERVED
    )
    assert choice.backend == "eager"
    assert "not installed" in choice.reason


@pytest.mark.parametrize("point", ["mlp_pre", "mlp_pre_linear", "expert_indices"])
def test_select_auto_eager_only_point_is_eager(point: str):
    choice = select_interp_engine_backend(
        "m", ["resid_pre", point], "auto", vllm_available=True, served_on_vllm=SERVED
    )
    assert choice.backend == "eager"
    assert point in choice.reason


def test_select_auto_non_cuda_device_is_eager():
    choice = select_interp_engine_backend(
        "m",
        ["resid_pre"],
        "auto",
        device="cpu",
        vllm_available=True,
        served_on_vllm=SERVED,
    )
    assert choice.backend == "eager"
    assert "not CUDA" in choice.reason


def test_select_auto_uses_vllm_when_selector_agrees(monkeypatch: pytest.MonkeyPatch):
    calls = _fake_ie(monkeypatch, "vllm")
    choice = select_interp_engine_backend("org/model", ["resid_pre", "z"], "auto")
    assert choice.backend == "vllm"
    assert "all points served" in choice.reason
    assert calls[0][0] == "org/model"
    assert calls[0][1]["vllm_available"] is True


def test_select_auto_follows_selector_to_eager(monkeypatch: pytest.MonkeyPatch):
    _fake_ie(monkeypatch, "eager")
    choice = select_interp_engine_backend("org/model", ["resid_pre"], "auto")
    assert choice.backend == "eager"
    assert "stub chose eager" in choice.reason


# ---------------------------------------------------------------------------
# Runner backend option
# ---------------------------------------------------------------------------


def _runner_cfg(**kwargs: Any) -> NeuronpediaRunnerConfig:
    return NeuronpediaRunnerConfig(sae_set="s", sae_path="p", outputs_dir="o", **kwargs)


def test_runner_backend_defaults():
    assert resolve_model_backend(_runner_cfg()) == "interp_engine"
    assert _runner_cfg().interp_engine_backend == "eager"
    assert resolve_model_backend(_runner_cfg(use_huggingface=True)) == "huggingface"
    cfg = _runner_cfg(model_backend="transformer_lens")
    assert resolve_model_backend(cfg) == "transformer_lens"


def test_runner_backend_interp_engine():
    cfg = _runner_cfg(model_backend="interp_engine")
    assert resolve_model_backend(cfg) == "interp_engine"
    assert cfg.interp_engine_backend == "eager"
    assert cfg.interp_engine_gpu_memory_utilization == 0.5


def test_runner_backend_conflicts_and_typos():
    with pytest.raises(ValueError, match="conflicts"):
        resolve_model_backend(
            _runner_cfg(use_huggingface=True, model_backend="interp_engine")
        )
    with pytest.raises(ValueError, match="not one of"):
        resolve_model_backend(_runner_cfg(model_backend="vllm"))


# ---------------------------------------------------------------------------
# Weights
# ---------------------------------------------------------------------------


def _checkpoint(tmp_path: Path, tensors: dict[str, torch.Tensor]) -> str:
    save_file(tensors, str(tmp_path / "model.safetensors"))
    return str(tmp_path)


def test_checkpoint_projection_linear_is_transposed(tmp_path: Path):
    w = torch.randn(8, 8)  # nn.Linear: [out, in]
    path = _checkpoint(
        tmp_path,
        {
            "model.layers.1.self_attn.o_proj.weight": w,
            "model.layers.11.self_attn.o_proj.weight": torch.zeros(8, 8),
        },
    )
    got = load_checkpoint_out_projection(path, 1, "attn", 8, 8, "llama")
    assert torch.equal(got, w.T)


def test_checkpoint_projection_conv1d_square_kept(tmp_path: Path):
    w = torch.randn(8, 8)  # Conv1D: [in, out]
    path = _checkpoint(tmp_path, {"h.2.attn.c_proj.weight": w})
    assert torch.equal(load_checkpoint_out_projection(path, 2, "attn", 8, 8, "gpt2"), w)


def test_checkpoint_projection_non_square_by_shape(tmp_path: Path):
    w = torch.randn(32, 8)  # GPT-2 MLP c_proj: [d_mlp, d_model]
    path = _checkpoint(tmp_path, {"h.0.mlp.c_proj.weight": w})
    assert torch.equal(load_checkpoint_out_projection(path, 0, "mlp", 32, 8, "gpt2"), w)
    w2 = torch.randn(8, 32)  # down_proj: [d_model, d_mlp]
    path2 = _checkpoint(tmp_path, {"model.layers.0.mlp.down_proj.weight": w2})
    assert torch.equal(
        load_checkpoint_out_projection(path2, 0, "mlp", 32, 8, "llama"), w2.T
    )


def test_checkpoint_projection_missing(tmp_path: Path):
    path = _checkpoint(tmp_path, {"model.embed_tokens.weight": torch.zeros(2, 2)})
    with pytest.raises(NotImplementedError, match="eager"):
        load_checkpoint_out_projection(path, 0, "attn", 2, 2, "llama")


def _stub_wrapper(point: str, head_index: int | None = None) -> Any:
    return SimpleNamespace(
        primary_plan=HookPlan("h", point, 0),
        head_index=head_index,
        cfg=SimpleNamespace(d_head=1),
        W_out=torch.full((4, 2), 1.0),
        W_O=torch.arange(6.0).reshape(3, 2),
    )


def test_to_resid_direction_ie():
    resid = torch.randn(5, 2)
    assert to_resid_direction_ie(resid, _stub_wrapper("resid_pre")) is resid
    assert to_resid_direction_ie(resid, _stub_wrapper("mlp_out_post")) is resid
    assert torch.equal(
        to_resid_direction_ie(torch.ones(5, 4), _stub_wrapper("mlp_act")),
        torch.full((5, 2), 4.0),
    )
    assert torch.equal(
        to_resid_direction_ie(torch.ones(5, 3), _stub_wrapper("z")),
        torch.tensor([6.0, 9.0]).expand(5, 2),
    )
    # one head of hook_z (d_head=1): that head's rows of W_O only
    assert torch.equal(
        to_resid_direction_ie(torch.ones(5, 1), _stub_wrapper("z", head_index=2)),
        torch.tensor([4.0, 5.0]).expand(5, 2),
    )
    with pytest.raises(NotImplementedError):
        to_resid_direction_ie(torch.ones(5, 3), _stub_wrapper("router_logits"))


# ---------------------------------------------------------------------------
# Hook mapping (needs interp-engine)
# ---------------------------------------------------------------------------


def _sandwich(flag: bool) -> Any:
    return SimpleNamespace(
        arch=SimpleNamespace(quirks=SimpleNamespace(sandwich_norms=flag))
    )


@pytest.mark.parametrize(
    "hook, point, layer",
    [
        ("blocks.8.hook_resid_pre", "resid_pre", 8),
        ("blocks.8.hook_resid_post", "resid_post", 8),
        ("blocks.3.attn.hook_z", "z", 3),
        ("blocks.3.hook_z", "z", 3),
        ("blocks.2.mlp.hook_post", "mlp_act", 2),
        ("blocks.2.mlp.hook_pre", "mlp_pre", 2),
        ("blocks.2.hook_mlp_in", "resid_mid", 2),
        ("blocks.2.mlp.hook_in", "mlp_in", 2),
        ("blocks.4.mlp.hook_out", "mlp_out", 4),
        # no module tree (vLLM, or no model): the residual contribution, which interp-engine
        # aliases to the raw output where there is no post-sublayer norm
        ("blocks.4.hook_mlp_out", "mlp_out_post", 4),
        ("blocks.4.hook_attn_out", "attn_out_post", 4),
    ],
)
def test_plan_hook(hook: str, point: str, layer: int):
    pytest.importorskip("interp_engine")
    plan = iew.plan_hook(hook)
    assert (plan.point, plan.layer, plan.normalize) == (point, layer, False)
    assert plan.address == f"{point}.{layer}"


def test_plan_hook_block_level_out_uses_module_tree():
    pytest.importorskip("interp_engine")
    assert iew.plan_hook("blocks.4.hook_mlp_out", _sandwich(False)).point == "mlp_out"
    assert (
        iew.plan_hook("blocks.4.hook_mlp_out", _sandwich(True)).point == "mlp_out_post"
    )
    assert (
        iew.plan_hook("blocks.4.hook_attn_out", _sandwich(True)).point
        == "attn_out_post"
    )


def test_plan_hook_normalized():
    pytest.importorskip("interp_engine")
    plan = iew.plan_hook("blocks.19.ln2.hook_normalized")
    assert (plan.point, plan.layer, plan.normalize) == ("resid_mid", 19, True)
    plan = iew.plan_hook("blocks.3.ln1.hook_normalized")
    assert (plan.point, plan.layer, plan.normalize) == ("resid_pre", 3, True)


def test_plan_hook_qk_needs_the_module_tree():
    pytest.importorskip("interp_engine")
    for hook in ("blocks.2.attn.hook_q", "blocks.2.attn.hook_k"):
        plan = iew.plan_hook(
            hook
        )  # before load: unresolved, decided on the loaded model
        assert (plan.point, plan.layer, plan.module_path) == (None, 2, None)
        assert plan.selection_point == hook
        with pytest.raises(UnsupportedHookError):
            plan.address
        with pytest.raises(UnsupportedHookError, match="eager"):
            iew.plan_hook(
                hook, SimpleNamespace()
            )  # a loaded model with no module tree (vLLM)


@pytest.mark.parametrize("hook", ["blocks.2.hook_attn_in", "embed.hook_embed", "foo"])
def test_plan_hook_unsupported(hook: str):
    pytest.importorskip("interp_engine")
    with pytest.raises(UnsupportedHookError):
        iew.plan_hook(hook)


# ---------------------------------------------------------------------------
# End to end on CPU (needs interp-engine): TransformerLens vs interp-engine eager
# ---------------------------------------------------------------------------

# (TransformerLens name, HuggingFace id). GPT-2 covers hook_z / DFA; TinyStories (GPT-Neo) covers
# a module tree interp-engine cannot resolve W_O on, and a LayerNorm model.
GPT2 = ("gpt2", "openai-community/gpt2")
TINY = ("tiny-stories-1M", "roneneldan/TinyStories-1M")


def _tl(name: str) -> Any:
    """TransformerLens with no weight processing, as the runner loads it (conftest's `model`
    folds and centers weights, which changes the residual stream and W_U)."""
    from transformer_lens import HookedTransformer

    tl = HookedTransformer.from_pretrained_no_processing(name, device="cpu")
    tl.eval()
    return tl


def _ie_eager(hf_id: str) -> Any:
    ie = pytest.importorskip("interp_engine")
    model = ie.load_model(hf_id, backend="eager", device="cpu", dtype="float32")
    ie.sync_model(model).warmup()
    return model


@pytest.fixture(scope="module")
def gpt2_pair() -> tuple[Any, Any]:
    pytest.importorskip("interp_engine")
    return _tl(GPT2[0]), _ie_eager(GPT2[1])


@pytest.fixture(scope="module")
def tiny_pair() -> tuple[Any, Any]:
    pytest.importorskip("interp_engine")
    return _tl(TINY[0]), _ie_eager(TINY[1])


@pytest.fixture(scope="module")
def gpt2_tokens(gpt2_pair: tuple[Any, Any]) -> torch.Tensor:
    texts = [
        "But what about second breakfast? " * 4,
        "Nothing is cheesier than cheese. " * 4,
        "The quick brown fox jumps over the lazy dog. " * 3,
        "In 1492, Columbus sailed the ocean blue, or so the rhyme goes. " * 2,
        "def add(a, b):\n    return a + b\n\nprint(add(2, 3))\n" * 2,
        "Photosynthesis converts light energy into chemical energy in plants. " * 2,
        "She sells sea shells by the sea shore, and the shells are surely sea shells. ",
        "To be, or not to be, that is the question: whether 'tis nobler in the mind. ",
    ]
    return gpt2_pair[0].to_tokens(texts)[:, :24]


def _acfg(hook: str, aux: list[str] | None = None) -> Any:
    from sae_dashboard.transformer_lens_wrapper import ActivationConfig

    return ActivationConfig(primary_hook_point=hook, auxiliary_hook_points=aux or [])


@pytest.mark.parametrize(
    "hook",
    [
        "blocks.2.hook_resid_pre",
        "blocks.2.hook_resid_post",
        "blocks.1.attn.hook_z",
        "blocks.1.mlp.hook_post",
        "blocks.1.hook_mlp_out",
        "blocks.1.hook_attn_out",
    ],
)
def test_eager_wrapper_matches_transformer_lens(
    gpt2_pair: tuple[Any, Any], gpt2_tokens: torch.Tensor, hook: str
):
    from sae_dashboard.transformer_lens_wrapper import TransformerLensWrapper

    tl, ie_model = gpt2_pair
    ref = TransformerLensWrapper(tl, _acfg(hook))(gpt2_tokens, return_logits=False)[
        hook
    ]
    got = iew.InterpEngineWrapper(ie_model, _acfg(hook))(gpt2_tokens)[hook]
    assert got.shape == ref.shape
    torch.testing.assert_close(got, ref, atol=1e-3, rtol=1e-4)


def test_eager_wrapper_weights_match_transformer_lens(gpt2_pair: tuple[Any, Any]):
    tl, ie_model = gpt2_pair
    w = iew.InterpEngineWrapper(ie_model, _acfg("blocks.1.attn.hook_z"))
    assert w.backend == "eager"
    assert (w.cfg.n_heads, w.cfg.d_head, w.cfg.d_vocab, w.cfg.n_key_value_heads) == (
        tl.cfg.n_heads,
        tl.cfg.d_head,
        tl.cfg.d_vocab,
        None,
    )
    torch.testing.assert_close(w.W_U, tl.W_U)
    torch.testing.assert_close(w.W_O, tl.W_O[1].flatten(0, 1))
    w_mlp = iew.InterpEngineWrapper(ie_model, _acfg("blocks.1.mlp.hook_post"))
    torch.testing.assert_close(w_mlp.W_out, tl.W_out[1])


def test_eager_weights_found_by_name_when_engine_cannot_resolve(
    tiny_pair: tuple[Any, Any],
):
    # interp-engine does not resolve GPT-Neo's nested attn.attention.out_proj; the wrapper finds
    # it by name.
    tl, ie_model = tiny_pair
    w = iew.InterpEngineWrapper(ie_model, _acfg("blocks.1.hook_resid_pre"))
    torch.testing.assert_close(w.out_projection("attn"), tl.W_O[1].flatten(0, 1))
    torch.testing.assert_close(w.out_projection("mlp"), tl.W_out[1])


def test_eager_dfa_inputs_match_transformer_lens(
    gpt2_pair: tuple[Any, Any], gpt2_tokens: torch.Tensor
):
    from sae_dashboard.transformer_lens_wrapper import TransformerLensWrapper

    tl, ie_model = gpt2_pair
    cfg = _acfg(
        "blocks.1.attn.hook_z", ["blocks.1.attn.hook_v", "blocks.1.attn.hook_pattern"]
    )
    ref = TransformerLensWrapper(tl, cfg)(gpt2_tokens, return_logits=False)
    got = iew.InterpEngineWrapper(ie_model, cfg)(gpt2_tokens)
    for key in cfg.auxiliary_hook_points:
        torch.testing.assert_close(got[key], ref[key], atol=1e-4, rtol=1e-4)


def test_eager_wrapper_rejects_non_dfa_aux_hooks(gpt2_pair: tuple[Any, Any]):
    with pytest.raises(UnsupportedHookError, match="Auxiliary"):
        iew.InterpEngineWrapper(
            gpt2_pair[1], _acfg("blocks.1.hook_resid_pre", ["blocks.1.hook_resid_post"])
        )


def test_layernorm_hook_normalized_is_refused(gpt2_pair: tuple[Any, Any]):
    # GPT-2 uses LayerNorm; only RMSNorm's hook_normalized is reproduced.
    with pytest.raises(UnsupportedHookError, match="RMS norms"):
        iew.InterpEngineWrapper(gpt2_pair[1], _acfg("blocks.1.ln2.hook_normalized"))


def test_fused_qkv_hook_q_is_refused(gpt2_pair: tuple[Any, Any]):
    # GPT-2 packs q/k/v into one c_attn: no module outputs the query alone.
    with pytest.raises(UnsupportedHookError, match="fused"):
        iew.InterpEngineWrapper(gpt2_pair[1], _acfg("blocks.1.attn.hook_q"))


@pytest.mark.parametrize("hook", ["blocks.1.attn.hook_z", "blocks.1.attn.hook_v"])
def test_eager_head_index_matches_transformer_lens(
    gpt2_pair: tuple[Any, Any], gpt2_tokens: torch.Tensor, hook: str
):
    tl, ie_model = gpt2_pair
    _, cache = tl.run_with_cache(gpt2_tokens, names_filter=[hook])
    got = iew.InterpEngineWrapper(ie_model, _acfg(hook), head_index=5)(gpt2_tokens)[
        hook
    ]
    torch.testing.assert_close(got, cache[hook][:, :, 5], atol=1e-4, rtol=1e-4)
    with pytest.raises(UnsupportedHookError, match="out of range"):
        iew.InterpEngineWrapper(ie_model, _acfg(hook), head_index=12)


def test_head_index_refuses_pattern_and_dfa(gpt2_pair: tuple[Any, Any]):
    ie_model = gpt2_pair[1]
    with pytest.raises(UnsupportedHookError):
        iew.InterpEngineWrapper(
            ie_model, _acfg("blocks.1.hook_resid_pre"), head_index=0
        )
    with pytest.raises(UnsupportedHookError, match="single-head"):
        iew.InterpEngineWrapper(
            ie_model,
            _acfg(
                "blocks.1.attn.hook_z",
                ["blocks.1.attn.hook_v", "blocks.1.attn.hook_pattern"],
            ),
            head_index=0,
        )


def test_sae_hook_head_index():
    assert iew.sae_hook_head_index(SimpleNamespace(cfg=SimpleNamespace())) is None
    meta = {"hook_head_index": 3}
    assert (
        iew.sae_hook_head_index(SimpleNamespace(cfg=SimpleNamespace(metadata=meta)))
        == 3
    )
    assert (
        iew.sae_hook_head_index(
            SimpleNamespace(
                cfg=SimpleNamespace(metadata=SimpleNamespace(hook_head_index=1))
            )
        )
        == 1
    )


# Qwen2.5: RMSNorm, separate q/k/v projections, no QK-norm, GQA (14 query / 2 KV heads).
# TransformerLens 2.x cannot load it next to transformers 5 (interp-engine checked these readings
# against TransformerLens 3.7), so the reference is built by hand from the HF modules: hook_q/k are
# the projections' outputs, before RoPE; hook_normalized is the norm's input over its own RMS.
QWEN = "Qwen/Qwen2.5-0.5B"


@pytest.fixture(scope="module")
def qwen() -> Any:
    pytest.importorskip("interp_engine")
    return _ie_eager(QWEN)


def _qwen_reference(model: Any, tokens: torch.Tensor, hook: str) -> torch.Tensor:
    layer = model.hf_model.model.layers[3]
    module, take = {
        "blocks.3.attn.hook_q": (layer.self_attn.q_proj, "out"),
        "blocks.3.attn.hook_k": (layer.self_attn.k_proj, "out"),
        "blocks.3.ln1.hook_normalized": (layer.input_layernorm, "in"),
        "blocks.3.ln2.hook_normalized": (layer.post_attention_layernorm, "in"),
    }[hook]
    seen: dict[str, torch.Tensor] = {}
    handle = module.register_forward_hook(
        lambda _m, args, out: seen.update(
            t=(out if take == "out" else args[0]).detach()
        )
    )
    try:
        with torch.no_grad():
            model.hf_model(tokens)
    finally:
        handle.remove()
    t = seen["t"].float()
    if take == "in":
        eps = model.hf_model.config.rms_norm_eps
        t = t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + eps)
    return t


@pytest.mark.parametrize(
    "hook, head_index",
    [
        ("blocks.3.attn.hook_q", None),
        ("blocks.3.attn.hook_k", None),
        ("blocks.3.attn.hook_q", 7),
        ("blocks.3.attn.hook_k", 1),
        ("blocks.3.ln1.hook_normalized", None),
        ("blocks.3.ln2.hook_normalized", None),
    ],
)
def test_qwen_hooks_match_reference(qwen: Any, hook: str, head_index: int | None):
    tokens = qwen.tokenizer(
        ["The quick brown fox jumps over the lazy dog."] * 2, return_tensors="pt"
    ).input_ids[:, :10]
    ref = _qwen_reference(qwen, tokens, hook)
    if head_index is not None:
        ref = ref.reshape(*ref.shape[:-1], -1, 64)[:, :, head_index]
    wrapper = iew.InterpEngineWrapper(qwen, _acfg(hook), head_index=head_index)
    if hook.endswith(("hook_q", "hook_k")):
        assert (
            wrapper.primary_plan.module_path is not None
        )  # no QK-norm: the projection by path
    got = wrapper(tokens)[hook]
    assert got.shape == ref.shape
    torch.testing.assert_close(got, ref, atol=1e-4, rtol=1e-3)


def _sae(d_in: int, d_sae: int) -> Any:
    from sae_lens.saes import StandardSAE, StandardSAEConfig

    torch.manual_seed(0)
    sae = StandardSAE(
        StandardSAEConfig(
            d_in=d_in,
            d_sae=d_sae,
            dtype="float32",
            device="cpu",
            normalize_activations="none",
        )
    )
    with torch.no_grad():
        sae.W_enc.copy_(torch.randn(d_in, d_sae) / d_in**0.5)
        sae.W_dec.copy_(torch.randn(d_sae, d_in) / d_in**0.5)
        sae.b_enc.fill_(-0.5)
    return sae


@pytest.mark.parametrize(
    "hook, d_in, use_dfa",
    [
        ("blocks.2.hook_resid_pre", 768, False),
        ("blocks.1.attn.hook_z", 768, True),
        ("blocks.1.mlp.hook_post", 3072, False),
    ],
)
def test_sae_vis_runner_eager_matches_transformer_lens(
    gpt2_pair: tuple[Any, Any],
    gpt2_tokens: torch.Tensor,
    hook: str,
    d_in: int,
    use_dfa: bool,
):
    from sae_dashboard.sae_vis_data import SaeVisConfig
    from sae_dashboard.sae_vis_runner import SaeVisRunner

    tl, ie_model = gpt2_pair

    def run(use_ie: bool) -> dict[int, Any]:
        sae = _sae(d_in, 8)
        if "hook_z" in hook:
            sae.cfg.metadata.hook_name = hook
        cfg = SaeVisConfig(
            hook_point=hook,
            features=list(range(8)),
            minibatch_size_features=8,
            minibatch_size_tokens=4,
            device="cpu",
            dtype="float32",
            use_dfa=use_dfa,
            use_interp_engine=use_ie,
        )
        data = SaeVisRunner(cfg).run(
            encoder=sae, model=ie_model if use_ie else tl, tokens=gpt2_tokens
        )
        out: dict[int, Any] = {}
        for i, fd in data.feature_data_dict.items():
            dfa = fd.dfa_data or {}
            out[i] = (
                fd.logits_table_data.top_token_ids,
                fd.logits_table_data.bottom_token_ids,
                torch.tensor(fd.logits_table_data.top_logits),
                torch.tensor(
                    [v["dfaMaxValue"] for _, v in sorted(dfa.items())] or [0.0]
                ),
                fd.decoder_weights_data.allocation_by_head if use_dfa else None,  # type: ignore
            )
        return out

    got, ref = run(True), run(False)
    assert got.keys() == ref.keys()
    for i in ref:
        assert got[i][0] == ref[i][0] and got[i][1] == ref[i][1]
        torch.testing.assert_close(got[i][2], ref[i][2], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(got[i][3], ref[i][3], atol=1e-3, rtol=1e-3)
        assert got[i][4] == ref[i][4]


def _logit_tables(
    model: Any, use_ie: bool, hook: str = "blocks.2.hook_resid_pre"
) -> dict[int, Any]:
    from sae_dashboard.sae_vis_data import SaeVisConfig
    from sae_dashboard.sae_vis_runner import SaeVisRunner

    tokens = torch.tensor(
        [[50256] + [464, 2068, 7586, 21831, 18045, 625, 262, 16931, 3290, 13] * 3]
    )
    cfg = SaeVisConfig(
        hook_point=hook,
        features=list(range(8)),
        minibatch_size_features=8,
        minibatch_size_tokens=4,
        device="cpu",
        dtype="float32",
        use_interp_engine=use_ie,
    )
    data = SaeVisRunner(cfg).run(encoder=_sae(768, 8), model=model, tokens=tokens)
    return {
        i: (
            fd.logits_table_data.top_token_ids,
            fd.logits_table_data.bottom_token_ids,
            torch.tensor(fd.logits_table_data.top_logits),
            torch.tensor(fd.logits_table_data.bottom_logits),
        )
        for i, fd in data.feature_data_dict.items()
    }


def _assert_same_logit_tables(got: dict[int, Any], ref: dict[int, Any]) -> None:
    assert got.keys() == ref.keys()
    for i in ref:
        assert got[i][0] == ref[i][0] and got[i][1] == ref[i][1]
        torch.testing.assert_close(got[i][2], ref[i][2], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(got[i][3], ref[i][3], atol=1e-4, rtol=1e-4)


def test_eager_logit_tables_fold_through_interp_engine(gpt2_pair: tuple[Any, Any]):
    """The eager wrapper takes its fold from interp-engine's final_norm_fold, not a module search,
    and it is the fold TransformerLens' ln_final gives."""
    from sae_dashboard.interp_engine_wrapper import InterpEngineWrapper

    tl, ie_model = gpt2_pair
    wrapper = InterpEngineWrapper(
        ie_model, ActivationConfig("blocks.2.hook_resid_pre", [])
    )
    fold = wrapper.final_norm_fold()
    assert fold is not None and fold.centers
    assert torch.equal(fold.scale, tl.ln_final.w.detach().float())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the vLLM backend needs CUDA")
def test_sae_vis_runner_vllm_logit_tables_match_transformer_lens(
    gpt2_pair: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch
):
    """vLLM's final norm is in its worker; the logit tables must fold it all the same."""
    # Earlier tests in this process may have touched CUDA, and a forked engine cannot reuse it.
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    ie = pytest.importorskip("interp_engine")
    pytest.importorskip("vllm")
    tl, _ = gpt2_pair
    model = ie.load_model(
        GPT2[1],
        backend="vllm",
        dtype="float32",
        max_model_len=256,
        gpu_memory_utilization=0.2,
    )
    try:
        ie.sync_model(model).warmup()
        got = _logit_tables(model, use_ie=True)
    finally:
        ie.sync_model(model).runner.run(model.shutdown(), what="shutdown()")
    _assert_same_logit_tables(got, _logit_tables(tl, use_ie=False))


def test_eager_wrapper_stops_after_the_hook_point(
    gpt2_pair: tuple[Any, Any], gpt2_tokens: torch.Tensor
):
    """Only the hook point is read, so the forward ends there: the later blocks and the LM head
    never run, and the activations are the full pass's bit for bit."""
    ie = pytest.importorskip("interp_engine")
    _, ie_model = gpt2_pair
    hook = "blocks.2.hook_resid_post"
    hf = ie_model.hf_model
    calls = {"later": 0, "head": 0}
    handles = [
        block.register_forward_hook(
            lambda *_: calls.__setitem__("later", calls["later"] + 1)
        )
        for block in hf.transformer.h[3:]
    ]
    handles.append(
        hf.lm_head.register_forward_hook(
            lambda *_: calls.__setitem__("head", calls["head"] + 1)
        )
    )
    try:
        got = iew.InterpEngineWrapper(ie_model, _acfg(hook))(gpt2_tokens)[hook]
    finally:
        for handle in handles:
            handle.remove()
    assert calls == {"later": 0, "head": 0}
    full = ie.capture(ie_model, gpt2_tokens, [("resid_post", 2)])[("resid_post", 2)]
    assert torch.equal(got, full.to(got.dtype))
