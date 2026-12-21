"""One meaning per MLP-input hook name, on every backend.

``blocks.N.hook_mlp_in`` is TransformerLens' block-level hook: ``resid_mid``, the residual stream
*before* the MLP's norm. ``blocks.N.mlp.hook_in`` is the MLP's own input, *after* that norm
(interp-engine's ``mlp_in``).
"""

from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

from sae_dashboard.hook_directions import hook_kind
from sae_dashboard.hook_utils import (
    UnservableHookError,
    resolve_hook_module,
    transformer_lens_to_hf_hook,
)
from sae_dashboard.huggingface_model_wrapper import (
    HFActivationConfig,
    HuggingFaceModelWrapper,
)


def _layer(*names: str) -> SimpleNamespace:
    return SimpleNamespace(**{n: nn.Identity() for n in names})


@pytest.mark.parametrize(
    "names, expected",
    [
        (
            ("post_attention_layernorm", "mlp"),
            "post_attention_layernorm",
        ),  # Llama, Qwen
        (
            (  # Gemma-2/3: sandwich norms; post_attention_layernorm normalizes attn's output
                "post_attention_layernorm",
                "pre_feedforward_layernorm",
                "post_feedforward_layernorm",
                "mlp",
            ),
            "pre_feedforward_layernorm",
        ),
        (  # OLMo-2/3: no pre-MLP norm, so the MLP reads resid_mid itself
            ("post_attention_layernorm", "post_feedforward_layernorm", "mlp"),
            "mlp",
        ),
        (("ln_2", "mlp"), "ln_2"),  # GPT-2
    ],
)
def test_hook_mlp_in_is_resid_mid(names: tuple[str, ...], expected: str):
    layer = _layer(*names)
    assert resolve_hook_module(layer, "hook_mlp_in", 3) is getattr(layer, expected)
    info = transformer_lens_to_hf_hook("blocks.3.hook_mlp_in")
    assert info.capture_output is False


def test_mlp_hook_in_is_the_mlps_input():
    layer = _layer("post_attention_layernorm", "mlp")
    assert resolve_hook_module(layer, "mlp.hook_in", 3) is layer.mlp
    info = transformer_lens_to_hf_hook("blocks.3.mlp.hook_in")
    assert (info.hook_type, info.capture_output) == ("mlp.hook_in", False)


def test_hook_mlp_in_is_refused_on_a_looped_model():
    layer = _layer("post_attention_layernorm", "mlp")
    with pytest.raises(UnservableHookError, match=r"blocks\.24\.mlp\.hook_in"):
        resolve_hook_module(layer, "hook_mlp_in", 24, looped=True)
    assert resolve_hook_module(layer, "mlp.hook_in", 24, looped=True) is layer.mlp


def test_hook_mlp_in_without_a_pre_mlp_norm_is_refused():
    with pytest.raises(UnservableHookError, match="mlp.hook_in"):
        resolve_hook_module(_layer("mlp"), "hook_mlp_in", 0)


@pytest.mark.parametrize("hook", ["blocks.4.mlp.hook_in", "blocks.4.hook_mlp_in"])
def test_mlp_input_hooks_are_residual_directions(hook: str):
    assert hook_kind(hook) == "resid"


def _tiny_llama() -> LlamaForCausalLM:
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
    )
    return LlamaForCausalLM(cfg).eval()


def test_hf_wrapper_captures_both_sides_of_the_norm():
    model = _tiny_llama()
    tokenizer = AutoTokenizer.from_pretrained("sshleifer/tiny-gpt2")
    tokens = torch.randint(0, 128, (2, 5))

    seen = {}
    layer: Any = model.model.layers[1]
    h1 = layer.post_attention_layernorm.register_forward_hook(
        lambda m, i, o: seen.update(pre=i[0].detach(), post=o.detach())
    )
    with torch.no_grad():
        model(tokens)
    h1.remove()

    wrapper = HuggingFaceModelWrapper(
        model,
        tokenizer,
        HFActivationConfig("blocks.1.hook_mlp_in", ["blocks.1.mlp.hook_in"]),
    )
    acts = wrapper(tokens)
    torch.testing.assert_close(acts["blocks.1.hook_mlp_in"], seen["pre"])
    torch.testing.assert_close(acts["blocks.1.mlp.hook_in"], seen["post"])
    assert not torch.allclose(seen["pre"], seen["post"])


def test_unservable_interp_engine_hook_points_to_other_backends(
    monkeypatch: pytest.MonkeyPatch,
):
    from sae_dashboard.interp_engine_wrapper import UnsupportedHookError
    from sae_dashboard.neuronpedia import neuronpedia_runner as nr

    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise UnsupportedHookError("attn.hook_q is refused on a fused-qkv family")

    monkeypatch.setattr(nr, "load_interp_engine_model", refuse)
    runner: Any = object.__new__(nr.NeuronpediaRunner)
    runner.model_id = "gpt2"
    runner.hook_name = "blocks.0.attn.hook_q"
    runner.sae_from_pretrained_kwargs = {}
    runner.cfg = SimpleNamespace(
        hf_model_path=None,
        model_device=None,
        interp_engine_backend="eager",
        model_dtype="float32",
        interp_engine_gpu_memory_utilization=0.5,
    )
    with pytest.raises(UnsupportedHookError, match="--model-backend transformer_lens"):
        runner._initialize_interp_engine_model()


def test_interp_engine_store_model_tells_sae_lens_its_token_device():
    from sae_lens.training.activations_store import _get_input_token_device

    from sae_dashboard.neuronpedia.neuronpedia_runner import interp_engine_store_model

    tokenizer = AutoTokenizer.from_pretrained("sshleifer/tiny-gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    store_model = interp_engine_store_model(tokenizer)
    assert _get_input_token_device(store_model) == torch.device("cpu")
    assert store_model.to_tokens("hello world").device == torch.device("cpu")
    meta = interp_engine_store_model(tokenizer, "meta")
    assert _get_input_token_device(meta) == torch.device("meta")
    assert meta.to_tokens("hello world").device == torch.device("meta")
