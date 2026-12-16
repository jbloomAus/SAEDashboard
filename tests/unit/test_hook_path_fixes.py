"""Tests for HF module-path capture, the W_U fallback, and to_resid_direction devices."""

from types import SimpleNamespace

import torch

from sae_dashboard.hook_utils import transformer_lens_to_hf_hook
from sae_dashboard.transformer_lens_wrapper import TransformerLensWrapper


def test_output_suffix_is_consumed_into_capture_side():
    info = transformer_lens_to_hf_hook(
        "model.layers.5.pre_feedforward_layernorm.output"
    )
    assert info.hf_module_path == "model.layers.5.pre_feedforward_layernorm"
    assert info.hook_type == "hook_pre_feedforward_layernorm"
    assert info.capture_output is True
    assert info.output_index is None
    assert info.layer_index == 5


def test_input_suffix_captures_module_input():
    info = transformer_lens_to_hf_hook("model.layers.3.mlp.down_proj.input")
    assert info.hf_module_path == "model.layers.3.mlp.down_proj"
    assert info.hook_type == "hook_mlp_down_proj"
    assert info.capture_output is False
    assert info.output_index is None


def test_block_output_suffix_stays_resid_post():
    info = transformer_lens_to_hf_hook("model.layers.7.output")
    assert info.hf_module_path == "model.layers.7"
    assert info.hook_type == "hook_resid_post"
    assert info.capture_output is True
    assert info.output_index == 0


def test_plain_paths_unchanged():
    info = transformer_lens_to_hf_hook("model.layers.7")
    assert info.hf_module_path == "model.layers.7"
    assert info.hook_type == "hook_resid_post"
    assert (info.capture_output, info.output_index) == (True, 0)


def test_w_u_falls_back_to_unembed():
    W_U = torch.randn(4, 10)
    wrapper = TransformerLensWrapper.__new__(TransformerLensWrapper)
    torch.nn.Module.__init__(wrapper)
    setattr(wrapper, "model", SimpleNamespace(unembed=SimpleNamespace(W_U=W_U)))
    assert wrapper.W_U is W_U
