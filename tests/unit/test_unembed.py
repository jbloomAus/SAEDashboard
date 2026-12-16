import copy
from typing import Any

import pytest
import torch
from torch import nn
from transformer_lens import HookedTransformer, HookedTransformerConfig

from sae_dashboard.unembed import find_final_norm, get_logit_unembed, probe_final_norm


def _tiny_model(normalization_type: str) -> HookedTransformer:
    torch.manual_seed(0)
    cfg = HookedTransformerConfig(
        n_layers=1,
        d_model=16,
        n_ctx=8,
        d_head=4,
        n_heads=4,
        d_vocab=40,
        act_fn="gelu",
        normalization_type=normalization_type,
    )
    model = HookedTransformer(cfg)
    # Non-trivial final norm weight, so leaving it out would show
    ln_final: Any = model.ln_final
    with torch.no_grad():
        ln_final.w.copy_(torch.rand(16) * 3 + 0.1)
        if hasattr(ln_final, "b"):
            ln_final.b.copy_(torch.randn(16))
    return model


@pytest.mark.parametrize("normalization_type", ["LN", "RMS"])
def test_get_logit_unembed_matches_transformer_lens_processing(
    normalization_type: str,
):
    """Unprocessed weights give what fold_ln + center_unembed would give."""
    model = _tiny_model(normalization_type)
    processed = copy.deepcopy(model)
    processed.process_weights_(
        fold_ln=True, center_writing_weights=False, center_unembed=True
    )
    expected = processed.W_U

    torch.testing.assert_close(get_logit_unembed(model), expected)
    # Already-processed weights (LNPre / RMSPre) are left as they are
    torch.testing.assert_close(get_logit_unembed(processed), expected)


def test_get_logit_unembed_unwraps_wrappers():
    model = _tiny_model("LN")

    class Wrapper:
        def __init__(self, model: HookedTransformer):
            self.model = model

        @property
        def W_U(self) -> torch.Tensor:
            return self.model.W_U

    torch.testing.assert_close(
        get_logit_unembed(Wrapper(model)), get_logit_unembed(model)
    )


class OffsetRMSNorm(nn.Module):
    """RMSNorm that stores weight - 1, as Gemma and Qwen 3.5 do."""

    def __init__(self, d: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(d))
        self.eps = 1e-6

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * (1.0 + self.weight)


def test_probe_reads_offset_rms_norm():
    norm = OffsetRMSNorm(10)
    probe = probe_final_norm(norm, 10)
    assert probe is not None
    assert not probe.centers
    torch.testing.assert_close(
        probe.scale, 1.0 + norm.weight.detach(), atol=1e-4, rtol=1e-4
    )


def test_find_final_norm_huggingface_layouts():
    class Base(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.LayerNorm(4)

    class CausalLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Base()
            self.lm_head = nn.Linear(4, 10, bias=False)

    lm = CausalLM()
    assert find_final_norm(lm) is lm.model.norm


def test_get_logit_unembed_without_final_norm_only_centers():
    W_U = torch.randn(6, 9)
    with pytest.warns(UserWarning, match="final norm"):
        out = get_logit_unembed(object(), W_U)
    torch.testing.assert_close(out, W_U - W_U.mean(-1, keepdim=True))


def test_a_model_that_reports_its_fold_is_not_probed():
    """A wrapper whose norm is out of reach (interp-engine on vLLM) reports the fold itself."""
    from sae_dashboard.unembed import FinalNormProbe, get_logit_unembed

    torch.manual_seed(0)
    W_U = torch.randn(6, 10)
    gain = torch.rand(6) + 0.5

    class Reports:
        def final_norm_fold(self) -> FinalNormProbe:
            return FinalNormProbe(gain, False)

    got = get_logit_unembed(Reports(), W_U)
    want = gain[:, None] * W_U
    torch.testing.assert_close(got, want - want.mean(dim=-1, keepdim=True))
