"""
The unembedding used for logit tables and the logit lens.

A direction's effect on the logits is ``direction @ W_U``, but the residual stream passes through
the final norm (``ln_final`` / ``norm`` / ``ln_f``) before the unembed. Its elementwise weight
rescales every residual dimension, so leaving it out ranks tokens by the wrong dimensions (for
GPT-2 it puts ``" the"``, ``","`` and ``" and"`` at the bottom of almost every feature).

TransformerLens folds that weight into ``W_U`` (``fold_ln``) and centers ``W_U``
(``center_unembed``) when a model is loaded with ``from_pretrained``, but not with
``from_pretrained_no_processing``, which the runners use so that SAE inputs match training.
HuggingFace models never fold it. So this module folds it here, for the logits only: the forward
pass keeps the model's own weights.
"""

import warnings
from typing import Any, NamedTuple, Optional, cast

import torch
from torch import Tensor, nn

# Where the final norm sits, relative to a model (or its base model / language model)
_FINAL_NORM_NAMES = (
    "ln_final",  # TransformerLens
    "norm",  # Llama, Gemma, Qwen, Mistral, ...
    "ln_f",  # GPT-2, GPT-J, Bloom
    "final_layer_norm",  # GPT-NeoX, OPT
    "final_layernorm",  # Phi
    "final_norm",
)


def _candidate_modules(model: Any) -> list[Any]:
    """The model, then the submodules that may hold its final norm."""
    candidates = [model]
    base = getattr(model, "base_model", None)
    if base is not None and base is not model:
        candidates.append(base)
    for owner in list(candidates):
        for name in ("model", "language_model", "transformer", "gpt_neox", "decoder"):
            sub = getattr(owner, name, None)
            if isinstance(sub, nn.Module) and all(sub is not c for c in candidates):
                candidates.append(sub)
    return candidates


def find_final_norm(model: Any) -> Optional[nn.Module]:
    """The norm applied to the residual stream right before the unembed, or None."""
    for owner in _candidate_modules(model):
        for name in _FINAL_NORM_NAMES:
            module = getattr(owner, name, None)
            if isinstance(module, nn.Module):
                return module
    return None


class FinalNormProbe(NamedTuple):
    scale: Tensor  # [d_model], the elementwise weight g
    centers: bool  # whether the norm subtracts the mean first (LayerNorm, not RMSNorm)


@torch.no_grad()
def probe_final_norm(norm: nn.Module, d_model: int) -> Optional[FinalNormProbe]:
    """
    Reads a final norm ``x -> (x - mean?) / scale(x) * g (+ b)`` off its outputs rather than its
    parameters, so norms that store ``g - 1`` (Gemma, Qwen 3.5) or no ``g`` at all
    (TransformerLens ``LNPre``) need no special case.

    The +1/-1 alternating probe has mean 0 and std 1, so LayerNorm and RMSNorm both return
    ``x * g + b`` for it; subtracting the output for zeros removes ``b``. A constant input is
    zeroed by LayerNorm only, which tells the two apart. Returns None when the norm can't be
    probed this way (odd ``d_model``, or a norm that needs other inputs).
    """
    if d_model % 2:
        return None
    param = next(norm.parameters(), None)
    dtype = torch.float32 if param is None else param.dtype
    device = None if param is None else param.device
    ones = torch.ones(1, 1, d_model, dtype=dtype, device=device)
    alternating = ones.clone()
    alternating[..., 1::2] = -1
    try:
        zero_out = norm(torch.zeros_like(ones))
        scale = (norm(alternating) - zero_out) * alternating
        const_out = norm(ones) - zero_out
    except Exception:
        return None
    if not isinstance(scale, Tensor) or scale.shape != ones.shape:
        return None
    centers = bool(const_out.float().abs().max() < 1e-3 * scale.float().abs().max())
    gain = scale.reshape(d_model).float()
    # The probe carries the norm's eps and, in bfloat16, its rounding. When it matches the norm's
    # weight (or 1 + weight), use that parameter instead: it is exact, and it is what
    # TransformerLens folds and what interp-engine's final_norm_fold returns.
    weight = getattr(norm, "weight", None)
    if weight is None:
        weight = getattr(norm, "w", None)  # TransformerLens' LayerNorm / RMSNorm
    if isinstance(weight, Tensor) and weight.dim() == 1 and weight.numel() == d_model:
        w = weight.detach().float().to(gain.device)
        tolerance = 2e-2 * max(float(gain.abs().max()), 1e-12)
        for candidate in (w, 1.0 + w):
            if float((candidate - gain).abs().max()) <= tolerance:
                return FinalNormProbe(candidate, centers)
    return FinalNormProbe(gain, centers)


def _model_fold(model: Any) -> Optional[FinalNormProbe]:
    """The fold a model wrapper reports for itself, when it has one.

    ``InterpEngineWrapper.final_norm_fold`` asks interp-engine, whose vLLM backend keeps the final
    norm in a worker process that no module search here can see.
    """
    fold = getattr(model, "final_norm_fold", None)
    return cast(Optional[FinalNormProbe], fold()) if callable(fold) else None


def get_logit_unembed(model: Any, W_U: Optional[Tensor] = None) -> Tensor:
    """
    The unembedding to multiply residual directions by for logit tables, ``(d_model, d_vocab)``,
    as TransformerLens' ``fold_ln`` and ``center_unembed`` would leave it: the final norm's scale
    folded in, centered over ``d_model`` if the norm is a LayerNorm (which removes the residual's
    mean before the unembed), and centered over the vocabulary. The vocabulary centering shifts
    each direction's logits by a constant, so it changes values but not rankings.

    ``model`` is a TransformerLens model, a HuggingFace model, or a wrapper around one (anything
    with ``.model``). ``W_U`` defaults to ``model.W_U``. If the final norm can't be found or
    probed, ``W_U`` is only centered over the vocabulary.
    """
    if W_U is None:
        W_U = getattr(model, "W_U", None)
        if W_U is None:
            W_U = getattr(getattr(model, "model", None), "W_U", None)
        if W_U is None:
            raise ValueError(f"{type(model).__name__} does not expose W_U")
    d_model = W_U.shape[0]

    probe = _model_fold(model)
    if probe is None:
        norm = find_final_norm(model)
        probe = probe_final_norm(norm, d_model) if norm is not None else None

    W_U_eff = W_U.float()
    if probe is not None:
        W_U_eff = W_U_eff * probe.scale.to(W_U_eff.device)[:, None]
        if probe.centers:
            W_U_eff = W_U_eff - W_U_eff.mean(dim=0, keepdim=True)
    else:
        warnings.warn(
            f"Could not read the final norm of {type(model).__name__}; logit tables use W_U "
            "without the final norm's scale."
        )
    W_U_eff = W_U_eff - W_U_eff.mean(dim=-1, keepdim=True)
    return W_U_eff.to(W_U.dtype)
