"""
Map directions at a hook point into the residual stream (d_model), for logit-lens outputs.

Vector and neuron dashboards show "top/bottom logits": the tokens a feature promotes or
suppresses when it fires. To get them we need the feature's write direction in the residual
stream, which we then multiply by ``W_U``. How a direction at a hook maps to the residual stream
depends on the hook:

* residual-stream-like hooks (``hook_resid_pre/mid/post``, ``hook_mlp_out``, ``hook_attn_out``,
  ``hook_mlp_in``, ``mlp.hook_in``, ``ln*.hook_normalized``): the direction is already in
  d_model.
* ``mlp.hook_post``: through the MLP output matrix, ``direction @ W_out[layer]``.
* ``mlp.hook_pre`` / ``mlp.hook_pre_linear``: there is no exact map (the MLP nonlinearity is in
  the way). Callers may opt in to the ``W_out`` approximation.
* ``attn.hook_z``: through the attention output matrix, ``direction @ W_O[layer].flatten(0, 1)``.
* anything else: no clean projection, so we return None and the caller emits empty logits.

The model can be a TransformerLens ``HookedTransformer``, a ``TransformerLensWrapper`` or any
other wrapper. Weights are looked up by attribute (``W_out`` / ``W_O``, indexed by layer); when a
wrapper doesn't provide them (e.g. ``HuggingFaceModelWrapper`` returns None) we return None.
"""

import re
from typing import Any, Literal, Sequence

import torch
from torch import Tensor

HookKind = Literal["resid", "mlp_post", "mlp_pre", "attn_z", "other"]

_RESID_LIKE_PATTERNS = (
    "hook_resid_pre",
    "hook_resid_mid",
    "hook_resid_post",
    "hook_mlp_out",
    "hook_attn_out",
    "hook_mlp_in",
    "hook_normalized",
)


def hook_kind(hook_name: str) -> HookKind:
    """Classify a TransformerLens-style hook name by how its directions map to d_model."""
    last = hook_name.split(".")[-1]
    if "mlp.hook_post" in hook_name or (last == "hook_post" and ".mlp" in hook_name):
        return "mlp_post"
    if "mlp.hook_pre" in hook_name:  # also matches hook_pre_linear
        return "mlp_pre"
    if hook_name.endswith("attn.hook_z") or last == "hook_z":
        return "attn_z"
    if last == "hook_in" and (".mlp." in hook_name or ".attn." in hook_name):
        return (
            "resid"  # mlp.hook_in / attn.hook_in: the sublayer's input, after its norm
        )
    if any(last == p or last.endswith(p) for p in _RESID_LIKE_PATTERNS):
        return "resid"
    return "other"


def hook_layer(hook_name: str) -> int | None:
    """The layer index in a ``blocks.{L}.…`` hook name, or None."""
    match = re.match(r"blocks\.(\d+)\.", hook_name)
    return int(match.group(1)) if match else None


def _get_weight(model: Any, name: str) -> Any:
    """Look up ``model.<name>``, falling back to ``model.model.<name>``. None if unavailable."""
    for obj in (model, getattr(model, "model", None)):
        if obj is None:
            continue
        try:
            weight = getattr(obj, name, None)
        except Exception:  # some wrappers raise for weights they can't extract
            weight = None
        if weight is not None:
            return weight
    return None


def _layer_weight(model: Any, name: str, layer: int | None) -> Tensor | None:
    weight = _get_weight(model, name)
    if weight is None or layer is None:
        return None
    try:
        return weight[layer]
    except (IndexError, TypeError):
        return None


def _get_d_model(model: Any) -> int | None:
    for obj in (model, getattr(model, "model", None)):
        cfg = getattr(obj, "cfg", None)
        if cfg is not None and getattr(cfg, "d_model", None) is not None:
            return int(cfg.d_model)
    W_U = _get_weight(model, "W_U")
    if W_U is not None:
        return int(W_U.shape[0])
    return None


def directions_to_resid(
    directions: Tensor,
    hook_name: str,
    model: Any,
    approximate_mlp_pre: bool = False,
) -> Tensor | None:
    """
    Map ``directions`` [n, d_in] at ``hook_name`` to residual-stream directions [n, d_model].

    Returns None when there is no clean projection for this hook, or the model can't supply the
    weights it needs.
    """
    kind = hook_kind(hook_name)
    layer = hook_layer(hook_name)
    if kind == "resid":
        return directions
    if kind == "mlp_post" or (kind == "mlp_pre" and approximate_mlp_pre):
        W_out = _layer_weight(model, "W_out", layer)  # [d_mlp, d_model]
        if W_out is None or W_out.shape[0] != directions.shape[-1]:
            return None
        return directions.to(device=W_out.device, dtype=W_out.dtype) @ W_out
    if kind == "attn_z":
        W_O = _layer_weight(model, "W_O", layer)  # [n_heads, d_head, d_model]
        if W_O is None:
            return None
        W_O_flat = W_O.flatten(0, 1)
        if W_O_flat.shape[0] != directions.shape[-1]:
            return None
        return directions.to(device=W_O_flat.device, dtype=W_O_flat.dtype) @ W_O_flat
    return None


def units_to_resid(
    indices: Sequence[int],
    hook_name: str,
    model: Any,
    approximate_mlp_pre: bool = True,
) -> Tensor | None:
    """
    Residual-stream write directions [n, d_model] of individual units (basis directions) at a hook.

    This avoids materialising one-hot vectors of width d_in: for MLP neurons it picks rows of
    ``W_out[layer]``, for ``hook_z`` it picks rows of ``W_O[layer].flatten(0, 1)``, and for
    residual-like hooks it builds [n, d_model] one-hots (d_model is small).
    """
    kind = hook_kind(hook_name)
    layer = hook_layer(hook_name)
    idx = torch.as_tensor(list(indices), dtype=torch.long)
    if kind == "resid":
        d_model = _get_d_model(model)
        if d_model is None or (len(idx) > 0 and int(idx.max()) >= d_model):
            return None
        out = torch.zeros(len(idx), d_model)
        out[torch.arange(len(idx)), idx] = 1.0
        return out
    if kind == "mlp_post" or (kind == "mlp_pre" and approximate_mlp_pre):
        W_out = _layer_weight(model, "W_out", layer)
        if W_out is None or (len(idx) > 0 and int(idx.max()) >= W_out.shape[0]):
            return None
        return W_out[idx.to(W_out.device)]
    if kind == "attn_z":
        W_O = _layer_weight(model, "W_O", layer)
        if W_O is None:
            return None
        W_O_flat = W_O.flatten(0, 1)
        if len(idx) > 0 and int(idx.max()) >= W_O_flat.shape[0]:
            return None
        return W_O_flat[idx.to(W_O_flat.device)]
    return None


def expected_hook_width(hook_name: str, model: Any) -> int | None:
    """
    Best-effort width of the activations at ``hook_name`` (after hook_z flattening), read from a
    TransformerLens config. None when unknown (the data generator still checks at runtime).
    """
    cfg = None
    for obj in (model, getattr(model, "model", None)):
        cfg = getattr(obj, "cfg", None)
        if cfg is not None and hasattr(cfg, "d_model"):
            break
    if cfg is None or not hasattr(cfg, "d_model"):
        return None
    kind = hook_kind(hook_name)
    if kind == "resid":
        return int(cfg.d_model)
    if kind in ("mlp_post", "mlp_pre"):
        return int(cfg.d_mlp) if getattr(cfg, "d_mlp", None) else None
    if kind == "attn_z":
        return int(cfg.n_heads * cfg.d_head)
    return None
