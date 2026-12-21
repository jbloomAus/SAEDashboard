"""
interp-engine model backend for SAE Dashboard.

Wraps a model loaded with ``interp_engine.load_model`` (https://github.com/decoderesearch/interp-engine)
behind the same interface as :class:`~sae_dashboard.transformer_lens_wrapper.TransformerLensWrapper`
and :class:`~sae_dashboard.huggingface_model_wrapper.HuggingFaceModelWrapper`, so the feature data
generator can run on either of interp-engine's two backends:

* ``eager``: HuggingFace transformers in-process, every capture point.
* ``vllm``: a vLLM engine, every point except the MLP input branches (``mlp_pre`` /
  ``mlp_pre_linear``) and the MoE expert choice, which vLLM computes inside fused kernels.

The SAE's TransformerLens hook name is translated with ``interp_engine.tlens_hook_to_point``;
``hook_normalized`` and SAELens' ``hook_head_index`` are reproduced with ``interp_engine.tlens_read``. The
backend is chosen once, before the model is loaded (see :func:`select_interp_engine_backend`), and
is never switched mid-run.

``interp_engine`` is an optional dependency, so it is imported lazily: importing this module works
without it, and the first call that needs it raises an ImportError naming the extra to install.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import os
import re
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from jaxtyping import Float, Int
from torch import Tensor

from sae_dashboard.transformer_lens_wrapper import ActivationConfig
from sae_dashboard.unembed import FinalNormProbe

logger = logging.getLogger(__name__)


# What the user may ask for. "auto" picks vLLM when it can serve the run, else eager.
INTERP_ENGINE_BACKENDS = ("auto", "vllm", "eager")

# vLLM preallocates this fraction of GPU memory for weights + KV cache. Left well below vLLM's own
# 0.9 default so the SAE (and its encode over a minibatch of activations) fits on the same GPU.
DEFAULT_GPU_MEMORY_UTILIZATION = 0.5

# Canonical points whose activations already live in the residual stream basis, so a feature's
# decoder direction needs no projection to be read out through W_U.
RESID_SPACE_POINTS = frozenset(
    {
        "resid_pre",
        "resid_mid",
        "resid_post",
        "mlp_in",
        "attn_in",
        "mlp_out",
        "mlp_out_post",
        "attn_out",
        "attn_out_post",
        "final_norm",
    }
)

# Points in the MLP neuron basis: mapped to the residual stream through the MLP's down projection
# (TransformerLens' W_out). ``mlp_pre`` uses W_out too, matching ``to_resid_direction``.
MLP_NEURON_POINTS = frozenset({"mlp_act", "mlp_pre", "mlp_pre_linear"})

# Block-level TransformerLens hooks whose engine point depends on whether the architecture has
# post-sublayer ("sandwich") norms. See ``_map_tl_hook``.
_CONTRIBUTION_SUFFIXES = {
    "hook_mlp_out": "mlp_out_post",
    "hook_attn_out": "attn_out_post",
}

_BLOCK_RE = re.compile(r"^blocks\.(\d+)\.(.+)$")
_DFA_AUX_RE = re.compile(r"^blocks\.(\d+)\.(?:attn\.)?hook_(v|pattern)$")
_QK_SUFFIXES = frozenset({"attn.hook_q", "hook_q", "attn.hook_k", "hook_k"})
# Canonical points one head of which the vLLM backend can select (see ``InterpEngineWrapper``):
# the point, and whether its heads are KV heads.
_VLLM_HEAD_POINTS = {"z": False, "value": True}


class UnsupportedHookError(ValueError):
    """The SAE's hook point has no interp-engine equivalent this backend can serve."""


def _stop_early_kwargs(backend: str) -> Dict[str, Any]:
    """``stop_early=True`` on eager (interp-engine >= 1.19).

    The dashboard reads one hook point and never the logits, so the forward can end at that point:
    the later layers and the LM head (on a 128k vocabulary, a large share of a small model's pass)
    never run, and the captured values are the full pass's bit for bit. vLLM always runs the whole
    step, so there it is not passed.
    """
    return {"stop_early": True} if backend == "eager" else {}


def _ie() -> Any:
    """Import interp_engine, or explain how to install it."""
    try:
        import interp_engine  # pyright: ignore[reportMissingImports]
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise ImportError(
            "The interp-engine model backend needs the `interp-engine` package. Install it with "
            "`pip install 'sae-dashboard[interp-engine]'` (Python >= 3.11), and add "
            "`pip install 'interp-engine[vllm]'` for the vLLM backend."
        ) from exc
    return interp_engine


# ---------------------------------------------------------------------------
# Hook mapping
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HookPlan:
    """How to produce one TransformerLens hook's activations with interp-engine.

    ``point`` is the canonical point to capture (e.g. ``"resid_pre"``) at ``layer``. When
    ``normalize`` is set, the hook is a ``ln{1,2}.hook_normalized``: ``point`` is then the norm's
    input, which is divided by its own RMS after capture (TransformerLens fires that hook between
    the norm's divide and its gain multiply, so no module boundary holds it).

    ``point`` is None for ``attn.hook_q`` / ``attn.hook_k`` where no canonical point holds them:
    before the model is loaded (which point it is depends on the family), and on a family without
    a QK-norm, where ``module_path`` is the projection module's address (eager only).
    """

    hook_name: str
    point: Optional[str]
    layer: int
    normalize: bool = False
    module_path: Optional[str] = None

    @property
    def address(self) -> str:
        if self.module_path is not None:
            return self.module_path
        if self.point is None:
            raise UnsupportedHookError(
                f"{self.hook_name!r} is resolved against the loaded model; plan it with the model."
            )
        return f"{self.point}.{self.layer}"

    @property
    def selection_point(self) -> str:
        """The name backend selection checks against the vLLM-served points.

        An unresolved ``hook_q``/``hook_k`` is reported under its hook name, which vLLM never
        serves: they resolve against the eager module tree.
        """
        return self.point if self.point is not None else self.hook_name


def _has_module_tree(model: Any) -> bool:
    """Whether ``model`` carries the module-derived architecture flags (eager only)."""
    return (
        getattr(
            getattr(getattr(model, "arch", None), "quirks", None),
            "sandwich_norms",
            None,
        )
        is not None
    )


def plan_hook(hook_name: str, model: Any = None) -> HookPlan:
    """Map a TransformerLens hook name to the interp-engine point that reproduces it.

    Pass the loaded ``model`` where possible. On the eager backend it decides the block-level
    ``hook_mlp_out`` / ``hook_attn_out`` from the module tree (they are the post-sublayer-norm
    residual contribution on Gemma-2/3/4 and OLMo-2/3, and the raw sublayer output elsewhere). The
    vLLM client holds no module tree, so there (and with no model) those two hooks map to
    ``mlp_out_post`` / ``attn_out_post``, which interp-engine aliases to the raw output on
    architectures without the extra norm: the same tensor TransformerLens fires on every family.

    ``attn.hook_q`` / ``attn.hook_k`` need the eager module tree too: they are the QK-norm's input
    on a QK-norm family, the ``q_proj``/``k_proj`` output elsewhere, and refused on a fused-qkv
    family such as GPT-2. Without a model they plan as unresolved (``point=None``).

    Raises:
        UnsupportedHookError: the hook has no interp-engine equivalent.
    """
    ie = _ie()

    normalized = ie.tlens_normalized_hook(hook_name)
    if normalized is not None:
        return HookPlan(
            hook_name, normalized.name, int(normalized.layer), normalize=True
        )

    match = _BLOCK_RE.match(hook_name)
    suffix = match.group(2) if match is not None else None
    # TransformerLens fires the block-level `hook_mlp_in` on resid_mid, before ln2 runs (it is a
    # copy of the residual stream, used by MLP transcoders). interp-engine refuses the name because
    # its own `mlp_in` is the norm's *output*; the tensor TL returns is resid_mid.
    if match is not None and suffix == "hook_mlp_in":
        return HookPlan(hook_name, "resid_mid", int(match.group(1)))

    tree = model if model is not None and _has_module_tree(model) else None
    if match is not None and suffix in _QK_SUFFIXES and tree is None:
        if model is not None:
            raise UnsupportedHookError(
                f"Hook point {hook_name!r} is resolved against the model's module tree, which the "
                "vLLM backend does not have. Use interp_engine_backend='eager'."
            )
        return HookPlan(hook_name, None, int(match.group(1)))

    try:
        address = ie.tlens_hook_to_point(hook_name, tree)
    except ie.UnmappedHook as exc:
        raise UnsupportedHookError(
            f"Hook point {hook_name!r} is not supported by the interp-engine backend: {exc}"
        ) from exc
    if address.layer is None and match is not None and suffix in _QK_SUFFIXES:
        # A dotted module path (q_proj / k_proj output on a family without QK-norm).
        return HookPlan(hook_name, None, int(match.group(1)), module_path=str(address))
    if address.layer is None:
        raise UnsupportedHookError(
            f"Hook point {hook_name!r} maps to {address}, which has no layer; the dashboard "
            "needs a per-layer hook point."
        )
    if getattr(address, "stream", None) is not None:
        raise UnsupportedHookError(
            f"Hook point {hook_name!r} maps to a multi-stream residual point ({address}), which "
            "the dashboard does not support."
        )

    point = address.name
    if tree is None and suffix in _CONTRIBUTION_SUFFIXES:
        point = _CONTRIBUTION_SUFFIXES[suffix]
    return HookPlan(hook_name, point, int(address.layer))


def sae_hook_head_index(sae: Any) -> Optional[int]:
    """SAELens' ``hook_head_index`` for ``sae`` (one head of a per-head hook), or None."""
    cfg = getattr(sae, "cfg", None)
    for holder in (getattr(cfg, "metadata", None), cfg):
        value = getattr(holder, "hook_head_index", None)
        if value is None and holder is not None and hasattr(holder, "get"):
            try:
                value = holder.get("hook_head_index")
            except Exception:  # noqa: BLE001 - not a mapping after all
                value = None
        if value is not None:
            return int(value)
    return None


# ---------------------------------------------------------------------------
# Backend selection
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BackendChoice:
    """The interp-engine backend a run uses, and why."""

    backend: str  # "vllm" or "eager"
    reason: str


def vllm_capture_points() -> frozenset[str]:
    """The canonical points the vLLM backend's worker hooks can capture."""
    return frozenset(_ie().HOOK_CAPTURE_POINTS)


def select_interp_engine_backend(
    hf_model_id: str,
    points: Sequence[str],
    requested: str = "auto",
    *,
    device: Optional[str] = None,
    dtype: str = "auto",
    vllm_available: Optional[bool] = None,
    served_on_vllm: Optional[frozenset[str]] = None,
) -> BackendChoice:
    """Choose the interp-engine backend for a run, once, before anything is loaded.

    ``auto`` uses vLLM when (1) vLLM is installed, (2) every point the run captures is served on
    vLLM, and (3) interp-engine's own selector would put this architecture/device on vLLM (CUDA
    available, architecture supported by vLLM, no explicit non-CUDA device). Otherwise eager.

    ``vllm`` and ``eager`` are honored as given; ``vllm`` raises up front if it cannot serve the run.

    Args:
        hf_model_id: HuggingFace repo id (or local path) of the model.
        points: canonical point names the run captures (``HookPlan.point``).
        requested: ``"auto"``, ``"vllm"`` or ``"eager"``.
        device: explicit device for the eager backend, if any.
        dtype: dtype name passed to interp-engine.
        vllm_available: override for ``interp_engine.vllm_installed()`` (tests).
        served_on_vllm: override for :func:`vllm_capture_points` (tests).
    """
    if requested not in INTERP_ENGINE_BACKENDS:
        raise ValueError(
            f"interp_engine_backend={requested!r} is not one of {INTERP_ENGINE_BACKENDS}."
        )
    if requested == "eager":
        return BackendChoice("eager", "interp_engine_backend='eager' (explicit)")

    if vllm_available is None:
        vllm_available = bool(_ie().vllm_installed())
    if served_on_vllm is None:
        served_on_vllm = frozenset(_ie().HOOK_CAPTURE_POINTS)
    eager_only = sorted({p for p in points if p not in served_on_vllm})

    if requested == "vllm":
        if eager_only:
            raise ValueError(
                f"interp_engine_backend='vllm' cannot capture {eager_only}: vLLM computes these "
                "inside fused kernels (gate_up_proj / the MoE router), so no module boundary holds "
                "them. Use interp_engine_backend='eager' (or 'auto')."
            )
        if not vllm_available:
            raise RuntimeError(
                "interp_engine_backend='vllm' was requested but vLLM is not installed. Run "
                "`pip install 'interp-engine[vllm]'` (Linux/CUDA), or use 'eager'."
            )
        return BackendChoice("vllm", "interp_engine_backend='vllm' (explicit)")

    # auto
    if not vllm_available:
        return BackendChoice("eager", "auto: vLLM is not installed")
    if eager_only:
        return BackendChoice(
            "eager", f"auto: point(s) {eager_only} are eager-only (not served on vLLM)"
        )
    if device is not None and not str(device).startswith("cuda"):
        return BackendChoice("eager", f"auto: device={device!r} is not CUDA")
    selection = _ie().select_backend(
        hf_model_id,
        requested_device=device,
        requested_dtype=dtype,
        force_backend=None,
        vllm_available=True,
    )
    if selection.backend != "vllm":
        return BackendChoice("eager", f"auto: {selection.reason}")
    return BackendChoice(
        "vllm", f"auto: vLLM installed, all points served on vLLM, {selection.reason}"
    )


def load_interp_engine_model(
    hf_model_id: str,
    hook_names: Sequence[str],
    *,
    backend: str = "auto",
    device: Optional[str] = None,
    dtype: str = "float32",
    gpu_memory_utilization: float = DEFAULT_GPU_MEMORY_UTILIZATION,
    load_kwargs: Optional[Dict[str, Any]] = None,
) -> Tuple[Any, BackendChoice]:
    """Choose a backend for ``hook_names``, load the model on it, and warm it up.

    Returns ``(model, choice)``. ``gpu_memory_utilization`` only applies to vLLM; extra
    ``load_kwargs`` go to ``interp_engine.load_model`` verbatim.
    """
    ie = _ie()
    plans = [plan_hook(name) for name in hook_names]
    choice = select_interp_engine_backend(
        hf_model_id,
        [plan.selection_point for plan in plans],
        backend,
        device=device,
        dtype=dtype,
    )
    msg = f"interp-engine backend for {hf_model_id}: {choice.backend} ({choice.reason})"
    logger.info(msg)
    print(msg)

    kwargs: Dict[str, Any] = dict(load_kwargs or {})
    if choice.backend == "vllm":
        kwargs.setdefault("gpu_memory_utilization", gpu_memory_utilization)
        model = ie.load_model(hf_model_id, backend="vllm", dtype=dtype, **kwargs)
    else:
        model = ie.load_model(
            hf_model_id, backend="eager", device=device, dtype=dtype, **kwargs
        )
    # Warm up through sync_model so the vLLM engine is bound to the background loop that every
    # later sync call (capture, unembed_rows, ...) runs on.
    ie.sync_model(model).warmup()
    return model, choice


def backend_of(model: Any) -> str:
    """``"eager"`` or ``"vllm"`` for a loaded interp-engine model."""
    return "eager" if isinstance(model, _ie().EagerModel) else "vllm"


# ---------------------------------------------------------------------------
# Weights
# ---------------------------------------------------------------------------


def _model_config(model: Any) -> Any:
    config = getattr(model, "config", None)
    if config is None:
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(
            model.hf_model_id,
            trust_remote_code=bool(getattr(model, "_trust_remote_code", False)),
        )
    get_text_config = getattr(config, "get_text_config", None)
    return get_text_config() if callable(get_text_config) else config


def _as_in_by_out(module: nn.Module, in_dim: int, d_model: int) -> Tensor:
    """A projection's weight as ``[in_dim, d_model]`` (TransformerLens' W_O / W_out layout)."""
    weight: Tensor = getattr(module, "weight")
    if isinstance(module, nn.Linear):  # stored [out, in]
        return weight.T
    # transformers' Conv1D (GPT-2) stores [in, out].
    if tuple(weight.shape) == (in_dim, d_model):
        return weight
    if tuple(weight.shape) == (d_model, in_dim):
        return weight.T
    raise ValueError(
        f"Unexpected weight shape {tuple(weight.shape)} on {type(module).__name__}; expected "
        f"({in_dim}, {d_model}) or ({d_model}, {in_dim})."
    )


# Checkpoint tensor-name suffixes of the per-layer output projections, for the vLLM backend, whose
# client process holds no weights. Checked in order; the layer index precedes the suffix.
_CHECKPOINT_OUT_PROJ_SUFFIXES: Dict[str, Tuple[str, ...]] = {
    "attn": (
        "self_attn.o_proj.weight",  # Llama, Mistral, Qwen, Gemma, OLMo, ...
        "attn.c_proj.weight",  # GPT-2
        "attention.dense.weight",  # GPT-NeoX / Pythia
        "self_attn.dense.weight",  # Phi
        "attn.attention.out_proj.weight",  # GPT-Neo
        "self_attention.dense.weight",  # Falcon, Bloom
        "attn.out_proj.weight",
    ),
    "mlp": (
        "mlp.down_proj.weight",
        "mlp.c_proj.weight",  # GPT-2, GPT-Neo
        "mlp.dense_4h_to_h.weight",  # GPT-NeoX / Pythia, Falcon
        "mlp.fc2.weight",  # Phi
    ),
}
# Families whose checkpoints store projections as Conv1D ([in, out]) rather than nn.Linear.
_CONV1D_MODEL_TYPES = frozenset({"gpt2"})


def _checkpoint_tensor_index(hf_model_id: str) -> Dict[str, str]:
    """Map each tensor name in a safetensors checkpoint to the file holding it."""
    from huggingface_hub import hf_hub_download

    def fetch(filename: str) -> Optional[str]:
        if os.path.isdir(hf_model_id):
            path = os.path.join(hf_model_id, filename)
            return path if os.path.exists(path) else None
        try:
            return hf_hub_download(hf_model_id, filename)
        except Exception:  # noqa: BLE001 - absent file; try the next layout
            return None

    index_path = fetch("model.safetensors.index.json")
    if index_path is not None:
        with open(index_path) as f:
            weight_map: Dict[str, str] = json.load(f)["weight_map"]
        files = {name: fetch(file) for name, file in weight_map.items()}
        return {name: path for name, path in files.items() if path is not None}
    single = fetch("model.safetensors")
    if single is None:
        raise FileNotFoundError(
            f"No safetensors checkpoint found for {hf_model_id!r}; use the eager backend."
        )
    from safetensors import safe_open

    with safe_open(single, framework="pt") as f:
        return {name: single for name in f.keys()}


def load_checkpoint_out_projection(
    hf_model_id: str,
    layer: int,
    kind: str,
    in_dim: int,
    d_model: int,
    model_type: str = "",
) -> Tensor:
    """Read one layer's output projection (``kind``: ``"attn"`` or ``"mlp"``) from the checkpoint.

    Only that tensor is read (safetensors is memory-mapped), as ``[in_dim, d_model]``.
    """
    from safetensors import safe_open

    files = _checkpoint_tensor_index(hf_model_id)
    names = [n for n in files if "vision" not in n and "visual" not in n]
    for suffix in _CHECKPOINT_OUT_PROJ_SUFFIXES[kind]:
        candidates = sorted(
            (n for n in names if n.endswith(f".{layer}.{suffix}")), key=len
        )
        if candidates:
            name = candidates[0]
            break
    else:
        raise NotImplementedError(
            f"Could not find layer {layer}'s {kind} output projection in the checkpoint of "
            f"{hf_model_id!r} (looked for *.{layer}.{{{', '.join(_CHECKPOINT_OUT_PROJ_SUFFIXES[kind])}}}). "
            "Use interp_engine_backend='eager' for this model."
        )
    with safe_open(files[name], framework="pt") as f:
        weight = f.get_tensor(name)
    if tuple(weight.shape) == (in_dim, d_model) and (
        in_dim != d_model or model_type in _CONV1D_MODEL_TYPES
    ):
        return weight
    if tuple(weight.shape) == (d_model, in_dim):
        return weight.T
    raise ValueError(
        f"Checkpoint tensor {name!r} has shape {tuple(weight.shape)}; expected "
        f"({d_model}, {in_dim}) or ({in_dim}, {d_model})."
    )


# ---------------------------------------------------------------------------
# The wrapper
# ---------------------------------------------------------------------------


class InterpEngineWrapper(nn.Module):
    """An interp-engine model (eager or vLLM) behind SAE Dashboard's model-wrapper interface.

    ``forward(tokens)`` returns ``{hook_name: [batch, seq, width]}`` for the primary hook point,
    plus ``blocks.{L}.attn.hook_v`` / ``blocks.{L}.attn.hook_pattern`` when the activation config
    asks for them (DFA). On vLLM each prompt of the minibatch is a separate request, all in flight
    at once, and the results are stacked.

    ``head_index`` (SAELens' ``hook_head_index``) selects one head of a per-head primary hook
    (``hook_z``, ``hook_v``, ``hook_q``, ``hook_k``), as TransformerLens' ``act[:, :, head]``.

    ``cfg`` mirrors the few TransformerLens ``HookedTransformer.cfg`` fields the dashboard reads
    (``n_heads``, ``d_head``, ``n_key_value_heads``, ``d_vocab``, ...).
    """

    def __init__(
        self,
        model: Any,
        activation_config: ActivationConfig,
        *,
        backend: Optional[str] = None,
        backend_reason: Optional[str] = None,
        head_index: Optional[int] = None,
        _weights_cache: Optional[Dict[str, Tensor]] = None,
    ):
        super().__init__()
        ie = _ie()
        self.model = model
        self.activation_config = activation_config
        self.backend = backend or backend_of(model)
        self.backend_reason = backend_reason
        self._final_norm_fold: Optional[Tuple[Optional[FinalNormProbe]]] = None
        self._weights: Dict[str, Tensor] = (
            _weights_cache if _weights_cache is not None else {}
        )

        self.head_index = head_index
        self.primary_plan = plan_hook(activation_config.primary_hook_point, model)
        self.hook_layer = self.primary_plan.layer
        self._check_served(self.primary_plan)

        self.dfa_layer: Optional[int] = None
        for hook in activation_config.auxiliary_hook_points:
            match = _DFA_AUX_RE.match(hook)
            if match is None:
                raise UnsupportedHookError(
                    f"Auxiliary hook point {hook!r} is not supported by the interp-engine "
                    "backend; only the DFA hooks (blocks.L.attn.hook_v / hook_pattern) are."
                )
            layer = int(match.group(1))
            if self.dfa_layer is not None and layer != self.dfa_layer:
                raise UnsupportedHookError(
                    "DFA auxiliary hooks must all be on the same layer."
                )
            self.dfa_layer = layer

        if head_index is not None and self.dfa_layer is not None:
            raise UnsupportedHookError(
                "Direct feature attribution is not supported for a single-head SAE "
                f"(hook_head_index={head_index})."
            )

        config = _model_config(model)
        n_heads = int(model.n_heads)
        n_kv_heads = int(model.n_kv_heads)
        self.cfg = SimpleNamespace(
            model_name=model.hf_model_id,
            n_layers=int(model.n_layers),
            d_model=int(model.d_model),
            n_heads=n_heads,
            n_key_value_heads=n_kv_heads if n_kv_heads != n_heads else None,
            d_head=int(model.head_dim),
            d_vocab=int(getattr(config, "vocab_size")),
            model_type=str(getattr(config, "model_type", "")),
        )
        # Post-capture arithmetic (hook_normalized's pre-gain RMS division, one head's slice),
        # planned once by interp-engine's `tlens_read`; None when the capture is used as is.
        self._read = self._plan_read(ie)

    def _plan_read(self, ie: Any) -> Any:
        plan, head = self.primary_plan, self.head_index
        if not plan.normalize and head is None:
            return None
        hook = plan.hook_name
        if not hasattr(ie, "tlens_read"):
            raise UnsupportedHookError(
                f"{hook!r}{'' if head is None else f' (head {head})'} needs interp-engine's "
                "`tlens_read` (interp-engine > 1.16.0); upgrade interp-engine."
            )
        try:
            if self.backend == "eager" or head is None:
                # Eager: the module tree resolves everything, per layer. vLLM: hook_normalized
                # needs only the model's config (its epsilon).
                return ie.tlens_read(hook, self.model, head_index=head)
            # vLLM, one head: the client has no module tree to read per-layer head shapes off,
            # so split with the config's (uniform) shape; `apply` refuses a width mismatch.
            if plan.point not in _VLLM_HEAD_POINTS:
                raise ie.UnmappedHook(
                    f"cannot select a head of {hook!r} on the vLLM backend"
                )
            count = self.cfg.n_key_value_heads or self.cfg.n_heads
            count = count if _VLLM_HEAD_POINTS[plan.point] else self.cfg.n_heads
            if not 0 <= head < count:
                raise ie.UnmappedHook(
                    f"{hook!r} has {count} heads; head_index {head} is out of range"
                )
            return dataclasses.replace(
                ie.tlens_read(hook),
                head_index=head,
                head_count=count,
                head_dim=self.cfg.d_head,
            )
        except ie.UnmappedHook as exc:
            raise UnsupportedHookError(
                f"{hook!r}{'' if head is None else f' (head {head})'} is not supported by the "
                f"interp-engine {self.backend} backend: {exc}"
            ) from exc

    def _check_served(self, plan: HookPlan) -> None:
        if self.backend == "vllm" and plan.selection_point not in vllm_capture_points():
            raise UnsupportedHookError(
                f"{plan.hook_name!r} maps to {plan.point!r}, which the vLLM backend cannot "
                "capture. Load the model with interp_engine_backend='eager'."
            )

    def derive(
        self, activation_config: ActivationConfig, head_index: Optional[int] = None
    ) -> "InterpEngineWrapper":
        """Another wrapper over the same loaded model, sharing its weight cache."""
        return InterpEngineWrapper(
            self.model,
            activation_config,
            backend=self.backend,
            backend_reason=self.backend_reason,
            head_index=head_index,
            _weights_cache=self._weights,
        )

    # --- forward -----------------------------------------------------------

    @torch.inference_mode()
    def forward(  # type: ignore[override]
        self,
        tokens: Int[Tensor, "batch seq"],
        return_logits: bool = True,
    ) -> Dict[str, Tensor]:
        """Capture the configured hook points for a minibatch of prompts.

        ``return_logits`` is accepted for interface compatibility; logits are never returned
        (the dashboard does not use them).
        """
        ie = _ie()
        # Eager moves the ids to the model's device itself, and leaves ids already there alone;
        # vLLM takes them as lists of ints.
        tokens = tokens.detach() if self.backend == "eager" else tokens.detach().cpu()
        primary = self.primary_plan.address
        dfa_layer = self.dfa_layer
        out: Dict[str, Tensor] = {}

        if dfa_layer is None:
            act = ie.capture(
                self.model, tokens, [primary], **_stop_early_kwargs(self.backend)
            )[primary]
        elif self.backend == "eager":
            cache = ie.capture(
                self.model,
                tokens,
                [primary, f"attn_probs.{dfa_layer}", f"value.{dfa_layer}"],
            )
            act = cache[primary]
            out[f"blocks.{dfa_layer}.attn.hook_pattern"] = cache[
                f"attn_probs.{dfa_layer}"
            ]
            out[f"blocks.{dfa_layer}.attn.hook_v"] = ie.per_head_value(
                self.model, cache, dfa_layer
            )
        else:
            act, pattern, value = self._vllm_capture_with_attention(
                tokens, primary, dfa_layer
            )
            out[f"blocks.{dfa_layer}.attn.hook_pattern"] = pattern
            out[f"blocks.{dfa_layer}.attn.hook_v"] = value

        if self._read is not None:
            act = self._read.apply(act)
        out[self.activation_config.primary_hook_point] = act
        return out

    def _vllm_capture_with_attention(
        self, tokens: Tensor, primary: str, layer: int
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """One request per prompt for the point and one for the attention recompute, all at once."""
        ie = _ie()
        model = self.model
        rows: List[List[int]] = tokens.tolist()
        address = ie.to_address(primary)

        async def every_row() -> List[Any]:
            return await asyncio.gather(
                *(model.capture(row, [address]) for row in rows),
                *(model.capture_attention(row, [layer]) for row in rows),
            )

        results = ie.sync_model(model).runner.run(
            every_row(), what="InterpEngineWrapper.forward()"
        )
        captures, attentions = results[: len(rows)], results[len(rows) :]
        act = torch.stack([c[address] for c in captures])
        pattern = torch.stack([a[layer]["probs"] for a in attentions])
        value = torch.stack([a[layer]["value"] for a in attentions])
        return act, pattern, value

    # --- interface the dashboard reads ---------------------------------------

    @property
    def tokenizer(self):  # type: ignore
        return self.model.tokenizer

    def final_norm_fold(self) -> Optional[FinalNormProbe]:
        """The final norm's per-dimension gain and whether it centers, for the logit tables.

        :func:`sae_dashboard.unembed.get_logit_unembed` folds this into ``W_U``. It comes from
        interp-engine's own ``final_norm_fold`` on both backends, so eager and vLLM fold the same
        numbers (vLLM's norm lives in its worker, where the module search in ``unembed.py`` cannot
        reach it).
        """
        if self._final_norm_fold is not None:
            return self._final_norm_fold[0]
        got = _ie().sync_model(self.model).final_norm_fold()
        fold: Optional[FinalNormProbe] = FinalNormProbe(
            got.gain.float(), bool(got.centers)
        )
        self._final_norm_fold = (fold,)
        return fold

    @property
    def W_U(self) -> Tensor:
        """The unembedding, ``[d_model, d_vocab]``.

        Eager: a view of ``lm_head.weight``. vLLM: read from the worker with ``unembed_rows`` in
        chunks, once, and kept on CPU.
        """
        if "W_U" not in self._weights:
            if self.backend == "eager":
                w_u = self.model.arch.lm_head.weight.T
            else:
                ie = _ie()
                sync = ie.sync_model(self.model)
                chunk = 8192
                rows = [
                    sync.unembed_rows(
                        list(range(start, min(start + chunk, self.cfg.d_vocab)))
                    ).cpu()
                    for start in range(0, self.cfg.d_vocab, chunk)
                ]
                w_u = torch.cat(rows).T
            self._weights["W_U"] = w_u
        return self._weights["W_U"]

    def out_projection(self, kind: str) -> Tensor:
        """The hook layer's attention (``"attn"``, W_O) or MLP (``"mlp"``, W_out) output
        projection, as ``[in_dim, d_model]``."""
        key = f"{kind}_out.{self.hook_layer}"
        if key in self._weights:
            return self._weights[key]
        layer = self.hook_layer
        in_dim = self.cfg.n_heads * self.cfg.d_head if kind == "attn" else -1
        module: Optional[nn.Module] = None
        if self.backend == "eager":
            arch = self.model.arch
            try:
                module = (
                    arch.attn_out_proj(layer)
                    if kind == "attn"
                    else arch.mlp_projection(layer, "down")
                )
            except Exception as exc:  # noqa: BLE001 - fall back to a name lookup below
                logger.info(
                    "interp-engine could not resolve layer %d's %s projection (%s); looking "
                    "it up by module name instead",
                    layer,
                    kind,
                    exc,
                )
                module = self._find_out_projection_module(kind, layer)
        if module is not None:
            weight: Tensor = getattr(module, "weight")
            if kind == "mlp":
                in_dim = (
                    int(weight.shape[1])
                    if isinstance(module, nn.Linear)
                    else int(weight.shape[0])
                )
            w = _as_in_by_out(module, in_dim, self.cfg.d_model)
        else:
            if kind == "mlp":
                config = _model_config(self.model)
                in_dim = int(
                    getattr(config, "intermediate_size", None)
                    or getattr(config, "n_inner", None)
                    or 4 * self.cfg.d_model
                )
            w = load_checkpoint_out_projection(
                self.model.hf_model_id,
                layer,
                kind,
                in_dim,
                self.cfg.d_model,
                self.cfg.model_type,
            )
        self._weights[key] = w
        return w

    def _find_out_projection_module(self, kind: str, layer: int) -> Optional[nn.Module]:
        """Find an output projection in the eager HF module tree by its conventional name."""
        hf_model: Optional[nn.Module] = getattr(self.model, "hf_model", None)
        if hf_model is None:
            return None
        modules = dict(hf_model.named_modules())
        for suffix in _CHECKPOINT_OUT_PROJ_SUFFIXES[kind]:
            module_suffix = f".{layer}.{suffix[: -len('.weight')]}"
            names = sorted(
                (n for n in modules if n.endswith(module_suffix) and "vision" not in n),
                key=len,
            )
            if names:
                return modules[names[0]]
        return None

    @property
    def W_O(self) -> Tensor:
        """The hook layer's attention output projection, ``[n_heads * d_head, d_model]``."""
        return self.out_projection("attn")

    @property
    def W_out(self) -> Tensor:
        """The hook layer's MLP down projection, ``[d_mlp, d_model]``."""
        return self.out_projection("mlp")


def to_resid_direction_ie(
    direction: Float[Tensor, "feats d_in"], model: InterpEngineWrapper
) -> Float[Tensor, "feats d_model"]:
    """A feature's decoder direction, in the residual stream basis (cf. ``to_resid_direction``)."""
    point = model.primary_plan.point
    if point in RESID_SPACE_POINTS:
        return direction
    if point in MLP_NEURON_POINTS:
        w = model.W_out
    elif point == "z":
        w = model.W_O
        if model.head_index is not None:
            d_head = model.cfg.d_head
            w = w[model.head_index * d_head : (model.head_index + 1) * d_head]
    else:
        raise NotImplementedError(
            f"Mapping feature directions at {point!r} to the residual stream is not supported."
        )
    return direction @ w.to(device=direction.device, dtype=direction.dtype)


def create_interp_engine_wrapper(
    hf_model_id: str,
    hook_point: str,
    auxiliary_hook_points: Optional[List[str]] = None,
    *,
    backend: str = "auto",
    device: Optional[str] = None,
    dtype: str = "float32",
    gpu_memory_utilization: float = DEFAULT_GPU_MEMORY_UTILIZATION,
    load_kwargs: Optional[Dict[str, Any]] = None,
    head_index: Optional[int] = None,
) -> InterpEngineWrapper:
    """Load ``hf_model_id`` with interp-engine and wrap it for ``hook_point``."""
    model, choice = load_interp_engine_model(
        hf_model_id,
        [hook_point],
        backend=backend,
        device=device,
        dtype=dtype,
        gpu_memory_utilization=gpu_memory_utilization,
        load_kwargs=load_kwargs,
    )
    return InterpEngineWrapper(
        model,
        ActivationConfig(
            primary_hook_point=hook_point,
            auxiliary_hook_points=list(auxiliary_hook_points or []),
        ),
        backend=choice.backend,
        backend_reason=choice.reason,
        head_index=head_index,
    )
