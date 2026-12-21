"""
Hook utilities for converting between TransformerLens and HuggingFace/PyTorch hook names.

This module provides functions to convert TransformerLens hook names to their corresponding
HuggingFace/PyTorch module paths, enabling support for models loaded directly via HuggingFace
Transformers without requiring TransformerLens.
"""

import re
from dataclasses import dataclass
from typing import Any, Optional, Tuple

import torch.nn as nn

# Mapping from TransformerLens model names to HuggingFace model names
# Add new mappings here as needed
TRANSFORMERLENS_TO_HUGGINGFACE_MODEL_MAP = {
    # GPT-2 variants
    "gpt2-small": "openai-community/gpt2",
    "gpt2": "openai-community/gpt2",
    "gpt2-medium": "openai-community/gpt2-medium",
    "gpt2-large": "openai-community/gpt2-large",
    "gpt2-xl": "openai-community/gpt2-xl",
    # GPT-Neo
    "gpt-neo-125M": "EleutherAI/gpt-neo-125M",
    "gpt-neo-1.3B": "EleutherAI/gpt-neo-1.3B",
    "gpt-neo-2.7B": "EleutherAI/gpt-neo-2.7B",
    # Pythia
    "pythia-70m": "EleutherAI/pythia-70m",
    "pythia-160m": "EleutherAI/pythia-160m",
    "pythia-410m": "EleutherAI/pythia-410m",
    "pythia-1b": "EleutherAI/pythia-1b",
    "pythia-1.4b": "EleutherAI/pythia-1.4b",
    "pythia-2.8b": "EleutherAI/pythia-2.8b",
    "pythia-6.9b": "EleutherAI/pythia-6.9b",
    "pythia-12b": "EleutherAI/pythia-12b",
    # Gemma
    "gemma-2b": "google/gemma-2b",
    "gemma-2b-it": "google/gemma-2b-it",
    "gemma-7b": "google/gemma-7b",
    "gemma-7b-it": "google/gemma-7b-it",
    "gemma-2-2b": "google/gemma-2-2b",
    "gemma-2-2b-it": "google/gemma-2-2b-it",
    "gemma-2-9b": "google/gemma-2-9b",
    "gemma-2-9b-it": "google/gemma-2-9b-it",
    # Llama
    "llama-7b": "meta-llama/Llama-2-7b-hf",
    "llama-13b": "meta-llama/Llama-2-13b-hf",
    "llama-7b-chat": "meta-llama/Llama-2-7b-chat-hf",
    "llama-13b-chat": "meta-llama/Llama-2-13b-chat-hf",
    # Mistral
    "mistral-7b": "mistralai/Mistral-7B-v0.1",
    "mistral-7b-instruct": "mistralai/Mistral-7B-Instruct-v0.1",
}


def convert_model_name_tl_to_hf(model_name: str) -> str:
    """
    Convert a TransformerLens model name to a HuggingFace model name.

    This function handles the mapping between TransformerLens naming conventions
    and HuggingFace model repository names. If no mapping is found, the original
    name is returned (it may already be a valid HuggingFace name).

    Args:
        model_name: The model name (TransformerLens or HuggingFace format)

    Returns:
        The HuggingFace model name/path

    Example:
        >>> convert_model_name_tl_to_hf("gpt2-small")
        'openai-community/gpt2'
        >>> convert_model_name_tl_to_hf("google/gemma-2b")
        'google/gemma-2b'  # Already a HuggingFace name, returned as-is
    """
    # Check if it's in our mapping
    if model_name in TRANSFORMERLENS_TO_HUGGINGFACE_MODEL_MAP:
        return TRANSFORMERLENS_TO_HUGGINGFACE_MODEL_MAP[model_name]

    # If it contains a slash, it's likely already a HuggingFace path
    if "/" in model_name:
        return model_name

    # Return as-is and hope it works
    return model_name


@dataclass
class HookInfo:
    """Information about a hook point in both TransformerLens and HuggingFace formats."""

    transformer_lens_name: str  # e.g., "blocks.5.hook_resid_post"
    layer_index: int  # e.g., 5
    hook_type: str  # e.g., "hook_resid_post"
    hf_module_path: str  # e.g., "model.layers.5"
    capture_output: bool = True  # Whether to capture the output (True) or input (False)
    output_index: Optional[int] = None  # If output is a tuple, which index to use


def parse_transformer_lens_hook(hook_name: str) -> Tuple[int, str]:
    """
    Parse a TransformerLens hook name into its components.

    Args:
        hook_name: TransformerLens hook name like "blocks.5.hook_resid_post"

    Returns:
        Tuple of (layer_index, hook_type)

    Raises:
        ValueError: If the hook name doesn't match the expected format
    """
    # Pattern for standard blocks.{layer}.{hook_type} format
    match = re.match(r"blocks\.(\d+)\.(.+)", hook_name)
    if not match:
        raise ValueError(
            f"Invalid TransformerLens hook name format: {hook_name}. "
            f"Expected format: blocks.{{layer}}.{{hook_type}}"
        )

    layer_index = int(match.group(1))
    hook_type = match.group(2)

    return layer_index, hook_type


# Patterns for HuggingFace-style transformer-layer module paths. The capture
# group is the layer index; an optional trailing suffix (e.g. ``.mlp``,
# ``.self_attn``) identifies a sublayer within the block.
_HF_LAYER_PATTERNS = [
    re.compile(r"^(?P<prefix>.*\.layers)\.(?P<layer>\d+)(?:\.(?P<suffix>.+))?$"),
    re.compile(r"^(?P<prefix>.*\.h)\.(?P<layer>\d+)(?:\.(?P<suffix>.+))?$"),
]


def parse_huggingface_hook(hook_name: str) -> Optional[Tuple[int, str, str]]:
    """
    Parse a HuggingFace-style hook name (a module path within the model).

    Examples:
        ``model.layers.5`` -> (5, "hook_resid_post", "model.layers.5")
        ``model.language_model.layers.17`` ->
            (17, "hook_resid_post", "model.language_model.layers.17")
        ``transformer.h.5`` -> (5, "hook_resid_post", "transformer.h.5")
        ``model.layers.5.mlp`` -> (5, "hook_mlp_out", "model.layers.5.mlp")
        ``model.layers.5.self_attn`` ->
            (5, "hook_attn_out", "model.layers.5.self_attn")

    Hooking on a transformer block module is equivalent to TransformerLens'
    ``hook_resid_post`` because the block's output is the residual stream that
    flows into the next block.

    Args:
        hook_name: A module path like ``model.layers.5`` or
            ``model.language_model.layers.17``.

    Returns:
        Tuple of (layer_index, hook_type, hf_module_path), or None if the
        hook_name doesn't look like a HuggingFace module path.
    """
    for pattern in _HF_LAYER_PATTERNS:
        match = pattern.match(hook_name)
        if match is None:
            continue
        layer_index = int(match.group("layer"))
        suffix = match.group("suffix")
        if suffix is None:
            hook_type = "hook_resid_post"
        elif suffix == "mlp":
            hook_type = "hook_mlp_out"
        elif suffix in ("self_attn", "attn", "attention"):
            hook_type = "hook_attn_out"
        else:
            # Unknown sublayer suffix; surface it as a hook_type so the wrapper
            # can decide whether it knows how to handle it.
            hook_type = f"hook_{suffix.replace('.', '_')}"
        return layer_index, hook_type, hook_name
    return None


def get_hf_module_path(
    layer_index: int,
    hook_type: str,
    model_type: str = "auto",
) -> Tuple[str, bool, Optional[int]]:
    """
    Get the HuggingFace module path for a given hook type.

    This function maps TransformerLens hook types to their corresponding HuggingFace
    module paths. Different model architectures may have different module structures.

    Args:
        layer_index: The layer index (0-indexed)
        hook_type: The TransformerLens hook type (e.g., "hook_resid_post")
        model_type: The model type for architecture-specific mappings.
                   "auto" will use common patterns that work for most models.

    Returns:
        Tuple of (hf_module_path, capture_output, output_index)
        - hf_module_path: Path to the HuggingFace module
        - capture_output: Whether to capture output (True) or input (False)
        - output_index: If output is a tuple, which index to use (None for direct output)

    Raises:
        NotImplementedError: If the hook type is not yet supported
    """
    # Most HuggingFace models follow the pattern: model.layers.{layer_index}
    # Some models use model.transformer.h.{layer_index} (GPT-2 style)

    if hook_type == "hook_resid_post":
        # Residual stream after the layer (output of the layer)
        # In HuggingFace, this is the output of the transformer layer
        # The output is typically a tuple where the first element is the hidden states
        return f"model.layers.{layer_index}", True, 0

    elif hook_type == "hook_resid_pre":
        # Residual stream before the layer (input to the layer)
        # We capture the input to the layer
        return f"model.layers.{layer_index}", False, None

    elif hook_type == "hook_mlp_in":
        # TransformerLens' block-level hook_mlp_in: the residual stream entering the MLP's
        # pre-norm (resid_mid), *not* the MLP's own input. Which module's input that is depends on
        # the architecture; the wrappers resolve it with resolve_hook_module. This path is the
        # common (Llama-style) one.
        return f"model.layers.{layer_index}.post_attention_layernorm", False, None

    elif hook_type == "mlp.hook_in":
        # The MLP's own input: the pre-MLP norm's output (interp-engine's mlp_in).
        return f"model.layers.{layer_index}.mlp", False, None

    elif hook_type == "mlp.hook_post":
        # MLP hidden activations ("neurons"). For mixture-of-experts MLPs the
        # wrapper recomputes per-expert activations from the experts module's
        # inputs; see HuggingFaceModelWrapper._moe_neuron_hook.
        return f"model.layers.{layer_index}.mlp.experts", True, None

    elif hook_type == "hook_mlp_out":
        # Output of the MLP sublayer
        # In most HuggingFace models, this is model.layers.{layer}.mlp
        return f"model.layers.{layer_index}.mlp", True, None

    elif hook_type == "hook_attn_out":
        # Output of the attention sublayer
        # In most HuggingFace models, this is model.layers.{layer}.self_attn
        return f"model.layers.{layer_index}.self_attn", True, 0

    elif hook_type.startswith("ln1.") or hook_type.startswith("ln2."):
        # Layer normalization hooks - these are more complex and vary by model
        raise NotImplementedError(
            f"Layer normalization hooks ({hook_type}) are not yet supported for HuggingFace models. "
            f"Please use TransformerLens for these hook types."
        )

    elif "hook_z" in hook_type:
        # Attention output before projection - complex, architecture-dependent
        raise NotImplementedError(
            f"Attention hook_z ({hook_type}) is not yet supported for HuggingFace models. "
            f"Please use TransformerLens for this hook type."
        )

    else:
        raise NotImplementedError(
            f"Hook type '{hook_type}' is not yet supported for HuggingFace models. "
            "Supported types: hook_resid_post, hook_resid_pre, hook_mlp_in, mlp.hook_in, "
            "hook_mlp_out, hook_attn_out, mlp.hook_post (mixture-of-experts). For other hooks use "
            "--model-backend transformer_lens or interp_engine."
        )


def transformer_lens_to_hf_hook(hook_name: str, model_type: str = "auto") -> HookInfo:
    """
    Build HookInfo from either a TransformerLens or HuggingFace-style hook name.

    Despite the name, this function accepts both:
      * TransformerLens-style names (e.g. ``blocks.5.hook_resid_post``), which
        are mapped to the canonical HuggingFace module path via
        :func:`get_hf_module_path`.
      * HuggingFace-style module paths (e.g. ``model.layers.5`` or
        ``model.language_model.layers.17``), which are used as-is. This is
        important for SAEs trained with metadata in HF format (common for
        multimodal architectures like Gemma 3 / PaliGemma).

    Args:
        hook_name: Either a TransformerLens hook name or an HF module path.
        model_type: The model type for architecture-specific mappings (only
            used for the TransformerLens path).

    Returns:
        HookInfo with all necessary information to hook into a HuggingFace
        model. ``transformer_lens_name`` is set to the original ``hook_name``
        so downstream code can use it as a stable activation-dict key.

    Example:
        >>> info = transformer_lens_to_hf_hook("blocks.5.hook_resid_post")
        >>> print(info.hf_module_path)  # "model.layers.5"
        >>> print(info.layer_index)      # 5
        >>> info = transformer_lens_to_hf_hook("model.language_model.layers.17")
        >>> print(info.hf_module_path)  # "model.language_model.layers.17"
        >>> print(info.layer_index)      # 17
        >>> print(info.hook_type)        # "hook_resid_post"
    """
    if hook_name.startswith("blocks."):
        layer_index, hook_type = parse_transformer_lens_hook(hook_name)
        hf_module_path, capture_output, output_index = get_hf_module_path(
            layer_index, hook_type, model_type
        )
        return HookInfo(
            transformer_lens_name=hook_name,
            layer_index=layer_index,
            hook_type=hook_type,
            hf_module_path=hf_module_path,
            capture_output=capture_output,
            output_index=output_index,
        )

    hf_parsed = parse_huggingface_hook(hook_name)
    if hf_parsed is not None:
        layer_index, hook_type, hf_module_path = hf_parsed
        # A trailing ``.output`` / ``.input`` names the capture SIDE, not a submodule, so it is
        # consumed here: ``hf_module_path`` must stay resolvable by ``get_submodule_by_path``, which
        # getattrs every dot-separated part. SAE metadata carries paths in this form (SAELens'
        # ``hf_hook_name`` is e.g. ``model.layers.5.pre_feedforward_layernorm.output``).
        capture_side = None
        for suffix, is_output in ((".output", True), (".input", False)):
            if hf_module_path.endswith(suffix):
                hf_module_path = hf_module_path[: -len(suffix)]
                hook_type = hook_type[: -len(suffix.replace(".", "_"))]
                capture_side = is_output
                break
        if hook_type == "hook":
            # The path named the block itself (e.g. model.layers.5.output).
            hook_type = "hook_resid_post"
        # For block-level hooks (hook_resid_post) and self_attn, HF transformer
        # blocks return a tuple whose first element is the hidden states.
        if hook_type in ("hook_resid_post", "hook_attn_out"):
            capture_output, output_index = True, 0
        elif hook_type == "hook_mlp_out":
            capture_output, output_index = True, None
        else:
            capture_output, output_index = True, None
        if capture_side is not None:
            capture_output = capture_side
            if not capture_side:
                output_index = None
        return HookInfo(
            transformer_lens_name=hook_name,
            layer_index=layer_index,
            hook_type=hook_type,
            hf_module_path=hf_module_path,
            capture_output=capture_output,
            output_index=output_index,
        )

    raise ValueError(
        f"Invalid hook name format: {hook_name!r}. Expected either a "
        f"TransformerLens hook name (e.g. 'blocks.5.hook_resid_post') or a "
        f"HuggingFace module path (e.g. 'model.layers.5' or "
        f"'model.language_model.layers.17')."
    )


def get_submodule_by_path(model: nn.Module, path: str) -> nn.Module:
    """
    Get a submodule from a model by its path string.

    Args:
        model: The HuggingFace model
        path: Dot-separated path to the submodule (e.g., "model.layers.5")

    Returns:
        The submodule at the specified path

    Raises:
        AttributeError: If the path doesn't exist in the model
    """
    parts = path.split(".")
    module: Any = model
    for part in parts:
        if part.isdigit():
            module = module[int(part)]
        else:
            module = getattr(module, part)
    return module


def detect_model_architecture(model: nn.Module) -> str:
    """
    Detect the model architecture from a HuggingFace model.

    Args:
        model: The HuggingFace model

    Returns:
        A string identifying the model architecture type
    """
    model_type = getattr(model.config, "model_type", "unknown")

    # Map model types to architecture categories
    architecture_map = {
        "llama": "llama",
        "mistral": "llama",  # Mistral uses Llama-style architecture
        "gemma": "gemma",
        "gemma2": "gemma",
        "paligemma": "gemma3",  # Gemma 3 multimodal (PaliGemma architecture)
        "gpt2": "gpt2",
        "gpt_neo": "gpt2",
        "gpt_neox": "gpt_neox",
        "pythia": "gpt_neox",
        "qwen2": "llama",
        "phi": "phi",
    }

    return architecture_map.get(model_type, "auto")


def get_layer_module_path(model: nn.Module, layer_index: int) -> str:
    """
    Get the path to a transformer layer in a HuggingFace model.

    Different model architectures use different paths to their transformer layers.
    This function attempts to find the correct path.

    Args:
        model: The HuggingFace model
        layer_index: The layer index

    Returns:
        The path to the transformer layer

    Raises:
        ValueError: If the layer path cannot be determined
    """
    # Try common patterns
    patterns = [
        f"model.layers.{layer_index}",  # Llama, Mistral, Gemma, Qwen2
        f"model.language_model.layers.{layer_index}",  # Gemma 3 (PaliGemma) multimodal
        f"transformer.h.{layer_index}",  # GPT-2
        f"gpt_neox.layers.{layer_index}",  # GPT-NeoX, Pythia
        f"model.decoder.layers.{layer_index}",  # Some encoder-decoder models
    ]

    for pattern in patterns:
        try:
            get_submodule_by_path(model, pattern)
            return pattern
        except (AttributeError, IndexError, KeyError):
            continue

    raise ValueError(
        f"Could not find transformer layer {layer_index} in model. "
        f"Tried patterns: {patterns}. "
        f"Model config type: {getattr(model.config, 'model_type', 'unknown')}"
    )


class UnservableHookError(NotImplementedError):
    """The HuggingFace backend cannot capture this hook on this model."""


def _mlp_module(layer: Any, layer_index: int) -> Any:
    for name in ("mlp", "feed_forward"):
        module = getattr(layer, name, None)
        if module is not None:
            return module
    raise ValueError(f"Cannot find the MLP module in layer {layer_index}")


def resolve_hook_module(
    layer: Any, hook_type: str, layer_index: int, looped: bool = False
) -> Any:
    """The module of one decoder ``layer`` whose input or output holds a block-level hook.

    The capture side (input or output) is ``HookInfo.capture_output``. Hook names follow
    TransformerLens:

    * ``hook_resid_pre`` / ``hook_resid_post``: the layer's input / output.
    * ``hook_mlp_in``: ``resid_mid``, the residual stream entering the MLP's pre-norm. That is the
      input of ``pre_feedforward_layernorm`` on sandwich-norm models (Gemma-2/3), the MLP's own
      input on models without a pre-MLP norm (OLMo-2/3), and the input of
      ``post_attention_layernorm`` / ``ln_2`` elsewhere. Refused on a looped model, whose MLP reads
      a mix of earlier block states rather than one residual stream.
    * ``mlp.hook_in``: the MLP's own input, after its pre-norm.
    * ``hook_mlp_out``: the MLP's output.
    * ``hook_attn_out``: the attention module's output.
    """
    if hook_type in ("hook_resid_post", "hook_resid_pre"):
        return layer
    if hook_type in ("hook_mlp_out", "mlp.hook_in"):
        return _mlp_module(layer, layer_index)
    if hook_type == "hook_mlp_in":
        if looped:
            raise UnservableHookError(
                f"blocks.{layer_index}.hook_mlp_in (resid_mid, the residual stream before the MLP's "
                "norm) does not exist on this looped model: its MLP reads a mix of earlier block "
                f"states. Use blocks.{layer_index}.mlp.hook_in for the MLP's input (after its norm)."
            )
        if hasattr(layer, "pre_feedforward_layernorm"):
            return layer.pre_feedforward_layernorm
        if hasattr(layer, "post_feedforward_layernorm"):
            # Norms after each sublayer and none before the MLP (OLMo-2/3): the MLP reads
            # resid_mid directly.
            return _mlp_module(layer, layer_index)
        for name in ("post_attention_layernorm", "ln_2"):
            if hasattr(layer, name):
                return getattr(layer, name)
        raise UnservableHookError(
            f"Cannot find the pre-MLP norm of layer {layer_index}, whose input is hook_mlp_in "
            f"(resid_mid). Use blocks.{layer_index}.mlp.hook_in for the MLP's input (after its "
            "norm), or --model-backend transformer_lens / interp_engine."
        )
    if hook_type == "hook_attn_out":
        for name in ("self_attn", "attention", "attn"):
            module = getattr(layer, name, None)
            if module is not None:
                return module
        raise ValueError(f"Cannot find the attention module in layer {layer_index}")
    raise UnservableHookError(
        f"Hook type {hook_type!r} is not supported by the HuggingFace backend."
    )
