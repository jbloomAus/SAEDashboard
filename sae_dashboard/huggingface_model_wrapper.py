"""
HuggingFace model wrapper for SAE Dashboard.

This module provides a wrapper for HuggingFace Transformers models that provides
a standardized interface compatible with SAE Dashboard's feature data generation,
without requiring TransformerLens.
"""

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from jaxtyping import Float, Int
from torch import Tensor
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from sae_dashboard.hook_utils import (
    HookInfo,
    detect_model_architecture,
    get_layer_module_path,
    get_submodule_by_path,
    transformer_lens_to_hf_hook,
)
from sae_dashboard.looped_model_utils import (
    LoopConfig,
    PassCounter,
    get_loop_config,
    make_counters_reset_hook,
    register_pass_hook,
)

DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


@dataclass
class HFActivationConfig:
    """Configuration for which activations to capture during forward pass."""

    primary_hook_point: (
        str  # TransformerLens-style hook name, e.g., "blocks.5.hook_resid_post"
    )
    auxiliary_hook_points: List[str]  # Additional hook points to capture


class StopForward(Exception):
    """Exception used to stop the forward pass early."""

    pass


class HuggingFaceModelWrapper(nn.Module):
    """
    Wrapper for HuggingFace Transformers models that provides a standardized interface
    compatible with SAE Dashboard's feature data generation.

    This wrapper mimics the interface of TransformerLensWrapper but uses native
    HuggingFace models and PyTorch hooks instead of TransformerLens.

    Args:
        model: A HuggingFace causal LM (PreTrainedModel) instance
        tokenizer: The tokenizer for the model
        activation_config: Configuration specifying which activations to capture
        dtype: The data type to use for activations
    """

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        activation_config: HFActivationConfig,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.model = model
        self._tokenizer = tokenizer
        self.activation_config = activation_config
        self.dtype = dtype

        # Parse hook points
        self.primary_hook_info = transformer_lens_to_hf_hook(
            activation_config.primary_hook_point
        )
        self.auxiliary_hook_infos = [
            transformer_lens_to_hf_hook(hp)
            for hp in activation_config.auxiliary_hook_points
        ]

        # Looped (weight-shared, multi-pass) models: hook-name layer indices are
        # *effective* layers, mapped to (physical layer, pass). See
        # sae_dashboard/looped_model_utils.py.
        self.loop_config: Optional[LoopConfig] = get_loop_config(model)

        # Determine layer for early stopping (an effective layer for looped models)
        self.hook_layer = self.primary_hook_info.layer_index

        # Detect model architecture and get layer path pattern
        self.model_architecture = detect_model_architecture(model)
        self._layer_path_template = self._detect_layer_path_template()

        # Get the unembedding matrix for logits computation
        self._W_U = self._get_unembed_matrix()

    def _detect_layer_path_template(self) -> str:
        """Detect the path template to transformer layers."""
        try:
            path = get_layer_module_path(self.model, 0)
            # Replace the layer index with a placeholder
            return re.sub(r"\.\d+$", ".{}", path)
        except ValueError:
            # Default to common pattern
            return "model.layers.{}"

    def _get_layer_module(self, layer_index: int) -> nn.Module:
        """Get the transformer layer module at the given (physical) index."""
        path = self._layer_path_template.format(layer_index)
        return get_submodule_by_path(self.model, path)

    def _physical_layer_and_pass(self, layer_index: int) -> Tuple[int, int]:
        """Map a hook-name layer index to (physical layer, pass index)."""
        if self.loop_config is None:
            return layer_index, 0
        return self.loop_config.effective_to_physical(layer_index)

    def _get_unembed_matrix(self) -> Tensor:
        """Get the unembedding (lm_head) weight matrix."""
        # Try direct lm_head access
        model: Any = self.model
        if hasattr(model, "lm_head"):
            return model.lm_head.weight.data.T  # (d_model, vocab_size)
        # Try language_model.lm_head for multimodal models (e.g., Gemma 3)
        elif hasattr(model, "language_model") and hasattr(
            model.language_model, "lm_head"
        ):
            return model.language_model.lm_head.weight.data.T
        # Try get_output_embeddings
        elif hasattr(model, "get_output_embeddings"):
            output_embeddings = model.get_output_embeddings()
            if output_embeddings is not None:
                return output_embeddings.weight.data.T
        raise ValueError("Could not find unembedding matrix in model")

    @property
    def W_U(self) -> Tensor:
        """The unembedding matrix (d_model, vocab_size)."""
        return self._W_U

    @property
    def W_out(self):
        """MLP output weights - used for computing residual directions."""
        # This is architecture-dependent and may not be directly accessible
        # Return None for now; most SAE hooks are on residual stream where this isn't needed
        return None

    @property
    def W_O(self):
        """Attention output weights - used for computing residual directions."""
        # This is architecture-dependent and complex to extract
        # Return None for now; most SAE hooks are on residual stream where this isn't needed
        return None

    @property
    def tokenizer(self):
        """The tokenizer for this model."""
        return self._tokenizer

    @torch.inference_mode()
    def forward(
        self,
        tokens: Int[Tensor, "batch seq"],
        return_logits: bool = True,
    ) -> Dict[str, Tensor]:
        """
        Execute a forward pass and capture activations at specified hook points.

        Args:
            tokens: Input token IDs of shape (batch, seq_length)
            return_logits: Whether to include output logits in the result

        Returns:
            Dictionary mapping hook point names to activation tensors
        """
        activation_dict: Dict[str, Tensor] = {}
        handles: List[torch.utils.hooks.RemovableHandle] = []

        # Move tokens to model device
        device = next(self.model.parameters()).device
        tokens = tokens.to(device)
        self._batch_shape = tuple(tokens.shape)

        try:
            # Register hooks for all hook points we need to capture
            all_hook_infos = [self.primary_hook_info] + self.auxiliary_hook_infos

            counters: List[PassCounter] = []
            for hook_info in all_hook_infos:
                handle = self._register_activation_hook(
                    hook_info, activation_dict, counters
                )
                handles.append(handle)

            # Register hook for early stopping after the target layer
            stop_handle = self._register_stop_hook(counters)
            handles.append(stop_handle)

            # Pass counters must restart at every forward. Registered last so it
            # runs right before the model's own forward.
            handles.append(make_counters_reset_hook(self.model, counters))

            # Run forward pass
            try:
                self.model(input_ids=tokens, output_hidden_states=False)
            except StopForward:
                # Expected - we stopped early
                pass

        finally:
            # Always remove hooks
            for handle in handles:
                handle.remove()

        # Add logits to output if requested
        # Note: We won't have logits if we stopped early, which is expected
        if return_logits and "output" not in activation_dict:
            # If we need logits, we'd need to run a full forward pass
            # For now, we skip this as it's not always needed
            pass

        return activation_dict

    def _register_activation_hook(
        self,
        hook_info: HookInfo,
        activation_dict: Dict[str, Tensor],
        counters: Optional[List[PassCounter]] = None,
    ) -> torch.utils.hooks.RemovableHandle:
        """Register a hook to capture activations."""

        # Get the module to hook
        module = self._get_module_for_hook(hook_info)
        _, pass_index = self._physical_layer_and_pass(hook_info.layer_index)

        def capture_fn(module: nn.Module, input: Any, output: Any) -> None:
            if hook_info.capture_output:
                # Capture output
                if isinstance(output, tuple) and hook_info.output_index is not None:
                    act = output[hook_info.output_index]
                else:
                    act = output
            else:
                # Capture input
                if isinstance(input, tuple):
                    act = input[0]
                else:
                    act = input

            # Ensure tensor and correct dtype
            if isinstance(act, Tensor):
                activation_dict[hook_info.transformer_lens_name] = act.to(self.dtype)

        hook_fn = (
            self._moe_neuron_hook(hook_info, activation_dict)
            if hook_info.hook_type == "mlp.hook_post"
            else capture_fn
        )

        if self.loop_config is None:
            return module.register_forward_hook(hook_fn)
        counter = PassCounter()
        if counters is not None:
            counters.append(counter)
        return register_pass_hook(module, pass_index, hook_fn, counter)

    def _moe_neuron_hook(
        self, hook_info: HookInfo, activation_dict: Dict[str, Tensor]
    ) -> Any:
        """
        Forward hook for a mixture-of-experts ``experts`` module (HF
        ``*Experts(hidden_states, top_k_index, top_k_weights)`` convention, with
        3D ``gate_up_proj``/``down_proj`` params and an ``_apply_gate`` method).

        Neuron ``e * d_ff + u`` is hidden unit ``u`` of expert ``e`` after the
        gated activation and before ``down_proj``, *not* scaled by the routing
        weight. Tokens not routed to expert ``e`` get 0 for all its neurons.
        Result shape: [batch, seq, n_experts * d_ff].
        """

        def hook_fn(module: nn.Module, input: Any, output: Any) -> None:
            experts: Any = module
            hidden_states, top_k_index = input[0], input[1]
            n_experts = int(experts.gate_up_proj.shape[0])
            d_ff = int(experts.down_proj.shape[-1])
            n_tokens = hidden_states.shape[0]
            acts = torch.zeros(
                n_tokens, n_experts, d_ff, dtype=self.dtype, device=hidden_states.device
            )
            for expert_idx in torch.unique(top_k_index).tolist():
                if expert_idx >= n_experts:
                    continue
                token_idx = (
                    (top_k_index == expert_idx).any(dim=-1).nonzero().squeeze(-1)
                )
                gate_up = torch.nn.functional.linear(
                    hidden_states[token_idx], experts.gate_up_proj[expert_idx]
                )
                acts[token_idx, expert_idx] = experts._apply_gate(gate_up).to(
                    self.dtype
                )
            batch, seq = self._batch_shape
            activation_dict[hook_info.transformer_lens_name] = acts.view(
                batch, seq, n_experts * d_ff
            )

        return hook_fn

    def _register_stop_hook(
        self, counters: Optional[List[PassCounter]] = None
    ) -> torch.utils.hooks.RemovableHandle:
        """Register a hook to stop the forward pass after the target layer."""
        # Get the module after which we want to stop
        physical_layer, pass_index = self._physical_layer_and_pass(self.hook_layer)
        layer_module = self._get_layer_module(physical_layer)

        def stop_hook(module: nn.Module, input: Any, output: Any) -> None:
            raise StopForward()

        if self.loop_config is None:
            return layer_module.register_forward_hook(stop_hook)
        counter = PassCounter()
        if counters is not None:
            counters.append(counter)
        return register_pass_hook(layer_module, pass_index, stop_hook, counter)

    def _get_module_for_hook(self, hook_info: HookInfo) -> nn.Module:
        """Get the module to register a hook on based on hook info."""
        hook_type = hook_info.hook_type
        physical_layer, _ = self._physical_layer_and_pass(hook_info.layer_index)

        if hook_type in ["hook_resid_post", "hook_resid_pre"]:
            # For residual stream hooks, we hook the entire layer
            return self._get_layer_module(physical_layer)

        elif hook_type in ("hook_mlp_out", "hook_mlp_in"):
            # hook_mlp_in captures the MLP's input (hook_info.capture_output=False),
            # hook_mlp_out its output.
            # Hook the MLP sublayer
            layer: Any = self._get_layer_module(physical_layer)
            if hasattr(layer, "mlp"):
                return layer.mlp
            elif hasattr(layer, "feed_forward"):
                return layer.feed_forward
            else:
                raise ValueError(f"Cannot find MLP module in layer {physical_layer}")

        elif hook_type == "mlp.hook_post":
            layer: Any = self._get_layer_module(physical_layer)
            mlp = getattr(layer, "mlp", None)
            if mlp is None or not hasattr(mlp, "experts"):
                raise NotImplementedError(
                    "mlp.hook_post is only supported for mixture-of-experts MLPs "
                    "with an `experts` submodule"
                )
            return mlp.experts

        elif hook_type == "hook_attn_out":
            # Hook the attention sublayer
            layer: Any = self._get_layer_module(physical_layer)
            if hasattr(layer, "self_attn"):
                return layer.self_attn
            elif hasattr(layer, "attention"):
                return layer.attention
            else:
                raise ValueError(
                    f"Cannot find attention module in layer {physical_layer}"
                )

        # Any other hook type: the parser has already resolved the module path, and
        # ``parse_huggingface_hook`` surfaces unrecognised suffixes as a hook_type precisely so the
        # wrapper can decide whether it knows how to handle it. Resolve the path it handed us.
        elif hook_info.hf_module_path:
            return get_submodule_by_path(self.model, hook_info.hf_module_path)

        else:
            raise NotImplementedError(
                f"Hook type '{hook_type}' is not yet supported for HuggingFace models"
            )


def to_resid_direction_hf(
    direction: Float[Tensor, "feats d_in"],
    model: HuggingFaceModelWrapper,
) -> Float[Tensor, "feats d_model"]:
    """
    Convert a direction to residual stream space for HuggingFace models.

    For most residual stream hooks (hook_resid_post, hook_resid_pre), the direction
    is already in residual stream space. For other hooks, additional transformations
    may be needed.

    Args:
        direction: The direction tensor of shape (feats, d_in)
        model: The HuggingFaceModelWrapper instance

    Returns:
        The direction in residual stream space
    """
    hook_point = model.activation_config.primary_hook_point
    # Use the parsed hook_type (which normalises both TL-style hook names and
    # HF-style module paths) rather than substring-matching the raw hook_point,
    # because HF-style paths like ``model.language_model.layers.17`` don't
    # contain the substrings ``resid`` / ``_out``.
    hook_type = model.primary_hook_info.hook_type

    if "resid" in hook_type or "_out" in hook_type or "hook_mlp_in" in hook_type:
        return direction

    # A hook named by MODULE PATH rather than by TransformerLens convention yields a hook_type no
    # substring above matches (e.g. ``hook_pre_feedforward_layernorm``, a sublayer input). Decide it
    # by WIDTH: a direction already d_model wide is in residual space and needs no transformation.
    # This is only safe because z-space (attention hook_z) directions cannot reach this function:
    # sae_vis_runner refuses DFA when use_huggingface is set. If HF-path DFA is added, this check
    # needs an explicit z-space branch.
    if (
        model.primary_hook_info.hf_module_path
        and direction.shape[-1] == model.W_U.shape[0]
    ):
        return direction

    # For other hook types, we would need to apply transformations
    # This is currently not fully implemented for HuggingFace models
    # as it requires extracting specific weight matrices
    raise NotImplementedError(
        f"Direction transformation for hook point '{hook_point}' "
        f"(hook_type={hook_type!r}) is not yet implemented for HuggingFace "
        f"models. Use TransformerLens for non-residual hooks."
    )


def load_huggingface_model(
    model_name: str,
    device: str = "cuda",
    dtype: str = "float32",
    **kwargs: Any,
) -> Tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """
    Load a HuggingFace model and tokenizer.

    Args:
        model_name: The model name or path (HuggingFace model ID)
        device: The device to load the model on
        dtype: The data type for the model weights
        **kwargs: Additional arguments passed to from_pretrained

    Returns:
        Tuple of (model, tokenizer)
    """
    torch_dtype = DTYPES.get(dtype, torch.float32)

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Set up padding token if not present
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Load model
    model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch_dtype,
        device_map=device if device != "cpu" else None,
        **kwargs,
    )

    if device == "cpu":
        # PreTrainedModel.to is wrapped with functools.wraps(nn.Module.to), which
        # pyright reads as an unbound function.
        model = model.to(device)  # pyright: ignore[reportArgumentType]

    model.eval()

    return model, tokenizer


def create_huggingface_wrapper(
    model_name_or_model: str | PreTrainedModel,
    hook_point: str,
    auxiliary_hook_points: Optional[List[str]] = None,
    device: str = "cuda",
    dtype: str = "float32",
    tokenizer: Optional[PreTrainedTokenizerBase] = None,
    **kwargs: Any,
) -> HuggingFaceModelWrapper:
    """
    Create a HuggingFaceModelWrapper from a model name or existing model.

    Args:
        model_name_or_model: Either a model name string or a PreTrainedModel instance
        hook_point: The primary TransformerLens-style hook point
        auxiliary_hook_points: Additional hook points to capture
        device: Device to use (if loading from name)
        dtype: Data type to use
        tokenizer: Optional tokenizer (required if model is passed directly)
        **kwargs: Additional arguments for model loading

    Returns:
        HuggingFaceModelWrapper instance
    """
    if isinstance(model_name_or_model, str):
        model, tokenizer = load_huggingface_model(
            model_name_or_model, device=device, dtype=dtype, **kwargs
        )
    else:
        model = model_name_or_model
        if tokenizer is None:
            raise ValueError("tokenizer must be provided when passing a model directly")

    activation_config = HFActivationConfig(
        primary_hook_point=hook_point,
        auxiliary_hook_points=auxiliary_hook_points or [],
    )

    torch_dtype = DTYPES.get(dtype, torch.float32)

    return HuggingFaceModelWrapper(
        model=model,
        tokenizer=tokenizer,
        activation_config=activation_config,
        dtype=torch_dtype,
    )
