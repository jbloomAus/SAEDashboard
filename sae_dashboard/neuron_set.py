"""
NeuronSet: model neurons (units of one hook's activation) as a dashboard "encoder".

A neuron's activation on a token is the raw value of that index of the hook's activation. The
usual target is MLP neurons at ``blocks.{L}.mlp.hook_post`` (the default, which for gated MLPs is
``act_fn(gate) * up``), ``blocks.{L}.mlp.hook_pre`` (the gate pre-activation) or
``blocks.{L}.mlp.hook_pre_linear`` (the "up" projection of a gated MLP), but any hook name works.

Neurons go through the same pipeline as vectors (``VectorVisRunner`` -> ``VectorDataGenerator``
-> ``NeuronpediaConverter``), so the output is the same ``batch-*.json`` Neuronpedia format, with
the feature index equal to the neuron index within the layer.

Interface (shared with ``VectorSet``):

* ``NeuronSet(hook_name, neuron_indices, d_in, ...)``
* ``encode_subset(acts, indices)`` -> ``sign * acts[..., indices]``. Indices are neuron indices in
  the layer. Nothing of width d_in x d_in (e.g. one-hot vectors) is ever built, so this works for
  very wide layers (e.g. MoE layers with 128 experts x 1152 units = 147,456 neurons).
* ``output_directions(indices, model)`` -> ``sign * W_out[layer][indices]`` [n, d_model] for MLP
  hooks (for ``hook_pre`` / ``hook_pre_linear`` this is an approximation: it ignores the
  nonlinearity and, for gated MLPs, the other branch), ``W_O`` rows for ``hook_z``, one-hots for
  residual-like hooks, and None (empty logits) when the model can't supply the weights.
* ``input_directions(indices)`` -> None (a neuron is trivially aligned with itself; the
  neuron-alignment table is filled with the neuron's own index).

The model passed to ``output_directions`` can be a ``HookedTransformer`` or any wrapper whose
``forward(tokens, return_logits=False)`` returns ``{hook_name: acts[batch, seq, n]}``; ``W_out`` /
``W_O`` / ``W_U`` are looked up as attributes and are optional.

``activation_sign=-1`` negates activations (and output directions), so a second run gives the
most negative examples of signed (e.g. gated) neurons.
"""

from dataclasses import dataclass
from typing import Any, Sequence

import torch
from torch import Tensor

from sae_dashboard.hook_directions import hook_layer, units_to_resid

DEFAULT_NEURON_HOOK_TEMPLATE = "blocks.{layer}.mlp.hook_post"


@dataclass
class NeuronSetConfig:
    hook_name: str
    hook_layer: int | None
    d_in: int
    activation_sign: int
    model_name: str
    dtype: str
    device: str


class NeuronSet:
    def __init__(
        self,
        hook_name: str,
        neuron_indices: Sequence[int] | None,
        d_in: int,
        activation_sign: int = 1,
        model_name: str = "",
        device: str = "cpu",
        dtype: str = "float32",
        approximate_pre_output_directions: bool = True,
    ):
        """
        Args:
            hook_name: Hook to read neurons from, e.g. ``blocks.5.mlp.hook_post``.
            neuron_indices: The neurons (indices into the hook's last dim) to make dashboards
                for. None means all ``d_in`` neurons.
            d_in: Width of the hook's activation (e.g. d_mlp). Used to validate indices.
            activation_sign: 1 (default) or -1. With -1 activations are negated, so the
                dashboards show the most negative examples.
            model_name: Model name, for output metadata.
            device: Device the selected activations are moved to.
            dtype: Dtype of the selected activations.
            approximate_pre_output_directions: For ``hook_pre`` / ``hook_pre_linear``, use the
                neuron's ``W_out`` row as its output direction (an approximation). If False,
                logits are left empty for those hooks.
        """
        if activation_sign not in (1, -1):
            raise ValueError(f"activation_sign must be 1 or -1, got {activation_sign}")
        if neuron_indices is None:
            neuron_indices = range(d_in)
        indices = [int(i) for i in neuron_indices]
        bad = [i for i in indices if i < 0 or i >= d_in]
        if bad:
            raise ValueError(
                f"neuron indices out of range for d_in={d_in}: {bad[:5]}"
                + (" ..." if len(bad) > 5 else "")
            )
        self.neuron_indices = indices
        self.approximate_pre_output_directions = approximate_pre_output_directions
        self.cfg = NeuronSetConfig(
            hook_name=hook_name,
            hook_layer=hook_layer(hook_name),
            d_in=d_in,
            activation_sign=activation_sign,
            model_name=model_name,
            dtype=dtype,
            device=device,
        )

    @classmethod
    def for_layer(
        cls,
        layer: int,
        d_in: int,
        neuron_indices: Sequence[int] | None = None,
        hook_template: str = DEFAULT_NEURON_HOOK_TEMPLATE,
        **kwargs: Any,
    ) -> "NeuronSet":
        """Build a NeuronSet for ``hook_template.format(layer=layer)``."""
        return cls(
            hook_name=hook_template.format(layer=layer),
            neuron_indices=neuron_indices,
            d_in=d_in,
            **kwargs,
        )

    @property
    def hook_name(self) -> str:
        return self.cfg.hook_name

    @property
    def d_in(self) -> int:
        return self.cfg.d_in

    @property
    def activation_sign(self) -> int:
        return self.cfg.activation_sign

    @property
    def device(self) -> torch.device:
        return torch.device(self.cfg.device)

    def default_feature_indices(self) -> list[int]:
        return list(self.neuron_indices)

    def encode_subset(self, acts: Tensor, indices: Sequence[int]) -> Tensor:
        """``sign * acts[..., indices]`` -> [..., len(indices)]. Only the selected slice is copied."""
        idx = torch.as_tensor(list(indices), dtype=torch.long, device=acts.device)
        selected = acts.index_select(-1, idx)
        if self.cfg.activation_sign == -1:
            selected = -selected
        return selected

    def input_directions(self, indices: Sequence[int]) -> Tensor | None:
        return None

    def output_directions(self, indices: Sequence[int], model: Any) -> Tensor | None:
        dirs = units_to_resid(
            indices,
            self.cfg.hook_name,
            model,
            approximate_mlp_pre=self.approximate_pre_output_directions,
        )
        if dirs is None:
            return None
        return dirs * self.cfg.activation_sign
