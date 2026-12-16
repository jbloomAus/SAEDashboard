"""
The encoder interface used by the vector / neuron dashboard pipeline.

``VectorDataGenerator`` and ``VectorVisRunner`` only talk to the encoder through this protocol,
so ``VectorSet`` (dot products with directions) and ``NeuronSet`` (raw neuron values) share one
code path. See ``sae_dashboard.vector_set`` and ``sae_dashboard.neuron_set`` for details.

The model can be a TransformerLens ``HookedTransformer`` (wrapped in ``TransformerLensWrapper``
by the runner) or any wrapper satisfying ``ActivationModel``: ``forward(tokens,
return_logits=False)`` returning ``{hook_name: acts[batch, seq, n]}`` plus an
``activation_config.primary_hook_point``. ``W_U`` / ``W_out`` / ``W_O`` are optional; without
them logits are left empty.
"""

from typing import Any, Dict, Protocol, Sequence, runtime_checkable

import torch
from torch import Tensor


@runtime_checkable
class DashboardEncoder(Protocol):
    @property
    def hook_name(self) -> str: ...

    @property
    def d_in(self) -> int: ...

    @property
    def device(self) -> torch.device: ...

    def default_feature_indices(self) -> list[int]: ...

    def encode_subset(self, acts: Tensor, indices: Sequence[int]) -> Tensor: ...

    def input_directions(self, indices: Sequence[int]) -> Tensor | None: ...

    def output_directions(
        self, indices: Sequence[int], model: Any
    ) -> Tensor | None: ...


@runtime_checkable
class ActivationModel(Protocol):
    activation_config: Any

    def forward(
        self, tokens: Tensor, return_logits: bool = True
    ) -> Dict[str, Tensor]: ...
