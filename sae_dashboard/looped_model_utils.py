"""
Support for looped (weight-shared, multi-pass) transformers loaded with HuggingFace.

In a looped transformer such as Inkling 2 Mini (``model_type="inkling2_loop"``), a
contiguous range of physical decoder layers ("the core") runs several times per
forward pass with the same weights. A plain forward hook on one of those layers
fires once per pass, so hook names need to say which pass they mean.

We use *effective layer* indices, which count every layer application in order.
For Inkling 2 Mini (24 physical layers, core = layers 6-17, 3 passes):

    effective 0-5    -> physical 0-5   (prelude, pass 0)
    effective 6-17   -> physical 6-17  pass 0
    effective 18-29  -> physical 6-17  pass 1
    effective 30-41  -> physical 6-17  pass 2
    effective 42-47  -> physical 18-23 (coda, pass 0)

so ``blocks.24.hook_mlp_in`` is the MLP input of physical layer 12 on its second
pass. This matches how the model itself counts layers (``total_num_hidden_layers``
and the MTP head's ``target_layer_ids``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch.nn as nn


@dataclass(frozen=True)
class LoopConfig:
    num_physical_layers: int
    core_start: int  # first looped physical layer (inclusive)
    core_end: int  # last looped physical layer (exclusive)
    num_passes: int

    @property
    def core_size(self) -> int:
        return self.core_end - self.core_start

    @property
    def num_effective_layers(self) -> int:
        return self.num_physical_layers + (self.num_passes - 1) * self.core_size

    def effective_to_physical(self, effective_layer: int) -> Tuple[int, int]:
        """Map an effective layer index to (physical_layer, pass_index)."""
        if not 0 <= effective_layer < self.num_effective_layers:
            raise ValueError(
                f"Effective layer {effective_layer} out of range "
                f"[0, {self.num_effective_layers})"
            )
        if effective_layer < self.core_start:
            return effective_layer, 0
        rel = effective_layer - self.core_start
        if rel < self.num_passes * self.core_size:
            return self.core_start + rel % self.core_size, rel // self.core_size
        return effective_layer - (self.num_passes - 1) * self.core_size, 0

    def physical_to_effective(self, physical_layer: int, pass_index: int = 0) -> int:
        if self.core_start <= physical_layer < self.core_end:
            if not 0 <= pass_index < self.num_passes:
                raise ValueError(f"pass_index {pass_index} out of range")
            return physical_layer + pass_index * self.core_size
        if pass_index != 0:
            raise ValueError(f"Layer {physical_layer} is not looped; pass must be 0")
        if physical_layer < self.core_start:
            return physical_layer
        return physical_layer + (self.num_passes - 1) * self.core_size

    def is_looped(self, physical_layer: int) -> bool:
        return self.core_start <= physical_layer < self.core_end


def get_loop_config(model: nn.Module) -> Optional[LoopConfig]:
    """Return the LoopConfig of a HF model, or None if it isn't a looped model."""
    config: Any = getattr(model, "config", None)
    if config is None:
        return None
    text_config = getattr(config, "text_config", None) or config
    start = getattr(text_config, "loop_layer_index_start", None)
    end = getattr(text_config, "loop_layer_index_end", None)
    passes = getattr(text_config, "loop_num_passes", None)
    if start is None or end is None or passes is None:
        return None
    return LoopConfig(
        num_physical_layers=int(text_config.num_hidden_layers),
        core_start=int(start),
        core_end=int(end),
        num_passes=int(passes),
    )


class PassCounter:
    """
    Counts calls to modules within one forward pass so that a hook can act only
    on a chosen pass. ``reset()`` must run at the start of every forward; use
    ``attach_reset_hook`` on the top-level model for that.
    """

    def __init__(self) -> None:
        self.counts: Dict[int, int] = {}

    def reset(self) -> None:
        self.counts.clear()

    def tick(self, module: nn.Module) -> int:
        """Record a call to ``module``; return its 0-based call index in this forward."""
        key = id(module)
        idx = self.counts.get(key, 0)
        self.counts[key] = idx + 1
        return idx

    def attach_reset_hook(self, model: nn.Module):
        def _reset(module: nn.Module, args: Any, kwargs: Any = None) -> None:
            self.reset()

        return model.register_forward_pre_hook(_reset)


def register_pass_hook(
    module: nn.Module,
    pass_index: int,
    fn: Callable[[nn.Module, Any, Any], Any],
    counter: PassCounter,
):
    """
    Register a forward hook on ``module`` that calls ``fn(module, input, output)``
    only on the ``pass_index``-th call to ``module`` in the current forward.
    The counter must be reset at the start of each forward.

    If several hooks need the same module, each must use its *own* counter, or
    share one ``tick`` per call; to keep it simple, give every hook its own counter
    and reset them all from one pre-hook on the root model.
    """

    def hook(mod: nn.Module, inp: Any, out: Any) -> Any:
        if counter.tick(mod) == pass_index:
            return fn(mod, inp, out)
        return None

    return module.register_forward_hook(hook)


def make_counters_reset_hook(model: nn.Module, counters: List[PassCounter]):
    def _reset(module: nn.Module, args: Any) -> None:
        for c in counters:
            c.reset()

    return model.register_forward_pre_hook(_reset)
