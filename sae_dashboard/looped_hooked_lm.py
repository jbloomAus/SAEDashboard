"""
A SAELens-compatible ``HookedRootModule`` for HuggingFace models, including looped
(multi-pass) models such as Inkling 2 Mini.

SAELens' own ``HookedProxyLM`` names hooks by module path and hooks every call to
a module, which is ambiguous for looped models where one module runs several times
per forward. This class takes TransformerLens-style hook names whose layer index is
an *effective* layer (see ``looped_model_utils``), e.g. ``blocks.24.hook_mlp_in``,
and fires each hook only on the matching pass.

Pass it to SAELens as ``override_model`` (``LanguageModelSAETrainingRunner``) or to
``ActivationsStore``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Set

import torch
import torch.nn as nn
from sae_lens.load_model import (
    HookedProxyLM,
    Output,
    StopForward,
    _extract_logits_from_output,
    lm_cross_entropy_loss,
)
from transformer_lens.hook_points import HookPoint

from sae_dashboard.hook_utils import (
    HookInfo,
    get_layer_module_path,
    get_submodule_by_path,
    transformer_lens_to_hf_hook,
)
from sae_dashboard.looped_model_utils import (
    LoopConfig,
    PassCounter,
    get_loop_config,
    register_pass_hook,
)


class LoopedHookedProxyLM(HookedProxyLM):
    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        hook_names: List[str],
    ):
        if not hook_names:
            raise ValueError("LoopedHookedProxyLM needs an explicit list of hook_names")
        self.loop_config: Optional[LoopConfig] = get_loop_config(model)
        super().__init__(model, tokenizer, hook_names=hook_names)

    # Called from HookedProxyLM.__init__
    def setup(self):  # type: ignore[override]
        self.mod_dict = {}
        self.named_modules_dict: Dict[str, nn.Module] = {}
        self.hook_dict: Dict[str, HookPoint] = {}
        self._counters: List[PassCounter] = []
        self._stop_after: Optional[Set[str]] = None
        self._seen: Set[str] = set()

        layer_template = get_layer_module_path(self.model, 0)[: -len(".0")] + ".{}"
        assert self._allowed_hook_names is not None
        for name in sorted(self._allowed_hook_names):
            info = transformer_lens_to_hf_hook(name)
            if self.loop_config is not None:
                physical, pass_index = self.loop_config.effective_to_physical(
                    info.layer_index
                )
            else:
                physical, pass_index = info.layer_index, 0
            layer: Any = get_submodule_by_path(
                self.model, layer_template.format(physical)
            )
            if info.hook_type in ("hook_resid_post", "hook_resid_pre"):
                module = layer
            elif info.hook_type in ("hook_mlp_in", "hook_mlp_out"):
                module = layer.mlp
            elif info.hook_type == "hook_attn_out":
                module = layer.self_attn
            else:
                raise NotImplementedError(f"Unsupported hook type in {name!r}")

            hook_point = HookPoint()
            hook_point.name = name  # type: ignore

            def fn(
                mod: nn.Module,
                inp: Any,
                out: Any,
                hp: HookPoint = hook_point,
                info: HookInfo = info,
                hook_name: str = name,
            ):
                if info.capture_output:
                    act = (
                        out[info.output_index]
                        if isinstance(out, tuple) and info.output_index is not None
                        else out
                    )
                else:
                    act = inp[0] if isinstance(inp, tuple) else inp
                new_act = hp(act)
                self._seen.add(hook_name)
                if self._stop_after is not None and self._stop_after <= self._seen:
                    raise StopForward()
                # Allow output-replacing hooks for output hooks only
                if info.capture_output and new_act is not act:
                    if isinstance(out, tuple) and info.output_index is not None:
                        out = list(out)
                        out[info.output_index] = new_act
                        return tuple(out)
                    return new_act
                return None

            counter = PassCounter()
            self._counters.append(counter)
            register_pass_hook(module, pass_index, fn, counter)

            self.hook_dict[name] = hook_point
            self.mod_dict[name] = hook_point
            self.named_modules_dict[name] = module

        def _reset(module: nn.Module, args: Any) -> None:
            for c in self._counters:
                c.reset()
            self._seen = set()

        self.model.register_forward_pre_hook(_reset)

    def forward(  # type: ignore[override]
        self,
        tokens: torch.Tensor,
        return_type: Literal["both", "logits"] = "logits",
        loss_per_token: bool = False,
        stop_at_layer: Optional[int] = None,
        _names_filter: Optional[List[str]] = None,
        **kwargs: Any,
    ):
        if return_type not in ("both", "logits"):
            raise NotImplementedError("Only return_type 'both' or 'logits'")
        if stop_at_layer is not None and _names_filter:
            if return_type != "logits":
                raise NotImplementedError("stop_at_layer needs return_type='logits'")
            self._stop_after = set(_names_filter)
        device = next(self.model.parameters()).device
        try:
            output = self.model(input_ids=tokens.to(device), use_cache=False)
            logits = _extract_logits_from_output(output)
        except StopForward:
            return None
        finally:
            self._stop_after = None

        if return_type == "logits":
            return logits
        if logits is None:
            raise ValueError("return_type='both' requires logits")
        tokens = tokens.to(logits.device)
        loss = lm_cross_entropy_loss(logits, tokens, per_token=loss_per_token)
        return Output(logits, loss)
