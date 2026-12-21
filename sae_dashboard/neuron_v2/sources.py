"""Neuron sources: where a model's neurons are and how to read them during a forward pass.

A source patches the model's MLP modules so that, in each forward pass, it calls
``source.proc(li, g, u, a, mask)`` once per dashboard layer, before the MLP's output is used:

- ``li``: index into ``source.layer_ids`` (the dashboard layers, e.g. effective layers),
- ``g``, ``u``, ``a``: gate, up and activation, shape [B, T, N] (model dtype),
- ``mask``: None (every neuron is computed on every token), or a bool [B, T, N] tensor that
  says on which tokens each neuron exists (MoE: the tokens routed to its expert).

Two sources:

- :class:`DenseMLPSource`: gated MLPs with ``gate_proj``, ``up_proj``, ``down_proj`` and
  ``act_fn`` (Llama, Qwen, Gemma, ...). Neuron ``n`` is column ``n`` of the MLP.
- :class:`MoEExpertSource`: mixture-of-experts blocks with a router ``gate(x) -> (logits,
  weights, top_k_index)`` and ``experts`` holding 3D ``gate_up_proj`` [E, 2F, D] and
  ``down_proj`` [E, D, F] (Qwen3-MoE and Inkling 2 style). Neuron ``e * F + u`` is hidden
  unit ``u`` of expert ``e``. For looped models each visit (pass through a looped layer) is a
  layer of its own, numbered as effective layers (see ``looped_model_utils``).
"""

from __future__ import annotations

from typing import Any, Callable, Optional

import torch
import torch.nn.functional as F
from torch import nn

from sae_dashboard.looped_model_utils import get_loop_config

ProcFn = Callable[
    [int, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]], None
]


class StopForward(Exception):
    """Raised by a source after its last layer, to skip the rest of the forward pass."""


def find_decoder(model: nn.Module) -> nn.Module:
    """The module that holds ``embed_tokens`` and the ``layers`` list."""
    for _, mod in model.named_modules():
        if hasattr(mod, "embed_tokens") and isinstance(
            getattr(mod, "layers", None), nn.ModuleList
        ):
            return mod
    raise ValueError("No decoder with embed_tokens and a layers ModuleList found")


class NeuronSource:
    """Base class. Subclasses set the attributes below and patch the model in __init__."""

    kind: str = ""
    layer_ids: list[int]
    n_neurons: int
    per_neuron_mask: bool = False
    act_fn_name: str = ""

    def __init__(self) -> None:
        self.proc: ProcFn | None = None
        self.stop_after_last = False

    def reset(self) -> None:
        """Called before each forward pass."""

    def down_columns(self, li: int, lo: int, hi: int) -> torch.Tensor:
        """Residual-space output directions of neurons lo..hi-1 of layer li, [D, hi - lo]."""
        raise NotImplementedError

    def post_scale(self, li: int, ones: torch.Tensor) -> torch.Tensor:
        """Per-dimension scale applied to the MLP output before the residual (float32 [D])."""
        return torch.ones(ones.shape[-1], device=ones.device)

    def meta(self) -> dict[str, Any]:
        return {"source": self.kind}


class DenseMLPSource(NeuronSource):
    """Every MLP of a dense model; layer li is decoder layer li."""

    kind = "dense_mlp"

    def __init__(self, model: nn.Module, layers: list[int] | None = None):
        super().__init__()
        self.decoder = find_decoder(model)
        all_layers: Any = self.decoder.layers
        self.mlps: list[Any] = [layer.mlp for layer in all_layers]
        for mlp in self.mlps:
            if not (
                hasattr(mlp, "gate_proj")
                and hasattr(mlp, "up_proj")
                and hasattr(mlp, "act_fn")
            ):
                raise ValueError("DenseMLPSource needs gate_proj, up_proj and act_fn")
        self.layer_ids = list(range(len(self.mlps))) if layers is None else layers
        self.n_neurons = int(self.mlps[0].gate_proj.out_features)
        self.act_fn_name = type(self.mlps[0].act_fn).__name__
        self._last = max(self.layer_ids)
        index = {layer: i for i, layer in enumerate(self.layer_ids)}
        for layer, mlp in enumerate(self.mlps):
            li = index.get(layer)
            if li is None:
                continue
            self._patch(mlp, li, layer == self._last)

    def _patch(self, mlp: Any, li: int, last: bool) -> None:
        def fwd(x: torch.Tensor) -> torch.Tensor:
            g = mlp.gate_proj(x)
            u = mlp.up_proj(x)
            a = mlp.act_fn(g) * u
            if self.proc is not None:
                self.proc(li, g, u, a, None)
            if last and self.stop_after_last:
                raise StopForward
            return mlp.down_proj(a)

        mlp.forward = fwd

    def down_columns(self, li: int, lo: int, hi: int) -> torch.Tensor:
        return self.mlps[self.layer_ids[li]].down_proj.weight[:, lo:hi]

    def post_scale(self, li: int, ones: torch.Tensor) -> torch.Tensor:
        layer: Any = self.decoder.layers[self.layer_ids[li]]  # type: ignore
        post = getattr(layer, "post_feedforward_layernorm", None)
        if post is None:
            return torch.ones(ones.shape[-1], device=ones.device)
        return post(ones)[0].float()


class MoEExpertSource(NeuronSource):
    """Expert neurons of MoE layers. ``layers`` are effective layer ids (visits)."""

    kind = "moe_experts"
    per_neuron_mask = True

    def __init__(
        self, model: nn.Module, layers: list[int], router_weighted: bool = False
    ):
        super().__init__()
        self.decoder = find_decoder(model)
        self.router_weighted = router_weighted
        self.loop = get_loop_config(model)
        decoder_layers: Any = self.decoder.layers
        self.layer_ids = list(layers)
        self.visits: dict[tuple[int, int], int] = {}
        for li, eff in enumerate(self.layer_ids):
            phys, pss = (
                (eff, 0) if self.loop is None else self.loop.effective_to_physical(eff)
            )
            self.visits[(phys, pss)] = li
        self.blocks: dict[int, Any] = {}
        for phys, _ in self.visits:
            block = decoder_layers[phys].mlp
            if not (hasattr(block, "experts") and hasattr(block, "gate")):
                raise ValueError(f"Layer {phys} has no MoE block (experts, gate)")
            self.blocks[phys] = block
        first: Any = next(iter(self.blocks.values()))
        n_experts, two_f, _ = first.experts.gate_up_proj.shape
        self.n_experts, self.d_ff = int(n_experts), int(two_f) // 2
        self.n_neurons = self.n_experts * self.d_ff
        self.act_fn_name = type(first.experts.act_fn).__name__
        self.calls: dict[int, int] = {}
        self._last = max(self.visits, key=lambda k: self.layer_ids[self.visits[k]])
        for phys, block in self.blocks.items():
            self._patch(phys, block)

    def reset(self) -> None:
        self.calls = {}

    def expert_acts(
        self, block: Any, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """g, u, a for every expert on every token, and the routed mask, as [M, E * F]."""
        experts = block.experts
        flat = x.reshape(-1, x.shape[-1])
        _, weights, top_k_index = block.gate(flat)
        M, E, Fd = flat.shape[0], self.n_experts, self.d_ff
        gu = torch.einsum("md,efd->mef", flat, experts.gate_up_proj)
        g, u = gu[..., :Fd], gu[..., Fd:]
        if hasattr(experts, "_apply_gate"):
            a = experts._apply_gate(gu)
        else:
            a = experts.act_fn(g) * u
        del gu
        routed = torch.zeros((M, E), dtype=torch.bool, device=flat.device)
        routed.scatter_(1, top_k_index, True)
        if self.router_weighted:
            w = torch.zeros((M, E), dtype=torch.float32, device=flat.device)
            w.scatter_(1, top_k_index, weights.float())
            a = (a.float() * w[:, :, None]).to(a.dtype)
        mask = routed[:, :, None].expand(M, E, Fd)
        return (
            g.reshape(M, E * Fd),
            u.reshape(M, E * Fd),
            a.reshape(M, E * Fd),
            mask.reshape(M, E * Fd),
        )

    def _patch(self, phys: int, block: Any) -> None:
        orig = block.forward

        def fwd(hidden_states: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
            pss = self.calls.get(phys, 0)
            self.calls[phys] = pss + 1
            li = self.visits.get((phys, pss))
            if li is not None and self.proc is not None:
                B, T, _ = hidden_states.shape
                g, u, a, mask = self.expert_acts(block, hidden_states)
                N = self.n_neurons
                self.proc(
                    li,
                    g.view(B, T, N),
                    u.view(B, T, N),
                    a.view(B, T, N),
                    mask.view(B, T, N),
                )
                del g, u, a, mask
            if self.stop_after_last and (phys, pss) == self._last:
                raise StopForward
            return orig(hidden_states, *args, **kwargs)

        block.forward = fwd

    def down_columns(self, li: int, lo: int, hi: int) -> torch.Tensor:
        phys = next(p for (p, _), i in self.visits.items() if i == li)
        down = self.blocks[phys].experts.down_proj  # [E, D, F]
        cols = []
        for e in range(lo // self.d_ff, (hi - 1) // self.d_ff + 1):
            a = max(lo, e * self.d_ff) - e * self.d_ff
            b = min(hi, (e + 1) * self.d_ff) - e * self.d_ff
            cols.append(down[e][:, a:b])
        return torch.cat(cols, 1)

    def meta(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "source": self.kind,
            "n_experts": self.n_experts,
            "d_ff": self.d_ff,
            "router_weighted": self.router_weighted,
        }
        if self.loop is not None:
            out["loop"] = {
                "core_start": self.loop.core_start,
                "core_end": self.loop.core_end,
                "num_passes": self.loop.num_passes,
                "visits": {
                    str(eff): list(self.loop.effective_to_physical(eff))
                    for eff in self.layer_ids
                },
            }
        return out


def expert_reference_acts(block: Any, x: torch.Tensor) -> torch.Tensor:
    """Routed expert activations computed the way the model does, for checks: [M, E * F],
    zero where a token is not routed to the expert."""
    experts = block.experts
    flat = x.reshape(-1, x.shape[-1])
    _, _, top_k_index = block.gate(flat)
    E, two_f, _ = experts.gate_up_proj.shape
    Fd = two_f // 2
    out = torch.zeros((flat.shape[0], E * Fd), dtype=flat.dtype, device=flat.device)
    for e in range(E):
        tok = (top_k_index == e).any(-1).nonzero().squeeze(-1)
        if tok.numel() == 0:
            continue
        gu = F.linear(flat[tok], experts.gate_up_proj[e])
        if hasattr(experts, "_apply_gate"):
            act = experts._apply_gate(gu)
        else:
            g, u = gu.chunk(2, -1)
            act = experts.act_fn(g) * u
        out[tok, e * Fd : (e + 1) * Fd] = act.to(out.dtype)
    return out
