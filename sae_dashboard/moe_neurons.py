"""
Mixture-of-experts "neurons" as an SAE-shaped encoder, so the normal SAE dashboard
pipeline (NeuronpediaRunner / SaeVisRunner) can generate neuron dashboards.

A neuron is hidden unit ``u`` of expert ``e`` in one MoE layer, after the gated
activation and before ``down_proj``: index ``e * d_ff + u``. Its activation is
exactly what the model computes for tokens routed to expert ``e`` (not scaled by
the routing weight), and 0 for tokens the router didn't send to ``e``.

The encoder reads the MoE block's input (``blocks.N.hook_mlp_in``, N an effective
layer for looped models), re-runs the router, and computes only the experts that
the requested neurons belong to. Because the dashboard runner caches the hook
activations on disk, each feature batch costs one cheap expert matmul instead of a
model forward pass.

Expected MoE block interface (HF Qwen3-MoE style, used by Inkling 2 / Inkling 2
Loop): ``block.gate(x) -> (logits, weights, top_k_index)`` and ``block.experts``
with 3D ``gate_up_proj`` [E, 2*F, D], ``down_proj`` [E, D, F] and
``_apply_gate(gate_up) -> act``.

Implementation note: SAEDashboard's ``FeatureMaskingContext`` slices ``W_enc``,
``W_dec``, ``b_enc`` and ``threshold`` to the current feature batch before
calling ``encode``. We store each neuron's global index in ``threshold`` (exact in
float32 below 2**24), so ``encode`` knows which neurons it is asked for.
"""

from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from sae_lens.saes.jumprelu_sae import JumpReLUSAE, JumpReLUSAEConfig
from sae_lens.saes.sae import SAEMetadata


class MoENeuronSAE(JumpReLUSAE):
    def __init__(
        self,
        moe_block: nn.Module,
        metadata: Dict[str, Any],
        device: str = "cuda",
    ):
        experts: Any = moe_block.experts  # type: ignore
        n_experts, two_f, d_model = experts.gate_up_proj.shape
        d_ff = two_f // 2
        d_sae = n_experts * d_ff
        if d_sae >= 2**24:
            raise ValueError("Too many neurons to index exactly in float32")
        cfg = JumpReLUSAEConfig(
            d_in=d_model,
            d_sae=d_sae,
            dtype="float32",
            device="cpu",
            apply_b_dec_to_input=False,
            metadata=SAEMetadata(**metadata),
        )
        super().__init__(cfg)
        self.n_experts, self.d_ff = n_experts, d_ff
        # Keep references (no copies) to the model's router and experts.
        self._moe = [moe_block]  # list: don't register as a submodule
        # Placeholders: W_enc is never used by the feature-centric pipeline.
        self.W_enc = nn.Parameter(torch.zeros(1, d_sae), requires_grad=False)
        self.b_enc = nn.Parameter(torch.zeros(d_sae), requires_grad=False)
        self.b_dec = nn.Parameter(torch.zeros(d_model), requires_grad=False)
        # Neuron ids (see module docstring)
        self.threshold = nn.Parameter(
            torch.arange(d_sae, dtype=torch.float32), requires_grad=False
        )
        # Output direction of neuron (e, u): column u of down_proj[e], in the
        # MoE output space (before the routing weight).
        with torch.no_grad():
            w_dec = experts.down_proj.detach().float().permute(0, 2, 1)  # [E, F, D]
            self.W_dec = nn.Parameter(
                w_dec.reshape(d_sae, d_model).cpu(), requires_grad=False
            )
        self.to(device)
        self.cfg.device = device

    def fold_W_dec_norm(self) -> None:  # type: ignore[override]
        # Neuron activations are model quantities; never rescale them.
        return None

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        moe: Any = self._moe[0]
        experts: Any = moe.experts
        neuron_ids = self.threshold.detach().round().long()
        lead_shape = x.shape[:-1]
        flat = x.reshape(-1, x.shape[-1])
        model_dtype = experts.gate_up_proj.dtype
        flat_m = flat.to(device=experts.gate_up_proj.device, dtype=model_dtype)
        _, _, top_k_index = moe.gate(flat_m)

        out = torch.zeros(
            flat.shape[0], neuron_ids.numel(), dtype=x.dtype, device=flat_m.device
        )
        expert_of = neuron_ids // self.d_ff
        unit_of = neuron_ids % self.d_ff
        for e in torch.unique(expert_of).tolist():
            cols = (expert_of == e).nonzero().squeeze(-1)
            tok = (top_k_index == e).any(dim=-1).nonzero().squeeze(-1)
            if tok.numel() == 0:
                continue
            acts = experts._apply_gate(F.linear(flat_m[tok], experts.gate_up_proj[e]))
            out[tok.unsqueeze(-1), cols.unsqueeze(0)] = acts[:, unit_of[cols]].to(
                out.dtype
            )
        return out.to(x.device).reshape(*lead_shape, neuron_ids.numel())
