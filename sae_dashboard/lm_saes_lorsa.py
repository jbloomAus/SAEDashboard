"""
Lorsa (low-rank sparse attention) checkpoints saved by Language-Model-SAEs
(``lm-saes`` / ``llamascopium``), as an SAE-shaped encoder, so the normal dashboard
pipeline (NeuronpediaRunner) can run them without installing that library.

Supported: ``sae_type == "lorsa"`` with rotary QK, no post-QK layer norm, TopK
activation, ``sparsity_include_decoder_norm`` and ``dataset-wise`` activation norms, as
saved by ``save_pretrained``. Each feature is one OV direction sharing a QK head with
``d_sae / n_qk_heads`` other features, so its activation at a token depends on the whole
prefix: ``encode`` takes ``[batch, seq, d_model]``.

A checkpoint folder holds ``config.json`` and ``sae_weights.safetensors``. With
dataset-wise norms the model was trained on ``x * sqrt(d_model) / avg_norm(hook_in)``,
so ``encode`` applies that scale to the raw hook activations, giving the same feature
activations as in training. ``W_dec`` is the output direction in the raw output space,
which is what the logit lens and the Neuronpedia export use.

The architecture reports ``"topk"`` so the generator encodes every feature at once and
then picks the batch's features (TopK has to see all features).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from sae_lens.saes.jumprelu_sae import JumpReLUSAE, JumpReLUSAEConfig
from sae_lens.saes.sae import SAEMetadata


class _TopKConfig(JumpReLUSAEConfig):
    @classmethod
    def architecture(cls) -> str:  # type: ignore[override]
        return "topk"


def _load(path: str | Path) -> tuple[Dict[str, Any], Dict[str, torch.Tensor]]:
    path = Path(path)
    cfg = json.loads((path / "config.json").read_text())
    weights = load_file(str(path / "sae_weights.safetensors"))
    if cfg.get("act_fn", "").lower() != "topk":
        raise ValueError(
            f"Only TopK dictionaries are supported, got {cfg.get('act_fn')}"
        )
    return cfg, weights


def _norm_factors(
    cfg: Dict[str, Any], weights: Dict[str, torch.Tensor]
) -> tuple[float, float]:
    """(input scale, output scale) mapping raw activations to the training space."""
    if cfg.get("norm_activation") != "dataset-wise":
        return 1.0, 1.0
    d = cfg["d_model"]
    n_in = float(weights[f"dataset_average_activation_norm.{cfg['hook_point_in']}"])
    n_out = float(weights[f"dataset_average_activation_norm.{cfg['hook_point_out']}"])
    return math.sqrt(d) / n_in, math.sqrt(d) / n_out


def _topk(x: torch.Tensor, k: int) -> torch.Tensor:
    x = x.clamp(min=0)
    vals, idx = x.topk(k, dim=-1)
    return torch.zeros_like(x).scatter_(-1, idx, vals)


class _LmSaesBase(JumpReLUSAE):
    def __init__(self, d_in: int, d_sae: int, metadata: Dict[str, Any]):
        cfg = _TopKConfig(
            d_in=d_in,
            d_sae=d_sae,
            dtype="float32",
            device="cpu",
            apply_b_dec_to_input=False,
            metadata=SAEMetadata(**metadata),
        )
        super().__init__(cfg)
        # W_enc / b_enc / threshold are unused placeholders: encode() is overridden.
        self.W_enc = nn.Parameter(torch.zeros(1, d_sae), requires_grad=False)
        self.b_enc = nn.Parameter(torch.zeros(d_sae), requires_grad=False)
        self.threshold = nn.Parameter(torch.zeros(d_sae), requires_grad=False)

    def fold_W_dec_norm(self) -> None:  # type: ignore[override]
        return None


class LmSaesLorsa(_LmSaesBase):
    """Low-rank sparse attention from lm-saes (``sae_type == "lorsa"``)."""

    W_Q: nn.Parameter
    W_K: nn.Parameter
    b_Q: nn.Parameter
    b_K: nn.Parameter
    W_V: nn.Parameter
    b_V: nn.Parameter
    rotary_cos: nn.Parameter
    rotary_sin: nn.Parameter

    def __init__(
        self, path: str | Path, metadata: Dict[str, Any], device: str = "cuda"
    ):
        cfg, w = _load(path)
        if cfg["sae_type"] != "lorsa":
            raise ValueError(f"Expected sae_type 'lorsa', got {cfg['sae_type']}")
        if (
            cfg.get("use_post_qk_ln")
            or cfg.get("positional_embedding_type") != "rotary"
        ):
            raise ValueError(
                "Only rotary Lorsa without post-QK layer norm is supported"
            )
        if cfg.get("rotary_scale", 1) != 1:
            raise ValueError("rotary_scale != 1 is not supported")
        d_sae, d_model = w["W_V"].shape
        super().__init__(
            d_model, d_sae, {"hook_name": cfg["hook_point_in"], **metadata}
        )
        self.k = int(cfg["top_k"])
        self.include_dec_norm = bool(cfg.get("sparsity_include_decoder_norm"))
        self.n_qk = int(cfg["n_qk_heads"])
        self.group = d_sae // self.n_qk
        self.attn_scale = float(cfg["attn_scale"])
        self.rotary_dim = int(cfg["rotary_dim"])
        self.adjacent = bool(cfg.get("rotary_adjacent_pairs"))
        self.in_scale, out_scale = _norm_factors(cfg, w)
        for name in [
            "W_Q",
            "W_K",
            "b_Q",
            "b_K",
            "W_V",
            "b_V",
            "rotary_cos",
            "rotary_sin",
        ]:
            setattr(self, name, nn.Parameter(w[name].float(), requires_grad=False))
        self.dec_norm = nn.Parameter(w["W_O"].float().norm(dim=1), requires_grad=False)
        self.W_dec = nn.Parameter(w["W_O"].float() / out_scale, requires_grad=False)
        self.b_dec = nn.Parameter(w["b_D"].float() / out_scale, requires_grad=False)
        self.to(device)
        self.cfg.device = device

    def _rotate(self, x: torch.Tensor) -> torch.Tensor:
        """[batch, seq, heads, d_head] -> rotary-embedded, positions from 0."""
        seq = x.size(1)
        x_rot, x_pass = x[..., : self.rotary_dim], x[..., self.rotary_dim :]
        flip = torch.empty_like(x_rot)
        if self.adjacent:
            flip[..., ::2] = -x_rot[..., 1::2]
            flip[..., 1::2] = x_rot[..., ::2]
        else:
            n = x_rot.size(-1) // 2
            flip[..., :n] = -x_rot[..., n:]
            flip[..., n:] = x_rot[..., :n]
        cos = self.rotary_cos[None, :seq, None, :]
        sin = self.rotary_sin[None, :seq, None, :]
        return torch.cat([x_rot * cos + flip * sin, x_pass], dim=-1)

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        if x.ndim != 3:
            raise ValueError("Lorsa needs whole sequences: [batch, seq, d_model]")
        dtype = x.dtype
        x = x.float() * self.in_scale
        q = self._rotate(torch.einsum("bsd,hdq->bshq", x, self.W_Q) + self.b_Q)
        k = self._rotate(torch.einsum("bsd,hdk->bshk", x, self.W_K) + self.b_K)
        v = torch.einsum("bsd,vd->bsv", x, self.W_V) + self.b_V
        b, s, _ = v.shape
        v = v.view(b, s, self.n_qk, self.group)
        z = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            scale=1 / self.attn_scale,
            is_causal=True,
        )  # [b, heads, s, group]
        h = z.transpose(1, 2).reshape(b, s, -1)
        if self.include_dec_norm:
            return (_topk(h * self.dec_norm, self.k) / self.dec_norm).to(dtype)
        return _topk(h, self.k).to(dtype)
