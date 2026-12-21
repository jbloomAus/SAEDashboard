"""Tiny dense and MoE decoders with the module layout the neuron sources expect."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


class GatedMLP(nn.Module):
    def __init__(self, d: int, f: int):
        super().__init__()
        self.gate_proj = nn.Linear(d, f, bias=False)
        self.up_proj = nn.Linear(d, f, bias=False)
        self.down_proj = nn.Linear(f, d, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class Router(nn.Module):
    def __init__(self, d: int, e: int, k: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(e, d))
        self.top_k = k

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = F.linear(x.float(), self.weight)
        scores = logits.softmax(-1)
        w, idx = scores.topk(self.top_k, -1)
        return logits, w / w.sum(-1, keepdim=True), idx


class Experts(nn.Module):
    def __init__(self, d: int, f: int, e: int):
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.randn(e, 2 * f, d) / d**0.5)
        self.down_proj = nn.Parameter(torch.randn(e, d, f) / f**0.5)
        self.act_fn = nn.SiLU()
        self.num_experts = e

    def _apply_gate(self, gate_up: torch.Tensor) -> torch.Tensor:
        gate, up = gate_up.chunk(2, dim=-1)
        return self.act_fn(gate) * up

    def forward(
        self, x: torch.Tensor, idx: torch.Tensor, w: torch.Tensor
    ) -> torch.Tensor:
        out = torch.zeros_like(x)
        for e in range(self.num_experts):
            pos, tok = torch.where((idx == e).T)
            if tok.numel() == 0:
                continue
            h = self._apply_gate(F.linear(x[tok], self.gate_up_proj[e]))
            h = F.linear(h, self.down_proj[e]) * w[tok, pos, None].to(x.dtype)
            out.index_add_(0, tok, h)
        return out


class MoEBlock(nn.Module):
    def __init__(self, d: int, f: int, e: int, k: int):
        super().__init__()
        self.experts = Experts(d, f, e)
        self.gate = Router(d, e, k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        flat = x.reshape(-1, D)
        _, w, idx = self.gate(flat)
        return self.experts(flat, idx, w).reshape(B, T, D)


class Layer(nn.Module):
    def __init__(self, mlp: nn.Module, d: int):
        super().__init__()
        self.mlp = mlp
        self.mix = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # causal mixing so that tokens see earlier tokens
        h = x + torch.tanh(
            self.mix(x.cumsum(1) / torch.arange(1, x.shape[1] + 1)[None, :, None])
        )
        return h + self.mlp(h)


class Decoder(nn.Module):
    def __init__(self, vocab: int, d: int, mlps: list[nn.Module], loop: Any = None):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([Layer(m, d) for m in mlps])
        self.norm = nn.LayerNorm(d)
        self.loop = loop

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        if self.loop is None:
            for layer in self.layers:
                x = layer(x)
        else:
            s, e, n = self.loop
            for layer in self.layers[:s]:
                x = layer(x)
            for _ in range(n):
                for layer in self.layers[s:e]:
                    x = layer(x)
            for layer in self.layers[e:]:
                x = layer(x)
        return self.norm(x)


class Model(nn.Module):
    def __init__(self, decoder: Decoder, vocab: int, d: int, config: Any = None):
        super().__init__()
        self.model = decoder
        self.lm_head = nn.Linear(d, vocab, bias=False)
        if config is not None:
            self.config = config

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head


def dense_model(vocab: int = 50, d: int = 16, f: int = 24, n_layers: int = 3) -> Model:
    torch.manual_seed(0)
    dec = Decoder(vocab, d, [GatedMLP(d, f) for _ in range(n_layers)])
    return Model(dec, vocab, d).eval()


def moe_model(
    vocab: int = 50,
    d: int = 16,
    f: int = 6,
    e: int = 4,
    k: int = 2,
    n_layers: int = 3,
    loop: tuple[int, int, int] | None = None,
) -> Model:
    torch.manual_seed(0)
    dec = Decoder(vocab, d, [MoEBlock(d, f, e, k) for _ in range(n_layers)], loop)
    cfg = None
    if loop is not None:

        class Cfg:
            text_config = None
            num_hidden_layers = n_layers
            loop_layer_index_start = loop[0]
            loop_layer_index_end = loop[1]
            loop_num_passes = loop[2]

        cfg = Cfg()
    return Model(dec, vocab, d, cfg).eval()
