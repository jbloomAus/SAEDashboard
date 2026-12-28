"""
Streaming statistics for a batch of blocks: exact top-k firings, a uniform random sample of
firings, firing counts and an activation histogram, all updated one minibatch at a time on
the device, so no activations are ever stored.
"""

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
from torch import Tensor

# Keys of the uniform sample are uniform in [0, 1); entries that are not firings get this.
_NO_KEY = 2.0


def log_hist_edges(bins_per_decade: int, lo: float = -6.0, hi: float = 6.0) -> Tensor:
    """Log-spaced histogram edges from 10**lo to 10**hi."""
    n = int(round((hi - lo) * bins_per_decade))
    return torch.logspace(lo, hi, n + 1, dtype=torch.float64)


@dataclass
class AccumulatorResults:
    """What a ``BlockAccumulator`` has collected, as numpy arrays (G = number of blocks)."""

    n_fire: np.ndarray  # (G,) int64
    act_sum: np.ndarray  # (G,) float64
    hist_counts: np.ndarray  # (G, n_edges + 1) int64, see torch.bucketize
    top_act: np.ndarray  # (G, n_top) float32, -1 where unused
    top_gidx: np.ndarray  # (G, n_top) int64
    top_coords: np.ndarray  # (G, n_top, B) float32
    top_window: np.ndarray  # (G, n_top, 2 * top_context_half + 1)
    sample_key: np.ndarray  # (G, n_points) float32, >= 1 where unused
    sample_act: np.ndarray  # (G, n_points) float32
    sample_gidx: np.ndarray  # (G, n_points) int64
    sample_coords: np.ndarray  # (G, n_points, B) float32
    sample_window: np.ndarray  # (G, n_points, 2 * context_half + 1)


class BlockAccumulator:
    """
    Collects firing statistics for ``n_blocks`` blocks from minibatches of block coordinates.

    A block fires on a token when its code is nonzero (and the token isn't ignored). Its
    activation there is the norm of its coordinates, i.e. the norm of its decoder
    contribution, which doesn't depend on the (arbitrary) basis inside the block.

    - Top-k: the ``n_top`` firings with the largest activation, exactly.
    - Uniform sample: ``n_points`` firings drawn uniformly without replacement from all of the
      block's firings, by giving every firing an independent uniform random key and keeping
      the smallest keys (bottom-k sampling). This is vectorised across blocks and streams.
    - For every kept firing, the block's activation on the tokens around it (NaN for ignored
      tokens and positions outside the sequence).
    """

    def __init__(
        self,
        n_blocks: int,
        block_size: int,
        n_top: int,
        n_points: int,
        context_half: int,
        top_context_half: int,
        hist_edges: Tensor,
        device: torch.device | str,
        window_dtype: torch.dtype = torch.float16,
        generator: Optional[torch.Generator] = None,
    ):
        self.G = n_blocks
        self.B = block_size
        self.n_top = n_top
        self.n_points = n_points
        self.h_point = context_half
        self.h_top = top_context_half
        self.H = max(context_half, top_context_half)
        self.device = torch.device(device)
        self.window_dtype = window_dtype
        self.generator = generator
        self.edges = hist_edges.to(self.device, torch.float32)
        G, B = n_blocks, block_size
        dev = self.device
        self.n_fire = torch.zeros(G, dtype=torch.long, device=dev)
        self.act_sum = torch.zeros(G, dtype=torch.float64, device=dev)
        self.hist = torch.zeros(G * (len(self.edges) + 1), dtype=torch.long, device=dev)
        self.top_act = torch.full((G, n_top), -1.0, device=dev)
        self.top_gidx = torch.full((G, n_top), -1, dtype=torch.long, device=dev)
        self.top_coords = torch.zeros((G, n_top, B), device=dev)
        self.top_window = torch.full(
            (G, n_top, 2 * self.h_top + 1), math.nan, dtype=window_dtype, device=dev
        )
        self.sample_key = torch.full((G, n_points), _NO_KEY, device=dev)
        self.sample_act = torch.zeros((G, n_points), device=dev)
        self.sample_gidx = torch.full((G, n_points), -1, dtype=torch.long, device=dev)
        self.sample_coords = torch.zeros((G, n_points, B), device=dev)
        self.sample_window = torch.full(
            (G, n_points, 2 * self.h_point + 1),
            math.nan,
            dtype=window_dtype,
            device=dev,
        )

    @torch.no_grad()
    def update(self, coords: Tensor, valid: Tensor, gidx: Tensor) -> None:
        """
        Args:
            coords: Block coordinates ``(b, s, G, B)``, zero where a block doesn't fire.
            valid: ``(b, s)``, False for tokens that never count as firings.
            gidx: ``(b, s)`` int64 global token ids (e.g. ``row * seq_len + pos``).
        """
        b, s, G, B = coords.shape
        assert G == self.G and B == self.B
        coords = coords.to(self.device, torch.float32)
        valid = valid.to(self.device)
        act = coords.norm(dim=-1)  # (b, s, G)
        fire = (act > 0) & valid.unsqueeze(-1)
        act = torch.where(fire, act, 0.0)
        N = b * s
        act_flat = act.view(N, G)
        fire_flat = fire.view(N, G)
        coords_flat = coords.view(N, G, B)
        gidx_flat = gidx.to(self.device).reshape(N)

        self.n_fire += fire_flat.sum(0)
        self.act_sum += act_flat.sum(0, dtype=torch.float64)
        n_bins = len(self.edges) + 1
        bins = torch.bucketize(act_flat, self.edges)
        flat_bins = (torch.arange(G, device=self.device) * n_bins + bins)[fire_flat]
        self.hist += torch.bincount(flat_bins, minlength=G * n_bins)

        # The block's activation on every token, NaN on ignored tokens and padded by H on
        # both sides of each sequence, for reading the windows around kept firings.
        act_ctx = torch.where(valid.unsqueeze(-1), act, math.nan)
        act_ctx = torch.nn.functional.pad(
            act_ctx.permute(0, 2, 1), (self.H, self.H), value=math.nan
        ).permute(
            0, 2, 1
        )  # (b, s + 2H, G)
        g_idx = torch.arange(G, device=self.device)

        def windows(idx: Tensor, h: int) -> Tensor:
            # idx: (G, k) flat token indices into the minibatch -> (G, k, 2h + 1)
            offs = torch.arange(-h, h + 1, device=self.device)
            pos = (idx % s).unsqueeze(-1) + self.H + offs
            return act_ctx[(idx // s).unsqueeze(-1), pos, g_idx[:, None, None]]

        if self.n_top > 0:
            k = min(self.n_top, N)
            val, idx = act_flat.topk(k, dim=0)
            val, idx = val.T, idx.T  # (G, k)
            val = torch.where(val > 0, val, -1.0)
            all_val = torch.cat([self.top_act, val], dim=1)
            sel = all_val.topk(self.n_top, dim=1).indices
            self.top_act = all_val.gather(1, sel)
            self.top_gidx = torch.cat([self.top_gidx, gidx_flat[idx]], 1).gather(1, sel)
            new_coords = coords_flat[idx, g_idx[:, None]]  # (G, k, B)
            self.top_coords = _gather_rows(
                torch.cat([self.top_coords, new_coords], 1), sel
            )
            new_win = windows(idx, self.h_top).to(self.window_dtype)
            self.top_window = _gather_rows(
                torch.cat([self.top_window, new_win], 1), sel
            )

        if self.n_points > 0:
            p = min(self.n_points, N)
            keys = torch.rand(
                (N, G),
                device=self.device,
                generator=self.generator,
                dtype=torch.float32,
            )
            keys = torch.where(fire_flat, keys, _NO_KEY)
            key, idx = keys.topk(p, dim=0, largest=False)
            key, idx = key.T, idx.T  # (G, p)
            all_key = torch.cat([self.sample_key, key], dim=1)
            sel = all_key.topk(self.n_points, dim=1, largest=False).indices
            self.sample_key = all_key.gather(1, sel)
            new_act = act_flat.T.gather(1, idx)
            self.sample_act = torch.cat([self.sample_act, new_act], 1).gather(1, sel)
            self.sample_gidx = torch.cat([self.sample_gidx, gidx_flat[idx]], 1).gather(
                1, sel
            )
            new_coords = coords_flat[idx, g_idx[:, None]]
            self.sample_coords = _gather_rows(
                torch.cat([self.sample_coords, new_coords], 1), sel
            )
            new_win = windows(idx, self.h_point).to(self.window_dtype)
            self.sample_window = _gather_rows(
                torch.cat([self.sample_window, new_win], 1), sel
            )

    def results(self) -> AccumulatorResults:
        def np_(t: Tensor) -> np.ndarray:
            if t.dtype in (torch.float16, torch.bfloat16):
                t = t.float()
            return t.cpu().numpy()

        return AccumulatorResults(
            n_fire=np_(self.n_fire),
            act_sum=np_(self.act_sum),
            hist_counts=np_(self.hist.view(self.G, -1)),
            top_act=np_(self.top_act),
            top_gidx=np_(self.top_gidx),
            top_coords=np_(self.top_coords),
            top_window=np_(self.top_window),
            sample_key=np_(self.sample_key),
            sample_act=np_(self.sample_act),
            sample_gidx=np_(self.sample_gidx),
            sample_coords=np_(self.sample_coords),
            sample_window=np_(self.sample_window),
        )


def _gather_rows(x: Tensor, sel: Tensor) -> Tensor:
    """``x[g, sel[g, j], ...]`` for x of shape (G, n, ...) and sel of shape (G, k)."""
    return x[torch.arange(x.shape[0], device=x.device)[:, None], sel]
