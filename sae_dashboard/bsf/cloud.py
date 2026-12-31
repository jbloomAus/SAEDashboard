"""
The block point cloud shown for each block of a block-sparse featurizer (BSF).

A BSF is shown like an SAE whose features are its blocks: a block's activation on a token is the
L2 norm of its code. On top of the standard panels, each block gets a point cloud of
its decoder contributions ``z_g @ W_dec[g]`` (written in an orthonormal basis of the block's
decoder span, then rotated onto the principal axes of a uniform sample of its firings) for:

- a uniform random sample of the tokens it fires on, streamed during the main pass;
- its exact top activations;
- every token where it fires in the sequences the dashboard shows (encoded in a second, short
  pass over just the prompts those sequences come from), so tokens and points can be linked.
"""

import base64
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np
import torch
from torch import Tensor

from sae_dashboard.bsf.blocks import (
    BlockEncoder,
    block_latents,
    decoder_bases,
    effective_W_dec,
)
from sae_dashboard.components import (
    BlockCloudData,
    LogitsHistogramData,
    LogitsTableData,
    SequenceData,
)
from sae_dashboard.components_config import BlockCloudConfig, SequencesConfig
from sae_dashboard.feature_data import FeatureData

# Point flags (a point can have several)
FLAG_TOP = 1  # one of the block's top activations
FLAG_SAMPLE = 2  # in the uniform random sample of the block's firings
FLAG_SHOWN = 4  # shown in the dashboard's sequences
FLAG_BOLD = 8  # the bold token of a sequence in the dashboard

# Keys of the uniform sample are uniform in [0, 1); entries that are not firings get this.
_NO_KEY = 2.0


@dataclass
class BlockStatsResults:
    """What a ``BlockStats`` collected, as numpy arrays (G = number of blocks)."""

    n_fire: np.ndarray  # (G,) int64
    code_sum: np.ndarray  # (G, B) float64, sum of the codes over firings
    top_act: np.ndarray  # (G, n_top) float32, -1 where unused
    top_gidx: np.ndarray  # (G, n_top) int64
    top_codes: np.ndarray  # (G, n_top, B) float32
    sample_key: np.ndarray  # (G, n_points) float32, >= 1 where unused
    sample_act: np.ndarray  # (G, n_points) float32
    sample_gidx: np.ndarray  # (G, n_points) int64
    sample_codes: np.ndarray  # (G, n_points, B) float32


class BlockStats:
    """
    Streams, for a batch of ``n_blocks`` blocks, the statistics the block point cloud needs:

    - the sum of each block's codes over its firings (for its mean contribution direction);
    - its ``n_top`` largest activations, exactly, with their codes;
    - a uniform sample of ``n_points`` of its firings, drawn without replacement from all of
      them: every firing gets an independent uniform random key and the smallest keys are kept
      (bottom-k sampling), which is vectorised across blocks and streams.

    A block fires on a token when its code is nonzero and the token isn't ignored.
    """

    def __init__(
        self,
        n_blocks: int,
        block_size: int,
        n_top: int,
        n_points: int,
        device: torch.device | str,
        generator: Optional[torch.Generator] = None,
    ):
        G, B = n_blocks, block_size
        self.G, self.B = G, B
        self.n_top = n_top
        self.n_points = n_points
        self.device = dev = torch.device(device)
        self.generator = generator
        self.n_fire = torch.zeros(G, dtype=torch.long, device=dev)
        self.code_sum = torch.zeros((G, B), dtype=torch.float64, device=dev)
        self.top_act = torch.full((G, n_top), -1.0, device=dev)
        self.top_gidx = torch.full((G, n_top), -1, dtype=torch.long, device=dev)
        self.top_codes = torch.zeros((G, n_top, B), device=dev)
        self.sample_key = torch.full((G, n_points), _NO_KEY, device=dev)
        self.sample_act = torch.zeros((G, n_points), device=dev)
        self.sample_gidx = torch.full((G, n_points), -1, dtype=torch.long, device=dev)
        self.sample_codes = torch.zeros((G, n_points, B), device=dev)

    @torch.no_grad()
    def update(self, codes: Tensor, valid: Tensor, gidx: Tensor) -> None:
        """
        Args:
            codes: Block codes ``(b, s, G, B)``, zero where a block doesn't fire.
            valid: ``(b, s)``, False for tokens that never count as firings.
            gidx: ``(b, s)`` int64 global token ids (``row * seq_len + pos``).
        """
        b, s, G, B = codes.shape
        if (G, B) != (self.G, self.B):
            raise ValueError(f"expected codes for {self.G} blocks of {self.B}")
        codes = codes.to(self.device, torch.float32)
        act = codes.norm(dim=-1)  # (b, s, G)
        fire = (act > 0) & valid.to(self.device).unsqueeze(-1)
        act = torch.where(fire, act, 0.0)
        N = b * s
        act_flat = act.view(N, G)
        fire_flat = fire.view(N, G)
        codes_flat = codes.view(N, G, B)
        gidx_flat = gidx.to(self.device).reshape(N)
        g_idx = torch.arange(G, device=self.device)

        self.n_fire += fire_flat.sum(0)
        self.code_sum += (codes_flat * fire_flat.unsqueeze(-1)).sum(
            0, dtype=torch.float64
        )

        if self.n_top > 0:
            val, idx = act_flat.topk(min(self.n_top, N), dim=0)
            val, idx = val.T, idx.T  # (G, k)
            val = torch.where(val > 0, val, -1.0)
            all_val = torch.cat([self.top_act, val], dim=1)
            sel = all_val.topk(self.n_top, dim=1).indices
            self.top_act = all_val.gather(1, sel)
            self.top_gidx = torch.cat([self.top_gidx, gidx_flat[idx]], 1).gather(1, sel)
            new_codes = codes_flat[idx, g_idx[:, None]]  # (G, k, B)
            self.top_codes = _gather_rows(
                torch.cat([self.top_codes, new_codes], 1), sel
            )

        if self.n_points > 0:
            keys = torch.rand(
                (N, G),
                device=self.device,
                generator=self.generator,
                dtype=torch.float32,
            )
            keys = torch.where(fire_flat, keys, _NO_KEY)
            key, idx = keys.topk(min(self.n_points, N), dim=0, largest=False)
            key, idx = key.T, idx.T  # (G, p)
            all_key = torch.cat([self.sample_key, key], dim=1)
            sel = all_key.topk(self.n_points, dim=1, largest=False).indices
            self.sample_key = all_key.gather(1, sel)
            new_act = act_flat.T.gather(1, idx)
            self.sample_act = torch.cat([self.sample_act, new_act], 1).gather(1, sel)
            self.sample_gidx = torch.cat([self.sample_gidx, gidx_flat[idx]], 1).gather(
                1, sel
            )
            new_codes = codes_flat[idx, g_idx[:, None]]
            self.sample_codes = _gather_rows(
                torch.cat([self.sample_codes, new_codes], 1), sel
            )

    def results(self) -> BlockStatsResults:
        def np_(t: Tensor) -> np.ndarray:
            return t.cpu().numpy()

        return BlockStatsResults(
            n_fire=np_(self.n_fire),
            code_sum=np_(self.code_sum),
            top_act=np_(self.top_act),
            top_gidx=np_(self.top_gidx),
            top_codes=np_(self.top_codes),
            sample_key=np_(self.sample_key),
            sample_act=np_(self.sample_act),
            sample_gidx=np_(self.sample_gidx),
            sample_codes=np_(self.sample_codes),
        )


def _gather_rows(x: Tensor, sel: Tensor) -> Tensor:
    """``x[g, sel[g, j], ...]`` for x of shape (G, n, ...) and sel of shape (G, k)."""
    return x[torch.arange(x.shape[0], device=x.device)[:, None], sel]


@torch.no_grad()
def mean_directions(
    sae: torch.nn.Module, blocks: Sequence[int], code_sum: Tensor
) -> Tensor:
    """
    Each block's mean contribution over its firings, ``mean(z_g) @ W_dec[g]``, as a unit
    vector in the BSF's input space ``(len(blocks), d_in)``: the direction the single-direction
    panels (logits, neuron alignment) use for a block. Zero for blocks that never fired.
    """
    W_dec = effective_W_dec(sae)  # type: ignore[arg-type]
    latents = block_latents(sae).to(W_dec.device)[  # type: ignore[arg-type]
        torch.as_tensor(list(blocks), device=W_dec.device)
    ]
    rows = W_dec[latents].double()  # (G, B, d_in)
    d = torch.einsum("gb,gbd->gd", code_sum.to(rows.device, torch.float64), rows)
    d = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-30)
    return d.to(W_dec.dtype)


def sequence_token_positions(
    seq: SequenceData, seq_cfg: SequencesConfig, show_first_token: bool
) -> list[int]:
    """
    The prompt position of each token of a sequence in the dashboard (-1 for the stand-in copy
    of the first token that ``show_first_token`` adds), in the same row ``seq.original_index``.
    """
    n = len(seq.token_ids)
    if seq_cfg.buffer is not None:
        start = seq.qualifying_token_index - seq_cfg.buffer[0]
    else:
        start = 0 if seq_cfg.keep_first_token else 1
    positions = [start + j for j in range(n)]
    if show_first_token:  # the sequence view has one extra column in front
        positions = [p - 1 for p in positions]
    return positions


def _shown_firings(
    seq: SequenceData, seq_cfg: SequencesConfig, show_first_token: bool, seq_len: int
) -> list[tuple[SequenceData, int, int, int, int]]:
    """``(seq, j, row, pos, flag)`` for each token j of a sequence where the block fires."""
    positions = sequence_token_positions(seq, seq_cfg, show_first_token)
    if len(seq.feat_acts) == len(positions):
        acts = list(seq.feat_acts)
        bold = int(np.argmax(acts)) if seq_cfg.buffer is None else seq_cfg.buffer[0]
    else:  # compute_buffer=False: only the bold token's activation is known
        bold = seq_cfg.buffer[0] if seq_cfg.buffer is not None else 0
        acts = [0.0] * len(positions)
        acts[bold] = seq.feat_acts[0] if seq.feat_acts else 0.0
    out = []
    for j, (p, a) in enumerate(zip(positions, acts)):
        if a > 0 and 0 <= p < seq_len:
            flag = FLAG_SHOWN | (FLAG_BOLD if j == bold else 0)
            out.append((seq, j, seq.original_index, p, flag))
    return out


@torch.no_grad()
def codes_at(
    rows: np.ndarray,
    positions: np.ndarray,
    tokens: Tensor,
    forward: Callable[[Tensor], Tensor],
    encoder: BlockEncoder,
    minibatch_size: int,
) -> Tensor:
    """
    The codes ``(m, G, B)`` of the encoder's blocks at tokens ``(rows[i], positions[i])``.
    Runs the model on just those rows, each cut after its last needed position (the model is
    causal, so the activations at earlier positions are unchanged).
    """
    m = len(rows)
    out = torch.zeros((m, encoder.n_blocks, encoder.block_size))
    if m == 0:
        return out
    uniq, inv = np.unique(rows, return_inverse=True)
    length = np.zeros(len(uniq), dtype=np.int64)
    np.maximum.at(length, inv, positions + 1)
    order = np.argsort(length, kind="stable")
    for start in range(0, len(order), minibatch_size):
        chunk = order[start : start + minibatch_size]
        L = int(length[chunk].max())
        acts = forward(tokens[torch.as_tensor(uniq[chunk])][:, :L])  # (b, L, d_in)
        codes = encoder.encode(acts).float().cpu()  # (b, L, G, B)
        slot = {int(r): k for k, r in enumerate(chunk)}
        for i in np.nonzero(np.isin(inv, chunk))[0]:
            out[i] = codes[slot[int(inv[i])], int(positions[i])]
    return out


def b64(x: np.ndarray, dtype: str) -> str:
    """Little-endian bytes of ``x`` as ``dtype``, base64-encoded."""
    return base64.b64encode(np.ascontiguousarray(x, dtype=dtype).tobytes()).decode()


def _pca(
    sample: np.ndarray, top: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Principal axes of the uniform sample (or of all points, if the sample has fewer than 2).

    Returns the centre (B,), the axes as rows (B, B) ordered by variance, and the variances.
    Each axis's sign is chosen so that the top activations have positive mean coordinate.
    """
    B = top.shape[1]
    X = sample if len(sample) >= 2 else np.concatenate([sample, top])
    X = X.astype(np.float64)
    if len(X) == 0:
        return np.zeros(B), np.eye(B), np.zeros(B)
    center = X.mean(0)
    Xc = X - center
    variance, vectors = np.linalg.eigh(Xc.T @ Xc / max(len(X) - 1, 1))
    order = np.argsort(variance)[::-1]
    variance = np.clip(variance[order], 0.0, None)
    components = vectors[:, order].T
    if len(top):
        signs = np.where(components @ (top.mean(0) - center) < 0, -1.0, 1.0)
    else:
        biggest = np.abs(components).argmax(axis=1)
        signs = np.where(components[np.arange(B), biggest] < 0, -1.0, 1.0)
    return center, components * signs[:, None], variance


def _context(
    tokens: np.ndarray, rows: np.ndarray, pos: np.ndarray, h: int
) -> np.ndarray:
    """``tokens[row, pos - h : pos + h + 1]`` for each point, -1 outside the prompt."""
    seq_len = tokens.shape[1]
    p = pos[:, None] + np.arange(-h, h + 1)
    ok = (p >= 0) & (p < seq_len)
    return np.where(ok, tokens[rows[:, None], np.clip(p, 0, seq_len - 1)], -1)


@torch.no_grad()
def attach_block_clouds(
    feature_data_dict: dict[int, FeatureData],
    blocks: list[int],
    stats: BlockStatsResults,
    sae: torch.nn.Module,
    encoder: BlockEncoder,
    forward: Callable[[Tensor], Tensor],
    tokens: Tensor,
    cfg: BlockCloudConfig,
    seq_cfg: Optional[SequencesConfig],
    show_first_token: bool,
    minibatch_size: int,
    pc_logits: Optional[
        Callable[[Tensor], tuple[list[LogitsTableData], list[LogitsHistogramData]]]
    ] = None,
) -> None:
    """
    Builds the ``BlockCloudData`` of each block in a feature batch, and links the tokens of its
    sequences to its points (``SequenceData.point_ids``).

    Args:
        feature_data_dict: The batch's feature data, with its sequences already computed.
        blocks: The batch's block ids, in the order ``stats`` and ``encoder`` use.
        stats: What ``BlockStats`` collected for these blocks in the main pass.
        forward: Maps a ``(b, L)`` batch of token ids to the activations at the BSF's hook.
        tokens: The dashboard's tokens ``(n_rows, seq_len)`` (without the extra column that
            ``show_first_token`` adds to the sequence view).
        pc_logits: Maps a block's principal axes, as unit directions at the BSF's hook
            ``(block_size, d_in)``, to their logits tables and histograms. None leaves them out.
    """
    seq_len = tokens.shape[1]
    tokens_np = tokens.cpu().numpy()

    # Tokens shown in the sequences where each block fires
    shown: list[list[tuple[SequenceData, int, int, int, int]]] = []
    for g in blocks:
        entries = []  # (seq, j, row, pos, flag) for token j of seq
        if cfg.include_sequence_tokens and seq_cfg is not None:
            for group in feature_data_dict[g].sequence_data.seq_group_data:
                for seq in group.seq_data:
                    entries.extend(
                        _shown_firings(seq, seq_cfg, show_first_token, seq_len)
                    )
        shown.append(entries)

    # Their codes, from a second pass over the prompts they come from
    keys = sorted({(r, p) for entries in shown for (_, _, r, p, _) in entries})
    key_idx = {k: i for i, k in enumerate(keys)}
    shown_codes = codes_at(
        np.array([k[0] for k in keys], dtype=np.int64),
        np.array([k[1] for k in keys], dtype=np.int64),
        tokens,
        forward,
        encoder,
        minibatch_size,
    ).numpy()

    Q, R = decoder_bases(sae, encoder.blocks)  # type: ignore[arg-type]
    R_np = R.cpu().numpy().astype(np.float64)
    latents = block_latents(sae)  # type: ignore[arg-type]
    f = "<f2" if cfg.coord_dtype == "float16" else "<f4"

    for i, g in enumerate(blocks):
        # Points: top activations (strongest first), then the sample, then shown-only tokens
        point_of: dict[int, int] = {}
        gidx: list[int] = []
        codes: list[np.ndarray] = []
        flags: list[int] = []

        def add(key: int, code: np.ndarray, flag: int) -> None:
            k = point_of.get(key)
            if k is None:
                point_of[key] = len(gidx)
                gidx.append(key)
                codes.append(code)
                flags.append(flag)
            else:
                flags[k] |= flag

        top_ok = np.nonzero(stats.top_act[i] > 0)[0]
        for t in top_ok:
            add(int(stats.top_gidx[i, t]), stats.top_codes[i, t], FLAG_TOP)
        sample_ok = np.nonzero(stats.sample_key[i] < 1.0)[0]
        for t in sample_ok:
            add(int(stats.sample_gidx[i, t]), stats.sample_codes[i, t], FLAG_SAMPLE)
        for _, _, r, p, flag in shown[i]:
            add(r * seq_len + p, shown_codes[key_idx[(r, p)], i], flag)

        n = len(gidx)
        B = encoder.block_size
        z = np.array(codes, dtype=np.float64).reshape(n, B)
        u = z @ R_np[i].T  # coordinates of the contributions in the decoder-span basis
        flags_np = np.array(flags, dtype=np.uint8)
        is_sample = (flags_np & FLAG_SAMPLE) > 0
        center, components, variance = _pca(u[is_sample], u[: len(top_ok)])
        coords = (u - center) @ components.T
        rows_np = np.array(gidx, dtype=np.int64) // seq_len
        pos_np = np.array(gidx, dtype=np.int64) % seq_len
        total = float(variance.sum())
        pc_tables: list[LogitsTableData] = []
        pc_hists: list[LogitsHistogramData] = []
        if pc_logits is not None:
            # The principal axes in model space: rows of components are in the basis Q
            axes = torch.as_tensor(components, dtype=Q.dtype, device=Q.device) @ Q[i].T
            pc_tables, pc_hists = pc_logits(axes)

        feature_data_dict[g].block_cloud_data = BlockCloudData(
            block=int(g),
            block_size=B,
            n_points=n,
            coords=b64(coords, f),
            coords_dtype=f[1:],
            acts=b64(np.linalg.norm(z, axis=1), "<f4"),
            flags=b64(flags_np, "u1"),
            rows=b64(rows_np, "<u4"),
            positions=b64(pos_np, "<u4"),
            context=b64(_context(tokens_np, rows_np, pos_np, cfg.context_half), "<i4"),
            context_half=cfg.context_half,
            act_bins=(
                seq_cfg.n_quantiles
                if seq_cfg is not None and seq_cfg.n_quantiles > 0
                else 10
            ),
            explained_variance_ratio=[
                float(v / total) if total > 0 else 0.0 for v in variance
            ],
            origin=[float(x) for x in (-center) @ components.T],
            # coords = (z @ R.T - center) @ components.T = z @ (components @ R).T + origin
            latent_indices=[int(x) for x in latents[int(g)]],
            code_to_coords=(components @ R_np[i]).tolist(),
            n_fire=int(stats.n_fire[i]),
            pc_logits_tables=pc_tables,
            pc_logits_histograms=pc_hists,
        )

        # Link each shown token to its point
        for group in feature_data_dict[g].sequence_data.seq_group_data:
            for seq in group.seq_data:
                seq.point_ids = [-1] * len(seq.token_ids)
        for seq, j, r, p, _ in shown[i]:
            seq.point_ids[j] = point_of[r * seq_len + p]
