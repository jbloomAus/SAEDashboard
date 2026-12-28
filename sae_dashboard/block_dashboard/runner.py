import math
import re
from typing import Any, Callable, Optional, Sequence

import numpy as np
import torch
from jaxtyping import Int
from sae_lens import SAE
from sae_lens.saes.bsf import BSF
from torch import Tensor
from tqdm.auto import tqdm
from transformer_lens import HookedRootModule
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from sae_dashboard.block_dashboard.bsf_utils import (
    BlockEncoder,
    block_latents,
    decoder_bases,
    is_bsf,
)
from sae_dashboard.block_dashboard.config import BlockDashboardConfig, validate_views
from sae_dashboard.block_dashboard.data import (
    FLAG_SAMPLE,
    FLAG_TOP,
    BlockDashboardData,
    BlockData,
)
from sae_dashboard.block_dashboard.sampling import (
    AccumulatorResults,
    BlockAccumulator,
    log_hist_edges,
)
from sae_dashboard.huggingface_model_wrapper import (
    HFActivationConfig,
    HuggingFaceModelWrapper,
    to_resid_direction_hf,
)
from sae_dashboard.interp_engine_wrapper import (
    InterpEngineWrapper,
    sae_hook_head_index,
    to_resid_direction_ie,
)
from sae_dashboard.transformer_lens_wrapper import (
    ActivationConfig,
    TransformerLensWrapper,
    to_resid_direction,
)
from sae_dashboard.unembed import get_logit_unembed
from sae_dashboard.utils_fns import decode_byte_level_token, is_byte_level_tokenizer

MAX_HIST_BINS = 60


class BlockDashboardRunner:
    """
    Builds a block dashboard for a block-sparse featurizer (BSF).

    A BSF's latents come in blocks, and the basis inside a block is arbitrary (any rotation
    of a block gives the same BSF), so the dashboard shows blocks, not latents. For each
    block it stores a cloud of points, one per firing (a uniform random sample plus the top
    firings), at the block's decoder contribution on that token, together with the
    surrounding tokens and statistics. See ``BlockDashboardConfig`` for the settings.

    Example::

        data = BlockDashboardRunner(BlockDashboardConfig(blocks=[0, 1, 2])).run(
            sae, model, tokens
        )
        data.save("my_dashboard")  # then: python -m http.server -d my_dashboard
    """

    def __init__(self, cfg: BlockDashboardConfig):
        self.cfg = cfg

    @torch.no_grad()
    def run(
        self,
        sae: SAE,  # type: ignore[type-arg]
        model: Any,
        tokens: Int[Tensor, "batch seq"],
        tokenizer: Optional[PreTrainedTokenizerBase] = None,
    ) -> BlockDashboardData:
        """
        Streams ``tokens`` through the model and the BSF, and returns the dashboard data.

        Args:
            sae: A BSF (any SAELens ``BSF``, e.g. a ``JumpReLUBSF`` or ``TopKBSF``).
            model: A TransformerLens ``HookedTransformer``, a HuggingFace ``PreTrainedModel``
                (then pass ``tokenizer``), or one of SAEDashboard's model wrappers
                (``TransformerLensWrapper``, ``HuggingFaceModelWrapper``,
                ``InterpEngineWrapper``).
            tokens: Token ids ``(n_prompts, seq_len)``, e.g. from the BSF's training dataset,
                with a BOS token first if the BSF was trained that way.
            tokenizer: The tokenizer, if the model doesn't carry one.
        """
        cfg = self.cfg
        if not is_bsf(sae):
            raise TypeError(
                f"{type(sae).__name__} is not a block-sparse featurizer: use SaeVisRunner "
                "for per-latent dashboards"
            )
        bsf: BSF = sae  # type: ignore[assignment]
        hook_point = cfg.hook_point or bsf.cfg.metadata.hook_name
        if hook_point is None:
            raise ValueError("Set hook_point: the BSF's metadata has no hook_name")
        wrapper, kind = wrap_model(model, hook_point, bsf, tokenizer)
        tokenizer = tokenizer or getattr(wrapper, "tokenizer", None)
        if tokenizer is None:
            raise ValueError("Pass a tokenizer: the model doesn't have one")
        device = torch.device(cfg.device) if cfg.device else bsf.W_dec.device

        latents = block_latents(bsf)
        n_blocks, block_size = latents.shape
        blocks = list(range(n_blocks)) if cfg.blocks is None else list(cfg.blocks)
        if len(set(blocks)) != len(blocks):
            raise ValueError("blocks has duplicates")
        if blocks and not 0 <= min(blocks) <= max(blocks) < n_blocks:
            raise ValueError(f"block ids must be in [0, {n_blocks})")
        if not blocks:
            raise ValueError("no blocks selected")
        stray = sorted(set(cfg.views) - set(blocks))
        if stray:
            raise ValueError(f"views given for blocks not in the dashboard: {stray}")
        for views in cfg.views.values():
            validate_views(views, block_size)

        tokens = tokens.cpu()
        n_rows, seq_len = tokens.shape
        ignore = cfg.ignore_token_ids
        if ignore is None:
            ignore = list(getattr(tokenizer, "all_special_ids", []))
        ignore_t = torch.tensor(sorted(set(ignore)), dtype=tokens.dtype)

        generator = torch.Generator(device=device)
        generator.manual_seed(cfg.seed)
        edges = log_hist_edges(cfg.hist_bins_per_decade)
        h_top_acc = max(cfg.top_context_half, cfg.context_half)
        chunks = [
            blocks[i : i + cfg.block_batch_size]
            for i in range(0, len(blocks), cfg.block_batch_size)
        ]
        encoders = [BlockEncoder(bsf, chunk) for chunk in chunks]
        Rs = [decoder_bases(bsf, torch.tensor(chunk))[1].to(device) for chunk in chunks]
        accs = [
            BlockAccumulator(
                n_blocks=len(chunk),
                block_size=block_size,
                n_top=cfg.n_top,
                n_points=cfg.n_points,
                context_half=cfg.context_half,
                top_context_half=h_top_acc,
                hist_edges=edges,
                device=device,
                window_dtype=cfg.torch_coord_dtype,
                generator=generator,
            )
            for chunk in chunks
        ]

        n_valid = 0
        positions = torch.arange(seq_len)
        mb = cfg.minibatch_size_prompts
        for start in tqdm(
            range(0, n_rows, mb), desc="Block dashboard", disable=not cfg.verbose
        ):
            batch = tokens[start : start + mb]
            b = batch.shape[0]
            acts = wrapper(batch, return_logits=False)[hook_point]
            x = acts.reshape(b * seq_len, -1)
            valid = ~torch.isin(batch, ignore_t)
            n_valid += int(valid.sum())
            gidx = (torch.arange(start, start + b)[:, None] * seq_len + positions).to(
                device
            )
            valid = valid.to(device)
            for encoder, R, acc in zip(encoders, Rs, accs):
                z = encoder.encode(x).to(device, torch.float32)  # (N, G, B)
                coords = torch.einsum("ngb,gcb->ngc", z, R)
                acc.update(coords.view(b, seq_len, -1, block_size), valid, gidx)

        W_U = get_logit_unembed(wrapper if kind == "ie" else wrapper.model, wrapper.W_U)
        W_U = W_U.float()
        to_resid = _resid_direction_fn(wrapper, kind)
        tokens_np = tokens.numpy().astype(np.int64)
        block_data: dict[int, BlockData] = {}
        for chunk, acc in zip(chunks, accs):
            res = acc.results()
            Q, _ = decoder_bases(bsf, torch.tensor(chunk))
            built = [
                self._build_block(g, j, res, tokens_np, n_valid, edges.numpy())
                for j, g in enumerate(chunk)
            ]
            _add_logits(built, Q, W_U, to_resid, cfg.n_logits)
            for block in built:
                block_data[block.block] = block

        used_ids: set[int] = set()
        for block in block_data.values():
            used_ids.update(np.unique(block.ctx_tokens).tolist())
            used_ids.update(np.unique(block.top_ctx_tokens).tolist())
            for table in block.logits.get("pcs", []) + [block.logits.get("mean")]:
                if table:
                    used_ids.update(t for t, _ in table["pos"] + table["neg"])
        used_ids.discard(-1)
        vocab = token_strings(tokenizer, sorted(used_ids))
        d_vocab = max(int(W_U.shape[1]), len(tokenizer), max(used_ids, default=0) + 1)

        meta = bsf.cfg.metadata
        model_name = getattr(meta, "model_name", None)
        info: dict[str, Any] = {
            "title": cfg.title
            or f"{model_name or 'model'} · {hook_point} · {n_blocks} blocks of "
            f"{block_size}",
            "model_name": model_name,
            "hook_point": hook_point,
            "dataset_path": getattr(meta, "dataset_path", None),
            "architecture": bsf.cfg.architecture(),
            "d_in": int(bsf.cfg.d_in),
            "d_sae": int(bsf.cfg.d_sae),
            "n_blocks": int(n_blocks),
            "block_size": int(block_size),
            "d_vocab": int(d_vocab),
            "n_sequences": int(n_rows),
            "seq_len": int(seq_len),
            "n_tokens": int(n_valid),
            "block_order": blocks,
            "config": cfg.to_dict(),
            "metadata": cfg.metadata,
        }
        return BlockDashboardData(info=info, vocab=vocab, blocks=block_data)

    def _build_block(
        self,
        g: int,
        j: int,
        res: AccumulatorResults,
        tokens: np.ndarray,
        n_tokens: int,
        edges: np.ndarray,
    ) -> BlockData:
        cfg = self.cfg
        seq_len = tokens.shape[1]
        H = max(cfg.top_context_half, cfg.context_half)

        top_ok = res.top_act[j] > 0
        t_gidx = res.top_gidx[j][top_ok]
        t_act = res.top_act[j][top_ok]
        t_coords = res.top_coords[j][top_ok]
        t_win = res.top_window[j][top_ok]
        s_ok = res.sample_key[j] < 1.0
        s_gidx = res.sample_gidx[j][s_ok]
        in_top = np.isin(s_gidx, t_gidx)
        rest = ~in_top

        gidx = np.concatenate([t_gidx, s_gidx[rest]])
        act = np.concatenate([t_act, res.sample_act[j][s_ok][rest]])
        raw = np.concatenate([t_coords, res.sample_coords[j][s_ok][rest]])
        h = cfg.context_half
        ctx_act = np.concatenate(
            [t_win[:, H - h : H + h + 1], res.sample_window[j][s_ok][rest]]
        )
        flags = np.full(len(gidx), FLAG_SAMPLE, dtype=np.uint8)
        flags[: len(t_gidx)] = FLAG_TOP | np.where(
            np.isin(t_gidx, s_gidx), FLAG_SAMPLE, 0
        )
        is_sample = (flags & FLAG_SAMPLE) > 0

        center, components, variance = _pca(raw[is_sample], t_coords)
        coords = (raw - center) @ components.T

        seq, pos = gidx // seq_len, gidx % seq_len
        ht = cfg.top_context_half
        hist_edges, hist_counts = _hist(res.hist_counts[j], edges)
        return BlockData(
            block=int(g),
            n_fire=int(res.n_fire[j]),
            n_tokens=int(n_tokens),
            act_sum=float(res.act_sum[j]),
            seq=seq,
            pos=pos,
            act=act.astype(np.float32),
            coords=coords.astype(np.float32),
            flags=flags,
            ctx_tokens=_token_windows(tokens, seq, pos, h),
            ctx_act=ctx_act.astype(np.float32),
            top_ctx_tokens=_token_windows(
                tokens, seq[: len(t_gidx)], pos[: len(t_gidx)], ht
            ),
            top_ctx_act=t_win[:, H - ht : H + ht + 1].astype(np.float32),
            center=(center @ components.T).astype(np.float32),
            components=components.astype(np.float32),
            explained_variance=variance.astype(np.float32),
            hist_edges=hist_edges,
            hist_counts=hist_counts,
            views=list(cfg.views.get(int(g), [])),
        )


def _pca(
    sample: np.ndarray, top: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Principal axes of the uniform sample (or of all points, if the sample has fewer than 2).

    Returns the centre (B,), the axes as rows (B, B) ordered by variance, and the variances.
    Each axis's sign is chosen so that the top firings have positive mean coordinate.
    """
    B = top.shape[1] if top.ndim == 2 else sample.shape[1]
    X = sample if len(sample) >= 2 else np.concatenate([sample, top])
    X = X.astype(np.float64)
    if len(X) == 0:
        return np.zeros(B), np.eye(B), np.zeros(B)
    center = X.mean(0)
    Xc = X - center
    cov = Xc.T @ Xc / max(len(X) - 1, 1)
    variance, vectors = np.linalg.eigh(cov)
    order = np.argsort(variance)[::-1]
    variance = np.clip(variance[order], 0.0, None)
    components = vectors[:, order].T
    ref = (top.astype(np.float64).mean(0) - center) if len(top) else None
    if ref is not None:
        signs = np.where(components @ ref < 0, -1.0, 1.0)
    else:
        biggest = np.abs(components).argmax(axis=1)
        signs = np.sign(components[np.arange(B), biggest])
        signs[signs == 0] = 1.0
    return center, components * signs[:, None], variance


def _token_windows(
    tokens: np.ndarray, seq: np.ndarray, pos: np.ndarray, h: int
) -> np.ndarray:
    """``tokens[seq, pos - h : pos + h + 1]`` for each point, -1 outside the sequence."""
    seq_len = tokens.shape[1]
    offs = np.arange(-h, h + 1)
    p = pos[:, None] + offs
    ok = (p >= 0) & (p < seq_len)
    out = tokens[seq[:, None], np.clip(p, 0, seq_len - 1)]
    return np.where(ok, out, -1)


def _hist(counts: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Turns ``torch.bucketize`` counts over ``edges`` into a histogram trimmed to the range
    with firings and merged to at most ``MAX_HIST_BINS`` (log-spaced) bins.
    """
    inner = counts[1 : len(edges)].copy()  # inner[i] counts (edges[i], edges[i + 1]]
    inner[0] += counts[0]
    inner[-1] += counts[len(edges)]
    nz = np.nonzero(inner)[0]
    if len(nz) == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.int64)
    lo, hi = int(nz[0]), int(nz[-1]) + 1
    factor = math.ceil((hi - lo) / MAX_HIST_BINS)
    starts = np.arange(0, hi - lo, factor)
    merged = np.add.reduceat(inner[lo:hi], starts).astype(np.int64)
    idx = np.minimum(lo + np.arange(len(starts) + 1) * factor, hi)
    return edges[idx].astype(np.float32), merged


def _add_logits(
    blocks: list[BlockData],
    Q: Tensor,
    W_U: Tensor,
    to_resid: Callable[[Tensor], Tensor],
    n_logits: int,
    batch_blocks: int = 64,
) -> None:
    """
    Adds to each block the tokens with the largest positive and negative logit effect along
    each principal axis and along the mean contribution (unit directions, through the
    unembedding with the final norm's scale folded in).
    """
    if n_logits <= 0:
        return
    device = W_U.device
    for i in range(0, len(blocks), batch_blocks):
        group = blocks[i : i + batch_blocks]
        Qg = Q[i : i + len(group)].to(device, torch.float32)  # (g, d, B)
        comps = torch.tensor(np.stack([b.components for b in group]), device=device)
        centers = torch.tensor(np.stack([b.center for b in group]), device=device)
        # Back from principal-axis coordinates to the Q basis
        mean_q = torch.einsum("gk,gkb->gb", centers, comps)
        mean_q = mean_q / mean_q.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        dirs = torch.cat([comps, mean_q[:, None]], dim=1)  # (g, B + 1, B)
        model_dirs = torch.einsum("gkb,gdb->gkd", dirs, Qg)
        g, k, d = model_dirs.shape
        resid = to_resid(model_dirs.reshape(g * k, d)).to(device)
        logits = resid.float() @ W_U
        n = min(n_logits, logits.shape[1])
        top = logits.topk(n, dim=1)
        bottom = logits.topk(n, dim=1, largest=False)
        top_i, top_v = top.indices.view(g, k, n).tolist(), top.values.view(g, k, n)
        bot_i, bot_v = bottom.indices.view(g, k, n).tolist(), bottom.values.view(
            g, k, n
        )
        top_v, bot_v = top_v.tolist(), bot_v.tolist()
        for j, block in enumerate(group):
            tables = [
                {
                    "pos": [[t, round(v, 4)] for t, v in zip(top_i[j][a], top_v[j][a])],
                    "neg": [[t, round(v, 4)] for t, v in zip(bot_i[j][a], bot_v[j][a])],
                }
                for a in range(k)
            ]
            has_mean = block.n_fire > 0 and float(np.abs(block.center).sum()) > 0
            block.logits = {
                "pcs": tables[:-1],
                "mean": tables[-1] if has_mean else None,
            }


def wrap_model(
    model: Any,
    hook_point: str,
    sae: Optional[SAE] = None,  # type: ignore[type-arg]
    tokenizer: Optional[PreTrainedTokenizerBase] = None,
) -> tuple[Any, str]:
    """
    Wraps ``model`` so that ``wrapper(tokens, return_logits=False)[hook_point]`` gives the
    activations at ``hook_point``. Returns the wrapper and its kind ("tl", "hf" or "ie").
    """
    activation_config = ActivationConfig(hook_point, [])
    if isinstance(model, InterpEngineWrapper):
        head_index = sae_hook_head_index(sae) if sae is not None else None
        return model.derive(activation_config, head_index=head_index), "ie"
    if isinstance(model, TransformerLensWrapper):
        return _check_hook(model, hook_point), "tl"
    if isinstance(model, HuggingFaceModelWrapper):
        return _check_hook(model, hook_point), "hf"
    if isinstance(model, HookedRootModule):
        return TransformerLensWrapper(model, activation_config), "tl"  # type: ignore
    if isinstance(model, PreTrainedModel):
        if tokenizer is None:
            raise ValueError("Pass the tokenizer with a HuggingFace model")
        hf_config = HFActivationConfig(hook_point, [])
        return HuggingFaceModelWrapper(model, tokenizer, hf_config), "hf"
    raise TypeError(f"Unsupported model type {type(model).__name__}")


def _check_hook(wrapper: Any, hook_point: str) -> Any:
    if wrapper.activation_config.primary_hook_point != hook_point:
        raise ValueError(
            f"The model wrapper reads {wrapper.activation_config.primary_hook_point}, "
            f"but the BSF reads {hook_point}"
        )
    return wrapper


def _resid_direction_fn(wrapper: Any, kind: str) -> Callable[[Tensor], Tensor]:
    if kind == "ie":
        return lambda d: to_resid_direction_ie(d, wrapper)
    if kind == "hf":
        return lambda d: to_resid_direction_hf(d, wrapper)
    return lambda d: to_resid_direction(d, wrapper)


_BYTE_TOKEN = re.compile(r"<0x([0-9A-Fa-f]{2})>")


def token_strings(
    tokenizer: PreTrainedTokenizerBase, ids: Sequence[int]
) -> dict[int, str]:
    """
    The text of each token, with real spaces and newlines (the viewer marks whitespace).
    Handles byte-level vocabularies (GPT-2 style), SentencePiece's "▁" and byte tokens.
    """
    raw = tokenizer.convert_ids_to_tokens(list(ids))
    byte_level = is_byte_level_tokenizer(tokenizer)
    out: dict[int, str] = {}
    for i, tok in zip(ids, raw):
        if tok is None:
            text = ""
        elif byte_level:
            text = decode_byte_level_token(tok)
        else:
            text = tok.replace("▁", " ")
            m = _BYTE_TOKEN.fullmatch(text)
            if m and int(m.group(1), 16) < 0x80:
                text = chr(int(m.group(1), 16))
        out[int(i)] = text
    return out


@torch.no_grad()
def estimate_block_firing_rates(
    sae: SAE,  # type: ignore[type-arg]
    model: Any,
    tokens: Int[Tensor, "batch seq"],
    tokenizer: Optional[PreTrainedTokenizerBase] = None,
    hook_point: Optional[str] = None,
    minibatch_size_prompts: int = 16,
    block_batch_size: int = 4096,
    ignore_token_ids: Optional[list[int]] = None,
    verbose: bool = True,
) -> np.ndarray:
    """
    The firing rate of every block of a BSF on ``tokens``, shape ``(n_blocks,)``: useful
    for choosing blocks (see ``pick_blocks``).
    """
    if not is_bsf(sae):
        raise TypeError(f"{type(sae).__name__} is not a block-sparse featurizer")
    bsf: BSF = sae  # type: ignore[assignment]
    hook_point = hook_point or bsf.cfg.metadata.hook_name
    if hook_point is None:
        raise ValueError("Set hook_point: the BSF's metadata has no hook_name")
    wrapper, _ = wrap_model(model, hook_point, bsf, tokenizer)
    tokenizer = tokenizer or getattr(wrapper, "tokenizer", None)
    ignore = ignore_token_ids
    if ignore is None:
        ignore = list(getattr(tokenizer, "all_special_ids", []))
    ignore_t = torch.tensor(sorted(set(ignore)), dtype=tokens.dtype)
    n_blocks = block_latents(bsf).shape[0]
    encoders = [
        BlockEncoder(bsf, range(i, min(i + block_batch_size, n_blocks)))
        for i in range(0, n_blocks, block_batch_size)
    ]
    device = bsf.W_dec.device
    counts = torch.zeros(n_blocks, dtype=torch.long, device=device)
    n_valid = 0
    tokens = tokens.cpu()
    for start in tqdm(
        range(0, tokens.shape[0], minibatch_size_prompts),
        desc="Block firing rates",
        disable=not verbose,
    ):
        batch = tokens[start : start + minibatch_size_prompts]
        acts = wrapper(batch, return_logits=False)[hook_point]
        x = acts.reshape(batch.numel(), -1)
        valid = (~torch.isin(batch, ignore_t)).reshape(-1).to(device)
        n_valid += int(valid.sum())
        offset = 0
        for encoder in encoders:
            fires = encoder.encode(x).ne(0).any(-1) & valid[:, None]
            counts[offset : offset + encoder.n_blocks] += fires.sum(0)
            offset += encoder.n_blocks
    return (counts.double() / max(n_valid, 1)).cpu().numpy()


def pick_blocks(
    firing_rates: np.ndarray,
    include: Sequence[int] = (),
    n_most_frequent: int = 0,
    n_random: int = 0,
    min_firing_rate: float = 0.0,
    seed: int = 0,
) -> list[int]:
    """
    Block ids for a dashboard: ``include`` first, then the ``n_most_frequent`` most
    frequently firing blocks, then ``n_random`` random blocks with firing rate above
    ``min_firing_rate`` (all without repeats).
    """
    chosen = list(dict.fromkeys(int(g) for g in include))
    seen = set(chosen)
    frequent = [int(g) for g in np.argsort(-firing_rates, kind="stable")]
    chosen += [g for g in frequent if g not in seen][:n_most_frequent]
    seen = set(chosen)
    live = [int(g) for g in np.nonzero(firing_rates > min_firing_rate)[0]]
    live = [g for g in live if g not in seen]
    rng = np.random.default_rng(seed)
    picked = rng.choice(len(live), size=min(n_random, len(live)), replace=False)
    chosen += [live[i] for i in sorted(picked.tolist())]
    return chosen
