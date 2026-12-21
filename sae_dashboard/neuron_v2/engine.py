"""One pass over the corpus for every neuron of a source: the sigma, calibration and main stages.

For each neuron we keep:
  top / bot      K_MAIN gate-open examples with the largest and the most negative a (one per document)
  etop / ebot    K_ECHO gate-closed examples ("echoes") with the largest and the most negative a
  band0..band6   K_BAND random examples per activation band (band edges from a calibration histogram)
  hist, stats    sigma-relative log histogram split by gate state, and sums, on subsampled tokens
For each example: doc id, peak position, a, gate and up at the peak, the activations at offsets
WIN_LO..WIN_HI around the peak (NaN outside the document), and one gate-closed bit per window token.

With a dense source this computes exactly what ``dash.py`` in the Neuronpedia repo computes.
With a per-neuron mask (MoE), a neuron only sees the tokens in its mask: they are the only
candidates for its lists, and the only tokens in its histogram, sums and counts.

The main stage can run on one shard of the documents; :mod:`sae_dashboard.neuron_v2.merge`
combines the shards. It writes a checkpoint now and then and resumes from it.
"""

from __future__ import annotations

import math
import os
import time
from typing import Any, Callable

import numpy as np
import numpy.typing as npt
import torch

from sae_dashboard.neuron_v2.constants import (
    BAND_EVERY,
    BAND_STRIDE,
    BANDS,
    CKPT_MIN,
    HB,
    HIST_BINS,
    HIST_STRIDE,
    LIST_K,
    LISTS,
    LOGIT_K,
    REPORT_Q,
    TOKEN_BUDGET,
    WIN_HI,
    WIN_LO,
    W,
)
from sae_dashboard.neuron_v2.corpus import make_batch, plan_batches
from sae_dashboard.neuron_v2.sources import NeuronSource, StopForward

Arr = npt.NDArray[Any]

State = dict[str, Any]


def log(*a: Any) -> None:
    """Print with a timestamp."""
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class Engine:
    """Runs the stages for one source on one device."""

    def __init__(
        self,
        model: Any,
        decoder: Any,
        source: NeuronSource,
        device: torch.device,
        token_budget: int = TOKEN_BUDGET,
        hist_chunk_elems: int = 2**28,
    ):
        self.model = model
        self.decoder = decoder
        self.source = source
        self.dev = device
        self.token_budget = token_budget
        self.hist_chunk_elems = hist_chunk_elems
        self.off = torch.arange(WIN_LO, WIN_HI + 1, device=device)
        self.shift = torch.arange(W, device=device, dtype=torch.int64)
        self.ctx: dict[str, Any] = {}

    # ------------------------------------------------------------ histogram helpers

    def hist_index(
        self, a: torch.Tensor, g: torch.Tensor, sigma: torch.Tensor
    ) -> torch.Tensor:
        """Histogram bin (int64) for each element. a, g: [M, N]; sigma: [N]."""
        m = (a.float().abs() / sigma).clamp_min(1e-30)
        k = (
            torch.floor((torch.log10(m) + 3.0) * (64 / 6))
            .add_(1)
            .clamp_(0, HB - 1)
            .long()
        )
        k += (a < 0).long() * HB
        k += (g <= 0).long() * (2 * HB)
        return k

    def hist_add(
        self,
        hist: torch.Tensor,
        a: torch.Tensor,
        g: torch.Tensor,
        sigma: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> None:
        """Add [M, N] activations to hist [N, HIST_BINS] (int64); entries where mask is False are skipped."""
        N = a.shape[1]
        base = torch.arange(N, device=a.device, dtype=torch.int64) * HIST_BINS
        chunk = max(1, self.hist_chunk_elems // max(N, 1))
        dump = N * HIST_BINS
        for i in range(0, a.shape[0], chunk):
            k = self.hist_index(a[i : i + chunk], g[i : i + chunk], sigma) + base
            if mask is None:
                hist += torch.bincount(k.flatten(), minlength=N * HIST_BINS).view(
                    N, HIST_BINS
                )
            else:
                k.masked_fill_(~mask[i : i + chunk], dump)
                hist += torch.bincount(k.flatten(), minlength=dump + 1)[:dump].view(
                    N, HIST_BINS
                )

    # ------------------------------------------------------------ example lists

    def new_list(self, N: int, K: int) -> dict[str, torch.Tensor]:
        """Empty example list for N neurons with K slots each."""
        dev = self.dev
        return {
            "score": torch.full((N, K), -math.inf, device=dev),
            "act": torch.zeros((N, K), device=dev),
            "doc": torch.full((N, K), -1, device=dev, dtype=torch.int32),
            "pos": torch.zeros((N, K), device=dev, dtype=torch.int16),
            "win": torch.full((N, K, W), math.nan, device=dev, dtype=torch.float16),
            "gbits": torch.zeros((N, K), device=dev, dtype=torch.int64),
            "pg": torch.zeros((N, K), device=dev, dtype=torch.float16),
            "pu": torch.zeros((N, K), device=dev, dtype=torch.float16),
        }

    def merge(
        self,
        st: dict[str, torch.Tensor],
        cs: torch.Tensor,
        cpos: torch.Tensor,
        ctx: dict[str, Any],
    ) -> None:
        """Merge per-document candidates into list st.

        cs: [B, N] float32 scores (-inf means no candidate); cpos: [B, N] peak positions.
        ctx: dict with A, G, U ([B, T, N]), lens [B], docs [B], and M: None or the per-neuron
        mask [B, T, N] (MoE: the token was routed to the neuron's expert).
        """
        K = st["score"].shape[1]
        allscore = torch.cat([st["score"], cs.T], 1)
        top, idx = allscore.topk(K, dim=1)
        new = idx >= K
        if not bool(new.any()):
            return
        old = idx.clamp(max=K - 1)
        for key in ("act", "doc", "pos", "gbits", "pg", "pu"):
            st[key] = st[key].gather(1, old)
        st["win"] = st["win"].gather(1, old[..., None].expand(-1, -1, W))
        st["score"] = top
        n_i, k_i = new.nonzero(as_tuple=True)
        b = idx[n_i, k_i] - K
        p = cpos[b, n_i].long()
        A, G, U = ctx["A"], ctx["G"], ctx["U"]
        T = A.shape[1]
        t = p[:, None] + self.off[None]
        inr = (t >= 0) & (t < ctx["lens"][b][:, None])
        tc = t.clamp(0, T - 1)
        bb, nn_ = b[:, None], n_i[:, None]
        w = A[bb, tc, nn_].float().masked_fill(~inr, math.nan)
        gw = G[bb, tc, nn_]
        counted = inr
        M = ctx.get("M")
        if M is not None:
            # A token outside the neuron's mask (MoE: not routed to its expert) never reaches the
            # neuron, so its value in the window is 0, whatever the expert would compute on it.
            counted = inr & M[bb, tc, nn_]
            w = w.masked_fill(inr & ~counted, 0.0)
        st["win"][n_i, k_i] = f16(w)
        st["gbits"][n_i, k_i] = (((gw <= 0) & counted).long() << self.shift[None]).sum(
            1
        )
        st["act"][n_i, k_i] = A[b, p, n_i].float()
        st["pg"][n_i, k_i] = f16(G[b, p, n_i])
        st["pu"][n_i, k_i] = f16(U[b, p, n_i])
        st["doc"][n_i, k_i] = ctx["docs"][b]
        st["pos"][n_i, k_i] = p.to(torch.int16)
        empty = torch.isinf(top) & (top < 0)
        st["doc"][empty] = -1

    # ------------------------------------------------------------ batches

    def run_batches(
        self,
        toks: Arr,
        offs: Arr,
        batches: list[Arr],
        label: str,
        start: int = 0,
        on_batch: Callable[[int], None] | None = None,
    ) -> None:
        """Forward every batch with the source's current proc; log progress."""
        t0 = time.time()
        ntok = 0
        total = sum(int((offs[b + 1] - offs[b]).sum()) for b in batches[start:])
        for bi in range(start, len(batches)):
            ids, attn, lens, docs, valid = make_batch(toks, offs, batches[bi], self.dev)
            self.ctx.update(lens=lens, docs=docs, valid=valid, bi=bi)
            self.source.reset()
            with torch.no_grad():
                try:
                    self.decoder(input_ids=ids, attention_mask=attn, use_cache=False)
                except StopForward:
                    pass
            ntok += int(lens.sum())
            if on_batch:
                on_batch(bi)
            if bi % 25 == 0 or bi == len(batches) - 1:
                el = time.time() - t0
                rate = ntok / max(el, 1e-6)
                mem = (
                    torch.cuda.max_memory_allocated() / 2**30
                    if self.dev.type == "cuda"
                    else 0.0
                )
                log(
                    f"[{label}] batch {bi + 1}/{len(batches)} tok {ntok / 1e6:.2f}M/{total / 1e6:.2f}M "
                    f"{rate:.0f} tok/s eta {(total - ntok) / max(rate, 1e-6) / 60:.1f} min "
                    f"mem {mem:.1f}G"
                )

    def _valid(self, mask: torch.Tensor | None) -> torch.Tensor:
        """[B, T, 1] or [B, T, N] mask of counted tokens."""
        v3 = self.ctx["valid"][:, :, None]
        return v3 if mask is None else (mask & v3)

    # ------------------------------------------------------------ stages

    def stage_sigma(self, toks: Arr, offs: Arr, docs: Arr) -> torch.Tensor:
        """Per-neuron RMS of a over a small document subset: [L, N]."""
        L, N = len(self.source.layer_ids), self.source.n_neurons
        sumsq = torch.zeros((L, N), device=self.dev, dtype=torch.float64)
        cnt = torch.zeros((L, N), device=self.dev, dtype=torch.float64)

        def fn(
            li: int,
            g: torch.Tensor,
            u: torch.Tensor,
            a: torch.Tensor,
            mask: torch.Tensor | None,
        ) -> None:
            v = self.ctx["valid"].reshape(-1)
            x = a.reshape(-1, a.shape[-1])[v].float()
            if mask is None:
                sumsq[li] += (x * x).sum(0).double()
                cnt[li] += x.shape[0]
            else:
                m = mask.reshape(-1, mask.shape[-1])[v]
                x = x * m
                sumsq[li] += (x * x).sum(0).double()
                cnt[li] += m.sum(0).double()

        self.source.proc = fn
        self.run_batches(
            toks, offs, plan_batches(offs, docs, self.token_budget), "sigma"
        )
        self.source.proc = None
        return (sumsq / cnt.clamp_min(1)).sqrt().float().clamp_min(1e-6)

    def stage_calib(
        self, toks: Arr, offs: Arr, docs: Arr, sigma: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Full-token histograms over a document subset; returns hist, vmin, vmax."""
        L, N = sigma.shape
        hist = torch.zeros((L, N, HIST_BINS), device=self.dev, dtype=torch.int64)
        vmin = torch.full((L, N), math.inf, device=self.dev)
        vmax = torch.full((L, N), -math.inf, device=self.dev)

        def fn(
            li: int,
            g: torch.Tensor,
            u: torch.Tensor,
            a: torch.Tensor,
            mask: torch.Tensor | None,
        ) -> None:
            v = self.ctx["valid"].reshape(-1)
            x = a.reshape(-1, a.shape[-1])[v]
            gg = g.reshape(-1, g.shape[-1])[v]
            if mask is None:
                self.hist_add(hist[li], x, gg, sigma[li])
                vmin[li] = torch.minimum(vmin[li], x.amin(0).float())
                vmax[li] = torch.maximum(vmax[li], x.amax(0).float())
            else:
                m = mask.reshape(-1, mask.shape[-1])[v]
                self.hist_add(hist[li], x, gg, sigma[li], m)
                xf = x.float()
                vmin[li] = torch.minimum(vmin[li], xf.masked_fill(~m, math.inf).amin(0))
                vmax[li] = torch.maximum(
                    vmax[li], xf.masked_fill(~m, -math.inf).amax(0)
                )

        self.source.proc = fn
        self.run_batches(
            toks, offs, plan_batches(offs, docs, self.token_budget), "calib"
        )
        self.source.proc = None
        return hist, vmin, vmax

    def calibrate(
        self,
        toks: Arr,
        offs: Arr,
        all_docs: Arr,
        calib_tokens: float,
        sigma_tokens: float,
    ) -> dict[str, torch.Tensor]:
        """Sigma and calibration stages on evenly spaced subsets of all_docs."""
        L = len(self.source.layer_ids)
        n_tok = int((offs[all_docs + 1] - offs[all_docs]).sum())
        step_c = max(1, round(n_tok / calib_tokens))
        step_s = max(1, round(n_tok / sigma_tokens))
        sigma = self.stage_sigma(toks, offs, all_docs[::step_s])
        hist, vmin, vmax = self.stage_calib(toks, offs, all_docs[::step_c], sigma)
        qs = sorted({q for b in BANDS for q in b})
        qv = torch.stack(
            [
                hist_quantiles(hist[li], sigma[li], vmin[li], vmax[li], qs)
                for li in range(L)
            ]
        )
        col = {q: i for i, q in enumerate(qs)}
        edges = torch.stack(
            [
                qv[:, :, [col[b[0]] for b in BANDS]],
                qv[:, :, [col[b[1]] for b in BANDS]],
            ],
            2,
        ).reshape(L, -1, 2 * len(BANDS))
        cal_q = torch.stack(
            [
                hist_quantiles(hist[li], sigma[li], vmin[li], vmax[li], REPORT_Q)
                for li in range(L)
            ]
        )
        return {
            "sigma": sigma,
            "edges": edges,
            "cal_q": cal_q,
            "hist": hist.cpu(),
            "vmin": vmin,
            "vmax": vmax,
        }

    def new_main_state(self, L: int, N: int) -> State:
        """GPU state for the main stage."""
        dev = self.dev
        return {
            "lists": [
                {name: self.new_list(N, LIST_K[name]) for name in LISTS}
                for _ in range(L)
            ],
            "hist": torch.zeros((L, N, HIST_BINS), device=dev, dtype=torch.int64),
            "sum": torch.zeros((L, N), device=dev, dtype=torch.float64),
            "sumsq": torch.zeros((L, N), device=dev, dtype=torch.float64),
            "abs_open": torch.zeros((L, N), device=dev, dtype=torch.float64),
            "abs_closed": torch.zeros((L, N), device=dev, dtype=torch.float64),
            "n_open": torch.zeros((L, N), device=dev, dtype=torch.float64),
            # tokens counted: all of them (count), and per neuron for masked sources
            "count": torch.zeros((), device=dev, dtype=torch.float64),
            "count_n": torch.zeros((L, N), device=dev, dtype=torch.float64),
        }

    def stage_main(
        self,
        toks: Arr,
        offs: Arr,
        docs: Arr,
        sigma: torch.Tensor,
        edges: torch.Tensor,
        ckpt: str | None,
    ) -> State:
        """Main pass over docs; returns the GPU state."""
        L, N = sigma.shape
        batches = plan_batches(offs, docs, self.token_budget)
        start = 0
        if ckpt and os.path.exists(ckpt):
            saved = torch.load(ckpt, map_location="cpu", weights_only=False)
            S = to_device(saved["state"], self.dev)
            start = saved["next_batch"]
            log(f"resumed from checkpoint at batch {start}/{len(batches)}")
            del saved
        else:
            S = self.new_main_state(L, N)
        lo = edges[:, :, : len(BANDS)]
        hi = edges[:, :, len(BANDS) :]
        ninf, pinf = -math.inf, math.inf
        dev = self.dev

        def fn(
            li: int,
            g: torch.Tensor,
            u: torch.Tensor,
            a: torch.Tensor,
            mask: torch.Tensor | None,
        ) -> None:
            v3 = self._valid(mask)
            ctx = {
                "A": a,
                "G": g,
                "U": u,
                "lens": self.ctx["lens"],
                "docs": self.ctx["docs"],
                "M": mask,
            }
            lists = S["lists"][li]
            m_open = (g > 0) & v3
            x = a.masked_fill(~m_open, ninf)
            val, pos = x.max(1)
            self.merge(lists["top"], val.float(), pos, ctx)
            x = a.masked_fill(~m_open, pinf)
            val, pos = x.min(1)
            self.merge(lists["bot"], -val.float(), pos, ctx)
            m_cl = (~(g > 0)) & v3
            del m_open
            x = a.masked_fill(~m_cl, ninf)
            val, pos = x.max(1)
            self.merge(lists["etop"], val.float(), pos, ctx)
            x = a.masked_fill(~m_cl, pinf)
            val, pos = x.min(1)
            self.merge(lists["ebot"], -val.float(), pos, ctx)
            del m_cl, x

            if self.ctx["bi"] % BAND_EVERY == 0:
                sa = a[:, 1::BAND_STRIDE]
                sv = v3[:, 1::BAND_STRIDE]
                pr = torch.rand(sa.shape, device=dev, dtype=torch.float16)
                for bi_ in range(len(BANDS)):
                    inb = (
                        (sa >= lo[li, :, bi_].to(sa.dtype))
                        & (sa < hi[li, :, bi_].to(sa.dtype))
                        & sv
                    )
                    pv, pp = pr.masked_fill(~inb, -1.0).max(1)
                    pvf = pv.float()
                    pvf = pvf.masked_fill(pvf < 0, ninf)
                    self.merge(lists[f"band{bi_}"], pvf, 1 + pp * BAND_STRIDE, ctx)
                del pr

            vs = self.ctx["valid"][:, 1::HIST_STRIDE].reshape(-1)
            sa = a[:, 1::HIST_STRIDE].reshape(-1, a.shape[-1])[vs]
            sg = g[:, 1::HIST_STRIDE].reshape(-1, g.shape[-1])[vs]
            xf = sa.float()
            op = sg > 0
            sm: torch.Tensor | None = None
            if mask is None:
                self.hist_add(S["hist"][li], sa, sg, sigma[li])
                S["count_n"][li] += sa.shape[0]
            else:
                sm = mask[:, 1::HIST_STRIDE].reshape(-1, mask.shape[-1])[vs]
                self.hist_add(S["hist"][li], sa, sg, sigma[li], sm)
                xf = xf * sm
                op = op & sm
                S["count_n"][li] += sm.sum(0).double()
            S["sum"][li] += xf.sum(0).double()
            S["sumsq"][li] += (xf * xf).sum(0).double()
            S["n_open"][li] += op.sum(0).double()
            S["abs_open"][li] += (xf.abs() * op).sum(0).double()
            if sm is None:
                S["abs_closed"][li] += (xf.abs() * ~op).sum(0).double()
            else:
                S["abs_closed"][li] += (xf.abs() * (~op & sm)).sum(0).double()
            if li == 0:
                S["count"].add_(sa.shape[0])

        last_ckpt = [time.time()]

        def on_batch(bi: int) -> None:
            if (
                ckpt
                and time.time() - last_ckpt[0] > CKPT_MIN * 60
                and bi < len(batches) - 1
            ):
                t0 = time.time()
                torch.save(
                    {"state": to_device(S, "cpu"), "next_batch": bi + 1}, ckpt + ".tmp"
                )
                os.replace(ckpt + ".tmp", ckpt)
                last_ckpt[0] = time.time()
                log(f"checkpoint at batch {bi + 1} ({time.time() - t0:.0f}s)")

        self.source.proc = fn
        self.run_batches(toks, offs, batches, "main", start=start, on_batch=on_batch)
        self.source.proc = None
        return S

    def stage_logits(
        self, n_vocab: int, k: int = LOGIT_K, chunk: int = 2048
    ) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Direct logit effect of each neuron's output direction; per layer (ids, vals) for both signs."""
        WU = self.model.get_output_embeddings().weight[:n_vocab]
        d = WU.shape[1]
        ones = torch.ones((1, d), device=WU.device, dtype=WU.dtype)
        fscale = self.decoder.norm(ones)[0].float()
        res: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        N = self.source.n_neurons
        with torch.no_grad():
            for li in range(len(self.source.layer_ids)):
                pscale = self.source.post_scale(li, ones)
                ids_p = torch.empty((N, k), dtype=torch.int32, device=WU.device)
                val_p = torch.empty((N, k), device=WU.device)
                ids_n, val_n = torch.empty_like(ids_p), torch.empty_like(val_p)
                for i in range(0, N, chunk):
                    j = min(N, i + chunk)
                    Wd = self.source.down_columns(li, i, j)
                    v = (Wd.float() * (pscale * fscale)[:, None]).to(WU.dtype)
                    lg = (WU @ v).float()
                    tv, ti = lg.topk(k, dim=0)
                    bv, bi = (-lg).topk(k, dim=0)
                    ids_p[i:j], val_p[i:j] = ti.T.int(), tv.T
                    ids_n[i:j], val_n[i:j] = bi.T.int(), -bv.T
                res.append((ids_p.cpu(), val_p.cpu(), ids_n.cpu(), val_n.cpu()))
        return res


# ---------------------------------------------------------------- shared helpers


def f16(x: torch.Tensor) -> torch.Tensor:
    """Cast to float16 without overflow to inf."""
    return x.float().clamp(-65000, 65000).half()


def to_device(obj: Any, dev: Any) -> Any:
    """Move a nested dict/list of tensors to dev."""
    if isinstance(obj, torch.Tensor):
        return obj.to(dev)
    if isinstance(obj, dict):
        return {k: to_device(v, dev) for k, v in obj.items()}  # type: ignore
    if isinstance(obj, list):
        return [to_device(v, dev) for v in obj]  # type: ignore
    return obj


def mag_bounds() -> tuple[Arr, Arr]:
    """Lower and upper |a|/sigma bound of each of the HB bins (bin HB-1 upper bound set later)."""
    e = 10.0 ** (-3.0 + np.arange(65) * 6 / 64)
    lo = np.concatenate([[0.0], e])
    hi = np.concatenate([[1e-3], e[1:], [np.inf]])
    return lo, hi


def hist_quantiles(
    hist: torch.Tensor,
    sigma: torch.Tensor,
    vmin: torch.Tensor,
    vmax: torch.Tensor,
    qs: list[float],
) -> torch.Tensor:
    """Quantiles of a from the histogram (gate states combined). Returns [N, len(qs)] float32."""
    h = hist.double()
    c = h[:, : 2 * HB] + h[:, 2 * HB :]
    pos, neg = c[:, :HB], c[:, HB:]
    ordered = torch.cat([neg.flip(1), pos], 1)  # ascending values
    lo, hi = mag_bounds()
    lo_t = torch.tensor(lo, device=hist.device, dtype=torch.float64)
    hi_t = torch.tensor(hi, device=hist.device, dtype=torch.float64)
    s = sigma.double().to(hist.device)[:, None]
    top_mag = (
        torch.maximum(vmax.double().abs(), vmin.double().abs()).to(hist.device)[:, None]
        / s
    )
    hi_full = hi_t[None].repeat(len(s), 1)
    hi_full[:, -1] = torch.maximum(
        top_mag[:, 0], torch.tensor(1e3, device=hist.device, dtype=torch.float64)
    )
    lo_full = lo_t[None].expand_as(hi_full)
    v_lo = torch.cat([-hi_full.flip(1), lo_full], 1) * s
    v_hi = torch.cat([-lo_full.flip(1), hi_full], 1) * s
    cdf = ordered.cumsum(1)
    tot = cdf[:, -1:].clamp_min(1)
    out: list[torch.Tensor] = []
    for q in qs:
        tgt = q * tot
        j = torch.searchsorted(cdf, tgt).clamp_(max=2 * HB - 1)
        prev = torch.where(
            j > 0, cdf.gather(1, (j - 1).clamp_min(0)), torch.zeros_like(tgt)
        )
        cnt = ordered.gather(1, j).clamp_min(1)
        f = ((tgt - prev) / cnt).clamp(0, 1)
        out.append(v_lo.gather(1, j) + f * (v_hi.gather(1, j) - v_lo.gather(1, j)))
    return torch.cat(out, 1).float()
