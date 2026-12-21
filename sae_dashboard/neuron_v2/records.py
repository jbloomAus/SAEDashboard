"""Per-neuron JSON records from ``raw/layer_XX.npz`` (what ``finalize.py`` and ``build_idx.py`` do).

Per layer, the records are separate gzip members written one after another into
``neurons/layer_XX.json.gz``. ``neurons/layer_XX.index.json`` holds N + 1 byte offsets, so neuron
n is bytes offsets[n] .. offsets[n+1]-1 (one HTTP Range request, then gunzip), and
``neurons/layer_XX.idx`` holds the same offsets as little-endian uint64.

Served layout (R2 ``neuron-dashboards/v2/``):
  corpus/docs.parquet, corpus/stats.json
  <model>/corpus/{tokens.npy, offsets.npy, vocab.json}
  <model>/meta.json, <model>/raw/layer_XX.npz, <model>/neurons/layer_XX.{json.gz,index.json,idx}
"""

from __future__ import annotations

import gzip
import json
import os
import time
from multiprocessing import get_context
from typing import Any

import numpy as np
import numpy.typing as npt
import orjson

from sae_dashboard.neuron_v2.constants import FORMAT_DOC, MOE_FORMAT_DOC

Arr = npt.NDArray[Any]

G: dict[str, Any] = {}


def log(*a: Any) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sig(x: Arr) -> list[float | None]:
    """Round each value to 3 significant digits (NaN becomes None) and return a list."""
    return [
        float(f"{v:.3g}") if v == v else None for v in x.astype(np.float64).tolist()
    ]


def r3(v: Any) -> float | None:
    """Round a scalar to about 4 significant digits."""
    v = float(v)
    if v == 0 or not np.isfinite(v):
        return v if np.isfinite(v) else None
    return round(v, int(max(0, 3 - np.floor(np.log10(abs(v))))))


def examples(prefix: str, n: int, k_axis: int | None = None) -> list[dict[str, Any]]:
    """Build example dicts for neuron n from list arrays named prefix_*."""
    a = G["arr"]
    toks, offs = G["toks"], G["offs"]
    lo = G["win_lo"]

    def get(key: str) -> Arr:
        if k_axis is None:
            return a[f"{prefix}_{key}"][n]
        return a[f"{prefix}_{key}"][n, k_axis]

    doc, pos, act, pg, pu, win, gb = (
        get("doc"),
        get("pos"),
        get("act"),
        get("pg"),
        get("pu"),
        get("win"),
        get("gbits"),
    )
    out: list[dict[str, Any]] = []
    for j in range(len(doc)):
        d = int(doc[j])
        if d < 0:
            continue
        p = int(pos[j])
        dlen = int(offs[d + 1] - offs[d])
        s = max(0, p + lo)
        e = min(dlen, p + lo + len(win[j]))
        i0, i1 = s - (p + lo), e - (p + lo)
        bits = int(gb[j]) & ((1 << 64) - 1)
        closed = "".join("1" if (bits >> i) & 1 else "0" for i in range(i0, i1))
        out.append(
            {
                "doc": d,
                "pos": p,
                "act": r3(act[j]),
                "gate": r3(pg[j]),
                "up": r3(pu[j]),
                "start": s,
                "tokens": toks[offs[d] + s : offs[d] + e].tolist(),
                "acts": sig(win[j][i0:i1]),
                "gate_closed": closed,
            }
        )
    return out


def record(n: int) -> dict[str, Any]:
    """Full JSON record for neuron n of the current layer."""
    a, meta = G["arr"], G["meta"]
    per_neuron = "stat_count_n" in a
    cnt = float(a["stat_count_n"][n]) if per_neuron else float(a["stat_count"])
    div = max(cnt, 1.0) if per_neuron else cnt
    mean = a["stat_sum"][n] / div
    var = max(a["stat_sumsq"][n] / div - mean * mean, 0.0)
    ab_o, ab_c = a["stat_abs_open"][n], a["stat_abs_closed"][n]
    hb = meta["hist_bins"]["per_sign"]
    h = a["hist"][n]
    vocab = G["vocab"]
    bands: list[dict[str, Any]] = []
    for i, (ql, qh) in enumerate(meta["bands"]):
        bands.append(
            {
                "q_lo": ql,
                "q_hi": qh,
                "lo": r3(a["band_edges"][n, i]),
                "hi": r3(a["band_edges"][n, len(meta["bands"]) + i]),
                "examples": examples("bands", n, i),
            }
        )
    stats: dict[str, Any] = {
        "max": r3(max(a["top_act"][n, 0], a["etop_act"][n, 0])),
        "min": r3(min(a["bot_act"][n, 0], a["ebot_act"][n, 0])),
        "mean": r3(mean),
        "std": r3(np.sqrt(var)),
        "sigma_calib": r3(a["sigma"][n]),
        "frac_gate_open": r3(a["stat_n_open"][n] / div),
        "echo_abs_share": r3(ab_c / max(ab_o + ab_c, 1e-30)),
        "n_hist_tokens": int(cnt),
    }
    if per_neuron:
        stats["frac_routed"] = r3(cnt / max(float(a["stat_count"]), 1.0))
    rec: dict[str, Any] = {
        "v": 1,
        "model": meta["model"],
        "layer": G["layer"],
        "neuron": n,
        "stats": stats,
        "quantiles": {
            "q": meta["report_quantiles"],
            "v": [r3(x) for x in a["quantiles_main"][n]],
        },
        "hist": {
            "sigma": r3(a["sigma"][n]),
            "open_pos": h[0:hb].tolist(),
            "open_neg": h[hb : 2 * hb].tolist(),
            "closed_pos": h[2 * hb : 3 * hb].tolist(),
            "closed_neg": h[3 * hb : 4 * hb].tolist(),
        },
        "top": examples("top", n),
        "bottom": examples("bot", n),
        "echo_top": examples("etop", n),
        "echo_bottom": examples("ebot", n),
        "bands": bands,
        "logits": {
            "pos": [
                [int(t), vocab[t], r3(v)]
                for t, v in zip(a["logit_pos_ids"][n], a["logit_pos_vals"][n])
            ],
            "neg": [
                [int(t), vocab[t], r3(v)]
                for t, v in zip(a["logit_neg_ids"][n], a["logit_neg_vals"][n])
            ],
        },
    }
    return rec


def encode_record(rec: dict[str, Any]) -> bytes:
    """One gzip member, as finalize.py writes it."""
    return gzip.compress(orjson.dumps(rec, option=orjson.OPT_SERIALIZE_NUMPY), 6)


def work(rng: tuple[int, int]) -> list[bytes]:
    """Gzip the records for neurons in rng; return the list of members."""
    return [encode_record(record(n)) for n in range(*rng)]


def layer_ids_of(meta: dict[str, Any]) -> list[int]:
    """Dashboard layers of a run: meta['layer_ids'], else 0..layers-1."""
    return list(meta.get("layer_ids") or range(meta["layers"]))


def full_meta(meta: dict[str, Any]) -> dict[str, Any]:
    """meta.json as served: with win_lo and the format notes."""
    out = dict(meta)
    out["win_lo"] = meta["window"][0]
    fmt: dict[str, Any] = dict(FORMAT_DOC)
    if meta.get("neuron_source", {}).get("source") == "moe_experts":
        fmt["moe"] = MOE_FORMAT_DOC
    out["format"] = fmt
    return out


def write_records(
    run: str,
    corpus: str,
    layers: list[int] | None = None,
    workers: int = 32,
    corpus_model: str | None = None,
) -> None:
    """Write neurons/layer_XX.{json.gz,index.json,idx} and meta_full.json in run/."""
    with open(f"{run}/meta.json") as f:
        meta = json.load(f)
    model = corpus_model or meta["model"]
    os.makedirs(f"{run}/neurons", exist_ok=True)
    with open(f"{run}/meta_full.json", "w") as f:
        json.dump(full_meta(meta), f, indent=1)
    with open(f"{corpus}/{model}/vocab.json") as f:
        vocab = json.load(f)
    G.update(
        meta=meta,
        win_lo=meta["window"][0],
        toks=np.load(f"{corpus}/{model}/tokens.npy", mmap_mode="r"),
        offs=np.load(f"{corpus}/{model}/offsets.npy"),
        vocab=vocab,
    )
    ctx = get_context("fork")
    t0 = time.time()
    for li in layers if layers is not None else layer_ids_of(meta):
        with np.load(f"{run}/raw/layer_{li:02d}.npz") as z:
            G["arr"] = {k: z[k] for k in z.files}
        G["layer"] = li
        N = meta["neurons_per_layer"]
        step = max(1, N // (workers * 4))
        ranges = [(i, min(N, i + step)) for i in range(0, N, step)]
        if workers > 1:
            with ctx.Pool(workers) as pool:
                parts = pool.map(work, ranges)
        else:
            parts = [work(r) for r in ranges]
        offsets = [0]
        shard = f"{run}/neurons/layer_{li:02d}.json.gz"
        with open(shard, "wb") as f:
            for part in parts:
                for m in part:
                    f.write(m)
                    offsets.append(offsets[-1] + len(m))
        with open(f"{run}/neurons/layer_{li:02d}.index.json", "w") as f:
            json.dump({"layer": li, "offsets": offsets}, f)
        idx = np.asarray(offsets, dtype="<u8")
        assert idx[0] == 0 and np.all(np.diff(idx.astype(np.int64)) > 0)
        assert int(idx[-1]) == os.path.getsize(shard)
        with open(f"{run}/neurons/layer_{li:02d}.idx", "wb") as f:
            f.write(idx.tobytes())
        log(
            f"layer {li}: {offsets[-1] / 2**20:.0f} MiB, {(time.time() - t0) / 60:.1f} min"
        )


def read_record(run: str, layer: int, n: int) -> dict[str, Any]:
    """Read one neuron's record from a local run directory."""
    idx = np.fromfile(f"{run}/neurons/layer_{layer:02d}.idx", dtype="<u8")
    with open(f"{run}/neurons/layer_{layer:02d}.json.gz", "rb") as f:
        f.seek(int(idx[n]))
        data = f.read(int(idx[n + 1] - idx[n]))
    return json.loads(gzip.decompress(data))
