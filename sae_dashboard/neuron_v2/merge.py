"""Merge main-stage states (one per shard) and write ``raw/layer_XX.npz`` and ``meta.json``.

Shards hold disjoint documents, so merging an example list is a top-K over the union of
the shards' slots, by score (activation for top/bottom/echo lists, a random priority for
bands). Histograms, sums and counts add up. ``quantiles_main`` is computed from the merged
histogram.

The ``raw/layer_XX.npz`` files have the same arrays as ``dash.py`` writes. A source with a
per-neuron mask (MoE) also writes ``stat_count_n``, the per-neuron token count.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

import numpy as np
import torch

from sae_dashboard.neuron_v2.constants import (
    BAND_EVERY,
    BAND_STRIDE,
    BANDS,
    HB,
    HIST_STRIDE,
    LIST_K,
    LISTS,
    REPORT_Q,
    WIN_HI,
    WIN_LO,
)
from sae_dashboard.neuron_v2.engine import State, hist_quantiles, log

SUM_KEYS = ("hist", "sum", "sumsq", "abs_open", "abs_closed", "n_open", "count_n")


def merge_lists(lists: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Top-K merge of the same example list from several shards."""
    K = lists[0]["score"].shape[1]
    if len(lists) == 1:
        return lists[0]
    cat = {key: torch.cat([lst[key] for lst in lists], 1) for key in lists[0]}
    top, idx = cat["score"].topk(K, dim=1)
    out: dict[str, torch.Tensor] = {"score": top}
    for key, t in cat.items():
        if key == "score":
            continue
        if t.dim() == 3:
            out[key] = t.gather(1, idx[..., None].expand(-1, -1, t.shape[2]))
        else:
            out[key] = t.gather(1, idx)
    out["doc"][torch.isinf(top) & (top < 0)] = -1
    return out


def merge_states(states: list[State]) -> State:
    """Merge the main-stage states of shards with disjoint documents."""
    if len(states) == 1:
        return states[0]
    L = len(states[0]["lists"])
    out: State = {
        "lists": [
            {
                name: merge_lists([s["lists"][li][name] for s in states])
                for name in LISTS
            }
            for li in range(L)
        ]
    }
    for key in SUM_KEYS:
        out[key] = sum(s[key] for s in states)
    out["count"] = sum(s["count"] for s in states)
    return out


def save_layer(
    out: str,
    layer_id: int,
    li: int,
    S: State,
    cal: dict[str, torch.Tensor],
    qmain: torch.Tensor,
    logit: tuple[torch.Tensor, ...],
    per_neuron_count: bool,
) -> None:
    """Write one layer's raw arrays to raw/layer_XX.npz (the arrays dash.py writes)."""
    arr: dict[str, Any] = {
        "sigma": cal["sigma"][li].cpu().numpy(),
        "band_edges": cal["edges"][li].cpu().numpy(),
    }
    arr["quantiles_main"] = qmain[li].cpu().numpy()
    arr["quantiles_calib"] = cal["cal_q"][li].cpu().numpy()
    arr["hist"] = S["hist"][li].cpu().numpy().astype(np.int64)
    for key in ("sum", "sumsq", "abs_open", "abs_closed", "n_open"):
        arr[f"stat_{key}"] = S[key][li].cpu().numpy()
    arr["stat_count"] = np.float64(float(S["count"]))
    if per_neuron_count:
        arr["stat_count_n"] = S["count_n"][li].cpu().numpy()
    for name in ("top", "bot", "etop", "ebot"):
        for key, t in S["lists"][li][name].items():
            arr[f"{name}_{key}"] = t.cpu().numpy()
    for key in S["lists"][li]["band0"]:
        arr[f"bands_{key}"] = np.stack(
            [S["lists"][li][f"band{i}"][key].cpu().numpy() for i in range(len(BANDS))],
            1,
        )
    ip, vp, ineg, vneg = logit
    arr.update(
        logit_pos_ids=ip.numpy(),
        logit_pos_vals=vp.numpy(),
        logit_neg_ids=ineg.numpy(),
        logit_neg_vals=vneg.numpy(),
    )
    os.makedirs(f"{out}/raw", exist_ok=True)
    np.savez(f"{out}/raw/layer_{layer_id:02d}.npz", **arr)


def main_quantiles(S: State, cal: dict[str, torch.Tensor]) -> torch.Tensor:
    """quantiles_main [L, N, len(REPORT_Q)] from the merged histogram."""
    L = len(S["lists"])
    out = []
    for li in range(L):
        lists = S["lists"][li]
        vmax = torch.maximum(lists["top"]["act"][:, 0], lists["etop"]["act"][:, 0])
        vmin = torch.minimum(lists["bot"]["act"][:, 0], lists["ebot"]["act"][:, 0])
        out.append(
            hist_quantiles(
                S["hist"][li],
                cal["sigma"][li].to(S["hist"].device),
                vmin,
                vmax,
                REPORT_Q,
            )
        )
    return torch.stack(out)


def build_meta(
    run_info: dict[str, Any], source_meta: dict[str, Any], per_neuron: bool
) -> dict[str, Any]:
    """meta.json, with the keys dash.py writes, plus layer_ids and the source description."""
    meta: dict[str, Any] = {
        "model": run_info["model"],
        "hf_id": run_info["hf_id"],
        "layers": run_info["layers"],
        "neurons_per_layer": run_info["neurons_per_layer"],
        "act_fn": run_info["act_fn"],
        "n_docs": run_info["n_docs"],
        "n_tokens": run_info["n_tokens"],
        "k": LIST_K,
        "window": [WIN_LO, WIN_HI],
        "bands": BANDS,
        "report_quantiles": REPORT_Q,
        "hist_bins": {
            "per_sign": HB,
            "layout": ["open_pos", "open_neg", "closed_pos", "closed_neg"],
            "log10_range": [-3, 3],
        },
        "hist_stride": HIST_STRIDE,
        "band_stride": BAND_STRIDE,
        "band_every": BAND_EVERY,
        "seconds_total": run_info.get("seconds_total"),
        "seconds_main": run_info.get("seconds_main"),
    }
    if run_info.get("removed") is not None:
        removed = run_info["removed"]
        meta["removed"] = {
            "docs": len(removed["docs"]),
            "list": "corpus/removed_docs.json",
            "reason": removed["reason"],
            "note": "removed docs are not in the run: no examples, stats or hist",
        }
    if run_info.get("layer_ids") is not None:
        meta["layer_ids"] = run_info["layer_ids"]
    if source_meta.get("source") != "dense_mlp":
        meta["neuron_source"] = source_meta
    if run_info.get("num_shards", 1) > 1:
        meta["shards"] = run_info["num_shards"]
    if per_neuron:
        meta["per_neuron_counts"] = True
    return meta


def merge_run(
    out: str, shard_files: list[str], logits_file: str | None = None
) -> dict[str, Any]:
    """Merge shard state files in out/ and write raw/layer_XX.npz and meta.json."""
    t0 = time.time()
    loaded = [
        torch.load(f, map_location="cpu", weights_only=False) for f in shard_files
    ]
    info = loaded[0]["info"]
    cal = loaded[0]["calib"]
    for other in loaded[1:]:
        d = float((other["calib"]["sigma"] - cal["sigma"]).abs().max())
        if d > 1e-3 * float(cal["sigma"].abs().max()):
            log(f"warning: shards have different calibration (max sigma diff {d:.3g})")
    shards = sorted(int(x["info"]["shard"]) for x in loaded)
    if shards != list(range(info["num_shards"])):
        raise ValueError(f"shards {shards} of {info['num_shards']} given")
    logits = next((x["logits"] for x in loaded if x.get("logits") is not None), None)
    if logits is None and logits_file:
        logits = torch.load(logits_file, weights_only=False)
    if logits is None:
        raise ValueError("no shard has the logit tables")
    S = merge_states([x["state"] for x in loaded])
    del loaded
    qmain = main_quantiles(S, cal)
    per_neuron = bool(info.get("per_neuron_mask"))
    for li, layer_id in enumerate(info["layer_list"]):
        save_layer(out, layer_id, li, S, cal, qmain, logits[li], per_neuron)
    run_info = dict(info)
    run_info["n_docs"] = int(info["n_docs_total"])
    run_info["n_tokens"] = int(info["n_tokens_total"])
    meta = build_meta(run_info, info["source_meta"], per_neuron)
    with open(f"{out}/meta.json", "w") as f:
        json.dump(meta, f, indent=1)
    log(f"merged {len(shard_files)} shard(s) in {time.time() - t0:.0f}s")
    return meta
