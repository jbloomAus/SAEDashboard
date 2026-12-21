"""Run one shard: calibration (or a given calib.pt), the main pass and the logit tables."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any

import torch

from sae_dashboard.neuron_v2.constants import TOKEN_BUDGET
from sae_dashboard.neuron_v2.corpus import load_corpus, load_removed, select_docs
from sae_dashboard.neuron_v2.engine import Engine, log, to_device
from sae_dashboard.neuron_v2.merge import merge_run
from sae_dashboard.neuron_v2.sources import NeuronSource


@dataclass
class RunConfig:
    model_name: str
    hf_id: str
    corpus: str
    out: str
    corpus_model: str | None = None
    exclude_docs: str | None = None
    max_tokens: int = 0
    calib_tokens: float = 4e6
    sigma_tokens: float = 3e5
    calib: str | None = None
    shard: int = 0
    num_shards: int = 1
    token_budget: int = TOKEN_BUDGET
    merge: bool = True
    calib_only: bool = False


def run_shard(
    cfg: RunConfig,
    model: Any,
    decoder: Any,
    source: NeuronSource,
    n_vocab: int,
    n_layers_total: int,
    device: torch.device,
) -> str:
    """Run one shard and write out/state_SS-of-NN.pt; merge too if there is one shard.

    Returns the state file's path (with ``calib_only``, the calib.pt path: compute the
    calibration once, then give it to every shard with ``calib``).
    """
    os.makedirs(cfg.out, exist_ok=True)
    t_start = time.time()
    toks, offs, n_docs = load_corpus(
        cfg.corpus, cfg.corpus_model or cfg.model_name, cfg.max_tokens
    )
    removed = load_removed(cfg.exclude_docs)
    all_docs, docs = select_docs(
        offs, n_docs, removed["docs"] if removed else None, cfg.shard, cfg.num_shards
    )
    n_tok_all = int((offs[all_docs + 1] - offs[all_docs]).sum())
    n_tok = int((offs[docs + 1] - offs[docs]).sum())
    log(
        f"{cfg.model_name}: shard {cfg.shard}/{cfg.num_shards}: {len(docs)} of {len(all_docs)} docs, "
        f"{n_tok / 1e6:.2f}M of {n_tok_all / 1e6:.2f}M tokens"
    )
    eng = Engine(model, decoder, source, device, token_budget=cfg.token_budget)
    calib_path = cfg.calib or f"{cfg.out}/calib.pt"
    if os.path.exists(calib_path):
        cal = to_device(torch.load(calib_path, map_location="cpu"), device)
        log(f"calibration loaded from {calib_path}")
    else:
        cal = eng.calibrate(toks, offs, all_docs, cfg.calib_tokens, cfg.sigma_tokens)
        torch.save(to_device(cal, "cpu"), calib_path)
        log("calibration done")
    if cfg.calib_only:
        return calib_path

    tag = f"{cfg.shard:02d}-of-{cfg.num_shards:02d}"
    ckpt = f"{cfg.out}/main_ckpt_{tag}.pt"
    S = eng.stage_main(toks, offs, docs, cal["sigma"], cal["edges"], ckpt)
    t_main = time.time()
    logits = None
    if cfg.shard == 0:
        log("main done; logit effects")
        logits = eng.stage_logits(n_vocab)
    all_layers = source.layer_ids == list(range(n_layers_total))
    info: dict[str, Any] = {
        "model": cfg.model_name,
        "hf_id": cfg.hf_id,
        "layers": n_layers_total,
        "layer_ids": None if all_layers else source.layer_ids,
        "layer_list": source.layer_ids,
        "neurons_per_layer": source.n_neurons,
        "act_fn": source.act_fn_name,
        "per_neuron_mask": source.per_neuron_mask,
        "source_meta": source.meta(),
        "shard": cfg.shard,
        "num_shards": cfg.num_shards,
        "n_docs_total": len(all_docs),
        "n_tokens_total": n_tok_all,
        "n_docs_shard": len(docs),
        "n_tokens_shard": n_tok,
        "removed": removed,
        "seconds_total": time.time() - t_start,
        "seconds_main": t_main - t_start,
    }
    state_path = f"{cfg.out}/state_{tag}.pt"
    torch.save(
        {
            "state": to_device(S, "cpu"),
            "calib": to_device(cal, "cpu"),
            "logits": logits,
            "info": info,
        },
        state_path + ".tmp",
    )
    os.replace(state_path + ".tmp", state_path)
    if os.path.exists(ckpt):
        os.remove(ckpt)
    log(f"wrote {state_path}")
    if cfg.num_shards == 1 and cfg.merge:
        merge_run(cfg.out, [state_path])
    return state_path
