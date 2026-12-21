from __future__ import annotations

import json
import os
from typing import Any

import numpy as np
import pytest
import torch

from sae_dashboard.neuron_v2 import constants as C
from sae_dashboard.neuron_v2.corpus import plan_batches, select_docs
from sae_dashboard.neuron_v2.export import export_run
from sae_dashboard.neuron_v2.merge import merge_run
from sae_dashboard.neuron_v2.pipeline import RunConfig, run_shard
from sae_dashboard.neuron_v2.records import read_record, write_records
from sae_dashboard.neuron_v2.sources import (
    DenseMLPSource,
    MoEExpertSource,
    expert_reference_acts,
    find_decoder,
)
from tests.unit.neuron_v2.fakes import dense_model, moe_model

VOCAB = 50
CPU = torch.device("cpu")


def make_corpus(root: str, model: str, n_docs: int = 40, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    lens = rng.integers(5, 90, size=n_docs)
    lens[3] = 0  # an empty document
    toks = rng.integers(0, VOCAB, size=int(lens.sum())).astype(np.uint32)
    offs = np.zeros(n_docs + 1, dtype=np.int64)
    offs[1:] = np.cumsum(lens)
    os.makedirs(f"{root}/{model}", exist_ok=True)
    np.save(f"{root}/{model}/tokens.npy", toks)
    np.save(f"{root}/{model}/offsets.npy", offs)
    with open(f"{root}/{model}/vocab.json", "w") as f:
        json.dump([f"t{i}" for i in range(VOCAB)], f)
    with open(f"{root}/removed.json", "w") as f:
        json.dump({"docs": [5, 6], "reason": "test"}, f)


def run(
    tmp: str,
    name: str,
    moe: bool = False,
    shard: int = 0,
    num_shards: int = 1,
    calib: str | None = None,
    router_weighted: bool = False,
) -> str:
    torch.manual_seed(0)
    if moe:
        model = moe_model(vocab=VOCAB, loop=(1, 2, 3))
        source: Any = MoEExpertSource(model, [1, 2, 3], router_weighted=router_weighted)
        n_total = 5
    else:
        model = dense_model(vocab=VOCAB)
        source = DenseMLPSource(model)
        n_total = 3
    cfg = RunConfig(
        model_name="fake",
        hf_id="fake/fake",
        corpus=f"{tmp}/corpus",
        out=f"{tmp}/{name}",
        exclude_docs=f"{tmp}/corpus/removed.json",
        calib_tokens=600,
        sigma_tokens=300,
        calib=calib,
        shard=shard,
        num_shards=num_shards,
        token_budget=256,
    )
    with torch.no_grad():
        return run_shard(cfg, model, find_decoder(model), source, VOCAB, n_total, CPU)


@pytest.fixture
def corpus(tmp_path: Any) -> str:
    make_corpus(f"{tmp_path}/corpus", "fake")
    return str(tmp_path)


def test_plan_batches_respects_budget() -> None:
    offs = np.cumsum([0, 10, 50, 30, 5, 70, 20])
    docs = np.arange(6)
    batches = plan_batches(offs, docs, budget=100)
    assert sorted(np.concatenate(batches).tolist()) == docs.tolist()
    for b in batches:
        lens = offs[b + 1] - offs[b]
        assert len(b) == 1 or lens.max() * len(b) <= 100


def test_select_docs_excludes_and_shards() -> None:
    offs = np.array([0, 3, 3, 8, 9, 12, 20])
    all_docs, shard = select_docs(offs, 6, exclude=[4], shard=1, num_shards=2)
    assert all_docs.tolist() == [0, 2, 3, 5]
    assert shard.tolist() == [2, 5]


def check_layer(z: Any, per_neuron: bool) -> None:
    c = -C.WIN_LO
    for name, closed in (("top", 0), ("bot", 0), ("etop", 1), ("ebot", 1)):
        ok = z[f"{name}_doc"] >= 0
        # one example per document
        for n in range(z[f"{name}_doc"].shape[0]):
            d = z[f"{name}_doc"][n][ok[n]]
            assert len(set(d.tolist())) == len(d)
        bit = (z[f"{name}_gbits"] >> c) & 1
        assert (bit[ok] == closed).all()
        assert ((z[f"{name}_pg"][ok] <= 0) == bool(closed)).all()
        peak = z[f"{name}_win"][:, :, c].astype(np.float32)
        assert np.allclose(peak[ok], z[f"{name}_act"][ok], rtol=2e-3, atol=1e-3)
    s = z["top_act"]
    assert (np.diff(s, axis=1)[z["top_doc"][:, 1:] >= 0] <= 1e-6).all()
    s = z["bot_act"]
    assert (np.diff(s, axis=1)[z["bot_doc"][:, 1:] >= 0] >= -1e-6).all()
    tot = z["hist"].sum(1)
    if per_neuron:
        assert np.array_equal(tot, z["stat_count_n"].astype(np.int64))
        assert (z["stat_count_n"] <= z["stat_count"]).all()
    else:
        assert (tot == z["stat_count"]).all()
    inb = (z["bands_act"] >= z["band_edges"][:, :7, None] - 1e-2) & (
        z["bands_act"] < z["band_edges"][:, 7:, None] + 1e-2
    )
    assert inb[z["bands_doc"] >= 0].all()


def test_dense_run_writes_dash_arrays(corpus: str) -> None:
    run(corpus, "dense")
    meta = json.load(open(f"{corpus}/dense/meta.json"))
    assert meta["layers"] == 3 and meta["neurons_per_layer"] == 24
    assert "layer_ids" not in meta and "neuron_source" not in meta
    assert meta["removed"]["docs"] == 2
    for li in range(3):
        with np.load(f"{corpus}/dense/raw/layer_{li:02d}.npz") as z:
            assert "stat_count_n" not in z.files
            keys = set(z.files)
            for name in ("top", "bot", "etop", "ebot", "bands"):
                for k in ("score", "act", "doc", "pos", "win", "gbits", "pg", "pu"):
                    assert f"{name}_{k}" in keys
            assert not np.isin(z["top_doc"], [3, 5, 6]).any()
            check_layer(z, per_neuron=False)


def test_sharded_run_matches_single(corpus: str) -> None:
    run(corpus, "single")
    calib = f"{corpus}/single/calib.pt"
    files = [
        run(corpus, "sharded", shard=s, num_shards=2, calib=calib) for s in range(2)
    ]
    merge_run(f"{corpus}/sharded", files)
    for li in range(3):
        a = np.load(f"{corpus}/single/raw/layer_{li:02d}.npz")
        b = np.load(f"{corpus}/sharded/raw/layer_{li:02d}.npz")
        # Batches differ between the runs, so values can differ in the last bits
        # and near-ties can swap places.
        for name in ("top", "bot", "etop", "ebot"):
            assert (a[f"{name}_doc"] == b[f"{name}_doc"]).mean() > 0.9
            assert np.allclose(a[f"{name}_act"], b[f"{name}_act"], atol=1e-4)
        assert np.abs(a["hist"] - b["hist"]).sum() <= 0.001 * a["hist"].sum()
        assert np.allclose(a["stat_sum"], b["stat_sum"], atol=1e-3)
        assert a["stat_count"] == b["stat_count"]
        check_layer(b, per_neuron=False)


def test_moe_expert_acts_match_model() -> None:
    model = moe_model(vocab=VOCAB)
    src = MoEExpertSource(model, [0])
    block = src.blocks[0]
    x = torch.randn(2, 7, 16)
    _, _, a, mask = src.expert_acts(block, x)
    ref = expert_reference_acts(block, x)
    assert torch.allclose(a[mask], ref[mask], atol=1e-5)
    assert (ref[~mask] == 0).all()
    assert mask.reshape(14, 4, 6)[:, :, 0].sum(1).eq(2).all()  # top-2 of 4 experts

    src_w = MoEExpertSource(moe_model(vocab=VOCAB), [0], router_weighted=True)
    _, w, idx = block.gate(x.reshape(-1, 16))
    _, _, aw, _ = src_w.expert_acts(src_w.blocks[0], x)
    wf = torch.zeros(14, 4).scatter(1, idx, w)
    expect = (a.reshape(14, 4, 6) * wf[:, :, None]).reshape(14, 24)
    assert torch.allclose(aw, expect, atol=1e-5)


def test_moe_source_maps_visits() -> None:
    model = moe_model(vocab=VOCAB, loop=(1, 2, 3))
    src = MoEExpertSource(model, [1, 3])
    assert src.visits == {(1, 0): 0, (1, 2): 1}
    seen: list[int] = []
    src.proc = lambda li, g, u, a, m: seen.append(li)
    src.reset()
    model.model(torch.zeros(1, 4, dtype=torch.long))
    assert seen == [0, 1]
    # the patched block still returns the model's own output
    src.proc = None
    src.reset()
    out_patched = model.model(torch.ones(1, 4, dtype=torch.long))
    ref = moe_model(vocab=VOCAB, loop=(1, 2, 3)).model(
        torch.ones(1, 4, dtype=torch.long)
    )
    assert torch.allclose(out_patched, ref, atol=1e-6)


def test_moe_run_counts_routed_tokens_only(corpus: str) -> None:
    run(corpus, "moe", moe=True)
    meta = json.load(open(f"{corpus}/moe/meta.json"))
    assert meta["layer_ids"] == [1, 2, 3] and meta["layers"] == 5
    assert meta["neuron_source"]["source"] == "moe_experts"
    assert meta["neuron_source"]["loop"]["visits"]["3"] == [1, 2]
    for li in (1, 2, 3):
        with np.load(f"{corpus}/moe/raw/layer_{li:02d}.npz") as z:
            check_layer(z, per_neuron=True)
            # units of one expert share their routing, so their counts are equal
            cn = z["stat_count_n"].reshape(4, 6)
            assert (cn == cn[:, :1]).all()
            assert 0 < cn.sum() / 6 <= 2 * z["stat_count"] + 1e-9


def test_records_and_export(corpus: str, tmp_path: Any) -> None:
    run(corpus, "moe", moe=True)
    write_records(f"{corpus}/moe", f"{corpus}/corpus", workers=1, corpus_model="fake")
    rec = read_record(f"{corpus}/moe", 2, 7)
    assert rec["v"] == 1 and rec["layer"] == 2 and rec["neuron"] == 7
    assert 0 < rec["stats"]["frac_routed"] <= 1
    assert rec["stats"]["n_hist_tokens"] > 0
    assert len(rec["top"]) > 0 and all(
        ex["gate_closed"][ex["pos"] - ex["start"]] == "0" for ex in rec["top"]
    )
    full = json.load(open(f"{corpus}/moe/meta_full.json"))
    assert full["win_lo"] == C.WIN_LO and "moe" in full["format"]
    export_meta = {
        "dataset": "test corpus",
        "models": {
            "fake": {
                "model": {"id": "fake", "creatorId": "c1", "layers": 5},
                "sourceset": {"description": "Fake expert neurons"},
                "source": {},
            }
        },
    }
    em = f"{tmp_path}/export_meta.json"
    json.dump(export_meta, open(em, "w"))
    export_run(
        f"{corpus}/moe",
        f"{corpus}/corpus",
        f"{tmp_path}/exports",
        em,
        workers=1,
        corpus_model="fake",
    )
    d = f"{tmp_path}/exports/fake/neurons/2"
    src = json.loads(open(f"{d}/source.jsonl").read())
    assert src["id"] == "2" and src["setName"] == "neurons"
    ss = json.loads(open(f"{d}/sourceset.jsonl").read())
    assert ss["name"] == "neurons" and ss["releaseName"] == "neurons"
    import gzip

    feats = [json.loads(x) for x in gzip.open(f"{d}/features/batch-0.jsonl.gz")]
    acts = [json.loads(x) for x in gzip.open(f"{d}/activations/batch-0.jsonl.gz")]
    assert len(feats) == 24 and feats[7]["index"] == "7"
    n7 = [a for a in acts if a["index"] == "7"]
    n_expected = (
        len(rec["top"])
        + len(rec["bottom"])
        + sum(len(b["examples"]) for b in rec["bands"])
    )
    assert len(n7) == n_expected
    assert all(a["tokens"][a["maxValueTokenIndex"]].startswith("t") for a in n7)


def test_moe_record_windows_are_zero_where_not_routed(corpus: str) -> None:
    """Window values come from the routed activation: a token not routed to the neuron's
    expert shows 0, not what the expert would have computed on it."""
    run(corpus, "moe", moe=True)
    write_records(f"{corpus}/moe", f"{corpus}/corpus", workers=1, corpus_model="fake")
    toks = np.load(f"{corpus}/corpus/fake/tokens.npy")
    offs = np.load(f"{corpus}/corpus/fake/offsets.npy")
    model = moe_model(vocab=VOCAB, loop=(1, 2, 3))
    src = MoEExpertSource(model, [1, 2, 3])
    got: dict[int, tuple[torch.Tensor, torch.Tensor | None]] = {}
    src.proc = lambda li, g, u, a, m: got.__setitem__(li, (a, m))
    n_unrouted = 0
    for layer, li in ((2, 1), (3, 2)):
        for n in range(24):
            rec = read_record(f"{corpus}/moe", layer, n)
            for ex in rec["top"] + rec["bottom"]:
                d = ex["doc"]
                ids = torch.from_numpy(toks[offs[d] : offs[d + 1]].astype(np.int64))
                src.reset()
                with torch.no_grad():
                    model.model(ids[None])
                a, m = got[li]
                assert m is not None  # MoE layers always pass a routing mask
                routed = (a * m)[0, :, n].float()
                s = ex["start"]
                want = routed[s : s + len(ex["acts"])].numpy()
                have = np.array(ex["acts"], dtype=np.float64)
                assert np.allclose(have, want, rtol=2e-2, atol=2e-3)
                assert bool(m[0, ex["pos"], n])
                n_unrouted += int((~m[0, s : s + len(have), n]).sum())
    assert n_unrouted > 0  # the check covered unrouted window tokens


def test_export_splits_layers_into_tasks(
    corpus: str, tmp_path: Any, monkeypatch: Any
) -> None:
    import gzip

    from sae_dashboard.neuron_v2 import export as export_mod

    run(corpus, "dense")
    write_records(f"{corpus}/dense", f"{corpus}/corpus", workers=1, corpus_model="fake")
    em = f"{tmp_path}/export_meta.json"
    json.dump(
        {
            "dataset": "test corpus",
            "models": {
                "fake": {
                    "model": {"id": "fake", "creatorId": "c1", "layers": 3},
                    "sourceset": {"description": "Fake neurons"},
                    "source": {},
                }
            },
        },
        open(em, "w"),
    )
    monkeypatch.setattr(export_mod, "BATCH", 5)  # 24 neurons -> 5 batches
    export_mod.export_run(
        f"{corpus}/dense",
        f"{corpus}/corpus",
        f"{tmp_path}/exports",
        em,
        workers=2,
        corpus_model="fake",
        batches_per_task=2,
    )
    for li in range(3):
        d = f"{tmp_path}/exports/fake/neurons/{li}"
        assert not os.path.exists(d + ".partial")
        idx: list[str] = []
        for b in range(5):
            idx += [
                json.loads(x)["index"]
                for x in gzip.open(f"{d}/features/batch-{b}.jsonl.gz")
            ]
        assert idx == [str(i) for i in range(24)]
