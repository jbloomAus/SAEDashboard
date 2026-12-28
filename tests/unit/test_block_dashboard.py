import gzip
import itertools
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from sae_lens.saes.jumprelu_bsf import JumpReLUBSF, JumpReLUBSFConfig
from sae_lens.saes.topk_bsf import TopKBSF, TopKBSFConfig
from transformer_lens import HookedTransformer

from sae_dashboard.block_dashboard import (
    BlockDashboardConfig,
    BlockDashboardData,
    BlockDashboardRunner,
    BlockEncoder,
    decode_container,
    decoder_bases,
    encode_container,
    estimate_block_firing_rates,
    pick_blocks,
)
from sae_dashboard.block_dashboard.binary_format import maybe_gunzip
from sae_dashboard.block_dashboard.bsf_utils import block_latents, effective_W_dec
from sae_dashboard.block_dashboard.config import validate_view
from sae_dashboard.block_dashboard.data import FLAG_SAMPLE, FLAG_TOP, STATIC_FILES
from sae_dashboard.block_dashboard.runner import token_strings
from sae_dashboard.block_dashboard.sampling import BlockAccumulator, log_hist_edges
from sae_dashboard.sae_vis_data import SaeVisConfig
from sae_dashboard.sae_vis_runner import SaeVisRunner

HOOK = "blocks.0.hook_resid_post"
D_IN = 64
BLOCK_SIZE = 4
N_BLOCKS = 12

TEXTS = [
    "Once upon a time there was a little girl named Lily. She loved to play outside.",
    "The dog ran to the park and saw a big red ball. He was very happy.",
    "Tom had a toy car. He liked to push it on the floor and make it go fast.",
    "One day, the sun was shining and the birds were singing in the tall trees.",
    "Mom said, 'Let's bake a cake!' Sue clapped her hands and smiled.",
    "The cat sat on the mat and looked at the fish in the bowl.",
]


@pytest.fixture
def bsf_tokens(model: HookedTransformer) -> torch.Tensor:
    # Prompts of different lengths, so the padding (a special token) has to be ignored
    return model.to_tokens(TEXTS)


def _special_ids(model: HookedTransformer) -> list[int]:
    assert model.tokenizer is not None
    return list(model.tokenizer.all_special_ids)


def _hook_acts(model: HookedTransformer, tokens: torch.Tensor) -> torch.Tensor:
    _, cache = model.run_with_cache(tokens, names_filter=HOOK)
    return cache[HOOK]


def _calibrate_thresholds(
    sae: JumpReLUBSF, acts: torch.Tensor, valid: torch.Tensor
) -> None:
    """Gives block g a firing rate from about 70% down to about 5%."""
    with torch.no_grad():
        pre = sae.process_sae_in(acts[valid]) @ sae.W_enc + sae.b_enc
        norms = pre.view(len(pre), -1, sae.cfg.block_size).norm(dim=-1)
        quantiles = torch.linspace(0.3, 0.95, norms.shape[1])
        thresholds = torch.stack(
            [norms[:, g].quantile(q) for g, q in enumerate(quantiles)]
        )
        sae.threshold.copy_(thresholds)


def _make_jumprelu_bsf(
    model: HookedTransformer, tokens: torch.Tensor, seed: int = 0
) -> JumpReLUBSF:
    torch.manual_seed(seed)
    cfg = JumpReLUBSFConfig(
        d_in=D_IN,
        d_sae=N_BLOCKS * BLOCK_SIZE,
        block_size=BLOCK_SIZE,
        apply_b_dec_to_input=True,
        dtype="float32",
        device="cpu",
    )
    cfg.metadata.hook_name = HOOK
    cfg.metadata.model_name = "tiny-stories-1M"
    sae = JumpReLUBSF(cfg)
    with torch.no_grad():
        sae.W_enc.normal_(0, 0.3)
        sae.W_dec.normal_(0, 0.2)
        sae.b_enc.normal_(0, 0.05)
        sae.b_dec.normal_(0, 0.05)
    valid = ~torch.isin(tokens, torch.tensor(_special_ids(model)))
    _calibrate_thresholds(sae, _hook_acts(model, tokens), valid)
    return sae


def _make_topk_bsf(rescale: bool = True, seed: int = 0) -> TopKBSF:
    torch.manual_seed(seed)
    cfg = TopKBSFConfig(
        d_in=D_IN,
        d_sae=N_BLOCKS * BLOCK_SIZE,
        block_size=BLOCK_SIZE,
        k=3,
        rescale_acts_by_decoder_norm=rescale,
        apply_b_dec_to_input=False,
        dtype="float32",
        device="cpu",
    )
    cfg.metadata.hook_name = HOOK
    sae = TopKBSF(cfg)
    with torch.no_grad():
        sae.W_enc.normal_(0, 0.3)
        sae.W_dec.normal_(0, 0.2)
        sae.b_enc.normal_(0, 0.05)
    return sae


def _brute_force(
    sae: JumpReLUBSF | TopKBSF,
    model: HookedTransformer,
    tokens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Contributions (n_seq, seq, n_blocks, d_in), activations and firing masks."""
    acts = _hook_acts(model, tokens)
    with torch.no_grad():
        z = sae.encode(acts).view(*acts.shape[:2], N_BLOCKS, BLOCK_SIZE)
        W = effective_W_dec(sae).view(N_BLOCKS, BLOCK_SIZE, D_IN)
        contrib = torch.einsum("nsgb,gbd->nsgd", z, W)
    valid = ~torch.isin(tokens, torch.tensor(_special_ids(model)))
    act = contrib.norm(dim=-1)
    fire = (z != 0).any(-1) & valid[..., None]
    return contrib, torch.where(fire, act, 0.0), fire


def _pairwise(x: torch.Tensor) -> torch.Tensor:
    return torch.cdist(x, x, compute_mode="donot_use_mm_for_euclid_dist")


# ------------------------------------------------------------- binary format


def test_container_round_trip_all_dtypes() -> None:
    rng = np.random.default_rng(0)
    arrays = {
        "u1": rng.integers(0, 255, size=(3, 5)).astype(np.uint8),
        "u2": rng.integers(0, 65535, size=7).astype(np.uint16),
        "u4": rng.integers(0, 2**32 - 1, size=(2, 2, 3)).astype(np.uint32),
        "i1": rng.integers(-128, 127, size=4).astype(np.int8),
        "i2": rng.integers(-1000, 1000, size=9).astype(np.int16),
        "i4": rng.integers(-(2**30), 2**30, size=6).astype(np.int32),
        "f2": rng.normal(size=(11, 3)).astype(np.float16),
        "f4": np.array([1.5, np.nan, -np.inf, 0.0], dtype=np.float32),
        "empty": np.zeros((0, 4), dtype=np.float32),
    }
    header = {"name": "test", "values": [1, 2.5], "nested": {"a": None}}
    blob = encode_container(header, arrays)
    assert len(blob) % 8 == 0
    assert blob[:4] == b"BSFD"
    out_header, out = decode_container(blob)
    assert out_header == header
    assert set(out) == set(arrays)
    for name, arr in arrays.items():
        assert out[name].dtype == arr.dtype
        assert out[name].shape == arr.shape
        np.testing.assert_array_equal(out[name], arr)


def test_containers_concatenate_and_gzip() -> None:
    a = encode_container({"id": 1}, {"x": np.arange(5, dtype=np.float16)})
    b = encode_container({"id": 2}, {"y": np.arange(3, dtype=np.uint8)})
    shard = gzip.compress(a + b)
    data = maybe_gunzip(shard)
    assert decode_container(data, 0)[0] == {"id": 1}
    header, arrays = decode_container(data, len(a))
    assert header == {"id": 2}
    np.testing.assert_array_equal(arrays["y"], np.arange(3, dtype=np.uint8))
    assert maybe_gunzip(a) == a


def test_container_rejects_64_bit_arrays() -> None:
    with pytest.raises(TypeError):
        encode_container({}, {"x": np.zeros(3, dtype=np.float64)})
    with pytest.raises(ValueError):
        decode_container(b"NOPE" + bytes(12))


# ------------------------------------------------------------------ encoding


@pytest.mark.parametrize("apply_b_dec", [True, False])
def test_sliced_jumprelu_encode_matches_full_encode(apply_b_dec: bool) -> None:
    torch.manual_seed(0)
    cfg = JumpReLUBSFConfig(
        d_in=16, d_sae=40, block_size=5, apply_b_dec_to_input=apply_b_dec
    )
    sae = JumpReLUBSF(cfg)
    with torch.no_grad():
        sae.W_enc.normal_()
        sae.b_enc.normal_()
        sae.b_dec.normal_()
        sae.threshold.uniform_(1.0, 4.0)
    x = torch.randn(200, 16)
    full = sae.encode(x).view(200, 8, 5)
    assert 0 < (full != 0).float().mean() < 1
    blocks = [6, 0, 3, 7]
    encoder = BlockEncoder(sae, blocks)
    assert encoder.sliced
    torch.testing.assert_close(encoder.encode(x), full[:, blocks], rtol=0, atol=1e-6)


def test_topk_encoder_gathers_full_encode_in_chunks() -> None:
    sae = _make_topk_bsf()
    x = torch.randn(50, D_IN)
    full = sae.encode(x).view(50, N_BLOCKS, BLOCK_SIZE)
    encoder = BlockEncoder(sae, [2, 9, 4], max_full_encode_elements=7 * sae.cfg.d_sae)
    assert not encoder.sliced
    torch.testing.assert_close(encoder.encode(x), full[:, [2, 9, 4]])


@pytest.mark.parametrize("rescale", [True, False])
def test_decoder_basis_coords_preserve_contribution_geometry(rescale: bool) -> None:
    sae = _make_topk_bsf(rescale=rescale)
    blocks = torch.tensor([1, 5, 11])
    Q, R = decoder_bases(sae, blocks)
    torch.testing.assert_close(
        Q.transpose(1, 2) @ Q,
        torch.eye(BLOCK_SIZE).expand(3, -1, -1),
        atol=1e-5,
        rtol=0,
    )
    z = torch.randn(30, 3, BLOCK_SIZE)
    coords = torch.einsum("ngb,gcb->ngc", z, R)
    # The contribution the BSF itself decodes, minus the bias
    latents = block_latents(sae)
    for j, g in enumerate(blocks.tolist()):
        codes = torch.zeros(30, sae.cfg.d_sae)
        codes[:, latents[g]] = z[:, j]
        contrib = sae.decode(codes) - sae.b_dec
        torch.testing.assert_close(
            coords[:, j].norm(dim=-1), contrib.norm(dim=-1), atol=1e-4, rtol=1e-4
        )
        torch.testing.assert_close(
            _pairwise(coords[:, j]),
            _pairwise(contrib),
            atol=1e-4,
            rtol=1e-4,
        )
        torch.testing.assert_close(coords[:, j] @ Q[j].T, contrib, atol=1e-5, rtol=0)


# ------------------------------------------------------------------ sampling


def _random_stream(
    seed: int, n_batches: int = 4, b: int = 3, s: int = 20, G: int = 5
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    gen = torch.Generator().manual_seed(seed)
    batches = []
    for i in range(n_batches):
        coords = torch.randn(b, s, G, 3, generator=gen)
        coords *= (torch.rand(b, s, G, 1, generator=gen) < 0.4).float()
        valid = torch.rand(b, s, generator=gen) > 0.1
        rows = torch.arange(i * b, (i + 1) * b)
        gidx = rows[:, None] * s + torch.arange(s)
        batches.append((coords, valid, gidx))
    return batches


def test_accumulator_exact_top_k_counts_and_windows() -> None:
    batches = _random_stream(0)
    G, h = 5, 2
    acc = BlockAccumulator(
        n_blocks=G,
        block_size=3,
        n_top=6,
        n_points=10,
        context_half=1,
        top_context_half=h,
        hist_edges=log_hist_edges(10),
        device="cpu",
        window_dtype=torch.float32,
        generator=torch.Generator().manual_seed(0),
    )
    for batch in batches:
        acc.update(*batch)
    res = acc.results()

    coords = torch.cat([c for c, _, _ in batches])
    valid = torch.cat([v for _, v, _ in batches])
    act = coords.norm(dim=-1)
    fire = (act > 0) & valid[..., None]
    act = torch.where(fire, act, 0.0)
    s = coords.shape[1]
    for g in range(G):
        flat = act[..., g].flatten()
        n_fire = int(fire[..., g].sum())
        assert res.n_fire[g] == n_fire
        assert res.hist_counts[g].sum() == n_fire
        assert math.isclose(res.act_sum[g], float(flat.sum()), rel_tol=1e-5)
        top = flat.topk(6)
        np.testing.assert_allclose(res.top_act[g], top.values.numpy(), rtol=1e-6)
        assert sorted(res.top_gidx[g].tolist()) == sorted(top.indices.tolist())
        for k, gi in enumerate(res.top_gidx[g].tolist()):
            row, pos = divmod(gi, s)
            np.testing.assert_allclose(
                res.top_coords[g, k], coords[row, pos, g].numpy(), rtol=1e-6
            )
            for j, p in enumerate(range(pos - h, pos + h + 1)):
                got = res.top_window[g, k, j]
                if 0 <= p < s and valid[row, p]:
                    assert math.isclose(got, float(act[row, p, g]), rel_tol=1e-6)
                else:
                    assert math.isnan(got)
        # The uniform sample holds distinct firings with their own coordinates
        kept = res.sample_key[g] < 1
        assert kept.sum() == min(10, n_fire)
        gidx = res.sample_gidx[g][kept]
        assert len(set(gidx.tolist())) == len(gidx)
        for k, gi in zip(np.nonzero(kept)[0], gidx.tolist()):
            row, pos = divmod(gi, s)
            assert fire[row, pos, g]
            assert math.isclose(
                res.sample_act[g, k], float(act[row, pos, g]), rel_tol=1e-6
            )


def test_accumulator_sample_is_uniform_without_replacement() -> None:
    # One block firing on 60 of 100 tokens, streamed in 4 minibatches: every firing should
    # be kept with probability 15 / 60, whatever its activation.
    s, n_rows = 25, 4
    gen = torch.Generator().manual_seed(1)
    fire = torch.zeros(n_rows * s, dtype=torch.bool)
    fire[torch.randperm(n_rows * s, generator=gen)[:60]] = True
    magnitude = torch.linspace(0.1, 10.0, n_rows * s)
    coords = (magnitude * fire)[:, None, None].expand(-1, 1, 2).reshape(n_rows, s, 1, 2)
    counts = torch.zeros(n_rows * s)
    n_trials = 400
    for trial in range(n_trials):
        acc = BlockAccumulator(
            n_blocks=1,
            block_size=2,
            n_top=0,
            n_points=15,
            context_half=0,
            top_context_half=0,
            hist_edges=log_hist_edges(5),
            device="cpu",
            generator=torch.Generator().manual_seed(trial),
        )
        for r in range(n_rows):
            acc.update(
                coords[r : r + 1],
                torch.ones(1, s, dtype=torch.bool),
                (r * s + torch.arange(s))[None],
            )
        res = acc.results()
        gidx = res.sample_gidx[0][res.sample_key[0] < 1]
        assert len(gidx) == 15 and len(set(gidx.tolist())) == 15
        counts[gidx] += 1
    freq = counts / n_trials
    assert freq[~fire].sum() == 0
    # Binomial sd is ~0.022; allow ~4.5 sd per token
    assert (freq[fire] - 0.25).abs().max() < 0.1
    # No bias towards strong firings
    strong = fire & (magnitude > magnitude[fire].median())
    assert abs(float(freq[strong].mean()) - 0.25) < 0.03


# ------------------------------------------------------------------ end to end


def test_block_dashboard_end_to_end_jumprelu(
    model: HookedTransformer, bsf_tokens: torch.Tensor, tmp_path: Path
) -> None:
    sae = _make_jumprelu_bsf(model, bsf_tokens)
    blocks = [3, 0, 10, 7]
    cfg = BlockDashboardConfig(
        blocks=blocks,
        n_points=12,
        n_top=5,
        context_half=2,
        top_context_half=4,
        n_logits=4,
        coord_dtype="float32",
        minibatch_size_prompts=4,
        block_batch_size=3,
        verbose=False,
        metadata={"note": "unit test"},
    )
    data = BlockDashboardRunner(cfg).run(sae, model, bsf_tokens)
    out = data.save(tmp_path / "site")
    for name in STATIC_FILES:
        assert (out / name).stat().st_size > 1000
    assert (out / "data" / "manifest.json").exists()
    assert len(list((out / "data" / "blocks").glob("*.bin.gz"))) == len(blocks)

    loaded = BlockDashboardData.load(out)
    assert loaded.info["block_order"] == blocks
    assert loaded.info["hook_point"] == HOOK
    assert loaded.info["metadata"] == {"note": "unit test"}
    special = torch.tensor(_special_ids(model))
    assert loaded.info["n_tokens"] == int((~torch.isin(bsf_tokens, special)).sum())

    contrib, act, fire = _brute_force(sae, model, bsf_tokens)
    tokens_np = bsf_tokens.numpy()
    for g in blocks:
        b = loaded.blocks[g]
        n_fire = int(fire[..., g].sum())
        assert b.n_fire == n_fire
        assert 0 < n_fire
        # Exact top-k, strongest first
        top = act[..., g].flatten().topk(min(5, n_fire))
        n_top = b.n_top
        assert n_top == len(top.values)
        np.testing.assert_allclose(b.act[:n_top], top.values.numpy(), rtol=1e-5)
        assert ((b.flags[:n_top] & FLAG_TOP) > 0).all()
        assert ((b.flags[n_top:] & FLAG_TOP) == 0).all()
        # Uniform sample: min(n_points, n_fire) distinct firings
        assert int(((b.flags & FLAG_SAMPLE) > 0).sum()) == min(12, n_fire)
        keys = set(zip(b.seq.tolist(), b.pos.tolist()))
        assert len(keys) == len(b.seq)
        # Every point is a firing, with its activation and contribution geometry
        c = contrib[b.seq, b.pos, g]
        assert bool(fire[b.seq, b.pos, g].all())
        np.testing.assert_allclose(b.act, act[b.seq, b.pos, g].numpy(), rtol=1e-5)
        np.testing.assert_allclose(
            np.linalg.norm(b.coords + b.center, axis=1), b.act, rtol=1e-4, atol=1e-6
        )
        np.testing.assert_allclose(
            _pairwise(torch.tensor(b.coords)).numpy(),
            _pairwise(c).numpy(),
            atol=1e-4,
        )
        np.testing.assert_allclose(
            b.components @ b.components.T, np.eye(BLOCK_SIZE), atol=1e-5
        )
        assert np.all(np.diff(b.explained_variance) <= 1e-6)
        # Contexts: token windows and the block's activation on them
        for i in range(len(b.seq)):
            seq, pos = int(b.seq[i]), int(b.pos[i])
            for j, p in enumerate(range(pos - 2, pos + 3)):
                if 0 <= p < tokens_np.shape[1]:
                    assert b.ctx_tokens[i, j] == tokens_np[seq, p]
                    expected = (
                        float("nan")
                        if int(tokens_np[seq, p]) in _special_ids(model)
                        else float(act[seq, p, g])
                    )
                    np.testing.assert_allclose(b.ctx_act[i, j], expected, rtol=1e-5)
                else:
                    assert b.ctx_tokens[i, j] == -1
        np.testing.assert_array_equal(b.top_ctx_tokens[:, 2:7], b.ctx_tokens[:n_top])
        np.testing.assert_allclose(b.top_ctx_act[:, 4], b.act[:n_top], rtol=1e-5)
        # Histogram and logits
        assert b.hist_counts.sum() == n_fire
        assert len(b.hist_edges) == len(b.hist_counts) + 1
        assert len(b.logits["pcs"]) == BLOCK_SIZE
        assert len(b.logits["pcs"][0]["pos"]) == 4
        for t, _ in itertools.chain(*(t["pos"] + t["neg"] for t in b.logits["pcs"])):
            assert t in loaded.vocab
        for t in np.unique(b.ctx_tokens):
            assert t == -1 or int(t) in loaded.vocab


def test_block_dashboard_save_options_round_trip(
    model: HookedTransformer, bsf_tokens: torch.Tensor, tmp_path: Path
) -> None:
    sae = _make_jumprelu_bsf(model, bsf_tokens)
    cfg = BlockDashboardConfig(blocks=[1, 2, 5], n_points=8, n_top=3, verbose=False)
    data = BlockDashboardRunner(cfg).run(sae, model, bsf_tokens)
    a = BlockDashboardData.load(data.save(tmp_path / "a"))
    b = BlockDashboardData.load(
        data.save(tmp_path / "b", blocks_per_file=2, gzip=False)
    )
    assert len(list((tmp_path / "b" / "data" / "blocks").glob("*.bin"))) == 2
    assert a.vocab == b.vocab
    for g in [1, 2, 5]:
        np.testing.assert_array_equal(a.blocks[g].coords, b.blocks[g].coords)
        np.testing.assert_array_equal(a.blocks[g].ctx_tokens, b.blocks[g].ctx_tokens)
        # float16 storage keeps coordinates to ~3 significant digits
        np.testing.assert_allclose(
            a.blocks[g].coords, data.blocks[g].coords, rtol=2e-3, atol=2e-3
        )


def test_block_dashboard_topk_bsf(
    model: HookedTransformer, bsf_tokens: torch.Tensor, tmp_path: Path
) -> None:
    sae = _make_topk_bsf()
    cfg = BlockDashboardConfig(
        blocks=None, n_points=6, n_top=4, coord_dtype="float32", verbose=False
    )
    data = BlockDashboardRunner(cfg).run(sae, model, bsf_tokens)
    assert sorted(data.blocks) == list(range(N_BLOCKS))
    _, act, fire = _brute_force(sae, model, bsf_tokens)
    for g, b in data.blocks.items():
        assert b.n_fire == int(fire[..., g].sum())
        if b.n_fire:
            top = act[..., g].flatten().topk(min(4, b.n_fire)).values.numpy()
            np.testing.assert_allclose(b.act[: b.n_top], top, rtol=1e-5)
    rates = estimate_block_firing_rates(sae, model, bsf_tokens, verbose=False)
    n_valid = data.info["n_tokens"]
    np.testing.assert_allclose(
        rates, [data.blocks[g].n_fire / n_valid for g in range(N_BLOCKS)]
    )
    # 3 blocks per token
    assert math.isclose(float(rates.sum()), 3.0)
    BlockDashboardData.load(data.save(tmp_path / "site"))


def test_pick_blocks() -> None:
    rates = np.array([0.5, 0.0, 0.1, 0.9, 0.0, 0.2, 0.05, 0.3])
    picked = pick_blocks(rates, include=[4], n_most_frequent=2, n_random=3, seed=0)
    assert picked[:3] == [4, 3, 0]
    assert len(picked) == 6 and len(set(picked)) == 6
    assert all(rates[g] > 0 for g in picked[3:])
    assert pick_blocks(rates, n_random=100) == [0, 2, 3, 5, 6, 7]


def test_token_strings_show_real_whitespace(model: HookedTransformer) -> None:
    tok = model.tokenizer
    assert tok is not None
    ids = [tok.encode(t, add_special_tokens=False)[0] for t in (" the", "\n", "cat")]
    assert list(token_strings(tok, ids).values()) == [" the", "\n", "cat"]


def test_sae_vis_runner_points_bsfs_to_block_dashboard(
    model: HookedTransformer, bsf_tokens: torch.Tensor
) -> None:
    sae = _make_topk_bsf()
    runner = SaeVisRunner(SaeVisConfig(hook_point=HOOK, features=[0, 1]))
    with pytest.raises(NotImplementedError, match="BlockDashboardRunner"):
        runner.run(sae, model, bsf_tokens)


def test_config_validation() -> None:
    with pytest.raises(ValueError):
        BlockDashboardConfig(n_points=0, n_top=0)
    with pytest.raises(ValueError):
        BlockDashboardConfig(coord_dtype="float64")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        BlockDashboardConfig(blocks_per_file=0)


MONTHS = {
    "name": "Months",
    "fit_tokens": "^(jan|feb|mar)$",
    "axes": [2, 3],
    "show": "matching",
    "centroids": True,
}


def test_validate_view_fills_defaults() -> None:
    assert validate_view({"name": "v"}) == {
        "name": "v",
        "show": "all",
        "centroids": False,
    }
    assert validate_view(MONTHS, block_size=4) == MONTHS
    assert validate_view({"name": "v", "axes": (1, 2, 4)})["axes"] == [1, 2, 4]


@pytest.mark.parametrize(
    "view",
    [
        {"fit_tokens": "a"},  # no name
        {"name": ""},
        {"name": "v", "colour": "act"},  # unknown key
        {"name": "v", "fit_tokens": "("},  # invalid regex
        {"name": "v", "fit_tokens": 3},
        {"name": "v", "axes": [1]},
        {"name": "v", "axes": [1, 2, 3, 4]},
        {"name": "v", "axes": [0, 1]},  # 1-based
        {"name": "v", "axes": [2, 2]},
        {"name": "v", "axes": [1, 2.0]},
        {"name": "v", "axes": [1, True]},
        {"name": "v", "axes": [1, 5]},  # beyond the block size
        {"name": "v", "show": "lasso"},
        {"name": "v", "show": "matching"},  # needs fit_tokens
        {"name": "v", "centroids": "yes"},
        ["name", "v"],
    ],
)
def test_validate_view_rejects_bad_views(view: object) -> None:
    with pytest.raises(ValueError):
        validate_view(view, block_size=4)


def test_config_validates_views() -> None:
    cfg = BlockDashboardConfig(views={2: [{"name": "a", "axes": [1, 3]}]})
    assert cfg.views == {
        2: [{"name": "a", "axes": [1, 3], "show": "all", "centroids": False}]
    }
    with pytest.raises(ValueError, match="not in blocks"):
        BlockDashboardConfig(blocks=[1, 2], views={3: [{"name": "a"}]})
    with pytest.raises(ValueError, match="unique"):
        BlockDashboardConfig(views={2: [{"name": "a"}, {"name": "a"}]})
    with pytest.raises(ValueError, match="block ids"):
        BlockDashboardConfig(views={"2": [{"name": "a"}]})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="list"):
        BlockDashboardConfig(views={2: {"name": "a"}})  # type: ignore[dict-item]


def test_block_dashboard_views_round_trip(
    model: HookedTransformer, bsf_tokens: torch.Tensor, tmp_path: Path
) -> None:
    sae = _make_jumprelu_bsf(model, bsf_tokens)
    views = {5: [MONTHS, {"name": "PC1 vs PC4", "axes": [1, 4]}]}
    cfg = BlockDashboardConfig(
        blocks=[1, 5], n_points=8, n_top=3, views=views, verbose=False
    )
    data = BlockDashboardRunner(cfg).run(sae, model, bsf_tokens)
    assert data.blocks[1].views == []
    assert data.blocks[5].views == cfg.views[5]
    out = data.save(tmp_path / "site", gzip=False)
    loaded = BlockDashboardData.load(out)
    assert loaded.blocks[1].views == []
    assert loaded.blocks[5].views == cfg.views[5]
    # The views are in the block's container header, where the viewer reads them
    header, _ = decode_container((out / "data" / "blocks" / "5.bin").read_bytes())
    assert header["views"][0]["fit_tokens"] == MONTHS["fit_tokens"]
    # Views are checked against the block size before any work is done
    too_far = {5: [{"name": "v", "axes": [1, BLOCK_SIZE + 1]}]}
    with pytest.raises(ValueError, match="out of range"):
        BlockDashboardRunner(
            BlockDashboardConfig(blocks=[5], views=too_far, verbose=False)
        ).run(sae, model, bsf_tokens)
    # ... and again when saving
    data.blocks[5].views = too_far[5]
    with pytest.raises(ValueError, match="out of range"):
        data.save(tmp_path / "bad")
