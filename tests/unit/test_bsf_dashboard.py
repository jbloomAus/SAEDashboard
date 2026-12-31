import base64
import gzip
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from sae_lens import StandardSAE, StandardSAEConfig
from sae_lens.saes.jumprelu_bsf import JumpReLUBSF, JumpReLUBSFConfig
from sae_lens.saes.topk_bsf import TopKBSF, TopKBSFConfig
from sae_lens.util import get_special_token_ids
from transformer_lens import HookedTransformer

from sae_dashboard.bsf import (
    BlockEncoder,
    block_latents,
    check_not_bsf,
    decoder_bases,
    effective_W_dec,
)
from sae_dashboard.bsf.cloud import (
    FLAG_BOLD,
    FLAG_SHOWN,
    FLAG_TOP,
    BlockStats,
    mean_directions,
    sequence_token_positions,
)
from sae_dashboard.components import (
    BlockCloudData,
    LogitsHistogramData,
    LogitsTableData,
)
from sae_dashboard.components_config import BlockCloudConfig, SequencesConfig
from sae_dashboard.data_parsing_fns import get_prompt_data
from sae_dashboard.data_writing_fns import save_feature_centric_vis
from sae_dashboard.layout import SaeVisLayoutConfig
from sae_dashboard.neuronpedia.neuronpedia_converter import NeuronpediaConverter
from sae_dashboard.neuronpedia.neuronpedia_dashboard import (
    NeuronpediaDashboardActivation,
    NeuronpediaDashboardFeature,
)
from sae_dashboard.neuronpedia.neuronpedia_export import (
    Activation,
    BlockCloud,
    Feature,
    NeuronpediaExportConfig,
    export_neuronpedia_dashboards,
)
from sae_dashboard.neuronpedia.neuronpedia_runner import NeuronpediaRunner
from sae_dashboard.neuronpedia.neuronpedia_runner_config import NeuronpediaRunnerConfig
from sae_dashboard.sae_vis_data import SaeVisConfig, SaeVisData
from sae_dashboard.sae_vis_runner import SaeVisRunner
from sae_dashboard.unembed import get_logit_unembed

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
        # Give block g a firing rate from about 70% down to about 5%
        acts = _hook_acts(model, tokens)
        valid = ~torch.isin(tokens, torch.tensor(_special_ids(model)))
        pre = sae.process_sae_in(acts[valid]) @ sae.W_enc + sae.b_enc
        norms = pre.view(len(pre), N_BLOCKS, BLOCK_SIZE).norm(dim=-1)
        quantiles = torch.linspace(0.3, 0.95, N_BLOCKS)
        sae.threshold.copy_(
            torch.stack([norms[:, g].quantile(q) for g, q in enumerate(quantiles)])
        )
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
    sae: JumpReLUBSF | TopKBSF, model: HookedTransformer, tokens: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Codes (n_seq, seq, n_blocks, block_size), contributions (..., d_in) and validity."""
    acts = _hook_acts(model, tokens)
    with torch.no_grad():
        z = sae.encode(acts)[..., block_latents(sae)]
        W = effective_W_dec(sae)[block_latents(sae)]  # (G, B, d_in)
        contrib = torch.einsum("nsgb,gbd->nsgd", z, W)
    valid = ~torch.isin(tokens, torch.tensor(_special_ids(model)))
    return z, contrib, valid


def _decode(b64: str, dtype: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(b64), dtype=dtype)


def _run(
    sae: JumpReLUBSF | TopKBSF,
    model: HookedTransformer,
    tokens: torch.Tensor,
    features: list[int] | None,
    show_first_token: bool = False,
    seq_cfg: SequencesConfig | None = None,
) -> SaeVisData:
    cfg = SaeVisConfig(
        hook_point=HOOK,
        features=features,  # type: ignore[arg-type]
        minibatch_size_features=5,
        minibatch_size_tokens=2,
        ignore_tokens=set(_special_ids(model)),
        show_first_token=show_first_token,
        device="cpu",
        dtype="float32",
    )
    if seq_cfg is not None:
        cfg.feature_centric_layout.seq_cfg = seq_cfg
    cfg.feature_centric_layout = cfg.feature_centric_layout.with_block_cloud(
        BlockCloudConfig(n_points=40, n_top=8, coord_dtype="float32", context_half=2)
    )
    return SaeVisRunner(cfg).run(sae, model, tokens)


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
    x = torch.randn(3, 70, 16)
    full = sae.encode(x).view(3, 70, 8, 5)
    assert 0 < (full != 0).float().mean() < 1
    blocks = [6, 0, 3, 7]
    encoder = BlockEncoder(sae, blocks)
    assert encoder.sliced
    torch.testing.assert_close(encoder.encode(x), full[:, :, blocks], rtol=0, atol=1e-6)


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
    latents = block_latents(sae)
    for j, g in enumerate(blocks.tolist()):
        # The contribution the BSF itself decodes, minus the bias
        codes = torch.zeros(30, sae.cfg.d_sae)
        codes[:, latents[g]] = z[:, j]
        contrib = sae.decode(codes) - sae.b_dec
        torch.testing.assert_close(coords[:, j] @ Q[j].T, contrib, atol=1e-5, rtol=0)


def test_mean_directions_are_the_normalised_mean_contributions() -> None:
    sae = _make_topk_bsf()
    blocks = [3, 0, 7]
    code_sum = torch.randn(3, BLOCK_SIZE, dtype=torch.float64)
    dirs = mean_directions(sae, blocks, code_sum)
    latents = block_latents(sae)
    for j, g in enumerate(blocks):
        codes = torch.zeros(1, sae.cfg.d_sae)
        codes[0, latents[g]] = code_sum[j].float()
        contrib = (sae.decode(codes) - sae.b_dec)[0]
        torch.testing.assert_close(dirs[j], contrib / contrib.norm(), atol=1e-5, rtol=0)
    assert mean_directions(sae, [1], torch.zeros(1, BLOCK_SIZE)).abs().sum() == 0


# ------------------------------------------------------------------ block stats


def _random_stream(
    seed: int, n_batches: int = 4, b: int = 3, s: int = 20, G: int = 5
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    gen = torch.Generator().manual_seed(seed)
    batches = []
    for i in range(n_batches):
        codes = torch.randn(b, s, G, 3, generator=gen)
        codes *= (torch.rand(b, s, G, 1, generator=gen) < 0.4).float()
        valid = torch.rand(b, s, generator=gen) > 0.1
        rows = torch.arange(i * b, (i + 1) * b)
        gidx = rows[:, None] * s + torch.arange(s)
        batches.append((codes, valid, gidx))
    return batches


def test_block_stats_exact_top_k_counts_and_sample() -> None:
    batches = _random_stream(0)
    G = 5
    stats = BlockStats(
        n_blocks=G,
        block_size=3,
        n_top=6,
        n_points=10,
        device="cpu",
        generator=torch.Generator().manual_seed(0),
    )
    for batch in batches:
        stats.update(*batch)
    res = stats.results()

    codes = torch.cat([c for c, _, _ in batches])
    valid = torch.cat([v for _, v, _ in batches])
    act = codes.norm(dim=-1)
    fire = (act > 0) & valid[..., None]
    act = torch.where(fire, act, 0.0)
    s = codes.shape[1]
    for g in range(G):
        flat = act[..., g].flatten()
        n_fire = int(fire[..., g].sum())
        assert res.n_fire[g] == n_fire
        np.testing.assert_allclose(
            res.code_sum[g],
            (codes[..., g, :] * fire[..., g, None]).sum((0, 1)).numpy(),
            rtol=1e-5,
            atol=1e-6,
        )
        top = flat.topk(6)
        np.testing.assert_allclose(res.top_act[g], top.values.numpy(), rtol=1e-6)
        assert sorted(res.top_gidx[g].tolist()) == sorted(top.indices.tolist())
        for k, gi in enumerate(res.top_gidx[g].tolist()):
            row, pos = divmod(gi, s)
            np.testing.assert_allclose(
                res.top_codes[g, k], codes[row, pos, g].numpy(), rtol=1e-6
            )
        # The uniform sample holds distinct firings with their own codes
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
            np.testing.assert_allclose(
                res.sample_codes[g, k], codes[row, pos, g].numpy(), rtol=1e-6
            )


def test_block_stats_sample_is_uniform_without_replacement() -> None:
    # One block firing on 60 of 100 tokens, streamed in 4 minibatches: every firing should
    # be kept with probability 15 / 60, whatever its activation.
    s, n_rows = 25, 4
    gen = torch.Generator().manual_seed(1)
    fire = torch.zeros(n_rows * s, dtype=torch.bool)
    fire[torch.randperm(n_rows * s, generator=gen)[:60]] = True
    magnitude = torch.linspace(0.1, 10.0, n_rows * s)
    codes = (magnitude * fire)[:, None, None].expand(-1, 1, 2).reshape(n_rows, s, 1, 2)
    counts = torch.zeros(n_rows * s)
    n_trials = 400
    for trial in range(n_trials):
        stats = BlockStats(
            n_blocks=1,
            block_size=2,
            n_top=0,
            n_points=15,
            device="cpu",
            generator=torch.Generator().manual_seed(trial),
        )
        for r in range(n_rows):
            stats.update(
                codes[r : r + 1],
                torch.ones(1, s, dtype=torch.bool),
                (r * s + torch.arange(s))[None],
            )
        res = stats.results()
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


def _check_vis_data(
    vis: SaeVisData,
    sae: JumpReLUBSF | TopKBSF,
    model: HookedTransformer,
    tokens: torch.Tensor,
    blocks: list[int],
    show_first_token: bool,
) -> None:
    z, contrib, valid = _brute_force(sae, model, tokens)
    norm = torch.where(valid[..., None], z.norm(dim=-1), 0.0)  # (n, s, G)
    seq_len = tokens.shape[1]
    layout = vis.cfg.feature_centric_layout
    assert layout.seq_cfg is not None
    buffer = layout.seq_cfg.buffer

    def bold_j(seq) -> int:  # type: ignore[no-untyped-def]
        return buffer[0] if buffer is not None else int(np.argmax(seq.feat_acts))

    assert sorted(vis.feature_data_dict) == sorted(blocks)
    for g in blocks:
        fd = vis.feature_data_dict[g]
        n_fire = int((norm[..., g] > 0).sum())

        # The feature activation is the norm of the block's code (for BSFs, the statistics
        # leave out ignored tokens)
        assert math.isclose(
            vis.feature_stats.max[blocks.index(g)],
            float(norm[..., g].max()),
            rel_tol=1e-4,
        )
        n_linked = 0
        bold_points: set[int] = set()
        cloud = fd.block_cloud_data
        assert isinstance(cloud, BlockCloudData)
        assert cloud.block == g and cloud.n_fire == n_fire
        assert cloud.act_bins == (layout.seq_cfg.n_quantiles or 10)
        rows = _decode(cloud.rows, "<u4").astype(np.int64)
        positions = _decode(cloud.positions, "<u4").astype(np.int64)
        for group in fd.sequence_data.seq_group_data:
            for seq in group.seq_data:
                pos = sequence_token_positions(seq, layout.seq_cfg, show_first_token)
                assert len(seq.point_ids) == len(seq.token_ids)
                for j, p in enumerate(pos):
                    if not 0 <= p < seq_len:
                        continue
                    r = seq.original_index
                    assert seq.token_ids[j] == int(tokens[r, p])
                    assert math.isclose(
                        seq.feat_acts[j], float(norm[r, p, g]), abs_tol=2e-4
                    )
                    k = seq.point_ids[j]
                    assert (k >= 0) == (seq.feat_acts[j] > 0)
                    if k >= 0:
                        assert (rows[k], positions[k]) == (r, p)
                        n_linked += 1
                if seq.feat_acts[bold_j(seq)] > 0:
                    bold_points.add(seq.point_ids[bold_j(seq)])
        if n_fire:
            assert n_linked > 0

        # Points sit at the block's contributions: distances from the origin are their norms
        n_bold = len(bold_points)
        n = cloud.n_points
        coords = _decode(cloud.coords, "<f4").reshape(n, BLOCK_SIZE)
        acts = _decode(cloud.acts, "<f4")
        flags = _decode(cloud.flags, "u1")
        ctx = _decode(cloud.context, "<i4").reshape(n, 2 * cloud.context_half + 1)
        assert len(set(zip(rows.tolist(), positions.tolist()))) == n
        want = contrib[rows, positions, g].numpy()
        np.testing.assert_allclose(
            np.linalg.norm(coords - np.array(cloud.origin), axis=1),
            np.linalg.norm(want, axis=1),
            rtol=1e-4,
            atol=1e-5,
        )
        np.testing.assert_allclose(acts, norm[rows, positions, g].numpy(), rtol=1e-4)
        assert (acts > 0).all()
        # The block's latents, and the map from its code to the cloud
        assert cloud.latent_indices == block_latents(sae)[g].tolist()
        np.testing.assert_allclose(
            z[rows, positions, g].numpy() @ np.array(cloud.code_to_coords).T
            + np.array(cloud.origin),
            coords,
            rtol=1e-4,
            atol=1e-5,
        )
        np.testing.assert_array_equal(
            ctx[:, cloud.context_half], tokens[rows, positions].numpy()
        )
        # Exact top activations, and the shown tokens are flagged
        top = np.sort(acts[(flags & FLAG_TOP) > 0])[::-1]
        np.testing.assert_allclose(
            top, norm[..., g].flatten().topk(len(top)).values.numpy(), rtol=1e-4
        )
        assert len(top) == min(8, n_fire)
        assert ((flags & FLAG_SHOWN) > 0).sum() <= n_linked
        assert ((flags & FLAG_BOLD) > 0).sum() == n_bold
        assert (((flags & FLAG_BOLD) == 0) | ((flags & FLAG_SHOWN) > 0)).all()
        if n:
            assert math.isclose(sum(cloud.explained_variance_ratio), 1.0, rel_tol=1e-4)
    _check_pc_logits(vis, model, contrib, blocks)


def _check_pc_logits(
    vis: SaeVisData,
    model: HookedTransformer,
    contrib: torch.Tensor,
    blocks: list[int],
) -> None:
    """
    The logits of each principal axis. A point's contribution is linear in its coordinates
    (relative to the origin), so the axes in model space are recovered from the points by least
    squares, then multiplied by the same unembedding as the mean direction. This also checks the
    sign convention: the positive table is the + end of the axis as the cloud draws it.
    """
    W_U = get_logit_unembed(model).detach().double().cpu()
    n_checked = 0
    for g in blocks:
        cloud = vis.feature_data_dict[g].block_cloud_data
        assert isinstance(cloud, BlockCloudData)
        if cloud.n_points < 4 * BLOCK_SIZE:
            continue
        assert (
            len(cloud.pc_logits_tables) == len(cloud.pc_logits_histograms) == BLOCK_SIZE
        )
        rows = _decode(cloud.rows, "<u4").astype(np.int64)
        positions = _decode(cloud.positions, "<u4").astype(np.int64)
        coords = _decode(cloud.coords, "<f4").reshape(-1, BLOCK_SIZE).astype(np.float64)
        want = contrib[rows, positions, g].detach().double().numpy()
        axes = np.linalg.lstsq(coords - np.array(cloud.origin), want, rcond=None)[0]
        np.testing.assert_allclose(np.linalg.norm(axes, axis=1), 1.0, rtol=1e-3)
        logits = torch.as_tensor(axes) @ W_U
        for k, table in enumerate(cloud.pc_logits_tables):
            top = logits[k].topk(len(table.top_logits)).values.numpy()
            bottom = (-logits[k]).topk(len(table.bottom_logits)).values.numpy()
            np.testing.assert_allclose(table.top_logits, top, rtol=1e-3, atol=1e-4)
            np.testing.assert_allclose(
                table.bottom_logits, -bottom, rtol=1e-3, atol=1e-4
            )
            hist = cloud.pc_logits_histograms[k]
            assert sum(hist.bar_heights) == W_U.shape[1]
            assert len(set(hist.tick_vals)) == len(hist.tick_vals)
        n_checked += 1
    assert n_checked > 0


def test_bsf_dashboard_end_to_end_jumprelu(
    model: HookedTransformer, bsf_tokens: torch.Tensor, tmp_path: Path
) -> None:
    sae = _make_jumprelu_bsf(model, bsf_tokens)
    blocks = [0, 3, 5, 7, 9, 11, 1]
    vis = _run(sae, model, bsf_tokens, blocks)
    _check_vis_data(vis, sae, model, bsf_tokens, blocks, show_first_token=False)

    # The single-direction panels use each block's mean contribution
    hist = vis.feature_data_dict[3].logits_histogram_data
    assert hist.title is not None and "MEAN CONTRIBUTION" in hist.title
    for fd in vis.feature_data_dict.values():
        for h in (fd.logits_histogram_data, fd.acts_histogram_data):
            assert len(set(h.tick_vals)) == len(h.tick_vals)

    out = tmp_path / "bsf.html"
    save_feature_centric_vis(vis, out)
    html = out.read_text()
    assert "pcLogits" in html and "TOWARD +" in html
    assert "blockCloudData" in html and "block-cloud-0" in html
    assert "BLOCK POINT CLOUD" in html and "data-pt" in html


def _gz_rows(path: Path) -> list[dict]:  # type: ignore[type-arg]
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f]


def test_bsf_neuronpedia_export_carries_block_clouds(
    model: HookedTransformer, bsf_tokens: torch.Tensor, tmp_path: Path
) -> None:
    """
    The Neuronpedia export of a BSF: the feature and activation rows keep Neuronpedia's schema,
    and each block's cloud, principal axes and their logits go to ``block_clouds/``, linked to
    the block's activation rows token by token.
    """
    sae = _make_jumprelu_bsf(model, bsf_tokens)
    blocks = [0, 3, 5, 11]
    vis = _run(sae, model, bsf_tokens, blocks)
    vocab = {i: f"t{i}" for i in range(model.cfg.d_vocab)}
    n_prompts, seq_len = bsf_tokens.shape
    dash = tmp_path / "dashboards"
    dash.mkdir()
    np_cfg = NeuronpediaRunnerConfig(
        sae_set="bsf-test",
        sae_path=HOOK,
        outputs_dir=str(dash),
        n_prompts_total=n_prompts,
        n_tokens_in_prompt=seq_len,
        huggingface_dataset_path="test/dataset",
    )
    np_cfg.model_id, np_cfg.layer = "tiny-stories-1M", 0
    batch = NeuronpediaConverter.convert_to_np_json(model, vis, np_cfg, vocab)
    (dash / "batch-0.json").write_text(batch)
    for f in json.loads(batch)["features"]:
        assert "block_cloud" in f
        assert all(len(a["point_ids"]) == len(a["tokens"]) for a in f["activations"])

    source_dir = Path(
        export_neuronpedia_dashboards(
            NeuronpediaExportConfig(
                saedashboard_output_dir=str(dash),
                exports_dir=str(tmp_path / "exports"),
                creator_name="Test",
                creator_id="test-creator",
                release_id="bsf-test",
                release_title="BSF test",
                url="https://example.com",
                model_name="tiny-stories-1M",
                neuronpedia_source_set_id="bsf",
                neuronpedia_source_set_description="BSF",
                hf_weights_repo_id="org/bsf",
                hf_weights_path="layer_0/bsf",
                hook_point="hook_resid_post",
                layer_num=0,
                prompts_huggingface_dataset_path="test/dataset",
                n_prompts_total=n_prompts,
                n_tokens_in_prompt=seq_len,
            )
        )
    )
    features = _gz_rows(source_dir / "features" / "batch-0.jsonl.gz")
    activations = _gz_rows(source_dir / "activations" / "batch-0.jsonl.gz")
    clouds = _gz_rows(source_dir / "block_clouds" / "batch-0.jsonl.gz")
    assert all(set(f) == set(Feature.__dataclass_fields__) for f in features)
    assert all(set(a) == set(Activation.__dataclass_fields__) for a in activations)
    assert all(set(c) == set(BlockCloud.__dataclass_fields__) for c in clouds)
    assert [f["index"] for f in features] == [c["index"] for c in clouds] == blocks

    by_id = {a["id"]: a for a in activations}
    n_linked = 0
    for c in clouds:
        g = c["index"]
        cloud = vis.feature_data_dict[g].block_cloud_data
        assert isinstance(cloud, BlockCloudData)
        assert c["layer"] == source_dir.name and c["blockSize"] == BLOCK_SIZE
        assert c["latentIndices"] == block_latents(sae)[g].tolist()
        assert c["nPoints"] == cloud.n_points and c["nFire"] == cloud.n_fire
        assert c["coords"] == cloud.coords and c["codeToCoords"] == cloud.code_to_coords
        assert c["explainedVarianceRatio"] == cloud.explained_variance_ratio
        n = c["nPoints"]
        acts = _decode(c["acts"], "<f4")
        width = 2 * c["contextHalf"] + 1
        ctx = _decode(c["context"], "<i4").reshape(n, width)
        assert ctx.max() < len(c["contextStrs"]) and ctx.min() >= -1
        want_ctx = _decode(cloud.context, "<i4").reshape(n, width)
        strs = np.array(c["contextStrs"] + [""])  # index -1 picks the ""
        want_strs = [vocab[t] if t >= 0 else "" for t in want_ctx.flat]
        np.testing.assert_array_equal(strs[ctx], np.array(want_strs).reshape(n, width))

        # The block's activation rows, in order, and the point of each of their tokens
        assert c["activationIds"] == [a["id"] for a in activations if a["index"] == g]
        assert len(c["activationPointIds"]) == len(c["activationIds"])
        for aid, point_ids in zip(c["activationIds"], c["activationPointIds"]):
            row = by_id[aid]
            assert len(point_ids) == len(row["tokens"])
            for j, k in enumerate(point_ids):
                assert (k >= 0) == (row["values"][j] > 0)
                if k >= 0:
                    assert math.isclose(acts[k], row["values"][j], abs_tol=1e-4)
                    assert (
                        c["contextStrs"][ctx[k, c["contextHalf"]]] == row["tokens"][j]
                    )
                    n_linked += 1

        # Each principal axis's logits, under a feature row's field names
        assert len(c["pcLogits"]) == len(cloud.pc_logits_tables)
        for pc, table, hist in zip(
            c["pcLogits"], cloud.pc_logits_tables, cloud.pc_logits_histograms
        ):
            assert pc["pos_str"] == [vocab[t] for t in table.top_token_ids]
            assert pc["neg_str"] == [vocab[t] for t in table.bottom_token_ids]
            np.testing.assert_allclose(pc["pos_values"], table.top_logits, atol=1e-5)
            np.testing.assert_allclose(pc["neg_values"], table.bottom_logits, atol=1e-5)
            np.testing.assert_allclose(
                pc["logits_hist_data_bar_heights"], hist.bar_heights, atol=1e-5
            )
            np.testing.assert_allclose(
                pc["logits_hist_data_bar_values"], hist.bar_values, atol=1e-5
            )
    assert n_linked > 0
    assert any(len(c["pcLogits"]) == BLOCK_SIZE for c in clouds)


def test_neuronpedia_rows_of_ordinary_saes_have_no_bsf_fields() -> None:
    assert "block_cloud" not in NeuronpediaDashboardFeature().to_dict()
    assert "point_ids" not in NeuronpediaDashboardActivation().to_dict()


def test_neuronpedia_runner_counts_blocks_and_keeps_the_bsf_decoder(
    tmp_path: Path,
) -> None:
    sae = _make_topk_bsf()
    W_dec = sae.W_dec.detach().clone()
    runner = NeuronpediaRunner.__new__(NeuronpediaRunner)
    runner.cfg = NeuronpediaRunnerConfig(
        sae_set="bsf-test",
        sae_path=HOOK,
        outputs_dir=str(tmp_path),
        huggingface_dataset_path="test/dataset",
        sae_device="cpu",
    )
    runner.sae = sae  # type: ignore[assignment]
    runner.device_count = 1
    assert runner.n_dashboard_features() == N_BLOCKS
    runner._configure_dtypes()
    assert torch.equal(sae.W_dec, W_dec)
    runner.sae = _make_standard_sae()  # type: ignore[assignment]
    assert runner.n_dashboard_features() == 16


@pytest.mark.parametrize("show_first_token", [False, True])
@pytest.mark.parametrize("buffer", [(3, 2), None])
def test_bsf_dashboard_links_tokens_for_all_sequence_layouts(
    model: HookedTransformer,
    bsf_tokens: torch.Tensor,
    show_first_token: bool,
    buffer: tuple[int, int] | None,
) -> None:
    sae = _make_topk_bsf(rescale=True)
    blocks = [2, 6, 10]
    seq_cfg = SequencesConfig(
        buffer=buffer,
        top_acts_group_size=4,
        n_quantiles=3,
        quantile_group_size=2,
        keep_first_token=buffer is None,
    )
    vis = _run(
        sae,
        model,
        bsf_tokens,
        blocks,
        show_first_token=show_first_token,
        seq_cfg=seq_cfg,
    )
    _check_vis_data(vis, sae, model, bsf_tokens, blocks, show_first_token)


def test_bsf_dashboard_defaults_to_all_blocks(
    model: HookedTransformer, bsf_tokens: torch.Tensor
) -> None:
    sae = _make_topk_bsf()
    cfg = SaeVisConfig(hook_point=HOOK, features=None, device="cpu")  # type: ignore[arg-type]
    assert SaeVisRunner(cfg).handle_features(None, sae) == list(range(N_BLOCKS))


def test_block_cloud_layout() -> None:
    layout = SaeVisLayoutConfig.default_feature_centric_layout()
    assert layout.block_cloud_cfg is None
    with_cloud = layout.with_block_cloud()
    assert isinstance(with_cloud.block_cloud_cfg, BlockCloudConfig)
    names = [type(c).__name__ for col in with_cloud.columns.values() for c in col]
    assert names.index("BlockCloudConfig") == names.index("SequencesConfig") - 1
    assert with_cloud.with_block_cloud() is with_cloud


def test_block_cloud_html_data_carries_pc_logits() -> None:
    decode = lambda t: (
        [f"t{i}" for i in t] if isinstance(t, list) else f"t{t}"
    )  # noqa: E731
    table = LogitsTableData(
        bottom_token_ids=[3, 4],
        bottom_logits=[-2.0, -1.0],
        top_token_ids=[1, 2],
        top_logits=[2.5, 1.25],
    )
    hist = LogitsHistogramData(
        bar_heights=[1, 2], bar_values=[-0.5, 0.5], tick_vals=[0.0]
    )
    cfg = BlockCloudConfig()
    empty = BlockCloudData(block=0, block_size=2)._get_html_data(cfg, decode, "x", 0)
    assert "pcLogits" not in empty.js_data["blockCloudData"]["x"]

    cloud = BlockCloudData(
        block=0,
        block_size=2,
        pc_logits_tables=[table, table],
        pc_logits_histograms=[hist, hist],
    )
    data = cloud._get_html_data(cfg, decode, "x", 0).js_data["blockCloudData"]["x"]
    assert len(data["pcLogits"]) == 2
    pc = data["pcLogits"][0]
    # The same form as the standard logits table and histogram
    assert [r["symbol"] for r in pc["posLogits"]] == ["t1", "t2"]
    assert [r["value"] for r in pc["negLogits"]] == [-2.0, -1.0]
    assert all(
        r["color"].startswith("rgba(") for r in pc["posLogits"] + pc["negLogits"]
    )
    assert pc["hist"] == {"y": [1, 2], "x": [-0.5, 0.5], "ticks": [0.0]}


def test_block_cloud_needs_a_bsf(
    model: HookedTransformer, bsf_tokens: torch.Tensor
) -> None:
    from sae_lens import SAE, StandardSAEConfig

    sae = SAE.from_dict(
        StandardSAEConfig(d_in=D_IN, d_sae=8, dtype="float32", device="cpu").to_dict()
    )
    cfg = SaeVisConfig(hook_point=HOOK, features=[0], device="cpu")
    cfg.feature_centric_layout = cfg.feature_centric_layout.with_block_cloud()
    with pytest.raises(ValueError, match="only available for BSFs"):
        SaeVisRunner(cfg).run(sae, model, bsf_tokens)


def test_unsupported_bsf_pipelines_raise(
    model: HookedTransformer, bsf_tokens: torch.Tensor
) -> None:
    sae = _make_topk_bsf()
    with pytest.raises(NotImplementedError, match="block-sparse"):
        check_not_bsf(sae)
    vis = _run(sae, model, bsf_tokens, [0, 1])
    with pytest.raises(NotImplementedError, match="Prompt-centric"):
        get_prompt_data(vis, "The cat sat on the mat", num_top_features=2)
    cfg = SaeVisConfig(hook_point=HOOK, features=[0], device="cpu", use_dfa=True)
    with pytest.raises(NotImplementedError, match="DFA"):
        SaeVisRunner(cfg).run(sae, model, bsf_tokens)


def _pearson(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Pearson correlations between the columns of a (N, X) and b (N, Y), as (X, Y)."""
    a = a.double() - a.double().mean(0)
    b = b.double() - b.double().mean(0)
    cov = a.T @ b
    return cov / (a.norm(dim=0)[:, None] * b.norm(dim=0)[None, :]).clamp_min(1e-12)


def _make_standard_sae(seed: int = 0) -> StandardSAE:
    torch.manual_seed(seed)
    cfg = StandardSAEConfig(d_in=D_IN, d_sae=16, dtype="float32", device="cpu")
    cfg.metadata.hook_name = HOOK
    sae = StandardSAE(cfg)
    with torch.no_grad():
        sae.W_enc.normal_(0, 0.3)
        sae.W_dec.normal_(0, 0.2)
        sae.b_enc.normal_(0, 0.05)
    return sae


@pytest.mark.parametrize("kind", ["bsf", "sae"])
def test_exclude_special_tokens_metadata_skips_a_huge_bos(
    model: HookedTransformer, bsf_tokens: torch.Tensor, kind: str
) -> None:
    # The SAE's metadata says it was trained without special tokens, and no `ignore_tokens`
    # are given. Make BOS huge, so that anywhere it counted it would dominate.
    def scale_bos(act: torch.Tensor, hook: object) -> torch.Tensor:
        act[:, 0] = act[:, 0] * 30
        return act

    assert model.tokenizer is not None
    special = set(get_special_token_ids(model.tokenizer))
    bos = int(model.tokenizer.bos_token_id)  # type: ignore[arg-type]
    assert bool((bsf_tokens[:, 0] == bos).all())
    # (BSF thresholds come from the unscaled model)
    sae = (
        _make_jumprelu_bsf(model, bsf_tokens) if kind == "bsf" else _make_standard_sae()
    )
    sae.cfg.metadata.exclude_special_tokens = True
    model.add_hook(HOOK, scale_bos)  # type: ignore[arg-type]
    try:
        features = list(range(N_BLOCKS if kind == "bsf" else 16))
        cfg = SaeVisConfig(
            hook_point=HOOK,
            features=features,
            minibatch_size_tokens=2,
            device="cpu",
            dtype="float32",
        )
        vis = SaeVisRunner(cfg).run(sae, model, bsf_tokens)
        acts = _hook_acts(model, bsf_tokens)
        with torch.no_grad():  # after the run, which folds an SAE's decoder norms
            if kind == "bsf":
                f_acts = sae.encode(acts)[..., block_latents(sae)].norm(dim=-1)  # type: ignore[arg-type]
            else:
                f_acts = sae.encode(acts)
    finally:
        model.reset_hooks(including_permanent=True)

    assert not cfg.ignore_tokens  # the caller's config is unchanged
    assert vis.cfg.ignore_tokens == special
    valid = ~torch.isin(bsf_tokens, torch.tensor(sorted(special)))
    want_feats = _pearson(f_acts[valid], f_acts[valid])
    want_neurons = _pearson(f_acts[valid], acts[valid])
    for i, f in enumerate(features):
        fd = vis.feature_data_dict[f]
        clean = f_acts[..., f][valid]
        # Activation lists: special tokens may show as context, but with no activation
        for group in fd.sequence_data.seq_group_data:
            for seq in group.seq_data:
                for j, tok in enumerate(seq.token_ids):
                    if tok in special:
                        assert seq.feat_acts[j] == 0
                        assert not seq.point_ids or seq.point_ids[j] == -1
        # Histogram and statistics: only the other tokens
        hist = fd.acts_histogram_data
        assert sum(hist.bar_heights) == int((clean > 0).sum())
        assert math.isclose(vis.feature_stats.max[i], float(clean.max()), rel_tol=1e-4)
        # Correlations: over the other positions only
        tables = fd.feature_tables_data
        for k, v in zip(
            tables.correlated_features_indices, tables.correlated_features_pearson
        ):
            if k != f:  # a feature's correlation with itself is left out
                assert math.isclose(v, float(want_feats[f, k]), abs_tol=2e-3)
        for k, v in zip(
            tables.correlated_neurons_indices, tables.correlated_neurons_pearson
        ):
            assert math.isclose(v, float(want_neurons[f, k]), abs_tol=2e-3)
        # Point cloud: no points at special tokens
        cloud = fd.block_cloud_data
        if kind == "bsf":
            assert cloud is not None and cloud.n_fire == int((clean > 0).sum())
            rows = _decode(cloud.rows, "<u4").astype(np.int64)
            positions = _decode(cloud.positions, "<u4").astype(np.int64)
            assert valid[rows, positions].all()
        else:
            assert cloud is None
    if kind == "bsf":
        # Pooled over every position, the huge BOS would make block activations far more
        # correlated with each other than they are
        assert f_acts[:, 0].min() > 2 * f_acts[valid].max()
        off_diag = ~torch.eye(N_BLOCKS, dtype=torch.bool)
        pooled = _pearson(f_acts.flatten(0, 1), f_acts.flatten(0, 1))[off_diag]
        assert pooled.mean() > want_feats[off_diag].mean() + 0.3


@pytest.mark.parametrize("exclude", ["list", False, None])
def test_exclude_special_tokens_metadata_values(
    model: HookedTransformer, bsf_tokens: torch.Tensor, exclude: str | bool | None
) -> None:
    assert model.tokenizer is not None
    the, dot, cat = (
        model.tokenizer.encode(t, add_special_tokens=False)[0]
        for t in (" the", ".", " cat")
    )
    sae = _make_standard_sae()
    sae.cfg.metadata.exclude_special_tokens = (
        [the, dot] if exclude == "list" else exclude
    )
    cfg = SaeVisConfig(
        hook_point=HOOK,
        features=list(range(16)),
        ignore_tokens={cat},
        device="cpu",
        dtype="float32",
    )
    vis = SaeVisRunner(cfg).run(sae, model, bsf_tokens)
    want = (
        {cat, the, dot} if exclude == "list" else {cat}
    )  # nothing more for False / None
    assert vis.cfg.ignore_tokens == want
    assert cfg.ignore_tokens == {cat}  # the caller's config is unchanged
    for fd in vis.feature_data_dict.values():
        for group in fd.sequence_data.seq_group_data:
            for seq in group.seq_data:
                for j, tok in enumerate(seq.token_ids):
                    if tok in want:
                        assert seq.feat_acts[j] == 0
