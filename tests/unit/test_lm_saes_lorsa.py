import json
import math
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from sae_dashboard.lm_saes_lorsa import LmSaesLorsa

D_MODEL, N_QK, D_QK, GROUP, SEQ, K = 16, 2, 8, 6, 10, 4
D_SAE = N_QK * GROUP
N_IN, N_OUT = 3.0, 5.0


def write_checkpoint(
    path: Path, adjacent: bool, seed: int = 0
) -> dict[str, torch.Tensor]:
    torch.manual_seed(seed)
    pos = torch.arange(SEQ)[:, None].float()
    inv_freq = 1.0 / (10000 ** (torch.arange(0, D_QK, 2).float() / D_QK))
    ang = pos * inv_freq  # [seq, d_qk / 2]
    if adjacent:
        ang = ang.repeat_interleave(2, dim=-1)
    else:
        ang = torch.cat([ang, ang], dim=-1)
    w = {
        "W_Q": torch.randn(N_QK, D_MODEL, D_QK) / 4,
        "W_K": torch.randn(N_QK, D_MODEL, D_QK) / 4,
        "b_Q": torch.randn(N_QK, D_QK) / 10,
        "b_K": torch.randn(N_QK, D_QK) / 10,
        "W_V": torch.randn(D_SAE, D_MODEL) / 4,
        "b_V": torch.randn(D_SAE) / 10,
        "W_O": torch.randn(D_SAE, D_MODEL) * torch.rand(D_SAE, 1) * 3,
        "b_D": torch.randn(D_MODEL),
        "rotary_cos": ang.cos(),
        "rotary_sin": ang.sin(),
        "dataset_average_activation_norm.blocks.0.ln1.hook_normalized": torch.tensor(
            N_IN
        ),
        "dataset_average_activation_norm.blocks.0.hook_attn_out": torch.tensor(N_OUT),
    }
    path.mkdir(parents=True, exist_ok=True)
    save_file(w, str(path / "sae_weights.safetensors"))
    cfg = {
        "sae_type": "lorsa",
        "act_fn": "topk",
        "top_k": K,
        "d_model": D_MODEL,
        "n_qk_heads": N_QK,
        "attn_scale": math.sqrt(D_QK),
        "rotary_dim": D_QK,
        "rotary_adjacent_pairs": adjacent,
        "positional_embedding_type": "rotary",
        "use_post_qk_ln": False,
        "norm_activation": "dataset-wise",
        "sparsity_include_decoder_norm": True,
        "hook_point_in": "blocks.0.ln1.hook_normalized",
        "hook_point_out": "blocks.0.hook_attn_out",
    }
    (path / "config.json").write_text(json.dumps(cfg))
    return w


def rotate(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, adjacent: bool
) -> torch.Tensor:
    """x: [seq, d_qk]. Rotates pairs (2i, 2i+1) if adjacent, else (i, i + d/2)."""
    out = torch.empty_like(x)
    half = x.size(-1) // 2
    for i in range(half):
        a, b = (2 * i, 2 * i + 1) if adjacent else (i, i + half)
        out[:, a] = x[:, a] * cos[:, a] - x[:, b] * sin[:, a]
        out[:, b] = x[:, b] * cos[:, b] + x[:, a] * sin[:, b]
    return out


def reference_acts(
    w: dict[str, torch.Tensor], x: torch.Tensor, adjacent: bool
) -> torch.Tensor:
    """Straightforward per-head computation of Lorsa feature activations for one sequence."""
    xs = x * (math.sqrt(D_MODEL) / N_IN)
    h = torch.zeros(SEQ, D_SAE)
    for head in range(N_QK):
        q = rotate(
            xs @ w["W_Q"][head] + w["b_Q"][head],
            w["rotary_cos"],
            w["rotary_sin"],
            adjacent,
        )
        k = rotate(
            xs @ w["W_K"][head] + w["b_K"][head],
            w["rotary_cos"],
            w["rotary_sin"],
            adjacent,
        )
        scores = q @ k.T / math.sqrt(D_QK)
        scores = scores.masked_fill(
            torch.triu(torch.ones(SEQ, SEQ, dtype=torch.bool), 1), -torch.inf
        )
        pattern = scores.softmax(-1)
        cols = slice(head * GROUP, (head + 1) * GROUP)
        v = xs @ w["W_V"][cols].T + w["b_V"][cols]
        h[:, cols] = pattern @ v
    dn = w["W_O"].norm(dim=1)
    g = (h * dn).clamp(min=0)
    vals, idx = g.topk(K, dim=-1)
    return torch.zeros_like(g).scatter(-1, idx, vals) / dn


@pytest.mark.parametrize("adjacent", [False, True])
def test_lorsa_encode_matches_reference(tmp_path: Path, adjacent: bool):
    w = write_checkpoint(tmp_path / "layer", adjacent)
    lorsa = LmSaesLorsa(
        tmp_path / "layer", metadata={"model_name": "test"}, device="cpu"
    )
    x = torch.randn(2, SEQ, D_MODEL)
    acts = lorsa.encode(x)
    assert acts.shape == (2, SEQ, D_SAE)
    for b in range(2):
        torch.testing.assert_close(
            acts[b], reference_acts(w, x[b], adjacent), atol=1e-5, rtol=1e-4
        )
    assert ((acts > 0).sum(-1) <= K).all()


def test_lorsa_decoder_is_in_raw_output_space(tmp_path: Path):
    w = write_checkpoint(tmp_path / "layer", adjacent=False)
    lorsa = LmSaesLorsa(
        tmp_path / "layer", metadata={"model_name": "test"}, device="cpu"
    )
    out_scale = math.sqrt(D_MODEL) / N_OUT
    torch.testing.assert_close(lorsa.W_dec, w["W_O"] / out_scale)
    torch.testing.assert_close(lorsa.b_dec, w["b_D"] / out_scale)
    assert lorsa.cfg.metadata.hook_name == "blocks.0.ln1.hook_normalized"


def test_lorsa_encode_needs_sequences(tmp_path: Path):
    write_checkpoint(tmp_path / "layer", adjacent=False)
    lorsa = LmSaesLorsa(
        tmp_path / "layer", metadata={"model_name": "test"}, device="cpu"
    )
    with pytest.raises(ValueError):
        lorsa.encode(torch.randn(SEQ, D_MODEL))


def test_rejects_other_checkpoints(tmp_path: Path):
    write_checkpoint(tmp_path / "layer", adjacent=False)
    cfg = json.loads((tmp_path / "layer" / "config.json").read_text())
    cfg["sae_type"] = "sae"
    (tmp_path / "layer" / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError):
        LmSaesLorsa(tmp_path / "layer", metadata={"model_name": "test"}, device="cpu")
