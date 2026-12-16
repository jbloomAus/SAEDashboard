"""The batched histogram / logits-table paths must match the per-feature code they replace exactly."""

import pytest
import torch

from sae_dashboard.components import ActsHistogramData, LogitsHistogramData
from sae_dashboard.data_parsing_fns import (
    get_logits_table_data,
    get_logits_table_data_batch,
)
from sae_dashboard.sae_vis_data import SaeVisConfig
from sae_dashboard.sae_vis_runner import SaeVisRunner
from sae_dashboard.utils_fns import _rounded_ticks, batched_histogram_counts

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _rows(device: str) -> list[tuple[torch.Tensor, torch.Tensor | None]]:
    g = torch.Generator().manual_seed(0)
    n_rows, n = 64, 5000
    cases: list[tuple[torch.Tensor, torch.Tensor | None]] = []
    x = torch.randn(n_rows, n, generator=g)
    cases.append((x, None))
    acts = torch.relu(torch.randn(n_rows, n, generator=g)) * 7
    acts[3] = 0  # a row with no valid elements
    acts[4] = 0
    acts[4, :5] = 1.25  # min == max
    cases.append((acts, acts > 0))
    bf = (torch.randn(n_rows, n, generator=g) * 3).to(torch.bfloat16).float()
    cases.append((bf, None))
    narrow = torch.randn(n_rows, n, generator=g) * 1e-3 + 7
    cases.append((narrow, None))
    return [(d.to(device), None if v is None else v.to(device)) for d, v in cases]


@pytest.mark.parametrize("device", DEVICES)
def test_batched_histogram_counts_matches_histc(device: str):
    for data, valid in _rows(device):
        counts, mins, maxs, n_valid = batched_histogram_counts(data, 40, valid)
        for i in range(data.shape[0]):
            row = data[i] if valid is None else data[i][valid[i]]
            assert n_valid[i] == row.numel()
            if row.numel() == 0:
                assert counts[i] == []
                continue
            assert counts[i] == torch.histc(row, bins=40).int().tolist()
            assert mins[i] == row.min().item()
            assert maxs[i] == row.max().item()


@pytest.mark.parametrize("device", DEVICES)
def test_logits_table_batch_matches_per_feature(device: str):
    logits = torch.randn(16, 1000, generator=torch.Generator().manual_seed(1)).to(
        device
    )
    batched = get_logits_table_data_batch(logits, n_rows=10)
    for i in range(logits.shape[0]):
        assert batched[i] == get_logits_table_data(logits[i], n_rows=10)


@pytest.mark.parametrize("device", DEVICES)
def test_runner_histograms_match_from_data(device: str):
    g = torch.Generator().manual_seed(2)
    tokens = torch.randint(0, 50, (6, 20), generator=g)
    acts = torch.relu(torch.randn(6, 20, 9, generator=g)).to(device)
    acts[..., 2] = 0  # dead feature
    logits = torch.randn(9, 300, generator=g).to(device)
    cfg = SaeVisConfig(
        hook_point="blocks.0.hook_resid_pre",
        features=list(range(9)),
        ignore_tokens={3, 7},
        ignore_positions=[0],
    )
    runner = SaeVisRunner(cfg)
    mask = runner.get_ignore_tokens_mask(tokens).to(device)

    logits_hists = runner.get_logits_histograms(logits, n_bins=40)
    acts_hists = runner.get_acts_histograms(
        acts, mask, n_bins=40, n_tokens_total=mask.numel()
    )
    for i in range(9):
        assert logits_hists[i] == LogitsHistogramData.from_data(
            data=logits[i].to(torch.float32),
            n_bins=40,
            tickmode="5 ticks",
            title=None,
        )
        masked = acts[..., i] * mask
        nonzero = masked[masked > 0]
        frac_nonzero = nonzero.numel() / masked.numel()
        assert acts_hists[i] == ActsHistogramData.from_data(
            data=nonzero.to(torch.float32),
            n_bins=40,
            tickmode="5 ticks",
            title=f"ACTIVATIONS<br>DENSITY = {frac_nonzero:.3%}",
        )


@pytest.mark.parametrize(
    "step",
    [1e-6, -1e-6, 0.1 + 1e-6, -(0.1 + 1e-6), 0.3 + 1e-6, 1.7 + 1e-6, -(2.4 + 1e-6)],
)
@pytest.mark.parametrize("n", [0, 1, 3, 64, 65, 1000, 250_000])
def test_rounded_ticks_matches_comprehension(step: float, n: int):
    expected = [round(step * i, 1) for i in range(1, n + 1)]
    got = _rounded_ticks(step, n)
    assert len(got) == len(expected)
    # repr also distinguishes -0.0 from 0.0
    assert [repr(v) for v in got] == [repr(v) for v in expected]


def test_histogram_ticks_small_range_unchanged():
    # A range under 0.3 makes the tick step 1e-6: the (long) tick list must be what the old code produced
    data = torch.tensor([-0.07, -0.01, 0.02, 0.05])
    hist = LogitsHistogramData.from_data(
        data, n_bins=40, tickmode="5 ticks", title=None
    )
    max_value, min_value = data.max().item(), data.min().item()
    tickrange = 0.1 * int(1e-4 + -min_value / (3 * 0.1)) + 1e-6
    num_negative_ticks, num_positive_ticks = 3, int(max_value / tickrange)
    old = [-tickrange * i for i in range(1, 1 + num_negative_ticks)][::-1]
    old += [0] + [tickrange * i for i in range(1, 1 + num_positive_ticks)]
    old = [round(t, 1) for t in old]
    assert [repr(v) for v in hist.tick_vals] == [repr(v) for v in old]
