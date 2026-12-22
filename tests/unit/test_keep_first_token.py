import pytest
import torch
from transformer_lens import HookedTransformer

from sae_dashboard.components import SequenceData
from sae_dashboard.components_config import (
    ActsHistogramConfig,
    Column,
    SequencesConfig,
)
from sae_dashboard.feature_data import FeatureData
from sae_dashboard.layout import SaeVisLayoutConfig
from sae_dashboard.neuronpedia.neuronpedia_converter import NeuronpediaConverter
from sae_dashboard.sequence_data_generator import SequenceDataGenerator
from tests.helpers import build_sae_vis_cfg


def _top_sequence(
    model: HookedTransformer, tokens: torch.Tensor, keep_first_token: bool
) -> SequenceData:
    """The top example for a feature that fires only at position 0 of prompt 1, from a full-window run."""
    layout = SaeVisLayoutConfig(
        columns=[
            Column(
                SequencesConfig(
                    stack_mode="stack-all",
                    buffer=None,  # type: ignore
                    compute_buffer=True,
                    keep_first_token=keep_first_token,
                    n_quantiles=0,
                    top_acts_group_size=2,
                ),
                ActsHistogramConfig(),
            )
        ]
    )
    cfg = build_sae_vis_cfg(feature_centric_layout=layout)
    feat_acts = torch.zeros(tokens.shape, dtype=torch.float32)
    feat_acts[1, 0] = 9.0
    feat_acts[1, 3] = 2.0
    generator = SequenceDataGenerator(cfg, tokens, model.W_U)
    data = generator.get_sequences_data(
        feat_acts,
        torch.zeros(model.cfg.d_vocab),
        torch.zeros(*tokens.shape, model.cfg.d_model),
        torch.zeros(model.cfg.d_model),
    )
    return data.seq_group_data[0].seq_data[0]


@pytest.mark.parametrize("keep_first_token", [False, True])
def test_full_window_first_token(
    model: HookedTransformer, tokens: torch.Tensor, keep_first_token: bool
) -> None:
    top = _top_sequence(model, tokens, keep_first_token)
    assert top.original_index == 1
    assert top.qualifying_token_index == 0
    if keep_first_token:
        # The whole prompt is shown, so the peak at position 0 is visible.
        assert top.window_start == 0
        assert top.token_ids == tokens[1].tolist()
        assert top.feat_acts[0] == 9.0
        assert top.feat_acts[3] == 2.0
    else:
        # Position 0 is taken to be a BOS and dropped.
        assert top.window_start == 1
        assert top.token_ids == tokens[1, 1:].tolist()
        assert top.feat_acts[2] == 2.0
        assert 9.0 not in top.feat_acts


def test_converter_index_follows_window_start() -> None:
    """The exported qualifying index points into the displayed tokens either way."""
    for window_start, qualifying in ((1, 4), (0, 4)):
        sequence = SequenceData(
            qualifying_token_index=qualifying,
            window_start=window_start,
            token_ids=[1, 2, 3, 4, 5, 6],
            feat_acts=[0.0] * 6,
        )
        activation = NeuronpediaConverter._create_activation(
            sequence,
            -1,
            99,
            -1,
            FeatureData(),
            None,
            {i: str(i) for i in range(10)},
            0,
            vocab_max_index=9,
        )
        assert activation.qualifying_token_index == qualifying - window_start
