"""
Builds dashboard data (``VectorVisData``) for a ``VectorSet`` or ``NeuronSet``.

``VectorVisRunner.run`` accepts either a TransformerLens ``HookedTransformer`` (which it wraps in
``TransformerLensWrapper``, adding the hook_v / hook_pattern hooks DFA needs) or an already-built
model wrapper (``TransformerLensWrapper``, ``HuggingFaceModelWrapper`` or any object with
``forward(tokens, return_logits=False) -> {hook: acts}`` and ``activation_config``).

Use ``iter_batches`` to stream results one feature batch at a time (and free each batch's
activations as you go) instead of collecting everything with ``run``.
"""

import math
import random
import re
from collections import defaultdict
from typing import Any, Iterable, Iterator, List, Union

import einops
import numpy as np
import torch
from jaxtyping import Int
from rich import print as rprint
from rich.table import Table
from sae_lens.config import DTYPE_MAP as DTYPES
from torch import Tensor
from tqdm.auto import tqdm

from sae_dashboard.components import (
    ActsHistogramData,
    DecoderWeightsDistribution,
    FeatureTablesData,
    LogitsHistogramData,
    LogitsTableData,
)
from sae_dashboard.dashboard_encoder import ActivationModel, DashboardEncoder
from sae_dashboard.data_parsing_fns import (
    add_feature_neuron_correlations,
    add_intra_encoder_correlations,
    get_features_table_data,
    get_logits_table_data,
)
from sae_dashboard.feature_data import FeatureData
from sae_dashboard.sequence_data_generator import SequenceDataGenerator
from sae_dashboard.transformer_lens_wrapper import (
    ActivationConfig,
    TransformerLensWrapper,
)
from sae_dashboard.unembed import get_logit_unembed
from sae_dashboard.utils_fns import FeatureStatistics, RollingCorrCoef
from sae_dashboard.vector_data_generator import VectorDataGenerator
from sae_dashboard.vector_vis_data import VectorVisConfig, VectorVisData


def is_model_wrapper(model: Any) -> bool:
    """True if ``model`` is already a wrapper (has ``activation_config``), not a raw model."""
    return isinstance(model, ActivationModel) and hasattr(model, "activation_config")


class VectorDataGeneratorFactory:
    @staticmethod
    def wrap_model(cfg: VectorVisConfig, model: Any) -> ActivationModel:
        """Wrap a HookedTransformer, or check and return an existing wrapper."""
        if is_model_wrapper(model):
            primary = model.activation_config.primary_hook_point
            if primary != cfg.hook_point:
                raise ValueError(
                    f"Model wrapper reads {primary!r}, but the config asks for {cfg.hook_point!r}"
                )
            return model
        activation_config = ActivationConfig(
            primary_hook_point=cfg.hook_point,
            auxiliary_hook_points=(
                [
                    re.sub(r"hook_z", "hook_v", cfg.hook_point),
                    re.sub(r"hook_z", "hook_pattern", cfg.hook_point),
                ]
                if cfg.use_dfa
                else []
            ),
        )
        return TransformerLensWrapper(model, activation_config)  # type: ignore

    @staticmethod
    def create(
        cfg: VectorVisConfig,
        model: Any,
        encoder: DashboardEncoder,
        tokens: Int[Tensor, "batch seq"],
    ) -> VectorDataGenerator:
        """Builds a VectorDataGenerator using the provided config and model."""
        wrapped_model = VectorDataGeneratorFactory.wrap_model(cfg, model)
        return VectorDataGenerator(
            cfg=cfg, model=wrapped_model, encoder=encoder, tokens=tokens
        )


def _self_alignment_table(feature_indices: list[int], n_rows: int) -> dict[str, Any]:
    """Neuron-alignment table for neurons: each neuron is 100% aligned with itself."""
    return {
        "neuron_alignment_indices": [[idx] for idx in feature_indices],
        "neuron_alignment_values": [[1.0] for _ in feature_indices],
        "neuron_alignment_l1": [[1.0] for _ in feature_indices],
    }


def build_feature_tables_data(
    feature_indices: list[int],
    feature_in_dir: Tensor | None,
    corrcoef_neurons: RollingCorrCoef | None,
    corrcoef_encoder: RollingCorrCoef | None,
    n_rows: int,
) -> dict[str, Any]:
    if feature_in_dir is not None:
        return get_features_table_data(
            feature_out_dir=feature_in_dir,
            corrcoef_neurons=corrcoef_neurons,
            corrcoef_encoder=corrcoef_encoder,
            n_rows=n_rows,
        )
    tables = _self_alignment_table(feature_indices, n_rows)
    if corrcoef_neurons is not None:
        add_feature_neuron_correlations(corrcoef_neurons, tables, n_rows)
    if corrcoef_encoder is not None:
        add_intra_encoder_correlations(corrcoef_encoder, tables, n_rows)
    return tables


class VectorVisRunner:
    def __init__(self, cfg: VectorVisConfig) -> None:
        self.cfg = cfg
        self.device = self.cfg.device
        self.dtype = DTYPES[self.cfg.dtype]
        if self.cfg.cache_dir is not None:
            self.cfg.cache_dir.mkdir(parents=True, exist_ok=True)

    @torch.inference_mode()
    def run(
        self,
        encoder: DashboardEncoder,
        model: Any,
        tokens: Int[Tensor, "batch seq"],
    ) -> VectorVisData:
        """Builds dashboard data for every feature batch and returns it merged."""
        vector_vis_data = VectorVisData(cfg=self.cfg)
        for batch_data in self.iter_batches(encoder, model, tokens):
            vector_vis_data.update(batch_data)
        vector_vis_data.cfg = self.cfg
        vector_vis_data.model = model
        vector_vis_data.encoder = encoder
        return vector_vis_data

    @torch.inference_mode()
    def iter_batches(
        self,
        encoder: DashboardEncoder,
        model: Any,
        tokens: Int[Tensor, "batch seq"],
    ) -> Iterator[VectorVisData]:
        """
        Yields one ``VectorVisData`` per feature batch (``cfg.minibatch_size_features``), so
        callers can write each batch out and drop it before the next one is computed.
        """
        self.set_seeds()
        time_logs = defaultdict(float)

        vector_indices_list = self.handle_vector_indices(
            self.cfg.vector_indices, encoder
        )
        vector_batches = self.get_vector_batches(vector_indices_list)
        progress = self.get_progress_bar(tokens, vector_batches, vector_indices_list)

        vector_data_generator = VectorDataGeneratorFactory.create(
            self.cfg, model, encoder, tokens
        )
        wrapped_model = vector_data_generator.model
        W_U: Tensor | None = getattr(wrapped_model, "W_U", None)
        n_vocab = W_U.shape[1] if W_U is not None else int(tokens.max().item()) + 1
        if W_U is not None:
            # Fold in the final norm's scale (see sae_dashboard/unembed.py)
            W_U = get_logit_unembed(wrapped_model, W_U)

        sequence_data_generator = SequenceDataGenerator(
            cfg=self.cfg,
            tokens=tokens,
            W_U=W_U if W_U is not None else torch.zeros(0, n_vocab),
        )

        layout = self.cfg.feature_centric_layout

        for vector_indices in vector_batches:
            (
                all_feat_acts,
                _,  # all resid post. no longer used.
                feature_resid_dir,
                feature_in_dir,
                corrcoef_neurons,
                corrcoef_encoder,
                batch_dfa_results,
            ) = vector_data_generator.get_feature_data(vector_indices, progress)

            # Direct logit effect of each feature. None when the hook has no clean projection
            # to the residual stream or the model has no W_U: then logits are left empty.
            logits: Tensor | None = None
            if feature_resid_dir is not None and W_U is not None:
                logits = einops.einsum(
                    feature_resid_dir.to(device=W_U.device, dtype=W_U.dtype),
                    W_U,
                    "feats d_model, d_model d_vocab -> feats d_vocab",
                ).to(self.device)

            vector_stats = FeatureStatistics.create(
                data=einops.rearrange(all_feat_acts, "b s feats -> feats (b s)"),
                batch_size=self.cfg.quantile_feature_batch_size,
            )

            vector_data_dict: dict[int, FeatureData] = {
                vector_idx: FeatureData() for vector_idx in vector_indices
            }

            feature_tables_data = build_feature_tables_data(
                feature_indices=vector_indices,
                feature_in_dir=feature_in_dir,
                corrcoef_neurons=corrcoef_neurons,
                corrcoef_encoder=corrcoef_encoder,
                n_rows=layout.feature_tables_cfg.n_rows,  # type: ignore
            )

            ignore_tokens_mask_base = self._ignore_mask(tokens)

            for i, vector_idx in enumerate(vector_indices):
                data = vector_data_dict[vector_idx]
                data.feature_tables_data = FeatureTablesData(
                    **{k: v[i] for k, v in feature_tables_data.items()}  # type: ignore
                )

                if logits is not None:
                    logit_vector = logits[i]
                    data.logits_histogram_data = LogitsHistogramData.from_data(
                        data=logit_vector.to(torch.float32),  # needed on MPS
                        n_bins=layout.logits_hist_cfg.n_bins,  # type: ignore
                        tickmode="5 ticks",
                        title=None,
                    )
                    data.logits_table_data = get_logits_table_data(
                        logit_vector=logit_vector,
                        n_rows=layout.logits_table_cfg.n_rows,  # type: ignore
                    )
                else:
                    logit_vector = torch.zeros(n_vocab)
                    data.logits_histogram_data = LogitsHistogramData()
                    data.logits_table_data = LogitsTableData()

                feat_acts = all_feat_acts[..., i]
                ignore_tokens_mask = ignore_tokens_mask_base.to(feat_acts.device)
                if (
                    self.cfg.ignore_thresholds
                    and vector_idx in self.cfg.ignore_thresholds
                ):
                    # ignore_thresholds maps feature indices to activation thresholds
                    ignore_tokens_mask = ignore_tokens_mask & (
                        feat_acts >= self.cfg.ignore_thresholds[vector_idx]
                    )

                masked_feat_acts = feat_acts * ignore_tokens_mask
                nonzero_feat_acts = masked_feat_acts[masked_feat_acts > 0]
                frac_nonzero = nonzero_feat_acts.numel() / masked_feat_acts.numel()

                data.acts_histogram_data = ActsHistogramData.from_data(
                    data=nonzero_feat_acts.to(torch.float32),  # needed on MPS
                    n_bins=layout.act_hist_cfg.n_bins,  # type: ignore
                    tickmode="5 ticks",
                    title=f"ACTIVATIONS<br>DENSITY = {frac_nonzero:.3%}",
                )

                data.sequence_data = sequence_data_generator.get_sequences_data(
                    feat_acts=masked_feat_acts,
                    feat_logits=logit_vector,
                    resid_post=torch.tensor([]),  # no longer used
                    feature_resid_dir=(
                        feature_resid_dir[i]
                        if feature_resid_dir is not None
                        else torch.tensor([])
                    ),
                )

                if self.cfg.use_dfa:
                    data.dfa_data = batch_dfa_results.get(vector_idx, None)
                    data.decoder_weights_data = get_decoder_weights_distribution(
                        encoder, wrapped_model, vector_idx
                    )[0]

                if progress is not None:
                    progress[1].update(1)

            yield VectorVisData(
                cfg=self.cfg,
                vector_data_dict=vector_data_dict,
                vector_stats=vector_stats,
            )
            del all_feat_acts, logits, corrcoef_neurons, corrcoef_encoder

        if progress is not None:
            for pbar in progress:
                pbar.n = pbar.total

        if self.cfg.verbose and time_logs:
            total_time = sum(time_logs.values())
            table = Table("Task", "Time", "Pct %")
            for task, duration in time_logs.items():
                table.add_row(task, f"{duration:.2f}s", f"{duration/total_time:.1%}")
            rprint(table)

    def _ignore_mask(self, tokens: Int[Tensor, "batch seq"]) -> Tensor:
        """Mask of token positions to keep (False at ignored token ids and positions)."""
        mask = torch.ones_like(tokens, dtype=torch.bool)
        if self.cfg.ignore_tokens:
            valid_ignore_tokens = [t for t in self.cfg.ignore_tokens if t is not None]
            if valid_ignore_tokens:
                mask &= ~torch.isin(
                    tokens,
                    torch.tensor(
                        valid_ignore_tokens, dtype=tokens.dtype, device=tokens.device
                    ),
                )
        if self.cfg.ignore_positions:
            positions_mask = torch.ones_like(tokens, dtype=torch.bool)
            positions_mask[:, self.cfg.ignore_positions] = False
            mask &= positions_mask
        return mask

    def set_seeds(self) -> None:
        if self.cfg.seed is not None:
            random.seed(self.cfg.seed)
            torch.manual_seed(self.cfg.seed)
            np.random.seed(self.cfg.seed)
        return None

    def handle_vector_indices(
        self, vector_indices: Iterable[int] | None, encoder: DashboardEncoder
    ) -> list[int]:
        if vector_indices is None:
            return encoder.default_feature_indices()
        return list(vector_indices)

    def get_vector_batches(self, vector_indices_list: list[int]) -> list[list[int]]:
        return [
            x.tolist()
            for x in torch.tensor(vector_indices_list).split(
                self.cfg.minibatch_size_features
            )
        ]

    def get_progress_bar(
        self,
        tokens: Int[Tensor, "batch seq"],
        vector_batches: list[list[int]],
        vector_indices_list: list[int],
    ):
        n_token_batches = (
            1
            if (self.cfg.minibatch_size_tokens is None)
            else math.ceil(len(tokens) / self.cfg.minibatch_size_tokens)
        )
        totals = (n_token_batches * len(vector_batches), len(vector_indices_list))
        if self.cfg.verbose:
            return [
                tqdm(total=totals[0], desc="Forward passes to cache data for vis"),
                tqdm(total=totals[1], desc="Extracting vis data from cached data"),
            ]
        return None


def get_decoder_weights_distribution(
    encoder: Any,
    model: Any,
    feature_idx: Union[int, List[int]],
) -> List[DecoderWeightsDistribution]:
    """Per-head share of each feature's ``W_dec`` norm (hook_z encoders only)."""
    if not isinstance(feature_idx, list):
        feature_idx = [feature_idx]

    tl_model = getattr(model, "model", model)
    n_heads = tl_model.cfg.n_heads
    distribs = []
    for feature in feature_idx:
        att_blocks = einops.rearrange(
            encoder.W_dec[feature, :].float(),
            "(n_head d_head) -> n_head d_head",
            n_head=n_heads,
        ).to("cpu")
        decoder_weights_distribution = (
            att_blocks.norm(dim=1) / att_blocks.norm(dim=1).sum()
        )
        distribs.append(
            DecoderWeightsDistribution(
                n_heads, [float(x) for x in decoder_weights_distribution]
            )
        )

    return distribs
