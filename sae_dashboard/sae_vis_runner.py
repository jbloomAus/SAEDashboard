import math
import random
import re
import time
from collections import defaultdict
from dataclasses import replace
from typing import Any, Iterable, List, Optional, Union, cast

import einops
import numpy as np
import torch
from jaxtyping import Float, Int
from rich import print as rprint
from rich.table import Table
from sae_lens import SAE, HookedSAETransformer
from sae_lens.config import DTYPE_MAP as DTYPES
from sae_lens.util import get_special_token_ids
from torch import Tensor
from tqdm.auto import tqdm
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from sae_dashboard.bsf.blocks import block_latents, is_bsf
from sae_dashboard.bsf.cloud import attach_block_clouds
from sae_dashboard.components import (
    ActsHistogramData,
    DecoderWeightsDistribution,
    FeatureTablesData,
    LogitsHistogramData,
    LogitsTableData,
)
from sae_dashboard.data_parsing_fns import (
    get_features_table_data,
    get_logits_table_data_batch,
)
from sae_dashboard.feature_data import FeatureData
from sae_dashboard.feature_data_generator import FeatureDataGenerator
from sae_dashboard.huggingface_model_wrapper import (
    HFActivationConfig,
    HuggingFaceModelWrapper,
)
from sae_dashboard.interp_engine_wrapper import InterpEngineWrapper, sae_hook_head_index
from sae_dashboard.sae_vis_data import SaeVisConfig, SaeVisData
from sae_dashboard.sequence_data_generator import SequenceDataGenerator
from sae_dashboard.transformer_lens_wrapper import (
    ActivationConfig,
    TransformerLensWrapper,
)
from sae_dashboard.unembed import get_logit_unembed
from sae_dashboard.utils_fns import (
    FeatureStatistics,
    batched_histogram_counts,
    get_ignore_tokens_mask,
)


class FeatureDataGeneratorFactory:
    @staticmethod
    def create(
        cfg: SaeVisConfig,
        model: Union[HookedSAETransformer, PreTrainedModel, InterpEngineWrapper, Any],
        encoder: SAE,  # type: ignore
        tokens: Int[Tensor, "batch seq"],
        tokenizer: Optional[
            PreTrainedTokenizerBase
        ] = None,  # Required for HuggingFace models
    ) -> FeatureDataGenerator:
        """Builds a FeatureDataGenerator using the provided config and model.

        Args:
            cfg: The SaeVisConfig configuration
            model: A HookedSAETransformer (TransformerLens), a PreTrainedModel (HuggingFace), or
                (cfg.use_interp_engine) an interp-engine model or InterpEngineWrapper
            encoder: The SAE encoder
            tokens: The input tokens
            tokenizer: Required when using HuggingFace models (cfg.use_huggingface=True)

        Returns:
            FeatureDataGenerator instance configured for the model type
        """
        dfa_aux_hook_points = (
            [
                re.sub(r"hook_z", "hook_v", cfg.hook_point),
                re.sub(r"hook_z", "hook_pattern", cfg.hook_point),
            ]
            if cfg.use_dfa
            else []
        )
        if cfg.use_huggingface and cfg.use_interp_engine:
            raise ValueError(
                "use_huggingface and use_interp_engine are mutually exclusive"
            )
        if cfg.use_interp_engine:
            activation_config = ActivationConfig(
                primary_hook_point=cfg.hook_point,
                auxiliary_hook_points=dfa_aux_hook_points,
            )
            head_index = sae_hook_head_index(encoder)
            if isinstance(model, InterpEngineWrapper):
                # Reuse the loaded model (and its cached W_U / projections).
                wrapped_model = model.derive(activation_config, head_index=head_index)
            else:
                wrapped_model = InterpEngineWrapper(
                    model, activation_config, head_index=head_index
                )
        elif cfg.use_huggingface:
            # Use HuggingFace model wrapper
            if tokenizer is None:
                raise ValueError("tokenizer must be provided when use_huggingface=True")

            # DFA is not yet supported for HuggingFace models
            if cfg.use_dfa:
                raise NotImplementedError(
                    "DFA (Direct Feature Attribution) is not yet supported for HuggingFace models. "
                    "Please use TransformerLens (use_huggingface=False) for DFA."
                )

            activation_config = HFActivationConfig(
                primary_hook_point=cfg.hook_point,
                auxiliary_hook_points=[],
            )
            wrapped_model = HuggingFaceModelWrapper(
                model=model,  # type: ignore
                tokenizer=tokenizer,
                activation_config=activation_config,
                dtype=DTYPES.get(cfg.dtype, torch.float32),
            )
        else:
            # Use TransformerLens model wrapper
            activation_config = ActivationConfig(
                primary_hook_point=cfg.hook_point,
                auxiliary_hook_points=dfa_aux_hook_points,
            )
            wrapped_model = TransformerLensWrapper(model, activation_config)  # type: ignore

        return FeatureDataGenerator(
            cfg=cfg, model=wrapped_model, encoder=encoder, tokens=tokens  # type: ignore
        )


class SaeVisRunner:
    def __init__(self, cfg: SaeVisConfig) -> None:
        self.cfg = cfg
        self.device = self.cfg.device
        self.dtype = DTYPES[self.cfg.dtype]
        if self.cfg.cache_dir is not None:
            self.cfg.cache_dir.mkdir(parents=True, exist_ok=True)

    @torch.inference_mode()
    def run(
        self,
        encoder: SAE,  # type: ignore
        model: Union[HookedSAETransformer, PreTrainedModel, InterpEngineWrapper, Any],
        tokens: Int[Tensor, "batch seq"],
        tokenizer: Optional[
            PreTrainedTokenizerBase
        ] = None,  # Required for HuggingFace models
    ) -> SaeVisData:
        bsf = self.setup(encoder, model, tokenizer)

        # Apply random seed
        self.set_seeds()

        # add extra method to SAE which is not yet provided by SAE Lens.
        # encoder = self.mock_feature_acts_subset_for_now(encoder)

        # Skip fold_W_dec_norm for architectures that don't support this method. BSFs don't need
        # it: block norms are read from the codes, and the decoder is used as it is.
        if bsf or encoder.cfg.architecture() in ["temporal"]:
            print(
                f"SaeVisRunner: Skipping fold_W_dec_norm() for {encoder.cfg.architecture()} SAE."
            )
        else:
            encoder.fold_W_dec_norm()

        # turn off reshaping mode since that's not useful if we're caching activations on disk
        if encoder.hook_z_reshaping_mode:
            encoder.turn_off_forward_pass_hook_z_reshaping()

        # set precision on encoders and model
        # encoder = encoder.to(DTYPES[self.cfg.dtype])
        # # model = cast(HookedTransformer, model.to(DTYPES[self.cfg.dtype]))

        # Create objects to store all the data we'll get from `_get_feature_data`
        sae_vis_data = SaeVisData(cfg=self.cfg)
        # model.to(self.cfg.device)
        # encoder = encoder.to(self.cfg.device)
        time_logs = defaultdict(float)
        # Peak GPU memory allocated during each stage (verbose only), to help choose batch sizes
        peak_mem_logs: dict[str, int] = defaultdict(int)

        features_list = self.handle_features(self.cfg.features, encoder)
        feature_batches = self.get_feature_batches(features_list)
        progress = self.get_progress_bar(tokens, feature_batches, features_list)

        feature_data_generator = FeatureDataGeneratorFactory.create(
            self.cfg, model, encoder, tokens, tokenizer=tokenizer
        )

        # Get W_U (unembedding matrix) from the appropriate source, with the final norm's scale
        # folded in so logit tables match the model's actual logits (see sae_dashboard/unembed.py)
        if self.cfg.use_interp_engine:
            W_U = cast(InterpEngineWrapper, feature_data_generator.model).W_U
        elif self.cfg.use_huggingface:
            W_U = self._get_hf_unembed_matrix(cast(PreTrainedModel, model))
        else:
            W_U = cast(HookedSAETransformer, model).W_U
        W_U = get_logit_unembed(
            feature_data_generator.model if self.cfg.use_interp_engine else model, W_U
        )

        # The sequence view drops position 0. To show it, give the view one extra hidden column
        # in front. The model and the statistics use the real tokens only.
        sequence_tokens = (
            torch.cat([tokens[:, :1], tokens], dim=1)
            if self.cfg.show_first_token
            else tokens
        )
        sequence_data_generator = SequenceDataGenerator(
            cfg=self.cfg,
            tokens=sequence_tokens,
            W_U=W_U,
        )

        all_consolidated_dfa_results = {
            feature_idx: {} for feature_idx in self.cfg.features
        }

        # For each batch of features: get new data and update global data storage objects
        # TODO: We should write out json files with the results as this runs rather than storing everything in memory
        def lap(task: str) -> None:
            # Per-stage wall time for the verbose summary table
            nonlocal t_last
            if self.cfg.verbose and torch.cuda.is_available():
                torch.cuda.synchronize()
                peak_mem_logs[task] = max(
                    peak_mem_logs[task], torch.cuda.max_memory_allocated()
                )
                torch.cuda.reset_peak_memory_stats()
            now = time.perf_counter()
            time_logs[task] += now - t_last
            t_last = now

        t_last = time.perf_counter()
        for features in feature_batches:
            # model and sae activations calculations.

            (
                all_feat_acts,
                _,  # all resid post. no longer used.
                feature_resid_dir,
                feature_out_dir,
                corrcoef_neurons,
                corrcoef_encoder,
                batch_dfa_results,
            ) = feature_data_generator.get_feature_data(features, progress)
            lap("forward passes, encode, correlations")

            # Get the logits of all features (i.e. the directions this feature writes to the logit output)
            logits = einops.einsum(
                feature_resid_dir.to(device=W_U.device, dtype=W_U.dtype),
                W_U,
                "feats d_model, d_model d_vocab -> feats d_vocab",
            ).to(self.device)

            # ! Get stats (including quantiles, which will be useful for the prompt-centric visualisation)
            lap("logits")
            # Mask for tokens to ignore (by ID and by position). It only depends on the tokens, so build it once.
            ignore_tokens_mask = self.get_ignore_tokens_mask(tokens).to(
                all_feat_acts.device
            )
            # Ignored positions count nowhere, so they are zero in the statistics
            stats_acts = (
                all_feat_acts
                if bool(ignore_tokens_mask.all())
                else all_feat_acts * ignore_tokens_mask.unsqueeze(-1)
            )
            feature_stats = FeatureStatistics.create(
                data=einops.rearrange(stats_acts, "b s feats -> feats (b s)"),
                batch_size=self.cfg.quantile_feature_batch_size,
            )
            del stats_acts

            # ! Data setup code (defining the main objects we'll eventually return)
            feature_data_dict: dict[int, FeatureData] = {
                feat: FeatureData() for feat in features
            }

            # We're using `cfg.feature_centric_layout` to figure out what data we'll need to calculate during this function
            layout = self.cfg.feature_centric_layout

            lap("feature statistics")
            feature_tables_data = get_features_table_data(
                feature_out_dir=feature_out_dir,
                corrcoef_neurons=corrcoef_neurons,
                corrcoef_encoder=corrcoef_encoder,
                n_rows=layout.feature_tables_cfg.n_rows,  # type: ignore
            )

            # Add all this data to the list of FeatureTablesData objects
            if batch_dfa_results:
                # Accumulate DFA results across feature batches
                for feature_idx, feature_data in batch_dfa_results.items():
                    all_consolidated_dfa_results[feature_idx].update(feature_data)

            lap("feature tables")
            n_tokens_total = ignore_tokens_mask.numel()

            # Logits histograms, logits tables and activation histograms for the whole feature batch at once.
            # These match the per-feature `from_data` / `get_logits_table_data` calls exactly.
            logits_histograms = self.get_logits_histograms(
                logits, layout.logits_hist_cfg.n_bins  # type: ignore
            )
            logits_tables = get_logits_table_data_batch(
                logits, n_rows=layout.logits_table_cfg.n_rows  # type: ignore
            )
            acts_histograms = self.get_acts_histograms(
                all_feat_acts,
                ignore_tokens_mask,
                n_bins=layout.act_hist_cfg.n_bins,  # type: ignore
                n_tokens_total=n_tokens_total,
            )

            if bsf:
                for hist in logits_histograms:
                    hist.title = "LOGITS OF THE BLOCK'S<br>MEAN CONTRIBUTION DIRECTION"
                # A block's mean-direction logits often span under 0.3, where the "5 ticks" step collapses
                # and the tick list repeats a few values ~1e5 times: that bloats the file and makes every
                # histogram redraw (one per token hover) take seconds. The deduplicated list draws the same ticks.
                for hist in [*logits_histograms, *acts_histograms]:
                    hist.tick_vals = list(dict.fromkeys(hist.tick_vals))

            lap("histograms, logits tables")
            for i, feat in enumerate(features):
                feature_data_dict[feat].feature_tables_data = FeatureTablesData(
                    **{k: v[i] for k, v in feature_tables_data.items()}  # type: ignore
                )
                feature_data_dict[feat].logits_histogram_data = logits_histograms[i]
                feature_data_dict[feat].acts_histogram_data = acts_histograms[i]
                feature_data_dict[feat].logits_table_data = logits_tables[i]

                # set any masked positions to 0
                masked_feat_acts = all_feat_acts[..., i] * ignore_tokens_mask

                # ! Calculate all data for the right-hand visualisations, i.e. the sequences

                # Add this feature's sequence data to the list
                if self.cfg.show_first_token:
                    masked_feat_acts = torch.nn.functional.pad(masked_feat_acts, (1, 0))
                feature_data_dict[feat].sequence_data = (
                    sequence_data_generator.get_sequences_data(
                        feat_acts=masked_feat_acts,
                        feat_logits=logits[i],
                        resid_post=torch.tensor([]),  # no longer used
                        feature_resid_dir=feature_resid_dir[i],
                    )
                )
                if self.cfg.use_dfa:
                    feature_data_dict[feat].dfa_data = all_consolidated_dfa_results.get(
                        feat, None
                    )
                    feature_data_dict[feat].decoder_weights_data = (
                        get_decoder_weights_distribution(
                            # DFA is TransformerLens / interp-engine only (create() rejects it
                            # for HF); the interp-engine wrapper carries a TL-style `cfg`.
                            encoder,
                            cast(
                                HookedSAETransformer,
                                (
                                    feature_data_generator.model
                                    if self.cfg.use_interp_engine
                                    else model
                                ),
                            ),
                            feat,
                        )[0]
                    )

                # Update the 2nd progress bar (fwd passes & getting sequence data dominates the runtime of these computations)
                if progress is not None:
                    progress[1].update(1)

            lap("sequences")
            if bsf:
                self.attach_block_clouds(
                    feature_data_dict,
                    features,
                    feature_data_generator,
                    encoder,
                    tokens,
                    W_U,
                )
                lap("block clouds")

            # ! Return the output, as a dict of FeatureData items
            new_feature_data = SaeVisData(
                cfg=self.cfg,
                feature_data_dict=feature_data_dict,
                feature_stats=feature_stats,
            )

            sae_vis_data.update(new_feature_data)

        # Now exited, make sure the progress bar is at 100%
        if progress is not None:
            for pbar in progress:
                pbar.n = pbar.total

        # If verbose, then print the output
        if self.cfg.verbose:
            total_time = sum(time_logs.values())
            table = Table("Task", "Time", "Pct %", "Peak GPU")
            for task, duration in time_logs.items():
                peak = peak_mem_logs.get(task)
                table.add_row(
                    task,
                    f"{duration:.2f}s",
                    f"{duration/total_time:.1%}",
                    f"{peak / 2**30:.2f} GiB" if peak else "-",
                )
            rprint(table)

        sae_vis_data.cfg = self.cfg
        # SaeVisData.model is typed for TransformerLens; HF models are stored as-is.
        sae_vis_data.model = model  # pyright: ignore[reportAttributeAccessIssue]
        sae_vis_data.encoder = encoder

        return sae_vis_data

    def setup(
        self,
        encoder: SAE,  # type: ignore
        model: Any,
        tokenizer: Optional[PreTrainedTokenizerBase] = None,
    ) -> bool:
        """
        Resolves the config for this encoder, on a copy so the caller's config is unchanged:

        - the ignored tokens are the caller's `ignore_tokens` plus the special tokens named by the
          SAE's `exclude_special_tokens` metadata (see `ignore_token_ids`);
        - block-sparse featurizers (BSFs) are shown with one feature per block, whose activation
          is the norm of the block's code, plus a 3D point cloud panel per block, which is added
          to the feature-centric layout.

        Returns whether ``encoder`` is a BSF.
        """
        bsf = is_bsf(encoder)
        layout = self.cfg.feature_centric_layout
        if bsf:
            layout = layout.with_block_cloud()
        elif layout.block_cloud_cfg is not None:
            raise ValueError("The block cloud panel is only available for BSFs")
        self.cfg = replace(
            self.cfg,
            feature_centric_layout=layout,
            ignore_tokens=self.ignore_token_ids(encoder, model, tokenizer),
        )
        return bsf

    def ignore_token_ids(
        self,
        encoder: SAE,  # type: ignore
        model: Any,
        tokenizer: Optional[PreTrainedTokenizerBase] = None,
    ) -> set[int]:
        """
        The token ids to ignore: `cfg.ignore_tokens`, plus those named by the SAE's
        `exclude_special_tokens` metadata (as in SAELens training). True means the tokenizer's
        structural special tokens (BOS, EOS, PAD, ...), a list means those ids, and False or
        None adds nothing.
        """
        ids = {int(t) for t in self.cfg.ignore_tokens if t is not None}
        metadata = getattr(encoder.cfg, "metadata", None)
        exclude = getattr(metadata, "exclude_special_tokens", None)
        if exclude is True:
            tok = (
                tokenizer
                if tokenizer is not None
                else getattr(model, "tokenizer", None)
            )
            if tok is None:
                raise ValueError(
                    "The SAE's metadata sets exclude_special_tokens, which needs the tokenizer"
                )
            ids |= {int(t) for t in get_special_token_ids(tok)}
        elif isinstance(exclude, (list, tuple)):
            ids |= {int(t) for t in exclude}
        return ids

    def attach_block_clouds(
        self,
        feature_data_dict: dict[int, FeatureData],
        features: list[int],
        feature_data_generator: FeatureDataGenerator,
        encoder: SAE,  # type: ignore
        tokens: Tensor,
        W_U: Tensor,
    ) -> None:
        """Adds the block point clouds of a batch of BSF blocks to their feature data."""
        layout = self.cfg.feature_centric_layout
        block_stats = feature_data_generator.block_stats
        block_encoder = feature_data_generator.block_encoder
        if layout.block_cloud_cfg is None:
            return
        assert block_stats is not None and block_encoder is not None
        table_cfg, hist_cfg = layout.logits_table_cfg, layout.logits_hist_cfg

        def pc_logits(
            axes: Tensor,
        ) -> tuple[list[LogitsTableData], list[LogitsHistogramData]]:
            # The logits of each principal axis, as for the mean direction in the main panels
            assert table_cfg is not None and hist_cfg is not None
            resid = feature_data_generator._resid_dir(axes)
            logits = einops.einsum(
                resid.to(device=W_U.device, dtype=W_U.dtype),
                W_U,
                "axes d_model, d_model d_vocab -> axes d_vocab",
            ).to(self.device)
            hists = self.get_logits_histograms(logits, hist_cfg.n_bins)
            for hist in hists:  # as for the mean direction's histogram
                hist.tick_vals = list(dict.fromkeys(hist.tick_vals))
            return get_logits_table_data_batch(logits, n_rows=table_cfg.n_rows), hists

        attach_block_clouds(
            feature_data_dict,
            blocks=features,
            stats=block_stats.results(),
            sae=encoder,
            encoder=block_encoder,
            forward=feature_data_generator.primary_acts,
            tokens=tokens,
            cfg=layout.block_cloud_cfg,
            seq_cfg=layout.seq_cfg,
            show_first_token=self.cfg.show_first_token,
            minibatch_size=self.cfg.minibatch_size_tokens,
            pc_logits=(
                pc_logits
                if table_cfg is not None and hist_cfg is not None
                else None
            ),
        )

    def get_ignore_tokens_mask(self, tokens: Tensor) -> Tensor:
        """True where a token position counts (not an ignored token ID or position)."""
        return get_ignore_tokens_mask(
            tokens, self.cfg.ignore_tokens, self.cfg.ignore_positions
        )

    @staticmethod
    def _feature_chunk_size(n_per_feature: int) -> int:
        # Bound the temporaries of the batched histograms (~20 bytes per element) to ~1.25 GiB.
        return max(1, (1 << 26) // max(1, n_per_feature))

    def get_logits_histograms(
        self, logits: Float[Tensor, "feats d_vocab"], n_bins: int
    ) -> list[LogitsHistogramData]:
        """`LogitsHistogramData.from_data(logit_vector, ...)` for every feature, computed in batches."""
        out: list[LogitsHistogramData] = []
        chunk = self._feature_chunk_size(logits.shape[-1])
        for start in range(0, logits.shape[0], chunk):
            counts, mins, maxs, n_valid = batched_histogram_counts(
                logits[start : start + chunk], n_bins=n_bins
            )
            for c, mn, mx, n in zip(counts, mins, maxs, n_valid):
                out.append(
                    LogitsHistogramData()
                    if n == 0
                    else LogitsHistogramData.from_bar_heights(
                        bar_heights=c,
                        min_value=mn,
                        max_value=mx,
                        n_bins=n_bins,
                        tickmode="5 ticks",
                        title=None,
                    )
                )
        return out

    def get_acts_histograms(
        self,
        all_feat_acts: Float[Tensor, "batch seq feats"],
        ignore_tokens_mask: Tensor,
        n_bins: int,
        n_tokens_total: int,
    ) -> list[ActsHistogramData]:
        """
        `ActsHistogramData.from_data` over each feature's positive (unmasked) activations, with the density title,
        for every feature, computed in batches.
        """
        out: list[ActsHistogramData] = []
        n_feats = all_feat_acts.shape[-1]
        flat_acts = all_feat_acts.reshape(-1, n_feats)
        flat_mask = ignore_tokens_mask.reshape(-1, 1)
        chunk = self._feature_chunk_size(flat_acts.shape[0])
        for start in range(0, n_feats, chunk):
            masked = (flat_acts[:, start : start + chunk] * flat_mask).T
            counts, mins, maxs, n_valid = batched_histogram_counts(
                masked, n_bins=n_bins, valid=masked > 0
            )
            for c, mn, mx, n in zip(counts, mins, maxs, n_valid):
                frac_nonzero = n / n_tokens_total
                out.append(
                    ActsHistogramData()
                    if n == 0
                    else ActsHistogramData.from_bar_heights(
                        bar_heights=c,
                        min_value=mn,
                        max_value=mx,
                        n_bins=n_bins,
                        tickmode="5 ticks",
                        title=f"ACTIVATIONS<br>DENSITY = {frac_nonzero:.3%}",
                    )
                )
        return out

    def set_seeds(self) -> None:
        if self.cfg.seed is not None:
            random.seed(self.cfg.seed)
            torch.manual_seed(self.cfg.seed)
            np.random.seed(self.cfg.seed)
        return None

    def _get_hf_unembed_matrix(self, model: PreTrainedModel) -> Tensor:
        """Get the unembedding (lm_head) weight matrix from a HuggingFace model."""
        if hasattr(model, "lm_head"):
            lm_head: Any = getattr(model, "lm_head")
            return lm_head.weight.data.T  # (d_model, vocab_size)
        elif hasattr(model, "get_output_embeddings"):
            output_embeddings = model.get_output_embeddings()
            if output_embeddings is not None:
                return output_embeddings.weight.data.T
        raise ValueError("Could not find unembedding matrix in HuggingFace model")

    def handle_features(
        self, features: Iterable[int] | None, encoder_wrapper: SAE  # type: ignore
    ) -> list[int]:
        if features is None:
            if is_bsf(encoder_wrapper):
                return list(range(block_latents(encoder_wrapper).shape[0]))  # type: ignore[arg-type]
            return list(range(encoder_wrapper.cfg.d_sae))
        else:
            return list(features)

    def get_feature_batches(self, features_list: list[int]) -> list[list[int]]:
        # Break up the features into batches
        feature_batches = [
            x.tolist()
            for x in torch.tensor(features_list).split(self.cfg.minibatch_size_features)
        ]
        return feature_batches

    def get_progress_bar(
        self,
        tokens: Int[Tensor, "batch seq"],
        feature_batches: list[list[int]],
        features_list: list[int],
    ):
        # Calculate how many minibatches of tokens there will be (for the progress bar)
        n_token_batches = (
            1
            if (self.cfg.minibatch_size_tokens is None)
            else math.ceil(len(tokens) / self.cfg.minibatch_size_tokens)
        )

        # Get the denominator for each of the 2 progress bars
        totals = (n_token_batches * len(feature_batches), len(features_list))

        # Optionally add two progress bars (one for the forward passes, one for getting the sequence data)
        if self.cfg.verbose:
            progress = [
                tqdm(total=totals[0], desc="Forward passes to cache data for vis"),
                tqdm(total=totals[1], desc="Extracting vis data from cached data"),
            ]
        else:
            progress = None

        return progress


def get_decoder_weights_distribution(
    encoder: SAE,  # type: ignore
    model: HookedSAETransformer,
    feature_idx: Union[int, List[int]],
) -> List[DecoderWeightsDistribution]:
    if not isinstance(feature_idx, list):
        feature_idx = [feature_idx]

    distribs = []
    for feature in feature_idx:
        att_blocks = einops.rearrange(
            encoder.W_dec[feature, :],
            "(n_head d_head) -> n_head d_head",
            n_head=model.cfg.n_heads,
        ).to("cpu")
        decoder_weights_distribution = (
            att_blocks.norm(dim=1) / att_blocks.norm(dim=1).sum()
        )
        distribs.append(
            DecoderWeightsDistribution(
                model.cfg.n_heads, [float(x) for x in decoder_weights_distribution]
            )
        )

    return distribs
