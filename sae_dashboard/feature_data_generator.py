from pathlib import Path
from typing import Any, Dict, List, Union

import einops
import numpy as np
import torch
from jaxtyping import Float, Int
from sae_lens import SAE
from sae_lens.config import DTYPE_MAP as DTYPES
from torch import Tensor, nn
from tqdm.auto import tqdm

from sae_dashboard.bsf.blocks import BlockEncoder, is_bsf
from sae_dashboard.bsf.cloud import BlockStats, mean_directions
from sae_dashboard.dfa_calculator import DFACalculator
from sae_dashboard.huggingface_model_wrapper import (
    HuggingFaceModelWrapper,
    to_resid_direction_hf,
)
from sae_dashboard.interp_engine_wrapper import (
    InterpEngineWrapper,
    to_resid_direction_ie,
)
from sae_dashboard.sae_vis_data import SaeVisConfig
from sae_dashboard.transformer_lens_wrapper import (
    TransformerLensWrapper,
    to_resid_direction,
)
from sae_dashboard.utils_fns import (
    MAX_QUANTILE,
    RollingCorrCoef,
    get_ignore_tokens_mask,
)

Arr = np.ndarray

# Type alias for model wrapper types
ModelWrapperType = Union[
    TransformerLensWrapper, HuggingFaceModelWrapper, InterpEngineWrapper
]

# Model activations kept on the GPU between feature batches (see `SaeVisConfig.activation_cache_gpu_gb`), keyed by
# the on-disk cache path they stand in for. Module-level because each feature batch builds a new generator.
_device_activation_cache: Dict[str, Dict[str, Tensor]] = {}
_device_activation_cache_bytes = 0
# Free memory to leave on the device when deciding whether a minibatch fits in the cache, on top of the reserve for
# the feature statistics stage (see `FeatureDataGenerator._device_cache_reserve_bytes`)
_DEVICE_CACHE_HEADROOM_BYTES = 2 * 2**30
# Peak extra memory of `FeatureStatistics.create` per element of a quantile batch (features x tokens): measured at
# ~9.7 GiB for 64 features x 3.1M tokens (the float32 copy, `torch.quantile`'s sort and the frac_nonzero temporaries)
_QUANTILE_BYTES_PER_ELEMENT = 52


def clear_device_activation_cache() -> None:
    """Drop the model activations kept on the GPU between feature batches."""
    global _device_activation_cache_bytes
    _device_activation_cache.clear()
    _device_activation_cache_bytes = 0


class FeatureDataGenerator:
    def __init__(
        self,
        cfg: SaeVisConfig,
        tokens: Int[Tensor, "batch seq"],
        model: ModelWrapperType,
        encoder: SAE[Any],
    ):
        self.cfg = cfg
        self.model = model
        self.encoder = encoder
        self.token_minibatches = self.batch_tokens(tokens)

        # Block-sparse featurizers (BSFs) are shown with one feature per block: a block's
        # activation is the norm of its code. `get_feature_data` leaves the block point cloud
        # statistics of the last feature batch here.
        self.is_bsf = is_bsf(encoder)
        self.exclude_ignored = cfg.excludes_ignored_tokens_from_stats(self.is_bsf)
        self.block_encoder: BlockEncoder | None = None
        self.block_stats: BlockStats | None = None
        if self.is_bsf and cfg.use_dfa:
            raise NotImplementedError("DFA is not supported for BSFs")

        # DFA is supported for TransformerLens and interp-engine models
        if cfg.use_dfa:
            if isinstance(model, HuggingFaceModelWrapper):
                raise NotImplementedError(
                    "DFA (Direct Feature Attribution) is not yet supported for HuggingFace models. "
                    "Please use TransformerLens (use_huggingface=False) for DFA."
                )
            # sae-lens 6 moved hook_name under cfg.metadata; older configs and
            # custom encoders may still keep it on cfg directly.
            enc_cfg = encoder.cfg
            hook_name = getattr(enc_cfg, "hook_name", None) or getattr(
                getattr(enc_cfg, "metadata", None), "hook_name", None
            )
            if hook_name is None or "hook_z" not in hook_name:
                raise ValueError(
                    f"DFAs are only supported for hook_z, but got {hook_name}"
                )
            # The interp-engine wrapper carries the TransformerLens-style `cfg` the calculator
            # reads (n_heads, d_head, n_key_value_heads) itself.
            dfa_model = model if isinstance(model, InterpEngineWrapper) else model.model
            self.dfa_calculator = DFACalculator(dfa_model, encoder)  # type: ignore
        else:
            self.dfa_calculator = None

    @torch.inference_mode()
    def batch_tokens(
        self, tokens: Int[Tensor, "batch seq"]
    ) -> list[Int[Tensor, "batch seq"]]:
        # Get tokens into minibatches, for the fwd pass
        token_minibatches = (
            (tokens,)
            if self.cfg.minibatch_size_tokens is None
            else tokens.split(self.cfg.minibatch_size_tokens)
        )
        token_minibatches = [tok.to(self.cfg.device) for tok in token_minibatches]

        return token_minibatches

    @torch.inference_mode()
    def get_feature_data(  # type: ignore
        self,
        feature_indices: list[int],
        progress: list[tqdm] | None = None,  # type: ignore
    ):  # type: ignore
        # Feature activations for every prompt, filled minibatch by minibatch. Preallocated (once the first
        # minibatch gives the shape) rather than concatenated at the end, which would briefly hold two copies.
        all_feat_acts: Tensor | None = None
        n_prompts_total = sum(len(minibatch) for minibatch in self.token_minibatches)
        prompt_offset = 0
        all_dfa_results = {feature_idx: {} for feature_idx in feature_indices}
        total_prompts = 0

        # Create objects to store the data for computing rolling stats
        corrcoef_device = torch.device(self.cfg.corrcoef_device or "cpu")
        corrcoef_neurons = RollingCorrCoef(device=corrcoef_device)
        corrcoef_encoder = RollingCorrCoef(
            indices=feature_indices, with_self=True, device=corrcoef_device
        )

        # Get encoder & decoder directions. For BSFs, each block's direction is its mean
        # contribution, which is only known after the pass over the tokens.
        block_encoder: BlockEncoder | None = None
        block_stats: BlockStats | None = None
        if self.is_bsf:
            block_encoder = BlockEncoder(self.encoder, feature_indices)  # type: ignore[arg-type]
            cloud_cfg = self.cfg.feature_centric_layout.block_cloud_cfg
            generator = torch.Generator(device=block_encoder.device)
            generator.manual_seed(self.cfg.seed or 0)
            block_stats = BlockStats(
                n_blocks=len(feature_indices),
                block_size=block_encoder.block_size,
                n_top=cloud_cfg.n_top if cloud_cfg else 0,
                n_points=cloud_cfg.n_points if cloud_cfg else 0,
                device=block_encoder.device,
                generator=generator,
            )
            feature_out_dir = feature_resid_dir = torch.empty(0)  # set after the pass
        else:
            feature_out_dir = self.encoder.W_dec[
                feature_indices
            ]  # [feats d_autoencoder]
            feature_resid_dir = self._resid_dir(feature_out_dir)  # [feats d_model]

        # ! Compute & concatenate together all feature activations & post-activation function values
        for i, minibatch in enumerate(self.token_minibatches):
            minibatch.to(self.cfg.device)
            model_activation_dict = self.get_model_acts(i, minibatch)
            primary_acts = model_activation_dict[
                self.model.activation_config.primary_hook_point  # type: ignore
            ].to(
                self.encoder.device
            )  # make sure acts are on the correct device

            codes: Tensor | None = None
            if block_encoder is not None:
                # BSFs: a block's activation is the norm of its code
                codes = block_encoder.encode(
                    primary_acts
                )  # [batch seq feats block_size]
                feature_acts = codes.norm(dim=-1).to(DTYPES[self.cfg.dtype])
            # For TopK, compute all activations first, then select features
            elif self.encoder.cfg.architecture() in ["topk", "batchtopk", "temporal"]:
                # Get all features' activations
                all_features_acts = self.encoder.encode(primary_acts)
                # Then select only the features we're interested in
                feature_acts = all_features_acts[:, :, feature_indices].to(
                    DTYPES[self.cfg.dtype]
                )
            else:
                # For other activation functions, use the masking context
                with FeatureMaskingContext(self.encoder, feature_indices):
                    feature_acts = self.encoder.encode(primary_acts).to(
                        DTYPES[self.cfg.dtype]
                    )

            # Optionally filter out token positions whose hidden-state norm is
            # an extreme outlier relative to the median norm in this minibatch.
            # Mirrors dictionary_learning's `remove_high_norm` handling for
            # models (e.g. Qwen) with random high-norm activation sinks.
            # Ref: https://github.com/saprmarks/dictionary_learning/blob/main/dictionary_learning/pytorch_buffer.py#L220
            high_norm_mask: Tensor | None = None
            if self.cfg.ignore_high_activation_norm_multiple is not None:
                norms_bs = primary_acts.norm(dim=-1)  # [batch, seq]
                median_norm = norms_bs.median()
                high_norm_mask = (
                    norms_bs
                    > median_norm * self.cfg.ignore_high_activation_norm_multiple
                )
                if high_norm_mask.any():
                    # Zero out feature activations at high-norm positions so
                    # they are excluded from max activating examples,
                    # histograms, and sequence-level stats.
                    feature_acts = feature_acts.masked_fill(
                        high_norm_mask.unsqueeze(-1).to(feature_acts.device), 0
                    )
                    # Also zero out model activations at these positions so
                    # they don't skew the rolling correlation statistics.
                    primary_acts = primary_acts.masked_fill(
                        high_norm_mask.unsqueeze(-1).to(primary_acts.device), 0
                    )

            # Token positions that count (not ignored tokens or positions, not high-norm)
            valid = get_ignore_tokens_mask(
                minibatch, self.cfg.ignore_tokens, self.cfg.ignore_positions
            ).to(feature_acts.device)
            if high_norm_mask is not None:
                valid &= ~high_norm_mask.to(feature_acts.device)

            self.update_rolling_coefficients(
                model_acts=primary_acts,
                feature_acts=feature_acts,
                corrcoef_neurons=corrcoef_neurons,
                corrcoef_encoder=corrcoef_encoder,
                valid=valid if self.exclude_ignored else None,
            )

            if block_stats is not None and codes is not None:
                valid = valid.to(codes.device)
                b, s = minibatch.shape
                rows = torch.arange(b, device=codes.device) + prompt_offset
                gidx = rows[:, None] * s + torch.arange(s, device=codes.device)
                block_stats.update(codes, valid, gidx)
                del codes

            if all_feat_acts is None:
                all_feat_acts = torch.empty(
                    (n_prompts_total, *feature_acts.shape[1:]),
                    dtype=feature_acts.dtype,
                    device=feature_acts.device,
                )
            all_feat_acts[prompt_offset : prompt_offset + len(feature_acts)] = (
                feature_acts
            )
            prompt_offset += len(feature_acts)
            del feature_acts

            # Calculate DFA
            if self.cfg.use_dfa and self.dfa_calculator:
                max_value_indices = torch.argmax(
                    all_feat_acts[prompt_offset - len(minibatch) : prompt_offset], dim=1
                )
                batch_dfa_results = self.dfa_calculator.calculate(
                    model_activation_dict,
                    self.model.hook_layer,  # type: ignore
                    feature_indices,
                    max_value_indices,
                )
                for feature_idx, feature_data in batch_dfa_results.items():
                    for prompt_idx in range(feature_data.shape[0]):
                        global_prompt_idx = total_prompts + prompt_idx
                        all_dfa_results[feature_idx][global_prompt_idx] = {
                            "dfaValues": feature_data[prompt_idx][
                                "dfa_values"
                            ].tolist(),
                            "dfaTargetIndex": int(
                                feature_data[prompt_idx]["dfa_target_index"]
                            ),
                            "dfaMaxValue": float(
                                feature_data[prompt_idx]["dfa_max_value"]
                            ),
                        }

                total_prompts += len(minibatch)

            # Update the 1st progress bar (fwd passes & getting sequence data dominates the runtime of these computations)
            if progress is not None:
                progress[0].update(1)

        assert all_feat_acts is not None and prompt_offset == n_prompts_total

        if block_stats is not None:
            feature_out_dir = mean_directions(
                self.encoder, feature_indices, block_stats.code_sum
            )  # [feats d_in]
            feature_resid_dir = self._resid_dir(feature_out_dir)
        self.block_encoder = block_encoder
        self.block_stats = block_stats

        return (
            all_feat_acts,
            torch.tensor([]),  # all_resid_post, no longer used
            feature_resid_dir,
            feature_out_dir,
            corrcoef_neurons,
            corrcoef_encoder,
            all_dfa_results,
        )

    def _resid_dir(self, feature_out_dir: Tensor) -> Tensor:
        """The residual-stream directions of decoder directions at the encoder's hook."""
        if isinstance(self.model, HuggingFaceModelWrapper):
            return to_resid_direction_hf(feature_out_dir, self.model)
        if isinstance(self.model, InterpEngineWrapper):
            return to_resid_direction_ie(feature_out_dir, self.model)
        return to_resid_direction(feature_out_dir, self.model)  # type: ignore

    @torch.inference_mode()
    def primary_acts(self, tokens: Tensor) -> Tensor:
        """Activations at the encoder's hook for a batch of tokens (no caching)."""
        acts = self.model.forward(tokens.to("cpu"), return_logits=False)  # type: ignore
        return acts[self.model.activation_config.primary_hook_point].to(  # type: ignore
            self.encoder.device
        )

    @torch.inference_mode()
    def get_model_acts(
        self,
        minibatch_index: int,
        minibatch_tokens: torch.Tensor,
        use_cache: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        A function that gets the model activations for a given minibatch of tokens.
        Uses np.memmap for efficient caching.
        """
        if self.cfg.cache_dir is not None:
            cache_path = self.cfg.cache_dir / f"model_activations_{minibatch_index}.pt"
            cached_on_device = _device_activation_cache.get(str(cache_path))
            if use_cache and cached_on_device is not None:
                activation_dict = cached_on_device
            elif use_cache and cache_path.exists():
                # Removed duplicate assignment. mmap=True enables memory-mapped file I/O which allows
                # lazy loading of tensors without reading the entire file into memory upfront, making
                # it faster for large cached activation files. weights_only=False allows loading the
                # full pickled objects which can be faster than the restricted loader when dealing with
                # complex tensor dictionaries (though less secure for untrusted files).
                activation_dict = torch.load(
                    cache_path, map_location="cpu", weights_only=False, mmap=True
                )
                self._maybe_cache_on_device(cache_path, activation_dict)
            else:
                activation_dict = self.model.forward(
                    minibatch_tokens.to("cpu"), return_logits=False  # type: ignore
                )
                # Kept on the device instead of on disk when it fits the budget
                if not self._maybe_cache_on_device(cache_path, activation_dict):
                    save_tensor_dict_torch(activation_dict, cache_path)
        else:
            activation_dict = self.model.forward(
                minibatch_tokens.to("cpu"), return_logits=False  # type: ignore
            )

        return activation_dict

    def _maybe_cache_on_device(
        self, cache_path: Path, activation_dict: Dict[str, Tensor]
    ) -> bool:
        """
        Keep this minibatch's model activations on the encoder's device for the next feature batches, if
        `cfg.activation_cache_gpu_gb` leaves room. Returns whether it was kept.
        """
        global _device_activation_cache_bytes
        budget_bytes = int(self.cfg.activation_cache_gpu_gb * 2**30)
        device = self.encoder.device
        if budget_bytes <= 0 or torch.device(device).type != "cuda":
            return False
        n_bytes = sum(t.numel() * t.element_size() for t in activation_dict.values())
        if _device_activation_cache_bytes + n_bytes > budget_bytes:
            return False
        free_bytes, _ = torch.cuda.mem_get_info(device)
        if free_bytes - n_bytes < self._device_cache_reserve_bytes():
            return False
        _device_activation_cache[str(cache_path)] = {
            k: v.to(device) for k, v in activation_dict.items()
        }
        _device_activation_cache_bytes += n_bytes
        return True

    def _device_cache_reserve_bytes(self) -> int:
        """
        Free memory the cache must leave on the device: the later stages of each feature batch (above all the
        quantiles in `FeatureStatistics.create`) need it after the activations are cached.
        """
        n_tokens = min(
            sum(minibatch.numel() for minibatch in self.token_minibatches),
            MAX_QUANTILE,
        )
        quantile_bytes = (
            _QUANTILE_BYTES_PER_ELEMENT
            * self.cfg.quantile_feature_batch_size
            * n_tokens
        )
        return _DEVICE_CACHE_HEADROOM_BYTES + quantile_bytes

    @torch.inference_mode()
    def update_rolling_coefficients(
        self,
        model_acts: Float[Tensor, "batch seq d_in"],
        feature_acts: Float[Tensor, "batch seq feats"],
        corrcoef_neurons: RollingCorrCoef | None,
        corrcoef_encoder: RollingCorrCoef | None,
        valid: Tensor | None = None,
    ) -> None:
        """

        Args:
            model_acts: Float[Tensor, "batch seq d_in"]
                The activations of the model, which the SAE was trained on.
            feature_idx: list[int]
                The features we're computing the activations for. This will be used to index the encoder's weights.
            corrcoef_neurons: Optional[RollingCorrCoef]
                The object storing the minimal data necessary to compute corrcoef between feature activations & neurons.
            corrcoef_encoder: Optional[RollingCorrCoef]
                The object storing the minimal data necessary to compute corrcoef between pairwise feature activations.
            valid: Optional[Bool[Tensor, "batch seq"]]
                If given, only these token positions enter the statistics.
        """
        if valid is not None:
            # Keep only the valid positions: (n_valid, feats) and (n_valid, d_in)
            feats_t = feature_acts[valid.to(feature_acts.device)].T
            model_t = model_acts[valid.to(model_acts.device)].T
        else:
            feats_t = einops.rearrange(
                feature_acts, "batch seq feats -> feats (batch seq)"
            )
            model_t = einops.rearrange(model_acts, "batch seq d_in -> d_in (batch seq)")

        # Update the CorrCoef object between feature activation & neurons
        if corrcoef_neurons is not None:
            corrcoef_neurons.update(feats_t, model_t)

        # Update the CorrCoef object between pairwise feature activations
        if corrcoef_encoder is not None:
            corrcoef_encoder.update(feats_t, feats_t)


def save_tensor_dict_torch(tensor_dict: Dict[str, torch.Tensor], filename: Path):
    torch.save(tensor_dict, filename)


def load_tensor_dict_torch(filename: Path, device: str) -> Dict[str, torch.Tensor]:
    return torch.load(
        filename, map_location=torch.device(device)
    )  # Directly load to GPU


class FeatureMaskingContext:
    def __init__(self, sae: SAE[Any], feature_idxs: List[int]):
        self.sae = sae
        self.feature_idxs = feature_idxs
        self.original_weight = {}

    def __enter__(self):
        ## W_dec
        self.original_weight["W_dec"] = getattr(self.sae, "W_dec").data.clone()
        # mask the weight
        masked_weight = self.sae.W_dec[self.feature_idxs]
        # set the weight
        setattr(self.sae, "W_dec", nn.Parameter(masked_weight))

        ## W_enc
        # clone the weight.
        self.original_weight["W_enc"] = getattr(self.sae, "W_enc").data.clone()
        # mask the weight
        masked_weight = self.sae.W_enc[:, self.feature_idxs]
        # set the weight
        setattr(self.sae, "W_enc", nn.Parameter(masked_weight))

        # Handle architecture as either attribute or method
        architecture = self.sae.cfg.architecture
        if callable(architecture):
            architecture = architecture()

        if architecture in [
            "standard",
            "standard_transcoder",
            "transcoder",
            "skip_transcoder",
        ]:
            ## b_enc
            self.original_weight["b_enc"] = getattr(self.sae, "b_enc").data.clone()
            # mask the weight
            masked_weight = self.sae.b_enc[self.feature_idxs]  # type: ignore
            # set the weight
            setattr(self.sae, "b_enc", nn.Parameter(masked_weight))

        elif architecture in ["jumprelu", "jumprelu_transcoder"]:
            ## b_enc
            self.original_weight["b_enc"] = getattr(self.sae, "b_enc").data.clone()
            # mask the weight
            masked_weight = self.sae.b_enc[self.feature_idxs]  # type: ignore
            # set the weight
            setattr(self.sae, "b_enc", nn.Parameter(masked_weight))

            ## threshold
            self.original_weight["threshold"] = getattr(
                self.sae, "threshold"
            ).data.clone()
            # mask the weight
            masked_weight = self.sae.threshold[self.feature_idxs]  # type: ignore
            # set the weight
            setattr(self.sae, "threshold", nn.Parameter(masked_weight))

        elif architecture in ["gated", "gated_transcoder"]:
            ## b_gate
            self.original_weight["b_gate"] = getattr(self.sae, "b_gate").data.clone()
            # mask the weight
            masked_weight = self.sae.b_gate[self.feature_idxs]  # type: ignore
            # set the weight
            setattr(self.sae, "b_gate", nn.Parameter(masked_weight))

            ## r_mag
            self.original_weight["r_mag"] = getattr(self.sae, "r_mag").data.clone()
            # mask the weight
            masked_weight = self.sae.r_mag[self.feature_idxs]  # type: ignore
            # set the weight
            setattr(self.sae, "r_mag", nn.Parameter(masked_weight))

            ## b_mag
            self.original_weight["b_mag"] = getattr(self.sae, "b_mag").data.clone()
            # mask the weight
            masked_weight = self.sae.b_mag[self.feature_idxs]  # type: ignore
            # set the weight
            setattr(self.sae, "b_mag", nn.Parameter(masked_weight))
        else:
            raise (ValueError("Invalid architecture"))

        return self

    def __exit__(self, exc_type, exc_value, traceback):  # type: ignore
        # set everything back to normal
        for key, value in self.original_weight.items():
            setattr(self.sae, key, nn.Parameter(value))
