"""
Activation gathering for vector and neuron dashboards.

``VectorDataGenerator`` runs the model over the token minibatches, reads the activations at the
encoder's hook, and asks the encoder (``VectorSet`` or ``NeuronSet``, see
``sae_dashboard.dashboard_encoder``) for the selected features' activations. It never indexes
encoder weights directly, so any encoder that implements ``encode_subset`` /
``output_directions`` / ``input_directions`` works.
"""

from pathlib import Path
from typing import Any, Dict

import einops
import numpy as np
import torch
from jaxtyping import Float, Int
from sae_lens.config import DTYPE_MAP as DTYPES
from torch import Tensor
from tqdm.auto import tqdm

from sae_dashboard.dashboard_encoder import ActivationModel, DashboardEncoder
from sae_dashboard.dfa_calculator import DFACalculator
from sae_dashboard.hook_directions import hook_kind
from sae_dashboard.utils_fns import RollingCorrCoef
from sae_dashboard.vector_vis_data import VectorVisConfig

Arr = np.ndarray


class VectorDataGenerator:
    def __init__(
        self,
        cfg: VectorVisConfig,
        tokens: Int[Tensor, "batch seq"],
        model: ActivationModel,
        encoder: DashboardEncoder,
    ):
        self.cfg = cfg
        self.model = model
        self.encoder = encoder
        self.token_minibatches = self.batch_tokens(tokens)
        self._checked_width = False
        self.dfa_calculator = self._make_dfa_calculator() if cfg.use_dfa else None

    def _make_dfa_calculator(self) -> DFACalculator:
        hook_name = self.encoder.hook_name
        if hook_kind(hook_name) != "attn_z":
            raise ValueError(
                f"DFA is only supported for attn.hook_z hooks, but got {hook_name!r}"
            )
        if not hasattr(self.encoder, "W_enc"):
            raise ValueError(
                f"DFA needs encoder directions (W_enc); {type(self.encoder).__name__} has none"
            )
        tl_model = getattr(self.model, "model", None)
        tl_cfg = getattr(tl_model, "cfg", None)
        if tl_cfg is None or not hasattr(tl_cfg, "d_head"):
            raise NotImplementedError(
                "DFA is only supported for TransformerLens models (TransformerLensWrapper)"
            )
        return DFACalculator(tl_model, self.encoder)  # type: ignore[arg-type]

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

    def _check_width(self, primary_acts: Tensor) -> None:
        if self._checked_width:
            return
        width = primary_acts.shape[-1]
        if width != self.encoder.d_in:
            raise ValueError(
                f"Width mismatch at hook {self.encoder.hook_name!r}: the model's activations "
                f"have width {width}, but the {type(self.encoder).__name__} has d_in="
                f"{self.encoder.d_in}. Vectors must match the hook's width (d_model for "
                "hook_resid_*/hook_mlp_out/hook_attn_out, d_mlp for mlp.hook_pre/hook_post, "
                "n_heads*d_head for attn.hook_z)."
            )
        self._checked_width = True

    @torch.inference_mode()
    def get_feature_data(  # type: ignore
        self,
        feature_indices: list[int],
        progress: list[tqdm] | None = None,  # type: ignore
    ):  # type: ignore
        """
        Returns:
            all_feat_acts: [batch, seq, n_features]
            an empty tensor (residual post values are no longer used)
            feature_resid_dir: [n_features, d_model] residual write directions, or None
            feature_in_dir: [n_features, d_in] read directions in the hook basis, or None
            corrcoef_neurons: RollingCorrCoef vs the hook's units, or None if disabled
            corrcoef_encoder: RollingCorrCoef between the selected features
            all_dfa_results: {feature_idx: {prompt_idx: dfa dict}} (empty unless use_dfa)
        """
        all_feat_acts = []
        all_dfa_results: Dict[int, Dict[int, Any]] = {
            feature_idx: {} for feature_idx in feature_indices
        }
        total_prompts = 0

        # Create objects to store the data for computing rolling stats
        corrcoef_neurons = (
            RollingCorrCoef() if self.cfg.compute_neuron_correlations else None
        )
        corrcoef_encoder = RollingCorrCoef(indices=feature_indices, with_self=True)

        for i, minibatch in enumerate(self.token_minibatches):
            minibatch = minibatch.to(self.cfg.device)
            model_activation_dict = self.get_model_acts(i, minibatch)
            primary_acts = model_activation_dict[
                self.model.activation_config.primary_hook_point
            ].to(self.encoder.device)
            self._check_width(primary_acts)

            feature_acts = self.encoder.encode_subset(primary_acts, feature_indices).to(
                DTYPES[self.cfg.dtype]
            )

            self.update_rolling_coefficients(
                model_acts=primary_acts,
                feature_acts=feature_acts,
                corrcoef_neurons=corrcoef_neurons,
                corrcoef_encoder=corrcoef_encoder,
            )

            all_feat_acts.append(feature_acts)

            if self.dfa_calculator is not None:
                max_value_indices = torch.argmax(feature_acts, dim=1)
                batch_dfa_results = self.dfa_calculator.calculate(
                    model_activation_dict,
                    self.model.hook_layer,  # type: ignore[attr-defined]
                    feature_indices,
                    max_value_indices,
                )
                for feature_idx, feature_data in batch_dfa_results.items():
                    for prompt_idx in range(feature_data.shape[0]):
                        all_dfa_results[feature_idx][total_prompts + prompt_idx] = {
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

            del model_activation_dict, primary_acts

            if progress is not None:
                progress[0].update(1)

        all_feat_acts = torch.cat(all_feat_acts, dim=0)

        feature_resid_dir = self.encoder.output_directions(feature_indices, self.model)
        feature_in_dir = self.encoder.input_directions(feature_indices)

        return (
            all_feat_acts,
            torch.tensor([]),  # No residual post-activation values for vectors
            feature_resid_dir,
            feature_in_dir,
            corrcoef_neurons,
            corrcoef_encoder,
            all_dfa_results,
        )

    @torch.inference_mode()
    def get_model_acts(
        self,
        minibatch_index: int,
        minibatch_tokens: torch.Tensor,
        use_cache: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        Gets the model activations for a minibatch of tokens, optionally caching them on disk
        in ``cfg.cache_dir``.
        """
        if self.cfg.cache_dir is not None:
            cache_path = self.cfg.cache_dir / f"model_activations_{minibatch_index}.pt"
            if use_cache and cache_path.exists():
                activation_dict = load_tensor_dict_torch(cache_path, self.cfg.device)
            else:
                activation_dict = self.model.forward(
                    minibatch_tokens.to("cpu"), return_logits=False
                )
                save_tensor_dict_torch(activation_dict, cache_path)
        else:
            activation_dict = self.model.forward(
                minibatch_tokens.to("cpu"), return_logits=False
            )

        return activation_dict

    @torch.inference_mode()
    def update_rolling_coefficients(
        self,
        model_acts: Float[Tensor, "batch seq d_in"],
        feature_acts: Float[Tensor, "batch seq feats"],
        corrcoef_neurons: RollingCorrCoef | None,
        corrcoef_encoder: RollingCorrCoef | None,
    ) -> None:
        """
        Args:
            model_acts: The activations at the hook.
            feature_acts: The selected features' activations.
            corrcoef_neurons: Running corrcoef between feature activations & the hook's units.
            corrcoef_encoder: Running corrcoef between pairs of selected features.
        """
        if corrcoef_neurons is not None:
            corrcoef_neurons.update(
                einops.rearrange(feature_acts, "batch seq feats -> feats (batch seq)"),
                einops.rearrange(model_acts, "batch seq d_in -> d_in (batch seq)"),
            )

        if corrcoef_encoder is not None:
            corrcoef_encoder.update(
                einops.rearrange(feature_acts, "batch seq feats -> feats (batch seq)"),
                einops.rearrange(feature_acts, "batch seq feats -> feats (batch seq)"),
            )


def save_tensor_dict_torch(tensor_dict: Dict[str, torch.Tensor], filename: Path):
    torch.save(tensor_dict, filename)


def load_tensor_dict_torch(filename: Path, device: str) -> Dict[str, torch.Tensor]:
    return torch.load(filename, map_location=torch.device(device))
