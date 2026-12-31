import base64
import json
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch
from transformer_lens import HookedTransformer
from transformers import PreTrainedModel

from sae_dashboard.feature_data import FeatureData
from sae_dashboard.neuronpedia.neuronpedia_dashboard import (
    NeuronpediaDashboardActivation,
    NeuronpediaDashboardBatch,
    NeuronpediaDashboardFeature,
)
from sae_dashboard.neuronpedia.neuronpedia_runner_config import (
    NeuronpediaNeuronRunnerConfig,
    NeuronpediaRunnerConfig,
    NeuronpediaVectorRunnerConfig,
)
from sae_dashboard.sae_vis_data import SaeVisData
from sae_dashboard.vector_vis_data import VectorVisData

# Type alias for model types
ModelType = Union[HookedTransformer, PreTrainedModel]
RunnerConfigType = Union[
    NeuronpediaRunnerConfig,
    NeuronpediaVectorRunnerConfig,
    NeuronpediaNeuronRunnerConfig,
]


class NpEncoder(json.JSONEncoder):
    def default(self, o: Any) -> Any:
        if isinstance(o, NeuronpediaDashboardBatch):
            return o.to_dict()
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super(NpEncoder, self).default(o)


OUT_OF_RANGE_TOKEN = "<|outofrange|>"


class FeatureProcessor:
    """
    Class for processing feature data.
    """

    @staticmethod
    def round_list(to_round: List[float]) -> List[float]:
        """Round a list of floats to 5 decimal places."""
        # .tolist() gives Python floats / ints with the same values (and the same JSON) as the numpy scalars
        return np.round(to_round, 5).tolist()

    @staticmethod
    def ensure_list(input_value: Any) -> List[Any]:
        """Ensure the input is a list."""
        return [input_value] if not isinstance(input_value, list) else input_value

    @staticmethod
    def vocab_max_index(model: Optional[ModelType], vocab_dict: Dict[int, str]) -> int:
        """The largest token id that maps to a real token for this model."""
        # Get vocab size from the appropriate source
        model_cfg: Any = getattr(model, "cfg", None)
        model_config: Any = getattr(model, "config", None)
        if model_cfg is not None and hasattr(model_cfg, "d_vocab"):
            # TransformerLens model
            vocab_max_index: int = model_cfg.d_vocab - 1
        elif model_config is not None and hasattr(model_config, "vocab_size"):
            # HuggingFace model
            vocab_max_index = model_config.vocab_size - 1
        else:
            # Fallback to vocab_dict size
            vocab_max_index = len(vocab_dict) - 1
        return vocab_max_index

    @staticmethod
    def to_str_tokens_safe(
        model: Optional[ModelType],
        vocab_dict: Dict[int, str],
        tokens: Any,
        vocab_max_index: Optional[int] = None,
    ) -> Any:
        """Convert tokens to string tokens safely.

        Pass ``vocab_max_index`` (from :meth:`vocab_max_index`) when calling this in a loop:
        looking it up on the model each call dominates the cost.
        """
        if vocab_max_index is None:
            vocab_max_index = FeatureProcessor.vocab_max_index(model, vocab_dict)

        if isinstance(tokens, int):
            return (
                OUT_OF_RANGE_TOKEN if tokens > vocab_max_index else vocab_dict[tokens]
            )

        if isinstance(tokens, list):
            tokens = np.array(tokens)

        str_tokens = [
            vocab_dict[t] if t <= vocab_max_index else OUT_OF_RANGE_TOKEN
            for t in tokens.flatten()
        ]

        return np.reshape(str_tokens, tokens.shape).tolist()


class NeuronpediaConverter:
    """
    Class for converting SaeVisData to Neuronpedia format.
    """

    @staticmethod
    def convert_to_np_json(
        model: ModelType,
        vis_data: Union[SaeVisData, VectorVisData],
        np_cfg: RunnerConfigType,
        vocab_dict: Dict[int, str],
        original_vectors: Optional[torch.Tensor] = None,
    ) -> str:
        """
        Convert SaeVisData to Neuronpedia JSON format.

        Args:
            sae_data (SaeVisData): The SAE visualization data.
            np_cfg (NeuronpediaRunnerConfig): Configuration for Neuronpedia runner.
            vocab_dict (Dict[int, str]): Dictionary mapping token IDs to strings.

        Returns:
            str: JSON string representation of the feature data.
        """
        if isinstance(vis_data, VectorVisData):
            data_dict = vis_data.vector_data_dict
        else:  # SaeVisData
            data_dict = vis_data.feature_data_dict

        features_outputs = NeuronpediaConverter._process_features(
            model,
            data_dict,
            np_cfg,
            vocab_dict,
            original_vectors,
        )
        batch_data = NeuronpediaConverter._create_batch_data(np_cfg, features_outputs)
        return json.dumps(batch_data, cls=NpEncoder)

    @staticmethod
    def _process_features(
        model: Optional[ModelType],
        data_dict: Dict[int, FeatureData],  # Update to use data_dict directly
        np_cfg: RunnerConfigType,
        vocab_dict: Dict[int, str],
        original_vectors: Optional[torch.Tensor] = None,
        vocab_max_index: Optional[int] = None,
    ) -> List[NeuronpediaDashboardFeature]:
        """Process all features and create NeuronpediaDashboardFeature objects."""
        features_outputs = []
        if vocab_max_index is None:
            vocab_max_index = FeatureProcessor.vocab_max_index(model, vocab_dict)
        for feature_index, feature_data in data_dict.items():
            feature_output = NeuronpediaDashboardFeature()
            feature_output.feature_index = feature_index

            NeuronpediaConverter._process_feature_tables(feature_output, feature_data)
            NeuronpediaConverter._process_feature_logits(
                feature_output, feature_data, model, vocab_dict, vocab_max_index
            )
            NeuronpediaConverter._process_feature_histograms(
                feature_output, feature_data
            )
            NeuronpediaConverter._process_feature_activations(
                feature_output, feature_data, model, vocab_dict, vocab_max_index
            )
            NeuronpediaConverter._process_feature_decoder_weight_dist(
                feature_output, feature_data
            )
            NeuronpediaConverter._process_block_cloud(
                feature_output, feature_data, model, vocab_dict, vocab_max_index
            )

            feature_output.n_prompts_total = np_cfg.n_prompts_total
            feature_output.n_tokens_in_prompt = np_cfg.n_tokens_in_prompt
            feature_output.dataset = np_cfg.huggingface_dataset_path

            if original_vectors is not None:
                feature_output.vector = original_vectors[feature_index].tolist()

            features_outputs.append(feature_output)
        return features_outputs

    @staticmethod
    def _process_feature_tables(
        feature_output: NeuronpediaDashboardFeature, feature_data: FeatureData
    ) -> None:
        """Process feature tables data and update the feature output."""
        if feature_data.feature_tables_data:
            feature_output.neuron_alignment_indices = (
                feature_data.feature_tables_data.neuron_alignment_indices
            )
            feature_output.neuron_alignment_values = FeatureProcessor.round_list(
                feature_data.feature_tables_data.neuron_alignment_values
            )
            feature_output.neuron_alignment_l1 = FeatureProcessor.round_list(
                feature_data.feature_tables_data.neuron_alignment_l1
            )
            feature_output.correlated_neurons_indices = (
                feature_data.feature_tables_data.correlated_neurons_indices
            )
            feature_output.correlated_neurons_l1 = FeatureProcessor.round_list(
                feature_data.feature_tables_data.correlated_neurons_cossim
            )
            feature_output.correlated_neurons_pearson = FeatureProcessor.round_list(
                feature_data.feature_tables_data.correlated_neurons_pearson
            )
            feature_output.correlated_features_indices = (
                feature_data.feature_tables_data.correlated_features_indices
            )
            feature_output.correlated_features_l1 = FeatureProcessor.round_list(
                feature_data.feature_tables_data.correlated_features_cossim
            )
            feature_output.correlated_features_pearson = FeatureProcessor.round_list(
                feature_data.feature_tables_data.correlated_features_pearson
            )

    @staticmethod
    def _process_feature_logits(
        feature_output: NeuronpediaDashboardFeature,
        feature_data: FeatureData,
        model: Optional[ModelType],
        vocab_dict: Dict[int, str],
        vocab_max_index: Optional[int] = None,
    ) -> None:
        """Process feature logits data and update the feature output."""
        top_logits = FeatureProcessor.round_list(
            feature_data.logits_table_data.top_logits
        )
        bottom_logits = FeatureProcessor.round_list(
            feature_data.logits_table_data.bottom_logits
        )

        feature_output.neg_str = FeatureProcessor.ensure_list(
            FeatureProcessor.to_str_tokens_safe(
                model,
                vocab_dict,
                feature_data.logits_table_data.bottom_token_ids,
                vocab_max_index,
            )
        )
        feature_output.neg_values = bottom_logits
        feature_output.pos_str = FeatureProcessor.ensure_list(
            FeatureProcessor.to_str_tokens_safe(
                model,
                vocab_dict,
                feature_data.logits_table_data.top_token_ids,
                vocab_max_index,
            )
        )
        feature_output.pos_values = top_logits

    @staticmethod
    def _process_feature_histograms(
        feature_output: NeuronpediaDashboardFeature, feature_data: FeatureData
    ) -> None:
        """Process feature histogram data and update the feature output."""
        if feature_data.acts_histogram_data.title:
            feature_output.frac_nonzero = (
                float(
                    feature_data.acts_histogram_data.title.split(" = ")[1].split("%")[0]
                )
                / 100
            )
        else:
            feature_output.frac_nonzero = 0

        freq_hist_data = feature_data.acts_histogram_data
        feature_output.freq_hist_data_bar_values = FeatureProcessor.round_list(
            freq_hist_data.bar_values
        )
        feature_output.freq_hist_data_bar_heights = FeatureProcessor.round_list(
            freq_hist_data.bar_heights
        )

        logits_hist_data = feature_data.logits_histogram_data
        feature_output.logits_hist_data_bar_heights = FeatureProcessor.round_list(
            logits_hist_data.bar_heights
        )
        feature_output.logits_hist_data_bar_values = FeatureProcessor.round_list(
            logits_hist_data.bar_values
        )

    @staticmethod
    def _process_feature_decoder_weight_dist(
        feature_output: NeuronpediaDashboardFeature,
        feature_data: FeatureData,
    ) -> None:
        """Process feature logits data and update the feature output."""
        if feature_data.decoder_weights_data:
            feature_output.decoder_weights_dist = (
                feature_data.decoder_weights_data.allocation_by_head
            )

    @staticmethod
    def _process_block_cloud(
        feature_output: NeuronpediaDashboardFeature,
        feature_data: FeatureData,
        model: Optional[ModelType],
        vocab_dict: Dict[int, str],
        vocab_max_index: Optional[int] = None,
    ) -> None:
        """
        For a block of a block-sparse featurizer (BSF): its point cloud, principal axes and their
        logits, in a form that needs neither the model nor the SAE to draw (see
        ``BlockCloudData`` for the fields). Arrays stay base64-encoded little-endian bytes; the
        context token ids become indices into ``context_strs``, the block's own vocabulary (-1
        outside the prompt). Each principal axis's logits use the feature's own field names.
        Each activation's ``point_ids`` links its tokens to the points.
        """
        cloud = feature_data.block_cloud_data
        if cloud is None:
            return
        if vocab_max_index is None:
            vocab_max_index = FeatureProcessor.vocab_max_index(model, vocab_dict)

        ids = (
            np.frombuffer(base64.b64decode(cloud.context), dtype="<i4")
            if cloud.context
            else np.zeros(0, dtype="<i4")
        )
        uniq, inv = np.unique(ids, return_inverse=True)
        valid = uniq >= 0
        context_strs = FeatureProcessor.ensure_list(
            FeatureProcessor.to_str_tokens_safe(
                model, vocab_dict, uniq[valid].tolist(), vocab_max_index
            )
        )
        index = np.full(len(uniq), -1, dtype="<i4")
        index[valid] = np.arange(int(valid.sum()), dtype="<i4")
        context = index[inv].astype("<i4")

        pc_logits = []
        for table, hist in zip(cloud.pc_logits_tables, cloud.pc_logits_histograms):
            pc_logits.append(
                {
                    "pos_str": FeatureProcessor.ensure_list(
                        FeatureProcessor.to_str_tokens_safe(
                            model, vocab_dict, table.top_token_ids, vocab_max_index
                        )
                    ),
                    "pos_values": FeatureProcessor.round_list(table.top_logits),
                    "neg_str": FeatureProcessor.ensure_list(
                        FeatureProcessor.to_str_tokens_safe(
                            model, vocab_dict, table.bottom_token_ids, vocab_max_index
                        )
                    ),
                    "neg_values": FeatureProcessor.round_list(table.bottom_logits),
                    "logits_hist_data_bar_heights": FeatureProcessor.round_list(
                        hist.bar_heights
                    ),
                    "logits_hist_data_bar_values": FeatureProcessor.round_list(
                        hist.bar_values
                    ),
                }
            )

        feature_output.block_cloud = {
            "block_size": cloud.block_size,
            "latent_indices": cloud.latent_indices,
            "n_points": cloud.n_points,
            "n_fire": cloud.n_fire,
            "coords": cloud.coords,
            "coords_dtype": cloud.coords_dtype,
            "acts": cloud.acts,
            "flags": cloud.flags,
            "rows": cloud.rows,
            "positions": cloud.positions,
            "context": base64.b64encode(context.tobytes()).decode(),
            "context_half": cloud.context_half,
            "context_strs": context_strs,
            "explained_variance_ratio": cloud.explained_variance_ratio,
            "origin": cloud.origin,
            "code_to_coords": cloud.code_to_coords,
            "pc_logits": pc_logits,
        }

    @staticmethod
    def _process_feature_activations(
        feature_output: NeuronpediaDashboardFeature,
        feature_data: FeatureData,
        model: Optional[ModelType],
        vocab_dict: Dict[int, str],
        vocab_max_index: Optional[int] = None,
    ) -> None:
        """Process feature activations data and update the feature output."""
        if vocab_max_index is None:
            vocab_max_index = FeatureProcessor.vocab_max_index(model, vocab_dict)
        activations = []
        for sequence_group in feature_data.sequence_data.seq_group_data:
            bin_min, bin_max, bin_contains = (
                NeuronpediaConverter._parse_sequence_group_title(sequence_group.title)
            )

            for sequence in sequence_group.seq_data:
                if (
                    sequence.top_token_ids is not None
                    and sequence.bottom_token_ids is not None
                    and sequence.top_logits is not None
                    and sequence.bottom_logits is not None
                ):
                    activation = NeuronpediaConverter._create_activation(
                        sequence,
                        bin_min,
                        bin_max,
                        bin_contains,
                        feature_data,
                        model,
                        vocab_dict,
                        feature_output.feature_index,
                        vocab_max_index=vocab_max_index,
                    )
                    activations.append(activation)

        feature_output.activations = activations

    @staticmethod
    def _parse_sequence_group_title(title: str) -> tuple[float, float, float]:
        """Parse the sequence group title to extract bin information."""
        bin_min, bin_max, bin_contains = 0, 0, 0
        if "TOP ACTIVATIONS" in title:
            bin_min, bin_max, bin_contains = -1, 99, -1
            try:
                bin_max = float(title.split(" = ")[-1])
            except ValueError:
                print(f"Error parsing top activations: {title}")
        elif "INTERVAL" in title:
            try:
                split = title.split("<br>")
                first_split = split[0].split(" ")
                bin_min = float(first_split[1])
                bin_max = float(first_split[-1])
                second_split = split[1].split(" ")
                bin_contains = float(second_split[-1].rstrip("%")) / 100
            except ValueError:
                print(f"Error parsing interval: {title}")
        return bin_min, bin_max, bin_contains

    @staticmethod
    def _create_activation(
        sequence: Any,
        bin_min: float,
        bin_max: float,
        bin_contains: float,
        feature_data: FeatureData,
        model: Optional[ModelType],
        vocab_dict: Dict[int, str],
        feature_index: int,
        activation_thresholds: Optional[dict[int, float | int]] = None,
        vocab_max_index: Optional[int] = None,
    ) -> NeuronpediaDashboardActivation:
        """Create a NeuronpediaDashboardActivation object from sequence data."""
        activation = NeuronpediaDashboardActivation()
        activation.bin_min = bin_min
        activation.bin_max = bin_max
        activation.bin_contains = bin_contains

        if feature_data.dfa_data is not None:
            if sequence.original_index in feature_data.dfa_data:
                dfa_data = feature_data.dfa_data[sequence.original_index]
                # Round DFA values to three decimal points
                activation.dfa_values = [
                    round(v, 3) for v in dfa_data["dfaValues"][sequence.window_start :]
                ]  # Skip the BOS token unless the window keeps its first token
                activation.dfa_maxValue = round(
                    max(activation.dfa_values), 3
                )  # Recalculate max to skip BOS token
                activation.dfa_targetIndex = (
                    dfa_data["dfaTargetIndex"] - sequence.window_start
                )  # Adjust for a skipped BOS token
            else:
                # print(
                #     f"Warning: DFA data not found for sequence index {sequence.original_index}"
                # )
                activation.dfa_values = []
                activation.dfa_maxValue = 0
                activation.dfa_targetIndex = -1

        if vocab_max_index is None:
            vocab_max_index = FeatureProcessor.vocab_max_index(model, vocab_dict)
        activation.tokens = [
            OUT_OF_RANGE_TOKEN if token_id > vocab_max_index else vocab_dict[token_id]
            for token_id in sequence.token_ids
        ]
        activation.values = FeatureProcessor.round_list(sequence.feat_acts)
        if activation_thresholds is not None:
            threshold = activation_thresholds[feature_index]
            activation.values = [
                v if v >= threshold else 0.0 for v in activation.values
            ]

        activation.qualifying_token_index = (
            sequence.qualifying_token_index - sequence.window_start
        )
        if feature_data.block_cloud_data is not None:
            activation.point_ids = list(sequence.point_ids) or [-1] * len(
                sequence.token_ids
            )

        return activation

    @staticmethod
    def _create_batch_data(
        np_cfg: RunnerConfigType,
        features_outputs: List[NeuronpediaDashboardFeature],
    ) -> NeuronpediaDashboardBatch:
        """Create a NeuronpediaDashboardBatch object from processed features."""
        batch_data = NeuronpediaDashboardBatch()

        if isinstance(np_cfg, NeuronpediaRunnerConfig):
            # Handle SAE case
            if np_cfg.model_id is not None and np_cfg.layer is not None:
                batch_data.model_id = np_cfg.model_id
                batch_data.layer = np_cfg.layer
            batch_data.sae_set = (
                np_cfg.sae_set if not np_cfg.np_set_name else np_cfg.np_set_name
            )
            if np_cfg.np_sae_id_suffix is not None:
                batch_data.sae_id_suffix = np_cfg.np_sae_id_suffix
        elif isinstance(np_cfg, NeuronpediaNeuronRunnerConfig):
            if np_cfg.model_id is not None and np_cfg.layer is not None:
                batch_data.model_id = np_cfg.model_id
                batch_data.layer = np_cfg.layer
            batch_data.sae_set = np_cfg.np_set_name or "neurons"
        else:
            # Handle Vector case
            if np_cfg.model_id is not None and np_cfg.layer is not None:
                batch_data.model_id = np_cfg.model_id
                batch_data.layer = np_cfg.layer
            # For vectors, we'll use the vector names if provided, otherwise a default name
            vector_set_name = (
                f"vector_set_{','.join(np_cfg.vector_names)}"
                if np_cfg.vector_names
                else "vector_set"
            )
            batch_data.sae_set = vector_set_name
            # No sae_id_suffix needed for vectors

        batch_data.features = features_outputs
        return batch_data
