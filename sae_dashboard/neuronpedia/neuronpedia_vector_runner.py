"""
Generate Neuronpedia ``batch-*.json`` dashboards for a ``VectorSet``.

A vector's activation is its dot product with the model's activation at the VectorSet's hook,
which can be any TransformerLens hook whose width matches the vectors (see
``sae_dashboard.vector_set``). Supports activation thresholds, chat-template prefixes and DFA
(``attn.hook_z`` only).

CLI::

    python -m sae_dashboard.neuronpedia.neuronpedia_vector_runner \\
        --vector-set-path vectors.json --dataset-path monology/pile-uncopyrighted \\
        --output-dir out/ [--hook-point blocks.5.mlp.hook_post] [--use-dfa]

    # vectors from a tensor file (.pt, .safetensors or .npy, [n_vectors, d_in]):
    python -m sae_dashboard.neuronpedia.neuronpedia_vector_runner \\
        --vectors-path vectors.pt --model-name gemma-2-2b --hook-point blocks.12.hook_resid_post \\
        --dataset-path monology/pile-uncopyrighted --output-dir out/

With ``--output-neuronpedia-exports`` (and the ``--neuronpedia-*`` release flags) the batch
files are also converted to Neuronpedia's export layout, as ``neuronpedia-runner`` does for SAEs.
"""

import argparse
import gc
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import wandb
import wandb.sdk
from transformer_lens import HookedTransformer

from sae_dashboard.hook_directions import expected_hook_width, hook_layer
from sae_dashboard.neuronpedia.dashboard_runner_utils import (
    DEFAULT_FALLBACK_DEVICE,
    OUT_OF_RANGE_TOKEN,
    RUN_SETTINGS_FILE,
    add_prefix_suffix_to_tokens,
    build_vocab_dict,
    dashboard_layout,
    generate_unique_tokens,
    load_or_generate_tokens,
    make_output_dir,
    make_token_store,
    resolve_devices,
    special_token_ids,
    write_run_settings,
)
from sae_dashboard.neuronpedia.neuronpedia_converter import NeuronpediaConverter
from sae_dashboard.neuronpedia.neuronpedia_export import (
    NeuronpediaExportConfig,
    add_export_args,
    default_exports_dir,
    derive_hook_point_from_hook_name,
    export_args,
    export_neuronpedia_dashboards,
    missing_export_fields,
    resolve_creator_id,
)
from sae_dashboard.neuronpedia.neuronpedia_runner import (
    HTML_ANOMALIES,
    model_dims_from_config,
)
from sae_dashboard.neuronpedia.neuronpedia_runner_config import (
    NeuronpediaVectorRunnerConfig,
)
from sae_dashboard.utils_fns import has_duplicate_rows
from sae_dashboard.vector_set import VectorSet
from sae_dashboard.vector_vis_data import VectorVisConfig
from sae_dashboard.vector_vis_runner import VectorVisRunner

# set TOKENIZERS_PARALLELISM to false to avoid warnings
os.environ["TOKENIZERS_PARALLELISM"] = "false"

__all__ = [
    "HTML_ANOMALIES",
    "OUT_OF_RANGE_TOKEN",
    "RUN_SETTINGS_FILE",
    "NeuronpediaVectorRunner",
    "NeuronpediaVectorRunnerConfig",
    "VectorSet",
    "main",
]

_DTYPES = {
    "float16": torch.float16,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}


class NeuronpediaVectorRunner:
    def __init__(
        self,
        vector_set: VectorSet,
        cfg: NeuronpediaVectorRunnerConfig,
    ):
        self.cfg = cfg
        self.vector_set = vector_set
        self.prepend_tokens_length: Optional[int] = None
        if cfg.output_neuronpedia_exports:
            self._check_export_cfg()

        self._setup_devices()
        self._configure_dtypes()
        self._print_configuration()

        self.model_id = self.vector_set.cfg.model_name
        self.cfg.model_id = self.model_id
        self.layer = self.vector_set.cfg.hook_layer
        self.cfg.layer = self.layer
        self.model = self._load_model()
        self._validate_hook()

        self.activations_store = make_token_store(
            model=self.model,
            dataset_path=self.cfg.huggingface_dataset_path,
            hook_name=self.vector_set.cfg.hook_name,
            hook_head_index=self.vector_set.hook_head_index,
            d_in=self.vector_set.cfg.d_in,
            context_size=self.cfg.n_tokens_in_prompt,
            prepend_bos=self.cfg.prepend_bos,
            device=self.cfg.activation_store_device or "cpu",
            dtype=self.cfg.vector_dtype,
        )
        self.cached_activations_dir = (
            Path(
                f"./cached_activations/{self.model_id}_{self.vector_set.cfg.hook_name}_{self.cfg.n_prompts_total}prompts"
            )
            if self.cfg.cache_activations
            else None
        )

        if not os.path.exists(cfg.outputs_dir):
            os.makedirs(cfg.outputs_dir)
        self.cfg.outputs_dir = self.create_output_directory()

        self.vocab_dict = self.get_vocab_dict()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------
    def _setup_devices(self) -> None:
        devices = resolve_devices(
            self.cfg.vector_device,
            self.cfg.model_device,
            self.cfg.model_n_devices,
            self.cfg.activation_store_device,
        )
        self.cfg.vector_device = devices.encoder
        self.cfg.model_device = devices.model
        self.cfg.model_n_devices = devices.model_n_devices
        self.cfg.activation_store_device = devices.activation_store
        print(f"Device Count: {devices.device_count}")

    def _configure_dtypes(self) -> None:
        if self.cfg.vector_dtype == "":
            print("Using default vector dtype: float32")
            self.cfg.vector_dtype = "float32"
        else:
            print(f"Using specified vector dtype: {self.cfg.vector_dtype}")
        if self.cfg.vector_dtype not in _DTYPES:
            raise ValueError(
                f"Unsupported dtype: {self.cfg.vector_dtype}, we support float16, float32, bfloat16"
            )
        self.vector_set.to(
            device=self.cfg.vector_device, dtype=_DTYPES[self.cfg.vector_dtype]
        )
        if self.cfg.model_dtype == "":
            self.cfg.model_dtype = "float32"

    def _print_configuration(self) -> None:
        print(f"Vector Device: {self.cfg.vector_device}")
        print(f"Model Device: {self.cfg.model_device}")
        print(f"Model Num Devices: {self.cfg.model_n_devices}")
        print(f"Activation Store Device: {self.cfg.activation_store_device}")
        print(f"Dataset Path: {self.cfg.huggingface_dataset_path}")
        print(f"Forward Pass size: {self.cfg.n_tokens_in_prompt}")
        n_tokens_total = self.cfg.n_prompts_total * self.cfg.n_tokens_in_prompt
        print(f"Total number of tokens: {n_tokens_total}")
        print(f"Total number of contexts (prompts): {self.cfg.n_prompts_total}")
        print(f"Vector DType: {self.cfg.vector_dtype}")
        print(f"Model DType: {self.cfg.model_dtype}")

    def _load_model(self) -> HookedTransformer:
        from_pretrained_kwargs = dict(self.vector_set.cfg.model_from_pretrained_kwargs)
        if from_pretrained_kwargs:
            print(
                f"Model from_pretrained_kwargs (from VectorSet): {from_pretrained_kwargs}"
            )
        else:
            print("VectorSet has no model_from_pretrained_kwargs: standard loading")
        return HookedTransformer.from_pretrained(
            model_name=self.model_id,
            device=self.cfg.model_device,
            n_devices=self.cfg.model_n_devices or 1,
            **from_pretrained_kwargs,
            dtype=self.cfg.model_dtype,
        )

    def _validate_hook(self) -> None:
        hook_name = self.vector_set.cfg.hook_name
        if hook_name not in self.model.hook_dict:
            raise ValueError(f"Hook {hook_name!r} not found in model {self.model_id}")
        layer = hook_layer(hook_name)
        if layer is not None and layer != self.vector_set.cfg.hook_layer:
            raise ValueError(
                f"hook_layer={self.vector_set.cfg.hook_layer} doesn't match hook {hook_name!r}"
            )
        width = expected_hook_width(hook_name, self.model)
        if width is not None and width != self.vector_set.cfg.d_in:
            raise ValueError(
                f"Vectors have d_in={self.vector_set.cfg.d_in}, but hook {hook_name!r} has "
                f"width {width}. The activation is the dot product with the activation at the "
                "hook, so they must match."
            )
        if self.cfg.use_dfa and not hook_name.endswith("hook_z"):
            raise ValueError(f"DFA is only supported for hook_z, got {hook_name!r}")

    def _check_export_cfg(self) -> None:
        """Fail before generating anything if the export is missing metadata."""
        cfg = self.cfg
        if not cfg.neuronpedia_model_name:
            cfg.neuronpedia_model_name = self.vector_set.cfg.model_name
        missing = missing_export_fields(cfg)
        if missing:
            raise ValueError(
                "--output-neuronpedia-exports requires all of: "
                + ", ".join(f"--{name.replace('_', '-')}" for name in missing)
            )
        if not cfg.include_original_vectors_in_output:
            # Neuronpedia steers with each feature's vector, so the export needs them.
            print("Neuronpedia export: including each vector in the batch files")
            cfg.include_original_vectors_in_output = True

    def export(self) -> str:
        """Convert the batch files to the Neuronpedia export layout; returns its folder."""
        cfg = self.cfg
        assert cfg.np_set_name is not None
        assert cfg.neuronpedia_creator_name is not None
        assert cfg.neuronpedia_release_id is not None
        assert cfg.neuronpedia_release_title is not None
        assert cfg.neuronpedia_release_url is not None
        assert cfg.neuronpedia_source_set_description is not None
        assert cfg.neuronpedia_model_name is not None
        print(
            "\n========== Converting batch outputs to Neuronpedia exports ==========\n"
        )
        return export_neuronpedia_dashboards(
            NeuronpediaExportConfig(
                saedashboard_output_dir=cfg.outputs_dir,
                exports_dir=cfg.neuronpedia_exports_dir
                or default_exports_dir(cfg.outputs_dir),
                creator_name=cfg.neuronpedia_creator_name,
                creator_id=resolve_creator_id(cfg.neuronpedia_creator_id),
                release_id=cfg.neuronpedia_release_id,
                release_title=cfg.neuronpedia_release_title,
                url=cfg.neuronpedia_release_url,
                model_name=cfg.neuronpedia_model_name,
                neuronpedia_source_set_id=cfg.np_set_name,
                neuronpedia_source_set_description=cfg.neuronpedia_source_set_description,
                hf_weights_repo_id=cfg.neuronpedia_hf_weights_repo_id or "",
                hf_weights_path=cfg.neuronpedia_hf_weights_path or "",
                hook_point=derive_hook_point_from_hook_name(
                    self.vector_set.cfg.hook_name
                ),
                layer_num=self.vector_set.cfg.hook_layer,
                prompts_huggingface_dataset_path=cfg.huggingface_dataset_path,
                n_prompts_total=cfg.n_prompts_total,
                n_tokens_in_prompt=cfg.n_tokens_in_prompt,
                zero_out_bos_token=cfg.neuronpedia_zero_out_bos_token,
                model_fields={
                    **model_dims_from_config(getattr(self, "model", None)),
                    **(cfg.neuronpedia_model_fields or {}),
                },
            )
        )

    def create_output_directory(self) -> str:
        """Creates ``{outputs_dir}/{model}_{hook}`` for the batch files."""
        return make_output_dir(
            self.cfg.outputs_dir, f"{self.model_id}_{self.vector_set.cfg.hook_name}"
        )

    # ------------------------------------------------------------------
    # Tokens & vocab
    # ------------------------------------------------------------------
    def _chat_template_tokens(self) -> Optional[torch.Tensor]:
        if self.cfg.prepend_chat_template_text is None or self.model.tokenizer is None:
            return None
        print(f"Prepending chat template text: {self.cfg.prepend_chat_template_text}")
        prepend_tokens = torch.tensor(
            self.model.tokenizer(
                self.cfg.prepend_chat_template_text, add_special_tokens=False
            ).input_ids
        )
        self.prepend_tokens_length = int(prepend_tokens.shape[0])
        return prepend_tokens

    def generate_tokens(self, n_prompts: int = 4096 * 6) -> torch.Tensor:
        return generate_unique_tokens(
            self.activations_store,
            n_prompts,
            shuffle=self.cfg.shuffle_tokens,
            prepend_tokens=self._chat_template_tokens(),
            replace_first_token=self.cfg.prepend_bos,
        )

    def get_tokens(self) -> torch.Tensor:
        tokens_file = f"{self.cfg.outputs_dir}/tokens_{self.cfg.n_prompts_total}.pt"
        tokens = load_or_generate_tokens(
            tokens_file, lambda: self.generate_tokens(self.cfg.n_prompts_total)
        )
        if self.prepend_tokens_length is None:
            # Tokens were loaded from disk: still record the template length.
            self._chat_template_tokens()
        if has_duplicate_rows(tokens):
            raise ValueError("Duplicate rows in tokens")
        return add_prefix_suffix_to_tokens(
            tokens, self.model.tokenizer, self.cfg.prefix_str, self.cfg.suffix_str
        )

    def get_vocab_dict(self) -> Dict[int, str]:
        return build_vocab_dict(self.model.tokenizer, self.model.cfg.d_vocab)

    def get_feature_batches(self) -> list[list[int]]:
        n_vectors = self.vector_set.cfg.d_vectors
        n_subarrays = int(np.ceil(n_vectors / self.cfg.n_vectors_at_a_time))
        batches = np.array_split(list(range(n_vectors)), n_subarrays)
        return [x.tolist() for x in batches]

    # ------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------
    def _ignore_positions(self) -> list[int]:
        positions = list(self.cfg.ignore_positions or [])
        if self.prepend_tokens_length is not None:
            positions.extend(
                p for p in range(self.prepend_tokens_length) if p not in positions
            )
        return positions

    def _vis_config(self, vector_indices: list[int]) -> VectorVisConfig:
        return VectorVisConfig(
            hook_point=self.vector_set.cfg.hook_name,
            vector_indices=vector_indices,
            minibatch_size_features=self.cfg.n_vectors_at_a_time,
            minibatch_size_tokens=self.cfg.n_prompts_in_forward_pass,
            quantile_feature_batch_size=self.cfg.quantile_vector_batch_size,
            verbose=True,
            device=self.cfg.vector_device or DEFAULT_FALLBACK_DEVICE,
            feature_centric_layout=dashboard_layout(
                self.cfg.n_quantiles,
                self.cfg.top_acts_group_size,
                self.cfg.quantile_group_size,
            ),
            perform_ablation_experiments=False,
            dtype=self.cfg.vector_dtype,
            cache_dir=self.cached_activations_dir,
            ignore_tokens=special_token_ids(self.model.tokenizer),
            ignore_positions=self._ignore_positions(),
            ignore_thresholds=self.cfg.activation_thresholds,
            use_dfa=self.cfg.use_dfa,
            compute_neuron_correlations=self.cfg.compute_neuron_correlations,
        )

    def _run_batch(
        self, batch_idx: int, vector_indices: list[int], tokens: torch.Tensor
    ):
        output_file = f"{self.cfg.outputs_dir}/batch-{batch_idx}.json"
        if os.path.isfile(output_file):
            print(
                f"\n++++++++++ Skipping Batch #{batch_idx} output. File exists: {output_file} ++++++++++\n"
            )
            return
        print(f"========== Running Batch #{batch_idx} ==========")

        vector_data = VectorVisRunner(self._vis_config(vector_indices)).run(
            encoder=self.vector_set, model=self.model, tokens=tokens
        )
        json_object = NeuronpediaConverter.convert_to_np_json(
            self.model,
            vector_data,
            self.cfg,
            self.vocab_dict,
            (
                self.vector_set.vectors
                if self.cfg.include_original_vectors_in_output
                else None
            ),
        )
        with open(output_file, "w") as f:
            f.write(json_object)
        print(
            f"\n========== Completed Batch #{batch_idx} output: {output_file} ==========\n"
        )
        if self.cfg.use_wandb:
            wandb.log({"batch": batch_idx}, step=batch_idx)

        del vector_data
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def run(self) -> None:
        write_run_settings(self.cfg.outputs_dir, self.cfg.__dict__)

        if self.cfg.use_wandb:
            current_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            wandb.init(
                project="vector-dashboard-generation",
                name=f"{self.model_id}_{self.vector_set.cfg.hook_name}_{current_time}",
                save_code=True,
                mode="online",
                config=self.cfg.__dict__,
            )

        self.n_features = self.vector_set.cfg.d_vectors
        feature_batches = self.get_feature_batches()
        if self.cfg.start_batch >= len(feature_batches):
            print(
                f"Start batch {self.cfg.start_batch} is greater than number of batches {len(feature_batches)}, exiting"
            )
            return

        tokens = self.get_tokens()
        del self.activations_store

        with torch.no_grad():
            for batch_idx, vector_indices in enumerate(feature_batches):
                if batch_idx < self.cfg.start_batch:
                    continue
                if self.cfg.end_batch is not None and batch_idx > self.cfg.end_batch:
                    continue
                self._run_batch(batch_idx, vector_indices, tokens)

        if self.cfg.use_wandb:
            wandb.sdk.finish()

        if self.cfg.output_neuronpedia_exports:
            self.export()


def main():
    parser = argparse.ArgumentParser(
        description="Run Neuronpedia vector feature generation"
    )
    parser.add_argument("--output-dir", required=True, help="Output directory")
    parser.add_argument(
        "--vector-names", nargs="+", help="Optional names for each vector"
    )
    parser.add_argument(
        "--dataset-path", required=True, help="HuggingFace dataset path"
    )
    parser.add_argument(
        "--vector-set-path", help="A VectorSet JSON file (saved with VectorSet.save)"
    )
    parser.add_argument(
        "--vectors-path",
        help="Instead of --vector-set-path: a tensor file of vectors [n_vectors, d_in] "
        "(.pt, .safetensors or .npy). Needs --model-name and --hook-point.",
    )
    parser.add_argument(
        "--model-name", help="TransformerLens model name, with --vectors-path"
    )
    parser.add_argument(
        "--activation-thresholds-path",
        help="JSON file mapping a vector index to the activation it must pass to count",
    )
    parser.add_argument(
        "--np-set-name", help="Neuronpedia source set id, for the export"
    )
    parser.add_argument(
        "--hook-point",
        default=None,
        help="Override the VectorSet's hook, e.g. blocks.5.mlp.hook_post or "
        "blocks.5.attn.hook_z. Any TransformerLens hook whose width matches the vectors.",
    )

    # Token generation parameters
    parser.add_argument(
        "--n-prompts", type=int, default=24576, help="Total number of prompts"
    )
    parser.add_argument(
        "--n-tokens-in-prompt",
        type=int,
        default=128,
        help="Number of tokens in each prompt",
    )
    parser.add_argument(
        "--n-prompts-in-forward-pass",
        type=int,
        default=32,
        help="Number of prompts to process in each forward pass",
    )
    parser.add_argument(
        "--no-prepend-bos",
        action="store_false",
        dest="prepend_bos",
        help="Don't prepend BOS token to sequences",
    )
    parser.add_argument(
        "--prepend-chat-template-text",
        type=str,
        default=None,
        help="Text prepended to every prompt (replacing its BOS), e.g. a chat template. "
        "Its positions are ignored when picking top activations.",
    )

    # Batching parameters
    parser.add_argument(
        "--n-vectors-at-a-time",
        type=int,
        default=128,
        help="Number of vectors to process at once",
    )
    parser.add_argument(
        "--quantile-vector-batch-size",
        type=int,
        default=64,
        help="Batch size for quantile calculations",
    )
    parser.add_argument(
        "--start-batch", type=int, default=0, help="Starting batch number"
    )
    parser.add_argument(
        "--end-batch", type=int, default=None, help="Ending batch number"
    )

    # Device and dtype settings
    parser.add_argument(
        "--model-dtype", default="", help="Data type for model computations"
    )
    parser.add_argument(
        "--vector-dtype", default="", help="Data type for vector computations"
    )
    parser.add_argument("--activation-store-device", help="Device for activation store")
    parser.add_argument("--model-device", help="Device for model")
    parser.add_argument("--vector-device", help="Device for vector operations")
    parser.add_argument(
        "--model-n-devices", type=int, help="Number of devices for model"
    )

    # Quantile parameters
    parser.add_argument(
        "--n-quantiles", type=int, default=5, help="Number of quantiles"
    )
    parser.add_argument(
        "--top-acts-group-size",
        type=int,
        default=30,
        help="Group size for top activations",
    )
    parser.add_argument(
        "--quantile-group-size", type=int, default=5, help="Group size for quantiles"
    )

    # Additional settings
    parser.add_argument(
        "--use-dfa", action="store_true", help="Compute DFA (attn.hook_z only)"
    )
    parser.add_argument(
        "--no-neuron-correlations",
        action="store_false",
        dest="compute_neuron_correlations",
        help="Skip the correlated-neurons table (saves memory on wide hooks)",
    )
    parser.add_argument(
        "--no-cache-activations",
        action="store_false",
        dest="cache_activations",
        help="Don't cache model activations on disk between vector batches",
    )
    parser.add_argument(
        "--include-original-vectors",
        action="store_true",
        help="Include each vector's values in the output",
    )
    parser.add_argument(
        "--use-wandb", action="store_true", help="Use Weights & Biases for logging"
    )
    parser.add_argument(
        "--no-shuffle-tokens",
        action="store_false",
        dest="shuffle_tokens",
        help="Don't shuffle tokens",
    )
    parser.add_argument(
        "--prefix-str",
        type=str,
        default=None,
        help="Optional string to prepend to each prompt. Example: --prefix-str '<|im_start|>user\n'",
    )
    parser.add_argument(
        "--ignore-positions",
        type=int,
        nargs="+",
        help="Positions to ignore in sequences",
    )
    add_export_args(
        parser,
        repo_help="HuggingFace repo the vectors came from, for the Source row.",
        path_help="Path of the vectors file in that repo, for the Source row.",
    )

    args = parser.parse_args()
    if bool(args.vector_set_path) == bool(args.vectors_path):
        parser.error("give one of --vector-set-path and --vectors-path")
    if args.vectors_path and not (args.model_name and args.hook_point):
        parser.error("--vectors-path needs --model-name and --hook-point")
    thresholds = None
    if args.activation_thresholds_path:
        with open(args.activation_thresholds_path) as f:
            thresholds = {int(k): v for k, v in json.load(f).items()}

    cfg = NeuronpediaVectorRunnerConfig(
        outputs_dir=args.output_dir,
        vector_names=args.vector_names,
        n_prompts_total=args.n_prompts,
        n_tokens_in_prompt=args.n_tokens_in_prompt,
        n_prompts_in_forward_pass=args.n_prompts_in_forward_pass,
        prepend_bos=args.prepend_bos,
        prepend_chat_template_text=args.prepend_chat_template_text,
        n_vectors_at_a_time=args.n_vectors_at_a_time,
        quantile_vector_batch_size=args.quantile_vector_batch_size,
        start_batch=args.start_batch,
        end_batch=args.end_batch,
        use_dfa=args.use_dfa,
        include_original_vectors_in_output=args.include_original_vectors,
        compute_neuron_correlations=args.compute_neuron_correlations,
        cache_activations=args.cache_activations,
        n_quantiles=args.n_quantiles,
        top_acts_group_size=args.top_acts_group_size,
        quantile_group_size=args.quantile_group_size,
        model_dtype=args.model_dtype,
        vector_dtype=args.vector_dtype,
        activation_store_device=args.activation_store_device,
        model_device=args.model_device,
        vector_device=args.vector_device,
        model_n_devices=args.model_n_devices,
        huggingface_dataset_path=args.dataset_path,
        use_wandb=args.use_wandb,
        shuffle_tokens=args.shuffle_tokens,
        prefix_str=args.prefix_str,
        ignore_positions=args.ignore_positions,
        activation_thresholds=thresholds,
        np_set_name=args.np_set_name,
        **export_args(args),
    )

    if args.vectors_path:
        layer = hook_layer(args.hook_point)
        vector_set = VectorSet.from_tensor_file(
            args.vectors_path,
            hook_point=args.hook_point,
            hook_layer=layer if layer is not None else 0,
            model_name=args.model_name,
            names=args.vector_names,
        )
    else:
        vector_set = VectorSet.load(args.vector_set_path)
        if args.hook_point is not None:
            vector_set = retarget_vector_set(vector_set, args.hook_point)
    runner = NeuronpediaVectorRunner(vector_set=vector_set, cfg=cfg)
    runner.run()


def retarget_vector_set(vector_set: VectorSet, hook_point: str) -> VectorSet:
    """A copy of ``vector_set`` reading from ``hook_point`` (layer taken from the hook name)."""
    layer = hook_layer(hook_point)
    c = vector_set.cfg
    return VectorSet(
        vectors=vector_set.vectors,
        names=vector_set.names,
        hook_point=hook_point,
        hook_layer=layer if layer is not None else c.hook_layer,
        hook_head_index=c.hook_head_index,
        prepend_bos=c.prepend_bos,
        device=c.device,
        dtype=c.dtype,
        dataset_path=c.dataset_path,
        context_size=c.context_size,
        model_name=c.model_name,
        model_from_pretrained_kwargs=c.model_from_pretrained_kwargs,
    )


if __name__ == "__main__":
    main()
