"""
Generate Neuronpedia ``batch-*.json`` dashboards for model neurons (``NeuronSet``).

Each neuron is one index of a hook's activation, by default ``blocks.{L}.mlp.hook_post`` (for
gated MLPs that is ``act_fn(gate) * up``). The output uses the same format as SAE and vector
dashboards, with the feature index equal to the neuron index in the layer, written to
``{outputs_dir}/{model}_{hook}[_neg]/batch-{i}.json`` (one directory per layer).

Python API (any model)::

    runner = NeuronpediaNeuronRunner(cfg)                        # loads cfg.model_name with TL
    runner = NeuronpediaNeuronRunner(cfg, model=hooked_transformer)
    runner = NeuronpediaNeuronRunner(                           # any other model
        cfg,
        wrapper_factory=lambda hook_name: MyWrapper(..., hook_name),
        tokenizer=tokenizer,
        tokens=tokens,                                          # or cfg.tokens_path
    )
    runner.run()

``wrapper_factory(hook_name)`` must return an object with ``forward(tokens,
return_logits=False) -> {hook_name: acts[batch, seq, n]}`` and
``activation_config.primary_hook_point == hook_name`` (e.g. ``TransformerLensWrapper``,
``HuggingFaceModelWrapper`` or a looped-model wrapper). ``W_U`` and ``W_out`` (indexed by layer)
are optional: without them the dashboards have empty logit lists. ``cfg.layers`` is required
when the model isn't a HookedTransformer.

CLI::

    python -m sae_dashboard.neuronpedia.neuronpedia_neuron_runner --model gpt2 \\
        --dataset-path monology/pile-uncopyrighted --output-dir out/ \\
        --layers 0-3 --neuron-start 0 --neuron-end 256 [--activation-sign negative]
"""

import argparse
import gc
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import torch
from transformer_lens import HookedTransformer

from sae_dashboard.dashboard_encoder import ActivationModel
from sae_dashboard.neuron_set import DEFAULT_NEURON_HOOK_TEMPLATE, NeuronSet
from sae_dashboard.neuronpedia.dashboard_runner_utils import (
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
from sae_dashboard.neuronpedia.neuronpedia_runner_config import (
    NeuronpediaNeuronRunnerConfig,
)
from sae_dashboard.transformer_lens_wrapper import (
    ActivationConfig,
    TransformerLensWrapper,
)
from sae_dashboard.utils_fns import has_duplicate_rows
from sae_dashboard.vector_vis_data import VectorVisConfig
from sae_dashboard.vector_vis_runner import VectorVisRunner

os.environ["TOKENIZERS_PARALLELISM"] = "false"

WrapperFactory = Callable[[str], ActivationModel]


def parse_int_ranges(spec: str) -> List[int]:
    """Parse ``"0-3,5,7-8"`` into ``[0, 1, 2, 3, 5, 7, 8]`` (ranges are inclusive)."""
    out: List[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return out


class NeuronpediaNeuronRunner:
    def __init__(
        self,
        cfg: NeuronpediaNeuronRunnerConfig,
        model: Optional[HookedTransformer] = None,
        wrapper_factory: Optional[WrapperFactory] = None,
        tokenizer: Any = None,
        tokens: Optional[torch.Tensor] = None,
    ):
        if cfg.activation_sign not in (1, -1):
            raise ValueError(
                f"activation_sign must be 1 or -1, got {cfg.activation_sign}"
            )
        self.cfg = cfg
        devices = resolve_devices(
            cfg.neuron_device,
            cfg.model_device,
            cfg.model_n_devices,
            cfg.activation_store_device,
        )
        cfg.neuron_device = devices.encoder
        cfg.model_device = devices.model
        cfg.model_n_devices = devices.model_n_devices
        cfg.activation_store_device = devices.activation_store

        if wrapper_factory is None and model is None:
            if not cfg.model_name:
                raise ValueError("Pass model / wrapper_factory, or set cfg.model_name")
            model = HookedTransformer.from_pretrained(
                cfg.model_name,
                device=cfg.model_device,
                n_devices=cfg.model_n_devices or 1,
                dtype=cfg.model_dtype,
                **(cfg.model_from_pretrained_kwargs or {}),
            )
        self.model = model
        self.wrapper_factory: WrapperFactory = wrapper_factory or self._tl_wrapper
        self.tokenizer: Any = tokenizer or getattr(model, "tokenizer", None)
        if self.tokenizer is None:
            raise ValueError("A tokenizer is required (pass tokenizer=...)")
        self.model_id = cfg.model_name or getattr(
            getattr(model, "cfg", None), "model_name", "model"
        )
        self.cfg.model_id = self.model_id
        self.layers = self._resolve_layers()
        self._tokens = tokens
        self.prepend_tokens_length: Optional[int] = None
        os.makedirs(cfg.outputs_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Setup helpers
    # ------------------------------------------------------------------
    def _tl_wrapper(self, hook_name: str) -> ActivationModel:
        if self.model is None:
            raise ValueError("No HookedTransformer to wrap")
        return TransformerLensWrapper(
            self.model,  # type: ignore[arg-type]
            ActivationConfig(primary_hook_point=hook_name, auxiliary_hook_points=[]),
        )

    def _resolve_layers(self) -> List[int]:
        if self.cfg.layers is not None:
            return list(self.cfg.layers)
        n_layers = getattr(getattr(self.model, "cfg", None), "n_layers", None)
        if n_layers is None:
            raise ValueError(
                "cfg.layers is required when the model isn't TransformerLens"
            )
        return list(range(n_layers))

    def hook_name(self, layer: int) -> str:
        return self.cfg.hook_template.format(layer=layer)

    def output_subdir(self, layer: int) -> str:
        """``{model}_{hook}[_neg]``; an org prefix ("meta-llama/") is dropped from the name."""
        suffix = "_neg" if self.cfg.activation_sign == -1 else ""
        model = self.model_id.split("/")[-1]
        return f"{model}_{self.hook_name(layer)}{suffix}"

    def _vocab_size(self, wrapper: ActivationModel) -> int:
        W_U = getattr(wrapper, "W_U", None)
        if W_U is not None:
            return int(W_U.shape[1])
        return len(self.tokenizer)

    # ------------------------------------------------------------------
    # Tokens
    # ------------------------------------------------------------------
    def _chat_template_tokens(self) -> Optional[torch.Tensor]:
        if self.cfg.prepend_chat_template_text is None:
            return None
        ids = self.tokenizer(
            self.cfg.prepend_chat_template_text, add_special_tokens=False
        ).input_ids
        self.prepend_tokens_length = len(ids)
        return torch.tensor(ids)

    def _generate_tokens(self) -> torch.Tensor:
        if self.model is None:
            raise ValueError(
                "Generating prompts needs a HookedTransformer; pass tokens= or cfg.tokens_path"
            )
        layer = self.layers[0]
        hook = self.hook_name(layer)
        store = make_token_store(
            model=self.model,
            dataset_path=self.cfg.huggingface_dataset_path,
            hook_name=hook,
            d_in=1,  # unused: the store only provides tokens
            context_size=self.cfg.n_tokens_in_prompt,
            prepend_bos=self.cfg.prepend_bos,
            device=self.cfg.activation_store_device or "cpu",
            dtype="float32",
        )
        return generate_unique_tokens(
            store,
            self.cfg.n_prompts_total,
            shuffle=self.cfg.shuffle_tokens,
            prepend_tokens=self._chat_template_tokens(),
            replace_first_token=self.cfg.prepend_bos,
        )

    def get_tokens(self) -> torch.Tensor:
        if self._tokens is not None:
            tokens = self._tokens
        else:
            tokens = load_or_generate_tokens(
                os.path.join(
                    self.cfg.outputs_dir, f"tokens_{self.cfg.n_prompts_total}.pt"
                ),
                self._generate_tokens,
                tokens_path=self.cfg.tokens_path,
                expected_shape=(self.cfg.n_prompts_total, self.cfg.n_tokens_in_prompt),
            )
        if self.prepend_tokens_length is None:
            self._chat_template_tokens()
        if has_duplicate_rows(tokens):
            raise ValueError("Duplicate rows in tokens")
        return add_prefix_suffix_to_tokens(
            tokens, self.tokenizer, self.cfg.prefix_str, self.cfg.suffix_str
        )

    # ------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------
    def probe_width(self, wrapper: ActivationModel, tokens: torch.Tensor) -> int:
        """Width of the hook's activation, from a one-prompt forward pass."""
        acts = wrapper.forward(tokens[:1], return_logits=False)
        return int(acts[wrapper.activation_config.primary_hook_point].shape[-1])

    def neuron_batches(self, d_in: int) -> List[List[int]]:
        start = self.cfg.neuron_start
        end = d_in if self.cfg.neuron_end is None else min(self.cfg.neuron_end, d_in)
        if start >= end:
            raise ValueError(f"Empty neuron range [{start}, {end}) for d_in={d_in}")
        indices = np.arange(start, end)
        n_batches = int(np.ceil(len(indices) / self.cfg.n_neurons_at_a_time))
        return [b.tolist() for b in np.array_split(indices, n_batches)]

    def _ignore_positions(self) -> List[int]:
        positions = list(self.cfg.ignore_positions or [])
        if self.prepend_tokens_length is not None:
            positions.extend(
                p for p in range(self.prepend_tokens_length) if p not in positions
            )
        return positions

    def _vis_config(self, hook_name: str, neuron_indices: List[int]) -> VectorVisConfig:
        cache_dir = None
        if self.cfg.cache_activations:
            cache_dir = Path(
                f"./cached_activations/{self.model_id}_{hook_name}_{self.cfg.n_prompts_total}prompts"
            )
        return VectorVisConfig(
            hook_point=hook_name,
            vector_indices=neuron_indices,
            minibatch_size_features=self.cfg.n_neurons_at_a_time,
            minibatch_size_tokens=self.cfg.n_prompts_in_forward_pass,
            quantile_feature_batch_size=self.cfg.quantile_neuron_batch_size,
            verbose=True,
            device=self.cfg.neuron_device or "cpu",
            feature_centric_layout=dashboard_layout(
                self.cfg.n_quantiles,
                self.cfg.top_acts_group_size,
                self.cfg.quantile_group_size,
            ),
            dtype=self.cfg.neuron_dtype,
            cache_dir=cache_dir,
            ignore_tokens=special_token_ids(self.tokenizer),
            ignore_positions=self._ignore_positions(),
            ignore_thresholds=self.cfg.activation_thresholds,
            use_dfa=False,
            compute_neuron_correlations=self.cfg.compute_neuron_correlations,
        )

    def run_layer(self, layer: int, tokens: torch.Tensor) -> str:
        """Generate all batch files for one layer. Returns the layer's output directory."""
        hook_name = self.hook_name(layer)
        wrapper = self.wrapper_factory(hook_name)
        d_in = self.probe_width(wrapper, tokens)
        out_dir = make_output_dir(self.cfg.outputs_dir, self.output_subdir(layer))
        self.cfg.layer = layer
        write_run_settings(
            out_dir, {**self.cfg.__dict__, "hook_name": hook_name, "d_in": d_in}
        )
        vocab_dict = build_vocab_dict(self.tokenizer, self._vocab_size(wrapper))

        batches = self.neuron_batches(d_in)
        print(
            f"Layer {layer} ({hook_name}): d_in={d_in}, {sum(len(b) for b in batches)} "
            f"neurons in {len(batches)} batches"
        )
        for batch_idx, neuron_indices in enumerate(batches):
            if batch_idx < self.cfg.start_batch:
                continue
            if self.cfg.end_batch is not None and batch_idx > self.cfg.end_batch:
                break
            output_file = os.path.join(out_dir, f"batch-{batch_idx}.json")
            if os.path.isfile(output_file):
                print(f"Skipping batch {batch_idx}: {output_file} exists")
                continue
            print(f"========== Layer {layer} batch {batch_idx} ==========")
            neuron_set = NeuronSet(
                hook_name=hook_name,
                neuron_indices=neuron_indices,
                d_in=d_in,
                activation_sign=self.cfg.activation_sign,
                model_name=self.model_id,
                device=self.cfg.neuron_device or "cpu",
                dtype=self.cfg.neuron_dtype,
                approximate_pre_output_directions=self.cfg.approximate_pre_output_directions,
            )
            vis_data = VectorVisRunner(self._vis_config(hook_name, neuron_indices)).run(
                encoder=neuron_set, model=wrapper, tokens=tokens
            )
            json_object = NeuronpediaConverter.convert_to_np_json(
                self.model if self.model is not None else wrapper,  # type: ignore[arg-type]
                vis_data,
                self.cfg,
                vocab_dict,
            )
            with open(output_file, "w") as f:
                f.write(json_object)
            print(f"Output written to {output_file}")
            del vis_data
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        del wrapper
        return out_dir

    def run(self) -> Dict[int, str]:
        """Generate dashboards for every configured layer. Returns {layer: output dir}."""
        tokens = self.get_tokens()
        return {layer: self.run_layer(layer, tokens) for layer in self.layers}


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Generate Neuronpedia dashboards for MLP neurons (TransformerLens models)"
    )
    parser.add_argument("--model", required=True, help="TransformerLens model name")
    parser.add_argument(
        "--dataset-path", required=True, help="HuggingFace dataset path"
    )
    parser.add_argument("--output-dir", required=True, help="Output directory")
    parser.add_argument(
        "--hook-template",
        default=DEFAULT_NEURON_HOOK_TEMPLATE,
        help="Hook name with {layer}, e.g. blocks.{layer}.mlp.hook_pre or "
        "blocks.{layer}.mlp.hook_pre_linear (gated MLP up projection)",
    )
    parser.add_argument(
        "--layers", default=None, help="Layers, e.g. '0-3,6' (default: all layers)"
    )
    parser.add_argument("--neuron-start", type=int, default=0)
    parser.add_argument(
        "--neuron-end", type=int, default=None, help="Exclusive (default: d_in)"
    )
    parser.add_argument(
        "--activation-sign",
        choices=["positive", "negative"],
        default="positive",
        help="negative negates activations to show the most negative examples",
    )
    parser.add_argument("--n-neurons-at-a-time", type=int, default=128)
    parser.add_argument("--quantile-neuron-batch-size", type=int, default=64)
    parser.add_argument("--start-batch", type=int, default=0)
    parser.add_argument("--end-batch", type=int, default=None)
    parser.add_argument("--n-prompts", type=int, default=24576)
    parser.add_argument("--n-tokens-in-prompt", type=int, default=128)
    parser.add_argument("--n-prompts-in-forward-pass", type=int, default=32)
    parser.add_argument("--no-prepend-bos", action="store_false", dest="prepend_bos")
    parser.add_argument("--prepend-chat-template-text", default=None)
    parser.add_argument("--tokens-path", default=None)
    parser.add_argument(
        "--no-shuffle-tokens", action="store_false", dest="shuffle_tokens"
    )
    parser.add_argument("--n-quantiles", type=int, default=5)
    parser.add_argument("--top-acts-group-size", type=int, default=30)
    parser.add_argument("--quantile-group-size", type=int, default=5)
    parser.add_argument(
        "--no-neuron-correlations",
        action="store_false",
        dest="compute_neuron_correlations",
        help="Skip the correlated-neurons table (saves memory on wide layers)",
    )
    parser.add_argument(
        "--cache-activations",
        action="store_true",
        help="Cache hook activations on disk between neuron batches",
    )
    parser.add_argument("--model-dtype", default="float32")
    parser.add_argument("--neuron-dtype", default="float32")
    parser.add_argument("--model-device", default=None)
    parser.add_argument("--neuron-device", default=None)
    parser.add_argument("--model-n-devices", type=int, default=None)
    parser.add_argument("--np-set-name", default=None, help="sae_set in batch files")
    args = parser.parse_args(argv)

    cfg = NeuronpediaNeuronRunnerConfig(
        outputs_dir=args.output_dir,
        model_name=args.model,
        huggingface_dataset_path=args.dataset_path,
        hook_template=args.hook_template,
        layers=parse_int_ranges(args.layers) if args.layers else None,
        neuron_start=args.neuron_start,
        neuron_end=args.neuron_end,
        activation_sign=-1 if args.activation_sign == "negative" else 1,
        n_neurons_at_a_time=args.n_neurons_at_a_time,
        quantile_neuron_batch_size=args.quantile_neuron_batch_size,
        start_batch=args.start_batch,
        end_batch=args.end_batch,
        n_prompts_total=args.n_prompts,
        n_tokens_in_prompt=args.n_tokens_in_prompt,
        n_prompts_in_forward_pass=args.n_prompts_in_forward_pass,
        prepend_bos=args.prepend_bos,
        prepend_chat_template_text=args.prepend_chat_template_text,
        tokens_path=args.tokens_path,
        shuffle_tokens=args.shuffle_tokens,
        n_quantiles=args.n_quantiles,
        top_acts_group_size=args.top_acts_group_size,
        quantile_group_size=args.quantile_group_size,
        compute_neuron_correlations=args.compute_neuron_correlations,
        cache_activations=args.cache_activations,
        model_dtype=args.model_dtype,
        neuron_dtype=args.neuron_dtype,
        model_device=args.model_device,
        neuron_device=args.neuron_device,
        model_n_devices=args.model_n_devices,
        np_set_name=args.np_set_name,
    )
    NeuronpediaNeuronRunner(cfg).run()


if __name__ == "__main__":
    main()
