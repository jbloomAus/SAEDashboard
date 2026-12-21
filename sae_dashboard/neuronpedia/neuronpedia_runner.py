import argparse
import gc
import importlib
import json
import math
import os
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union, cast

import numpy as np
import torch
import wandb
import wandb.sdk
from matplotlib import colors
from sae_lens import SAE, ActivationsStore, HookedSAETransformer
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from sae_dashboard.components_config import (
    ActsHistogramConfig,
    Column,
    FeatureTablesConfig,
    LogitsHistogramConfig,
    LogitsTableConfig,
    SequencesConfig,
)

# from sae_dashboard.data_writing_fns import save_feature_centric_vis
from sae_dashboard.feature_data_generator import clear_device_activation_cache
from sae_dashboard.hook_utils import convert_model_name_tl_to_hf
from sae_dashboard.interp_engine_wrapper import (
    DEFAULT_GPU_MEMORY_UTILIZATION,
    INTERP_ENGINE_BACKENDS,
    InterpEngineWrapper,
    UnsupportedHookError,
    load_interp_engine_model,
)
from sae_dashboard.layout import SaeVisLayoutConfig
from sae_dashboard.neuronpedia.neuronpedia_converter import NeuronpediaConverter
from sae_dashboard.neuronpedia.neuronpedia_export import (
    NeuronpediaExportConfig,
    derive_hook_point_from_hook_name,
    export_neuronpedia_dashboards,
    resolve_creator_id,
)
from sae_dashboard.neuronpedia.neuronpedia_runner_config import NeuronpediaRunnerConfig
from sae_dashboard.sae_vis_data import SaeVisConfig
from sae_dashboard.sae_vis_runner import SaeVisRunner
from sae_dashboard.transformer_lens_wrapper import ActivationConfig
from sae_dashboard.utils_fns import (
    decode_byte_level_token,
    has_duplicate_rows,
    is_byte_level_tokenizer,
)

# set TOKENIZERS_PARALLELISM to false to avoid warnings
os.environ["TOKENIZERS_PARALLELISM"] = "false"
RUN_SETTINGS_FILE = "run_settings.json"
OUT_OF_RANGE_TOKEN = "<|outofrange|>"

BG_COLOR_MAP = colors.LinearSegmentedColormap.from_list(
    "bg_color_map", ["white", "darkorange"]
)


DEFAULT_FALLBACK_DEVICE = "cpu"

MODEL_BACKENDS = ("transformer_lens", "huggingface", "interp_engine")


def interp_engine_store_model(tokenizer: Any, device: str = "cpu") -> Any:
    """The tokenizer-only model sae_lens' ActivationsStore gets on the interp-engine backend.

    Tokens go to ``device``, where TransformerLens would put them (its model's device): the
    dashboard indexes them against feature activations on that device once per feature, and on
    another device each of those lookups is a copy.
    """
    return SimpleNamespace(
        tokenizer=tokenizer,
        to_tokens=make_to_tokens(tokenizer, lambda: device),
        cfg=SimpleNamespace(device=device),
    )


def resolve_model_backend(cfg: NeuronpediaRunnerConfig) -> str:
    """The model backend a run uses: ``cfg.model_backend``, else ``huggingface`` if
    ``cfg.use_huggingface`` (the older flag), else ``interp_engine``."""
    if cfg.model_backend is None:
        return "huggingface" if cfg.use_huggingface else "interp_engine"
    if cfg.model_backend not in MODEL_BACKENDS:
        raise ValueError(
            f"model_backend={cfg.model_backend!r} is not one of {MODEL_BACKENDS}."
        )
    if cfg.use_huggingface and cfg.model_backend != "huggingface":
        raise ValueError(
            f"use_huggingface=True conflicts with model_backend={cfg.model_backend!r}."
        )
    return cfg.model_backend


def make_to_tokens(
    tokenizer: PreTrainedTokenizerBase,
    device: Callable[[], Union[torch.device, str]],
) -> Callable[..., torch.Tensor]:
    """A TransformerLens-style ``to_tokens`` for a HuggingFace tokenizer.

    sae_lens' ActivationsStore tokenizes through ``model.to_tokens``; HuggingFace and
    interp-engine models get this one. ``device`` is called when tokens are moved.
    """

    def to_tokens(
        text: Union[str, List[str]],
        prepend_bos: bool = True,
        padding_side: str = "right",
        move_to_device: bool = True,
        truncate: bool = True,
    ) -> torch.Tensor:
        """
        Convert text to tokens, mimicking TransformerLens behavior.

        TransformerLens explicitly prepends BOS token when prepend_bos=True.
        HuggingFace tokenizers don't always do this (e.g., GPT-2 doesn't auto-prepend BOS).
        We need to manually prepend the BOS token to match TransformerLens behavior.

        Args:
            text: String or list of strings to tokenize
            prepend_bos: Whether to prepend BOS token
            padding_side: Which side to pad on
            move_to_device: Whether to move tokens to model device
            truncate: Whether to truncate to max length
        """
        if isinstance(text, str):
            text = [text]

        # Set padding side
        original_padding_side = tokenizer.padding_side
        tokenizer.padding_side = padding_side

        # Tokenize WITHOUT adding special tokens - we'll handle BOS manually
        # This matches TransformerLens behavior more closely
        encoded = tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=truncate,
            add_special_tokens=False,  # Don't auto-add, we handle BOS manually
        )

        # Restore padding side
        tokenizer.padding_side = original_padding_side

        tokens = cast(torch.Tensor, encoded["input_ids"])

        # Manually prepend BOS token if requested (matching TransformerLens behavior)
        if prepend_bos:
            # Get BOS token ID - use eos_token_id for GPT-2 style models
            # that use the same token for BOS and EOS
            bos_token_id = tokenizer.bos_token_id
            if bos_token_id is None:
                bos_token_id = tokenizer.eos_token_id

            if bos_token_id is not None:
                # Create BOS column and prepend
                bos_column = torch.full(
                    (tokens.shape[0], 1),
                    cast(int, bos_token_id),
                    dtype=tokens.dtype,
                    device=tokens.device,
                )
                tokens = torch.cat([bos_column, tokens], dim=1)

        if move_to_device:
            tokens = tokens.to(device())

        return tokens

    return to_tokens


# TODO: add more anomalies here
HTML_ANOMALIES = {
    "âĢĶ": "—",
    "âĢĵ": "–",
    "âĢľ": "“",
    "âĢĿ": "”",
    "âĢĺ": "‘",
    "âĢĻ": "’",
    "âĢĭ": " ",  # TODO: this is actually zero width space
    "Ġ": " ",
    "Ċ": "\n",
    "ĉ": "\t",
}


def model_dims_from_config(model: Any) -> Dict[str, int]:
    """``layers``, ``dimension`` and ``neuronsPerLayer`` for the Model row, read
    from the model's TransformerLens-style ``cfg`` (TransformerLens and the
    interp-engine wrapper), then a Hugging Face ``config`` (the model's own, or
    that of the model inside interp-engine's wrapper; its ``text_config`` for
    multimodal models). Values it cannot read are left out."""
    tl_pairs = (
        ("layers", "n_layers"),
        ("dimension", "d_model"),
        ("neuronsPerLayer", "d_mlp"),
    )
    hf_pairs = (
        ("layers", "num_hidden_layers"),
        ("dimension", "hidden_size"),
        ("neuronsPerLayer", "intermediate_size"),
    )
    sources: List[Tuple[Any, Tuple[Tuple[str, str], ...]]] = [
        (getattr(model, "cfg", None), tl_pairs)
    ]
    for holder in (model, getattr(model, "model", None)):
        config = getattr(holder, "config", None)
        sources.append((getattr(config, "text_config", None) or config, hf_pairs))
    out: Dict[str, int] = {}
    for cfg, pairs in sources:
        if cfg is None:
            continue
        for key, attr in pairs:
            value = getattr(cfg, attr, None)
            if key not in out and isinstance(value, int) and value > 0:
                out[key] = value
    return out


def write_text_atomic(path: str, text: str) -> None:
    """Write ``text`` to ``path`` through a temporary file, so ``path`` never holds a partial write."""
    tmp_path = f"{path}.tmp-{os.getpid()}"
    with open(tmp_path, "w") as f:
        f.write(text)
    os.replace(tmp_path, path)


def get_sae_loader(loader_name: str):
    """Resolve a sae_lens HuggingFace SAE loader by name.

    Accepts either:
      - A short registry name from sae_lens' ``NAMED_PRETRAINED_SAE_LOADERS``,
        e.g. ``"dictionary_learning_1"``, ``"gemma_2"``, ``"sparsify"``.
      - A full loader function name exported by
        ``sae_lens.loading.pretrained_sae_loaders``, e.g.
        ``"dictionary_learning_sae_huggingface_loader_1"``.
    """
    module = importlib.import_module("sae_lens.loading.pretrained_sae_loaders")

    # Prefer the short registry name if available.
    named_loaders = getattr(module, "NAMED_PRETRAINED_SAE_LOADERS", None)
    if named_loaders is not None and loader_name in named_loaders:
        return named_loaders[loader_name]

    # Fall back to looking up a function by its full module-level name for
    # backwards compatibility with earlier usage.
    if hasattr(module, loader_name):
        return getattr(module, loader_name)

    available_short = sorted(named_loaders.keys()) if named_loaders else []
    raise ValueError(
        f"Unknown SAE loader '{loader_name}'. "
        f"Expected either a short registry name (e.g. one of {available_short}) "
        f"or the full name of a loader function exported by "
        f"sae_lens.loading.pretrained_sae_loaders."
    )


class NeuronpediaRunner:
    model: Union[HookedSAETransformer, PreTrainedModel, InterpEngineWrapper]
    tokenizer: Optional[PreTrainedTokenizerBase]

    def __init__(
        self,
        cfg: NeuronpediaRunnerConfig,
    ):
        self.cfg = cfg
        self.model_backend = resolve_model_backend(cfg)
        cfg.model_backend = self.model_backend
        # Code paths that still read the older flag follow the resolved backend.
        cfg.use_huggingface = self.model_backend == "huggingface"

        # Fail fast if Neuronpedia export was requested but required metadata
        # is missing — better to surface this before spending hours generating
        # batches.
        if cfg.output_neuronpedia_exports:
            self._validate_neuronpedia_export_cfg()

        # Initialize core components
        self.device_count = self._setup_devices()
        self._load_sae_or_transcoder()
        if cfg.prepend_bos is not None:
            # if metadata doesnt exist, create it
            if not hasattr(self.sae.cfg, "metadata"):
                self.sae.cfg["metadata"] = {}  # type: ignore
            self.sae.cfg.metadata["prepend_bos"] = cfg.prepend_bos  # type: ignore
        self._configure_dtypes()
        self._extract_model_info()
        self._initialize_model()
        if cfg.tokens_path is None:
            self._setup_activation_store()
        cache_suffix = (
            f"_interp-engine-{self.cfg.interp_engine_resolved_backend}"
            if self.model_backend == "interp_engine"
            else ""
        )
        self.cached_activations_dir = Path(
            f"./cached_activations/{self.model_id}_{self.cfg.sae_set}_{self.hook_name}_{self.sae.cfg.d_sae}width_{self.cfg.n_prompts_total}prompts{cache_suffix}"
        )
        self._setup_output_directory()
        self.vocab_dict = self.get_vocab_dict()

    def _setup_devices(self) -> int:
        """Set up device configuration based on available hardware."""
        device_count = 1
        # Set correct device, use multi-GPU if we have it
        if torch.backends.mps.is_available():
            self.cfg.sae_device = self.cfg.sae_device or "mps"
            self.cfg.model_device = self.cfg.model_device or "mps"
            self.cfg.model_n_devices = self.cfg.model_n_devices or 1
            self.cfg.activation_store_device = self.cfg.activation_store_device or "mps"
        elif torch.cuda.is_available():
            device_count = torch.cuda.device_count()
            if device_count > 1:
                self.cfg.sae_device = self.cfg.sae_device or f"cuda:{device_count - 1}"
                self.cfg.model_n_devices = self.cfg.model_n_devices or (
                    device_count - 1
                )
            else:
                self.cfg.sae_device = self.cfg.sae_device or "cuda"
            self.cfg.model_device = self.cfg.model_device or "cuda"
            self.cfg.sae_device = self.cfg.sae_device or "cuda"
            self.cfg.activation_store_device = (
                self.cfg.activation_store_device or "cuda"
            )
        else:
            self.cfg.sae_device = self.cfg.sae_device or "cpu"
            self.cfg.model_device = self.cfg.model_device or "cpu"
            self.cfg.model_n_devices = self.cfg.model_n_devices or 1
            self.cfg.activation_store_device = self.cfg.activation_store_device or "cpu"

        return device_count

    def _load_sae_or_transcoder(self):
        """Load SAE, Transcoder, or SkipTranscoder based on configuration."""
        # Validate that only one loader type is specified
        flags = [
            self.cfg.use_transcoder,
            self.cfg.use_skip_transcoder,
        ]
        if sum(flags) > 1:
            raise ValueError(
                "Only one of --use-transcoder or --use-skip-transcoder can be set."
            )

        if self.cfg.use_skip_transcoder:
            # Dynamically import to avoid dependency issues when Transcoder isn't used
            try:
                from sae_lens import SkipTranscoder  # type: ignore
            except ImportError as e:
                raise ImportError(
                    "SkipTranscoder class not found in sae_lens. Install a version of sae_lens that provides it or disable --use-skip-transcoder."
                ) from e
            LoaderClass = SkipTranscoder
            loader_kwargs = {}
            # TODO: Check if SkipTranscoder supports local loading via path= kwarg
            # if self.cfg.from_local_sae:
            #     loader_kwargs["path"] = self.cfg.sae_path
            # else:
            loader_kwargs["release"] = self.cfg.sae_set
            loader_kwargs["sae_id"] = self.cfg.sae_path

            self.sae = LoaderClass.from_pretrained(  # type: ignore
                device=self.cfg.sae_device or DEFAULT_FALLBACK_DEVICE, **loader_kwargs
            )
            # SkipTranscoder doesn't directly support dtype override in from_pretrained, apply after
            if self.cfg.sae_dtype:
                self._apply_sae_dtype_override()

        elif self.cfg.use_transcoder:
            # Dynamically import to avoid dependency issues when Transcoder isn't used
            try:
                from sae_lens import Transcoder  # type: ignore
            except ImportError as e:
                raise ImportError(
                    "Transcoder class not found in sae_lens. Install a version of sae_lens that provides Transcoder or disable --use-transcoder."
                ) from e
            LoaderClass = Transcoder

            if self.cfg.from_local_sae:
                # Transcoder might not have load_from_pretrained, use from_pretrained
                self.sae = LoaderClass.from_pretrained(  # type: ignore
                    path=self.cfg.sae_path,  # type: ignore
                    device=self.cfg.sae_device or DEFAULT_FALLBACK_DEVICE,
                    # dtype=self.cfg.sae_dtype if self.cfg.sae_dtype != "" else None, # Dtype applied after
                )
            else:
                self.sae = LoaderClass.from_pretrained(  # type: ignore
                    release=self.cfg.sae_set,
                    sae_id=self.cfg.sae_path,
                    device=self.cfg.sae_device or DEFAULT_FALLBACK_DEVICE,
                    converter=(
                        get_sae_loader(self.cfg.sae_converter_name)
                        if self.cfg.sae_converter_name
                        else None
                    ),
                )
            # Apply dtype override after loading for Transcoder as well
            if self.cfg.sae_dtype:
                self._apply_sae_dtype_override()
        else:
            LoaderClass = SAE
            if self.cfg.from_local_sae:
                self.sae = SAE.load_from_pretrained(  # type: ignore
                    path=self.cfg.sae_path,
                    device=self.cfg.sae_device or DEFAULT_FALLBACK_DEVICE,
                    dtype=self.cfg.sae_dtype if self.cfg.sae_dtype != "" else None,
                )
            else:
                self.sae = LoaderClass.from_pretrained(  # type: ignore
                    release=self.cfg.sae_set,
                    sae_id=self.cfg.sae_path,
                    device=self.cfg.sae_device or DEFAULT_FALLBACK_DEVICE,
                    converter=(
                        get_sae_loader(self.cfg.sae_converter_name)
                        if self.cfg.sae_converter_name
                        else None
                    ),
                )
                if self.cfg.sae_dtype != "":
                    self._apply_sae_dtype_override()

    def _apply_sae_dtype_override(self):
        """Apply dtype override to SAE."""
        if self.cfg.sae_dtype == "float16":
            self.sae.to(dtype=torch.float16)  # type: ignore
        elif self.cfg.sae_dtype == "float32":
            self.sae.to(dtype=torch.float32)  # type: ignore
        elif self.cfg.sae_dtype == "bfloat16":
            self.sae.to(dtype=torch.bfloat16)  # type: ignore
        else:
            raise ValueError(
                f"Unsupported dtype: {self.cfg.sae_dtype}, we support float16, float32, bfloat16"
            )

    def _configure_dtypes(self):
        """Configure data types for SAE and model."""
        # If we didn't override dtype, then use the SAE's dtype
        if self.cfg.sae_dtype == "":
            print(f"Using SAE configured dtype: {self.sae.cfg.dtype}")
            self.cfg.sae_dtype = self.sae.cfg.dtype
        else:
            print(f"Overriding sae dtype to {self.cfg.sae_dtype}")

        if self.cfg.model_dtype == "":
            self.cfg.model_dtype = "float32"

        # double sure this works
        self.sae.to(self.cfg.sae_device or DEFAULT_FALLBACK_DEVICE)
        self.sae.cfg.device = self.cfg.sae_device or DEFAULT_FALLBACK_DEVICE

        if self.cfg.huggingface_dataset_path == "":
            self.cfg.huggingface_dataset_path = self.sae.cfg.metadata.dataset_path  # type: ignore

        self._print_configuration()

        self.sae.cfg.dataset_path = self.cfg.huggingface_dataset_path  # type: ignore
        self.sae.cfg.context_size = self.cfg.n_tokens_in_prompt  # type: ignore

        # Handle architecture as either attribute or method
        architecture = self.sae.cfg.architecture
        if callable(architecture):
            architecture = architecture()

        # Skip fold_W_dec_norm for architectures that don't support this method
        if architecture in ["temporal", "topk"]:
            print("NeuronpediaRunner: Skipping fold_W_dec_norm().")
        else:
            self.sae.fold_W_dec_norm()

        print(f"SAE DType: {self.cfg.sae_dtype}")
        print(f"Model DType: {self.cfg.model_dtype}")

    def _print_configuration(self):
        """Print configuration details."""
        print(f"Device Count: {self.device_count}")
        print(f"SAE Device: {self.cfg.sae_device}")
        print(f"Model Device: {self.cfg.model_device}")
        print(f"Model Num Devices: {self.cfg.model_n_devices}")
        print(f"Activation Store Device: {self.cfg.activation_store_device}")
        print(f"Dataset Path: {self.cfg.huggingface_dataset_path}")
        print(f"Forward Pass size: {self.cfg.n_tokens_in_prompt}")

        # number of tokens
        n_tokens_total = self.cfg.n_prompts_total * self.cfg.n_tokens_in_prompt
        print(f"Total number of tokens: {n_tokens_total}")
        print(f"Total number of contexts (prompts): {self.cfg.n_prompts_total}")

        # get the sae's cfg and check if it has from pretrained kwargs
        sae_cfg_json = self.sae.cfg.to_dict()
        self.sae_from_pretrained_kwargs = sae_cfg_json.get(
            "model_from_pretrained_kwargs", {}
        )
        print("SAE Config on disk:")
        print(json.dumps(sae_cfg_json, indent=2))
        if self.sae_from_pretrained_kwargs != {}:
            print("SAE has from_pretrained_kwargs", self.sae_from_pretrained_kwargs)
        else:
            print(
                "SAE does not have from_pretrained_kwargs. Standard TransformerLens Loading"
            )

    def _extract_model_info(self):
        """Extract model ID and layer information from SAE configuration."""
        # For transcoders, model_name might be in metadata
        if hasattr(self.sae.cfg, "model_name"):
            self.model_id = self.sae.cfg.model_name  # type: ignore
        elif (
            hasattr(self.sae.cfg, "metadata") and "model_name" in self.sae.cfg.metadata  # type: ignore
        ):
            self.model_id = self.sae.cfg.metadata["model_name"]  # type: ignore
        else:
            raise ValueError("Could not find model_name in SAE config")

        self.cfg.model_id = self.model_id

        # If the user explicitly provided --layer-num, that wins over any
        # auto-detection. This is useful for HuggingFace-style hook_names
        # (e.g. "model.language_model.layers.17") that don't match the
        # TransformerLens "blocks.<N>.<hook>" pattern.
        if self.cfg.layer is not None:
            self.layer = self.cfg.layer
        elif hasattr(self.sae.cfg, "hook_layer"):
            self.layer = self.sae.cfg.hook_layer  # type: ignore
        elif hasattr(self.sae.cfg, "hook_layer_out"):
            self.layer = self.sae.cfg.hook_layer_out  # type: ignore
        else:
            hook_name = self.sae.cfg.metadata.get("hook_name", "")  # type: ignore
            import re

            match = re.search(r"blocks\.(\d+)\.", hook_name)
            if match:
                self.layer = int(match.group(1))
            else:
                raise ValueError(
                    "Could not find hook_layer in SAE config or extract from "
                    f"hook_name {hook_name!r}. Pass --layer-num explicitly to "
                    "set the layer index."
                )

        self.cfg.layer = self.layer

    def _initialize_model(self):
        """Initialize the transformer model."""
        # Get hook_name first - it's always in metadata for both SAEs and Transcoders
        if hasattr(self.sae.cfg.metadata, "hook_name"):
            self.hook_name = self.sae.cfg.metadata.hook_name  # type: ignore
        else:
            self.hook_name = self.sae.cfg.metadata["hook_name"]  # type: ignore

        if self.model_backend == "interp_engine":
            self._initialize_interp_engine_model()
            if self.cfg.free_unused_model_layers:
                print(
                    "free_unused_model_layers: not supported on the interp-engine "
                    "backend; skipping."
                )
            return

        if self.cfg.use_huggingface:
            # Use HuggingFace Transformers directly instead of TransformerLens
            print(f"Loading HuggingFace model: {self.model_id}")

            # Determine model path - use custom HF path if provided, otherwise convert model_id
            if self.cfg.hf_model_path:
                model_path = self.cfg.hf_model_path
            else:
                # Convert TransformerLens model name to HuggingFace model name
                assert self.model_id is not None  # for type narrowing
                model_path = convert_model_name_tl_to_hf(self.model_id)
                if model_path != self.model_id:
                    print(f"Converted model name: {self.model_id} -> {model_path}")

            # Load tokenizer
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token_id = tokenizer.eos_token_id
            self.tokenizer = tokenizer

            # Determine dtype
            dtype_map = {
                "float32": torch.float32,
                "float16": torch.float16,
                "bfloat16": torch.bfloat16,
            }
            torch_dtype = dtype_map.get(self.cfg.model_dtype, torch.float32)

            # Load model
            load_kwargs: Dict[str, Any] = dict(
                torch_dtype=torch_dtype,
                device_map=(
                    self.cfg.model_device if self.cfg.model_device != "cpu" else None
                ),
                **self.sae_from_pretrained_kwargs,
            )
            try:
                hf_model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(
                    model_path, **load_kwargs
                )
            except ValueError as e:
                # Multimodal-only checkpoints (e.g. Inkling 2 Mini) have no
                # AutoModelForCausalLM mapping; their text path is still a causal LM.
                if "Unrecognized configuration class" not in str(e):
                    raise
                from transformers import AutoModelForImageTextToText

                print(
                    "No AutoModelForCausalLM mapping; using AutoModelForImageTextToText"
                )
                hf_model = AutoModelForImageTextToText.from_pretrained(
                    model_path, **load_kwargs
                )

            if self.cfg.model_device == "cpu":
                # PreTrainedModel.to is wrapped with functools.wraps(nn.Module.to),
                # which pyright reads as an unbound function.
                hf_model = hf_model.to("cpu")  # pyright: ignore[reportArgumentType]

            hf_model.eval()
            self.model = hf_model

            # Add to_tokens method to HuggingFace model for compatibility with sae_lens
            self._add_to_tokens_method()

            print(f"HuggingFace model loaded on device: {self.cfg.model_device}")
        else:
            # Use TransformerLens (original behavior)
            # If custom HF model path is provided, load it first
            custom_hf_model: Optional[PreTrainedModel] = None
            if self.cfg.hf_model_path:
                print(f"Loading custom HF model from: {self.cfg.hf_model_path}")
                custom_hf_model = AutoModelForCausalLM.from_pretrained(
                    self.cfg.hf_model_path,
                )

            # Determine dtype
            dtype_map = {
                "float32": torch.float32,
                "float16": torch.float16,
                "bfloat16": torch.bfloat16,
            }
            torch_dtype = dtype_map.get(self.cfg.model_dtype, torch.float32)

            self.model = HookedSAETransformer.from_pretrained_no_processing(
                model_name=self.model_id,  # type: ignore
                device=self.cfg.model_device,
                n_devices=self.cfg.model_n_devices or 1,
                hf_model=custom_hf_model,  # Pass the custom model if provided
                **self.sae_from_pretrained_kwargs,
                dtype=torch_dtype,
            )

            # Store tokenizer reference for TransformerLens models
            self.tokenizer = self.model.tokenizer  # type: ignore

            # Ensure MLP-in hooks are computed if needed (important for most Transcoders)
            if (
                self.cfg.use_transcoder
                or self.cfg.use_skip_transcoder
                or "hook_mlp_in" in self.hook_name  # type: ignore
            ) and hasattr(self.model, "set_use_hook_mlp_in"):
                # TransformerLens models 1.12+ support this flag
                self.model.set_use_hook_mlp_in(True)

        # Trim unused decoder blocks above the SAE's hook layer to free VRAM.
        # Runs on both the TransformerLens and HuggingFace paths; the helper
        # detects the layer container appropriately for each.
        if self.cfg.free_unused_model_layers:
            self._free_unused_model_layers()

    def _hf_model_path(self) -> str:
        """The HuggingFace repo id (or local path) to load the model from."""
        if self.cfg.hf_model_path:
            return self.cfg.hf_model_path
        assert self.model_id is not None  # for type narrowing
        model_path = convert_model_name_tl_to_hf(self.model_id)
        if model_path != self.model_id:
            print(f"Converted model name: {self.model_id} -> {model_path}")
        return model_path

    def _initialize_interp_engine_model(self):
        """Load the model with interp-engine (eager or vLLM backend).

        The backend is chosen once here (see ``select_interp_engine_backend``) and recorded on
        the config, so it lands in run_settings.json.
        """
        model_path = self._hf_model_path()
        print(f"Loading interp-engine model: {model_path}")
        if self.sae_from_pretrained_kwargs:
            print(
                "Note: model_from_pretrained_kwargs are TransformerLens loading options and are "
                f"not applied on the interp-engine backend: {self.sae_from_pretrained_kwargs}"
            )
        hook_name = str(self.hook_name)
        device = self.cfg.model_device
        try:
            model, choice = load_interp_engine_model(
                model_path,
                [hook_name],
                backend=self.cfg.interp_engine_backend,
                device=device if device not in (None, "") else None,
                dtype=self.cfg.model_dtype or "float32",
                gpu_memory_utilization=self.cfg.interp_engine_gpu_memory_utilization,
            )
            self.cfg.interp_engine_resolved_backend = choice.backend
            self.cfg.interp_engine_backend_reason = choice.reason

            self.model = InterpEngineWrapper(
                model,
                ActivationConfig(
                    primary_hook_point=hook_name, auxiliary_hook_points=[]
                ),
                backend=choice.backend,
                backend_reason=choice.reason,
            )
        except UnsupportedHookError as exc:
            raise UnsupportedHookError(
                f"{exc}\n\nThe interp-engine model backend cannot serve {hook_name!r} on "
                f"{model_path}. Rerun with --model-backend transformer_lens (or huggingface)."
            ) from exc

        tokenizer = model.tokenizer
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        # TransformerLens gives a tokenizer without a BOS token (Qwen, for one) its EOS token as BOS,
        # and SAELens-trained SAEs saw that token first. sae_lens' ActivationsStore only prepends
        # BOS when the tokenizer has one.
        if tokenizer.bos_token is None:
            tokenizer.bos_token = tokenizer.eos_token
        self.tokenizer = tokenizer
        # sae_lens' ActivationsStore only tokenizes through the model (to_tokens / tokenizer), and
        # asks it which device tokens go to: through ``cfg.device`` here, since the stand-in has no
        # parameters (sae_lens >= 6.57 falls back to ``next(model.parameters())`` otherwise).
        token_device = self.cfg.model_device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.activations_store_model = interp_engine_store_model(
            tokenizer, str(token_device)
        )

    def _add_to_tokens_method(self):
        """
        Add a to_tokens method to the HuggingFace model for compatibility with sae_lens.

        TransformerLens models have a to_tokens method that sae_lens expects.
        This adds an equivalent method to HuggingFace models.
        """
        tokenizer = self.tokenizer
        assert tokenizer is not None  # for type narrowing
        model = cast(PreTrainedModel, self.model)
        to_tokens = make_to_tokens(tokenizer, lambda: next(model.parameters()).device)

        # Monkey-patch the method onto the model
        import types

        setattr(
            self.model,
            "to_tokens",
            types.MethodType(
                lambda self, *args, **kwargs: to_tokens(*args, **kwargs), self.model
            ),
        )

        # Also add tokenizer reference to model for compatibility
        setattr(self.model, "tokenizer", tokenizer)

    def _get_layer_container(self):
        """Return the ``nn.ModuleList`` holding transformer decoder blocks.

        - TransformerLens: every supported architecture exposes its decoder
          blocks as ``model.blocks`` (an ``nn.ModuleList``).
        - HuggingFace: the path varies by architecture (e.g. ``model.layers``
          for Llama/Mistral/Gemma/Qwen2/Qwen3, ``transformer.h`` for GPT-2,
          ``gpt_neox.layers`` for Pythia, ``language_model.layers`` for
          PaliGemma/Gemma 3 multimodal). We reuse ``hook_utils`` to find
          layer 0's full path, then strip the trailing index to get the
          parent container.

        Returns ``None`` if no ``ModuleList`` of decoder blocks can be found.
        """
        import torch.nn as nn

        if not self.cfg.use_huggingface:
            blocks = getattr(self.model, "blocks", None)
            return blocks if isinstance(blocks, nn.ModuleList) else None

        from sae_dashboard.hook_utils import (
            get_layer_module_path,
            get_submodule_by_path,
        )

        try:
            layer0_path = get_layer_module_path(self.model, 0)
        except ValueError:
            return None

        parent_path, _, _ = layer0_path.rpartition(".")
        if not parent_path:
            return None

        try:
            container = get_submodule_by_path(self.model, parent_path)
        except (AttributeError, IndexError, KeyError):
            return None

        return container if isinstance(container, nn.ModuleList) else None

    def _free_unused_model_layers(self):
        """Replace transformer blocks above the SAE's hook layer with
        ``nn.Identity()`` to free VRAM.

        The forward pass used for dashboard generation already stops at
        ``hook_layer + 1`` for both TransformerLens (see
        ``TransformerLensWrapper.forward``) and HuggingFace (see
        ``HuggingFaceModelWrapper._register_stop_hook``), so later blocks
        are never executed. The embedding, final norm, and
        ``unembed``/``lm_head``/``W_U`` modules are left untouched;
        ``W_U`` is still needed for feature-to-logit direction calculations
        in ``SaeVisRunner``.

        Works for both TransformerLens models (where blocks live at
        ``model.blocks``) and HuggingFace ``AutoModelForCausalLM`` models
        (where the container path varies by architecture). The container
        is detected via ``_get_layer_container``.
        """
        import gc

        import torch.nn as nn

        if self.layer is None:
            print("free_unused_model_layers: hook layer is unknown; skipping.")
            return

        blocks = self._get_layer_container()
        if blocks is None:
            print(
                "free_unused_model_layers: could not locate the transformer "
                "block container on this model; skipping."
            )
            return

        # Guard: hook points that force `to_resid_direction` to read the
        # stacked `model.W_out` / `model.W_O` properties (see
        # ``transformer_lens_wrapper.to_resid_direction``). Those properties
        # do ``torch.stack([block.mlp.W_out for block in self.blocks])`` /
        # ``torch.stack([block.attn.W_O ...])``, which raises ``AttributeError``
        # on any ``nn.Identity()``-replaced block. Trimming is therefore unsafe
        # for MLP-neuron (``hook_pre`` / ``hook_post``) and per-head attention
        # (``hook_z``) SAEs until we snapshot the needed per-layer slices up
        # front. TODO(vram-snapshot): pre-extract
        # ``blocks[hook_layer].mlp.W_out`` and ``blocks[hook_layer].attn.W_O``
        # before trimming and have the wrapper prefer those cached tensors, so
        # this guard can be lifted for all hook types.
        hook_name = getattr(self, "hook_name", "") or ""
        unsafe_markers = ("hook_pre", "hook_post", "hook_z")
        matched_marker = next((m for m in unsafe_markers if m in hook_name), None)
        if matched_marker is not None:
            print(
                f"free_unused_model_layers: skipping trim — hook point "
                f"'{hook_name}' contains '{matched_marker}', which would cause "
                f"`to_resid_direction` to read `model.W_out`/`model.W_O` "
                f"(stacked over all blocks) and fail on Identity-replaced "
                f"layers."
            )
            return

        n_total = len(blocks)
        first_unused = self.layer + 1
        if self.cfg.use_huggingface:
            # Looped models: self.layer is an effective layer; every physical
            # layer up to the end of the looped core may still run.
            from sae_dashboard.looped_model_utils import get_loop_config

            loop_config = get_loop_config(cast(Any, self.model))
            if loop_config is not None:
                physical, _ = loop_config.effective_to_physical(self.layer)
                first_unused = (
                    loop_config.core_end
                    if loop_config.is_looped(physical)
                    else physical + 1
                )
        if first_unused >= n_total:
            print(
                f"free_unused_model_layers: SAE hook layer is {self.layer} of "
                f"{n_total}; nothing above the hook layer to free."
            )
            return

        freed = 0
        for i in range(first_unused, n_total):
            if not isinstance(blocks[i], nn.Identity):
                # Drop the parameter tensors first so they can be reclaimed
                # even if something still holds a reference to the block (see
                # the `mod_dict`/`hook_dict` note below).
                for p in list(blocks[i].parameters()):
                    p.data = torch.empty(0, device=p.device, dtype=p.dtype)
                for b in list(blocks[i].buffers()):
                    b.data = torch.empty(0, device=b.device, dtype=b.dtype)
                blocks[i] = nn.Identity()
                freed += 1

        # CRITICAL (TransformerLens only): ``HookedRootModule.setup()`` builds
        # ``self.mod_dict`` and ``self.hook_dict`` from ``named_modules()`` at
        # construction time, and these dicts hold *strong* references to every
        # block and sub-module (attn, mlp, HookPoints, ...). Simply swapping
        # ``blocks[i]`` in ``_modules`` doesn't update those dicts, so the old
        # blocks (and their Parameters) stay alive and no VRAM is reclaimed.
        # Re-running ``setup()`` rebuilds the dicts against the current module
        # tree, dropping those stale references.
        #
        # HuggingFace models do not maintain a parallel module dict — replacing
        # ``layers[i]`` in the ``ModuleList`` already updates the underlying
        # ``_modules`` storage, so no equivalent step is needed.
        if not self.cfg.use_huggingface and hasattr(self.model, "setup"):
            cast(HookedSAETransformer, self.model).setup()

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print(
            f"free_unused_model_layers: freed {freed} transformer block(s) "
            f"above hook layer {self.layer} (model had {n_total} total)."
        )

    def _setup_activation_store(self):
        """Set up the activation store for data generation."""
        # set the context size to the number of tokens in the prompt
        self.sae.cfg.metadata.context_size = self.cfg.n_tokens_in_prompt  # type: ignore
        store_model: Any = (
            self.activations_store_model
            if self.model_backend == "interp_engine"
            else self.model
        )
        self.activations_store = ActivationsStore.from_sae(
            # HF models get a monkey-patched to_tokens() for this (see _add_to_tokens_method);
            # interp-engine models a tokenizer-only stand-in (see _initialize_interp_engine_model)
            model=store_model,
            sae=self.sae,  # type: ignore
            dataset=self.cfg.huggingface_dataset_path,
            streaming=True,
            context_size=self.cfg.n_tokens_in_prompt,
            store_batch_size_prompts=8,  # these don't matter
            n_sequences_in_buffer=16,  # these don't matter
            disable_concat_sequences=True,
            device=self.cfg.activation_store_device or "cpu",
        )

    def _setup_output_directory(self):
        """Set up the output directory for results."""
        # if we have additional info, add it to the outputs subdir
        self.np_sae_id_suffix = self.cfg.np_sae_id_suffix

        if not os.path.exists(self.cfg.outputs_dir):
            os.makedirs(self.cfg.outputs_dir)
        self.cfg.outputs_dir = self.create_output_directory()

    def create_output_directory(self) -> str:
        """
        Creates the output directory for storing generated features.

        Returns:
            Path: The path to the created output directory.
        """
        outputs_subdir = (
            f"{self.model_id}_{self.cfg.sae_set}_{self.hook_name}_{self.sae.cfg.d_sae}"
        )
        if self.np_sae_id_suffix is not None:
            outputs_subdir += f"_{self.np_sae_id_suffix}"
        outputs_dir = Path(self.cfg.outputs_dir).joinpath(outputs_subdir)
        if outputs_dir.exists() and outputs_dir.is_file():
            raise ValueError(
                f"Error: Output directory {outputs_dir.as_posix()} exists and is a file."
            )
        outputs_dir.mkdir(parents=True, exist_ok=True)
        return str(outputs_dir)

    def hash_tensor(self, tensor: torch.Tensor) -> Tuple[int, ...]:
        return tuple(tensor.cpu().numpy().flatten().tolist())

    def generate_tokens(
        self,
        activations_store: ActivationsStore,
        n_prompts: int = 4096 * 6,
    ) -> torch.Tensor:
        all_tokens_list = []
        unique_sequences: Set[Tuple[int, ...]] = set()
        batch_size = activations_store.store_batch_size_prompts
        # Keep drawing batches until we have n_prompts unique rows: dropped
        # duplicates would otherwise leave the tokens tensor short. Cap the
        # number of batches so a tiny or highly repetitive dataset can't loop
        # forever.
        max_batches = 2 * math.ceil(n_prompts / batch_size) + 100
        pbar = tqdm(range(max_batches), total=math.ceil(n_prompts / batch_size))

        for _ in pbar:
            batch_tokens = activations_store.get_batch_tokens()
            if self.cfg.shuffle_tokens:
                batch_tokens = batch_tokens[torch.randperm(batch_tokens.shape[0])]

            # Check for duplicates and only add unique sequences
            for seq in batch_tokens:
                seq_hash = self.hash_tensor(seq)
                if seq_hash not in unique_sequences:
                    unique_sequences.add(seq_hash)
                    all_tokens_list.append(seq.unsqueeze(0))

            # Early exit if we've collected enough unique sequences
            if len(all_tokens_list) >= n_prompts:
                break

        if len(all_tokens_list) < n_prompts:
            raise ValueError(
                f"Only found {len(all_tokens_list)} unique sequences, "
                f"needed {n_prompts}"
            )
        all_tokens = torch.cat(all_tokens_list, dim=0)[:n_prompts]
        if self.cfg.shuffle_tokens:
            all_tokens = all_tokens[torch.randperm(all_tokens.shape[0])]

        return all_tokens

    def add_prefix_suffix_to_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        original_length = tokens.shape[1]
        bos_tokens = tokens[:, 0]  # might not be if sae.cfg.prepend_bos is False

        # return tokens if no prefix or suffix
        if self.cfg.prefix_str is None and self.cfg.suffix_str is None:
            return tokens

        # generate tokens for the prefix and suffix
        prefix_tokens = (
            self.model.tokenizer.encode(self.cfg.prefix_str)  # type: ignore
            if self.cfg.prefix_str is not None
            else []
        )
        suffix_tokens = (
            self.model.tokenizer.encode(self.cfg.suffix_str)  # type: ignore
            if self.cfg.suffix_str is not None
            else []
        )

        # Calculate how many tokens to keep from the original
        keep_length = original_length - len(prefix_tokens) - len(suffix_tokens)

        if keep_length <= 0:
            raise ValueError("Prefix and suffix are too long for the given tokens.")

        # Trim original tokens
        if (
            hasattr(self.sae.cfg.metadata, "prepend_bos")
            and self.sae.cfg.metadata.prepend_bos  # type: ignore
        ):
            tokens = tokens[:, : keep_length - self.sae.cfg.metadata.prepend_bos]  # type: ignore
        else:
            tokens = tokens[:, :keep_length]

        if self.cfg.prefix_str:
            prefix = torch.tensor(prefix_tokens).to(tokens.device)
            prefix_repeated = prefix.unsqueeze(0).repeat(tokens.shape[0], 1)
            # if sae.cfg.prepend_bos, then add that before the suffix
            if (
                hasattr(self.sae.cfg.metadata, "prepend_bos")
                and self.sae.cfg.metadata.prepend_bos  # type: ignore
            ):
                bos = bos_tokens.unsqueeze(1)
                prefix_repeated = torch.cat([bos, prefix_repeated], dim=1)
            tokens = torch.cat([prefix_repeated, tokens], dim=1)

        if self.cfg.suffix_str:
            suffix = torch.tensor(suffix_tokens).to(tokens.device)
            suffix_repeated = suffix.unsqueeze(0).repeat(tokens.shape[0], 1)
            tokens = torch.cat([tokens, suffix_repeated], dim=1)

        # check length hasn't changed
        if tokens.shape[1] != original_length:
            raise ValueError(
                f"Token length changed: expected {original_length}, got {tokens.shape[1]}"
            )
        return tokens

    def get_feature_batches(self) -> list[list[int]]:
        # divide into batches
        feature_idx = torch.tensor(self.target_feature_indexes)
        n_subarrays = np.ceil(len(feature_idx) / self.cfg.n_features_at_a_time).astype(
            int
        )
        feature_idx = np.array_split(feature_idx, n_subarrays)
        batches: list[list[int]] = [x.tolist() for x in feature_idx]

        return batches

    def record_skipped_features(self):
        # write dead into file so we can create them as dead in Neuronpedia
        skipped_indexes = set(range(self.n_features)) - set(self.target_feature_indexes)
        skipped_indexes_json = json.dumps(
            {
                "model_id": self.model_id,
                "layer": str(self.layer),
                "sae_set": self.cfg.sae_set,
                "log_sparsity": self.cfg.sparsity_threshold,
                "skipped_indexes": list(skipped_indexes),
            }
        )
        with open(f"{self.cfg.outputs_dir}/skipped_indexes.json", "w") as f:
            f.write(skipped_indexes_json)

    def get_tokens(self):
        tokens_file = f"{self.cfg.outputs_dir}/tokens_{self.cfg.n_prompts_total}.pt"
        if self.cfg.tokens_path is not None:
            print(f"Loading tokens from {self.cfg.tokens_path}")
            tokens = torch.load(self.cfg.tokens_path)
            expected = (self.cfg.n_prompts_total, self.cfg.n_tokens_in_prompt)
            if tuple(tokens.shape) != expected:
                raise ValueError(
                    f"tokens_path has shape {tuple(tokens.shape)}, expected {expected}"
                )
        elif os.path.isfile(tokens_file):
            print("Tokens exist, loading them.")
            tokens = torch.load(tokens_file)
        else:
            print("Tokens don't exist, making them.")
            tokens = self.generate_tokens(
                self.activations_store,
                self.cfg.n_prompts_total,
            )
            torch.save(
                tokens,
                tokens_file,
            )

        if has_duplicate_rows(tokens):
            raise ValueError("Duplicate rows in tokens")

        return tokens

    def get_vocab_dict(self) -> Dict[int, str]:
        # get vocab - use tokenizer which is set for both HuggingFace and TransformerLens
        vocab_dict: dict = self.tokenizer.vocab  # type: ignore
        new_vocab_dict = {}
        byte_level = is_byte_level_tokenizer(self.tokenizer)
        # Byte-level vocabs are fully decoded; others only get HTML_ANOMALIES replaced.
        for k, v in vocab_dict.items():  # type: ignore
            if byte_level:
                new_vocab_dict[v] = decode_byte_level_token(k)
                continue
            modified_key = k
            for anomaly in HTML_ANOMALIES:
                modified_key = modified_key.replace(anomaly, HTML_ANOMALIES[anomaly])
            new_vocab_dict[v] = modified_key
        vocab_dict = new_vocab_dict

        # Get vocab size from the appropriate source
        if self.model_backend == "interp_engine":
            vocab_size = cast(InterpEngineWrapper, self.model).cfg.d_vocab
        elif self.cfg.use_huggingface:
            vocab_size = getattr(self.model.config, "vocab_size", len(vocab_dict))
        else:
            vocab_size = cast(HookedSAETransformer, self.model).cfg.d_vocab

        # pad with blank tokens to the actual vocab size
        for i in range(len(vocab_dict), vocab_size):
            vocab_dict[i] = OUT_OF_RANGE_TOKEN
        return vocab_dict

    # TODO: make this function simpler
    def run(self):
        run_settings_path = self.cfg.outputs_dir + "/" + RUN_SETTINGS_FILE
        run_settings = self.cfg.__dict__
        with open(run_settings_path, "w") as f:
            json.dump(run_settings, f, indent=4)

        wandb_cfg = self.cfg.__dict__
        wandb_cfg["sae_cfg"] = self.sae.cfg.to_dict()

        current_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        set_name = (
            self.cfg.sae_set if self.cfg.np_set_name is None else self.cfg.np_set_name
        )
        if self.cfg.use_wandb:
            wandb.init(
                project="sae-dashboard-generation",
                name=f"{self.model_id}_{set_name}_{self.hook_name}_{current_time}",
                save_code=True,
                mode="online",
                config=wandb_cfg,
            )

        self.n_features = self.sae.cfg.d_sae
        assert self.n_features is not None  # for type narrowing

        self.target_feature_indexes = list(range(self.n_features))

        feature_idx = self.get_feature_batches()
        if self.cfg.start_batch >= len(feature_idx):
            print(
                f"Start batch {self.cfg.start_batch} is greater than number of batches {len(feature_idx)}, exiting"
            )
            exit()

        self.record_skipped_features()
        tokens = self.get_tokens()
        tokens = self.add_prefix_suffix_to_tokens(tokens)

        if hasattr(self, "activations_store"):
            del self.activations_store

        with torch.no_grad():
            for feature_batch_count, features_to_process in tqdm(
                enumerate(feature_idx)
            ):
                if feature_batch_count < self.cfg.start_batch:
                    feature_batch_count = feature_batch_count + 1
                    continue
                if (
                    self.cfg.end_batch is not None
                    and feature_batch_count > self.cfg.end_batch
                ):
                    feature_batch_count = feature_batch_count + 1
                    continue

                output_file = f"{self.cfg.outputs_dir}/batch-{feature_batch_count}.json"
                # if output_file exists, skip
                if os.path.isfile(output_file):
                    logline = f"\n++++++++++ Skipping Batch #{feature_batch_count} output. File exists: {output_file} ++++++++++\n"
                    print(logline)
                    continue

                print(f"========== Running Batch #{feature_batch_count} ==========")

                layout = SaeVisLayoutConfig(
                    columns=[
                        Column(
                            SequencesConfig(
                                stack_mode="stack-all",
                                buffer=None,  # type: ignore
                                compute_buffer=True,
                                n_quantiles=self.cfg.n_quantiles,
                                top_acts_group_size=self.cfg.top_acts_group_size,
                                quantile_group_size=self.cfg.quantile_group_size,
                            ),
                            ActsHistogramConfig(),
                            LogitsHistogramConfig(),
                            LogitsTableConfig(),
                            FeatureTablesConfig(n_rows=3),
                        )
                    ]
                )

                feature_vis_config_gpt = SaeVisConfig(
                    hook_point=self.hook_name,  # type: ignore
                    features=features_to_process,
                    minibatch_size_features=self.cfg.n_features_at_a_time,
                    minibatch_size_tokens=self.cfg.n_prompts_in_forward_pass,
                    quantile_feature_batch_size=self.cfg.quantile_feature_batch_size,
                    verbose=True,
                    device=self.cfg.sae_device or DEFAULT_FALLBACK_DEVICE,
                    feature_centric_layout=layout,
                    perform_ablation_experiments=False,
                    dtype=self.cfg.sae_dtype,
                    cache_dir=self.cached_activations_dir,
                    ignore_tokens={
                        tok_id
                        for tok_id in (
                            self.tokenizer.pad_token_id,  # type: ignore
                            self.tokenizer.bos_token_id,  # type: ignore
                            self.tokenizer.eos_token_id,  # type: ignore
                        )
                        if tok_id is not None
                    },
                    ignore_positions=self.cfg.ignore_positions or [],
                    ignore_high_activation_norm_multiple=self.cfg.ignore_high_activation_norm_multiple,
                    show_first_token=self.cfg.show_first_token,
                    corrcoef_device=self.cfg.corrcoef_device,
                    activation_cache_gpu_gb=self.cfg.activation_cache_gpu_gb,
                    use_dfa=self.cfg.use_dfa,
                    use_huggingface=self.model_backend == "huggingface",
                    use_interp_engine=self.model_backend == "interp_engine",
                )

                t_batch = time.perf_counter()
                feature_data = SaeVisRunner(feature_vis_config_gpt).run(
                    encoder=self.sae,  # type: ignore
                    model=self.model,
                    tokens=tokens,
                    tokenizer=(
                        self.tokenizer if self.model_backend == "huggingface" else None
                    ),
                )

                t_computed = time.perf_counter()

                self.cfg.model_id = self.model_id
                self.cfg.layer = self.layer
                json_object = NeuronpediaConverter.convert_to_np_json(
                    self.model,  # type: ignore[arg-type]  # converter does not read the model
                    feature_data,
                    self.cfg,
                    self.vocab_dict,
                )
                # Write to a temporary name and rename, so a batch file only exists once it is complete and
                # the "skip batches whose file exists" resume never keeps a partial file.
                write_text_atomic(output_file, json_object)
                print(f"Output written to {output_file}")
                print(
                    f"Batch #{feature_batch_count} timings: compute {t_computed - t_batch:.2f}s, "
                    f"convert + write {time.perf_counter() - t_computed:.2f}s"
                )

                logline = f"\n========== Completed Batch #{feature_batch_count} output: {output_file} ==========\n"
                if self.cfg.use_wandb:
                    wandb.log(
                        {"batch": feature_batch_count},
                        step=feature_batch_count,
                    )
                # Clean up after each batch
                del feature_data
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        clear_device_activation_cache()
        if self.cfg.use_wandb:
            wandb.sdk.finish()

        if self.cfg.output_neuronpedia_exports:
            self._run_neuronpedia_export()

    def _validate_neuronpedia_export_cfg(self) -> None:
        """Ensure all required metadata for the Neuronpedia export is set."""
        required_fields = {
            "neuronpedia_creator_name": self.cfg.neuronpedia_creator_name,
            "neuronpedia_release_id": self.cfg.neuronpedia_release_id,
            "neuronpedia_release_title": self.cfg.neuronpedia_release_title,
            "neuronpedia_release_url": self.cfg.neuronpedia_release_url,
            "neuronpedia_source_set_description": (
                self.cfg.neuronpedia_source_set_description
            ),
            "neuronpedia_model_name": self.cfg.neuronpedia_model_name,
        }
        missing = [name for name, value in required_fields.items() if not value]
        if missing:
            raise ValueError(
                "--output-neuronpedia-exports requires all of: "
                + ", ".join(f"--{name.replace('_', '-')}" for name in missing)
            )
        if not self.cfg.np_set_name:
            raise ValueError(
                "--output-neuronpedia-exports requires --np-set-name "
                "(used as the Neuronpedia source-set ID)."
            )

    def _detect_model_dims(self) -> Dict[str, int]:
        """Layer count, residual width and MLP width of the loaded model, as
        Model row values. Whatever cannot be read is left out."""
        return model_dims_from_config(getattr(self, "model", None))

    def _run_neuronpedia_export(self) -> None:
        """Convert ``batch-*.json`` outputs to the Neuronpedia bulk-import layout."""
        # for type narrowing: all of these were already validated before the export
        assert self.cfg.np_set_name is not None
        assert self.cfg.neuronpedia_creator_name is not None
        assert self.cfg.neuronpedia_release_id is not None
        assert self.cfg.neuronpedia_release_title is not None
        assert self.cfg.neuronpedia_release_url is not None
        assert self.cfg.neuronpedia_source_set_description is not None
        assert self.cfg.neuronpedia_model_name is not None
        assert self.layer is not None
        assert self.model_id is not None

        exports_dir = self.cfg.neuronpedia_exports_dir or os.path.join(
            os.path.dirname(self.cfg.outputs_dir.rstrip(os.sep)) or ".",
            "neuronpedia_exports",
        )

        export_cfg = NeuronpediaExportConfig(
            saedashboard_output_dir=self.cfg.outputs_dir,
            exports_dir=exports_dir,
            creator_name=self.cfg.neuronpedia_creator_name,
            creator_id=resolve_creator_id(self.cfg.neuronpedia_creator_id),
            release_id=self.cfg.neuronpedia_release_id,
            release_title=self.cfg.neuronpedia_release_title,
            url=self.cfg.neuronpedia_release_url,
            model_name=self.cfg.neuronpedia_model_name,
            neuronpedia_source_set_id=self.cfg.np_set_name,
            neuronpedia_source_set_description=(
                self.cfg.neuronpedia_source_set_description
            ),
            hf_weights_repo_id=(
                self.cfg.neuronpedia_hf_weights_repo_id or self.cfg.sae_set
            ),
            hf_weights_path=(self.cfg.neuronpedia_hf_weights_path or self.cfg.sae_path),
            hook_point=derive_hook_point_from_hook_name(str(self.hook_name)),
            layer_num=self.layer,
            prompts_huggingface_dataset_path=self.cfg.huggingface_dataset_path,
            n_prompts_total=self.cfg.n_prompts_total,
            n_tokens_in_prompt=self.cfg.n_tokens_in_prompt,
            zero_out_bos_token=self.cfg.neuronpedia_zero_out_bos_token,
            model_fields={
                **self._detect_model_dims(),
                **(self.cfg.neuronpedia_model_fields or {}),
            },
        )

        print(
            "\n========== Converting batch outputs to Neuronpedia "
            "bulk-import format =========="
        )
        export_neuronpedia_dashboards(export_cfg)


def main():
    parser = argparse.ArgumentParser(description="Run Neuronpedia feature generation")
    parser.add_argument("--sae-set", required=True, help="SAE set name")
    parser.add_argument("--sae-path", required=True, help="Path to SAE")
    parser.add_argument("--np-set-name", required=True, help="Neuronpedia set name")
    parser.add_argument(
        "--np-sae-id-suffix",
        required=False,
        help="Additional suffix on Neuronpedia for the SAE ID. Goes after the SAE Set like so: __[np-sae-id-suffix]. Used for additional l0s, training steps, etc.",
    )
    parser.add_argument(
        "--dataset-path", required=True, help="HuggingFace dataset path"
    )
    parser.add_argument(
        "--sae_dtype", default="float32", help="Data type for sae computations"
    )
    parser.add_argument(
        "--model_dtype", default="float32", help="Data type for model computations"
    )
    parser.add_argument(
        "--output-dir", default="neuronpedia_outputs/", help="Output directory"
    )
    parser.add_argument(
        "--sparsity-threshold", type=int, default=1, help="Sparsity threshold"
    )
    parser.add_argument("--n-prompts", type=int, default=128, help="Number of prompts")
    parser.add_argument(
        "--n-tokens-in-prompt", type=int, default=128, help="Number of tokens in prompt"
    )
    parser.add_argument(
        "--n-prompts-in-forward-pass",
        type=int,
        default=128,
        help="Number of prompts in forward pass",
    )
    parser.add_argument(
        "--n-features-per-batch",
        type=int,
        default=2,
        help="Number of features per batch",
    )
    parser.add_argument(
        "--start-batch", type=int, default=0, help="Starting batch number"
    )
    parser.add_argument(
        "--end-batch", type=int, default=None, help="Ending batch number"
    )
    parser.add_argument(
        "--use-wandb", action="store_true", help="Use Weights & Biases for logging"
    )
    parser.add_argument(
        "--from-local-sae", action="store_true", help="Load SAE from local path"
    )
    parser.add_argument(
        "--hf-model-path",
        type=str,
        default=None,
        help="Optional: Path to custom HuggingFace model to use instead of default weights",
    )
    parser.add_argument(
        "--prefix-str",
        type=str,
        default=None,
        help="Optional string to prepend to each prompt. Example: --prefix-str '<|im_start|>user\n'",
    )
    parser.add_argument(
        "--no-prepend-bos",
        action="store_false",
        dest="prepend_bos",
        default=None,
        help="Don't prepend BOS token to sequences (overrides SAE default)",
    )
    parser.add_argument(
        "--prepend-bos",
        action="store_true",
        dest="prepend_bos",
        default=None,
        help="Prepend BOS token to sequences (overrides SAE default)",
    )
    parser.add_argument(
        "--show-first-token",
        action="store_true",
        help="Show position 0 in sequences. Use for models without a BOS, where position 0 is text.",
    )
    parser.add_argument(
        "--corrcoef-device",
        type=str,
        default=None,
        help=(
            "Device for the correlated neurons / features sums (default: CPU). A GPU is much faster, "
            "but can change the last rounded digit of a correlation and the order of tied entries."
        ),
    )
    parser.add_argument(
        "--activation-cache-gpu-gb",
        type=float,
        default=0.0,
        help=(
            "GiB of GPU memory for keeping the model activations on the GPU between feature batches "
            "instead of in the on-disk cache (default 0: off). Output is unchanged."
        ),
    )
    parser.add_argument(
        "--tokens-path",
        type=str,
        default=None,
        help="Saved [n_prompts, n_tokens_in_prompt] token tensor to use as the prompts, e.g. chat-formatted text.",
    )
    parser.add_argument(
        "--use-transcoder",
        action="store_true",
        help="If set, load a Transcoder instead of a standard SAE",
    )
    parser.add_argument(
        "--use-skip-transcoder",
        action="store_true",
        help="If set, load a SkipTranscoder instead of a Transcoder/SAE",
    )
    parser.add_argument(
        "--sae-loader",
        "--sae-converter-name",
        dest="sae_converter_name",
        type=str,
        default=None,
        help=(
            "Name of the sae_lens loader/converter to use when loading an SAE "
            "from HuggingFace (passed to SAE.from_pretrained's `converter` arg). "
            "Accepts short registry names from sae_lens' "
            "NAMED_PRETRAINED_SAE_LOADERS (e.g. 'dictionary_learning_1', "
            "'gemma_2', 'sparsify', 'connor_rob_hook_z') as well as the full "
            "function name (e.g. 'dictionary_learning_sae_huggingface_loader_1'). "
            "If omitted, sae_lens infers the loader from the release."
        ),
    )
    parser.add_argument(
        "--ignore-high-activation-norm-multiple",
        type=float,
        default=None,
        help=(
            "If set, filter out activations at token positions whose hidden-state "
            "norm exceeds `median_norm * MULTIPLE` (computed per forward-pass "
            "minibatch). Useful for models like Qwen that have random high-norm "
            "activation sinks. A typical value is 10. Defaults to no filtering."
        ),
    )
    parser.add_argument(
        "--free-unused-model-layers",
        action="store_true",
        help=(
            "If set, replace transformer blocks above the SAE's hook layer "
            "with nn.Identity() after loading to free VRAM. The forward pass "
            "already stops at the hook layer, so those blocks are unused. "
            "W_U / ln_final are preserved for logit-direction calculations. "
            "Works uniformly for any TransformerLens-supported architecture."
        ),
    )
    parser.add_argument(
        "--huggingface",
        action="store_true",
        help="Use HuggingFace Transformers directly instead of TransformerLens. "
        "This enables support for models not available in TransformerLens.",
    )
    parser.add_argument(
        "--model-backend",
        choices=MODEL_BACKENDS,
        default=None,
        help=(
            "How to run the model: 'interp_engine' (the default; see --interp-engine-backend), "
            "'transformer_lens', or 'huggingface' (same as --huggingface)."
        ),
    )
    parser.add_argument(
        "--interp-engine-backend",
        choices=INTERP_ENGINE_BACKENDS,
        default="eager",
        help=(
            "With --model-backend interp_engine: 'eager' (the default: HF transformers under "
            "interp-engine's hooks), 'vllm' (needs `pip install 'interp-engine[vllm]'`), or "
            "'auto' (vLLM if it is installed, supports the architecture and serves the SAE's hook "
            "point, else eager)."
        ),
    )
    parser.add_argument(
        "--interp-engine-gpu-memory-utilization",
        type=float,
        default=DEFAULT_GPU_MEMORY_UTILIZATION,
        help=(
            "Fraction of GPU memory vLLM may preallocate (interp-engine vLLM backend only). "
            "Leave room for the SAE."
        ),
    )
    parser.add_argument(
        "--layer-num",
        type=int,
        default=None,
        help=(
            "Explicit layer index for the SAE's hook. Overrides any value "
            "auto-detected from the SAE config. Required when the SAE's "
            "hook_name does not match the TransformerLens "
            "'blocks.<N>.<hook>' pattern (e.g. HuggingFace-style hook_names "
            "like 'model.language_model.layers.17')."
        ),
    )

    # ------------------------------------------------------------------
    # Neuronpedia bulk-import export flags
    # ------------------------------------------------------------------
    parser.add_argument(
        "--output-neuronpedia-exports",
        action="store_true",
        help=(
            "After generating batch-*.json files, also convert them to the "
            "Neuronpedia bulk-import directory layout (release.jsonl, "
            "model.jsonl, sourceset.jsonl, source.jsonl, plus gzipped "
            "per-batch features and activations). Requires "
            "--neuronpedia-creator-name, --neuronpedia-release-id, "
            "--neuronpedia-release-title, --neuronpedia-release-url, "
            "--neuronpedia-source-set-description, --neuronpedia-model-name, "
            "and --np-set-name."
        ),
    )
    parser.add_argument(
        "--neuronpedia-exports-dir",
        type=str,
        default=None,
        help=(
            "Where to write Neuronpedia bulk-import exports. Defaults to "
            "'<output-dir>/../neuronpedia_exports'. Files end up under "
            "{exports-dir}/{neuronpedia-model-name}/{layer-source_set}/."
        ),
    )
    parser.add_argument(
        "--neuronpedia-creator-name",
        type=str,
        default=None,
        help="Display name of the creator (e.g. your team / org name).",
    )
    parser.add_argument(
        "--neuronpedia-creator-id",
        type=str,
        default=None,
        help=(
            "Neuronpedia creator ID. If omitted, falls back to the "
            "DEFAULT_CREATOR_ID env var, then to a hardcoded default."
        ),
    )
    parser.add_argument(
        "--neuronpedia-release-id",
        type=str,
        default=None,
        help=(
            "Release ID (alphanumeric + dashes). The release is served at "
            "https://[neuronpedia_domain]/[release_id]."
        ),
    )
    parser.add_argument(
        "--neuronpedia-release-title",
        type=str,
        default=None,
        help="Human-readable release title (e.g. 'Gemma 4 SAEs').",
    )
    parser.add_argument(
        "--neuronpedia-release-url",
        type=str,
        default=None,
        help="URL for the release (paper / HuggingFace repo / etc).",
    )
    parser.add_argument(
        "--neuronpedia-source-set-description",
        type=str,
        default=None,
        help=(
            "Human-readable source-set description shown on Neuronpedia "
            "(e.g. 'Residual Stream - 65k')."
        ),
    )
    parser.add_argument(
        "--neuronpedia-model-name",
        type=str,
        default=None,
        help=(
            "Override the model name written to the export. Used as Model.id, "
            "the export '{model_name}/' subdirectory, and modelId on every "
            "feature/activation/source/sourceset row. Required with "
            "--output-neuronpedia-exports."
        ),
    )
    parser.add_argument(
        "--neuronpedia-hf-weights-repo-id",
        type=str,
        default=None,
        help="HuggingFace repo ID for the SAE weights. Defaults to --sae-set.",
    )
    parser.add_argument(
        "--neuronpedia-hf-weights-path",
        type=str,
        default=None,
        help="HuggingFace path to the SAE weights folder. Defaults to --sae-path.",
    )
    parser.add_argument(
        "--neuronpedia-zero-out-bos-token",
        action="store_true",
        help=(
            "Zero out activations on '<bos>' / '<|endoftext|>' tokens in the "
            "exported activations. Useful for models like Gemma 2 that "
            "weren't trained with a BOS token."
        ),
    )

    args = parser.parse_args()

    cfg = NeuronpediaRunnerConfig(
        sae_set=args.sae_set,
        sae_path=args.sae_path,
        np_set_name=args.np_set_name,
        np_sae_id_suffix=args.np_sae_id_suffix,
        from_local_sae=args.from_local_sae,
        huggingface_dataset_path=args.dataset_path,
        sae_dtype=args.sae_dtype,
        model_dtype=args.model_dtype,
        outputs_dir=args.output_dir,
        sparsity_threshold=args.sparsity_threshold,
        prefix_str=args.prefix_str,
        prepend_bos=args.prepend_bos,
        n_prompts_total=args.n_prompts,
        n_tokens_in_prompt=args.n_tokens_in_prompt,
        n_prompts_in_forward_pass=args.n_prompts_in_forward_pass,
        n_features_at_a_time=args.n_features_per_batch,
        start_batch=args.start_batch,
        end_batch=args.end_batch,
        use_wandb=args.use_wandb,
        hf_model_path=args.hf_model_path,
        use_transcoder=args.use_transcoder,
        use_skip_transcoder=args.use_skip_transcoder,
        sae_converter_name=args.sae_converter_name,
        use_huggingface=args.huggingface,
        model_backend=args.model_backend,
        interp_engine_backend=args.interp_engine_backend,
        interp_engine_gpu_memory_utilization=args.interp_engine_gpu_memory_utilization,
        layer=args.layer_num,
        ignore_high_activation_norm_multiple=args.ignore_high_activation_norm_multiple,
        show_first_token=args.show_first_token,
        corrcoef_device=args.corrcoef_device,
        activation_cache_gpu_gb=args.activation_cache_gpu_gb,
        tokens_path=args.tokens_path,
        free_unused_model_layers=args.free_unused_model_layers,
        output_neuronpedia_exports=args.output_neuronpedia_exports,
        neuronpedia_exports_dir=args.neuronpedia_exports_dir,
        neuronpedia_creator_name=args.neuronpedia_creator_name,
        neuronpedia_creator_id=args.neuronpedia_creator_id,
        neuronpedia_release_id=args.neuronpedia_release_id,
        neuronpedia_release_title=args.neuronpedia_release_title,
        neuronpedia_release_url=args.neuronpedia_release_url,
        neuronpedia_source_set_description=args.neuronpedia_source_set_description,
        neuronpedia_model_name=args.neuronpedia_model_name,
        neuronpedia_hf_weights_repo_id=args.neuronpedia_hf_weights_repo_id,
        neuronpedia_hf_weights_path=args.neuronpedia_hf_weights_path,
        neuronpedia_zero_out_bos_token=args.neuronpedia_zero_out_bos_token,
    )

    runner = NeuronpediaRunner(cfg)
    runner.run()


if __name__ == "__main__":
    main()
