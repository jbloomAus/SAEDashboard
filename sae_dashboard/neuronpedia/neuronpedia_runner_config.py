from dataclasses import dataclass
from typing import Any, Dict, List, Optional

DEFAULT_SPARSITY_THRESHOLD = -6


@dataclass
class NeuronpediaRunnerConfig:
    sae_set: str
    sae_path: str
    outputs_dir: str
    np_sae_id_suffix: Optional[str] = (
        None  # this is the __[np_sae_id_suffix] after the SAE Set
    )
    np_set_name: Optional[str] = None
    from_local_sae: bool = False
    sparsity_threshold: int = DEFAULT_SPARSITY_THRESHOLD
    huggingface_dataset_path: str = ""

    # ACTIVATION STORE PARAMETERS
    # token pars
    n_prompts_total: int = 24576
    n_tokens_in_prompt: int = 128
    n_prompts_in_forward_pass: int = 32

    # batching
    n_features_at_a_time: int = 128
    quantile_feature_batch_size: int = 64
    start_batch: int = 0
    end_batch: Optional[int] = None

    # quantiles
    n_quantiles: int = 5
    top_acts_group_size: int = 20
    quantile_group_size: int = 5

    # additional calculations
    use_dfa: bool = False

    model_dtype: str = ""
    sae_dtype: str = ""
    model_id: Optional[str] = None
    layer: Optional[int] = None

    sae_device: str | None = None
    activation_store_device: str | None = None
    model_device: str | None = None
    model_n_devices: int | None = None
    use_wandb: bool = False

    shuffle_tokens: bool = True
    prefix_str: Optional[str] = None
    suffix_str: Optional[str] = None
    ignore_positions: Optional[List[int]] = None
    prepend_bos: Optional[bool] = None  # Override SAE default if specified

    # If set, filter out activations at token positions whose hidden-state norm
    # exceeds `median_norm * ignore_high_activation_norm_multiple` (computed
    # per forward-pass minibatch). Useful for models like Qwen which exhibit
    # random, unpredictable high-norm activation "sinks" hundreds of tokens
    # into the sequence that otherwise dominate max activating examples and
    # correlation statistics. A typical value is 10. None disables filtering.
    ignore_high_activation_norm_multiple: Optional[float] = None
    # Show position 0 in sequences. For models without a BOS, where position 0 is text.
    show_first_token: bool = False
    # Device for the correlated neurons / features sums. None keeps them on the CPU (byte-identical to
    # earlier versions); a GPU is much faster but can change the last rounded digit of a correlation.
    corrcoef_device: Optional[str] = None
    # GiB of GPU memory for keeping the model's activations on the GPU between feature batches, instead of
    # writing them to the on-disk activation cache and reading them back for every batch. 0 disables it.
    activation_cache_gpu_gb: float = 0.0

    # A saved [n_prompts, n_tokens_in_prompt] token tensor to use as the prompts, for
    # example chat-formatted text. The dataset path is then only the export label.
    tokens_path: Optional[str] = None

    # If True, replace transformer blocks above the SAE's hook layer with
    # ``nn.Identity()`` after loading the model. This frees VRAM since those
    # blocks are never executed (the forward pass already uses
    # ``stop_at_layer=hook_layer + 1`` in the TransformerLens wrapper). The
    # embedding, ``ln_final``, and ``unembed`` (``W_U``) layers are preserved
    # for logit-direction calculations. Defaults to False to preserve the
    # previous behaviour; enable to reduce memory usage when generating
    # dashboards for SAEs on early/middle layers of large models.
    free_unused_model_layers: bool = False

    hf_model_path: Optional[str] = None

    # If true, we load a Transcoder (inherits from SAE) instead of a standard SAE.
    use_transcoder: bool = False

    # If true, we load a SkipTranscoder (inherits from Transcoder) instead.
    use_skip_transcoder: bool = False

    # Optional sae_lens loader/converter name used when loading SAEs from
    # HuggingFace (passed to SAE.from_pretrained's `converter` arg). Accepts a
    # short registry name from sae_lens' NAMED_PRETRAINED_SAE_LOADERS
    # (e.g. "dictionary_learning_1", "gemma_2", "sparsify",
    # "connor_rob_hook_z") or the full function name exported by
    # sae_lens.loading.pretrained_sae_loaders (e.g.
    # "dictionary_learning_sae_huggingface_loader_1"). If None, sae_lens infers
    # the loader from the release.
    sae_converter_name: Optional[str] = None

    # HuggingFace mode - use HuggingFace Transformers directly instead of TransformerLens
    use_huggingface: bool = False

    # Model backend: "interp_engine", "transformer_lens" or "huggingface". None means
    # "huggingface" if use_huggingface is set, else "interp_engine".
    model_backend: Optional[str] = None
    # interp-engine only: "eager" (the default: HF transformers under interp-engine's hooks, the
    # same numbers on every machine), "vllm", or "auto" (vLLM when it is installed and can serve
    # the run, else eager).
    interp_engine_backend: str = "eager"
    # interp-engine vLLM only: the fraction of GPU memory vLLM preallocates. Leave room for the SAE.
    interp_engine_gpu_memory_utilization: float = 0.5
    # Set by the runner when the model loads: the interp-engine backend actually used, and why.
    interp_engine_resolved_backend: Optional[str] = None
    interp_engine_backend_reason: Optional[str] = None

    # ------------------------------------------------------------------
    # Neuronpedia bulk-import export options
    # ------------------------------------------------------------------
    # When True, after generating ``batch-*.json`` files, the runner will
    # additionally convert them to the Neuronpedia bulk-import directory
    # layout (release.jsonl / model.jsonl / sourceset.jsonl / source.jsonl
    # plus gzipped per-batch features and activations). See
    # ``sae_dashboard.neuronpedia.neuronpedia_export`` for details.
    output_neuronpedia_exports: bool = False

    # Where to write the converted exports. Defaults to
    # ``{outputs_dir}/../neuronpedia_exports`` when None.
    neuronpedia_exports_dir: Optional[str] = None

    # Author / release metadata. Required when ``output_neuronpedia_exports``
    # is True.
    neuronpedia_creator_name: Optional[str] = None
    neuronpedia_creator_id: Optional[str] = None  # falls back to env var
    neuronpedia_release_id: Optional[str] = None
    neuronpedia_release_title: Optional[str] = None
    neuronpedia_release_url: Optional[str] = None
    neuronpedia_source_set_description: Optional[str] = None

    # Model name written to the export. Used as ``Model.id``, the export
    # ``{model_name}/`` subdirectory, and ``modelId`` on every Feature /
    # Activation / Source / SourceSet row. Required when
    # ``output_neuronpedia_exports`` is True.
    neuronpedia_model_name: Optional[str] = None

    # Override values for the Source row. Defaults to ``sae_set`` /
    # ``sae_path`` respectively when None.
    neuronpedia_hf_weights_repo_id: Optional[str] = None
    neuronpedia_hf_weights_path: Optional[str] = None

    # If True, zero out activations on tokens matching ``<bos>`` /
    # ``<|endoftext|>`` in the exported activations. Useful for models like
    # Gemma 2 that weren't trained with a BOS token.
    neuronpedia_zero_out_bos_token: bool = False

    # Values for the exported Model row, by column name, for example
    # {"displayName": "Gemma 3 4B", "layers": 34}. The runner fills in
    # ``layers``, ``dimension`` and ``neuronsPerLayer`` from the loaded model's
    # config; values here win over those.
    neuronpedia_model_fields: Optional[Dict[str, Any]] = None


@dataclass
class NeuronpediaVectorRunnerConfig:
    # Vector loading parameters
    outputs_dir: str  # Where to save outputs
    vector_names: Optional[List[str]] = None  # Names for each vector (optional)

    # Token generation parameters
    n_prompts_total: int = 24576
    n_tokens_in_prompt: int = 128
    n_prompts_in_forward_pass: int = 32
    # Whether prompts start with BOS. This runner setting decides, not VectorSet.prepend_bos:
    # callers (e.g. Neuronpedia's generate-dashboards-as-vectors.py) build VectorSets with
    # prepend_bos=False while relying on prompts having a BOS. With a chat-template prefix the
    # BOS is replaced by the template.
    prepend_bos: bool = True
    prepend_chat_template_text: Optional[str] = None

    # Batching parameters
    n_vectors_at_a_time: int = 128  # Similar to n_features_at_a_time
    quantile_vector_batch_size: int = 64
    start_batch: int = 0
    end_batch: Optional[int] = None

    # additional calculations
    use_dfa: bool = False
    include_original_vectors_in_output: bool = False
    activation_thresholds: Optional[dict[int, float | int]] = None
    # Quantile parameters for activation analysis
    n_quantiles: int = 5
    top_acts_group_size: int = 30
    quantile_group_size: int = 5

    # Correlations between each vector and every unit of the hook (see VectorVisConfig).
    compute_neuron_correlations: bool = True
    # Cache model activations on disk between vector batches (cached_activations/...).
    cache_activations: bool = True

    # Device and dtype settings
    model_dtype: str = ""
    vector_dtype: str = ""
    model_id: Optional[str] = None
    layer: Optional[int] = None
    activation_store_device: str | None = None
    model_device: Optional[str] = None
    vector_device: Optional[str] = None
    model_n_devices: Optional[int] = None

    # Dataset parameters
    huggingface_dataset_path: str = ""

    # Additional settings
    use_wandb: bool = False
    shuffle_tokens: bool = True
    prefix_str: Optional[str] = None
    suffix_str: Optional[str] = None
    ignore_positions: Optional[List[int]] = None

    # Neuronpedia bulk-import export, as on NeuronpediaRunnerConfig. With
    # ``output_neuronpedia_exports`` the runner converts its batch files to
    # ``{neuronpedia_exports_dir}/{model}/{layer}-{np_set_name}/`` when it is done, with
    # each vector on its feature row (for steering). ``neuronpedia_model_name``
    # defaults to the VectorSet's model name.
    np_set_name: Optional[str] = None
    output_neuronpedia_exports: bool = False
    neuronpedia_exports_dir: Optional[str] = None
    neuronpedia_creator_name: Optional[str] = None
    neuronpedia_creator_id: Optional[str] = None
    neuronpedia_release_id: Optional[str] = None
    neuronpedia_release_title: Optional[str] = None
    neuronpedia_release_url: Optional[str] = None
    neuronpedia_source_set_description: Optional[str] = None
    neuronpedia_model_name: Optional[str] = None
    # For the Source row: where the vectors came from.
    neuronpedia_hf_weights_repo_id: Optional[str] = None
    neuronpedia_hf_weights_path: Optional[str] = None
    neuronpedia_zero_out_bos_token: bool = False
    # Model row values by column name; the runner fills in layers, dimension and
    # neuronsPerLayer from the loaded model, and these win over those.
    neuronpedia_model_fields: Optional[Dict[str, Any]] = None


@dataclass
class NeuronpediaNeuronRunnerConfig:
    """Config for ``NeuronpediaNeuronRunner`` (MLP-neuron dashboards in the batch-*.json format)."""

    outputs_dir: str
    model_name: str = ""  # TransformerLens model name (unused if a model is passed in)
    huggingface_dataset_path: str = ""

    # Which neurons. hook_template is formatted with {layer}; layers=None means all layers.
    hook_template: str = "blocks.{layer}.mlp.hook_post"
    layers: Optional[List[int]] = None
    neuron_start: int = 0
    neuron_end: Optional[int] = None  # exclusive; None means d_in
    # 1 = most positive examples, -1 = most negative (activations negated).
    activation_sign: int = 1

    # Token generation parameters
    n_prompts_total: int = 24576
    n_tokens_in_prompt: int = 128
    n_prompts_in_forward_pass: int = 32
    prepend_bos: bool = True
    prepend_chat_template_text: Optional[str] = None
    tokens_path: Optional[str] = (
        None  # saved [n_prompts, n_tokens] tensor to use instead
    )
    shuffle_tokens: bool = True
    prefix_str: Optional[str] = None
    suffix_str: Optional[str] = None
    ignore_positions: Optional[List[int]] = None

    # Batching
    n_neurons_at_a_time: int = 128
    quantile_neuron_batch_size: int = 64
    start_batch: int = 0
    end_batch: Optional[int] = None

    # Dashboard contents
    n_quantiles: int = 5
    top_acts_group_size: int = 30
    quantile_group_size: int = 5
    activation_thresholds: Optional[dict[int, float | int]] = None
    # Correlated-neurons table: O(n_neurons_at_a_time * d_in) memory; turn off for huge layers.
    compute_neuron_correlations: bool = True
    # Cache hook activations on disk between neuron batches. Off by default: MLP activations
    # are wide (n_prompts * n_tokens * d_mlp values per layer).
    cache_activations: bool = False
    # For hook_pre / hook_pre_linear, use the neuron's W_out row as its logit direction.
    approximate_pre_output_directions: bool = True

    # Device and dtype settings
    model_dtype: str = "float32"
    neuron_dtype: str = "float32"
    model_device: Optional[str] = None
    neuron_device: Optional[str] = None
    model_n_devices: Optional[int] = None
    activation_store_device: Optional[str] = None
    model_from_pretrained_kwargs: Optional[Dict[str, Any]] = None

    # Filled in by the runner
    model_id: Optional[str] = None
    layer: Optional[int] = None
    np_set_name: Optional[str] = (
        None  # sae_set written to batch files (default "neurons")
    )
