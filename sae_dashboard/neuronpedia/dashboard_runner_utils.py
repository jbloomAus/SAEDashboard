"""
Helpers shared by the Neuronpedia vector and neuron runners: device defaults, prompt
generation, prefix/suffix handling, vocab decoding and the dashboard layout.
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Set, Tuple

import torch
from sae_lens import ActivationsStore
from tqdm import tqdm

from sae_dashboard.components_config import (
    ActsHistogramConfig,
    Column,
    FeatureTablesConfig,
    LogitsHistogramConfig,
    LogitsTableConfig,
    SequencesConfig,
)
from sae_dashboard.layout import SaeVisLayoutConfig
from sae_dashboard.neuronpedia.neuronpedia_runner import HTML_ANOMALIES
from sae_dashboard.utils_fns import decode_byte_level_token, is_byte_level_tokenizer

OUT_OF_RANGE_TOKEN = "<|outofrange|>"
RUN_SETTINGS_FILE = "run_settings.json"
DEFAULT_FALLBACK_DEVICE = "cpu"


@dataclass
class Devices:
    encoder: str
    model: str
    model_n_devices: int
    activation_store: str
    device_count: int


def resolve_devices(
    encoder_device: Optional[str],
    model_device: Optional[str],
    model_n_devices: Optional[int],
    activation_store_device: Optional[str],
) -> Devices:
    """Fill in unset devices: MPS if available, else CUDA (encoder on the last GPU), else CPU."""
    device_count = 1
    if torch.backends.mps.is_available():
        default = "mps"
        encoder_device = encoder_device or default
    elif torch.cuda.is_available():
        default = "cuda"
        device_count = torch.cuda.device_count()
        if device_count > 1:
            encoder_device = encoder_device or f"cuda:{device_count - 1}"
            model_n_devices = model_n_devices or (device_count - 1)
        encoder_device = encoder_device or default
    else:
        default = "cpu"
        encoder_device = encoder_device or default
    return Devices(
        encoder=encoder_device,
        model=model_device or default,
        model_n_devices=model_n_devices or 1,
        activation_store=activation_store_device or default,
        device_count=device_count,
    )


def make_token_store(
    model: Any,
    dataset_path: str,
    hook_name: str,
    d_in: int,
    context_size: int,
    prepend_bos: bool,
    device: str,
    dtype: str,
    hook_head_index: Optional[int] = None,
) -> ActivationsStore:
    """An ActivationsStore used only to stream tokenised prompts from a dataset."""
    return ActivationsStore(
        model=model,
        dataset=dataset_path,
        streaming=True,
        hook_name=hook_name,
        hook_head_index=hook_head_index,
        context_size=context_size,
        d_in=d_in,
        n_sequences_in_buffer=16,  # unused: we only read tokens
        total_training_tokens=10**9,
        store_batch_size_prompts=8,
        train_batch_size_tokens=4096,
        prepend_bos=prepend_bos,
        normalize_activations="none",
        device=torch.device(device),
        dtype=dtype,
    )


def _hash_tensor(tensor: torch.Tensor) -> Tuple[int, ...]:
    return tuple(tensor.cpu().numpy().flatten().tolist())


def generate_unique_tokens(
    activations_store: ActivationsStore,
    n_prompts: int,
    shuffle: bool = True,
    prepend_tokens: Optional[torch.Tensor] = None,
    replace_first_token: bool = True,
) -> torch.Tensor:
    """
    Collect ``n_prompts`` unique prompts from the store.

    If ``prepend_tokens`` is given (e.g. a chat template), it is put in front of each prompt and
    the prompt is trimmed back to the context size. ``replace_first_token`` drops the prompt's
    first token (the BOS) first, for when the template brings its own BOS.
    """
    all_tokens_list = []
    unique_sequences: Set[Tuple[int, ...]] = set()
    context_size = activations_store.context_size
    # Keep drawing batches until we have enough unique prompts (duplicates are skipped, so a
    # fixed number of draws could come up short).
    pbar = tqdm(total=n_prompts, desc="Collecting unique prompts")
    while len(all_tokens_list) < n_prompts:
        batch_tokens = activations_store.get_batch_tokens()
        if shuffle:
            batch_tokens = batch_tokens[torch.randperm(batch_tokens.shape[0])]

        n_before = len(all_tokens_list)
        for seq in batch_tokens:
            seq_hash = _hash_tensor(seq)
            if seq_hash in unique_sequences:
                continue
            unique_sequences.add(seq_hash)
            if prepend_tokens is not None:
                body = seq[1:] if replace_first_token else seq
                seq = torch.cat([prepend_tokens.to(seq.device), body])[:context_size]
            all_tokens_list.append(seq.unsqueeze(0))
        pbar.update(len(all_tokens_list) - n_before)
    pbar.close()

    all_tokens = torch.cat(all_tokens_list, dim=0)[:n_prompts]
    if shuffle:
        all_tokens = all_tokens[torch.randperm(all_tokens.shape[0])]
    return all_tokens


def add_prefix_suffix_to_tokens(
    tokens: torch.Tensor,
    tokenizer: Any,
    prefix_str: Optional[str],
    suffix_str: Optional[str],
) -> torch.Tensor:
    """Prepend/append fixed strings to every prompt, keeping the prompt length unchanged."""
    if prefix_str is None and suffix_str is None:
        return tokens
    original_length = tokens.shape[1]
    prefix_tokens = tokenizer.encode(prefix_str) if prefix_str is not None else []
    suffix_tokens = tokenizer.encode(suffix_str) if suffix_str is not None else []

    keep_length = original_length - len(prefix_tokens) - len(suffix_tokens)
    if keep_length <= 0:
        raise ValueError("Prefix and suffix are too long for the given tokens.")
    tokens = tokens[:, :keep_length]

    if prefix_str:
        prefix = torch.tensor(prefix_tokens).to(tokens.device)
        tokens = torch.cat([prefix.unsqueeze(0).repeat(tokens.shape[0], 1), tokens], 1)
    if suffix_str:
        suffix = torch.tensor(suffix_tokens).to(tokens.device)
        tokens = torch.cat([tokens, suffix.unsqueeze(0).repeat(tokens.shape[0], 1)], 1)

    if tokens.shape[1] != original_length:
        raise ValueError(
            f"Token length changed: expected {original_length}, got {tokens.shape[1]}"
        )
    return tokens


def build_vocab_dict(tokenizer: Any, vocab_size: int) -> Dict[int, str]:
    """Token id -> display string (byte-level vocabs decoded, others HTML_ANOMALIES-fixed)."""
    vocab: Dict[str, int] = tokenizer.vocab
    vocab_dict: Dict[int, str] = {}
    byte_level = is_byte_level_tokenizer(tokenizer)
    for k, v in vocab.items():
        if byte_level:
            vocab_dict[v] = decode_byte_level_token(k)
            continue
        modified_key = k
        for anomaly, replacement in HTML_ANOMALIES.items():
            modified_key = modified_key.replace(anomaly, replacement)
        vocab_dict[v] = modified_key
    for i in range(len(vocab_dict), vocab_size):
        vocab_dict[i] = OUT_OF_RANGE_TOKEN
    return vocab_dict


def special_token_ids(tokenizer: Any) -> set[int]:
    return {
        tok_id
        for tok_id in (
            tokenizer.pad_token_id,
            tokenizer.bos_token_id,
            tokenizer.eos_token_id,
        )
        if tok_id is not None
    }


def dashboard_layout(
    n_quantiles: int, top_acts_group_size: int, quantile_group_size: int
) -> SaeVisLayoutConfig:
    return SaeVisLayoutConfig(
        columns=[
            Column(
                SequencesConfig(
                    stack_mode="stack-all",
                    buffer=None,  # type: ignore
                    compute_buffer=True,
                    n_quantiles=n_quantiles,
                    top_acts_group_size=top_acts_group_size,
                    quantile_group_size=quantile_group_size,
                ),
                ActsHistogramConfig(),
                LogitsHistogramConfig(),
                LogitsTableConfig(),
                FeatureTablesConfig(n_rows=3),
            )
        ]
    )


def load_or_generate_tokens(
    tokens_file: str | Path,
    generate: Any,
    tokens_path: Optional[str] = None,
    expected_shape: Optional[Tuple[int, int]] = None,
) -> torch.Tensor:
    """Load tokens from ``tokens_path`` / ``tokens_file`` or call ``generate()`` and save them."""
    if tokens_path is not None:
        print(f"Loading tokens from {tokens_path}")
        tokens = torch.load(tokens_path)
        if expected_shape is not None and tuple(tokens.shape) != expected_shape:
            raise ValueError(
                f"tokens_path has shape {tuple(tokens.shape)}, expected {expected_shape}"
            )
    elif os.path.isfile(tokens_file):
        print("Tokens exist, loading them.")
        tokens = torch.load(tokens_file)
    else:
        print("Tokens don't exist, making them.")
        tokens = generate()
        torch.save(tokens, tokens_file)
    return tokens


def write_run_settings(outputs_dir: str, settings: Dict[str, Any]) -> None:
    with open(os.path.join(outputs_dir, RUN_SETTINGS_FILE), "w") as f:
        json.dump(settings, f, indent=4, default=str)


def make_output_dir(base_dir: str, subdir: str) -> str:
    outputs_dir = Path(base_dir).joinpath(subdir)
    if outputs_dir.exists() and outputs_dir.is_file():
        raise ValueError(
            f"Error: Output directory {outputs_dir.as_posix()} exists and is a file."
        )
    outputs_dir.mkdir(parents=True, exist_ok=True)
    return str(outputs_dir)
