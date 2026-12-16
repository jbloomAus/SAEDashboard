"""Shared helpers for the Inkling 2 Mini scripts."""

from __future__ import annotations

import os

import torch
from transformers import (
    AutoModelForImageTextToText,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

MODEL_ID = os.environ.get("INKLING_MODEL", "thinkingmachines/Inkling-2-Mini")


def load_inkling(
    device: str = "cuda", dtype: torch.dtype = torch.bfloat16
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, dtype=dtype, device_map=device
    )
    model.eval()
    model.requires_grad_(False)
    return model, tokenizer
