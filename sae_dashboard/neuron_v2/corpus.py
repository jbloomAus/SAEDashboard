"""The shared v2 text corpus and each model's token files.

Layout of a corpus directory:
  docs.parquet               doc_id, (source,) text
  removed_docs.json          {"docs": [...], "reason": "..."}: documents left out of every run
  <model>/tokens.npy         uint32, all documents concatenated
  <model>/offsets.npy        int64, n_docs + 1
  <model>/vocab.json         decoded string for each token id
"""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

from sae_dashboard.neuron_v2.constants import TOKEN_BUDGET

Arr = npt.NDArray[Any]
MAX_TOK = 1024


def load_corpus(path: str, model: str, max_tokens: int = 0) -> tuple[Arr, Arr, int]:
    """Return tokens (uint32, memory-mapped), offsets (int64) and the number of documents to use."""
    toks = np.load(f"{path}/{model}/tokens.npy", mmap_mode="r")
    offs = np.load(f"{path}/{model}/offsets.npy")
    n = len(offs) - 1
    if max_tokens:
        n = int(np.searchsorted(offs, max_tokens))
        n = max(1, min(n, len(offs) - 1))
    return toks, offs, n


def select_docs(
    offs: Arr,
    n_docs: int,
    exclude: list[int] | None = None,
    shard: int = 0,
    num_shards: int = 1,
) -> tuple[Arr, Arr]:
    """Documents of the run (non-empty, not excluded) and this shard's share of them.

    Returns (all_docs, shard_docs). Shard s gets every num_shards-th document from s on.
    """
    all_docs = np.arange(n_docs)
    if exclude:
        all_docs = np.setdiff1d(all_docs, np.asarray(exclude, dtype=np.int64))
    all_docs = all_docs[offs[all_docs + 1] > offs[all_docs]]
    return all_docs, all_docs[shard::num_shards]


def plan_batches(offs: Arr, doc_ids: Arr, budget: int = TOKEN_BUDGET) -> list[Arr]:
    """Group documents (longest first) into batches with B * max_len <= budget."""
    lens = offs[doc_ids + 1] - offs[doc_ids]
    order = doc_ids[np.argsort(-lens, kind="stable")]
    batches: list[Arr] = []
    cur: list[int] = []
    cur_max = 0
    for d in order:
        L = int(offs[d + 1] - offs[d])
        m = max(cur_max, L)
        if cur and m * (len(cur) + 1) > budget:
            batches.append(np.asarray(cur))
            cur, m = [], L
        cur.append(int(d))
        cur_max = m
    if cur:
        batches.append(np.asarray(cur))
    return batches


def make_batch(
    toks: Arr, offs: Arr, docs: Arr, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Right-padded input_ids, attention mask, lengths, doc ids and the valid-token mask.

    A token is valid (counted) if it is inside its document and not at position 0.
    """
    lens = (offs[docs + 1] - offs[docs]).astype(np.int64)
    T = int(lens.max())
    ids = np.zeros((len(docs), T), dtype=np.int64)
    for i, d in enumerate(docs):
        ids[i, : lens[i]] = toks[offs[d] : offs[d + 1]]
    ids_t = torch.from_numpy(ids).to(device, non_blocking=True)
    lens_t = torch.from_numpy(lens).to(device)
    ar = torch.arange(T, device=device)
    attn = (ar[None] < lens_t[:, None]).long()
    valid = (ar[None] < lens_t[:, None]) & (ar[None] >= 1)
    docs_t = torch.from_numpy(docs.astype(np.int32)).to(device)
    return ids_t, attn, lens_t, docs_t, valid


def load_removed(path: str | None) -> dict[str, Any] | None:
    """Read a removed_docs.json file, or None."""
    if not path:
        return None
    with open(path) as f:
        return json.load(f)


def tokenize_corpus(
    corpus: str,
    model: str,
    tokenizer: Any,
    prepend_bos: bool,
    max_tok: int = MAX_TOK,
    batch: int = 2000,
) -> int:
    """Write CORPUS/<model>/{tokens,offsets}.npy and vocab.json from docs.parquet.

    Each document is cut to max_tok tokens (a BOS token, if any, included), as
    ``build_corpus.py`` does. Returns the number of tokens.
    """
    import pyarrow.parquet as pq

    texts: list[str] = pq.read_table(f"{corpus}/docs.parquet", columns=["text"])[
        "text"
    ].to_pylist()
    os.makedirs(f"{corpus}/{model}", exist_ok=True)
    bos: list[int] = [tokenizer.bos_token_id] if prepend_bos else []
    if prepend_bos and tokenizer.bos_token_id is None:
        raise ValueError("The tokenizer has no BOS token")
    lens: list[int] = []
    chunks: list[Arr] = []
    for i in range(0, len(texts), batch):
        enc = tokenizer(texts[i : i + batch], add_special_tokens=False)["input_ids"]
        for ids in enc:
            ids = (bos + list(ids))[:max_tok]
            chunks.append(np.asarray(ids, dtype=np.uint32))
            lens.append(len(ids))
    offsets = np.zeros(len(lens) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(lens)
    np.save(f"{corpus}/{model}/tokens.npy", np.concatenate(chunks))
    np.save(f"{corpus}/{model}/offsets.npy", offsets)
    vocab = [tokenizer.decode([i]) for i in range(len(tokenizer))]
    with open(f"{corpus}/{model}/vocab.json", "w") as f:
        json.dump(vocab, f, ensure_ascii=False)
    return int(offsets[-1])
