import json
import random
import re
from dataclasses import dataclass, field
from typing import (
    Any,
    Callable,
    Iterable,
    Literal,
    Optional,
    Sequence,
    Type,
    TypeVar,
    overload,
)

import einops
import numpy as np
import torch
from dataclasses_json import dataclass_json
from eindex import eindex
from jaxtyping import Bool, Float, Int
from sae_lens import ActivationsStore
from torch import Tensor
from tqdm import tqdm
from transformer_lens.utilities import to_numpy
from transformers import PreTrainedTokenizerBase

T = TypeVar("T")

# from rich.progress import ProgressColumn, Task # MofNCompleteColumn
# from rich.text import Text
# from rich.table import Column


def get_tokens(
    activations_store: ActivationsStore,
    n_prompts: int,
) -> Tensor:
    all_tokens_list = []
    pbar = tqdm(range(n_prompts))
    for _ in pbar:
        batch_tokens = activations_store.get_batch_tokens()
        batch_tokens = batch_tokens[torch.randperm(batch_tokens.shape[0])][
            : batch_tokens.shape[0]
        ]
        all_tokens_list.append(batch_tokens)

    all_tokens = torch.cat(all_tokens_list, dim=0)
    all_tokens = all_tokens[torch.randperm(all_tokens.shape[0])]
    return all_tokens


def has_duplicate_rows(tensor: torch.Tensor) -> bool:
    """
    Check if a 2D tensor has any duplicate rows, with special handling for MPS devices.

    Args:
        tensor (torch.Tensor): A 2D tensor to check for duplicate rows.

    Returns:
        bool: True if there are duplicate rows, False otherwise.

    Raises:
        ValueError: If the input tensor is not 2D.
    """
    if tensor.dim() != 2:
        raise ValueError("Input tensor must be 2D")

    if tensor.device.type == "mps":
        # Alternative strategy for MPS devices
        # Convert to CPU and use a different approach
        tensor_cpu = tensor.cpu()

        # Convert each row to a tuple (hashable) and count occurrences
        row_tuples = [tuple(row.tolist()) for row in tensor_cpu]
        from collections import Counter

        counts = Counter(row_tuples)

        # Check if any row appears more than once
        return any(count > 1 for count in counts.values())
    else:
        # Original strategy for other devices
        _, counts = torch.unique(tensor, dim=0, return_counts=True)
        return bool(torch.any(counts > 1))


def get_device() -> torch.device:
    """
    Helper function to return the correct device (cuda, mps, or cpu).
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    return device


# # Depreciated - we no longer use a global device variable
# device = get_device()

Arr = np.ndarray

MAIN = __name__ == "__main__"


def create_iterator(
    iterator: Iterable[T], verbose: bool, desc: str | None = None
) -> Iterable[T]:
    """
    Returns an iterator, useful for reducing code repetition.
    """
    return tqdm(iterator, desc=desc, leave=False) if verbose else iterator


def k_largest_indices(
    x: Float[Tensor, "rows cols"],
    k: int,
    largest: bool = True,
    buffer: tuple[int, int] | None = (5, -5),
) -> Int[Tensor, "k 2"]:
    """
    Args:
        x:
            2D array of floats (these will be the values of feature activations or losses for each
            token in our batch)
        k:
            Number of indices to return
        largest:
            Whether to return the indices for the largest or smallest values
        buffer:
            Positions to avoid at the start / end of the sequence, i.e. we can include the slice buffer[0]: buffer[1].
            If None, then we use all sequences

    Returns:
        The indices of the top or bottom `k` elements in `x`. In other words, output[i, :] is the (row, column) index of
        the i-th largest/smallest element in `x`.
    """
    if buffer is None:
        buffer = (0, x.size(1))
    x = x[:, buffer[0] : buffer[1]]
    indices = x.flatten().topk(k=k, largest=largest).indices
    rows = indices // x.size(1)
    cols = indices % x.size(1) + buffer[0]
    return torch.stack((rows, cols), dim=1)


def sample_unique_indices(
    large_number: int, small_number: int
) -> Int[Tensor, "small_number"]:
    """
    Samples a small number of unique indices from a large number of indices.

    This is more efficient than using `torch.permutation`, because we don't need to shuffle everything.
    """
    sampled_indices = random.sample(range(large_number), small_number)
    return torch.Tensor(sampled_indices).to(torch.int64)


def random_range_indices(
    x: Float[Tensor, "batch seq"],
    k: int,
    bounds: tuple[float, float],
    buffer: tuple[int, int] | None = (5, -5),
) -> Int[Tensor, "k 2"]:
    """
    Args:
        x:
            2D array of floats (these will be the values of feature activations or losses for each
            token in our batch)
        k:
            Number of indices to return
        bounds:
            The range of values to consider (so we can get quantiles)
        buffer:
            Positions to avoid at the start / end of the sequence, i.e. we can include the slice buffer[0]: buffer[1]

    Returns:
        Same thing as k_largest_indices, but the difference is that we're using quantiles rather than top/bottom k.
    """
    if buffer is None:
        buffer = (0, x.size(1))

    # Limit x, because our indices (bolded words) shouldn't be too close to the left/right of sequence
    x = x[:, buffer[0] : buffer[1]]

    # Creat a mask for where x is in range, and get the indices as a tensor of shape (k, 2)
    mask = (bounds[0] <= x) & (x <= bounds[1])
    indices = torch.stack(torch.where(mask), dim=-1)

    # If we have more indices than we need, randomly select k of them

    if len(indices) > k:
        indices = indices[sample_unique_indices(len(indices), k)]

    # Adjust indices to account for the buffer
    return indices + torch.tensor([0, buffer[0]]).to(indices.device)


# TODO - solve the `get_decode_html_safe_fn` issue
# The verion using `tokenizer.decode` is much slower, but Stefan's raised issues about it not working correctly for e.g.
# Cyrillic characters. I think patching the `vocab_dict` in some way is the best solution.

# def get_decode_html_safe_fn(tokenizer, html: bool = False) -> Callable[[int | list[int]], str | list[str]]:
#     '''
#     Creates a tokenization function on single integer token IDs, which is HTML-friendly.
#     '''
#     def decode(token_id: int | list[int]) -> str | list[str]:
#         '''
#         Check this is a single token
#         '''
#         if isinstance(token_id, int):
#             str_tok = tokenizer.decode(token_id)
#             return process_str_tok(str_tok, html=html)
#         else:
#             str_toks = tokenizer.batch_decode(token_id)
#             return [process_str_tok(str_tok, html=html) for str_tok in str_toks]

#     return decode


def get_decode_html_safe_fn(
    tokenizer: PreTrainedTokenizerBase, html: bool = False
) -> Callable[[int | list[int]], str | list[str]]:
    vocab_dict = {v: k for k, v in tokenizer.vocab.items()}  # type: ignore
    if is_byte_level_tokenizer(tokenizer):
        # Byte-level vocab strings (GPT-2, Qwen, Llama 3) show non-ASCII text as
        # mapped bytes, e.g. "èĻ½çĦ¶" for "虽然". Decode those, but keep whitespace in
        # its "Ġ"/"Ċ"/"ĉ" form so HTML_ANOMALIES renders it as for ASCII tokens.
        vocab_dict = {
            v: (_decode_keeping_whitespace(k) if _has_non_ascii_byte(k) else k)
            for v, k in vocab_dict.items()
        }

    def decode(token_id: int | list[int]) -> str | list[str]:
        """
        Check this is a single token
        """
        if isinstance(token_id, int):
            str_tok = vocab_dict.get(token_id, "UNK")
            return process_str_tok(str_tok, html=html)
        else:
            if isinstance(token_id, torch.Tensor):
                token_id = token_id.tolist()
            return [decode(tok) for tok in token_id]  # type: ignore

    return decode


# # Code to test this function:
# from transformer_lens import HookedTransformer
# model = HookedTransformer.from_pretrained("gelu-1l")
# unsafe_token = "<"
# unsafe_token_id = model.tokenizer.encode(unsafe_token, return_tensors="pt")[0].item() # type: ignore
# assert get_decode_html_safe_fn(model.tokenizer)(unsafe_token_id) == "<"
# assert get_decode_html_safe_fn(model.tokenizer, html=True)(unsafe_token_id) == "&lt;"


HTML_CHARS = {
    "\\": "&bsol;",
    "<": "&lt;",
    ">": "&gt;",
    ")": "&#41;",
    "(": "&#40;",
    "[": "&#91;",
    "]": "&#93;",
    "{": "&#123;",
    "}": "&#125;",
}
HTML_ANOMALIES = {
    "âĢĶ": "&mdash;",
    "âĢĵ": "&ndash;",
    "âĢĭ": "&#8203;",
    "âĢľ": "&ldquo;",
    "âĢĿ": "&rdquo;",
    "âĢĺ": "&lsquo;",
    "âĢĻ": "&rsquo;",
    "Ġ": "&nbsp;",
    "Ċ": "&bsol;n",
    "ĉ": "&bsol;t",
}
HTML_ANOMALIES_REVERSED = {
    "&mdash": "—",
    "&ndash": "–",
    # "&#8203": "​", # TODO: this is actually zero width space character. what's the best way to represent it?
    "&ldquo": "“",
    "&rdquo": "”",
    "&lsquo": "‘",
    "&rsquo": "’",
    "&nbsp;": " ",
    "&bsol;": "\\",
}
HTML_QUOTES = {
    "'": "&apos;",
    '"': "&quot;",
}
HTML_ALL = {**HTML_CHARS, **HTML_QUOTES, " ": "&nbsp;"}

HTML_ALL_REVERSED = {
    **{v: k for k, v in HTML_CHARS.items()},
    **HTML_ANOMALIES_REVERSED,
}

# torch.quantile crashes if you pass a tensor with more than 16 million elements
# see: https://github.com/pytorch/pytorch/issues/64947
MAX_QUANTILE = 2**24 - 1


def process_str_tok(str_tok: str, html: bool = True) -> str:
    """
    Takes a string token, and does the necessary formatting to produce the right HTML output. There are 2 things that
    might need to be changed:

        (1) Anomalous chars like Ġ should be replaced with their normal Python string representations
            e.g. "Ġ" -> " "
        (2) Special HTML characters like "<" should be replaced with their HTML representations
            e.g. "<" -> "&lt;", or " " -> "&nbsp;"

    We always do (1), the argument `html` determines whether we do (2) as well.
    """
    for k, v in HTML_ANOMALIES.items():
        str_tok = str_tok.replace(k, v)

    if html:
        # Get rid of the quotes and apostrophes, and replace them with their HTML representations
        for k, v in HTML_QUOTES.items():
            str_tok = str_tok.replace(k, v)
        # repr turns \n into \\n, while slicing removes the quotes from the repr
        str_tok = repr(str_tok)[1:-1]

        # Apply the map from special characters to their HTML representations
        for k, v in HTML_CHARS.items():
            str_tok = str_tok.replace(k, v)

    return str_tok


def unprocess_str_tok(str_tok: str) -> str:
    """
    Performs the reverse of the `process_str_tok` function, i.e. maps from HTML representations back to their original
    characters. This is useful when e.g. our string is inside a <code>...</code> element, because then we have to use
    the literal characters.
    """
    for k, v in HTML_ALL_REVERSED.items():
        str_tok = str_tok.replace(k, v)

    return str_tok


@overload
def to_str_tokens(
    decode_fn: Callable[[int | list[int]], str | list[str]],
    tokens: int,
) -> str: ...


@overload
def to_str_tokens(
    decode_fn: Callable[[int | list[int]], str | list[str]],
    tokens: list[int],
) -> list[str]: ...


def to_str_tokens(
    decode_fn: Callable[[int | list[int]], str | list[str]],
    tokens: int | list[int] | torch.Tensor,
) -> str | Any:
    """
    Helper function which converts tokens to their string representations, but (if tokens is a tensor) keeps
    them in the same shape as the original tensor (i.e. nested lists).
    """
    # Deal with the int case separately
    if isinstance(tokens, int):
        return decode_fn(tokens)

    # If the tokens are a (possibly nested) list, turn them into a tensor
    if isinstance(tokens, list):
        tokens = torch.tensor(tokens)

    # Get flattened list of tokens
    str_tokens = [decode_fn(t) for t in tokens.flatten().tolist()]

    # Reshape
    return np.reshape(str_tokens, tokens.shape).tolist()


class TopK:
    """
    This function implements a version of torch.topk over the last dimension. It offers the following:

        (1) Nicer type signatures (the default obj returned by torck.topk isn't well typed)
        (2) Helper functions for indexing & other standard tensor operations like .ndim, .shape, etc.
        (3) An efficient topk calculation, which doesn't bother applying it to the zero elements of a tensor.
    """

    values: Arr
    indices: Arr

    def __init__(
        self,
        tensor: Float[Tensor, "... d"],
        k: int,
        largest: bool = True,
        tensor_mask: Bool[Tensor, "..."] | None = None,
    ):
        self.k = k
        self.largest = largest
        self.values, self.indices = self.topk(tensor, tensor_mask)

    def __getitem__(self, item: int) -> "TopK":
        new_topk = TopK.__new__(TopK)
        new_topk.k = self.k
        new_topk.largest = self.largest
        new_topk.values = self.values[item]
        new_topk.indices = self.indices[item]
        return new_topk

    def __len__(self) -> int:
        return len(self.values)

    @property
    def ndim(self) -> int:
        return self.values.ndim

    @property
    def shape(self) -> tuple[int]:
        return tuple(self.values.shape)  # type: ignore

    def numel(self) -> int:
        return self.values.size

    def topk(  # type: ignore
        self,
        tensor: Float[Tensor, "... d"],
        tensor_mask: Bool[Tensor, "..."] | None = None,
    ) -> tuple[Arr, Arr]:
        """
        This is an efficient version of `torch.topk(..., dim=-1)`. It saves time by only doing the topk calculation over
        the bits of `tensor` where `tensor_mask=True`. This is useful when `tensor` is very sparse, e.g. it has shape
        (batch, seq, d_vocab) and its elements are zero if the corresponding token has feature activation zero. In this
        case, we don't want to waste time taking topk over a tensor of zeros.
        """
        # If no tensor mask is provided, then we just return the topk values and indices
        if tensor_mask is None or not tensor_mask.any():
            k = min(self.k, tensor.shape[-1])
            topk = tensor.topk(k=k, largest=self.largest)
            return to_numpy(topk.values), to_numpy(topk.indices)

        # Get the topk of the tensor, but only computed over the values of the tensor which are nontrivial
        if tensor_mask.shape != tensor.shape[:-1]:
            raise ValueError("Error: unexpected shape for tensor mask.")
        tensor_nontrivial_values = tensor[tensor_mask]  # shape [rows d]
        k = min(self.k, tensor_nontrivial_values.shape[-1])
        k = self.k
        topk = tensor_nontrivial_values.topk(
            k=k, largest=self.largest
        )  # shape [rows k]

        # Get an array of indices and values (with unimportant elements) which we'll index into using the topk object
        topk_shape = (*tensor_mask.shape, k)
        topk_indices = torch.zeros(
            topk_shape, device=tensor.device, dtype=torch.long
        )  # ).long()  # shape [... k]
        topk_indices[tensor_mask] = topk.indices
        topk_values = torch.zeros(
            topk_shape, device=tensor.device, dtype=tensor.dtype
        )  # shape [... k]
        topk_values[tensor_mask] = topk.values

        return to_numpy(topk_values), to_numpy(topk_indices)


def _rounded_ticks(step: float, n: int) -> list[float]:
    """
    `[round(step * i, 1) for i in range(1, n + 1)]`, built run by run.

    When a histogram's range is under 0.3 the tick step collapses to 1e-6, and `n` can reach the tens of thousands
    (or more) for a single histogram. `round(step * i, 1)` is monotone in `i`, so equal values form contiguous runs:
    we find where each run ends by bisection and repeat its value, which gives the same list in far fewer steps.
    """
    if n <= 64:
        return [round(step * i, 1) for i in range(1, n + 1)]
    out: list[float] = []
    i = 1
    while i <= n:
        value = round(step * i, 1)
        # Last index in [i, n] whose rounded tick still equals `value`
        lo, hi = i, n
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if round(step * mid, 1) == value:
                lo = mid
            else:
                hi = mid - 1
        out.extend([value] * (lo - i + 1))
        i = lo + 1
    return out


def merge_lists(*lists: Iterable[T]) -> list[T]:
    """
    Merges a bunch of lists into a single list.
    """
    return [item for sublist in lists for item in sublist]


def extract_and_remove_scripts(html_content: str) -> tuple[str, str]:
    """
    Extracts JavaScript from script tags in the HTML content, and returns it as a single string,
    along with the original content with the script tags removed.
    """
    # Pattern to find <script>...</script> tags and capture content inside
    pattern = r"<script[^>]*>(.*?)</script>"

    # Find all script tags and extract content
    scripts = re.findall(pattern, html_content, re.DOTALL)

    # Remove script tags from the original content
    html_without_scripts = re.sub(pattern, "", html_content, flags=re.DOTALL)

    # Join extracted JavaScript code
    javascript = "\n".join(scripts)

    return javascript, html_without_scripts


def pad_with_zeros(
    x: list[float],
    n: int,
    side: Literal["left", "right"] = "left",
) -> list[float]:
    """
    Pads a list with zeros to make it the correct length.
    """
    if len(x) > n:
        raise ValueError("Error: x must have fewer than n elements.")

    if side == "right":
        return x + [0.0] * (n - len(x))
    else:
        return [0.0] * (n - len(x)) + x


# This defines the number of decimal places we'll use. It's assumed to refer to values in the range [0, 1] rather than
# pct, e.g. precision of 5 would be 99.497% = 0.99497. In other words, decimal_places = precision - 2.

SYMMETRIC_RANGES_AND_PRECISIONS: list[tuple[list[float], int]] = [
    ([0.0, 0.01], 5),
    ([0.01, 0.05], 4),
    ([0.05, 0.95], 3),
    ([0.95, 0.99], 4),
    ([0.99, 1.0], 5),
]
ASYMMETRIC_RANGES_AND_PRECISIONS: list[tuple[list[float], int]] = [
    ([0.0, 0.95], 3),
    ([0.95, 0.99], 4),
    ([0.99, 1.0], 5),
]


@dataclass_json
@dataclass
class FeatureStatistics:
    """
    This object (which used to be called QuantileCalculator) stores stats about a dataset.

    The quantiles are a bit complicated because we store a higher precision for values closer to 100%. Most of the
    other stats are pretty straightforward.

    We create these objects using the `create` method. We assume data supplid is 2D, where each row is a different
    dataset that we want to compute the stats for.
    """

    # Stats: max, frac_nonzero, skew, kurtosis
    max: list[float] = field(default_factory=list)
    frac_nonzero: list[float] = field(default_factory=list)
    skew: list[float] = field(default_factory=list)
    kurtosis: list[float] = field(default_factory=list)

    # Quantile data
    quantile_data: list[list[float]] = field(default_factory=list)
    quantiles: list[float] = field(default_factory=list)
    ranges_and_precisions: list[tuple[list[float], int]] = field(
        default_factory=lambda: ASYMMETRIC_RANGES_AND_PRECISIONS
    )

    @property
    def aggdata(
        self,
        precision: int = 5,
    ) -> dict[str, list[float]]:
        return {
            "max": [round(x, precision) for x in self.max],
            "frac_nonzero": [round(x, precision) for x in self.frac_nonzero],
            "skew": [round(x, precision) for x in self.skew],
            "kurtosis": [round(x, precision) for x in self.kurtosis],
        }

    @classmethod
    def create(
        cls,
        data: Optional[torch.Tensor] = None,
        ranges_and_precisions: list[
            tuple[list[float], int]
        ] = ASYMMETRIC_RANGES_AND_PRECISIONS,
        batch_size: Optional[int] = None,
    ) -> "FeatureStatistics":
        """Calculates various statistics for a tensor of activations.

        Args:
            data: A tensor of activations; should be shape (n_features, n_samples (n_prompts * n_prompt_tokens)).
            ranges_and_precisions: A list of tuples of the form (range, precision).
            batch_size: The feature batch size to use for processing the acts. Reduce this if you encounter OOM errors.

        Returns:
            A FeatureStatistics object.
        """
        if not batch_size:
            batch_size = 0 if data is None else data.shape[0]

        # Generate quantiles from the ranges_and_precisions list
        quantiles = []
        for r, p in ranges_and_precisions:
            start, end = r
            step = 10**-p
            quantiles.extend(np.arange(start, end - 0.5 * step, step))

        # If data is None, then set the quantiles and quantile_data to None, and return
        if data is None:
            return cls(
                max=[],
                frac_nonzero=[],
                skew=[],
                kurtosis=[],
                quantile_data=[],
                quantiles=[round(q, 6) for q in quantiles + [1.0]],
                ranges_and_precisions=ranges_and_precisions,
            )

        # Process data in batches
        n_features = data.shape[0]
        _max = []
        frac_nonzero = []
        quantile_data = []

        for i in range(0, n_features, batch_size):
            batch = data[i : min(i + batch_size, n_features)]

            _max.extend(batch.max(dim=-1).values.tolist())
            frac_nonzero.extend((batch.abs() > 1e-6).float().mean(dim=-1).tolist())

            quantiles_tensor = torch.tensor(
                quantiles, dtype=batch.dtype, device=batch.device
            )

            batch_quantile_data = torch.quantile(
                batch[:, :MAX_QUANTILE].to(torch.float32),
                quantiles_tensor.to(torch.float32),
                dim=-1,
            )

            quantile_data.extend(batch_quantile_data.T.tolist())

        quantiles = [round(q, 6) for q in quantiles + [1.0]]
        quantile_data = [[round(q, 6) for q in qd] for qd in quantile_data]

        # Strip out the quantile data prefixes which are all zeros
        for i, qd in enumerate(quantile_data):
            first_nonzero = next(
                (i for i, x in enumerate(qd) if abs(x) > 1e-6), len(qd)
            )
            quantile_data[i] = qd[first_nonzero:]

        return cls(
            max=_max,
            frac_nonzero=frac_nonzero,
            skew=[],  # Placeholder for skew calculation
            kurtosis=[],  # Placeholder for kurtosis calculation
            quantile_data=quantile_data,
            quantiles=quantiles,
            ranges_and_precisions=ranges_and_precisions,
        )

    def update(self, other: "FeatureStatistics"):
        """
        Merges two FeatureStatistics objects together (changing self inplace). This is useful when we're batching our
        calculations over different groups of features, and we want to merge them together at the end.

        Note, we also deal with the special case where self has no data.
        """
        if self.ranges_and_precisions != other.ranges_and_precisions:
            raise ValueError(
                "Error: can't merge two FeatureStatistics objects with different ranges."
            )

        self.max.extend(other.max)
        self.frac_nonzero.extend(other.frac_nonzero)
        self.skew.extend(other.skew)
        self.kurtosis.extend(other.kurtosis)
        self.quantiles.extend(other.quantiles)
        self.quantile_data.extend(other.quantile_data)

    def get_quantile(
        self,
        values: Float[Tensor, "batch *data_dim"],
        batch_indices: list[int] | None = None,
    ) -> tuple[Float[Tensor, "batch *data_dim"], Int[Tensor, "batch *data_dim"]]:
        """
        Args:
            values:
                Tensor of values for which we want to compute the quantiles. If this is 1D then it is interpreted as a
                single value for each dataset (i.e. for each row of the reference data), if it's 2D then it's a row of
                values for each dataset.
            batch_indices:
                If not None, then this should be a list of batch indices we're actually using, in other words we should
                index `self.quantiles` down to only these indices. This is useful because often we're only doing this
                calculation on a small set of features (the ones which are non-zero).

        Returns:
            quantiles:
                The quantiles of `values` within the respective rows of the reference data.
            precisions:
                The precision of the quantiles (i.e. how many decimal places we're accurate to).
        """
        rp = self.ranges_and_precisions
        ranges = torch.tensor([r[0] for (r, _p) in rp] + [1.0]).to(values.device)
        precisions = torch.tensor([rp[0][1]] + [p for (_r, p) in rp] + [rp[-1][1]]).to(
            values.device
        )

        # For efficient storage, we remove the zeros from quantile_data (it may start with zeros). So when converting it
        # back to a tensor, we need to pad it with zeros again.
        n_buckets = len(self.quantiles) - 1
        quantiles = torch.tensor(self.quantiles).to(values.device)
        quantile_data = torch.tensor(
            [pad_with_zeros(x, n_buckets) for x in self.quantile_data]
        ).to(values.device)

        values_is_1d = values.ndim == 1
        if values_is_1d:
            values = values.unsqueeze(1)

        # Get an object to slice into the tensor (along batch dimension)
        my_slice = slice(None) if batch_indices is None else batch_indices

        # Find the quantiles of these values (i.e. the values between 0 and 1)
        quantile_indices = torch.searchsorted(
            quantile_data[my_slice], values
        )  # shape [batch data_dim]
        quantiles = quantiles[quantile_indices]

        # Also get the precisions (which we do using a separate searchsorted, only over the range dividers)
        precision_indices = torch.searchsorted(
            ranges, quantiles
        )  # shape [batch data_dim]
        precisions = precisions[precision_indices]

        # If values was 1D, we want to return the result as 1D also (for convenience)
        if values_is_1d:
            quantiles = quantiles.squeeze(1)
            precisions = precisions.squeeze(1)

        return quantiles, precisions


# Example usage
if MAIN:
    # 2D data: each row represents the activations data of a different feature. We set some of it to zero, so we can
    # test the "JSON doesn't store zeros" feature of the FeatureStatistics class.
    device = get_device()
    N = 100_000
    data = torch.stack(
        [torch.rand(N).masked_fill(torch.rand(N) < 0.5, 0.0), torch.rand(N)]
    ).to(device)
    qc = FeatureStatistics.create(data)
    print(f"Total datapoints stored = {sum(len(x) for x in qc.quantile_data):_}")
    print(f"Total datapoints used to compute quantiles = {data.numel():_}\n")

    # 2D values tensor: each row applies to a different dataset
    values = torch.tensor([[0.0, 0.005, 0.02, 0.25], [0.75, 0.98, 0.995, 1.0]]).to(
        device
    )
    quantiles, precisions = qc.get_quantile(values)

    print("When 50% of data is 0, and 50% is Unif[0, 1]")
    for v, q, p in zip(values[0], quantiles[0], precisions[0]):
        print(f"Value: {v:.3f}, Precision: {p}, Quantile: {q:.{p-2}%}")
    print("\nWhen 100% of data is Unif[0, 1]")
    for v, q, p in zip(values[1], quantiles[1], precisions[1]):
        print(f"Value: {v:.3f}, Precision: {p}, Quantile: {q:.{p-2}%}")


def split_string(
    input_string: str,
    str1: str,
    str2: str,
) -> tuple[str, str]:
    if not (str1 in input_string and str2 in input_string):
        raise ValueError("Error: str1 and str2 must be in input_string")
    pattern = f"({re.escape(str1)}.*?){re.escape(str2)}"
    match = re.search(pattern, input_string, flags=re.DOTALL)
    if match:
        between_str1_str2 = match.group(1)
        remaining_string = input_string.replace(between_str1_str2, "")
        return between_str1_str2, remaining_string
    else:
        return "", input_string


# Example usage
if MAIN:
    input_string = "The quick brown fox jumps over the lazy dog"
    str1 = "quick"
    str2 = "jumps"
    print(split_string(input_string, str1, str2))

    input_string = (
        "Before table <!-- Logits table --> Table <!-- Logits histogram --> After table"
    )
    str1 = r"<!-- Logits table -->"
    str2 = r"<!-- Logits histogram -->"
    print(split_string(input_string, str1, str2))


def apply_indent(
    text: str,
    prefix: str,
    first_line_indented: bool = True,
) -> str:
    """
    Indents a string at every new line (e.g. by spaces or tabs). This is useful for formatting when we're dumping things
    into an HTML file.

    Args:
        text:
            The text to indent
        prefix:
            The string to add at the start of each line
        first_line_indented:
            Whether the first line should be indented. If False, then the first line will be left as it is.
    """
    text_indented = "\n".join(prefix + line for line in text.strip().split("\n"))
    if not first_line_indented:
        text_indented = text_indented[len(prefix) :]

    return text_indented


def deep_union(
    dict1: dict[Any, Any], dict2: dict[Any, Any], path: str = ""
) -> dict[Any, Any]:
    """
    Returns a deep union of dictionaries (recursive operation). In other words, if `dict1` and `dict2` have the same
    keys then the value of that key will be the deep union of the values.

    Also, base case where one of the values is a list: we concatenate the lists together

    Examples:
        # Normal union
        deep_union({1: 2}, {3: 4}) == {1: 2, 3: 4}

        # 1-deep union
        deep_union(
            {1: {2: [3, 4]}},
            {1: {3: [3, 4]}}
        ) == {1: {2: [3, 4], 3: [3, 4]}}

        # 2-deep union
        assert deep_union(
            {"x": {"y": {"z": 1}}},
            {"x": {"y": {"w": 2}}},
        ) == {"x": {"y": {"z": 1, "w": 2}}}

        # list concatenation
        assert deep_union(
            {"x": [1, 2]},
            {"x": [3, 4]},
        ) == {"x": [1, 2, 3, 4]}

    The `path` accumulates the key/value paths from the recursive calls, so that we can see the full dictionary path
    which caused problems (not just the end-nodes).
    """
    result = dict1.copy()

    # For each new key & value in dict2
    for key2, value2 in dict2.items():
        # If key not in result, then we have a simple case: just add it to the result
        if key2 not in result:
            result[key2] = value2

        # If key in result, both should values be either dicts (then we recursively merge) or lists (then we concat). If
        # not, then we throw an error unconditionally (even if values are the same).
        else:
            value1 = result[key2]

            # Both dicts
            if isinstance(value1, dict) and isinstance(value2, dict):
                result[key2] = deep_union(value1, value2, path=f"{path}[{key2!r}]")

            # Both lists
            elif isinstance(value1, list) and isinstance(value2, list):
                result[key2] = value1 + value2

            # Error
            else:
                path1 = f"dict{path}[{key2!r}] = {value1!r}"
                path2 = f"dict{path}[{key2!r}] = {value2!r}"
                raise ValueError(f"Merge failed. Conflicting paths:\n{path1}\n{path2}")

    return result


if MAIN:
    # Normal union
    assert deep_union({1: 2}, {3: 4}) == {1: 2, 3: 4}

    # 1-deep union
    assert deep_union({1: {2: [3, 4]}}, {1: {3: [3, 4]}}) == {1: {2: [3, 4], 3: [3, 4]}}

    # 2-deep union
    assert deep_union(
        {"x": {"y": {"z": 1}}},
        {"x": {"y": {"w": 2}}},
    ) == {"x": {"y": {"z": 1, "w": 2}}}

    # list concatenation
    assert deep_union(
        {"x": [1, 2]},
        {"x": [3, 4]},
    ) == {"x": [1, 2, 3, 4]}


# class RollingStats:
#     '''
#     This class helps us compute rolling stats of a dataset as we feed in activations, without ever having to store the
#     entire batch in data.
#     '''
#     def __init__(self):
#         self.n = 0
#         self.x_sum = 0.0
#         self.x2_sum = 0.0
#         self.x3_sum = 0.0
#         self.x4_sum = 0.0
#         self.frac_nonzero = 0.0
#         self.max = 0.0

#     def update(self, x: Tensor):
#         x_frac_nonzero = x.nonzero().size(0) / x.numel()
#         x_n = x.numel()
#         self.frac_nonzero = (self.n * self.frac_nonzero + x_n * x_frac_nonzero) / (self.n + x_n)
#         self.n += x.numel()
#         self.x_sum += x.sum().item()
#         self.x2_sum += x.pow(2).sum().item()
#         self.x3_sum += x.pow(3).sum().item()
#         self.x4_sum += x.pow(4).sum().item()
#         self.max = max(self.max, x.max().item())

#     @property
#     def skew(self) -> float:
#         raise NotImplementedError

#     @property
#     def kurtosis(self) -> float:
#         raise NotImplementedError


class RollingCorrCoef:
    """
    This class helps compute corrcoef (Pearson & cosine sim) between 2 batches of vectors, without having to store the
    entire batch in memory.

    How exactly does it work? We exploit the formula below (x, y assumed to be vectors here), which writes corrcoefs in
    terms of scalars which can be computed on a rolling basis.

        cos_sim(x, y) = xy_sum / ((x2_sum ** 0.5) * (y2_sum ** 0.5))

        pearson_corrcoef(x, y) = num / denom
            num = n * xy_sum - x_sum * y_sum
            denom = (n * x2_sum - x_sum ** 2) ** 0.5 * (n * y2_sum - y_sum ** 2) ** 0.5

    This class batches this computation, i.e. x.shape = (X, N), y.shape = (Y, N), where (for example) we have:
        N = batch_size * seq_len, i.e. it's the number of datapoints we have
        x = features of our original encoder
        y = features of our encoder-B, or neurons of our original model (the thing we're topk-ing over)

    So we can e.g. compute the correlation coefficients for every combination of feature in encoder and model neurons,
    then take topk to find the most correlated neurons for each feature.
    """

    def __init__(
        self,
        indices: list[int] | None = None,
        with_self: bool = False,
        dtype: torch.dtype = torch.float32,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        """
        Args:
            indices: list[int]
                If supplied, we map y indices (from 0 to y.shape) to these values. Useful when we're working with e.g.
                a dataset which didn't start from 0, and we want the "true indices".
            with_self: bool
                If True, then we take X and Y as coming from the same dataset. This saves us some computation, and it
                also means we exclude the diagonal from final topk (since correlation with self is always 1).
        """
        self.n = 0
        self.X = None
        self.Y = None
        self.indices = indices
        self.with_self = with_self
        self.dtype = dtype
        self.device = device

    def update(self, x: Float[Tensor, "X N"], y: Float[Tensor, "Y N"]) -> None:
        # Get values of x and y, and check for consistency with each other & with previous values
        if not (x.ndim == 2 and y.ndim == 2):
            raise ValueError("Both x and y should be 2D")
        X, Nx = x.shape
        Y, Ny = y.shape
        if Nx != Ny:
            raise ValueError(
                "Error: x and y should have the same size in the last dimension"
            )
        if self.with_self and X != Y:
            raise ValueError(
                "If with_self is True, then x and y should be the same shape"
            )
        if self.X is not None and X != self.X:
            raise ValueError(
                "Error: updating a corrcoef object with different sized dataset."
            )
        if self.Y is not None and Y != self.Y:
            raise ValueError(
                "Error: updating a corrcoef object with different sized dataset."
            )
        self.X = X
        self.Y = Y

        x = x.to(dtype=self.dtype, device=self.device)
        y = y.to(dtype=self.dtype, device=self.device)

        batch_n = x.shape[-1]
        if batch_n == 0:
            return

        # Accumulate 1D means and centered sums of squares in float64 where supported
        # (MPS lacks float64) so constant/high-offset vectors do not accrue rounding drift,
        # while keeping the 2D cross-covariance matrix in self.dtype.
        acc_dtype = torch.float64 if x.device.type != "mps" else self.dtype
        x_acc = x.to(dtype=acc_dtype)
        x_batch_mean = x_acc.mean(dim=-1)
        x_centered_acc = x_acc - x_batch_mean.unsqueeze(-1)
        x_batch_m2 = (x_centered_acc * x_centered_acc).sum(dim=-1)
        x_centered = x_centered_acc.to(dtype=self.dtype)

        if self.with_self:
            y_batch_mean = x_batch_mean
            y_centered = x_centered
            y_batch_m2 = x_batch_m2
        else:
            y_acc = y.to(dtype=acc_dtype)
            y_batch_mean = y_acc.mean(dim=-1)
            y_centered_acc = y_acc - y_batch_mean.unsqueeze(-1)
            y_batch_m2 = (y_centered_acc * y_centered_acc).sum(dim=-1)
            y_centered = y_centered_acc.to(dtype=self.dtype)

        xy_batch_cov = einops.einsum(x_centered, y_centered, "X N, Y N -> X Y")

        # Update centered moments via Chan's parallel variance/covariance algorithm
        if self.n == 0:
            self.n = batch_n
            self.x_mean = x_batch_mean
            self.x_m2 = x_batch_m2
            self.xy_cov = xy_batch_cov
            if not self.with_self:
                self.y_mean = y_batch_mean
                self.y_m2 = y_batch_m2
        else:
            new_n = self.n + batch_n
            scale = (self.n * batch_n) / new_n
            delta_x = x_batch_mean - self.x_mean
            self.x_mean = self.x_mean + delta_x * (batch_n / new_n)
            self.x_m2 = self.x_m2 + x_batch_m2 + (delta_x * delta_x) * scale

            if self.with_self:
                delta_y = delta_x
            else:
                delta_y = y_batch_mean - self.y_mean
                self.y_mean = self.y_mean + delta_y * (batch_n / new_n)
                self.y_m2 = self.y_m2 + y_batch_m2 + (delta_y * delta_y) * scale

            self.xy_cov = (
                self.xy_cov
                + xy_batch_cov
                + (torch.outer(delta_x, delta_y) * scale).to(dtype=self.dtype)
            )
            self.n = new_n

    def corrcoef(
        self,
    ) -> tuple[Float[Tensor, "X Y"], Float[Tensor, "X Y"]]:
        """
        Computes the correlation coefficients between x and y, using the formulae given in the class docstring.
        """
        if self.with_self:
            y_mean = self.x_mean
            y_m2 = self.x_m2
        else:
            y_mean = self.y_mean
            y_m2 = self.y_m2

        # Compute cosine sim from centered moments and means
        x2_sum = self.x_m2 + self.n * (self.x_mean * self.x_mean)
        y2_sum = y_m2 + self.n * (y_mean * y_mean)
        cossim_numer = self.xy_cov + (
            self.n * torch.outer(self.x_mean, y_mean)
        ).to(dtype=self.dtype)
        cossim_denom = (
            torch.outer(torch.sqrt(x2_sum), torch.sqrt(y2_sum)).to(dtype=self.dtype)
            + 1e-6
        )
        cossim = cossim_numer / cossim_denom

        # Compute pearson corrcoef directly from centered moments
        pearson_numer = self.xy_cov
        pearson_denom = (
            torch.outer(torch.sqrt(self.x_m2), torch.sqrt(y_m2)).to(dtype=self.dtype)
            + 1e-6
        )
        pearson = pearson_numer / pearson_denom

        # If with_self, we exclude the diagonal
        if self.with_self:
            d = cossim.shape[0]
            cossim[range(d), range(d)] = 0.0
            pearson[range(d), range(d)] = 0.0

        return pearson, cossim

    def topk_pearson(
        self,
        k: int,
        largest: bool = True,
    ) -> tuple[list[list[int]], list[list[float]], list[list[float]]]:
        """
        Takes topk of the pearson corrcoefs over the y-dimension (e.g. giving us the most correlated neurons or most
        correlated encoder-B features for each encoder feature).

        Args:
            k: int
                Number of top indices to take (usually 3, for the left-hand tables)
            largest: bool
                If True, then we take the largest k indices. If False, then we take the smallest k indices.

        Returns:
            pearson_indices: list[list[int]]
                y-indices which are most correlated with each x-index (in terms of pearson corrcoef)
            pearson_values: list[list[float]]
                Values of pearson corrcoef for each of the topk indices
            cossim_values: list[list[float]]
                Values of cosine similarity for each of the topk indices
        """
        # Get correlation coefficient, using the formula from corrcoef method
        pearson, cossim = self.corrcoef()

        # Get the top pearson values
        pearson_topk = TopK(tensor=pearson, k=k, largest=largest)  # shape (X, k)

        # Get the cossim values for the top pearson values, i.e. cossim_values[X, k] = cossim[X, pearson_indices[X, k]]
        cossim_values = eindex(cossim, pearson_topk.indices, "X [X k]")

        # If we've supplied indices, use them to offset the returned pearson topk indices
        indices = pearson_topk.indices.tolist()
        if self.indices is not None:
            indices = [[self.indices[i] for i in x] for x in indices]

        return indices, pearson_topk.values.tolist(), cossim_values.tolist()


@dataclass_json
@dataclass
class HistogramData:
    """
    This class contains all the data necessary to construct a single histogram (e.g. the logits or feat acts histogram).
    See diagram in readme:

        https://github.com/callummcdougall/sae_vis#data_storing_fnspy

    We don't need to store the entire `data` tensor, so we initialize instances of this class using the `from_data`
    method, which computes statistics from the input data tensor then discards it.

        bar_heights: The height of each bar in the histogram
        bar_values: The value of each bar in the histogram
        tick_vals: The tick values we want to use for the histogram
    """

    bar_heights: list[float] = field(default_factory=list)
    bar_values: list[float] = field(default_factory=list)
    tick_vals: list[float] = field(default_factory=list)
    title: str | None = None

    @classmethod
    def from_data(
        cls: Type[T],
        data: Tensor,
        n_bins: int,
        tickmode: Literal["ints", "5 ticks"],
        title: str | None,
    ) -> T:
        """
        Args:
            data: 1D tensor of data which will be turned into histogram
            n_bins: Number of bins in the histogram
            line_posn: list of possible positions of vertical lines we want to put on the histogram

        Returns a HistogramData object, with data computed from the inputs. This is to support the goal of only storing
        the minimum necessary data (and making it serializable, for JSON saving).
        """
        # There might be no data, if the feature never activates
        if data.numel() == 0:
            return cls()

        # Get min and max of data
        max_value = data.max().item()
        min_value = data.min().item()

        # Calculate the heights of each bin
        bar_heights = torch.histc(data, bins=n_bins).int().tolist()
        return cls.from_bar_heights(  # pyright: ignore[reportAttributeAccessIssue]
            bar_heights=bar_heights,
            min_value=min_value,
            max_value=max_value,
            n_bins=n_bins,
            tickmode=tickmode,
            title=title,
        )

    @classmethod
    def from_bar_heights(
        cls: Type[T],
        bar_heights: list[int],
        min_value: float,
        max_value: float,
        n_bins: int,
        tickmode: Literal["ints", "5 ticks"],
        title: str | None,
    ) -> T:
        """
        Builds the histogram from precomputed bin counts and the data's min / max. `from_data` uses this, and so does
        the batched path in `batched_histogram_counts`, so both produce the same bar values and ticks.
        """
        # Divide range up into 40 bins
        bin_size = (max_value - min_value) / n_bins
        bin_edges = torch.linspace(min_value, max_value, n_bins + 1)
        bar_values = [round(x, 5) for x in (bin_edges[:-1] + bin_size / 2).tolist()]

        # Choose tickvalues
        # TODO - improve this, it's currently a bit hacky (currently I only use the 5 ticks mode)
        if tickmode not in ["ints", "5 ticks"]:
            raise ValueError(f"tickmode must be 'ints' or '5 ticks', got {tickmode!r}")
        if tickmode == "ints":
            top_tickval = int(max_value)
            tick_vals = torch.arange(0, top_tickval + 1, 1).tolist()
        elif tickmode == "5 ticks":
            # Ticks chosen in multiples of 0.1, set to ensure the longer side of {positive, negative} is 3 ticks long
            if max_value > -min_value:
                tickrange = 0.1 * int(1e-4 + max_value / (3 * 0.1)) + 1e-6
                num_positive_ticks = 3
                num_negative_ticks = int(-min_value / tickrange)
            else:
                tickrange = 0.1 * int(1e-4 + -min_value / (3 * 0.1)) + 1e-6
                num_negative_ticks = 3
                num_positive_ticks = int(max_value / tickrange)
            # Tick values = merged list of negative ticks, zero, positive ticks, each rounded to 1 decimal place
            negative_ticks = _rounded_ticks(-tickrange, num_negative_ticks)
            negative_ticks.reverse()
            tick_vals = merge_lists(
                negative_ticks,
                [round(0, 1)],  # zero (always is a tick)
                _rounded_ticks(tickrange, num_positive_ticks),
            )

        return cls(  # type: ignore
            bar_heights=bar_heights,  # type: ignore
            bar_values=bar_values,  # type: ignore
            tick_vals=tick_vals,  # type: ignore
            title=title,  # type: ignore
        )


@torch.inference_mode()
def batched_histogram_counts(
    data: Float[Tensor, "rows n"],
    n_bins: int,
    valid: Bool[Tensor, "rows n"] | None = None,
) -> tuple[list[list[int]], list[float], list[float], list[int]]:
    """
    Per-row `torch.histc(row[valid_row], bins=n_bins)` for every row at once.

    On CUDA this reproduces CUDA histc exactly (same float32 arithmetic for the bin index, the last bin closed at the
    top, and the `min == max` case widened by 1 on each side), so the counts match calling histc row by row. Other
    devices' histc kernels bin differently (the CPU one searches the bin edges), so there we call histc per row. Rows
    with no valid elements get empty counts.

    Returns:
        counts: bin counts per row ([] for a row with no valid elements)
        mins, maxs: float32 min / max of each row's valid elements, as Python floats (0.0 when empty)
        n_valid: number of valid elements per row
    """
    data = data.to(torch.float32)
    rows = data.shape[0]
    if data.device.type != "cuda":
        counts: list[list[int]] = []
        mins: list[float] = []
        maxs: list[float] = []
        n_valid_list: list[int] = []
        for i in range(rows):
            row = data[i] if valid is None else data[i][valid[i]]
            n_valid_list.append(row.numel())
            if row.numel() == 0:
                counts.append([])
                mins.append(0.0)
                maxs.append(0.0)
            else:
                counts.append(torch.histc(row, bins=n_bins).int().tolist())
                mins.append(row.min().item())
                maxs.append(row.max().item())
        return counts, mins, maxs, n_valid_list

    if valid is None:
        valid = torch.ones_like(data, dtype=torch.bool)
    n_valid_t = valid.sum(dim=-1)
    inf = torch.tensor(float("inf"), device=data.device, dtype=torch.float32)
    mins_t = torch.where(valid, data, inf).amin(dim=-1)
    maxs_t = torch.where(valid, data, -inf).amax(dim=-1)
    has_data = n_valid_t > 0
    mins_t = torch.where(has_data, mins_t, torch.zeros_like(mins_t))
    maxs_t = torch.where(has_data, maxs_t, torch.zeros_like(maxs_t))

    # histc widens a degenerate range by 1 on each side (in the input dtype)
    lo = torch.where(mins_t == maxs_t, mins_t - 1, mins_t)
    hi = torch.where(mins_t == maxs_t, maxs_t + 1, maxs_t)
    # Same op order and rounding as histc's getBin: (x - min) * nbins / (max - min), truncated
    bins = ((data - lo[:, None]) * n_bins / (hi - lo)[:, None]).to(torch.int64)
    bins = torch.where(bins == n_bins, bins - 1, bins)
    flat = (bins + torch.arange(rows, device=data.device)[:, None] * n_bins)[valid]
    counts_t = torch.bincount(flat, minlength=rows * n_bins).view(rows, n_bins)

    n_valid = n_valid_t.tolist()
    counts_list = counts_t.tolist()
    return (
        [c if n > 0 else [] for c, n in zip(counts_list, n_valid)],
        mins_t.tolist(),
        maxs_t.tolist(),
        n_valid,
    )


def max_or_1(mylist: Sequence[float | int], abs: bool = False) -> float | int:
    """
    Returns max of a list, or 1 if the list is empty.

    Args:
        mylist: list of numbers
        abs: If True, then we take the max of the absolute values of the list
    """
    if len(mylist) == 0:
        return 1

    if abs:
        return max(max(x, -x) for x in mylist)
    else:
        return max(mylist)


def _bytes_to_unicode() -> dict[int, str]:
    """GPT-2's map from each byte to the printable character a byte-level vocab uses for it."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


BYTE_LEVEL_DECODER = {c: b for b, c in _bytes_to_unicode().items()}


def is_byte_level_tokenizer(tokenizer: Any) -> bool:
    """True for GPT-2-style tokenizers (GPT-2, Qwen, Llama 3) whose vocab strings encode bytes."""
    if hasattr(tokenizer, "byte_decoder"):
        return True
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        return False
    decoder = json.loads(backend.to_str()).get("decoder") or {}
    types = {decoder.get("type")}
    types.update(d.get("type") for d in decoder.get("decoders") or [])
    return "ByteLevel" in types


def _has_non_ascii_byte(token: str) -> bool:
    return any(BYTE_LEVEL_DECODER.get(c, 0) >= 0x80 for c in token)


def _decode_keeping_whitespace(token: str) -> str:
    text = decode_byte_level_token(token)
    return text.replace(" ", "Ġ").replace("\n", "Ċ").replace("\t", "ĉ")


def decode_byte_level_token(token: str) -> str:
    """Turns a byte-level vocab string (e.g. "èĻ½çĦ¶") into real text (e.g. "虽然").

    A token that holds part of a split UTF-8 character gets U+FFFD, as decode() does.
    Added tokens that are not byte-level (e.g. "<|im_start|>") come back unchanged.
    """
    try:
        raw = bytes(BYTE_LEVEL_DECODER[c] for c in token)
    except KeyError:
        return token
    text = raw.decode("utf-8", errors="replace")
    # Postgres text cannot hold NUL, and Neuronpedia stores these strings there.
    return token if "\x00" in text else text
