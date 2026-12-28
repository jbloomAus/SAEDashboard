from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Optional

import torch


@dataclass
class BlockDashboardConfig:
    """
    Settings for a block dashboard of a block-sparse featurizer (BSF).

    Which blocks:
        blocks: The block ids to include, in the order the dashboard lists them (the first is
            shown when the page opens). ``None`` includes every block.

    What is stored for each block:
        n_points: Size of the uniform random sample of the block's firings (sampled without
            replacement over the whole token stream) shown in the point cloud. Blocks that
            fire fewer times keep all their firings.
        n_top: Number of top-activating tokens, which are always in the point cloud too and
            are listed in the "Top activations" panel.
        context_half: Tokens either side of every stored point to keep (with this block's
            activation on each), for hover labels and the "Selected" panel.
        top_context_half: Tokens either side of each top-activating token to keep.
        n_logits: Tokens to list with the largest positive and negative logit effect along
            each principal axis of a block.
        hist_bins_per_decade: Resolution of the log-spaced bins used to count the exact
            activation histogram while streaming (bins are merged to at most 60 when saved).
        coord_dtype: Storage type of point coordinates and context activations, "float16"
            (default, half the size) or "float32".

    How tokens are processed:
        hook_point: The model hook to read activations from. Defaults to the BSF's
            ``cfg.metadata.hook_name``.
        minibatch_size_prompts: Prompts (rows of ``tokens``) per forward pass.
        block_batch_size: Blocks encoded and sampled together. Memory per forward pass grows
            with ``minibatch_size_prompts * seq_len * block_batch_size * block_size``.
        ignore_token_ids: Token ids that never count as firings (they still show up in
            contexts). ``None`` uses the tokenizer's special tokens (BOS, EOS, padding, ...).
        seed: Seed for the random sample.
        device: Device for sampling and statistics. Defaults to the BSF's device.

    Output:
        blocks_per_file: Blocks to store in each data file. 1 gives one file per block;
            larger values keep the number of files down for static hosts that limit it.
        gzip: Whether to gzip the data files (the viewer detects gzip either way).
        title: Title shown on the dashboard. Defaults to a description of the BSF.
        metadata: Free-form key/value pairs shown in the dashboard's header, e.g. where the
            BSF and the dataset come from.
    """

    blocks: Optional[list[int]] = None
    n_points: int = 4000
    n_top: int = 100
    context_half: int = 8
    top_context_half: int = 16
    n_logits: int = 10
    hist_bins_per_decade: int = 40
    coord_dtype: Literal["float16", "float32"] = "float16"
    hook_point: Optional[str] = None
    minibatch_size_prompts: int = 16
    block_batch_size: int = 512
    ignore_token_ids: Optional[list[int]] = None
    seed: int = 0
    device: Optional[str] = None
    blocks_per_file: int = 1
    gzip: bool = True
    title: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)
    verbose: bool = True

    def __post_init__(self) -> None:
        if self.n_points < 0 or self.n_top < 0:
            raise ValueError("n_points and n_top must be non-negative")
        if self.n_points + self.n_top == 0:
            raise ValueError("at least one of n_points and n_top must be positive")
        if self.context_half < 0 or self.top_context_half < 0:
            raise ValueError("context_half and top_context_half must be non-negative")
        if self.coord_dtype not in ("float16", "float32"):
            raise ValueError('coord_dtype must be "float16" or "float32"')
        if self.blocks_per_file < 1:
            raise ValueError("blocks_per_file must be at least 1")
        if self.minibatch_size_prompts < 1 or self.block_batch_size < 1:
            raise ValueError("minibatch_size_prompts and block_batch_size must be >= 1")

    @property
    def torch_coord_dtype(self) -> torch.dtype:
        return torch.float16 if self.coord_dtype == "float16" else torch.float32

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
