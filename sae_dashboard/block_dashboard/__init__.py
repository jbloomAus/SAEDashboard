"""
Dashboards for block-sparse featurizers (BSFs).

A BSF groups its latents into blocks and every token activates a few blocks, each with a
signed code vector. The basis inside a block is arbitrary, so this dashboard visualises
blocks: for each block, a 3D point cloud of its decoder contributions on a sample of the
tokens it fires on, linked to those tokens' contexts. See ``BlockDashboardRunner``.
"""

from sae_dashboard.block_dashboard.binary_format import (
    decode_container,
    encode_container,
)
from sae_dashboard.block_dashboard.bsf_utils import BlockEncoder, decoder_bases
from sae_dashboard.block_dashboard.config import BlockDashboardConfig
from sae_dashboard.block_dashboard.data import BlockDashboardData, BlockData
from sae_dashboard.block_dashboard.runner import (
    BlockDashboardRunner,
    estimate_block_firing_rates,
    pick_blocks,
)

__all__ = [
    "BlockDashboardConfig",
    "BlockDashboardData",
    "BlockDashboardRunner",
    "BlockData",
    "BlockEncoder",
    "decode_container",
    "decoder_bases",
    "encode_container",
    "estimate_block_firing_rates",
    "pick_blocks",
]
