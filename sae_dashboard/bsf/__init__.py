"""Support for block-sparse featurizers (BSFs) in the feature-centric dashboard.

A BSF is an SAE whose latents are grouped into blocks. The dashboard treats each
block as one feature whose activation is the block's firing magnitude (the L2
norm of the block's code), and adds a 3D point-cloud panel per block.
"""

from sae_dashboard.bsf.blocks import (
    BlockEncoder,
    block_latents,
    check_not_bsf,
    decoder_bases,
    effective_W_dec,
    is_bsf,
)

__all__ = [
    "BlockEncoder",
    "block_latents",
    "check_not_bsf",
    "decoder_bases",
    "effective_W_dec",
    "is_bsf",
]
