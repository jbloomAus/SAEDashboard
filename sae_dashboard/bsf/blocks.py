"""
Helpers for block-sparse featurizers (BSFs): block layout, encoding a subset of blocks, and
an orthonormal basis for each block's decoder span.
"""

from typing import Optional, Sequence, cast

import torch
from sae_lens import SAE
from sae_lens.saes.bsf import BSF
from sae_lens.saes.jumprelu_bsf import JumpReLUBSF, JumpReLUTrainingBSF
from torch import Tensor


def is_bsf(sae: SAE) -> bool:  # type: ignore[type-arg]
    """Whether ``sae`` is a block-sparse featurizer."""
    return isinstance(sae, BSF)


def check_not_bsf(sae: object, what: str = "Per-latent dashboards") -> None:
    """Raises a clear error when a pipeline that doesn't support BSFs is given one."""
    if isinstance(sae, BSF):
        raise NotImplementedError(
            f"{what} don't support block-sparse featurizers (BSFs). The feature-centric "
            "SaeVisRunner dashboard supports BSFs, with one feature per block."
        )


def block_latents(sae: BSF) -> Tensor:  # type: ignore[type-arg]
    """
    The latent indices of each block, shape ``(n_blocks, block_size)``, from
    ``sae.latent_block_ids``. Blocks of different sizes are not supported.
    """
    ids = sae.latent_block_ids.detach().to("cpu", torch.long)
    n_blocks = int(ids.max().item()) + 1
    counts = torch.bincount(ids, minlength=n_blocks)
    if not bool((counts == counts[0]).all()):
        raise NotImplementedError(
            "The block dashboard needs every block to have the same number of latents"
        )
    order = torch.argsort(ids, stable=True)
    return order.view(n_blocks, int(counts[0].item()))


def effective_W_dec(sae: BSF) -> Tensor:  # type: ignore[type-arg]
    """
    The decoder rows that codes are multiplied by in ``decode``: ``W_dec``, divided by each
    block's decoder norm for BSFs with ``rescale_acts_by_decoder_norm`` (TopK BSFs).
    """
    W_dec = sae.W_dec
    if getattr(sae.cfg, "rescale_acts_by_decoder_norm", False):
        latents = block_latents(sae).to(W_dec.device)
        norms = W_dec[latents].norm(dim=(1, 2))
        norms = torch.where(norms == 0, torch.ones_like(norms), norms)
        scale = torch.ones(W_dec.shape[0], device=W_dec.device, dtype=W_dec.dtype)
        scale[latents.flatten()] = norms.repeat_interleave(latents.shape[1])
        W_dec = W_dec / scale[:, None]
    return W_dec


@torch.no_grad()
def decoder_bases(sae: BSF, blocks: Tensor) -> tuple[Tensor, Tensor]:  # type: ignore
    """
    An orthonormal basis of each block's decoder span, from the QR decomposition of its
    (effective) decoder rows: ``W_dec[block].T = Q @ R``.

    A block's code ``z`` (a ``block_size`` vector) adds ``c = z @ W_dec[block]`` to the
    reconstruction, and ``c = (z @ R.T) @ Q.T``, so ``z @ R.T`` are the coordinates of ``c``
    in the orthonormal basis ``Q``: distances and norms between those coordinates equal the
    distances and norms between the contributions in model space.

    Returns ``Q`` of shape ``(len(blocks), d_in, block_size)`` and ``R`` of shape
    ``(len(blocks), block_size, block_size)``, in float32.
    """
    W_dec = effective_W_dec(sae)
    latents = block_latents(sae).to(W_dec.device)[blocks.to(W_dec.device)]
    rows = W_dec[latents].float()  # (G, B, d_in)
    Q, R = torch.linalg.qr(rows.transpose(1, 2))
    return Q, R


class BlockEncoder:
    """
    Encodes inputs and returns the codes of a fixed list of blocks, ``(n, G, block_size)``.

    For JumpReLU BSFs only the selected blocks are computed: a block's gate depends only on
    the norm of its own pre-activations, so slicing ``W_enc``, ``b_enc`` and ``threshold``
    gives exactly the codes of ``sae.encode``. Other BSFs (e.g. TopK BSFs, whose gate
    compares blocks with each other) run the full ``sae.encode`` in chunks of tokens and
    gather the selected blocks.
    """

    def __init__(
        self,
        sae: BSF,  # type: ignore[type-arg]
        blocks: Sequence[int] | Tensor,
        max_full_encode_elements: int = 2**28,
    ):
        self.sae = sae
        self.device = sae.W_dec.device
        self.blocks = torch.as_tensor(blocks, dtype=torch.long, device=self.device)
        latents = block_latents(sae).to(self.device)
        self.block_size = latents.shape[1]
        self.latents = latents[self.blocks]  # (G, B)
        self.cols = self.latents.flatten()
        self.sliced = isinstance(sae, (JumpReLUBSF, JumpReLUTrainingBSF))
        self.max_full_encode_elements = max_full_encode_elements
        self._W_enc: Optional[Tensor] = None
        self._b_enc: Optional[Tensor] = None
        self._threshold: Optional[Tensor] = None

    @property
    def n_blocks(self) -> int:
        return int(self.blocks.shape[0])

    def _sliced_params(self) -> tuple[Tensor, Tensor, Tensor]:
        if self._W_enc is None or self._b_enc is None or self._threshold is None:
            threshold = cast(Tensor, getattr(self.sae, "threshold"))
            self._W_enc = self.sae.W_enc[:, self.cols].contiguous()
            self._b_enc = cast(Tensor, getattr(self.sae, "b_enc"))[self.cols]
            self._threshold = threshold[self.blocks]
        return self._W_enc, self._b_enc, self._threshold

    @torch.no_grad()
    def encode(self, x: Tensor) -> Tensor:
        """
        Codes of the selected blocks for inputs ``x`` of shape ``(..., d_in)``, as a tensor
        of shape ``(..., n_blocks, block_size)``. A block's activation is the norm of its code.
        """
        lead = x.shape[:-1]
        return self._encode_flat(x.reshape(-1, x.shape[-1])).view(
            *lead, self.n_blocks, self.block_size
        )

    def _encode_flat(self, x: Tensor) -> Tensor:
        x = x.to(self.device)
        if self.sliced:
            W_enc, b_enc, threshold = self._sliced_params()
            sae_in = self.sae.process_sae_in(x)
            pre = (sae_in @ W_enc + b_enc).view(-1, self.n_blocks, self.block_size)
            gate = pre.norm(dim=-1) > threshold
            return pre * gate.unsqueeze(-1).to(pre.dtype)
        d_sae = self.sae.cfg.d_sae
        chunk = max(1, self.max_full_encode_elements // d_sae)
        out = [
            self.sae.encode(x[i : i + chunk])[:, self.cols]
            for i in range(0, x.shape[0], chunk)
        ]
        return torch.cat(out).view(-1, self.n_blocks, self.block_size)
