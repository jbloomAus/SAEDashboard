"""
VectorSet: a set of directions at one hook point, used as a dashboard "encoder".

A vector's activation on a token is the raw dot product of the vector with the model's activation
at the hook (no bias, no nonlinearity). Any hook point works as long as the vector width ``d_in``
matches the hook's activation width (e.g. d_model for ``hook_resid_*``, d_mlp for
``mlp.hook_post``, n_heads * d_head for ``attn.hook_z``).

VectorSet implements the dashboard encoder interface shared with ``NeuronSet``
(see ``sae_dashboard.neuron_set``):

* ``hook_name``: the hook the activations are read from.
* ``default_feature_indices()``: the indices to generate dashboards for by default.
* ``encode_subset(acts, indices)``: activations [..., len(indices)] for the given features.
* ``output_directions(indices, model)``: residual-stream write directions [n, d_model] used for
  top/bottom logits, or None when there's no clean projection for this hook.
* ``input_directions(indices)``: read directions [n, d_in] in the hook's basis (used for the
  neuron-alignment table), or None.
* ``W_enc`` [d_in, n] / ``W_dec`` [n, d_in]: so the DFA calculator and the decoder-weight
  distribution can treat a VectorSet like an SAE.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
from torch import Tensor

from sae_dashboard.hook_directions import directions_to_resid


@dataclass
class VectorSetConfig:
    # Core vector properties
    d_in: int
    d_vectors: int  # Number of vectors (replaces d_sae)
    vector_names: List[str]  # Names for each vector

    # Model/hook details
    model_name: str
    hook_name: str  # e.g., 'blocks.5.hook_resid_pre'
    hook_layer: int
    hook_head_index: int | None
    prepend_bos: bool

    # Dataset details (needed for activation store)
    context_size: int
    dataset_path: str

    # Device/dtype settings
    dtype: str
    device: str

    # Optional metadata
    model_from_pretrained_kwargs: Dict[str, Any] = field(default_factory=dict)


class VectorSet:
    """A set of probe/steering vectors at one hook, treated like the features of an SAE."""

    def __init__(
        self,
        vectors: torch.Tensor,  # [n_vectors, d_in]
        names: List[str],
        hook_point: str,
        hook_layer: int,
        hook_head_index: int | None,
        prepend_bos: bool,
        device: str = "cpu",
        dtype: str = "float32",
        dataset_path: str = "",
        context_size: int = 128,
        model_name: str = "",
        model_from_pretrained_kwargs: Optional[Dict[str, Any]] = None,
    ):
        if vectors.dim() != 2:
            raise ValueError(
                f"vectors must be 2D [n_vectors, d_in], got shape {tuple(vectors.shape)}"
            )
        self.vectors = vectors.to(device=device)
        self.names = names
        self.hook_point = hook_point
        self.hook_layer = hook_layer
        self.hook_head_index = hook_head_index
        self.prepend_bos = prepend_bos

        self.cfg = VectorSetConfig(
            d_in=vectors.shape[1],
            d_vectors=len(vectors),
            vector_names=names,
            model_name=model_name,
            hook_name=hook_point,
            hook_layer=hook_layer,
            hook_head_index=hook_head_index,
            prepend_bos=prepend_bos,
            context_size=context_size,
            dataset_path=dataset_path,
            dtype=dtype,
            device=device,
            model_from_pretrained_kwargs=model_from_pretrained_kwargs or {},
        )

    # ------------------------------------------------------------------
    # Loading / saving
    # ------------------------------------------------------------------
    @classmethod
    def from_json(
        cls,
        json_path: str | Path,
        d_model: int,
        hook_point: str,
        hook_layer: int,
        model_name: str,
        names: List[str] | None = None,
        **kwargs: Any,
    ) -> "VectorSet":
        """Load vectors from a JSON file of the form ``{"vectors": [[...], ...]}`` (no config).

        Args:
            json_path: Path to JSON file containing vectors
            d_model: Vector width (d_in at the hook) to reshape the vectors into
            hook_point: Name of hook point (e.g. 'blocks.5.hook_resid_pre')
            hook_layer: Layer number
            model_name: Name of model
            names: Optional list of names for vectors. If None, will generate numbered names
            **kwargs: Additional arguments passed to the VectorSet constructor
        """
        with open(json_path) as f:
            data = json.load(f)

        vectors = torch.stack([torch.tensor(vec) for vec in data["vectors"]])
        if vectors.dim() == 2 and vectors.shape[1] != d_model:
            vectors = vectors.reshape(vectors.shape[0], d_model)

        if names is None:
            names = [f"vector_{i}" for i in range(len(vectors))]

        kwargs.setdefault("hook_head_index", None)
        kwargs.setdefault("prepend_bos", True)
        return cls(
            vectors=vectors,
            names=names,
            hook_point=hook_point,
            hook_layer=hook_layer,
            model_name=model_name,
            **kwargs,
        )

    @classmethod
    def from_tensor_file(
        cls,
        path: str | Path,
        hook_point: str,
        hook_layer: int,
        model_name: str,
        names: List[str] | None = None,
        key: str | None = None,
        **kwargs: Any,
    ) -> "VectorSet":
        """Load vectors [n_vectors, d_in] from a ``.pt``, ``.safetensors`` or ``.npy`` file.

        A file holding a dict of tensors needs ``key`` unless it holds just one. A single
        vector [d_in] becomes a set of one.
        """
        path = str(path)
        loaded: Any
        if path.endswith(".safetensors"):
            from safetensors.torch import load_file

            loaded = load_file(path)
        elif path.endswith(".npy"):
            import numpy as np

            loaded = torch.from_numpy(np.load(path))
        else:
            loaded = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(loaded, dict):
            if key is None:
                if len(loaded) != 1:
                    raise ValueError(
                        f"{path} holds {sorted(loaded)}; say which one with key="
                    )
                key = next(iter(loaded))
            loaded = loaded[key]
        vectors = torch.as_tensor(loaded).float()
        if vectors.dim() == 1:
            vectors = vectors.unsqueeze(0)
        if names is None:
            names = [f"vector_{i}" for i in range(len(vectors))]
        kwargs.setdefault("hook_head_index", None)
        kwargs.setdefault("prepend_bos", True)
        return cls(
            vectors=vectors,
            names=names,
            hook_point=hook_point,
            hook_layer=hook_layer,
            model_name=model_name,
            **kwargs,
        )

    # Kept for backward compatibility: this used to be a duplicate of from_json.
    load_vector_json = from_json

    def save(self, path: str | Path) -> None:
        """Save the VectorSet (vectors and config) to a JSON file."""
        save_data = {
            "vectors": self.vectors.float().cpu().tolist(),
            "config": self.cfg.__dict__,
        }
        with open(path, "w") as f:
            json.dump(save_data, f)

    @classmethod
    def load(cls, path: str | Path) -> "VectorSet":
        """Load a complete VectorSet (vectors and config) saved with ``save``."""
        with open(path) as f:
            data = json.load(f)

        vectors = torch.tensor(data["vectors"])
        config = data["config"]

        return cls(
            vectors=vectors,
            names=config["vector_names"],
            hook_point=config["hook_name"],
            hook_layer=config["hook_layer"],
            hook_head_index=config["hook_head_index"],
            prepend_bos=config["prepend_bos"],
            device=config["device"],
            dtype=config["dtype"],
            dataset_path=config["dataset_path"],
            context_size=config["context_size"],
            model_name=config["model_name"],
            model_from_pretrained_kwargs=config["model_from_pretrained_kwargs"],
        )

    # ------------------------------------------------------------------
    # Dashboard encoder interface
    # ------------------------------------------------------------------
    @property
    def hook_name(self) -> str:
        return self.cfg.hook_name

    @property
    def d_in(self) -> int:
        return self.cfg.d_in

    @property
    def device(self) -> torch.device:
        return self.vectors.device

    @property
    def W_enc(self) -> Tensor:
        """[d_in, n_vectors], so DFA can treat the vectors as encoder directions."""
        return self.vectors.T

    @property
    def W_dec(self) -> Tensor:
        """[n_vectors, d_in], so the decoder-weight distribution can use the vectors."""
        return self.vectors

    def to(
        self, device: str | torch.device | None = None, dtype: torch.dtype | None = None
    ) -> "VectorSet":
        """Move/cast the vectors in place (returns self)."""
        self.vectors = self.vectors.to(device=device, dtype=dtype)
        if device is not None:
            self.cfg.device = str(device)
        return self

    def default_feature_indices(self) -> list[int]:
        return list(range(self.cfg.d_vectors))

    def encode(self, acts: Tensor) -> Tensor:
        """Dot product of activations [..., d_in] with every vector -> [..., n_vectors]."""
        return torch.einsum(
            "...d,nd->...n", acts.to(self.vectors.dtype), self.vectors.to(acts.device)
        )

    def encode_subset(self, acts: Tensor, indices: Sequence[int]) -> Tensor:
        """Dot product of activations [..., d_in] with the selected vectors -> [..., len(indices)]."""
        selected = self.vectors[list(indices)].to(acts.device)
        return torch.einsum("...d,nd->...n", acts.to(selected.dtype), selected)

    def input_directions(self, indices: Sequence[int]) -> Tensor | None:
        return self.vectors[list(indices)]

    def output_directions(self, indices: Sequence[int], model: Any) -> Tensor | None:
        """
        Residual-stream directions [n, d_model] for the logit lens, or None if this hook has no
        clean projection (see ``sae_dashboard.hook_directions.directions_to_resid``).
        """
        return directions_to_resid(
            self.vectors[list(indices)], self.cfg.hook_name, model
        )
