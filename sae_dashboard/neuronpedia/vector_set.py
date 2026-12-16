"""Backward-compatible import path. VectorSet now lives in ``sae_dashboard.vector_set``."""

from sae_dashboard.vector_set import VectorSet, VectorSetConfig

__all__ = ["VectorSet", "VectorSetConfig"]
