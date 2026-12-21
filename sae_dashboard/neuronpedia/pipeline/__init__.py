"""Neuronpedia release pipeline: auto-interp, validation, database import and
model finalization for dashboards that SAEDashboard has exported.

This subpackage is optional. Its extra dependencies (``psycopg``, ``boto3``,
``openai``, ``automated-interpretability``, ``pyyaml``) are imported only by
the stage that needs them, so ``import sae_dashboard`` never requires them.

Run it with ``python -m sae_dashboard.neuronpedia.pipeline --help``.
"""

from sae_dashboard.neuronpedia.pipeline.spec import ReleaseSpec, load_spec

__all__ = ["ReleaseSpec", "load_spec"]
