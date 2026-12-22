"""HeadVis: attention-head metrics and sampled sequences for Neuronpedia.

Based on "Visualizing Attention Heads" by Luger, Kamath et al (Anthropic 2026),
https://transformer-circuits.pub/2026/headvis/index.html and
https://github.com/anthropics/headvis.

``python -m sae_dashboard.headvis <command>``:

* ``compute``: one model and one dataset to one HeadVis tree under
  ``<exports-dir>/<np_model_id>/headvis/<dataset>/``.
* ``run-all``: ``compute`` for every model in a model map, skipping finished trees.
* ``load-metrics``: the trees' per-head metrics into ``ModelHeadMetrics``.
* ``load-sequences``: the trees' sampled sequences into ``ModelHeadSequence``.

The loaders are dry runs unless given ``--write``. See docs/headvis.md.
"""
