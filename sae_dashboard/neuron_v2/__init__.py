"""Neuron dashboards in the Neuronpedia v2 format.

This package makes the per-neuron dashboard records that Neuronpedia serves from
``https://dashboards.neuronpedia.org/v2/<model>/``, and converts them to the regular
Neuronpedia export files (``features/``, ``activations/``) for the database.

It is a port of the ``neuron-dashboards`` scripts in the Neuronpedia repo (``dash.py``,
``finalize.py``, ``build_idx.py``, ``convert_to_export.py`` and ``build_corpus.py``), with:

- neuron sources: dense gated MLPs (``act_fn(gate) * up``) and mixture-of-experts expert
  neurons (only counted on the tokens routed to their expert), including looped models,
  where each pass through a layer is its own layer ("visit");
- sharding: the corpus can be split over several GPUs and the results merged;
- local outputs: records, ``.index.json`` and ``.idx`` files are written to disk. Uploading
  to R2 is a separate step.

A neuron's activation is ``a = act_fn(gate) * up``, the input to ``down_proj``. "Gate open"
means ``gate > 0``. Position 0 of each document is never counted.

Stages (``python -m sae_dashboard.neuron_v2 --help``):

1. ``tokens``: tokenize the shared corpus (``docs.parquet``) for one model.
2. ``run``: one pass over the corpus (or one shard of it). Writes ``state_<shard>.pt``.
3. ``merge``: merge the shard states into ``raw/layer_XX.npz`` and ``meta.json``.
4. ``records``: write ``neurons/layer_XX.{json.gz,index.json,idx}``.
5. ``export``: write the Neuronpedia export files from the records.
6. ``upload``: upload the outputs to R2 (needs ``R2_*`` in the environment).
"""
