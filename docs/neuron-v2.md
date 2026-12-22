# Neuron dashboards, v2 format

`sae_dashboard.neuron_v2` makes Neuronpedia's v2 neuron dashboards: every MLP neuron of a model
(or every expert unit of chosen MoE layers), over a fixed 100M-token corpus, in one pass.
It writes the v2 files served from `https://dashboards.neuronpedia.org/v2/<model>/` and can
convert them to the regular Neuronpedia export format.

For dense models the output matches the original neuron-dashboards scripts array for array
(same corpus, same seed).

## Stages

```bash
# 0. Only once, and already done: the shared corpus text (CORPUS/docs.parquet), built from
#    FineWeb, FineWeb-2, github-code-clean and FineMath. It is in R2; do not rebuild it.
python -m sae_dashboard.neuron_v2 corpus --out CORPUS

# 1. Tokens for a model, from the shared corpus text (CORPUS/docs.parquet).
python -m sae_dashboard.neuron_v2 tokens --corpus CORPUS --model qwen3-8b --model-id Qwen/Qwen3-8B

# 2. Calibration and the main pass. One GPU:
python -m sae_dashboard.neuron_v2 run --model qwen3-8b --model-id Qwen/Qwen3-8B \
    --corpus CORPUS --out RUN --exclude-docs CORPUS/removed_docs.json

#    Or sharded: compute the calibration once, then run each shard anywhere, then merge.
python -m sae_dashboard.neuron_v2 run ... --out RUN --calib-only
python -m sae_dashboard.neuron_v2 run ... --out RUN --calib RUN/calib.pt --shard K --num-shards S --no-merge
python -m sae_dashboard.neuron_v2 merge --out RUN RUN/state_*-of-*.pt

# 3. Per-neuron records (neurons/layer_XX.json.gz, .index.json, .idx) and meta_full.json.
python -m sae_dashboard.neuron_v2 records --run RUN --corpus CORPUS

# 3b. The act range table the inference server ranks neurons with (NEURON_ACT_RANGE_PATH):
#     max, min and quantiles of every record, as RUN/neuron_act_range.safetensors. It is then
#     checked against 60 random records (--check N; 0 skips). --r2-model MODEL --out TABLE
#     builds it from a model that is already served instead.
python -m sae_dashboard.neuron_v2 act-range --run RUN

# 4. Neuronpedia export files (model, source set, source, features, activations).
python -m sae_dashboard.neuron_v2 export --run RUN --corpus CORPUS --out EXPORTS --export-meta export_meta.json

# 5. Upload to R2 (needs R2_S3_ENDPOINT, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY). --dry-run lists the
#    files; --verify then checks every file's size in R2 (verify does only the check).
python -m sae_dashboard.neuron_v2 upload --run RUN --corpus CORPUS --dry-run
python -m sae_dashboard.neuron_v2 upload --run RUN --corpus CORPUS --verify
python -m sae_dashboard.neuron_v2 verify --run RUN --corpus CORPUS

# 6. Once an inference server has the table: check its neuron search order against the
#    records (needs INFERENCE_SECRET).
python -m sae_dashboard.neuron_v2 check-rank POD_URL qwen3-8b 10,20 "The cat sat" "" Qwen/Qwen3-8B
```

The release pipeline (`kind: neurons`) runs steps 1 to 5 for you, the table and the check
included.

`run` options worth knowing:

- `--layers 0,5,10` restricts the run to some layers; `--stop-after-last` skips the layers after
  the last one.
- `--token-budget` is the batch size in tokens (default 32768); lower it if a large model runs out
  of memory.
- `--seed` seeds the random band sampling.

## Neuron sources

A neuron source says which numbers are neurons. Two are built in:

- `DenseMLPSource` (`--source dense`, the default): `act_fn(gate) * up` of each gated MLP, the
  input to `down_proj`.
- `MoEExpertSource` (`--source moe --layers ...`): unit `u` of expert `e` in a MoE block, index
  `e * d_ff + u`. A unit only counts on tokens the router sends to its expert, so its examples,
  histogram and stats come from routed tokens (`stats.frac_routed` is the share of tokens routed
  to it). For looped models (Inkling 2), `--layers` are effective layers (visits), so one
  physical layer can be dashboarded on each pass. `--router-weighted` multiplies the activation by
  the routing weight.

Gate-open examples (`top` and `bottom`, gate > 0) and gate-closed echoes are kept separately, as
in the dense dashboards, so the most negative gate-open examples (a "negative" side) are in every
record.

The logit tables use the final norm's gain and `down_proj`'s column for the neuron; for MoE units
they leave out the routing weight and any layers after the MLP.
