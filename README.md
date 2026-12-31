# SAEDashboard

SAEDashboard is a tool for visualizing and analyzing Sparse Autoencoders (SAEs) in neural networks. This repository is an adaptation and extension of Callum McDougal's [SAEVis](https://github.com/callummcdougall/sae_vis/tree/main), providing enhanced functionality for feature visualization and analysis as well as feature dashboard creation at scale.

## Overview

This codebase was originally designed to replicate Anthropic's sparse autoencoder visualizations, which you can see [here](https://transformer-circuits.pub/2023/monosemantic-features/vis/a1.html). SAEDashboard primarily provides visualizations of features, including their activations, logits, and correlations--similar to what is shown in the Anthropic link. 

<img src="https://raw.githubusercontent.com/callummcdougall/computational-thread-art/master/example_images/misc/feature-vis-video.gif" width="800">

## Features

- Customizable dashboards with various plots and data representations for SAE features
- Support for any SAE in the SAELens library
- Neuronpedia integration for hosting and comprehensive neuron analysis (note: this requires a Neuronpedia account and is currently only used internally)
- Ability to handle large datasets and models efficiently
- Faster large runs: per-feature stats are computed for whole feature batches, with opt-in `--activation-cache-gpu-gb` (keep model activations on the GPU between feature batches) and `--corrcoef-device` (correlations on the GPU)
- Vector and neuron dashboards: `sae_dashboard.neuronpedia.neuronpedia_vector_runner` for steering/probe vectors at any hook point, and `sae_dashboard.neuronpedia.neuronpedia_neuron_runner` for model neurons by index
- Looped transformers (e.g. Inkling 2 Mini) and MoE expert-neuron dashboards; see [docs/inkling2-mini.md](docs/inkling2-mini.md)
- Block-sparse featurizers (BSFs): one feature per block, plus a 3D point cloud per block linked to the tokens it fires on; see [Block-Sparse Featurizers (BSFs)](#block-sparse-featurizers-bsfs)

## Installation

Install SAEDashboard using pip:
```bash
pip install sae-dashboard
```

Python 3.11 to 3.13. For interp-engine's vLLM backend, also run:

```
pip install 'interp-engine[vllm]'
```


## Model backends

The Neuronpedia runner (`neuronpedia-runner`) runs the model with one of three backends:

- `--model-backend interp_engine` (the default) runs it with
  [interp-engine](https://pypi.org/project/interp-engine/). Its backend is picked with
  `--interp-engine-backend`:
  - `eager` (the default): HF transformers under interp-engine's hooks. It gives the same numbers
    on every machine and supports every hook interp-engine can map.
  - `vllm`: interp-engine's vLLM backend, the fast choice for large models or small GPUs. Install
    it with `pip install 'interp-engine[vllm]'` (Linux/CUDA). Its numbers follow vLLM's kernels,
    so they can differ from eager's.
  - `auto`: vLLM when it is installed and can serve the hook, else eager.
- `--model-backend transformer_lens`: TransformerLens' `HookedTransformer`, the default before
  2.0.
- `--model-backend huggingface` (or `--huggingface`): HF transformers with SAEDashboard's own
  hooks, for models neither of the others supports.

If interp-engine cannot serve an SAE's hook point, the run stops up front and says to use
`transformer_lens` or `huggingface`.

Hook names follow TransformerLens on every backend. In particular `blocks.N.hook_mlp_in` is
`resid_mid`, the residual stream before the MLP's norm, and `blocks.N.mlp.hook_in` is the MLP's own
input, after that norm.

## Quick Start

Here's a basic example of how to use SAEDashboard with SaeVisRunner:

```python
from sae_lens import SAE
from transformer_lens import HookedTransformer
from sae_dashboard.sae_vis_data import SaeVisConfig
from sae_dashboard.sae_vis_runner import SaeVisRunner

# Load model and SAE
model = HookedTransformer.from_pretrained("gpt2-small", device="cuda", dtype="bfloat16")
sae, _, _ = SAE.from_pretrained(
    release="gpt2-small-res-jb",
    sae_id="blocks.6.hook_resid_pre",
    device="cuda"
)
sae.fold_W_dec_norm()

# Configure visualization
config = SaeVisConfig(
    hook_point=sae.cfg.hook_name,
    features=list(range(256)),
    minibatch_size_features=64,
    minibatch_size_tokens=256,
    device="cuda",
    dtype="bfloat16"
)

# Generate data
data = SaeVisRunner(config).run(encoder=sae, model=model, tokens=your_token_dataset)

# Save feature-centric visualization
from sae_dashboard.data_writing_fns import save_feature_centric_vis
save_feature_centric_vis(sae_vis_data=data, filename="feature_dashboard.html")
```

For a more detailed tutorial, check out our [demo notebook](https://colab.research.google.com/drive/1oqDS35zibmL1IUQrk_OSTxdhcGrSS6yO?usp=drive_link).

## Advanced Usage: Neuronpedia Runner

For internal use or advanced analysis, SAEDashboard provides a Neuronpedia runner that generates data compatible with Neuronpedia. Here's a basic example:

```python
from sae_dashboard.neuronpedia.neuronpedia_runner_config import NeuronpediaRunnerConfig
from sae_dashboard.neuronpedia.neuronpedia_runner import NeuronpediaRunner

config = NeuronpediaRunnerConfig(
    sae_set="your_sae_set",
    sae_path="path/to/sae",
    np_set_name="your_neuronpedia_set_name",
    huggingface_dataset_path="dataset/path",
    n_prompts_total=1000,
    n_features_at_a_time=64
)

runner = NeuronpediaRunner(config)
runner.run()
```

For more options and detailed configuration, refer to the `NeuronpediaRunnerConfig` class in the code.

## Releasing to Neuronpedia

The release pipeline takes SAEs or model neurons all the way to Neuronpedia: dashboards,
auto-interp explanations, the S3 (and, for neurons, R2) uploads and the database import. It is
one YAML spec and one command. Install it with the `neuronpedia` extra:

```
pip install 'sae-dashboard[neuronpedia]'
```

Copy [`example-spec.yaml`](sae_dashboard/neuronpedia/pipeline/example-spec.yaml) and fill it in.
It holds the release, the model, the sources (`kind: sae`, `kind: vectors` or `kind: neurons`, one entry per
source set, expanded to one source per layer) and where things go. Then:

```
python -m sae_dashboard.neuronpedia.pipeline status spec.yaml      # what is done
python -m sae_dashboard.neuronpedia.pipeline run spec.yaml         # every stage, dry runs
python -m sae_dashboard.neuronpedia.pipeline run spec.yaml --write # for real
```

`run` goes through these stages in order. Each can also be run on its own
(`python -m sae_dashboard.neuronpedia.pipeline <stage> spec.yaml`), and `--sources 9,17` limits
any command to some sources.

| Stage | What it does | Writes outside the machine |
|---|---|---|
| `generate` | SAEs: `neuronpedia-runner`, with the options under `generate:`. Vectors: the vector runner, one file of vectors per layer. Neurons: `sae_dashboard.neuron_v2` over all the set's layers. With a `headvis:` section, also the model's HeadVis attention-head metrics. Skips sources already exported (`--force` redoes them). | no |
| `autointerp` | Explains every live feature with the model under `autointerp:`, and embeds the explanations. Resumes where it stopped. | API calls only |
| `score` | Off by default: `run` includes it only with `scoring.enabled: true`. Rates each explanation against its top activations with Jev (`jev_score-1_16`), within the rate limits under `scoring:`. Resumes where it stopped. | API calls only |
| `validate` | Checks the files, the coverage of explanations and the Model row. `upload` and `import` need it to pass. | no |
| `upload` | Copies each source to `destinations.s3`, adding or replacing files and never deleting. Neurons also send their v2 dashboards to R2. | with `--write` |
| `import` | Loads the source into Postgres, and the HeadVis metrics and sequences if the spec has `headvis:`. Rows that are already there are left alone, so it can be rerun. | with `--write` |
| `finalize` | Sets the Model row's fields from the spec and the default source. | with `--write` |

Secrets come from the environment or a `.env` file next to the spec (or in the current
folder), never from the spec: `OPENROUTER_API_KEY` or `OPENAI_API_KEY` for auto-interp, `TYPESAFE_API_KEY` for scoring, the
database URL in the variable named by `destinations.db_env` (`POSTGRES_URL_NON_POOLING` by
default), your usual AWS setup for S3, and `R2_S3_ENDPOINT`, `R2_ACCESS_KEY_ID` and
`R2_SECRET_ACCESS_KEY` for R2.

Each source folder keeps a `manifest.json` of the stages it has been through, which `status`
reads. Explanation ids are derived from the feature and explainer, so rerunning a stage never
duplicates rows. HeadVis can also be run on its own, for any Hugging Face model, with
`python -m sae_dashboard.headvis`: see [docs/headvis.md](docs/headvis.md).
On a large production database, `import --no-prewarm` skips loading the
explanation indexes into memory first (useful when they are bigger than `shared_buffers`).

## Cross-Layer Transcoders (CLTs)

CLTs are visualized one layer at a time by loading each layer through SAELens as a single-layer transcoder. Use `use_transcoder=True` (`--use-transcoder` on the command line), set `sae_set` to the SAELens release of the CLT and `sae_path` to the layer's SAE id:

```python
config = NeuronpediaRunnerConfig(
    sae_set="mntss-gemma-2-2b-2.5m-clt-as-per-layer",  # SAELens release for mntss/clt-gemma-2-2b-2.5M
    sae_path="layer_5",  # The layer to visualize
    use_transcoder=True,
    np_set_name="clt-hp",
    huggingface_dataset_path="monology/pile-uncopyrighted",
    n_prompts_total=1000,
    n_features_at_a_time=64,
)
```

See `scripts/generate_transcoder_dashboards_test.py` for a full example.

## Block-Sparse Featurizers (BSFs)

A BSF (SAELens 6.61+) is an SAE whose latents are grouped into blocks. `SaeVisRunner` shows a BSF like any other SAE, with one feature per block: a block's activation on a token is its firing magnitude (the L2 norm of the block's code), and every standard panel (feature selector, tables, activation histogram, logits, top activations and quantile sequences) uses it. Panels that need a single direction (neuron alignment, logits) use the block's mean decoder contribution over its firings. A row of chips above the logits panels switches them to one of the block's principal axes instead (the same PCs as the point cloud below): for a PC, the two tables list the tokens pushed up toward its negative and positive ends, where positive is the side of the axis's label in the cloud.

For BSFs the layout gets one more panel, the block point cloud: a 3D view of the block's decoder contributions on a uniform sample of the tokens it fires on, its exact top activations and every token where it fires in the sequences shown. It opens on the top three principal components and rotates slowly until you drag it. A row of tiles, one per principal component with its share of variance and a histogram of the points along it, picks the PCs shown (click to toggle, up to three; two give a 2D view). Points are coloured by activation, on an orange ramp like the sequences' highlights, or by position (a point's colour moves toward a shown PC's axis colour on its positive side and toward the opposite hue on its negative side, more strongly farther from the origin). A row of bars on the right filters the points by activation: one bar per activation interval of the sequences' INTERVAL groups, sized by its number of points. Click bars to choose which intervals show (the first click shows only its interval, later clicks add or remove one, and a drag across bars adds or removes several; with none chosen, all points show), or show only the top activations. Hovering a PC tile lists the tokens at each end of that PC and the logits each end pushes up, and hovering a point shows its coordinates on the shown PCs. In a 2D view (two PCs) a drag, the arrow keys and auto-rotate turn the plane about the origin. The translucent points, the axis lines and their labels are drawn far to near, so nearer points cover what lies behind them. The view is centred on the block's origin, where a zero code lands, with axis lines through it along the shown PCs. Hovering a token in the sequences highlights its point, and hovering or clicking a point shows its token in context and highlights it in the sequences. The cloud is drawn on a plain canvas, with no plotting library. Each column of a BSF dashboard is as tall as its content (the layout's `height` does not cap it), so no panel scrolls. The cloud's arrays are stored as base64 typed arrays (float16 coordinates by default), not JSON lists of floats.

```python
from sae_dashboard.components_config import BlockCloudConfig
from sae_dashboard.data_writing_fns import save_feature_centric_vis
from sae_dashboard.sae_vis_data import SaeVisConfig
from sae_dashboard.sae_vis_runner import SaeVisRunner

cfg = SaeVisConfig(
    hook_point=bsf.cfg.metadata.hook_name,
    features=[404, 17, 9000],  # block ids (default: all blocks)
)
# Optional: the block cloud is added to the layout automatically for BSFs, with these defaults
cfg.feature_centric_layout = cfg.feature_centric_layout.with_block_cloud(
    BlockCloudConfig(n_points=2000, n_top=100, context_half=4, coord_dtype="float16")
)
data = SaeVisRunner(cfg).run(encoder=bsf, model=model, tokens=tokens)
save_feature_centric_vis(sae_vis_data=data, filename="bsf_dashboard.html")
```

`n_points` sets the size of each block's uniform sample and `n_top` how many top activations are added; more points make a bigger file (about 100 bytes per point). The prompt-centric view and DFA don't support BSFs.

The Neuronpedia runner exports a BSF with one feature per block, as above: its feature and activation files keep the schema Neuronpedia imports today. Each block's point cloud, principal axes and their logits go to separate `block_clouds/<batch>.jsonl.gz` files, one row per block (see `BlockCloud` in `sae_dashboard/neuronpedia/neuronpedia_export.py`), with the ids of the block's activation rows and the point of each of their tokens, so a viewer can link the two. Each row also carries the block's latent indices and the map from a block code to the cloud's coordinates, so tokens from new text can be placed in the same cloud.

## Configuration Options

SAEDashboard offers a wide range of configuration options for both SaeVisRunner and NeuronpediaRunner. Key options include:

- `hook_point`: The layer to analyze in the model
- `features`: List of feature indices to visualize
- `minibatch_size_features`: Number of features to process in each batch
- `minibatch_size_tokens`: Number of tokens to process in each forward pass
- `device`: Computation device (e.g., "cuda", "cpu")
- `dtype`: Data type for computations
- `ignore_tokens`: Token ids to leave out everywhere (activation lists, histograms, correlation tables and statistics). The dashboard also skips the tokens named by the SAE's `exclude_special_tokens` metadata, as SAELens training does.
- `sparsity_threshold`: Threshold for feature sparsity (Neuronpedia runner)
- `n_prompts_total`: Total number of prompts to analyze
- `use_wandb`: Enable logging with Weights & Biases

Refer to `SaeVisConfig` and `NeuronpediaRunnerConfig` for full lists of options.

## Contributing

This project uses [uv](https://docs.astral.sh/uv/) for dependency management. After cloning the repo, install everything, including the dev tools and the Neuronpedia pipeline extras, with `uv sync --extra neuronpedia` (or `make install`). Run commands in the environment with `uv run`, for example `uv run pytest tests/unit`. After changing dependencies in `pyproject.toml`, run `uv lock` and commit `uv.lock`.

We welcome contributions to SAEDashboard! Please follow these steps:

1. Fork the repository
2. Create a new branch for your feature
3. Implement your changes
4. Run tests and checks:
   - Use `make format` to format your code
   - Use `make check-ci` to run all checks and tests
5. Submit a pull request

Ensure your code passes all checks, including:
- Black and Flake8 for formatting and linting
- Pyright for type-checking
- Pytest for tests

## Citing This Work

To cite SAEDashboard in your research, please use the following BibTeX entry:

```bibtex
@misc{sae_dashboard,
    title  = {{SAE Dashboard}},
    author = {Decode Research},
    howpublished = {\url{https://github.com/jbloomAus/sae-dashboard}},
    year   = {2024}
}
```

## License

SAE Dashboard is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

## Acknowledgment and Citation

This project is based on the work by Callum McDougall. If you use SAEDashboard in your research, please cite the original SAEVis project as well:

```bibtex
@misc{sae_vis,
  title = {{SAE Visualizer}},
  author = {Callum McDougall},
  howpublished = {\url{https://github.com/callummcdougall/sae_vis}},
  year = {2024}
}
```

## Contact

For questions or support, please [open an issue](https://github.com/your-username/sae-dashboard/issues) on our GitHub repository.

