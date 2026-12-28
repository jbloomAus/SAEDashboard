# Block dashboards for block-sparse featurizers (BSFs)

A block-sparse featurizer (SAELens 6.61+: `JumpReLUBSF`, `TopKBSF`, and the BatchTopK BSFs,
which save as JumpReLU BSFs) groups its latents into blocks of size `B`. On each token a few
blocks are active, and an active block's code is a signed `B`-vector. Any rotation of the
latents inside a block gives the same BSF, so single latents are not meaningful units: the
dashboard in `sae_dashboard.block_dashboard` shows whole blocks.

For each block it shows:

- a 3D (or 2D) point cloud with one point per firing, at the block's decoder contribution on
  that token, with a choice of which principal axes to plot;
- the block's top activations as text, shaded by the block's activation, linked to the cloud
  both ways (hover a token or row to find its point; click a point to pin its context);
- colouring by activation, by the current token, or by position in the sequence;
- a lasso in 2D mode that lists the contexts of the selected points;
- the exact activation histogram, the variance of each principal axis, and logit effects
  (top raised and lowered tokens) along each principal axis and the mean contribution.

## Usage

```python
import torch
from sae_lens import SAE, ActivationsStore, HookedSAETransformer

from sae_dashboard.block_dashboard import (
    BlockDashboardConfig,
    BlockDashboardRunner,
    estimate_block_firing_rates,
    pick_blocks,
)

sae = SAE.from_pretrained(
    "chanind-goodfire/bsf-gemma-2-2b", "layer_6/blocks_16k_size_12/l0_32", device="cuda"
)
model = HookedSAETransformer.from_pretrained_no_processing(
    "google/gemma-2-2b", device="cuda", dtype=torch.bfloat16
)

# Token ids from the BSF's training dataset. Only token ids are kept: activations are
# computed and reduced one minibatch at a time.
store = ActivationsStore.from_sae(
    model=model, sae=sae, dataset=sae.cfg.metadata.dataset_path,
    store_batch_size_prompts=64, device="cpu",
)
tokens = torch.cat([store.get_batch_tokens(move_to_model_device=False) for _ in range(300)])

# Choose blocks, e.g. a known one, the most frequent ones and some random live ones
rates = estimate_block_firing_rates(sae, model, tokens[:2048])
blocks = pick_blocks(rates, include=[404], n_most_frequent=50, n_random=100)

cfg = BlockDashboardConfig(blocks=blocks, n_points=4000, n_top=100)
data = BlockDashboardRunner(cfg).run(sae, model, tokens)
data.save("bsf_dashboard")
```

The output is a static site. View it with any static file server, e.g.
`python -m http.server -d bsf_dashboard`, and open `http://localhost:8000/#block-404` (the
hash selects a block). The viewer loads Plotly from `cdn.plot.ly`.

`model` can be a TransformerLens model, a HuggingFace `PreTrainedModel` (pass `tokenizer=`),
or one of SAEDashboard's model wrappers (`TransformerLensWrapper`, `HuggingFaceModelWrapper`,
`InterpEngineWrapper`). Tokens in `ignore_token_ids` (by default the tokenizer's special
tokens, such as BOS and padding) never count as firings.

## What is computed

- **Activation.** A block's activation on a token is the norm of its decoder contribution,
  `||z @ W_dec[block]||`, which does not depend on the basis inside the block. A block fires
  when its code is nonzero.
- **Coordinates.** Each contribution is written in an orthonormal basis `Q` of the block's
  decoder span (`W_dec[block].T = Q R`, so the coordinates are `z @ R.T`), then centred on the
  mean of the uniform sample and rotated onto its principal axes. Distances between points
  are distances between contributions in the model's activation space. All `B` coordinates
  are stored, so the viewer can plot any principal axes without recomputing anything.
- **Points.** `n_points` firings sampled uniformly without replacement from all of the block's
  firings in the token stream (each firing gets a uniform random key and the smallest keys are
  kept, which streams and vectorises across blocks), plus the exact `n_top` strongest firings.
- **Encoding.** For JumpReLU BSFs only the selected blocks are encoded: each block's gate
  depends only on its own pre-activations, so slicing `W_enc`, `b_enc` and `threshold` gives
  exactly the codes of `sae.encode`. Other BSFs (TopK) run the full `encode` in chunks of
  tokens and keep the selected blocks.
- **Logit effects.** Each principal axis (and the mean contribution), as a unit vector in the
  model's activation space, multiplied by the unembedding with the final norm's scale folded
  in, as for SAEDashboard's feature logit tables.

## Options

| Option | Default | Meaning |
|---|---|---|
| `blocks` | `None` (all) | Block ids, in the order the dashboard lists them |
| `n_points` | 4000 | Uniform sample of firings per block |
| `n_top` | 100 | Top firings per block (always in the cloud) |
| `context_half` | 8 | Tokens kept either side of every point |
| `top_context_half` | 16 | Tokens kept either side of each top firing |
| `n_logits` | 10 | Tokens per logit table |
| `hist_bins_per_decade` | 40 | Resolution of the streamed histogram (merged to at most 60 bins) |
| `coord_dtype` | `"float16"` | Storage type of coordinates and context activations (`"float32"` also allowed) |
| `hook_point` | BSF metadata | Model hook to read |
| `minibatch_size_prompts` | 16 | Prompts per forward pass |
| `block_batch_size` | 512 | Blocks encoded and sampled together |
| `ignore_token_ids` | special tokens | Tokens that never count as firings |
| `seed` | 0 | Seed of the uniform sample |
| `blocks_per_file` | 1 | Blocks per data file (raise it for hosts that limit the number of files) |
| `gzip` | `True` | Gzip the data files |
| `title`, `metadata` | | Shown in the dashboard's header |
| `views` | `{}` | Preset views per block, see below |

Memory on the device grows with `len(blocks) * (n_points + n_top) * (B + 2 * context_half)`
for the samples, plus `minibatch_size_prompts * seq_len * block_batch_size * B` per
minibatch. The token ids are kept on the CPU.

## Exploring a block in the viewer

Beyond picking principal axes, colouring and lasso selection, the viewer has three tools for
finding structure that the axes of all firings mix together.

- **Tokens matching.** "Fit axes to → Tokens matching…" opens a box for a case-insensitive
  regular expression. It is tested against each point's current token with surrounding
  whitespace and the SentencePiece / byte-level BPE space markers (`▁`, `Ġ`) removed, so
  `^may$` matches `" May"` and `"may"`. The principal axes are then refitted in the browser to
  the matching points (a rotation of the stored coordinates, so distances are unchanged), and
  "Show → Matching tokens" hides the other points. The box shows how many points match.
- **Token centroids.** A large labelled marker at the mean position of each of the N most
  frequent tokens among the shown points (N defaults to 12), in the same colours as
  "Colour → Current token". Both group a token's variants (`" Nov"`, `"Nov"`, `"nov"`)
  together, unless "Keep variants apart" is ticked.
**Preset views.** The dashboard's author can give a block named views, which set those
controls (and the axes) in one step:

```python
months = "^(jan(uary)?|feb(ruary)?|mar(ch)?|apr(il)?|may|june?|july?|aug(ust)?|sept?(ember)?|oct(ober)?|nov(ember)?|dec(ember)?)$"
cfg = BlockDashboardConfig(
    blocks=[404, 17, 9000],
    views={
        404: [
            {
                "name": "Months ring",
                "fit_tokens": months,  # fit the axes to the month tokens
                "axes": [2, 3],  # plot PC2 against PC3 (numbered from 1, as in the viewer)
                "show": "matching",  # "all" (default), "sample", "top" or "matching"
                "centroids": True,  # mark each month's mean position
            }
        ]
    },
)
```

Two axes give a 2D plot and three a 3D one; leaving `axes` out keeps PC1 to PC3. A block
with views opens in its first one, and lists all of them in a "Views" menu, together with
"Default". A view only sets the controls, which can all be changed afterwards. Views are
checked when the config is made (keys, axis numbers, `show`, and that the expression
compiles) and against the block size when the dashboard is built, and are stored in each
block's container header (`"views"`), so they can also be added to a saved dashboard:

```python
data = BlockDashboardData.load("bsf_dashboard")
data.blocks[404].views = [{"name": "Months ring", "fit_tokens": months, "axes": [2, 3]}]
data.save("bsf_dashboard")
```

The expression runs in the browser, so keep to syntax that JavaScript and Python share
(no inline flags such as `(?i)`, no `(?P<name>...)`).

## Output format

```
index.html, block_dashboard.js, block_dashboard.css    the viewer (plain JS, no build step)
data/manifest.json        model, hook, BSF shape, dataset, settings, token count, and each
                          block's summary statistics and location (file, offset, length)
data/vocab.json.gz        {"size", "ids", "strings"} for the tokens the dashboard uses
data/blocks/<id>.bin.gz   block data; with blocks_per_file > 1, several blocks per file
```

Block data is stored in a small binary container rather than JSON, which is slow and large
for this many floats. Layout (little-endian):

```
"BSFD" | u32 version | u32 header_len | header (UTF-8 JSON) | pad to 8 | arrays
```

The header lists each array's dtype (`u1 u2 u4 i1 i2 i4 f2 f4`), shape and offset (each
8-byte aligned), so the browser views the arrays as typed arrays without parsing. Containers
are a multiple of 8 bytes long, so several can be concatenated into one file. A file may be
gzipped; readers detect gzip from its magic bytes, so it works whether or not a server also
decompresses it. `BlockDashboardData.load(path)` reads a saved dashboard back into Python.

Each block's container holds, for its `n` points (top firings first, strongest first):

| Array | Shape | Contents |
|---|---|---|
| `seq`, `pos` | `(n,)` | Row of the input tokens and position in it |
| `act` | `(n,)` | Activation (contribution norm) |
| `coords` | `(n, B)` | Coordinates along the principal axes (centred) |
| `flags` | `(n,)` | 1 = top firing, 2 = in the uniform sample |
| `ctx_tokens`, `ctx_act` | `(n, 2 * context_half + 1)` | Surrounding token ids, and the block's activation on them (NaN for ignored tokens) |
| `top_ctx_tokens`, `top_ctx_act` | `(n_top, 2 * top_context_half + 1)` | The same, with more context, for the top firings |

and in its header: firing count, token count, the PCA centre, axes and variances, the
histogram, the logit tables, and the block's preset views, if any.

## Limitations

- Per-latent dashboards (`SaeVisRunner`, the Neuronpedia runner) do not support BSFs and raise
  an error that points here.
- All blocks of a BSF must have the same size.
- The viewer needs a browser with `DecompressionStream` for gzipped files (all current
  browsers), or save with `gzip=False`.
