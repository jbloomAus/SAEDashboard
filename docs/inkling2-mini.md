# Inkling 2 Mini: notes for SAE and dashboard generation

Notes on running `thinkingmachines/Inkling-2-Mini` (HF architecture `Inkling2LoopForConditionalGeneration`,
`model_type` `inkling2_loop`) for SAE training and dashboard generation. They cover two ways to run it:
HF transformers, and vLLM through interp-engine. They were collected while setting up the first SAE.
Versions used: transformers 5.27.1, torch 2.11.0+cu128, sae-lens 6.57.1, and interp-engine
`origin/main` a46dc20, which pins vLLM 0.35.0.

## Model shape

- 24 physical decoder layers with hidden size 2304. The model has 26.39B parameters, 24.46B of them
  in the routed experts.
- Layers 6-17 are a looped core that runs 3 times with shared weights. That makes 48 layer visits
  per token: 6 + 3x12 + 6.
- Full-attention layers are 5, 11, 17 and 23. All other layers use 1024-token sliding-window
  attention. There are 24 query heads, 8 KV heads and head_dim 128.
- MoE: 128 routed experts with top-8 routing. There are no shared experts and no dense MLP path.
  - Routing uses sigmoid scores plus a correction bias for selection only. Weights are normalised
    to sum to 1, then scaled by 8.
  - Expert activation is a soft-capped SwiGLU:
    `(tanh(g/4)*4) * sigmoid(g) * (tanh(u/25)*25)`, computed in fp32.
  - Expert intermediate width is 1152, so a layer has 128 x 1152 = 147,456 expert "neurons".
- No single residual stream ("attention residuals").
  - Layers 0, 6, 12 and 18 are block boundaries. At a boundary the incoming state is pushed onto
    `block_states` and the running partial sum restarts from the attention output.
  - Each sublayer reads a learned softmax mix of the stored blocks plus the current partial,
    through `attention_input` / `mlp_input` (`Inkling2LoopBlockAttentionResidual`).
  - A decoder layer's output is therefore only a partial block sum. Read the sublayer inputs
    (`mlp_in`, `q_in`/`k_in`/`v_in`) or the trunk-level `final_norm` instead.
- Loop passes 2 and 3 restart from the pre-loop state. Each core layer then mixes in a message from
  the previous pass, through four rank-64 gates on the q/k/v/MLP inputs.
- Tokenizer:
  - **No BOS.** `add_bos_token=False` and `bos_token=None`. `<|begin_of_text|>` (200028) exists
    but the chat template never emits it.
  - eos is `<|content_model_end_sampling|>` (200006); pad is `<|endoftext|>` (199999).
  - The tokenizer has 200058 tokens; the embedding is padded to 201024.
- Decision for the first SAE: **no BOS prefix**.

## Visit numbering

interp-engine numbers layers by **visit** in forward order:

| physical layer | pass | visit |
| -------------- | ---- | ----- |
| 0-5            | -    | 0-5   |
| 6-17           | 1    | 6-17  |
| 6-17           | 2    | 18-29 |
| 6-17           | 3    | 30-41 |
| 18-23          | -    | 42-47 |

`model.visit(layer, pass_)` converts; for example, `visit(12, 1)` is 24, with `pass_` zero-based.
This matches the "effective layer" numbering used here, and HF's `output_hidden_states`, which
records all 48 visits (`total_num_hidden_layers`). A plain forward hook on
`model.language_model.layers[k]` for k in 6..17 fires once per pass, so it must count calls to
know which visit it is seeing.

The first SAE's hook is `blocks.24.mlp.hook_in`, which is interp-engine `mlp_in.24`: physical
layer 12, second pass. On HF this is the input of `layers[12].mlp`, the output of
`post_attention_layernorm`, which normalizes the `mlp_input(...)` block-attention mix (after
`mlp_message_gate`). It was first published as `blocks.24.hook_mlp_in`, from when SAEDashboard's
HF backend gave that name to the MLP's input; the values are the same. `hook_mlp_in` now has its
TransformerLens meaning everywhere (`resid_mid`, before the MLP's norm), which a looped model does
not have: its MLP reads a mix of earlier block states, so that hook is refused.

## transformers vs vLLM

### transformers

- The checkpoint is about 20 GB:
  - experts in layers 0-19 are NVFP4 (E2M1 values, one e4m3 scale per 16 values, plus a per-expert
    `amax / outer_scale_denominator` factor);
  - experts in layers 20-23 are MXFP8 (e4m3 values, one power-of-two ue8m0 scale per 32 values);
  - everything else is bf16, except the attn-res queries, which are fp32.
- `config.json` declares `quantization_config = {"quant_method": "modelopt", "quant_algo": "NVFP4"}`.
  transformers has no quantizer for it: `AutoHfQuantizer.from_config` raises
  `ValueError: Unknown quantization type, got modelopt`.
  - Its own `NVFP4HfQuantizer` refuses pre-quantized checkpoints with
    "Loading pre-quantized NVFP4 checkpoints is not supported yet."
  - `from_pretrained` still loads the model, through the weight conversion table
    (`conversion_mapping["inkling2_loop_text"]`). Its `Inkling2LoopDequantizeExperts` op
    **dequantizes every expert to the model dtype on load**. The source marks it "Temporary ...
    until these formats can be loaded quantized".
- Result: **about 52.8 GB in bf16**. That doesn't fit on a 32 GB RTX 5090, and CPU offload doesn't
  help on a 59 GB-RAM host. It needs an 80 GB or larger GPU: H100, A100 80GB, RTX PRO 6000 96GB or
  H200.
- Only eager attention is available. The model sets `_supports_sdpa/flash/flex = False` because of
  its per-token attention sinks and relative-position bias. This is fine at 256 tokens.
- `from_pretrained(device_map="meta")` fails in `kernelize` with
  `Unsupported device type 'meta'`. Build on meta with
  `with torch.device("meta"): AutoModelForMultimodalLM.from_config(cfg)` instead.
- The experts' forward loops over experts in Python. Each expert's 1152-wide post-activation
  vector is visible in eager mode: hook `mlp.experts.act_fn`, or patch `Inkling2LoopExperts.forward`
  to also get expert and token indices. This is how per-expert neurons can be read on HF.

### vLLM (through interp-engine)

- vLLM 0.35 runs the experts **natively quantized**, so the weights take about 20 GB and fit on a
  5090. It also quantizes the expert **activations**, following `hf_quant_config.json`:
  - NVFP4 per-token activation quantization (block 16, e4m3 scales, `fouroversix_mae` scale
    selection) for layers 0-19;
  - MXFP8 (block 32, ue8m0 scales) for layers 20-23.
- The transformers path keeps activations unquantized, so **the two backends' activations differ
  slightly** downstream of any expert. HF is the cleaner reference for interpretability. vLLM is
  the deployed numerics.
- interp-engine added looped-trunk support in 82a0f8c ("Upgrade vLLM to 0.35 and support looped
  models (#39)"). Per its `docs/SUPPORTED_POINTS.md`:
  - **Served per visit on vLLM:** `resid_post`, `attn_out`, `mlp_in`, `mlp_out`, `q_in`/`k_in`/
    `v_in`, and `q/k/v/mlp_message` (the message points exist on visits 18-41 only).
  - **Rebuilt from kernel inputs and outputs:** `z`, `value`, `router_logits` and attention
    patterns.
  - **Refused:** `resid_mid`, on every backend, because the MLP reads a block mix. On vLLM's looped
    runner, `attn_out_post` and `mlp_out_post` are also refused.
- **Per-expert neurons are not available on vLLM.** The FusedMoE kernel never materialises the
  post-SwiGLU intermediate, and vLLM's `mlp_act` hooks a dense `down_proj` that this model doesn't
  have. Neuron dashboards therefore need HF eager on an 80 GB or larger GPU, until interp-engine
  grows a per-expert point. That work is in progress separately.
- SAELens has no interp-engine backend. Its own loaders are HookedTransformer, TransformerBridge,
  HookedMamba and AutoModelForCausalLM. But `SAETrainer` accepts any `data_provider` that
  iterates over activation batches, so an interp-engine-backed activation stream, or a cached
  activations dataset, can drive a stock SAELens SAE (e.g. `MatryoshkaBatchTopKTrainingSAE`).

## HF vs vLLM activation agreement at visit 24 `mlp_in`

_Placeholder, to be filled in with measurements._ Planned comparison, on the same prompts (pile-
uncopyrighted, 256 tokens, no BOS):

- per-token cosine similarity, and relative L2 error, of `mlp_in.24` between HF (bf16, dequantized
  experts) and interp-engine vLLM (native NVFP4/MXFP8);
- the same at a few other visits (e.g. 5, 17, 41, 47) to see how the gap grows through the loop;
- SAE reconstruction metrics (explained variance, L0, CE loss recovered) when the SAE trained on HF
  activations is evaluated on vLLM activations.

| visit | point | mean cos | p01 cos | rel. L2 | notes |
| ----- | ----- | -------- | ------- | ------- | ----- |
| 24    | mlp_in | TBD     | TBD     | TBD     |       |

## Environment on adele

- `~/venvs/inkling2`: Python 3.12, torch 2.11.0+cu128, transformers 5.27.1, sae-lens 6.57.1,
  transformer-lens 4.4.0, kernels 0.19.1. This worktree is installed editable with `--no-deps`,
  because the repo pins torch below 2.8.
- The HF cache is `/data/cache/huggingface` (snapshot 5703cc2, including `mtp.safetensors`).
