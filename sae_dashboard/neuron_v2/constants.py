"""Fixed parameters of the v2 dashboard format. Changing them changes the records."""

from __future__ import annotations

K_MAIN, K_ECHO, K_BAND = 24, 8, 5
WIN_LO, WIN_HI = -47, 16
W = WIN_HI - WIN_LO + 1
# Band edges are quantiles of a; band i is [Q[i], Q[i+1]) for the pairs below.
BANDS: list[tuple[float, float]] = [
    (1e-5, 1e-4),
    (1e-4, 1e-3),
    (0.90, 0.95),
    (0.95, 0.99),
    (0.99, 0.999),
    (0.999, 0.9999),
    (0.9999, 0.99999),
]
REPORT_Q: list[float] = [
    1e-5,
    1e-4,
    1e-3,
    0.01,
    0.05,
    0.25,
    0.5,
    0.75,
    0.95,
    0.99,
    0.999,
    0.9999,
    0.99999,
]
# Histogram: per sign, bin 0 is |a|/sigma < 1e-3, bins 1..64 are log-spaced up to 1e3, bin 65 is above.
HB = 66
HIST_BINS = 4 * HB  # [open pos, open neg, closed pos, closed neg]
HIST_STRIDE = 8  # main stage: histogram and stats use every 8th position
BAND_STRIDE = 4  # main stage: band sampling uses every 4th position
BAND_EVERY = 2  # main stage: band sampling on every 2nd batch
TOKEN_BUDGET = 32768
CKPT_MIN = 45
LISTS: list[str] = ["top", "bot", "etop", "ebot"] + [
    f"band{i}" for i in range(len(BANDS))
]
LIST_K: dict[str, int] = {"top": K_MAIN, "bot": K_MAIN, "etop": K_ECHO, "ebot": K_ECHO}
LIST_K.update({f"band{i}": K_BAND for i in range(len(BANDS))})
LOGIT_K = 20

FORMAT_VERSION = 1
PREFIX = "neuron-dashboards/v2"
BUCKET = "neuronpedia"
DASHBOARDS_URL = "https://dashboards.neuronpedia.org/v2"

FORMAT_DOC: dict[str, object] = {
    "neuron": "act = act_fn(gate) * up, the input to down_proj. gate_open means gate > 0.",
    "lists": {
        "top": "gate-open examples, largest act, one per document",
        "bottom": "gate-open examples, most negative act",
        "echo_top": "gate-closed examples (echoes), largest act",
        "echo_bottom": "gate-closed examples, most negative act",
        "bands": "random examples with act in [lo, hi), band edges are calibration quantiles q_lo, q_hi",
    },
    "example": {
        "doc": "row in corpus/docs.parquet",
        "pos": "peak token position in the document (model tokens)",
        "act/gate/up": "values at the peak token",
        "start": "document position of tokens[0] and acts[0]",
        "tokens": "model token ids (see <model>/corpus/vocab.json)",
        "acts": "activation at each window token",
        "gate_closed": "one char per window token, '1' means gate <= 0",
    },
    "hist": "counts on every hist_stride-th token. Bin 0: |act|/sigma < 1e-3; bins 1..64 log-spaced to 1e3; bin 65 above",
    "logits": "[token id, token, value] for W_U (final_norm * post_ffn_norm * down_proj[:, n]); norms as scales only",
    "excluded": "position 0 of each document is never counted",
}

# Extra notes for mixture-of-experts sources, added to FORMAT_DOC["moe"].
MOE_FORMAT_DOC: dict[str, str] = {
    "neuron": "neuron e * d_ff + u is hidden unit u of expert e: act = act_fn(gate) * up of that expert",
    "routing": "a neuron is only counted on tokens its expert is routed to (top-k); other tokens are not in any list, stat or hist",
    "router_weighted": "if true, act is multiplied by the token's routing weight for the expert",
    "stats.frac_routed": "fraction of counted tokens routed to the neuron's expert",
    "stats.n_hist_tokens": "histogram tokens routed to the neuron's expert",
    "logits": "W_U (final_norm * down_proj[e][:, u]); routing weight and later mixing ignored",
}
