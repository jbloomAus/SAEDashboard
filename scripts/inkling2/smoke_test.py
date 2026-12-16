"""
Load Inkling 2 Mini, check the looped hooks, measure memory and throughput.

    python scripts/inkling2/smoke_test.py --batch 32 --ctx 256
"""

import argparse
import time

import torch
from common import load_inkling

from sae_dashboard.huggingface_model_wrapper import (
    HFActivationConfig,
    HuggingFaceModelWrapper,
)
from sae_dashboard.looped_hooked_lm import LoopedHookedProxyLM
from sae_dashboard.looped_model_utils import get_loop_config

p = argparse.ArgumentParser()
p.add_argument("--batch", type=int, default=8)
p.add_argument("--ctx", type=int, default=256)
p.add_argument("--hook", default="blocks.24.hook_mlp_in")
p.add_argument("--iters", type=int, default=3)
args = p.parse_args()

t0 = time.time()
model, tok = load_inkling()
print(type(model).__name__, f"loaded in {time.time()-t0:.0f}s")
print("mem after load GB", torch.cuda.memory_allocated() / 1e9)
lc = get_loop_config(model)
print("loop config", lc, "effective layers", lc.num_effective_layers if lc else None)
print("experts impl", getattr(model.config, "_experts_implementation", None))

text = "The quick brown fox jumps over the lazy dog. " * 64
ids = tok(text, return_tensors="pt")["input_ids"][:, : args.ctx]
print("first tokens", tok.convert_ids_to_tokens(ids[0, :8].tolist()))
tokens = ids.repeat(args.batch, 1).cuda()

# 1) Reference: output_hidden_states gives all 48 layer visits; check the pass mapping
with torch.inference_mode():
    out = model(input_ids=tokens[:2], output_hidden_states=True, use_cache=False)
hs = out.hidden_states
print("n hidden_states", len(hs))

# 2) HF wrapper with looped hooks: resid_post at effective layer 24 must equal hidden_states[25]
for eff in [5, 6, 18, 24, 30, 41, 42]:
    w = HuggingFaceModelWrapper(
        model,
        tok,
        HFActivationConfig(f"blocks.{eff}.hook_resid_post", []),
        torch.float32,
    )
    acts = w(tokens[:2])[f"blocks.{eff}.hook_resid_post"]
    ref = hs[eff + 1].float()
    print(
        f"eff {eff}: resid_post max|diff| vs hidden_states[{eff+1}] =",
        (acts - ref).abs().max().item(),
        "| differs from other passes:",
        [
            round((acts - hs[j + 1].float()).abs().max().item(), 3)
            for j in (eff - 12, eff + 12)
            if 0 <= j < len(hs) - 1
        ],
    )

# 3) SAELens proxy: run_with_cache on mlp_in, with stop
proxy = LoopedHookedProxyLM(model, tok, hook_names=[args.hook])
torch.cuda.reset_peak_memory_stats()
t = time.time()
cache = None
with torch.inference_mode():
    for i in range(args.iters + 1):
        if i == 1:
            torch.cuda.synchronize()
            t = time.time()
        _, cache = proxy.run_with_cache(
            tokens, names_filter=[args.hook], stop_at_layer=25
        )
    torch.cuda.synchronize()
dt = (time.time() - t) / args.iters
assert cache is not None
a = cache[args.hook]
print(
    args.hook,
    tuple(a.shape),
    a.dtype,
    "norm mean",
    a.float().norm(dim=-1).mean().item(),
)
print(
    "norm by position (first 6, mean of rest):",
    a.float().norm(dim=-1).mean(0)[:6].tolist(),
    a.float().norm(dim=-1).mean(0)[6:].mean().item(),
)
print(
    f"batch {args.batch}x{args.ctx}: {dt:.2f}s/iter, {args.batch*args.ctx/dt:.0f} tok/s, peak GB",
    torch.cuda.max_memory_allocated() / 1e9,
)

# 4) full forward throughput (for dashboards w/o early stop)
torch.cuda.reset_peak_memory_stats()
with torch.inference_mode():
    torch.cuda.synchronize()
    t = time.time()
    model(input_ids=tokens, use_cache=False)
    torch.cuda.synchronize()
print(
    f"full fwd: {time.time()-t:.2f}s, peak GB {torch.cuda.max_memory_allocated()/1e9:.1f}"
)
