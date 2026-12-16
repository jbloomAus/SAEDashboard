"""
Evaluate Inkling 2 Mini SAE checkpoints on held-out Pile (test split).

For each checkpoint: explained variance and MSE of the hook activations, L0, dead
latents on this sample, explained variance for each matryoshka prefix, and CE loss
with the SAE reconstruction spliced into the MLP input (recovered vs. clean and
vs. zero ablation).

    python eval_checkpoints.py --ckpts DIR [DIR ...] --data test.jsonl.zst \
        [--visit 24] [--n-seqs 512] [--ctx 256] [--batch 16]
"""

import argparse
import io
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import torch
import torch.nn.functional as F
import zstandard
from common import MODEL_ID, load_inkling
from sae_lens import SAE
from safetensors.torch import load_file

from sae_dashboard.looped_model_utils import get_loop_config


def load_tokens(path: str, tok: Any, n_seqs: int, ctx: int) -> torch.Tensor:
    rows: List[List[int]] = []
    with open(path, "rb") as fh:
        reader = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh))
        for line in reader:
            ids = tok(json.loads(line)["text"], add_special_tokens=False)["input_ids"]
            if len(ids) >= ctx:
                rows.append(ids[:ctx])
                if len(rows) == n_seqs:
                    break
    return torch.tensor(rows)


class CheckpointSAE:
    """Inference view of a mid-training matryoshka BatchTopK checkpoint.

    Mirrors what SAELens folds into the saved JumpReLU SAE at the end of
    training: ReLU pre-activations, optionally rescaled by decoder norm,
    thresholded at the learned topk_threshold. Inputs are in raw activation
    space; the stored activation scaling factor is applied internally."""

    def __init__(self, path: Path, device: str) -> None:
        cfg = json.loads((path / "cfg.json").read_text())
        w = load_file(str(path / "sae_weights.safetensors"), device=device)
        self.W_enc = w["W_enc"].float()
        self.W_dec = w["W_dec"].float()
        self.b_enc = w["b_enc"].float()
        self.b_dec = w["b_dec"].float()
        self.threshold = w["topk_threshold"].float()
        details = cfg.get("metadata", {}).get("training_architecture_details", cfg)
        self.rescale = bool(
            cfg.get(
                "rescale_acts_by_decoder_norm",
                details.get("rescale_acts_by_decoder_norm"),
            )
        )
        self.dec_norm = self.W_dec.norm(dim=-1)
        scaler = json.loads((path / "activation_scaler.json").read_text())
        self.scale = float(scaler.get("scaling_factor") or 1.0)
        self.d_sae = self.W_enc.shape[1]

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        z = torch.relu((x * self.scale - self.b_dec) @ self.W_enc + self.b_enc)
        if self.rescale:
            z = z * self.dec_norm
        return z * (z > self.threshold)

    def decode(self, f: torch.Tensor) -> torch.Tensor:
        if self.rescale:
            f = f / self.dec_norm
        return (f @ self.W_dec + self.b_dec) / self.scale


class FoldedSAE:
    """The final SAE as saved by SAELens (JumpReLU, normalization folded)."""

    def __init__(self, path: Path, device: str) -> None:
        self.sae = SAE.load_from_disk(str(path), device=device).eval()
        self.d_sae = self.sae.cfg.d_sae

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.sae.encode(x)

    def decode(self, f: torch.Tensor) -> torch.Tensor:
        return self.sae.decode(f)


def load_sae(path: Path, device: str) -> Any:
    arch = json.loads((path / "cfg.json").read_text()).get("architecture")
    if arch == "jumprelu":
        return FoldedSAE(path, device)
    return CheckpointSAE(path, device)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpts", nargs="+", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--visit", type=int, default=24)
    p.add_argument("--n-seqs", type=int, default=512)
    p.add_argument("--ctx", type=int, default=256)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--widths", default="128,512,2048,8192,32768")
    p.add_argument("--out", default="eval_results.json")
    args = p.parse_args()

    model, tok = load_inkling()
    loop = get_loop_config(model)
    assert loop is not None
    physical, pass_index = loop.effective_to_physical(args.visit)
    lm: Any = model.model.language_model  # type: ignore[union-attr]
    mlp = lm.layers[physical].mlp
    print(f"visit {args.visit} -> layer {physical} pass {pass_index}", flush=True)

    tokens = load_tokens(args.data, tok, args.n_seqs, args.ctx)
    print("eval tokens", tuple(tokens.shape), flush=True)

    state: Dict[str, Any] = {"calls": 0, "fn": None}

    def reset(_module: Any, _args: Any) -> None:
        state["calls"] = 0

    def pre_hook(_module: Any, hook_args: tuple[Any, ...]) -> Optional[tuple[Any, ...]]:
        idx = state["calls"]
        state["calls"] += 1
        fn: Optional[Callable[[torch.Tensor], Optional[torch.Tensor]]] = state["fn"]
        if idx != pass_index or fn is None:
            return None
        new = fn(hook_args[0])
        return None if new is None else (new,) + tuple(hook_args[1:])

    h1 = model.register_forward_pre_hook(reset)
    h2 = mlp.register_forward_pre_hook(pre_hook)

    @torch.no_grad()
    def run(fn: Optional[Callable[[torch.Tensor], Optional[torch.Tensor]]]) -> float:
        """Mean next-token CE over all eval tokens with `fn` applied at the hook."""
        state["fn"] = fn
        total, count = 0.0, 0
        for i in range(0, len(tokens), args.batch):
            batch = tokens[i : i + args.batch].cuda()
            logits = model(input_ids=batch, use_cache=False).logits.float()
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.shape[-1]),
                batch[:, 1:].reshape(-1),
                reduction="sum",
            )
            total += loss.item()
            count += batch[:, 1:].numel()
        state["fn"] = None
        return total / count

    # Clean pass, also capturing the hook activations.
    captured: List[torch.Tensor] = []

    def capture(x: torch.Tensor) -> None:
        captured.append(x.detach().to("cpu", torch.float32))
        return None

    ce_clean = run(capture)
    acts = torch.cat(captured).reshape(-1, captured[0].shape[-1])
    print(f"clean CE {ce_clean:.4f}; acts {tuple(acts.shape)}", flush=True)
    ce_zero = run(lambda x: torch.zeros_like(x))
    mean_act = acts.mean(0)
    ce_mean = run(lambda x: mean_act.to(x.device, x.dtype).expand_as(x).contiguous())
    print(f"zero-abl CE {ce_zero:.4f}; mean-abl CE {ce_mean:.4f}", flush=True)
    total_var = (acts - mean_act).pow(2).sum(-1).mean().item()
    widths = [int(w) for w in args.widths.split(",")]

    results: Dict[str, Any] = {
        "model": MODEL_ID,
        "visit": args.visit,
        "n_tokens": acts.shape[0],
        "ce_clean": ce_clean,
        "ce_zero_ablation": ce_zero,
        "ce_mean_ablation": ce_mean,
        "act_total_variance": total_var,
        "act_mean_sq_norm": acts.pow(2).sum(-1).mean().item(),
        "checkpoints": {},
    }

    for ckpt in args.ckpts:
        path = Path(ckpt)
        sae = load_sae(path, "cuda")
        sq_err = 0.0
        sq_err_prefix = {w: 0.0 for w in widths}
        l0_sum = 0.0
        fired = torch.zeros(sae.d_sae, dtype=torch.bool, device="cuda")
        with torch.no_grad():
            for i in range(0, acts.shape[0], 8192):
                x = acts[i : i + 8192].cuda()
                feats = sae.encode(x)
                recon = sae.decode(feats)
                sq_err += (recon - x).pow(2).sum().item()
                l0_sum += (feats > 0).sum().item()
                fired |= (feats > 0).any(0)
                for w in widths:
                    if w >= sae.d_sae:
                        sq_err_prefix[w] = float("nan")
                        continue
                    f = feats.clone()
                    f[:, w:] = 0
                    sq_err_prefix[w] += (sae.decode(f) - x).pow(2).sum().item()
        n = acts.shape[0]

        def splice(x: torch.Tensor) -> torch.Tensor:
            flat = x.reshape(-1, x.shape[-1]).float()
            out = sae.decode(sae.encode(flat))
            return out.reshape(x.shape).to(x.dtype)

        ce_sae = run(splice)
        mse = sq_err / n
        res = {
            "scale": getattr(sae, "scale", 1.0),
            "mse": mse,
            "explained_variance": 1 - mse / total_var,
            "fvu": mse / total_var,
            "l0": l0_sum / n,
            "dead_on_sample": int((~fired).sum().item()),
            "ce_with_sae": ce_sae,
            "ce_loss_increase": ce_sae - ce_clean,
            "ce_recovered_vs_zero": (ce_zero - ce_sae) / (ce_zero - ce_clean),
            "ce_recovered_vs_mean": (ce_mean - ce_sae) / (ce_mean - ce_clean),
            "prefix_explained_variance": {
                str(w): (1 - (v / n) / total_var) if v == v else None
                for w, v in sq_err_prefix.items()
            },
        }
        results["checkpoints"][path.name] = res
        print(path.name, json.dumps(res), flush=True)
        del sae
        torch.cuda.empty_cache()

    h1.remove()
    h2.remove()
    Path(args.out).write_text(json.dumps(results, indent=2))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
