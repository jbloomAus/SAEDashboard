"""Top up a dashboard tokens file to exactly --n-prompts unique rows.

NeuronpediaRunner.generate_tokens used to stop after n_prompts // batch
iterations, so dropped duplicates left the file short. This appends new
unique sequences from the same dataset stream and deletes the cached
activation file for the last minibatch so the runner recomputes it.
"""

import argparse
from pathlib import Path
from types import SimpleNamespace

import torch
from sae_lens import SAE, ActivationsStore
from transformers import AutoTokenizer

from sae_dashboard.neuronpedia.neuronpedia_runner import NeuronpediaRunner


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", required=True)
    p.add_argument("--sae-path", required=True)
    p.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    p.add_argument("--dataset", default="monology/pile-uncopyrighted")
    p.add_argument("--n-prompts", type=int, default=24576)
    p.add_argument("--ctx", type=int, default=256)
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--prompts-per-forward", type=int, default=32)
    args = p.parse_args()

    tokens = torch.load(args.tokens)
    n_have = tokens.shape[0]
    need = args.n_prompts - n_have
    print(f"have {n_have}, need {need} more")
    if need <= 0:
        return

    tok = AutoTokenizer.from_pretrained(args.model)
    stub = SimpleNamespace(tokenizer=tok, model=torch.nn.Linear(1, 1))
    NeuronpediaRunner._add_to_tokens_method(stub)  # type: ignore[arg-type]
    model = stub.model
    model.tokenizer = tok  # type: ignore[attr-defined]

    sae = SAE.load_from_disk(args.sae_path, device="cpu")
    store = ActivationsStore.from_sae(
        model=model,  # type: ignore[arg-type]
        sae=sae,
        dataset=args.dataset,
        streaming=True,
        context_size=args.ctx,
        store_batch_size_prompts=8,
        n_batches_in_buffer=16,
        disable_concat_sequences=True,
        device="cpu",
    )

    seen = {tuple(r.tolist()) for r in tokens}
    new_rows = []
    while len(new_rows) < need:
        for seq in store.get_batch_tokens():
            key = tuple(seq.tolist())
            if key not in seen:
                seen.add(key)
                new_rows.append(seq.unsqueeze(0))
                if len(new_rows) == need:
                    break
    out = torch.cat(
        [tokens, torch.cat(new_rows).to(device=tokens.device, dtype=tokens.dtype)],
        dim=0,
    )
    assert out.shape == (args.n_prompts, args.ctx), out.shape
    torch.save(out, args.tokens)
    print(f"saved {tuple(out.shape)} to {args.tokens}")

    if args.cache_dir is not None:
        last = (n_have - 1) // args.prompts_per_forward
        stale = Path(args.cache_dir) / f"model_activations_{last}.pt"
        if stale.exists():
            stale.unlink()
            print(f"removed {stale}; the runner will recompute it")


if __name__ == "__main__":
    main()
