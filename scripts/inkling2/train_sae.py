"""
Train a Matryoshka BatchTopK SAE on Inkling 2 Mini with stock SAELens, using
LoopedHookedProxyLM so hook names can address a specific pass of a looped layer.

    python train_sae.py --hook blocks.24.mlp.hook_in --tokens 2_000_000 --out /workspace/sae_smoke
"""

import argparse
import os

from common import MODEL_ID, load_inkling
from sae_lens import (
    LanguageModelSAERunnerConfig,
    LanguageModelSAETrainingRunner,
    LoggingConfig,
)
from sae_lens.saes.matryoshka_batchtopk_sae import MatryoshkaBatchTopKTrainingSAEConfig

from sae_dashboard.looped_hooked_lm import LoopedHookedProxyLM

p = argparse.ArgumentParser()
p.add_argument("--hook", default="blocks.24.mlp.hook_in")
p.add_argument("--tokens", type=int, default=200_000_000)
p.add_argument("--d_sae", type=int, default=32768)
p.add_argument("--k", type=int, default=64)
p.add_argument("--widths", default="128,512,2048,8192,32768")
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--batch_tokens", type=int, default=4096)
p.add_argument("--store_batch_prompts", type=int, default=32)
p.add_argument("--n_seq_buffer", type=int, default=128)
p.add_argument("--ctx", type=int, default=256)
p.add_argument("--out", default="/workspace/sae_out")
p.add_argument("--wandb", action="store_true")
p.add_argument("--n_checkpoints", type=int, default=4)
args = p.parse_args()

widths = [int(w) for w in args.widths.split(",")]
assert widths[-1] == args.d_sae

model, tokenizer = load_inkling()
proxy = LoopedHookedProxyLM(model, tokenizer, hook_names=[args.hook])

total_steps = args.tokens // args.batch_tokens
cfg = LanguageModelSAERunnerConfig(
    sae=MatryoshkaBatchTopKTrainingSAEConfig(
        d_in=model.config.text_config.hidden_size,
        d_sae=args.d_sae,
        k=args.k,
        matryoshka_widths=widths,
        dtype="float32",
        device="cuda",
        normalize_activations="expected_average_only_in",
    ),
    model_name=MODEL_ID,
    model_class_name="AutoModelForCausalLM",  # overridden by override_model
    hook_name=args.hook,
    dataset_path="monology/pile-uncopyrighted",
    is_dataset_tokenized=False,
    streaming=True,
    context_size=args.ctx,
    prepend_bos=False,  # Inkling has no BOS token; position 0 isn't an outlier
    training_tokens=args.tokens,
    train_batch_size_tokens=args.batch_tokens,
    store_batch_size_prompts=args.store_batch_prompts,
    # needs sae-lens >= 6.57 (newer than the dev lock)
    n_sequences_in_buffer=args.n_seq_buffer,  # pyright: ignore[reportCallIssue]
    lr=args.lr,
    lr_warm_up_steps=1000,
    lr_decay_steps=total_steps // 5,
    lr_scheduler_name="constant",
    device="cuda",
    act_store_device="cuda",
    dtype="float32",
    autocast_lm=False,
    seed=42,
    n_checkpoints=args.n_checkpoints,
    checkpoint_path=os.path.join(args.out, "checkpoints"),
    output_path=os.path.join(args.out, "final"),
    save_final_checkpoint=True,
    n_batches_for_norm_estimate=100,
    eval_batch_size_prompts=4,
    n_eval_batches=4,
    logger=LoggingConfig(
        log_to_wandb=args.wandb,
        wandb_project="inkling2-mini-sae",
        run_name=f"matryoshka-bt-{args.hook}-{args.d_sae}-k{args.k}",
        wandb_log_frequency=50,
        eval_every_n_wandb_logs=20,
    ),
)

runner = LanguageModelSAETrainingRunner(cfg, override_model=proxy)
sae = runner.run()
print("done; saved to", cfg.output_path)
