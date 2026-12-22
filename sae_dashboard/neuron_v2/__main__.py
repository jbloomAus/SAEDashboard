"""Command line: python -m sae_dashboard.neuron_v2
{corpus,tokens,run,merge,records,act-range,export,upload,verify,check-rank}."""

from __future__ import annotations

import argparse
import glob
import sys
from typing import Any

import numpy as np
import torch

from sae_dashboard.neuron_v2.constants import TOKEN_BUDGET


def parse_layers(s: str | None) -> list[int] | None:
    return [int(x) for x in s.split(",")] if s else None


def load_model(model_id: str, auto_class: str, dtype: torch.dtype) -> tuple[Any, Any]:
    """Load the HF model and its tokenizer."""
    import transformers

    cls = {
        "causal_lm": transformers.AutoModelForCausalLM,
        "image_text_to_text": transformers.AutoModelForImageTextToText,
    }[auto_class]
    model = cls.from_pretrained(model_id, dtype=dtype, device_map="cuda")
    model.eval()
    model.requires_grad_(False)
    tok = transformers.AutoTokenizer.from_pretrained(model_id)
    return model, tok


def cmd_tokens(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer

    from sae_dashboard.neuron_v2.corpus import tokenize_corpus

    tok = AutoTokenizer.from_pretrained(args.model_id)
    n = tokenize_corpus(args.corpus, args.model, tok, args.prepend_bos, args.max_tok)
    print(f"{args.model}: {n / 1e6:.2f}M tokens", flush=True)


def cmd_run(args: argparse.Namespace) -> None:
    from sae_dashboard.neuron_v2.engine import log
    from sae_dashboard.neuron_v2.pipeline import RunConfig, run_shard
    from sae_dashboard.neuron_v2.sources import (
        DenseMLPSource,
        MoEExpertSource,
        NeuronSource,
        find_decoder,
    )

    torch.manual_seed(args.seed)
    model, tok = load_model(args.model_id, args.auto_class, torch.bfloat16)
    decoder = find_decoder(model)
    layers = parse_layers(args.layers)
    source: NeuronSource
    if args.source == "dense":
        dense = DenseMLPSource(model, layers)
        n_layers_total = len(dense.mlps)
        source = dense
    else:
        if layers is None:
            raise ValueError("--layers is required for --source moe")
        moe = MoEExpertSource(model, layers, router_weighted=args.router_weighted)
        n_layers_total = (
            moe.loop.num_effective_layers if moe.loop else len(decoder.layers)  # type: ignore[arg-type]
        )
        source = moe
    source.stop_after_last = args.stop_after_last
    log(
        f"loaded: {len(source.layer_ids)} layers x {source.n_neurons} neurons, "
        f"act {source.act_fn_name}"
    )
    cfg = RunConfig(
        model_name=args.model,
        hf_id=args.model_id,
        corpus=args.corpus,
        out=args.out,
        corpus_model=args.corpus_model,
        exclude_docs=args.exclude_docs,
        max_tokens=int(args.max_tokens),
        calib_tokens=args.calib_tokens,
        sigma_tokens=args.sigma_tokens,
        calib=args.calib,
        shard=args.shard,
        num_shards=args.num_shards,
        token_budget=args.token_budget,
        merge=not args.no_merge,
        calib_only=args.calib_only,
    )
    run_shard(
        cfg, model, decoder, source, len(tok), n_layers_total, torch.device("cuda")
    )
    log("DONE")


def cmd_merge(args: argparse.Namespace) -> None:
    from sae_dashboard.neuron_v2.merge import merge_run

    files = args.states or sorted(glob.glob(f"{args.out}/state_*-of-*.pt"))
    merge_run(args.out, files)


def cmd_records(args: argparse.Namespace) -> None:
    from sae_dashboard.neuron_v2.records import write_records

    write_records(
        args.run,
        args.corpus,
        parse_layers(args.layers),
        args.workers,
        args.corpus_model,
    )


def cmd_export(args: argparse.Namespace) -> None:
    from sae_dashboard.neuron_v2.export import export_run

    export_run(
        args.run,
        args.corpus,
        args.out,
        args.export_meta,
        parse_layers(args.layers),
        args.workers,
        args.corpus_model,
    )


def cmd_upload(args: argparse.Namespace) -> None:
    from sae_dashboard.neuron_v2.upload import upload_run

    files = upload_run(args.run, args.corpus, args.corpus_model, dry_run=args.dry_run)
    for path, key in files:
        print(("would upload " if args.dry_run else "uploaded ") + f"{path} -> {key}")
    if args.verify and not args.dry_run:
        cmd_verify(args)


def cmd_verify(args: argparse.Namespace) -> None:
    from sae_dashboard.neuron_v2.upload import verify_run

    if verify_run(args.run, args.corpus, args.corpus_model):
        raise SystemExit(1)


def cmd_act_range(args: argparse.Namespace) -> None:
    from sae_dashboard.neuron_v2.act_range import (
        TABLE_NAME,
        Records,
        build_table,
        check_table,
    )

    records = Records(run=args.run, model=args.r2_model)
    out = args.out or (f"{args.run}/{TABLE_NAME}" if args.run else None)
    if out is None:
        raise SystemExit("--out is needed with --r2-model")
    if not args.check_only:
        build_table(records, out, workers=args.workers)
    if args.check and check_table(out, records, n=args.check):
        raise SystemExit(1)


def cmd_corpus(args: argparse.Namespace) -> None:
    from sae_dashboard.neuron_v2.build_corpus import main as corpus_main

    corpus_main(args.rest)


def cmd_check_rank(args: argparse.Namespace) -> None:
    from sae_dashboard.neuron_v2.check_rank import main as check_main

    raise SystemExit(check_main(args.rest))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m sae_dashboard.neuron_v2")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser(
        "corpus",
        help="build the shared corpus (docs.parquet) and its token files; "
        "the v2 corpus is in R2 already",
        add_help=False,
    )
    p.add_argument("rest", nargs=argparse.REMAINDER)
    p.set_defaults(fn=cmd_corpus)

    p = sub.add_parser("tokens", help="tokenize CORPUS/docs.parquet for one model")
    p.add_argument("--corpus", required=True)
    p.add_argument(
        "--model", required=True, help="name of the token folder, e.g. inkling-2-mini"
    )
    p.add_argument("--model-id", required=True, help="HF id of the tokenizer")
    p.add_argument("--prepend-bos", action="store_true")
    p.add_argument("--max-tok", type=int, default=1024)
    p.set_defaults(fn=cmd_tokens)

    p = sub.add_parser("run", help="calibration and main pass (one shard)")
    p.add_argument("--model", required=True, help="Neuronpedia model id, e.g. qwen3-8b")
    p.add_argument("--model-id", required=True, help="HF model id")
    p.add_argument(
        "--auto-class", default="causal_lm", choices=["causal_lm", "image_text_to_text"]
    )
    p.add_argument("--corpus", required=True)
    p.add_argument("--corpus-model", help="token folder name if not --model")
    p.add_argument("--out", required=True)
    p.add_argument("--source", default="dense", choices=["dense", "moe"])
    p.add_argument(
        "--layers", help="comma-separated layers (moe: effective layers); default all"
    )
    p.add_argument(
        "--router-weighted",
        action="store_true",
        help="moe: multiply act by the routing weight",
    )
    p.add_argument(
        "--stop-after-last",
        action="store_true",
        help="skip the layers after the last dashboard layer",
    )
    p.add_argument(
        "--exclude-docs", help="removed_docs.json; these documents are not in the run"
    )
    p.add_argument("--max-tokens", type=float, default=0)
    p.add_argument("--calib-tokens", type=float, default=4e6)
    p.add_argument("--sigma-tokens", type=float, default=3e5)
    p.add_argument("--calib", help="calib.pt to use instead of computing it")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--token-budget", type=int, default=TOKEN_BUDGET)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-merge", action="store_true")
    p.add_argument(
        "--calib-only",
        action="store_true",
        help="only compute OUT/calib.pt (shards then take it with --calib)",
    )
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("merge", help="merge shard states into raw/ and meta.json")
    p.add_argument("--out", required=True)
    p.add_argument("states", nargs="*")
    p.set_defaults(fn=cmd_merge)

    p = sub.add_parser(
        "records", help="write neurons/layer_XX.{json.gz,index.json,idx}"
    )
    p.add_argument("--run", required=True)
    p.add_argument("--corpus", required=True)
    p.add_argument("--corpus-model")
    p.add_argument("--layers")
    p.add_argument("--workers", type=int, default=32)
    p.set_defaults(fn=cmd_records)

    p = sub.add_parser(
        "act-range",
        help="the act range table for the inference server (NEURON_ACT_RANGE_PATH)",
    )
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--run", help="read the records of this run directory")
    g.add_argument("--r2-model", help="read the records of this model in R2")
    p.add_argument("--out", help="default: RUN/neuron_act_range.safetensors")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument(
        "--check",
        type=int,
        default=60,
        help="then compare with this many random records (0: no check)",
    )
    p.add_argument("--check-only", action="store_true", help="check an existing table")
    p.set_defaults(fn=cmd_act_range)

    p = sub.add_parser("export", help="write Neuronpedia export files from the records")
    p.add_argument("--run", required=True)
    p.add_argument("--corpus", required=True)
    p.add_argument("--corpus-model")
    p.add_argument("--out", required=True)
    p.add_argument("--export-meta", required=True)
    p.add_argument("--layers")
    p.add_argument("--workers", type=int, default=8)
    p.set_defaults(fn=cmd_export)

    p = sub.add_parser("upload", help="upload a run to R2")
    p.add_argument("--run", required=True)
    p.add_argument("--corpus", required=True)
    p.add_argument("--corpus-model")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument(
        "--verify", action="store_true", help="then check every file's size in R2"
    )
    p.set_defaults(fn=cmd_upload)

    p = sub.add_parser("verify", help="check that a run's files are in R2")
    p.add_argument("--run", required=True)
    p.add_argument("--corpus", required=True)
    p.add_argument("--corpus-model")
    p.set_defaults(fn=cmd_verify)

    p = sub.add_parser(
        "check-rank",
        help="check an inference server's neuron ranking against the records",
        add_help=False,
    )
    p.add_argument("rest", nargs=argparse.REMAINDER)
    p.set_defaults(fn=cmd_check_rank)

    # corpus and check-rank parse their own options.
    rest = list(sys.argv[1:] if argv is None else argv)
    if rest and rest[0] in ("corpus", "check-rank"):
        args = argparse.Namespace(rest=rest[1:])
        (cmd_corpus if rest[0] == "corpus" else cmd_check_rank)(args)
        return
    args = ap.parse_args(rest)
    args.fn(args)


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
