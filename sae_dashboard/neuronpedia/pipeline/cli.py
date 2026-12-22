"""``python -m sae_dashboard.neuronpedia.pipeline <command> spec.yaml``

Commands (each takes ``--sources`` to limit it to some source ids or layers):

  status     what each source has done so far
  generate   make dashboards and export them (GPU): neuronpedia-runner for SAEs,
             the vector runner for vectors, neuron_v2 for neurons, and the
             model's HeadVis tree if the spec has a headvis: section
  autointerp explain features that have no explanation yet
  score      rate the explanations with Jev (off unless scoring.enabled is true)
  validate   check the exported files
  upload     copy the export to destinations.s3, never deleting; neurons also send
             their v2 dashboards to R2 (dry run unless --write)
  import     load into Postgres, HeadVis included (dry run unless --write)
  finalize   set the Model row from the spec (dry run unless --write)
  run        generate, autointerp, score (if enabled), validate, upload, import, finalize in order
             (generate skips sources it has already finished)

Secrets come from the environment, or from a ``.env`` file next to the spec or
in the current directory: ``OPENROUTER_API_KEY`` / ``OPENAI_API_KEY`` for
auto-interp and embeddings, ``TYPESAFE_API_KEY`` for scoring, and the variable named by ``destinations.db_env``
(``POSTGRES_URL_NON_POOLING`` by default) for the database.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Callable, Dict, List, Optional

from sae_dashboard.neuronpedia.pipeline.exports import batch_files, read_manifest
from sae_dashboard.neuronpedia.pipeline.spec import (
    ReleaseSpec,
    SourceRef,
    SpecError,
    load_spec,
)

STAGES = (
    "generate",
    "autointerp",
    "score",
    "validate",
    "upload",
    "import",
    "finalize",
)


def load_dotenv_files(paths: List[str]) -> List[str]:
    """Read KEY=VALUE lines into os.environ without overriding what is set.
    Returns the files read."""
    read: List[str] = []
    for path in paths:
        if not os.path.isfile(path):
            continue
        read.append(path)
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                if line.startswith("export "):
                    line = line[len("export ") :]
                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip()
                if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
                    value = value[1:-1]
                os.environ.setdefault(key, value)
    return read


def _refs(spec: ReleaseSpec, sources: Optional[str]) -> List[SourceRef]:
    only = [s.strip() for s in sources.split(",")] if sources else None
    return spec.source_refs(only)


def cmd_status(
    spec: ReleaseSpec, refs: List[SourceRef], log: Callable[[str], None]
) -> int:
    log(f"{'source':<32} {'files':<34} stages")
    for ref in refs:
        d = spec.source_dir(ref)
        if not os.path.isdir(d):
            log(f"{ref.source_id:<32} {'(not exported yet)':<34}")
            continue
        counts = {
            folder: len(batch_files(os.path.join(d, folder)))
            for folder in ("features", "activations", "explanations")
        }
        scores = len(batch_files(os.path.join(d, "explanation-scores")))
        if scores:
            counts["scores"] = scores
        files = " ".join(f"{k[:4]}={v}" for k, v in counts.items())
        stages = read_manifest(d)["stages"]
        marks = " ".join(
            f"{s}:{'ok' if stages[s].get('ok') else 'FAILED'}"
            for s in STAGES
            if s in stages
        )
        log(f"{ref.source_id:<32} {files:<34} {marks or '-'}")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m sae_dashboard.neuronpedia.pipeline",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("command", choices=("status", "run") + STAGES)
    parser.add_argument("spec", help="the release run spec (YAML)")
    parser.add_argument("--sources", help="comma-separated source ids or layers")
    parser.add_argument(
        "--write",
        action="store_true",
        help="upload/import/finalize: really do it (default is a dry run)",
    )
    parser.add_argument(
        "--stages",
        help=f"run: comma-separated subset of {','.join(STAGES)}",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="autointerp/score: explain or score at most this many (for a test)",
    )
    parser.add_argument(
        "--parts",
        help="import: comma-separated subset of metadata,features,activations,explanations,explanation-scores,token-lists",
    )
    parser.add_argument(
        "--update-features",
        action="store_true",
        help="import: replace existing feature (Neuron) rows instead of skipping them",
    )
    parser.add_argument(
        "--explanation-type", help="import: only explanations of this typeName"
    )
    parser.add_argument(
        "--no-prewarm",
        action="store_true",
        help="import: skip pg_prewarm of the explanation indexes (when they do not "
        "fit in shared_buffers, prewarming evicts the rest of the cache)",
    )
    parser.add_argument(
        "--batch-rows",
        type=int,
        default=None,
        help="import: rows per insert and commit (default: 2000, explanations 10000)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="generate: run again for sources already generated",
    )
    parser.add_argument(
        "--skip-validate",
        action="store_true",
        help="upload/import: do not require a passing validate first",
    )
    parser.add_argument(
        "--no-explanations",
        action="store_true",
        help="validate: do not require explanations",
    )
    parser.add_argument(
        "--exports-dir", help="override destinations.exports_dir from the spec"
    )
    args = parser.parse_args(argv)
    log: Callable[[str], None] = lambda m: print(m, flush=True)

    spec_dir = os.path.dirname(os.path.abspath(args.spec))
    load_dotenv_files(
        [os.path.join(spec_dir, ".env"), os.path.join(os.getcwd(), ".env")]
    )
    try:
        spec = load_spec(args.spec)
        if args.exports_dir:
            spec.destinations.exports_dir = args.exports_dir
        refs = _refs(spec, args.sources)
    except SpecError as e:
        log(f"spec error: {e}")
        return 2

    if args.command == "status":
        return cmd_status(spec, refs, log)

    stages: List[str]
    if args.command == "run":
        if args.stages:
            stages = [s.strip() for s in args.stages.split(",")]
        else:
            stages = [s for s in STAGES if s != "score" or spec.scoring.enabled]
        bad = sorted(set(stages) - set(STAGES))
        if bad:
            log(f"unknown stage(s) {bad}")
            return 2
    else:
        stages = [args.command]

    try:
        return _run(spec, refs, stages, args, log)
    except (RuntimeError, FileNotFoundError, SpecError) as e:
        # Expected problems (missing env var, unknown explainer type, a model
        # that is not in the database) get one line, not a traceback.
        log(f"error: {e}")
        return 1


def _run(
    spec: ReleaseSpec,
    refs: List[SourceRef],
    stages: List[str],
    args: argparse.Namespace,
    log: Callable[[str], None],
) -> int:
    failures: Dict[str, List[str]] = {}
    for stage in STAGES:
        if stage not in stages:
            continue
        if spec.headvis and stage in ("generate", "import"):
            if args.sources:
                log(f"[headvis] {stage} skipped: --sources limits this run to sources")
            elif not _run_headvis(stage, spec, args, log):
                failures.setdefault(stage, []).append("headvis")
        if stage == "finalize":
            from sae_dashboard.neuronpedia.pipeline.db_import import database_url
            from sae_dashboard.neuronpedia.pipeline.finalize import finalize_model

            finalize_model(
                spec, database_url(spec.destinations.db_env), write=args.write, log=log
            )
            continue
        for ref in refs:
            ok = _run_stage(stage, spec, ref, args, log)
            if not ok:
                failures.setdefault(stage, []).append(ref.source_id)
        if stage in failures and args.command == "run":
            log(f"stopping: {stage} failed for {failures[stage]}")
            return 1
    if failures:
        for stage, ids in failures.items():
            log(f"{stage} failed for {ids}")
        return 1
    return 0


def _run_headvis(
    stage: str, spec: ReleaseSpec, args: argparse.Namespace, log: Callable[[str], None]
) -> bool:
    from sae_dashboard.neuronpedia.pipeline import headvis

    if stage == "generate":
        return headvis.generate_headvis(spec, force=args.force, log=log)
    return headvis.import_headvis(spec, write=args.write, log=log)


def _run_stage(
    stage: str,
    spec: ReleaseSpec,
    ref: SourceRef,
    args: argparse.Namespace,
    log: Callable[[str], None],
) -> bool:
    source_dir = spec.source_dir(ref)
    if stage == "generate":
        from sae_dashboard.neuronpedia.pipeline.generate import run_generate

        done = read_manifest(source_dir)["stages"].get("generate", {})
        exported = bool(batch_files(os.path.join(source_dir, "features")))
        if (done.get("ok") or exported) and not args.force:
            log(
                f"[{ref.source_id}] already has an export (pass --force to generate again)"
            )
            return True
        if ref.kind == "neurons":
            from sae_dashboard.neuronpedia.pipeline.neurons import generate_neurons

            # One neuron_v2 pass makes every layer of the set.
            return generate_neurons(spec, ref, log=log)
        return run_generate(spec, ref, log=log)
    if stage == "autointerp":
        from sae_dashboard.neuronpedia.pipeline.autointerp import run_autointerp

        # A few features that never get an explanation are normal; validate's
        # coverage check decides whether the source can go on.
        run_autointerp(spec, ref, limit=args.limit, log=log)
        return True
    if stage == "score":
        from sae_dashboard.neuronpedia.pipeline.scoring import run_scoring

        # A few failed scores are normal, and running again fills them in.
        run_scoring(spec, ref, limit=args.limit, log=log)
        return True
    if stage == "validate":
        from sae_dashboard.neuronpedia.pipeline.validate import validate_source

        return validate_source(
            spec, ref, require_explanations=not args.no_explanations, log=log
        ).ok
    if stage in ("upload", "import") and not args.skip_validate:
        validated = read_manifest(source_dir)["stages"].get("validate", {})
        if not validated.get("ok"):
            log(
                f"[{ref.source_id}] no {stage}: validate has not passed "
                "(run validate, or pass --skip-validate)"
            )
            return False
    if stage == "upload":
        from sae_dashboard.neuronpedia.pipeline.upload import upload_source

        if ref.kind == "neurons" and ref == ref.info.expand()[0]:
            from sae_dashboard.neuronpedia.pipeline.neurons import upload_dashboards

            # The v2 dashboards are one upload for the whole set, to R2.
            upload_dashboards(spec, ref, write=args.write, log=log)
        if not spec.destinations.s3:
            log(f"[{ref.source_id}] upload skipped: destinations.s3 is not set")
            return args.command == "run"
        upload_source(spec, ref, write=args.write, log=log)
        return True
    if stage == "import":
        from sae_dashboard.neuronpedia.pipeline.db_import import (
            PARTS,
            ImportOptions,
            database_url,
            import_source,
        )

        parts = tuple(p.strip() for p in args.parts.split(",")) if args.parts else PARTS
        log(f"[{ref.source_id}] import {'(WRITE)' if args.write else '(dry run)'}")
        import_source(
            source_dir,
            database_url(spec.destinations.db_env),
            ImportOptions(
                write=args.write,
                parts=parts,
                update_features=args.update_features,
                explanation_type=args.explanation_type,
                prewarm=not args.no_prewarm,
                batch_rows=args.batch_rows,
                is_neurons=ref.kind == "neurons",
            ),
            log=log,
        )
        return True
    raise ValueError(stage)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
