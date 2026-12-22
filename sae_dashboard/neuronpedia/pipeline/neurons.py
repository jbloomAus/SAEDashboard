"""Neuron sources: generate and upload with ``sae_dashboard.neuron_v2``.

A ``kind: neurons`` source set is made in one pass over all its layers, so the
neuron stages work on the whole set at once, not one layer at a time:

* generate runs neuron_v2's ``tokens`` (if the corpus has no tokens for the
  model yet), ``run``, ``records`` and ``export``. Each step is skipped when its
  output is already there, so a stopped generate resumes. The export writes the
  regular Neuronpedia export files to ``<exports_dir>/<model>/neurons/<layer>/``,
  which autointerp, validate, upload and import then treat like any source.
* upload also sends the v2 dashboards (records, raw arrays and corpus tokens)
  to R2 with neuron_v2's ``upload``. It needs ``R2_S3_ENDPOINT``,
  ``R2_ACCESS_KEY_ID`` and ``R2_SECRET_ACCESS_KEY``, and is a dry run unless
  ``--write``.

Settings go under the source's ``neuron_v2:`` key::

    sources:
      - kind: neurons
        layers: [0, 1, 2]
        moe: false                       # true: MoE expert units (--source moe)
        neuron_v2:
          corpus: /data/v2corpus         # holds docs.parquet
          hf_model_id: Qwen/Qwen3-8B     # default: model.hf_repo_id
          exclude_docs: /data/v2corpus/removed_docs.json
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

from sae_dashboard.neuronpedia.pipeline.exports import record_stage
from sae_dashboard.neuronpedia.pipeline.spec import ReleaseSpec, SourceRef, SpecError

# neuron_v2 settings, with the command-line option each one becomes.
RUN_OPTIONS = {
    "auto_class": "--auto-class",
    "router_weighted": "--router-weighted",
    "stop_after_last": "--stop-after-last",
    "exclude_docs": "--exclude-docs",
    "max_tokens": "--max-tokens",
    "calib_tokens": "--calib-tokens",
    "sigma_tokens": "--sigma-tokens",
    "token_budget": "--token-budget",
    "seed": "--seed",
}
TOKEN_OPTIONS = {"prepend_bos": "--prepend-bos", "max_tok": "--max-tok"}
OTHER_KEYS = {
    "corpus",
    "corpus_model",
    "hf_model_id",
    "run_dir",
    "workers",
    "dataset",
    "skip_r2",
}
ALLOWED = set(RUN_OPTIONS) | set(TOKEN_OPTIONS) | OTHER_KEYS

Runner = Callable[[List[str]], None]


def _default_runner(argv: List[str]) -> None:
    from sae_dashboard.neuron_v2.__main__ import main

    main(argv)


def settings(spec: ReleaseSpec, ref: SourceRef) -> Dict[str, Any]:
    s = dict(ref.info.neuron_v2 or {})
    unknown = sorted(set(s) - ALLOWED)
    if unknown:
        raise SpecError(
            f"unknown neuron_v2 option(s) {unknown}; choose from {sorted(ALLOWED)}"
        )
    if not s.get("corpus"):
        raise SpecError(
            "a neurons source needs neuron_v2.corpus (the folder with docs.parquet)"
        )
    s.setdefault("hf_model_id", spec.model.hf_repo_id)
    if not s.get("hf_model_id"):
        raise SpecError(
            "a neurons source needs neuron_v2.hf_model_id or model.hf_repo_id"
        )
    s.setdefault("corpus_model", spec.model.id)
    s.setdefault("run_dir", run_dir(spec))
    return s


def run_dir(spec: ReleaseSpec) -> str:
    from sae_dashboard.neuronpedia.pipeline.generate import work_dir

    return os.path.join(work_dir(spec), "neuron_v2", spec.model.id)


def _flags(s: Dict[str, Any], options: Dict[str, str]) -> List[str]:
    out: List[str] = []
    for key, flag in options.items():
        value = s.get(key)
        if value is None or value is False:
            continue
        out += [flag] if value is True else [flag, str(value)]
    return out


def _layers(spec: ReleaseSpec, ref: SourceRef) -> List[int]:
    return [r.layer for r in ref.info.expand() if r.layer is not None]


def run_dims(s: Dict[str, Any]) -> Dict[str, int]:
    """layers, neuronsPerLayer (from the run's meta.json) and dimension (from the
    model's Hugging Face config) for the Model row. Spec values win over these."""
    out: Dict[str, int] = {}
    meta_path = os.path.join(s["run_dir"], "meta.json")
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        for key, column in (
            ("layers", "layers"),
            ("neurons_per_layer", "neuronsPerLayer"),
        ):
            if isinstance(meta.get(key), int) and meta[key] > 0:
                out[column] = meta[key]
    try:
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(s["hf_model_id"])
        text = (
            config.get_text_config() if hasattr(config, "get_text_config") else config
        )
        if isinstance(getattr(text, "hidden_size", None), int):
            out["dimension"] = text.hidden_size
    except Exception:  # noqa: BLE001 - offline or gated: leave dimension unset
        pass
    return out


def export_meta(spec: ReleaseSpec, ref: SourceRef, s: Dict[str, Any]) -> Dict[str, Any]:
    """The export meta file neuron_v2's export reads (model, source set, source rows)."""
    from sae_dashboard.neuronpedia.neuronpedia_export import model_row
    from sae_dashboard.neuronpedia.pipeline.generate import model_row_fields

    creator = spec.release.creator_id or os.environ.get("DEFAULT_CREATOR_ID")
    if not creator:
        raise SpecError(
            "set release.creator_id (or DEFAULT_CREATOR_ID) for neuron exports"
        )
    fields = {**run_dims(s), **model_row_fields(spec)}
    row = model_row(spec.model.id, creator, fields, datetime.now()).__dict__
    model = {k: v.isoformat() if isinstance(v, datetime) else v for k, v in row.items()}
    sourceset: Dict[str, Any] = {}
    if ref.info.set_description:
        sourceset["description"] = ref.info.set_description
    dataset = s.get("dataset") or "neuronpedia v2 corpus"
    return {
        "dataset": dataset,
        "models": {
            spec.model.id: {"model": model, "sourceset": sourceset, "source": {}}
        },
    }


def generate_neurons(
    spec: ReleaseSpec,
    ref: SourceRef,
    log: Callable[[str], None] = print,
    runner: Optional[Runner] = None,
) -> bool:
    """Make the whole neuron source set. Returns True when every layer is exported."""
    run = runner or _default_runner
    s = settings(spec, ref)
    corpus, cm, out = s["corpus"], s["corpus_model"], s["run_dir"]
    layers = _layers(spec, ref)
    layer_arg = ",".join(str(x) for x in layers)
    os.makedirs(out, exist_ok=True)

    if not os.path.exists(os.path.join(corpus, cm, "tokens.npy")):
        log(f"[neurons] tokenizing {corpus} for {cm}")
        run(
            [
                "tokens",
                "--corpus",
                corpus,
                "--model",
                cm,
                "--model-id",
                s["hf_model_id"],
            ]
            + _flags(s, TOKEN_OPTIONS)
        )
    if not os.path.exists(os.path.join(out, "meta.json")):
        log(f"[neurons] neuron_v2 run: {len(layers)} layers -> {out}")
        argv = [
            "run",
            "--model",
            spec.model.id,
            "--model-id",
            s["hf_model_id"],
            "--corpus",
            corpus,
            "--corpus-model",
            cm,
            "--out",
            out,
            "--source",
            "moe" if ref.info.moe else "dense",
            "--layers",
            layer_arg,
        ]
        run(argv + _flags(s, RUN_OPTIONS))
    if not os.path.exists(os.path.join(out, "meta_full.json")):
        log("[neurons] writing per-neuron records")
        argv = ["records", "--run", out, "--corpus", corpus, "--corpus-model", cm]
        if s.get("workers"):
            argv += ["--workers", str(s["workers"])]
        run(argv)
    if not os.path.exists(os.path.join(out, "neuron_act_range.safetensors")):
        log("[neurons] building the act range table for the inference server")
        run(["act-range", "--run", out])
    meta_path = os.path.join(out, "export_meta.json")
    with open(meta_path, "w") as f:
        json.dump(export_meta(spec, ref, s), f, indent=2)
    log(f"[neurons] exporting to {spec.destinations.exports_dir}")
    run(
        [
            "export",
            "--run",
            out,
            "--corpus",
            corpus,
            "--corpus-model",
            cm,
            "--out",
            spec.destinations.exports_dir,
            "--export-meta",
            meta_path,
            "--layers",
            layer_arg,
        ]
    )
    ok = True
    for r in ref.info.expand():
        folder = spec.source_dir(r)
        if not os.path.isdir(folder):
            log(f"[{r.source_id}] neuron export is missing: {folder}")
            ok = False
            continue
        record_stage(
            folder,
            "generate",
            ok=True,
            details={"tool": "neuron_v2", "run_dir": out, "corpus": corpus},
        )
    return ok


def upload_dashboards(
    spec: ReleaseSpec,
    ref: SourceRef,
    write: bool = False,
    log: Callable[[str], None] = print,
    runner: Optional[Runner] = None,
) -> None:
    """Send the v2 dashboards to R2 (a dry run lists the files)."""
    s = settings(spec, ref)
    if s.get("skip_r2"):
        log("[neurons] R2 upload skipped (neuron_v2.skip_r2)")
        return
    argv = [
        "upload",
        "--run",
        s["run_dir"],
        "--corpus",
        s["corpus"],
        "--corpus-model",
        s["corpus_model"],
    ]
    argv.append("--verify" if write else "--dry-run")
    log(f"[neurons] R2 dashboards {'upload' if write else 'dry run'}")
    (runner or _default_runner)(argv)
