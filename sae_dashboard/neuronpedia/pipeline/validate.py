"""Check an exported source before it goes anywhere near the database.

Errors stop the pipeline; warnings are printed and recorded. The checks:

* the metadata files exist and name the spec's model (a neuron source needs no
  ``release.jsonl``: its source set belongs to no release);
* feature indexes are unique;
* every feature that fired has activations;
* explanations: no feature explained twice by the same explainer, and the
  share of live features with an explanation is at least
  ``autointerp.min_coverage``;
* scores (optional): each one belongs to an explanation in the export, and with
  ``scoring.enabled`` a warning when some explanations have no score;
* ``model.jsonl`` has a layer count and neuron count (``finalize`` can set
  them from the spec when the export left them at 0).
"""

from __future__ import annotations

import os
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Set, Tuple

from sae_dashboard.neuronpedia.pipeline.autointerp import (
    is_negative_explanation,
    is_too_sparse,
)
from sae_dashboard.neuronpedia.pipeline.exports import (
    METADATA_FILES,
    batch_files,
    iter_jsonl_gz,
    read_jsonl,
    record_stage,
)
from sae_dashboard.neuronpedia.pipeline.scoring import (
    SCORES_FOLDER,
    scored_explanations,
)
from sae_dashboard.neuronpedia.pipeline.spec import ReleaseSpec, SourceRef


@dataclass
class ValidationResult:
    source_id: str
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    stats: Dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors


def validate_source(
    spec: ReleaseSpec,
    ref: SourceRef,
    *,
    require_explanations: bool = True,
    log: Callable[[str], None] = print,
) -> ValidationResult:
    source_dir = spec.source_dir(ref)
    res = ValidationResult(ref.source_id)
    if not os.path.isdir(source_dir):
        res.errors.append(f"{source_dir} does not exist")
        return res

    _check_metadata(spec, ref, source_dir, res)
    features, live = _check_features(spec, source_dir, res)
    _check_activations(source_dir, features, live, res)
    ids = _check_explanations(spec, source_dir, live, require_explanations, res)
    _check_scores(spec, source_dir, ids, res)

    record_stage(
        source_dir,
        "validate",
        ok=res.ok,
        details={"errors": res.errors, "warnings": res.warnings, **res.stats},
    )
    status = "OK" if res.ok else "FAILED"
    log(f"[{ref.source_id}] validate {status} {res.stats}")
    for e in res.errors:
        log(f"  error: {e}")
    for w in res.warnings:
        log(f"  warning: {w}")
    return res


def _check_metadata(
    spec: ReleaseSpec, ref: SourceRef, source_dir: str, res: ValidationResult
) -> None:
    for name in METADATA_FILES:
        if name == "release.jsonl" and ref.kind == "neurons":
            continue
        if not os.path.exists(os.path.join(source_dir, name)):
            res.errors.append(f"{name} is missing")
    for m in read_jsonl(os.path.join(source_dir, "model.jsonl")):
        if m.get("id") != spec.model.id:
            res.errors.append(
                f"model.jsonl names model {m.get('id')!r}, the spec says {spec.model.id!r}"
            )
        for key, spec_value in (
            ("layers", spec.model.layers),
            ("neuronsPerLayer", spec.model.neurons_per_layer),
        ):
            if m.get(key):
                continue
            res.warnings.append(
                f"model.jsonl has {key}=0; finalize will set {spec_value} from the spec"
                if spec_value
                else f"model.jsonl has {key}=0 and the spec does not set it"
            )
    for s in read_jsonl(os.path.join(source_dir, "source.jsonl")):
        if s.get("id") != ref.source_id:
            res.errors.append(
                f"source.jsonl names source {s.get('id')!r}, expected {ref.source_id!r}"
            )


def _check_features(
    spec: ReleaseSpec, source_dir: str, res: ValidationResult
) -> Tuple[Set[str], Set[str]]:
    """Returns (all feature indexes, live ones: fired and not too sparse)."""
    feature_files = batch_files(os.path.join(source_dir, "features"))
    if not feature_files:
        res.errors.append("features/ has no files")
    counts: Counter[str] = Counter()
    live: Set[str] = set()
    threshold = spec.autointerp.frac_nonzero_threshold
    for path in feature_files:
        for row in iter_jsonl_gz(path):
            idx = str(row["index"])
            counts[idx] += 1
            fired = (row.get("maxActApprox") or 0) > 0
            if fired and not is_too_sparse(row.get("frac_nonzero"), threshold):
                live.add(idx)
    dupes = [i for i, n in counts.items() if n > 1]
    if dupes:
        res.errors.append(
            f"{len(dupes)} feature indexes appear twice, e.g. {dupes[:5]}"
        )
    res.stats.update(features=len(counts), live_features=len(live))
    return set(counts), live


def _check_activations(
    source_dir: str, features: Set[str], live: Set[str], res: ValidationResult
) -> None:
    with_acts: Set[str] = set()
    n_acts = 0
    for path in batch_files(os.path.join(source_dir, "activations")):
        for row in iter_jsonl_gz(path):
            with_acts.add(str(row["index"]))
            n_acts += 1
    missing = sorted(live - with_acts, key=_int)
    if missing:
        res.errors.append(
            f"{len(missing)} live features have no activations, e.g. {missing[:5]}"
        )
    stray = with_acts - features
    if stray:
        res.errors.append(f"{len(stray)} activation indexes have no feature row")
    res.stats.update(activations=n_acts)


def _check_explanations(
    spec: ReleaseSpec,
    source_dir: str,
    live: Set[str],
    require_explanations: bool,
    res: ValidationResult,
) -> Set[str]:
    """Returns the ids of the explanations."""
    ids: Set[str] = set()
    keys: Counter[Tuple[str, str, str, bool]] = Counter()
    explained: Set[str] = set()
    for path in batch_files(os.path.join(source_dir, "explanations")):
        for row in iter_jsonl_gz(path):
            idx = str(row["index"])
            key = (
                idx,
                str(row.get("typeName")),
                str(row.get("explanationModelName")),
                is_negative_explanation(row),
            )
            keys[key] += 1
            explained.add(idx)
            ids.add(str(row.get("id")))
    twice = [k for k, n in keys.items() if n > 1]
    if twice:
        res.errors.append(
            f"{len(twice)} features are explained twice by the same explainer "
            f"(would import as duplicates), e.g. indexes {[k[0] for k in twice[:5]]}"
        )
    coverage = len(live & explained) / len(live) if live else 1.0
    res.stats.update(explanations=sum(keys.values()), coverage=round(coverage, 4))
    if not require_explanations:
        return ids
    if not explained:
        res.errors.append("explanations/ has no explanations; run autointerp first")
    elif coverage < spec.autointerp.min_coverage:
        res.errors.append(
            f"only {coverage:.1%} of live features have an explanation "
            f"(autointerp.min_coverage is {spec.autointerp.min_coverage:.0%})"
        )
    return ids


def _check_scores(
    spec: ReleaseSpec, source_dir: str, explanation_ids: Set[str], res: ValidationResult
) -> None:
    scored = scored_explanations(os.path.join(source_dir, SCORES_FOLDER))
    if not scored and not spec.scoring.enabled:
        return
    res.stats.update(scored_explanations=len(scored))
    stray = scored - explanation_ids
    if stray:
        res.errors.append(f"{len(stray)} scores belong to no explanation in the export")
    unscored = len(explanation_ids - scored)
    if unscored and spec.scoring.enabled:
        res.warnings.append(f"{unscored} explanations have no score")


def _int(value: str) -> int:
    return int(value) if value.isdigit() else -1
