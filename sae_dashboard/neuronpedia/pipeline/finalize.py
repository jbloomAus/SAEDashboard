"""Bring the prod ``Model`` row in line with the run spec.

The export writes placeholder model metadata (``layers=0``,
``neuronsPerLayer=0``, ``displayName`` = the id), and the import never
overwrites an existing Model. ``finalize`` sets the fields the spec names,
plus the model's default source set and source, and prints a diff first.
Fields the spec leaves out are left alone. Nothing is written without
``write=True``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from sae_dashboard.neuronpedia.pipeline.db_import import _connect
from sae_dashboard.neuronpedia.pipeline.spec import ReleaseSpec

# spec ModelInfo field -> Model column
MODEL_FIELDS: Tuple[Tuple[str, str], ...] = (
    ("display_name", "displayName"),
    ("display_name_short", "displayNameShort"),
    ("hf_repo_id", "hfRepoId"),
    ("tlens_id", "tlensId"),
    ("instruct", "instruct"),
    ("thinking", "thinking"),
    ("inference_enabled", "inferenceEnabled"),
    ("layers", "layers"),
    ("neurons_per_layer", "neuronsPerLayer"),
    ("dimension", "dimension"),
    ("owner", "owner"),
    ("website", "website"),
)


@dataclass
class FinalizeResult:
    model_id: str
    changes: List[Tuple[str, Any, Any]] = field(default_factory=list)
    written: bool = False


def desired_model_values(spec: ReleaseSpec) -> Dict[str, Any]:
    wanted: Dict[str, Any] = {}
    for attr, column in MODEL_FIELDS:
        value = getattr(spec.model, attr)
        if value is not None:
            wanted[column] = value
    default = spec.default_source()
    if default is not None:
        wanted["defaultSourceSetName"] = default.set_name
        wanted["defaultSourceId"] = default.source_id
    return wanted


def finalize_model(
    spec: ReleaseSpec,
    db_url: str,
    *,
    write: bool = False,
    log: Callable[[str], None] = print,
    conn: Optional[Any] = None,
) -> FinalizeResult:
    wanted = desired_model_values(spec)
    result = FinalizeResult(spec.model.id)
    own = conn is None
    db: Any = conn if conn is not None else _connect(db_url)
    try:
        columns = list(wanted)
        with db.cursor() as cur:
            cur.execute(
                "SELECT "
                + ", ".join(f'"{c}"' for c in columns or ["id"])
                + ' FROM "Model" WHERE id = %s',
                (spec.model.id,),
            )
            row = cur.fetchone()
        if row is None:
            raise RuntimeError(
                f"model {spec.model.id!r} is not in the database; run import first"
            )
        current = dict(zip(columns, row))
        result.changes = [
            (c, current[c], v) for c, v in wanted.items() if current[c] != v
        ]
        if not result.changes:
            log(f"model {spec.model.id}: nothing to change")
            return result
        log(f"model {spec.model.id}:")
        for c, old, new in result.changes:
            log(f"  {c}: {old!r} -> {new!r}")
        if write:
            sets = ", ".join(f'"{c}" = %s' for c, _, _ in result.changes)
            with db.cursor() as cur:
                cur.execute(
                    f'UPDATE "Model" SET {sets}, "updatedAt" = now() WHERE id = %s',
                    [new for _, _, new in result.changes] + [spec.model.id],
                )
            db.commit()
            result.written = True
            log("  written")
        else:
            db.rollback()
            log("  dry run: pass --write to apply")
        return result
    finally:
        if own:
            db.close()
