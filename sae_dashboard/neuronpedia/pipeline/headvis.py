"""HeadVis for the spec's model, from the ``headvis:`` section of the spec.

``generate`` computes the model's HeadVis tree (``sae_dashboard.headvis compute``)
under ``<exports_dir>/<model>/headvis/<dataset>/``, unless a complete tree is
already there (``--force`` computes it again). ``import`` loads its per-head
metrics and sampled sequences into ``ModelHeadMetrics`` and ``ModelHeadSequence``,
as a dry run unless ``--write``. Rows already in the database are skipped.

Every key under ``headvis:`` is a ``headvis compute`` option, with underscores
for dashes: ``dataset_name`` and ``n_sequences`` are needed, and ``batch_size``,
``seq_len``, ``dtype``, ``n_intervals`` and the rest are optional. ``model_name``
(the Hugging Face model) defaults to ``model.hf_repo_id``. For example::

    headvis:
      dataset_name: monology/pile-uncopyrighted
      n_sequences: 16384
      batch_size: 8
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, List, Optional

from sae_dashboard.neuronpedia.pipeline.spec import ReleaseSpec, SpecError

# Set from the rest of the spec, not under headvis:.
_OWNED = {"np_model_id", "np_model_map", "exports_dir"}


def _model_name(spec: ReleaseSpec) -> str:
    name = spec.headvis.get("model_name") or spec.model.hf_repo_id
    if not name:
        raise SpecError("headvis needs model_name, or model.hf_repo_id in the spec")
    return str(name)


def compute_argv(spec: ReleaseSpec) -> List[str]:
    """The ``headvis compute`` arguments for the spec's model."""
    from sae_dashboard.headvis.compute import parse_args

    options = dict(spec.headvis)
    owned = sorted(set(options) & _OWNED)
    if owned:
        raise SpecError(f"headvis sets {owned}, which come from the rest of the spec")
    for key in ("dataset_name", "n_sequences"):
        if key not in options:
            raise SpecError(f"headvis needs {key}")
    options["model_name"] = _model_name(spec)
    argv = [
        "--np-model-id",
        spec.model.id,
        "--exports-dir",
        spec.destinations.exports_dir,
    ]
    for key, value in options.items():
        flag = "--" + key.replace("_", "-")
        if value is True:
            argv.append(flag)
        elif value is False or value is None:
            continue
        else:
            argv += [flag, str(value)]
    try:
        parse_args(argv)
    except SystemExit as e:
        raise SpecError(f"headvis has an option headvis compute does not take: {e}")
    return argv


def run_dir(spec: ReleaseSpec) -> Path:
    from sae_dashboard.headvis.run_all import run_dir_for_model

    return run_dir_for_model(
        Path(spec.destinations.exports_dir),
        spec.model.id,
        str(spec.headvis["dataset_name"]),
    )


def generate_headvis(
    spec: ReleaseSpec,
    *,
    force: bool = False,
    log: Callable[[str], None] = print,
    compute: Optional[Callable[[List[str]], None]] = None,
) -> bool:
    """Compute the model's HeadVis tree, unless it is already there."""
    from sae_dashboard.headvis.run_all import run_tree_is_complete

    argv = compute_argv(spec)
    target = run_dir(spec)
    if run_tree_is_complete(target) and not force:
        log(f"[headvis] already computed at {target} (pass --force to compute again)")
        return True
    if compute is None:
        from sae_dashboard.headvis.compute import main as compute

    log(f"[headvis] computing {_model_name(spec)} into {target}")
    compute(argv)
    if not run_tree_is_complete(target):
        log(f"[headvis] finished but no complete tree at {target}")
        return False
    return True


def import_headvis(
    spec: ReleaseSpec,
    *,
    write: bool,
    log: Callable[[str], None] = print,
    loaders: Optional[List[Callable[[List[str]], None]]] = None,
) -> bool:
    """Load the model's HeadVis metrics and sequences (a dry run unless ``write``)."""
    from sae_dashboard.headvis.run_all import run_tree_is_complete

    target = run_dir(spec)
    if not run_tree_is_complete(target):
        log(f"[headvis] nothing to import: no complete tree at {target}")
        return False
    if loaders is None:
        from sae_dashboard.headvis.load_metrics import main as load_metrics
        from sae_dashboard.headvis.load_sequences import main as load_sequences

        loaders = [load_metrics, load_sequences]
    argv = [
        os.fspath(spec.destinations.exports_dir),
        "--np-model-id",
        spec.model.id,
        "--db-env",
        spec.destinations.db_env,
    ] + (["--write"] if write else [])
    log(f"[headvis] import {'(WRITE)' if write else '(dry run)'} from {target}")
    for load in loaders:
        load(argv)
    return True
