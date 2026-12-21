"""Generate dashboards for the spec's SAE sources with ``neuronpedia-runner``.

Each SAE source becomes one ``NeuronpediaRunnerConfig``: the release, model and
source fields come from the spec, and every key under ``generate:`` in the spec
is passed to the runner as is (``n_prompts_total``, ``model_backend``,
``huggingface_dataset_path``, ``model_dtype`` and so on, as listed on
``NeuronpediaRunnerConfig``). The runner writes its ``batch-*.json`` files to
``<work_dir>/<model>/<source>`` and converts them straight into the export
layout under ``destinations.exports_dir``.

The runner skips batches it has already written, so running this stage again
after a crash picks up where it stopped.

Per source, set in ``sources:``:

* ``hf_repo_id``: the Hugging Face repo (or sae_lens release) holding the SAEs.
* ``path_template``: the SAE's path inside it, with ``{layer}`` and
  ``{source_id}`` filled in, for example ``layer_{layer}/width_16k/canonical``.
* ``converter``: the sae_lens loader name, when sae_lens cannot infer it.
"""

from __future__ import annotations

import dataclasses
import os
from typing import Any, Callable, Dict, List, Optional

from sae_dashboard.neuronpedia.pipeline.exports import record_stage
from sae_dashboard.neuronpedia.pipeline.spec import ReleaseSpec, SourceRef, SpecError

# Spec ModelInfo field -> Model column, for the exported Model row.
_MODEL_ROW = (
    ("display_name", "displayName"),
    ("display_name_short", "displayNameShort"),
    ("tlens_id", "tlensId"),
    ("instruct", "instruct"),
    ("inference_enabled", "inferenceEnabled"),
    ("layers", "layers"),
    ("neurons_per_layer", "neuronsPerLayer"),
    ("dimension", "dimension"),
    ("owner", "owner"),
    ("website", "website"),
)

# Runner fields the spec sets itself; ``generate:`` may not override them.
_SPEC_OWNED = {
    "sae_set",
    "sae_path",
    "outputs_dir",
    "np_set_name",
    "np_sae_id_suffix",
    "layer",
    "sae_converter_name",
    "output_neuronpedia_exports",
    "neuronpedia_exports_dir",
    "neuronpedia_creator_name",
    "neuronpedia_creator_id",
    "neuronpedia_release_id",
    "neuronpedia_release_title",
    "neuronpedia_release_url",
    "neuronpedia_source_set_description",
    "neuronpedia_model_name",
    "neuronpedia_hf_weights_repo_id",
    "neuronpedia_hf_weights_path",
    "neuronpedia_model_fields",
}

# Keys under ``generate:`` read by this stage, not passed to the runner.
_STAGE_KEYS = {"work_dir"}


def work_dir(spec: ReleaseSpec) -> str:
    """Where the runner's raw ``batch-*.json`` files go."""
    configured = spec.generate.get("work_dir")
    if configured:
        return str(configured)
    exports = spec.destinations.exports_dir.rstrip(os.sep)
    return os.path.join(os.path.dirname(exports) or ".", "dashboard_outputs")


def model_row_fields(spec: ReleaseSpec) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for attr, column in _MODEL_ROW:
        value = getattr(spec.model, attr)
        if value is not None:
            out[column] = value
    return out


def runner_config(spec: ReleaseSpec, ref: SourceRef) -> Any:
    """The ``NeuronpediaRunnerConfig`` that generates one SAE source."""
    from sae_dashboard.neuronpedia.neuronpedia_runner_config import (
        NeuronpediaRunnerConfig,
    )

    if ref.kind != "sae":
        raise SpecError(
            f"source {ref.source_id}: generate handles SAE sources only so far; "
            f"generate {ref.kind} sources with their own runner"
        )
    info = ref.info
    if not info.hf_repo_id or not info.path_template:
        raise SpecError(
            f"source set {ref.set_name!r} needs hf_repo_id and path_template to generate"
        )
    if not spec.release.url:
        raise SpecError(
            "release.url is needed to generate (it goes on the release row)"
        )

    fields = {f.name for f in dataclasses.fields(NeuronpediaRunnerConfig)}
    options = {k: v for k, v in spec.generate.items() if k not in _STAGE_KEYS}
    unknown = sorted(set(options) - fields)
    if unknown:
        raise SpecError(
            f"generate has unknown runner option(s) {unknown}; "
            "see NeuronpediaRunnerConfig for the list"
        )
    owned = sorted(set(options) & _SPEC_OWNED)
    if owned:
        raise SpecError(
            f"generate sets {owned}, which come from the rest of the spec; remove them"
        )

    sae_path = info.path_template.format(layer=ref.layer, source_id=ref.source_id)
    _, _, suffix = ref.source_id.partition("__")
    return NeuronpediaRunnerConfig(
        sae_set=info.hf_repo_id,
        sae_path=sae_path,
        outputs_dir=os.path.join(work_dir(spec), spec.model.id, ref.source_id),
        np_set_name=ref.set_name,
        np_sae_id_suffix=suffix or None,
        layer=ref.layer,
        sae_converter_name=info.converter,
        output_neuronpedia_exports=True,
        neuronpedia_exports_dir=spec.destinations.exports_dir,
        neuronpedia_creator_name=spec.release.creator_name,
        neuronpedia_creator_id=spec.release.creator_id,
        neuronpedia_release_id=spec.release.id,
        neuronpedia_release_title=spec.release.title,
        neuronpedia_release_url=spec.release.url,
        neuronpedia_source_set_description=info.set_description or ref.set_name,
        neuronpedia_model_name=spec.model.id,
        neuronpedia_hf_weights_repo_id=info.hf_repo_id,
        neuronpedia_hf_weights_path=sae_path,
        neuronpedia_model_fields=model_row_fields(spec),
        **options,
    )


def run_generate(
    spec: ReleaseSpec,
    ref: SourceRef,
    *,
    log: Callable[[str], None] = print,
    runner_factory: Optional[Callable[[Any], Any]] = None,
) -> bool:
    """Generate one source's dashboards and export them."""
    cfg = runner_config(spec, ref)
    if runner_factory is None:
        from sae_dashboard.neuronpedia.neuronpedia_runner import NeuronpediaRunner

        runner_factory = NeuronpediaRunner
    log(f"[{ref.source_id}] generating {cfg.sae_set} / {cfg.sae_path}")
    runner = runner_factory(cfg)
    runner.run()
    source_dir = spec.source_dir(ref)
    if not os.path.isdir(source_dir):
        log(
            f"[{ref.source_id}] the runner finished but wrote no export at {source_dir}"
        )
        return False
    import sae_dashboard

    record_stage(
        source_dir,
        "generate",
        ok=True,
        details={
            "sae_dashboard_version": getattr(sae_dashboard, "__version__", None),
            "model_backend": getattr(cfg, "model_backend", None),
            "runner_outputs_dir": getattr(cfg, "outputs_dir", None),
            "n_prompts_total": cfg.n_prompts_total,
            "n_tokens_in_prompt": cfg.n_tokens_in_prompt,
            "dataset": cfg.huggingface_dataset_path,
        },
    )
    return True


def unsupported(refs: List[SourceRef]) -> List[str]:
    return [r.source_id for r in refs if r.kind != "sae"]
