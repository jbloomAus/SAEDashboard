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

Vector sources (``kind: vectors``) run ``NeuronpediaVectorRunner`` instead. Per
source:

* ``hook_template``: the TransformerLens hook the vectors read, with ``{layer}``
  filled in, for example ``blocks.{layer}.hook_resid_post``.
* ``path_template``: the vectors file ([n_vectors, d_in] in ``.pt``,
  ``.safetensors`` or ``.npy``), in ``hf_repo_id`` if that is set and on disk
  if not.

Keys under ``generate:`` that the vector runner also has (``n_prompts_total``,
``huggingface_dataset_path``, ``model_dtype``, ``n_prompts_in_forward_pass`` and
so on) are passed to it; the SAE-only ones are left out. The model is loaded by
``model.tlens_id`` if the spec sets it, and ``model.id`` if not.
"""

from __future__ import annotations

import dataclasses
import os
from typing import Any, Callable, Dict, List, Optional, Tuple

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


# Vector runner fields the spec sets itself.
_VECTOR_SPEC_OWNED = {
    "outputs_dir",
    "vector_names",
    "model_id",
    "layer",
    "np_set_name",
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


def vector_runner_config(spec: ReleaseSpec, ref: SourceRef) -> Tuple[Any, List[str]]:
    """The ``NeuronpediaVectorRunnerConfig`` for one vector source, and the
    ``generate:`` keys it leaves out because the vector runner has no such option."""
    from sae_dashboard.neuronpedia.neuronpedia_runner_config import (
        NeuronpediaVectorRunnerConfig,
    )

    info = ref.info
    if ref.kind != "vectors":
        raise SpecError(f"source {ref.source_id} is not a vector source")
    if not info.hook_template or not info.path_template:
        raise SpecError(
            f"source set {ref.set_name!r} needs hook_template and path_template to generate"
        )
    if ref.layer is None:
        raise SpecError(
            f"vector source {ref.source_id} needs a layer to fill hook_template"
        )
    if not spec.release.url:
        raise SpecError(
            "release.url is needed to generate (it goes on the release row)"
        )
    fields = {f.name for f in dataclasses.fields(NeuronpediaVectorRunnerConfig)}
    options = {k: v for k, v in spec.generate.items() if k not in _STAGE_KEYS}
    owned = sorted(set(options) & _VECTOR_SPEC_OWNED)
    if owned:
        raise SpecError(
            f"generate sets {owned}, which come from the rest of the spec; remove them"
        )
    skipped = sorted(set(options) - fields)
    path = info.path_template.format(layer=ref.layer, source_id=ref.source_id)
    cfg = NeuronpediaVectorRunnerConfig(
        outputs_dir=os.path.join(work_dir(spec), spec.model.id, ref.source_id),
        np_set_name=ref.set_name,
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
        neuronpedia_hf_weights_path=path,
        neuronpedia_model_fields=model_row_fields(spec),
        **{k: v for k, v in options.items() if k in fields},
    )
    return cfg, skipped


def load_vector_set(spec: ReleaseSpec, ref: SourceRef) -> Any:
    """The VectorSet of one vector source: its file, read at its hook."""
    from sae_dashboard.vector_set import VectorSet

    info = ref.info
    assert info.hook_template and info.path_template and ref.layer is not None
    path = info.path_template.format(layer=ref.layer, source_id=ref.source_id)
    if info.hf_repo_id:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(repo_id=info.hf_repo_id, filename=path)
    return VectorSet.from_tensor_file(
        path,
        hook_point=info.hook_template.format(layer=ref.layer),
        hook_layer=ref.layer,
        model_name=spec.model.tlens_id or spec.model.id,
    )


def run_generate(
    spec: ReleaseSpec,
    ref: SourceRef,
    *,
    log: Callable[[str], None] = print,
    runner_factory: Optional[Callable[..., Any]] = None,
    vector_set_loader: Optional[Callable[[ReleaseSpec, SourceRef], Any]] = None,
) -> bool:
    """Generate one source's dashboards and export them."""
    if ref.kind == "vectors":
        cfg, skipped = vector_runner_config(spec, ref)
        if skipped:
            log(f"[{ref.source_id}] not used for vector sources: {skipped}")
        vector_set = (vector_set_loader or load_vector_set)(spec, ref)
        if runner_factory is None:
            from sae_dashboard.neuronpedia.neuronpedia_vector_runner import (
                NeuronpediaVectorRunner,
            )

            runner_factory = NeuronpediaVectorRunner
        log(
            f"[{ref.source_id}] generating {vector_set.cfg.d_vectors} vectors "
            f"at {vector_set.cfg.hook_name}"
        )
        runner = runner_factory(vector_set=vector_set, cfg=cfg)
    else:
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
    return [r.source_id for r in refs if r.kind not in ("sae", "vectors")]
