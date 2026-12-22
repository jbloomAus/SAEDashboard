"""The release run spec: one YAML file that describes a Neuronpedia release.

Example::

    release:
      id: gemma-4-saes
      title: Gemma 4 SAEs
      url: https://huggingface.co/decoderesearch/gemma-4-saes
      creator_name: David Chanin
    model:
      id: gemma-4-31b
      display_name: Gemma 4 31B
      layers: 60
    sources:
      - kind: sae
        set_name: res-matryoshka-131k
        set_description: Residual Stream - 131k
        layers: [30]
        default: true
    autointerp:
      provider: openrouter
      explainer_model: google/gemini-2.5-flash-lite
    destinations:
      exports_dir: /data/exports

Unknown keys are errors, so a typo in the spec fails before any work starts.
Secrets never go in the spec: it names environment variables instead.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from typing import Any, Dict, List, Optional, Type, TypeVar

T = TypeVar("T")

SOURCE_KINDS = ("sae", "neurons", "vectors")
# Neuron sources are exported one level down, at <model>/neurons/<layer>/, the
# layout the webapp's import route and getS3SourcePath expect.
NEURONS_SET_NAME = "neurons"


class SpecError(ValueError):
    """The run spec is missing a value or has one that cannot work."""


def _build(cls: Type[T], data: Optional[Dict[str, Any]], where: str) -> T:
    """Build dataclass ``cls`` from ``data``, rejecting keys it does not have."""
    data = dict(data or {})
    known = {f.name for f in fields(cls)}  # type: ignore[arg-type]
    unknown = sorted(set(data) - known)
    if unknown:
        raise SpecError(f"{where}: unknown key(s) {unknown}; allowed: {sorted(known)}")
    try:
        return cls(**data)
    except TypeError as e:
        raise SpecError(f"{where}: {e}") from e


@dataclass
class ReleaseInfo:
    id: str
    title: str
    url: Optional[str] = None
    creator_name: str = ""
    creator_id: Optional[str] = None


@dataclass
class ModelInfo:
    """What the prod ``Model`` row should say. Unset fields are left alone."""

    id: str
    display_name: Optional[str] = None
    display_name_short: Optional[str] = None
    hf_repo_id: Optional[str] = None
    tlens_id: Optional[str] = None
    instruct: Optional[bool] = None
    thinking: Optional[bool] = None
    inference_enabled: Optional[bool] = None
    layers: Optional[int] = None
    neurons_per_layer: Optional[int] = None
    dimension: Optional[int] = None
    owner: Optional[str] = None
    website: Optional[str] = None


@dataclass
class SourceInfo:
    """One source set, expanded to one source per layer."""

    kind: str
    set_name: str = ""
    set_description: str = ""
    layers: List[int] = field(default_factory=list)
    # Explicit source ids, for sources whose id is not "<layer>-<set_name>".
    source_ids: List[str] = field(default_factory=list)
    default: bool = False
    # Generation-only settings (read by the generate stage, not here).
    hf_repo_id: Optional[str] = None
    path_template: Optional[str] = None
    converter: Optional[str] = None
    hook_template: Optional[str] = None
    moe: bool = False
    activation_sign: int = 1
    # neurons sources: neuron_v2 settings (see pipeline/neurons.py).
    neuron_v2: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in SOURCE_KINDS:
            raise SpecError(
                f"source kind {self.kind!r} is not one of {list(SOURCE_KINDS)}"
            )
        if self.kind == "neurons" and not self.set_name:
            self.set_name = NEURONS_SET_NAME
        if not self.set_name:
            raise SpecError(f"a {self.kind} source needs set_name")
        if not self.layers and not self.source_ids:
            raise SpecError(f"source set {self.set_name!r} needs layers or source_ids")

    def expand(self) -> List["SourceRef"]:
        """Return one reference per source this entry describes."""
        refs: List[SourceRef] = []
        for layer in self.layers:
            if self.kind == "neurons":
                source_id = str(layer)
            else:
                source_id = f"{layer}-{self.set_name}"
            refs.append(SourceRef(source_id, self.set_name, self.kind, layer, self))
        for source_id in self.source_ids:
            layer = _layer_of(source_id)
            refs.append(SourceRef(source_id, self.set_name, self.kind, layer, self))
        return refs


@dataclass
class AutoInterpSettings:
    provider: str = (
        "openrouter"  # openrouter | openai | any OpenAI-compatible URL via base_url
    )
    base_url: Optional[str] = None
    api_key_env: Optional[str] = None  # defaults by provider
    explainer_model: str = "google/gemini-2.5-flash-lite"
    # None picks by layer: np_acts-logits-general for the first two thirds of
    # the model's layers, np_max-act-logits for the rest.
    explainer_type: Optional[str] = None
    reasoning_effort: Optional[str] = "low"
    activation_mode: str = "top"  # top | bottom
    max_top_activations: int = 10
    concurrency: int = 256
    timeout_seconds: float = 30.0
    retries: int = 1  # extra passes over features that failed
    frac_nonzero_threshold: float = 0.000001
    ignore_first_n_tokens: int = 0
    embeddings: bool = True
    embedding_model: str = "text-embedding-3-large"
    embedding_dimensions: int = 256
    embedding_api_key_env: str = "OPENAI_API_KEY"
    author_id: Optional[str] = None  # defaults to release.creator_id
    min_coverage: float = 0.98  # validate fails below this
    flush_every: int = 1000  # explanations per output file


@dataclass
class ScoringSettings:
    """Scoring of the explanations with Jev (see pipeline/scoring.py)."""

    enabled: bool = False  # whether `run` includes the score stage
    api_key_env: str = "TYPESAFE_API_KEY"
    # TypeSafe's default account limits. They cap one run, so split them between
    # runs that score at the same time.
    requests_per_second: float = 80
    tokens_per_second: float = 100_000
    concurrency: int = 128
    # Keep each score's example texts in jsonDetails, as the webapp does. That is
    # about 10 KB per score, so it is off for bulk runs.
    store_examples: bool = False
    flush_every: int = 1000  # scores per output file

    def __post_init__(self) -> None:
        for name in ("requests_per_second", "tokens_per_second", "concurrency"):
            if getattr(self, name) <= 0:
                raise SpecError(f"scoring.{name} must be above 0")


@dataclass
class Destinations:
    exports_dir: str = "exports"
    s3: Optional[str] = None  # e.g. s3://neuronpedia-datasets/v1
    db_env: str = "POSTGRES_URL_NON_POOLING"


@dataclass
class SourceRef:
    """A single source: where its files are and what produced it."""

    source_id: str
    set_name: str
    kind: str
    layer: Optional[int]
    info: SourceInfo

    def rel_path(self, model_id: str) -> str:
        """Path of the source under the exports root (and under the S3 prefix)."""
        if self.kind == "neurons":
            return f"{model_id}/{NEURONS_SET_NAME}/{self.source_id}"
        return f"{model_id}/{self.source_id}"


@dataclass
class ReleaseSpec:
    release: ReleaseInfo
    model: ModelInfo
    sources: List[SourceInfo]
    autointerp: AutoInterpSettings = field(default_factory=AutoInterpSettings)
    scoring: ScoringSettings = field(default_factory=ScoringSettings)
    destinations: Destinations = field(default_factory=Destinations)
    generate: Dict[str, Any] = field(default_factory=dict)
    # HeadVis options (see pipeline/headvis.py); empty means no HeadVis.
    headvis: Dict[str, Any] = field(default_factory=dict)
    spec_path: Optional[str] = None

    def source_refs(self, only: Optional[List[str]] = None) -> List[SourceRef]:
        """Every source in the spec, or only those whose id or layer is in ``only``."""
        refs = [ref for info in self.sources for ref in info.expand()]
        if only:
            wanted = set(only)
            refs = [
                r
                for r in refs
                if r.source_id in wanted
                or (r.layer is not None and str(r.layer) in wanted)
            ]
            if not refs:
                raise SpecError(f"no source in the spec matches {sorted(wanted)}")
        return refs

    def source_dir(self, ref: SourceRef) -> str:
        return os.path.join(self.destinations.exports_dir, ref.rel_path(self.model.id))

    def default_source(self) -> Optional[SourceRef]:
        for info in self.sources:
            if info.default:
                refs = info.expand()
                return refs[0] if refs else None
        return None


def _layer_of(source_id: str) -> Optional[int]:
    head = source_id.split("-", 1)[0]
    return int(head) if head.isdigit() else None


def spec_from_dict(
    data: Dict[str, Any], spec_path: Optional[str] = None
) -> ReleaseSpec:
    allowed = {
        "release",
        "model",
        "sources",
        "autointerp",
        "scoring",
        "destinations",
        "generate",
        "headvis",
    }
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise SpecError(
            f"unknown top-level key(s) {unknown}; allowed: {sorted(allowed)}"
        )
    for key in ("release", "model", "sources"):
        if key not in data:
            raise SpecError(f"the spec needs a {key!r} section")
    sources_data = data["sources"]
    if not isinstance(sources_data, list) or not sources_data:
        raise SpecError("'sources' must be a non-empty list")
    spec = ReleaseSpec(
        release=_build(ReleaseInfo, data["release"], "release"),
        model=_build(ModelInfo, data["model"], "model"),
        sources=[
            _build(SourceInfo, s, f"sources[{i}]")
            for i, s in enumerate(sources_data)  # type: ignore[arg-type]
        ],
        autointerp=_build(AutoInterpSettings, data.get("autointerp"), "autointerp"),
        scoring=_build(ScoringSettings, data.get("scoring"), "scoring"),
        destinations=_build(Destinations, data.get("destinations"), "destinations"),
        generate=dict(data.get("generate") or {}),
        headvis=dict(data.get("headvis") or {}),
        spec_path=spec_path,
    )
    if sum(1 for s in spec.sources if s.default) > 1:
        raise SpecError("only one source set can have default: true")
    if spec.autointerp.activation_mode not in ("top", "bottom"):
        raise SpecError("autointerp.activation_mode must be 'top' or 'bottom'")
    seen: set[str] = set()
    for ref in spec.source_refs():
        path = ref.rel_path(spec.model.id)
        if path in seen:
            raise SpecError(f"source {path!r} appears twice")
        seen.add(path)
    return spec


def load_spec(path: str) -> ReleaseSpec:
    """Read and check a run spec YAML file."""
    try:
        import yaml
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError(
            "Reading a run spec needs PyYAML: pip install 'sae-dashboard[neuronpedia]'"
        ) from e
    with open(path) as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise SpecError(f"{path} does not hold a YAML mapping")
    return spec_from_dict(data, spec_path=os.path.abspath(path))  # type: ignore[arg-type]
