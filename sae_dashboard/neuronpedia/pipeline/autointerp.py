"""Auto-interp for one exported source: explain each feature from its top
activations with an LLM, embed the explanations, and write them to
``<source>/explanations/batch-N.jsonl.gz``.

Ported from neuronpedia-utils' ``batch-autointerp.py``, with these changes:

* Settings come from the run spec. The explainer type is picked from the
  source's layer and the model's layer count, unless the spec names one.
* Resuming needs no start index: features that already have an explanation of
  this type and explainer model in ``explanations/`` are skipped.
* Failed features are retried automatically (``autointerp.retries`` passes);
  what still fails is listed in ``explanations/failed_explanation_indexes.txt``.
* Explanation ids are derived from (model, source, index, type, explainer
  model, mode), so importing the same explanations twice never duplicates them.
* API keys come from the environment (or a ``.env`` file), never the spec.
* A fixed pool of workers pulls features from a queue, so one slow request does
  not hold up a whole batch.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional, Set

from sae_dashboard.neuronpedia.pipeline.exports import (
    batch_files,
    iter_jsonl_gz,
    next_batch_number,
    read_jsonl,
    record_stage,
    utc_now,
    write_jsonl_gz,
)
from sae_dashboard.neuronpedia.pipeline.spec import (
    AutoInterpSettings,
    ReleaseSpec,
    SourceRef,
    SpecError,
)

# Neuronpedia's default creator, used when neither the spec nor DEFAULT_CREATOR_ID sets one.
FALLBACK_AUTHOR_ID = "clkht01d40000jv08hvalcvly"

EXPLAINER_TYPE_EARLY_LAYERS = "np_acts-logits-general"
EXPLAINER_TYPE_LATER_LAYERS = "np_max-act-logits"
EXPLAINER_TYPES = (
    "oai_token-act-pair",
    "oai_attention-head",
    "np_max-act-logits",
    "np_max-act",
    "np_acts-logits-general",
    "python-code",
)
PROVIDER_URLS = {
    "openai": "https://api.openai.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
}
PROVIDER_KEY_ENVS = {"openai": "OPENAI_API_KEY", "openrouter": "OPENROUTER_API_KEY"}

FAILED_FILE = "failed_explanation_indexes.txt"
NEGATIVE_POLE = "NEGATIVE"
# Negative explanations used to be marked with this suffix instead of a pole.
NEGATIVE_SUFFIX = " (negative activations)"

# Tokenizer artifacts replaced before the explainer sees the text.
TOKEN_REPLACEMENTS = {
    "âĢĶ": "—",
    "âĢĵ": "–",
    "âĢľ": '"',
    "âĢĿ": '"',
    "âĢĺ": "'",
    "âĢĻ": "'",
    "âĢĭ": " ",
    "Ġ": " ",
    "Ċ": "\n",
    "<0x0A>": "\n",
    "ĉ": "\t",
    "▁": " ",
    "<|endoftext|>": " ",
    "<bos>": " ",
    "<|begin_of_text|>": " ",
    "<|end_of_text|>": " ",
}

# (activation rows sorted strongest first, feature row) -> explanation text
ExplainFn = Callable[[List[Dict[str, Any]], Dict[str, Any]], Awaitable[str]]
# descriptions -> embeddings
EmbedFn = Callable[[List[str]], List[List[float]]]


def clean_token(text: str) -> str:
    for old, new in TOKEN_REPLACEMENTS.items():
        text = text.replace(old, new)
    return text


def choose_explainer_type(
    settings: AutoInterpSettings, layer: Optional[int], total_layers: Optional[int]
) -> str:
    """The spec's explainer type, or one picked by depth: the general
    acts-and-logits prompt for the first two thirds of the layers, the
    max-act-and-logits prompt for the rest."""
    if settings.explainer_type:
        if settings.explainer_type not in EXPLAINER_TYPES:
            raise SpecError(
                f"autointerp.explainer_type {settings.explainer_type!r} is not one of {list(EXPLAINER_TYPES)}"
            )
        return settings.explainer_type
    if layer is None:
        return EXPLAINER_TYPE_EARLY_LAYERS
    if not total_layers:
        raise SpecError(
            "Picking the explainer type needs the model's layer count: set model.layers "
            "in the spec, or autointerp.explainer_type"
        )
    return (
        EXPLAINER_TYPE_EARLY_LAYERS
        if layer <= total_layers * 2 // 3
        else EXPLAINER_TYPE_LATER_LAYERS
    )


def is_too_sparse(frac_nonzero: Any, threshold: float) -> bool:
    """True when a feature fires on a known, positive fraction of tokens below
    the threshold. Exports round frac_nonzero (to 5 decimals), so 0 or a
    missing value means "too rare to show", not "dead": whether it fired is
    decided from its activations instead."""
    try:
        value = float(frac_nonzero)
    except (TypeError, ValueError):
        return False
    return 0 < value < threshold


def explainer_model_label(explainer_model: str) -> str:
    """The name stored in Explanation.explanationModelName (no provider prefix)."""
    return explainer_model.split("/")[-1]


def explanation_id(
    model_id: str,
    layer: str,
    index: str,
    type_name: str,
    model_label: str,
    mode: str,
) -> str:
    """A stable 25-character id, so re-running or re-importing never duplicates."""
    key = "\x1f".join([model_id, layer, index, type_name, model_label, mode])
    return "c" + hashlib.sha1(key.encode()).hexdigest()[:24]


def total_layers_for(spec: ReleaseSpec, source_dir: str) -> Optional[int]:
    if spec.model.layers:
        return spec.model.layers
    for row in read_jsonl(os.path.join(source_dir, "model.jsonl")):
        if row.get("layers"):
            return int(row["layers"])
    return None


def is_negative_explanation(row: Dict[str, Any]) -> bool:
    """True for an explanation of a feature's negative activations: marked by
    its pole, or by the description suffix in files written before the pole."""
    pole = row.get("pole")
    if pole:
        return pole == NEGATIVE_POLE
    return str(row.get("description", "")).endswith(NEGATIVE_SUFFIX)


def existing_explanations(
    explanations_dir: str, type_name: str, model_label: str, mode: str
) -> Set[str]:
    """Feature indexes that already have an explanation from this explainer."""
    done: Set[str] = set()
    negative = mode == "bottom"
    for path in batch_files(explanations_dir):
        for row in iter_jsonl_gz(path):
            if row.get("typeName") != type_name:
                continue
            if row.get("explanationModelName") != model_label:
                continue
            if is_negative_explanation(row) != negative:
                continue
            done.add(str(row["index"]))
    return done


@dataclass
class AutoInterpResult:
    source_id: str
    explainer_type: str
    explainer_model: str
    already_done: int = 0
    explained: int = 0
    skipped_dead: int = 0
    skipped_sparse: int = 0
    failed: List[str] = field(default_factory=list)
    files_written: List[str] = field(default_factory=list)
    seconds: float = 0.0

    def summary(self) -> Dict[str, Any]:
        return {
            "explainer_type": self.explainer_type,
            "explainer_model": self.explainer_model,
            "already_done": self.already_done,
            "explained": self.explained,
            "skipped_dead": self.skipped_dead,
            "skipped_sparse": self.skipped_sparse,
            "failed": len(self.failed),
            "files_written": len(self.files_written),
            "seconds": round(self.seconds, 1),
        }


@dataclass
class _Job:
    feature: Dict[str, Any]
    activations: List[Dict[str, Any]]


def _negative_peaks(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The rows with a negative activation, sign flipped, so the most negative
    token reads as the strongest.

    neuron_v2 exports mark each row's side in ``dataSource``, and a "bottom"
    row's ``maxValue`` is its negative peak. That peak is used as is: the values
    around it can be lower on tokens that were not routed to a MoE expert. In
    other exports ``maxValue`` is the highest value, so the peak is the lowest
    of ``values``."""
    signed = any(row.get("dataSource") in ("top", "bottom") for row in rows)
    out: List[Dict[str, Any]] = []
    for row in rows:
        if signed:
            peak = row["maxValue"] if row.get("dataSource") == "bottom" else 0
        else:
            peak = min(row["values"], default=0)
        if peak < 0:
            row = dict(row)
            row["values"] = [-v for v in row["values"]]
            row["maxValue"] = -peak
            out.append(row)
    return out


def _select_activations(
    rows: List[Dict[str, Any]], settings: AutoInterpSettings
) -> List[Dict[str, Any]]:
    """Drop repeated texts (within this feature only: other features may use
    the same prompt), then keep the strongest N (in bottom mode, the N most
    negative, negated so the explainer reads them as strong)."""
    seen: Set[str] = set()
    unique: List[Dict[str, Any]] = []
    n_skip = settings.ignore_first_n_tokens
    for row in rows:
        if n_skip > 0:
            row = dict(row)
            row["tokens"] = row["tokens"][n_skip:]
            row["values"] = row["values"][n_skip:]
            if row.get("dfaValues"):
                row["dfaValues"] = row["dfaValues"][n_skip:]
        text = "".join(row["tokens"])
        if text in seen:
            continue
        seen.add(text)
        unique.append(row)
    if settings.activation_mode == "bottom":
        unique = _negative_peaks(unique)
    unique.sort(key=lambda r: r["maxValue"], reverse=True)
    return unique[: settings.max_top_activations]


def iter_jobs(
    source_dir: str,
    settings: AutoInterpSettings,
    skip: Set[str],
    only: Optional[Set[str]],
    result: AutoInterpResult,
    limit: Optional[int] = None,
):
    """Yield one job per feature that still needs an explanation, file by file,
    so only one batch of activations is in memory at a time."""
    produced = 0
    for act_path in batch_files(os.path.join(source_dir, "activations")):
        feat_path = os.path.join(source_dir, "features", os.path.basename(act_path))
        features: Dict[str, Dict[str, Any]] = {}
        if os.path.exists(feat_path):
            for row in iter_jsonl_gz(feat_path):
                features.setdefault(str(row["index"]), row)
        by_index: Dict[str, List[Dict[str, Any]]] = {}
        for row in iter_jsonl_gz(act_path):
            idx = str(row["index"])
            if idx in skip or (only is not None and idx not in only):
                continue
            by_index.setdefault(idx, []).append(row)
        for idx in sorted(by_index, key=lambda i: int(i) if i.isdigit() else 0):
            feature = features.get(idx)
            if feature is None:
                continue
            if is_too_sparse(
                feature.get("frac_nonzero"), settings.frac_nonzero_threshold
            ):
                result.skipped_sparse += 1
                continue
            acts = _select_activations(by_index[idx], settings)
            if not acts or acts[0]["maxValue"] == 0:
                result.skipped_dead += 1
                continue
            yield _Job(feature, acts)
            produced += 1
            if limit is not None and produced >= limit:
                return


def finish_explanation(raw: str, job: _Job) -> Optional[str]:
    """Clean the explainer's answer. Vague answers become the top token, as
    the original script did. None means the feature failed."""
    text = raw.strip()
    if text.endswith("."):
        text = text[:-1]
    text = text.replace("\n", "").replace("\r", "")
    lowered = text.strip().lower()
    if (
        not lowered
        or "unclear" in lowered
        or "unsure" in lowered
        or "first token" in lowered
    ):
        top = job.activations[0]
        values: List[float] = top["values"]
        text = clean_token(top["tokens"][values.index(max(values))]).strip()
        if not text:
            return None
    return text


class SharedHttp:
    """Pooled HTTP clients per event loop, so requests reuse keep-alive
    connections instead of a new connection and TLS handshake for each one
    (the explainer client opens a fresh httpx.AsyncClient per request).

    The connections are split over several small pools used in turn: one
    httpx pool with hundreds of connections spends most of its time in its own
    bookkeeping (CPU per request grows with the pool size)."""

    def __init__(self, max_connections: int, transport: Any = None, per_pool: int = 16):
        self.max_connections = max_connections
        self.transport = transport
        self.n_pools = max(1, -(-max_connections // per_pool))
        self.per_pool = -(-max_connections // self.n_pools)
        self._clients: List[Any] = []
        self._next = 0
        self._loop: Any = None

    def get(self) -> Any:
        import httpx

        loop = asyncio.get_running_loop()
        if not self._clients or self._loop is not loop:
            self._clients = [
                httpx.AsyncClient(
                    limits=httpx.Limits(
                        max_connections=self.per_pool,
                        max_keepalive_connections=self.per_pool,
                        keepalive_expiry=30.0,
                    ),
                    transport=self.transport,
                )
                for _ in range(self.n_pools)
            ]
            self._loop = loop
        client = self._clients[self._next % self.n_pools]
        self._next += 1
        return client

    async def aclose(self) -> None:
        if self._clients and self._loop is asyncio.get_running_loop():
            for client in self._clients:
                await client.aclose()
        self._clients = []
        self._loop = None


async def _post(
    client: Any,
    http: Any,
    timeout_seconds: Optional[float] = None,
    json_mode: Optional[bool] = False,
    **kwargs: Any,
) -> Dict[str, Any]:
    """What neuron_explainer's ApiClient.make_request sends, on a shared client."""
    key = client.override_api_key or os.getenv("OPENAI_API_KEY")
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
    url = client.base_api_url + (
        "/chat/completions" if "messages" in kwargs else "/completions"
    )
    kwargs["model"] = client.model_name
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    if "max_tokens" in kwargs and "messages" in kwargs:
        kwargs["max_completion_tokens"] = kwargs.pop("max_tokens")
    response = await http.post(
        url, headers=headers, json=kwargs, timeout=timeout_seconds
    )
    response.raise_for_status()
    return response.json()


def make_explain_fn(
    settings: AutoInterpSettings, type_name: str, http_transport: Any = None
) -> ExplainFn:
    """An explain function backed by automated-interpretability's explainers."""
    try:
        from neuron_explainer.activations.activation_records import (
            calculate_max_activation,
        )
        from neuron_explainer.activations.activations import (
            ActivationRecord as _ActivationRecord,
        )
        from neuron_explainer.explanations import explainer as ex
        from neuron_explainer.explanations.prompt_builder import PromptFormat
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError(
            "Auto-interp needs automated-interpretability: pip install 'sae-dashboard[neuronpedia]'"
        ) from e

    # register_dataclass hides the constructor's signature from type checkers.
    ActivationRecord: Any = _ActivationRecord

    # The explainer can hand strip_explanation a non-string on a bad response.
    original_strip = ex.NeuronExplainer.strip_explanation

    def safe_strip(self: Any, explanation: Any) -> str:
        if not isinstance(explanation, str) or not explanation:
            return ""
        return original_strip(self, explanation)

    ex.NeuronExplainer.strip_explanation = safe_strip  # type: ignore[method-assign]

    base_url = settings.base_url or PROVIDER_URLS.get(settings.provider)
    if base_url is None:
        raise SpecError(
            f"autointerp.provider {settings.provider!r} needs autointerp.base_url"
        )
    key_env = settings.api_key_env or PROVIDER_KEY_ENVS.get(settings.provider)
    api_key = os.environ.get(key_env) if key_env else None
    if not api_key:
        raise SpecError(
            f"Set {key_env or 'autointerp.api_key_env'} in the environment or a .env file"
        )

    classes: Dict[str, Any] = {
        "oai_token-act-pair": ex.TokenActivationPairExplainer,
        "oai_attention-head": ex.AttentionHeadExplainer,
        "np_acts-logits-general": ex.MaxActivationAndLogitsGeneralExplainer,
        "np_max-act-logits": ex.MaxActivationAndLogitsExplainer,
        "np_max-act": ex.MaxActivationExplainer,
        "python-code": ex.PythonCodeExplainer,
    }
    explainer = classes[type_name](
        model_name=settings.explainer_model,
        prompt_format=PromptFormat.HARMONY_V4,
        max_concurrent=None,  # the worker pool limits concurrency
        base_api_url=base_url,
        override_api_key=api_key,
    )
    # Send the explainer's requests on one pooled client, with its own retry rule.
    from neuron_explainer.api_client import exponential_backoff, is_api_error

    # (Only the library's own make_request is replaced; a stubbed one is kept.)
    client = explainer.client
    shared: Optional[SharedHttp] = None
    if getattr(type(client).make_request, "__wrapped__", None) is not None:
        pool = SharedHttp(settings.concurrency + 16, transport=http_transport)
        shared = pool

        @exponential_backoff(retry_on=is_api_error)
        async def make_request(**request: Any) -> Dict[str, Any]:
            return await _post(client, pool.get(), **request)

        client.make_request = make_request
    uses_logits = type_name in (
        "np_acts-logits-general",
        "np_max-act-logits",
        "python-code",
    )

    # The tokens this side of the feature promotes. Bottom mode negates the
    # activations, which swaps the promoted and suppressed tokens. An export made
    # with activation_sign=-1 already has both negated: it is explained in top
    # mode, from its own pos_str.
    logits_key = "neg_str" if settings.activation_mode == "bottom" else "pos_str"

    async def explain(
        activations: List[Dict[str, Any]], feature: Dict[str, Any]
    ) -> str:
        records: List[Any] = []
        for a in activations:
            tokens = [clean_token(t) for t in a["tokens"]]
            if type_name == "oai_attention-head":
                records.append(
                    ActivationRecord(
                        tokens=tokens,
                        activations=a["values"],
                        dfa_values=a.get("dfaValues"),
                        dfa_target_index=a.get("dfaTargetIndex"),
                    )
                )
            else:
                records.append(ActivationRecord(tokens=tokens, activations=a["values"]))
        kwargs: Dict[str, Any] = {
            "all_activation_records": records,
            "max_tokens": 2000,
            "num_samples": 1,
            "reasoning_effort": settings.reasoning_effort,
        }
        if type_name != "oai_attention-head":
            kwargs["max_activation"] = calculate_max_activation(records)
        if uses_logits:
            kwargs["top_positive_logits"] = [
                clean_token(t) for t in feature.get(logits_key) or []
            ]
        explanations = await explainer.generate_explanations(**kwargs)
        if not explanations:
            raise RuntimeError("the explainer returned no explanation")
        first = explanations[0]
        if not isinstance(first, str):
            raise RuntimeError(f"the explainer returned {type(first).__name__}")
        return first

    # run_autointerp closes the pooled client when its event loop ends
    setattr(explain, "http", shared)
    return explain


def make_embed_fn(settings: AutoInterpSettings) -> EmbedFn:
    try:
        import openai
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "Embeddings need openai: pip install 'sae-dashboard[neuronpedia]'"
        ) from e
    api_key = os.environ.get(settings.embedding_api_key_env)
    if not api_key:
        raise SpecError(
            f"Set {settings.embedding_api_key_env} for embeddings, or autointerp.embeddings: false"
        )
    client = openai.OpenAI(api_key=api_key)

    def embed(texts: List[str]) -> List[List[float]]:
        out: List[List[float]] = []
        for start in range(0, len(texts), 2048):
            chunk = texts[start : start + 2048]
            resp = client.embeddings.create(
                model=settings.embedding_model,
                input=chunk,
                dimensions=settings.embedding_dimensions,
            )
            if len(resp.data) != len(chunk):
                raise RuntimeError("the number of embeddings does not match")
            out.extend([round(v, 9) for v in d.embedding] for d in resp.data)
        return out

    return embed


class _Writer:
    """Buffers explanations and writes them in numbered gzip files."""

    def __init__(
        self,
        explanations_dir: str,
        flush_every: int,
        embed: Optional[EmbedFn],
        result: AutoInterpResult,
        log: Callable[[str], None],
    ):
        self.dir = explanations_dir
        self.flush_every = flush_every
        self.embed = embed
        self.result = result
        self.log = log
        self.buffer: List[Dict[str, Any]] = []
        self.failed: List[str] = []
        self.lock = asyncio.Lock()

    async def add(self, row: Dict[str, Any]) -> None:
        self.buffer.append(row)
        if len(self.buffer) >= self.flush_every:
            await self.flush()

    async def flush(self) -> None:
        async with self.lock:
            rows, self.buffer = self.buffer, []
            if not rows:
                return
            rows.sort(key=lambda r: int(r["index"]) if str(r["index"]).isdigit() else 0)
            if self.embed is not None:
                try:
                    vectors = await asyncio.to_thread(
                        self.embed, [r["description"] for r in rows]
                    )
                except Exception as e:  # noqa: BLE001
                    self.log(
                        f"embedding failed for {len(rows)} explanations: {type(e).__name__}: {e}"
                    )
                    self.failed.extend(r["index"] for r in rows)
                    return
                for row, vec in zip(rows, vectors):
                    row["embedding"] = vec
            path = os.path.join(
                self.dir, f"batch-{next_batch_number(self.dir)}.jsonl.gz"
            )
            await asyncio.to_thread(write_jsonl_gz, path, rows)
            self.result.explained += len(rows)
            self.result.files_written.append(path)
            self.log(f"wrote {len(rows)} explanations to {os.path.basename(path)}")


async def _run_pass(
    jobs: Any,
    explain: ExplainFn,
    writer: _Writer,
    settings: AutoInterpSettings,
    make_row: Callable[[_Job, str], Dict[str, Any]],
    log: Callable[[str], None],
) -> List[str]:
    """Explain every job with a pool of workers. Returns the indexes that failed."""
    queue: asyncio.Queue[Optional[_Job]] = asyncio.Queue(
        maxsize=settings.concurrency * 2
    )
    failed: List[str] = []
    done = 0
    started = time.time()

    async def worker() -> None:
        nonlocal done
        while (job := await queue.get()) is not None:
            idx = str(job.feature["index"])
            try:
                raw = await asyncio.wait_for(
                    explain(job.activations, job.feature),
                    timeout=settings.timeout_seconds,
                )
                text = finish_explanation(raw, job)
                if text is None:
                    failed.append(idx)
                else:
                    await writer.add(make_row(job, text))
            except Exception as e:  # noqa: BLE001
                failed.append(idx)
                if len(failed) <= 20 or len(failed) % 500 == 0:
                    log(
                        f"feature {idx} failed ({len(failed)} so far): {type(e).__name__}: {e}"
                    )
            done += 1
            if done % 1000 == 0:
                rate = done / max(time.time() - started, 1e-9)
                log(f"{done} features processed, {rate:.1f}/s")

    workers = [asyncio.create_task(worker()) for _ in range(settings.concurrency)]
    for job in jobs:
        await queue.put(job)
    for _ in workers:
        await queue.put(None)
    await asyncio.gather(*workers)
    await writer.flush()
    return failed


def run_autointerp(
    spec: ReleaseSpec,
    ref: SourceRef,
    *,
    explain_fn: Optional[ExplainFn] = None,
    embed_fn: Optional[EmbedFn] = None,
    limit: Optional[int] = None,
    log: Callable[[str], None] = print,
) -> AutoInterpResult:
    """Explain every feature of one source that does not have an explanation yet."""
    settings = spec.autointerp
    source_dir = spec.source_dir(ref)
    if not os.path.isdir(os.path.join(source_dir, "activations")):
        raise FileNotFoundError(f"no activations/ folder in {source_dir}")
    type_name = choose_explainer_type(
        settings, ref.layer, total_layers_for(spec, source_dir)
    )
    model_label = explainer_model_label(settings.explainer_model)
    mode = settings.activation_mode
    author_id = (
        settings.author_id
        or spec.release.creator_id
        or os.environ.get("DEFAULT_CREATOR_ID")
        or FALLBACK_AUTHOR_ID
    )
    explanations_dir = os.path.join(source_dir, "explanations")
    os.makedirs(explanations_dir, exist_ok=True)

    result = AutoInterpResult(ref.source_id, type_name, settings.explainer_model)
    done = existing_explanations(explanations_dir, type_name, model_label, mode)
    result.already_done = len(done)
    log(
        f"[{ref.source_id}] explainer {type_name} / {settings.explainer_model}, "
        f"{len(done)} features already explained"
    )

    explain = explain_fn or make_explain_fn(settings, type_name)
    embed = (
        embed_fn
        if embed_fn is not None
        else (make_embed_fn(settings) if settings.embeddings else None)
    )
    created_at = utc_now()

    def make_row(job: _Job, text: str) -> Dict[str, Any]:
        top = job.activations[0]
        model_id = str(top.get("modelId") or job.feature["modelId"])
        layer = str(top.get("layer") or job.feature["layer"])
        index = str(job.feature["index"])
        row = {
            "id": explanation_id(model_id, layer, index, type_name, model_label, mode),
            "modelId": model_id,
            "layer": layer,
            "index": index,
            "description": text,
            "authorId": author_id,
            "typeName": type_name,
            "explanationModelName": model_label,
            "createdAt": created_at,
        }
        if mode == "bottom":
            row["pole"] = NEGATIVE_POLE
            row["aspect"] = "ACTIVATION"
        return row

    start = time.time()

    async def main() -> List[str]:
        writer = _Writer(explanations_dir, settings.flush_every, embed, result, log)
        jobs = iter_jobs(source_dir, settings, done, None, result, limit)
        failed = await _run_pass(jobs, explain, writer, settings, make_row, log)
        failed = sorted(set(failed + writer.failed))
        for attempt in range(settings.retries):
            if not failed:
                break
            log(f"[{ref.source_id}] retry {attempt + 1}: {len(failed)} failed features")
            writer.failed = []
            retry_result = AutoInterpResult(
                ref.source_id, type_name, settings.explainer_model
            )
            jobs = iter_jobs(source_dir, settings, set(), set(failed), retry_result)
            again = await _run_pass(jobs, explain, writer, settings, make_row, log)
            failed = sorted(set(again + writer.failed))
        return failed

    async def run_and_close() -> List[str]:
        try:
            return await main()
        finally:
            http = getattr(explain, "http", None)
            if http is not None:
                await http.aclose()

    result.failed = asyncio.run(run_and_close())
    result.seconds = time.time() - start
    with open(os.path.join(explanations_dir, FAILED_FILE), "w") as f:
        f.writelines(f"{i}\n" for i in result.failed)
    record_stage(source_dir, "autointerp", ok=True, details=result.summary())
    log(f"[{ref.source_id}] auto-interp done: {result.summary()}")
    return result
