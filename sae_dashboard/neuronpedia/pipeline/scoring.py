"""Score one source's explanations with Jev and write the scores to
``<source>/explanation-scores/batch-N.jsonl.gz``.

This stage is off by default: ``run`` includes it only when the spec has
``scoring.enabled: true``. Naming it (``score spec.yaml``, or ``run --stages
score``) runs it either way.

The method is Neuronpedia's ``jev_score-1_16``: one rating of the explanation
against the 10 strongest distinct texts, each cropped to the peak token and up
to 24 tokens on each side, on the pinned model ``jev-1.16.0``. An explanation
of negative activations is rated against the flipped activations.

* Resuming needs no start index: explanations that already have a score in
  ``explanation-scores/`` are skipped, so failures are retried by running again.
* Score ids are derived from the explanation id and the method, so importing
  the same scores twice never duplicates them.
* Requests are paced to ``scoring.requests_per_second`` and
  ``scoring.tokens_per_second``.
* The API key comes from the environment (``TYPESAFE_API_KEY`` by default).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, Iterator, List, Optional, Set

from sae_dashboard.neuronpedia.pipeline.autointerp import (
    NEGATIVE_SUFFIX,
    SharedHttp,
    is_negative_explanation,
    negative_peaks,
)
from sae_dashboard.neuronpedia.pipeline.exports import (
    batch_files,
    iter_jsonl_gz,
    next_batch_number,
    record_stage,
    utc_now,
    write_jsonl_gz,
)
from sae_dashboard.neuronpedia.pipeline.spec import (
    ReleaseSpec,
    ScoringSettings,
    SourceRef,
    SpecError,
)

SCORES_FOLDER = "explanation-scores"
SCORE_TYPE = "jev_score-1_16"
SCORE_MODEL = "jev-1.16.0"

MAX_ATTEMPTS = 6
REQUEST_TIMEOUT_SECONDS = 30.0
# Bad key, no credit, no access: every other request would fail the same way.
FATAL_STATUSES = (401, 402, 403)
# Input tokens of a request beyond its example tokens (fitted on real scores).
PROMPT_TOKENS = 470
TOKENS_PER_MARK = 3


@dataclass
class ScoreJob:
    explanation: Dict[str, Any]
    # activation rows, sign-flipped for a negative explanation
    activations: List[Dict[str, Any]]


@dataclass
class Score:
    value: float
    input_tokens: int
    details: Dict[str, Any]


ScoreFn = Callable[[ScoreJob], Awaitable[Score]]


class ScoringStopped(RuntimeError):
    """An error that every other request would hit too."""


@dataclass
class ScoringResult:
    source_id: str
    already_done: int = 0
    scored: int = 0
    skipped_no_activations: int = 0
    input_tokens: int = 0
    failed: List[str] = field(default_factory=list)
    files_written: List[str] = field(default_factory=list)
    mean_score: Optional[float] = None
    seconds: float = 0.0

    def summary(self) -> Dict[str, Any]:
        return {
            "score_type": SCORE_TYPE,
            "score_model": SCORE_MODEL,
            "already_done": self.already_done,
            "scored": self.scored,
            "skipped_no_activations": self.skipped_no_activations,
            "input_tokens": self.input_tokens,
            "failed": len(self.failed),
            "files_written": len(self.files_written),
            "mean_score": (
                None if self.mean_score is None else round(self.mean_score, 4)
            ),
            "seconds": round(self.seconds, 1),
        }


class Pacer:
    """Spaces requests evenly so neither per-second limit is exceeded."""

    def __init__(self, requests_per_second: float, tokens_per_second: float):
        self.rps = requests_per_second
        self.tps = tokens_per_second
        self._next = 0.0

    async def wait(self, tokens: int) -> None:
        # No await between reading and moving _next, so workers cannot race.
        now = time.monotonic()
        start = max(now, self._next)
        self._next = start + max(1 / self.rps, tokens / self.tps)
        if start > now:
            await asyncio.sleep(start - now)


def score_id(explanation_id: str) -> str:
    """A stable 25-character id, so re-running or re-importing never duplicates."""
    key = "\x1f".join([explanation_id, SCORE_TYPE, SCORE_MODEL])
    return "c" + hashlib.sha1(key.encode()).hexdigest()[:24]


def scored_explanations(scores_dir: str) -> Set[str]:
    """Ids of the explanations that already have a score of this type."""
    return {
        str(row["explanationId"])
        for path in batch_files(scores_dir)
        for row in iter_jsonl_gz(path)
        if row.get("explanationScoreTypeName") == SCORE_TYPE
        and row.get("explanationScoreModelName") == SCORE_MODEL
    }


def scoring_activations(
    rows: List[Dict[str, Any]], negative: bool, ignore_first_n_tokens: int
) -> List[Dict[str, Any]]:
    """The rows where the explained side fires, without the tokens the
    explainer did not see either.

    A neuron_v2 row's ``maxValue`` is its recorded peak. Values above it are on
    tokens that were not routed to the MoE expert, so they are zeroed here:
    otherwise the crop and the marks would land on tokens that never fired."""
    n = ignore_first_n_tokens
    if n > 0:
        rows = [
            {**r, "tokens": r["tokens"][n:], "values": r["values"][n:]} for r in rows
        ]
    if negative:
        rows = negative_peaks(rows)
    out: List[Dict[str, Any]] = []
    for row in rows:
        ceiling = row["maxValue"] * 1.01  # exports round values
        values = [v if v <= ceiling else 0.0 for v in row["values"]]
        if row["maxValue"] > 0 and max(values, default=0) > 0:
            out.append({**row, "values": values})
    return out


def iter_score_jobs(
    source_dir: str,
    settings: ScoringSettings,
    ignore_first_n_tokens: int,
    skip: Set[str],
    result: ScoringResult,
    limit: Optional[int] = None,
) -> Iterator[ScoreJob]:
    """Yield one job per explanation without a score, so only one batch of
    activations is in memory at a time."""
    by_index: Dict[str, List[Dict[str, Any]]] = {}
    for path in batch_files(os.path.join(source_dir, "explanations")):
        for row in iter_jsonl_gz(path):
            if str(row["id"]) not in skip:
                row.pop("embedding", None)
                by_index.setdefault(str(row["index"]), []).append(row)
    produced = 0
    for path in batch_files(os.path.join(source_dir, "activations")):
        activations: Dict[str, List[Dict[str, Any]]] = {}
        for row in iter_jsonl_gz(path):
            if str(row["index"]) in by_index:
                activations.setdefault(str(row["index"]), []).append(row)
        for index, rows in activations.items():
            for explanation in by_index.pop(index):
                usable = scoring_activations(
                    rows, is_negative_explanation(explanation), ignore_first_n_tokens
                )
                if not usable:
                    result.skipped_no_activations += 1
                    continue
                yield ScoreJob(explanation, usable)
                produced += 1
                if limit is not None and produced >= limit:
                    return
    result.skipped_no_activations += sum(len(v) for v in by_index.values())


def _estimate_tokens(state: Dict[str, Any], example_tokens: int) -> int:
    marks = sum(text.count("<<") for text in state["examples"])
    return PROMPT_TOKENS + example_tokens + TOKENS_PER_MARK * marks


def make_score_fn(settings: ScoringSettings, http_transport: Any = None) -> ScoreFn:
    """A score function backed by automated-interpretability's Jev scorer."""
    try:
        from neuron_explainer.activations.activations import (
            ActivationRecord as _ActivationRecord,
        )
        from neuron_explainer.explanations import jev_scorer as jev
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError(
            "Scoring needs automated-interpretability 0.0.27 or later: "
            "pip install 'sae-dashboard[neuronpedia]'"
        ) from e
    # register_dataclass hides the constructor's signature from type checkers.
    ActivationRecord: Any = _ActivationRecord

    api_key = os.environ.get(settings.api_key_env)
    if not api_key:
        raise SpecError(
            f"Set {settings.api_key_env} in the environment or a .env file for scoring"
        )
    http = SharedHttp(settings.concurrency, transport=http_transport)
    pacer = Pacer(settings.requests_per_second, settings.tokens_per_second)

    class PacedClient(jev.JevClient):
        """JevClient on pooled connections. Every attempt waits its turn, and
        retries are bounded so one bad request cannot hold a worker for long."""

        async def ask(
            self,
            state: Dict[str, Any],
            questions: Dict[str, Dict[str, Any]],
            model: Optional[str] = None,
        ) -> Dict[str, Any]:
            import httpx

            body = {
                "state": state,
                "model": model or self.model,
                "questions": questions,
            }
            words = sum(len(text) for text in state["examples"]) // 4
            tokens = _estimate_tokens(state, words)
            attempt = 0
            while True:
                attempt += 1
                await pacer.wait(tokens)
                delay = min(2.0 ** (attempt - 1), 20.0) * random.uniform(0.8, 1.2)
                try:
                    response = await http.get().post(
                        self.base_api_url,
                        headers={"Authorization": f"Bearer {self.api_key}"},
                        json=body,
                        timeout=self.timeout_seconds,
                    )
                except httpx.TransportError:
                    if attempt >= MAX_ATTEMPTS:
                        raise
                else:
                    status = response.status_code
                    if status < 400:
                        return response.json()
                    error = jev.JevApiError(status, response.text)
                    if status in FATAL_STATUSES:
                        raise ScoringStopped(str(error)) from error
                    if attempt >= MAX_ATTEMPTS or (status != 429 and status < 500):
                        raise error
                    retry_after = response.headers.get("retry-after", "")
                    if retry_after.isdigit():
                        delay = max(delay, min(float(retry_after), 60.0))
                await asyncio.sleep(delay)

    scorer = jev.JevScorer(
        PacedClient(api_key=api_key, timeout_seconds=REQUEST_TIMEOUT_SECONDS)
    )

    async def score(job: ScoreJob) -> Score:
        records: List[Any] = [
            ActivationRecord(tokens=a["tokens"], activations=a["values"])
            for a in job.activations
        ]
        rated = await scorer.score(
            jev.JevScoreType.HOLISTIC_1_16,
            # older negative explanations are marked with this suffix
            str(job.explanation["description"]).removesuffix(NEGATIVE_SUFFIX),
            records,
        )
        examples: List[Dict[str, Any]] = []
        if settings.store_examples:
            for crop in jev.unique_crops(
                records,
                jev.HOLISTIC_1_16_TOKENS_AROUND_PEAK,
                jev.HOLISTIC_1_16_MAX_EXAMPLES,
            ):
                peak = max(crop.activations)
                examples.append(
                    {
                        "text": jev.plain_text(crop.tokens),
                        "marked_text": jev.marked_text(crop.tokens, crop.activations),
                        "str_tokens": crop.tokens,
                        "activations": [
                            round(v * 10 / peak, 3) for v in crop.activations
                        ],
                    }
                )
        # The same fields the webapp stores for this score type.
        details: Dict[str, Any] = {
            "model": rated.model,
            "input_tokens": rated.input_tokens,
            "levels": jev.JEV_SCORE_LEVELS,
            "score": rated.expected_level,
            "confidence": rated.confidence,
            "probabilities": {
                str(i): p for i, p in enumerate(rated.level_probabilities or [])
            },
            "examples": examples,
            "logit_fit": None,
        }
        return Score(rated.score, rated.input_tokens, details)

    # run_scoring closes the pooled clients when its event loop ends
    setattr(score, "http", http)
    return score


def run_scoring(
    spec: ReleaseSpec,
    ref: SourceRef,
    *,
    score_fn: Optional[ScoreFn] = None,
    limit: Optional[int] = None,
    log: Callable[[str], None] = print,
) -> ScoringResult:
    """Score every explanation of one source that does not have a score yet."""
    settings = spec.scoring
    source_dir = spec.source_dir(ref)
    if not batch_files(os.path.join(source_dir, "explanations")):
        raise FileNotFoundError(
            f"no explanations in {source_dir}; run autointerp first"
        )
    score = score_fn or make_score_fn(settings)
    scores_dir = os.path.join(source_dir, SCORES_FOLDER)
    os.makedirs(scores_dir, exist_ok=True)

    result = ScoringResult(ref.source_id)
    done = scored_explanations(scores_dir)
    result.already_done = len(done)
    log(
        f"[{ref.source_id}] scorer {SCORE_TYPE}, {len(done)} explanations already scored"
    )
    created_at = utc_now()
    buffer: List[Dict[str, Any]] = []
    total = 0.0
    processed = 0
    stopped: Optional[ScoringStopped] = None
    start = time.time()

    def flush() -> None:
        nonlocal buffer
        rows, buffer = buffer, []
        if not rows:
            return
        rows.sort(key=lambda r: int(r["index"]) if r["index"].isdigit() else 0)
        path = os.path.join(
            scores_dir, f"batch-{next_batch_number(scores_dir)}.jsonl.gz"
        )
        write_jsonl_gz(path, rows)
        result.files_written.append(path)
        log(f"wrote {len(rows)} scores to {os.path.basename(path)}")

    def add(job: ScoreJob, scored: Score) -> None:
        nonlocal total
        e = job.explanation
        buffer.append(
            {
                "id": score_id(str(e["id"])),
                "explanationId": e["id"],
                # For matching rows to features; ExplanationScore has no such columns.
                "modelId": e["modelId"],
                "layer": e["layer"],
                "index": str(e["index"]),
                "value": scored.value,
                "explanationScoreTypeName": SCORE_TYPE,
                "explanationScoreModelName": SCORE_MODEL,
                "initiatedByUserId": e["authorId"],
                "jsonDetails": json.dumps(scored.details, ensure_ascii=False),
                "createdAt": created_at,
            }
        )
        result.scored += 1
        result.input_tokens += scored.input_tokens
        total += scored.value
        if len(buffer) >= settings.flush_every:
            flush()

    async def main() -> None:
        queue: asyncio.Queue[Optional[ScoreJob]] = asyncio.Queue(
            settings.concurrency * 2
        )

        async def worker() -> None:
            nonlocal stopped, processed
            while (job := await queue.get()) is not None:
                if stopped is not None:
                    continue  # drain the queue without sending more requests
                try:
                    add(job, await score(job))
                except ScoringStopped as e:
                    stopped = e
                except Exception as e:  # noqa: BLE001
                    result.failed.append(str(job.explanation["id"]))
                    n = len(result.failed)
                    if n <= 20 or n % 500 == 0:
                        log(
                            f"explanation of feature {job.explanation['index']} failed "
                            f"({n} so far): {type(e).__name__}: {e}"
                        )
                processed += 1
                if processed % 1000 == 0:
                    rate = processed / max(time.time() - start, 1e-9)
                    log(f"{processed} explanations processed, {rate:.1f}/s")

        workers = [asyncio.create_task(worker()) for _ in range(settings.concurrency)]
        try:
            for job in iter_score_jobs(
                source_dir,
                settings,
                spec.autointerp.ignore_first_n_tokens,
                done,
                result,
                limit,
            ):
                if stopped is not None:
                    break
                await queue.put(job)
            for _ in workers:
                await queue.put(None)
            await asyncio.gather(*workers)
        finally:
            http = getattr(score, "http", None)
            if http is not None:
                await http.aclose()

    try:
        asyncio.run(main())
    finally:
        flush()  # keep the paid-for scores even when the run is interrupted
    if result.scored:
        result.mean_score = total / result.scored
    result.seconds = time.time() - start
    record_stage(source_dir, "score", ok=stopped is None, details=result.summary())
    if stopped is not None:
        raise ScoringStopped(f"scoring stopped: {stopped}")
    log(f"[{ref.source_id}] scoring done: {result.summary()}")
    return result
