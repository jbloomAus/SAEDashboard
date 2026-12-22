import asyncio
import json
import os
from typing import Any, Dict, List

import pytest

from sae_dashboard.neuronpedia.pipeline import cli
from sae_dashboard.neuronpedia.pipeline.autointerp import run_autointerp
from sae_dashboard.neuronpedia.pipeline.exports import (
    batch_files,
    iter_jsonl_gz,
    read_manifest,
    write_jsonl_gz,
)
from sae_dashboard.neuronpedia.pipeline.scoring import (
    SCORES_FOLDER,
    Pacer,
    Score,
    ScoreJob,
    ScoringStopped,
    make_score_fn,
    run_scoring,
    scoring_activations,
)
from sae_dashboard.neuronpedia.pipeline.spec import (
    ReleaseSpec,
    ScoringSettings,
    SpecError,
)
from sae_dashboard.neuronpedia.pipeline.validate import validate_source
from tests.pipeline_fixtures import CREATOR_ID, make_spec, write_fake_export


def _explained(exports: str, n: int = 4, **autointerp: Any) -> ReleaseSpec:
    """A spec whose one source has an explanation for every feature."""
    spec = make_spec(exports, **autointerp)
    spec.scoring = ScoringSettings(concurrency=2, flush_every=2)
    (ref,) = spec.source_refs()

    async def explain(acts: List[Dict[str, Any]], feature: Dict[str, Any]) -> str:
        return f"thing {feature['index']}"

    run_autointerp(spec, ref, explain_fn=explain, log=lambda _: None)
    return spec


def _scores(source_dir: str) -> List[Dict[str, Any]]:
    paths = batch_files(os.path.join(source_dir, SCORES_FOLDER))
    return [row for path in paths for row in iter_jsonl_gz(path)]


async def _half(job: ScoreJob) -> Score:
    return Score(0.5, 900, {"score": 2.0})


def test_scores_resumes_and_validates(tmp_path) -> None:  # type: ignore[no-untyped-def]
    source_dir = write_fake_export(str(tmp_path), n_features=4)
    spec = _explained(str(tmp_path))
    (ref,) = spec.source_refs()

    first = run_scoring(spec, ref, score_fn=_half, limit=3, log=lambda _: None)
    assert first.scored == 3 and first.input_tokens == 2700 and first.mean_score == 0.5
    spec.scoring.enabled = True
    assert validate_source(spec, ref, log=lambda _: None).warnings[-1].startswith("1 ")

    second = run_scoring(spec, ref, score_fn=_half, log=lambda _: None)
    assert second.already_done == 3 and second.scored == 1
    rows = _scores(source_dir)
    assert len({r["id"] for r in rows}) == len({r["explanationId"] for r in rows}) == 4
    row = rows[0]
    assert row["explanationScoreTypeName"] == "jev_score-1_16"
    assert row["explanationScoreModelName"] == "jev-1.16.0"
    assert row["initiatedByUserId"] == CREATOR_ID
    assert json.loads(row["jsonDetails"]) == {"score": 2.0}
    assert read_manifest(source_dir)["stages"]["score"]["ok"] is True
    assert validate_source(spec, ref, log=lambda _: None).ok

    # a score of an explanation that is not in the export
    write_jsonl_gz(
        os.path.join(source_dir, SCORES_FOLDER, "batch-9.jsonl.gz"),
        [{**row, "explanationId": "other"}],
    )
    assert not validate_source(spec, ref, log=lambda _: None).ok


def test_failures_are_scored_by_the_next_run(tmp_path) -> None:  # type: ignore[no-untyped-def]
    write_fake_export(str(tmp_path), n_features=4)
    spec = _explained(str(tmp_path))
    (ref,) = spec.source_refs()

    async def flaky(job: ScoreJob) -> Score:
        if job.explanation["index"] == "1":
            raise RuntimeError("flaky")
        return await _half(job)

    result = run_scoring(spec, ref, score_fn=flaky, log=lambda _: None)
    assert result.scored == 3 and len(result.failed) == 1
    assert run_scoring(spec, ref, score_fn=_half, log=lambda _: None).scored == 1


def test_run_includes_scoring_only_when_enabled(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    ran: List[str] = []

    def fake_stage(stage: str, *_: Any) -> bool:
        ran.append(stage)
        return True

    monkeypatch.setattr(cli, "_run_stage", fake_stage)
    spec = make_spec(str(tmp_path))
    monkeypatch.setattr(cli, "load_spec", lambda _: spec)
    stages = "generate,autointerp,validate,upload,import"
    monkeypatch.setattr(
        "sae_dashboard.neuronpedia.pipeline.finalize.finalize_model",
        lambda *a, **k: None,
    )
    monkeypatch.setenv(spec.destinations.db_env, "postgres://unused")

    assert cli.main(["run", "spec.yaml"]) == 0
    assert ran == stages.split(",")
    ran.clear()
    spec.scoring.enabled = True
    assert cli.main(["run", "spec.yaml"]) == 0
    assert ran == ["generate", "autointerp", "score", "validate", "upload", "import"]
    # naming the stage runs it even when it is off
    ran.clear()
    spec.scoring.enabled = False
    assert cli.main(["score", "spec.yaml"]) == 0
    assert ran == ["score"]


def test_settings_are_checked() -> None:
    assert ScoringSettings().enabled is False
    with pytest.raises(SpecError, match="requests_per_second"):
        ScoringSettings(requests_per_second=0)


def test_scoring_activations_ignores_unrouted_tokens_and_the_other_side() -> None:
    top: Dict[str, Any] = {"tokens": ["a", "b"], "values": [9.0, 4.0], "maxValue": 4.0}
    top["dataSource"] = "top"
    bottom: Dict[str, Any] = {
        "tokens": ["c", "d"],
        "values": [-2.0, -7.0],
        "maxValue": -2.0,
    }
    bottom["dataSource"] = "bottom"
    (positive,) = scoring_activations([top, bottom], False, 0)
    assert positive["values"] == [0.0, 4.0]
    (negative,) = scoring_activations([top, bottom], True, 0)
    assert negative["values"] == [2.0, 0.0]
    # the peak is on a token the explainer was told to ignore
    row = {"tokens": ["<bos>", "x"], "values": [5.0, 0.0], "maxValue": 5.0}
    assert scoring_activations([row], False, 1) == []


def _mock_api(monkeypatch: Any, statuses: List[int]) -> Any:
    """An httpx transport that answers with ``statuses`` in turn, then 200."""
    pytest.importorskip("neuron_explainer")
    import httpx

    monkeypatch.setenv("TYPESAFE_API_KEY", "test-key")
    sent: List[Dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer test-key"
        sent.append(json.loads(request.content))
        status = statuses.pop(0) if statuses else 200
        if status != 200:
            return httpx.Response(status, text="no")
        rating = {"score": 3.0, "confidence": 0.9, "probabilities": {"3": 1.0}}
        return httpx.Response(
            200,
            json={
                "model": "jev-1.16.0",
                "answers": {"rating": rating},
                "usage": {"input_tokens": 943},
            },
        )

    return httpx.MockTransport(handler), sent


@pytest.mark.parametrize("mode", ["top", "bottom"])
@pytest.mark.parametrize("store_examples", [False, True])
def test_real_scorer_offline(tmp_path, monkeypatch, mode, store_examples) -> None:  # type: ignore[no-untyped-def]
    transport, sent = _mock_api(monkeypatch, [])
    source_dir = write_fake_export(str(tmp_path), n_features=1)
    if mode == "bottom":
        for path in batch_files(os.path.join(source_dir, "activations")):
            rows = list(iter_jsonl_gz(path))
            for r in rows:
                r["values"] = [-v for v in r["values"]]
                r["maxValue"] = max(r["values"])
            write_jsonl_gz(path, rows)
    spec = _explained(str(tmp_path), activation_mode=mode)
    spec.scoring.store_examples = store_examples
    if mode == "bottom":  # an older file: the side is only in the description
        for path in batch_files(os.path.join(source_dir, "explanations")):
            rows = list(iter_jsonl_gz(path))
            for r in rows:
                del r["pole"], r["aspect"]
                r["description"] += " (negative activations)"
            write_jsonl_gz(path, rows)
    (ref,) = spec.source_refs()
    score = make_score_fn(spec.scoring, http_transport=transport)
    result = run_scoring(spec, ref, score_fn=score, log=lambda _: None)
    assert result.scored == 1 and result.input_tokens == 943
    (body,) = sent
    assert body["model"] == "jev-1.16.0" and list(body["questions"]) == ["rating"]
    assert body["state"]["explanation"] == "thing 0"
    assert len(body["state"]["examples"]) == 3
    assert "<< word0>>" in body["state"]["examples"][0]
    (row,) = _scores(source_dir)
    details = json.loads(row["jsonDetails"])
    assert row["value"] == 0.75 and details["score"] == 3.0
    assert details["probabilities"]["3"] == 1.0 and details["logit_fit"] is None
    assert len(details["examples"]) == (3 if store_examples else 0)
    if store_examples:
        assert max(details["examples"][0]["activations"]) == 10


def test_retries_a_rate_limit_and_stops_on_a_refused_key(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    real_sleep = asyncio.sleep
    monkeypatch.setattr(
        "sae_dashboard.neuronpedia.pipeline.scoring.asyncio.sleep",
        lambda _: real_sleep(0),
    )
    source_dir = write_fake_export(str(tmp_path), n_features=20)
    spec = _explained(str(tmp_path))
    (ref,) = spec.source_refs()

    # one explanation is scored after a 429, then the credit runs out
    spec.scoring.concurrency = 1
    transport, sent = _mock_api(monkeypatch, [429, 200, 402])
    score = make_score_fn(spec.scoring, http_transport=transport)
    with pytest.raises(ScoringStopped, match="402"):
        run_scoring(spec, ref, score_fn=score, log=lambda _: None)
    assert len(sent) == 3 and len(_scores(source_dir)) == 1  # the paid one is kept
    assert read_manifest(source_dir)["stages"]["score"]["ok"] is False


def test_missing_key_is_a_clear_error(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    pytest.importorskip("neuron_explainer")
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    with pytest.raises(SpecError, match="TYPESAFE_API_KEY"):
        make_score_fn(ScoringSettings())


def test_pacer_keeps_both_limits(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    waits: List[float] = []

    async def sleep(seconds: float) -> None:
        waits.append(round(seconds, 2))

    module = "sae_dashboard.neuronpedia.pipeline.scoring"
    monkeypatch.setattr(f"{module}.asyncio.sleep", sleep)
    monkeypatch.setattr(f"{module}.time.monotonic", lambda: 100.0)

    async def go(pacer: Pacer, tokens: int) -> None:
        for _ in range(3):
            await pacer.wait(tokens)

    asyncio.run(go(Pacer(10, 100_000), 1000))  # the request limit is tighter
    asyncio.run(go(Pacer(1000, 2000), 1000))  # the token limit is tighter
    assert waits == [0.1, 0.2, 0.5, 1.0]
