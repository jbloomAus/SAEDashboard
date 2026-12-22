import os
from typing import Any, Dict, List

import pytest

from sae_dashboard.neuronpedia.pipeline.autointerp import (
    FAILED_FILE,
    choose_explainer_type,
    run_autointerp,
)
from sae_dashboard.neuronpedia.pipeline.exports import (
    batch_files,
    iter_jsonl_gz,
    read_manifest,
    write_jsonl_gz,
)
from sae_dashboard.neuronpedia.pipeline.spec import AutoInterpSettings, SpecError
from sae_dashboard.neuronpedia.pipeline.validate import validate_source
from tests.pipeline_fixtures import SOURCE_ID, make_spec, write_fake_export


def _explanations(source_dir: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for path in batch_files(os.path.join(source_dir, "explanations")):
        rows.extend(iter_jsonl_gz(path))
    return rows


def test_choose_explainer_type_by_depth() -> None:
    s = AutoInterpSettings()
    assert choose_explainer_type(s, 10, 30) == "np_acts-logits-general"
    assert choose_explainer_type(s, 20, 30) == "np_acts-logits-general"
    assert choose_explainer_type(s, 21, 30) == "np_max-act-logits"
    assert (
        choose_explainer_type(AutoInterpSettings(explainer_type="np_max-act"), 21, 30)
        == "np_max-act"
    )
    with pytest.raises(SpecError):
        choose_explainer_type(s, 5, None)
    with pytest.raises(SpecError):
        choose_explainer_type(AutoInterpSettings(explainer_type="nope"), 5, 30)


def test_explains_resumes_and_skips(tmp_path) -> None:  # type: ignore[no-untyped-def]
    exports = str(tmp_path)
    source_dir = write_fake_export(exports, n_features=6, dead=[2], sparse=[4])
    spec = make_spec(exports)
    (ref,) = spec.source_refs()
    calls: List[str] = []

    async def explain(acts: List[Dict[str, Any]], feature: Dict[str, Any]) -> str:
        calls.append(feature["index"])
        # strongest activation first
        assert acts[0]["maxValue"] >= acts[-1]["maxValue"]
        return f"thing {feature['index']}."

    result = run_autointerp(spec, ref, explain_fn=explain, log=lambda _: None)
    assert sorted(calls) == ["0", "1", "3", "5"]
    assert result.skipped_dead == 1 and result.skipped_sparse == 1
    rows = _explanations(source_dir)
    assert sorted(r["index"] for r in rows) == ["0", "1", "3", "5"]
    row = next(r for r in rows if r["index"] == "3")
    assert row["description"] == "thing 3"  # trailing period removed
    assert row["layer"] == SOURCE_ID
    assert row["typeName"] == "np_acts-logits-general"  # layer 3 of 12
    assert row["explanationModelName"] == "gemini-2.5-flash-lite"
    assert "embedding" not in row
    assert len(row["id"]) == 25
    # flush_every=2 -> several files
    assert len(batch_files(os.path.join(source_dir, "explanations"))) >= 2
    assert read_manifest(source_dir)["stages"]["autointerp"]["explained"] == 4

    # A second run finds everything done.
    calls.clear()
    again = run_autointerp(spec, ref, explain_fn=explain, log=lambda _: None)
    assert calls == [] and again.already_done == 4 and again.explained == 0


def test_ids_are_stable(tmp_path) -> None:  # type: ignore[no-untyped-def]
    ids = []
    for name in ("a", "b"):
        exports = str(tmp_path / name)
        source_dir = write_fake_export(exports, n_features=2)
        spec = make_spec(exports)
        (ref,) = spec.source_refs()

        async def explain(acts: List[Dict[str, Any]], feature: Dict[str, Any]) -> str:
            return "x"

        run_autointerp(spec, ref, explain_fn=explain, log=lambda _: None)
        ids.append(sorted(r["id"] for r in _explanations(source_dir)))
    assert ids[0] == ids[1]


def test_failures_are_retried_then_listed(tmp_path) -> None:  # type: ignore[no-untyped-def]
    exports = str(tmp_path)
    source_dir = write_fake_export(exports, n_features=4)
    spec = make_spec(exports, retries=1)
    (ref,) = spec.source_refs()
    attempts: Dict[str, int] = {}

    async def explain(acts: List[Dict[str, Any]], feature: Dict[str, Any]) -> str:
        idx = feature["index"]
        attempts[idx] = attempts.get(idx, 0) + 1
        if idx == "1" and attempts[idx] == 1:
            raise RuntimeError("flaky")
        if idx == "2":
            raise RuntimeError("always")
        return "ok"

    result = run_autointerp(spec, ref, explain_fn=explain, log=lambda _: None)
    assert attempts["1"] == 2 and attempts["2"] == 2
    assert result.failed == ["2"]
    assert sorted(r["index"] for r in _explanations(source_dir)) == ["0", "1", "3"]
    with open(os.path.join(source_dir, "explanations", FAILED_FILE)) as f:
        assert f.read().split() == ["2"]


def test_vague_answer_falls_back_to_top_token(tmp_path) -> None:  # type: ignore[no-untyped-def]
    exports = str(tmp_path)
    source_dir = write_fake_export(exports, n_features=1)
    spec = make_spec(exports)
    (ref,) = spec.source_refs()

    async def explain(acts: List[Dict[str, Any]], feature: Dict[str, Any]) -> str:
        return "Unclear"

    run_autointerp(spec, ref, explain_fn=explain, log=lambda _: None)
    (row,) = _explanations(source_dir)
    assert row["description"] == "word0"


def _rewrite_activations(source_dir: str, rows: List[Dict[str, Any]]) -> None:
    """Replace the export's activations with ``rows`` (merged onto a real row)."""
    paths = batch_files(os.path.join(source_dir, "activations"))
    base = next(iter(iter_jsonl_gz(paths[0])))
    write_jsonl_gz(paths[0], [{**base, "id": f"a{i}", **r} for i, r in enumerate(rows)])


def _run_bottom(exports: str, **settings: Any) -> List[Dict[str, Any]]:
    """Run bottom mode and return the activation rows the explainer was given."""
    spec = make_spec(exports, activation_mode="bottom", **settings)
    (ref,) = spec.source_refs()
    seen: List[Dict[str, Any]] = []

    async def explain(acts: List[Dict[str, Any]], feature: Dict[str, Any]) -> str:
        seen.extend(acts)
        return "negative thing."

    run_autointerp(spec, ref, explain_fn=explain, log=lambda _: None)
    return seen


def test_bottom_mode_picks_the_most_negative_values(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """maxValue is the highest value here, so it must not decide the order."""
    exports = str(tmp_path)
    source_dir = write_fake_export(exports, n_features=1)
    _rewrite_activations(
        source_dir,
        [
            {"tokens": ["a", "b"], "values": [0.1, -1.0], "maxValue": 0.1},
            {"tokens": ["c", "d"], "values": [-9.0, 5.0], "maxValue": 5.0},
            {"tokens": ["e", "f"], "values": [0.0, 2.0], "maxValue": 2.0},
            {"tokens": ["g", "h"], "values": [-3.0, 0.2], "maxValue": 0.2},
        ],
    )
    seen = _run_bottom(exports, max_top_activations=2)
    assert [a["tokens"][0] for a in seen] == ["c", "g"]
    assert [a["maxValue"] for a in seen] == [9.0, 3.0]
    assert seen[0]["values"] == [9.0, -5.0]
    (row,) = _explanations(source_dir)
    assert row["description"] == "negative thing"
    assert row["pole"] == "NEGATIVE" and row["aspect"] == "ACTIVATION"


def test_bottom_mode_uses_the_recorded_peak_of_neuron_exports(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """neuron_v2 rows hold the negative peak in maxValue; lower values around it
    are on unrouted tokens, and "top" rows are never negative examples."""
    exports = str(tmp_path)
    source_dir = write_fake_export(exports, n_features=1)
    _rewrite_activations(
        source_dir,
        [
            {
                "tokens": ["a", "b"],
                "values": [4.0, -8.0],
                "maxValue": 4.0,
                "dataSource": "top",
            },
            {
                "tokens": ["c", "d"],
                "values": [-2.0, -7.0],
                "maxValue": -2.0,
                "dataSource": "bottom",
            },
            {
                "tokens": ["e", "f"],
                "values": [-3.0, 0.0],
                "maxValue": -3.0,
                "dataSource": "bottom",
            },
        ],
    )
    seen = _run_bottom(exports)
    assert [(a["tokens"][0], a["maxValue"]) for a in seen] == [("e", 3.0), ("c", 2.0)]


def test_bottom_mode_skips_features_without_negative_values(tmp_path) -> None:  # type: ignore[no-untyped-def]
    exports = str(tmp_path)
    source_dir = write_fake_export(exports, n_features=2)
    assert _run_bottom(exports) == []
    assert _explanations(source_dir) == []
    assert read_manifest(source_dir)["stages"]["autointerp"]["skipped_dead"] == 2


def test_poles_resume_separately_and_have_their_own_ids(tmp_path) -> None:  # type: ignore[no-untyped-def]
    exports = str(tmp_path)
    source_dir = write_fake_export(exports, n_features=1)
    _rewrite_activations(
        source_dir, [{"tokens": ["a", "b"], "values": [2.0, -1.0], "maxValue": 2.0}]
    )
    top = make_spec(exports)
    (ref,) = top.source_refs()

    async def explain(acts: List[Dict[str, Any]], feature: Dict[str, Any]) -> str:
        return "x"

    assert run_autointerp(top, ref, explain_fn=explain, log=lambda _: None).explained
    assert len(_run_bottom(exports)) == 1  # the positive one does not count
    assert _run_bottom(exports) == []  # the negative one does
    positive, negative = _explanations(source_dir)
    assert "pole" not in positive and negative["pole"] == "NEGATIVE"
    assert positive["id"] != negative["id"]
    assert validate_source(top, ref, log=lambda _: None).ok

    # A file from before the pole was saved, marked only by the suffix.
    path = batch_files(os.path.join(source_dir, "explanations"))[-1]
    del negative["pole"], negative["aspect"]
    negative["description"] += " (negative activations)"
    write_jsonl_gz(path, [negative])
    assert _run_bottom(exports) == []
    assert validate_source(top, ref, log=lambda _: None).ok


def test_embeddings_are_attached(tmp_path) -> None:  # type: ignore[no-untyped-def]
    exports = str(tmp_path)
    source_dir = write_fake_export(exports, n_features=2)
    spec = make_spec(exports, embeddings=True)
    (ref,) = spec.source_refs()

    async def explain(acts: List[Dict[str, Any]], feature: Dict[str, Any]) -> str:
        return "x"

    def embed(texts: List[str]) -> List[List[float]]:
        return [[0.5, 0.25] for _ in texts]

    run_autointerp(spec, ref, explain_fn=explain, embed_fn=embed, log=lambda _: None)
    assert all(r["embedding"] == [0.5, 0.25] for r in _explanations(source_dir))


@pytest.mark.parametrize("activation_mode", ["top", "bottom"])
@pytest.mark.parametrize(
    "explainer_type", ["np_acts-logits-general", "np_max-act-logits", "np_max-act"]
)
def test_real_explainer_offline(tmp_path, monkeypatch, explainer_type, activation_mode) -> None:  # type: ignore[no-untyped-def]
    """Drive automated-interpretability's explainers with the HTTP call stubbed."""
    pytest.importorskip("neuron_explainer")
    from neuron_explainer.api_client import ApiClient

    sent: List[Dict[str, Any]] = []

    async def fake_request(self: Any, **kwargs: Any) -> Dict[str, Any]:
        sent.append({"url": self.base_api_url, "key": self.override_api_key, **kwargs})
        # The general explainer answers directly; the others reason first and
        # end with "Explanation: ...".
        content = (
            "cats and dogs."
            if explainer_type == "np_acts-logits-general"
            else "The texts are about pets.\nExplanation: cats and dogs."
        )
        return {"choices": [{"message": {"content": content}}]}

    monkeypatch.setattr(ApiClient, "make_request", fake_request)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    exports = str(tmp_path)
    source_dir = write_fake_export(exports, n_features=2)
    if activation_mode == "bottom":
        for path in batch_files(os.path.join(source_dir, "activations")):
            rows = list(iter_jsonl_gz(path))
            for r in rows:
                r["values"] = [-v for v in r["values"]]
                r["maxValue"] = max(r["values"])
            write_jsonl_gz(path, rows)
    for path in batch_files(os.path.join(source_dir, "features")):
        rows = [{**r, "neg_str": ["Ġfish"]} for r in iter_jsonl_gz(path)]
        write_jsonl_gz(path, rows)
    spec = make_spec(
        exports, explainer_type=explainer_type, activation_mode=activation_mode
    )
    (ref,) = spec.source_refs()
    result = run_autointerp(spec, ref, log=lambda _: None)
    assert result.failed == [] and result.explained == 2
    assert {r["description"] for r in _explanations(source_dir)} == {"cats and dogs"}
    assert sent and sent[0]["url"] == "https://openrouter.ai/api/v1"
    assert sent[0]["key"] == "test-key"
    prompt = " ".join(str(m["messages"]) for m in sent)
    assert "word1" in prompt  # the activation text reached the prompt
    if explainer_type != "np_max-act":
        # the logits this side promotes reached the prompt, the others did not
        assert ("cat" in prompt) == (activation_mode == "top")
        assert ("fish" in prompt) == (activation_mode == "bottom")


def test_missing_api_key_is_a_clear_error(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    pytest.importorskip("neuron_explainer")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    exports = str(tmp_path)
    write_fake_export(exports, n_features=1)
    spec = make_spec(exports)
    (ref,) = spec.source_refs()
    with pytest.raises(SpecError, match="OPENROUTER_API_KEY"):
        run_autointerp(spec, ref, log=lambda _: None)


def test_shared_prompts_and_rounded_frac_nonzero(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """Every feature keeps its own copy of a prompt other features also use,
    and a frac_nonzero rounded to 0 is not taken as too sparse."""
    exports = str(tmp_path)
    source_dir = write_fake_export(
        exports, n_features=4, shared_text=True, rounded_to_zero=[1], sparse=[2]
    )
    spec = make_spec(exports)
    (ref,) = spec.source_refs()
    seen: Dict[str, int] = {}

    async def explain(acts: List[Dict[str, Any]], feature: Dict[str, Any]) -> str:
        seen[feature["index"]] = len(acts)
        return "x"

    result = run_autointerp(spec, ref, explain_fn=explain, log=lambda _: None)
    assert seen == {"0": 3, "1": 3, "3": 3}
    assert result.skipped_sparse == 1
    assert sorted(r["index"] for r in _explanations(source_dir)) == ["0", "1", "3"]


def test_requests_share_one_pooled_client(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    pytest.importorskip("neuron_explainer")
    import json as _json

    import httpx

    from sae_dashboard.neuronpedia.pipeline import autointerp as ai

    bodies: List[Dict[str, Any]] = []
    headers: List[str] = []
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(_json.loads(request.content))
        headers.append(request.headers["authorization"])
        assert str(request.url) == "https://openrouter.ai/api/v1/chat/completions"
        calls["n"] += 1
        if calls["n"] == 1:  # the library's retry rule still applies
            return httpx.Response(429, json={"error": {"message": "slow down"}})
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "cats."}}]}
        )

    made: List[Any] = []
    closed: List[bool] = []

    class Pooled(ai.SharedHttp):
        def __init__(self, max_connections: int, transport: Any = None):
            super().__init__(max_connections, transport=httpx.MockTransport(handler))
            made.append(self)

        def get(self) -> Any:
            client = super().get()
            made.append(client)
            return client

        async def aclose(self) -> None:
            closed.append(bool(self._clients))
            await super().aclose()

    async def no_sleep(_: float) -> None:
        return None

    monkeypatch.setattr(ai, "SharedHttp", Pooled)
    monkeypatch.setattr("neuron_explainer.api_client.asyncio.sleep", no_sleep)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    exports = str(tmp_path)
    write_fake_export(exports, n_features=4)
    spec = make_spec(exports, explainer_type="np_acts-logits-general")
    (ref,) = spec.source_refs()
    result = ai.run_autointerp(spec, ref, log=lambda _: None)
    assert result.explained == 4 and result.failed == []
    pools = [m for m in made if isinstance(m, Pooled)]
    clients = {id(m) for m in made if not isinstance(m, Pooled)}
    # one set of pools for the run, used in turn, not a client per request
    assert len(pools) == 1 and len(clients) == min(5, pools[0].n_pools)
    assert closed == [True]
    assert len(bodies) == 5 and set(headers) == {"Bearer test-key"}
    assert all("max_completion_tokens" in b and "max_tokens" not in b for b in bodies)
    assert all(b["model"] == spec.autointerp.explainer_model for b in bodies)


def test_shared_http_is_per_event_loop() -> None:
    import asyncio

    from sae_dashboard.neuronpedia.pipeline.autointerp import SharedHttp

    shared = SharedHttp(4)

    async def two() -> bool:
        return shared.get() is shared.get()

    assert asyncio.run(two())
    first = shared._clients[0]

    async def again() -> Any:
        client = shared.get()
        await shared.aclose()
        return client

    assert asyncio.run(again()) is not first


def test_shared_http_splits_connections_over_small_pools() -> None:
    import asyncio

    from sae_dashboard.neuronpedia.pipeline.autointerp import SharedHttp

    shared = SharedHttp(316)
    assert shared.n_pools == 20 and shared.per_pool * shared.n_pools >= 316

    async def go() -> int:
        seen = {id(shared.get()) for _ in range(100)}
        await shared.aclose()
        return len(seen)

    assert asyncio.run(go()) == 20
