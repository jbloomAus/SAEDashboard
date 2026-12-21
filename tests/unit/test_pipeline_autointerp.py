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
)
from sae_dashboard.neuronpedia.pipeline.spec import AutoInterpSettings, SpecError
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


def test_bottom_mode(tmp_path) -> None:  # type: ignore[no-untyped-def]
    exports = str(tmp_path)
    source_dir = write_fake_export(exports, n_features=1)
    spec = make_spec(exports, activation_mode="bottom")
    (ref,) = spec.source_refs()
    seen: List[float] = []

    async def explain(acts: List[Dict[str, Any]], feature: Dict[str, Any]) -> str:
        seen.extend(a["maxValue"] for a in acts)
        return "negative thing"

    run_autointerp(spec, ref, explain_fn=explain, log=lambda _: None)
    assert all(v <= 0 for v in seen)
    (row,) = _explanations(source_dir)
    assert row["description"] == "negative thing (negative activations)"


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


@pytest.mark.parametrize(
    "explainer_type", ["np_acts-logits-general", "np_max-act-logits", "np_max-act"]
)
def test_real_explainer_offline(tmp_path, monkeypatch, explainer_type) -> None:  # type: ignore[no-untyped-def]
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
    spec = make_spec(exports, explainer_type=explainer_type)
    (ref,) = spec.source_refs()
    result = run_autointerp(spec, ref, log=lambda _: None)
    assert result.failed == [] and result.explained == 2
    assert {r["description"] for r in _explanations(source_dir)} == {"cats and dogs"}
    assert sent and sent[0]["url"] == "https://openrouter.ai/api/v1"
    assert sent[0]["key"] == "test-key"
    prompt = " ".join(str(m["messages"]) for m in sent)
    assert "word1" in prompt  # the activation text reached the prompt
    if explainer_type != "np_max-act":
        assert "cat" in prompt  # top logits reached the prompt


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
