import dataclasses
import os
import shutil
from typing import Any, Dict, List

from sae_dashboard.neuronpedia.pipeline.autointerp import run_autointerp
from sae_dashboard.neuronpedia.pipeline.cli import load_dotenv_files, main
from sae_dashboard.neuronpedia.pipeline.db_import import (
    _Column,
    build_insert_sql,
    default_neuron_release,
    normalize_row,
    update_conflict,
)
from sae_dashboard.neuronpedia.pipeline.exports import drop_json_nulls, write_jsonl_gz
from sae_dashboard.neuronpedia.pipeline.finalize import desired_model_values
from sae_dashboard.neuronpedia.pipeline.validate import validate_source
from tests.pipeline_fixtures import make_spec, write_fake_export


async def _explain(acts: List[Dict[str, Any]], feature: Dict[str, Any]) -> str:
    return "x"


def test_validate_passes_after_autointerp(tmp_path) -> None:  # type: ignore[no-untyped-def]
    exports = str(tmp_path)
    write_fake_export(exports, n_features=4, dead=[1])
    spec = make_spec(exports)
    (ref,) = spec.source_refs()
    before = validate_source(spec, ref, log=lambda _: None)
    assert not before.ok and any("autointerp" in e for e in before.errors)
    run_autointerp(spec, ref, explain_fn=_explain, log=lambda _: None)
    after = validate_source(spec, ref, log=lambda _: None)
    assert after.ok, after.errors
    assert after.stats["features"] == 4 and after.stats["live_features"] == 3
    assert after.stats["coverage"] == 1.0
    assert any("layers=0" in w for w in after.warnings)


def test_validate_catches_duplicates_and_low_coverage(tmp_path) -> None:  # type: ignore[no-untyped-def]
    exports = str(tmp_path)
    source_dir = write_fake_export(exports, n_features=4)
    spec = make_spec(exports)
    (ref,) = spec.source_refs()
    row = {
        "id": "x",
        "modelId": "test-model",
        "layer": "3-res-test",
        "index": "0",
        "description": "d",
        "typeName": "t",
        "explanationModelName": "m",
    }
    write_jsonl_gz(
        os.path.join(source_dir, "explanations", "batch-0.jsonl.gz"),
        [row, {**row, "id": "y"}],
    )
    res = validate_source(spec, ref, log=lambda _: None)
    assert any("explained twice" in e for e in res.errors)
    assert any("only 25.0%" in e for e in res.errors)


def test_validate_release_jsonl_needed_only_for_sae_sources(tmp_path) -> None:  # type: ignore[no-untyped-def]
    exports = str(tmp_path)
    source_dir = write_fake_export(exports, n_features=4)
    os.remove(os.path.join(source_dir, "release.jsonl"))
    spec = make_spec(exports)
    (ref,) = spec.source_refs()
    run_autointerp(spec, ref, explain_fn=_explain, log=lambda _: None)
    sae = validate_source(spec, ref, log=lambda _: None)
    assert "release.jsonl is missing" in sae.errors

    neurons_ref = dataclasses.replace(ref, kind="neurons")
    neurons_dir = spec.source_dir(neurons_ref)
    os.makedirs(os.path.dirname(neurons_dir), exist_ok=True)
    shutil.move(source_dir, neurons_dir)
    neurons = validate_source(spec, neurons_ref, log=lambda _: None)
    assert not any("release.jsonl" in e for e in neurons.errors), neurons.errors


def test_insert_sql_uses_defaults_for_missing_not_null() -> None:
    schema = {
        "id": _Column("id", False, None),
        "urls": _Column("urls", False, "'{}'::text[]"),
        "notes": _Column("notes", True, None),
    }
    sql = build_insert_sql("SourceSet", ["id", "urls", "notes"], schema)
    assert "COALESCE(r.\"urls\", '{}'::text[])" in sql
    assert 'r."notes"' in sql and "ON CONFLICT DO NOTHING" in sql
    up = update_conflict(
        ["modelId", "layer", "index", "pos_str"], ("modelId", "layer", "index")
    )
    assert (
        up
        == 'ON CONFLICT ("modelId", "layer", "index") DO UPDATE SET "pos_str" = EXCLUDED."pos_str"'
    )


def test_normalize_rows() -> None:
    act = normalize_row("activations", {"zIndices": [[1, 2], [3]]}, False)
    assert act == {"zKIndices": [1, 2], "zQIndices": [3]}
    neuron = normalize_row("features", {"index": "1"}, True)
    assert neuron["sourceSetName"] == "neurons"
    assert drop_json_nulls('{"a": "x\\u0000y"}') == '{"a": "x y"}'
    assert drop_json_nulls('{"a": "x\\\\u0000y"}') == '{"a": "x\\\\u0000y"}'


def test_finalize_values_from_spec(tmp_path) -> None:  # type: ignore[no-untyped-def]
    spec = make_spec(str(tmp_path))
    assert desired_model_values(spec) == {
        "displayName": "Test Model",
        "layers": 12,
        "neuronsPerLayer": 64,
        "defaultSourceSetName": "res-test",
        "defaultSourceId": "3-res-test",
    }


def test_dotenv_does_not_override(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    env = tmp_path / ".env"
    env.write_text("# c\nexport NP_T_A='one'\nNP_T_B=two\n")
    monkeypatch.setenv("NP_T_B", "set")
    monkeypatch.delenv("NP_T_A", raising=False)
    load_dotenv_files([str(env)])
    assert os.environ["NP_T_A"] == "one" and os.environ["NP_T_B"] == "set"


def test_cli_status_and_import_gate(tmp_path, capsys) -> None:  # type: ignore[no-untyped-def]
    exports = tmp_path / "exports"
    write_fake_export(str(exports), n_features=2)
    spec_path = tmp_path / "spec.yaml"
    spec_path.write_text(
        "release: {id: r, title: R}\n"
        "model: {id: test-model, layers: 12}\n"
        "sources:\n  - {kind: sae, set_name: res-test, layers: [3, 4]}\n"
        f"destinations: {{exports_dir: {exports}}}\n"
    )
    assert main(["status", str(spec_path)]) == 0
    out = capsys.readouterr().out
    assert "3-res-test" in out and "feat=2" in out and "not exported" in out
    # import refuses a source that has not passed validate, before touching a DB
    assert main(["import", str(spec_path), "--sources", "3"]) == 1
    assert "validate has not passed" in capsys.readouterr().out


def test_default_neuron_release() -> None:
    rows = [
        {"name": "neurons", "releaseName": None},
        {"name": "neurons", "releaseName": "x"},
    ]
    default_neuron_release(rows, release_exists=False)
    assert rows[0]["releaseName"] is None
    default_neuron_release(rows, release_exists=True)
    assert rows[0]["releaseName"] == "neurons" and rows[1]["releaseName"] == "x"
