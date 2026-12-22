"""HeadVis: compute on a tiny local model, the CLIs, and the pipeline's headvis: section."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

from sae_dashboard.headvis import __main__ as headvis_main
from sae_dashboard.headvis import compute, run_all
from sae_dashboard.neuronpedia.pipeline import cli, headvis
from sae_dashboard.neuronpedia.pipeline.spec import SpecError, spec_from_dict

NP_ID = "tiny-llama"
N_LAYERS = 2
N_HEADS = 2


def _tiny_model(path: Path) -> None:
    """A 2-layer, 2-head Llama with a word-level tokenizer, saved to ``path``."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    words = "the a cat dog sat on mat ran far and big small red blue is was".split()
    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2, **{w: i + 3 for i, w in enumerate(words)}}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()  # type: ignore[assignment]
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok, unk_token="<unk>", bos_token="<s>", eos_token="</s>"
    )
    fast.save_pretrained(path)
    import torch

    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=len(vocab),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=N_LAYERS,
        num_attention_heads=N_HEADS,
        num_key_value_heads=N_HEADS,
        max_position_embeddings=64,
        bos_token_id=1,
        eos_token_id=2,
    )
    LlamaForCausalLM(cfg).save_pretrained(path)


def _tiny_dataset(path: Path) -> None:
    import random

    rng = random.Random(0)
    words = "the a cat dog sat on mat ran far and big small red blue is was".split()
    path.mkdir()
    with open(path / "train.jsonl", "w") as f:
        for _ in range(80):
            f.write(json.dumps({"text": " ".join(rng.choices(words, k=30))}) + "\n")


@pytest.fixture(scope="module")
def tiny_tree(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Run ``headvis compute`` once on the tiny model; returns the exports dir."""
    root = tmp_path_factory.mktemp("headvis")
    _tiny_model(root / "model")
    _tiny_dataset(root / "data")
    exports = root / "exports"
    compute.main(
        [
            "--model-name",
            str(root / "model"),
            "--np-model-id",
            NP_ID,
            "--dataset-name",
            str(root / "data"),
            "--n-sequences",
            "64",  # sampling starts after a warmup of at least 50 sequences
            "--seq-len",
            "16",
            "--batch-size",
            "4",
            "--n-intervals",
            "2",
            "--samples-per-interval",
            "2",
            "--samples-per-top-interval",
            "2",
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--exports-dir",
            str(exports),
            "--hf-cache-dir",
            str(root / "cache"),
        ]
    )
    return exports


def _run_dir(exports: Path) -> Path:
    return run_all.run_dir_for_model(exports, NP_ID, str(exports.parent / "data"))


def test_compute_writes_a_complete_tree(tiny_tree: Path) -> None:
    d = _run_dir(tiny_tree)
    assert run_all.run_tree_is_complete(d)
    config = json.loads((d / "config.json").read_text())
    assert config["np_model_id"] == NP_ID
    assert (config["n_layers"], config["n_heads"]) == (N_LAYERS, N_HEADS)
    scatter = json.loads((d / "scatter_data.json").read_text())
    assert {(r["layer"], r["head"]) for r in scatter} == {
        (layer, head) for layer in range(N_LAYERS) for head in range(N_HEADS)
    }
    head = json.loads((d / "heads" / "L1H1.json").read_text())
    assert head["sequences"] and "tokens" in head["sequences"][0]
    assert (d / "server_config.json").is_file()


def test_compute_needs_one_model_id_source() -> None:
    base = ["--model-name", "m", "--dataset-name", "d", "--n-sequences", "1"]
    with pytest.raises(SystemExit):
        compute.parse_args(base)
    with pytest.raises(SystemExit):
        compute.parse_args(base + ["--np-model-id", "x", "--np-model-map", "y"])
    assert compute.parse_args(base + ["--np-model-id", "x"]).np_model_id == "x"


def test_resolve_np_model_id(tmp_path: Path) -> None:
    m = tmp_path / "map.json"
    m.write_text(json.dumps({"a": "org/A", "b": "org/B", "b2": "org/B"}))
    assert compute.resolve_np_model_id("org/A", str(m)) == "a"
    with pytest.raises(ValueError, match="not found"):
        compute.resolve_np_model_id("org/C", str(m))
    with pytest.raises(ValueError, match="multiple"):
        compute.resolve_np_model_id("org/B", str(m))


def test_run_all_runs_compute_as_a_module(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    m = tmp_path / "map.json"
    m.write_text(json.dumps({"a": "org/A"}))
    run_all.main(
        [
            "--models-json",
            str(m),
            "--dataset-name",
            "org/data",
            "--n-sequences",
            "8",
            "--batch-size",
            "4",
            "--exports-dir",
            str(tmp_path / "exports"),
            "--dry-run",
        ]
    )
    out = capsys.readouterr().out
    assert "-m sae_dashboard.headvis compute --model-name org/A" in out


def test_module_cli_lists_commands() -> None:
    assert headvis_main.main([]) == 2
    out = subprocess.run(
        [sys.executable, "-m", "sae_dashboard.headvis", "load-metrics", "--help"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "--write" in out and "--np-model-id" in out


# ---------------------------------------------------------------- the pipeline


def _spec(exports: Path, **hv: Any):  # type: ignore[no-untyped-def]
    return spec_from_dict(
        {
            "release": {"id": "r", "title": "R", "creator_name": "T"},
            "model": {"id": NP_ID, "hf_repo_id": "org/tiny"},
            "sources": [{"kind": "sae", "set_name": "res", "layers": [0]}],
            "destinations": {"exports_dir": str(exports)},
            "headvis": hv,
        }
    )


def test_compute_argv_from_the_spec(tmp_path: Path) -> None:
    spec = _spec(tmp_path, dataset_name="org/data", n_sequences=64, keep_hf_cache=True)
    argv = headvis.compute_argv(spec)
    args = compute.parse_args(argv)
    assert args.np_model_id == NP_ID
    assert args.model_name == "org/tiny"
    assert args.exports_dir == str(tmp_path)
    assert args.n_sequences == 64 and args.keep_hf_cache is True


@pytest.mark.parametrize(
    "hv, match",
    [
        ({"n_sequences": 4}, "dataset_name"),
        (
            {"dataset_name": "d", "n_sequences": 4, "np_model_id": "x"},
            "rest of the spec",
        ),
        ({"dataset_name": "d", "n_sequences": 4, "not_an_option": 1}, "does not take"),
    ],
)
def test_compute_argv_errors(tmp_path: Path, hv: Dict[str, Any], match: str) -> None:
    with pytest.raises(SpecError, match=match):
        headvis.compute_argv(_spec(tmp_path, **hv))


def test_generate_skips_a_complete_tree(tiny_tree: Path) -> None:
    spec = _spec(tiny_tree, dataset_name=str(tiny_tree.parent / "data"), n_sequences=16)
    calls: List[List[str]] = []
    assert headvis.generate_headvis(spec, compute=calls.append, log=lambda m: None)
    assert calls == []
    # --force computes again; a fake that writes nothing then fails the check.
    other = _spec(tiny_tree, dataset_name="org/other", n_sequences=16)
    assert not headvis.generate_headvis(
        other, force=True, compute=calls.append, log=lambda m: None
    )
    assert calls and "--np-model-id" in calls[0]


def test_import_passes_the_spec_through(tiny_tree: Path) -> None:
    spec = _spec(tiny_tree, dataset_name=str(tiny_tree.parent / "data"), n_sequences=16)
    seen: List[List[str]] = []
    assert headvis.import_headvis(spec, write=False, loaders=[seen.append], log=print)
    assert seen == [
        [str(tiny_tree), "--np-model-id", NP_ID, "--db-env", spec.destinations.db_env]
    ]
    headvis.import_headvis(spec, write=True, loaders=[seen.append], log=print)
    assert seen[-1][-1] == "--write"
    missing = _spec(tiny_tree, dataset_name="org/none", n_sequences=16)
    assert not headvis.import_headvis(missing, write=False, loaders=[seen.append])


def test_pipeline_generate_runs_headvis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import yaml

    spec_path = tmp_path / "spec.yaml"
    spec_path.write_text(
        yaml.safe_dump(
            {
                "release": {"id": "r", "title": "R", "creator_name": "T"},
                "model": {"id": NP_ID, "hf_repo_id": "org/tiny"},
                "sources": [{"kind": "sae", "set_name": "res", "layers": [0]}],
                "destinations": {"exports_dir": str(tmp_path / "exports")},
                "headvis": {"dataset_name": "org/data", "n_sequences": 8},
            }
        )
    )
    seen: List[str] = []

    def fake_headvis(stage, spec, args, log):  # type: ignore[no-untyped-def]
        seen.append(stage)
        return True

    monkeypatch.setattr(cli, "_run_headvis", fake_headvis)
    monkeypatch.setattr(cli, "_run_stage", lambda *a, **k: True)
    assert cli.main(["generate", str(spec_path)]) == 0
    assert cli.main(["import", str(spec_path)]) == 0
    assert cli.main(["autointerp", str(spec_path)]) == 0
    assert seen == ["generate", "import"]
    # --sources limits a run to sources, so headvis is left out.
    assert cli.main(["generate", str(spec_path), "--sources", "0"]) == 0
    assert seen == ["generate", "import"]


# ------------------------------------------------- the loaders, against a scratch DB

DB_URL = os.environ.get("NP_PIPELINE_TEST_DB_URL")


@pytest.mark.skipif(not DB_URL, reason="NP_PIPELINE_TEST_DB_URL is not set")
def test_loaders_round_trip(tiny_tree: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import psycopg

    from sae_dashboard.headvis import load_metrics, load_sequences

    assert DB_URL
    monkeypatch.setenv("HEADVIS_TEST_DB", DB_URL)
    with psycopg.connect(DB_URL) as conn, conn.cursor() as cur:
        for t in ("ModelHeadMetrics", "ModelHeadSequence"):
            cur.execute(f'DELETE FROM "{t}" WHERE "modelId" = %s', (NP_ID,))
        cur.execute(
            'INSERT INTO "User" (id, name, "emailUnsubscribeCode") VALUES '
            "('headvis-test', 'headvis-test', 'headvis-test') ON CONFLICT DO NOTHING"
        )
        cur.execute(
            'INSERT INTO "Model" (id, "creatorId", layers, "neuronsPerLayer", owner, '
            '"displayName", "displayNameShort") VALUES (%s, %s, 2, 32, %s, %s, %s) '
            "ON CONFLICT DO NOTHING",
            (NP_ID, "headvis-test", "t", "t", "t"),
        )

    url = DB_URL

    def counts() -> tuple[int, int]:
        with psycopg.connect(url) as conn, conn.cursor() as cur:
            out = []
            for t in ("ModelHeadMetrics", "ModelHeadSequence"):
                cur.execute(
                    f'SELECT count(*) FROM "{t}" WHERE "modelId" = %s', (NP_ID,)
                )
                out.append(cur.fetchone()[0])  # type: ignore[index]
            return out[0], out[1]

    argv = [str(tiny_tree), "--np-model-id", NP_ID, "--db-env", "HEADVIS_TEST_DB"]
    load_metrics.main(argv)
    load_sequences.main(argv)
    assert counts() == (0, 0)  # dry runs
    load_metrics.main(argv + ["--write"])
    load_sequences.main(argv + ["--write"])
    n_metrics, n_sequences = counts()
    assert n_metrics == N_LAYERS * N_HEADS and n_sequences > 0
    load_metrics.main(argv + ["--write"])
    load_sequences.main(argv + ["--write"])
    assert counts() == (n_metrics, n_sequences)  # already there: skipped
    with psycopg.connect(DB_URL) as conn, conn.cursor() as cur:
        cur.execute(
            'SELECT "headStatistics" FROM "ModelHeadMetrics" WHERE "modelId" = %s LIMIT 1',
            (NP_ID,),
        )
        assert isinstance(cur.fetchone()[0], dict)  # type: ignore[index]
        for t in ("ModelHeadMetrics", "ModelHeadSequence"):
            cur.execute(f'DELETE FROM "{t}" WHERE "modelId" = %s', (NP_ID,))
        cur.execute('DELETE FROM "Model" WHERE id = %s', (NP_ID,))
