"""Import into a real Neuronpedia database schema.

Skipped unless NP_PIPELINE_TEST_DB_URL points at a scratch Postgres (with
pgvector) that has the webapp's Prisma migrations applied. The test creates
and deletes its own rows for model "test-model". Never point it at prod.
"""

import os
from typing import Any, Dict, List

import pytest

from sae_dashboard.neuronpedia.pipeline.autointerp import run_autointerp
from sae_dashboard.neuronpedia.pipeline.db_import import (
    ImportOptions,
    MissingReferenceError,
    import_source,
)
from sae_dashboard.neuronpedia.pipeline.finalize import finalize_model
from sae_dashboard.neuronpedia.pipeline.scoring import Score, ScoreJob, run_scoring
from tests.pipeline_fixtures import CREATOR_ID, MODEL_ID, make_spec, write_fake_export

DB_URL = os.environ.get("NP_PIPELINE_TEST_DB_URL")
pytestmark = pytest.mark.skipif(not DB_URL, reason="NP_PIPELINE_TEST_DB_URL is not set")


def _count(conn: Any, table: str) -> int:
    with conn.cursor() as cur:
        cur.execute(f'SELECT count(*) FROM "{table}" WHERE "modelId" = %s', (MODEL_ID,))
        return cur.fetchone()[0]


def _clean(conn: Any) -> None:
    with conn.cursor() as cur:
        for table in ("Explanation", "Activation", "Neuron", "Source", "SourceSet"):
            cur.execute(f'DELETE FROM "{table}" WHERE "modelId" = %s', (MODEL_ID,))
        cur.execute('DELETE FROM "Model" WHERE id = %s', (MODEL_ID,))
        cur.execute('DELETE FROM "SourceRelease" WHERE name = %s', ("test-release",))
        cur.execute(
            'INSERT INTO "User" (id, name, email, "emailUnsubscribeCode") '
            "VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING",
            (CREATOR_ID, "pipeline-test", "pipeline-test@example.com", "pipeline-test"),
        )
    conn.commit()


def _seed_explainer(conn: Any) -> None:
    with conn.cursor() as cur:
        cur.execute(
            'INSERT INTO "ExplanationType" (name, "displayName", description, "creatorName", '
            '"creatorId", "updatedAt") VALUES (%s, %s, %s, %s, %s, now()) ON CONFLICT DO NOTHING',
            ("np_acts-logits-general", "t", "t", "t", CREATOR_ID),
        )
        cur.execute(
            'INSERT INTO "ExplanationModelType" (name, "displayName", description, '
            '"creatorName", "updatedAt") VALUES (%s, %s, %s, %s, now()) ON CONFLICT DO NOTHING',
            ("gemini-2.5-flash-lite", "m", "m", "m"),
        )
    conn.commit()


@pytest.fixture
def conn():  # type: ignore[no-untyped-def]
    import psycopg

    assert DB_URL is not None
    c = psycopg.connect(DB_URL)
    _clean(c)
    yield c
    _clean(c)
    c.close()


async def _explain(acts: List[Dict[str, Any]], feature: Dict[str, Any]) -> str:
    return f"concept {feature['index']}"


def test_import_round_trip(tmp_path, conn) -> None:  # type: ignore[no-untyped-def]
    assert DB_URL is not None
    exports = str(tmp_path)
    source_dir = write_fake_export(exports, n_features=6, dead=[5])
    spec = make_spec(exports, embeddings=True)
    (ref,) = spec.source_refs()
    run_autointerp(
        spec,
        ref,
        explain_fn=_explain,
        embed_fn=lambda texts: [[0.01 * i for i in range(256)] for _ in texts],
        log=lambda _: None,
    )
    logs: List[str] = []

    # Explainer types or models the database does not know are a clear error.
    with conn.cursor() as cur:
        cur.execute(
            'DELETE FROM "ExplanationModelType" WHERE name = %s',
            ("gemini-2.5-flash-lite",),
        )
        cur.execute(
            'DELETE FROM "ExplanationType" WHERE name = %s', ("np_acts-logits-general",)
        )
    conn.commit()
    with pytest.raises(MissingReferenceError, match="has no row named"):
        import_source(source_dir, DB_URL, ImportOptions(write=False), log=logs.append)
    _seed_explainer(conn)

    # Dry run: checks against the schema, leaves nothing behind.
    dry = import_source(source_dir, DB_URL, ImportOptions(write=False), log=logs.append)
    assert dry.counts["features"]["inserted"] > 0
    assert _count(conn, "Neuron") == 0

    res = import_source(source_dir, DB_URL, ImportOptions(write=True), log=logs.append)
    assert res.counts["features"] == {"rows": 6, "inserted": 6}
    assert res.counts["activations"] == {"rows": 18, "inserted": 18}
    assert res.counts["explanations"] == {"rows": 5, "inserted": 5}
    assert _count(conn, "Neuron") == 6 and _count(conn, "Activation") == 18
    with conn.cursor() as cur:
        cur.execute('SELECT urls FROM "SourceSet" WHERE "modelId" = %s', (MODEL_ID,))
        assert cur.fetchone()[0] == []
        cur.execute(
            'SELECT vector_dims(embedding) FROM "Explanation" WHERE "modelId" = %s LIMIT 1',
            (MODEL_ID,),
        )
        assert cur.fetchone()[0] == 256

    # Importing again changes nothing.
    again = import_source(
        source_dir, DB_URL, ImportOptions(write=True), log=logs.append
    )
    assert all(c["inserted"] == 0 for c in again.counts.values())
    assert _count(conn, "Explanation") == 5

    # update_features replaces feature rows.
    with conn.cursor() as cur:
        cur.execute(
            'UPDATE "Neuron" SET pos_str = %s WHERE "modelId" = %s',
            (["stale"], MODEL_ID),
        )
    conn.commit()
    upd = import_source(
        source_dir,
        DB_URL,
        ImportOptions(write=True, parts=("features",), update_features=True),
        log=logs.append,
    )
    assert upd.counts["features"]["inserted"] == 6
    with conn.cursor() as cur:
        cur.execute(
            'SELECT DISTINCT pos_str FROM "Neuron" WHERE "modelId" = %s', (MODEL_ID,)
        )
        assert cur.fetchall() == [(["Ġcat", "Ġdog"],)]

    # finalize: dry run changes nothing, write applies the spec.
    dry_fin = finalize_model(spec, DB_URL, write=False, log=logs.append)
    assert ("layers", 0, 12) in dry_fin.changes
    finalize_model(spec, DB_URL, write=True, log=logs.append)
    with conn.cursor() as cur:
        cur.execute(
            'SELECT "displayName", layers, "neuronsPerLayer", "defaultSourceId" FROM "Model" WHERE id = %s',
            (MODEL_ID,),
        )
        assert cur.fetchone() == ("Test Model", 12, 64, "3-res-test")
    assert finalize_model(spec, DB_URL, write=True, log=logs.append).changes == []


def test_explanations_alone(tmp_path, conn) -> None:  # type: ignore[no-untyped-def]
    """Importing only explanations, on a fresh connection, works even where
    pg_prewarm is missing (a failed prewarm used to drop the staging table)."""
    assert DB_URL is not None
    exports = str(tmp_path)
    source_dir = write_fake_export(exports, n_features=4)
    spec = make_spec(exports)
    (ref,) = spec.source_refs()
    run_autointerp(spec, ref, explain_fn=_explain, log=lambda _: None)
    _seed_explainer(conn)
    rest = ("metadata", "features", "activations")
    import_source(source_dir, DB_URL, ImportOptions(write=True, parts=rest), log=print)
    res = import_source(
        source_dir,
        DB_URL,
        ImportOptions(write=True, parts=("explanations",)),
        log=print,
    )
    assert res.counts["explanations"]["inserted"] == 4
    assert _count(conn, "Explanation") == 4


def test_scores(tmp_path, conn) -> None:  # type: ignore[no-untyped-def]
    assert DB_URL is not None
    exports = str(tmp_path)
    source_dir = write_fake_export(exports, n_features=4)
    spec = make_spec(exports)
    (ref,) = spec.source_refs()
    run_autointerp(spec, ref, explain_fn=_explain, log=lambda _: None)
    _seed_explainer(conn)

    async def score(job: ScoreJob) -> Score:
        return Score(0.75, 900, {"score": 3.0, "examples": []})

    run_scoring(spec, ref, score_fn=score, log=lambda _: None)
    write = ImportOptions(write=True)
    with pytest.raises(MissingReferenceError, match="ExplanationScoreType"):
        import_source(source_dir, DB_URL, ImportOptions(), log=print)
    with conn.cursor() as cur:
        cur.execute(
            'INSERT INTO "ExplanationScoreType" (name, "displayName", description, '
            '"creatorName", "creatorId") VALUES (%s, %s, %s, %s, %s)',
            ("jev_score-1_16", "t", "t", "t", CREATOR_ID),
        )
        cur.execute(
            'INSERT INTO "ExplanationScoreModel" (name, "displayName", description, '
            '"creatorName") VALUES (%s, %s, %s, %s)',
            ("jev-1.16.0", "m", "m", "m"),
        )
    conn.commit()
    try:
        # A dry run checks the scores of the explanations it inserted.
        dry = import_source(source_dir, DB_URL, ImportOptions(), log=print)
        assert dry.counts["explanation-scores"]["inserted"] == 4

        # Scores without their explanation in the database are skipped.
        parts = ("metadata", "features", "activations", "explanation-scores")
        alone = import_source(
            source_dir, DB_URL, ImportOptions(write=True, parts=parts), log=print
        )
        assert alone.counts["explanation-scores"] == {"rows": 0, "inserted": 0}

        res = import_source(source_dir, DB_URL, write, log=print)
        assert res.counts["explanation-scores"] == {"rows": 4, "inserted": 4}
        with conn.cursor() as cur:
            cur.execute('SELECT value, "jsonDetails" FROM "ExplanationScore"')
            rows = cur.fetchall()
            assert len(rows) == 4 and rows[0][0] == 0.75
            assert '"score": 3.0' in rows[0][1]
            # as if the webapp had made them, with ids of its own
            cur.execute("UPDATE \"ExplanationScore\" SET id = 'web-' || id")
        conn.commit()
        again = import_source(source_dir, DB_URL, write, log=print)
        assert again.counts["explanation-scores"]["inserted"] == 0
    finally:
        conn.rollback()
        with conn.cursor() as cur:
            cur.execute('DELETE FROM "ExplanationScoreType"')
            cur.execute('DELETE FROM "ExplanationScoreModel"')
        conn.commit()
