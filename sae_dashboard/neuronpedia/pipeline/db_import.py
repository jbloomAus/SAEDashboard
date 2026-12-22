"""Import an exported source straight into the Neuronpedia Postgres database.

This does what the webapp's ``/api/admin/import`` route does, without running
the webapp: release, model, source set and source rows (each created only if it
is missing), then features (``Neuron``), activations, explanations, explanation
scores and token lists. A score is skipped when its explanation is not in the
database or already has one of the same type and model. Rows that are already there are skipped, unless ``update_features`` asks
for feature rows to be replaced (for example after a change to how logit tables
are computed).

Rows go through a temporary ``jsonb`` staging table and
``jsonb_populate_record``, so Postgres converts arrays, enums and pgvector
columns by the table's own types. Columns the export leaves out, or sets to
null, get the column's default.

Nothing is committed unless ``write`` is set: a dry run inserts the metadata
and the first batch of each kind inside one transaction, then rolls it back, so
it checks the files against the live schema without changing anything.

The database URL is read from an environment variable and never printed.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import orjson

from sae_dashboard.neuronpedia.pipeline.exports import (
    batch_files,
    drop_json_nulls,
    read_jsonl,
    record_stage,
)

# (file, table, unique key used to report whether the row already existed)
METADATA = (
    ("release.jsonl", "SourceRelease"),
    ("model.jsonl", "Model"),
    ("sourceset.jsonl", "SourceSet"),
    ("source.jsonl", "Source"),
)
# (folder, table), in foreign-key order
DATA = (
    ("features", "Neuron"),
    ("activations", "Activation"),
    ("explanations", "Explanation"),
    ("explanation-scores", "ExplanationScore"),
    ("token-lists", "NeuronTokenList"),
)
PARTS = ("metadata",) + tuple(folder for folder, _ in DATA)
NEURON_KEY = ("modelId", "layer", "index")
# The shared release every model's "neurons" source set belongs to.
NEURONS_RELEASE = "neurons"
DEFAULT_BATCH_ROWS = {
    "features": 2000,
    "activations": 2000,
    "explanations": 10000,
    "explanation-scores": 10000,
    "token-lists": 2000,
}


@dataclass
class ImportOptions:
    write: bool = False
    parts: Tuple[str, ...] = PARTS
    update_features: bool = False
    batch_rows: Optional[int] = None
    explanation_type: Optional[str] = None  # import only this typeName
    prewarm: bool = True
    is_neurons: bool = False  # an MLP-neuron source at <model>/neurons/<layer>


@dataclass
class ImportResult:
    source_dir: str
    write: bool
    counts: Dict[str, Dict[str, int]] = field(default_factory=dict)
    seconds: float = 0.0

    def add(self, part: str, rows: int, inserted: int) -> None:
        c = self.counts.setdefault(part, {"rows": 0, "inserted": 0})
        c["rows"] += rows
        c["inserted"] += inserted


@dataclass
class _Column:
    name: str
    nullable: bool
    default: Optional[str]


def _connect(url: str) -> Any:
    try:
        import psycopg
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "The database import needs psycopg: pip install 'sae-dashboard[neuronpedia]'"
        ) from e
    return psycopg.connect(url, autocommit=False)


def database_url(env_name: str) -> str:
    url = os.environ.get(env_name)
    if not url:
        raise RuntimeError(
            f"Set {env_name} to the database URL (in the environment or a .env file)"
        )
    return url


def table_columns(conn: Any, table: str) -> Dict[str, _Column]:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT column_name, is_nullable, column_default FROM information_schema.columns "
            "WHERE table_schema = current_schema() AND table_name = %s",
            (table,),
        )
        rows = cur.fetchall()
    if not rows:
        raise RuntimeError(f'table "{table}" does not exist in this database')
    return {r[0]: _Column(r[0], r[1] == "YES", r[2]) for r in rows}


def build_insert_sql(
    table: str,
    columns: Sequence[str],
    schema: Dict[str, _Column],
    conflict: str = "ON CONFLICT DO NOTHING",
) -> str:
    """INSERT ... SELECT from the staging table. A NOT NULL column with a
    default gets the default when the row leaves it out or sets it to null."""
    cols = ", ".join(f'"{c}"' for c in columns)
    exprs: List[str] = []
    for c in columns:
        col = schema[c]
        if not col.nullable and col.default is not None:
            exprs.append(f'COALESCE(r."{c}", {col.default})')
        else:
            exprs.append(f'r."{c}"')
    return (
        f'INSERT INTO "{table}" AS t ({cols}) '
        f"SELECT {', '.join(exprs)} "
        f'FROM _stage s, jsonb_populate_record(NULL::"{table}", s.j) r {conflict}'
    )


def update_conflict(columns: Sequence[str], key: Sequence[str]) -> str:
    keys = ", ".join(f'"{k}"' for k in key)
    sets = [f'"{c}" = EXCLUDED."{c}"' for c in columns if c not in key]
    if not sets:
        return "ON CONFLICT DO NOTHING"
    return f"ON CONFLICT ({keys}) DO UPDATE SET {', '.join(sets)}"


def normalize_row(part: str, row: Dict[str, Any], is_neurons: bool) -> Dict[str, Any]:
    if part == "activations" and isinstance(row.get("zIndices"), list):
        # Exports carry attention metadata as zIndices = [zKIndices, zQIndices].
        z = row.pop("zIndices")
        if len(z) > 0 and isinstance(z[0], list):
            row["zKIndices"] = z[0]
        if len(z) > 1 and isinstance(z[1], list):
            row["zQIndices"] = z[1]
    if part == "features" and is_neurons and not row.get("sourceSetName"):
        row["sourceSetName"] = "neurons"
    return row


def default_neuron_release(rows: List[Dict[str, Any]], release_exists: bool) -> None:
    """A neuron source set with no releaseName joins the shared ``neurons``
    release, when the database has that release (the foreign key needs it)."""
    if not release_exists:
        return
    for r in rows:
        if not r.get("releaseName"):
            r["releaseName"] = NEURONS_RELEASE


def _rows(path: str) -> Iterator[Dict[str, Any]]:
    import gzip

    with gzip.open(path, "rt") as f:
        for line in f:
            line = drop_json_nulls(line).strip()
            if line:
                yield orjson.loads(line)


class MissingReferenceError(RuntimeError):
    """Rows name a type or model that the database lacks."""


# table -> (column, lookup table that must already hold its value)
LOOKUPS = {
    "Explanation": (
        ("typeName", "ExplanationType"),
        ("explanationModelName", "ExplanationModelType"),
    ),
    "ExplanationScore": (
        ("explanationScoreTypeName", "ExplanationScoreType"),
        ("explanationScoreModelName", "ExplanationScoreModel"),
    ),
}


class _Loader:
    def __init__(self, conn: Any, write: bool, log: Callable[[str], None]):
        self.conn = conn
        self.write = write
        self.log = log
        self.schemas: Dict[str, Dict[str, _Column]] = {}
        self.known: Dict[str, set[str]] = {}
        with conn.cursor() as cur:
            cur.execute("CREATE TEMP TABLE IF NOT EXISTS _stage (j jsonb)")

    def schema(self, table: str) -> Dict[str, _Column]:
        if table not in self.schemas:
            self.schemas[table] = table_columns(self.conn, table)
        return self.schemas[table]

    def check_lookups(self, target: str, rows: List[Dict[str, Any]]) -> None:
        """Fail with a clear message, before inserting, when explanations or
        scores name a type or model that has no row in its lookup table."""
        for column, table in LOOKUPS[target]:
            known = self.known.setdefault(table, set())
            wanted = {str(r[column]) for r in rows if r.get(column)} - known
            if not wanted:
                continue
            with self.conn.cursor() as cur:
                cur.execute(
                    f'SELECT name FROM "{table}" WHERE name = ANY(%s)',
                    (sorted(wanted),),
                )
                found = {r[0] for r in cur.fetchall()}
            known |= found
            missing = sorted(wanted - found)
            if missing:
                raise MissingReferenceError(
                    f"{table} has no row named {missing}. Add it (for example in the "
                    f"webapp admin) before importing these rows."
                )

    def importable_scores(self, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """The scores whose explanation is in the database (the foreign key needs
        it) and has no score of the same type and model yet. The webapp allows
        one of each, but its scores have ids of their own, so the primary key
        does not catch them."""
        with self.conn.cursor() as cur:
            ids = [str(r["explanationId"]) for r in rows]
            cur.execute('SELECT id FROM "Explanation" WHERE id = ANY(%s)', (ids,))
            found = {r[0] for r in cur.fetchall()}
            cur.execute(
                'SELECT "explanationId", "explanationScoreTypeName", '
                '"explanationScoreModelName" FROM "ExplanationScore" '
                'WHERE "explanationId" = ANY(%s)',
                (ids,),
            )
            scored = set(cur.fetchall())
        return [
            r
            for r in rows
            if r["explanationId"] in found
            and (
                r["explanationId"],
                r["explanationScoreTypeName"],
                r["explanationScoreModelName"],
            )
            not in scored
        ]

    def insert(
        self,
        table: str,
        rows: List[Dict[str, Any]],
        conflict_key: Optional[Sequence[str]] = None,
    ) -> int:
        """Insert one batch. Returns the number of rows inserted (or updated)."""
        if not rows:
            return 0
        schema = self.schema(table)
        present: Dict[str, None] = {}
        for row in rows:
            for k, v in row.items():
                if v is not None and k in schema:
                    present[k] = None
        columns = list(present)
        conflict = (
            update_conflict(columns, conflict_key)
            if conflict_key
            else "ON CONFLICT DO NOTHING"
        )
        sql = build_insert_sql(table, columns, schema, conflict)
        with self.conn.cursor() as cur:
            cur.execute("TRUNCATE _stage")
            with cur.copy("COPY _stage (j) FROM STDIN") as cp:
                for row in rows:
                    cp.write_row((orjson.dumps(row).decode(),))
            cur.execute(sql)
            inserted = cur.rowcount
        if self.write:
            self.conn.commit()
        return inserted


def import_source(
    source_dir: str,
    db_url: str,
    options: Optional[ImportOptions] = None,
    log: Callable[[str], None] = print,
) -> ImportResult:
    """Import one exported source directory. See the module docstring."""
    opts = options or ImportOptions()
    unknown = sorted(set(opts.parts) - set(PARTS))
    if unknown:
        raise ValueError(f"unknown part(s) {unknown}; choose from {list(PARTS)}")
    result = ImportResult(source_dir, opts.write)
    start = time.time()
    conn = _connect(db_url)
    try:
        loader = _Loader(conn, opts.write, log)
        # In a dry run: the (layer, index) keys of the features checked, so
        # activations and explanations are checked for those features only.
        sample: Optional[Set[Tuple[str, str]]] = None
        if "metadata" in opts.parts:
            for filename, table in METADATA:
                rows = read_jsonl(os.path.join(source_dir, filename))
                if table == "SourceSet":
                    for r in rows:
                        r["urls"] = r.get("urls") or []
                    if opts.is_neurons:
                        default_neuron_release(rows, _release_exists(conn))
                inserted = loader.insert(table, rows)
                result.add("metadata", len(rows), inserted)
                if rows:
                    made = "created" if opts.write else "would be created"
                    log(f"{table}: {made if inserted else 'already there, left as is'}")
        for folder, table in DATA:
            if folder not in opts.parts:
                continue
            files = batch_files(os.path.join(source_dir, folder))
            if not files:
                continue
            if table == "Explanation" and opts.write and opts.prewarm:
                _prewarm(conn, log)
            size = opts.batch_rows or DEFAULT_BATCH_ROWS[folder]
            key = NEURON_KEY if (table == "Neuron" and opts.update_features) else None
            t0 = time.time()
            sample = _load_part(
                loader, folder, table, files, size, key, opts, sample, result
            )
            c = result.counts.get(folder, {"rows": 0, "inserted": 0})
            if opts.write:
                log(
                    f"{table}: {c['rows']} rows from {len(files)} files, "
                    f"{c['inserted']} inserted ({time.time() - t0:.0f}s)"
                )
            else:
                log(
                    f"{table}: checked the first {c['rows']} rows of {len(files)} files, "
                    f"{c['inserted']} would be inserted"
                )
        if not opts.write:
            conn.rollback()
    except BaseException:
        conn.rollback()
        raise
    finally:
        conn.close()
    result.seconds = time.time() - start
    if opts.write:
        record_stage(
            source_dir,
            "import",
            ok=True,
            details={"counts": result.counts, "parts": list(opts.parts)},
        )
    return result


def _load_part(
    loader: _Loader,
    folder: str,
    table: str,
    files: List[str],
    size: int,
    key: Optional[Sequence[str]],
    opts: ImportOptions,
    sample: Optional[Set[Tuple[str, str]]],
    result: ImportResult,
) -> Optional[Set[Tuple[str, str]]]:
    """Insert one kind of row from its files. A dry run inserts one batch
    (but still checks the type and model of every explanation and score). Returns
    the sample of feature keys for later parts."""
    batch: List[Dict[str, Any]] = []
    done_one = False
    skipped = 0

    def insert(rows: List[Dict[str, Any]]) -> None:
        nonlocal skipped
        if table == "ExplanationScore":
            kept = loader.importable_scores(rows)
            skipped += len(rows) - len(kept)
            rows = kept
        result.add(folder, len(rows), loader.insert(table, rows, key))

    for path in files:
        for row in _rows(path):
            if table == "Explanation":
                if (
                    opts.explanation_type
                    and row.get("typeName") != opts.explanation_type
                ):
                    continue
            if table in LOOKUPS:
                loader.check_lookups(table, [row])
            if done_one:
                continue
            row = normalize_row(folder, row, opts.is_neurons)
            if (
                not opts.write
                and sample is not None
                and table != "Neuron"
                and (str(row.get("layer")), str(row.get("index"))) not in sample
            ):
                continue
            batch.append(row)
            if len(batch) >= size:
                insert(batch)
                if not opts.write:
                    done_one = True
                    if table == "Neuron":
                        sample = {(str(r["layer"]), str(r["index"])) for r in batch}
                batch = []
        if done_one and table not in LOOKUPS:
            break
    if batch:
        insert(batch)
        if not opts.write and table == "Neuron":
            sample = {(str(r["layer"]), str(r["index"])) for r in batch}
    if skipped and opts.write:
        loader.log(
            f"{table}: skipped {skipped} (already scored, or explanation not in the database)"
        )
    return sample


def _release_exists(conn: Any, name: str = NEURONS_RELEASE) -> bool:
    with conn.cursor() as cur:
        cur.execute('SELECT 1 FROM "SourceRelease" WHERE "name" = %s', (name,))
        return cur.fetchone() is not None


def _prewarm(conn: Any, log: Callable[[str], None]) -> None:
    """Load the explanation indexes into memory first: inserts into the HNSW
    embedding index are much faster when it is cached. Each attempt runs in a
    savepoint, so a database without pg_prewarm does not roll back the rest of
    the transaction (such as the staging table)."""
    for index in ('"Explanation_embedding_idx"', '"Explanation_pkey"'):
        try:
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(f"SELECT pg_prewarm('{index}')")
        except Exception as e:  # noqa: BLE001
            log(f"pg_prewarm({index}) skipped: {type(e).__name__}")
