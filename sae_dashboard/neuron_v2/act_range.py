"""The neuron act range table the inference server loads with ``NEURON_ACT_RANGE_PATH``.

For each neuron of a run: ``stats.max``, ``stats.min`` and the ``quantiles`` of its
dashboard record. The records are read from a local run directory, or from R2 for a
model that is already served. Each ``layer_XX.json.gz`` is one gzip member per neuron,
located by ``layer_XX.idx``; ``stats`` and ``quantiles`` sit near the start of a record,
so only its first 2 KiB is decompressed. Keys:

  max              [L, N]     float32  stats.max (0 when missing)
  min              [L, N]     float32  stats.min (0 when missing)
  quantile_levels  [Q]        float64  quantiles.q, as fractions
  quantiles        [L, N, Q]  float32  quantiles.v (activation at each level)
  n_tokens         [1]        int64    tokens in the dashboard corpus (meta.json)

L runs over the run's dashboard layers in order. Upload the table to
``neuron-dashboards/v2/<model>/neuron_act_range.safetensors`` (``upload`` sends it with
the run when it is in the run directory).

This was neuronpedia's ``build_act_range_from_records.py`` and ``validate_act_range.py``.
"""

from __future__ import annotations

import gzip
import json
import os
import random
import re
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from typing import Any

import numpy as np

from sae_dashboard.neuron_v2.constants import BUCKET, PREFIX
from sae_dashboard.neuron_v2.records import layer_ids_of

TABLE_NAME = "neuron_act_range.safetensors"
CHUNK = 128 * 2**20
NUM = rb"(null|NaN|[-+0-9.eE]+)"
STATS = re.compile(rb'"stats":\s*\{\s*"max":\s*' + NUM + rb',\s*"min":\s*' + NUM)
QUANTS = re.compile(rb'"quantiles":\s*\{\s*"q":\s*\[([^\]]*)\],\s*"v":\s*\[([^\]]*)\]')


class Records:
    """Byte ranges of a run's record files: a local run directory, or a model in R2."""

    def __init__(self, run: str | None = None, model: str | None = None) -> None:
        if (run is None) == (model is None):
            raise ValueError("give a run directory or an R2 model id")
        self.run, self.model = run, model
        self._client: Any = None

    def __getstate__(self) -> dict[str, Any]:
        # Worker processes make their own R2 client.
        return {**self.__dict__, "_client": None}

    def _get(
        self, name: str, start: int | None = None, end: int | None = None
    ) -> bytes:
        """Bytes [start, end) of a file under the run (or the model's R2 prefix)."""
        if self.run is not None:
            with open(os.path.join(self.run, name), "rb") as f:
                if start is None:
                    return f.read()
                f.seek(start)
                return f.read((end or 0) - start)
        if self._client is None:
            from sae_dashboard.neuron_v2.upload import r2

            self._client = r2()
        kw: dict[str, Any] = {}
        if start is not None:
            kw["Range"] = f"bytes={start}-{(end or 0) - 1}"
        obj = self._client.get_object(
            Bucket=BUCKET, Key=f"{PREFIX}/{self.model}/{name}", **kw
        )
        return obj["Body"].read()

    def meta(self) -> dict[str, Any]:
        """The served meta.json (meta_full.json in a run directory)."""
        name = "meta_full.json" if self.run is not None else "meta.json"
        return json.loads(self._get(name))

    def offsets(self, layer: int) -> np.ndarray:
        return np.frombuffer(self._get(f"neurons/layer_{layer:02d}.idx"), dtype="<u8")

    def chunk(self, layer: int, start: int, end: int) -> bytes:
        return self._get(f"neurons/layer_{layer:02d}.json.gz", start, end)

    def record(self, layer: int, n: int) -> dict[str, Any]:
        offs = self.offsets(layer)
        return json.loads(
            gzip.decompress(self.chunk(layer, int(offs[n]), int(offs[n + 1])))
        )


def _num(b: bytes) -> float:
    """A JSON number, with null/NaN as NaN."""
    b = b.strip()
    return float("nan") if b in (b"null", b"NaN") else float(b)


def layer_stats(
    records: Records, layer: int
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(layer, max, min, levels, quantiles) from every record of one layer."""
    offs = records.offsets(layer)
    n = len(offs) - 1
    hi = np.full(n, np.nan, dtype=np.float32)
    lo = np.full(n, np.nan, dtype=np.float32)
    quants: np.ndarray | None = None
    levels: np.ndarray | None = None
    i = 0
    while i < n:
        j = max(int(np.searchsorted(offs, offs[i] + CHUNK, side="right")) - 1, i + 1)
        start, end = int(offs[i]), int(offs[j])
        buf = records.chunk(layer, start, end)
        for k in range(i, j):
            a, b = int(offs[k]) - start, int(offs[k + 1]) - start
            head = zlib.decompressobj(31).decompress(buf[a:b], 2048)
            ms, mq = STATS.search(head), QUANTS.search(head)
            if ms is None or mq is None:
                raise RuntimeError(
                    f"layer {layer} neuron {k}: no stats/quantiles in {head[:300]!r}"
                )
            hi[k], lo[k] = _num(ms.group(1)), _num(ms.group(2))
            q = [_num(x) for x in mq.group(1).split(b",")]
            v = [_num(x) for x in mq.group(2).split(b",")]
            if levels is None:
                levels = np.array(q, dtype=np.float64)
                quants = np.full((n, len(q)), np.nan, dtype=np.float32)
            elif len(q) != len(levels) or not np.allclose(q, levels):
                raise RuntimeError(
                    f"layer {layer} neuron {k}: quantile levels {q} differ from {levels.tolist()}"
                )
            assert quants is not None
            quants[k] = v
        i = j
    assert levels is not None and quants is not None, f"layer {layer} has no neurons"
    return layer, hi, lo, levels, quants


def _layer_stats(args: tuple[Records, int]) -> Any:
    return layer_stats(*args)


def build_table(records: Records, out_path: str, workers: int = 12) -> dict[str, Any]:
    """Write the table for every dashboard layer; returns its arrays."""
    from safetensors.numpy import save_file

    meta = records.meta()
    layers = layer_ids_of(meta)
    t0 = time.time()
    results: dict[int, Any] = {}
    jobs = [(records, li) for li in layers]
    if workers > 1:
        with ProcessPoolExecutor(min(workers, len(layers))) as pool:
            done = list(pool.map(_layer_stats, jobs))
    else:
        done = [_layer_stats(j) for j in jobs]
    for layer, hi, lo, levels, quants in done:
        results[layer] = (hi, lo, levels, quants)
        print(
            f"L{layer:02d} ({time.time() - t0:.0f}s): nan max {int(np.isnan(hi).sum())}, "
            f"nan quantiles {int(np.isnan(quants).sum())}",
            flush=True,
        )
    levels = results[layers[0]][2]
    for li in layers:
        if not np.allclose(results[li][2], levels):
            raise RuntimeError(f"layer {li} quantile levels differ")
    table = {
        "max": np.nan_to_num(np.stack([results[li][0] for li in layers]), nan=0.0),
        "min": np.nan_to_num(np.stack([results[li][1] for li in layers]), nan=0.0),
        "quantile_levels": levels,
        "quantiles": np.nan_to_num(
            np.stack([results[li][3] for li in layers]), nan=0.0
        ),
        "n_tokens": np.array([meta["n_tokens"]], dtype=np.int64),
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    save_file(table, out_path)
    print(
        f"wrote {out_path}: max {table['max'].shape}, quantiles {table['quantiles'].shape}, "
        f"n_tokens {meta['n_tokens']}, {time.time() - t0:.0f}s",
        flush=True,
    )
    return table


def check_table(
    table_path: str, records: Records, n: int = 60, seed: int = 0
) -> list[tuple[int, int, float, float, float, float]]:
    """Compare the table with ``n`` random records; returns the mismatches."""
    from safetensors.numpy import load_file

    t = load_file(table_path)
    layers = layer_ids_of(records.meta())
    if t["max"].shape[0] != len(layers):
        raise RuntimeError(
            f"the table has {t['max'].shape[0]} layers, the run {len(layers)}"
        )
    d = t["max"].shape[1]
    rng = random.Random(seed)
    picks = [(rng.randrange(len(layers)), rng.randrange(d)) for _ in range(n)]

    def stats(pick: tuple[int, int]) -> tuple[float, float]:
        rec = records.record(layers[pick[0]], pick[1])
        return rec["stats"]["max"], rec["stats"]["min"]

    with ThreadPoolExecutor(16) as pool:
        got = list(pool.map(stats, picks))
    bad = []
    for (row, idx), (mx, mn) in zip(picks, got):
        tm, tn = float(t["max"][row, idx]), float(t["min"][row, idx])
        if abs(tm - mx) > 1e-3 * max(1.0, abs(mx)) or abs(tn - mn) > 1e-3 * max(
            1.0, abs(mn)
        ):
            bad.append((layers[row], idx, tm, mx, tn, mn))
    print(f"{n - len(bad)}/{n} neurons match their records' stats.max and stats.min")
    for b in bad[:10]:
        print("  mismatch L%d/%d table max %.4g record %.4g | min %.4g record %.4g" % b)
    return bad
