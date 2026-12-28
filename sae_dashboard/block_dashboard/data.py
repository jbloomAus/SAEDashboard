"""
The block dashboard's data, and reading and writing it as a static site.

A saved dashboard is a directory that any static file server can serve::

    index.html, block_dashboard.js, block_dashboard.css   the viewer (no build step)
    data/manifest.json        model, BSF, dataset, settings, and the list of blocks with
                              summary statistics and where each block's data is stored
    data/vocab.json[.gz]      {"size": d_vocab, "ids": [...], "strings": [...]} for the
                              tokens that appear anywhere in the dashboard
    data/blocks/<id>.bin[.gz] the blocks' data, one binary container per block (see
                              binary_format.py); several containers per file with
                              blocks_per_file > 1. The manifest gives each block's file,
                              offset and length (in the gunzipped file).
"""

import gzip as gzip_lib
import json
import shutil
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any, Optional

import numpy as np

from sae_dashboard.block_dashboard.binary_format import (
    decode_container,
    encode_container,
    maybe_gunzip,
)
from sae_dashboard.block_dashboard.config import validate_views

MANIFEST_FORMAT = "sae-dashboard-bsf-blocks"
MANIFEST_VERSION = 1
STATIC_FILES = ("index.html", "block_dashboard.js", "block_dashboard.css")

# Point flags
FLAG_TOP = 1  # one of the block's top-k firings
FLAG_SAMPLE = 2  # in the block's uniform random sample of firings


@dataclass
class BlockData:
    """
    Everything the dashboard stores for one block. ``n`` is the number of stored points,
    ``B`` the block size. Points are ordered with the ``n_top`` top firings first (largest
    activation first), then the rest of the uniform sample.

    Coordinates: a point's decoder contribution ``c = z @ W_dec[block]`` is written in an
    orthonormal basis ``Q`` of the block's decoder span (``W_dec[block].T = Q @ R``), then
    centred on the mean of the uniform sample and rotated onto its principal axes. So
    ``coords[i] + center`` are the coordinates of ``c`` along the principal axes, and
    ``Q @ components[k]`` is principal axis ``k`` as a unit vector in the BSF's input space.
    Distances between points equal distances between their contributions.
    """

    block: int
    n_fire: int
    n_tokens: int
    act_sum: float
    seq: np.ndarray  # (n,) int64, row of the dashboard's tokens
    pos: np.ndarray  # (n,) int64, position in the row
    act: np.ndarray  # (n,) float32, norm of the decoder contribution
    coords: np.ndarray  # (n, B) float32
    flags: np.ndarray  # (n,) uint8, FLAG_TOP | FLAG_SAMPLE
    ctx_tokens: np.ndarray  # (n, 2 * context_half + 1) int64, -1 outside the sequence
    ctx_act: np.ndarray  # (n, 2 * context_half + 1) float32, NaN = ignored / outside
    top_ctx_tokens: np.ndarray  # (n_top, 2 * top_context_half + 1) int64
    top_ctx_act: np.ndarray  # (n_top, 2 * top_context_half + 1) float32
    center: np.ndarray  # (B,) float32
    components: np.ndarray  # (B, B) float32, rows = principal axes in the Q basis
    explained_variance: np.ndarray  # (B,) float32
    hist_edges: np.ndarray  # (n_bins + 1,) float32
    hist_counts: np.ndarray  # (n_bins,) int64
    logits: dict[str, Any] = field(default_factory=dict)
    views: list[dict[str, Any]] = field(
        default_factory=list
    )  # BlockDashboardConfig.views

    @property
    def n_top(self) -> int:
        return int(self.top_ctx_tokens.shape[0])

    @property
    def firing_rate(self) -> float:
        return self.n_fire / max(self.n_tokens, 1)

    @property
    def act_max(self) -> float:
        return float(self.act.max()) if len(self.act) else 0.0

    @property
    def act_mean(self) -> float:
        return self.act_sum / max(self.n_fire, 1)

    @property
    def explained_variance_ratio(self) -> np.ndarray:
        total = float(self.explained_variance.sum())
        if total <= 0:
            return np.zeros_like(self.explained_variance)
        return self.explained_variance / total

    def summary(self) -> dict[str, Any]:
        """Per-block statistics for the manifest."""
        return {
            "id": self.block,
            "n_fire": self.n_fire,
            "firing_rate": self.firing_rate,
            "act_max": self.act_max,
            "act_mean": self.act_mean,
            "n_points": int(len(self.act)),
            "n_top": self.n_top,
            "pc1_var": float(self.explained_variance_ratio[0]) if self.n_fire else 0.0,
        }

    def to_container(self, coord_dtype: str, token_dtype: str, pos_dtype: str) -> bytes:
        f = np.float16 if coord_dtype == "float16" else np.float32
        header = {
            **self.summary(),
            "n_tokens": self.n_tokens,
            "act_sum": self.act_sum,
            "block_size": int(self.coords.shape[1]),
            "center": _floats(self.center),
            "components": [_floats(row) for row in self.components],
            "explained_variance": _floats(self.explained_variance),
            "explained_variance_ratio": _floats(self.explained_variance_ratio),
            "hist": {
                "edges": _floats(self.hist_edges),
                "counts": [int(c) for c in self.hist_counts],
            },
            "logits": self.logits,
        }
        if self.views:
            header["views"] = validate_views(self.views, int(self.coords.shape[1]))
        arrays = {
            "seq": self.seq.astype(np.uint32),
            "pos": self.pos.astype(pos_dtype),
            "act": self.act.astype(np.float32),
            "coords": self.coords.astype(f),
            "flags": self.flags.astype(np.uint8),
            "ctx_tokens": _encode_tokens(self.ctx_tokens, token_dtype),
            "ctx_act": self.ctx_act.astype(f),
            "top_ctx_tokens": _encode_tokens(self.top_ctx_tokens, token_dtype),
            "top_ctx_act": self.top_ctx_act.astype(f),
        }
        return encode_container(header, arrays)

    @classmethod
    def from_container(cls, data: bytes, offset: int = 0) -> "BlockData":
        header, arrays = decode_container(data, offset)
        return cls(
            block=int(header["id"]),
            n_fire=int(header["n_fire"]),
            n_tokens=int(header["n_tokens"]),
            act_sum=float(header["act_sum"]),
            seq=arrays["seq"].astype(np.int64),
            pos=arrays["pos"].astype(np.int64),
            act=arrays["act"].astype(np.float32),
            coords=arrays["coords"].astype(np.float32),
            flags=arrays["flags"],
            ctx_tokens=_decode_tokens(arrays["ctx_tokens"]),
            ctx_act=arrays["ctx_act"].astype(np.float32),
            top_ctx_tokens=_decode_tokens(arrays["top_ctx_tokens"]),
            top_ctx_act=arrays["top_ctx_act"].astype(np.float32),
            center=np.array(header["center"], dtype=np.float32),
            components=np.array(header["components"], dtype=np.float32),
            explained_variance=np.array(header["explained_variance"], dtype=np.float32),
            hist_edges=np.array(header["hist"]["edges"], dtype=np.float32),
            hist_counts=np.array(header["hist"]["counts"], dtype=np.int64),
            logits=header["logits"],
            views=header.get("views", []),
        )


@dataclass
class BlockDashboardData:
    """
    A block dashboard: global information (``info``: model, hook point, BSF shape, dataset,
    settings, ...), the strings of the tokens it uses, and each block's data.
    """

    info: dict[str, Any]
    vocab: dict[int, str]
    blocks: dict[int, BlockData]

    def save(
        self,
        output_dir: str | Path,
        blocks_per_file: Optional[int] = None,
        gzip: Optional[bool] = None,
    ) -> Path:
        """
        Writes the dashboard as a static site to ``output_dir``: open it through any static
        file server, e.g. ``python -m http.server -d output_dir``. ``blocks_per_file`` and
        ``gzip`` default to the settings the dashboard was made with.
        """
        cfg = self.info.get("config", {})
        if blocks_per_file is None:
            blocks_per_file = int(cfg.get("blocks_per_file", 1))
        if gzip is None:
            gzip = bool(cfg.get("gzip", True))
        out = Path(output_dir)
        data_dir = out / "data"
        blocks_dir = data_dir / "blocks"
        if blocks_dir.exists():
            shutil.rmtree(blocks_dir)
        blocks_dir.mkdir(parents=True)
        static = resources.files("sae_dashboard.block_dashboard") / "static"
        for name in STATIC_FILES:
            (out / name).write_bytes((static / name).read_bytes())

        suffix = ".gz" if gzip else ""
        coord_dtype = str(cfg.get("coord_dtype", "float16"))
        d_vocab = int(self.info["d_vocab"])
        token_dtype = "u2" if d_vocab < 2**16 - 1 else "u4"
        pos_dtype = "u2" if int(self.info["seq_len"]) <= 2**16 else "u4"
        order = [int(b) for b in self.info.get("block_order", sorted(self.blocks))]
        summaries: list[dict[str, Any]] = []
        for start in range(0, len(order), blocks_per_file):
            ids = order[start : start + blocks_per_file]
            name = f"blocks/{ids[0]}.bin{suffix}"
            parts: list[bytes] = []
            offset = 0
            for g in ids:
                blob = self.blocks[g].to_container(coord_dtype, token_dtype, pos_dtype)
                summaries.append(
                    {
                        **self.blocks[g].summary(),
                        "file": name,
                        "offset": offset,
                        "length": len(blob),
                    }
                )
                parts.append(blob)
                offset += len(blob)
            _write(data_dir / name, b"".join(parts), gzip)

        ids_sorted = sorted(self.vocab)
        vocab_json = {
            "size": d_vocab,
            "ids": ids_sorted,
            "strings": [self.vocab[i] for i in ids_sorted],
        }
        vocab_name = f"vocab.json{suffix}"
        _write(data_dir / vocab_name, _json_bytes(vocab_json), gzip)
        manifest = {
            "format": MANIFEST_FORMAT,
            "format_version": MANIFEST_VERSION,
            **self.info,
            "files": {"vocab": vocab_name},
            "blocks": summaries,
        }
        (data_dir / "manifest.json").write_bytes(_json_bytes(manifest, indent=1))
        return out

    @classmethod
    def load(cls, output_dir: str | Path) -> "BlockDashboardData":
        """Reads a dashboard saved with ``save``."""
        data_dir = Path(output_dir) / "data"
        manifest = json.loads((data_dir / "manifest.json").read_text())
        if manifest.get("format") != MANIFEST_FORMAT:
            raise ValueError(f"{data_dir} does not hold a block dashboard")
        if int(manifest["format_version"]) > MANIFEST_VERSION:
            raise ValueError("the dashboard was written by a newer version")
        vocab_raw = json.loads(
            maybe_gunzip((data_dir / manifest["files"]["vocab"]).read_bytes())
        )
        vocab = dict(zip(vocab_raw["ids"], vocab_raw["strings"]))
        files: dict[str, bytes] = {}
        blocks: dict[int, BlockData] = {}
        for entry in manifest["blocks"]:
            if entry["file"] not in files:
                files[entry["file"]] = maybe_gunzip(
                    (data_dir / entry["file"]).read_bytes()
                )
            block = BlockData.from_container(files[entry["file"]], entry["offset"])
            blocks[block.block] = block
        info = {
            k: v
            for k, v in manifest.items()
            if k not in ("format", "format_version", "files", "blocks")
        }
        return cls(info=info, vocab=vocab, blocks=blocks)


def _floats(x: np.ndarray) -> list[float]:
    return [float(v) for v in np.asarray(x, dtype=np.float64).ravel()]


def _encode_tokens(tokens: np.ndarray, dtype: str) -> np.ndarray:
    """Token ids as unsigned ints, with the dtype's largest value standing for "none"."""
    np_dtype = np.uint16 if dtype == "u2" else np.uint32
    pad = np.iinfo(np_dtype).max
    return np.where(tokens < 0, pad, tokens).astype(np_dtype)


def _decode_tokens(tokens: np.ndarray) -> np.ndarray:
    pad = np.iinfo(tokens.dtype).max
    out = tokens.astype(np.int64)
    out[tokens == pad] = -1
    return out


def _json_bytes(obj: Any, indent: Optional[int] = None) -> bytes:
    sep = (",", ":") if indent is None else None
    return json.dumps(
        obj, indent=indent, separators=sep, ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def _write(path: Path, data: bytes, gzip: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if gzip:
        data = gzip_lib.compress(data, compresslevel=9, mtime=0)
    path.write_bytes(data)
