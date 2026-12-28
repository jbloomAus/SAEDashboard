"""
The binary container used for the block dashboard's data files.

Most of a block's data is numbers (point coordinates, activations, token ids), and JSON
stores each float as ~8-20 characters of text that the browser then has to parse. The
container instead stores a small JSON header next to raw little-endian arrays, which the
viewer reads with typed arrays at no parse cost.

Layout of one container (all integers little-endian)::

    offset 0   b"BSFD"                magic
    offset 4   u32 version            FORMAT_VERSION
    offset 8   u32 header_len         length of the header in bytes
    offset 12  header                 UTF-8 JSON object
               zero padding           to a multiple of 8 bytes
               binary section         the arrays, each starting at a multiple of 8 bytes

The header holds an ``"arrays"`` entry, ``{name: {"dtype", "shape", "offset"}}``, where
``offset`` counts from the start of the binary section and ``dtype`` is one of
``u1 u2 u4 i1 i2 i4 f2 f4`` (no 64-bit types, since JavaScript has no plain typed arrays
for them). A container is always a multiple of 8 bytes long, so containers can be
concatenated into one file (a shard) and each one still starts 8-byte aligned. A file may
be gzipped; readers detect that from the gzip magic bytes.
"""

import gzip
import json
import struct
from typing import Any

import numpy as np

MAGIC = b"BSFD"
FORMAT_VERSION = 1
ALIGN = 8

_DTYPES: dict[str, np.dtype[Any]] = {
    "u1": np.dtype("<u1"),
    "u2": np.dtype("<u2"),
    "u4": np.dtype("<u4"),
    "i1": np.dtype("<i1"),
    "i2": np.dtype("<i2"),
    "i4": np.dtype("<i4"),
    "f2": np.dtype("<f2"),
    "f4": np.dtype("<f4"),
}
_GZIP_MAGIC = b"\x1f\x8b"


def _align(n: int) -> int:
    return (n + ALIGN - 1) // ALIGN * ALIGN


def _dtype_code(arr: np.ndarray) -> str:
    for code, dtype in _DTYPES.items():
        if arr.dtype.newbyteorder("<") == dtype:
            return code
    raise TypeError(
        f"unsupported dtype {arr.dtype}: use one of {', '.join(_DTYPES)} "
        "(no 64-bit types)"
    )


def encode_container(header: dict[str, Any], arrays: dict[str, np.ndarray]) -> bytes:
    """Encodes a JSON-serialisable header and named arrays into one container."""
    if "arrays" in header:
        raise ValueError('"arrays" is reserved in the header')
    directory: dict[str, dict[str, Any]] = {}
    blobs: list[bytes] = []
    offset = 0
    for name, arr in arrays.items():
        code = _dtype_code(arr)
        data = np.ascontiguousarray(arr, dtype=_DTYPES[code]).tobytes()
        directory[name] = {"dtype": code, "shape": list(arr.shape), "offset": offset}
        padded = _align(len(data))
        blobs.append(data + b"\0" * (padded - len(data)))
        offset += padded
    header_bytes = json.dumps(
        {**header, "arrays": directory}, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    prefix = MAGIC + struct.pack("<II", FORMAT_VERSION, len(header_bytes))
    head = prefix + header_bytes
    head += b"\0" * (_align(len(head)) - len(head))
    return head + b"".join(blobs)


def maybe_gunzip(data: bytes) -> bytes:
    """Returns ``data`` gunzipped if it starts with the gzip magic bytes."""
    return gzip.decompress(data) if data[:2] == _GZIP_MAGIC else data


def decode_container(
    data: bytes, offset: int = 0
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """
    Decodes the container starting at ``offset`` of (already gunzipped) ``data``.

    Returns the header (without its ``"arrays"`` directory) and the arrays, as numpy
    arrays in native dtypes (copies, so they don't keep ``data`` alive).
    """
    if data[offset : offset + 4] != MAGIC:
        raise ValueError("not a block dashboard container (bad magic)")
    version, header_len = struct.unpack_from("<II", data, offset + 4)
    if version > FORMAT_VERSION:
        raise ValueError(
            f"container version {version} is newer than this reader ({FORMAT_VERSION})"
        )
    header = json.loads(data[offset + 12 : offset + 12 + header_len].decode("utf-8"))
    start = offset + _align(12 + header_len)
    arrays: dict[str, np.ndarray] = {}
    for name, spec in header.pop("arrays").items():
        dtype = _DTYPES[spec["dtype"]]
        shape = tuple(spec["shape"])
        count = int(np.prod(shape)) if shape else 1
        arr = np.frombuffer(
            data, dtype=dtype, count=count, offset=start + spec["offset"]
        )
        arrays[name] = arr.reshape(shape).astype(dtype.newbyteorder("="))
    return header, arrays
