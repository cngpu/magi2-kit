"""Stream safetensors in physical order, retiring mappings as we go."""

import json
import struct
from collections.abc import Iterator
from math import prod
from pathlib import Path

import torch

TensorSpec = tuple[torch.dtype, tuple[int, ...]]
MAX_TILE_BYTES = 128 * 1024**2
MAX_EXPERTS = 64

DTYPES = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "F64": torch.float64,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}
for code, attr in {
    "U16": "uint16",
    "U32": "uint32",
    "U64": "uint64",
    "F8_E4M3": "float8_e4m3fn",
    "F8_E5M2": "float8_e5m2",
    "F8_E4M3FNUZ": "float8_e4m3fnuz",
    "F8_E5M2FNUZ": "float8_e5m2fnuz",
}.items():
    if hasattr(torch, attr):
        DTYPES[code] = getattr(torch, attr)


def _layout(path: Path) -> tuple[int, list[tuple[str, torch.dtype, tuple[int, ...], int, int]]]:
    """Parse safetensors JSON header without mmap-ing the full tensor payload."""
    with Path(path).open("rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"{path}: truncated safetensors header length")
        header_len = struct.unpack("<Q", raw_len)[0]
        raw_hdr = f.read(header_len)
        if len(raw_hdr) != header_len:
            raise ValueError(f"{path}: truncated safetensors header")
    meta = json.loads(raw_hdr)
    entries = []
    for name, info in meta.items():
        if name == "__metadata__":
            continue
        code = info["dtype"]
        if code not in DTYPES:
            raise ValueError(f"{name}: unsupported safetensors dtype {code}")
        shape = tuple(int(d) for d in info["shape"])
        start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        entries.append((start, name, DTYPES[code], shape, end))
    entries.sort(key=lambda item: item[0])
    return 8 + header_len, [(n, dt, sh, st, en) for st, n, dt, sh, en in entries]


def header(path: Path) -> dict[str, TensorSpec]:
    """Return tensor dtypes and shapes in data-offset order, reading only the header."""
    _, entries = _layout(path)
    return {name: (dtype, shape) for name, dtype, shape, _, _ in entries}


def iter_tiles(
    path: Path, tile_experts: int = 32, *, include=None
) -> Iterator[tuple[str, int, torch.Tensor]]:
    """Yield (name, axis-0 start, CPU tensor). Consume each view before advancing.

    Reads only the requested slice per tile using bounded host buffers so shards
    larger than host RAM (e.g. 24 GiB MoE shards on 16 GiB nodes) stream safely.
    """
    if not isinstance(tile_experts, int) or tile_experts < 1:
        raise ValueError("tile_experts must be a positive integer")

    data_base, entries = _layout(path)
    with Path(path).open("rb") as f:
        for name, dtype, shape, data_start, _ in entries:
            if include is not None and name not in include:
                continue
            rows = shape[0] if shape else 1
            if not rows:
                continue
            row_bytes = prod(shape[1:]) * dtype.itemsize
            if row_bytes > MAX_TILE_BYTES:
                raise ValueError(f"{name}: one axis-0 row exceeds 128 MiB")
            step = min(tile_experts, MAX_EXPERTS)
            if tile_experts >= 32 and len(shape) < 3:
                step = 8192 if len(shape) == 2 else rows
            step = min(step, MAX_TILE_BYTES // max(1, row_bytes))

            for start in range(0, rows, step):
                stop = min(start + step, rows)
                tile_shape = (stop - start, *shape[1:]) if shape else ()
                size = (stop - start) * row_bytes
                if size == 0:
                    yield name, start, torch.empty(tile_shape, dtype=dtype)
                    continue
                buf = bytearray(size)
                f.seek(data_base + data_start + start * row_bytes)
                nread = f.readinto(buf)
                if nread != size:
                    raise ValueError(f"{name}: unexpected EOF ({nread} != {size})")
                yield name, start, torch.frombuffer(buf, dtype=dtype).view(tile_shape)
