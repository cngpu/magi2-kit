"""Stream safetensors in physical order, retiring mappings as we go."""

from collections.abc import Iterator
from contextlib import ExitStack
from math import prod
from pathlib import Path

import torch
from safetensors import safe_open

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


def header(path: Path) -> dict[str, TensorSpec]:
    """Return tensor dtypes and shapes in data-offset order, reading only the header."""
    specs = {}
    with safe_open(path, framework="pt", backend="mmap") as source:
        for name in source.offset_keys():
            view = source.get_slice(name)
            code = view.get_dtype()
            if code not in DTYPES:
                raise ValueError(f"{name}: unsupported safetensors dtype {code}")
            specs[name] = DTYPES[code], tuple(view.get_shape())
    return specs


def iter_tiles(
    path: Path, tile_experts: int = 32, *, include=None
) -> Iterator[tuple[str, int, torch.Tensor]]:
    """Yield (name, axis-0 start, CPU view). Consume each view before advancing.

    At normal expert batch sizes (32 or more), vectors and matrices use
    larger batches. All ranks retain the same byte cap.
    """
    if not isinstance(tile_experts, int) or tile_experts < 1:
        raise ValueError("tile_experts must be a positive integer")

    # safetensors 0.8 pread reads the full tensor even for partial slices.
    # Limit the amount touched through any one mapping instead.
    with ExitStack() as mappings:
        source = None
        remaining = 0
        for name, (dtype, shape) in header(path).items():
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
                size = (stop - start) * row_bytes
                if source is None or size > remaining:
                    mappings.close()
                    source = mappings.enter_context(safe_open(path, framework="pt", backend="mmap"))
                    remaining = MAX_TILE_BYTES
                remaining -= size
                if shape:
                    yield name, start, source.get_slice(name)[start:stop]
                else:
                    yield name, 0, source.get_tensor(name)
