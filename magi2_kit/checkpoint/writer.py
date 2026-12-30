"""Write safetensors tiles directly to their final byte offsets."""

import hashlib
import json
import os
import struct
from math import prod
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from .reader import DTYPES, MAX_TILE_BYTES, TensorSpec

_CODES = {dtype: code for code, dtype in DTYPES.items()}


class ShardWriter:
    """Publish a complete shard on normal exit. Each tensor advances independently."""

    def __init__(self, path: Path, specs: dict[str, TensorSpec]):
        self.path = Path(path)
        self.sha256: str | None = None
        self._file = None
        self._specs = {}
        self._offsets = {}
        self._next = dict.fromkeys(specs, 0)
        header = {}
        offset = 0
        for name, (dtype, shape) in specs.items():
            if not isinstance(name, str) or name == "__metadata__":
                raise ValueError(f"invalid tensor name {name!r}")
            if dtype not in _CODES:
                raise ValueError(f"{name}: unsupported dtype {dtype}")
            shape = tuple(shape)
            if any(type(d) is not int or d < 0 for d in shape):
                raise ValueError(f"{name}: invalid shape {shape}")
            self._specs[name] = dtype, shape
            self._offsets[name] = offset
            end = offset + prod(shape) * dtype.itemsize
            header[name] = {"dtype": _CODES[dtype], "shape": shape, "data_offsets": [offset, end]}
            offset = end

        data = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode()
        data += b" " * (-len(data) % 8)
        self._header = struct.pack("<Q", len(data)) + data
        self._hash = hashlib.sha256(self._header)
        self._hashed = len(self._header)

    def __enter__(self):
        if self._file is not None:
            raise RuntimeError("cannot reuse a shard writer")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = NamedTemporaryFile(
            dir=self.path.parent, prefix=".magi2-", suffix=".tmp", delete=False
        )
        return self

    def write(self, name: str, start: int, tensor: torch.Tensor) -> None:
        """Write consecutive rows of one tensor, or a scalar at start=0."""
        if self._file is None or self._file.closed:
            raise RuntimeError("shard writer is closed")
        dtype, shape = self._specs[name]
        if not isinstance(start, int) or start != self._next[name]:
            raise ValueError(f"{name}: expected start {self._next[name]}, got {start}")
        if tensor.device.type != "cpu" or tensor.dtype != dtype:
            raise ValueError(f"{name}: expected a CPU tensor with dtype {dtype}")
        if tensor.ndim != len(shape) or tensor.shape[1:] != shape[1:]:
            raise ValueError(f"{name}: incompatible tile shape {tuple(tensor.shape)} for {shape}")
        rows = tensor.shape[0] if shape else 1
        if start + rows > (shape[0] if shape else 1):
            raise ValueError(f"{name}: tile exceeds tensor bounds")
        if tensor.nbytes > MAX_TILE_BYTES:
            raise ValueError(f"{name}: tile exceeds 128 MiB")

        offset = len(self._header) + self._offsets[name] + start * prod(shape[1:]) * dtype.itemsize
        # A byte view preserves BF16/FP8 bit patterns without NumPy dtype conversions.
        flat = tensor.detach().resolve_neg().contiguous().squeeze().reshape(-1)
        data = memoryview(flat.view(torch.uint8).numpy())
        self._file.seek(offset)
        self._file.write(data)
        if offset == self._hashed:
            self._hash.update(data)
            self._hashed += len(data)
        self._next[name] += rows

    def __exit__(self, exc_type, exc, tb):
        tmp = Path(self._file.name)
        try:
            with self._file as f:
                if exc_type is not None:
                    return
                for name, (_, shape) in self._specs.items():
                    if self._next[name] != (shape[0] if shape else 1):
                        raise ValueError(f"{name}: incomplete tensor at row {self._next[name]}")
                f.seek(0)
                f.write(self._header)
                f.flush()
                os.fsync(f.fileno())
                # Interleaving can leave a suffix outside the in-order hash.
                # Read only that suffix from our private output file.
                f.seek(self._hashed)
                while chunk := f.read(1024**2):
                    self._hash.update(chunk)
            tmp.replace(self.path)
            self.sha256 = self._hash.hexdigest()
        finally:
            tmp.unlink(missing_ok=True)
