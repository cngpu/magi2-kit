"""Torch-free block-size specification and validation shared by BSA kernels and CLI config."""

from __future__ import annotations

from typing import Sequence, Tuple, Union

SUPPORTED_BLOCK_SIZES: Tuple[Tuple[int, int], ...] = ((64, 64), (128, 128), (128, 64))


def validate_block_size(block_size: Union[int, Sequence[int]]) -> Tuple[int, int]:
    """Validate and normalize a BSA ``block_size`` into ``(block_m, block_n)``."""
    if isinstance(block_size, int) and not isinstance(block_size, bool):
        bm, bn = int(block_size), int(block_size)
    elif (
        isinstance(block_size, Sequence)
        and not isinstance(block_size, (str, bytes))
        and len(block_size) == 2
        and not any(isinstance(v, bool) for v in block_size)
    ):
        bm, bn = int(block_size[0]), int(block_size[1])
    else:
        raise ValueError(f"invalid block_size {block_size!r}")
    if (bm, bn) not in SUPPORTED_BLOCK_SIZES:
        raise ValueError(
            f"Unsupported block_size={(bm, bn)}; supported: (64, 64), (128, 128), (128, 64)"
        )
    return bm, bn


parse_block_size = validate_block_size

__all__ = ["SUPPORTED_BLOCK_SIZES", "parse_block_size", "validate_block_size"]
