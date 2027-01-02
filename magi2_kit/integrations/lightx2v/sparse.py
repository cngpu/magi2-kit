"""Torch-free configuration and step-schedule helpers for MP31 Block-Sparse Attention."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple, Union

SPARSE_MODES = ("off", "bsa", "bsa-full")
_MODE_ALIASES = {
    "off": "off",
    "none": "off",
    "bsa": "bsa",
    "topk": "bsa",
    "bsa-full": "bsa-full",
    "full": "bsa-full",
}
_SUPPORTED_BLOCK_SIZES = ((64, 64), (128, 128), (128, 64))
DEFAULT_MAX_SCORE_CHUNK_BYTES = 64 * 1024 * 1024


def normalize_sparse_mode(mode: Optional[str]) -> str:
    if mode is None:
        return "off"
    key = str(mode).strip().lower()
    if key not in _MODE_ALIASES:
        raise ValueError(f"unsupported sparse attention mode {mode!r}; expected one of {SPARSE_MODES}")
    return _MODE_ALIASES[key]


def parse_block_size(block_size: Union[int, Sequence[int]]) -> Tuple[int, int]:
    if isinstance(block_size, int):
        bm, bn = block_size, block_size
    elif isinstance(block_size, Sequence) and len(block_size) == 2:
        bm, bn = int(block_size[0]), int(block_size[1])
    else:
        raise ValueError(f"invalid block_size {block_size!r}")
    if (bm, bn) not in _SUPPORTED_BLOCK_SIZES:
        raise ValueError(
            f"Unsupported block_size={(bm, bn)}; supported: (64, 64), (128, 128), (128, 64)"
        )
    return bm, bn


def parse_dense_steps(spec: Union[str, Sequence[int], None]) -> Tuple[int, int]:
    """Parse ``'first,last'`` or ``[first, last]`` dense boundary step counts."""
    if spec is None:
        return (2, 2)
    if isinstance(spec, str):
        parts = [p.strip() for p in spec.split(",") if p.strip() != ""]
        if len(parts) != 2:
            raise ValueError(
                f"--sparse-dense-steps must be 'first,last' (two non-negative ints), got {spec!r}"
            )
        try:
            first, last = int(parts[0]), int(parts[1])
        except ValueError as exc:
            raise ValueError(f"invalid --sparse-dense-steps {spec!r}") from exc
    elif isinstance(spec, Sequence) and len(spec) == 2:
        if any(isinstance(v, bool) or not isinstance(v, int) for v in spec):
            raise ValueError(f"sparse_dense_steps must contain two integers, got {spec!r}")
        first, last = int(spec[0]), int(spec[1])
    else:
        raise ValueError(f"invalid sparse_dense_steps {spec!r}; expected 'first,last' or [first, last]")
    if first < 0 or last < 0:
        raise ValueError(f"sparse_dense_steps must be non-negative, got {(first, last)}")
    return first, last


def effective_dense_steps(
    total_steps: int,
    dense_first: int,
    dense_last: int,
    *,
    auto_adapt_short: bool = True,
) -> Tuple[int, int]:
    """Compute effective boundary dense steps, adapting automatically when ``total_steps <= 6``."""
    first = max(0, int(dense_first))
    last = max(0, int(dense_last))
    if total_steps <= 0:
        return first, last
    if auto_adapt_short and total_steps <= 6:
        first = min(first, 1)
        last = min(last, 1)
    return first, last


@dataclass(frozen=True)
class SparseAttnConfig:
    mode: str = "off"
    keep_ratio: float = 0.25
    block_size: Tuple[int, int] = (128, 64)
    dense_first_steps: int = 2
    dense_last_steps: int = 2
    auto_adapt_short: bool = True
    local_window_blocks: int = 4
    protected_head_blocks: int = 4
    protected_tail_blocks: int = 4
    q_chunk_blocks: int = 256
    max_score_chunk_bytes: int = DEFAULT_MAX_SCORE_CHUNK_BYTES
    min_tokens_for_sparse: int = 512

    def __post_init__(self):
        norm = normalize_sparse_mode(self.mode)
        object.__setattr__(self, "mode", norm)
        bm, bn = parse_block_size(self.block_size)
        object.__setattr__(self, "block_size", (bm, bn))
        if not math.isfinite(self.keep_ratio) or not (0.0 < self.keep_ratio <= 1.0):
            raise ValueError(f"sparse_keep_ratio must be in (0, 1], got {self.keep_ratio!r}")
        if self.dense_first_steps < 0 or self.dense_last_steps < 0:
            raise ValueError("dense_first_steps and dense_last_steps must be non-negative")
        if self.local_window_blocks < 0 or self.protected_head_blocks < 0 or self.protected_tail_blocks < 0:
            raise ValueError("protection block counts must be non-negative")
        if self.q_chunk_blocks < 1:
            raise ValueError("q_chunk_blocks must be >= 1")
        if self.max_score_chunk_bytes < 1024:
            raise ValueError("max_score_chunk_bytes must be >= 1024")

    @property
    def enabled(self) -> bool:
        return self.mode != "off"

    @property
    def is_full(self) -> bool:
        return self.mode == "bsa-full"

    @property
    def is_topk(self) -> bool:
        return self.mode == "bsa"

    @classmethod
    def from_profile(cls, profile: dict) -> "SparseAttnConfig":
        mode = normalize_sparse_mode(profile.get("sparse_attn", "off"))
        keep_ratio = float(profile.get("sparse_keep_ratio", 0.25))
        first, last = parse_dense_steps(profile.get("sparse_dense_steps", (2, 2)))
        block_size = tuple(profile.get("sparse_block_size", (128, 64)))
        return cls(
            mode=mode,
            keep_ratio=keep_ratio,
            block_size=block_size,
            dense_first_steps=first,
            dense_last_steps=last,
            local_window_blocks=int(profile.get("sparse_local_window_blocks", 4)),
            protected_head_blocks=int(profile.get("sparse_protected_head_blocks", 4)),
            protected_tail_blocks=int(profile.get("sparse_protected_tail_blocks", 4)),
            q_chunk_blocks=int(profile.get("sparse_q_chunk_blocks", 256)),
        )
