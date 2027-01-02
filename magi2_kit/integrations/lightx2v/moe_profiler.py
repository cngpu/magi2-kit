"""Lightweight opt-in MoE stage profiler and padding analyzer.

Disabled by default (zero overhead on the hot path). Enable via CLI
``--profile-moe <path.json>`` or environment variable ``MAGI2_PROFILE_MOE``.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch

from ...checkpoint.manifest import atomic_text

STAGES = ("route", "layout", "gather_w13", "w13_gemm", "swiglu_w2", "w2_gemm", "combine")
_FALSY = {"", "0", "false", "no", "off"}
_TRUTHY = {"1", "true", "yes", "on"}


def _sync(device) -> None:
    if device is None:
        return
    dev = torch.device(device)
    if dev.type == "cpu":
        return
    mod = torch.get_device_module(dev)
    if hasattr(mod, "synchronize"):
        mod.synchronize(dev)


def env_profile_path() -> Path | None:
    """Resolve output path from ``MAGI2_PROFILE_MOE`` if set, else None."""
    raw = os.environ.get("MAGI2_PROFILE_MOE")
    if raw is None:
        return None
    val = raw.strip()
    if val.lower() in _FALSY:
        return None
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if val.lower() in _TRUTHY:
        name = f"moe_profile_rank{rank}.json" if world > 1 else "moe_profile.json"
        return Path(name)
    path = Path(val)
    if world > 1:
        suffix = path.suffix or ".json"
        return path.with_name(f"{path.stem}.rank{rank}{suffix}")
    return path


class MoeProfiler:
    """Per-rank accumulator for MoE chunking, padding ratios, and stage timings."""

    def __init__(self) -> None:
        self.calls: int = 0
        self.num_chunks: int = 0
        self.head_groups: set[int] = set()
        self.token_chunks: set[int] = set()
        self.m_real: int = 0
        self.m_pad_w13: int = 0
        self.m_pad_w2: int = 0
        self.stages_ms: dict[str, float] = dict.fromkeys(STAGES, 0.0)
        self.stage_calls: dict[str, int] = dict.fromkeys(STAGES, 0)
        self.formats: dict[str, dict[str, object]] = {}
        self._current_fmt: str | None = None

    def begin(self, device=None) -> float:
        _sync(device)
        return time.perf_counter()

    def end(self, stage: str, start: float, device=None) -> None:
        _sync(device)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        self.stages_ms[stage] = self.stages_ms.get(stage, 0.0) + elapsed_ms
        self.stage_calls[stage] = self.stage_calls.get(stage, 0) + 1

    def record_call(
        self,
        *,
        layer_index: int,
        num_tokens: int,
        num_heads: int,
        head_group: int,
        token_chunk: int,
        num_chunks: int,
        up_kind: str,
        down_kind: str,
    ) -> None:
        del layer_index, num_tokens, num_heads
        self.calls += 1
        self.num_chunks += num_chunks
        self.head_groups.add(head_group)
        self.token_chunks.add(token_chunk)
        fmt = f"{up_kind}/{down_kind}"
        self._current_fmt = fmt
        entry = self.formats.setdefault(
            fmt,
            {
                "calls": 0,
                "num_chunks": 0,
                "head_group": head_group,
                "token_chunk": token_chunk,
                "m_real": 0,
                "m_pad_w13": 0,
                "m_pad_w2": 0,
            },
        )
        entry["calls"] = int(entry["calls"]) + 1
        entry["num_chunks"] = int(entry["num_chunks"]) + num_chunks
        entry["head_group"] = head_group
        entry["token_chunk"] = token_chunk

    def record_rows(self, m_real: int, m_pad_w13: int, m_pad_w2: int) -> None:
        self.m_real += m_real
        self.m_pad_w13 += m_pad_w13
        self.m_pad_w2 += m_pad_w2
        if self._current_fmt is not None and self._current_fmt in self.formats:
            entry = self.formats[self._current_fmt]
            entry["m_real"] = int(entry["m_real"]) + m_real
            entry["m_pad_w13"] = int(entry["m_pad_w13"]) + m_pad_w13
            entry["m_pad_w2"] = int(entry["m_pad_w2"]) + m_pad_w2

    def summary(self, rank: int = 0) -> dict[str, object]:
        m_pad = (self.m_pad_w13 + self.m_pad_w2) // 2
        pad_ratio = (m_pad / self.m_real) if self.m_real else 0.0
        pad_ratio_w13 = (self.m_pad_w13 / self.m_real) if self.m_real else 0.0
        pad_ratio_w2 = (self.m_pad_w2 / self.m_real) if self.m_real else 0.0
        formats = {}
        for fmt, entry in sorted(self.formats.items()):
            f_real = int(entry["m_real"])
            f_pad_w13 = int(entry["m_pad_w13"])
            f_pad_w2 = int(entry["m_pad_w2"])
            f_pad = (f_pad_w13 + f_pad_w2) // 2
            formats[fmt] = {
                "calls": int(entry["calls"]),
                "num_chunks": int(entry["num_chunks"]),
                "head_group": int(entry["head_group"]),
                "token_chunk": int(entry["token_chunk"]),
                "m_real": f_real,
                "m_pad": f_pad,
                "m_pad_w13": f_pad_w13,
                "m_pad_w2": f_pad_w2,
                "pad_ratio": (f_pad / f_real) if f_real else 0.0,
            }
        total_ms = sum(self.stages_ms.values())
        return {
            "rank": rank,
            "calls": self.calls,
            "num_chunks": self.num_chunks,
            "head_group": min(self.head_groups) if self.head_groups else 0,
            "head_groups": sorted(self.head_groups),
            "token_chunk": max(self.token_chunks) if self.token_chunks else 0,
            "m_real": self.m_real,
            "m_pad": m_pad,
            "m_pad_w13": self.m_pad_w13,
            "m_pad_w2": self.m_pad_w2,
            "pad_ratio": pad_ratio,
            "pad_ratio_w13": pad_ratio_w13,
            "pad_ratio_w2": pad_ratio_w2,
            "total_ms": total_ms,
            "stages_ms": {k: self.stages_ms.get(k, 0.0) for k in STAGES},
            "stage_calls": {k: self.stage_calls.get(k, 0) for k in STAGES},
            "formats": formats,
        }

    def save_rank(self, root: str | Path, rank: int) -> Path:
        path = Path(root) / f"moe-profile-{rank}.json"
        atomic_text(path, json.dumps(self.summary(rank), indent=2, allow_nan=False) + "\n")
        return path

    def save_single(self, output: str | Path, rank: int = 0) -> Path:
        report = _aggregate_reports([self.summary(rank)])
        path = Path(output)
        atomic_text(path, json.dumps(report, indent=2, allow_nan=False) + "\n")
        return path


def _aggregate_reports(ranks: list[dict[str, object]]) -> dict[str, object]:
    world = len(ranks)
    m_real = sum(int(r["m_real"]) for r in ranks)
    m_pad_w13 = sum(int(r["m_pad_w13"]) for r in ranks)
    m_pad_w2 = sum(int(r["m_pad_w2"]) for r in ranks)
    m_pad = (m_pad_w13 + m_pad_w2) // 2
    totals = [float(r["total_ms"]) for r in ranks]
    stages_mean = {
        stage: (sum(float(r["stages_ms"][stage]) for r in ranks) / world) if world else 0.0
        for stage in STAGES
    }
    stages_max = {
        stage: max((float(r["stages_ms"][stage]) for r in ranks), default=0.0) for stage in STAGES
    }
    head_groups = sorted({hg for r in ranks for hg in r.get("head_groups", [])})
    return {
        "world_size": world,
        "ranks": ranks,
        "aggregate": {
            "calls": sum(int(r["calls"]) for r in ranks),
            "num_chunks": sum(int(r["num_chunks"]) for r in ranks),
            "head_group": min(head_groups) if head_groups else 0,
            "m_real": m_real,
            "m_pad": m_pad,
            "m_pad_w13": m_pad_w13,
            "m_pad_w2": m_pad_w2,
            "pad_ratio": (m_pad / m_real) if m_real else 0.0,
            "pad_ratio_w13": (m_pad_w13 / m_real) if m_real else 0.0,
            "pad_ratio_w2": (m_pad_w2 / m_real) if m_real else 0.0,
            "total_ms_mean": (sum(totals) / world) if world else 0.0,
            "total_ms_max": max(totals, default=0.0),
            "stages_ms_mean": stages_mean,
            "stages_ms_max": stages_max,
        },
    }


def merge_profiles(root: str | Path, world: int, output: str | Path) -> dict[str, object]:
    """Merge per-rank MoE profiler JSON files into a single report."""
    ranks = []
    for rank in range(world):
        part = Path(root) / f"moe-profile-{rank}.json"
        if not part.is_file():
            raise ValueError(f"missing MoE profile for rank {rank}")
        ranks.append(json.loads(part.read_text()))
    report = _aggregate_reports(ranks)
    atomic_text(output, json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
