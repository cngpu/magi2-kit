"""Lightweight opt-in MoE stage profiler and padding analyzer.

Disabled by default (zero overhead on the hot path). Enable via CLI
``--profile-moe <path.json>``.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from contextlib import contextmanager, nullcontext
from pathlib import Path

from ...checkpoint.manifest import atomic_text

STAGES = ("route", "layout", "gather_w13", "w13_gemm", "swiglu_w2", "w2_gemm", "combine")
TIMING_MODE = "synchronized_stages"
_NULL_CTX = nullcontext()


def _sync(device) -> None:
    if device is None:
        return
    import torch

    dev = torch.device(device)
    if dev.type == "cpu":
        return
    mod = torch.get_device_module(dev)
    if hasattr(mod, "synchronize"):
        mod.synchronize(dev)


def stage_timer(profiler: MoeProfiler | None, name: str, device=None):
    """Return a zero-overhead no-op context when ``profiler is None``."""
    return _NULL_CTX if profiler is None else profiler.stage(name, device)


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
        self.stream_h2d_wait_ms: float = 0.0
        self.stream_layers_fetched: int = 0
        self._flush_callbacks: list[Callable[[], object]] = []

    def register_flush(self, callback: Callable[[], object]) -> None:
        if callback not in self._flush_callbacks:
            self._flush_callbacks.append(callback)

    def flush(self) -> None:
        for callback in list(self._flush_callbacks):
            callback()

    def record_stream_wait(self, wait_ms: float) -> None:
        self.stream_h2d_wait_ms += float(wait_ms)

    def record_stream_fetch(self, count: int = 1) -> None:
        self.stream_layers_fetched += int(count)

    def begin(self, device=None) -> float:
        _sync(device)
        return time.perf_counter()

    def end(self, stage: str, start: float, device=None) -> None:
        _sync(device)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        self.stages_ms[stage] = self.stages_ms.get(stage, 0.0) + elapsed_ms
        self.stage_calls[stage] = self.stage_calls.get(stage, 0) + 1

    @contextmanager
    def stage(self, name: str, device=None):
        t0 = self.begin(device)
        yield
        self.end(name, t0, device)

    def _format_entry(self, fmt: str) -> dict[str, object]:
        return self.formats.setdefault(
            fmt,
            {
                "calls": 0,
                "num_chunks": 0,
                "head_group": 0,
                "token_chunk": 0,
                "m_real": 0,
                "m_pad_w13": 0,
                "m_pad_w2": 0,
            },
        )

    def record_call(
        self,
        *,
        head_group: int,
        token_chunk: int,
        num_chunks: int,
        formats: Sequence[tuple[str, str]],
    ) -> None:
        self.calls += 1
        self.num_chunks += num_chunks
        self.head_groups.add(head_group)
        self.token_chunks.add(token_chunk)
        seen: set[str] = set()
        for up_kind, down_kind in formats:
            fmt = f"{up_kind}/{down_kind}"
            if fmt in seen:
                continue
            seen.add(fmt)
            entry = self._format_entry(fmt)
            entry["calls"] = int(entry["calls"]) + 1
            entry["num_chunks"] = int(entry["num_chunks"]) + num_chunks
            entry["head_group"] = head_group
            entry["token_chunk"] = token_chunk

    def record_rows(
        self,
        m_real: int,
        m_pad_w13: int,
        m_pad_w2: int,
        *,
        up_kind: str,
        down_kind: str,
    ) -> None:
        self.m_real += m_real
        self.m_pad_w13 += m_pad_w13
        self.m_pad_w2 += m_pad_w2
        entry = self._format_entry(f"{up_kind}/{down_kind}")
        entry["m_real"] = int(entry["m_real"]) + m_real
        entry["m_pad_w13"] = int(entry["m_pad_w13"]) + m_pad_w13
        entry["m_pad_w2"] = int(entry["m_pad_w2"]) + m_pad_w2

    def summary(self, rank: int = 0) -> dict[str, object]:
        self.flush()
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
        extra_stages = sorted(
            s for s in self.stages_ms if s not in STAGES and self.stage_calls.get(s, 0) > 0
        )
        all_stages = (*STAGES, *extra_stages)
        stages_ms = {k: self.stages_ms.get(k, 0.0) for k in all_stages}
        stage_calls = {k: self.stage_calls.get(k, 0) for k in all_stages}
        total_ms = sum(stages_ms.values())
        return {
            "timing_mode": TIMING_MODE,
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
            "stages_ms": stages_ms,
            "stage_calls": stage_calls,
            "formats": formats,
            "stream_h2d_wait_ms": self.stream_h2d_wait_ms,
            "stream_layers_fetched": self.stream_layers_fetched,
        }

    def save_rank(self, root: str | Path, rank: int) -> Path:
        path = Path(root) / f"moe-profile-{rank}.json"
        atomic_text(path, json.dumps(self.summary(rank), indent=2, allow_nan=False) + "\n")
        return path


def _aggregate_reports(ranks: list[dict[str, object]]) -> dict[str, object]:
    world = len(ranks)
    m_real = sum(int(r["m_real"]) for r in ranks)
    m_pad_w13 = sum(int(r["m_pad_w13"]) for r in ranks)
    m_pad_w2 = sum(int(r["m_pad_w2"]) for r in ranks)
    m_pad = (m_pad_w13 + m_pad_w2) // 2
    totals = [float(r["total_ms"]) for r in ranks]
    extra_stages = sorted({s for r in ranks for s in r["stages_ms"]} - set(STAGES))
    all_stages = (*STAGES, *extra_stages)
    stages_mean = {
        stage: (sum(float(r["stages_ms"].get(stage, 0.0)) for r in ranks) / world) if world else 0.0
        for stage in all_stages
    }
    stages_max = {
        stage: max((float(r["stages_ms"].get(stage, 0.0)) for r in ranks), default=0.0)
        for stage in all_stages
    }
    head_groups = sorted({hg for r in ranks for hg in r.get("head_groups", [])})
    stream_waits = [float(r.get("stream_h2d_wait_ms", 0.0)) for r in ranks]
    stream_fetched = sum(int(r.get("stream_layers_fetched", 0)) for r in ranks)
    return {
        "timing_mode": TIMING_MODE,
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
            "stream_h2d_wait_ms_mean": (sum(stream_waits) / world) if world else 0.0,
            "stream_h2d_wait_ms_max": max(stream_waits, default=0.0),
            "stream_layers_fetched": stream_fetched,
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
