"""Rank-local FP4 weight staging for LightX2V's eager transformer."""

import time
import warnings
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace

import torch


@dataclass
class Bank:
    up_kind: str
    down_kind: str
    up: torch.Tensor
    up_scale: torch.Tensor | tuple[torch.Tensor, torch.Tensor]
    down: torch.Tensor
    down_scale: torch.Tensor | tuple[torch.Tensor, torch.Tensor]

    def tensors(self):
        for q, scales in ((self.up, self.up_scale), (self.down, self.down_scale)):
            yield q
            yield from scales if isinstance(scales, tuple) else (scales,)

    def allocate(self, device):
        def empty(t):
            if isinstance(t, tuple):
                return tuple(empty(x) for x in t)
            return torch.empty_like(t, device=device)

        return Bank(
            self.up_kind,
            self.down_kind,
            empty(self.up),
            empty(self.up_scale),
            empty(self.down),
            empty(self.down_scale),
        )


@dataclass
class Layer:
    banks: list[Bank]
    hot: list[int]
    rotation: int
    index: int = -1
    head_offset: int = 0
    handle: torch.Tensor | None = None

    def key(self):
        return (self.handle if self.handle is not None else self.banks[0].up).data_ptr()


@dataclass
class _Slot:
    bank: Bank
    ready: object = None
    consumed: object = None
    index: int | None = None


class ExpertStream:
    """One producer, one compute stream. Consecutive MoE blocks use opposite slots.

    Supports cross-step prefetch (starting the first streamed layer of step t+1 as
    soon as the last streamed layer of step t completes or starts on the opposite
    slot) and opt-in H2D stall instrumentation via ``profiler`` (zero overhead when
    ``profiler is None``).
    """

    def __init__(self, device, resident, *, profiler=None, profile_h2d: bool = False):
        self.device = torch.device(device)
        self.first = 2 + resident
        self.runtime = None if self.device.type == "cpu" else torch.get_device_module(self.device)
        self.transfer = self.runtime.Stream(device=self.device) if self.runtime else None
        self.pin = self.runtime is not None
        self.host: dict[int, Bank] = {}
        self.slots: dict[int, _Slot] = {}
        self._profiler = profiler
        self._profile_h2d = bool(profile_h2d or profiler is not None)
        self._pending_wait_events: list[tuple[object, object]] = []
        if profiler is not None and callable(getattr(profiler, "register_flush", None)):
            profiler.register_flush(self.flush_h2d_events)
        self._first_index: int | None = None
        self._last_index: int | None = None
        self.layers_fetched: int = 0
        self.prefetch_hits: int = 0
        self.h2d_wait_ms: float = 0.0
        self.host_bytes: int = 0

    def _make_timing_event(self):
        if self.runtime is None:
            return None
        event_cls = getattr(self.runtime, "Event", None)
        if event_cls is None:
            return None
        try:
            ev = event_cls(enable_timing=True)
        except TypeError:
            return None
        if not callable(getattr(ev, "elapsed_time", None)):
            return None
        return ev

    def flush_h2d_events(self, *, sync: bool = True) -> float:
        """Drain recorded async H2D wait event pairs into ``h2d_wait_ms`` and ``profiler``."""
        if not self._pending_wait_events:
            return 0.0
        if sync:
            ready = self._pending_wait_events
            self._pending_wait_events = []
            for _, end_ev in ready:
                query = getattr(end_ev, "query", None)
                if callable(query) and query():
                    continue
                end_ev.synchronize()
        else:
            ready = []
            remaining = []
            for pair in self._pending_wait_events:
                query = getattr(pair[1], "query", None)
                if callable(query) and query():
                    ready.append(pair)
                else:
                    remaining.append(pair)
            self._pending_wait_events = remaining
        total_ms = 0.0
        for start_ev, end_ev in ready:
            dt = float(start_ev.elapsed_time(end_ev))
            if dt > 0.0:
                total_ms += dt
        if total_ms > 0.0:
            self.h2d_wait_ms += total_ms
            if self._profiler is not None:
                self._profiler.record_stream_wait(total_ms)
        return total_ms

    def host_tensor(self, t):
        if self.pin:
            try:
                src = t if t.is_contiguous() else t.contiguous()
                if src.is_pinned() and src.untyped_storage().nbytes() > src.nbytes:
                    src = src.clone(memory_format=torch.contiguous_format)
                return src.pin_memory()
            except (RuntimeError, OSError) as exc:
                self.pin = False
                warnings.warn(
                    f"Expert pinning failed, using pageable CPU weights: {exc}", RuntimeWarning
                )
        # Detach from the safetensors mmap even when page locking is unavailable.
        return t.clone(memory_format=torch.contiguous_format)

    def register(self, layer):
        bank = layer.banks[0]
        if len(layer.banks) != 1 or (bank.up_kind, bank.down_kind) != ("fp4_g32", "fp4_g32"):
            raise ValueError("streaming requires one FP4 G32 bank per block")
        if layer.index in self.host:
            raise ValueError("duplicate streamed block")
        self.host[layer.index] = bank
        self.host_bytes += sum(t.nbytes for t in bank.tensors())
        if self._first_index is None or layer.index < self._first_index:
            self._first_index = layer.index
        if self._last_index is None or layer.index > self._last_index:
            self._last_index = layer.index
        layer.handle = torch.empty(1, dtype=torch.int8, device=self.device)
        return layer.handle, torch.empty_like(layer.handle)

    def _stage(self, index):
        pos = index % 2
        slot = self.slots.get(pos)
        if slot is not None and slot.index == index:
            self.prefetch_hits += 1
            return slot
        src = self.host[index]
        with self.runtime.stream(self.transfer) if self.runtime else nullcontext():
            if slot is None:
                slot = _Slot(src.allocate(self.device))
                self.slots[pos] = slot
                if self.runtime:
                    slot.ready = self.runtime.Event()
            elif self.runtime and slot.consumed is not None:
                # The previous GEMM may still be reading this slot.
                self.transfer.wait_event(slot.consumed)
            for dst, tensor in zip(slot.bank.tensors(), src.tensors(), strict=True):
                if dst.shape != tensor.shape or dst.dtype != tensor.dtype:
                    raise ValueError("incompatible streamed FP4 layer layout")
                dst.copy_(tensor, non_blocking=self.runtime is not None)
            if self.runtime:
                slot.ready.record(self.transfer)
            slot.index = index
        self.layers_fetched += 1
        if self._profiler is not None:
            self._profiler.record_stream_fetch()
        return slot

    def before_block(self, index):
        for i in (index, index + 1):
            if i in self.host:
                self._stage(i)
        # Cross-step prefetch: when entering the last streamed layer and the first
        # streamed layer of step t+1 lives in the opposite slot, prefetch it in
        # parallel with this block's compute so the next step has zero cold stall.
        if (
            self._last_index is not None
            and index == self._last_index
            and self._first_index is not None
            and self._first_index != self._last_index
            and (self._first_index % 2) != (self._last_index % 2)
        ):
            self._stage(self._first_index)

    def after_block(self, index):
        """Prefetch the first streamed layer of step t+1 once the last streamed layer finishes."""
        if (
            self._last_index is not None
            and index == self._last_index
            and self._first_index is not None
            and self._first_index in self.host
        ):
            self._stage(self._first_index)
            if self._pending_wait_events:
                self.flush_h2d_events(sync=False)

    @contextmanager
    def acquire(self, layer):
        if layer.handle is None:
            yield layer
            return
        slot = self._stage(layer.index)
        if self.runtime:
            compute = self.runtime.current_stream(self.device)
            if self._profile_h2d:
                start_ev = self._make_timing_event()
                if start_ev is not None:
                    end_ev = self._make_timing_event()
                    start_ev.record(compute)
                    compute.wait_event(slot.ready)
                    end_ev.record(compute)
                    self._pending_wait_events.append((start_ev, end_ev))
                else:
                    # Fallback for mock streams without enable_timing events.
                    compute.synchronize()
                    t0 = time.perf_counter()
                    slot.ready.synchronize()
                    wait_ms = (time.perf_counter() - t0) * 1000.0
                    self.h2d_wait_ms += wait_ms
                    if self._profiler is not None:
                        self._profiler.record_stream_wait(wait_ms)
                    compute.wait_event(slot.ready)
            else:
                compute.wait_event(slot.ready)
        elif self._profiler is not None:
            self._profiler.record_stream_wait(0.0)
        try:
            yield replace(layer, banks=[slot.bank])
        finally:
            # This runs after each EP chunk, including the last consumer of the block.
            if self.runtime:
                if slot.consumed is None:
                    slot.consumed = self.runtime.Event()
                slot.consumed.record(compute)

    def release_slots(self):
        if self.runtime and self.slots:
            self.transfer.synchronize()
            for slot in self.slots.values():
                if slot.consumed is not None:
                    slot.consumed.synchronize()
        self.flush_h2d_events(sync=True)
        self.slots.clear()

    def close(self):
        self.release_slots()
        self.host.clear()
        self._first_index = None
        self._last_index = None
        self.host_bytes = 0
