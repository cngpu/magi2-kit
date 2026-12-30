"""Rank-local FP4 weight staging for LightX2V's eager transformer."""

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
    """One producer, one compute stream. Consecutive MoE blocks use opposite slots."""

    def __init__(self, device, resident):
        self.device = torch.device(device)
        self.first = 2 + resident
        self.runtime = None if self.device.type == "cpu" else torch.get_device_module(self.device)
        self.transfer = self.runtime.Stream(device=self.device) if self.runtime else None
        self.pin = self.runtime is not None
        self.host = {}
        self.slots = {}

    def host_tensor(self, t):
        if self.pin:
            try:
                return t.pin_memory()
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
        layer.handle = torch.empty(1, dtype=torch.int8, device=self.device)
        return layer.handle, torch.empty_like(layer.handle)

    def _stage(self, index):
        pos = index % 2
        slot = self.slots.get(pos)
        if slot is not None and slot.index == index:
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
        return slot

    def before_block(self, index):
        for i in (index, index + 1):
            if i in self.host:
                self._stage(i)

    @contextmanager
    def acquire(self, layer):
        if layer.handle is None:
            yield layer
            return
        slot = self._stage(layer.index)
        if self.runtime:
            compute = self.runtime.current_stream(self.device)
            compute.wait_event(slot.ready)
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
        self.slots.clear()

    def close(self):
        self.release_slots()
        self.host.clear()
