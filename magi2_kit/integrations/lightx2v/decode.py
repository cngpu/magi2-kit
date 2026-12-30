"""Make room on rank zero for video, audio and progressive refinement."""

import warnings
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch

HEADROOM = 24 * 1024**3


class DecodeGuard:
    def __init__(self, registry, stream=None):
        self.registry = registry
        self.stream = stream
        self.parked = []
        self.runtime = None

    def prepare(self, runner):
        if not runner.is_main_process or not self.registry or self.runtime is not None:
            return
        self.runtime = torch.get_device_module(runner.device)

        def free():
            self.runtime.empty_cache()
            return self.runtime.mem_get_info()[0]

        available = free()
        if available < HEADROOM and self.stream is not None:
            self.stream.release_slots()
            available = free()
        for layer in self.registry.values():
            if available >= HEADROOM:
                break
            if layer.handle is not None:
                continue
            for bank in layer.banks:
                for tensor in (bank.up, bank.down):
                    if tensor.device.type != "cpu":
                        device = tensor.device
                        tensor.data = tensor.data.to("cpu")
                        self.parked.append((tensor, device))
            available = free()
        if available < HEADROOM:
            warnings.warn(
                f"Only {available / 2**30:.2f} GiB free for VAE after eviction", RuntimeWarning
            )

    def restore(self):
        try:
            if self.parked:
                self.runtime.empty_cache()
                for tensor, device in self.parked:
                    tensor.data = tensor.data.to(device)
        finally:
            if self.parked:
                layers = list(self.registry.values())
                self.registry.clear()
                self.registry.update((layer.key(), layer) for layer in layers)
                self.parked.clear()
            self.runtime = None


@contextmanager
def decode_hooks(runner_cls, guard):
    decode = runner_cls._decode_video
    scoped = False

    def video(self, *args, **kwargs):
        try:
            guard.prepare(self)
            return decode(self, *args, **kwargs)
        finally:
            if not scoped:
                guard.restore()

    def restore_after(fn):
        def run(self, *args, **kwargs):
            nonlocal scoped
            previous, scoped = scoped, True
            try:
                return fn(self, *args, **kwargs)
            finally:
                scoped = previous
                guard.restore()

        return run

    with ExitStack() as stack:
        # Draft decode must restore before the next denoise. Final decode waits for EAR-VAE.
        for method in ("_encode_refinement", "_run_generation"):
            stack.enter_context(
                patch.object(runner_cls, method, restore_after(getattr(runner_cls, method)))
            )
        stack.enter_context(patch.object(runner_cls, "_decode_video", video))
        stack.callback(guard.restore)
        yield
