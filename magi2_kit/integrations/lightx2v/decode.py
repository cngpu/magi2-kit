"""Make room on rank zero for video, audio and progressive refinement, and guard MUSA TurboVAE."""

import inspect
import warnings
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch

HEADROOM = 24 * 1024**3
MUSA_TURBOVAE_MAX_CHUNK = 4
MUSA_COLLECT_FRAMES_GPU_LIMIT = 2 * 1024**3


def _is_musa_device(device) -> bool:
    if device is None:
        return False
    if isinstance(device, torch.device):
        return device.type == "musa"
    return str(device).startswith("musa")


def _iter_vae_objects(runner):
    """Yield distinct candidate TurboVAE objects reachable from ``runner``."""
    seen = set()
    queue = []
    for attr in ("vae_decoder", "vae", "video_vae", "turbo_vae"):
        obj = getattr(runner, attr, None)
        if obj is not None:
            queue.append(obj)
    while queue:
        obj = queue.pop(0)
        oid = id(obj)
        if oid in seen:
            continue
        seen.add(oid)
        yield obj
        for sub in ("model", "vae", "decoder", "video_vae", "turbo_vae"):
            child = getattr(obj, sub, None)
            if child is not None and id(child) not in seen:
                queue.append(child)


def _is_accelerator_tensor(item) -> bool:
    dev = getattr(item, "device", None)
    return (
        dev is not None
        and getattr(dev, "type", "cpu") != "cpu"
        and callable(getattr(item, "numel", None))
        and callable(getattr(item, "element_size", None))
    )


def _tensor_bytes(items) -> int:
    total = 0
    for item in items:
        if _is_accelerator_tensor(item):
            total += item.numel() * item.element_size()
    return total


def _stage_frames_to_cpu(frames, max_gpu_cat_bytes: int):
    if _tensor_bytes(frames) <= max_gpu_cat_bytes:
        return frames
    staged = [t.detach().to("cpu") if _is_accelerator_tensor(t) else t for t in frames]
    return type(frames)(staged)


@contextmanager
def musa_turbovae_guard(
    runner,
    *,
    max_chunk: int = MUSA_TURBOVAE_MAX_CHUNK,
    max_gpu_cat_bytes: int = MUSA_COLLECT_FRAMES_GPU_LIMIT,
    force: bool = False,
):
    """Non-invasively guard MUSA TurboVAE against upstream >4-frame Conv3d & >4 GiB cat bugs.

    Upstream LightX2V PR #1916 fixes two S5000 20s-30s / 1080p TurboVAE issues:
      1) Clamp ``first_chunk_size`` and ``step_size`` to ``<= 4`` (default 7 overflows MUSA
         Conv3d int32 bounds at 1080p and corrupts 20s/30s 720p videos).
      2) Avoid full-clip GPU ``torch.cat`` in ``_collect_frames`` (>4 GiB on 30s 1080p).

    If PR #1916 is already applied in LightX2V (window sizes already <= 4 and chunks already on
    CPU), this guard is a clean no-op.
    """
    if not force and not _is_musa_device(getattr(runner, "device", None)):
        yield
        return

    with ExitStack() as stack:
        for obj in _iter_vae_objects(runner):
            # 1. Clamp instance attributes if > max_chunk (restore afterward).
            for attr in ("first_chunk_size", "step_size"):
                if hasattr(obj, attr):
                    val = getattr(obj, attr)
                    if isinstance(val, int) and not isinstance(val, bool) and val > max_chunk:
                        setattr(obj, attr, max_chunk)
                        stack.callback(setattr, obj, attr, val)

            # 2. Wrap decode() when its signature accepts first_chunk_size or step_size.
            decode_fn = getattr(obj, "decode", None)
            if callable(decode_fn):
                try:
                    sig = inspect.signature(decode_fn)
                except (TypeError, ValueError):
                    sig = None
                if sig is not None and (
                    "first_chunk_size" in sig.parameters or "step_size" in sig.parameters
                ):
                    params = sig.parameters

                    def _make_decode_wrapper(orig, fn_params):
                        def wrapped(*args, **kwargs):
                            bound = None
                            try:
                                bound = sig.bind_partial(*args, **kwargs)
                            except TypeError:
                                bound = None
                            if bound is not None:
                                bound.apply_defaults()
                                for key in ("first_chunk_size", "step_size"):
                                    if key in fn_params and key in bound.arguments:
                                        v = bound.arguments[key]
                                        if isinstance(v, int) and not isinstance(v, bool) and v > max_chunk:
                                            bound.arguments[key] = max_chunk
                                return orig(*bound.args, **bound.kwargs)
                            for key in ("first_chunk_size", "step_size"):
                                if key in kwargs:
                                    v = kwargs[key]
                                    if isinstance(v, int) and not isinstance(v, bool) and v > max_chunk:
                                        kwargs[key] = max_chunk
                            return orig(*args, **kwargs)

                        return wrapped

                    stack.enter_context(patch.object(obj, "decode", _make_decode_wrapper(decode_fn, params)))

            # 3. Guard _collect_frames against >max_gpu_cat_bytes GPU torch.cat.
            collect_fn = getattr(obj, "_collect_frames", None)
            if callable(collect_fn):

                def _make_collect_wrapper(orig):
                    def wrapped(*args, **kwargs):
                        if args and isinstance(args[0], (list, tuple)):
                            args = (_stage_frames_to_cpu(args[0], max_gpu_cat_bytes), *args[1:])
                        elif "frames" in kwargs and isinstance(kwargs["frames"], (list, tuple)):
                            kwargs = {
                                **kwargs,
                                "frames": _stage_frames_to_cpu(kwargs["frames"], max_gpu_cat_bytes),
                            }
                        return orig(*args, **kwargs)

                    return wrapped

                stack.enter_context(patch.object(obj, "_collect_frames", _make_collect_wrapper(collect_fn)))
        yield


class DecodeGuard:
    def __init__(self, registry, stream=None, headroom=HEADROOM):
        self.registry = registry
        self.stream = stream
        self.headroom = headroom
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
        if available < self.headroom and self.stream is not None:
            self.stream.release_slots()
            available = free()
        for layer in self.registry.values():
            if available >= self.headroom:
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
        if available < self.headroom:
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
            with musa_turbovae_guard(self):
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
