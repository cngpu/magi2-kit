"""Lazy, process-safe mp_31 build and stream-aware bindings."""

import ctypes as ct
import hashlib
import os
import shutil
import subprocess
import tempfile
import warnings
from functools import lru_cache
from pathlib import Path

import torch

SOURCE = Path(__file__).with_name("magi2_mp31_ops.mu")
FLAGS = ("-O3", "-std=c++17", "--offload-arch=mp_31", "-shared", "-fPIC")


def build(source, compiler, cache):
    import fcntl

    compiler = Path(compiler).resolve()
    stat = compiler.stat()
    key = hashlib.sha256(
        source.read_bytes() + repr((FLAGS, str(compiler), stat.st_size, stat.st_mtime_ns)).encode()
    ).hexdigest()
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    dest = cache / f"mp31-{key}.so"
    with (cache / f"{key}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not dest.is_file():
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                so = Path(tmp) / "ops.so"
                result = subprocess.run(
                    [str(compiler), *FLAGS, str(source), "-o", str(so)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=240,
                )
                if result.returncode:
                    raise RuntimeError(f"mcc failed: {result.stdout[-1200:]}")
                so.replace(dest)
    return dest


def bind(lib):
    ptr, n, i = ct.c_void_p, ct.c_int64, ct.c_int
    for fn, types in (
        (lib.launch_gather_fp8_d512, [ptr] * 5 + [n, i, i, i, ptr]),
        (lib.launch_swiglu7_fp8_h2048, [ptr] * 3 + [n, i, i, ptr]),
        (lib.launch_unpad_weighted_combine_d512_k8, [ptr] * 4 + [n, ptr]),
    ):
        fn.argtypes = types
        fn.restype = ct.c_int
    return lib


@lru_cache(maxsize=1)
def load_library():
    compiler = shutil.which("mcc")
    if compiler is None:
        return None
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "magi2_kit"
    try:
        return bind(ct.CDLL(str(build(SOURCE, compiler, cache))))
    except (OSError, RuntimeError, AttributeError, subprocess.TimeoutExpired) as exc:
        warnings.warn(f"mp_31 JIT unavailable, using fallback epilogues: {exc}", RuntimeWarning)
        return None


def checked(fn, *args):
    status = fn(*args)
    if status:
        raise RuntimeError(f"{getattr(fn, '__name__', 'MUSA kernel')} failed with MUSA error {status}")


def _stream(x):
    if x.device.index != torch.musa.current_device():
        raise RuntimeError("Set the current MUSA device to the tensor device before launch")
    return torch.musa.current_stream(x.device).musa_stream


def _buffers(x, rows, width, block):
    return (
        x.new_empty((rows, width), dtype=torch.uint8),
        x.new_empty((rows, width // 128 if block else 1), dtype=torch.float32),
    )


def _remap(pair, src, dst, rows):
    q, s = pair
    if src is not None:
        q, s = q.index_select(0, src), s.index_select(0, src)
    if dst is not None:
        q = q.new_zeros((rows, q.shape[1])).index_copy_(0, dst, q)
        s = s.new_ones((rows, s.shape[1])).index_copy_(0, dst, s)
    return q.view(torch.float8_e4m3fn), s


class NativeOps:
    def __init__(self, lib):
        self.lib = lib

    def gather(self, x, tok, dst, rows, rot, block):
        if (
            x.dtype != torch.bfloat16
            or x.shape[1] != 512
            or rot not in (0, 128, 256)
            or (block and (rot or dst is not None))
        ):
            raise ValueError("invalid D512 launch")
        x = x.contiguous()
        if x.data_ptr() % 16:
            x = x.clone()
        tok = tok.long().contiguous()
        dst = None if dst is None else dst.long().contiguous()
        # Rotate/quantize only distinct source rows. Supply identity pad indices
        # so the original launcher's H256 padded specialization is selected.
        pre = bool(rot and len(x) % 4 == 0)
        src = torch.arange(len(x), device=x.device, dtype=torch.int64) if pre else tok
        pad = src if pre else dst
        if (not block and len(src) % 4) or (rot == 256 and pad is None):
            raise ValueError("native token gather requires full CTAs and padded H256")
        q, s = _buffers(x, len(x) if pre else rows, 512, block)
        if not pre and pad is not None:
            q.zero_()
            s.fill_(1.0)
        if len(src):
            checked(
                self.lib.launch_gather_fp8_d512,
                x.data_ptr(),
                src.data_ptr(),
                None if pad is None else pad.data_ptr(),
                q.data_ptr(),
                s.data_ptr(),
                len(src),
                rot,
                int(block),
                int(pad is not None),
                _stream(x),
            )
        return _remap((q, s), tok if pre else None, dst if pre else None, rows)

    def swiglu(self, gu, block, rot, src, dst, rows):
        if (
            gu.dtype != torch.bfloat16
            or gu.shape[1] != 4096
            or rot not in (0, 128, 256)
            or (block and rot)
        ):
            raise ValueError("invalid H2048 launch")
        gu = gu.contiguous()
        if gu.data_ptr() % 16:
            gu = gu.clone()
        q, s = _buffers(gu, len(gu), 2048, block)
        if len(gu):
            checked(
                self.lib.launch_swiglu7_fp8_h2048,
                gu.data_ptr(),
                q.data_ptr(),
                s.data_ptr(),
                len(gu),
                rot,
                int(block),
                _stream(gu),
            )
        return _remap((q, s), src, dst, rows)

    def combine(self, y, token_rows, weights):
        if (
            y.dtype != torch.bfloat16
            or y.shape[1] != 512
            or token_rows.numel() != weights.numel()
            or weights.numel() % 8
        ):
            raise ValueError("invalid D512 top-8 combine")
        y = y.contiguous()
        if y.data_ptr() % 16:
            y = y.clone()
        token_rows = token_rows.long().contiguous()
        weights = weights.float().contiguous()
        out = y.new_empty((weights.numel() // 8, 512))
        if len(out):
            checked(
                self.lib.launch_unpad_weighted_combine_d512_k8,
                y.data_ptr(),
                token_rows.data_ptr(),
                weights.data_ptr(),
                out.data_ptr(),
                len(out),
                _stream(y),
            )
        return out


def native_ops(x):
    if x.device.type != "musa" or x.dtype != torch.bfloat16 or x.ndim != 2 or x.shape[1] != 512:
        return None
    try:
        capability = torch.musa.get_device_capability(x.device)
    except (AttributeError, NotImplementedError):
        props = torch.musa.get_device_properties(x.device)
        capability = (getattr(props, "major", None), getattr(props, "minor", None))
    if not capability or tuple(capability) != (3, 1):
        return None
    lib = load_library()
    return NativeOps(lib) if lib is not None else None
