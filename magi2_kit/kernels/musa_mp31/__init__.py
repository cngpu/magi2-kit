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
    for name, types in (
        ("launch_gather_to_padded_fp8", [ptr] * 7 + [n, n, n, n, ptr]),
        ("launch_swiglu7_fp8_h2048_valid", [ptr] * 6 + [n, i, i, i, ptr]),
        ("launch_layout_prefix_scan", [ptr] * 5 + [n, i, ptr]),
        ("launch_layout_fill_tables", [ptr] * 7 + [n, ptr]),
    ):
        fn = getattr(lib, name, None)
        if fn is not None:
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


def _buffers(x, rows, width, block, *, out=None):
    scale_cols = width // 128 if block else 1
    if out is not None:
        q, s = out
        if q.shape != (rows, width) or q.dtype != torch.uint8 or not q.is_contiguous():
            raise ValueError("invalid preallocated quantization data buffer")
        if s.shape != (rows, scale_cols) or s.dtype != torch.float32 or not s.is_contiguous():
            raise ValueError("invalid preallocated quantization scale buffer")
        return q, s
    return (
        x.new_empty((rows, width), dtype=torch.uint8),
        x.new_empty((rows, scale_cols), dtype=torch.float32),
    )


def _align16(t):
    t = t.contiguous()
    return t.clone() if t.data_ptr() % 16 else t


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
        self.has_gather_to_padded = callable(getattr(lib, "launch_gather_to_padded_fp8", None))
        self.has_swiglu_valid = callable(getattr(lib, "launch_swiglu7_fp8_h2048_valid", None))
        self.has_layout = callable(getattr(lib, "launch_layout_prefix_scan", None)) and callable(
            getattr(lib, "launch_layout_fill_tables", None)
        )

    def gather_to_padded(self, q_x, s_x, tok, dst, rows, *, pad_to_valid=None, out=None):
        """Copy pre-quantized FP8 rows directly into padded slots in a single kernel launch."""
        if not self.has_gather_to_padded:
            return _remap((q_x.view(torch.uint8), s_x), tok, dst, rows)
        q_in = _align16(q_x.view(torch.uint8))
        s_in = s_x.float().contiguous()
        if q_in.ndim != 2 or q_in.shape[1] % 16:
            raise ValueError("gather_to_padded requires 2D FP8 input with width divisible by 16")
        if s_in.ndim != 2 or s_in.shape[0] != q_in.shape[0]:
            raise ValueError("scale rows must match quantized input rows")
        dim = q_in.shape[1]
        scale_cols = s_in.shape[1]
        tok_c = None if tok is None else tok.long().contiguous()
        dst_c = None if dst is None else dst.long().contiguous()
        p2v_c = None if pad_to_valid is None else pad_to_valid.int().contiguous()
        n_valid = len(tok_c) if tok_c is not None else (len(dst_c) if dst_c is not None else len(q_in))
        if p2v_c is not None and len(p2v_c) != rows:
            raise ValueError("pad_to_valid length must equal padded rows")
        if out is not None:
            out_q, out_s = out
            if out_q.shape != (rows, dim) or out_q.dtype != torch.uint8 or not out_q.is_contiguous():
                raise ValueError("invalid gather_to_padded output q buffer")
            if out_s.shape != (rows, scale_cols) or out_s.dtype != torch.float32 or not out_s.is_contiguous():
                raise ValueError("invalid gather_to_padded output scale buffer")
        else:
            out_q = q_in.new_empty((rows, dim), dtype=torch.uint8)
            out_s = s_in.new_empty((rows, scale_cols), dtype=torch.float32)
        if out_q.data_ptr() % 16:
            out_q = out_q.clone()
        if p2v_c is None and rows > n_valid:
            out_q.zero_()
            out_s.fill_(1.0)
        if (p2v_c is not None and rows > 0) or (p2v_c is None and n_valid > 0):
            checked(
                self.lib.launch_gather_to_padded_fp8,
                q_in.data_ptr(),
                s_in.data_ptr(),
                None if tok_c is None else tok_c.data_ptr(),
                None if dst_c is None else dst_c.data_ptr(),
                None if p2v_c is None else p2v_c.data_ptr(),
                out_q.data_ptr(),
                out_s.data_ptr(),
                n_valid,
                rows,
                dim,
                scale_cols,
                _stream(q_in),
            )
        return out_q.view(torch.float8_e4m3fn), out_s

    def gather(self, x, tok, dst, rows, rot, block, *, pad_to_valid=None, out=None):
        if (
            x.dtype != torch.bfloat16
            or x.shape[1] != 512
            or rot not in (0, 128, 256)
            or (block and (rot or dst is not None))
        ):
            raise ValueError("invalid D512 launch")
        x = _align16(x)
        tok = tok.long().contiguous()
        dst = None if dst is None else dst.long().contiguous()
        # With fused gather-to-padded available, quantize each unique token row once
        # whenever padding is requested (or rotation is enabled) and gather directly
        # into padded slots in a single pass with zero intermediate index_select/copy.
        if self.has_gather_to_padded and dst is not None:
            q_uniq, s_uniq = _buffers(x, len(x), 512, False)
            if len(x):
                checked(
                    self.lib.launch_gather_fp8_d512,
                    x.data_ptr(),
                    None,
                    None,
                    q_uniq.data_ptr(),
                    s_uniq.data_ptr(),
                    len(x),
                    rot,
                    0,
                    0,
                    _stream(x),
                )
            return self.gather_to_padded(
                q_uniq, s_uniq, tok, dst, rows, pad_to_valid=pad_to_valid, out=out
            )
        # Legacy path (also used when mock lib only exposes the original 3 entry points).
        pre = bool(rot and len(x) % 4 == 0)
        src = torch.arange(len(x), device=x.device, dtype=torch.int64) if pre else tok
        pad = src if pre else dst
        if (not block and len(src) % 4) or (rot == 256 and pad is None):
            raise ValueError("native token gather requires full CTAs and padded H256")
        q, s = _buffers(x, len(x) if pre else rows, 512, block, out=None if pre else out)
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

    def swiglu(self, gu, block, rot, src, dst, rows, *, out=None):
        if (
            gu.dtype != torch.bfloat16
            or gu.shape[1] != 4096
            or rot not in (0, 128, 256)
            or (block and rot)
        ):
            raise ValueError("invalid H2048 launch")
        gu = _align16(gu)
        q, s = _buffers(gu, len(gu), 2048, block, out=out if (src is None and dst is None) else None)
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

    def swiglu_valid(
        self,
        gu,
        block,
        rot,
        *,
        pad_to_src=None,
        same_layout=False,
        src=None,
        dst=None,
        rows=None,
        out=None,
    ):
        """Run SwiGLU7 + optional FWHT + FP8 quant only on valid rows, cleanly zeroing padding."""
        if (
            gu.dtype != torch.bfloat16
            or gu.shape[1] != 4096
            or rot not in (0, 128, 256)
            or (block and rot)
        ):
            raise ValueError("invalid H2048 valid-row launch")
        if not self.has_swiglu_valid:
            if pad_to_src is not None and same_layout:
                return self.swiglu(gu, block, rot, None, None, len(gu), out=out)
            return self.swiglu(gu, block, rot, src, dst, len(gu) if rows is None else rows, out=out)
        gu = _align16(gu)
        if pad_to_src is not None:
            p2s = pad_to_src.int().contiguous()
            m_out = len(p2s) if rows is None else rows
            if len(p2s) != m_out:
                raise ValueError("pad_to_src length must equal m_out")
            q, s = _buffers(gu, m_out, 2048, block, out=out)
            if m_out:
                checked(
                    self.lib.launch_swiglu7_fp8_h2048_valid,
                    gu.data_ptr(),
                    p2s.data_ptr(),
                    None,
                    None,
                    q.data_ptr(),
                    s.data_ptr(),
                    m_out,
                    rot,
                    int(block),
                    int(bool(same_layout)),
                    _stream(gu),
                )
            return q.view(torch.float8_e4m3fn), s
        src_c = None if src is None else src.long().contiguous()
        dst_c = None if dst is None else dst.long().contiguous()
        n_valid = len(src_c) if src_c is not None else (len(dst_c) if dst_c is not None else len(gu))
        m_out = n_valid if rows is None else rows
        q, s = _buffers(gu, m_out, 2048, block, out=out)
        if dst_c is not None and m_out > n_valid:
            q.zero_()
            s.fill_(1.0)
        if n_valid:
            checked(
                self.lib.launch_swiglu7_fp8_h2048_valid,
                gu.data_ptr(),
                None,
                None if src_c is None else src_c.data_ptr(),
                None if dst_c is None else dst_c.data_ptr(),
                q.data_ptr(),
                s.data_ptr(),
                n_valid,
                rot,
                int(block),
                0,
                _stream(gu),
            )
        return q.view(torch.float8_e4m3fn), s

    def build_layout(self, counts, rows, alignment, *, workspace=None, slot=0):
        """Build padded expert ids, dst_row, and pad_to_valid tables in 2 native kernel launches."""
        if not self.has_layout:
            raise RuntimeError("native layout kernels unavailable")
        counts_c = counts.int().contiguous()
        num_experts = len(counts_c)
        stream = _stream(counts_c)
        if workspace is not None:
            p_counts, p_off, v_off, total_buf = workspace.prefix_buffers(num_experts, counts_c.device)
        else:
            p_counts = counts_c.new_empty((num_experts,), dtype=torch.int32)
            p_off = counts_c.new_empty((num_experts,), dtype=torch.int32)
            v_off = counts_c.new_empty((num_experts,), dtype=torch.int32)
            total_buf = counts_c.new_empty((1,), dtype=torch.int32)
        checked(
            self.lib.launch_layout_prefix_scan,
            counts_c.data_ptr(),
            p_counts.data_ptr(),
            p_off.data_ptr(),
            v_off.data_ptr(),
            total_buf.data_ptr(),
            num_experts,
            int(alignment),
            stream,
        )
        m_pad = int(total_buf.item())
        if workspace is not None:
            ids, dst_row, pad_to_valid = workspace.layout_buffers(m_pad, rows, counts_c.device, slot=slot)
        else:
            ids = counts_c.new_empty((m_pad,), dtype=torch.int32)
            dst_row = counts_c.new_empty((rows,), dtype=torch.int64)
            pad_to_valid = counts_c.new_empty((m_pad,), dtype=torch.int32)
        if m_pad > 0 and num_experts > 0:
            checked(
                self.lib.launch_layout_fill_tables,
                counts_c.data_ptr(),
                p_counts.data_ptr(),
                p_off.data_ptr(),
                v_off.data_ptr(),
                ids.data_ptr(),
                dst_row.data_ptr(),
                pad_to_valid.data_ptr(),
                num_experts,
                stream,
            )
        return ids, dst_row, pad_to_valid, m_pad

    def combine(self, y, token_rows, weights):
        if (
            y.dtype != torch.bfloat16
            or y.shape[1] != 512
            or token_rows.numel() != weights.numel()
            or weights.numel() % 8
        ):
            raise ValueError("invalid D512 top-8 combine")
        y = _align16(y)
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
