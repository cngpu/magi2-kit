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


_INT32_MAX = 0x7FFFFFFF


def _buffers(x, rows, width, block=False, *, scale_cols=None, out=None):
    if scale_cols is None:
        scale_cols = width // 128 if block else 1
    if out is not None:
        if not isinstance(out, tuple) or len(out) != 2:
            raise ValueError("out must be a (q, scale) tuple")
        q, s = out
        if (
            q.device != x.device
            or q.shape != (rows, width)
            or q.dtype not in (torch.uint8, torch.float8_e4m3fn)
            or not q.is_contiguous()
        ):
            raise ValueError("invalid preallocated quantization data buffer")
        if q.numel() > 0 and q.data_ptr() % 16 != 0:
            raise ValueError("preallocated quantization data buffer must be 16-byte aligned")
        if (
            s.device != x.device
            or s.shape != (rows, scale_cols)
            or s.dtype != torch.float32
            or not s.is_contiguous()
        ):
            raise ValueError("invalid preallocated quantization scale buffer")
        if s.numel() > 0 and s.data_ptr() % 4 != 0:
            raise ValueError("preallocated quantization scale buffer must be 4-byte aligned")
        return q.view(torch.uint8), s
    return (
        x.new_empty((rows, width), dtype=torch.uint8),
        x.new_empty((rows, scale_cols), dtype=torch.float32),
    )


def _check_same_device(device, *tensors):
    for t in tensors:
        if t is not None and t.device != device:
            raise ValueError(f"all tensors must be on the same device ({device}, got {t.device})")


def _check_index_1d(t, name, device):
    if t is None:
        return None
    if t.ndim != 1 or t.is_floating_point() or t.dtype == torch.bool:
        raise ValueError(f"{name} must be a 1D integer tensor")
    if t.device != device:
        raise ValueError(f"{name} must be on device {device}, got {t.device}")
    return t


def _validate_range(t, lo, hi, name):
    if t is None or t.numel() == 0:
        return
    if hi <= lo:
        raise ValueError(f"{name} has non-empty indices but valid range [{lo}, {hi}) is empty")
    t_min = int(t.min().item())
    t_max = int(t.max().item())
    if t_min < lo or t_max >= hi:
        raise ValueError(f"{name} index out of range [{lo}, {hi}): min={t_min}, max={t_max}")


def _align16(t):
    t = t.contiguous()
    return t.clone() if t.numel() > 0 and t.data_ptr() % 16 else t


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

    def gather_to_padded(
        self,
        q_x,
        s_x,
        tok,
        dst,
        rows,
        *,
        pad_to_valid=None,
        out=None,
        validate_indices=True,
    ):
        """Copy pre-quantized FP8 rows directly into padded slots in a single kernel launch."""
        if rows < 0:
            raise ValueError("rows must be non-negative")
        if q_x.ndim != 2 or q_x.dtype not in (torch.float8_e4m3fn, torch.uint8):
            raise ValueError("gather_to_padded requires 2D FP8 input")
        if s_x.ndim != 2 or s_x.shape[0] != q_x.shape[0] or s_x.dtype != torch.float32:
            raise ValueError("scale rows must match quantized input rows with float32 dtype")
        _check_same_device(q_x.device, s_x)
        _check_index_1d(tok, "tok", q_x.device)
        _check_index_1d(dst, "dst", q_x.device)
        _check_index_1d(pad_to_valid, "pad_to_valid", q_x.device)
        if tok is not None and dst is not None and len(tok) != len(dst):
            raise ValueError("tok and dst must have the same length")
        n_valid = len(tok) if tok is not None else (len(dst) if dst is not None else len(q_x))
        if pad_to_valid is not None:
            if len(pad_to_valid) != rows:
                raise ValueError("pad_to_valid length must equal padded rows")
            if validate_indices:
                p2v_hi = len(tok) if tok is not None else len(q_x)
                _validate_range(pad_to_valid, -1, p2v_hi, "pad_to_valid")
                _validate_range(tok, 0, len(q_x), "tok")
        else:
            if n_valid > rows:
                raise ValueError("gather_to_padded scatter requires n_valid <= rows")
            if tok is None and n_valid > len(q_x):
                raise ValueError("gather_to_padded scatter requires n_valid <= len(q_x) when tok is None")
            if validate_indices:
                _validate_range(tok, 0, len(q_x), "tok")
                _validate_range(dst, 0, rows, "dst")
        dim = q_x.shape[1]
        scale_cols = s_x.shape[1]
        if not self.has_gather_to_padded:
            from ...backends.musa_mp31 import fused_ops

            out_buf = _buffers(q_x, rows, dim, scale_cols=scale_cols, out=out) if out is not None else None
            return fused_ops.gather_to_padded_fp8(
                q_x, s_x, tok, dst, rows, pad_to_valid=pad_to_valid, out=out_buf
            )
        if dim % 16:
            raise ValueError("gather_to_padded requires 2D FP8 input with width divisible by 16")
        q_in = _align16(q_x.view(torch.uint8))
        s_in = s_x.contiguous()
        tok_c = None if tok is None else tok.long().contiguous()
        dst_c = None if dst is None else dst.long().contiguous()
        p2v_c = None if pad_to_valid is None else pad_to_valid.int().contiguous()
        out_q, out_s = _buffers(q_in, rows, dim, scale_cols=scale_cols, out=out)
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

    def gather(
        self,
        x,
        tok,
        dst,
        rows,
        rot,
        block,
        *,
        pad_to_valid=None,
        out=None,
        validate_indices=True,
    ):
        if (
            x.ndim != 2
            or x.dtype != torch.bfloat16
            or x.shape[1] != 512
            or rot not in (0, 128, 256)
            or (block and (rot or dst is not None))
            or rows < 0
        ):
            raise ValueError("invalid D512 launch")
        _check_index_1d(tok, "tok", x.device)
        _check_index_1d(dst, "dst", x.device)
        _check_index_1d(pad_to_valid, "pad_to_valid", x.device)
        if dst is not None and len(tok) != len(dst):
            raise ValueError("tok and dst must have the same length")
        if len(tok) > rows:
            raise ValueError("gather requires len(tok) <= rows")
        if pad_to_valid is not None and len(pad_to_valid) != rows:
            raise ValueError("pad_to_valid length must equal padded rows")
        x = _align16(x)
        # With fused gather-to-padded available, quantize each unique token row once
        # whenever padding or explicit pad_to_valid mapping is requested and gather directly
        # into padded slots in a single pass with zero intermediate index_select/copy.
        if self.has_gather_to_padded and (dst is not None or pad_to_valid is not None):
            out_buf = _buffers(x, rows, 512, block, out=out) if out is not None else None
            q_uniq, s_uniq = _buffers(x, len(x), 512, block)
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
                    int(block),
                    0,
                    _stream(x),
                )
            return self.gather_to_padded(
                q_uniq,
                s_uniq,
                tok,
                dst,
                rows,
                pad_to_valid=pad_to_valid,
                out=out_buf,
                validate_indices=validate_indices,
            )
        if validate_indices:
            _validate_range(tok, 0, len(x), "tok")
            _validate_range(dst, 0, rows, "dst")
            if pad_to_valid is not None:
                _validate_range(pad_to_valid, -1, len(tok), "pad_to_valid")
        tok_c = tok.long().contiguous()
        dst_c = None if dst is None else dst.long().contiguous()
        # Direct or legacy 3-symbol path: legacy 3-symbol .so lacked non-mult-4 CTA sync
        # and unpadded H256 dispatch, so delegate cleanly to fused_ops when hit on a legacy lib.
        pre = bool((rot and dst_c is not None) or pad_to_valid is not None)
        if not self.has_gather_to_padded:
            n_launch = len(x) if pre else len(tok_c)
            if (n_launch % 4 != 0) or (not pre and dst_c is None and rot == 256):
                from ...backends.musa_mp31 import fused_ops

                out_buf = _buffers(x, rows, 512, block, out=out) if out is not None else None
                q_u, s_u = fused_ops._project(x, rot=rot, block=block)
                return fused_ops.gather_to_padded_fp8(
                    q_u, s_u, tok_c, dst_c, rows, pad_to_valid=pad_to_valid, out=out_buf
                )
        src = torch.arange(len(x), device=x.device, dtype=torch.int64) if pre else tok_c
        pad = None if (pre and block) else (src if pre else dst_c)
        out_buf = _buffers(x, rows, 512, block, out=out) if out is not None else None
        q, s = _buffers(x, len(x) if pre else rows, 512, block, out=None if pre else out_buf)
        if not pre and rows > len(src):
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
        if pre:
            from ...backends.musa_mp31 import fused_ops

            return fused_ops.gather_to_padded_fp8(
                q, s, tok_c, dst_c, rows, pad_to_valid=pad_to_valid, out=out_buf
            )
        return q.view(torch.float8_e4m3fn), s

    def swiglu(self, gu, block, rot, src, dst, rows, *, out=None, validate_indices=True):
        if (
            gu.ndim != 2
            or gu.dtype != torch.bfloat16
            or gu.shape[1] != 4096
            or rot not in (0, 128, 256)
            or (block and rot)
            or rows < 0
        ):
            raise ValueError("invalid H2048 launch")
        _check_index_1d(src, "src", gu.device)
        _check_index_1d(dst, "dst", gu.device)
        if src is not None and dst is not None and len(src) != len(dst):
            raise ValueError("src and dst must have the same length")
        n_valid = len(src) if src is not None else (len(dst) if dst is not None else len(gu))
        if n_valid > rows:
            raise ValueError("swiglu requires n_valid <= rows")
        if src is None and n_valid > len(gu):
            raise ValueError("swiglu requires n_valid <= len(gu) when src is None")
        if validate_indices:
            _validate_range(src, 0, len(gu), "src")
            _validate_range(dst, 0, rows, "dst")
        gu = _align16(gu)
        direct = src is None and dst is None
        if direct and rows != len(gu):
            raise ValueError("direct swiglu requires rows == len(gu)")
        out_buf = _buffers(gu, rows, 2048, block, out=out) if out is not None else None
        q, s = _buffers(gu, len(gu), 2048, block, out=out_buf if direct else None)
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
        if direct:
            return q.view(torch.float8_e4m3fn), s
        from ...backends.musa_mp31 import fused_ops

        return fused_ops.gather_to_padded_fp8(q, s, src, dst, rows, out=out_buf)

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
        validate_indices=True,
    ):
        """Run SwiGLU7 + optional FWHT + FP8 quant only on valid rows, cleanly zeroing padding."""
        if (
            gu.ndim != 2
            or gu.dtype != torch.bfloat16
            or gu.shape[1] != 4096
            or rot not in (0, 128, 256)
            or (block and rot)
        ):
            raise ValueError("invalid H2048 valid-row launch")
        _check_index_1d(pad_to_src, "pad_to_src", gu.device)
        _check_index_1d(src, "src", gu.device)
        _check_index_1d(dst, "dst", gu.device)

        if pad_to_src is not None:
            m_out = len(pad_to_src) if rows is None else rows
            if m_out < 0 or len(pad_to_src) != m_out:
                raise ValueError("pad_to_src length must equal m_out")
            if same_layout and len(gu) < m_out:
                raise ValueError("same_layout requires len(gu) >= m_out")
            if validate_indices:
                _validate_range(pad_to_src, -1, len(gu), "pad_to_src")
            if not self.has_swiglu_valid:
                from ...backends.musa_mp31 import fused_ops

                out_buf = _buffers(gu, m_out, 2048, block, out=out) if out is not None else None
                p2s_long = pad_to_src.long()
                valid_dst = (p2s_long >= 0).nonzero(as_tuple=False).flatten()
                valid_src = valid_dst if same_layout else p2s_long[valid_dst]
                return fused_ops.swiglu7_fwht_quant_valid_rows(
                    gu,
                    valid_dst,
                    m_out,
                    rot_size=rot,
                    interleaved=False,
                    block=block,
                    src_rows=valid_src,
                    out=out_buf,
                )
            gu = _align16(gu)
            p2s = pad_to_src.int().contiguous()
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

        if src is not None and dst is not None and len(src) != len(dst):
            raise ValueError("src and dst must have the same length")
        n_valid = len(src) if src is not None else (len(dst) if dst is not None else len(gu))
        m_out = n_valid if rows is None else rows
        if m_out < 0 or n_valid > m_out:
            raise ValueError("swiglu_valid scatter requires n_valid <= m_out")
        if src is None and n_valid > len(gu):
            raise ValueError("swiglu_valid scatter requires n_valid <= len(gu) when src is None")
        if validate_indices:
            _validate_range(src, 0, len(gu), "src")
            _validate_range(dst, 0, m_out, "dst")
        if not self.has_swiglu_valid:
            from ...backends.musa_mp31 import fused_ops

            out_buf = _buffers(gu, m_out, 2048, block, out=out) if out is not None else None
            valid_dst = (
                torch.arange(n_valid, device=gu.device, dtype=torch.int64) if dst is None else dst.long()
            )
            valid_src = (
                torch.arange(n_valid, device=gu.device, dtype=torch.int64) if src is None else src.long()
            )
            return fused_ops.swiglu7_fwht_quant_valid_rows(
                gu,
                valid_dst,
                m_out,
                rot_size=rot,
                interleaved=False,
                block=block,
                src_rows=valid_src,
                out=out_buf,
            )
        gu = _align16(gu)
        src_c = None if src is None else src.long().contiguous()
        dst_c = None if dst is None else dst.long().contiguous()
        q, s = _buffers(gu, m_out, 2048, block, out=out)
        if m_out > n_valid:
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
        if counts.ndim != 1 or counts.is_floating_point() or counts.dtype == torch.bool:
            raise ValueError("counts must be a 1D integer tensor")
        if rows < 0 or alignment <= 0:
            raise ValueError("rows must be non-negative and alignment must be positive")
        if counts.dtype != torch.int32:
            if counts.numel() > 0:
                c64 = counts.to(torch.int64)
                if bool(((c64 < 0) | (c64 > _INT32_MAX)).any().item()):
                    raise ValueError("counts must be non-negative int32 values")
            counts_c = counts.to(torch.int32).contiguous()
        else:
            counts_c = counts.contiguous()
        num_experts = len(counts_c)
        stream = _stream(counts_c)
        if workspace is not None:
            p_counts, p_off, v_off, summary_buf = workspace.prefix_buffers(num_experts, counts_c.device)
        else:
            p_counts = counts_c.new_empty((num_experts,), dtype=torch.int32)
            p_off = counts_c.new_empty((num_experts,), dtype=torch.int32)
            v_off = counts_c.new_empty((num_experts,), dtype=torch.int32)
            summary_buf = counts_c.new_empty((3,), dtype=torch.int64)
        checked(
            self.lib.launch_layout_prefix_scan,
            counts_c.data_ptr(),
            p_counts.data_ptr(),
            p_off.data_ptr(),
            v_off.data_ptr(),
            summary_buf.data_ptr(),
            num_experts,
            int(alignment),
            stream,
        )
        m_pad, total_valid, has_error = (int(v) for v in summary_buf.tolist())
        if has_error or m_pad < 0 or m_pad > _INT32_MAX or total_valid != rows:
            raise ValueError(
                f"invalid expert counts for padded layout "
                f"(total_valid={total_valid}, rows={rows}, m_pad={m_pad}, has_error={has_error})"
            )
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
            y.ndim != 2
            or y.dtype != torch.bfloat16
            or y.shape[1] != 512
            or token_rows.numel() != weights.numel()
            or weights.numel() % 8
        ):
            raise ValueError("invalid D512 top-8 combine")
        _check_same_device(y.device, token_rows, weights)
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
