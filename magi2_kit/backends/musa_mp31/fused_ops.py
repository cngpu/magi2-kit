"""FP32 epilogues with a single final E4M3FN rounding. CPU is the reference path."""

from importlib.util import find_spec

import torch

from ...quantize.hadamard import fwht
from ..base import quantize_activations_fp8
from ..torch_ref import reference_swiglu7


def _triton(x):
    return x.device.type in ("musa", "cuda") and find_spec("triton") is not None


def _check(x, rot):
    if x.ndim != 2 or not x.is_floating_point() or x.shape[1] == 0:
        raise ValueError("expected a floating matrix")
    if rot not in (0, 128, 256) or (rot and x.shape[1] % rot):
        raise ValueError("rotation must be 0, 128 or 256 and divide the width")


def _index(index, x, n):
    if index is None:
        return None
    if index.shape != (n,) or index.device != x.device or index.dtype not in (torch.int32, torch.int64):
        raise ValueError("expected one integer index per routed row on the data device")
    return index.contiguous()


def rotate_input(x_src, rot_size):
    """Rotate each unique source row once, before the top-8 expansion."""
    _check(x_src, rot_size)
    if not rot_size:
        return x_src
    if not _triton(x_src) or not len(x_src):
        return fwht(x_src.float(), rot_size)
    from ._triton import rotate

    out = torch.empty(x_src.shape, device=x_src.device, dtype=torch.float32)
    rotate[(x_src.numel() // rot_size,)](x_src.contiguous(), out, rot_size, num_warps=4)
    return out


def _project(x, *, swiglu=False, interleaved=True, rot=0, block=False, src=None, dst=None, rows=None):
    _check(x, rot)
    width = x.shape[1] // 2 if swiglu else x.shape[1]
    if (swiglu and x.shape[1] % 2) or (rot and width % rot) or (block and width % 128):
        raise ValueError("projection width is incompatible with activation quantization")
    n = len(src) if src is not None else len(x)
    rows = n if rows is None else rows
    src = _index(src, x, n)
    dst = _index(dst, x, n)
    if rows < n or (rows != n and dst is None):
        raise ValueError("invalid padded row count")
    if not _triton(x):
        a = x if src is None else x.index_select(0, src)
        a = a.float()
        if swiglu:
            if not interleaved:
                a = a.unflatten(-1, (2, -1)).transpose(1, 2).flatten(1)
            a = reference_swiglu7(a)
        if rot:
            a = fwht(a, rot)
        if dst is not None:
            a = a.new_zeros((rows, width)).index_copy_(0, dst.long(), a)
        return quantize_activations_fp8(a, block_k=128 if block else None)

    tile = 128 if block else width
    if tile & (tile - 1) or tile > 4096:
        raise ValueError("Triton projection requires power-of-two tiles <=4096")
    q = torch.empty((rows, width), device=x.device, dtype=torch.uint8)
    scale = torch.empty((rows, width // tile), device=x.device, dtype=torch.float32)
    if dst is not None and rows != n:
        q.zero_()
        scale.fill_(1.0)
    q = q.view(torch.float8_e4m3fn)
    if n:
        from ._triton import project

        project[(n, width // tile)](
            x.contiguous(),
            q,
            scale,
            src,
            dst,
            width,
            tile,
            swiglu,
            interleaved,
            rot,
            num_warps=4 if tile <= 512 else 8,
        )
    return q, scale


def fused_swiglu7_fp8_block128(gu, *, interleaved=True, src_idx=None):
    return _project(gu, swiglu=True, interleaved=interleaved, block=True, src=src_idx)


def fused_swiglu7_fwht_fp8_token(gu, rot_size=0, *, interleaved=True, pad_dst_idx=None, M_pad=None):
    return _project(gu, swiglu=True, interleaved=interleaved, rot=rot_size, dst=pad_dst_idx, rows=M_pad)


def gather_to_padded_fp8(
    q_x,
    s_x,
    tok_idx,
    dst_row,
    m_pad,
    *,
    pad_to_valid=None,
    out=None,
):
    """Gather pre-quantized FP8 rows directly into padded slots (CPU / --no-native fallback).

    Bit-exact equivalent of ``_remap((q_x, s_x), tok_idx, dst_row, m_pad)``:
    valid padded slots receive ``(q_x[tok_idx[v]], s_x[tok_idx[v]])``, while
    padding slots receive FP8 zero activations and ``1.0`` FP32 scales.
    """
    if q_x.ndim != 2 or q_x.dtype not in (torch.float8_e4m3fn, torch.uint8):
        raise ValueError("expected 2D float8_e4m3fn or uint8 quantized activations")
    if s_x.ndim != 2 or s_x.dtype != torch.float32 or s_x.shape[0] != q_x.shape[0]:
        raise ValueError("expected 2D float32 scales matching q_x rows")
    if m_pad < 0:
        raise ValueError("m_pad must be non-negative")
    q_u8 = q_x.view(torch.uint8)
    dim = q_u8.shape[1]
    scale_cols = s_x.shape[1]
    if out is not None:
        out_q, out_s = out
        if out_q.shape != (m_pad, dim) or out_q.dtype != torch.uint8:
            raise ValueError("invalid preallocated out_q buffer")
        if out_s.shape != (m_pad, scale_cols) or out_s.dtype != torch.float32:
            raise ValueError("invalid preallocated out_s buffer")
    else:
        out_q = q_u8.new_empty((m_pad, dim), dtype=torch.uint8)
        out_s = s_x.new_empty((m_pad, scale_cols), dtype=torch.float32)

    if m_pad == 0:
        return out_q.view(torch.float8_e4m3fn), out_s

    if dst_row is None and pad_to_valid is not None:
        p2v = pad_to_valid.long()
        valid_mask = p2v >= 0
        dst_long = valid_mask.nonzero(as_tuple=False).flatten()
        valid_ids = p2v[dst_long]
        src_long = valid_ids if tok_idx is None else tok_idx.long().index_select(0, valid_ids)
    else:
        n_valid = (
            len(tok_idx)
            if tok_idx is not None
            else (len(dst_row) if dst_row is not None else len(q_u8))
        )
        src_long = None if tok_idx is None else tok_idx.long()
        dst_long = (
            torch.arange(n_valid, device=q_u8.device, dtype=torch.int64)
            if dst_row is None
            else dst_row.long()
        )

    n_valid = len(dst_long)
    if n_valid < m_pad:
        out_q.zero_()
        out_s.fill_(1.0)
    if n_valid:
        gathered_q = q_u8 if src_long is None else q_u8.index_select(0, src_long)
        gathered_s = s_x if src_long is None else s_x.index_select(0, src_long)
        out_q.index_copy_(0, dst_long, gathered_q)
        out_s.index_copy_(0, dst_long, gathered_s)
    return out_q.view(torch.float8_e4m3fn), out_s


def swiglu7_fwht_quant_valid_rows(
    gu,
    valid_rows,
    m_pad,
    rot_size=0,
    *,
    interleaved=False,
    block=False,
    src_rows=None,
    out=None,
):
    """Run SwiGLU7 + optional FWHT + FP8 quant ONLY on valid rows, zeroing padding rows.

    Never reads padding rows of ``gu``, so garbage/NaN values in padding slots of
    ``gu`` cannot propagate into ``act_pad`` or ``act_scale_pad``.
    """
    _check(gu, rot_size)
    if gu.shape[1] % 2:
        raise ValueError("SwiGLU7 requires even gate+up width")
    width = gu.shape[1] // 2
    if (rot_size and width % rot_size) or (block and width % 128):
        raise ValueError("projection width is incompatible with activation quantization")
    if m_pad < 0:
        raise ValueError("m_pad must be non-negative")
    if valid_rows is None:
        return _project(
            gu,
            swiglu=True,
            interleaved=interleaved,
            rot=rot_size,
            block=block,
            src=src_rows,
            dst=None,
            rows=m_pad,
        )
    valid_idx = _index(valid_rows, gu, len(valid_rows))
    n_valid = len(valid_idx)
    if m_pad < n_valid:
        raise ValueError("m_pad must be >= len(valid_rows)")
    if src_rows is None:
        if len(gu) == m_pad:
            src_idx = valid_idx
        elif len(gu) == n_valid:
            src_idx = None
        else:
            raise ValueError("gu row count must match m_pad (symmetric) or len(valid_rows)")
    else:
        src_idx = _index(src_rows, gu, n_valid)

    scale_cols = width // 128 if block else 1
    if m_pad == 0:
        if out is not None:
            return out[0].view(torch.float8_e4m3fn), out[1]
        return (
            gu.new_empty((0, width), dtype=torch.float8_e4m3fn),
            gu.new_empty((0, scale_cols), dtype=torch.float32),
        )

    if _triton(gu) and out is None:
        return _project(
            gu,
            swiglu=True,
            interleaved=interleaved,
            rot=rot_size,
            block=block,
            src=src_idx,
            dst=valid_idx,
            rows=m_pad,
        )

    if out is not None:
        out_q, out_s = out
        if out_q.shape != (m_pad, width) or out_q.dtype != torch.uint8:
            raise ValueError("invalid preallocated out_q buffer")
        if out_s.shape != (m_pad, scale_cols) or out_s.dtype != torch.float32:
            raise ValueError("invalid preallocated out_s buffer")
    else:
        out_q = gu.new_empty((m_pad, width), dtype=torch.uint8)
        out_s = gu.new_empty((m_pad, scale_cols), dtype=torch.float32)

    if n_valid < m_pad:
        out_q.zero_()
        out_s.fill_(1.0)
    if n_valid:
        a = gu if src_idx is None else gu.index_select(0, src_idx.long())
        a = a.float()
        if not interleaved:
            a = a.unflatten(-1, (2, -1)).transpose(1, 2).flatten(1)
        a = reference_swiglu7(a)
        if rot_size:
            a = fwht(a, rot_size)
        q_valid, s_valid = quantize_activations_fp8(a, block_k=128 if block else None)
        dst_long = valid_idx.long()
        out_q.index_copy_(0, dst_long, q_valid.view(torch.uint8))
        out_s.index_copy_(0, dst_long, s_valid)
    return out_q.view(torch.float8_e4m3fn), out_s


def fused_gather_fwht_pad_fp8_token(x_src, sorted_tok, pad_dst_idx, M_pad, rot_size=0):
    x = rotate_input(x_src, rot_size)
    return _project(x, src=sorted_tok, dst=pad_dst_idx, rows=M_pad)


def fused_gather_fp8_block128(x_src, sorted_tok):
    return _project(x_src, src=sorted_tok, block=True)


def fused_unpad_weighted_combine(
    y_pad, pad_dst_idx, sorted_tok, sorted_probs, num_tokens, *, order_inv=None
):
    """order_inv maps token-major top-k slots to sorted, unpadded row numbers."""
    _check(y_pad, 0)
    n = len(sorted_tok)
    sorted_tok = _index(sorted_tok, y_pad, n)
    pad_dst_idx = _index(pad_dst_idx, y_pad, n)
    order_inv = _index(order_inv, y_pad, n)
    if sorted_probs.shape != (n,) or sorted_probs.device != y_pad.device or num_tokens < 0:
        raise ValueError("invalid combine input")
    if (pad_dst_idx is None and len(y_pad) != n) or (order_inv is not None and n != num_tokens * 8):
        raise ValueError("expected a top-8 permutation or explicit ragged indices")
    d = y_pad.shape[1]
    if not n:
        return y_pad.new_zeros((num_tokens, d), dtype=torch.bfloat16)
    probs = sorted_probs.float().contiguous()
    if _triton(y_pad) and order_inv is not None:
        from ._triton import combine

        result = y_pad.new_empty((num_tokens, d), dtype=torch.bfloat16)
        combine[(num_tokens, (d + 255) // 256)](
            y_pad.contiguous(), pad_dst_idx, order_inv, probs, result, d, 256, num_warps=4
        )
        return result
    if _triton(y_pad):
        from ._triton import combine_ragged

        result = y_pad.new_zeros((num_tokens, d), dtype=torch.float32)
        combine_ragged[(n, (d + 255) // 256)](
            y_pad.contiguous(), pad_dst_idx, sorted_tok, probs, result, d, 256, num_warps=4
        )
        return result.bfloat16()
    data = y_pad if pad_dst_idx is None else y_pad.index_select(0, pad_dst_idx)
    weighted = data.float() * probs[:, None]
    if order_inv is not None:
        return weighted.index_select(0, order_inv).view(num_tokens, 8, d).sum(1).bfloat16()
    return weighted.new_zeros((num_tokens, d)).index_add_(0, sorted_tok, weighted).bfloat16()
