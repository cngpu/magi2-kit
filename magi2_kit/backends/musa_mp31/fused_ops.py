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
