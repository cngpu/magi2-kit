"""Forward-only MP31 Block-Sparse Attention (BSA) runtime with CPU reference fallback.

Dispatch order:
  1. CPU / non-MUSA tensors (or ``force_reference=True``): exact FP32 PyTorch reference.
  2. MUSA ``mp_31``: bundled forward-only ``bsa_fwd_mp31.mu`` + ``bsa_meta.mu`` via ``mcc``.
  3. Fallback on MUSA if bundled JIT is unavailable (or ``BSA_MP31_PREFER_EXTERNAL=1``):
     pre-installed external ``bsa_mp31`` Python module.
"""

from __future__ import annotations

import ctypes
import functools
import importlib
import math
import os
import subprocess
import warnings
from typing import Optional, Tuple, Union

import torch

from ..bsa_spec import parse_block_size, validate_block_size
from .jit_build import CSRC_DIR, compile_and_load

FWD_SOURCE = CSRC_DIR / "bsa_fwd_mp31.mu"
META_SOURCE = CSRC_DIR / "bsa_meta.mu"
COMMON_HEADER = CSRC_DIR / "bsa_common.muh"

_INT32_MAX = (1 << 31) - 1
_META_SCAN_MAX_ITEMS = 262_144


def _bind_fwd(lib: ctypes.CDLL) -> ctypes.CDLL:
    vp, i32, f32 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_float
    lib.bsa_fwd_mp31_launch.argtypes = (
        [vp] * 6 + [vp, vp, vp, i32, vp, vp, vp] + [i32] * 7 + [f32, i32, i32, vp]
    )
    lib.bsa_fwd_mp31_launch.restype = i32
    return lib


def _bind_meta(lib: ctypes.CDLL) -> ctypes.CDLL:
    vp, i32 = ctypes.c_void_p, ctypes.c_int32
    lib.bsa_pack_valid_bits.argtypes = [vp, vp, i32, i32, vp]
    lib.bsa_pack_valid_bits.restype = i32
    lib.bsa_block_sizes_to_bits.argtypes = [vp, vp, i32, i32, i32, i32, vp]
    lib.bsa_block_sizes_to_bits.restype = i32
    lib.bsa_mask_count_and_scan.argtypes = [vp] * 8 + [i32, i32, i32, vp]
    lib.bsa_mask_count_and_scan.restype = i32
    lib.bsa_mask_fill_csr_csc.argtypes = [vp] * 5 + [i32, i32, i32, vp]
    lib.bsa_mask_fill_csr_csc.restype = i32
    return lib


@functools.lru_cache(maxsize=1)
def load_fwd_lib() -> Optional[ctypes.CDLL]:
    try:
        return _bind_fwd(
            compile_and_load(
                "bsa_fwd_mp31",
                ["bsa_fwd_mp31.mu"],
                headers=("bsa_common.muh",),
                use_mutlass=True,
            )
        )
    except (FileNotFoundError, OSError, RuntimeError, AttributeError, subprocess.TimeoutExpired) as exc:
        warnings.warn(f"bsa_mp31 bundled FWD JIT unavailable: {exc}", RuntimeWarning)
        return None


@functools.lru_cache(maxsize=1)
def load_meta_lib() -> Optional[ctypes.CDLL]:
    try:
        return _bind_meta(
            compile_and_load(
                "bsa_meta_mp31",
                ["bsa_meta.mu"],
                headers=(),
                use_mutlass=False,
            )
        )
    except (FileNotFoundError, OSError, RuntimeError, AttributeError, subprocess.TimeoutExpired) as exc:
        warnings.warn(f"bsa_mp31 bundled meta JIT unavailable: {exc}", RuntimeWarning)
        return None


@functools.lru_cache(maxsize=1)
def _load_external_bsa():
    for mod_name in ("bsa_mp31", "kernels.bsa_mp31"):
        try:
            mod = importlib.import_module(mod_name)
            fn = getattr(mod, "block_sparse_attention", None)
            if callable(fn):
                return fn
        except ImportError:
            continue
    return None


def _device_type(device: Optional[Union[torch.device, str]]) -> str:
    if device is None:
        return "cpu"
    if isinstance(device, torch.device):
        return device.type
    if hasattr(device, "type"):
        return str(device.type)
    return str(device).split(":", 1)[0].strip().lower()


def _is_mp31_device(device) -> bool:
    if _device_type(device) != "musa":
        return False
    musa_mod = getattr(torch, "musa", None)
    if musa_mod is None:
        return False
    try:
        cap = musa_mod.get_device_capability(device)
    except (AttributeError, NotImplementedError):
        props = musa_mod.get_device_properties(device)
        cap = (getattr(props, "major", None), getattr(props, "minor", None))
    except Exception:
        return False
    return bool(cap) and tuple(cap) == (3, 1)


def bsa_available(device: Optional[Union[torch.device, str]] = None) -> bool:
    """Return True if BSA can execute on ``device`` (CPU reference or MP31 MUSA)."""
    if _device_type(device) == "cpu":
        return True
    if not _is_mp31_device(device):
        return False
    if os.environ.get("BSA_MP31_PREFER_EXTERNAL") == "1" and _load_external_bsa() is not None:
        return True
    return load_fwd_lib() is not None or _load_external_bsa() is not None


def _stream_ptr(x: torch.Tensor) -> ctypes.c_void_p:
    if x.device.index is not None and x.device.index != torch.musa.current_device():
        raise RuntimeError("Set the current MUSA device to the tensor device before launch")
    return ctypes.c_void_p(torch.musa.current_stream(x.device).musa_stream)


def _ptr(t: Optional[torch.Tensor]) -> ctypes.c_void_p:
    return ctypes.c_void_p(0 if t is None else t.data_ptr())


def _dtype_id(dt: torch.dtype) -> int:
    if dt is torch.bfloat16:
        return 0
    if dt is torch.float16:
        return 1
    raise TypeError(f"bsa_mp31 supports torch.bfloat16 and torch.float16, got {dt}")


def _check_int32(name: str, value: int) -> None:
    if value < 0 or value > _INT32_MAX:
        raise ValueError(f"{name}={value} exceeds int32 range [0, {_INT32_MAX}]")


def _is_int_tensor(t: torch.Tensor) -> bool:
    return not t.is_floating_point() and not t.is_complex() and t.dtype != torch.bool


def _validate_bsa_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    B: int,
    H_q: int,
    H_kv: int,
    S_q: int,
    S_kv: int,
    N_q: int,
    N_kv: int,
    q2k_block_index: Optional[torch.Tensor],
    q2k_block_num: Optional[torch.Tensor],
    q2k_indptr: Optional[torch.Tensor],
    q2k_indices: Optional[torch.Tensor],
    block_mask: Optional[torch.Tensor],
    q_valid_bits: Optional[torch.Tensor],
    kv_valid_bits: Optional[torch.Tensor],
    q_work_order: Optional[torch.Tensor],
    validate_values: bool = True,
) -> None:
    if k.device != q.device or v.device != q.device:
        raise ValueError(f"Q/K/V devices must match; got Q={q.device}, K={k.device}, V={v.device}")
    if k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError(f"Q/K/V dtypes must match; got Q={q.dtype}, K={k.dtype}, V={v.dtype}")
    if k.shape[0] != B or v.shape[0] != B:
        raise ValueError(
            f"Q/K/V batch sizes must match; got Q={B}, K={k.shape[0]}, V={v.shape[0]}"
        )
    if q.shape[-1] != 128 or k.shape[-1] != 128 or v.shape != k.shape:
        raise ValueError(
            f"Expected D=128 and matching K/V shapes; got Q={tuple(q.shape)}, K={tuple(k.shape)}, V={tuple(v.shape)}"
        )
    if H_q <= 0 or H_kv <= 0 or H_q % H_kv != 0:
        raise ValueError(f"H_q ({H_q}) must be a positive multiple of H_kv ({H_kv})")

    _check_int32("B", B)
    _check_int32("H_q", H_q)
    _check_int32("H_kv", H_kv)
    _check_int32("S_q", S_q)
    _check_int32("S_kv", S_kv)
    _check_int32("N_q", N_q)
    _check_int32("N_kv", N_kv)
    _check_int32("B * H_q", B * H_q)
    total_tiles = B * H_q * N_q
    _check_int32("B * H_q * N_q", total_tiles)
    _check_int32("num_q_sub64", (S_q + 63) // 64)
    _check_int32("num_kv_sub64", (S_kv + 63) // 64)

    if (q2k_indptr is None) != (q2k_indices is None):
        raise ValueError("q2k_indptr and q2k_indices must be provided together")

    if q_valid_bits is not None:
        if q_valid_bits.device != q.device:
            raise ValueError(f"q_valid_bits device {q_valid_bits.device} != Q device {q.device}")
        if not _is_int_tensor(q_valid_bits):
            raise TypeError(f"q_valid_bits must be an integer tensor, got {q_valid_bits.dtype}")
        expected_q_bits = (B, (S_q + 63) // 64, 2)
        if tuple(q_valid_bits.shape) != expected_q_bits:
            raise ValueError(
                f"q_valid_bits shape {tuple(q_valid_bits.shape)} != expected {expected_q_bits}"
            )

    if kv_valid_bits is not None:
        if kv_valid_bits.device != q.device:
            raise ValueError(f"kv_valid_bits device {kv_valid_bits.device} != Q device {q.device}")
        if not _is_int_tensor(kv_valid_bits):
            raise TypeError(f"kv_valid_bits must be an integer tensor, got {kv_valid_bits.dtype}")
        expected_kv_bits = (B, (S_kv + 63) // 64, 2)
        if tuple(kv_valid_bits.shape) != expected_kv_bits:
            raise ValueError(
                f"kv_valid_bits shape {tuple(kv_valid_bits.shape)} != expected {expected_kv_bits}"
            )

    if q_work_order is not None:
        if q_work_order.device != q.device:
            raise ValueError(f"q_work_order device {q_work_order.device} != Q device {q.device}")
        if not _is_int_tensor(q_work_order):
            raise TypeError(f"q_work_order must be an integer tensor, got {q_work_order.dtype}")
        if q_work_order.ndim != 1 or q_work_order.shape[0] != total_tiles:
            raise ValueError(
                f"q_work_order shape {tuple(q_work_order.shape)} != expected ({total_tiles},)"
            )
        if validate_values and total_tiles > 0:
            if bool(((q_work_order < 0) | (q_work_order >= total_tiles)).any().item()):
                raise ValueError(f"q_work_order values must be in [0, {total_tiles})")
            counts = torch.bincount(q_work_order.to(torch.int64), minlength=total_tiles)
            if not bool(counts.eq(1).all().item()):
                raise ValueError("q_work_order must be a permutation of [0, B * H_q * N_q) with no duplicates")

    if block_mask is not None:
        if block_mask.device != q.device:
            raise ValueError(f"block_mask device {block_mask.device} != Q device {q.device}")
        expected_mask = (B, H_q, N_q, N_kv)
        if tuple(block_mask.shape) != expected_mask:
            raise ValueError(
                f"block_mask shape {tuple(block_mask.shape)} != expected {expected_mask}"
            )
    elif q2k_indptr is not None and q2k_indices is not None:
        if q2k_indptr.device != q.device or q2k_indices.device != q.device:
            raise ValueError(
                f"CSR routing tensors must be on Q device {q.device}; "
                f"got indptr={q2k_indptr.device}, indices={q2k_indices.device}"
            )
        if not _is_int_tensor(q2k_indptr) or not _is_int_tensor(q2k_indices):
            raise TypeError(
                f"q2k_indptr and q2k_indices must be integer tensors, got {q2k_indptr.dtype}, {q2k_indices.dtype}"
            )
        if q2k_indptr.ndim != 1 or q2k_indptr.shape[0] != total_tiles + 1:
            raise ValueError(
                f"q2k_indptr shape {tuple(q2k_indptr.shape)} != expected ({total_tiles + 1},)"
            )
        if q2k_indices.ndim != 1:
            raise ValueError(f"q2k_indices must be 1D, got shape {tuple(q2k_indices.shape)}")
        if validate_values:
            first = int(q2k_indptr[0].item())
            if first != 0:
                raise ValueError(f"q2k_indptr[0] must be 0, got {first}")
            if q2k_indptr.numel() > 1 and bool((q2k_indptr[1:] < q2k_indptr[:-1]).any().item()):
                raise ValueError("q2k_indptr must be monotonically non-decreasing")
            last = int(q2k_indptr[-1].item())
            _check_int32("q2k_indptr[-1]", last)
            if last > q2k_indices.numel():
                raise ValueError(
                    f"q2k_indptr[-1]={last} exceeds q2k_indices length {q2k_indices.numel()}"
                )
            if last > 0:
                active = q2k_indices[:last]
                if bool(((active < 0) | (active >= N_kv)).any().item()):
                    raise ValueError(f"q2k_indices entries must be in [0, {N_kv})")
    elif q2k_block_index is not None:
        if q2k_block_index.device != q.device:
            raise ValueError(
                f"q2k_block_index device {q2k_block_index.device} != Q device {q.device}"
            )
        if not _is_int_tensor(q2k_block_index):
            raise TypeError(
                f"q2k_block_index must be an integer tensor, got {q2k_block_index.dtype}"
            )
        if q2k_block_index.ndim != 4 or tuple(q2k_block_index.shape[:3]) != (B, H_q, N_q):
            raise ValueError(
                f"q2k_block_index shape {tuple(q2k_block_index.shape)} must have prefix {(B, H_q, N_q)}"
            )
        max_sel = int(q2k_block_index.shape[3])
        _check_int32("q2k_max_sel", max_sel)
        if not validate_values and q2k_block_index.dtype != torch.int32:
            raise TypeError(
                f"q2k_block_index must be torch.int32 when validate_values=False, got {q2k_block_index.dtype}"
            )
        if q2k_block_num is not None:
            if q2k_block_num.device != q.device:
                raise ValueError(
                    f"q2k_block_num device {q2k_block_num.device} != Q device {q.device}"
                )
            if not _is_int_tensor(q2k_block_num):
                raise TypeError(
                    f"q2k_block_num must be an integer tensor, got {q2k_block_num.dtype}"
                )
            if tuple(q2k_block_num.shape) != (B, H_q, N_q):
                raise ValueError(
                    f"q2k_block_num shape {tuple(q2k_block_num.shape)} != expected {(B, H_q, N_q)}"
                )
            if validate_values and q2k_block_num.numel() > 0:
                if bool(((q2k_block_num < 0) | (q2k_block_num > max_sel)).any().item()):
                    raise ValueError(f"q2k_block_num values must be in [0, {max_sel}]")
        if validate_values and q2k_block_index.numel() > 0:
            idx_vals = q2k_block_index
            bad = (idx_vals < -1) | (idx_vals >= N_kv)
            if q2k_block_num is not None:
                slot_pos = torch.arange(max_sel, device=idx_vals.device, dtype=torch.int64)
                active_slot = slot_pos < q2k_block_num.to(torch.int64).unsqueeze(-1)
                bad = bad & active_slot
            if bool(bad.any().item()):
                raise ValueError(
                    f"q2k_block_index active entries must be in [-1, {N_kv}); out-of-range values would corrupt or silently truncate in int32"
                )
    elif B > 0 and S_q > 0 and S_kv > 0:
        raise ValueError("Provide one of: q2k_block_index, (q2k_indptr, q2k_indices), or block_mask")


def _pack_valid_bits_torch(valid: torch.Tensor) -> torch.Tensor:
    if valid.ndim == 3:
        B, N, T = valid.shape
        valid_2d = valid.reshape(B, N * T)
    elif valid.ndim == 2:
        B = valid.shape[0]
        valid_2d = valid
    else:
        raise ValueError(f"valid must have shape [B, S] or [B, N, T], got {tuple(valid.shape)}")
    S = valid_2d.shape[1]
    num_sub64 = (S + 63) // 64
    pad = num_sub64 * 64 - S
    v = valid_2d.bool()
    if pad:
        v = torch.nn.functional.pad(v, (0, pad), value=False)
    v = v.view(B, num_sub64, 2, 32).to(torch.int64)
    shifts = torch.arange(32, device=valid.device, dtype=torch.int64)
    words = (v << shifts).sum(dim=-1)
    return words.to(torch.uint32).view(torch.int32).contiguous()


def _unpack_valid_bits(bits: torch.Tensor, seq_len: int) -> torch.Tensor:
    """Unpack `int32[B, num_sub64, 2]` valid bitmask into `bool[B, seq_len]`."""
    B, num_sub64, two = bits.shape
    if two != 2:
        raise ValueError(f"valid_bits must have last dim 2, got {tuple(bits.shape)}")
    words = bits.to(torch.int64) & 0xFFFFFFFF
    shifts = torch.arange(32, device=bits.device, dtype=torch.int64)
    unpacked = ((words.unsqueeze(-1) >> shifts) & 1).bool().reshape(B, num_sub64 * 64)
    return unpacked[:, :seq_len]


@torch.no_grad()
def pack_valid_bits(valid: torch.Tensor) -> torch.Tensor:
    """Pack boolean token validity `[B, S]` (or `[B, N, T]`) into `int32[B, ceil(S/64), 2]` bitmask."""
    if valid.ndim == 3:
        B, N, T = valid.shape
        valid_2d = valid.reshape(B, N * T)
    elif valid.ndim == 2:
        B = valid.shape[0]
        valid_2d = valid
    else:
        raise ValueError(f"valid must have shape [B, S] or [B, N, T], got {tuple(valid.shape)}")
    S = valid_2d.shape[1]
    num_sub64 = (S + 63) // 64
    if (
        valid.device.type == "musa"
        and B <= _INT32_MAX
        and S <= _INT32_MAX
        and num_sub64 <= _INT32_MAX
        and (meta := load_meta_lib()) is not None
    ):
        v_u8 = valid_2d.to(torch.uint8).contiguous()
        bits = torch.empty((B, num_sub64, 2), device=valid.device, dtype=torch.int32)
        rc = meta.bsa_pack_valid_bits(
            _ptr(v_u8), _ptr(bits), ctypes.c_int32(B), ctypes.c_int32(S), _stream_ptr(v_u8)
        )
        if rc != 0:
            raise RuntimeError(f"bsa_pack_valid_bits failed: musaError={rc}")
        return bits
    return _pack_valid_bits_torch(valid)


@torch.no_grad()
def block_sizes_to_valid_bits(
    block_sizes: torch.Tensor, batch_size: int, block_size: int
) -> torch.Tensor:
    """Convert `[N_blk]` or `[B, N_blk]` prefix valid token counts into `int32[B, N_blk*(block_size//64), 2]`."""
    if block_size not in (64, 128):
        raise ValueError(f"block_size must be 64 or 128, got {block_size}")
    if batch_size < 0:
        raise ValueError(f"batch_size must be non-negative, got {batch_size}")
    bs = block_sizes.to(torch.int32).contiguous()
    if bs.ndim == 1:
        N_blk = bs.shape[0]
        bcast = 1
    elif bs.ndim == 2:
        if bs.shape[0] != batch_size:
            raise ValueError(f"block_sizes batch {bs.shape[0]} != {batch_size}")
        N_blk = bs.shape[1]
        bcast = 0
    else:
        raise ValueError(f"block_sizes must be 1D [N_blk] or 2D [B, N_blk], got {tuple(bs.shape)}")

    num_sub64 = N_blk * (block_size // 64)
    if (
        bs.device.type == "musa"
        and batch_size <= _INT32_MAX
        and N_blk <= _INT32_MAX
        and batch_size * num_sub64 <= _INT32_MAX
        and (meta := load_meta_lib()) is not None
    ):
        bits = torch.empty((batch_size, num_sub64, 2), device=bs.device, dtype=torch.int32)
        rc = meta.bsa_block_sizes_to_bits(
            _ptr(bs),
            _ptr(bits),
            ctypes.c_int32(batch_size),
            ctypes.c_int32(N_blk),
            ctypes.c_int32(block_size),
            ctypes.c_int32(bcast),
            _stream_ptr(bs),
        )
        if rc != 0:
            raise RuntimeError(f"bsa_block_sizes_to_bits failed: musaError={rc}")
        return bits

    bs_2d = bs.unsqueeze(0).expand(batch_size, N_blk) if bcast else bs
    pos = torch.arange(block_size, device=bs.device, dtype=torch.int32)[None, None, :]
    valid = pos < bs_2d.unsqueeze(-1)
    return _pack_valid_bits_torch(valid)


def _can_use_native_meta_scan(dev, bh: int, n_q: int, n_kv: int) -> bool:
    """Return True iff bsa_meta.mu's two-level scan (<= 262,144 items) and int32 nnz can safely handle this mask."""
    total_q = bh * n_q
    total_k = bh * n_kv
    max_nnz = bh * n_q * n_kv
    return (
        _device_type(dev) == "musa"
        and max(total_q, total_k) <= _META_SCAN_MAX_ITEMS
        and max_nnz <= _INT32_MAX
        and bh <= _INT32_MAX
        and n_q <= _INT32_MAX
        and n_kv <= _INT32_MAX
    )


@torch.no_grad()
def build_csr_from_mask(
    block_mask: torch.Tensor,
    *,
    sort_work_order: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Build forward CSR (`q2k_indptr`, `q2k_indices`, optional `q_work_order`) from bool `[B, H, N_q, N_kv]`."""
    if block_mask.ndim != 4:
        raise ValueError(f"block_mask must be 4D [B, H, N_q, N_kv], got {tuple(block_mask.shape)}")
    B, H, N_q, N_kv = block_mask.shape
    BH = B * H
    total_q = BH * N_q
    total_k = BH * N_kv
    dev = block_mask.device

    # Native bsa_meta.mu uses a two-level Blelloch scan capped at 512 * 512 = 262,144 items;
    # fall back cleanly to PyTorch when exceeded or outside int32 limits.
    if _can_use_native_meta_scan(dev, BH, N_q, N_kv) and (meta := load_meta_lib()) is not None:
        sel_u8 = block_mask.to(torch.uint8).contiguous()
        q_cnt = torch.empty(total_q, device=dev, dtype=torch.int32)
        k_cnt = torch.empty(total_k, device=dev, dtype=torch.int32)
        q_indptr = torch.empty(total_q + 1, device=dev, dtype=torch.int32)
        k_indptr = torch.empty(total_k + 1, device=dev, dtype=torch.int32)
        q_ord = torch.empty(total_q, device=dev, dtype=torch.int32) if sort_work_order else None
        scratch_len = max(4096 + 2 * BH + 16, 2 * ((max(total_q, total_k) + 511) // 512) + 4)
        scratch = torch.empty(scratch_len, device=dev, dtype=torch.int32)
        stream = _stream_ptr(sel_u8)
        rc = meta.bsa_mask_count_and_scan(
            _ptr(sel_u8),
            _ptr(q_cnt),
            _ptr(k_cnt),
            _ptr(q_indptr),
            _ptr(k_indptr),
            _ptr(q_ord),
            ctypes.c_void_p(0),
            _ptr(scratch),
            ctypes.c_int32(BH),
            ctypes.c_int32(N_q),
            ctypes.c_int32(N_kv),
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"bsa_mask_count_and_scan failed: musaError={rc}")
        nnz = int(q_indptr[-1].item())
        q_indices = torch.empty(max(1, nnz), device=dev, dtype=torch.int32)
        if nnz > 0:
            rc = meta.bsa_mask_fill_csr_csc(
                _ptr(sel_u8),
                _ptr(q_indptr),
                _ptr(q_indices),
                _ptr(k_indptr),
                ctypes.c_void_p(0),
                ctypes.c_int32(BH),
                ctypes.c_int32(N_q),
                ctypes.c_int32(N_kv),
                stream,
            )
            if rc != 0:
                raise RuntimeError(f"bsa_mask_fill_csr_csc failed: musaError={rc}")
        return q_indptr, q_indices, q_ord

    mask_2d = block_mask.bool().reshape(total_q, N_kv)
    counts = mask_2d.sum(dim=-1, dtype=torch.int64)
    q_indptr_i64 = torch.zeros(total_q + 1, device=dev, dtype=torch.int64)
    if total_q > 0:
        q_indptr_i64[1:] = counts.cumsum(0, dtype=torch.int64)
    nnz = int(q_indptr_i64[-1].item())
    _check_int32("csr nnz", nnz)
    q_indptr = q_indptr_i64.to(torch.int32)
    nz = mask_2d.nonzero(as_tuple=False)
    q_indices = nz[:, 1].to(torch.int32).contiguous() if nz.numel() else torch.zeros(1, device=dev, dtype=torch.int32)
    q_ord = counts.argsort(descending=True, stable=True).to(torch.int32) if sort_work_order else None
    return q_indptr, q_indices, q_ord


def _routing_to_block_mask(
    B: int,
    H_q: int,
    N_q: int,
    N_kv: int,
    device: torch.device,
    *,
    block_mask: Optional[torch.Tensor] = None,
    q2k_block_index: Optional[torch.Tensor] = None,
    q2k_block_num: Optional[torch.Tensor] = None,
    q2k_indptr: Optional[torch.Tensor] = None,
    q2k_indices: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if block_mask is not None:
        return block_mask.bool().to(device)
    mask = torch.zeros((B, H_q, N_q, N_kv), device=device, dtype=torch.bool)
    if q2k_indptr is not None and q2k_indices is not None:
        indptr = q2k_indptr.to(torch.int64).reshape(B * H_q * N_q + 1)
        indices = q2k_indices.to(torch.int64).reshape(-1)
        flat = mask.view(B * H_q * N_q, N_kv)
        for row in range(B * H_q * N_q):
            lo, hi = int(indptr[row].item()), int(indptr[row + 1].item())
            if hi > lo:
                cols = indices[lo:hi]
                cols = cols[(cols >= 0) & (cols < N_kv)]
                if cols.numel():
                    flat[row, cols] = True
        return mask
    if q2k_block_index is not None:
        idx = q2k_block_index.to(device=device, dtype=torch.int64)
        max_sel = idx.shape[-1]
        if max_sel == 0 or N_kv == 0:
            return mask
        valid_slot = (idx >= 0) & (idx < N_kv)
        if q2k_block_num is not None:
            cnt = q2k_block_num.to(device=device, dtype=torch.int64).unsqueeze(-1)
            slot_pos = torch.arange(max_sel, device=device, dtype=torch.int64)
            valid_slot = valid_slot & (slot_pos < cnt)
        safe_idx = idx.clamp(0, N_kv - 1)
        # Scatter-OR via scatter_add so padding/invalid slots never overwrite a valid slot at index 0.
        counts = torch.zeros((B, H_q, N_q, N_kv), device=device, dtype=torch.int32)
        counts.scatter_add_(-1, safe_idx, valid_slot.to(torch.int32))
        return counts > 0
    raise ValueError("Provide one of: q2k_block_index, (q2k_indptr, q2k_indices), or block_mask")


@torch.no_grad()
def reference_block_sparse_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    q2k_block_index: Optional[torch.Tensor] = None,
    q2k_block_num: Optional[torch.Tensor] = None,
    q2k_indptr: Optional[torch.Tensor] = None,
    q2k_indices: Optional[torch.Tensor] = None,
    block_mask: Optional[torch.Tensor] = None,
    block_size: Union[int, Tuple[int, int]] = (128, 64),
    q_valid_bits: Optional[torch.Tensor] = None,
    kv_valid_bits: Optional[torch.Tensor] = None,
    causal: bool = False,
    softmax_scale: Optional[float] = None,
    return_lse: bool = False,
    return_lse_log2: bool = False,
):
    """Exact FP32 reference implementation of MP31 forward BSA (used on CPU and in unit tests).

    Returns natural-log FP32 ``lse`` of shape ``[B, H_q, S_q]`` matching ``bsa_fwd_mp31.mu``:
    empty or masked-out query rows produce ``out = 0`` and ``lse = -inf``.
    """
    bm, bn = parse_block_size(block_size)
    B, H_q, S_q, D = q.shape
    _, H_kv, S_kv, _ = k.shape
    if B == 0 or S_q == 0:
        out = torch.empty_like(q)
        lse = torch.empty((B, H_q, S_q), device=q.device, dtype=torch.float32)
        if return_lse_log2 or return_lse:
            return out, lse
        return out

    N_q = (S_q + bm - 1) // bm
    N_kv = (S_kv + bn - 1) // bn if S_kv > 0 else 0
    scale = (D ** -0.5) if softmax_scale is None else float(softmax_scale)
    rep = H_q // H_kv

    if S_kv == 0:
        out = torch.zeros_like(q)
        lse = torch.full((B, H_q, S_q), float("-inf"), device=q.device, dtype=torch.float32)
        if return_lse_log2 or return_lse:
            return out, lse
        return out

    bmask = _routing_to_block_mask(
        B,
        H_q,
        N_q,
        N_kv,
        q.device,
        block_mask=block_mask,
        q2k_block_index=q2k_block_index,
        q2k_block_num=q2k_block_num,
        q2k_indptr=q2k_indptr,
        q2k_indices=q2k_indices,
    )
    q_valid = _unpack_valid_bits(q_valid_bits, S_q) if q_valid_bits is not None else None
    kv_valid = _unpack_valid_bits(kv_valid_bits, S_kv) if kv_valid_bits is not None else None

    qf = q.float()
    kf = k.float().repeat_interleave(rep, dim=1) if rep > 1 else k.float()
    vf = v.float().repeat_interleave(rep, dim=1) if rep > 1 else v.float()

    out_f = torch.zeros((B, H_q, S_q, D), device=q.device, dtype=torch.float32)
    lse = torch.full((B, H_q, S_q), float("-inf"), device=q.device, dtype=torch.float32)

    # Chunk along Q blocks so reference stays memory-bounded even on larger test sequences.
    k_blk_ids = torch.arange(S_kv, device=q.device, dtype=torch.int64) // bn
    k_pos = torch.arange(S_kv, device=q.device, dtype=torch.int64)

    for qb in range(N_q):
        q0 = qb * bm
        q1 = min(q0 + bm, S_q)
        q_slice = qf[:, :, q0:q1, :]  # [B, H_q, q_len, D]
        scores = torch.matmul(q_slice, kf.transpose(-1, -2)) * scale  # [B, H_q, q_len, S_kv]

        # Expand active KV block mask for this Q block -> [B, H_q, 1, S_kv]
        tok_mask = bmask[:, :, qb, :][:, :, None, k_blk_ids].expand(B, H_q, q1 - q0, S_kv)
        if kv_valid is not None:
            tok_mask = tok_mask & kv_valid[:, None, None, :]
        if q_valid is not None:
            tok_mask = tok_mask & q_valid[:, None, q0:q1, None]
        if causal:
            q_pos = torch.arange(q0, q1, device=q.device, dtype=torch.int64)[:, None]
            tok_mask = tok_mask & (k_pos[None, :] <= q_pos)[None, None, :, :]

        has_any = tok_mask.any(dim=-1, keepdim=True)
        masked = scores.masked_fill(~tok_mask, float("-inf"))
        row_lse = torch.where(
            has_any.squeeze(-1),
            torch.logsumexp(masked, dim=-1),
            torch.full((B, H_q, q1 - q0), float("-inf"), device=q.device, dtype=torch.float32),
        )
        safe = torch.where(has_any, masked, torch.zeros_like(masked))
        probs = safe.softmax(dim=-1).masked_fill(~tok_mask, 0.0)
        out_f[:, :, q0:q1, :] = torch.matmul(probs, vf)
        lse[:, :, q0:q1] = row_lse

    out = out_f.to(q.dtype)
    if return_lse_log2:
        lse_log2 = torch.where(torch.isfinite(lse), lse / math.log(2.0), lse)
        return out, lse_log2
    if return_lse:
        return out, lse
    return out


@torch.no_grad()
def block_sparse_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q2k_block_index: Optional[torch.Tensor] = None,
    q2k_block_num: Optional[torch.Tensor] = None,
    *,
    q2k_indptr: Optional[torch.Tensor] = None,
    q2k_indices: Optional[torch.Tensor] = None,
    block_mask: Optional[torch.Tensor] = None,
    block_size: Union[int, Tuple[int, int]] = (128, 64),
    block_sizes: Optional[torch.Tensor] = None,
    variable_block_sizes: Optional[torch.Tensor] = None,
    q_block_sizes: Optional[torch.Tensor] = None,
    q_valid_bits: Optional[torch.Tensor] = None,
    kv_valid_bits: Optional[torch.Tensor] = None,
    q_work_order: Optional[torch.Tensor] = None,
    causal: bool = False,
    softmax_scale: Optional[float] = None,
    return_lse: bool = False,
    return_lse_log2: bool = False,
    force_reference: bool = False,
    validate_values: bool = True,
):
    """Forward-only Block-Sparse Attention for MP31 inference (with CPU reference fallback).

    Args:
        q: ``[B, H_q, S_q, 128]`` (or 5D ``[B, H_q, N_q, block_m, 128]``), BF16 or FP16.
        k, v: ``[B, H_kv, S_kv, 128]`` (or 5D), same dtype as ``q``, ``H_q % H_kv == 0``.
        q2k_block_index: Dense routing table ``[B, H_q, N_q, max_sel]`` int32.
        q2k_block_num: Optional active count per Q block ``[B, H_q, N_q]`` int32.
        q2k_indptr, q2k_indices: Ragged CSR routing alternative.
        block_mask: Boolean ``[B, H_q, N_q, N_kv]`` alternative.
        block_size: ``64``, ``128``, or ``(block_m, block_n)`` in ``{(64,64), (128,128), (128,64)}``.
        return_lse: Return ``(out, lse)`` where ``lse`` is natural-log FP32 ``[B, H_q, S_q]``.
        return_lse_log2: Return ``(out, lse_log2)``.
        validate_values: Validate CSR monotonicity/endpoints, ``q2k_block_num <= max_sel``, and
            ``q_work_order`` bounds before launch (default ``True``).
    """
    bm, bn = validate_block_size(block_size)
    is_5d = q.ndim == 5
    orig_q_shape = q.shape
    if is_5d:
        if k.ndim != 5 or v.ndim != 5:
            raise ValueError(
                f"5D Q requires 5D K and V; got Q.ndim={q.ndim}, K.ndim={k.ndim}, V.ndim={v.ndim}"
            )
        B, H_q, N_q_in, T_q, D = q.shape
        if T_q != bm:
            raise ValueError(f"5D Q block dim {T_q} != block_m {bm}")
        if k.shape[3] != bn or v.shape[3] != bn:
            raise ValueError(
                f"5D K/V block dim ({k.shape[3]}, {v.shape[3]}) != block_n {bn}"
            )
        q = q.reshape(B, H_q, N_q_in * T_q, D)
        k = k.reshape(k.shape[0], k.shape[1], k.shape[2] * k.shape[3], k.shape[4])
        v = v.reshape(v.shape[0], v.shape[1], v.shape[2] * v.shape[3], v.shape[4])
    elif q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            f"Expected 4D or 5D Q/K/V; got Q.ndim={q.ndim}, K.ndim={k.ndim}, V.ndim={v.ndim}"
        )
    B, H_q, S_q, D = q.shape
    _, H_kv, S_kv, _ = k.shape
    N_q = (S_q + bm - 1) // bm if S_q > 0 else 0
    N_kv = (S_kv + bn - 1) // bn if S_kv > 0 else 0

    if softmax_scale is None:
        softmax_scale = D ** -0.5

    kv_bs = block_sizes if block_sizes is not None else variable_block_sizes
    if kv_bs is not None and kv_valid_bits is None:
        kv_valid_bits = block_sizes_to_valid_bits(kv_bs, B, bn)[:, : ((S_kv + 63) // 64), :].contiguous()
    if q_block_sizes is not None and q_valid_bits is None:
        q_valid_bits = block_sizes_to_valid_bits(q_block_sizes, B, bm)[:, : ((S_q + 63) // 64), :].contiguous()

    _validate_bsa_inputs(
        q,
        k,
        v,
        B=B,
        H_q=H_q,
        H_kv=H_kv,
        S_q=S_q,
        S_kv=S_kv,
        N_q=N_q,
        N_kv=N_kv,
        q2k_block_index=q2k_block_index,
        q2k_block_num=q2k_block_num,
        q2k_indptr=q2k_indptr,
        q2k_indices=q2k_indices,
        block_mask=block_mask,
        q_valid_bits=q_valid_bits,
        kv_valid_bits=kv_valid_bits,
        q_work_order=q_work_order,
        validate_values=validate_values,
    )

    def _finish(result):
        if not is_5d:
            return result
        if return_lse or return_lse_log2:
            o, l = result
            return o.reshape(orig_q_shape), l.reshape(orig_q_shape[:-1])
        return result.reshape(orig_q_shape)

    # 1. Pure-PyTorch exact reference on CPU / non-MUSA or when forced.
    if force_reference or q.device.type != "musa":
        return _finish(
            reference_block_sparse_attention(
                q,
                k,
                v,
                q2k_block_index=q2k_block_index,
                q2k_block_num=q2k_block_num,
                q2k_indptr=q2k_indptr,
                q2k_indices=q2k_indices,
                block_mask=block_mask,
                block_size=(bm, bn),
                q_valid_bits=q_valid_bits,
                kv_valid_bits=kv_valid_bits,
                causal=causal,
                softmax_scale=softmax_scale,
                return_lse=return_lse,
                return_lse_log2=return_lse_log2,
            )
        )

    if not _is_mp31_device(q.device):
        raise RuntimeError(f"bsa_mp31 requires MP31 MUSA device (got {q.device})")

    dtype_id = _dtype_id(q.dtype)
    if B == 0 or S_q == 0 or S_kv == 0:
        out = torch.zeros_like(q)
        lse = torch.full((B, H_q, S_q), float("-inf"), device=q.device, dtype=torch.float32)
        if return_lse_log2 or return_lse:
            return _finish((out, lse))
        return _finish(out)

    # 2. Optional external pre-installed bsa_mp31 module (preferred when env var set, or fallback).
    prefer_ext = os.environ.get("BSA_MP31_PREFER_EXTERNAL") == "1"
    fwd_lib = None if prefer_ext else load_fwd_lib()
    if fwd_lib is None:
        ext_fn = _load_external_bsa()
        if ext_fn is not None:
            return _finish(
                ext_fn(
                    q,
                    k,
                    v,
                    q2k_block_index=q2k_block_index,
                    q2k_block_num=q2k_block_num,
                    q2k_indptr=q2k_indptr,
                    q2k_indices=q2k_indices,
                    block_mask=block_mask,
                    block_size=(bm, bn),
                    q_valid_bits=q_valid_bits,
                    kv_valid_bits=kv_valid_bits,
                    q_work_order=q_work_order,
                    causal=causal,
                    softmax_scale=softmax_scale,
                    return_lse=return_lse,
                    return_lse_log2=return_lse_log2,
                )
            )
        if prefer_ext:
            fwd_lib = load_fwd_lib()
    if fwd_lib is None:
        raise RuntimeError(
            "Neither bundled bsa_mp31 FWD kernel nor external bsa_mp31 module is available on MP31"
        )

    # 3. Bundled forward-only C++ kernel launch.
    q2k_max_sel = 0
    q2k_num = None
    if block_mask is not None:
        q2k_indptr, q2k_indices, q_work_order = build_csr_from_mask(block_mask, sort_work_order=True)
    elif q2k_indptr is not None and q2k_indices is not None:
        q2k_indptr = q2k_indptr.to(torch.int32).contiguous()
        q2k_indices = q2k_indices.to(torch.int32).contiguous()
    elif q2k_block_index is not None:
        q2k_indices = q2k_block_index.to(torch.int32).contiguous()
        q2k_max_sel = int(q2k_indices.shape[-1])
        q2k_indptr = None
        q2k_num = q2k_block_num.to(torch.int32).contiguous() if q2k_block_num is not None else None
    else:
        raise ValueError("Provide one of: q2k_block_index, (q2k_indptr, q2k_indices), or block_mask")

    q_c = q.contiguous()
    k_c = k.contiguous()
    v_c = v.contiguous()
    q_work_order_c = q_work_order.to(torch.int32).contiguous() if q_work_order is not None else None
    q_valid_bits_c = q_valid_bits.to(torch.int32).contiguous() if q_valid_bits is not None else None
    kv_valid_bits_c = kv_valid_bits.to(torch.int32).contiguous() if kv_valid_bits is not None else None
    out = torch.empty_like(q_c)
    lse = torch.empty((B, H_q, S_q), device=q.device, dtype=torch.float32)
    lse_log2 = torch.empty((B, H_q, S_q), device=q.device, dtype=torch.float32) if return_lse_log2 else None

    rc = fwd_lib.bsa_fwd_mp31_launch(
        _ptr(q_c),
        _ptr(k_c),
        _ptr(v_c),
        _ptr(out),
        _ptr(lse),
        _ptr(lse_log2),
        _ptr(q2k_indices),
        _ptr(q2k_indptr),
        _ptr(q2k_num),
        ctypes.c_int32(q2k_max_sel),
        _ptr(q_work_order_c),
        _ptr(q_valid_bits_c),
        _ptr(kv_valid_bits_c),
        ctypes.c_int32(B),
        ctypes.c_int32(H_q),
        ctypes.c_int32(H_kv),
        ctypes.c_int32(S_q),
        ctypes.c_int32(S_kv),
        ctypes.c_int32(bm),
        ctypes.c_int32(bn),
        ctypes.c_float(float(softmax_scale)),
        ctypes.c_int32(1 if causal else 0),
        ctypes.c_int32(dtype_id),
        _stream_ptr(q_c),
    )
    if rc != 0:
        raise RuntimeError(f"bsa_fwd_mp31_launch failed: error={rc}")

    if return_lse_log2:
        return _finish((out, lse_log2))
    if return_lse:
        return _finish((out, lse))
    return _finish(out)


BSA = block_sparse_attention

__all__ = [
    "BSA",
    "COMMON_HEADER",
    "FWD_SOURCE",
    "META_SOURCE",
    "block_sizes_to_valid_bits",
    "block_sparse_attention",
    "bsa_available",
    "build_csr_from_mask",
    "load_fwd_lib",
    "load_meta_lib",
    "pack_valid_bits",
    "parse_block_size",
    "reference_block_sparse_attention",
    "validate_block_size",
]
