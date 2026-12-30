"""Moore Threads S5000 (mp31) Triton W4A16 & W4A8 grouped GEMM prototypes.

All Triton imports are strictly lazy so this module can be imported safely on
CPU-only hosts without ``triton`` or ``torch_musa`` installed.

Weight layout (shared ABI ``int4_g128``):
  - ``q``:     uint8   ``[E, N, K // 2]`` (2's complement int4; even K in low nibble, odd K in high nibble)
  - ``scale``: float16 ``[E, N, K // 128]``
  - ``counts``: int32  ``[E]`` on device (zero host-device sync in persistent kernel)

Algebraic even/odd nibble split:
  sum_k a[k] * w[k] = sum_j a[2j] * w_lo[j] + sum_j a[2j+1] * w_hi[j]
This avoids ``tl.interleave`` (not universally supported across Triton/MUSA releases)
and feeds 64-wide K tiles per 128-element group directly into mp31 Tensor Cores.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import torch

from .base import (
    quantize_activations_fp8,
    resolve_output_dtype,
    validate_grouped_mm_inputs,
)

INT4_GROUP_SIZE = 128
INT4_HALF_GROUP = INT4_GROUP_SIZE // 2
MP31_DEFAULT_NUM_MPS = 56


@dataclass(frozen=True)
class Mp31W4KernelConfig:
    """Launch configuration for mp31 persistent W4A16/W4A8 grouped GEMM."""

    block_m: int = 64
    block_n: int = 64
    group_size: int = INT4_GROUP_SIZE
    num_warps: int = 4
    num_stages: int = 2
    num_programs: int = MP31_DEFAULT_NUM_MPS


def is_triton_available() -> bool:
    """Return True if the ``triton`` package is discoverable without importing it."""
    return importlib.util.find_spec("triton") is not None


def _query_device_mp_count(device: torch.device) -> int:
    if device.type == "musa" and hasattr(torch, "musa"):
        try:
            props = torch.musa.get_device_properties(device)
            mp = int(getattr(props, "multi_processor_count", MP31_DEFAULT_NUM_MPS))
            if mp > 0:
                return mp
        except Exception:
            pass
    elif device.type == "cuda" and torch.cuda.is_available():
        try:
            props = torch.cuda.get_device_properties(device)
            mp = int(getattr(props, "multi_processor_count", MP31_DEFAULT_NUM_MPS))
            if mp > 0:
                return mp
        except Exception:
            pass
    return MP31_DEFAULT_NUM_MPS


def select_mp31_w4_config(
    rows: int,
    n: int,
    k: int,
    *,
    a8: bool,
    device: torch.device | None = None,
) -> Mp31W4KernelConfig:
    """Select mp31 tile/grid parameters for W4A16 or W4A8 grouped GEMM."""
    if k % INT4_GROUP_SIZE != 0:
        raise ValueError(f"K ({k}) must be divisible by {INT4_GROUP_SIZE}")
    block_m = 32 if rows <= 32 else 64
    block_n = 64 if n <= 64 else 128 if (a8 and n % 128 == 0) else 64
    num_programs = _query_device_mp_count(device) if device is not None else MP31_DEFAULT_NUM_MPS
    return Mp31W4KernelConfig(
        block_m=block_m,
        block_n=block_n,
        group_size=INT4_GROUP_SIZE,
        num_warps=4,
        num_stages=2,
        num_programs=num_programs,
    )


def compute_expert_starts(counts: torch.Tensor) -> torch.Tensor:
    """Compute per-expert start offsets ``[E]`` (int32) on device with zero host sync."""
    counts_i32 = counts.to(torch.int32)
    ends = torch.cumsum(counts_i32, dim=0, dtype=torch.int32)
    return ends - counts_i32


@lru_cache(maxsize=1)
def _build_triton_w4_kernels() -> tuple[Any, Any]:
    """Lazily import Triton and construct the mp31 W4A16 and W4A8 kernels."""
    from ._w4_kernels import _mp31_grouped_w4a8_kernel, _mp31_grouped_w4a16_kernel

    return _mp31_grouped_w4a16_kernel, _mp31_grouped_w4a8_kernel


def triton_grouped_w4a16(
    x: torch.Tensor,
    q: torch.Tensor,
    scale: torch.Tensor,
    counts: torch.Tensor,
    *,
    config: Mp31W4KernelConfig | None = None,
) -> torch.Tensor:
    """Launch the mp31 Triton W4A16 grouped GEMM kernel on MUSA/CUDA tensors."""
    rows, num_experts, n, k = validate_grouped_mm_inputs(
        x, q, scale, counts, "int4_g128", rotation=0, a8=False
    )
    out_dtype = resolve_output_dtype(x)
    if rows == 0:
        return torch.empty((0, n), dtype=out_dtype, device=x.device)

    if x.device.type not in ("musa", "cuda"):
        raise RuntimeError(f"triton_grouped_w4a16 requires a MUSA/CUDA device, got {x.device}")
    if not is_triton_available():
        raise RuntimeError("triton is not installed; cannot launch mp31 W4A16 kernel")

    w4a16_kernel, _ = _build_triton_w4_kernels()
    cfg = config or select_mp31_w4_config(rows, n, k, a8=False, device=x.device)

    x_in = x.contiguous()
    q_in = q.contiguous()
    s_in = scale.contiguous()
    counts_i32 = counts.to(torch.int32).contiguous()
    starts = compute_expert_starts(counts_i32)
    out = torch.empty((rows, n), dtype=out_dtype, device=x.device)

    w4a16_kernel[(cfg.num_programs,)](
        x_in,
        q_in,
        s_in,
        out,
        starts,
        counts_i32,
        num_experts,
        n,
        k // INT4_GROUP_SIZE,
        x_in.stride(0),
        x_in.stride(1),
        q_in.stride(0),
        q_in.stride(1),
        q_in.stride(2),
        s_in.stride(0),
        s_in.stride(1),
        s_in.stride(2),
        out.stride(0),
        out.stride(1),
        BLOCK_M=cfg.block_m,
        BLOCK_N=cfg.block_n,
        HALF_GROUP=INT4_HALF_GROUP,
        NUM_PROGRAMS=cfg.num_programs,
        num_warps=cfg.num_warps,
        num_stages=cfg.num_stages,
    )
    return out


def triton_grouped_w4a8(
    x: torch.Tensor,
    q: torch.Tensor,
    scale: torch.Tensor,
    counts: torch.Tensor,
    *,
    config: Mp31W4KernelConfig | None = None,
) -> torch.Tensor:
    """Launch the mp31 Triton W4A8 grouped GEMM kernel on MUSA/CUDA tensors."""
    rows, num_experts, n, k = validate_grouped_mm_inputs(
        x, q, scale, counts, "int4_g128", rotation=0, a8=True
    )
    out_dtype = resolve_output_dtype(x)
    if rows == 0:
        return torch.empty((0, n), dtype=out_dtype, device=x.device)

    if x.device.type not in ("musa", "cuda"):
        raise RuntimeError(f"triton_grouped_w4a8 requires a MUSA/CUDA device, got {x.device}")
    if not is_triton_available():
        raise RuntimeError("triton is not installed; cannot launch mp31 W4A8 kernel")

    _, w4a8_kernel = _build_triton_w4_kernels()
    cfg = config or select_mp31_w4_config(rows, n, k, a8=True, device=x.device)

    x_q, a_scale = quantize_activations_fp8(x, block_k=INT4_GROUP_SIZE)
    x_q = x_q.contiguous()
    a_scale = a_scale.contiguous()
    q_in = q.contiguous()
    s_in = scale.contiguous()
    counts_i32 = counts.to(torch.int32).contiguous()
    starts = compute_expert_starts(counts_i32)
    out = torch.empty((rows, n), dtype=out_dtype, device=x.device)

    w4a8_kernel[(cfg.num_programs,)](
        x_q,
        a_scale,
        q_in,
        s_in,
        out,
        starts,
        counts_i32,
        num_experts,
        n,
        k // INT4_GROUP_SIZE,
        x_q.stride(0),
        x_q.stride(1),
        a_scale.stride(0),
        a_scale.stride(1),
        q_in.stride(0),
        q_in.stride(1),
        q_in.stride(2),
        s_in.stride(0),
        s_in.stride(1),
        s_in.stride(2),
        out.stride(0),
        out.stride(1),
        BLOCK_M=cfg.block_m,
        BLOCK_N=cfg.block_n,
        HALF_GROUP=INT4_HALF_GROUP,
        NUM_PROGRAMS=cfg.num_programs,
        num_warps=cfg.num_warps,
        num_stages=cfg.num_stages,
    )
    return out


def simulate_mp31_w4_grouped_mm(
    x: torch.Tensor,
    q: torch.Tensor,
    scale: torch.Tensor,
    counts: torch.Tensor,
    *,
    a8: bool = False,
) -> torch.Tensor:
    """CPU/PyTorch algorithmic mirror of the mp31 Triton W4A16/W4A8 tiled kernel.

    Mirrors the exact persistent offset arithmetic, even/odd nibble unpacking,
    lossless int4->E4M3FN promotion (when ``a8=True``), and per-128-group post-dot
    scaling so the kernel math can be verified without MUSA hardware.
    """
    rows, num_experts, n, k = validate_grouped_mm_inputs(
        x, q, scale, counts, "int4_g128", rotation=0, a8=a8
    )
    out_dtype = resolve_output_dtype(x)
    if rows == 0:
        return torch.empty((0, n), dtype=out_dtype, device=x.device)

    counts_i32 = counts.to(torch.int32)
    starts = compute_expert_starts(counts_i32)
    if int(counts_i32.sum().item()) != rows:
        raise ValueError("sum(counts) must equal x.shape[0]")

    k_groups = k // INT4_GROUP_SIZE
    out = torch.empty((rows, n), dtype=out_dtype, device=x.device)

    if a8:
        x_q, a_scale = quantize_activations_fp8(x, block_k=INT4_GROUP_SIZE)
    else:
        x_q, a_scale = None, None

    for e in range(num_experts):
        c = int(counts_i32[e].item())
        if c == 0:
            continue
        start = int(starts[e].item())
        acc = torch.zeros((c, n), dtype=torch.float32, device=x.device)

        for kg in range(k_groups):
            kp0 = kg * INT4_HALF_GROUP
            kp1 = kp0 + INT4_HALF_GROUP
            packed = q[e, :, kp0:kp1].t()  # [HALF_GROUP, N]

            lo = (packed & 0x0F).to(torch.int8)
            lo = lo - ((lo & 8) << 1)
            hi = ((packed >> 4) & 0x0F).to(torch.int8)
            hi = hi - ((hi & 8) << 1)

            k0 = kg * INT4_GROUP_SIZE
            k1 = k0 + INT4_GROUP_SIZE
            w_s = scale[e, :, kg].float()

            if a8:
                assert x_q is not None and a_scale is not None
                a_even = x_q[start : start + c, k0:k1:2].float()
                a_odd = x_q[start : start + c, k0 + 1 : k1 : 2].float()
                lo_fp8 = lo.to(torch.float8_e4m3fn).float()
                hi_fp8 = hi.to(torch.float8_e4m3fn).float()
                tile_acc = torch.matmul(a_even, lo_fp8) + torch.matmul(a_odd, hi_fp8)
                a_s = a_scale[start : start + c, kg]
                acc = acc + tile_acc * (a_s.unsqueeze(-1) * w_s.unsqueeze(0))
            else:
                a_even = x[start : start + c, k0:k1:2].float()
                a_odd = x[start : start + c, k0 + 1 : k1 : 2].float()
                tile_acc = torch.matmul(a_even, lo.float()) + torch.matmul(a_odd, hi.float())
                acc = acc + tile_acc * w_s.unsqueeze(0)

        out[start : start + c] = acc.to(out_dtype)

    return out
