"""Base interface and shared ABI helpers for MAGI-2 execution backends."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch

FP8_E4M3_MAX = 448.0
ROUTER_TOP_K = 8
ROUTER_SCALE = 5.16
SWIGLU7_ALPHA = 1.702
SWIGLU7_LIMIT = 7.0
VALID_ROTATIONS = (0, 128, 256)
QUANTIZED_KINDS = ("fp8_channel", "fp8_block128", "int4_g128", "fp4_g32")
SUPPORTED_KINDS = (*QUANTIZED_KINDS, "bf16")


def unpack_int4_twos_complement(q: torch.Tensor) -> torch.Tensor:
    """Unpack uint8 packed 2's complement int4 weights (even K low nibble, odd K high nibble)."""
    if q.dtype != torch.uint8:
        raise ValueError(f"int4_g128 expects uint8 packed weights, got {q.dtype}")
    lo = (q & 0x0F).to(torch.int8)
    lo = lo - ((lo & 8) << 1)
    hi = ((q >> 4) & 0x0F).to(torch.int8)
    hi = hi - ((hi & 8) << 1)
    return torch.stack((lo, hi), dim=-1).reshape(*q.shape[:-1], q.shape[-1] * 2)


def dequantize_weights(
    q: torch.Tensor,
    scale: torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None,
    kind: str,
) -> torch.Tensor:
    """Dequantize [N, K_packed] or [E, N, K_packed] weights to FP32 [..., N, K]."""
    if q.ndim not in (2, 3):
        raise ValueError(f"expected 2D or 3D weight tensor, got shape {tuple(q.shape)}")

    if kind == "fp4_g32":
        from ..quantize.formats import dequantize_fp4

        return dequantize_fp4(q, *scale)

    if kind == "bf16":
        if q.dtype != torch.bfloat16:
            raise ValueError(f"bf16 kind expects bfloat16 weights, got {q.dtype}")
        if scale is not None:
            raise ValueError("bf16 kind expects scale=None")
        return q.float()

    if scale is None:
        raise ValueError(f"kind={kind!r} requires a non-None scale tensor")

    if kind == "fp8_channel":
        if q.dtype != torch.float8_e4m3fn:
            raise ValueError(f"fp8_channel expects float8_e4m3fn weights, got {q.dtype}")
        if scale.dtype != torch.float32:
            raise ValueError(f"fp8_channel expects float32 scale, got {scale.dtype}")
        expected_scale = (*q.shape[:-1], 1)
        if tuple(scale.shape) != expected_scale:
            raise ValueError(
                f"fp8_channel expects scale shape {expected_scale}, got {tuple(scale.shape)}"
            )
        return q.float() * scale

    if kind == "fp8_block128":
        if q.dtype != torch.float8_e4m3fn:
            raise ValueError(f"fp8_block128 expects float8_e4m3fn weights, got {q.dtype}")
        if scale.dtype != torch.float32:
            raise ValueError(f"fp8_block128 expects float32 scale, got {scale.dtype}")
        n, k = q.shape[-2], q.shape[-1]
        if n % 128 != 0 or k % 128 != 0:
            raise ValueError(f"fp8_block128 requires N and K divisible by 128, got ({n}, {k})")
        expected_scale = (*q.shape[:-2], n // 128, k // 128)
        if tuple(scale.shape) != expected_scale:
            raise ValueError(
                f"fp8_block128 expects scale shape {expected_scale}, got {tuple(scale.shape)}"
            )
        w = q.float().reshape(*q.shape[:-2], n // 128, 128, k // 128, 128)
        return (w * scale.unsqueeze(-1).unsqueeze(-3)).reshape_as(q)

    if kind == "int4_g128":
        if q.dtype != torch.uint8:
            raise ValueError(f"int4_g128 expects uint8 packed weights, got {q.dtype}")
        if scale.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError(f"int4_g128 expects FP16 or BF16 scale, got {scale.dtype}")
        k = q.shape[-1] * 2
        if k % 128 != 0:
            raise ValueError(f"int4_g128 requires unpacked K divisible by 128, got K={k}")
        expected_scale = (*q.shape[:-1], k // 128)
        if tuple(scale.shape) != expected_scale:
            raise ValueError(f"int4_g128 expects scale shape {expected_scale}, got {tuple(scale.shape)}")
        unpacked = unpack_int4_twos_complement(q).float()
        return (unpacked.unflatten(-1, (-1, 128)) * scale.float().unsqueeze(-1)).reshape(
            *q.shape[:-1], k
        )

    raise ValueError(f"unknown weight kind {kind!r}; expected one of {SUPPORTED_KINDS}")


def quantize_activations_fp8(
    x: torch.Tensor,
    *,
    block_k: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamically quantize 2D activations [rows, K] to E4M3FN with FP32 scales.

    When block_k is None, produces per-token scales [rows, 1].
    When block_k is set (e.g., 128), produces per-token group scales [rows, K // block_k].
    """
    if x.ndim != 2 or not x.is_floating_point():
        raise ValueError(f"expected 2D floating activations, got shape={tuple(x.shape)} dtype={x.dtype}")

    rows, k = x.shape
    tiny = torch.finfo(torch.float32).tiny
    x_f32 = x.float()

    if block_k is None:
        if rows == 0:
            return (
                torch.empty((0, k), dtype=torch.float8_e4m3fn, device=x.device),
                torch.empty((0, 1), dtype=torch.float32, device=x.device),
            )
        peak = x_f32.abs().amax(dim=-1, keepdim=True)
        scale = torch.where(peak == 0, 1.0, (peak / FP8_E4M3_MAX).clamp_min(tiny))
        q = (x_f32 / scale).clamp_(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        return q, scale

    if block_k <= 0 or k % block_k != 0:
        raise ValueError(f"block_k={block_k} must positively divide K={k}")
    if rows == 0:
        return (
            torch.empty((0, k), dtype=torch.float8_e4m3fn, device=x.device),
            torch.empty((0, k // block_k), dtype=torch.float32, device=x.device),
        )
    groups = x_f32.unflatten(-1, (-1, block_k))
    peak = groups.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(peak == 0, 1.0, (peak / FP8_E4M3_MAX).clamp_min(tiny))
    q = (groups / scale).clamp_(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).reshape_as(x)
    return q, scale.squeeze(-1)


def dequantize_activations_fp8(
    x_q: torch.Tensor,
    a_scale: torch.Tensor,
    *,
    block_k: int | None = None,
) -> torch.Tensor:
    """Dequantize E4M3FN activations back to FP32."""
    if block_k is None:
        return x_q.float() * a_scale
    return (x_q.float().unflatten(-1, (-1, block_k)) * a_scale.unsqueeze(-1)).reshape_as(x_q)


def activation_block_k_for_kind(kind: str) -> int | None:
    """Return activation FP8 scaling granularity along K for a weight format."""
    if kind in ("fp8_block128", "int4_g128"):
        return 128
    return None


def resolve_output_dtype(x: torch.Tensor) -> torch.dtype:
    """Return output dtype for grouped_mm (BF16 / like x)."""
    if x.dtype in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        return x.dtype
    return torch.bfloat16


def validate_grouped_mm_inputs(
    x: torch.Tensor,
    q: torch.Tensor,
    scale: torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None,
    counts: torch.Tensor,
    kind: str,
    *,
    rotation: int = 0,
    a8: bool = False,
) -> tuple[int, int, int, int]:
    """Validate grouped_mm tensor shapes, dtypes, and ABI invariants without GPU host sync.

    Returns (rows, E, N, K).
    """
    if kind not in SUPPORTED_KINDS:
        raise ValueError(f"unknown kind {kind!r}; expected one of {SUPPORTED_KINDS}")
    if rotation not in VALID_ROTATIONS:
        raise ValueError(f"rotation must be one of {VALID_ROTATIONS}, got {rotation}")
    if x.ndim != 2:
        raise ValueError(f"x must be 2D [rows, K], got shape {tuple(x.shape)}")
    if not (x.is_floating_point() or x.dtype == torch.float8_e4m3fn):
        raise ValueError(f"x must be floating point, got {x.dtype}")
    if x.dtype == torch.float8_e4m3fn and rotation != 0:
        raise ValueError("cannot apply FWHT rotation to already-FP8 activations")
    if q.ndim != 3:
        raise ValueError(f"q must be 3D [E, N, K_packed], got shape {tuple(q.shape)}")
    if counts.ndim != 1:
        raise ValueError(f"counts must be 1D [E], got shape {tuple(counts.shape)}")
    if counts.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"counts must be int32 or int64, got {counts.dtype}")

    rows, k = x.shape
    num_experts, n, k_packed = q.shape
    if counts.shape[0] != num_experts:
        raise ValueError(f"counts length ({counts.shape[0]}) must match q expert count ({num_experts})")

    expected_k = k_packed * 2 if kind in ("int4_g128", "fp4_g32") else k_packed
    if k != expected_k:
        raise ValueError(
            f"activation K ({k}) does not match unpacked weight K ({expected_k}) for kind={kind!r}"
        )
    if rotation != 0 and k % rotation != 0:
        raise ValueError(f"K ({k}) must be divisible by rotation ({rotation})")

    if kind == "bf16":
        if q.dtype != torch.bfloat16:
            raise ValueError(f"bf16 kind expects bfloat16 weights, got {q.dtype}")
        if scale is not None:
            raise ValueError("bf16 kind expects scale=None")
    elif kind == "fp8_channel":
        if q.dtype != torch.float8_e4m3fn:
            raise ValueError(f"fp8_channel expects float8_e4m3fn weights, got {q.dtype}")
        if scale is None or scale.dtype != torch.float32:
            raise ValueError("fp8_channel requires float32 scale")
        if tuple(scale.shape) != (num_experts, n, 1):
            raise ValueError(
                f"fp8_channel expects scale shape {(num_experts, n, 1)}, got {tuple(scale.shape)}"
            )
    elif kind == "fp8_block128":
        if q.dtype != torch.float8_e4m3fn:
            raise ValueError(f"fp8_block128 expects float8_e4m3fn weights, got {q.dtype}")
        if n % 128 != 0 or k % 128 != 0:
            raise ValueError(f"fp8_block128 requires N, K divisible by 128, got ({n}, {k})")
        if scale is None or scale.dtype != torch.float32:
            raise ValueError("fp8_block128 requires float32 scale")
        expected_scale = (num_experts, n // 128, k // 128)
        if tuple(scale.shape) != expected_scale:
            raise ValueError(
                f"fp8_block128 expects scale shape {expected_scale}, got {tuple(scale.shape)}"
            )
    elif kind == "fp4_g32":
        if q.dtype != torch.int8 or k % 32 or not isinstance(scale, tuple) or len(scale) != 2:
            raise ValueError("FP4 requires packed int8 and E8M0 plus channel scales")
        g, c = scale
        if (
            g.shape != (num_experts, n, k // 32)
            or g.dtype != torch.uint8
            or c.shape != (num_experts, n)
            or c.dtype != torch.float32
        ):
            raise ValueError("invalid E8M0 or FP32 channel scale")
    elif kind == "int4_g128":
        if q.dtype != torch.uint8:
            raise ValueError(f"int4_g128 expects uint8 packed weights, got {q.dtype}")
        if k % 128 != 0:
            raise ValueError(f"int4_g128 requires K divisible by 128, got K={k}")
        if scale is None or scale.dtype != torch.float16:
            raise ValueError("int4_g128 requires float16 scale")
        expected_scale = (num_experts, n, k // 128)
        if tuple(scale.shape) != expected_scale:
            raise ValueError(f"int4_g128 expects scale shape {expected_scale}, got {tuple(scale.shape)}")

    if not isinstance(a8, bool):
        raise ValueError(f"a8 must be a bool, got {type(a8).__name__}")

    return rows, num_experts, n, k


def padded_counts(counts: torch.Tensor, alignment: int) -> torch.Tensor:
    """Round each expert row count up to a multiple of ``alignment``."""
    if alignment <= 1:
        return counts
    return ((counts + alignment - 1) // alignment) * alignment


def padded_rows(counts: torch.Tensor, alignment: int) -> int:
    """Return total rows after rounding each expert count up to ``alignment``."""
    return int(padded_counts(counts, alignment).sum().item())


class Magi2Backend(ABC):
    """Abstract execution backend for MAGI-2 MoE kernels."""

    name: str = "base"

    def alignment(self, kind: str, *, a8: bool = True) -> int:
        """Per-expert row alignment required by this backend for ``kind`` (1 if unpadded)."""
        del kind, a8
        return 1

    @abstractmethod
    def grouped_mm(
        self,
        x: torch.Tensor,
        q: torch.Tensor,
        scale: torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None,
        counts: torch.Tensor,
        kind: str,
        *,
        rotation: int = 0,
        a8: bool = False,
    ) -> torch.Tensor:
        """Execute expert-grouped matrix multiplication on rows sorted by expert."""

    @abstractmethod
    def route(
        self,
        tokens: torch.Tensor,
        gate: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute MAGI-2 FP32 sigmoid top-8 routing with bias for selection only."""

    @abstractmethod
    def swiglu7(self, x: torch.Tensor) -> torch.Tensor:
        """Compute MAGI-2 interleaved clamped SwiGLU activation."""
