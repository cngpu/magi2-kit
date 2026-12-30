"""Moore Threads S5000 (MUSA / mp31) backend with MATE BF16, DeepGEMM FP8 & Triton W4 hooks.

All hardware-specific libraries (``torch_musa``, ``triton``, ``mate``, ``deep_gemm``)
are imported lazily so ``magi2_kit.backends`` remains fully usable on CPU-only systems.
"""

from __future__ import annotations

import importlib
import importlib.util
from typing import Any, Callable

import torch

from magi2_kit.quantize.hadamard import fwht

from .base import (
    Magi2Backend,
    quantize_activations_fp8,
    resolve_output_dtype,
    validate_grouped_mm_inputs,
)
from .torch_ref import TorchBackend, reference_route, reference_swiglu7
from .triton_w4 import (
    is_triton_available,
    triton_grouped_w4a8,
    triton_grouped_w4a16,
)

DEEPGEMM_FP8_CANDIDATES = ("m_grouped_fp8_gemm_nt_contiguous",)


def _find_spec_safe(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError):
        return False


def is_musa_device_available() -> bool:
    """Return True if ``torch.musa`` is registered and reports an active MUSA device."""
    if not hasattr(torch, "musa"):
        return False
    try:
        return bool(torch.musa.is_available())
    except Exception:
        return False


def counts_to_m_indices(counts: torch.Tensor, *, total_rows: int | None = None) -> torch.Tensor:
    """Expand expert row counts ``[E]`` into per-row expert ids ``[rows]`` (int32) on device."""
    if counts.ndim != 1:
        raise ValueError(f"counts must be 1D, got shape {tuple(counts.shape)}")
    num_experts = counts.shape[0]
    experts = torch.arange(num_experts, device=counts.device, dtype=torch.int32)
    return torch.repeat_interleave(experts, counts.to(torch.int64), output_size=total_rows)


def pad_grouped_for_deepgemm(
    x_q: torch.Tensor,
    a_scale: torch.Tensor,
    counts: torch.Tensor,
    *,
    alignment: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Pad each expert's row segment to a multiple of ``alignment`` for DeepGEMM contiguous layout.

    Returns ``(x_q_pad, a_scale_pad, m_indices_pad, unpad_indices)``.
    When ``alignment <= 1`` or every count is already aligned, returns zero-copy inputs
    with ``unpad_indices=None``. Padding rows receive ``m_indices == -1``.
    """
    rows, k = x_q.shape
    if alignment <= 1:
        return x_q, a_scale, counts_to_m_indices(counts, total_rows=rows), None

    counts_i64 = counts.to(torch.int64)
    if bool(((counts_i64 % alignment) == 0).all().item()):
        return x_q, a_scale, counts_to_m_indices(counts, total_rows=rows), None

    count_list = counts_i64.detach().to("cpu").tolist()
    if any(c < 0 for c in count_list):
        raise ValueError("counts must be non-negative")
    padded_counts = [((c + alignment - 1) // alignment) * alignment if c > 0 else 0 for c in count_list]
    total_padded = sum(padded_counts)
    num_k_groups = a_scale.shape[1]

    x_pad = torch.zeros((total_padded, k), dtype=x_q.dtype, device=x_q.device)
    s_pad = torch.ones((total_padded, num_k_groups), dtype=a_scale.dtype, device=a_scale.device)
    m_indices = torch.full((total_padded,), -1, dtype=torch.int32, device=x_q.device)
    unpad_chunks: list[torch.Tensor] = []

    src_off = 0
    dst_off = 0
    for e, (c, pc) in enumerate(zip(count_list, padded_counts)):
        if c == 0:
            continue
        x_pad[dst_off : dst_off + c] = x_q[src_off : src_off + c]
        s_pad[dst_off : dst_off + c] = a_scale[src_off : src_off + c]
        m_indices[dst_off : dst_off + c] = e
        unpad_chunks.append(torch.arange(dst_off, dst_off + c, dtype=torch.int64, device=x_q.device))
        src_off += c
        dst_off += pc

    unpad_indices = (
        torch.cat(unpad_chunks, dim=0)
        if unpad_chunks
        else torch.empty((0,), dtype=torch.int64, device=x_q.device)
    )
    if unpad_indices.numel() != rows:
        raise ValueError(f"sum(counts) ({unpad_indices.numel()}) must equal x.shape[0] ({rows})")
    return x_pad, s_pad, m_indices, unpad_indices


def _resolve_lazy_symbol(
    module_names: tuple[str, ...], symbol_names: tuple[str, ...]
) -> Callable[..., Any] | None:
    """Lazily import the first available module and resolve the first matching callable."""
    for mod_name in module_names:
        if not _find_spec_safe(mod_name):
            continue
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue
        for sym in symbol_names:
            fn = getattr(mod, sym, None)
            if callable(fn):
                return fn
    return None


class DeepGemmFp8Hook:
    """Lazy dispatch hook for DeepGEMM block-128 FP8 grouped GEMM."""

    def __init__(
        self,
        fn: Callable[..., Any] | None = None,
        *,
        align_m: int = 128,
    ) -> None:
        self._fn = fn
        self._probed = fn is not None
        self.align_m = align_m

    def resolve(self) -> Callable[..., Any] | None:
        if not self._probed:
            self._fn = _resolve_lazy_symbol(
                ("deep_gemm", "mt_deep_gemm"),
                DEEPGEMM_FP8_CANDIDATES,
            )
            self._probed = True
        return self._fn

    def is_available(self) -> bool:
        if self._fn is not None:
            return True
        if self._probed:
            return False
        return any(_find_spec_safe(m) for m in ("deep_gemm", "mt_deep_gemm"))

    def __call__(
        self,
        x: torch.Tensor,
        q: torch.Tensor,
        scale: torch.Tensor,
        counts: torch.Tensor,
        *,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        fn = self.resolve()
        if fn is None:
            raise RuntimeError("DeepGEMM FP8 grouped GEMM hook is unavailable")

        x_q, a_scale = quantize_activations_fp8(x, block_k=128)
        x_pad, s_pad, m_indices, unpad_indices = pad_grouped_for_deepgemm(
            x_q, a_scale, counts, alignment=self.align_m
        )
        out_pad = torch.empty((x_pad.shape[0], q.shape[1]), dtype=torch.bfloat16, device=x.device)
        res = fn(
            (x_pad.contiguous(), s_pad.contiguous()),
            (q.contiguous(), scale.contiguous()),
            out_pad,
            m_indices,
        )
        result_pad = out_pad if res is None else res
        result = result_pad if unpad_indices is None else result_pad.index_select(0, unpad_indices)
        return result.to(out_dtype)


class MusaBackend(Magi2Backend):
    """Moore Threads S5000 (mp31) backend with lazy MATE/DeepGEMM/Triton dispatch."""

    name: str = "musa"

    def __init__(
        self,
        *,
        fallback: Magi2Backend | None = None,
        allow_fallback: bool = True,
        mate_hook: Callable[..., Any] | None = None,
        channel_gemm_hook: Callable[..., Any] | None = None,
        deepgemm_hook: Callable[..., Any] | None = None,
        triton_w4_hook: Callable[..., torch.Tensor] | None = None,
        deepgemm_align_m: int = 128,
        prefer_mate: bool = True,
    ) -> None:
        self.prefer_mate = prefer_mate
        self._fallback = fallback if fallback is not None else TorchBackend()
        self._allow_fallback = allow_fallback
        self._mate = mate_hook
        self._channel_gemm = channel_gemm_hook
        self._deepgemm = DeepGemmFp8Hook(deepgemm_hook, align_m=deepgemm_align_m)
        self._triton_w4_hook = triton_w4_hook
        self._has_injected_deepgemm = deepgemm_hook is not None

    def capabilities(self) -> dict[str, bool]:
        """Inspect available MUSA / kernel libraries without eager hardware imports."""
        return {
            "torch_musa": _find_spec_safe("torch_musa"),
            "musa_device": is_musa_device_available(),
            "triton": is_triton_available(),
            "mate": self._mate is not None or _find_spec_safe("mate"),
            "deep_gemm": self._deepgemm.is_available(),
            "allow_fallback": self._allow_fallback,
        }

    def _can_run_musa_kernel(self, x: torch.Tensor) -> bool:
        return x.device.type == "musa" and is_musa_device_available()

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
        rows, _, n, _ = validate_grouped_mm_inputs(x, q, scale, counts, kind, rotation=rotation, a8=a8)
        out_dtype = resolve_output_dtype(x)
        if rows == 0:
            return torch.empty((0, n), dtype=out_dtype, device=x.device)

        on_musa = self._can_run_musa_kernel(x)

        if on_musa and self.prefer_mate and _find_spec_safe("mate"):
            from mate import gemm

            from .musa_mp31 import mate_mm

            if kind == "bf16" and not a8 or kind in ("int4_g128", "fp4_g32", "fp8_block128") and a8:
                return mate_mm(gemm, fwht(x, rotation) if rotation else x, q, scale, counts, kind)

        if kind == "fp8_channel" and a8 and self._channel_gemm is not None:
            a, a_scale = quantize_activations_fp8(fwht(x, rotation) if rotation else x)
            ends = counts.to(x.device).cumsum(0, dtype=torch.int32)
            return self._channel_gemm(a, q, ends, a_scale, scale).to(out_dtype)

        if kind == "int4_g128":
            assert scale is not None
            if self._triton_w4_hook is not None:
                x_rot = fwht(x, rotation) if rotation != 0 else x
                res = self._triton_w4_hook(x_rot, q, scale, counts, a8=a8)
                return res.to(out_dtype)
            if on_musa and is_triton_available():
                x_rot = fwht(x, rotation) if rotation != 0 else x
                if a8:
                    return triton_grouped_w4a8(x_rot, q, scale, counts)
                return triton_grouped_w4a16(x_rot, q, scale, counts)

        elif kind == "fp8_block128" and a8:
            assert scale is not None
            if self._has_injected_deepgemm or (on_musa and self._deepgemm.resolve() is not None):
                x_rot = fwht(x, rotation) if rotation != 0 else x
                return self._deepgemm(x_rot, q, scale, counts, out_dtype=out_dtype)

        elif kind == "bf16" and not a8 and self._mate is not None:
            x_rot = fwht(x, rotation) if rotation else x
            out = x.new_empty((rows, n), dtype=torch.bfloat16)
            indices = counts_to_m_indices(counts, total_rows=rows)
            value = self._mate(x_rot.bfloat16().contiguous(), q.contiguous(), out, indices)
            return (out if value is None else value).to(out_dtype)

        if self._allow_fallback:
            return self._fallback.grouped_mm(x, q, scale, counts, kind, rotation=rotation, a8=a8)

        raise RuntimeError(
            f"MusaBackend has no active hardware kernel or hook for kind={kind!r}, "
            f"a8={a8}, device={x.device} (capabilities={self.capabilities()})"
        )

    def route(
        self,
        tokens: torch.Tensor,
        gate: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            self.prefer_mate
            and bias is not None
            and gate.shape[-2] == 256
            and self._can_run_musa_kernel(tokens)
            and _find_spec_safe("mate")
        ):
            import mate

            from .musa_mp31 import mate_route

            if hasattr(mate, "moe_fused_gate"):
                return mate_route(mate.moe_fused_gate, tokens, gate, bias)
        return reference_route(tokens, gate, bias)

    def swiglu7(self, x: torch.Tensor) -> torch.Tensor:
        return reference_swiglu7(x)
