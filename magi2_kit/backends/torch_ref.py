"""Exact PyTorch reference backend for MAGI-2 MoE primitives."""

from __future__ import annotations

import torch

from magi2_kit.quantize.hadamard import fwht

from .base import (
    ROUTER_SCALE,
    ROUTER_TOP_K,
    SWIGLU7_ALPHA,
    SWIGLU7_LIMIT,
    Magi2Backend,
    activation_block_k_for_kind,
    dequantize_activations_fp8,
    dequantize_weights,
    quantize_activations_fp8,
    resolve_output_dtype,
    validate_grouped_mm_inputs,
)


def reference_route(
    tokens: torch.Tensor,
    gate: torch.Tensor,
    bias: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 MAGI-2 router.

    tokens: [T, H, D] (typically [T, H, 512])
    gate:   [E, D] or [H, E, D]
    bias:   None, [E], [H, E], or [H, 1, E]
    returns (ids, weights) of shape [H, T, 8] (int64 ids, float32 weights).
    """
    if tokens.ndim != 3 or not tokens.is_floating_point():
        raise ValueError(
            f"tokens must be 3D floating [T, H, D], got shape={tuple(tokens.shape)} dtype={tokens.dtype}"
        )
    _, h, d = tokens.shape

    if gate.ndim == 2:
        num_experts, gate_d = gate.shape
        if gate_d != d:
            raise ValueError(f"gate dim {gate_d} does not match tokens dim {d}")
    elif gate.ndim == 3:
        gate_h, num_experts, gate_d = gate.shape
        if gate_h != h or gate_d != d:
            raise ValueError(f"3D gate shape {tuple(gate.shape)} incompatible with tokens [T, {h}, {d}]")
    else:
        raise ValueError(f"gate must be 2D [E, D] or 3D [H, E, D], got shape {tuple(gate.shape)}")

    if num_experts < ROUTER_TOP_K:
        raise ValueError(f"router requires at least {ROUTER_TOP_K} experts, got {num_experts}")

    x = tokens.to(torch.float32).transpose(0, 1)  # [H, T, D]
    g = gate.to(torch.float32)
    if g.ndim == 2:
        logits = torch.matmul(x, g.t())  # [H, T, E]
    else:
        logits = torch.bmm(x, g.transpose(1, 2))  # [H, T, E]

    scores = torch.sigmoid(logits)

    if bias is not None:
        b = bias.to(torch.float32)
        if b.ndim == 1:
            if b.shape[0] != num_experts:
                raise ValueError(f"1D bias length {b.shape[0]} != E ({num_experts})")
            b_view = b.view(1, 1, num_experts)
        elif b.ndim == 2:
            if tuple(b.shape) != (h, num_experts):
                raise ValueError(f"2D bias shape {tuple(b.shape)} != ({h}, {num_experts})")
            b_view = b.unsqueeze(1)
        elif b.ndim == 3:
            if tuple(b.shape) != (h, 1, num_experts):
                raise ValueError(f"3D bias shape {tuple(b.shape)} != ({h}, 1, {num_experts})")
            b_view = b
        else:
            raise ValueError(f"bias must be 1D, 2D, or 3D, got shape {tuple(b.shape)}")
        selection_scores = scores + b_view
    else:
        selection_scores = scores

    _, ids = torch.topk(selection_scores, k=ROUTER_TOP_K, dim=-1, largest=True, sorted=True)
    unbiased = scores.gather(dim=-1, index=ids)
    denom = unbiased.sum(dim=-1, keepdim=True)
    weights = (unbiased / denom.clamp_min(1e-12)) * ROUTER_SCALE
    return ids, weights


def reference_swiglu7(x: torch.Tensor) -> torch.Tensor:
    """Exact interleaved clamped SwiGLU: min(g,7)*sigmoid(1.702*min(g,7))*(clamp(u,-7,7)+1)."""
    if x.ndim < 1 or not x.is_floating_point():
        raise ValueError(
            f"swiglu7 requires floating tensor with ndim>=1, got {x.dtype} {tuple(x.shape)}"
        )
    if x.shape[-1] % 2 != 0:
        raise ValueError(
            f"swiglu7 requires even last dimension (interleaved gate/up), got {x.shape[-1]}"
        )

    g = x[..., 0::2].to(torch.float32).clamp(max=SWIGLU7_LIMIT)
    u = x[..., 1::2].to(torch.float32).clamp(min=-SWIGLU7_LIMIT, max=SWIGLU7_LIMIT)
    out = (g * torch.sigmoid(SWIGLU7_ALPHA * g)) * (u + 1.0)
    return out.to(x.dtype)


class TorchBackend(Magi2Backend):
    """Exact PyTorch reference backend (CPU/GPU/MUSA portable)."""

    name: str = "torch"

    def __init__(self, *, mate_layout=False):
        self.mate_layout = mate_layout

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
        rows, num_experts, n, _ = validate_grouped_mm_inputs(
            x, q, scale, counts, kind, rotation=rotation, a8=a8
        )
        out_dtype = resolve_output_dtype(x)

        count_list = [int(c) for c in counts.detach().to("cpu").tolist()]
        if any(c < 0 for c in count_list):
            raise ValueError("counts must be non-negative")
        total_counts = sum(count_list)
        if total_counts != rows:
            raise ValueError(f"sum(counts) ({total_counts}) must equal x.shape[0] ({rows})")

        if rows == 0:
            return torch.empty((0, n), dtype=out_dtype, device=x.device)

        x_work = fwht(x, rotation) if rotation != 0 else x

        if a8:
            block_k = activation_block_k_for_kind(kind)
            if self.mate_layout and kind == "int4_g128":
                block_k = None
                scale = scale.bfloat16()
            x_q, a_scale = quantize_activations_fp8(x_work, block_k=block_k)
            x_f32 = dequantize_activations_fp8(x_q, a_scale, block_k=block_k)
        else:
            x_f32 = x_work.float()

        out = torch.empty((rows, n), dtype=out_dtype, device=x.device)
        offset = 0
        for e in range(num_experts):
            c = count_list[e]
            if c == 0:
                continue
            w_e = dequantize_weights(
                q[e],
                tuple(s[e] for s in scale)
                if isinstance(scale, tuple)
                else None
                if scale is None
                else scale[e],
                kind,
            )
            y_e = torch.matmul(x_f32[offset : offset + c], w_e.t())
            out[offset : offset + c] = y_e.to(out_dtype)
            offset += c
        return out

    def route(
        self,
        tokens: torch.Tensor,
        gate: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return reference_route(tokens, gate, bias)

    def swiglu7(self, x: torch.Tensor) -> torch.Tensor:
        return reference_swiglu7(x)
