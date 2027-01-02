"""MATE 0.2.7 mp_31 calls. Keep transport alignment separate from checkpoint layout."""

from contextlib import nullcontext

import torch

from ..base import padded_counts, quantize_activations_fp8
from ..musa import MusaBackend
from . import fused_ops
from .sparse_attn import SparseAttnConfig, SparseStepState, bsa_attention

ALIGN = {"fp4_g32": 256, "int4_g128": 128, "fp8_block128": 1}
_NULL_CTX = nullcontext()


def _stage(profiler, name: str, device=None):
    return _NULL_CTX if profiler is None else profiler.stage(name, device)


def _layout(counts, rows, kind):
    alignment = ALIGN[kind]
    if alignment == 1:
        return counts, None, rows
    padded = padded_counts(counts, alignment)
    m_pad = int(padded.sum().item())
    e = torch.arange(len(counts), device=counts.device, dtype=torch.int32)
    ids = torch.repeat_interleave(e, padded, output_size=m_pad)
    gap = padded - counts
    before = gap.cumsum(0) - gap
    index = torch.arange(rows, device=counts.device) + torch.repeat_interleave(
        before, counts, output_size=rows
    )
    return ids, index, m_pad


def _prepared(gemm, lhs, q, scale, layout, kind):
    output = q.new_empty((len(lhs[0]), q.shape[1]), dtype=torch.bfloat16)
    if kind == "fp8_block128":
        gemm.ragged_m_moe_gemm_8bit(
            lhs,
            (q, scale.contiguous()),
            layout,
            output,
            scale_granularity_mnk=(1, 128, 128),
            gemm_mode="per_expert",
            major_a_mode="K",
            major_b_mode="K",
        )
    else:
        fp4 = kind == "fp4_g32"
        factors = (
            tuple(r.contiguous() for r in scale)
            if fp4
            else (scale if scale.dtype == torch.bfloat16 else scale.bfloat16()).contiguous()
        )
        gemm.ragged_moe_gemm_mixed_dtype(
            lhs,
            (q.view(torch.int8), factors),
            layout,
            output,
            alignment_m=ALIGN[kind],
            mixed_dtype="fp4fp8" if fp4 else "s4fp8",
            a_quant_recipe=(1, -1),
            b_quant_recipe=(1, 32 if fp4 else 128),
        )
    return output


def mate_mm(gemm, x, q, scale, counts, kind):
    counts = counts.to(device=x.device, dtype=torch.int32).contiguous()
    q = q.contiguous()
    if kind == "bf16":
        output = x.new_empty((len(x), q.shape[1]), dtype=torch.bfloat16)
        gemm.ragged_m_moe_gemm_16bit(
            x.bfloat16().contiguous(),
            q,
            counts,
            output,
            gemm_mode="per_expert",
            major_a_mode="K",
            major_b_mode="K",
        )
        return output.to(x.dtype)
    if kind not in ALIGN:
        raise ValueError(f"unsupported MATE format {kind}")
    layout, index, m = _layout(counts, len(x), kind)
    a, s = quantize_activations_fp8(x, block_k=128 if index is None else None)
    if index is not None:
        buf = x.new_zeros((m, x.shape[1]), dtype=torch.uint8)
        a = buf.index_copy_(0, index, a.view(torch.uint8)).view(torch.float8_e4m3fn)
        s = s.new_ones((m, 1)).index_copy_(0, index, s)
    output = _prepared(gemm, (a, s), q, scale, layout, kind)
    return (output if index is None else output.index_select(0, index)).to(x.dtype)


def fused_routed(gemm, x, counts, order, weights, bank, rotation, *, native=None, profiler=None):
    """Feed quantized epilogues directly into MATE. W13 is gate-then-up."""
    up, down = bank.up_kind, bank.down_kind
    rows = len(order)
    if rows != len(x) * 8 or weights.numel() != rows:
        raise ValueError("expected exactly eight routes per input")
    with _stage(profiler, "layout", x.device):
        u = _layout(counts, rows, up)
        d = u if up == down else _layout(counts, rows, down)
        tok = order // 8
    if profiler is not None:
        profiler.record_rows(rows, u[2], d[2], up_kind=up, down_kind=down)
    with _stage(profiler, "gather_w13", x.device):
        if native is not None:
            lhs = native.gather(
                x, tok, u[1], u[2], rotation if u[1] is not None else 0, u[1] is None
            )
        elif u[1] is None:
            lhs = fused_ops.fused_gather_fp8_block128(x, tok)
        else:
            lhs = fused_ops.fused_gather_fwht_pad_fp8_token(x, tok, u[1], u[2], rotation)
    with _stage(profiler, "w13_gemm", x.device):
        gu = _prepared(gemm, lhs, bank.up, bank.up_scale, u[0], up)
    del lhs
    # Symmetric policies keep the same padded layout across both GEMMs.
    with _stage(profiler, "swiglu_w2", x.device):
        src, dst = (None, None) if u is d else (u[1], d[1])
        if native is not None:
            hidden = native.swiglu(
                gu, d[1] is None, rotation if d[1] is not None else 0, src, dst, d[2]
            )
        elif d[1] is None:
            hidden = fused_ops.fused_swiglu7_fp8_block128(gu, interleaved=False, src_idx=src)
        else:
            hidden = fused_ops.fused_swiglu7_fwht_fp8_token(
                gu, rotation, interleaved=False, pad_dst_idx=dst, M_pad=d[2]
            )
    del gu
    with _stage(profiler, "w2_gemm", x.device):
        y = _prepared(gemm, hidden, bank.down, bank.down_scale, d[0], down)
    del hidden
    with _stage(profiler, "combine", x.device):
        reverse = torch.empty_like(order)
        idx = torch.arange(rows, device=x.device) if d[1] is None or native is None else d[1]
        reverse.scatter_(0, order, idx)
        if native is not None:
            out = native.combine(y, reverse, weights)
        else:
            out = fused_ops.fused_unpad_weighted_combine(
                y, d[1], tok, weights.flatten().index_select(0, order), len(x), order_inv=reverse
            )
    return out


class MusaMp31Backend(MusaBackend):
    def __init__(self, *, fused_moe=True, native=True, **kwargs):
        super().__init__(**kwargs)
        self.fused_moe = fused_moe
        self.native = native

    def alignment(self, kind: str, *, a8: bool = True) -> int:
        return ALIGN.get(kind, 1) if self.prefer_mate and a8 else 1

    def try_fused(self, x, counts, order, weights, bank, rotation, *, profiler=None):
        if not (
            self.fused_moe
            and self.prefer_mate
            and self._can_run_musa_kernel(x)
            and bank.up_kind in ALIGN
            and bank.down_kind in ALIGN
        ):
            return None
        try:
            from mate import gemm
        except ImportError:
            return None
        from ...kernels.musa_mp31 import native_ops

        native = (
            native_ops(x)
            if self.native and bank.up.shape[1] == 4096 and bank.down.shape[1] == 512
            else None
        )
        return fused_routed(
            gemm, x, counts, order, weights, bank, rotation, native=native, profiler=profiler
        )


def mate_route(fused_gate, tokens, gate, bias):
    h = tokens.shape[1]
    gate = gate.float().expand(h, -1, -1)
    logits = torch.bmm(tokens.float().transpose(0, 1), gate.transpose(1, 2))
    correction = bias.float().reshape(-1, 256).expand(h, -1)
    weights, ids = zip(
        *(
            fused_gate(
                x.contiguous(),
                b.contiguous(),
                num_expert_group=1,
                topk_group=1,
                topk=8,
                num_fused_shared_experts=0,
                routed_scaling_factor=5.16,
                renormalize=True,
                apply_routed_scaling_factor_on_output=True,
            )
            for x, b in zip(logits, correction)
        )
    )
    return torch.stack(ids).long(), torch.stack(weights)


def sage_attention(sage, q, k, v, sinks, used_tokens, softmax_scale):
    used = used_tokens if 0 < used_tokens <= len(q) else len(q)
    if not used or q.shape[-1] != 128 or q.dtype != torch.bfloat16:
        return None

    def quant(x, is_value=False):
        y = x[None, :used]
        if not is_value:
            nblk = (used + 127) // 128
            pad = nblk * 128 - used
            if pad:
                y = torch.nn.functional.pad(y, (0, 0, 0, 0, 0, pad))
            y = y.unflatten(1, (nblk, 128))
        dims = (1,) if is_value else (2, 4)
        scale = (y.abs().amax(dims, keepdim=True).float() / 448).clamp_min_(1e-12)
        data = (y / scale.to(y.dtype)).clamp_(-448, 448).to(torch.float8_e4m3fn)
        if not is_value:
            data = data.flatten(1, 2)[:, :used]
            scale = scale.squeeze(2)
        return data.contiguous(), scale.contiguous()

    q8, qs = quant(q)
    k8, ks = quant(k)
    v8, vs = quant(v, True)
    y, lse = sage(
        q8,
        k8,
        v8,
        qs,
        ks,
        vs,
        softmax_scale=softmax_scale,
        causal=False,
        quant_recipe=(128, 128, -1, 1),
        return_lse=True,
    )
    del q8, qs, k8, ks, v8, vs
    out = y[0]
    if sinks is not None:
        factor = torch.sigmoid(lse[0].T - sinks.float().reshape(1, -1))
        out.mul_(factor.to(out.dtype).unsqueeze(-1))
        del factor
    del lse
    if used == len(q):
        return out
    result = torch.zeros_like(q)
    result[:used] = out
    return result
