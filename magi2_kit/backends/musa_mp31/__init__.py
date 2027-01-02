"""MATE 0.2.7 mp_31 calls. Keep transport alignment separate from checkpoint layout."""

import os
from contextlib import nullcontext
from dataclasses import dataclass

import torch

from ..base import quantize_activations_fp8
from ..musa import MusaBackend
from . import fused_ops
from .sparse_attn import SparseAttnConfig, SparseStepState, bsa_attention

ALIGN = {"fp4_g32": 256, "int4_g128": 128, "fp8_block128": 1}
_INT32_MAX = 0x7FFFFFFF
_W13_BUDGET_BYTES = 2**30
_MAX_WORKSPACE_ROWS = _W13_BUDGET_BYTES // (4096 * 2)  # 131,072 rows -> <= 1 GiB W13 BF16
_MAX_QUANT_SLAB_BYTES = _MAX_WORKSPACE_ROWS * 2048  # 256 MiB (shared between lhs & hidden)
_NULL_CTX = nullcontext()


def _normalize_device(device) -> torch.device:
    dev = torch.device(device)
    if dev.type == "cpu":
        return torch.device("cpu")
    if dev.index is None:
        try:
            mod = torch.get_device_module(dev)
            if hasattr(mod, "current_device"):
                return torch.device(dev.type, int(mod.current_device()))
        except (AttributeError, RuntimeError):
            pass
    return dev


def _stage(profiler, name: str, device=None):
    return _NULL_CTX if profiler is None else profiler.stage(name, device)


@dataclass(frozen=True)
class PaddedLayout:
    """Padded routing layout for MATE ragged GEMMs and valid-row fused kernels."""

    ids: torch.Tensor
    dst_row: torch.Tensor | None
    pad_to_valid: torch.Tensor | None
    m_pad: int


class PaddedWorkspace:
    """Bounded per-device workspace reusing layout tables and FP8 activation slabs.

    Strictly capped so cached buffers never grow beyond the <= 1 GiB W13 padded
    budget (``max_rows <= 131,072`` by default). Requests exceeding ``max_rows``
    bypass the cache and allocate fresh temporary tensors.
    """

    def __init__(self, *, max_rows: int = _MAX_WORKSPACE_ROWS):
        if max_rows < 0:
            raise ValueError("max_rows must be non-negative")
        self.max_rows = int(max_rows)
        self._prefix: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._layout_slots: dict[int, list[torch.Tensor | None]] = {}
        self._q_slab: torch.Tensor | None = None
        self._s_slab: torch.Tensor | None = None
        self.hits: int = 0
        self.misses: int = 0

    @property
    def alloc_bytes(self) -> int:
        total = 0
        for tensors in self._prefix.values():
            total += sum(t.nbytes for t in tensors)
        for slot_bufs in self._layout_slots.values():
            total += sum(t.nbytes for t in slot_bufs if t is not None)
        if self._q_slab is not None:
            total += self._q_slab.nbytes
        if self._s_slab is not None:
            total += self._s_slab.nbytes
        return total

    def prefix_buffers(self, num_experts: int, device):
        norm_dev = _normalize_device(device)
        bufs = self._prefix.get(num_experts)
        if bufs is not None and bufs[0].device == norm_dev:
            self.hits += 1
            return bufs
        self.misses += 1
        bufs = (
            torch.empty((num_experts,), dtype=torch.int32, device=norm_dev),
            torch.empty((num_experts,), dtype=torch.int32, device=norm_dev),
            torch.empty((num_experts,), dtype=torch.int32, device=norm_dev),
            torch.empty((3,), dtype=torch.int64, device=norm_dev),
        )
        # Keep only the active expert count cached so repeated shapes reuse buffers cleanly.
        self._prefix.clear()
        self._prefix[num_experts] = bufs
        return bufs

    def layout_buffers(self, m_pad: int, rows: int, device, *, slot: int = 0):
        norm_dev = _normalize_device(device)
        if m_pad == 0:
            return (
                torch.empty((0,), dtype=torch.int32, device=norm_dev),
                torch.empty((rows,), dtype=torch.int64, device=norm_dev),
                torch.empty((0,), dtype=torch.int32, device=norm_dev),
            )
        if m_pad > self.max_rows or rows > self.max_rows:
            self.misses += 1
            return (
                torch.empty((m_pad,), dtype=torch.int32, device=norm_dev),
                torch.empty((rows,), dtype=torch.int64, device=norm_dev),
                torch.empty((m_pad,), dtype=torch.int32, device=norm_dev),
            )
        entry = self._layout_slots.get(slot)
        if (
            entry is not None
            and entry[0].device == norm_dev
            and len(entry[0]) >= m_pad
            and len(entry[1]) >= rows
        ):
            self.hits += 1
            return entry[0][:m_pad], entry[1][:rows], entry[2][:m_pad]
        self.misses += 1
        same_dev = entry is not None and entry[0].device == norm_dev
        cap_pad = min(self.max_rows, max(m_pad, len(entry[0]) if same_dev else 0))
        cap_rows = min(self.max_rows, max(rows, len(entry[1]) if same_dev else 0))
        ids_buf = torch.empty((cap_pad,), dtype=torch.int32, device=norm_dev)
        dst_buf = torch.empty((cap_rows,), dtype=torch.int64, device=norm_dev)
        p2v_buf = torch.empty((cap_pad,), dtype=torch.int32, device=norm_dev)
        self._layout_slots[slot] = [ids_buf, dst_buf, p2v_buf]
        return ids_buf[:m_pad], dst_buf[:rows], p2v_buf[:m_pad]

    def quant_buffers(self, rows: int, width: int, scale_cols: int, device):
        """Return reusable contiguous (q_u8[rows, width], s_f32[rows, scale_cols]) buffers."""
        norm_dev = _normalize_device(device)
        if rows == 0:
            return (
                torch.empty((0, width), dtype=torch.uint8, device=norm_dev),
                torch.empty((0, scale_cols), dtype=torch.float32, device=norm_dev),
            )
        q_bytes = rows * width
        s_elems = rows * scale_cols
        max_q_bytes = min(_MAX_QUANT_SLAB_BYTES, self.max_rows * 2048)
        max_s_elems = self.max_rows * 16
        if rows > self.max_rows or q_bytes > max_q_bytes or s_elems > max_s_elems:
            self.misses += 1
            return (
                torch.empty((rows, width), dtype=torch.uint8, device=norm_dev),
                torch.empty((rows, scale_cols), dtype=torch.float32, device=norm_dev),
            )
        reused = True
        if self._q_slab is None or self._q_slab.device != norm_dev or self._q_slab.numel() < q_bytes:
            self._q_slab = torch.empty((q_bytes,), dtype=torch.uint8, device=norm_dev)
            reused = False
        if self._s_slab is None or self._s_slab.device != norm_dev or self._s_slab.numel() < s_elems:
            self._s_slab = torch.empty((s_elems,), dtype=torch.float32, device=norm_dev)
            reused = False
        if reused:
            self.hits += 1
        else:
            self.misses += 1
        return self._q_slab[:q_bytes].view(rows, width), self._s_slab[:s_elems].view(rows, scale_cols)

    def release(self) -> None:
        self._prefix.clear()
        self._layout_slots.clear()
        self._q_slab = None
        self._s_slab = None


_WORKSPACES: dict[tuple[int, torch.device], PaddedWorkspace] = {}


def get_padded_workspace(device) -> PaddedWorkspace:
    key = (os.getpid(), _normalize_device(device))
    ws = _WORKSPACES.get(key)
    if ws is None:
        ws = PaddedWorkspace()
        _WORKSPACES[key] = ws
    return ws


def clear_padded_workspaces(device=None) -> bool:
    pid = os.getpid()
    if device is not None:
        key = (pid, _normalize_device(device))
        ws = _WORKSPACES.pop(key, None)
        if ws is None:
            return False
        freed = ws.alloc_bytes > 0
        ws.release()
        return freed
    keys = [key for key in _WORKSPACES if key[0] == pid]
    freed = False
    for key in keys:
        ws = _WORKSPACES.pop(key)
        if ws.alloc_bytes > 0:
            freed = True
        ws.release()
    return freed


def build_padded_layout(
    counts,
    rows: int,
    kind: str,
    *,
    native=None,
    workspace: PaddedWorkspace | None = None,
    slot: int = 0,
) -> PaddedLayout:
    """Build padded layout ``(ids, dst_row, pad_to_valid, m_pad)`` in one pass.

    Uses the native MUSA prefix-scan + table-fill kernels when available and a
    vectorized zero-loop PyTorch implementation otherwise.
    """
    if counts.ndim != 1 or counts.is_floating_point() or counts.dtype == torch.bool:
        raise ValueError("counts must be a 1D integer tensor")
    if rows < 0:
        raise ValueError("rows must be non-negative")
    alignment = ALIGN[kind]
    if alignment == 1:
        c64 = counts.to(torch.int64)
        bad = (c64 < 0) | (c64 > _INT32_MAX)
        summary = torch.stack((c64.clamp(0, _INT32_MAX).sum(), bad.any().to(torch.int64)))
        total_valid, has_error = (int(v) for v in summary.tolist())
        if has_error or total_valid > _INT32_MAX or total_valid != rows:
            raise ValueError(
                f"invalid expert counts for unpadded layout "
                f"(total_valid={total_valid}, rows={rows}, has_error={has_error})"
            )
        return PaddedLayout(counts, None, None, rows)
    if native is not None and getattr(native, "has_layout", False):
        ids, dst_row, pad_to_valid, m_pad = native.build_layout(
            counts, rows, alignment, workspace=workspace, slot=slot
        )
        return PaddedLayout(ids, dst_row, pad_to_valid, m_pad)
    c64 = counts.to(torch.int64)
    out_of_range = (c64 < 0) | (c64 > _INT32_MAX)
    c_safe = c64.clamp(0, _INT32_MAX)
    padded64 = ((c_safe + alignment - 1) // alignment) * alignment
    bad = out_of_range | (padded64 > _INT32_MAX)
    summary = torch.stack((padded64.sum(), c_safe.sum(), bad.any().to(torch.int64)))
    m_pad, total_valid, has_error = (int(v) for v in summary.tolist())
    if has_error or m_pad < 0 or m_pad > _INT32_MAX or total_valid != rows:
        raise ValueError(
            f"invalid expert counts for padded layout "
            f"(total_valid={total_valid}, rows={rows}, m_pad={m_pad}, has_error={has_error})"
        )
    if m_pad == 0:
        empty_ids = counts.new_empty((0,), dtype=torch.int32)
        empty_dst = counts.new_empty((rows,), dtype=torch.int64)
        empty_p2v = counts.new_empty((0,), dtype=torch.int32)
        return PaddedLayout(empty_ids, empty_dst, empty_p2v, 0)
    counts_i32 = c_safe.to(torch.int32)
    padded = padded64.to(torch.int32)
    e = torch.arange(len(counts_i32), device=counts.device, dtype=torch.int32)
    gap = padded - counts_i32
    before = gap.cumsum(0, dtype=torch.int64) - gap.to(torch.int64)
    if workspace is not None:
        ids, dst_row, pad_to_valid = workspace.layout_buffers(m_pad, rows, counts.device, slot=slot)
        ids.copy_(torch.repeat_interleave(e, padded, output_size=m_pad))
        if rows:
            dst_row.copy_(
                torch.arange(rows, device=counts.device, dtype=torch.int64)
                + torch.repeat_interleave(before, counts_i32, output_size=rows)
            )
        pad_to_valid.fill_(-1)
        if rows:
            pad_to_valid.scatter_(0, dst_row, torch.arange(rows, device=counts.device, dtype=torch.int32))
    else:
        ids = torch.repeat_interleave(e, padded, output_size=m_pad)
        dst_row = torch.arange(rows, device=counts.device, dtype=torch.int64) + torch.repeat_interleave(
            before, counts_i32, output_size=rows
        )
        pad_to_valid = torch.full((m_pad,), -1, device=counts.device, dtype=torch.int32)
        if rows:
            pad_to_valid.scatter_(0, dst_row, torch.arange(rows, device=counts.device, dtype=torch.int32))
    return PaddedLayout(ids, dst_row, pad_to_valid, m_pad)


def _layout(counts, rows, kind):
    layout = build_padded_layout(counts, rows, kind)
    return layout.ids, layout.dst_row, layout.m_pad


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
        a, s = fused_ops.gather_to_padded_fp8(a, s, None, index, m)
    output = _prepared(gemm, (a, s), q, scale, layout, kind)
    return (output if index is None else output.index_select(0, index)).to(x.dtype)


def fused_routed(
    gemm,
    x,
    counts,
    order,
    weights,
    bank,
    rotation,
    *,
    native=None,
    profiler=None,
    workspace=None,
):
    """Feed quantized epilogues directly into MATE. W13 is gate-then-up."""
    up, down = bank.up_kind, bank.down_kind
    rows = len(order)
    if rows != len(x) * 8 or weights.numel() != rows:
        raise ValueError("expected exactly eight routes per input")
    ws = workspace if workspace is not None else get_padded_workspace(x.device)
    with _stage(profiler, "layout", x.device):
        u = build_padded_layout(counts, rows, up, native=native, workspace=ws, slot=0)
        d = u if up == down else build_padded_layout(counts, rows, down, native=native, workspace=ws, slot=1)
        tok = order // 8
    if profiler is not None:
        profiler.record_rows(rows, u.m_pad, d.m_pad, up_kind=up, down_kind=down)
    with _stage(profiler, "gather_w13", x.device):
        u_block = u.dst_row is None
        u_out = (
            ws.quant_buffers(u.m_pad, x.shape[1], x.shape[1] // 128 if u_block else 1, x.device)
            if native is not None
            else None
        )
        if native is not None:
            lhs = native.gather(
                x,
                tok,
                u.dst_row,
                u.m_pad,
                rotation if not u_block else 0,
                u_block,
                pad_to_valid=u.pad_to_valid,
                out=u_out,
                validate_indices=False,
            )
        elif u_block:
            lhs = fused_ops.fused_gather_fp8_block128(x, tok)
        else:
            lhs = fused_ops.fused_gather_fwht_pad_fp8_token(x, tok, u.dst_row, u.m_pad, rotation)
    with _stage(profiler, "w13_gemm", x.device):
        gu = _prepared(gemm, lhs, bank.up, bank.up_scale, u.ids, up)
    del lhs
    # Symmetric policies keep the same padded layout across both GEMMs, so we run
    # SwiGLU7 + FWHT + FP8 quant ONLY on valid rows and zero padding rows cleanly.
    with _stage(profiler, "swiglu_w2", x.device):
        d_block = d.dst_row is None
        d_rot = rotation if not d_block else 0
        hidden_width = bank.up.shape[1] // 2
        d_out = (
            ws.quant_buffers(d.m_pad, hidden_width, hidden_width // 128 if d_block else 1, x.device)
            if native is not None
            else None
        )
        if native is not None:
            if u is d and not d_block:
                hidden = native.swiglu_valid(
                    gu,
                    False,
                    d_rot,
                    pad_to_src=d.pad_to_valid,
                    same_layout=True,
                    rows=d.m_pad,
                    out=d_out,
                    validate_indices=False,
                )
            elif u is d and d_block:
                hidden = native.swiglu(
                    gu, True, 0, None, None, d.m_pad, out=d_out, validate_indices=False
                )
            elif not d_block and u.dst_row is None:
                hidden = native.swiglu_valid(
                    gu,
                    False,
                    d_rot,
                    pad_to_src=d.pad_to_valid,
                    same_layout=False,
                    rows=d.m_pad,
                    out=d_out,
                    validate_indices=False,
                )
            else:
                hidden = native.swiglu_valid(
                    gu,
                    d_block,
                    d_rot,
                    src=u.dst_row,
                    dst=d.dst_row,
                    rows=d.m_pad,
                    out=d_out,
                    validate_indices=False,
                )
        elif d_block:
            hidden = fused_ops.fused_swiglu7_fp8_block128(
                gu, interleaved=False, src_idx=None if u is d else u.dst_row
            )
        else:
            src_rows = u.dst_row if (u is d or u.dst_row is not None) else None
            hidden = fused_ops.swiglu7_fwht_quant_valid_rows(
                gu,
                d.dst_row,
                d.m_pad,
                rot_size=d_rot,
                interleaved=False,
                block=False,
                src_rows=src_rows,
            )
    del gu
    with _stage(profiler, "w2_gemm", x.device):
        y = _prepared(gemm, hidden, bank.down, bank.down_scale, d.ids, down)
    del hidden
    with _stage(profiler, "combine", x.device):
        reverse = torch.empty_like(order)
        idx = torch.arange(rows, device=x.device) if d.dst_row is None or native is None else d.dst_row
        reverse.scatter_(0, order, idx)
        if native is not None:
            out = native.combine(y, reverse, weights)
        else:
            out = fused_ops.fused_unpad_weighted_combine(
                y, d.dst_row, tok, weights.flatten().index_select(0, order), len(x), order_inv=reverse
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
