"""Comprehensive CPU unit tests for Track 1: fused FP4 MoE kernels, workspace layout,
and 1x/2x S5000 streaming optimizations (cross-step prefetch, H2D stall profiling, FP8 backbone)."""

from __future__ import annotations

import ctypes as ct
import json
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from test_convert import example

from magi2_kit.backends.base import dequantize_weights, quantize_activations_fp8
from magi2_kit.backends.musa_mp31 import (
    ALIGN,
    MusaMp31Backend,
    PaddedWorkspace,
    _layout,
    build_padded_layout,
    clear_padded_workspaces,
    fused_routed,
    get_padded_workspace,
)
from magi2_kit.backends.musa_mp31 import fused_ops
from magi2_kit.backends.torch_ref import reference_swiglu7
from magi2_kit.cli import main
from magi2_kit.formats import BACKBONE, FP4
from magi2_kit.integrations.lightx2v.adapter import _plan_moe_chunks, hooks
from magi2_kit.integrations.lightx2v.decode import HEADROOM, DecodeGuard
from magi2_kit.integrations.lightx2v.moe_profiler import MoeProfiler, merge_profiles
from magi2_kit.integrations.lightx2v.streaming import Bank, ExpertStream, Layer
from magi2_kit.kernels import musa_mp31 as jit
from magi2_kit.quantize.convert import convert
from magi2_kit.quantize.formats import quantize_fp4, quantize_tensor
from magi2_kit.quantize.hadamard import fwht
from magi2_kit.quantize.policy import Policy


def _view(addr: int, dtype: torch.dtype, *shape: int) -> torch.Tensor:
    size = torch.Size(shape).numel() * dtype.itemsize
    return torch.frombuffer((ct.c_ubyte * size).from_address(addr), dtype=dtype).view(shape)


class _FullNativeMockLib:
    """CPU-ABI faithful implementation of all 7 C++ launch symbols in magi2_mp31_ops.mu."""

    def __init__(self, *, forbid_padding_reads: bool = False):
        self.calls: dict[str, int] = {}
        self.last_gather_n: int | None = None
        self.forbid_padding_reads = forbid_padding_reads

    def _bump(self, name: str) -> None:
        self.calls[name] = self.calls.get(name, 0) + 1

    def launch_gather_fp8_d512(self, x, tok, pad, q, s, n, rot, block, has_pad, stream):
        self._bump("gather_fp8_d512")
        self.last_gather_n = n
        assert stream == 777
        if n <= 0:
            return 0
        idx = torch.arange(n, dtype=torch.int64) if tok is None else _view(tok, torch.int64, n)
        n_src = int(idx.max().item()) + 1
        tokens = _view(x, torch.bfloat16, n_src, 512)
        if block:
            data, scale = fused_ops.fused_gather_fp8_block128(tokens, idx)
        elif has_pad and pad is not None:
            dest = _view(pad, torch.int64, n)
            data, scale = fused_ops.fused_gather_fwht_pad_fp8_token(
                tokens, idx, dest, int(dest.max().item()) + 1, rot
            )
        else:
            a = tokens.index_select(0, idx).float()
            if rot:
                a = fwht(a, rot)
            data, scale = quantize_activations_fp8(a, block_k=None)
        _view(q, torch.uint8, *data.shape).copy_(data.view(torch.uint8))
        _view(s, torch.float32, *scale.shape).copy_(scale)
        return 0

    def launch_gather_to_padded_fp8(
        self, q_x, s_x, tok_idx, dst_row, pad_to_valid, out_q, out_s, n_valid, m_pad, dim, scale_cols, stream
    ):
        self._bump("gather_to_padded_fp8")
        assert stream == 777
        if pad_to_valid is not None:
            if m_pad <= 0:
                return 0
            p2v = _view(pad_to_valid, torch.int32, m_pad)
            ti = None if tok_idx is None else _view(tok_idx, torch.int64, n_valid)
            max_src = int(ti.max().item()) + 1 if (ti is not None and len(ti)) else max(1, n_valid)
            qx = _view(q_x, torch.uint8, max_src, dim)
            sx = _view(s_x, torch.float32, max_src, scale_cols)
            oq = _view(out_q, torch.uint8, m_pad, dim)
            os_ = _view(out_s, torch.float32, m_pad, scale_cols)
            for r in range(m_pad):
                v = int(p2v[r].item())
                if v < 0:
                    oq[r].zero_()
                    os_[r].fill_(1.0)
                else:
                    src = int(ti[v].item()) if ti is not None else v
                    oq[r].copy_(qx[src])
                    os_[r].copy_(sx[src])
        else:
            if n_valid <= 0:
                return 0
            ti = None if tok_idx is None else _view(tok_idx, torch.int64, n_valid)
            dr = None if dst_row is None else _view(dst_row, torch.int64, n_valid)
            max_src = int(ti.max().item()) + 1 if ti is not None else n_valid
            qx = _view(q_x, torch.uint8, max_src, dim)
            sx = _view(s_x, torch.float32, max_src, scale_cols)
            oq = _view(out_q, torch.uint8, m_pad, dim)
            os_ = _view(out_s, torch.float32, m_pad, scale_cols)
            for v in range(n_valid):
                src = int(ti[v].item()) if ti is not None else v
                dst = int(dr[v].item()) if dr is not None else v
                oq[dst].copy_(qx[src])
                os_[dst].copy_(sx[src])
        return 0

    def launch_swiglu7_fp8_h2048(self, gu, q, s, n, rot, block, stream):
        self._bump("swiglu7_fp8_h2048")
        assert stream == 777
        if n <= 0:
            return 0
        a = _view(gu, torch.bfloat16, n, 4096)
        if block:
            data, scale = fused_ops.fused_swiglu7_fp8_block128(a, interleaved=False)
        else:
            data, scale = fused_ops.fused_swiglu7_fwht_fp8_token(a, rot, interleaved=False)
        _view(q, torch.uint8, *data.shape).copy_(data.view(torch.uint8))
        _view(s, torch.float32, *scale.shape).copy_(scale)
        return 0

    def launch_swiglu7_fp8_h2048_valid(
        self, gu, pad_to_src, valid_src, valid_dst, out_q, out_sc, n_rows, rot, block, same_layout, stream
    ):
        self._bump("swiglu7_fp8_h2048_valid")
        assert stream == 777
        if n_rows <= 0:
            return 0
        scale_cols = 16 if block else 1
        if pad_to_src is not None:
            p2s = _view(pad_to_src, torch.int32, n_rows)
            oq = _view(out_q, torch.uint8, n_rows, 2048)
            os_ = _view(out_sc, torch.float32, n_rows, scale_cols)
            valid_pos = (p2s >= 0).nonzero(as_tuple=False).flatten()
            if len(valid_pos):
                src_rows = valid_pos if same_layout else p2s[valid_pos].long()
                max_in = int(src_rows.max().item()) + 1
                gu_view = _view(gu, torch.bfloat16, max_in, 4096)
                gu_valid = gu_view.index_select(0, src_rows)
                if self.forbid_padding_reads:
                    assert torch.isfinite(gu_valid).all(), "read non-finite padding row!"
                if block:
                    qv, sv = fused_ops.fused_swiglu7_fp8_block128(gu_valid, interleaved=False)
                else:
                    qv, sv = fused_ops.fused_swiglu7_fwht_fp8_token(gu_valid, rot, interleaved=False)
                oq.zero_()
                os_.fill_(1.0)
                oq.index_copy_(0, valid_pos, qv.view(torch.uint8))
                os_.index_copy_(0, valid_pos, sv)
            else:
                oq.zero_()
                os_.fill_(1.0)
        else:
            vs = None if valid_src is None else _view(valid_src, torch.int64, n_rows)
            vd = None if valid_dst is None else _view(valid_dst, torch.int64, n_rows)
            max_in = int(vs.max().item()) + 1 if vs is not None else n_rows
            max_out = int(vd.max().item()) + 1 if vd is not None else n_rows
            gu_view = _view(gu, torch.bfloat16, max_in, 4096)
            gu_valid = gu_view if vs is None else gu_view.index_select(0, vs)
            if self.forbid_padding_reads:
                assert torch.isfinite(gu_valid).all(), "read non-finite padding row!"
            if block:
                qv, sv = fused_ops.fused_swiglu7_fp8_block128(gu_valid, interleaved=False)
            else:
                qv, sv = fused_ops.fused_swiglu7_fwht_fp8_token(gu_valid, rot, interleaved=False)
            oq = _view(out_q, torch.uint8, max_out, 2048)
            os_ = _view(out_sc, torch.float32, max_out, scale_cols)
            if vd is None:
                oq.copy_(qv.view(torch.uint8))
                os_.copy_(sv)
            else:
                oq.index_copy_(0, vd, qv.view(torch.uint8))
                os_.index_copy_(0, vd, sv)
        return 0

    def launch_layout_prefix_scan(
        self, counts, p_counts, p_off, v_off, summary, num_experts, alignment, stream
    ):
        self._bump("layout_prefix_scan")
        assert stream == 777
        max_i32 = 0x7FFFFFFF
        c = _view(counts, torch.int32, num_experts) if num_experts else torch.empty(0, dtype=torch.int32)
        c64 = c.to(torch.int64)
        bad = (c64 < 0) | (alignment <= 0)
        c_safe = c64.clamp_min(0)
        if alignment > 0:
            pc64 = torch.where(c_safe > 0, ((c_safe + alignment - 1) // alignment) * alignment, 0)
        else:
            pc64 = torch.zeros_like(c_safe)
        bad = bad | (pc64 > max_i32)
        pc_safe = torch.where(pc64 <= max_i32, pc64, 0)
        po64 = pc_safe.cumsum(0, dtype=torch.int64) - pc_safe
        vo64 = c_safe.cumsum(0, dtype=torch.int64) - c_safe
        total_pad = int(pc_safe.sum().item()) if num_experts else 0
        total_val = int(c_safe.sum().item()) if num_experts else 0
        has_err = int(
            bool(bad.any().item()) or alignment <= 0 or total_pad > max_i32 or total_val > max_i32
        )
        if num_experts:
            _view(p_counts, torch.int32, num_experts).copy_(pc_safe.to(torch.int32))
            _view(p_off, torch.int32, num_experts).copy_(
                torch.where(po64 <= max_i32, po64, 0).to(torch.int32)
            )
            _view(v_off, torch.int32, num_experts).copy_(
                torch.where(vo64 <= max_i32, vo64, 0).to(torch.int32)
            )
        _view(summary, torch.int64, 3).copy_(torch.tensor([total_pad, total_val, has_err], dtype=torch.int64))
        return 0

    def launch_layout_fill_tables(
        self, counts, p_counts, p_off, v_off, ids_out, dst_row_out, p2v_out, num_experts, stream
    ):
        self._bump("layout_fill_tables")
        assert stream == 777
        if num_experts <= 0:
            return 0
        c = _view(counts, torch.int32, num_experts).tolist()
        pc = _view(p_counts, torch.int32, num_experts).tolist()
        po = _view(p_off, torch.int32, num_experts).tolist()
        vo = _view(v_off, torch.int32, num_experts).tolist()
        m_pad = sum(pc)
        n_valid = sum(c)
        ids = _view(ids_out, torch.int32, m_pad)
        dst = _view(dst_row_out, torch.int64, n_valid)
        p2v = _view(p2v_out, torch.int32, m_pad)
        for e in range(num_experts):
            for j in range(pc[e]):
                pad_idx = po[e] + j
                ids[pad_idx] = e
                if j < c[e]:
                    dst[vo[e] + j] = pad_idx
                    p2v[pad_idx] = vo[e] + j
                else:
                    p2v[pad_idx] = -1
        return 0

    def launch_unpad_weighted_combine_d512_k8(self, y, rows, p, out, n, stream):
        self._bump("combine_d512_k8")
        assert stream == 777
        if n <= 0:
            return 0
        idx = _view(rows, torch.int64, n * 8)
        a = _view(y, torch.bfloat16, int(idx.max().item()) + 1, 512)
        ref = (a[idx].float().view(n, 8, 512) * _view(p, torch.float32, n, 8, 1)).sum(1)
        _view(out, torch.bfloat16, n, 512).copy_(ref)
        return 0


# ---------------------------------------------------------------------------
# 1. Kernel symbols & bind()
# ---------------------------------------------------------------------------


def test_mu_source_exports_all_seven_kernels_and_bind_registers_them():
    src = jit.SOURCE.read_text()
    expected_symbols = {
        "launch_gather_fp8_d512": 10,
        "launch_swiglu7_fp8_h2048": 7,
        "launch_unpad_weighted_combine_d512_k8": 6,
        "launch_gather_to_padded_fp8": 12,
        "launch_swiglu7_fp8_h2048_valid": 11,
        "launch_layout_prefix_scan": 8,
        "launch_layout_fill_tables": 9,
    }
    for name in expected_symbols:
        assert f"int {name}(" in src, f"missing extern C launcher {name} in magi2_mp31_ops.mu"

    class Fun:
        def __call__(self, *args):
            return 0

    lib = SimpleNamespace(**{name: Fun() for name in expected_symbols})
    jit.bind(lib)
    for name, argc in expected_symbols.items():
        fn = getattr(lib, name)
        assert len(fn.argtypes) == argc
        assert fn.restype is ct.c_int

    ops = jit.NativeOps(lib)
    assert ops.has_gather_to_padded and ops.has_swiglu_valid and ops.has_layout


# ---------------------------------------------------------------------------
# 2. Fused Gather-to-Padded vs old _remap()
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["fp4_g32", "int4_g128"])
@pytest.mark.parametrize("rot", [0, 128, 256])
@pytest.mark.parametrize("num_heads", [1, 2, 4])
def test_gather_to_padded_bit_exact_vs_remap_skewed_and_empty_experts(
    kind, rot, num_heads, monkeypatch
):
    gen = torch.Generator().manual_seed(101 + rot + num_heads * 7)
    # Include non-multiple-of-4 token count (19) to verify CTA-sync fix too.
    num_tokens = 19
    num_experts = 8
    total_experts = num_heads * num_experts
    x = torch.randn(num_heads * num_tokens, 512, generator=gen).bfloat16()
    # Skewed routing with empty experts (only experts 0, 2, 5, 7 receive tokens, heavily skewed).
    active_local = torch.tensor([0, 0, 0, 0, 0, 2, 5, 7])
    ids_per_head = []
    for h in range(num_heads):
        choice = active_local[torch.randint(0, len(active_local), (num_tokens, 8), generator=gen)]
        # Make expert 1 and 3 completely empty across all heads.
        ids_per_head.append(choice + h * num_experts)
    flat_ids = torch.cat(ids_per_head, dim=0).flatten()
    sorted_ids, order = flat_ids.sort()
    counts = torch.bincount(sorted_ids, minlength=total_experts).int()
    tok = order // 8
    rows = len(order)

    lay = build_padded_layout(counts, rows, kind)
    assert lay.m_pad > rows

    # Pre-quantize unique tokens once (just like the fused pipeline).
    a_uniq = fwht(x.float(), rot) if rot else x.float()
    q_uniq, s_uniq = quantize_activations_fp8(a_uniq, block_k=None)

    # Reference: old 3-pass _remap()
    ref_q, ref_s = jit._remap((q_uniq.view(torch.uint8), s_uniq), tok, lay.dst_row, lay.m_pad)

    # Fallback pull (pad_to_valid) & scatter (dst_row) modes
    pull_q, pull_s = fused_ops.gather_to_padded_fp8(
        q_uniq, s_uniq, tok, None, lay.m_pad, pad_to_valid=lay.pad_to_valid
    )
    scat_q, scat_s = fused_ops.gather_to_padded_fp8(q_uniq, s_uniq, tok, lay.dst_row, lay.m_pad)

    assert torch.equal(pull_q.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(pull_s, ref_s)
    assert torch.equal(scat_q.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(scat_s, ref_s)

    # Native CPU-ABI mock: verify single-pass pull & unique-row-only quantization
    lib = _FullNativeMockLib()
    monkeypatch.setattr(jit, "_stream", lambda t: 777)
    ops = jit.NativeOps(lib)
    nat_q, nat_s = ops.gather(x, tok, lay.dst_row, lay.m_pad, rot, False, pad_to_valid=lay.pad_to_valid)
    assert lib.last_gather_n == len(x)  # Only unique rows quantized, NOT 8x expanded!
    assert lib.calls["gather_to_padded_fp8"] == 1
    assert torch.equal(nat_q.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(nat_s, ref_s)

    # Also test native scatter mode (pad_to_valid=None)
    nat_sq, nat_ss = ops.gather_to_padded(q_uniq, s_uniq, tok, lay.dst_row, lay.m_pad)
    assert torch.equal(nat_sq.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(nat_ss, ref_s)


def test_gather_to_padded_empty_edge_case():
    q_x = torch.empty((0, 512), dtype=torch.float8_e4m3fn)
    s_x = torch.empty((0, 1), dtype=torch.float32)
    idx = torch.empty((0,), dtype=torch.int64)
    out_q, out_s = fused_ops.gather_to_padded_fp8(q_x, s_x, idx, idx, 0)
    assert out_q.shape == (0, 512) and out_s.shape == (0, 1)


# ---------------------------------------------------------------------------
# 3. Valid-Row-Only SwiGLU7 + FWHT + FP8 Quant vs Full-Row Path
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rot", [0, 128, 256])
@pytest.mark.parametrize("interleaved", [False, True])
def test_swiglu7_valid_rows_only_ignores_nan_padding_and_matches_w2_gemm(
    rot, interleaved, monkeypatch
):
    gen = torch.Generator().manual_seed(202 + rot)
    counts = torch.tensor([0, 37, 0, 150, 1, 0, 256, 5], dtype=torch.int32)
    rows = int(counts.sum().item())
    lay = build_padded_layout(counts, rows, "fp4_g32")
    m_pad = lay.m_pad
    assert m_pad > rows

    # Build clean gu with zeros on padding rows (for full-row reference).
    gu_clean = torch.zeros((m_pad, 4096), dtype=torch.bfloat16)
    gu_clean[lay.dst_row] = (torch.randn((rows, 4096), generator=gen) * 4.0).bfloat16()
    # Set one valid row to exact zero to test zero-row scale handling.
    gu_clean[lay.dst_row[0]] = 0.0

    # Inject NaN / +Inf / -Inf / 1e30 garbage into EVERY padding row of gu_dirty!
    gu_dirty = gu_clean.clone()
    pad_mask = lay.pad_to_valid < 0
    pad_indices = pad_mask.nonzero(as_tuple=False).flatten()
    assert len(pad_indices) == m_pad - rows
    gu_dirty[pad_indices[0::4]] = float("nan")
    gu_dirty[pad_indices[1::4]] = float("inf")
    gu_dirty[pad_indices[2::4]] = float("-inf")
    gu_dirty[pad_indices[3::4]] = 3.0e30

    # Full-row reference on clean zero-padded gu
    ref_q, ref_s = fused_ops.fused_swiglu7_fwht_fp8_token(gu_clean, rot, interleaved=interleaved)

    # Valid-row-only fallback on dirty gu (padding rows have NaN/Inf!)
    fb_q, fb_s = fused_ops.swiglu7_fwht_quant_valid_rows(
        gu_dirty, lay.dst_row, m_pad, rot_size=rot, interleaved=interleaved
    )
    assert torch.isfinite(fb_q.float()).all() and torch.isfinite(fb_s).all()
    assert (fb_q.view(torch.uint8)[pad_mask] == 0).all()
    assert (fb_s[pad_mask] == 1.0).all()
    # Valid rows must be 100% bit-exact with full-row reference!
    assert torch.equal(fb_q.view(torch.uint8)[lay.dst_row], ref_q.view(torch.uint8)[lay.dst_row])
    assert torch.equal(fb_s[lay.dst_row], ref_s[lay.dst_row])

    # Native CPU-ABI valid-row kernel (for non-interleaved H=2048 layout used by W13->W2)
    if not interleaved:
        lib = _FullNativeMockLib(forbid_padding_reads=True)
        monkeypatch.setattr(jit, "_stream", lambda t: 777)
        ops = jit.NativeOps(lib)
        nat_q, nat_s = ops.swiglu_valid(
            gu_dirty, False, rot, pad_to_src=lay.pad_to_valid, same_layout=True, rows=m_pad
        )
        assert lib.calls["swiglu7_fp8_h2048_valid"] == 1
        assert torch.isfinite(nat_q.float()).all() and torch.isfinite(nat_s).all()
        assert (nat_q.view(torch.uint8)[pad_mask] == 0).all()
        assert (nat_s[pad_mask] == 1.0).all()
        assert torch.equal(nat_q.view(torch.uint8), fb_q.view(torch.uint8))
        assert torch.equal(nat_s, fb_s)

        # Verify W2 FP4 GEMM output is 100% bit-exact on all valid rows & zero on padding!
        w_down = torch.randn((len(counts), 512, 2048), generator=gen) * 0.04
        dq, de, dc = quantize_fp4(w_down)
        w_deq = dequantize_weights(dq, (de, dc), "fp4_g32")

        def fake_w2(q_in, s_in):
            a = q_in.float() * s_in
            out = torch.empty((m_pad, 512), dtype=torch.bfloat16)
            for eid in lay.ids.unique().tolist():
                mask = lay.ids == eid
                out[mask] = (a[mask] @ w_deq[eid].T).bfloat16()
            return out

        y_ref = fake_w2(ref_q, ref_s)
        y_valid = fake_w2(nat_q, nat_s)
        assert torch.equal(y_valid[lay.dst_row], y_ref[lay.dst_row])
        assert (y_valid[pad_mask] == 0).all()


@pytest.mark.parametrize(
    "up,down",
    [
        ("fp4_g32", "fp4_g32"),
        ("int4_g128", "int4_g128"),
        ("fp8_block128", "fp8_block128"),
        ("fp8_block128", "fp4_g32"),
        ("fp4_g32", "fp8_block128"),
        ("int4_g128", "fp4_g32"),
    ],
)
def test_fused_routed_native_vs_no_native_bit_exact_all_format_pairs(up, down, monkeypatch):
    gen = torch.Generator().manual_seed(404)
    n_tok, d, n_up, n_exp = 11, 512, 4096, 4

    def make_w(n, k, kind):
        w = torch.randn(n_exp, n, k, generator=gen) * 0.03
        if kind == "fp4_g32":
            q, e, c = quantize_fp4(w)
            return q, (e, c)
        return quantize_tensor(w, kind)

    bank = Bank(up, down, *make_w(n_up, d, up), *make_w(d, n_up // 2, down))
    x = torch.randn(n_tok, d, generator=gen).bfloat16()
    counts = torch.tensor([0, 51, 0, 37], dtype=torch.int32)
    order = torch.randperm(n_tok * 8, generator=gen)
    weights = torch.rand(n_tok, 8, generator=gen)

    class FakeGemm:
        def _run(self, lhs, rhs, ids, out, kind, inject_nan_pad=False):
            q, s = lhs
            a = q.float() * s.repeat_interleave(q.shape[1] // s.shape[1], -1)
            w = dequantize_weights(*rhs, kind)
            out.fill_(float("nan") if inject_nan_pad else 0.0)
            for eid in ids.unique().tolist():
                mask = ids == eid
                out[mask] = (a[mask] @ w[eid].T).bfloat16()

        def ragged_m_moe_gemm_8bit(self, lhs, rhs, c, out, **kw):
            ids = torch.repeat_interleave(torch.arange(len(c)), c)
            self._run(lhs, rhs, ids, out, "fp8_block128")

        def ragged_moe_gemm_mixed_dtype(self, lhs, rhs, ids, out, **kw):
            fp4 = kw["mixed_dtype"] == "fp4fp8"
            self._run(
                lhs,
                rhs if fp4 else (rhs[0].view(torch.uint8), rhs[1]),
                ids,
                out,
                "fp4_g32" if fp4 else "int4_g128",
            )

    lib = _FullNativeMockLib(forbid_padding_reads=True)
    monkeypatch.setattr(jit, "_stream", lambda t: 777)
    ops = jit.NativeOps(lib)
    ws = PaddedWorkspace()

    out_native = fused_routed(FakeGemm(), x, counts, order, weights, bank, 128, native=ops, workspace=ws)
    out_fallback = fused_routed(FakeGemm(), x, counts, order, weights, bank, 128, native=None, workspace=ws)

    assert torch.isfinite(out_native).all()
    assert torch.equal(out_native, out_fallback)
    if up != "fp8_block128":
        assert lib.calls.get("layout_prefix_scan", 0) >= 1
        assert lib.calls.get("layout_fill_tables", 0) >= 1
        assert lib.calls.get("gather_to_padded_fp8", 0) == 1
    if up != "fp8_block128" or down != "fp8_block128":
        assert lib.calls.get("swiglu7_fp8_h2048_valid", 0) == 1


# ---------------------------------------------------------------------------
# 4. _layout() / build_padded_layout() & PaddedWorkspace under <= 1 GiB budget
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_experts", [4, 256, 300, 512])
@pytest.mark.parametrize("kind", ["fp4_g32", "int4_g128"])
def test_build_padded_layout_native_vs_torch_exact_including_multi_chunk_scan(
    num_experts, kind, monkeypatch
):
    gen = torch.Generator().manual_seed(505 + num_experts)
    counts = torch.randint(0, 300, (num_experts,), dtype=torch.int32, generator=gen)
    # Force empty experts & exact alignment boundaries.
    counts[0] = 0
    counts[1] = ALIGN[kind]
    counts[2] = ALIGN[kind] + 1
    counts[-1] = 0
    rows = int(counts.sum().item())

    ref_ids, ref_dst, ref_mpad = _layout(counts, rows, kind)
    ws = PaddedWorkspace()
    lib = _FullNativeMockLib()
    monkeypatch.setattr(jit, "_stream", lambda t: 777)
    ops = jit.NativeOps(lib)

    py_lay = build_padded_layout(counts, rows, kind, workspace=ws)
    py_ids = py_lay.ids.clone()
    py_dst = py_lay.dst_row.clone()
    py_p2v = py_lay.pad_to_valid.clone()
    nat_lay = build_padded_layout(counts, rows, kind, native=ops, workspace=ws)

    assert py_lay.m_pad == nat_lay.m_pad == ref_mpad
    assert torch.equal(py_ids, ref_ids) and torch.equal(nat_lay.ids, ref_ids)
    assert torch.equal(py_dst, ref_dst) and torch.equal(nat_lay.dst_row, ref_dst)
    assert torch.equal(py_p2v, nat_lay.pad_to_valid)
    # Verify inverse property: pad_to_valid[dst_row[v]] == v and padding entries are -1
    assert torch.equal(nat_lay.pad_to_valid[nat_lay.dst_row], torch.arange(rows, dtype=torch.int32))
    assert (nat_lay.pad_to_valid < 0).sum().item() == ref_mpad - rows

    # All-zero counts edge case
    zero_counts = torch.zeros((num_experts,), dtype=torch.int32)
    z_py = build_padded_layout(zero_counts, 0, kind, workspace=ws)
    z_nat = build_padded_layout(zero_counts, 0, kind, native=ops, workspace=ws)
    assert z_py.m_pad == z_nat.m_pad == 0
    assert len(z_py.ids) == len(z_nat.ids) == 0


def test_padded_workspace_reuse_strict_1gib_budget_and_pr1_counterexamples():
    clear_padded_workspaces()
    ws = PaddedWorkspace()
    budget = 2**30
    up_width = 4096
    assert ws.max_rows * up_width * 2 == budget

    # Repeated layout + quant requests reuse the exact same backing tensors (zero growth).
    c1 = torch.tensor([10, 0, 260, 5], dtype=torch.int32)
    lay1 = build_padded_layout(c1, int(c1.sum().item()), "fp4_g32", workspace=ws, slot=0)
    ids_ptr = lay1.ids.data_ptr()
    dst_ptr = lay1.dst_row.data_ptr()
    p2v_ptr = lay1.pad_to_valid.data_ptr()
    q1, s1 = ws.quant_buffers(lay1.m_pad, 2048, 1, torch.device("cpu"))
    q_ptr, s_ptr = q1.data_ptr(), s1.data_ptr()
    bytes_after_first = ws.alloc_bytes

    c2 = torch.tensor([5, 0, 200, 1], dtype=torch.int32)
    lay2 = build_padded_layout(c2, int(c2.sum().item()), "fp4_g32", workspace=ws, slot=0)
    q2, s2 = ws.quant_buffers(lay2.m_pad, 512, 1, torch.device("cpu"))
    assert lay2.ids.data_ptr() == ids_ptr
    assert lay2.dst_row.data_ptr() == dst_ptr
    assert lay2.pad_to_valid.data_ptr() == p2v_ptr
    assert q2.data_ptr() == q_ptr and s2.data_ptr() == s_ptr
    assert ws.alloc_bytes == bytes_after_first
    assert ws.hits >= 2

    # Requests exceeding max_rows bypass cache so workspace NEVER exceeds budget.
    small_ws = PaddedWorkspace(max_rows=512)
    small_ws.quant_buffers(512, 2048, 1, torch.device("cpu"))
    capped_bytes = small_ws.alloc_bytes
    miss_before = small_ws.misses
    over_q, _ = small_ws.quant_buffers(1024, 2048, 1, torch.device("cpu"))
    assert over_q.shape == (1024, 2048)
    assert small_ws.alloc_bytes == capped_bytes
    assert small_ws.misses == miss_before + 1

    # Verify all PR #1 counterexamples fit strictly inside ws.max_rows & <= 1 GiB W13 budget!
    pr1_counterexamples = [
        (4096, 4),
        (2048, 8),
        (1024, 16),
        (16384, 1),
        (16384, 2),
        (16384, 4),
        (16384, 8),
        (16384, 16),
        (30720, 16),
    ]
    num_experts = 256
    for num_tokens, num_heads in pr1_counterexamples:
        hg, tc = _plan_moe_chunks(num_tokens, num_heads, num_experts, up_width, alignment=256)
        per_head_rows = tc * 8
        # Adversarial 1-mod-256 routing (maximizes padding to 255 rows per active expert).
        counts_adv = torch.zeros(hg, num_experts, dtype=torch.int32)
        active = min(per_head_rows, num_experts)
        counts_adv[:, :active] = 1
        counts_adv[:, 0] += per_head_rows - active
        _, _, m_pad = _layout(counts_adv.flatten(), hg * per_head_rows, "fp4_g32")
        assert m_pad <= ws.max_rows
        assert m_pad * up_width * 2 <= budget

    ws.release()
    assert ws.alloc_bytes == 0


def test_decode_guard_clears_padded_workspace(monkeypatch):
    clear_padded_workspaces()
    ws = get_padded_workspace("cpu")
    ws.quant_buffers(256, 2048, 1, torch.device("cpu"))
    assert ws.alloc_bytes > 0

    rt = SimpleNamespace(
        empty_cache=lambda: None,
        mem_get_info=lambda: (HEADROOM if ws.alloc_bytes == 0 else HEADROOM - 1, 80 * 2**30),
    )
    monkeypatch.setattr(torch, "get_device_module", lambda d: rt)
    guard = DecodeGuard({0: Layer([], [], 0, 2, handle=torch.zeros(1))})
    guard.prepare(SimpleNamespace(is_main_process=True, device="cpu"))
    assert ws.alloc_bytes == 0
    guard.restore()


# ---------------------------------------------------------------------------
# 5. ExpertStream Cross-Step Prefetch, H2D Stall Profiling, Pinned Buffer Reuse
# ---------------------------------------------------------------------------


def _small_fp4_layer(idx: int) -> Layer:
    q = torch.full((2, 4, 16), idx, dtype=torch.int8)
    sc = (torch.full((2, 4, 1), idx, dtype=torch.uint8), torch.full((2, 4), float(idx)))
    return Layer([Bank("fp4_g32", "fp4_g32", q, sc, q.clone(), sc)], [], 128, idx)


@pytest.mark.parametrize(
    "layer_range",
    [
        range(6, 10),  # opposite parity: first=6 (slot 0), last=9 (slot 1) -> prefetched in before_block(9)
        range(2, 7),  # same parity: first=2 (slot 0), last=6 (slot 0) -> prefetched in after_block(6)
        range(37, 38),  # single streamed layer: never re-copied across steps
    ],
)
def test_expert_stream_cross_step_prefetch_all_parities(layer_range):
    layers = [_small_fp4_layer(i) for i in layer_range]
    first_idx, last_idx = layers[0].index, layers[-1].index
    stream = ExpertStream("cpu", resident=max(0, first_idx - 2))
    for layer in layers:
        stream.register(layer)

    num_steps = 4
    for step in range(num_steps):
        if step > 0:
            # At step boundary (before step t starts), first streamed layer is ALREADY staged!
            assert stream.slots[first_idx % 2].index == first_idx
            fetched_before = stream.layers_fetched
            stream.before_block(first_idx - 1)
            # Zero cold stall / zero redundant copy at step boundary!
            assert stream.layers_fetched == fetched_before

        for layer in layers:
            stream.before_block(layer.index)
            with stream.acquire(layer) as active:
                assert torch.equal(active.banks[0].up, layer.banks[0].up)
            stream.after_block(layer.index)

        # Immediately after last streamed layer finishes, first streamed layer of next step is staged!
        assert stream.slots[first_idx % 2].index == first_idx

    if len(layers) == 1:
        assert stream.layers_fetched == 1
    else:
        # Step 0..3 fetch each layer once per step + 1 cross-step prefetch after the final step.
        assert stream.layers_fetched == num_steps * len(layers) + 1
    assert stream.prefetch_hits > 0
    stream.close()
    assert stream.host_bytes == 0 and not stream.host and not stream.slots


def test_expert_stream_h2d_stall_profiling_zero_overhead_when_disabled_and_accurate_when_enabled(
    tmp_path,
):
    sync_calls: list[str] = []

    class FakeEvent:
        def __init__(self, delay_s: float = 0.0):
            self.delay_s = delay_s

        def record(self, stream):
            pass

        def synchronize(self):
            sync_calls.append("event.sync")
            if self.delay_s > 0:
                time.sleep(self.delay_s)

    class FakeStream:
        def __init__(self, name: str):
            self.name = name

        def wait_event(self, e):
            pass

        def synchronize(self):
            sync_calls.append(f"{self.name}.sync")

    # 1) Disabled (profiler=None): ZERO synchronize() calls during forward pass!
    s_off = ExpertStream("cpu", 0, profiler=None)
    s_off.runtime = SimpleNamespace(
        stream=lambda st: nullcontext(),
        Event=lambda: FakeEvent(delay_s=0.005),
        current_stream=lambda _: FakeStream("compute"),
    )
    s_off.transfer = FakeStream("h2d")
    layers_off = [_small_fp4_layer(i) for i in range(2, 6)]
    for l in layers_off:
        s_off.register(l)
    for l in layers_off:
        s_off.before_block(l.index)
        with s_off.acquire(l):
            pass
        s_off.after_block(l.index)
    assert sync_calls == []
    assert s_off.h2d_wait_ms == 0.0

    # 2) Enabled (profiler=MoeProfiler()): records exact H2D stall & fetched layers into JSON!
    profiler = MoeProfiler()
    s_on = ExpertStream("cpu", 0, profiler=profiler)
    s_on.runtime = SimpleNamespace(
        stream=lambda st: nullcontext(),
        Event=lambda: FakeEvent(delay_s=0.003),
        current_stream=lambda _: FakeStream("compute"),
    )
    s_on.transfer = FakeStream("h2d")
    layers_on = [_small_fp4_layer(i) for i in range(2, 6)]
    for l in layers_on:
        s_on.register(l)
    for l in layers_on:
        s_on.before_block(l.index)
        with s_on.acquire(l):
            pass
        s_on.after_block(l.index)

    assert "compute.sync" in sync_calls and "event.sync" in sync_calls
    summary = profiler.summary(rank=0)
    assert summary["stream_h2d_wait_ms"] >= 8.0  # 4 layers * >=3ms each
    assert summary["stream_layers_fetched"] == s_on.layers_fetched == 5  # 4 layers + cross-step prefetch

    # Save & merge across 2 ranks
    profiler.save_rank(tmp_path, 0)
    profiler.save_rank(tmp_path, 1)
    merged_path = tmp_path / "merged.json"
    merged = merge_profiles(tmp_path, 2, merged_path)
    agg = merged["aggregate"]
    assert agg["stream_h2d_wait_ms_mean"] == pytest.approx(summary["stream_h2d_wait_ms"])
    assert agg["stream_h2d_wait_ms_max"] == pytest.approx(summary["stream_h2d_wait_ms"])
    assert agg["stream_layers_fetched"] == 2 * summary["stream_layers_fetched"]


def test_pinned_host_staging_reuse_no_memory_growth_across_requests(monkeypatch):
    pin_calls = 0

    def fake_pin(self):
        nonlocal pin_calls
        pin_calls += 1
        assert self.is_contiguous()
        return self.clone(memory_format=torch.contiguous_format)

    monkeypatch.setattr(torch.Tensor, "pin_memory", fake_pin)
    stream = ExpertStream("cpu", 0)
    stream.pin = True

    # Non-contiguous slice must be detached & contiguous before pinning.
    big = torch.arange(2 * 4 * 32, dtype=torch.int8).view(2, 4, 32)
    non_contig = big[:, :, ::2]
    assert not non_contig.is_contiguous()
    pinned_q = stream.host_tensor(non_contig)
    assert pinned_q.is_contiguous() and pinned_q.untyped_storage().nbytes() == pinned_q.nbytes

    layers = []
    for i in range(2, 6):
        q = stream.host_tensor(torch.full((2, 4, 16), i, dtype=torch.int8))
        sc = (
            stream.host_tensor(torch.full((2, 4, 1), i, dtype=torch.uint8)),
            stream.host_tensor(torch.full((2, 4), float(i))),
        )
        layer = Layer([Bank("fp4_g32", "fp4_g32", q, sc, q.clone(), sc)], [], 128, i)
        stream.register(layer)
        layers.append(layer)

    initial_host_bytes = stream.host_bytes
    initial_pin_calls = pin_calls
    host_ptrs = {idx: [t.data_ptr() for t in bank.tensors()] for idx, bank in stream.host.items()}

    # Simulate 3 multi-request batches with release_slots() (VAE decode) between requests.
    for _req in range(3):
        for _step in range(2):
            for layer in layers:
                stream.before_block(layer.index)
                with stream.acquire(layer) as active:
                    assert torch.equal(active.banks[0].up, layer.banks[0].up)
                stream.after_block(layer.index)
        assert len(stream.slots) == 2
        stream.release_slots()
        assert len(stream.slots) == 0
        # Zero host memory growth & zero extra pin allocations across requests!
        assert stream.host_bytes == initial_host_bytes
        assert pin_calls == initial_pin_calls
        assert {
            idx: [t.data_ptr() for t in bank.tensors()] for idx, bank in stream.host.items()
        } == host_ptrs

    stream.close()
    assert stream.host_bytes == 0 and not stream.host and not stream.slots


# ---------------------------------------------------------------------------
# 6. Profiles (s5000-1x-fast, s5000-1x-stream, s5000-2x-stream) + BACKBONE + LoRA 6-step
# ---------------------------------------------------------------------------


def _make_dummy_lora(path: Path) -> Path:
    lora_file = path / "distilled_6step.safetensors"
    save_file(
        {
            "diffusion_model.blocks.0.self_attn.qkv.lora_A.weight": torch.randn(4, 16),
            "diffusion_model.blocks.0.self_attn.qkv.lora_B.weight": torch.randn(16, 4),
        },
        lora_file,
        metadata={"lora_alpha": "4", "r": "4"},
    )
    return lora_file


def test_1x_2x_stream_profiles_with_fp8_backbone_lora_6step_and_profile_moe_dry_run(
    tmp_path, capsys
):
    example(tmp_path)
    (backbone_dir,) = convert(tmp_path, tmp_path / "variants", [Policy(BACKBONE)])
    lora_file = _make_dummy_lora(tmp_path)
    prof_out = tmp_path / "moe_profile.json"

    # 1) s5000-1x-fast profile natively uses BACKBONE FP8 + resident=4 + token_chunk_size=8192 + sage=True
    assert (
        main(
            [
                "infer",
                "--dry-run",
                "--profile",
                "s5000-1x-fast",
                "--base",
                str(backbone_dir),
                "--lora",
                str(lora_file),
                "--steps",
                "6",
                "--profile-moe",
                str(prof_out),
            ]
        )
        == 0
    )
    fast = json.loads(capsys.readouterr().out)
    assert fast["profile"]["policy"] == BACKBONE
    assert fast["profile"]["dense"] == "fp8"
    assert fast["profile"]["resident_moe_layers"] == 4
    assert fast["profile"]["token_chunk_size"] == 8192
    assert fast["profile"]["sage"] is True
    assert fast["profile"]["stream_offload"] is True
    assert fast["profile"]["native"] is True and fast["profile"]["fused_moe"] is True
    assert fast["config"]["dit_quantized"] is True
    assert fast["config"]["dit_quant_scheme"] == "fp8-triton"
    assert fast["config"]["request_defaults"]["infer_steps"] == 6
    assert fast["profile"]["lora"]["targets"] == 1
    assert fast["profile_moe"] is True

    # 2) s5000-1x-stream & s5000-2x-stream auto-detect BACKBONE via --base and bump resident layers!
    for prof_name, expected_resident in [("s5000-1x-stream", 6), ("s5000-2x-stream", 16)]:
        assert (
            main(
                [
                    "infer",
                    "--dry-run",
                    "--profile",
                    prof_name,
                    "--base",
                    str(backbone_dir),
                    "--lora",
                    str(lora_file),
                    "--steps",
                    "6",
                    "--profile-moe",
                    str(prof_out),
                ]
            )
            == 0
        )
        rep = json.loads(capsys.readouterr().out)
        assert rep["profile"]["policy"] == BACKBONE
        assert rep["profile"]["dense"] == "fp8"
        assert rep["profile"]["resident_moe_layers"] == expected_resident
        assert rep["config"]["dit_quant_scheme"] == "fp8-triton"
        assert rep["config"]["request_defaults"]["infer_steps"] == 6
        assert rep["profile_moe"] is True

    # 3) Explicit --resident-moe-layers overrides automatic FP8-backbone bonus
    assert (
        main(
            [
                "infer",
                "--dry-run",
                "--profile",
                "s5000-1x-stream",
                "--base",
                str(backbone_dir),
                "--resident-moe-layers",
                "5",
                "--no-native",
            ]
        )
        == 0
    )
    override = json.loads(capsys.readouterr().out)
    assert override["profile"]["resident_moe_layers"] == 5
    assert override["profile"]["native"] is False
    assert override["profile"]["fused_moe"] is True


def test_cli_and_moe_profiler_imports_remain_torch_free():
    script = (
        "import sys; "
        "import magi2_kit.cli; "
        "from magi2_kit.integrations.lightx2v.moe_profiler import MoeProfiler, merge_profiles; "
        "assert 'torch' not in sys.modules, 'torch eagerly imported'"
    )
    res = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr


# ---------------------------------------------------------------------------
# 7. PR #4 Review Regression Tests (B1-B5 + Workspace Normalization)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "counts,rows",
    [
        (torch.tensor([2], dtype=torch.int32), 1),
        (torch.tensor([1], dtype=torch.int32), 2),
        (torch.tensor([-1, 2], dtype=torch.int32), 1),
        (torch.tensor([4294967297], dtype=torch.int64), 1),
        (torch.tensor([0x7FFFFFFF], dtype=torch.int32), 0x7FFFFFFF),
        (torch.tensor([1 << 30, 1 << 30], dtype=torch.int32), 1 << 31),
    ],
)
def test_b1_build_layout_rejects_invalid_counts_and_overflow(counts, rows, monkeypatch):
    lib = _FullNativeMockLib()
    monkeypatch.setattr(jit, "_stream", lambda t: 777)
    ops = jit.NativeOps(lib)

    # Native path must reject BEFORE launching table fill!
    with pytest.raises(ValueError):
        ops.build_layout(counts, rows, 256)
    assert lib.calls.get("layout_fill_tables", 0) == 0

    with pytest.raises(ValueError):
        build_padded_layout(counts, rows, "fp4_g32", native=ops)
    assert lib.calls.get("layout_fill_tables", 0) == 0

    # PyTorch fallback path must also reject every counterexample!
    with pytest.raises(ValueError):
        build_padded_layout(counts, rows, "fp4_g32", native=None)


def test_b2_gather_and_swiglu_capacity_device_and_index_bounds(monkeypatch):
    lib = _FullNativeMockLib()
    monkeypatch.setattr(jit, "_stream", lambda t: 777)
    ops = jit.NativeOps(lib)

    q2 = torch.zeros((2, 512), dtype=torch.float8_e4m3fn)
    s2 = torch.ones((2, 1), dtype=torch.float32)
    gu2 = torch.zeros((2, 4096), dtype=torch.bfloat16)

    # Astra counterexample 1: scatter gather_to_padded with 2 rows into rows=1
    with pytest.raises(ValueError, match="n_valid <= rows"):
        ops.gather_to_padded(q2, s2, None, None, 1)

    # Astra counterexample 2: scatter swiglu_valid with 2-row gu into rows=1
    with pytest.raises(ValueError, match="n_valid <= m_out"):
        ops.swiglu_valid(gu2, False, 0, rows=1)

    # Astra counterexample 3: same_layout=True with 2-row gu and 3-elem pad_to_src
    with pytest.raises(ValueError, match="same_layout"):
        ops.swiglu_valid(
            gu2, False, 0, pad_to_src=torch.tensor([0, 1, -1], dtype=torch.int32), same_layout=True
        )

    # Mismatched src/dst and tok/dst lengths
    with pytest.raises(ValueError, match="same length"):
        ops.gather_to_padded(
            q2, s2, torch.tensor([0, 1]), torch.tensor([0]), 4
        )
    with pytest.raises(ValueError, match="same length"):
        ops.swiglu_valid(
            gu2, False, 0, src=torch.tensor([0, 1]), dst=torch.tensor([0]), rows=4
        )

    # Cross-device mismatch (cpu vs meta)
    meta_s2 = torch.empty((2, 1), dtype=torch.float32, device="meta")
    meta_idx = torch.empty((2,), dtype=torch.int64, device="meta")
    meta_p2s = torch.empty((2,), dtype=torch.int32, device="meta")
    meta_out = (
        torch.empty((2, 512), dtype=torch.uint8, device="meta"),
        torch.empty((2, 1), dtype=torch.float32, device="meta"),
    )
    with pytest.raises(ValueError, match="device"):
        ops.gather_to_padded(q2, meta_s2, None, None, 2)
    with pytest.raises(ValueError, match="device"):
        ops.gather_to_padded(q2, s2, meta_idx, None, 2)
    with pytest.raises(ValueError, match="device"):
        ops.gather_to_padded(q2, s2, None, meta_idx, 2)
    with pytest.raises(ValueError, match="device"):
        ops.gather_to_padded(q2, s2, None, None, 2, pad_to_valid=meta_p2s)
    with pytest.raises(ValueError, match="invalid preallocated"):
        ops.gather_to_padded(q2, s2, None, None, 2, out=meta_out)
    with pytest.raises(ValueError, match="device"):
        ops.swiglu_valid(gu2, False, 0, pad_to_src=meta_p2s)
    with pytest.raises(ValueError, match="device"):
        ops.swiglu_valid(gu2, False, 0, src=meta_idx)
    with pytest.raises(ValueError, match="device"):
        ops.swiglu_valid(gu2, False, 0, dst=meta_idx)

    # Out-of-range indices rejected when validate_indices=True (default)
    with pytest.raises(ValueError, match="out of range"):
        ops.gather_to_padded(q2, s2, torch.tensor([0, 2]), torch.tensor([0, 1]), 2)
    with pytest.raises(ValueError, match="out of range"):
        ops.gather_to_padded(q2, s2, torch.tensor([-1, 0]), torch.tensor([0, 1]), 2)
    with pytest.raises(ValueError, match="out of range"):
        ops.gather_to_padded(q2, s2, torch.tensor([0, 1]), torch.tensor([0, 2]), 2)
    with pytest.raises(ValueError, match="out of range"):
        ops.gather_to_padded(
            q2, s2, torch.tensor([0, 1]), None, 3, pad_to_valid=torch.tensor([0, -2, 1], dtype=torch.int32)
        )
    with pytest.raises(ValueError, match="out of range"):
        ops.gather_to_padded(
            q2, s2, torch.tensor([0, 1]), None, 3, pad_to_valid=torch.tensor([0, 2, -1], dtype=torch.int32)
        )
    with pytest.raises(ValueError, match="out of range"):
        ops.swiglu_valid(
            gu2, False, 0, pad_to_src=torch.tensor([0, -2, 1], dtype=torch.int32), same_layout=False
        )
    with pytest.raises(ValueError, match="out of range"):
        ops.swiglu_valid(
            gu2, False, 0, pad_to_src=torch.tensor([0, 2, -1], dtype=torch.int32), same_layout=False
        )
    with pytest.raises(ValueError, match="out of range"):
        ops.swiglu_valid(gu2, False, 0, src=torch.tensor([0, 2]), dst=torch.tensor([0, 1]), rows=2)
    with pytest.raises(ValueError, match="out of range"):
        ops.swiglu_valid(gu2, False, 0, src=torch.tensor([0, 1]), dst=torch.tensor([0, 2]), rows=2)

    # Valid call with validate_indices=False works cleanly
    out_q, out_s = ops.swiglu_valid(
        gu2,
        False,
        0,
        pad_to_src=torch.tensor([0, -1, 1, -1], dtype=torch.int32),
        same_layout=False,
        rows=4,
        validate_indices=False,
    )
    assert out_q.shape == (4, 2048) and out_s.shape == (4, 1)


def test_b3_unified_preallocated_out_alignment_and_ownership(monkeypatch):
    lib = _FullNativeMockLib()
    monkeypatch.setattr(jit, "_stream", lambda t: 777)
    ops = jit.NativeOps(lib)

    # Unaligned buffer: byte offset +1 -> data_ptr() % 16 != 0
    unaligned_2048 = torch.empty(4097, dtype=torch.uint8)[1:].view(2, 2048)
    assert unaligned_2048.data_ptr() % 16 != 0
    s2 = torch.empty((2, 1), dtype=torch.float32)

    unaligned_512 = torch.empty(1025, dtype=torch.uint8)[1:].view(2, 512)
    assert unaligned_512.data_ptr() % 16 != 0

    gu2 = torch.randn((2, 4096), dtype=torch.bfloat16)
    x2 = torch.randn((2, 512), dtype=torch.bfloat16)
    q_in = torch.zeros((2, 512), dtype=torch.float8_e4m3fn)
    s_in = torch.ones((2, 1), dtype=torch.float32)
    tok = torch.tensor([0, 1], dtype=torch.int64)
    dst = torch.tensor([0, 1], dtype=torch.int64)

    # Must raise ValueError (NEVER silently clone & drop caller's buffer!)
    with pytest.raises(ValueError, match="16-byte aligned"):
        ops.swiglu_valid(gu2, False, 0, out=(unaligned_2048, s2))
    with pytest.raises(ValueError, match="16-byte aligned"):
        ops.swiglu_valid(gu2, False, 0, out=(unaligned_2048.view(torch.float8_e4m3fn), s2))
    with pytest.raises(ValueError, match="16-byte aligned"):
        ops.swiglu(gu2, False, 0, None, None, 2, out=(unaligned_2048, s2))
    with pytest.raises(ValueError, match="16-byte aligned"):
        ops.gather_to_padded(q_in, s_in, tok, dst, 2, out=(unaligned_512, s2))
    with pytest.raises(ValueError, match="16-byte aligned"):
        ops.gather(x2, tok, dst, 2, 0, False, out=(unaligned_512, s2))
    with pytest.raises(ValueError, match="16-byte aligned"):
        fused_ops.gather_to_padded_fp8(q_in, s_in, tok, dst, 2, out=(unaligned_512, s2))
    with pytest.raises(ValueError, match="16-byte aligned"):
        fused_ops.swiglu7_fwht_quant_valid_rows(gu2, dst, 2, out=(unaligned_2048, s2))

    # Wrong dtype & non-contiguous rejected
    with pytest.raises(ValueError, match="invalid preallocated"):
        ops.swiglu_valid(gu2, False, 0, out=(torch.empty((2, 2048), dtype=torch.int8), s2))
    with pytest.raises(ValueError, match="invalid preallocated"):
        ops.swiglu_valid(
            gu2, False, 0, out=(torch.empty((2048, 2), dtype=torch.uint8).t(), s2)
        )

    # Valid aligned preallocated out (both uint8 and float8_e4m3fn) is mutated IN-PLACE!
    for q_dtype in (torch.uint8, torch.float8_e4m3fn):
        out_q = torch.empty((2, 2048), dtype=q_dtype)
        out_s = torch.empty((2, 1), dtype=torch.float32)
        res_q, res_s = ops.swiglu_valid(gu2, False, 128, out=(out_q, out_s))
        assert res_q.dtype == torch.float8_e4m3fn
        assert res_q.data_ptr() == out_q.data_ptr()
        assert res_s.data_ptr() == out_s.data_ptr()

        gq = torch.empty((2, 512), dtype=q_dtype)
        gs = torch.empty((2, 1), dtype=torch.float32)
        rgq, rgs = ops.gather_to_padded(q_in, s_in, tok, dst, 2, out=(gq, gs))
        assert rgq.dtype == torch.float8_e4m3fn
        assert rgq.data_ptr() == gq.data_ptr()
        assert rgs.data_ptr() == gs.data_ptr()


def test_b4_legacy_three_symbol_lib_fallbacks_and_gather_non_mult4_h256(monkeypatch):
    full_lib = _FullNativeMockLib()
    # Legacy 3-symbol library exposing ONLY the original 3 launchers
    legacy_lib = SimpleNamespace(
        launch_gather_fp8_d512=full_lib.launch_gather_fp8_d512,
        launch_swiglu7_fp8_h2048=full_lib.launch_swiglu7_fp8_h2048,
        launch_unpad_weighted_combine_d512_k8=full_lib.launch_unpad_weighted_combine_d512_k8,
    )
    monkeypatch.setattr(jit, "_stream", lambda t: 777)
    ops_legacy = jit.NativeOps(legacy_lib)
    ops_full = jit.NativeOps(full_lib)
    assert not ops_legacy.has_gather_to_padded
    assert not ops_legacy.has_swiglu_valid
    assert not ops_legacy.has_layout

    gen = torch.Generator().manual_seed(777)

    # 1) Asymmetric FP8 W13 -> FP4 W2: 2 valid gu rows mapped via pad_to_src=[0, -1, 1, -1]
    gu_asym = (torch.randn((2, 4096), generator=gen) * 3.0).bfloat16()
    p2s = torch.tensor([0, -1, 1, -1], dtype=torch.int32)
    ref_q, ref_s = ops_full.swiglu_valid(gu_asym, False, 128, pad_to_src=p2s, same_layout=False, rows=4)

    # Without out
    leg_q, leg_s = ops_legacy.swiglu_valid(gu_asym, False, 128, pad_to_src=p2s, same_layout=False, rows=4)
    assert torch.equal(leg_q.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(leg_s, ref_s)

    # With preallocated out (mutated in-place!)
    pre_q = torch.empty((4, 2048), dtype=torch.uint8)
    pre_s = torch.empty((4, 1), dtype=torch.float32)
    leg_oq, leg_os = ops_legacy.swiglu_valid(
        gu_asym, False, 128, pad_to_src=p2s, same_layout=False, rows=4, out=(pre_q, pre_s)
    )
    assert leg_oq.data_ptr() == pre_q.data_ptr() and leg_os.data_ptr() == pre_s.data_ptr()
    assert torch.equal(leg_oq.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(leg_os, ref_s)

    # NaN-poisoned padding in same_layout=True must NOT leak in legacy fallback!
    gu_sym = torch.full((4, 4096), float("nan"), dtype=torch.bfloat16)
    gu_sym[0] = gu_asym[0]
    gu_sym[2] = gu_asym[1]
    sym_q, sym_s = ops_legacy.swiglu_valid(gu_sym, False, 128, pad_to_src=p2s, same_layout=True, rows=4)
    assert torch.isfinite(sym_q.float()).all() and torch.isfinite(sym_s).all()
    assert torch.equal(sym_q.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(sym_s, ref_s)

    # 2) Legacy gather_to_padded with pad_to_valid (with and without out)
    x_src = torch.randn((3, 512), generator=gen).bfloat16()
    q_x, s_x = quantize_activations_fp8(x_src.float(), block_k=None)
    tok = torch.tensor([2, 0], dtype=torch.int64)
    p2v = torch.tensor([0, -1, 1, -1], dtype=torch.int32)
    ref_gq, ref_gs = ops_full.gather_to_padded(q_x, s_x, tok, None, 4, pad_to_valid=p2v)
    leg_gq, leg_gs = ops_legacy.gather_to_padded(q_x, s_x, tok, None, 4, pad_to_valid=p2v)
    assert torch.equal(leg_gq.view(torch.uint8), ref_gq.view(torch.uint8))
    assert torch.equal(leg_gs, ref_gs)

    pre_gq = torch.empty((4, 512), dtype=torch.uint8)
    pre_gs = torch.empty((4, 1), dtype=torch.float32)
    leg_ogq, leg_ogs = ops_legacy.gather_to_padded(
        q_x, s_x, tok, None, 4, pad_to_valid=p2v, out=(pre_gq, pre_gs)
    )
    assert leg_ogq.data_ptr() == pre_gq.data_ptr() and leg_ogs.data_ptr() == pre_gs.data_ptr()
    assert torch.equal(leg_ogq.view(torch.uint8), ref_gq.view(torch.uint8))
    assert torch.equal(leg_ogs, ref_gs)

    # 3) NativeOps.gather(..., dst=None, block=False) with non-mult-4 count & rot=256
    tok5 = torch.tensor([0, 2, 1, 2, 0], dtype=torch.int64)
    g5_q, g5_s = ops_legacy.gather(x_src, tok5, None, 5, 256, False)
    ref5_q, ref5_s = quantize_activations_fp8(fwht(x_src.index_select(0, tok5).float(), 256))
    assert torch.equal(g5_q.view(torch.uint8), ref5_q.view(torch.uint8))
    assert torch.equal(g5_s, ref5_s)

    # 4) Regression checks: alignment==1 counts, m_pad==0 gather_to_padded, pad_to_valid tok=None bound, gather len checks
    with pytest.raises(ValueError):
        build_padded_layout(torch.tensor([-1, 2], dtype=torch.int32), 1, "fp8_block128")
    with pytest.raises(ValueError):
        build_padded_layout(torch.tensor([2], dtype=torch.int32), 1, "fp8_block128")
    with pytest.raises(ValueError):
        fused_ops.gather_to_padded_fp8(q_x, s_x, tok, None, 0)
    with pytest.raises(ValueError):
        fused_ops.gather_to_padded_fp8(q_x, s_x, tok, None, 0, pad_to_valid=torch.tensor([0], dtype=torch.int32))
    with pytest.raises(ValueError, match="pad_to_valid"):
        ops_full.gather_to_padded(
            q_x[:2], s_x[:2], None, torch.tensor([0, 1, 2, 3], dtype=torch.int64), 4,
            pad_to_valid=torch.tensor([0, 2, -1, -1], dtype=torch.int32),
        )
    with pytest.raises(ValueError):
        ops_full.gather(x_src, tok5, torch.arange(5, dtype=torch.int64), 4, 0, False, validate_indices=False)
    with pytest.raises(ValueError):
        ops_full.gather(
            x_src, tok, torch.tensor([0, 1], dtype=torch.int64), 4, 0, False,
            pad_to_valid=torch.tensor([0, 1], dtype=torch.int32), validate_indices=False,
        )

    # 5) Regression checks for B1 (gather_to_padded tok=None > len(q_x)), B2 (swiglu_valid/swiglu src=None > len(gu)),
    #    and B3 (gather dst=None + pad_to_valid matches identically on 7-symbol and legacy 3-symbol libs)
    for vi in (True, False):
        with pytest.raises(ValueError):
            ops_full.gather_to_padded(q_x[:2], s_x[:2], None, torch.arange(3, dtype=torch.int64), 3, validate_indices=vi)
        with pytest.raises(ValueError):
            ops_legacy.gather_to_padded(q_x[:2], s_x[:2], None, torch.arange(3, dtype=torch.int64), 3, validate_indices=vi)
        with pytest.raises(ValueError):
            ops_full.swiglu_valid(gu_asym[:2], False, 0, dst=torch.arange(3, dtype=torch.int64), rows=3, validate_indices=vi)
        with pytest.raises(ValueError):
            ops_legacy.swiglu_valid(gu_asym[:2], False, 0, dst=torch.arange(3, dtype=torch.int64), rows=3, validate_indices=vi)
        with pytest.raises(ValueError):
            ops_full.swiglu(gu_asym[:2], False, 0, None, torch.arange(3, dtype=torch.int64), 3, validate_indices=vi)
    with pytest.raises(ValueError):
        fused_ops.gather_to_padded_fp8(q_x[:2], s_x[:2], None, torch.arange(3, dtype=torch.int64), 3)

    for rot_val in (0, 128, 256):
        gf_q, gf_s = ops_full.gather(x_src, tok, None, 4, rot_val, False, pad_to_valid=p2v)
        gl_q, gl_s = ops_legacy.gather(x_src, tok, None, 4, rot_val, False, pad_to_valid=p2v)
        assert torch.equal(gf_q.view(torch.uint8), gl_q.view(torch.uint8))
        assert torch.equal(gf_s, gl_s)
        # Padding rows 1 and 3 must be zeroed with scale=1.0, active rows 0 and 2 populated
        assert (gf_q.view(torch.uint8)[1] == 0).all() and (gf_q.view(torch.uint8)[3] == 0).all()
        assert gf_s[1].item() == 1.0 and gf_s[3].item() == 1.0
        assert (gf_q.view(torch.uint8)[0] != 0).any() and (gf_q.view(torch.uint8)[2] != 0).any()

    # B1 regression: 4-row block=True, rot=0, dst=None, pad_to_valid!=None on legacy 3-symbol lib
    # must pass use_pad_dst=0 & block128_scale=1 so block-128 scales match 7-symbol and fused_ops!
    x_src4 = torch.randn(4, 512, dtype=torch.bfloat16)
    tok4 = torch.tensor([0, 1], dtype=torch.int64)
    p2v4 = torch.tensor([0, -1, 1, -1], dtype=torch.int32)
    b1_calls: list[tuple[int, int]] = []
    orig_legacy_gather = ops_legacy.lib.launch_gather_fp8_d512

    def spy_legacy_gather(*args):
        # Signature: x, src, pad, q, s, n_rows, rot, block128_scale, use_pad_dst, stream
        b1_calls.append((int(args[7]), int(args[8])))
        return orig_legacy_gather(*args)

    ops_legacy.lib.launch_gather_fp8_d512 = spy_legacy_gather
    try:
        gf_bq, gf_bs = ops_full.gather(x_src4, tok4, None, 4, 0, True, pad_to_valid=p2v4)
        gl_bq, gl_bs = ops_legacy.gather(x_src4, tok4, None, 4, 0, True, pad_to_valid=p2v4)
    finally:
        ops_legacy.lib.launch_gather_fp8_d512 = orig_legacy_gather
    assert b1_calls == [(1, 0)], f"expected (block128_scale=1, use_pad_dst=0), got {b1_calls}"
    assert gl_bs.shape == (4, 4) and gf_bs.shape == (4, 4)
    assert torch.equal(gf_bq.view(torch.uint8), gl_bq.view(torch.uint8))
    assert torch.equal(gf_bs, gl_bs)
    assert torch.allclose(gl_bs[1], torch.ones(4)) and torch.allclose(gl_bs[3], torch.ones(4))

    # B2 regression: partial identity scatter (tok_idx=None, 0 < n_valid < len(q_x)) must match
    # native kernel across fused_ops, 7-symbol/legacy gather_to_padded, and NativeOps.swiglu.
    dst_partial = torch.tensor([2, 0], dtype=torch.int64)
    ref_pq, ref_ps = ops_full.gather_to_padded(q_x, s_x, None, dst_partial, 3, validate_indices=True)
    for vi in (True, False):
        leg_pq, leg_ps = ops_legacy.gather_to_padded(q_x, s_x, None, dst_partial, 3, validate_indices=vi)
        assert torch.equal(ref_pq.view(torch.uint8), leg_pq.view(torch.uint8))
        assert torch.equal(ref_ps, leg_ps)
    fo_pq, fo_ps = fused_ops.gather_to_padded_fp8(q_x, s_x, None, dst_partial, 3)
    assert torch.equal(ref_pq.view(torch.uint8), fo_pq.view(torch.uint8))
    assert torch.equal(ref_ps, fo_ps)
    assert torch.equal(fo_pq.view(torch.uint8)[2], q_x.view(torch.uint8)[0])
    assert torch.equal(fo_pq.view(torch.uint8)[0], q_x.view(torch.uint8)[1])
    assert (fo_pq.view(torch.uint8)[1] == 0).all() and fo_ps[1].item() == 1.0
    sw_pq, sw_ps = ops_full.swiglu(gu_asym, False, 0, None, dst_partial, 3)
    sw_ref_q, sw_ref_s = ops_full.swiglu(gu_asym[:2], False, 0, None, dst_partial, 3)
    assert torch.equal(sw_pq.view(torch.uint8), sw_ref_q.view(torch.uint8))
    assert torch.equal(sw_ps, sw_ref_s)


def test_b5_expert_stream_async_event_h2d_timing_no_sync_in_acquire():
    events_log: list[str] = []
    # Synthetic GPU wait durations per acquire() call in ms
    wait_schedule = iter([1.25, 0.5, 2.75, 0.0])

    class AsyncTimingEvent:
        def __init__(self, *, enable_timing: bool = False):
            self.enable_timing = enable_timing
            self.recorded_on: str | None = None
            self.synced = False
            self._elapsed = 0.0

        def record(self, stream):
            self.recorded_on = stream.name
            events_log.append(f"record:{stream.name}:timing={self.enable_timing}")

        def synchronize(self):
            self.synced = True
            events_log.append("event.sync")

        def query(self):
            return False

        def elapsed_time(self, end_ev):
            assert self.enable_timing and end_ev.enable_timing
            assert end_ev.synced
            return end_ev._elapsed

    class AsyncStream:
        def __init__(self, name: str):
            self.name = name
            self._pending_start = None

        def wait_event(self, ev):
            events_log.append(f"wait:{self.name}")

        def synchronize(self):
            events_log.append(f"{self.name}.sync")

    created_timing_events: list[AsyncTimingEvent] = []

    def make_event(*, enable_timing: bool = False):
        ev = AsyncTimingEvent(enable_timing=enable_timing)
        if enable_timing:
            created_timing_events.append(ev)
            if len(created_timing_events) % 2 == 0:
                ev._elapsed = next(wait_schedule)
        return ev

    profiler = MoeProfiler()
    stream = ExpertStream("cpu", 0, profiler=profiler)
    compute = AsyncStream("compute")
    stream.runtime = SimpleNamespace(
        stream=lambda st: nullcontext(),
        Event=make_event,
        current_stream=lambda _: compute,
    )
    stream.transfer = AsyncStream("h2d")
    layers = [_small_fp4_layer(i) for i in range(2, 6)]
    for layer in layers:
        stream.register(layer)

    for layer in layers:
        stream.before_block(layer.index)
        with stream.acquire(layer):
            pass
        stream.after_block(layer.index)

    # CRITICAL (B5): ZERO synchronize() calls during forward pass / acquire()!
    assert "compute.sync" not in events_log
    assert "h2d.sync" not in events_log
    assert "event.sync" not in events_log
    assert stream.h2d_wait_ms == 0.0
    assert len(stream._pending_wait_events) == 4
    # Verify exact record(start) -> wait_event -> record(end) sequence on compute stream
    first_start = events_log.index("record:compute:timing=True")
    assert events_log[first_start : first_start + 3] == [
        "record:compute:timing=True",
        "wait:compute",
        "record:compute:timing=True",
    ]

    # Calling profiler.summary() automatically flushes pending async events once!
    summary1 = profiler.summary(rank=0)
    assert summary1["stream_h2d_wait_ms"] == pytest.approx(1.25 + 0.5 + 2.75 + 0.0)
    assert stream.h2d_wait_ms == pytest.approx(4.5)
    assert len(stream._pending_wait_events) == 0

    # Idempotent: calling summary() or flush_h2d_events() again does NOT double-count!
    summary2 = profiler.summary(rank=0)
    assert summary2["stream_h2d_wait_ms"] == pytest.approx(4.5)
    assert stream.flush_h2d_events() == 0.0


def test_workspace_normalization_pid_isolation_and_scoped_release(monkeypatch):
    import os

    clear_padded_workspaces()

    # 1) String "cpu" vs torch.device("cpu") must hit cache (NOT 100% cache misses!)
    ws_cpu = get_padded_workspace("cpu")
    assert ws_cpu is get_padded_workspace(torch.device("cpu"))
    q1, s1 = ws_cpu.quant_buffers(64, 512, 1, "cpu")
    hits_before = ws_cpu.hits
    q2, s2 = ws_cpu.quant_buffers(64, 512, 1, "cpu")
    assert ws_cpu.hits == hits_before + 1
    assert q2.data_ptr() == q1.data_ptr() and s2.data_ptr() == s1.data_ptr()
    lay1 = ws_cpu.layout_buffers(256, 32, "cpu", slot=0)
    hits_before = ws_cpu.hits
    lay2 = ws_cpu.layout_buffers(256, 32, "cpu", slot=0)
    assert ws_cpu.hits == hits_before + 1
    assert lay2[0].data_ptr() == lay1[0].data_ptr()
    p1 = ws_cpu.prefix_buffers(8, "cpu")
    hits_before = ws_cpu.hits
    p2 = ws_cpu.prefix_buffers(8, "cpu")
    assert ws_cpu.hits == hits_before + 1
    assert p2[0].data_ptr() == p1[0].data_ptr()

    # 2) Indexless accelerator ("cuda" / "musa") and explicit ":0" normalize to the same workspace key!
    orig_get_mod = torch.get_device_module

    def fake_get_mod(dev):
        if torch.device(dev).type == "cuda":
            return SimpleNamespace(current_device=lambda: 0)
        return orig_get_mod(dev)

    monkeypatch.setattr(torch, "get_device_module", fake_get_mod)
    ws_acc_a = get_padded_workspace("cuda")
    ws_acc_b = get_padded_workspace("cuda:0")
    ws_acc_1 = get_padded_workspace("cuda:1")
    assert ws_acc_a is ws_acc_b
    assert ws_acc_a is not ws_acc_1

    # 3) Scoped clear_padded_workspaces(device) clears ONLY that device!
    ws_acc_a.quant_buffers(64, 512, 1, "cpu")
    ws_acc_1.quant_buffers(64, 512, 1, "cpu")
    assert clear_padded_workspaces("cuda") is True
    assert ws_acc_a.alloc_bytes == 0
    assert ws_acc_1.alloc_bytes > 0
    assert ws_cpu.alloc_bytes > 0

    # DecodeGuard.prepare(runner) clears ONLY runner.device's workspace!
    rt = SimpleNamespace(
        empty_cache=lambda: None,
        mem_get_info=lambda: (HEADROOM if ws_cpu.alloc_bytes == 0 else HEADROOM - 1, 80 * 2**30),
    )
    monkeypatch.setattr(
        torch,
        "get_device_module",
        lambda d: rt if torch.device(d).type == "cpu" else fake_get_mod(d),
    )
    guard = DecodeGuard({0: Layer([], [], 0, 2, handle=torch.zeros(1))})
    guard.prepare(SimpleNamespace(is_main_process=True, device="cpu"))
    assert ws_cpu.alloc_bytes == 0
    assert ws_acc_1.alloc_bytes > 0  # Other device untouched!
    guard.restore()

    # 4) Forked child PID gets its own isolated workspace & clear only affects current PID!
    real_pid = os.getpid()
    parent_ws = get_padded_workspace("cpu")
    parent_ws.quant_buffers(32, 512, 1, "cpu")
    monkeypatch.setattr(os, "getpid", lambda: real_pid + 99999)
    child_ws = get_padded_workspace("cpu")
    assert child_ws is not parent_ws
    assert child_ws.alloc_bytes == 0
    child_ws.quant_buffers(32, 512, 1, "cpu")
    assert clear_padded_workspaces() is True
    assert child_ws.alloc_bytes == 0
    assert parent_ws.alloc_bytes > 0  # Parent workspace untouched by child clear!
    monkeypatch.undo()
    clear_padded_workspaces()
