"""Tests for magi2_kit.backends against independent references."""

from __future__ import annotations

import math
import sys

import numpy as np
import pytest
import torch

from magi2_kit.backends import Magi2Backend, MusaBackend, TorchBackend
from magi2_kit.backends.musa import counts_to_m_indices, pad_grouped_for_deepgemm
from magi2_kit.backends.triton_w4 import (
    compute_expert_starts,
    select_mp31_w4_config,
    simulate_mp31_w4_grouped_mm,
    triton_grouped_w4a8,
    triton_grouped_w4a16,
)
from magi2_kit.quantize.formats import quantize_fp4, quantize_tensor
from magi2_kit.quantize.hadamard import fwht

# ---------------------------------------------------------------------------
# Independent NumPy / pure-PyTorch reference implementations (no backend code)
# ---------------------------------------------------------------------------


def _numpy_sylvester_hadamard(size: int) -> np.ndarray:
    """Build normalized Sylvester Hadamard matrix H_size / sqrt(size) directly."""
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < size:
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(size)


def _independent_fwht(x: torch.Tensor, size: int) -> torch.Tensor:
    h = torch.from_numpy(_numpy_sylvester_hadamard(size)).to(torch.float64)
    y = x.to(torch.float64).reshape(-1, size) @ h.T
    return y.reshape_as(x).to(x.dtype)


def _independent_dequant(q: torch.Tensor, scale: torch.Tensor | None, kind: str) -> torch.Tensor:
    if kind == "bf16":
        return q.float()
    if kind == "fp8_channel":
        return q.float() * scale.float()
    if kind == "fp8_block128":
        n, k = q.shape[-2:]
        s = scale.float().repeat_interleave(128, dim=-2).repeat_interleave(128, dim=-1)
        return q.float() * s[..., :n, :k]
    if kind == "int4_g128":
        q_np = q.cpu().numpy()
        lo = (q_np & 0x0F).astype(np.int16)
        lo = np.where(lo >= 8, lo - 16, lo)
        hi = ((q_np >> 4) & 0x0F).astype(np.int16)
        hi = np.where(hi >= 8, hi - 16, hi)
        unpacked = np.empty((*q_np.shape[:-1], q_np.shape[-1] * 2), dtype=np.float32)
        unpacked[..., 0::2] = lo
        unpacked[..., 1::2] = hi
        s_np = scale.cpu().numpy().astype(np.float32)
        s_exp = np.repeat(s_np, 128, axis=-1)
        return torch.from_numpy(unpacked * s_exp)
    raise AssertionError(f"unexpected kind {kind}")


def _independent_quant_dequant_act(x: torch.Tensor, kind: str) -> torch.Tensor:
    x_f = x.float()
    tiny = torch.finfo(torch.float32).tiny
    if kind in ("fp8_block128", "int4_g128"):
        g = x_f.reshape(x.shape[0], -1, 128)
        peak = g.abs().amax(dim=-1, keepdim=True)
        s = torch.where(peak == 0, 1.0, (peak / 448.0).clamp_min(tiny))
        q = (g / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return (q.float() * s).reshape_as(x_f)
    peak = x_f.abs().amax(dim=-1, keepdim=True)
    s = torch.where(peak == 0, 1.0, (peak / 448.0).clamp_min(tiny))
    q = (x_f / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.float() * s


def _independent_grouped_mm(
    x: torch.Tensor,
    q: torch.Tensor,
    scale: torch.Tensor | None,
    counts: torch.Tensor,
    kind: str,
    *,
    rotation: int = 0,
    a8: bool = False,
) -> torch.Tensor:
    out_dtype = x.dtype if x.dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
    rows = x.shape[0]
    n = q.shape[1]
    if rows == 0:
        return torch.empty((0, n), dtype=out_dtype)
    xw = _independent_fwht(x, rotation) if rotation else x
    xf = _independent_quant_dequant_act(xw, kind) if a8 else xw.float()
    w_all = _independent_dequant(q, scale, kind)
    chunks = []
    off = 0
    for e, c in enumerate(counts.tolist()):
        if c == 0:
            continue
        chunks.append((xf[off : off + c] @ w_all[e].T).to(out_dtype))
        off += c
    return torch.cat(chunks, dim=0)


def _independent_route_numpy(
    tokens: torch.Tensor,
    gate: torch.Tensor,
    bias: torch.Tensor | None,
) -> tuple[np.ndarray, np.ndarray]:
    t_np = tokens.float().numpy()  # [T, H, D]
    g_np = gate.float().numpy()
    x = np.transpose(t_np, (1, 0, 2))  # [H, T, D]
    if g_np.ndim == 2:
        logits = np.matmul(x, g_np.T)  # [H, T, E]
    else:
        logits = np.matmul(x, np.transpose(g_np, (0, 2, 1)))  # [H, T, E]
    scores = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
    scores_f32 = scores.astype(np.float32)
    if bias is not None:
        b = bias.float().numpy()
        if b.ndim == 1:
            b = b[None, None, :]
        elif b.ndim == 2:
            b = b[:, None, :]
        sel = scores_f32 + b
    else:
        sel = scores_f32
    ids = np.argsort(-sel, axis=-1, kind="stable")[..., :8]
    unbiased = np.take_along_axis(scores_f32, ids, axis=-1)
    weights = (unbiased / unbiased.sum(axis=-1, keepdims=True)) * np.float32(5.16)
    return ids, weights.astype(np.float32)


def _independent_swiglu7_numpy(x: torch.Tensor) -> np.ndarray:
    arr = x.float().numpy().astype(np.float64)
    g = np.minimum(arr[..., 0::2], 7.0)
    u = np.clip(arr[..., 1::2], -7.0, 7.0)
    sig = 1.0 / (1.0 + np.exp(-1.702 * g))
    return (g * sig * (u + 1.0)).astype(np.float32)


# ---------------------------------------------------------------------------
# Exports & Lazy Imports
# ---------------------------------------------------------------------------


def test_exports_and_lazy_imports():
    assert issubclass(TorchBackend, Magi2Backend)
    assert issubclass(MusaBackend, Magi2Backend)

    # Hardware-specific libraries must not be imported eagerly by magi2_kit.backends.
    for mod in ("torch_musa", "triton", "mate", "deep_gemm", "mt_deep_gemm"):
        assert mod not in sys.modules

    musa = MusaBackend()
    caps = musa.capabilities()
    assert set(caps.keys()) == {
        "torch_musa",
        "musa_device",
        "triton",
        "mate",
        "deep_gemm",
        "allow_fallback",
    }
    assert caps["allow_fallback"] is True


# ---------------------------------------------------------------------------
# swiglu7 Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend_cls", [TorchBackend, MusaBackend])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_swiglu7_matches_independent_reference(backend_cls, dtype):
    torch.manual_seed(0)
    backend = backend_cls()
    x = (torch.randn(5, 16, 128) * 5.0).to(dtype)
    got = backend.swiglu7(x)
    assert got.shape == (5, 16, 64)
    assert got.dtype == dtype

    ref = torch.from_numpy(_independent_swiglu7_numpy(x)).to(dtype)
    atol = 1e-5 if dtype == torch.float32 else 2e-2
    rtol = 1e-5 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(got, ref, atol=atol, rtol=rtol)


def test_swiglu7_boundary_values_and_validation():
    backend = TorchBackend()
    # Pairs: (g, u)
    # (100, 100) -> g clamped to 7, u clamped to 7 => 7*sig(1.702*7)*8
    # (-100, 3)  -> g NOT clamped at -7 => 0.0 (whereas clamp(-7, 7) would give -4.68e-5)
    # (2, -100)  -> u clamped to -7 => 2*sig(3.404)*(-6)
    # (2, -1)    -> u+1 == 0 => 0.0
    # (0, 5)     -> g == 0 => 0.0
    x = torch.tensor([100.0, 100.0, -100.0, 3.0, 2.0, -100.0, 2.0, -1.0, 0.0, 5.0], dtype=torch.float32)
    got = backend.swiglu7(x)
    ref = torch.from_numpy(_independent_swiglu7_numpy(x))
    torch.testing.assert_close(got, ref, atol=1e-6, rtol=1e-6)
    assert got[1].item() == 0.0
    assert got[3].item() == 0.0
    assert got[4].item() == 0.0

    with pytest.raises(ValueError):
        backend.swiglu7(torch.zeros(4, 7))
    with pytest.raises(ValueError):
        backend.swiglu7(torch.zeros(4, 8, dtype=torch.int32))


# ---------------------------------------------------------------------------
# route Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend_cls", [TorchBackend, MusaBackend])
@pytest.mark.parametrize("gate_mode", ["2d", "3d"])
@pytest.mark.parametrize("bias_mode", ["none", "1d", "2d", "3d"])
def test_route_matches_independent_reference(backend_cls, gate_mode, bias_mode):
    torch.manual_seed(11)
    backend = backend_cls()
    t_len, h, d, e = 19, 4, 512, 32
    tokens = torch.randn(t_len, h, d, dtype=torch.bfloat16)
    scale_g = 1.0 / math.sqrt(d)
    gate = (
        (torch.randn(e, d) * scale_g).to(torch.bfloat16)
        if gate_mode == "2d"
        else torch.randn(h, e, d) * scale_g
    )
    if bias_mode == "none":
        bias = None
    elif bias_mode == "1d":
        bias = torch.randn(e) * 0.25
    elif bias_mode == "2d":
        bias = torch.randn(h, e) * 0.25
    else:
        bias = torch.randn(h, 1, e) * 0.25

    ids, weights = backend.route(tokens, gate, bias)
    assert ids.shape == (h, t_len, 8)
    assert weights.shape == (h, t_len, 8)
    assert ids.dtype == torch.int64
    assert weights.dtype == torch.float32

    ref_ids, ref_weights = _independent_route_numpy(tokens, gate, bias)
    assert np.array_equal(ids.numpy(), ref_ids)
    torch.testing.assert_close(weights, torch.from_numpy(ref_weights), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        weights.sum(dim=-1),
        torch.full((h, t_len), 5.16, dtype=torch.float32),
        atol=1e-5,
        rtol=0.0,
    )


def test_route_bias_affects_selection_only():
    torch.manual_seed(23)
    backend = TorchBackend()
    t_len, h, d, e = 8, 2, 512, 16
    tokens = torch.randn(t_len, h, d)
    gate = torch.randn(e, d) * (1.0 / math.sqrt(d))

    # Force expert 0 to have a very negative logit, but huge positive selection bias.
    gate[0] = -tokens[0, 0] * 0.02
    bias = torch.zeros(e)
    bias[0] = 5.0

    ids, weights = backend.route(tokens, gate, bias)
    # Expert 0 must be chosen first for token (h=0, t=0) because of +5.0 bias.
    assert ids[0, 0, 0].item() == 0

    # Its weight must come strictly from unbiased sigmoid(logit), NOT sigmoid + bias!
    logits_00 = tokens[0, 0].float() @ gate.float().T
    scores_00 = torch.sigmoid(logits_00)
    chosen = ids[0, 0]
    expected_w = scores_00[chosen] / scores_00[chosen].sum() * 5.16
    torch.testing.assert_close(weights[0, 0], expected_w, atol=1e-6, rtol=1e-6)
    assert weights[0, 0, 0].item() < weights[0, 0, 1].item()

    # Constant shift to bias must leave both ids and weights completely unchanged.
    ids_shift, w_shift = backend.route(tokens, gate, bias + 1.0)
    assert torch.equal(ids, ids_shift)
    torch.testing.assert_close(weights, w_shift, atol=0.0, rtol=0.0)


def test_route_realistic_shape_and_validation():
    torch.manual_seed(3)
    backend = TorchBackend()
    tokens = torch.randn(64, 8, 512, dtype=torch.bfloat16)
    gate = torch.randn(64, 512, dtype=torch.bfloat16)
    bias = torch.randn(64, dtype=torch.float32) * 0.1
    ids, weights = backend.route(tokens, gate, bias)
    assert ids.shape == (8, 64, 8)
    assert weights.shape == (8, 64, 8)
    assert (ids >= 0).all() and (ids < 64).all()
    assert torch.isfinite(weights).all()

    with pytest.raises(ValueError):
        backend.route(tokens, torch.randn(7, 512), None)  # E < 8
    with pytest.raises(ValueError):
        backend.route(torch.randn(10, 512), gate, None)  # 2D tokens


# ---------------------------------------------------------------------------
# TorchBackend grouped_mm Tests (all ABI formats, rotations, a8)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["fp8_channel", "fp8_block128", "int4_g128", "bf16"])
@pytest.mark.parametrize("rotation", [0, 128, 256])
@pytest.mark.parametrize("a8", [False, True])
@pytest.mark.parametrize("x_dtype", [torch.bfloat16, torch.float32])
def test_torch_grouped_mm_matches_independent_reference(kind, rotation, a8, x_dtype):
    torch.manual_seed(101)
    backend = TorchBackend()
    e, n, k = 6, 128, 256
    counts = torch.tensor([0, 5, 0, 9, 1, 4], dtype=torch.int32)
    rows = int(counts.sum().item())

    x = (torch.randn(rows, k) * 0.8).to(x_dtype)
    w_raw = torch.randn(e, n, k) * 0.5
    w_pre = fwht(w_raw, rotation) if rotation else w_raw

    if kind == "bf16":
        q, scale = w_pre.to(torch.bfloat16), None
    else:
        q, scale = quantize_tensor(w_pre, kind)

    got = backend.grouped_mm(x, q, scale, counts, kind, rotation=rotation, a8=a8)
    ref = _independent_grouped_mm(x, q, scale, counts, kind, rotation=rotation, a8=a8)

    assert got.shape == (rows, n)
    assert got.dtype == x_dtype
    atol = 1e-4 if x_dtype == torch.float32 else 2e-2
    rtol = 1e-4 if x_dtype == torch.float32 else 2e-2
    torch.testing.assert_close(got, ref, atol=atol, rtol=rtol)


@pytest.mark.parametrize("kind", ["fp8_channel", "fp8_block128", "int4_g128"])
@pytest.mark.parametrize("rotation", [0, 128, 256])
def test_grouped_mm_approximates_unquantized_float_matmul(kind, rotation):
    """Quantizing fwht(W, rot) and passing rotation=rot recovers x @ W^T."""
    torch.manual_seed(202)
    backend = TorchBackend()
    e, n, k = 4, 256, 256
    counts = torch.tensor([7, 0, 11, 5], dtype=torch.int32)
    rows = int(counts.sum().item())

    x = torch.randn(rows, k, dtype=torch.bfloat16)
    w = torch.randn(e, n, k, dtype=torch.float32) * (1.0 / math.sqrt(k))

    # Exact float reference without rotation or quantization
    ref_chunks = []
    off = 0
    for ei, c in enumerate(counts.tolist()):
        if c:
            ref_chunks.append(x[off : off + c].float() @ w[ei].T)
            off += c
    y_exact = torch.cat(ref_chunks, dim=0)

    w_rot = fwht(w, rotation) if rotation else w
    q, scale = quantize_tensor(w_rot, kind)

    for a8 in (False, True):
        y_q = backend.grouped_mm(x, q, scale, counts, kind, rotation=rotation, a8=a8).float()
        rel_err = (y_q - y_exact).norm() / y_exact.norm()
        if kind.startswith("fp8"):
            max_rel = 0.05 if a8 else 0.03
        else:
            max_rel = 0.14 if a8 else 0.12
        assert rel_err.item() < max_rel, f"kind={kind} rot={rotation} a8={a8} rel_err={rel_err:.4f}"


def test_hadamard_rotation_reduces_outlier_quant_error():
    """With channel outliers, rotation=128 substantially improves W4A8 accuracy."""
    torch.manual_seed(77)
    backend = TorchBackend()
    e, n, k = 2, 128, 256
    counts = torch.tensor([16, 16], dtype=torch.int32)

    x = torch.randn(32, k, dtype=torch.bfloat16)
    w = torch.randn(e, n, k, dtype=torch.float32) * 0.1
    # Inject an outlier in weight channel 0 (while x[:, 0] is small) so unrotated int4
    # scale is dominated by channel 0 and crushes channels 1..127.
    w[:, :, 0] = 5.0
    x[:, 0] = 0.01

    y_exact = torch.cat([x[:16].float() @ w[0].T, x[16:].float() @ w[1].T], dim=0)

    q0, s0 = quantize_tensor(w, "int4_g128")
    y0 = backend.grouped_mm(x, q0, s0, counts, "int4_g128", rotation=0, a8=True).float()
    err0 = (y0 - y_exact).norm() / y_exact.norm()

    q128, s128 = quantize_tensor(fwht(w, 128), "int4_g128")
    y128 = backend.grouped_mm(x, q128, s128, counts, "int4_g128", rotation=128, a8=True).float()
    err128 = (y128 - y_exact).norm() / y_exact.norm()

    assert err128 < err0 * 0.5


def test_grouped_mm_zero_rows_and_zero_activations():
    backend = TorchBackend()
    e, n, k = 4, 128, 128
    w = torch.randn(e, n, k)
    q, scale = quantize_tensor(w, "int4_g128")

    # Zero rows
    x_empty = torch.empty((0, k), dtype=torch.bfloat16)
    counts_zero = torch.zeros(e, dtype=torch.int32)
    out = backend.grouped_mm(x_empty, q, scale, counts_zero, "int4_g128", rotation=128, a8=True)
    assert out.shape == (0, n)
    assert out.dtype == torch.bfloat16

    # All-zero activation rows with a8=True must not produce NaN
    x_zeros = torch.zeros((6, k), dtype=torch.bfloat16)
    counts = torch.tensor([2, 0, 4, 0], dtype=torch.int32)
    out_z = backend.grouped_mm(x_zeros, q, scale, counts, "int4_g128", rotation=128, a8=True)
    assert torch.isfinite(out_z).all()
    assert (out_z == 0).all()


def test_grouped_mm_validation_errors():
    backend = TorchBackend()
    e, n, k = 3, 128, 256
    x = torch.randn(6, k, dtype=torch.bfloat16)
    counts = torch.tensor([2, 2, 2], dtype=torch.int32)
    q, scale = quantize_tensor(torch.randn(e, n, k), "int4_g128")

    with pytest.raises(ValueError):
        backend.grouped_mm(x, q, scale, counts, "invalid_kind")
    with pytest.raises(ValueError):
        backend.grouped_mm(x, q, scale, counts, "int4_g128", rotation=64)
    with pytest.raises(ValueError):
        backend.grouped_mm(x, q, scale, torch.tensor([2, 2, 1], dtype=torch.int32), "int4_g128")
    with pytest.raises(ValueError):
        backend.grouped_mm(x, q, scale, torch.tensor([3, -1, 4], dtype=torch.int32), "int4_g128")
    with pytest.raises(ValueError):
        backend.grouped_mm(x, q, scale.float(), counts, "int4_g128")  # scale must be FP16
    with pytest.raises(ValueError):
        backend.grouped_mm(x[:, :128], q, scale, counts, "int4_g128")  # K mismatch


# ---------------------------------------------------------------------------
# mp31 Triton W4A16/W4A8 Prototype & Algorithmic Mirror Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("a8", [False, True])
@pytest.mark.parametrize("x_dtype", [torch.bfloat16, torch.float32])
def test_mp31_triton_w4_algorithmic_mirror_matches_torch_backend(a8, x_dtype):
    torch.manual_seed(303)
    e, n, k = 8, 192, 512
    counts = torch.tensor([0, 3, 0, 17, 1, 0, 9, 2], dtype=torch.int32)
    rows = int(counts.sum().item())
    x = (torch.randn(rows, k) * 0.7).to(x_dtype)
    q, scale = quantize_tensor(torch.randn(e, n, k) * 0.5, "int4_g128")

    ref = TorchBackend().grouped_mm(x, q, scale, counts, "int4_g128", a8=a8)
    sim = simulate_mp31_w4_grouped_mm(x, q, scale, counts, a8=a8)

    assert sim.shape == ref.shape and sim.dtype == ref.dtype
    atol = 1e-4 if x_dtype == torch.float32 else 2e-2
    rtol = 1e-4 if x_dtype == torch.float32 else 2e-2
    torch.testing.assert_close(sim, ref, atol=atol, rtol=rtol)


def test_mp31_triton_helpers_and_cpu_guard():
    counts = torch.tensor([0, 4, 0, 7, 3], dtype=torch.int32)
    starts = compute_expert_starts(counts)
    assert starts.dtype == torch.int32
    assert starts.tolist() == [0, 0, 4, 4, 11]

    cfg_a16 = select_mp31_w4_config(rows=128, n=1024, k=2048, a8=False)
    cfg_a8 = select_mp31_w4_config(rows=128, n=1024, k=2048, a8=True)
    assert cfg_a16.group_size == 128 and cfg_a16.block_n == 64
    assert cfg_a8.group_size == 128 and cfg_a8.block_n == 128

    x = torch.randn(4, 128, dtype=torch.bfloat16)
    q, scale = quantize_tensor(torch.randn(2, 128, 128), "int4_g128")
    c = torch.tensor([2, 2], dtype=torch.int32)
    with pytest.raises(RuntimeError, match="MUSA/CUDA"):
        triton_grouped_w4a16(x, q, scale, c)
    with pytest.raises(RuntimeError, match="MUSA/CUDA"):
        triton_grouped_w4a8(x, q, scale, c)


# ---------------------------------------------------------------------------
# MusaBackend Dispatch Hooks (MATE BF16, DeepGEMM FP8, Triton W4) & Fallback
# ---------------------------------------------------------------------------


def test_counts_to_m_indices_and_deepgemm_padding():
    counts = torch.tensor([0, 5, 0, 130, 1], dtype=torch.int32)
    rows = int(counts.sum().item())
    m_idx = counts_to_m_indices(counts, total_rows=rows)
    assert m_idx.dtype == torch.int32
    assert m_idx.shape == (rows,)
    assert m_idx[:5].tolist() == [1] * 5
    assert m_idx[5:135].tolist() == [3] * 130
    assert m_idx[135:].tolist() == [4]

    x_q = (
        ((torch.arange(rows * 128, dtype=torch.int32) % 200) - 100)
        .float()
        .reshape(rows, 128)
        .to(torch.float8_e4m3fn)
    )
    a_scale = torch.linspace(0.5, 2.0, rows).unsqueeze(-1)
    x_pad, s_pad, m_pad, unpad = pad_grouped_for_deepgemm(x_q, a_scale, counts, alignment=128)
    # Active experts: 5 -> 128, 130 -> 256, 1 -> 128 => total 512
    assert x_pad.shape == (512, 128)
    assert s_pad.shape == (512, 1)
    assert m_pad.shape == (512,)
    assert unpad is not None and unpad.shape == (rows,)
    assert (m_pad[5:128] == -1).all()
    assert (m_pad[128 + 130 : 128 + 256] == -1).all()
    assert (m_pad[384 + 1 :] == -1).all()
    assert torch.equal(x_pad.index_select(0, unpad).float(), x_q.float())
    assert torch.equal(s_pad.index_select(0, unpad), a_scale)

    # Already-aligned fast path returns zero-copy with unpad=None
    aligned_counts = torch.tensor([0, 128, 256], dtype=torch.int32)
    x_a = torch.zeros((384, 128), dtype=torch.float8_e4m3fn)
    s_a = torch.ones((384, 1), dtype=torch.float32)
    xp, sp, mp, up = pad_grouped_for_deepgemm(x_a, s_a, aligned_counts, alignment=128)
    assert up is None and xp is x_a and sp is s_a and mp.shape == (384,)


def test_musa_backend_mate_bf16_dispatch_hook():
    torch.manual_seed(404)
    calls = []

    def fake_mate_bf16(x_bf16, q_bf16, out, m_indices):
        calls.append((tuple(x_bf16.shape), tuple(q_bf16.shape), m_indices.dtype))
        for e in range(q_bf16.shape[0]):
            mask = m_indices == e
            if mask.any():
                out[mask] = (x_bf16[mask].float() @ q_bf16[e].float().T).to(out.dtype)

    musa = MusaBackend(mate_hook=fake_mate_bf16, allow_fallback=False)
    ref_backend = TorchBackend()

    counts = torch.tensor([0, 6, 3, 0], dtype=torch.int32)
    x = torch.randn(9, 256, dtype=torch.bfloat16)
    q = torch.randn(4, 128, 256, dtype=torch.bfloat16)

    got = musa.grouped_mm(x, q, None, counts, "bf16", rotation=128, a8=False)
    ref = ref_backend.grouped_mm(x, q, None, counts, "bf16", rotation=128, a8=False)

    assert len(calls) == 1
    assert calls[0] == ((9, 256), (4, 128, 256), torch.int32)
    torch.testing.assert_close(got, ref, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("align_m", [1, 128])
@pytest.mark.parametrize("rotation", [0, 128, 256])
def test_musa_backend_deepgemm_fp8_dispatch_hook(align_m, rotation):
    torch.manual_seed(505)
    calls = []

    def fake_deepgemm_fp8(lhs, rhs, out, m_indices):
        x_q, a_scale = lhs
        q, w_scale = rhs
        calls.append((tuple(x_q.shape), tuple(a_scale.shape), tuple(w_scale.shape), m_indices.dtype))
        if align_m > 1:
            assert x_q.shape[0] % align_m == 0
        x_f = (x_q.float().unflatten(-1, (-1, 128)) * a_scale.unsqueeze(-1)).reshape_as(x_q)
        for e in range(q.shape[0]):
            mask = m_indices == e
            if mask.any():
                w_e = _independent_dequant(q[e], w_scale[e], "fp8_block128")
                out[mask] = (x_f[mask] @ w_e.T).to(out.dtype)

    musa = MusaBackend(deepgemm_hook=fake_deepgemm_fp8, deepgemm_align_m=align_m, allow_fallback=False)
    ref_backend = TorchBackend()

    counts = torch.tensor([0, 7, 13, 0, 2], dtype=torch.int32)
    rows = int(counts.sum().item())
    x = torch.randn(rows, 256, dtype=torch.bfloat16)
    q, scale = quantize_tensor(torch.randn(5, 128, 256), "fp8_block128")

    got = musa.grouped_mm(x, q, scale, counts, "fp8_block128", rotation=rotation, a8=True)
    ref = ref_backend.grouped_mm(x, q, scale, counts, "fp8_block128", rotation=rotation, a8=True)

    assert len(calls) == 1
    assert calls[0][3] == torch.int32
    torch.testing.assert_close(got, ref, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("a8", [False, True])
@pytest.mark.parametrize("rotation", [0, 128, 256])
def test_musa_backend_triton_w4_dispatch_hook(a8, rotation):
    torch.manual_seed(606)
    called_a8 = []

    def hook(x_in, q_in, scale_in, counts_in, *, a8):
        called_a8.append(a8)
        return simulate_mp31_w4_grouped_mm(x_in, q_in, scale_in, counts_in, a8=a8)

    musa = MusaBackend(triton_w4_hook=hook, allow_fallback=False)
    ref_backend = TorchBackend()

    counts = torch.tensor([3, 0, 11, 2], dtype=torch.int32)
    x = torch.randn(16, 256, dtype=torch.bfloat16)
    q, scale = quantize_tensor(torch.randn(4, 128, 256), "int4_g128")

    got = musa.grouped_mm(x, q, scale, counts, "int4_g128", rotation=rotation, a8=a8)
    ref = ref_backend.grouped_mm(x, q, scale, counts, "int4_g128", rotation=rotation, a8=a8)

    assert called_a8 == [a8]
    torch.testing.assert_close(got, ref, atol=2e-2, rtol=2e-2)


def test_musa_backend_fallback_policy():
    torch.manual_seed(707)
    counts = torch.tensor([4, 4], dtype=torch.int32)
    x = torch.randn(8, 128, dtype=torch.bfloat16)
    q, scale = quantize_tensor(torch.randn(2, 128, 128), "int4_g128")

    musa_fb = MusaBackend(allow_fallback=True)
    ref = TorchBackend().grouped_mm(x, q, scale, counts, "int4_g128", rotation=128, a8=True)
    got = musa_fb.grouped_mm(x, q, scale, counts, "int4_g128", rotation=128, a8=True)
    torch.testing.assert_close(got, ref, atol=0.0, rtol=0.0)

    musa_strict = MusaBackend(allow_fallback=False)
    with pytest.raises(RuntimeError, match="MusaBackend"):
        musa_strict.grouped_mm(x, q, scale, counts, "int4_g128", rotation=128, a8=True)


# ---------------------------------------------------------------------------
# Realistic End-to-End MAGI-2 MoE Block Smoke Test
# ---------------------------------------------------------------------------


def test_realistic_magi2_moe_pipeline_end_to_end():
    """Route [T, H, 512] -> sort -> W4A8 rot128 gate_up -> swiglu7 -> FP8 rot128 down -> combine."""
    torch.manual_seed(808)
    backend = TorchBackend()
    t_len, h, router_d = 16, 4, 512
    num_experts, hidden, inter = 16, 1024, 512

    router_tokens = torch.randn(t_len, h, router_d, dtype=torch.bfloat16)
    gate = torch.randn(num_experts, router_d, dtype=torch.bfloat16) * 0.1
    bias = torch.randn(num_experts, dtype=torch.float32) * 0.05

    ids, weights = backend.route(router_tokens, gate, bias)
    assert ids.shape == (h, t_len, 8)
    assert weights.shape == (h, t_len, 8)

    # Hidden activations per (H, T)
    hidden_x = torch.randn(h, t_len, hidden, dtype=torch.bfloat16) * 0.5
    flat_x = hidden_x.reshape(h * t_len, hidden)
    flat_ids = ids.reshape(-1)  # [H * T * 8]
    flat_w = weights.reshape(-1)  # [H * T * 8]
    token_idx = torch.arange(h * t_len).repeat_interleave(8)

    order = torch.argsort(flat_ids, stable=True)
    sorted_experts = flat_ids[order]
    sorted_tokens = token_idx[order]
    sorted_weights = flat_w[order]
    counts = torch.bincount(sorted_experts, minlength=num_experts).to(torch.int32)
    x_sorted = flat_x[sorted_tokens]

    # Realistic MAGI-2 expert projections:
    # gate_up: [E, 2*inter, hidden] = [16, 1024, 1024] in int4_g128 + rot=128 + a8
    # down:    [E, hidden, inter]   = [16, 1024, 512]  in fp8_block128 + rot=128 + a8
    w_up = torch.randn(num_experts, 2 * inter, hidden) * (1.0 / math.sqrt(hidden))
    w_down = torch.randn(num_experts, hidden, inter) * (1.0 / math.sqrt(inter))
    q_up, s_up = quantize_tensor(fwht(w_up, 128), "int4_g128")
    q_down, s_down = quantize_tensor(fwht(w_down, 128), "fp8_block128")

    up_out = backend.grouped_mm(x_sorted, q_up, s_up, counts, "int4_g128", rotation=128, a8=True)
    act_out = backend.swiglu7(up_out)
    assert act_out.shape == (x_sorted.shape[0], inter)
    down_out = backend.grouped_mm(act_out, q_down, s_down, counts, "fp8_block128", rotation=128, a8=True)
    assert down_out.shape == (x_sorted.shape[0], hidden)
    assert down_out.dtype == torch.bfloat16

    # Scatter-add weighted outputs back to [H, T, hidden]
    combined = torch.zeros(h * t_len, hidden, dtype=torch.float32)
    combined.index_add_(0, sorted_tokens, down_out.float() * sorted_weights.unsqueeze(-1))
    out_q = combined.reshape(h, t_len, hidden)

    # Compare against unquantized BF16/FP32 reference through exact same routing
    up_ref = backend.grouped_mm(x_sorted, w_up.to(torch.bfloat16), None, counts, "bf16")
    act_ref = backend.swiglu7(up_ref)
    down_ref = backend.grouped_mm(act_ref, w_down.to(torch.bfloat16), None, counts, "bf16")
    combined_ref = torch.zeros(h * t_len, hidden, dtype=torch.float32)
    combined_ref.index_add_(0, sorted_tokens, down_ref.float() * sorted_weights.unsqueeze(-1))
    out_ref = combined_ref.reshape(h, t_len, hidden)

    assert torch.isfinite(out_q).all()
    rel_err = (out_q - out_ref).norm() / out_ref.norm()
    assert rel_err.item() < 0.15


def _independent_dequant_fp4_numpy(
    q: torch.Tensor, e8m0: torch.Tensor, channel: torch.Tensor
) -> torch.Tensor:
    raw = q.view(torch.uint8).cpu().numpy()
    lo = raw & 0x0F
    hi = (raw >> 4) & 0x0F
    codes = np.empty((*raw.shape[:-1], raw.shape[-1] * 2), dtype=np.uint8)
    codes[..., 0::2] = lo
    codes[..., 1::2] = hi
    lut = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
    vals = lut[codes & 7] * np.where(codes >= 8, -1.0, 1.0).astype(np.float32)
    exp = np.exp2(e8m0.cpu().numpy().astype(np.float32) - 127.0)
    ch = channel.cpu().numpy().astype(np.float32)[..., None]
    factor = np.repeat(exp * ch, 32, axis=-1)
    return torch.from_numpy(vals * factor)


@pytest.mark.parametrize("rotation", [0, 128])
@pytest.mark.parametrize("a8", [False, True])
def test_grouped_mm_fp4_g32_matches_independent_reference(rotation, a8):
    torch.manual_seed(909)
    e, n, k = 4, 64, 256
    counts = torch.tensor([0, 6, 3, 2], dtype=torch.int32)
    rows = int(counts.sum().item())
    x = torch.randn(rows, k, dtype=torch.bfloat16)
    w_raw = torch.randn(e, n, k) * (1.0 / math.sqrt(k))
    w_pre = fwht(w_raw, rotation) if rotation else w_raw
    q, g_scale, ch_scale = quantize_fp4(w_pre)

    torch_be = TorchBackend()
    musa_be = MusaBackend(allow_fallback=True)
    got = torch_be.grouped_mm(x, q, (g_scale, ch_scale), counts, "fp4_g32", rotation=rotation, a8=a8)
    got_musa = musa_be.grouped_mm(x, q, (g_scale, ch_scale), counts, "fp4_g32", rotation=rotation, a8=a8)
    assert got.shape == (rows, n) and got.dtype == torch.bfloat16
    torch.testing.assert_close(got_musa, got, atol=0.0, rtol=0.0)

    xw = _independent_fwht(x, rotation) if rotation else x
    xf = _independent_quant_dequant_act(xw, "fp4_g32") if a8 else xw.float()
    w_deq = _independent_dequant_fp4_numpy(q, g_scale, ch_scale)
    chunks = []
    off = 0
    for ei, c in enumerate(counts.tolist()):
        if c:
            chunks.append((xf[off : off + c] @ w_deq[ei].T).to(torch.bfloat16))
            off += c
    ref = torch.cat(chunks, dim=0)
    torch.testing.assert_close(got, ref, atol=2e-2, rtol=2e-2)


def test_route_extreme_negative_logits_denominator_clamp():
    backend = TorchBackend()
    tokens = torch.ones(2, 2, 512, dtype=torch.float32)
    gate = torch.full((16, 512), -10.0, dtype=torch.float32)  # logits = -5120 -> sigmoid == 0.0
    ids, weights = backend.route(tokens, gate, None)
    assert ids.shape == (2, 2, 8)
    assert weights.shape == (2, 2, 8)
    assert torch.isfinite(weights).all()
    assert (weights == 0.0).all()


def test_mixed_hot_bank_channel_kernel():
    counts = torch.tensor([0, 3, 1, 0], dtype=torch.int32)
    x = torch.randn(4, 128).bfloat16()
    q, s = quantize_tensor(torch.randn(4, 128, 128), "fp8_channel")

    def channel(a, weight, layout, a_scale, w_scale):
        assert layout.tolist() == [0, 3, 4, 4] and layout.dtype == torch.int32
        assert a.dtype == weight.dtype == torch.float8_e4m3fn
        assert a_scale.shape == (4, 1) and w_scale.shape == (4, 128, 1)
        return torch.cat(
            [
                (a[sl].float() * a_scale[sl]) @ (weight[e].float() * w_scale[e]).T
                for e, sl in [(1, slice(0, 3)), (2, slice(3, 4))]
            ]
        ).bfloat16()

    actual = MusaBackend(channel_gemm_hook=channel, allow_fallback=False).grouped_mm(
        x, q, s, counts, "fp8_channel", a8=True
    )
    ref = TorchBackend().grouped_mm(x, q, s, counts, "fp8_channel", a8=True)
    torch.testing.assert_close(actual, ref)
