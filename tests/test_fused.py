import pytest
import torch

from magi2_kit.backends.base import quantize_activations_fp8
from magi2_kit.backends.musa_mp31.fused_ops import (
    fused_gather_fwht_pad_fp8_token,
    fused_swiglu7_fp8_block128,
    fused_swiglu7_fwht_fp8_token,
    fused_unpad_weighted_combine,
    rotate_input,
)
from magi2_kit.backends.torch_ref import reference_swiglu7
from magi2_kit.quantize.hadamard import fwht


def exact(pair, ref):
    a, s = pair
    assert a.dtype == torch.float8_e4m3fn and s.dtype == torch.float32
    assert torch.equal(a.view(torch.uint8), ref[0].view(torch.uint8))
    assert torch.equal(s, ref[1])


@pytest.mark.parametrize("rot", [0, 128, 256])
@pytest.mark.parametrize("interleaved", [True, False])
def test_swiglu(rot, interleaved):
    x = (torch.randn(7, 4096) * 6).bfloat16()
    x[0] = 0
    gu = x if interleaved else x.unflatten(-1, (-1, 2)).transpose(1, 2).reshape_as(x)
    h = reference_swiglu7(x.float())
    exact(
        fused_swiglu7_fp8_block128(gu, interleaved=interleaved), quantize_activations_fp8(h, block_k=128)
    )
    if rot:
        h = fwht(h, rot)
    exact(fused_swiglu7_fwht_fp8_token(gu, rot, interleaved=interleaved), quantize_activations_fp8(h))


@pytest.mark.parametrize("rot", [0, 128, 256])
def test_pre_rotation_gather(rot):
    x = torch.randn(3, 512).bfloat16()
    rows = torch.tensor([2, 0, 1, 0])
    dst = torch.tensor([0, 1, 256, 257], dtype=torch.int32)
    result = fused_gather_fwht_pad_fp8_token(x, rows, dst, 512, rot)
    padded = torch.zeros(512, 512)
    padded[dst.long()] = (fwht(x.float(), rot) if rot else x.float())[rows]
    exact(result, quantize_activations_fp8(padded))
    assert rotate_input(x, rot).shape == x.shape


@pytest.mark.parametrize("inverse", [False, True])
def test_combine(inverse):
    rows = 24
    x = torch.randn(512, 512).bfloat16()
    order = torch.randperm(rows)
    row = order // 8
    dst = torch.cat([torch.arange(16), torch.arange(256, 264)])
    p = torch.rand(rows)
    ref = (x[dst][order.argsort()].float().view(3, 8, 512) * p.view(3, 8, 1)).sum(1)
    y = fused_unpad_weighted_combine(
        x, dst, row, p[order], 3, order_inv=order.argsort() if inverse else None
    )
    assert y.dtype == torch.bfloat16
    torch.testing.assert_close(y.float(), ref, rtol=0.005, atol=0.00001)


def test_invalid_rotation_and_zero_rows():
    x = torch.empty(0, 512).bfloat16()
    with pytest.raises(ValueError):
        fused_swiglu7_fwht_fp8_token(x, 42)
    assert fused_swiglu7_fp8_block128(x)[1].shape == (0, 2)
    idx = torch.empty(0, dtype=torch.int64)
    assert fused_gather_fwht_pad_fp8_token(x, idx, idx, 0)[0].shape == (0, 512)
    assert fused_unpad_weighted_combine(x, idx, idx, idx.float(), 4).count_nonzero() == 0


@pytest.mark.parametrize(
    "up,down",
    [
        ("fp4_g32", "fp4_g32"),
        ("fp8_block128", "fp8_block128"),
        ("fp8_block128", "fp4_g32"),
        ("fp4_g32", "fp8_block128"),
        ("int4_g128", "int4_g128"),
    ],
)
def test_fused_ep_pipeline(up, down, monkeypatch):
    import sys
    from types import SimpleNamespace

    from magi2_kit.backends.base import dequantize_weights
    from magi2_kit.backends.musa_mp31 import MusaMp31Backend
    from magi2_kit.integrations.lightx2v.adapter import Bank
    from magi2_kit.quantize.formats import quantize_fp4, quantize_tensor

    gen = torch.Generator().manual_seed(43)

    def weight(n, k, kind):
        w = torch.randn(4, n, k, generator=gen) * 0.04
        if kind == "fp4_g32":
            q, e, c = quantize_fp4(w)
            return q, (e, c)
        return quantize_tensor(w, kind)

    bank = Bank(up, down, *weight(512, 128, up), *weight(128, 256, down))
    x = torch.randn(9, 128, generator=gen).bfloat16()
    counts = torch.tensor([0, 43, 0, 29], dtype=torch.int32)
    order = torch.randperm(72, generator=gen)
    p = torch.rand(9, 8, generator=gen)

    class Fake:
        def run(self, lhs, rhs, ids, out, kind):
            q, s = lhs
            a = q.float() * s.repeat_interleave(q.shape[1] // s.shape[1], -1)
            w = dequantize_weights(*rhs, kind)
            for i in [1, 3]:
                out[ids == i] = (a[ids == i] @ w[i].T).bfloat16()

        def ragged_m_moe_gemm_8bit(self, lhs, rhs, c, out, **kw):
            assert torch.equal(counts, c)
            self.run(lhs, rhs, torch.repeat_interleave(torch.arange(4), c), out, "fp8_block128")

        def ragged_moe_gemm_mixed_dtype(self, lhs, rhs, ids, out, **kw):
            fp4 = kw["mixed_dtype"] == "fp4fp8"
            assert len(ids) == (512 if fp4 else 256)
            self.run(
                lhs,
                rhs if fp4 else (rhs[0].view(torch.uint8), rhs[1]),
                ids,
                out,
                "fp4_g32" if fp4 else "int4_g128",
            )

    backend = MusaMp31Backend()
    monkeypatch.setattr(backend, "_can_run_musa_kernel", lambda x: True)
    monkeypatch.setitem(sys.modules, "mate", SimpleNamespace(gemm=Fake()))
    actual = backend.try_fused(x, counts, order, p, bank, 128)

    def reference(a, q, s, kind):
        block = kind == "fp8_block128"
        if not block:
            a = fwht(a.float(), 128)
        aq, asc = quantize_activations_fp8(a, block_k=128 if block else None)
        a = aq.float() * asc.repeat_interleave(128 if block else a.shape[-1], -1)
        w = dequantize_weights(q, s.bfloat16() if kind == "int4_g128" else s, kind)
        return torch.cat([a[:43] @ w[1].T, a[43:] @ w[3].T]).bfloat16()

    gu = reference(x[order // 8], bank.up, bank.up_scale, up)
    g, u = gu.float().chunk(2, -1)
    h = reference_swiglu7(torch.stack((g, u), -1).flatten(-2))
    y = reference(h, bank.down, bank.down_scale, down)
    expected = (y[order.argsort()].view(9, 8, 128).float() * p.unsqueeze(-1)).sum(1).bfloat16()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_verifier_cpu():
    from magi2_kit.backends.verify_mate import verify_fused

    report = verify_fused("cpu", rows=32, repeats=1)
    assert report["implementations"] == ["torch"]
    assert len(report["results"]) >= 8
    for item in report["results"].values():
        assert item["relative_l2"] < 1e-5 and item["ms"] > 0 and item["eager_ms"] > 0


def test_butterfly_order():
    # Mirror the join of strided halves in each Triton stage, including the axis cycle.
    for rot in (128, 256):
        x = torch.randn(12, 2048, dtype=torch.float64)
        y = x
        for _ in range(rot.bit_length() - 1):
            a, b = y.reshape(-1, 2, rot // 2).transpose(1, 2).unbind(-1)
            y = torch.stack((a + b, a - b), -1).reshape_as(x)
        torch.testing.assert_close(y / rot**0.5, fwht(x, rot))
