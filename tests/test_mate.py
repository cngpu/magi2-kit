"""Contract tests against the caller's MATE 0.2.7 S5000 ragged fixture."""

import pytest
import torch

from magi2_kit.backends.musa_mp31 import mate_mm, mate_route, sage_attention
from magi2_kit.quantize.formats import quantize_fp4, quantize_tensor


@pytest.mark.parametrize("kind", ["fp4_g32", "int4_g128", "fp8_block128"])
def test_mate_gemm(kind):
    counts = torch.tensor([0, 37, 0, 150], dtype=torch.int32)
    w = torch.randn(4, 128, 512)
    if kind == "fp4_g32":
        q, e, c = quantize_fp4(w)
        s = e, c
    else:
        q, s = quantize_tensor(w, kind)
    x = torch.randn(187, 512).bfloat16()

    class Gemm:
        def ragged_moe_gemm_mixed_dtype(
            self, lhs, rhs, ids, out, *, alignment_m, mixed_dtype, a_quant_recipe, b_quant_recipe
        ):
            fp4 = kind == "fp4_g32"
            assert mixed_dtype == ("fp4fp8" if fp4 else "s4fp8")
            assert a_quant_recipe == (1, -1) and b_quant_recipe == (1, 32 if fp4 else 128)
            assert alignment_m == (256 if fp4 else 128)
            assert ids.dtype == torch.int32 and ids.tolist() == [1] * alignment_m + [3] * 256
            assert rhs[0].dtype == torch.int8
            assert torch.equal(rhs[0].view(torch.uint8), q.view(torch.uint8))
            if fp4:
                assert rhs[1][0].dtype == torch.uint8 and rhs[1][1].dtype == torch.float32
                assert rhs[1][0].shape == (4, 128, 16) and rhs[1][1].shape == (4, 128)
            else:
                assert rhs[1].dtype == torch.bfloat16 and rhs[1].shape == (4, 128, 4)
            assert lhs[0].dtype == torch.float8_e4m3fn and lhs[1].shape == (len(ids), 1)
            assert not lhs[0][37:alignment_m].float().any()
            out.copy_((lhs[0][:, :128].float() * lhs[1]))

        def ragged_m_moe_gemm_8bit(
            self, lhs, rhs, lens, out, *, gemm_mode, major_a_mode, major_b_mode, scale_granularity_mnk
        ):
            assert major_a_mode == major_b_mode == "K" and gemm_mode == "per_expert"
            assert scale_granularity_mnk == (1, 128, 128) and torch.equal(counts, lens)
            assert lhs[1].shape == (187, 4) and rhs[1].shape == (4, 1, 4)
            out.copy_(lhs[0][:, :128].float() * lhs[1][:, :1])

    y = mate_mm(Gemm(), x, q, s, counts, kind)
    assert y.shape == (187, 128) and y.dtype == x.dtype
    assert (y.float() - x[:, :128]).square().mean() < 0.003


def test_sage_sink_and_fallback():
    x = torch.ones(133, 8, 128).bfloat16()
    k = x[:, :1].contiguous()

    def sage(q, k, v, qs, ks, vs, *, causal, quant_recipe, return_lse, softmax_scale):
        nblk = (q.shape[1] + 127) // 128
        assert qs.shape == (1, nblk, 8, 1) and ks.shape == (1, nblk, 1, 1) and vs.shape == (1, 1, 1, 128)
        assert not causal and return_lse and quant_recipe == (128, 128, -1, 1)
        assert q.dtype == torch.float8_e4m3fn
        return torch.ones_like(q, dtype=torch.bfloat16), torch.zeros(1, 8, q.shape[1])

    assert sage_attention(sage, x.float(), k.float(), k.float(), None, 128, 0.1) is None
    y_unaligned = sage_attention(sage, x, k, k, torch.zeros(8), 127, 0.1)
    assert (y_unaligned[:127] == 0.5).all() and not y_unaligned[127:].any()
    y = sage_attention(sage, x, k, k, torch.zeros(8), 128, 0.1)
    assert (y[:128] == 0.5).all() and not y[128:].any()


def test_fused_gate():
    def gate(logits, bias, **kw):
        assert logits.shape == (3, 256) and bias.shape == (256,)
        assert kw == dict(
            num_expert_group=1,
            topk_group=1,
            topk=8,
            num_fused_shared_experts=0,
            routed_scaling_factor=5.16,
            renormalize=True,
            apply_routed_scaling_factor_on_output=True,
        )
        return torch.ones(3, 8) * 0.645, torch.full((3, 8), int(bias[0]), dtype=torch.int32)

    ids, w = mate_route(
        gate, torch.ones(3, 2, 512), torch.ones(2, 256, 512), torch.arange(2)[:, None].expand(2, 256)
    )
    assert ids[1, 0, 0] == 1 and w[0, 0, 0] == 0.645


def test_s4_mate_reference_uses_one_activation_scale_per_row():
    from magi2_kit.backends import TorchBackend

    x = torch.ones(1, 256)
    x[:, 0] = 1e6
    q, s = quantize_tensor(torch.ones(1, 128, 256), "int4_g128")
    q[:, :, :64] = 0
    y = TorchBackend(mate_layout=True).grouped_mm(x, q, s, torch.tensor([1]), "int4_g128", a8=True)
    assert y.count_nonzero() == 0


def test_verifier_replays_all_projections_on_reference():
    from magi2_kit.backends import TorchBackend
    from magi2_kit.backends.verify_mate import check_gemms

    report = check_gemms(TorchBackend(mate_layout=True), "cpu")
    assert len(report) == 6
    assert max(report.values()) == 0


def test_verifier_rejects_incorrect_output():
    from magi2_kit.backends.verify_mate import check_gemms

    class Bad:
        def grouped_mm(self, x, q, *args, **kw):
            return x.new_zeros((len(x), q.shape[1]))

    with pytest.raises(RuntimeError, match="w13"):
        check_gemms(Bad(), "cpu")


def test_verify_gate_and_sink_against_dequantized_qkv():
    from magi2_kit.backends.verify_mate import check_gate_and_sinks

    def gate(logits, bias, **kwargs):
        scores = logits.sigmoid()
        ids = (scores + bias).topk(8, sorted=False).indices
        p = scores.gather(-1, ids)
        return (p / p.sum(-1, keepdim=True)) * 5.16, ids.int()

    def sage(q, k, v, qs, ks, vs, **kwargs):
        q = q.float() * qs.repeat_interleave(128, dim=1)
        k = k.float() * ks.repeat_interleave(128, dim=1)
        v = v.float() * vs
        scores = torch.einsum("bthd,bsd->bhts", q, k[:, :, 0]) * kwargs["softmax_scale"]
        y = torch.einsum("bhts,bsd->bthd", scores.softmax(-1), v[:, :, 0])
        return y.bfloat16(), scores.logsumexp(-1)

    report = check_gate_and_sinks(gate, sage, "cpu")
    assert report["gate"] < 1e-5 and 0 < report["sage_sinks"] < 0.1
