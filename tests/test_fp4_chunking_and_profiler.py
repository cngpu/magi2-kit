"""Tests for head-grouped MoE chunking, padding reduction, and the opt-in MoE profiler."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from test_convert import example

from magi2_kit.backends import TorchBackend
from magi2_kit.backends.base import dequantize_weights
from magi2_kit.backends.musa_mp31 import MusaMp31Backend, _layout
from magi2_kit.cli import main
from magi2_kit.integrations.lightx2v import adapter as adapter_mod
from magi2_kit.integrations.lightx2v.adapter import (
    _has_padded_bank,
    _plan_moe_chunks,
    _routed,
    _slice_layer_heads,
    hooks,
)
from magi2_kit.integrations.lightx2v.moe_profiler import STAGES, MoeProfiler, merge_profiles
from magi2_kit.integrations.lightx2v.router_stats import RoutingCounters, merge_stats
from magi2_kit.integrations.lightx2v.streaming import Bank, Layer
from magi2_kit.quantize.formats import quantize_fp4, quantize_tensor


def _make_bank(num_experts_total, n_up, d, up_kind, down_kind, gen):
    w_up = torch.randn(num_experts_total, n_up, d, generator=gen) * 0.04
    w_down = torch.randn(num_experts_total, d, n_up // 2, generator=gen) * 0.04

    def quant(w, kind):
        if kind == "fp4_g32":
            q, e, c = quantize_fp4(w)
            return q, (e, c)
        q, s = quantize_tensor(w, kind)
        if kind == "fp8_channel" and w.shape[1] == n_up:
            q = adapter_mod._interleave(q)
            s = adapter_mod._interleave(s)
        return q, s

    uq, us = quant(w_up, up_kind)
    dq, ds = quant(w_down, down_kind)
    return Bank(up_kind, down_kind, uq, us, dq, ds)


def _make_mixed_layer(num_heads, num_experts, n_up, d, hot_indices, gen, *, index=2, head_offset=0):
    total = num_heads * num_experts
    hot_sorted = sorted(hot_indices)
    cold_count = total - len(hot_sorted)
    banks = []
    if cold_count > 0:
        banks.append(_make_bank(cold_count, n_up, d, "int4_g128", "int4_g128", gen))
    if hot_sorted:
        banks.append(_make_bank(len(hot_sorted), n_up, d, "fp8_channel", "fp8_channel", gen))
    return Layer(
        banks,
        hot_sorted if len(banks) == 2 else [],
        0,
        index=index,
        head_offset=head_offset,
    )


class _RowExactBackend(TorchBackend):
    """Row- and head-order-invariant TorchBackend so chunking equivalence is 100% bit-exact."""

    def route(self, tokens, gate, bias):
        t, h, _ = tokens.shape
        head_ids, head_ws = [], []
        for i in range(h):
            t_ids, t_ws = [], []
            for j in range(t):
                ids_ij, w_ij = super(_RowExactBackend, self).route(
                    tokens[j : j + 1, i : i + 1],
                    gate[i : i + 1],
                    None if bias is None else bias[i : i + 1],
                )
                t_ids.append(ids_ij)
                t_ws.append(w_ij)
            head_ids.append(torch.cat(t_ids, dim=1))
            head_ws.append(torch.cat(t_ws, dim=1))
        return torch.cat(head_ids, dim=0), torch.cat(head_ws, dim=0)

    def grouped_mm(self, x, q, scale, counts, kind, *, rotation=0, a8=False):
        outs = []
        off = 0
        one = torch.tensor([1], dtype=counts.dtype, device=counts.device)
        for e, c in enumerate(counts.tolist()):
            if c == 0:
                continue
            qe = q[e : e + 1]
            se = (
                tuple(s[e : e + 1] for s in scale)
                if isinstance(scale, tuple)
                else None
                if scale is None
                else scale[e : e + 1]
            )
            for r in range(c):
                outs.append(
                    super().grouped_mm(
                        x[off + r : off + r + 1], qe, se, one, kind, rotation=rotation, a8=a8
                    )
                )
            off += c
        return torch.cat(outs, dim=0) if outs else x.new_empty((0, q.shape[1]))


def _install_ranked(layer, backend, a8, *, stats=None, profiler=None):
    """Build a minimal hooks() harness returning (ranked_op, w13, w2) inside a context manager."""
    mod = SimpleNamespace(magi2_mh_moe_ranked_op=None)
    io = SimpleNamespace(checkpoint_shapes=lambda path: {})

    class Model:
        device = "cpu"
        shard = SimpleNamespace(row_range=(0, 1))
        config = {}

    recipe = {"heads": 1, "experts": 1, "layers": [], "hot": {}, "format": "fp4_g32", "rotation": 0}
    return Model, io, mod, recipe


def test_plan_moe_chunks_realistic_magi2():
    # MAGI-2: up_width=4096 -> max_th = 2**30 // (8 * 4096 * 2) = 16384
    assert _plan_moe_chunks(16384, 16, 4096, padded=True) == (1, 16384)
    assert _plan_moe_chunks(32768, 16, 4096, padded=True) == (1, 16384)
    assert _plan_moe_chunks(16384, 8, 4096, padded=True) == (1, 16384)
    assert _plan_moe_chunks(16384, 4, 4096, padded=True) == (1, 16384)
    assert _plan_moe_chunks(16384, 2, 4096, padded=True) == (1, 16384)
    # When T <= max_th / 2, groups heads without splitting tokens
    assert _plan_moe_chunks(8192, 4, 4096, padded=True) == (2, 8192)
    assert _plan_moe_chunks(4096, 4, 4096, padded=True) == (4, 4096)
    # Non-multiple T avoids tiny tail chunk via balanced split
    assert _plan_moe_chunks(20000, 2, 4096, padded=True) == (1, 10000)
    assert _plan_moe_chunks(16385, 4, 4096, padded=True) == (1, 8193)
    # Unpadded formats (fp8_block128) keep original behavior intact
    assert _plan_moe_chunks(16384, 2, 4096, padded=False) == (2, 8192)
    assert _plan_moe_chunks(16384, 4, 4096, padded=False) == (4, 4096)
    assert _plan_moe_chunks(16384, 16, 4096, padded=False) == (16, 1024)


def test_slice_layer_heads_zero_copy_contiguous():
    gen = torch.Generator().manual_seed(7)
    bank_fp4 = _make_bank(4 * 8, 256, 128, "fp4_g32", "fp4_g32", gen)
    layer_fp4 = Layer([bank_fp4], [], 128, index=2, head_offset=4)
    assert _has_padded_bank(layer_fp4)

    sub = _slice_layer_heads(layer_fp4, 1, 3, 8)
    assert sub.head_offset == 4
    sb = sub.banks[0]
    assert sb.up.shape[0] == 16 and sb.down.shape[0] == 16
    assert sb.up.is_contiguous() and sb.down.is_contiguous()
    assert sb.up.untyped_storage().data_ptr() == bank_fp4.up.untyped_storage().data_ptr()
    assert sb.down.untyped_storage().data_ptr() == bank_fp4.down.untyped_storage().data_ptr()
    for orig_s, sub_s in zip(bank_fp4.up_scale, sb.up_scale, strict=True):
        assert sub_s.is_contiguous()
        assert sub_s.untyped_storage().data_ptr() == orig_s.untyped_storage().data_ptr()
    for orig_s, sub_s in zip(bank_fp4.down_scale, sb.down_scale, strict=True):
        assert sub_s.is_contiguous()
        assert sub_s.untyped_storage().data_ptr() == orig_s.untyped_storage().data_ptr()

    # Mixed 2-bank layer: head 0 partial hot, head 1 no hot, head 2 all hot, head 3 partial hot
    hot = [1, 5, 16, 17, 18, 19, 20, 21, 22, 23, 25, 30]
    mixed = _make_mixed_layer(4, 8, 256, 128, hot, gen)
    # Also test unsorted hot tolerance
    mixed.hot = list(reversed(mixed.hot))

    s0 = _slice_layer_heads(mixed, 0, 1, 8)
    assert len(s0.banks) == 2 and s0.hot == [1, 5]
    assert s0.banks[0].up.shape[0] == 6 and s0.banks[1].up.shape[0] == 2
    assert s0.banks[0].up.is_contiguous() and s0.banks[1].up.is_contiguous()
    assert s0.banks[0].up.untyped_storage().data_ptr() == mixed.banks[0].up.untyped_storage().data_ptr()
    assert s0.banks[1].up.untyped_storage().data_ptr() == mixed.banks[1].up.untyped_storage().data_ptr()

    s1 = _slice_layer_heads(mixed, 1, 2, 8)
    assert len(s1.banks) == 1 and s1.hot == [] and s1.banks[0].up_kind == "int4_g128"
    assert s1.banks[0].up.shape[0] == 8

    s2 = _slice_layer_heads(mixed, 2, 3, 8)
    assert len(s2.banks) == 1 and s2.hot == [] and s2.banks[0].up_kind == "fp8_channel"
    assert s2.banks[0].up.shape[0] == 8

    s3 = _slice_layer_heads(mixed, 3, 4, 8)
    assert len(s3.banks) == 2 and s3.hot == [1, 6]
    assert s3.banks[0].up.shape[0] == 6 and s3.banks[1].up.shape[0] == 2


@pytest.mark.parametrize("num_heads", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("num_tokens", [3, 11])
@pytest.mark.parametrize(
    "up_kind,down_kind,rotation",
    [
        ("fp4_g32", "fp4_g32", 128),
        ("int4_g128", "int4_g128", 0),
        ("fp8_block128", "fp8_block128", 0),
        ("fp8_block128", "fp4_g32", 128),
    ],
)
def test_head_grouped_chunking_exact_equivalence(
    num_heads, num_tokens, up_kind, down_kind, rotation, monkeypatch
):
    gen = torch.Generator().manual_seed(100 + num_heads * 17 + num_tokens)
    num_experts = 10
    d, n_up = 128, 256
    bank = _make_bank(num_heads * num_experts, n_up, d, up_kind, down_kind, gen)
    layer = Layer([bank], [], rotation, index=2, head_offset=0)
    tokens = torch.randn(num_tokens, num_heads, d, generator=gen).bfloat16()
    gate = torch.randn(num_heads * num_experts, d, generator=gen) * 0.1
    bias = torch.randn(num_heads * num_experts, generator=gen) * 0.05
    backend = _RowExactBackend(mate_layout=True)

    # Full ungrouped reference + router stats
    ref_stats = RoutingCounters()
    ref_stats.step = 0
    expected = _routed(tokens, gate, bias, layer, backend, True, stats=ref_stats)

    # Force small W13 budget so num_tokens=11 triggers BOTH head slicing AND token chunking
    # bytes_per_th = 8 * 256 * 2 = 4096; budget = 4096 * 6 -> max_th = 6
    monkeypatch.setattr(adapter_mod, "_W13_BUDGET_BYTES", 8 * n_up * 2 * 6)

    chunk_stats = RoutingCounters()
    chunk_stats.step = 0
    profiler = MoeProfiler()

    Model, io, mod, recipe = _install_ranked(layer, backend, True, stats=chunk_stats, profiler=profiler)
    with hooks(Model, io, [mod], recipe, backend, True, stats=chunk_stats, profiler=profiler):
        loader = Model()._checkpoint_adapter()
        loader.registry[layer.key()] = layer
        actual = mod.magi2_mh_moe_ranked_op(
            tokens,
            None,
            gate,
            bias,
            bank.up,
            bank.down,
            8,
            5.16,
            True,
            "sigmoid",
            num_heads,
            num_experts,
        )
        # Also verify 3D gate shape and empty token tensor
        actual_3d = mod.magi2_mh_moe_ranked_op(
            tokens,
            None,
            gate.view(num_heads, num_experts, d),
            bias.view(num_heads, num_experts),
            bank.up,
            bank.down,
            8,
            5.16,
            True,
            "sigmoid",
            num_heads,
            num_experts,
        )
        empty_out = mod.magi2_mh_moe_ranked_op(
            tokens[:0],
            None,
            gate,
            bias,
            bank.up,
            bank.down,
            8,
            5.16,
            True,
            "sigmoid",
            num_heads,
            num_experts,
        )

    assert empty_out.shape == (0, num_heads, d) and empty_out.dtype == tokens.dtype
    assert torch.equal(actual, expected)
    assert torch.equal(actual_3d, expected)

    # Router stats must match reference exactly (note actual + actual_3d ran twice, so ref * 2)
    ref_hits, ref_mass = ref_stats.data[(2, "main", 0, 0)]
    got_hits, got_mass = chunk_stats.data[(2, "main", 0, 0)]
    assert torch.equal(got_hits, ref_hits * 2)
    torch.testing.assert_close(got_mass, ref_mass * 2, atol=1e-5, rtol=1e-5)

    # Profiler recorded accurate m_real and non-negative timings
    summary = profiler.summary(rank=0)
    assert summary["calls"] == 2
    assert summary["m_real"] == 2 * num_tokens * num_heads * 8
    assert summary["m_pad"] >= summary["m_real"]
    if up_kind == "fp8_block128" and down_kind == "fp8_block128":
        assert summary["head_group"] == num_heads
        assert summary["pad_ratio"] == pytest.approx(1.0)


@pytest.mark.parametrize("num_heads", [2, 4, 8])
def test_mixed_2bank_head_grouped_exact_equivalence_and_stats(num_heads, monkeypatch, tmp_path):
    gen = torch.Generator().manual_seed(200 + num_heads)
    num_experts = 10
    num_tokens = 13
    d, n_up = 128, 256
    # Hot experts spanning multiple heads: head 0 partial, head 1 none, last head all hot
    hot = [0, 3, 7]
    if num_heads >= 4:
        hot.extend([2 * num_experts + 2, 2 * num_experts + 9])
    # Make the last head all hot to exercise 2-bank -> 1-bank hot collapse
    hot.extend(range((num_heads - 1) * num_experts, num_heads * num_experts))
    layer = _make_mixed_layer(num_heads, num_experts, n_up, d, hot, gen, index=5, head_offset=0)
    tokens = torch.randn(num_tokens, num_heads, d, generator=gen).bfloat16()
    gate = torch.randn(num_heads * num_experts, d, generator=gen) * 0.1
    bias = torch.randn(num_heads * num_experts, generator=gen) * 0.05
    backend = _RowExactBackend(mate_layout=True)

    ref_stats = RoutingCounters()
    ref_stats.step = 1
    expected = _routed(tokens, gate, bias, layer, backend, True, stats=ref_stats)

    # Force head_group=1 and multi-chunk token splitting
    monkeypatch.setattr(adapter_mod, "_W13_BUDGET_BYTES", 8 * n_up * 2 * 5)

    chunk_stats = RoutingCounters()
    chunk_stats.step = 1
    profiler = MoeProfiler()
    Model, io, mod, recipe = _install_ranked(layer, backend, True, stats=chunk_stats, profiler=profiler)
    with hooks(Model, io, [mod], recipe, backend, True, stats=chunk_stats, profiler=profiler):
        loader = Model()._checkpoint_adapter()
        loader.registry[layer.key()] = layer
        actual = mod.magi2_mh_moe_ranked_op(
            tokens,
            None,
            gate,
            bias,
            layer.banks[0].up,
            layer.banks[0].down,
            8,
            5.16,
            True,
            "sigmoid",
            num_heads,
            num_experts,
        )

    assert torch.equal(actual, expected)
    ref_hits, ref_mass = ref_stats.data[(5, "main", 1, 0)]
    got_hits, got_mass = chunk_stats.data[(5, "main", 1, 0)]
    assert torch.equal(got_hits, ref_hits)
    torch.testing.assert_close(got_mass, ref_mass, atol=1e-5, rtol=1e-5)

    # Also verify save() + merge_stats() roundtrip succeeds
    chunk_stats.save(tmp_path, rank=0, heads=num_heads)
    merge_stats(tmp_path, 1, tmp_path / "merged_routes.json", 1)
    merged = json.loads((tmp_path / "merged_routes.json").read_text())
    assert merged["layers"]["5"]["selections"] == num_tokens * num_heads * 8
    assert profiler.summary()["head_group"] == 1


def test_fused_musa_mp31_head_grouped_and_profiler(monkeypatch):
    gen = torch.Generator().manual_seed(314)
    num_heads, num_experts, num_tokens, d, n_up = 4, 10, 9, 128, 256
    bank = _make_bank(num_heads * num_experts, n_up, d, "fp4_g32", "fp4_g32", gen)
    layer = Layer([bank], [], 128, index=3, head_offset=0)
    tokens = torch.randn(num_tokens, num_heads, d, generator=gen).bfloat16()
    gate = torch.randn(num_heads * num_experts, d, generator=gen) * 0.1
    bias = torch.randn(num_heads * num_experts, generator=gen) * 0.05

    class FakeGemm:
        def ragged_moe_gemm_mixed_dtype(self, lhs, rhs, ids, out, **kw):
            q, s = lhs
            a = q.float() * s
            w = dequantize_weights(*rhs, "fp4_g32")
            for eid in ids.unique().tolist():
                mask = ids == eid
                out[mask] = (a[mask] @ w[eid].T).bfloat16()

    backend = MusaMp31Backend(fused_moe=True, native=False)
    monkeypatch.setattr(backend, "_can_run_musa_kernel", lambda x: True)
    monkeypatch.setitem(sys.modules, "mate", SimpleNamespace(gemm=FakeGemm()))

    # Reference without head chunking
    expected = _routed(tokens, gate, bias, layer, backend, True)

    # Head-grouped chunked execution with profiler enabled
    monkeypatch.setattr(adapter_mod, "_W13_BUDGET_BYTES", 8 * n_up * 2 * 4)
    profiler = MoeProfiler()
    Model, io, mod, recipe = _install_ranked(layer, backend, True, profiler=profiler)
    with hooks(Model, io, [mod], recipe, backend, True, profiler=profiler):
        loader = Model()._checkpoint_adapter()
        loader.registry[layer.key()] = layer
        actual = mod.magi2_mh_moe_ranked_op(
            tokens,
            None,
            gate,
            bias,
            bank.up,
            bank.down,
            8,
            5.16,
            True,
            "sigmoid",
            num_heads,
            num_experts,
        )

    assert torch.equal(actual, expected)
    summary = profiler.summary(rank=0)
    assert summary["calls"] == 1
    assert summary["head_group"] == 1
    assert summary["num_chunks"] == 4 * 3  # 4 heads x ceil(9/4)=3 token chunks (balanced 3,3,3)
    assert summary["m_real"] == num_tokens * num_heads * 8
    assert summary["m_pad_w13"] == summary["m_pad_w2"] == summary["m_pad"]
    assert summary["m_pad"] > summary["m_real"]
    for stage in STAGES:
        assert summary["stage_calls"][stage] > 0
        assert summary["stages_ms"][stage] >= 0.0


def _simulate_pad_ratio(num_tokens, num_heads, num_experts, kind, head_group, token_chunk, ids):
    """Simulate total (m_real, m_pad) across chunks for a given (head_group, token_chunk)."""
    m_real = 0
    m_pad = 0
    for h0 in range(0, num_heads, head_group):
        h1 = min(h0 + head_group, num_heads)
        hg = h1 - h0
        for t0 in range(0, num_tokens, token_chunk):
            t1 = min(t0 + token_chunk, num_tokens)
            sub = ids[h0:h1, t0:t1]
            flat = (sub + torch.arange(hg)[:, None, None] * num_experts).flatten()
            counts = torch.bincount(flat, minlength=hg * num_experts).int()
            rows = flat.numel()
            _, _, padded = _layout(counts, rows, kind)
            m_real += rows
            m_pad += padded
    return m_real, m_pad


@pytest.mark.parametrize(
    "world_size,num_heads,max_after_ratio,min_speedup_factor",
    [
        (8, 2, 1.35, 1.15),
        (4, 4, 1.35, 1.50),
        (2, 8, 1.35, 2.80),
        (1, 16, 1.35, 5.50),
    ],
)
def test_padding_ratio_drops_dramatically_across_ep(
    world_size, num_heads, max_after_ratio, min_speedup_factor
):
    """Verify FP4-G32 (align=256) padding ratio drops sharply on 1/2/4/8-GPU MAGI-2 routing."""
    del world_size
    gen = torch.Generator().manual_seed(42)
    num_tokens = 16384
    num_experts = 256
    # Simulated top-8 routing across 256 experts per head
    ids = torch.randint(0, num_experts, (num_heads, num_tokens, 8), generator=gen)

    old_chunk = max(1, 2**30 // (num_heads * 8 * 4096 * 2))
    old_real, old_pad = _simulate_pad_ratio(
        num_tokens, num_heads, num_experts, "fp4_g32", num_heads, old_chunk, ids
    )
    new_hg, new_chunk = _plan_moe_chunks(num_tokens, num_heads, 4096, padded=True)
    new_real, new_pad = _simulate_pad_ratio(
        num_tokens, num_heads, num_experts, "fp4_g32", new_hg, new_chunk, ids
    )

    assert old_real == new_real == num_tokens * num_heads * 8
    old_ratio = old_pad / old_real
    new_ratio = new_pad / new_real
    assert new_ratio < max_after_ratio
    assert old_ratio / new_ratio >= min_speedup_factor


def test_env_var_profile_moe_auto_dumps_json(tmp_path, monkeypatch):
    out_path = tmp_path / "env_moe.json"
    monkeypatch.setenv("MAGI2_PROFILE_MOE", str(out_path))
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)

    gen = torch.Generator().manual_seed(99)
    num_heads, num_experts, num_tokens, d, n_up = 2, 10, 6, 128, 256
    bank = _make_bank(num_heads * num_experts, n_up, d, "fp4_g32", "fp4_g32", gen)
    layer = Layer([bank], [], 128, index=2, head_offset=0)
    tokens = torch.randn(num_tokens, num_heads, d, generator=gen).bfloat16()
    gate = torch.randn(num_heads * num_experts, d, generator=gen) * 0.1
    bias = torch.randn(num_heads * num_experts, generator=gen) * 0.05
    backend = TorchBackend(mate_layout=True)

    Model, io, mod, recipe = _install_ranked(layer, backend, True)
    with hooks(Model, io, [mod], recipe, backend, True):
        loader = Model()._checkpoint_adapter()
        loader.registry[layer.key()] = layer
        mod.magi2_mh_moe_ranked_op(
            tokens,
            None,
            gate,
            bias,
            bank.up,
            bank.down,
            8,
            5.16,
            True,
            "sigmoid",
            num_heads,
            num_experts,
        )

    assert out_path.is_file()
    report = json.loads(out_path.read_text())
    assert report["world_size"] == 1
    assert len(report["ranks"]) == 1
    rank0 = report["ranks"][0]
    agg = report["aggregate"]
    for key in ("m_real", "m_pad", "pad_ratio", "num_chunks", "head_group"):
        assert key in rank0 and key in agg
    assert rank0["m_real"] == num_tokens * num_heads * 8
    assert set(rank0["stages_ms"]) == set(STAGES)
    assert set(agg["stages_ms_mean"]) == set(STAGES)
    assert set(agg["stages_ms_max"]) == set(STAGES)
    assert all(v >= 0.0 for v in rank0["stages_ms"].values())
    assert "fp4_g32/fp4_g32" in rank0["formats"]


def test_cli_profile_moe_dry_run_launch_and_merge(tmp_path, monkeypatch, capsys):
    example(tmp_path)
    main(["quantize", "--source", str(tmp_path), "--policy", "experts-fp4-e2m1-g32"])
    capsys.readouterr()
    prof_out = tmp_path / "moe_profile.json"

    # Dry run reports profile_moe=True
    assert (
        main(
            [
                "infer",
                "--dry-run",
                "--profile",
                "s5000-2x-stream",
                "--model-path",
                str(tmp_path),
                "--profile-moe",
                str(prof_out),
            ]
        )
        == 0
    )
    dry = json.loads(capsys.readouterr().out)
    assert dry["profile_moe"] is True

    # Colliding output path is rejected
    with pytest.raises(ValueError, match="separate output file"):
        main(
            [
                "infer",
                "--dry-run",
                "--profile",
                "s5000-2x-stream",
                "--model-path",
                str(tmp_path),
                "--output",
                str(prof_out),
                "--profile-moe",
                str(prof_out),
            ]
        )

    # Full-fp8-channel rejects --profile-moe
    with pytest.raises(ValueError, match="kit routed"):
        main(
            [
                "infer",
                "--dry-run",
                "--profile",
                "s5000-8x-quality",
                "--variant",
                "full-fp8-channel",
                "--profile-moe",
                str(prof_out),
            ]
        )

    # Simulated 2-rank torchrun writes per-rank JSON and parent merges into prof_out
    def fake_run(cmd, env, check):
        profile = json.loads(env["MAGI2_KIT_PROFILE"])
        pdir = Path(profile["profile_moe_dir"])
        for rank in range(2):
            p = MoeProfiler()
            p.record_call(
                layer_index=2,
                num_tokens=16384,
                num_heads=8,
                head_group=1,
                token_chunk=16384,
                num_chunks=8,
                up_kind="fp4_g32",
                down_kind="fp4_g32",
            )
            p.record_rows(16384 * 8 * 8, 16384 * 10 * 8, 16384 * 10 * 8)
            for s in STAGES:
                p.stages_ms[s] = 1.5 + rank
                p.stage_calls[s] = 8
            p.save_rank(pdir, rank)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    code = main(
        [
            "infer",
            "--profile",
            "s5000-2x-stream",
            "--model-path",
            str(tmp_path),
            "--prompt",
            "a sunset",
            "--profile-moe",
            str(prof_out),
        ]
    )
    assert code == 0 and prof_out.is_file()
    merged = json.loads(prof_out.read_text())
    assert merged["world_size"] == 2
    assert len(merged["ranks"]) == 2
    agg = merged["aggregate"]
    assert agg["head_group"] == 1
    assert agg["num_chunks"] == 16
    assert agg["m_real"] == 2 * 16384 * 8 * 8
    assert agg["m_pad"] == 2 * 16384 * 10 * 8
    assert agg["pad_ratio"] == pytest.approx(1.25)
    assert agg["stages_ms_mean"]["w13_gemm"] == pytest.approx(2.0)
    assert agg["stages_ms_max"]["w13_gemm"] == pytest.approx(2.5)

    # Missing rank raises cleanly in merge_profiles
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="missing MoE profile"):
        merge_profiles(empty_dir, 2, tmp_path / "bad.json")
