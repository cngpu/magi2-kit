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
from magi2_kit.backends.base import dequantize_weights, padded_rows
from magi2_kit.backends.musa_mp31 import ALIGN, MusaMp31Backend, _layout
from magi2_kit.backends.torch_ref import reference_route
from magi2_kit.cli import main
from magi2_kit.integrations.lightx2v import adapter as adapter_mod
from magi2_kit.integrations.lightx2v import moe_profiler as profiler_mod
from magi2_kit.integrations.lightx2v.adapter import (
    _plan_moe_chunks,
    _routed,
    _slice_layer_heads,
    hooks,
)
from magi2_kit.integrations.lightx2v.moe_profiler import (
    STAGES,
    TIMING_MODE,
    MoeProfiler,
    merge_profiles,
)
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

    def __init__(self, *, mate_layout=False, align_map=None):
        super().__init__(mate_layout=mate_layout)
        self._align_map = align_map or {}

    def alignment(self, kind: str, *, a8: bool = True) -> int:
        return self._align_map.get(kind, 1) if a8 else 1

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


def _install_ranked():
    """Build a minimal hooks() harness."""
    mod = SimpleNamespace(magi2_mh_moe_ranked_op=None)
    io = SimpleNamespace(checkpoint_shapes=lambda path: {})

    class Model:
        device = "cpu"
        shard = SimpleNamespace(row_range=(0, 1))
        config = {}

    recipe = {"heads": 1, "experts": 1, "layers": [], "hot": {}, "format": "fp4_g32", "rotation": 0}
    return Model, io, mod, recipe


def test_backend_alignment_single_source_of_truth():
    torch_be = TorchBackend(mate_layout=True)
    for kind in ("fp4_g32", "int4_g128", "fp8_block128", "fp8_channel"):
        assert torch_be.alignment(kind) == 1

    mate_be = MusaMp31Backend(prefer_mate=True)
    assert mate_be.alignment("fp4_g32") == 256
    assert mate_be.alignment("int4_g128") == 128
    assert mate_be.alignment("int4_g128", a8=False) == 1
    assert mate_be.alignment("fp8_block128") == 1
    assert mate_be.alignment("fp8_channel") == 1

    no_mate_be = MusaMp31Backend(prefer_mate=False)
    assert no_mate_be.alignment("fp4_g32") == 1
    assert no_mate_be.alignment("int4_g128") == 1

    counts = torch.tensor([0, 1, 255, 256, 257, 511, 513], dtype=torch.int32)
    rows = int(counts.sum().item())
    for kind in ("fp4_g32", "int4_g128", "fp8_block128"):
        assert padded_rows(counts, ALIGN[kind]) == _layout(counts, rows, kind)[2]


def test_plan_moe_chunks_realistic_magi2():
    # MAGI-2: up_width=4096 -> max_padded_rows = 131072 (1.00 GiB in BF16)
    # E=256, align=256 -> max_t = (131072 - 256*255) // 8 = 8224
    for heads in (1, 2, 4, 8, 16):
        assert _plan_moe_chunks(16384, heads, 256, 4096, alignment=256) == (1, 8192)
    assert _plan_moe_chunks(30720, 16, 256, 4096, alignment=256) == (1, 7680)
    # Short sequences NEVER blow past 1 GiB (previously H=4/T=4096 -> 2 GiB, H=16/T=1024 -> 8 GiB)
    assert _plan_moe_chunks(4096, 4, 256, 4096, alignment=256) == (1, 4096)
    assert _plan_moe_chunks(2048, 8, 256, 4096, alignment=256) == (1, 2048)
    assert _plan_moe_chunks(1024, 16, 256, 4096, alignment=256) == (1, 1024)
    # Very short sequences still group heads when worst-case padded rows fit within 1 GiB
    assert _plan_moe_chunks(4, 16, 256, 4096, alignment=256) == (16, 4)
    assert _plan_moe_chunks(8, 16, 256, 4096, alignment=256) == (8, 8)
    # Unpadded formats (fp8_block128, align=1) keep original behavior intact
    assert _plan_moe_chunks(16384, 2, 256, 4096, alignment=1) == (2, 8192)
    assert _plan_moe_chunks(16384, 4, 256, 4096, alignment=1) == (4, 4096)
    assert _plan_moe_chunks(16384, 16, 256, 4096, alignment=1) == (16, 1024)


@pytest.mark.parametrize("num_tokens", [1024, 2048, 4096, 16384, 30720])
@pytest.mark.parametrize("num_heads", [2, 4, 8, 16])
def test_plan_moe_chunks_strict_1gib_budget_including_adversarial_routing(num_tokens, num_heads):
    num_experts = 256
    up_width = 4096
    align = 256
    budget = 2**30

    hg, tc = _plan_moe_chunks(num_tokens, num_heads, num_experts, up_width, align)
    assert 1 <= hg <= num_heads
    assert 1 <= tc <= num_tokens

    # Check actual _layout() padded bytes on every chunk for 3 routing distributions:
    # (1) uniform random, (2) worst-case 1-mod-256 (max 255 pad rows/expert), (3) 511/513 boundary.
    gen = torch.Generator().manual_seed(num_tokens * 31 + num_heads)
    rand_ids = torch.randint(0, num_experts, (num_heads, num_tokens, 8), generator=gen)

    for h0 in range(0, num_heads, hg):
        h1 = min(h0 + hg, num_heads)
        h_chunk = h1 - h0
        for t0 in range(0, num_tokens, tc):
            t1 = min(t0 + tc, num_tokens)
            t_chunk = t1 - t0
            rows = h_chunk * t_chunk * 8

            # (1) Uniform random routing
            sub = rand_ids[h0:h1, t0:t1]
            flat = (sub + torch.arange(h_chunk)[:, None, None] * num_experts).flatten()
            counts_rand = torch.bincount(flat, minlength=h_chunk * num_experts).int()
            _, _, m_pad_rand = _layout(counts_rand, rows, "fp4_g32")
            assert m_pad_rand * up_width * 2 <= budget

            # (2) Worst-case adversarial: every active expert gets 1 mod 256 (255 padding rows each)
            per_head_rows = t_chunk * 8
            counts_adv1 = torch.zeros(h_chunk, num_experts, dtype=torch.int32)
            active = min(per_head_rows, num_experts)
            counts_adv1[:, :active] = 1
            counts_adv1[:, 0] += per_head_rows - active
            _, _, m_pad_adv1 = _layout(counts_adv1.flatten(), rows, "fp4_g32")
            assert m_pad_adv1 * up_width * 2 <= budget

            # (3) Adversarial 511/513 boundary routing across experts
            counts_513 = torch.zeros(h_chunk, num_experts, dtype=torch.int32)
            rem = per_head_rows
            for e_idx in range(num_experts):
                take = min(rem, 513 if e_idx % 2 == 0 else 511)
                counts_513[:, e_idx] = take
                rem -= take
                if rem == 0:
                    break
            if rem > 0:
                counts_513[:, 0] += rem
            _, _, m_pad_513 = _layout(counts_513.flatten(), rows, "fp4_g32")
            assert m_pad_513 * up_width * 2 <= budget


def test_slice_layer_heads_zero_copy_contiguous():
    gen = torch.Generator().manual_seed(7)
    bank_fp4 = _make_bank(4 * 8, 256, 128, "fp4_g32", "fp4_g32", gen)
    layer_fp4 = Layer([bank_fp4], [], 128, index=2, head_offset=4)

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

    # Unsorted or duplicate hot indices must fail strictly (never silently reorder without weights)
    bad_unsorted = Layer(mixed.banks, list(reversed(hot)), 0, index=2, head_offset=0)
    with pytest.raises(ValueError, match="strictly increasing"):
        _slice_layer_heads(bad_unsorted, 0, 1, 8)
    bad_dup = Layer(mixed.banks, [1, 1, 5], 0, index=2, head_offset=0)
    with pytest.raises(ValueError, match="strictly increasing"):
        _slice_layer_heads(bad_dup, 0, 1, 8)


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
    backend = _RowExactBackend(mate_layout=True, align_map=ALIGN)

    ref_stats = RoutingCounters()
    ref_stats.step = 0
    expected = _routed(tokens, gate, bias, layer, backend, True, stats=ref_stats)

    # Size W13 budget so num_tokens=11 triggers BOTH head slicing AND token chunking
    layer_align = max(ALIGN[up_kind], ALIGN[down_kind])
    max_padded_rows = num_experts * (layer_align - 1) + 48
    monkeypatch.setattr(adapter_mod, "_W13_BUDGET_BYTES", max_padded_rows * n_up * 2)

    chunk_stats = RoutingCounters()
    chunk_stats.step = 0
    profiler = MoeProfiler()

    Model, io, mod, recipe = _install_ranked()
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

    ref_hits, ref_mass = ref_stats.data[(2, "main", 0, 0)]
    got_hits, got_mass = chunk_stats.data[(2, "main", 0, 0)]
    assert torch.equal(got_hits, ref_hits * 2)
    torch.testing.assert_close(got_mass, ref_mass * 2, atol=1e-5, rtol=1e-5)

    summary = profiler.summary(rank=0)
    assert summary["timing_mode"] == TIMING_MODE
    assert summary["calls"] == 2
    assert summary["m_real"] == 2 * num_tokens * num_heads * 8
    assert summary["m_pad"] >= summary["m_real"]
    if up_kind == "fp8_block128" and down_kind == "fp8_block128":
        assert summary["head_group"] == num_heads
        assert summary["pad_ratio"] == pytest.approx(1.0)
    else:
        assert summary["head_group"] == 1


@pytest.mark.parametrize("num_heads", [2, 4, 8])
def test_mixed_2bank_head_grouped_exact_equivalence_and_stats(num_heads, monkeypatch, tmp_path):
    gen = torch.Generator().manual_seed(200 + num_heads)
    num_experts = 10
    num_tokens = 13
    d, n_up = 128, 256
    hot = [0, 3, 7]
    if num_heads >= 4:
        hot.extend([2 * num_experts + 2, 2 * num_experts + 9])
    hot.extend(range((num_heads - 1) * num_experts, num_heads * num_experts))
    layer = _make_mixed_layer(num_heads, num_experts, n_up, d, hot, gen, index=5, head_offset=0)
    tokens = torch.randn(num_tokens, num_heads, d, generator=gen).bfloat16()
    gate = torch.randn(num_heads * num_experts, d, generator=gen) * 0.1
    bias = torch.randn(num_heads * num_experts, generator=gen) * 0.05
    backend = _RowExactBackend(mate_layout=True, align_map=ALIGN)

    ref_stats = RoutingCounters()
    ref_stats.step = 1
    expected = _routed(tokens, gate, bias, layer, backend, True, stats=ref_stats)

    # Force head_group=1 and multi-chunk token splitting for int4_g128 align=128
    max_padded_rows = num_experts * (128 - 1) + 40
    monkeypatch.setattr(adapter_mod, "_W13_BUDGET_BYTES", max_padded_rows * n_up * 2)

    chunk_stats = RoutingCounters()
    chunk_stats.step = 1
    profiler = MoeProfiler()
    Model, io, mod, recipe = _install_ranked()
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

    chunk_stats.save(tmp_path, rank=0, heads=num_heads)
    merge_stats(tmp_path, 1, tmp_path / "merged_routes.json", 1)
    merged = json.loads((tmp_path / "merged_routes.json").read_text())
    assert merged["layers"]["5"]["selections"] == num_tokens * num_heads * 8

    # Mixed 2-bank format attribution: cold (int4_g128) and hot (fp8_channel) tracked separately!
    summary = profiler.summary()
    assert summary["head_group"] == 1
    assert set(summary["formats"]) == {"int4_g128/int4_g128", "fp8_channel/fp8_channel"}
    f_int4 = summary["formats"]["int4_g128/int4_g128"]
    f_fp8 = summary["formats"]["fp8_channel/fp8_channel"]
    assert f_int4["m_real"] > 0 and f_fp8["m_real"] > 0
    assert f_int4["m_real"] + f_fp8["m_real"] == summary["m_real"]
    assert f_int4["m_pad_w13"] + f_fp8["m_pad_w13"] == summary["m_pad_w13"]
    assert f_int4["m_pad_w2"] + f_fp8["m_pad_w2"] == summary["m_pad_w2"]
    assert f_fp8["pad_ratio"] == pytest.approx(1.0)
    assert f_int4["pad_ratio"] > 1.0


def test_torch_backend_profiler_reports_no_fake_padding():
    gen = torch.Generator().manual_seed(99)
    num_heads, num_experts, num_tokens, d, n_up = 2, 10, 6, 128, 256
    bank = _make_bank(num_heads * num_experts, n_up, d, "fp4_g32", "fp4_g32", gen)
    layer = Layer([bank], [], 128, index=2, head_offset=0)
    tokens = torch.randn(num_tokens, num_heads, d, generator=gen).bfloat16()
    gate = torch.randn(num_heads * num_experts, d, generator=gen) * 0.1
    bias = torch.randn(num_heads * num_experts, generator=gen) * 0.05
    backend = TorchBackend(mate_layout=True)

    profiler = MoeProfiler()
    Model, io, mod, recipe = _install_ranked()
    with hooks(Model, io, [mod], recipe, backend, True, profiler=profiler):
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

    summary = profiler.summary(rank=0)
    assert summary["m_real"] == num_tokens * num_heads * 8
    assert summary["m_pad"] == summary["m_real"]
    assert summary["pad_ratio"] == pytest.approx(1.0)
    assert summary["formats"]["fp4_g32/fp4_g32"]["pad_ratio"] == pytest.approx(1.0)


def test_musa_upstream_fp8_channel_layer_recorded_in_profiler(tmp_path, monkeypatch):
    gen = torch.Generator().manual_seed(55)
    num_heads, num_experts, num_tokens, d, n_up = 2, 10, 4, 128, 256
    bank = _make_bank(num_heads * num_experts, n_up, d, "fp8_channel", "fp8_channel", gen)
    layer = Layer([bank], [], 0, index=4, head_offset=0)
    expected_out = torch.randn(num_tokens, num_heads, d, generator=gen).bfloat16()

    fake_tokens = SimpleNamespace(shape=(num_tokens, num_heads, d), device=SimpleNamespace(type="musa"))
    monkeypatch.setattr(profiler_mod, "_sync", lambda device: None)

    called = []

    def orig_op(*args, **kwargs):
        called.append(len(args))
        return expected_out

    mod = SimpleNamespace(magi2_mh_moe_ranked_op=orig_op)
    io = SimpleNamespace(checkpoint_shapes=lambda path: {})

    class Model:
        device = "cpu"
        shard = SimpleNamespace(row_range=(0, 1))
        config = {}

    recipe = {"heads": 2, "experts": 10, "layers": [4], "hot": {}, "format": "int4_g128", "rotation": 0}
    backend = MusaMp31Backend(prefer_mate=True)
    profiler = MoeProfiler()

    with hooks(Model, io, [mod], recipe, backend, True, profiler=profiler):
        loader = Model()._checkpoint_adapter()
        loader.registry[layer.key()] = layer
        out = mod.magi2_mh_moe_ranked_op(
            fake_tokens,
            None,
            None,
            None,
            bank.up,
            bank.down,
            8,
            5.16,
            True,
            "sigmoid",
            num_heads,
            num_experts,
        )

    assert out is expected_out and len(called) == 1
    summary = profiler.summary(rank=0)
    assert summary["calls"] == 1
    assert summary["m_real"] == num_tokens * num_heads * 8
    assert summary["m_pad"] == summary["m_real"]
    assert summary["pad_ratio"] == pytest.approx(1.0)
    assert summary["stage_calls"]["upstream_fp8_channel"] == 1
    assert summary["stages_ms"]["upstream_fp8_channel"] >= 0.0
    assert summary["total_ms"] == pytest.approx(sum(summary["stages_ms"].values()))
    assert summary["formats"]["fp8_channel/fp8_channel"]["m_real"] == num_tokens * num_heads * 8

    profiler.save_rank(tmp_path, 0)
    merged = merge_profiles(tmp_path, 1, tmp_path / "merged.json")
    assert merged["timing_mode"] == TIMING_MODE
    assert "upstream_fp8_channel" in merged["aggregate"]["stages_ms_mean"]


def test_fused_musa_mp31_head_grouped_bit_exact_fixed_routing(monkeypatch):
    """Bit-exact equivalence of head-grouped fused_routed with fixed routing and row-invariant GEMM."""
    gen = torch.Generator().manual_seed(314)
    num_heads, num_experts, num_tokens, d, n_up = 4, 10, 9, 128, 256
    bank = _make_bank(num_heads * num_experts, n_up, d, "fp4_g32", "fp4_g32", gen)
    layer = Layer([bank], [], 128, index=3, head_offset=0)
    tokens = torch.randn(num_tokens, num_heads, d, generator=gen).bfloat16()
    gate = torch.randn(num_heads * num_experts, d, generator=gen) * 0.1
    bias = torch.randn(num_heads * num_experts, generator=gen) * 0.05

    fixed_ids, fixed_weights = reference_route(
        tokens, gate.reshape(num_heads, num_experts, d), bias.reshape(num_heads, num_experts)
    )
    # Map each unique (token, head) vector to its exact (t, h) coordinate so chunk slices match 1:1
    coord_lookup = {
        (tokens[t, h, 0].item(), tokens[t, h, 1].item()): (t, h)
        for t in range(num_tokens)
        for h in range(num_heads)
    }

    class FixedRouteBackend(MusaMp31Backend):
        def route(self, tok, g, b):
            del g, b
            t_len, h_len, _ = tok.shape
            t_idx = [coord_lookup[(tok[t, 0, 0].item(), tok[t, 0, 1].item())][0] for t in range(t_len)]
            h_idx = [coord_lookup[(tok[0, h, 0].item(), tok[0, h, 1].item())][1] for h in range(h_len)]
            h_sel = torch.tensor(h_idx, dtype=torch.long)
            t_sel = torch.tensor(t_idx, dtype=torch.long)
            return fixed_ids[h_sel][:, t_sel].contiguous(), fixed_weights[h_sel][:, t_sel].contiguous()

    class RowInvariantFakeGemm:
        def ragged_moe_gemm_mixed_dtype(self, lhs, rhs, ids, out, **kw):
            q, s = lhs
            a = q.float() * s
            w = dequantize_weights(*rhs, "fp4_g32")
            for eid in ids.unique().tolist():
                w_t = w[eid].T
                for r in (ids == eid).nonzero(as_tuple=False).flatten().tolist():
                    out[r] = (a[r : r + 1] @ w_t).bfloat16()

    backend = FixedRouteBackend(fused_moe=True, native=False)
    monkeypatch.setattr(backend, "_can_run_musa_kernel", lambda x: True)
    monkeypatch.setitem(sys.modules, "mate", SimpleNamespace(gemm=RowInvariantFakeGemm()))

    expected = _routed(tokens, gate, bias, layer, backend, True)

    max_padded_rows = num_experts * (256 - 1) + 32
    monkeypatch.setattr(adapter_mod, "_W13_BUDGET_BYTES", max_padded_rows * n_up * 2)
    Model, io, mod, recipe = _install_ranked()
    with hooks(Model, io, [mod], recipe, backend, True):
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


def test_fused_musa_mp31_head_grouped_end_to_end_and_profiler(monkeypatch):
    """End-to-end test with real router asserting exact routing IDs, close output, and profiler."""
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

    ref_stats = RoutingCounters()
    ref_stats.step = 0
    expected = _routed(tokens, gate, bias, layer, backend, True, stats=ref_stats)

    # Budget -> max_t=4 -> balanced 3 token chunks of 3 tokens each across 4 heads = 12 chunks
    max_padded_rows = num_experts * (256 - 1) + 32
    monkeypatch.setattr(adapter_mod, "_W13_BUDGET_BYTES", max_padded_rows * n_up * 2)
    chunk_stats = RoutingCounters()
    chunk_stats.step = 0
    profiler = MoeProfiler()
    Model, io, mod, recipe = _install_ranked()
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

    # Exact routing IDs match across full vs head+token chunked real router
    assert torch.equal(ref_stats.data[(3, "main", 0, 0)][0], chunk_stats.data[(3, "main", 0, 0)][0])
    torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)

    summary = profiler.summary(rank=0)
    assert summary["timing_mode"] == TIMING_MODE
    assert summary["calls"] == 1
    assert summary["head_group"] == 1
    assert summary["num_chunks"] == 4 * 3
    assert summary["m_real"] == num_tokens * num_heads * 8
    assert summary["m_pad_w13"] == summary["m_pad_w2"] == summary["m_pad"]
    assert summary["m_pad"] > summary["m_real"]
    assert summary["formats"]["fp4_g32/fp4_g32"]["m_real"] == summary["m_real"]
    for stage in STAGES:
        assert summary["stage_calls"][stage] > 0
        assert summary["stages_ms"][stage] >= 0.0


def _simulate_pad_stats(num_tokens, num_heads, num_experts, kind, head_group, token_chunk, ids):
    """Simulate total (m_real, m_pad, max_chunk_pad) for a given (head_group, token_chunk)."""
    m_real = 0
    m_pad = 0
    max_chunk_pad = 0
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
            max_chunk_pad = max(max_chunk_pad, padded)
    return m_real, m_pad, max_chunk_pad


@pytest.mark.parametrize(
    "world_size,num_heads,max_after_ratio,min_speedup_factor",
    [
        (8, 2, 1.55, 1.00),
        (4, 4, 1.55, 1.30),
        (2, 8, 1.55, 2.50),
        (1, 16, 1.55, 5.00),
    ],
)
def test_padding_ratio_drops_dramatically_across_ep(
    world_size, num_heads, max_after_ratio, min_speedup_factor
):
    """Verify FP4-G32 (align=256) padding ratio drops sharply AND peak W13 stays <= 1 GiB."""
    del world_size
    gen = torch.Generator().manual_seed(42)
    num_tokens = 16384
    num_experts = 256
    up_width = 4096
    ids = torch.randint(0, num_experts, (num_heads, num_tokens, 8), generator=gen)

    old_chunk = max(1, 2**30 // (num_heads * 8 * up_width * 2))
    old_real, old_pad, old_max_pad = _simulate_pad_stats(
        num_tokens, num_heads, num_experts, "fp4_g32", num_heads, old_chunk, ids
    )
    new_hg, new_chunk = _plan_moe_chunks(num_tokens, num_heads, num_experts, up_width, alignment=256)
    new_real, new_pad, new_max_pad = _simulate_pad_stats(
        num_tokens, num_heads, num_experts, "fp4_g32", new_hg, new_chunk, ids
    )

    assert old_real == new_real == num_tokens * num_heads * 8
    assert old_max_pad * up_width * 2 > 2**30  # old planner blew past 1 GiB on every EP size
    assert new_max_pad * up_width * 2 <= 2**30  # new planner stays strictly <= 1 GiB
    old_ratio = old_pad / old_real
    new_ratio = new_pad / new_real
    assert new_ratio < max_after_ratio
    assert old_ratio / new_ratio >= min_speedup_factor


def test_cli_profile_moe_dry_run_launch_and_merge(tmp_path, monkeypatch, capsys):
    example(tmp_path)
    main(["quantize", "--source", str(tmp_path), "--policy", "experts-fp4-e2m1-g32"])
    main(["quantize", "--source", str(tmp_path), "--policy", "experts-fp8-channel"])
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

    # Colliding --router-stats-out path is rejected
    with pytest.raises(ValueError, match="separate output file"):
        main(
            [
                "infer",
                "--dry-run",
                "--profile",
                "s5000-2x-stream",
                "--model-path",
                str(tmp_path),
                "--router-stats-out",
                str(prof_out),
                "--profile-moe",
                str(prof_out),
            ]
        )

    # Non-MUSA profile rejects --profile-moe
    with pytest.raises(ValueError, match="MUSA"):
        main(
            [
                "infer",
                "--dry-run",
                "--profile",
                "generic-fallback",
                "--model-path",
                str(tmp_path),
                "--profile-moe",
                str(prof_out),
            ]
        )

    # full-fp8-channel rejects --profile-moe
    with pytest.raises(ValueError, match="full-fp8-channel"):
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

    # experts-fp8-channel rejects --profile-moe
    with pytest.raises(ValueError, match="experts-fp8-channel"):
        main(
            [
                "infer",
                "--dry-run",
                "--profile",
                "s5000-8x-quality",
                "--model-path",
                str(tmp_path),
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
                head_group=1,
                token_chunk=8192,
                num_chunks=16,
                formats=[("fp4_g32", "fp4_g32")],
            )
            p.record_rows(
                16384 * 8 * 8,
                16384 * 10 * 8,
                16384 * 10 * 8,
                up_kind="fp4_g32",
                down_kind="fp4_g32",
            )
            for s in STAGES:
                p.stages_ms[s] = 1.5 + rank
                p.stage_calls[s] = 16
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
    assert merged["timing_mode"] == TIMING_MODE
    assert merged["world_size"] == 2
    assert len(merged["ranks"]) == 2
    assert merged["ranks"][0]["timing_mode"] == TIMING_MODE
    agg = merged["aggregate"]
    assert agg["head_group"] == 1
    assert agg["num_chunks"] == 32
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


def test_merge_profiles_does_not_import_torch():
    script = (
        "import sys; "
        "from magi2_kit.integrations.lightx2v.moe_profiler import merge_profiles; "
        "assert 'torch' not in sys.modules, 'moe_profiler eagerly imported torch'"
    )
    res = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
