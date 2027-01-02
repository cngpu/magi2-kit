import json
import struct
import subprocess
from http.client import HTTPConnection
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from test_convert import DOWN, GATE, UP

from magi2_kit.cli import main
from magi2_kit.formats import BACKBONE, FP4
from magi2_kit.integrations.lightx2v import taylor
from magi2_kit.integrations.lightx2v.adapter import (
    LoraOnlyAdapter,
    ResidentAdapter,
    hooks,
    lora_hooks,
)
from magi2_kit.integrations.lightx2v.batch import read_requests
from magi2_kit.integrations.lightx2v.lora import LoraAdapter, LoraSpec, resolve_lora_path
from magi2_kit.quantize.convert import convert
from magi2_kit.quantize.formats import quantize_fp8_channel
from magi2_kit.quantize.overlay import overlay
from magi2_kit.quantize.policy import Policy
from magi2_kit.serve.http import listen


def _http_request(port, path, data=None, mime="application/json"):
    conn = HTTPConnection("127.0.0.1", port, timeout=10)
    if isinstance(data, dict):
        data = json.dumps(data).encode()
    try:
        conn.request(
            "GET" if data is None else "POST",
            path,
            data,
            {"Content-Type": mime},
        )
        r = conn.getresponse()
        payload = r.read()
        if r.getheader("Content-Type") == "application/json" and payload:
            payload = json.loads(payload)
        return r.status, payload
    finally:
        conn.close()


def _make_lora_file(path, pairs, metadata=None, *, weight_suffix=True):
    tensors = {}
    for prefix, (a, b) in pairs.items():
        if weight_suffix:
            tensors[f"{prefix}.lora_A.weight"] = a
            tensors[f"{prefix}.lora_B.weight"] = b
        else:
            tensors[f"{prefix}.lora_A"] = a
            tensors[f"{prefix}.lora_B"] = b
    save_file(tensors, path, metadata=metadata)
    return path


def test_metadata_scale_and_path_resolution(tmp_path):
    a = torch.randn(1, 8, 32, dtype=torch.bfloat16)
    b = torch.randn(1, 64, 8, dtype=torch.bfloat16)
    prefix = "block.layers.2.attention.linear_qkv"

    # Explicit metadata "scale" takes precedence over lora_alpha / rank.
    p_explicit = _make_lora_file(
        tmp_path / "explicit.safetensors",
        {prefix: (a, b)},
        metadata={"scale": "0.25", "lora_alpha": "32", "lora_rank": "128", "step": "20", "exp": "exp2"},
    )
    spec = LoraSpec.from_path(p_explicit, lora_scale=0.8)
    assert spec.meta_scale == pytest.approx(0.25)
    assert spec.effective_scale == pytest.approx(0.2)
    assert spec.targets[prefix + ".weight"].scale == pytest.approx(0.2)

    # Fallback to lora_alpha / rank when "scale" is absent.
    p_alpha = _make_lora_file(
        tmp_path / "alpha.safetensors",
        {prefix: (a, b)},
        metadata={"lora_alpha": "16"},
    )
    spec_alpha = LoraSpec.from_path(p_alpha, lora_scale=1.5)
    assert spec_alpha.meta_scale == pytest.approx(2.0)  # 16 / 8
    assert spec_alpha.effective_scale == pytest.approx(3.0)

    # Fallback to 1.0 when neither "scale" nor "lora_alpha" is present.
    p_default = _make_lora_file(tmp_path / "default.safetensors", {prefix: (a, b)}, weight_suffix=False)
    spec_default = LoraSpec.from_path(p_default)
    assert spec_default.meta_scale == pytest.approx(1.0)
    assert spec_default.effective_scale == pytest.approx(1.0)

    # Directory resolution with a single .safetensors file.
    lora_dir = tmp_path / "MAGI-2-Ludicrous-Preview"
    lora_dir.mkdir()
    single = _make_lora_file(
        lora_dir / "magi2_ludicrous_preview_lora_bf16.safetensors", {prefix: (a, b)}
    )
    assert resolve_lora_path(lora_dir) == single.resolve()

    # Empty or ambiguous directories and missing paths fail cleanly.
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="single .safetensors"):
        resolve_lora_path(empty_dir)
    _make_lora_file(lora_dir / "second.safetensors", {prefix: (a, b)})
    with pytest.raises(ValueError, match="single .safetensors"):
        resolve_lora_path(lora_dir)
    with pytest.raises(FileNotFoundError):
        resolve_lora_path(tmp_path / "does_not_exist.safetensors")
    with pytest.raises(ValueError, match="non-finite"):
        LoraSpec.from_path(p_explicit, lora_scale=float("nan"))


def test_3d_and_2d_bf16_merge_matches_reference(tmp_path):
    torch.manual_seed(7)
    # M=1 3D, M=3 modality 3D, and 2D projections.
    p_qkv = "block.layers.2.attention.linear_qkv"
    p_mod = "block.layers.2.mlp.modality_gate_up_proj"
    p_split = "block.layers.2.mlp.split_linear"

    a_qkv = torch.randn(1, 8, 64, dtype=torch.bfloat16) * 0.1
    b_qkv = torch.randn(1, 96, 8, dtype=torch.bfloat16) * 0.1
    a_mod = torch.randn(3, 8, 64, dtype=torch.bfloat16) * 0.1
    b_mod = torch.randn(3, 32, 8, dtype=torch.bfloat16) * 0.1
    a_split = torch.randn(8, 64, dtype=torch.bfloat16) * 0.1
    b_split = torch.randn(64, 8, dtype=torch.bfloat16) * 0.1

    lora_path = _make_lora_file(
        tmp_path / "mix.safetensors",
        {p_qkv: (a_qkv, b_qkv), p_mod: (a_mod, b_mod), p_split: (a_split, b_split)},
        metadata={"scale": "0.25", "lora_alpha": "32", "lora_rank": "8"},
    )
    user_scale = 1.2
    eff_scale = 0.25 * user_scale
    adapter = LoraAdapter(lora_path, lora_scale=user_scale)

    w_qkv = torch.randn(96, 64, dtype=torch.bfloat16)
    w_mod = torch.randn(96, 64, dtype=torch.bfloat16)
    w_split = torch.randn(64, 64, dtype=torch.bfloat16)

    out_qkv = adapter.apply_to_bf16(p_qkv + ".weight", w_qkv)
    out_mod = adapter.apply_to_bf16(p_mod + ".weight", w_mod)
    out_split = adapter.apply_to_bf16(p_split + ".weight", w_split)
    adapter.verify_all_applied()

    ref_qkv = (w_qkv.float() + eff_scale * torch.matmul(b_qkv[0].float(), a_qkv[0].float())).to(
        torch.bfloat16
    )
    ref_mod_slices = [torch.matmul(b_mod[m].float(), a_mod[m].float()) for m in range(3)]
    ref_mod = (w_mod.float() + eff_scale * torch.cat(ref_mod_slices, dim=0)).to(torch.bfloat16)
    ref_split = (w_split.float() + eff_scale * torch.matmul(b_split.float(), a_split.float())).to(
        torch.bfloat16
    )

    assert torch.equal(out_qkv, ref_qkv)
    assert torch.equal(out_mod, ref_mod)
    assert torch.equal(out_split, ref_split)

    # Zero lora_scale produces exact identity.
    zero_adapter = LoraAdapter(lora_path, lora_scale=0.0)
    assert torch.equal(zero_adapter.apply_to_bf16(p_qkv + ".weight", w_qkv), w_qkv)

    # FP32 input is never mutated in place by apply_to_bf16.
    w_fp32 = torch.randn(64, 64, dtype=torch.float32)
    w_fp32_before = w_fp32.clone()
    fp32_adapter = LoraAdapter(lora_path, lora_scale=user_scale)
    out_fp32 = fp32_adapter.apply_to_bf16(p_split + ".weight", w_fp32)
    ref_fp32 = w_fp32_before + eff_scale * torch.matmul(b_split.float(), a_split.float())
    assert torch.equal(w_fp32, w_fp32_before)
    assert out_fp32.dtype == torch.float32 and torch.allclose(out_fp32, ref_fp32)


def test_fp8_channel_roundtrip_accuracy(tmp_path):
    torch.manual_seed(11)
    p_mod = "block.layers.5.mlp.modality_down_proj"
    p_proj = "block.layers.5.attention.linear_proj"

    a_mod = torch.randn(3, 16, 128, dtype=torch.bfloat16) * 0.08
    b_mod = torch.randn(3, 64, 16, dtype=torch.bfloat16) * 0.08
    a_proj = torch.randn(16, 128, dtype=torch.bfloat16) * 0.08
    b_proj = torch.randn(128, 16, dtype=torch.bfloat16) * 0.08

    lora_path = _make_lora_file(
        tmp_path / "fp8_lora.safetensors",
        {p_mod: (a_mod, b_mod), p_proj: (a_proj, b_proj)},
        metadata={"scale": "0.25"},
    )
    adapter = LoraAdapter(lora_path, lora_scale=1.0)

    w_mod = torch.randn(192, 128, dtype=torch.bfloat16) * 0.2
    q_mod, s_mod = quantize_fp8_channel(w_mod)
    new_q, new_s = adapter.apply_to_fp8_channel(p_mod + ".weight", q_mod, s_mod)
    assert new_q.dtype == torch.float8_e4m3fn and new_s.dtype == torch.float32
    assert new_q.shape == (192, 128) and new_s.shape == (192, 1)

    got = new_q.float() * new_s.float()
    delta_mod = torch.cat([torch.matmul(b_mod[m].float(), a_mod[m].float()) for m in range(3)], dim=0)
    ref_exact_fp8_input = q_mod.float() * s_mod.float() + 0.25 * delta_mod
    exp_q, exp_s = quantize_fp8_channel(ref_exact_fp8_input)
    assert torch.equal(new_q.view(torch.uint8), exp_q.view(torch.uint8))
    assert torch.equal(new_s, exp_s)
    ref = w_mod.float() + 0.25 * delta_mod
    assert (got - ref_exact_fp8_input).norm() / ref_exact_fp8_input.norm() < 0.03
    assert (got - ref).norm() / ref.norm() < 0.04
    assert F.cosine_similarity(got.flatten(), ref.flatten(), dim=0) > 0.999

    # Also test 1D scale shape preservation.
    w_proj = torch.randn(128, 128, dtype=torch.bfloat16) * 0.2
    q_proj, s_proj = quantize_fp8_channel(w_proj)
    new_q1, new_s1 = adapter.apply_to_fp8_channel(p_proj + ".weight", q_proj, s_proj.squeeze(-1))
    assert new_s1.shape == (128,)
    got1 = new_q1.float() * new_s1.unsqueeze(-1)
    ref1_input = q_proj.float() * s_proj.float() + 0.25 * torch.matmul(b_proj.float(), a_proj.float())
    ref1 = w_proj.float() + 0.25 * torch.matmul(b_proj.float(), a_proj.float())
    assert (got1 - ref1_input).norm() / ref1_input.norm() < 0.03
    assert (got1 - ref1).norm() / ref1.norm() < 0.04
    assert F.cosine_similarity(got1.flatten(), ref1.flatten(), dim=0) > 0.999
    adapter.verify_all_applied()


def test_lora_rejections_and_unapplied_detection(tmp_path):
    # Reject .moe_mlp. targets (experts and router).
    for bad_prefix in (
        "block.layers.2.mlp.moe_mlp.W_gate_up",
        "block.layers.2.mlp.moe_mlp.router",
    ):
        p = _make_lora_file(
            tmp_path / f"{bad_prefix.split('.')[-1]}.safetensors",
            {bad_prefix: (torch.randn(1, 4, 16), torch.randn(1, 16, 4))},
        )
        with pytest.raises(ValueError, match="moe_mlp"):
            LoraSpec.from_path(p)

    # Reject mismatched A/B rank or M.
    p_bad_rank = _make_lora_file(
        tmp_path / "bad_rank.safetensors",
        {"block.layers.2.attention.linear_qkv": (torch.randn(1, 8, 32), torch.randn(1, 64, 4))},
    )
    with pytest.raises(ValueError, match="incompatible 3D LoRA shapes"):
        LoraSpec.from_path(p_bad_rank)

    p_bad_m = _make_lora_file(
        tmp_path / "bad_m.safetensors",
        {"block.layers.2.mlp.modality_gate_up_proj": (torch.randn(3, 8, 32), torch.randn(2, 64, 8))},
    )
    with pytest.raises(ValueError, match="incompatible 3D LoRA shapes"):
        LoraSpec.from_path(p_bad_m)

    # Reject orphan lora_A without lora_B.
    p_orphan = tmp_path / "orphan.safetensors"
    save_file({"block.layers.2.attention.linear_qkv.lora_A.weight": torch.randn(1, 8, 32)}, p_orphan)
    with pytest.raises(ValueError, match="incomplete LoRA pair"):
        LoraSpec.from_path(p_orphan)

    # Reject malformed safetensors header lengths before reading header bytes.
    for name, hdr_len, body in (
        ("zero_hdr.safetensors", 0, b"{}"),
        ("huge_hdr.safetensors", 100 * 1024 * 1024 + 1, b"{}"),
        ("past_eof.safetensors", 4096, b"{}"),
    ):
        bad_file = tmp_path / name
        bad_file.write_bytes(struct.pack("<Q", hdr_len) + body)
        with pytest.raises(ValueError, match="invalid safetensors header length"):
            LoraSpec.from_path(bad_file)

    # Reject base weight shape mismatch and unapplied target detection.
    p_ok = _make_lora_file(
        tmp_path / "two_targets.safetensors",
        {
            "block.layers.2.attention.linear_qkv": (torch.randn(1, 4, 32), torch.randn(1, 64, 4)),
            "block.layers.2.attention.linear_proj": (torch.randn(1, 4, 64), torch.randn(1, 32, 4)),
        },
    )
    adapter = LoraAdapter(p_ok)
    with pytest.raises(ValueError, match="shape mismatch"):
        adapter.apply_to_bf16(
            "block.layers.2.attention.linear_qkv.weight", torch.randn(32, 32).bfloat16()
        )
    adapter.apply_to_bf16("block.layers.2.attention.linear_qkv.weight", torch.randn(64, 32).bfloat16())
    with pytest.raises(ValueError, match="LoRA merge incomplete"):
        adapter.verify_all_applied()


def _build_synthetic_layer2_checkpoint(root: Path):
    torch.manual_seed(42)
    dense = {
        "block.layers.2.attention.linear_qkv.weight": torch.randn(96, 64, dtype=torch.bfloat16) * 0.2,
        "block.layers.2.attention.linear_proj.weight": torch.randn(64, 96, dtype=torch.bfloat16) * 0.2,
        "block.layers.2.mlp.split_linear.weight": torch.randn(96, 64, dtype=torch.bfloat16) * 0.2,
        "block.layers.2.mlp.merge_linear.weight": torch.randn(64, 96, dtype=torch.bfloat16) * 0.2,
        "block.layers.2.mlp.shared_gate_up_proj.weight": torch.randn(64, 64, dtype=torch.bfloat16) * 0.2,
        "block.layers.2.mlp.shared_down_proj.weight": torch.randn(64, 32, dtype=torch.bfloat16) * 0.2,
        "block.layers.2.mlp.modality_gate_up_proj.weight": (
            torch.randn(96, 64, dtype=torch.bfloat16) * 0.2
        ),
        "block.layers.2.mlp.modality_down_proj.weight": torch.randn(192, 32, dtype=torch.bfloat16) * 0.2,
    }
    experts = {
        UP: torch.randn(8, 256, 128, dtype=torch.bfloat16) * 0.05,
        DOWN: torch.randn(8, 128, 128, dtype=torch.bfloat16) * 0.05,
        GATE: torch.randn(8, 128, dtype=torch.float32),
    }
    base_dir = root / "base"
    base_dir.mkdir(parents=True, exist_ok=True)
    save_file({**experts, **dense}, base_dir / "model-00001-of-00001.safetensors")

    lora_pairs = {}
    for key, w in dense.items():
        prefix = key.removesuffix(".weight")
        out_f, in_f = w.shape
        if "modality_" in prefix:
            m = 3
            a = torch.randn(m, 8, in_f, dtype=torch.bfloat16) * 0.08
            b = torch.randn(m, out_f // m, 8, dtype=torch.bfloat16) * 0.08
        else:
            a = torch.randn(1, 8, in_f, dtype=torch.bfloat16) * 0.08
            b = torch.randn(1, out_f, 8, dtype=torch.bfloat16) * 0.08
        lora_pairs[prefix] = (a, b)

    lora_path = _make_lora_file(
        root / "ludicrous.safetensors",
        lora_pairs,
        metadata={"scale": "0.25", "lora_alpha": "32", "lora_rank": "8"},
    )
    return dense, lora_pairs, lora_path


def _units_for_layer2(variant_dir: Path, *, remap_dst=True):
    weight_map = json.loads((variant_dir / "model.safetensors.index.json").read_text())["weight_map"]
    unit = "blocks.2"
    units = {unit: {}}
    for src, filename in weight_map.items():
        dst = src.replace("block.layers.2.", "blocks.2.") if remap_dst else src
        units[unit].setdefault(str(variant_dir / filename), []).append((src, dst))
    return unit, units


def test_resident_adapter_e2e_bf16_and_fp8_backbone(tmp_path):
    dense, lora_pairs, lora_path = _build_synthetic_layer2_checkpoint(tmp_path)

    # 1. BF16 dense + FP4 experts (like s5000-8x-fast / s5000-2x-stream / s5000-1x-stream).
    (fp4_dir,) = convert(
        tmp_path, tmp_path / "variants", [Policy(FP4, rotation=128, mse_opt=True, heads=2, experts=4)]
    )
    recipe_fp4 = json.loads((fp4_dir / "manifest.json").read_text())["recipe"]
    unit, units_fp4 = _units_for_layer2(fp4_dir)
    lora_bf16 = LoraAdapter(lora_path, lora_scale=1.0)
    registry = {}
    loader = ResidentAdapter(recipe_fp4, (0, 4), "cpu", registry, lora=lora_bf16)
    outputs = list(loader.prepare(units_fp4, [unit], (".router.weight",), None))
    assert len(outputs) == 1
    raw = outputs[0]
    for src, w_base in dense.items():
        dst = src.replace("block.layers.2.", "blocks.2.")
        prefix = src.removesuffix(".weight")
        a, b = lora_pairs[prefix]
        delta = torch.bmm(b.float(), a.float()).reshape(w_base.shape)
        expected = (w_base.float() + 0.25 * delta).to(torch.bfloat16)
        assert raw[dst].dtype == torch.bfloat16
        assert torch.equal(raw[dst], expected)
    packed = loader.pack(2, raw)
    assert "blocks.2.mlp.moe_mlp.experts.w13_weight" in packed
    assert len(lora_bf16.applied_targets) == len(dense)

    # 2. FP8-backbone dense + FP4 experts (s5000-4x-720p).
    bb_dir = overlay(fp4_dir)
    recipe_bb = json.loads((bb_dir / "manifest.json").read_text())["recipe"]
    unit, units_bb = _units_for_layer2(bb_dir)
    lora_fp8 = LoraAdapter(lora_path, lora_scale=1.0)
    registry_bb = {}
    loader_bb = ResidentAdapter(recipe_bb, (0, 4), "cpu", registry_bb, lora=lora_fp8)
    raw_bb = list(loader_bb.prepare(units_bb, [unit], (".router.weight",), None))[0]
    for src, w_base in dense.items():
        dst = src.replace("block.layers.2.", "blocks.2.")
        dst_scale = dst + "_scale"
        assert raw_bb[dst].dtype == torch.float8_e4m3fn
        assert raw_bb[dst_scale].dtype == torch.float32
        assert raw_bb[dst_scale].shape == (w_base.shape[0], 1)
        got = raw_bb[dst].float() * raw_bb[dst_scale].float()
        a, b = lora_pairs[src.removesuffix(".weight")]
        ref = w_base.float() + 0.25 * torch.bmm(b.float(), a.float()).reshape(w_base.shape)
        assert (got - ref).norm() / ref.norm() < 0.04
        assert F.cosine_similarity(got.flatten(), ref.flatten(), dim=0) > 0.999
    packed_bb = loader_bb.pack(2, raw_bb)
    assert "blocks.2.mlp.moe_mlp.experts.w13_weight" in packed_bb
    assert len(lora_fp8.applied_targets) == len(dense)

    # 3. hooks(...) propagates lora to ResidentAdapter, and missing target raises on the
    #    exact len(unit_names)-th next(gen) call (matching LightX2V stream_magi2_units).
    extra_lora = _make_lora_file(
        tmp_path / "extra_missing.safetensors",
        {
            **lora_pairs,
            "block.layers.99.attention.linear_qkv": (torch.randn(1, 8, 64), torch.randn(1, 96, 8)),
        },
        metadata={"scale": "0.25"},
    )

    class Model:
        device = "cpu"
        shard = SimpleNamespace(row_range=(0, 4))
        config = {}

    io = SimpleNamespace(checkpoint_shapes=lambda path: {})
    mod = SimpleNamespace(magi2_mh_moe_ranked_op=object())
    two_units = {"blocks.0": {}, **units_fp4}
    two_unit_names = ["blocks.0", unit]
    with hooks(Model, io, [mod], recipe_fp4, None, False, lora=LoraAdapter(extra_lora)):
        inst = Model()._checkpoint_adapter()
        assert isinstance(inst, ResidentAdapter) and inst.lora is not None
        gen = inst.prepare(two_units, two_unit_names, (".router.weight",), None)
        assert next(gen) == {}
        with pytest.raises(ValueError, match="LoRA merge incomplete"):
            next(gen)

        # Empty unit_names still runs verify_all_applied().
        empty_gen = inst.prepare({}, [], (".router.weight",), None)
        with pytest.raises(ValueError, match="LoRA merge incomplete"):
            next(empty_gen)


def test_lora_only_adapter_native_fp8_path_and_ep_scale_slicing(tmp_path):
    dense, lora_pairs, lora_path = _build_synthetic_layer2_checkpoint(tmp_path)
    (full_fp8_dir,) = convert(
        tmp_path, tmp_path / "variants_full", [Policy("full-fp8-channel", heads=2, experts=4)]
    )
    weight_map = json.loads((full_fp8_dir / "model.safetensors.index.json").read_text())["weight_map"]
    unit = "blocks.2"
    ep_map = {
        UP: "blocks.2.mlp.moe_mlp.experts.w13_weight",
        UP + "_scale": "blocks.2.mlp.moe_mlp.experts.w13_weight_scale",
        DOWN: "blocks.2.mlp.moe_mlp.experts.w2",
        DOWN + "_scale": "blocks.2.mlp.moe_mlp.experts.w2_scale",
        GATE: "blocks.2.mlp.moe_mlp.router.weight",
    }
    units = {unit: {}}
    for src, filename in weight_map.items():
        dst = ep_map.get(src, src.replace("block.layers.2.", "blocks.2."))
        units[unit].setdefault(str(full_fp8_dir / filename), []).append((src, dst))

    ep_suffixes = (".router.weight", ".experts.w13_weight", ".experts.w2")

    class Model:
        shard = SimpleNamespace(row_range=(4, 8))

    adapter = LoraAdapter(lora_path, lora_scale=1.0)
    with lora_hooks(Model, adapter):
        loader = Model()._checkpoint_adapter()
        assert isinstance(loader, LoraOnlyAdapter)
        gen = loader.prepare(units, [unit], ep_suffixes, None)
        raw = next(gen)
        assert loader.pack(2, raw) is None

    # Verify non-zero EP rank [4:8] sliced BOTH expert weights AND expert scales + router.
    for src, dst in ep_map.items():
        shard_path = full_fp8_dir / weight_map[src]
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            expected_slice = f.get_slice(src)[4:8]
        assert raw[dst].shape == expected_slice.shape
        assert raw[dst].shape[0] == 4
        assert torch.equal(raw[dst].view(torch.uint8), expected_slice.view(torch.uint8))

    for src, w_base in dense.items():
        dst = src.replace("block.layers.2.", "blocks.2.")
        got = raw[dst].float() * raw[dst + "_scale"].float()
        a, b = lora_pairs[src.removesuffix(".weight")]
        ref = w_base.float() + 0.25 * torch.bmm(b.float(), a.float()).reshape(w_base.shape)
        assert (got - ref).norm() / ref.norm() < 0.04
        assert F.cosine_similarity(got.flatten(), ref.flatten(), dim=0) > 0.999

    # Negative test: exact len(unit_names) next(gen) calls trigger verify_all_applied() on last unit.
    extra_lora = _make_lora_file(
        tmp_path / "lora_only_missing.safetensors",
        {
            **lora_pairs,
            "block.layers.99.attention.linear_qkv": (torch.randn(1, 8, 64), torch.randn(1, 96, 8)),
        },
        metadata={"scale": "0.25"},
    )
    two_units = {"blocks.0": {}, **units}
    loader_missing = LoraOnlyAdapter((4, 8), LoraAdapter(extra_lora))
    gen_missing = loader_missing.prepare(two_units, ["blocks.0", unit], ep_suffixes, None)
    assert next(gen_missing) == {}
    with pytest.raises(ValueError, match="LoRA merge incomplete"):
        next(gen_missing)

    empty_gen = loader_missing.prepare({}, [], ep_suffixes, None)
    with pytest.raises(ValueError, match="LoRA merge incomplete"):
        next(empty_gen)


def test_cli_dry_run_lora_steps_and_taylor_guards(tmp_path, capsys, monkeypatch):
    lora_dir = tmp_path / "MAGI-2-Ludicrous-Preview"
    lora_dir.mkdir()
    lora_file = _make_lora_file(
        lora_dir / "magi2_ludicrous_preview_lora_bf16.safetensors",
        {"block.layers.2.attention.linear_qkv": (torch.randn(1, 8, 64), torch.randn(1, 96, 8))},
        metadata={"scale": "0.25", "lora_alpha": "32", "lora_rank": "8"},
    )

    # Dry-run infer with directory --lora, --lora-scale, and --steps 6.
    assert (
        main(
            [
                "infer",
                "--profile",
                "s5000-4x-720p",
                "--lora",
                str(lora_dir),
                "--lora-scale",
                "0.8",
                "--steps",
                "6",
                "--dry-run",
            ]
        )
        == 0
    )
    out = json.loads(capsys.readouterr().out)
    assert out["config"]["request_defaults"]["infer_steps"] == 6
    assert out["config"]["taylor_skip_steps"] == []
    assert "video_shift" not in out["config"] and "audio_shift" not in out["config"]
    assert out["profile"]["lora"]["path"] == str(lora_file.resolve())
    assert out["profile"]["lora"]["file"] == lora_file.name
    assert out["profile"]["lora"]["scale"] == pytest.approx(0.8)
    assert out["profile"]["lora"]["lora_scale"] == pytest.approx(0.8)
    assert out["profile"]["lora"]["effective_scale"] == pytest.approx(0.2)
    assert out["profile"]["lora"]["targets"] == 1

    # Dry-run serve with --lora and --steps 6 (server metadata strips full filesystem path).
    assert (
        main(
            [
                "serve",
                "--profile",
                "s5000-8x-quality",
                "--lora",
                str(lora_file),
                "--steps",
                "6",
                "--dry-run",
            ]
        )
        == 0
    )
    srv = json.loads(capsys.readouterr().out)
    assert srv["config"]["request_defaults"]["infer_steps"] == 6
    assert srv["config"]["taylor_skip_steps"] == []
    assert srv["profile"]["server"]["default_steps"] == 6
    assert srv["profile"]["lora"]["path"] == str(lora_file.resolve())
    assert srv["profile"]["server"]["lora"] == {
        "file": lora_file.name,
        "lora_scale": pytest.approx(1.0),
        "meta_scale": pytest.approx(0.25),
        "effective_scale": pytest.approx(0.25),
        "targets": 1,
    }
    assert "path" not in srv["profile"]["server"]["lora"]

    # Explicit --steps 6 --taylor-skip-steps 3,5 is valid in CLI, and profile Taylor at 16 steps
    # is preserved even when --lora is passed (only dropped when steps make it incompatible).
    assert (
        main(
            [
                "infer",
                "--profile",
                "s5000-4x-720p",
                "--steps",
                "6",
                "--taylor-skip-steps",
                "3,5",
                "--dry-run",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["config"]["taylor_skip_steps"] == [3, 5]

    import magi2_kit.integrations.lightx2v as lx2v

    orig_load_profile = lx2v.load_profile
    monkeypatch.setattr(
        lx2v, "load_profile", lambda name: {**orig_load_profile(name), "taylor_cache": True}
    )
    assert (
        main(["infer", "--profile", "s5000-4x-720p", "--lora", str(lora_file), "--dry-run"]) == 0
    )
    assert json.loads(capsys.readouterr().out)["config"]["taylor_skip_steps"] == [5, 8, 11, 14]
    assert (
        main(
            [
                "infer",
                "--profile",
                "s5000-4x-720p",
                "--lora",
                str(lora_file),
                "--steps",
                "6",
                "--dry-run",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["config"]["taylor_skip_steps"] == []
    monkeypatch.setattr(lx2v, "load_profile", orig_load_profile)

    # Safety guards: conflicting options rejected clearly.
    with pytest.raises(ValueError, match="--lora-scale requires --lora"):
        main(["infer", "--profile", "s5000-8x-quality", "--lora-scale", "0.5", "--dry-run"])
    with pytest.raises(ValueError, match="progressive_resolution"):
        main(
            [
                "infer",
                "--profile",
                "s5000-4x-720p",
                "--steps",
                "6",
                "--dry-run",
                "--",
                "--progressive_resolution",
            ]
        )
    with pytest.raises(ValueError, match="Taylor steps"):
        main(
            [
                "infer",
                "--profile",
                "s5000-4x-720p",
                "--steps",
                "6",
                "--taylor-skip-steps",
                "5,8",
                "--dry-run",
            ]
        )
    with pytest.raises(ValueError, match="Taylor steps"):
        main(
            [
                "infer",
                "--profile",
                "s5000-4x-720p",
                "--steps",
                "6",
                "--taylor-cache",
                "--dry-run",
            ]
        )
    with pytest.raises(ValueError, match="conflicting"):
        main(
            [
                "infer",
                "--profile",
                "s5000-4x-720p",
                "--steps",
                "6",
                "--dry-run",
                "--",
                "--infer_steps",
                "16",
            ]
        )

    # Taylor unified compatibility rules (compatible_default & resolve).
    assert taylor.DEFAULT_STEPS == 16
    assert taylor.compatible_default([5, 8, 11, 14], 6) == []
    assert taylor.compatible_default([5, 8, 11, 14], 15) == [5, 8, 11, 14]
    assert taylor.compatible_default([3, 5], 6) == [3, 5]
    assert taylor.compatible_default([3, 5], 5) == []
    assert taylor.compatible_default([4], 5) == [4]
    assert taylor.compatible_default([4], 3) == []
    assert taylor.resolve({"infer_steps": 6}, [5, 8, 11, 14]) == []
    assert taylor.resolve({"infer_steps": 6}, [3, 5]) == [3, 5]
    assert taylor.resolve({"infer_steps": 5}, [4]) == [4]
    assert taylor.resolve({"infer_steps": 3}, [4]) == []
    assert taylor.resolve({"infer_steps": 10}, [5, 8, 11, 14]) == []
    assert taylor.resolve({"infer_steps": 10}, [4, 8]) == [4, 8]
    assert taylor.resolve({"infer_steps": 6, "taylor_skip_steps": [3, 5]}, []) == [3, 5]
    with pytest.raises(ValueError, match="Taylor steps"):
        taylor.resolve({"infer_steps": 6, "taylor_skip_steps": [5, 8]}, [])

    # Single-shot torchrun launch forwards --infer_steps 6 and profile["lora"].
    from test_convert import example

    example(tmp_path)
    main(["quantize", "--source", str(tmp_path), "--policy", "experts-fp8-channel"])
    seen = []

    def fake_run(cmd, env, check):
        seen.append((cmd, json.loads(env["MAGI2_KIT_PROFILE"])))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert (
        main(
            [
                "infer",
                "--profile",
                "s5000-8x-quality",
                "--model-path",
                str(tmp_path),
                "--lora",
                str(lora_dir),
                "--steps",
                "6",
                "--prompt",
                "a sunrise",
            ]
        )
        == 0
    )
    cmd, prof = seen[0]
    idx = cmd.index("--infer_steps")
    assert cmd[idx + 1] == "6"
    assert prof["lora"]["path"] == str(lora_file.resolve())


def test_batch_and_serve_steps_and_lora(tmp_path):
    # Batch JSON supports both "steps" and "infer_steps", plus CLI default_steps.
    batch_file = tmp_path / "jobs.json"
    batch_file.write_text(
        json.dumps(
            [
                {"prompt": "default six", "output": str(tmp_path / "a.mp4")},
                {"prompt": "alias four", "output": str(tmp_path / "b.mp4"), "steps": 4},
                {"prompt": "explicit eight", "output": str(tmp_path / "c.mp4"), "infer_steps": 8},
            ]
        )
    )
    rows = read_requests(batch_file, [5, 8, 11, 14], default_steps=6)
    assert [r["infer_steps"] for r in rows] == [6, 4, 8]
    assert all("steps" not in r for r in rows)
    # Default Taylor [5,8,11,14] is auto-disabled for steps 6, 4, and 8.
    assert [r["taylor_skip_steps"] for r in rows] == [[], [], []]

    # Compatible default [3, 5] at steps=6 is preserved in Batch (matching CLI & HTTP),
    # while incompatible steps=4 drops it cleanly and steps=8 keeps [3, 5].
    rows_compat = read_requests(batch_file, [3, 5], default_steps=6)
    assert [r["taylor_skip_steps"] for r in rows_compat] == [[3, 5], [], [3, 5]]

    # HTTP serve endpoint with default_steps=6 and lora summary (path must never leak in /health).
    lora_summary = {
        "path": "/secret/models/lora.safetensors",
        "scale": 1.0,
        "meta_scale": 0.25,
        "effective_scale": 0.25,
        "targets": 288,
    }
    with listen(
        "127.0.0.1", 0, tmp_path, "s5000-4x-720p", [], default_steps=6, lora=lora_summary
    ) as srv:
        port = srv.server_port
        status, html = _http_request(port, "/")
        assert status == 200 and b'name="infer_steps"' in html
        assert b"default_taylor_skip_steps" in html and b"<=14" not in html

        status, health = _http_request(port, "/health")
        assert status == 200
        assert health["infer_steps"] == 6
        assert health["taylor_skip_steps"] == []
        assert health["default_taylor_skip_steps"] == [5, 8, 11, 14]
        assert health["lora"] == {
            "file": "lora.safetensors",
            "lora_scale": 1.0,
            "meta_scale": 0.25,
            "effective_scale": 0.25,
            "targets": 288,
        }
        assert "path" not in health["lora"]

        # Default steps=6 applied when omitted.
        status, info = _http_request(port, "/api/jobs", {"prompt": "fast 6-step"})
        assert status == 202
        _, job = srv.jobs.take()
        assert job["infer_steps"] == 6 and job["taylor_skip_steps"] == []

        # Explicit compatible taylor_skip_steps=[3, 5] at 6 steps succeeds in HTTP.
        status, _ = _http_request(
            port, "/api/jobs", {"prompt": "6-step taylor", "steps": 6, "taylor_skip_steps": [3, 5]}
        )
        assert status == 202
        _, job = srv.jobs.take()
        assert job["infer_steps"] == 6 and job["taylor_skip_steps"] == [3, 5]

        # Per-request "steps" alias works and normalizes to infer_steps.
        status, info = _http_request(port, "/api/jobs", {"prompt": "4-step", "steps": 4})
        assert status == 202
        _, job = srv.jobs.take()
        assert job["infer_steps"] == 4 and "steps" not in job

        # Multipart form with infer_steps works.
        body = (
            b'--kit\r\nContent-Disposition: form-data; name="prompt"\r\n\r\nhello\r\n'
            b'--kit\r\nContent-Disposition: form-data; name="infer_steps"\r\n\r\n6\r\n'
            b"--kit--\r\n"
        )
        status, _ = _http_request(port, "/api/jobs", body, mime="multipart/form-data; boundary=kit")
        assert status == 202
        _, job = srv.jobs.take()
        assert job["infer_steps"] == 6

        # Invalid combinations rejected with HTTP 400.
        for bad in (
            {"prompt": "both", "steps": 6, "infer_steps": 6},
            {"prompt": "zero", "steps": 0},
            {"prompt": "prog", "resolution": "720p", "fps": 25, "progressive_resolution": True},
            {"prompt": "bad taylor", "steps": 6, "taylor_skip_steps": [5, 8]},
            {"prompt": "bad taylor bool", "steps": 6, "taylor_cache": True},
        ):
            assert _http_request(port, "/api/jobs", bad)[0] == 400

    # HTTP serve with --steps 6 --taylor-skip-steps 3,5 preserves [3, 5] on default requests.
    with listen("127.0.0.1", 0, tmp_path, "s5000-4x-720p", [3, 5], default_steps=6) as srv6:
        port6 = srv6.server_port
        status, health6 = _http_request(port6, "/health")
        assert status == 200
        assert health6["taylor_skip_steps"] == [3, 5]
        assert health6["default_taylor_skip_steps"] == [3, 5]
        assert _http_request(port6, "/api/jobs", {"prompt": "inherit 3,5"})[0] == 202
        _, job = srv6.jobs.take()
        assert job["infer_steps"] == 6 and job["taylor_skip_steps"] == [3, 5]
        assert _http_request(port6, "/api/jobs", {"prompt": "drop for 4", "steps": 4})[0] == 202
        _, job = srv6.jobs.take()
        assert job["infer_steps"] == 4 and job["taylor_skip_steps"] == []


def test_run_worker_wires_lora_and_fp8_missing_scale_fails(tmp_path, monkeypatch):
    import sys

    from magi2_kit.integrations.lightx2v import launch

    dense, lora_pairs, lora_path = _build_synthetic_layer2_checkpoint(tmp_path)
    (fp4_dir,) = convert(
        tmp_path, tmp_path / "variants", [Policy(FP4, rotation=128, mse_opt=True, heads=2, experts=4)]
    )
    bb_dir = overlay(fp4_dir)
    recipe_bb = json.loads((bb_dir / "manifest.json").read_text())["recipe"]

    # Missing _scale tensor for an FP8 LoRA target raises clearly.
    unit, units_bb = _units_for_layer2(bb_dir)
    broken_units = {
        unit: {
            path: [(s, d) for s, d in pairs if not s.endswith("linear_qkv.weight_scale")]
            for path, pairs in units_bb[unit].items()
        }
    }
    loader = ResidentAdapter(recipe_bb, (0, 4), "cpu", {}, lora=LoraAdapter(lora_path))
    with pytest.raises(ValueError, match="missing scale tensor"):
        list(loader.prepare(broken_units, [unit], (".router.weight",), None))

    # run_worker on native full-fp8-channel installs LoraOnlyAdapter via lora_hooks.
    class FakeModel:
        shard = SimpleNamespace(row_range=(0, 4))

    monkeypatch.setitem(
        sys.modules,
        "lightx2v.models.networks.magi2.model",
        SimpleNamespace(Magi2Model=FakeModel),
    )
    seen = []

    def fake_infer():
        adapter = FakeModel()._checkpoint_adapter()
        seen.append(adapter)
        return "ok"

    profile = {
        "backend": "cuda",
        "policy": "full-fp8-channel",
        "lora": {"path": str(lora_path), "scale": 0.5},
    }
    assert launch.run_worker(profile, {}, fake_infer) == "ok"
    assert len(seen) == 1 and isinstance(seen[0], LoraOnlyAdapter)
    assert seen[0].lora.spec.effective_scale == pytest.approx(0.125)
