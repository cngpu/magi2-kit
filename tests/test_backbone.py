import errno
import json
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from test_convert import DENSE, DOWN, GATE, UP

from magi2_kit.checkpoint.manifest import verify_directory
from magi2_kit.cli import main
from magi2_kit.formats import BACKBONE, FP4
from magi2_kit.integrations.lightx2v.adapter import fp8_backbone
from magi2_kit.quantize.convert import convert
from magi2_kit.quantize.overlay import overlay
from magi2_kit.quantize.policy import Policy


def _input(root):
    dense = {
        f"block.layers.2.mlp.{key}.weight": torch.randn(32, 128).bfloat16()
        for key in (
            "split_linear",
            "merge_linear",
            "shared_gate_up_proj",
            "shared_down_proj",
            "modality_gate_up_proj",
            "modality_down_proj",
            "gate_up_proj",
            "down_proj",
        )
    }
    dense[DENSE] = torch.randn(32, 128).bfloat16()
    dense[DENSE.replace("linear_qkv", "linear_proj")] = torch.randn(32, 128).bfloat16()
    fp32 = {
        k: torch.randn(8, 128)
        for k in (
            GATE,
            GATE.replace("router.weight", "router.expert_bias"),
            DENSE.replace("linear_qkv", "linear_g"),
            "block.layers.0.attention.pre_norm.weight",
            "block.layers.0.mhc_attn.weight",
            "block.layers.2.attention.sinks",
            "pre_adapter.proj.weight",
            "post_adapter.proj.weight",
        )
    }
    save_file(
        {UP: torch.randn(8, 256, 128).bfloat16(), DENSE: dense[DENSE], **fp32},
        root / "model-a.safetensors",
    )
    save_file({DOWN: torch.randn(8, 128, 128).bfloat16()}, root / "model-b.safetensors")
    save_file({k: v for k, v in dense.items() if k != DENSE}, root / "model-c.safetensors")
    return dense, fp32


def _indexed(root):
    data = json.loads((root / "model.safetensors.index.json").read_text())
    assert data["metadata"]["quant_scheme"] == "fp8-triton"
    values = {}
    for k, file in data["weight_map"].items():
        with safe_open(root / file, framework="pt") as f:
            values[k] = f.get_tensor(k)
    assert data["metadata"]["total_size"] == sum(x.nbytes for x in values.values())
    return values


def test_incremental_matches_one_pass(tmp_path, monkeypatch, capsys):
    from magi2_kit.checkpoint import reader
    from magi2_kit.quantize import convert as cv

    dense, fp32 = _input(tmp_path)
    src, baseline = convert(
        tmp_path, tmp_path / "a", [Policy(FP4, rotation=128, mse_opt=True), Policy(BACKBONE)]
    )
    direct = _indexed(baseline)
    for key, x in fp32.items():
        assert torch.equal(direct[key], x) and key + "_scale" not in direct
    for key, x in dense.items():
        scale = direct[key + "_scale"]
        assert scale.shape == (len(x), 1) and scale.dtype == torch.float32
        assert direct[key].dtype == torch.float8_e4m3fn
        assert ((direct[key].float() * scale - x.float()) ** 2).mean() < 0.003
    calls = []
    original = reader.iter_tiles

    def tiles(*a, **kw):
        for key, start, t in original(*a, **kw):
            assert key in dense
            calls.append(key)
            yield key, start, t

    monkeypatch.setattr(reader, "iter_tiles", tiles)
    monkeypatch.setattr(cv, "quantize_fp4", lambda *a, **kw: pytest.fail("expert requantized"))
    args = [
        "quantize",
        "--from-variant",
        str(src),
        "--policy",
        BACKBONE,
        "--output",
        str(tmp_path / "b"),
        "--device",
        "cpu",
    ]
    assert main(args) == 0
    out = Path(capsys.readouterr().out.strip())
    assert set(calls) == set(dense)
    assert verify_directory(out, full=True)["recipe"] == verify_directory(baseline)["recipe"]
    assert (out / "model-a.safetensors").samefile(src / "model-a.safetensors")
    assert (out / "model-b.safetensors").samefile(src / "model-b.safetensors")
    assert not (out / "model-c.safetensors").exists()
    result = _indexed(out)
    assert result.keys() == direct.keys()
    for key in result:
        assert torch.equal(result[key].view(torch.uint8), direct[key].view(torch.uint8))
    calls.clear()
    assert main(args) == 0 and not calls
    capsys.readouterr()
    assert main(["infer", "--profile", "s5000-4x-compact", "--base", str(out), "--dry-run"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["config"]["dit_quant_scheme"] == "fp8-triton" and info["config"]["dit_quantized"]
    assert info["profile"]["dense"] == "fp8" and info["profile"]["fused_moe"]
    assert not info["profile"]["bucket_dense"] and not info["config"]["cpu_offload"]
    with pytest.raises(ValueError, match="rotation"):
        overlay(src, rotation=256)
    with pytest.raises(ValueError, match="uniform"):
        overlay(out, tmp_path / "new")
    (out / "backbone-00000.safetensors").write_bytes(b"corrupt")
    assert main(args) == 0 and calls == [DENSE]
    verify_directory(out, full=True)


def test_cross_fs_and_reuse_rotation(tmp_path, monkeypatch):
    _input(tmp_path)
    (src,) = convert(tmp_path, tmp_path / "a", [Policy(FP4)])

    def link(*a):
        raise OSError(errno.EXDEV, "cross device")

    monkeypatch.setattr("os.link", link)
    out = overlay(src, verify=True)
    r = verify_directory(out, full=True)["recipe"]
    assert r["rotation"] == 0 and not r.get("mse_opt")
    assert not (out / "model-b.safetensors").samefile(src / "model-b.safetensors")
    with pytest.raises(ValueError, match="rotation"):
        overlay(src, mse_opt=True)


def test_moe_fp8_switch_scope():
    class MoE:
        def __init__(self, prefix, *, create_cuda_buffer=False, fp8=False, online_quantization=False):
            self.fp8 = fp8
            self.has_scales = fp8 or online_quantization

    original = MoE.__init__
    with fp8_backbone(MoE):
        obj = MoE("blocks.2", fp8=True)
        assert obj.fp8 and not obj.has_scales
        with pytest.raises(ValueError):
            MoE("blocks.2")
    assert MoE.__init__ is original and MoE("blocks.2", fp8=True).has_scales


def test_incremental_reader_separates_routed_banks_and_fp8(tmp_path):
    from test_convert import example

    from magi2_kit.integrations.lightx2v.adapter import ResidentAdapter

    raw = example(tmp_path)
    split = DENSE.replace("0.attention.linear_qkv", "2.mlp.split_linear")
    save_file(
        {split: torch.randn(128, 256).bfloat16(), "block.layers.2.attention.sinks": torch.randn(64)},
        tmp_path / "base" / "model-03.safetensors",
    )
    (parent,) = convert(tmp_path, tmp_path / "variants", [Policy(FP4, rotation=128, mse_opt=True)])
    path = overlay(parent)
    assert not (path / "model-03.safetensors").exists()
    recipe = verify_directory(path, full=True)["recipe"]
    unit = "blocks.2"
    units = {unit: {}}
    for key, name in json.loads((path / "model.safetensors.index.json").read_text())[
        "weight_map"
    ].items():
        if key.startswith("block.layers.2."):
            units[unit].setdefault(path / name, []).append((key, key))
    registry = {}
    loader = ResidentAdapter(recipe, (2, 4), "cpu", registry)
    tensors = next(loader.prepare(units, [unit], (".router.weight",), None))
    assert tensors[split].dtype == torch.float8_e4m3fn
    assert tensors[split + "_scale"].shape == (128, 1)
    assert torch.equal(tensors[GATE], raw[GATE][2:4])
    assert all("W_gate_up" not in k and "W_down" not in k for k in tensors)
    packed = loader.pack(2, tensors)
    bank = registry[packed["blocks.2.mlp.moe_mlp.experts.w13_weight"].data_ptr()].banks[0]
    assert bank.up_kind == bank.down_kind == "fp4_g32"
    assert bank.up.shape == (2, 512, 128)
    assert bank.up_scale[0].dtype == torch.uint8 and bank.up_scale[1].dtype == torch.float32
