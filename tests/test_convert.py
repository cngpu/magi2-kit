import json

import torch
from safetensors.torch import load_file, save_file

from magi2_kit.quantize.convert import convert
from magi2_kit.quantize.policy import FULL, MIXED, QWEN, Policy

UP = "block.layers.2.mlp.moe_mlp.W_gate_up"
DOWN = UP.replace("W_gate_up", "W_down")
DENSE = "block.layers.0.attention.linear_qkv.weight"
GATE = "block.layers.2.mlp.moe_mlp.router.weight"


def example(root):
    src = root / "base"
    src.mkdir()
    t = {
        UP: torch.randn(8, 512, 256).bfloat16(),
        DOWN: torch.randn(8, 256, 256).bfloat16(),
        GATE: torch.randn(8, 256),
    }
    save_file(t, src / "model-01.safetensors")
    save_file({DENSE: torch.ones(128, 256).bfloat16()}, src / "model-02.safetensors")
    save_file({"stats": torch.ones(1)}, src / "audio_latent_stats.safetensors")
    (src / "LICENSE").write_text("sample license")
    (src / "NOTICE").write_text("sample notice")
    return t


def test_stream_and_resume(tmp_path):
    t = example(tmp_path)
    pols = [
        Policy(n)
        for n in [
            "experts-int4-g128",
            "experts-fp8-channel",
            FULL,
            "experts-fp8-block128",
            "experts-int4-hadamard-h128",
            "experts-int4-hadamard-h256",
        ]
    ]
    paths = convert(tmp_path, tmp_path / "out", pols, tile_experts=3)
    for path in paths:
        assert (path / "NOTICE").read_text() == "sample notice"
        assert (path / "audio_latent_stats.safetensors").read_bytes() == (
            tmp_path / "base" / "audio_latent_stats.safetensors"
        ).read_bytes()
        assert (path / "MODIFICATIONS.md").exists()
        meta = json.loads((path / "model.safetensors.index.json").read_text())["metadata"]
        if path.name == FULL:
            assert meta["quant_scheme"] == "fp8-triton"
        a = load_file(path / "model-01.safetensors")
        assert torch.equal(t[GATE], a[GATE])
        assert a[UP].shape[-1] == (128 if "int4" in path.name else 256)
        b = load_file(path / "model-02.safetensors")
        assert b[DENSE].dtype == (torch.float8_e4m3fn if path.name == FULL else torch.bfloat16)
    good = paths[0] / "model-01.safetensors"
    timestamp = good.stat().st_mtime_ns
    bad = paths[1] / "model-01.safetensors"
    old = bad.read_bytes()
    bad.write_bytes(b"0" * len(old))
    convert(tmp_path, tmp_path / "out", pols)
    assert good.stat().st_mtime_ns == timestamp
    assert bad.read_bytes() == old


def test_mixed_banks(tmp_path):
    t = example(tmp_path)
    path = tmp_path / "s.json"
    path.write_text('{"2:0:1":1,"2:1:2":2}')
    p = Policy(MIXED, sensitivity=path, ep=2, heads=2, experts=4, top_percent=25)
    (out,) = convert(tmp_path, tmp_path / "out", [p], tile_experts=3)
    banks = load_file(out / "model-01.safetensors")
    assert banks[UP].shape == (6, 512, 128)
    assert banks[UP + "_fp8"].shape == (2, 512, 256)
    recon = banks[UP + "_fp8"].float() * banks[UP + "_fp8_scale"]
    assert (recon - t[UP][[1, 6]]).square().mean() < 0.002


def test_qwen(tmp_path):
    x = torch.randn(12, 24).bfloat16()
    src = tmp_path / "text_encoder"
    src.mkdir()
    (src / "config.json").write_text("{}")
    save_file(
        {
            "model.language_model.layers.0.mlp.up_proj.weight": x,
            "model.language_model.embed_tokens.weight": x.clone(),
        },
        src / "model.safetensors",
    )
    (out,) = convert(tmp_path, tmp_path / "out", [Policy(QWEN)])
    assert (out / "config.json").is_file()
    t = load_file(out / "model.safetensors")
    assert t["model.language_model.embed_tokens.weight"].dtype == torch.bfloat16
    assert "model.language_model.layers.0.mlp.up_proj.weight_scale" in t
