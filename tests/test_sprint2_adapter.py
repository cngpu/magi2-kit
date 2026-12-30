import json
from pathlib import Path

import pytest
import torch
from test_convert import DOWN, GATE, UP, example
from test_sprint2_quant import ASYM

from magi2_kit.backends import TorchBackend
from magi2_kit.cli import main
from magi2_kit.integrations.lightx2v.adapter import (
    ResidentAdapter,
    _routed,
    logical_shapes,
)


@pytest.mark.parametrize(
    "profile,policy,sharding",
    [("s5000-8x-balanced", ASYM[1], True), ("s5000-8x-fast", "experts-fp4-e2m1-g32", False)],
)
def test_profile_roundtrip(tmp_path, capsys, profile, policy, sharding):
    example(tmp_path)
    assert main(["quantize", "--profile", profile, "--source", str(tmp_path), "--device", "cpu"]) == 0
    path = Path(capsys.readouterr().out.strip())
    state = json.loads((path / "manifest.json").read_text())
    assert path.name == policy and state["recipe"]["rotation"] == 128 and state["recipe"]["mse_opt"]
    args = ["infer", "--dry-run", "--profile", profile, "--base", str(path)]
    main(args)
    cfg = json.loads(capsys.readouterr().out)["profile"]
    assert cfg["bucket_dense"] == sharding and cfg["fused_moe"] and cfg["rotation"] == 128
    main([*args, "--no-bucket-dense", "--no-fused-moe"])
    cfg = json.loads(capsys.readouterr().out)["profile"]
    assert not cfg["bucket_dense"] and not cfg["fused_moe"]


@pytest.mark.parametrize("policy", ASYM)
def test_asym_forward_and_rotation(tmp_path, capsys, policy):
    orig = example(tmp_path)
    main(
        [
            "quantize",
            "--policy",
            policy,
            "--source",
            str(tmp_path),
            "--device",
            "cpu",
            "--mse-opt",
            "--rotation",
            "128",
        ]
    )
    base = Path(capsys.readouterr().out.strip())
    recipe = json.loads((base / "manifest.json").read_text())["recipe"]
    file = base / "model-01.safetensors"
    from safetensors.torch import load_file

    data = load_file(file)
    shapes = logical_shapes({k: tuple(v.shape) for k, v in data.items()}, recipe)
    assert shapes[UP] == orig[UP].shape and shapes[DOWN] == orig[DOWN].shape
    reg = {}
    adapter = ResidentAdapter(recipe, (0, 8), "cpu", reg)
    raw = next(
        adapter.prepare(
            {"blocks.2": {file: [(key, key) for key in data]}}, ["blocks.2"], ("router.weight",), None
        )
    )
    adapter.pack(2, raw)
    layer = next(iter(reg.values()))
    calls = []

    class Spy(TorchBackend):
        def grouped_mm(self, x, q, s, lens, kind, **kw):
            calls.append((kind, kw["rotation"]))
            return super().grouped_mm(x, q, s, lens, kind, **kw)

    x = torch.randn(6, 1, 256).bfloat16()
    out = _routed(x, orig[GATE], torch.zeros(8), layer, Spy(), True)
    assert out.shape == x.shape and torch.isfinite(out).all()
    expected = [("fp8_block128", 0), ("fp4_g32", 128)]
    assert calls == (expected if policy == ASYM[0] else expected[::-1])
