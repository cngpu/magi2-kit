import json

import pytest
import torch
from safetensors.torch import load_file
from test_convert import DOWN, UP, example

from magi2_kit.backends.base import dequantize_weights
from magi2_kit.cli import main
from magi2_kit.quantize.formats import dequantize_fp4, quantize_fp4, quantize_tensor
from magi2_kit.quantize.hadamard import fwht
from magi2_kit.quantize.policy import Policy

ASYM = ("experts-asym-w13-fp8-w2-fp4", "experts-asym-w13-fp4-w2-fp8")


def test_exact_int4_mse_grid():
    x = torch.randn(3, 7, 512, generator=torch.Generator().manual_seed(24))
    x[0, 0] = 0
    g = x.unflatten(-1, (-1, 128))
    peak = g.abs().amax(-1, keepdim=True)
    errors = []
    for alpha in (1.0, 0.92, 0.85, 0.78, 0.72, 0.66):
        s = (peak * alpha / 7).half().clamp_min(2**-24)
        errors.append((((g / s).round().clamp(-7, 7) * s - g) ** 2).sum(-1))
    q, s = quantize_tensor(x, "int4_g128", mse_opt=True)
    y = dequantize_weights(q, s, "int4_g128")
    torch.testing.assert_close(
        (y - x).unflatten(-1, (-1, 128)).square().sum(-1), torch.stack(errors).amin(0)
    )
    assert torch.stack(errors).amin(0).sum() < errors[0].sum()


def test_fp4_mse_independent_joint_search():
    x = torch.randn(3, 5, 512, generator=torch.Generator().manual_seed(13))
    x[0, 0] = 0
    x[0, 1, ::64] *= 32
    g = x.abs().unflatten(-1, (-1, 32))
    peak = g.amax(-1)
    losses = []
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    for alpha in (1.0, 0.92, 0.84, 0.76):
        c = (peak.amax(-1, keepdim=True) / 6 * alpha).clamp_min(1e-20)
        e = (peak / 6 / c).log2().ceil().clamp_min(-126)
        errors = []
        for shift in [0, -1]:
            scales = c * (e + shift).exp2()
            diff = g[..., None] - scales[..., None, None] * levels
            errors.append(diff.square().amin(-1).sum(-1))
        losses.append(torch.minimum(*errors).sum(-1))
    pack = quantize_fp4(x, mse_opt=True)
    y = dequantize_fp4(*pack)
    torch.testing.assert_close(
        (x - y).square().sum(-1), torch.stack(losses).amin(0), atol=1e-5, rtol=1e-5
    )
    assert (x - y).norm() < (x - dequantize_fp4(*quantize_fp4(x))).norm()


@pytest.mark.parametrize("policy", ASYM)
@pytest.mark.parametrize("rotation", [0, 128, 256])
def test_asymmetric_streaming(tmp_path, policy, rotation):
    original = example(tmp_path)
    args = ["quantize", "--source", str(tmp_path), "--policy", policy, "--mse-opt", "--device", "cpu"]
    if rotation:
        args += ["--rotation", str(rotation)]
    assert main(args) == 0
    root = tmp_path / "variants" / policy
    recipe = json.loads((root / "manifest.json").read_text())["recipe"]
    assert recipe["mse_opt"] and recipe["rotation"] == rotation
    data = load_file(root / "model-01.safetensors")
    for key, fp4 in ((UP, policy == ASYM[1]), (DOWN, policy == ASYM[0])):
        q, s = data[key], data[key + "_scale"]
        if fp4:
            y = dequantize_fp4(q, s, data[key + "_channel_scale"])
            if rotation:
                y = fwht(y, rotation)
            assert (y - original[key]).norm() / original[key].float().norm() < 0.15
        else:
            assert torch.equal(q.float(), quantize_tensor(original[key], "fp8_block128")[0].float())
    with pytest.raises(ValueError, match="recipe"):
        main([a for a in args if a != "--mse-opt"])


def test_device_resolution(monkeypatch):
    from magi2_kit.quantize.convert import resolve_device

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch, "musa", None, raising=False)
    assert str(resolve_device("auto")) == "cpu"
    with pytest.raises(RuntimeError, match="cuda"):
        resolve_device("cuda")
    with pytest.raises(ValueError):
        resolve_device("tpu")
    assert Policy("experts-int4-g128", mse_opt=True).metadata()["mse_opt"]
