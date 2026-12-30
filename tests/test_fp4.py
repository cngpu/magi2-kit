import torch
from safetensors.torch import load_file
from test_convert import UP, example

from magi2_kit.quantize.convert import convert
from magi2_kit.quantize.formats import dequantize_fp4, quantize_fp4
from magi2_kit.quantize.policy import Policy


def test_fp4_nibbles_and_exponents():
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    w = torch.zeros(1, 2, 64)
    w[0, 0, :8] = levels
    w[0, 0, 32:40] = -levels / 4
    q, s, c = quantize_fp4(w)
    assert q.dtype == torch.int8 and s.dtype == torch.uint8 and c.dtype == torch.float32
    assert q[0, 0, :4].tolist() == [16, 50, 84, 118]
    assert q[0, 0, 17:20].tolist() == [-70, -36, -2]
    assert s[0, 0].tolist() == [127, 125] and c[0, 0] == 1
    torch.testing.assert_close(dequantize_fp4(q, s, c), w)


def test_fp4_conversion(tmp_path):
    original = example(tmp_path)
    (out,) = convert(tmp_path, tmp_path / "out", [Policy("experts-fp4-e2m1-g32", rotation=256)])
    t = load_file(out / "model-01.safetensors")
    from magi2_kit.quantize.hadamard import fwht

    w = fwht(dequantize_fp4(t[UP], t[UP + "_scale"], t[UP + "_channel_scale"]), 256)
    assert (w - original[UP]).square().mean() < 0.02


def test_fp4_grouped_ref():
    from magi2_kit.backends import TorchBackend

    torch.manual_seed(42)
    w = torch.randn(3, 512, 2048).bfloat16()
    x = torch.randn(7, 2048).bfloat16()
    q, s, c = quantize_fp4(w)
    y = TorchBackend().grouped_mm(x, q, (s, c), torch.tensor([3, 0, 4]), "fp4_g32", a8=True)
    ref = torch.cat([x[:3].float() @ w[0].float().T, x[3:].float() @ w[2].float().T])
    assert torch.nn.functional.cosine_similarity(y.float(), ref).min() > 0.98
