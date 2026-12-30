import pytest
import torch

from magi2_kit.quantize.formats import quantize_tensor
from magi2_kit.quantize.hadamard import fwht


@pytest.mark.parametrize("size", [128, 256])
def test_fwht(size):
    H = fwht(torch.eye(size, dtype=torch.float64), size)
    torch.testing.assert_close(H @ H.T, torch.eye(size, dtype=H.dtype), atol=1e-14, rtol=0)
    assert H[0, 0] > 0 and H[1, 1] < 0
    x, w = torch.randn(12, 512, dtype=H.dtype), torch.randn(512, 512, dtype=H.dtype)
    torch.testing.assert_close(fwht(x, size) @ fwht(w, size).T, x @ w.T)
    with pytest.raises(ValueError):
        fwht(x, 127)


def test_int4_bytes():
    w = torch.zeros(1, 2, 256)
    w[0, 0, :4] = torch.tensor([-7.0, 7.0, -1.0, 1.0])
    w[0, 0, -1] = 14
    q, s = quantize_tensor(w, "int4_g128")
    assert q[0, 0, :2].tolist() == [0x79, 0x1F]
    assert s[0, 0].tolist() == [1.0, 2.0] and s.dtype == torch.float16
    assert (s > 0).all() and not q[0, 1].any()


@pytest.mark.parametrize("kind", ["fp8_channel", "fp8_block128"])
def test_fp8(kind):
    w = torch.zeros(2, 256, 512, dtype=torch.bfloat16)
    w[1, 0, 0] = -896
    q, s = quantize_tensor(w, kind)
    assert q.dtype == torch.float8_e4m3fn and s.dtype == torch.float32
    assert q[1, 0, 0].item() == -448 and s[1, 0, 0].item() == 2
    assert s.shape == ((2, 256, 1) if kind == "fp8_channel" else (2, 2, 4))
    assert (s > 0).all() and torch.isfinite(q.float()).all()
