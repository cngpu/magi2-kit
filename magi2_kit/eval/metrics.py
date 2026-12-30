"""CPU comparisons of pre-recorded MAGI-2 tensors."""

import math

import torch
import torch.nn.functional as F


def check_pair(a, b):
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {tuple(a.shape)} vs {tuple(b.shape)}")
    if not a.numel() or a.is_complex() or b.is_complex():
        raise ValueError("expected nonempty real tensors")


def promote_fp8(x):
    # CPU equality, isfinite and sorting kernels may not accept FP8.
    return x.float() if x.is_floating_point() and x.element_size() == 1 else x


def _counts(x):
    return {"nan": torch.isnan(x).sum().item(), "inf": torch.isinf(x).sum().item()}


def _cosine(a, b):
    a, b = a.flatten(), b.flatten()
    x, y = torch.linalg.vector_norm(a).item(), torch.linalg.vector_norm(b).item()
    if not x or not y:
        return float(x == y)
    return (torch.dot(a, b) / x / y).clamp(-1, 1).item()


def tensor_metrics(teacher, candidate):
    check_pair(teacher, candidate)
    a, b = teacher.double(), candidate.double()
    counts = {"teacher": _counts(a), "candidate": _counts(b)}
    if any(sum(c.values()) for c in counts.values()):
        return {**counts, "rel_l2": None, "cosine": None, "max_abs_err": None, "mse": None}
    delta = a - b
    norm = torch.linalg.vector_norm(a).item()
    error = torch.linalg.vector_norm(delta).item()
    return {
        **counts,
        "rel_l2": error / norm if norm else (None if error else 0.0),
        "cosine": _cosine(a, b),
        "mse": error**2 / delta.numel(),
        "max_abs_err": delta.abs().max().item(),
    }


def router_top8_agreement(teacher, candidate):
    check_pair(teacher, candidate)
    if teacher.ndim == 0 or teacher.shape[-1] < 8:
        raise ValueError("router logits need at least 8 experts on the last axis")
    teacher, candidate = promote_fp8(teacher), promote_fp8(candidate)
    if not (torch.isfinite(teacher).all() and torch.isfinite(candidate).all()):
        return None
    a, b = [
        torch.argsort(t, dim=-1, descending=True, stable=True)[..., :8].contiguous()
        for t in (teacher, candidate)
    ]
    return (a.unsqueeze(-1) == b.unsqueeze(-2)).any(-1).double().mean().item()


def _ssim(x, y, data_range):
    radius = min(5, (min(x.shape[-2:]) - 1) // 2)
    axis = torch.arange(-radius, radius + 1, dtype=torch.float64)
    kernel = torch.softmax(-0.5 * (axis / 1.5).square(), dim=0).view(1, 1, 1, -1)

    def smooth(t):
        return F.conv2d(F.conv2d(t, kernel), kernel.transpose(-1, -2))

    mx, my = smooth(x), smooth(y)
    vx = smooth(x.square()) - mx.square()
    vy = smooth(y.square()) - my.square()
    cov = smooth(x * y) - mx * my
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    luminance = (2 * mx * my + c1) / (mx.square() + my.square() + c1)
    return (luminance * (2 * cov + c2) / (vx + vy + c2)).mean().item()


def _db(signal, error):
    if not error:
        return "+inf" if signal else None
    return 10 * (math.log10(signal) - math.log10(error)) if signal else "-inf"


def video_metrics(teacher, candidate, data_range=1.0):
    check_pair(teacher, candidate)
    if teacher.ndim != 4 or teacher.shape[1] not in (1, 3):
        raise ValueError("expected video [T,C,H,W] with 1 or 3 channels")
    if not math.isfinite(data_range) or data_range <= 0:
        raise ValueError("video range must be finite and positive")
    # Limit temporary convolution buffers even for long clips.
    size = max(1, 1_000_000 // teacher[0].numel())
    mse = ssim = 0.0
    for x, y in zip(teacher.split(size), candidate.split(size)):
        a, b = [z.double().flatten(0, 1).unsqueeze(1) for z in (x, y)]
        if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
            raise ValueError("video contains NaN or Inf")
        mse += (a - b).square().sum().item()
        ssim += _ssim(a, b, data_range) * len(x)
    return {"psnr_db": _db(data_range**2, mse / teacher.numel()), "ssim": ssim / len(teacher)}


def _mel_power(wave, rate):
    win_length, hop = round(0.025 * rate), round(0.010 * rate)
    n_fft = 1 << (win_length - 1).bit_length()
    stft = torch.stft(
        wave,
        n_fft,
        hop,
        win_length,
        torch.hann_window(win_length, dtype=wave.dtype),
        pad_mode="constant",
        return_complex=True,
    )
    hz = torch.linspace(0, rate / 2, n_fft // 2 + 1, dtype=wave.dtype)
    edges = 700 * torch.linspace(0, math.log1p(rate / 1400), 82, dtype=wave.dtype).expm1()
    slopes = (hz - edges[:-1, None]) / edges.diff()[:, None]
    filters = torch.minimum(slopes[:-1], 1 - slopes[1:]).clamp_min(0)
    return filters @ stft.abs().square()


def audio_metrics(teacher, candidate, sample_rate):
    check_pair(teacher, candidate)
    if teacher.ndim not in (1, 2):
        raise ValueError("expected audio [samples] or [channels,samples]")
    if not 1000 <= sample_rate <= 384000:
        raise ValueError("sample rate must be between 1000 and 384000 Hz")
    a, b = teacher.double(), candidate.double()
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        raise ValueError("audio contains NaN or Inf")
    x, y = _mel_power(a, sample_rate), _mel_power(b, sample_rate)
    return {
        "mel_cosine": _cosine(x, y),
        "mel_l1": (x - y).abs().mean().item(),
        "snr_db": _db(a.square().sum().item(), (a - b).square().sum().item()),
    }
