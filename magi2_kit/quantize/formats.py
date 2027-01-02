"""Storage primitives. Scales are multiplicative dequantization factors."""

import torch

INT4_ALPHAS = (1.0, 0.92, 0.85, 0.78, 0.72, 0.66)
FP4_ALPHAS = (1.0, 0.92, 0.84, 0.76)


def _int4_scale(groups, peak, mse_opt):
    best_error = None
    for alpha in INT4_ALPHAS if mse_opt else (1.0,):
        scale = torch.where(peak == 0, 1.0, (peak * alpha / 7).clamp_min(2**-24)).half()
        if best_error is None and not torch.isfinite(scale).all():
            raise ValueError("FP16 scale overflow")
        if not mse_opt:
            return scale
        error = (
            (groups / scale)
            .round_()
            .clamp_(-7, 7)
            .mul_(scale)
            .sub_(groups)
            .square_()
            .sum(-1, keepdim=True)
        )
        if best_error is None:
            best_error, best_scale = error, scale
        else:
            best_scale = torch.where(error < best_error, scale, best_scale)
            best_error = torch.minimum(best_error, error)
    return best_scale


def quantize_tensor(x, kind, *, mse_opt=False):
    if x.ndim not in (2, 3) or not x.is_floating_point():
        raise ValueError("expected [N,K] or [E,N,K] floating weights")
    x = x.float()
    if kind == "fp8_channel":
        groups, dims = x, (-1,)
    elif kind == "fp8_block128":
        n, k = x.shape[-2:]
        if n % 128 or k % 128:
            raise ValueError("block128 needs N,K divisible by 128")
        groups = x.reshape(*x.shape[:-2], n // 128, 128, k // 128, 128)
        dims = (-3, -1)
    elif kind == "int4_g128":
        if x.shape[-1] % 128:
            raise ValueError("group128 needs K divisible by 128")
        groups = x.unflatten(-1, (-1, 128))
        dims = (-1,)
    else:
        raise ValueError(f"unknown format {kind}")
    peak = groups.abs().amax(dims, keepdim=True)
    if not torch.isfinite(peak).all():
        raise ValueError("non-finite weight")
    if kind == "int4_g128":
        scale = _int4_scale(groups, peak, mse_opt)
        codes = (groups / scale).round_().clamp_(-7, 7).to(torch.int8).view(torch.uint8).reshape_as(x)
        return (codes[..., ::2] & 15) | (codes[..., 1::2] << 4), scale.squeeze(-1)
    scale = torch.where(peak == 0, 1.0, (peak / 448).clamp_min(torch.finfo(torch.float32).tiny))
    q = (groups / scale).clamp_(-448, 448).to(torch.float8_e4m3fn).reshape_as(x)
    if kind == "fp8_block128":
        scale = scale.squeeze(-1).squeeze(-2)
    return q, scale


def quantize_fp8_channel(x):
    """Per-output-channel FP8 E4M3FN quantization with FP32 multiplicative scales."""
    return quantize_tensor(x, "fp8_channel")


def _fp4_loss(magnitude, channel, exponent):
    scale = channel.unsqueeze(-1) * torch.exp2(exponent)
    norm = magnitude / scale.unsqueeze(-1)
    # E2M1 spacing is 0.5, 1 and 2 on the three intervals. Round ties to even.
    step = torch.where(norm <= 2, 0.5, torch.where(norm <= 4, 1.0, 2.0))
    residual = norm.div_(step).round_().mul_(step).clamp_max_(6).mul_(scale.unsqueeze(-1))
    return residual.sub_(magnitude).square_().sum(-1)


def _fp4_scales(groups, peak, mse_opt):
    maximum = peak.amax(-1)
    base = torch.where(maximum == 0, 1.0, (maximum / 6).clamp_min(torch.finfo(torch.float32).tiny))
    magnitude = groups.abs() if mse_opt else None
    best_error = None
    for alpha in FP4_ALPHAS if mse_opt else (1.0,):
        channel = base * alpha
        ratio = peak / 6 / channel.unsqueeze(-1)
        upper = torch.where(peak == 0, 0, torch.log2(ratio).ceil().clamp(-126, 1))
        if not mse_opt:
            return channel, upper
        lower = (upper - 1).clamp_min_(-126)
        high = _fp4_loss(magnitude, channel, upper)
        low = _fp4_loss(magnitude, channel, lower)
        exponent = torch.where(low < high, lower, upper)
        loss = torch.minimum(high, low).sum(-1)
        if best_error is None:
            best_error, best_exp, best_channel = loss, exponent, channel
        else:
            take = loss < best_error
            best_exp = torch.where(take.unsqueeze(-1), exponent, best_exp)
            best_channel = torch.where(take, channel, best_channel)
            best_error = torch.minimum(best_error, loss)
    return best_channel, best_exp


def quantize_fp4(x, *, mse_opt=False):
    """E2M1, low nibble first, with independent E8M0 groups and an FP32 channel factor."""
    if x.shape[-1] % 32:
        raise ValueError("FP4 needs K divisible by 32")
    groups = x.float().unflatten(-1, (-1, 32))
    peak = groups.abs().amax(-1)
    if not torch.isfinite(peak).all():
        raise ValueError("non-finite FP4 weight")
    channel, exponent = _fp4_scales(groups, peak, mse_opt)
    norm = groups / (channel.unsqueeze(-1) * torch.exp2(exponent)).unsqueeze(-1)
    a = norm.abs().clamp_max_(6)
    codes = torch.where(
        a <= 2, (a * 2).round_(), torch.where(a <= 4, a.round() + 2, (a * 0.5).round_() + 4)
    )
    codes = (codes.byte() | ((norm < 0).byte() << 3)).reshape_as(x)
    packed = codes[..., ::2] | (codes[..., 1::2] << 4)
    return packed.view(torch.int8), (exponent + 127).to(torch.uint8), channel


def dequantize_fp4(q, scale, channel):
    raw = q.view(torch.uint8)
    codes = torch.stack((raw & 15, raw >> 4), dim=-1).flatten(-2)
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=q.device)
    y = levels[(codes & 7).long()] * torch.where(codes >= 8, -1.0, 1.0)
    factor = torch.exp2(scale.float() - 127) * channel.unsqueeze(-1)
    return (y.unflatten(-1, (-1, 32)) * factor.unsqueeze(-1)).flatten(-2)
