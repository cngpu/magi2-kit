"""Normalized Sylvester transform on independent, contiguous K groups."""

import math

import torch


def fwht(x: torch.Tensor, size: int) -> torch.Tensor:
    if size < 1 or size & (size - 1) or x.shape[-1] % size or not x.is_floating_point():
        raise ValueError("FWHT requires floating data and a power of two dividing K")
    y = x if x.dtype == torch.float64 else x.float()
    stride = 1
    while stride < size:
        a, b = y.reshape(-1, 2, stride).unbind(1)
        y = torch.stack((a + b, a - b), dim=1)
        stride *= 2
    return (y.reshape_as(x) * (1 / math.sqrt(size))).to(x.dtype)
