"""Loaded lazily so CPU validation and packaging never require accelerator libraries."""

import triton
import triton.language as tl


@triton.jit
def butterfly(x, WIDTH: tl.constexpr, ROT: tl.constexpr):
    # Avoid the mp_31 MMA-to-blocked conversion. Joining pairs cycles the bit
    # positions once per stage and restores the original order after log2(ROT).
    for _ in tl.static_range(7 if ROT == 128 else 8):
        pairs = tl.permute(tl.reshape(x, (WIDTH // ROT, 2, ROT // 2)), (0, 2, 1))
        a, b = tl.split(pairs)
        x = tl.reshape(tl.join(a + b, a - b), (WIDTH,))
    if ROT == 128:
        return x * (1.0 / 11.313708498984761)
    else:
        return x * (1.0 / 16.0)


@triton.jit
def rotate(X, Y, ROT: tl.constexpr):
    off = tl.program_id(0).to(tl.int64) * ROT + tl.arange(0, ROT)
    x = tl.load(X + off).to(tl.float32)
    tl.store(Y + off, butterfly(x, ROT, ROT))


@triton.jit
def project(
    X,
    Q,
    S,
    Src,
    Dst,
    WIDTH: tl.constexpr,
    TILE: tl.constexpr,
    SWIGLU: tl.constexpr,
    INTERLEAVED: tl.constexpr,
    ROT: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1)
    src = r
    dst = r
    if Src is not None:
        src = tl.load(Src + r).to(tl.int64)
    if Dst is not None:
        dst = tl.load(Dst + r).to(tl.int64)
    col = group * TILE + tl.arange(0, TILE)
    if SWIGLU:
        ptr = X + src * (2 * WIDTH)
        if INTERLEAVED:
            g = tl.load(ptr + col * 2).to(tl.float32)
            u = tl.load(ptr + col * 2 + 1).to(tl.float32)
        else:
            g = tl.load(ptr + col).to(tl.float32)
            u = tl.load(ptr + WIDTH + col).to(tl.float32)
        g = tl.minimum(g, 7.0)
        u = tl.maximum(-7.0, tl.minimum(u, 7.0))
        val = g * tl.sigmoid(1.702 * g) * (u + 1.0)
    else:
        val = tl.load(X + src * WIDTH + col).to(tl.float32)
    if ROT:
        val = butterfly(val, TILE, ROT)
    peak = tl.max(tl.abs(val), 0)
    scale = tl.where(peak == 0.0, 1.0, tl.maximum(peak / 448.0, 1.1754943508222875e-38))
    tl.store(S + dst * (WIDTH // TILE) + group, scale)
    tl.store(Q + dst * WIDTH + col, tl.minimum(448.0, tl.maximum(-448.0, val / scale)))


@triton.jit
def combine(Y, Pad, Inv, Prob, Out, D: tl.constexpr, BLOCK: tl.constexpr):
    token = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for j in tl.static_range(8):
        row = tl.load(Inv + token * 8 + j).to(tl.int64)
        p = tl.load(Prob + row)
        actual = row
        if Pad is not None:
            actual = tl.load(Pad + row).to(tl.int64)
        acc += tl.load(Y + actual * D + col, mask=col < D, other=0.0).to(tl.float32) * p
    tl.store(Out + token * D + col, acc, mask=col < D)


@triton.jit
def combine_ragged(Y, Pad, Tok, Prob, Out, D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    token = tl.load(Tok + row).to(tl.int64)
    p = tl.load(Prob + row)
    actual = row
    if Pad is not None:
        actual = tl.load(Pad + row).to(tl.int64)
    a = tl.load(Y + actual * D + col, mask=col < D, other=0.0).to(tl.float32)
    tl.atomic_add(Out + token * D + col, a * p, mask=col < D, sem="relaxed")
