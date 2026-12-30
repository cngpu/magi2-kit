"""JIT entry points loaded only on the Triton path."""

import triton
import triton.language as tl


@triton.jit
def _mp31_grouped_w4a16_kernel(
    x_ptr,
    q_ptr,
    scale_ptr,
    out_ptr,
    starts_ptr,
    counts_ptr,
    num_experts,
    n_dim,
    k_groups,
    stride_xm,
    stride_xk,
    stride_qe,
    stride_qn,
    stride_qk,
    stride_se,
    stride_sn,
    stride_sk,
    stride_om,
    stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HALF_GROUP: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n_tiles = tl.cdiv(n_dim, BLOCK_N)
    tile_id = pid
    tile_offset = 0

    for e in range(0, num_experts):
        start_e = tl.load(starts_ptr + e)
        count_e = tl.load(counts_ptr + e)
        num_m_tiles = tl.cdiv(count_e, BLOCK_M)
        tiles_e = num_m_tiles * num_n_tiles

        while tile_id < tile_offset + tiles_e:
            local_tile = tile_id - tile_offset
            m_tile = local_tile // num_n_tiles
            n_tile = local_tile % num_n_tiles

            m_rel = m_tile * BLOCK_M + tl.arange(0, BLOCK_M)
            m_mask = m_rel < count_e
            m_offs = start_e + m_rel

            n_offs = n_tile * BLOCK_N + tl.arange(0, BLOCK_N)
            n_mask = n_offs < n_dim

            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

            for kg in range(0, k_groups):
                kp_offs = kg * HALF_GROUP + tl.arange(0, HALF_GROUP)
                k_even = kp_offs * 2
                k_odd = k_even + 1

                # Load packed uint8 weights directly transposed as [HALF_GROUP, BLOCK_N].
                q_ptrs = (
                    q_ptr + e * stride_qe + n_offs[None, :] * stride_qn + kp_offs[:, None] * stride_qk
                )
                packed = tl.load(q_ptrs, mask=n_mask[None, :], other=0)

                # Unpack signed 2's complement int4 (even K low nibble, odd K high nibble).
                lo = (packed & 0x0F).to(tl.int8)
                lo = lo - ((lo & 8) << 1)
                hi = ((packed >> 4) & 0x0F).to(tl.int8)
                hi = hi - ((hi & 8) << 1)

                a_even = tl.load(
                    x_ptr + m_offs[:, None] * stride_xm + k_even[None, :] * stride_xk,
                    mask=m_mask[:, None],
                    other=0.0,
                )
                a_odd = tl.load(
                    x_ptr + m_offs[:, None] * stride_xm + k_odd[None, :] * stride_xk,
                    mask=m_mask[:, None],
                    other=0.0,
                )

                tile_acc = tl.dot(a_even, lo.to(a_even.dtype), out_dtype=tl.float32)
                tile_acc = tl.dot(a_odd, hi.to(a_odd.dtype), acc=tile_acc, out_dtype=tl.float32)

                w_scale = tl.load(
                    scale_ptr + e * stride_se + n_offs * stride_sn + kg * stride_sk,
                    mask=n_mask,
                    other=0.0,
                ).to(tl.float32)
                acc += tile_acc * w_scale[None, :]

            out_ptrs = out_ptr + m_offs[:, None] * stride_om + n_offs[None, :] * stride_on
            tl.store(
                out_ptrs,
                acc.to(out_ptr.dtype.element_ty),
                mask=m_mask[:, None] & n_mask[None, :],
            )
            tile_id += NUM_PROGRAMS

        tile_offset += tiles_e


@triton.jit
def _mp31_grouped_w4a8_kernel(
    xq_ptr,
    ascale_ptr,
    q_ptr,
    wscale_ptr,
    out_ptr,
    starts_ptr,
    counts_ptr,
    num_experts,
    n_dim,
    k_groups,
    stride_xm,
    stride_xk,
    stride_asm,
    stride_ask,
    stride_qe,
    stride_qn,
    stride_qk,
    stride_se,
    stride_sn,
    stride_sk,
    stride_om,
    stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HALF_GROUP: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n_tiles = tl.cdiv(n_dim, BLOCK_N)
    tile_id = pid
    tile_offset = 0

    for e in range(0, num_experts):
        start_e = tl.load(starts_ptr + e)
        count_e = tl.load(counts_ptr + e)
        num_m_tiles = tl.cdiv(count_e, BLOCK_M)
        tiles_e = num_m_tiles * num_n_tiles

        while tile_id < tile_offset + tiles_e:
            local_tile = tile_id - tile_offset
            m_tile = local_tile // num_n_tiles
            n_tile = local_tile % num_n_tiles

            m_rel = m_tile * BLOCK_M + tl.arange(0, BLOCK_M)
            m_mask = m_rel < count_e
            m_offs = start_e + m_rel

            n_offs = n_tile * BLOCK_N + tl.arange(0, BLOCK_N)
            n_mask = n_offs < n_dim

            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

            for kg in range(0, k_groups):
                kp_offs = kg * HALF_GROUP + tl.arange(0, HALF_GROUP)
                k_even = kp_offs * 2
                k_odd = k_even + 1

                q_ptrs = (
                    q_ptr + e * stride_qe + n_offs[None, :] * stride_qn + kp_offs[:, None] * stride_qk
                )
                packed = tl.load(q_ptrs, mask=n_mask[None, :], other=0)

                # Every signed int4 value in [-8, 7] is exact in FP8 E4M3FN.
                lo = (packed & 0x0F).to(tl.int8)
                lo = (lo - ((lo & 8) << 1)).to(tl.float8e4nv)
                hi = ((packed >> 4) & 0x0F).to(tl.int8)
                hi = (hi - ((hi & 8) << 1)).to(tl.float8e4nv)

                a_even = tl.load(
                    xq_ptr + m_offs[:, None] * stride_xm + k_even[None, :] * stride_xk,
                    mask=m_mask[:, None],
                    other=0.0,
                )
                a_odd = tl.load(
                    xq_ptr + m_offs[:, None] * stride_xm + k_odd[None, :] * stride_xk,
                    mask=m_mask[:, None],
                    other=0.0,
                )

                tile_acc = tl.dot(a_even, lo, out_dtype=tl.float32)
                tile_acc = tl.dot(a_odd, hi, acc=tile_acc, out_dtype=tl.float32)

                a_s = tl.load(
                    ascale_ptr + m_offs * stride_asm + kg * stride_ask,
                    mask=m_mask,
                    other=0.0,
                )
                w_s = tl.load(
                    wscale_ptr + e * stride_se + n_offs * stride_sn + kg * stride_sk,
                    mask=n_mask,
                    other=0.0,
                ).to(tl.float32)
                acc += tile_acc * (a_s[:, None] * w_s[None, :])

            out_ptrs = out_ptr + m_offs[:, None] * stride_om + n_offs[None, :] * stride_on
            tl.store(
                out_ptrs,
                acc.to(out_ptr.dtype.element_ty),
                mask=m_mask[:, None] & n_mask[None, :],
            )
            tile_id += NUM_PROGRAMS

        tile_offset += tiles_e
