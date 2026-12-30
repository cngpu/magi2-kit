#include <musa_runtime.h>
#include <musa_bf16.h>
#include <musa_fp8.h>
#include <stdint.h>
#include <math.h>

// ============================================================================
// Helper: In-register + warp-shuffle Sylvester FWHT-128 / FWHT-256 on 8 floats
// ============================================================================
template <int ROT_SIZE>
__device__ __forceinline__ void warp_fwht8(float v[8], int lane) {
    if constexpr (ROT_SIZE == 128 || ROT_SIZE == 256) {
        #pragma unroll
        for (int i = 0; i < 8; i += 2) {
            float a = v[i], b = v[i+1]; v[i] = a + b; v[i+1] = a - b;
        }
        #pragma unroll
        for (int i = 0; i < 8; i += 4) {
            float a0 = v[i], b0 = v[i+2]; v[i] = a0 + b0; v[i+2] = a0 - b0;
            float a1 = v[i+1], b1 = v[i+3]; v[i+1] = a1 + b1; v[i+3] = a1 - b1;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float a = v[i], b = v[i+4]; v[i] = a + b; v[i+4] = a - b;
        }
        constexpr int max_mask = (ROT_SIZE == 256) ? 16 : 8;
        #pragma unroll
        for (int mask = 1; mask <= max_mask; mask <<= 1) {
            bool is_upper = (lane & mask) != 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float other = __shfl_xor_sync(0xffffffffu, v[i], mask);
                v[i] = is_upper ? (other - v[i]) : (v[i] + other);
            }
        }
        constexpr float inv_s = (ROT_SIZE == 256) ? 0.0625f : 0.08838834764831845f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] *= inv_s;
    }
}

// ============================================================================
// Kernel 1: Fused Gather + [Optional FWHT-128/256] + [Optional Pad] + FP8 Quant
// For MAGI-2 W13 input: D = 512 (2 warps x 32 lanes x 8 floats = 512, 64 threads/CTA, 4 rows/CTA -> 256 threads/CTA!)
// ============================================================================
template <int ROT_SIZE, bool BLOCK128_SCALE, bool USE_PAD_DST>
__global__ void fused_gather_fp8_d512_kernel(
    const __mt_bfloat16* __restrict__ x_src,   // [N_tok, 512]
    const int64_t* __restrict__ sorted_tok,    // [N_rows]
    const int64_t* __restrict__ pad_dst,       // [N_rows] (only if USE_PAD_DST)
    uint8_t* __restrict__ out_q,               // [M_out, 512] fp8
    float* __restrict__ out_sc,                // [M_out] or [M_out, 4]
    int64_t n_rows
) {
    // 4 rows per CTA, 64 threads (2 warps) per row -> 256 threads/CTA!
    int row_in_cta = threadIdx.x >> 6;   // 0..3
    int local_tid  = threadIdx.x & 63;   // 0..63
    int warp_in_row = local_tid >> 5;    // 0..1
    int lane       = local_tid & 31;     // 0..31

    int64_t row = (int64_t)blockIdx.x * 4 + row_in_cta;
    if (row >= n_rows) return;

    int64_t src_tok = sorted_tok[row];
    int64_t dst_row = USE_PAD_DST ? pad_dst[row] : row;
    int col_base = (warp_in_row << 8) + (lane << 3); // 0..504 step 8

    uint4 raw = *reinterpret_cast<const uint4*>(x_src + src_tok * 512 + col_base);
    const __mt_bfloat16* bf = reinterpret_cast<const __mt_bfloat16*>(&raw);

    float v[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = __bfloat162float(bf[i]);

    warp_fwht8<ROT_SIZE>(v, lane);

    float local_max = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) local_max = fmaxf(local_max, fabsf(v[i]));

    float scale;
    if constexpr (BLOCK128_SCALE) {
        #pragma unroll
        for (int mask = 8; mask >= 1; mask >>= 1)
            local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, mask));
        scale = fmaxf(local_max * (1.0f / 448.0f), 1e-12f);
        if ((lane & 15) == 0) {
            int g_id = (warp_in_row << 1) + (lane >> 4);
            out_sc[dst_row * 4 + g_id] = scale;
        }
    } else {
        #pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1)
            local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, mask));
        __shared__ float smem[4][2];
        if (lane == 0) smem[row_in_cta][warp_in_row] = local_max;
        __syncthreads();
        float rmax = fmaxf(smem[row_in_cta][0], smem[row_in_cta][1]);
        scale = fmaxf(rmax * (1.0f / 448.0f), 1e-12f);
        if (local_tid == 0) out_sc[dst_row] = scale;
    }

    float inv_sc = 1.0f / scale;
    uint32_t p0 = 0, p1 = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float qf = fminf(fmaxf(v[i] * inv_sc, -448.0f), 448.0f);
        __mt_fp8_e4m3 q8(qf);
        p0 |= ((uint32_t)q8.__x) << (8 * i);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float qf = fminf(fmaxf(v[i+4] * inv_sc, -448.0f), 448.0f);
        __mt_fp8_e4m3 q8(qf);
        p1 |= ((uint32_t)q8.__x) << (8 * i);
    }
    *reinterpret_cast<uint2*>(out_q + dst_row * 512 + col_base) = uint2{p0, p1};
}

// ============================================================================
// Kernel 2: Fused SwiGLU7 + [Optional FWHT-128/256] + FP8 Quant (H=2048)
// ============================================================================
template <int ROT_SIZE, bool BLOCK128_SCALE>
__global__ void fused_swiglu7_fwht_fp8_h2048_kernel(
    const __mt_bfloat16* __restrict__ gu,
    uint8_t* __restrict__ out_q,
    float* __restrict__ out_sc,
    int64_t n_rows
) {
    int64_t row = (int64_t)blockIdx.x;
    if (row >= n_rows) return;

    int tid = threadIdx.x;        // 0..255
    int warp_id = tid >> 5;       // 0..7
    int lane = tid & 31;          // 0..31
    int col_base = (warp_id << 8) + (lane << 3);

    const __mt_bfloat16* row_g = gu + row * 4096 + col_base;
    const __mt_bfloat16* row_u = row_g + 2048;

    uint4 g_raw = *reinterpret_cast<const uint4*>(row_g);
    uint4 u_raw = *reinterpret_cast<const uint4*>(row_u);
    const __mt_bfloat16* g_bf = reinterpret_cast<const __mt_bfloat16*>(&g_raw);
    const __mt_bfloat16* u_bf = reinterpret_cast<const __mt_bfloat16*>(&u_raw);

    float v[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float gf = __bfloat162float(g_bf[i]);
        float uf = __bfloat162float(u_bf[i]);
        gf = gf > 7.0f ? 7.0f : gf;
        uf = uf > 7.0f ? 7.0f : (uf < -7.0f ? -7.0f : uf);
        float sig = 1.0f / (1.0f + __expf(-1.702f * gf));
        v[i] = gf * sig * (uf + 1.0f);
    }

    warp_fwht8<ROT_SIZE>(v, lane);

    float local_max = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) local_max = fmaxf(local_max, fabsf(v[i]));

    float scale;
    if constexpr (BLOCK128_SCALE) {
        #pragma unroll
        for (int mask = 8; mask >= 1; mask >>= 1)
            local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, mask));
        scale = fmaxf(local_max * (1.0f / 448.0f), 1e-12f);
        if ((lane & 15) == 0) out_sc[row * 16 + (warp_id << 1) + (lane >> 4)] = scale;
    } else {
        #pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1)
            local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, mask));
        __shared__ float smem_max[8];
        if (lane == 0) smem_max[warp_id] = local_max;
        __syncthreads();
        if (warp_id == 0) {
            float val = (lane < 8) ? smem_max[lane] : 0.0f;
            #pragma unroll
            for (int mask = 4; mask >= 1; mask >>= 1)
                val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, mask));
            if (lane == 0) smem_max[0] = val;
        }
        __syncthreads();
        scale = fmaxf(smem_max[0] * (1.0f / 448.0f), 1e-12f);
        if (tid == 0) out_sc[row] = scale;
    }

    float inv_sc = 1.0f / scale;
    uint32_t p0 = 0, p1 = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float qf = fminf(fmaxf(v[i] * inv_sc, -448.0f), 448.0f);
        __mt_fp8_e4m3 q8(qf);
        p0 |= ((uint32_t)q8.__x) << (8 * i);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float qf = fminf(fmaxf(v[i+4] * inv_sc, -448.0f), 448.0f);
        __mt_fp8_e4m3 q8(qf);
        p1 |= ((uint32_t)q8.__x) << (8 * i);
    }
    *reinterpret_cast<uint2*>(out_q + row * 2048 + col_base) = uint2{p0, p1};
}

// ============================================================================
// Kernel 3: Fused Unpad + Weighted Combine (D=512, TOP_K=8, 128-bit uint4!)
// 64 threads per token (each thread handles 8 dims), 4 tokens per CTA -> 256 threads!
// ============================================================================
__global__ void fused_unpad_weighted_combine_d512_k8_kernel(
    const __mt_bfloat16* __restrict__ y_pad,
    const int64_t* __restrict__ tok_to_row,   // [N_tok * 8]
    const float* __restrict__ weights,        // [N_tok * 8]
    __mt_bfloat16* __restrict__ out,          // [N_tok, 512]
    int64_t n_toks
) {
    int tok_in_cta = threadIdx.x >> 6; // 0..3
    int local_tid  = threadIdx.x & 63; // 0..63
    int64_t tok = (int64_t)blockIdx.x * 4 + tok_in_cta;
    if (tok >= n_toks) return;

    int col_base = local_tid << 3; // 0..504 step 8
    int64_t base = tok * 8;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int64_t r = tok_to_row[base + k];
        float w = weights[base + k];
        uint4 raw = *reinterpret_cast<const uint4*>(y_pad + r * 512 + col_base);
        const __mt_bfloat16* bf = reinterpret_cast<const __mt_bfloat16*>(&raw);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = fmaf(w, __bfloat162float(bf[i]), acc[i]);
        }
    }
    uint4 out_raw;
    __mt_bfloat16* out_bf = reinterpret_cast<__mt_bfloat16*>(&out_raw);
    #pragma unroll
    for (int i = 0; i < 8; ++i) out_bf[i] = __float2bfloat16(acc[i]);
    *reinterpret_cast<uint4*>(out + tok * 512 + col_base) = out_raw;
}

extern "C" {

int launch_gather_fp8_d512(
    const void* x_src, const void* sorted_tok, const void* pad_dst,
    void* out_q, void* out_sc, int64_t n_rows,
    int rot_size, int block128_scale, int use_pad_dst, void* stream_ptr
) {
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    dim3 grid((uint32_t)((n_rows + 3) / 4));
    dim3 block(256);
    auto x = reinterpret_cast<const __mt_bfloat16*>(x_src);
    auto st = reinterpret_cast<const int64_t*>(sorted_tok);
    auto pd = reinterpret_cast<const int64_t*>(pad_dst);
    auto q = reinterpret_cast<uint8_t*>(out_q);
    auto sc = reinterpret_cast<float*>(out_sc);

    if (block128_scale && !use_pad_dst) {
        fused_gather_fp8_d512_kernel<0, true, false><<<grid, block, 0, stream>>>(x, st, pd, q, sc, n_rows);
    } else if (use_pad_dst && rot_size == 128) {
        fused_gather_fp8_d512_kernel<128, false, true><<<grid, block, 0, stream>>>(x, st, pd, q, sc, n_rows);
    } else if (use_pad_dst && rot_size == 256) {
        fused_gather_fp8_d512_kernel<256, false, true><<<grid, block, 0, stream>>>(x, st, pd, q, sc, n_rows);
    } else if (use_pad_dst) {
        fused_gather_fp8_d512_kernel<0, false, true><<<grid, block, 0, stream>>>(x, st, pd, q, sc, n_rows);
    } else if (rot_size == 128) {
        fused_gather_fp8_d512_kernel<128, false, false><<<grid, block, 0, stream>>>(x, st, pd, q, sc, n_rows);
    } else {
        fused_gather_fp8_d512_kernel<0, false, false><<<grid, block, 0, stream>>>(x, st, pd, q, sc, n_rows);
    }
    return (int)musaGetLastError();
}

int launch_swiglu7_fp8_h2048(
    const void* gu, void* out_q, void* out_sc,
    int64_t n_rows, int rot_size, int block128_scale, void* stream_ptr
) {
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    dim3 grid((uint32_t)n_rows);
    dim3 block(256);
    auto g = reinterpret_cast<const __mt_bfloat16*>(gu);
    auto q = reinterpret_cast<uint8_t*>(out_q);
    auto s = reinterpret_cast<float*>(out_sc);
    if (block128_scale) {
        fused_swiglu7_fwht_fp8_h2048_kernel<0, true><<<grid, block, 0, stream>>>(g, q, s, n_rows);
    } else if (rot_size == 128) {
        fused_swiglu7_fwht_fp8_h2048_kernel<128, false><<<grid, block, 0, stream>>>(g, q, s, n_rows);
    } else if (rot_size == 256) {
        fused_swiglu7_fwht_fp8_h2048_kernel<256, false><<<grid, block, 0, stream>>>(g, q, s, n_rows);
    } else {
        fused_swiglu7_fwht_fp8_h2048_kernel<0, false><<<grid, block, 0, stream>>>(g, q, s, n_rows);
    }
    return (int)musaGetLastError();
}

int launch_unpad_weighted_combine_d512_k8(
    const void* y_pad, const void* tok_to_row, const void* weights,
    void* out, int64_t n_toks, void* stream_ptr
) {
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    dim3 grid((uint32_t)((n_toks + 3) / 4));
    dim3 block(256);
    fused_unpad_weighted_combine_d512_k8_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __mt_bfloat16*>(y_pad),
        reinterpret_cast<const int64_t*>(tok_to_row),
        reinterpret_cast<const float*>(weights),
        reinterpret_cast<__mt_bfloat16*>(out),
        n_toks
    );
    return (int)musaGetLastError();
}

}
