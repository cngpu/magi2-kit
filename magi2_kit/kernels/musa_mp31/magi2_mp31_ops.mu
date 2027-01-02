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
// Helper: SwiGLU7 + [Optional FWHT-128/256] + FP8 Quant for one H=2048 row
// ============================================================================
template <int ROT_SIZE, bool BLOCK128_SCALE>
__device__ __forceinline__ void swiglu7_fwht_fp8_h2048_row(
    const __mt_bfloat16* __restrict__ gu,
    int64_t src_row,
    int64_t dst_row,
    uint8_t* __restrict__ out_q,
    float* __restrict__ out_sc,
    float smem_max[8]
) {
    int tid = threadIdx.x;        // 0..255
    int warp_id = tid >> 5;       // 0..7
    int lane = tid & 31;          // 0..31
    int col_base = (warp_id << 8) + (lane << 3);

    const __mt_bfloat16* row_g = gu + src_row * 4096 + col_base;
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
        scale = (local_max == 0.0f) ? 1.0f : fmaxf(local_max * (1.0f / 448.0f), 1e-12f);
        if ((lane & 15) == 0) out_sc[dst_row * 16 + (warp_id << 1) + (lane >> 4)] = scale;
    } else {
        #pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1)
            local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, mask));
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
        float rmax = smem_max[0];
        scale = (rmax == 0.0f) ? 1.0f : fmaxf(rmax * (1.0f / 448.0f), 1e-12f);
        if (tid == 0) out_sc[dst_row] = scale;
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
    *reinterpret_cast<uint2*>(out_q + dst_row * 2048 + col_base) = uint2{p0, p1};
}

// ============================================================================
// Kernel 1: Fused Gather + [Optional FWHT-128/256] + [Optional Pad] + FP8 Quant
// For MAGI-2 W13 input: D = 512 (2 warps x 32 lanes x 8 floats = 512, 64 threads/CTA, 4 rows/CTA -> 256 threads/CTA!)
// Supports sorted_tok == nullptr (identity) and arbitrary n_rows without CTA sync deadlock.
// ============================================================================
template <int ROT_SIZE, bool BLOCK128_SCALE, bool USE_PAD_DST>
__global__ void fused_gather_fp8_d512_kernel(
    const __mt_bfloat16* __restrict__ x_src,   // [N_tok, 512]
    const int64_t* __restrict__ sorted_tok,    // [N_rows] (nullptr => identity)
    const int64_t* __restrict__ pad_dst,       // [N_rows] (only if USE_PAD_DST; nullptr => identity)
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
    bool valid = (row < n_rows);

    int64_t dst_row = 0;
    int col_base = (warp_in_row << 8) + (lane << 3); // 0..504 step 8
    float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float local_max = 0.0f;

    if (valid) {
        int64_t src_tok = sorted_tok ? sorted_tok[row] : row;
        dst_row = USE_PAD_DST ? (pad_dst ? pad_dst[row] : row) : row;

        uint4 raw = *reinterpret_cast<const uint4*>(x_src + src_tok * 512 + col_base);
        const __mt_bfloat16* bf = reinterpret_cast<const __mt_bfloat16*>(&raw);

        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = __bfloat162float(bf[i]);

        warp_fwht8<ROT_SIZE>(v, lane);

        #pragma unroll
        for (int i = 0; i < 8; ++i) local_max = fmaxf(local_max, fabsf(v[i]));
    }

    float scale = 1.0f;
    if constexpr (BLOCK128_SCALE) {
        if (valid) {
            #pragma unroll
            for (int mask = 8; mask >= 1; mask >>= 1)
                local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, mask));
            scale = (local_max == 0.0f) ? 1.0f : fmaxf(local_max * (1.0f / 448.0f), 1e-12f);
            if ((lane & 15) == 0) {
                int g_id = (warp_in_row << 1) + (lane >> 4);
                out_sc[dst_row * 4 + g_id] = scale;
            }
        }
    } else {
        #pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1)
            local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, mask));
        __shared__ float smem[4][2];
        if (lane == 0) smem[row_in_cta][warp_in_row] = local_max;
        __syncthreads();
        if (valid) {
            float rmax = fmaxf(smem[row_in_cta][0], smem[row_in_cta][1]);
            scale = (rmax == 0.0f) ? 1.0f : fmaxf(rmax * (1.0f / 448.0f), 1e-12f);
            if (local_tid == 0) out_sc[dst_row] = scale;
        }
    }

    if (!valid) return;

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
    __shared__ float smem_max[8];
    swiglu7_fwht_fp8_h2048_row<ROT_SIZE, BLOCK128_SCALE>(gu, row, row, out_q, out_sc, smem_max);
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

// ============================================================================
// Kernel 4: Fused Gather-to-Padded-Slot FP8 (eliminates 3-pass _remap HBM traffic!)
// 1 warp (32 lanes x 16B = 512B) per row, 8 warps/CTA -> 256 threads/CTA.
// ============================================================================
__global__ void gather_to_padded_fp8_pull_kernel(
    const uint8_t* __restrict__ q_x,          // [N_src, dim]
    const float* __restrict__ s_x,            // [N_src, scale_cols]
    const int64_t* __restrict__ tok_idx,      // [n_valid] (optional; nullptr => identity)
    const int32_t* __restrict__ pad_to_valid, // [m_pad] (>=0 valid index, <0 padding)
    uint8_t* __restrict__ out_q,              // [m_pad, dim]
    float* __restrict__ out_s,                // [m_pad, scale_cols]
    int64_t m_pad,
    int64_t dim,
    int64_t scale_cols
) {
    int warp_in_cta = threadIdx.x >> 5;  // 0..7
    int lane = threadIdx.x & 31;         // 0..31
    int64_t r = (int64_t)blockIdx.x * 8 + warp_in_cta;
    if (r >= m_pad) return;

    int32_t v = pad_to_valid[r];
    uint8_t* dst_q = out_q + r * dim;
    float* dst_s = out_s + r * scale_cols;

    if (v < 0) {
        uint4 zero_v{0u, 0u, 0u, 0u};
        for (int64_t col = (int64_t)lane * 16; col < dim; col += 512) {
            *reinterpret_cast<uint4*>(dst_q + col) = zero_v;
        }
        for (int64_t sc = lane; sc < scale_cols; sc += 32) {
            dst_s[sc] = 1.0f;
        }
    } else {
        int64_t src = tok_idx ? tok_idx[v] : (int64_t)v;
        const uint8_t* src_q = q_x + src * dim;
        const float* src_s = s_x + src * scale_cols;
        for (int64_t col = (int64_t)lane * 16; col < dim; col += 512) {
            uint4 val = *reinterpret_cast<const uint4*>(src_q + col);
            *reinterpret_cast<uint4*>(dst_q + col) = val;
        }
        for (int64_t sc = lane; sc < scale_cols; sc += 32) {
            dst_s[sc] = src_s[sc];
        }
    }
}

__global__ void gather_to_padded_fp8_scatter_kernel(
    const uint8_t* __restrict__ q_x,          // [N_src, dim]
    const float* __restrict__ s_x,            // [N_src, scale_cols]
    const int64_t* __restrict__ tok_idx,      // [n_valid] (optional; nullptr => identity)
    const int64_t* __restrict__ dst_row,      // [n_valid] (optional; nullptr => identity)
    uint8_t* __restrict__ out_q,              // [m_pad, dim] (pre-zeroed by caller)
    float* __restrict__ out_s,                // [m_pad, scale_cols] (pre-filled 1.0 by caller)
    int64_t n_valid,
    int64_t dim,
    int64_t scale_cols
) {
    int warp_in_cta = threadIdx.x >> 5;  // 0..7
    int lane = threadIdx.x & 31;         // 0..31
    int64_t v = (int64_t)blockIdx.x * 8 + warp_in_cta;
    if (v >= n_valid) return;

    int64_t src = tok_idx ? tok_idx[v] : v;
    int64_t dst = dst_row ? dst_row[v] : v;
    const uint8_t* src_q = q_x + src * dim;
    const float* src_s = s_x + src * scale_cols;
    uint8_t* dst_q = out_q + dst * dim;
    float* dst_s = out_s + dst * scale_cols;

    for (int64_t col = (int64_t)lane * 16; col < dim; col += 512) {
        uint4 val = *reinterpret_cast<const uint4*>(src_q + col);
        *reinterpret_cast<uint4*>(dst_q + col) = val;
    }
    for (int64_t sc = lane; sc < scale_cols; sc += 32) {
        dst_s[sc] = src_s[sc];
    }
}

// ============================================================================
// Kernel 5: Valid-Row-Only SwiGLU7 + [Optional FWHT-128/256] + FP8 Quant (H=2048)
// Padding rows NEVER read gu; they write zero activations & 1.0 scales in one pass!
// ============================================================================
template <int ROT_SIZE, bool BLOCK128_SCALE, bool SAME_LAYOUT>
__global__ void fused_swiglu7_fwht_fp8_h2048_padmap_kernel(
    const __mt_bfloat16* __restrict__ gu,     // [M_in, 4096]
    const int32_t* __restrict__ pad_to_src,   // [m_out] (>=0 valid/src, <0 padding)
    uint8_t* __restrict__ out_q,              // [m_out, 2048]
    float* __restrict__ out_sc,               // [m_out] or [m_out, 16]
    int64_t m_out
) {
    int64_t row = (int64_t)blockIdx.x;
    if (row >= m_out) return;

    int32_t mapped = pad_to_src[row];
    if (mapped < 0) {
        int tid = threadIdx.x;
        int warp_id = tid >> 5;
        int lane = tid & 31;
        int col_base = (warp_id << 8) + (lane << 3);
        *reinterpret_cast<uint2*>(out_q + row * 2048 + col_base) = uint2{0u, 0u};
        if constexpr (BLOCK128_SCALE) {
            if ((lane & 15) == 0) out_sc[row * 16 + (warp_id << 1) + (lane >> 4)] = 1.0f;
        } else {
            if (tid == 0) out_sc[row] = 1.0f;
        }
        return;
    }

    int64_t src_row = SAME_LAYOUT ? row : (int64_t)mapped;
    __shared__ float smem_max[8];
    swiglu7_fwht_fp8_h2048_row<ROT_SIZE, BLOCK128_SCALE>(gu, src_row, row, out_q, out_sc, smem_max);
}

template <int ROT_SIZE, bool BLOCK128_SCALE>
__global__ void fused_swiglu7_fwht_fp8_h2048_scatter_kernel(
    const __mt_bfloat16* __restrict__ gu,     // [M_in, 4096]
    const int64_t* __restrict__ valid_src,    // [n_valid] (nullptr => identity)
    const int64_t* __restrict__ valid_dst,    // [n_valid] (nullptr => identity)
    uint8_t* __restrict__ out_q,              // [m_out, 2048]
    float* __restrict__ out_sc,               // [m_out] or [m_out, 16]
    int64_t n_valid
) {
    int64_t idx = (int64_t)blockIdx.x;
    if (idx >= n_valid) return;
    int64_t src_row = valid_src ? valid_src[idx] : idx;
    int64_t dst_row = valid_dst ? valid_dst[idx] : idx;
    __shared__ float smem_max[8];
    swiglu7_fwht_fp8_h2048_row<ROT_SIZE, BLOCK128_SCALE>(gu, src_row, dst_row, out_q, out_sc, smem_max);
}

// ============================================================================
// Kernel 6: GPU-Side Padded Layout Builder (prefix scan + table fill in 2 launches)
// ============================================================================
__device__ __forceinline__ int64_t shfl_up_i64(int64_t val, int delta) {
    uint64_t u = (uint64_t)val;
    uint32_t lo = (uint32_t)(u & 0xffffffffull);
    uint32_t hi = (uint32_t)(u >> 32);
    lo = __shfl_up_sync(0xffffffffu, lo, delta);
    hi = __shfl_up_sync(0xffffffffu, hi, delta);
    return (int64_t)(((uint64_t)hi << 32) | (uint64_t)lo);
}

__global__ void layout_prefix_scan_kernel(
    const int32_t* __restrict__ counts,
    int32_t* __restrict__ padded_counts_out,
    int32_t* __restrict__ padded_offsets,
    int32_t* __restrict__ valid_offsets,
    int64_t* __restrict__ summary,
    int32_t num_experts,
    int32_t alignment
) {
    constexpr int64_t kMaxInt32 = 2147483647LL;
    __shared__ int64_t warp_pad_sum[8];
    __shared__ int64_t warp_val_sum[8];
    __shared__ int32_t warp_err[8];

    int tid = threadIdx.x;       // 0..255
    int warp_id = tid >> 5;      // 0..7
    int lane = tid & 31;         // 0..31

    if (tid < 8) {
        warp_err[tid] = 0;
    }
    __syncthreads();

    int64_t running_pad = 0;
    int64_t running_val = 0;

    for (int32_t base = 0; base < num_experts; base += 256) {
        int32_t idx = base + tid;
        int64_t c64 = 0;
        int64_t p64 = 0;
        int32_t local_err = 0;

        if (idx < num_experts) {
            int32_t c = counts[idx];
            if (c < 0 || alignment <= 0) {
                local_err = 1;
            } else {
                c64 = (int64_t)c;
                if (c64 > 0) {
                    int64_t a64 = (int64_t)alignment;
                    p64 = ((c64 + a64 - 1) / a64) * a64;
                    if (p64 > kMaxInt32) {
                        local_err = 1;
                        p64 = 0;
                    }
                }
            }
        }

        #pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1) {
            local_err |= __shfl_xor_sync(0xffffffffu, local_err, mask);
        }
        if (lane == 0 && local_err) {
            warp_err[warp_id] = 1;
        }

        int64_t inc_p = p64;
        int64_t inc_c = c64;
        #pragma unroll
        for (int delta = 1; delta < 32; delta <<= 1) {
            int64_t up_p = shfl_up_i64(inc_p, delta);
            int64_t up_c = shfl_up_i64(inc_c, delta);
            if (lane >= delta) {
                inc_p += up_p;
                inc_c += up_c;
            }
        }
        if (lane == 31) {
            warp_pad_sum[warp_id] = inc_p;
            warp_val_sum[warp_id] = inc_c;
        }
        __syncthreads();

        if (warp_id == 0) {
            int64_t wp = (lane < 8) ? warp_pad_sum[lane] : 0;
            int64_t wc = (lane < 8) ? warp_val_sum[lane] : 0;
            #pragma unroll
            for (int delta = 1; delta < 8; delta <<= 1) {
                int64_t up_p = shfl_up_i64(wp, delta);
                int64_t up_c = shfl_up_i64(wc, delta);
                if (lane >= delta) {
                    wp += up_p;
                    wc += up_c;
                }
            }
            if (lane < 8) {
                warp_pad_sum[lane] = wp;
                warp_val_sum[lane] = wc;
            }
        }
        __syncthreads();

        int64_t warp_pad_prefix = (warp_id > 0) ? warp_pad_sum[warp_id - 1] : 0;
        int64_t warp_val_prefix = (warp_id > 0) ? warp_val_sum[warp_id - 1] : 0;

        if (idx < num_experts) {
            int64_t pad_off = running_pad + warp_pad_prefix + (inc_p - p64);
            int64_t val_off = running_val + warp_val_prefix + (inc_c - c64);
            padded_counts_out[idx] = (int32_t)p64;
            padded_offsets[idx] = (pad_off <= kMaxInt32) ? (int32_t)pad_off : 0;
            valid_offsets[idx] = (val_off <= kMaxInt32) ? (int32_t)val_off : 0;
        }

        running_pad += warp_pad_sum[7];
        running_val += warp_val_sum[7];
        __syncthreads();
    }

    if (tid == 0) {
        int32_t any_err = (alignment <= 0 || num_experts < 0) ? 1 : 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            any_err |= warp_err[w];
        }
        if (running_pad > kMaxInt32 || running_val > kMaxInt32) {
            any_err = 1;
        }
        summary[0] = running_pad;
        summary[1] = running_val;
        summary[2] = (int64_t)any_err;
    }
}

__global__ void layout_fill_tables_kernel(
    const int32_t* __restrict__ counts,
    const int32_t* __restrict__ padded_counts_in,
    const int32_t* __restrict__ padded_offsets,
    const int32_t* __restrict__ valid_offsets,
    int32_t* __restrict__ ids_out,
    int64_t* __restrict__ dst_row_out,
    int32_t* __restrict__ pad_to_valid_out,
    int32_t num_experts
) {
    int32_t e = (int32_t)blockIdx.x;
    if (e >= num_experts) return;

    int32_t p = padded_counts_in[e];
    if (p <= 0) return;

    int32_t c = counts[e];
    int32_t po = padded_offsets[e];
    int32_t vo = valid_offsets[e];

    for (int64_t j = (int64_t)threadIdx.x; j < (int64_t)p; j += (int64_t)blockDim.x) {
        int64_t pad_idx = (int64_t)po + j;
        ids_out[pad_idx] = e;
        if (j < (int64_t)c) {
            dst_row_out[(int64_t)vo + j] = pad_idx;
            pad_to_valid_out[pad_idx] = (int32_t)((int64_t)vo + j);
        } else {
            pad_to_valid_out[pad_idx] = -1;
        }
    }
}

extern "C" {

int launch_gather_fp8_d512(
    const void* x_src, const void* sorted_tok, const void* pad_dst,
    void* out_q, void* out_sc, int64_t n_rows,
    int rot_size, int block128_scale, int use_pad_dst, void* stream_ptr
) {
    if (n_rows <= 0) return 0;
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
    } else if (rot_size == 256) {
        fused_gather_fp8_d512_kernel<256, false, false><<<grid, block, 0, stream>>>(x, st, pd, q, sc, n_rows);
    } else {
        fused_gather_fp8_d512_kernel<0, false, false><<<grid, block, 0, stream>>>(x, st, pd, q, sc, n_rows);
    }
    return (int)musaGetLastError();
}

int launch_swiglu7_fp8_h2048(
    const void* gu, void* out_q, void* out_sc,
    int64_t n_rows, int rot_size, int block128_scale, void* stream_ptr
) {
    if (n_rows <= 0) return 0;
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
    if (n_toks <= 0) return 0;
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

int launch_gather_to_padded_fp8(
    const void* q_x, const void* s_x,
    const void* tok_idx, const void* dst_row, const void* pad_to_valid,
    void* out_q, void* out_s,
    int64_t n_valid, int64_t m_pad, int64_t dim, int64_t scale_cols,
    void* stream_ptr
) {
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    auto qx = reinterpret_cast<const uint8_t*>(q_x);
    auto sx = reinterpret_cast<const float*>(s_x);
    auto ti = reinterpret_cast<const int64_t*>(tok_idx);
    auto dr = reinterpret_cast<const int64_t*>(dst_row);
    auto p2v = reinterpret_cast<const int32_t*>(pad_to_valid);
    auto oq = reinterpret_cast<uint8_t*>(out_q);
    auto os = reinterpret_cast<float*>(out_s);
    dim3 block(256);

    if (p2v != nullptr) {
        if (m_pad <= 0) return 0;
        dim3 grid((uint32_t)((m_pad + 7) / 8));
        gather_to_padded_fp8_pull_kernel<<<grid, block, 0, stream>>>(
            qx, sx, ti, p2v, oq, os, m_pad, dim, scale_cols
        );
    } else {
        if (n_valid <= 0) return 0;
        dim3 grid((uint32_t)((n_valid + 7) / 8));
        gather_to_padded_fp8_scatter_kernel<<<grid, block, 0, stream>>>(
            qx, sx, ti, dr, oq, os, n_valid, dim, scale_cols
        );
    }
    return (int)musaGetLastError();
}

int launch_swiglu7_fp8_h2048_valid(
    const void* gu, const void* pad_to_src,
    const void* valid_src, const void* valid_dst,
    void* out_q, void* out_sc,
    int64_t n_rows, int rot_size, int block128_scale, int same_layout,
    void* stream_ptr
) {
    if (n_rows <= 0) return 0;
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    dim3 grid((uint32_t)n_rows);
    dim3 block(256);
    auto g = reinterpret_cast<const __mt_bfloat16*>(gu);
    auto p2s = reinterpret_cast<const int32_t*>(pad_to_src);
    auto vs = reinterpret_cast<const int64_t*>(valid_src);
    auto vd = reinterpret_cast<const int64_t*>(valid_dst);
    auto q = reinterpret_cast<uint8_t*>(out_q);
    auto s = reinterpret_cast<float*>(out_sc);

    if (p2s != nullptr) {
        if (same_layout) {
            if (block128_scale) {
                fused_swiglu7_fwht_fp8_h2048_padmap_kernel<0, true, true><<<grid, block, 0, stream>>>(g, p2s, q, s, n_rows);
            } else if (rot_size == 128) {
                fused_swiglu7_fwht_fp8_h2048_padmap_kernel<128, false, true><<<grid, block, 0, stream>>>(g, p2s, q, s, n_rows);
            } else if (rot_size == 256) {
                fused_swiglu7_fwht_fp8_h2048_padmap_kernel<256, false, true><<<grid, block, 0, stream>>>(g, p2s, q, s, n_rows);
            } else {
                fused_swiglu7_fwht_fp8_h2048_padmap_kernel<0, false, true><<<grid, block, 0, stream>>>(g, p2s, q, s, n_rows);
            }
        } else {
            if (block128_scale) {
                fused_swiglu7_fwht_fp8_h2048_padmap_kernel<0, true, false><<<grid, block, 0, stream>>>(g, p2s, q, s, n_rows);
            } else if (rot_size == 128) {
                fused_swiglu7_fwht_fp8_h2048_padmap_kernel<128, false, false><<<grid, block, 0, stream>>>(g, p2s, q, s, n_rows);
            } else if (rot_size == 256) {
                fused_swiglu7_fwht_fp8_h2048_padmap_kernel<256, false, false><<<grid, block, 0, stream>>>(g, p2s, q, s, n_rows);
            } else {
                fused_swiglu7_fwht_fp8_h2048_padmap_kernel<0, false, false><<<grid, block, 0, stream>>>(g, p2s, q, s, n_rows);
            }
        }
    } else {
        if (block128_scale) {
            fused_swiglu7_fwht_fp8_h2048_scatter_kernel<0, true><<<grid, block, 0, stream>>>(g, vs, vd, q, s, n_rows);
        } else if (rot_size == 128) {
            fused_swiglu7_fwht_fp8_h2048_scatter_kernel<128, false><<<grid, block, 0, stream>>>(g, vs, vd, q, s, n_rows);
        } else if (rot_size == 256) {
            fused_swiglu7_fwht_fp8_h2048_scatter_kernel<256, false><<<grid, block, 0, stream>>>(g, vs, vd, q, s, n_rows);
        } else {
            fused_swiglu7_fwht_fp8_h2048_scatter_kernel<0, false><<<grid, block, 0, stream>>>(g, vs, vd, q, s, n_rows);
        }
    }
    return (int)musaGetLastError();
}

int launch_layout_prefix_scan(
    const void* counts,
    void* padded_counts_out, void* padded_offsets, void* valid_offsets, void* summary,
    int64_t num_experts, int alignment, void* stream_ptr
) {
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    dim3 grid(1);
    dim3 block(256);
    layout_prefix_scan_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const int32_t*>(counts),
        reinterpret_cast<int32_t*>(padded_counts_out),
        reinterpret_cast<int32_t*>(padded_offsets),
        reinterpret_cast<int32_t*>(valid_offsets),
        reinterpret_cast<int64_t*>(summary),
        (int32_t)num_experts,
        (int32_t)alignment
    );
    return (int)musaGetLastError();
}

int launch_layout_fill_tables(
    const void* counts, const void* padded_counts_in,
    const void* padded_offsets, const void* valid_offsets,
    void* ids_out, void* dst_row_out, void* pad_to_valid_out,
    int64_t num_experts, void* stream_ptr
) {
    if (num_experts <= 0) return 0;
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    dim3 grid((uint32_t)num_experts);
    dim3 block(256);
    layout_fill_tables_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const int32_t*>(counts),
        reinterpret_cast<const int32_t*>(padded_counts_in),
        reinterpret_cast<const int32_t*>(padded_offsets),
        reinterpret_cast<const int32_t*>(valid_offsets),
        reinterpret_cast<int32_t*>(ids_out),
        reinterpret_cast<int64_t*>(dst_row_out),
        reinterpret_cast<int32_t*>(pad_to_valid_out),
        (int32_t)num_experts
    );
    return (int)musaGetLastError();
}

}
