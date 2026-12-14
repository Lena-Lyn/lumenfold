#pragma once

// Striped single-kernel fused GDN prefill (`DV = 16`, 8 stripes per value head).
// Adapted in part from Basalt's `src/kernels/cuda/gdn_prompt.cu` (MIT License,
// jesdga95/basalt): value-column striping across `(H_v, kStripes)` CTAs keeps the
// [DK=128, DV=16] state, WY intermediates, and output recurrence entirely in
// registers/SRAM with zero W/U/v_new/h_chunk HBM spill while preserving Lumenfold's
// chunk-64 BF16 boundary rounding and partial-chunk masking parity.

#include "core/pdl.cuh"
#include "ops/common/math.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"
#include "ops/linear_attention/gated_delta_net/chunked/common.cuh"
#include "ops/linear_attention/gated_delta_net/common.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace sinfer::ops::detail::gated_delta_net::chunked::fused {

inline constexpr int kThreads        = 256;
inline constexpr int kWarps          = kThreads / 32;
inline constexpr int kDv             = 16;
inline constexpr int kStripes        = kStateDim / kDv;
inline constexpr float kNormalizeEps = 1.0e-6f;
inline constexpr float kLog2E        = 1.4426950408889634f;

static_assert(kStateDim == 128);
static_assert(BT == 64);
static_assert(kWarps == 8);
static_assert(kStripes == 8);

// Swizzle helpers eliminating SMEM bank conflicts across ldmatrix and 32-bank loads.
__device__ __forceinline__ int swz128(int row, int elem) {
    const int chunk      = elem >> 3;
    const int phys_chunk = chunk ^ (row & 7);
    return (row << 7) + (phys_chunk << 3) + (elem & 7);
}

__device__ __forceinline__ int swz16_fp32(int row, int col) {
    return (row << 4) + (col ^ ((row & 2) << 2));
}

__device__ __forceinline__ int swz16(int row, int elem) {
    const int chunk      = elem >> 3;
    const int phys_chunk = chunk ^ ((row >> 2) & 1);
    return (row << 4) + (phys_chunk << 3) + (elem & 7);
}

__device__ __forceinline__ int swz64_fp32(int row, int col) {
    const int phys_col = (col & ~31) | ((col ^ row) & 31);
    return (row << 6) + phys_col;
}

__device__ __forceinline__ unsigned smem_u32(const void* ptr) {
    return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

struct smem_layout {
    static constexpr std::size_t kOffK     = 0;
    static constexpr std::size_t kOffS     = kOffK + BT * kStateDim * sizeof(__nv_bfloat16);
    static constexpr std::size_t kOffV     = kOffS + kDv * kStateDim * sizeof(__nv_bfloat16);
    static constexpr std::size_t kOffBuf   = kOffV + BT * kDv * sizeof(__nv_bfloat16);
    static constexpr std::size_t kBufBytes = 24576; // [64,128] bf16 (or [64,64] fp32) + [64,64] bf16 (or scr[32][33])
    static constexpr std::size_t kOffGVal  = kOffBuf + kBufBytes;
    static constexpr std::size_t kOffGCum  = kOffGVal + BT * sizeof(float);
    static constexpr std::size_t kOffBeta  = kOffGCum + BT * sizeof(float);
    static constexpr std::size_t kOffBw    = kOffBeta + BT * sizeof(float);
    static constexpr std::size_t kOffGExp  = kOffBw + BT * sizeof(float);
    static constexpr int bytes = static_cast<int>(kOffGExp + BT * sizeof(float));
};

static_assert(smem_layout::bytes == 48384);

// Load a [BT, 128] slice of Q or K for head `h_qk` into swizzled SMEM using coalesced
// 128-bit reads (16 lanes = 1 row) and in-half-warp L2 norm matching l2norm.cuh.
__device__ __forceinline__ void load_qk_tile(__nv_bfloat16* dst_smem, const __nv_bfloat16* src_global,
                                             std::int64_t t_base, std::int32_t valid_tokens,
                                             int h_qk, std::int32_t H_qk, bool normalize_qk,
                                             int tid) {
    const int half_warp = tid >> 4;
    const int hlane     = tid & 15;
    const int col8      = hlane * 8;
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int r            = pass * 16 + half_warp;
        const std::int64_t tok = t_base + r;
        uint4 raw{};
        if (tok < valid_tokens) {
            raw = load_ldg<uint4>(src_global + (tok * H_qk + h_qk) * kStateDim + col8);
        }
        if (normalize_qk) {
            const float2 f0 = bf16x2_bits_to_float2(raw.x);
            const float2 f1 = bf16x2_bits_to_float2(raw.y);
            const float2 f2 = bf16x2_bits_to_float2(raw.z);
            const float2 f3 = bf16x2_bits_to_float2(raw.w);
            float sum       = ((f0.x * f0.x + f0.y * f0.y) + (f1.x * f1.x + f1.y * f1.y)) +
                              ((f2.x * f2.x + f2.y * f2.y) + (f3.x * f3.x + f3.y * f3.y));
#pragma unroll
            for (int off = 8; off >= 1; off >>= 1) {
                sum += __shfl_xor_sync(kFullWarpMask, sum, off);
            }
            if (tok < valid_tokens) {
                const float inv = rsqrtf(sum + kNormalizeEps);
                raw.x           = pack_bf16x2(f0.x * inv, f0.y * inv);
                raw.y           = pack_bf16x2(f1.x * inv, f1.y * inv);
                raw.z           = pack_bf16x2(f2.x * inv, f2.y * inv);
                raw.w           = pack_bf16x2(f3.x * inv, f3.y * inv);
            }
        }
        store_vec(dst_smem + swz128(r, col8), raw);
    }
}

__global__ void __launch_bounds__(kThreads, 2)
    fused_kernel(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
                 const __nv_bfloat16* __restrict__ v, const float* __restrict__ g,
                 const float* __restrict__ beta, const __nv_bfloat16* __restrict__ state_in,
                 __nv_bfloat16* __restrict__ state_out, __nv_bfloat16* __restrict__ out,
                 head_map hmap, float scale, std::int32_t num_chunks, std::int32_t valid_tokens,
                 bool normalize_qk) {
    constexpr int kLowerTiles[20][2] = {
        {0, 0}, {0, 1},
        {1, 0}, {1, 1}, {1, 2}, {1, 3},
        {2, 0}, {2, 1}, {2, 2}, {2, 3}, {2, 4}, {2, 5},
        {3, 0}, {3, 1}, {3, 2}, {3, 3}, {3, 4}, {3, 5}, {3, 6}, {3, 7},
    };
    constexpr int kUpperTiles[12][2] = {
        {0, 2}, {0, 3}, {0, 4}, {0, 5}, {0, 6}, {0, 7},
        {1, 4}, {1, 5}, {1, 6}, {1, 7},
        {2, 6}, {2, 7},
    };
    extern __shared__ std::uint8_t smem_raw[];
    auto* k_s    = reinterpret_cast<__nv_bfloat16*>(smem_raw + smem_layout::kOffK);
    auto* s_s    = reinterpret_cast<__nv_bfloat16*>(smem_raw + smem_layout::kOffS);
    auto* v_s    = reinterpret_cast<__nv_bfloat16*>(smem_raw + smem_layout::kOffV);
    auto* t_fp32    = reinterpret_cast<float*>(smem_raw + smem_layout::kOffBuf);
    auto* w_s       = reinterpret_cast<__nv_bfloat16*>(smem_raw + smem_layout::kOffBuf);
    auto* q_s       = reinterpret_cast<__nv_bfloat16*>(smem_raw + smem_layout::kOffBuf);
    auto* scr       = reinterpret_cast<float (*)[33]>(smem_raw + smem_layout::kOffBuf + 16384);
    auto* vnew_fp32 = reinterpret_cast<float*>(smem_raw + smem_layout::kOffBuf + 16384);
    auto* g_val     = reinterpret_cast<float*>(smem_raw + smem_layout::kOffGVal);
    auto* g_cum     = reinterpret_cast<float*>(smem_raw + smem_layout::kOffGCum);
    auto* beta_s    = reinterpret_cast<float*>(smem_raw + smem_layout::kOffBeta);
    auto* bw_s      = reinterpret_cast<float*>(smem_raw + smem_layout::kOffBw);
    auto* g_exp_s   = reinterpret_cast<float*>(smem_raw + smem_layout::kOffGExp);

    const int h_v     = static_cast<int>(blockIdx.x);
    const int stripe  = static_cast<int>(blockIdx.y);
    const int dv_base = stripe * kDv;
    const int h_qk    = hmap.qk_head(h_v);
    const int H_qk    = hmap.H_qk;
    const int H_v     = hmap.H_v;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int lid  = lane & 3;

    pdl::wait_for_dependencies();

    // State S[DV=16, DK=128]: warp `w` owns k columns [16*w, 16*w + 16), split into 2 m16n8 tiles.
    float S_reg[2][4];
    {
        const std::int64_t state_head_base = static_cast<std::int64_t>(h_v) * kStateDim * kStateDim;
        const int dv0                      = gid;
        const int dv1                      = gid + 8;
        const __nv_bfloat162 zero2 = __floats2bfloat162_rn(0.0f, 0.0f);
#pragma unroll
        for (int nb = 0; nb < 2; ++nb) {
            const int k_col = 16 * warp + 8 * nb + 2 * lid;
            __nv_bfloat162 p01 = zero2;
            __nv_bfloat162 p23 = zero2;
            if (state_in != nullptr) {
                p01 = *reinterpret_cast<const __nv_bfloat162*>(
                    state_in + state_head_base + static_cast<std::int64_t>(dv_base + dv0) * kStateDim + k_col);
                p23 = *reinterpret_cast<const __nv_bfloat162*>(
                    state_in + state_head_base + static_cast<std::int64_t>(dv_base + dv1) * kStateDim + k_col);
            }
            const float2 f01 = __bfloat1622float2(p01);
            const float2 f23 = __bfloat1622float2(p23);
            S_reg[nb][0]     = f01.x;
            S_reg[nb][1]     = f01.y;
            S_reg[nb][2]     = f23.x;
            S_reg[nb][3]     = f23.y;
            *reinterpret_cast<__nv_bfloat162*>(s_s + swz128(dv0, k_col)) = p01;
            *reinterpret_cast<__nv_bfloat162*>(s_s + swz128(dv1, k_col)) = p23;
        }
    }

    for (std::int32_t chunk = 0; chunk < num_chunks; ++chunk) {
        const std::int64_t t_base = static_cast<std::int64_t>(chunk) * BT;

        // 1a. Warp 0 computes inclusive g_cum[0..63], caches beta, exp(g_cum), and beta*exp(g_cum).
        if (warp == 0) {
            const std::int64_t tok0 = t_base + lane;
            const std::int64_t tok1 = t_base + 32 + lane;
            const bool v0           = tok0 < valid_tokens;
            const bool v1           = tok1 < valid_tokens;
            float x0                = v0 ? g[tok0 * H_v + h_v] : 0.0f;
            float x1                = v1 ? g[tok1 * H_v + h_v] : 0.0f;
            const float b0          = v0 ? beta[tok0 * H_v + h_v] : 0.0f;
            const float b1          = v1 ? beta[tok1 * H_v + h_v] : 0.0f;
            beta_s[lane]            = b0;
            beta_s[32 + lane]       = b1;
            g_val[lane]             = x0;
            g_val[32 + lane]        = x1;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const float u0 = __shfl_up_sync(kFullWarpMask, x0, off);
                if (lane >= off) { x0 += u0; }
                const float u1 = __shfl_up_sync(kFullWarpMask, x1, off);
                if (lane >= off) { x1 += u1; }
            }
            const float prefix31 = __shfl_sync(kFullWarpMask, x0, 31);
            const float c0       = x0;
            const float c1       = prefix31 + x1;
            const float e0       = exp2_approx(c0 * kLog2E);
            const float e1       = exp2_approx(c1 * kLog2E);
            g_cum[lane]          = c0;
            g_cum[32 + lane]     = c1;
            g_exp_s[lane]        = e0;
            g_exp_s[32 + lane]   = e1;
            bw_s[lane]           = b0 * e0;
            bw_s[32 + lane]      = b1 * e1;
        }

        // 1b. Issue cp.async V stripe [BT, DV=16] into v_s (overlaps with K load, KKT, T_inv).
        if (tid < 128) {
            const int r            = tid >> 1;
            const int c8           = (tid & 1) << 3;
            const std::int64_t tok = t_base + r;
            const void* src        = tok < valid_tokens
                                         ? (v + (tok * H_v + h_v) * kStateDim + dv_base + c8)
                                         : v;
            cp_async_zfill<16, Cache::cg>(v_s + swz16(r, c8), src, tok < valid_tokens ? 16 : 0);
        }
        cp_commit();

        // 1c. Load K [BT, 128] into k_s (with optional fused L2 norm).
        load_qk_tile(k_s, k, t_base, valid_tokens, h_qk, H_qk, normalize_qk, tid);
        __syncthreads();

        // 2. Compute A = strict_tril(K @ K^T) * beta[i] * exp(g_cum[i] - g_cum[j]) in t_fp32.
        for (int idx = warp; idx < 20; idx += kWarps) {
            const int m_blk = kLowerTiles[idx][0];
            const int n_blk = kLowerTiles[idx][1];
            float c[4]{0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int k_step = 0; k_step < 8; ++k_step) {
                unsigned a0, a1, a2, a3, b0, b1;
                const int ar = 16 * m_blk + (lane & 15);
                const int ac = 16 * k_step + ((lane >> 4) & 1) * 8;
                ldmatrix_x4(a0, a1, a2, a3, smem_u32(k_s + swz128(ar, ac)));
                const int br = 8 * n_blk + (lane & 7);
                const int bc = 16 * k_step + ((lane >> 3) & 1) * 8;
                ldmatrix_x2(b0, b1, smem_u32(k_s + swz128(br, bc)));
                mma_bf16(c[0], c[1], c[2], c[3], a0, a1, a2, a3, b0, b1);
            }
            const int r0 = 16 * m_blk + gid;
            const int r1 = r0 + 8;
            const int c0 = 8 * n_blk + 2 * lid;
            const int c1 = c0 + 1;
            const float gr0 = g_cum[r0], gr1 = g_cum[r1];
            const float br0 = beta_s[r0], br1 = beta_s[r1];
            const float gc0 = g_cum[c0], gc1 = g_cum[c1];
            t_fp32[swz64_fp32(r0, c0)] =
                (r0 > c0) ? (c[0] * br0 * exp2_approx((gr0 - gc0) * kLog2E)) : 0.0f;
            t_fp32[swz64_fp32(r0, c1)] =
                (r0 > c1) ? (c[1] * br0 * exp2_approx((gr0 - gc1) * kLog2E)) : 0.0f;
            t_fp32[swz64_fp32(r1, c0)] =
                (r1 > c0) ? (c[2] * br1 * exp2_approx((gr1 - gc0) * kLog2E)) : 0.0f;
            t_fp32[swz64_fp32(r1, c1)] =
                (r1 > c1) ? (c[3] * br1 * exp2_approx((gr1 - gc1) * kLog2E)) : 0.0f;
        }
        // Zero strict-upper 16x8 blocks so all 64x64 entries of t_fp32 are defined.
        if (warp < 6) {
            for (int t_idx = warp; t_idx < 12; t_idx += 6) {
                const int m_blk = kUpperTiles[t_idx][0];
                const int n_blk = kUpperTiles[t_idx][1];
                const int r0    = 16 * m_blk + gid;
                const int r1    = r0 + 8;
                const int c0    = 8 * n_blk + 2 * lid;
                t_fp32[swz64_fp32(r0, c0)]     = 0.0f;
                t_fp32[swz64_fp32(r0, c0 + 1)] = 0.0f;
                t_fp32[swz64_fp32(r1, c0)]     = 0.0f;
                t_fp32[swz64_fp32(r1, c0 + 1)] = 0.0f;
            }
        }
        __syncthreads();

        // 3. Hierarchical lower-triangular inverse T = (I + A)^{-1} in FP32.
        // 3a. Warps 0..3 solve the four 16x16 diagonal blocks D_0..D_3 in registers.
        if (warp < 4 && lane < 16) {
            const int base = warp * 16;
            float x[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) { x[i] = (i == lane) ? 1.0f : 0.0f; }
            for (int r = 1; r < 16; ++r) {
                const float a_rk = (lane < r) ? t_fp32[swz64_fp32(base + r, base + lane)] : 0.0f;
                float sum        = 0.0f;
                for (int kk = 0; kk < r; ++kk) {
                    sum = fmaf(__shfl_sync(0x0000ffffu, a_rk, kk), x[kk], sum);
                }
                if (lane < r) { x[r] = -sum; }
            }
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                t_fp32[swz64_fp32(base + r, base + lane)] = (lane <= r) ? x[r] : 0.0f;
            }
        }
        __syncthreads();

        // 3b. Merge T_{10} = -D_1 * A_{10} * D_0 and T_{32} = -D_3 * A_{32} * D_2 via mma_bf16.
        if (warp < 4) {
            const int pair   = warp >> 1;
            const int wn     = warp & 1;
            const int base_r = (pair == 0) ? 16 : 48;
            const int base_c = pair * 32;
            const int ar0    = gid;
            const int ar1    = gid + 8;
            const int k0     = 2 * lid;
            const int k8     = k0 + 8;
            const int col    = wn * 8 + gid;
            const unsigned a0 = pack_bf16x2_bits(t_fp32[swz64_fp32(base_r + ar0, base_c + k0)],
                                                 t_fp32[swz64_fp32(base_r + ar0, base_c + k0 + 1)]);
            const unsigned a1 = pack_bf16x2_bits(t_fp32[swz64_fp32(base_r + ar1, base_c + k0)],
                                                 t_fp32[swz64_fp32(base_r + ar1, base_c + k0 + 1)]);
            const unsigned a2 = pack_bf16x2_bits(t_fp32[swz64_fp32(base_r + ar0, base_c + k8)],
                                                 t_fp32[swz64_fp32(base_r + ar0, base_c + k8 + 1)]);
            const unsigned a3 = pack_bf16x2_bits(t_fp32[swz64_fp32(base_r + ar1, base_c + k8)],
                                                 t_fp32[swz64_fp32(base_r + ar1, base_c + k8 + 1)]);
            const unsigned b0 = pack_bf16x2_bits(t_fp32[swz64_fp32(base_c + k0, base_c + col)],
                                                 t_fp32[swz64_fp32(base_c + k0 + 1, base_c + col)]);
            const unsigned b1 = pack_bf16x2_bits(t_fp32[swz64_fp32(base_c + k8, base_c + col)],
                                                 t_fp32[swz64_fp32(base_c + k8 + 1, base_c + col)]);
            float z[4] = {};
            mma_bf16(z[0], z[1], z[2], z[3], a0, a1, a2, a3, b0, b1);
            const int sr = pair * 16;
            const int sc = wn * 8 + 2 * lid;
            scr[sr + ar0][sc]     = z[0];
            scr[sr + ar0][sc + 1] = z[1];
            scr[sr + ar1][sc]     = z[2];
            scr[sr + ar1][sc + 1] = z[3];
        }
        __syncthreads();
        if (warp < 4) {
            const int pair   = warp >> 1;
            const int wn     = warp & 1;
            const int base_r = (pair == 0) ? 16 : 48;
            const int base_c = pair * 32;
            const int ar0    = gid;
            const int ar1    = gid + 8;
            const int k0     = 2 * lid;
            const int k8     = k0 + 8;
            const int col    = wn * 8 + gid;
            const int sr     = pair * 16;
            const unsigned a0 = pack_bf16x2_bits(t_fp32[swz64_fp32(base_r + ar0, base_r + k0)],
                                                 t_fp32[swz64_fp32(base_r + ar0, base_r + k0 + 1)]);
            const unsigned a1 = pack_bf16x2_bits(t_fp32[swz64_fp32(base_r + ar1, base_r + k0)],
                                                 t_fp32[swz64_fp32(base_r + ar1, base_r + k0 + 1)]);
            const unsigned a2 = pack_bf16x2_bits(t_fp32[swz64_fp32(base_r + ar0, base_r + k8)],
                                                 t_fp32[swz64_fp32(base_r + ar0, base_r + k8 + 1)]);
            const unsigned a3 = pack_bf16x2_bits(t_fp32[swz64_fp32(base_r + ar1, base_r + k8)],
                                                 t_fp32[swz64_fp32(base_r + ar1, base_r + k8 + 1)]);
            const unsigned b0 = pack_bf16x2_bits(scr[sr + k0][col], scr[sr + k0 + 1][col]);
            const unsigned b1 = pack_bf16x2_bits(scr[sr + k8][col], scr[sr + k8 + 1][col]);
            float res[4] = {};
            mma_bf16(res[0], res[1], res[2], res[3], a0, a1, a2, a3, b0, b1);
            const int wc = base_c + wn * 8 + 2 * lid;
            t_fp32[swz64_fp32(base_r + ar0, wc)]     = -res[0];
            t_fp32[swz64_fp32(base_r + ar0, wc + 1)] = -res[1];
            t_fp32[swz64_fp32(base_r + ar1, wc)]     = -res[2];
            t_fp32[swz64_fp32(base_r + ar1, wc + 1)] = -res[3];
        }
        __syncthreads();

        // 3c. Merge 32x32 off-diagonal T_{2..3, 0..1} = -T_{23} * A_{2..3, 0..1} * T_{01} via mma_bf16.
        {
            const int wm  = warp >> 2;
            const int wn  = warp & 3;
            const int ar0 = wm * 16 + gid;
            const int ar1 = ar0 + 8;
            const int col = wn * 8 + gid;
            float z[4]    = {};
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int k0 = ks * 16 + 2 * lid;
                const int k8 = k0 + 8;
                const unsigned a0 = pack_bf16x2_bits(t_fp32[swz64_fp32(32 + ar0, k0)],
                                                     t_fp32[swz64_fp32(32 + ar0, k0 + 1)]);
                const unsigned a1 = pack_bf16x2_bits(t_fp32[swz64_fp32(32 + ar1, k0)],
                                                     t_fp32[swz64_fp32(32 + ar1, k0 + 1)]);
                const unsigned a2 = pack_bf16x2_bits(t_fp32[swz64_fp32(32 + ar0, k8)],
                                                     t_fp32[swz64_fp32(32 + ar0, k8 + 1)]);
                const unsigned a3 = pack_bf16x2_bits(t_fp32[swz64_fp32(32 + ar1, k8)],
                                                     t_fp32[swz64_fp32(32 + ar1, k8 + 1)]);
                const unsigned b0 =
                    pack_bf16x2_bits(t_fp32[swz64_fp32(k0, col)], t_fp32[swz64_fp32(k0 + 1, col)]);
                const unsigned b1 =
                    pack_bf16x2_bits(t_fp32[swz64_fp32(k8, col)], t_fp32[swz64_fp32(k8 + 1, col)]);
                mma_bf16(z[0], z[1], z[2], z[3], a0, a1, a2, a3, b0, b1);
            }
            const int sc = wn * 8 + 2 * lid;
            scr[ar0][sc]     = z[0];
            scr[ar0][sc + 1] = z[1];
            scr[ar1][sc]     = z[2];
            scr[ar1][sc + 1] = z[3];
        }
        __syncthreads();
        {
            const int wm  = warp >> 2;
            const int wn  = warp & 3;
            const int ar0 = wm * 16 + gid;
            const int ar1 = ar0 + 8;
            const int col = wn * 8 + gid;
            float res[4]  = {};
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int k0 = ks * 16 + 2 * lid;
                const int k8 = k0 + 8;
                const unsigned a0 = pack_bf16x2_bits(t_fp32[swz64_fp32(32 + ar0, 32 + k0)],
                                                     t_fp32[swz64_fp32(32 + ar0, 32 + k0 + 1)]);
                const unsigned a1 = pack_bf16x2_bits(t_fp32[swz64_fp32(32 + ar1, 32 + k0)],
                                                     t_fp32[swz64_fp32(32 + ar1, 32 + k0 + 1)]);
                const unsigned a2 = pack_bf16x2_bits(t_fp32[swz64_fp32(32 + ar0, 32 + k8)],
                                                     t_fp32[swz64_fp32(32 + ar0, 32 + k8 + 1)]);
                const unsigned a3 = pack_bf16x2_bits(t_fp32[swz64_fp32(32 + ar1, 32 + k8)],
                                                     t_fp32[swz64_fp32(32 + ar1, 32 + k8 + 1)]);
                const unsigned b0 = pack_bf16x2_bits(scr[k0][col], scr[k0 + 1][col]);
                const unsigned b1 = pack_bf16x2_bits(scr[k8][col], scr[k8 + 1][col]);
                mma_bf16(res[0], res[1], res[2], res[3], a0, a1, a2, a3, b0, b1);
            }
            const int wc = wn * 8 + 2 * lid;
            t_fp32[swz64_fp32(32 + ar0, wc)]     = -res[0];
            t_fp32[swz64_fp32(32 + ar0, wc + 1)] = -res[1];
            t_fp32[swz64_fp32(32 + ar1, wc)]     = -res[2];
            t_fp32[swz64_fp32(32 + ar1, wc + 1)] = -res[3];
        }
        cp_wait<0>();
        __syncthreads();

        // 4. Compute U = M_u @ V_s into u_reg[4] (BF16 m16n8k16) and W = M_w @ K_s into w_s.
        float u_reg[4]{0.0f, 0.0f, 0.0f, 0.0f};
        const int tile_m = warp >> 1;
        const int tile_n = warp & 1;
        {
            const int ar0 = 16 * tile_m + gid;
            const int ar1 = ar0 + 8;
            const int vc  = 8 * tile_n + gid;
            for (int kt = 0; kt <= tile_m; ++kt) {
                const int ac0      = 16 * kt + 2 * lid;
                const int ac1      = ac0 + 1;
                const int ac2      = ac0 + 8;
                const int ac3      = ac2 + 1;
                const float b_ac0  = beta_s[ac0];
                const float b_ac1  = beta_s[ac1];
                const float b_ac2  = beta_s[ac2];
                const float b_ac3  = beta_s[ac3];
                const unsigned a0  = pack_bf16x2_bits(
                    (ar0 >= ac0) ? t_fp32[swz64_fp32(ar0, ac0)] * b_ac0 : 0.0f,
                    (ar0 >= ac1) ? t_fp32[swz64_fp32(ar0, ac1)] * b_ac1 : 0.0f);
                const unsigned a1  = pack_bf16x2_bits(
                    (ar1 >= ac0) ? t_fp32[swz64_fp32(ar1, ac0)] * b_ac0 : 0.0f,
                    (ar1 >= ac1) ? t_fp32[swz64_fp32(ar1, ac1)] * b_ac1 : 0.0f);
                const unsigned a2  = pack_bf16x2_bits(
                    (ar0 >= ac2) ? t_fp32[swz64_fp32(ar0, ac2)] * b_ac2 : 0.0f,
                    (ar0 >= ac3) ? t_fp32[swz64_fp32(ar0, ac3)] * b_ac3 : 0.0f);
                const unsigned a3  = pack_bf16x2_bits(
                    (ar1 >= ac2) ? t_fp32[swz64_fp32(ar1, ac2)] * b_ac2 : 0.0f,
                    (ar1 >= ac3) ? t_fp32[swz64_fp32(ar1, ac3)] * b_ac3 : 0.0f);
                const unsigned vb0 = pack_bf16_u32(v_s[swz16(ac0, vc)], v_s[swz16(ac1, vc)]);
                const unsigned vb1 = pack_bf16_u32(v_s[swz16(ac2, vc)], v_s[swz16(ac3, vc)]);
                mma_bf16(u_reg[0], u_reg[1], u_reg[2], u_reg[3], a0, a1, a2, a3, vb0, vb1);
            }

            float wc[8][4]{};
            const int r0 = 16 * tile_m + gid;
            const int r1 = r0 + 8;
            for (int k_step = 0; k_step <= tile_m; ++k_step) {
                const int k_base   = 16 * k_step;
                const int c0       = k_base + 2 * lid;
                const int c1       = c0 + 1;
                const int c2       = c0 + 8;
                const int c3       = c2 + 1;
                const float bw0    = bw_s[c0];
                const float bw1    = bw_s[c1];
                const float bw2    = bw_s[c2];
                const float bw3    = bw_s[c3];
                const float t00    = (r0 >= c0) ? t_fp32[swz64_fp32(r0, c0)] * bw0 : 0.0f;
                const float t01    = (r0 >= c1) ? t_fp32[swz64_fp32(r0, c1)] * bw1 : 0.0f;
                const float t10    = (r1 >= c0) ? t_fp32[swz64_fp32(r1, c0)] * bw0 : 0.0f;
                const float t11    = (r1 >= c1) ? t_fp32[swz64_fp32(r1, c1)] * bw1 : 0.0f;
                const float t02    = (r0 >= c2) ? t_fp32[swz64_fp32(r0, c2)] * bw2 : 0.0f;
                const float t03    = (r0 >= c3) ? t_fp32[swz64_fp32(r0, c3)] * bw3 : 0.0f;
                const float t12    = (r1 >= c2) ? t_fp32[swz64_fp32(r1, c2)] * bw2 : 0.0f;
                const float t13    = (r1 >= c3) ? t_fp32[swz64_fp32(r1, c3)] * bw3 : 0.0f;
                const unsigned a0  = pack_bf16x2(t00, t01);
                const unsigned a1  = pack_bf16x2(t10, t11);
                const unsigned a2  = pack_bf16x2(t02, t03);
                const unsigned a3  = pack_bf16x2(t12, t13);
                const int kr       = k_base + (lane & 7) + ((lane >> 4) << 3);
                const int kc_off   = tile_n * 64 + (((lane >> 3) & 1) << 3);
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    unsigned b0, b1, b2, b3;
                    ldmatrix_x4_t(b0, b1, b2, b3, smem_u32(k_s + swz128(kr, kc_off + 16 * p)));
                    mma_bf16(wc[2 * p][0], wc[2 * p][1], wc[2 * p][2], wc[2 * p][3], a0, a1, a2,
                             a3, b0, b2);
                    mma_bf16(wc[2 * p + 1][0], wc[2 * p + 1][1], wc[2 * p + 1][2],
                             wc[2 * p + 1][3], a0, a1, a2, a3, b1, b3);
                }
            }
            // Wait for all warps to finish reading t_fp32 before w_s overwrites kOffBuf + 0.
            __syncthreads();
#pragma unroll
            for (int jj = 0; jj < 8; ++jj) {
                const int n_blk = tile_n * 8 + jj;
                const int c0    = 8 * n_blk + 2 * lid;
                *reinterpret_cast<__nv_bfloat162*>(w_s + swz128(r0, c0)) =
                    __floats2bfloat162_rn(wc[jj][0], wc[jj][1]);
                *reinterpret_cast<__nv_bfloat162*>(w_s + swz128(r1, c0)) =
                    __floats2bfloat162_rn(wc[jj][2], wc[jj][3]);
            }
            __syncthreads();
        }

        // 5. Compute V_new = U - W @ S^T in FP32 SMEM and BF16 V_dec in v_s (reused from Step 4).
        {
            float ws_acc[4]{0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int k_step = 0; k_step < 8; ++k_step) {
                unsigned a0, a1, a2, a3, b0, b1;
                const int ar = 16 * tile_m + (lane & 15);
                const int ac = 16 * k_step + ((lane >> 4) & 1) * 8;
                ldmatrix_x4(a0, a1, a2, a3, smem_u32(w_s + swz128(ar, ac)));
                const int br = 8 * tile_n + (lane & 7);
                const int bc = 16 * k_step + ((lane >> 3) & 1) * 8;
                ldmatrix_x2(b0, b1, smem_u32(s_s + swz128(br, bc)));
                mma_bf16(ws_acc[0], ws_acc[1], ws_acc[2], ws_acc[3], a0, a1, a2, a3, b0, b1);
            }
            const int r0      = 16 * tile_m + gid;
            const int r1      = r0 + 8;
            const int c0      = 8 * tile_n + 2 * lid;
            const bool v0     = (t_base + r0) < valid_tokens;
            const bool v1     = (t_base + r1) < valid_tokens;
            const float d0    = v0 ? (u_reg[0] - ws_acc[0]) : 0.0f;
            const float d1    = v0 ? (u_reg[1] - ws_acc[1]) : 0.0f;
            const float d2    = v1 ? (u_reg[2] - ws_acc[2]) : 0.0f;
            const float d3    = v1 ? (u_reg[3] - ws_acc[3]) : 0.0f;
            const float g_end = g_cum[BT - 1];
            const float dec0  = v0 ? exp2_approx((g_end - g_cum[r0]) * kLog2E) : 0.0f;
            const float dec1  = v1 ? exp2_approx((g_end - g_cum[r1]) * kLog2E) : 0.0f;
            *reinterpret_cast<float2*>(vnew_fp32 + swz16_fp32(r0, c0)) = make_float2(d0, d1);
            *reinterpret_cast<float2*>(vnew_fp32 + swz16_fp32(r1, c0)) = make_float2(d2, d3);
            *reinterpret_cast<__nv_bfloat162*>(v_s + swz16(r0, c0)) =
                __floats2bfloat162_rn(d0 * dec0, d1 * dec0);
            *reinterpret_cast<__nv_bfloat162*>(v_s + swz16(r1, c0)) =
                __floats2bfloat162_rn(d2 * dec1, d3 * dec1);
        }
        __syncthreads();

        // 6. Load Q [BT, 128] into q_s (overwriting w_s), compute inter = Q@S^T and
        // causal P = tril(Q@K^T)*exp_g in registers, then materialize FP32 P in t_fp32.
        load_qk_tile(q_s, q, t_base, valid_tokens, h_qk, H_qk, normalize_qk, tid);
        __syncthreads();

        float inter[4]{0.0f, 0.0f, 0.0f, 0.0f};
        {
#pragma unroll
            for (int k_step = 0; k_step < 8; ++k_step) {
                unsigned a0, a1, a2, a3, b0, b1;
                const int ar = 16 * tile_m + (lane & 15);
                const int ac = 16 * k_step + ((lane >> 4) & 1) * 8;
                ldmatrix_x4(a0, a1, a2, a3, smem_u32(q_s + swz128(ar, ac)));
                const int br = 8 * tile_n + (lane & 7);
                const int bc = 16 * k_step + ((lane >> 3) & 1) * 8;
                ldmatrix_x2(b0, b1, smem_u32(s_s + swz128(br, bc)));
                mma_bf16(inter[0], inter[1], inter[2], inter[3], a0, a1, a2, a3, b0, b1);
            }
            float p_reg[3][4]{};
#pragma unroll
            for (int i = 0; i < 3; ++i) {
                const int idx = warp + i * kWarps;
                if (idx < 20) {
                    const int m_blk = kLowerTiles[idx][0];
                    const int n_blk = kLowerTiles[idx][1];
#pragma unroll
                    for (int k_step = 0; k_step < 8; ++k_step) {
                        unsigned a0, a1, a2, a3, b0, b1;
                        const int ar = 16 * m_blk + (lane & 15);
                        const int ac = 16 * k_step + ((lane >> 4) & 1) * 8;
                        ldmatrix_x4(a0, a1, a2, a3, smem_u32(q_s + swz128(ar, ac)));
                        const int br = 8 * n_blk + (lane & 7);
                        const int bc = 16 * k_step + ((lane >> 3) & 1) * 8;
                        ldmatrix_x2(b0, b1, smem_u32(k_s + swz128(br, bc)));
                        mma_bf16(p_reg[i][0], p_reg[i][1], p_reg[i][2], p_reg[i][3], a0, a1, a2,
                                 a3, b0, b1);
                    }
                }
            }
            // Wait for all warps to finish reading q_s before writing FP32 P into t_fp32.
            __syncthreads();
#pragma unroll
            for (int i = 0; i < 3; ++i) {
                const int idx = warp + i * kWarps;
                if (idx < 20) {
                    const int m_blk = kLowerTiles[idx][0];
                    const int n_blk = kLowerTiles[idx][1];
                    const int r0    = 16 * m_blk + gid;
                    const int r1    = r0 + 8;
                    const int c0    = 8 * n_blk + 2 * lid;
                    const int c1    = c0 + 1;
                    const float gr0 = g_cum[r0], gr1 = g_cum[r1];
                    const float gc0 = g_cum[c0], gc1 = g_cum[c1];
                    t_fp32[swz64_fp32(r0, c0)] =
                        (r0 >= c0) ? (p_reg[i][0] * exp2_approx((gr0 - gc0) * kLog2E)) : 0.0f;
                    t_fp32[swz64_fp32(r0, c1)] =
                        (r0 >= c1) ? (p_reg[i][1] * exp2_approx((gr0 - gc1) * kLog2E)) : 0.0f;
                    t_fp32[swz64_fp32(r1, c0)] =
                        (r1 >= c0) ? (p_reg[i][2] * exp2_approx((gr1 - gc0) * kLog2E)) : 0.0f;
                    t_fp32[swz64_fp32(r1, c1)] =
                        (r1 >= c1) ? (p_reg[i][3] * exp2_approx((gr1 - gc1) * kLog2E)) : 0.0f;
                }
            }
        }
        __syncthreads();

        // 7. Compute O = scale * (exp(g_cum) * (Q @ S^T) + P @ V_new) via BF16 m16n8k16 and store out.
        {
            float intra[4]{0.0f, 0.0f, 0.0f, 0.0f};
            const int ar0 = 16 * tile_m + gid;
            const int ar1 = ar0 + 8;
            const int vc  = 8 * tile_n + gid;
            for (int kt = 0; kt <= tile_m; ++kt) {
                const int ac0      = 16 * kt + 2 * lid;
                const int ac1      = ac0 + 1;
                const int ac2      = ac0 + 8;
                const int ac3      = ac2 + 1;
                const unsigned ua0 = pack_bf16x2_bits(t_fp32[swz64_fp32(ar0, ac0)],
                                                      t_fp32[swz64_fp32(ar0, ac1)]);
                const unsigned ua1 = pack_bf16x2_bits(t_fp32[swz64_fp32(ar1, ac0)],
                                                      t_fp32[swz64_fp32(ar1, ac1)]);
                const unsigned ua2 = pack_bf16x2_bits(t_fp32[swz64_fp32(ar0, ac2)],
                                                      t_fp32[swz64_fp32(ar0, ac3)]);
                const unsigned ua3 = pack_bf16x2_bits(t_fp32[swz64_fp32(ar1, ac2)],
                                                      t_fp32[swz64_fp32(ar1, ac3)]);
                const unsigned ub0 = pack_bf16x2_bits(vnew_fp32[swz16_fp32(ac0, vc)],
                                                      vnew_fp32[swz16_fp32(ac1, vc)]);
                const unsigned ub1 = pack_bf16x2_bits(vnew_fp32[swz16_fp32(ac2, vc)],
                                                      vnew_fp32[swz16_fp32(ac3, vc)]);
                mma_bf16(intra[0], intra[1], intra[2], intra[3], ua0, ua1, ua2, ua3, ub0, ub1);
            }
            const int r0            = 16 * tile_m + gid;
            const int r1            = r0 + 8;
            const int c0            = 8 * tile_n + 2 * lid;
            const std::int64_t tok0 = t_base + r0;
            const std::int64_t tok1 = t_base + r1;
            const float e0          = g_exp_s[r0];
            const float e1          = g_exp_s[r1];
            if (tok0 < valid_tokens) {
                const float o0 = scale * fmaf(e0, inter[0], intra[0]);
                const float o1 = scale * fmaf(e0, inter[1], intra[1]);
                *reinterpret_cast<__nv_bfloat162*>(
                    out + (tok0 * H_v + h_v) * kStateDim + dv_base + c0) =
                    __floats2bfloat162_rn(o0, o1);
            }
            if (tok1 < valid_tokens) {
                const float o2 = scale * fmaf(e1, inter[2], intra[2]);
                const float o3 = scale * fmaf(e1, inter[3], intra[3]);
                *reinterpret_cast<__nv_bfloat162*>(
                    out + (tok1 * H_v + h_v) * kStateDim + dv_base + c0) =
                    __floats2bfloat162_rn(o2, o3);
            }
        }

        // 8. State update: S_next = exp(g_cum[63]) * S + V_dec^T @ K via native BF16 m16n8k16 MMA.
        if (chunk + 1 < num_chunks || state_out != nullptr) {
            const float end_decay = g_exp_s[BT - 1];
#pragma unroll
            for (int nb = 0; nb < 2; ++nb) {
#pragma unroll
                for (int f = 0; f < 4; ++f) { S_reg[nb][f] *= end_decay; }
            }

#pragma unroll
            for (int k_step = 0; k_step < 4; ++k_step) {
                const int v_row = 16 * k_step + (lane & 7) + ((lane >> 4) << 3);
                const int v_col = ((lane >> 3) & 1) << 3;
                unsigned va0, va1, va2, va3;
                ldmatrix_x4_t(va0, va1, va2, va3, smem_u32(v_s + swz16(v_row, v_col)));
                const int k_row = 16 * k_step + (lane & 7) + ((lane >> 4) << 3);
                const int k_col = 16 * warp + (((lane >> 3) & 1) << 3);
                unsigned vb0, vb1, vb2, vb3;
                ldmatrix_x4_t(vb0, vb1, vb2, vb3, smem_u32(k_s + swz128(k_row, k_col)));
                mma_bf16(S_reg[0][0], S_reg[0][1], S_reg[0][2], S_reg[0][3], va0, va1, va2, va3,
                         vb0, vb2);
                mma_bf16(S_reg[1][0], S_reg[1][1], S_reg[1][2], S_reg[1][3], va0, va1, va2, va3,
                         vb1, vb3);
            }

            const int dv0 = gid;
            const int dv1 = gid + 8;
            if (chunk + 1 < num_chunks) {
                // Round intermediate chunk boundary state to BF16 so multi-chunk parity
                // matches chunk-64 split invocations bit-for-bit.
#pragma unroll
                for (int nb = 0; nb < 2; ++nb) {
                    const int k_col = 16 * warp + 8 * nb + 2 * lid;
                    const __nv_bfloat162 p01 = __floats2bfloat162_rn(S_reg[nb][0], S_reg[nb][1]);
                    const __nv_bfloat162 p23 = __floats2bfloat162_rn(S_reg[nb][2], S_reg[nb][3]);
                    const float2 f01         = __bfloat1622float2(p01);
                    const float2 f23         = __bfloat1622float2(p23);
                    S_reg[nb][0]             = f01.x;
                    S_reg[nb][1]             = f01.y;
                    S_reg[nb][2]             = f23.x;
                    S_reg[nb][3]             = f23.y;
                    *reinterpret_cast<__nv_bfloat162*>(s_s + swz128(dv0, k_col)) = p01;
                    *reinterpret_cast<__nv_bfloat162*>(s_s + swz128(dv1, k_col)) = p23;
                }
                __syncthreads();
            } else if (state_out != nullptr) {
                const std::int64_t state_head_base =
                    static_cast<std::int64_t>(h_v) * kStateDim * kStateDim;
#pragma unroll
                for (int nb = 0; nb < 2; ++nb) {
                    const int k_col = 16 * warp + 8 * nb + 2 * lid;
                    *reinterpret_cast<__nv_bfloat162*>(
                        state_out + state_head_base +
                        static_cast<std::int64_t>(dv_base + dv0) * kStateDim + k_col) =
                        __floats2bfloat162_rn(S_reg[nb][0], S_reg[nb][1]);
                    *reinterpret_cast<__nv_bfloat162*>(
                        state_out + state_head_base +
                        static_cast<std::int64_t>(dv_base + dv1) * kStateDim + k_col) =
                        __floats2bfloat162_rn(S_reg[nb][2], S_reg[nb][3]);
                }
            }
        }
    }

    __threadfence();
    __syncthreads();
    pdl::trigger_dependents();
}

} // namespace sinfer::ops::detail::gated_delta_net::chunked::fused
