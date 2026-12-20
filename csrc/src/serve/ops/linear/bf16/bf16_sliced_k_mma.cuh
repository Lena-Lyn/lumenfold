#pragma once

// Generic BF16 small-T (T in [2, 16]) sliced-K m16n8k16 MMA kernel (runtime N, K; K % 256 == 0,
// N % 16 == 0). Replaces slow 1-warp/CTA cutlass_80_wmma_bf16 kernels on small/medium BF16
// projections (e.g. DFlash2 conv_a/conv_f & selector_projection) with 4-warp/CTA cp.async
// double-buffered m16n8k16 Tensor Core MMA, zero workspace, zero Stream-K barriers.

#include "core/pdl.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace sinfer::ops::detail {

__device__ __forceinline__ int bf16_sk_swizzle(int row, int col_bf16) {
    // 64 BF16s (128 B) per warp row slice: 8-BF16 (16 B) XOR swizzle.
    return col_bf16 ^ ((row & 7) << 3);
}

template <int TileTokens, int RowTiles, int Stages>
__global__ __launch_bounds__(128, 2) void bf16_sliced_k_mma_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    std::int32_t rows, std::int32_t k_dim, std::int32_t tokens,
    __nv_bfloat16* __restrict__ out) {
    constexpr int kWarps      = 4;
    constexpr int kTileK      = 64;
    constexpr int kBlockK     = kWarps * kTileK;
    constexpr int kBlockRows  = 16 * RowTiles;
    constexpr int kTokenMmas  = TileTokens / 8;

    union SharedStorage {
        struct {
            alignas(16) __nv_bfloat16 w_s[Stages][kWarps][kBlockRows * kTileK];
            alignas(16) __nv_bfloat16 x_s[Stages][kWarps][TileTokens * kTileK];
        } st;
        alignas(16) float partial[kWarps * RowTiles * kTokenMmas * 32 * 4];
    };
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto& shared = *reinterpret_cast<SharedStorage*>(smem_raw);

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int lid  = lane & 3;
    const int row0 = static_cast<int>(blockIdx.x) * kBlockRows;
    const int groups = k_dim / kBlockK;
    const int warp_k0 = warp * kTileK;

    auto issue_w = [&](int stage, int g_idx) {
        const int gk0 = g_idx * kBlockK + warp_k0;
        constexpr int kWItems = kBlockRows * (kTileK / 8);
        for (int it = lane; it < kWItems; it += 32) {
            const int r  = it / (kTileK / 8);
            const int k8 = it - r * (kTileK / 8);
            const int parent = row0 + r;
            const bool live_r = parent < rows;
            cp_async_zfill<16, Cache::cg>(
                &shared.st.w_s[stage][warp][r * kTileK + bf16_sk_swizzle(r, k8 * 8)],
                w + static_cast<std::int64_t>(live_r ? parent : 0) * k_dim + gk0 + k8 * 8,
                live_r ? 16 : 0);
        }
    };
    auto issue_x = [&](int stage, int g_idx) {
        const int gk0 = g_idx * kBlockK + warp_k0;
        constexpr int kXItems = TileTokens * (kTileK / 8);
        for (int it = lane; it < kXItems; it += 32) {
            const int t  = it / (kTileK / 8);
            const int k8 = it - t * (kTileK / 8);
            const bool live_t = t < tokens;
            cp_async_zfill<16, Cache::ca>(
                &shared.st.x_s[stage][warp][t * kTileK + bf16_sk_swizzle(t, k8 * 8)],
                x + static_cast<std::int64_t>(live_t ? t : 0) * k_dim + gk0 + k8 * 8,
                live_t ? 16 : 0);
        }
    };
    auto issue_stage = [&](int stage, int g_idx) {
        issue_w(stage, g_idx);
        issue_x(stage, g_idx);
        cp_commit();
    };

#pragma unroll
    for (int s = 0; s < Stages; ++s) {
        if (s < groups) { issue_w(s, s); }
    }
    sinfer::pdl::wait_for_dependencies();
    sinfer::pdl::trigger_dependents();
#pragma unroll
    for (int s = 0; s < Stages; ++s) {
        if (s < groups) {
            issue_x(s, s);
            cp_commit();
        }
    }

    const int a_row_off = lane & 15;
    const int a_k_off   = ((lane >> 4) & 1) << 3;
    const int b_row     = lane & 7;
    const int b_k_off   = ((lane >> 3) & 1) << 3;
    float acc[RowTiles][kTokenMmas][4] = {};

    for (int g_idx = 0; g_idx < groups; ++g_idx) {
        const int stage = g_idx % Stages;
        if (g_idx + Stages - 1 < groups) {
            cp_wait<Stages - 1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < kTileK / 16; ++ks) {
            unsigned b0[kTokenMmas], b1[kTokenMmas];
#pragma unroll
            for (int tm = 0; tm < kTokenMmas; ++tm) {
                const int tr = tm * 8 + b_row;
                ldmatrix_x2(b0[tm], b1[tm],
                            smem_addr(&shared.st.x_s[stage][warp]
                                      [tr * kTileK + bf16_sk_swizzle(tr, ks * 16 + b_k_off)]));
            }
#pragma unroll
            for (int rt = 0; rt < RowTiles; ++rt) {
                const int rr = rt * 16 + a_row_off;
                unsigned a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3,
                            smem_addr(&shared.st.w_s[stage][warp]
                                      [rr * kTileK + bf16_sk_swizzle(rr, ks * 16 + a_k_off)]));
#pragma unroll
                for (int tm = 0; tm < kTokenMmas; ++tm) {
                    mma_bf16(acc[rt][tm][0], acc[rt][tm][1], acc[rt][tm][2], acc[rt][tm][3],
                             a0, a1, a2, a3, b0[tm], b1[tm]);
                }
            }
        }
        __syncthreads();
        const int next = g_idx + Stages;
        if (next < groups) { issue_stage(stage, next); }
    }

    __syncthreads();
    float* const partial = shared.partial;
    auto slot = [&](int w_idx, int rt, int tm) -> float* {
        return partial + (((w_idx * RowTiles + rt) * kTokenMmas + tm) * 32 + lane) * 4;
    };
#pragma unroll
    for (int rt = 0; rt < RowTiles; ++rt)
#pragma unroll
        for (int tm = 0; tm < kTokenMmas; ++tm)
            store_vec(slot(warp, rt, tm),
                      make_float4(acc[rt][tm][0], acc[rt][tm][1], acc[rt][tm][2], acc[rt][tm][3]));
    __syncthreads();

    if (warp == 0) {
#pragma unroll
        for (int rt = 0; rt < RowTiles; ++rt) {
            const int row_a = row0 + rt * 16 + gid;
            const int row_b = row_a + 8;
#pragma unroll
            for (int tm = 0; tm < kTokenMmas; ++tm) {
                float4 s = load_vec<float4>(slot(0, rt, tm));
#pragma unroll
                for (int w_idx = 1; w_idx < kWarps; ++w_idx) {
                    const float4 v = load_vec<float4>(slot(w_idx, rt, tm));
                    s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
                }
                const int t0 = tm * 8 + 2 * lid;
                if (t0 < tokens) {
                    if (row_a < rows) { out[static_cast<std::int64_t>(t0) * rows + row_a] = __float2bfloat16_rn(s.x); }
                    if (row_b < rows) { out[static_cast<std::int64_t>(t0) * rows + row_b] = __float2bfloat16_rn(s.z); }
                }
                if (t0 + 1 < tokens) {
                    if (row_a < rows) { out[static_cast<std::int64_t>(t0 + 1) * rows + row_a] = __float2bfloat16_rn(s.y); }
                    if (row_b < rows) { out[static_cast<std::int64_t>(t0 + 1) * rows + row_b] = __float2bfloat16_rn(s.w); }
                }
            }
        }
    }
}

} // namespace sinfer::ops::detail
