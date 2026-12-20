#pragma once

// Direct M=1..8 GEMV/small-M kernel over Marlin-repacked NVFP4_A16 tiles (MarlinTiles).
// Reads 16x64 code tiles (128 uint32 words = 32 uint4 loads, 100% coalesced per warp)
// and contiguous 64-byte S0E5M3 scale lines with no c_tmp spin-wait locks.

#include "ops/linear/nvfp4/nvfp4_codec.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace sinfer::ops::detail {

__device__ __forceinline__ float marlin_s0e5m3_to_float(std::uint8_t byte) {
    const std::uint16_t hbits = static_cast<std::uint16_t>(byte) << 7;
    return __half2float(__ushort_as_half(hbits)) * 0x1p-7F;
}

template <int M, int WarpsPerCta, bool SplitKAtomic>
__global__ __launch_bounds__(WarpsPerCta * 32)
void marlin_nvfp4_small_m_kernel(const __nv_bfloat16* __restrict__ x,
                                 const uint4* __restrict__ b_packed_tiles,
                                 const std::uint8_t* __restrict__ b_scales,
                                 const float* __restrict__ global_scale_ptr,
                                 __nv_bfloat16* __restrict__ out,
                                 float* __restrict__ atomic_accum,
                                 int* __restrict__ atomic_done,
                                 int n, int k, int k_splits) {
    const int n_tiles   = n / 64;
    const int k_tiles   = k / 16;
    const int n_tile    = static_cast<int>(blockIdx.x);
    const int k_split   = SplitKAtomic ? static_cast<int>(blockIdx.y) : 0;
    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int tc_col    = lane >> 2;          // 0..7
    const int tc_row    = (lane & 3) * 2;     // 0, 2, 4, 6

    const int kt_per_split = SplitKAtomic ? ((k_tiles + k_splits - 1) / k_splits) : k_tiles;
    const int kt_begin     = k_split * kt_per_split + warp;
    const int kt_end       = SplitKAtomic ? min(k_tiles, (k_split + 1) * kt_per_split) : k_tiles;

    float acc[M][4][2] = {};

    const std::uint8_t* tile_scale_base = b_scales + static_cast<std::int64_t>(n_tile) * 64;
    const std::int64_t scale_k_stride   = static_cast<std::int64_t>(n);
    const int sc_word_off               = tc_col * 8;

#pragma unroll 4
    for (int kt = kt_begin; kt < kt_end; kt += WarpsPerCta) {
        const std::int64_t tile_idx = static_cast<std::int64_t>(kt) * n_tiles + n_tile;
        uint4 wv;
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(wv.x), "=r"(wv.y), "=r"(wv.z), "=r"(wv.w)
                     : "l"(b_packed_tiles + tile_idx * 32 + lane));
        const std::uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};

        const std::uint8_t* sp =
            tile_scale_base + static_cast<std::int64_t>(kt) * scale_k_stride + sc_word_off;
        const std::uint32_t sw0 = __ldg(reinterpret_cast<const std::uint32_t*>(sp));
        const std::uint32_t sw1 = __ldg(reinterpret_cast<const std::uint32_t*>(sp + 4));
        const float sc[4][2] = {
            {marlin_s0e5m3_to_float(static_cast<std::uint8_t>(sw0 & 0xFFu)),
             marlin_s0e5m3_to_float(static_cast<std::uint8_t>((sw0 >> 16) & 0xFFu))},
            {marlin_s0e5m3_to_float(static_cast<std::uint8_t>((sw0 >> 8) & 0xFFu)),
             marlin_s0e5m3_to_float(static_cast<std::uint8_t>((sw0 >> 24) & 0xFFu))},
            {marlin_s0e5m3_to_float(static_cast<std::uint8_t>(sw1 & 0xFFu)),
             marlin_s0e5m3_to_float(static_cast<std::uint8_t>((sw1 >> 16) & 0xFFu))},
            {marlin_s0e5m3_to_float(static_cast<std::uint8_t>((sw1 >> 8) & 0xFFu)),
             marlin_s0e5m3_to_float(static_cast<std::uint8_t>((sw1 >> 24) & 0xFFu))},
        };

        const int ka = kt * 16 + tc_row;
        const int kb = ka + 8;

        float wt[4][2][4];
#pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            const std::uint32_t w = words[wi];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
            unsigned h0, h1, h2, h3;
            asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0,b1,b2,b3}, %4;\n"
                "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
                "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
                "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
                "  cvt.rn.f16x2.e2m1x2 %3, b3; }"
                : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
                : "r"(w));
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
            const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
#else
            const float2 f0 = decode_nvfp4_e2m1x2(static_cast<std::uint8_t>(w & 0xFFu));
            const float2 f1 = decode_nvfp4_e2m1x2(static_cast<std::uint8_t>((w >> 8) & 0xFFu));
            const float2 f2 = decode_nvfp4_e2m1x2(static_cast<std::uint8_t>((w >> 16) & 0xFFu));
            const float2 f3 = decode_nvfp4_e2m1x2(static_cast<std::uint8_t>((w >> 24) & 0xFFu));
#endif
            // pack_idx={0,2,4,6,1,3,5,7}: b0=(col0,ka/kb), b1=(col1,ka/kb), b2=(col0,ka+1/kb+1), b3=(col1,ka+1/kb+1).
            wt[wi][0][0] = f0.x; wt[wi][0][1] = f0.y; wt[wi][0][2] = f2.x; wt[wi][0][3] = f2.y;
            wt[wi][1][0] = f1.x; wt[wi][1][1] = f1.y; wt[wi][1][2] = f3.x; wt[wi][1][3] = f3.y;
        }

#pragma unroll
        for (int m = 0; m < M; ++m) {
            const __nv_bfloat16* xm = x + static_cast<std::int64_t>(m) * k;
            const float2 xab =
                __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xm + ka));
            const float2 xcd =
                __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xm + kb));
            const float xa = xab.x, xc = xab.y, xb = xcd.x, xd = xcd.y;
#pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                const float g0 = fmaf(
                    wt[wi][0][0], xa,
                    fmaf(wt[wi][0][1], xb, fmaf(wt[wi][0][2], xc, wt[wi][0][3] * xd)));
                const float g1 = fmaf(
                    wt[wi][1][0], xa,
                    fmaf(wt[wi][1][1], xb, fmaf(wt[wi][1][2], xc, wt[wi][1][3] * xd)));
                acc[m][wi][0] = fmaf(g0, sc[wi][0], acc[m][wi][0]);
                acc[m][wi][1] = fmaf(g1, sc[wi][1], acc[m][wi][1]);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < M; ++m) {
#pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
#pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                float v = acc[m][wi][pair];
                v += __shfl_down_sync(0xffffffffu, v, 2, 4);
                v += __shfl_down_sync(0xffffffffu, v, 1, 4);
                acc[m][wi][pair] = v;
            }
        }
    }

    __shared__ float smem[M][WarpsPerCta][64];
    if ((lane & 3) == 0) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
#pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                smem[m][warp][wi * 16 + tc_col]     = acc[m][wi][0];
                smem[m][warp][wi * 16 + tc_col + 8] = acc[m][wi][1];
            }
        }
    }
    __syncthreads();

    if constexpr (!SplitKAtomic) {
        const float gs = __ldg(global_scale_ptr) * 0x1p-119F;
        for (int idx = tid; idx < M * 64; idx += WarpsPerCta * 32) {
            const int m = idx >> 6;
            const int c = idx & 63;
            float sum   = 0.0F;
#pragma unroll
            for (int w = 0; w < WarpsPerCta; ++w) { sum += smem[m][w][c]; }
            out[static_cast<std::int64_t>(m) * n + n_tile * 64 + c] =
                __float2bfloat16_rn(sum * gs);
        }
    } else {
        for (int idx = tid; idx < M * 64; idx += WarpsPerCta * 32) {
            const int m = idx >> 6;
            const int c = idx & 63;
            float sum   = 0.0F;
#pragma unroll
            for (int w = 0; w < WarpsPerCta; ++w) { sum += smem[m][w][c]; }
            atomicAdd(&atomic_accum[static_cast<std::int64_t>(m) * n + n_tile * 64 + c], sum);
        }
        __syncthreads();
        __threadfence();
        __shared__ bool is_last;
        if (tid == 0) {
            const int prev = atomicAdd(&atomic_done[n_tile], 1);
            is_last        = (prev == k_splits - 1);
            if (is_last) { atomic_done[n_tile] = 0; }
        }
        __syncthreads();
        if (is_last) {
            const float gs = __ldg(global_scale_ptr) * 0x1p-119F;
            for (int idx = tid; idx < M * 64; idx += WarpsPerCta * 32) {
                const int m             = idx >> 6;
                const int c             = idx & 63;
                const std::int64_t oidx = static_cast<std::int64_t>(m) * n + n_tile * 64 + c;
                const float total       = atomic_accum[oidx];
                atomic_accum[oidx]      = 0.0F;
                out[oidx]               = __float2bfloat16_rn(total * gs);
            }
        }
    }
}

} // namespace sinfer::ops::detail
