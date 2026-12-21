#pragma once

// Blackwell (sm_120a) TMA-staged NVFP4 W4A16 wide window GEMM & fused SwiGLU kernel (T in [2, 16]).
//
// Design (RTX 5090, 170 SMs):
//   - RS=64/128, MW=2 (reuses each activation load across 2 weight tiles, halves/quarters 512 B
//     M128x4 scale-line amplification), CS=1, NT=1 (T<=8) or NT=2 (T<=16), ST=2.
//   - Full-chunk kAhead activation double-buffering (AM2): overlaps __ldg(x) for chunk i+1
//     with TMA wait and MMA for chunk i (~1.43x-1.56x faster than non-prefetched loop).
//   - Deterministic Split-K (KS=3 or KS=6) with preallocated per-slot L2 partials + coalesced
//     float4 reduction in exact slice order 0..KS-1 (zero tickets, zero atomics, CUDA Graph safe).
//   - SwiGLU uses KS=1 (624 -> 312 CTAs at RS=64, 2 CTAs/SM) fusing SiLU*mul in shared memory
//     with zero partials buffer and zero intermediate activation traffic.

#include "core/pdl.cuh"
#include "ops/common/mma.cuh"
#include "ops/linear/nvfp4/nvfp4_codec.cuh"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace sinfer::ops::detail {

struct alignas(64) Nvfp4WgMap {
    unsigned long long w[16];
};
static_assert(sizeof(Nvfp4WgMap) == sizeof(CUtensorMap));

struct Nvfp4WgSplitDest4 {
    __nv_bfloat16* ptr[4];
    std::int32_t offset[4];
    std::int32_t rows[4];
    std::int32_t count;
};

__device__ __forceinline__ unsigned wg_smem_u32(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void wg_mbar_expect_tx(unsigned long long* bar, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :
                 : "r"(wg_smem_u32(bar)), "r"(bytes)
                 : "memory");
}

__device__ __forceinline__ void wg_mbar_wait(unsigned long long* bar, unsigned phase) {
    constexpr unsigned kSuspendTicks = 0x989680U;
    asm volatile("{\n"
                 "  .reg .pred done;\n"
                 "  WG_W_%=:\n"
                 "  mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1, %2;\n"
                 "  @done bra WG_D_%=;\n"
                 "  bra WG_W_%=;\n"
                 "  WG_D_%=:\n"
                 "}\n"
                 :
                 : "r"(wg_smem_u32(bar)), "r"(phase), "r"(kSuspendTicks)
                 : "memory");
}

__device__ __forceinline__ void wg_tma_2d(void* dst, const Nvfp4WgMap* map, int c0, int c1,
                                          unsigned long long* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3}], [%4];"
                 :
                 : "r"(wg_smem_u32(dst)), "l"(map), "r"(c0), "r"(c1), "r"(wg_smem_u32(bar))
                 : "memory");
}

__device__ __forceinline__ void wg_bulk_copy(void* dst, const void* src, unsigned bytes,
                                             unsigned long long* bar) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1], %2, [%3];"
                 :
                 : "r"(wg_smem_u32(dst)), "l"(src), "r"(bytes), "r"(wg_smem_u32(bar))
                 : "memory");
}

__device__ __forceinline__ __half2 wg_e4m3_scale_h2(std::uint8_t s) {
    const std::uint16_t raw2 = static_cast<std::uint16_t>(s) | (static_cast<std::uint16_t>(s) << 8);
    const __half2_raw hr =
        __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw2), __NV_E4M3);
    return *reinterpret_cast<const __half2*>(&hr);
}

__device__ __forceinline__ void wg_e2m1x8_to_bf16x2_scaled(unsigned packed4, __half2 scale_h2,
                                                          unsigned (&out)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    unsigned h01, h23, h45, h67;
    asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3; }"
        : "=r"(h01), "=r"(h23), "=r"(h45), "=r"(h67)
        : "r"(packed4));
    const __half2 p0 = __hmul2(*reinterpret_cast<const __half2*>(&h01), scale_h2);
    const __half2 p1 = __hmul2(*reinterpret_cast<const __half2*>(&h23), scale_h2);
    const __half2 p2 = __hmul2(*reinterpret_cast<const __half2*>(&h45), scale_h2);
    const __half2 p3 = __hmul2(*reinterpret_cast<const __half2*>(&h67), scale_h2);
    const __nv_bfloat162 b0 = __float22bfloat162_rn(__half22float2(p0));
    const __nv_bfloat162 b1 = __float22bfloat162_rn(__half22float2(p1));
    const __nv_bfloat162 b2 = __float22bfloat162_rn(__half22float2(p2));
    const __nv_bfloat162 b3 = __float22bfloat162_rn(__half22float2(p3));
    out[0] = *reinterpret_cast<const unsigned*>(&b0);
    out[1] = *reinterpret_cast<const unsigned*>(&b1);
    out[2] = *reinterpret_cast<const unsigned*>(&b2);
    out[3] = *reinterpret_cast<const unsigned*>(&b3);
#else
    (void)scale_h2;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 v = decode_nvfp4_e2m1x2(static_cast<std::uint8_t>((packed4 >> (8 * i)) & 0xFFU));
        const __nv_bfloat162 b = __floats2bfloat162_rn(v.x, v.y);
        out[i] = *reinterpret_cast<const unsigned*>(&b);
    }
#endif
}

template <int RS, int MW, int ST, int NT, int CS, bool SwiGLU>
struct Nvfp4WgCfg {
    static constexpr int kCH        = 256;
    static constexpr int kCB        = kCH / 2;               // 128 B codes per row per chunk
    static constexpr int kKB        = kCH / 64;              // 4 scale blocks per chunk
    static constexpr int kNM        = SwiGLU ? 2 : 1;
    static constexpr int kMBP       = RS * kCB + kKB * 512;  // 128-row scale lines (512 B * 4)
    static constexpr int kStage     = kNM * kMBP;
    static constexpr int kWarpsPerM = RS / (16 * MW);
    static constexpr int kThreads   = 32 * kNM * kWarpsPerM * CS;
    static constexpr int kCols      = CS * NT * 8;
    static constexpr int kXchgBytes = SwiGLU ? (RS * kCols * 4) : 0;
    // SwiGLU SMEM exchange executes only after all TMA stages finish, so it safely aliases `smem`.
    static constexpr int kSmemBytes = ST * kStage + 1024;

    static_assert(RS == 32 || RS == 64 || RS == 128);
    static_assert(RS % (16 * MW) == 0);
    static_assert(ST >= 2 && ST <= 4);
    static_assert(NT == 1 || NT == 2);
    static_assert(CS == 1 || CS == 2);
    static_assert(kCols <= 32);
    static_assert(kXchgBytes <= ST * kStage);
    static_assert(kSmemBytes <= 99 * 1024);
};

// Grid: (out_rows / RS, KS, 1). When KS > 1, writes coalesced partials [KS, T, out_rows]
// reduced deterministically by nvfp4_window_reduce_ks_kernel<KS, SplitOut>.
template <int RS, int MW, int ST, int NT, int CS, bool SwiGLU, int KS, int MinBlocksPerSm = 2>
__global__ __launch_bounds__(Nvfp4WgCfg<RS, MW, ST, NT, CS, SwiGLU>::kThreads, MinBlocksPerSm)
void nvfp4_window_gemm_tma_kernel(
    const __grid_constant__ Nvfp4WgMap map0,
    const __grid_constant__ Nvfp4WgMap map1,
    const std::uint8_t* __restrict__ sp0,
    const std::uint8_t* __restrict__ sp1,
    float alpha0,
    float alpha1,
    const __nv_bfloat16* __restrict__ x,
    int K,
    int T,
    int out_rows,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ partials) {
    using C = Nvfp4WgCfg<RS, MW, ST, NT, CS, SwiGLU>;
    static_assert(!(SwiGLU && KS > 1), "SwiGLU runs KS=1 directly via SMEM exchange");

    extern __shared__ __align__(128) std::uint8_t smem_raw[];
    std::uint8_t* const smem =
        reinterpret_cast<std::uint8_t*>((reinterpret_cast<std::uintptr_t>(smem_raw) + 1023ULL) &
                                        ~std::uintptr_t{1023});
    __shared__ unsigned long long full[ST];
    float* const xchg = SwiGLU ? reinterpret_cast<float*>(smem) : nullptr;

    const int warp           = static_cast<int>(threadIdx.x) >> 5;
    const int lane           = static_cast<int>(threadIdx.x) & 31;
    const int g              = lane >> 2;
    const int c              = lane & 3;
    const int row0           = static_cast<int>(blockIdx.x) * RS;
    const int ks_id          = (KS > 1) ? static_cast<int>(blockIdx.y) : 0;
    const int total_chunks   = K / C::kCH;
    const int cps            = (total_chunks + KS - 1) / KS;
    const int kc0            = ks_id * cps;
    const int nchunks        = min(cps, max(0, total_chunks - kc0));
    const int scale_row_base = (row0 >> 7) * (K / 64) * 512;

    if (threadIdx.x == 0) {
#pragma unroll
        for (int j = 0; j < ST; ++j) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"
                         :
                         : "r"(wg_smem_u32(&full[j]))
                         : "memory");
        }
        asm volatile("fence.mbarrier_init.release.cluster;" : : : "memory");
    }
    __syncthreads();

    auto issue = [&](int kc_local, int stage) {
        if (threadIdx.x == 0) {
            const int kc = kc0 + kc_local;
            std::uint8_t* const st = smem + stage * C::kStage;
            wg_mbar_expect_tx(&full[stage], C::kNM * C::kMBP);
            asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
            wg_tma_2d(st, &map0, kc * C::kCB, row0, &full[stage]);
            wg_bulk_copy(st + RS * C::kCB, sp0 + scale_row_base + kc * C::kKB * 512,
                         C::kKB * 512, &full[stage]);
            if constexpr (SwiGLU) {
                std::uint8_t* const st1 = st + C::kMBP;
                wg_tma_2d(st1, &map1, kc * C::kCB, row0, &full[stage]);
                wg_bulk_copy(st1 + RS * C::kCB, sp1 + scale_row_base + kc * C::kKB * 512,
                             C::kKB * 512, &full[stage]);
            }
        }
    };

#pragma unroll
    for (int s = 0; s < ST - 1; ++s) {
        if (s < nchunks) { issue(s, s); }
    }
    sinfer::pdl::wait_for_dependencies();
    sinfer::pdl::trigger_dependents();

    const int wl  = warp % (C::kNM * C::kWarpsPerM);
    const int ct0 = (warp / (C::kNM * C::kWarpsPerM)) * NT * 8;
    const int wm  = SwiGLU ? (wl / C::kWarpsPerM) : 0;
    const int rw  = wl % C::kWarpsPerM;

    bool live[NT];
    const __nv_bfloat16* xcol[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const int col = ct0 + t * 8 + g;
        live[t] = col < T;
        xcol[t] = x + static_cast<std::int64_t>(live[t] ? col : 0) * K + kc0 * C::kCH + 16 * c;
    }

    float acc[MW][NT][4];
#pragma unroll
    for (int mt = 0; mt < MW; ++mt)
#pragma unroll
        for (int t = 0; t < NT; ++t)
            acc[mt][t][0] = acc[mt][t][1] = acc[mt][t][2] = acc[mt][t][3] = 0.0F;

    // 1-block (64-K) kAhead double buffer with b-outer / mt-inner loop: cuts live activation
    // registers 4x (128 -> 32 regs for NT=2, 64 -> 16 regs for NT=1), dropping T=16 & T=32
    // kernels from ~210 regs to <=128 regs (0 spills) with bit-identical accumulation order.
    uint4 na[NT], nb[NT];
    auto load_x_block = [&](int ci, int bi) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (live[t]) {
                const __nv_bfloat16* const xp = xcol[t] + ci * C::kCH + bi * 64;
                na[t] = __ldg(reinterpret_cast<const uint4*>(xp));
                nb[t] = __ldg(reinterpret_cast<const uint4*>(xp + 8));
            } else {
                na[t] = make_uint4(0, 0, 0, 0);
                nb[t] = make_uint4(0, 0, 0, 0);
            }
        }
    };
    if (nchunks > 0) { load_x_block(0, 0); }

    for (int i = 0; i < nchunks; ++i) {
        const int iss = i + ST - 1;
        if (iss < nchunks) { issue(iss, iss % ST); }
        const int stage = i % ST;
        wg_mbar_wait(&full[stage], static_cast<unsigned>((i / ST) & 1));
        const std::uint8_t* const sm     = smem + stage * C::kStage + wm * C::kMBP;
        const std::uint8_t* const s_base = sm + RS * C::kCB;

#pragma unroll
        for (int b = 0; b < C::kKB; ++b) {
            uint4 xa[NT], xb[NT];
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                xa[t] = na[t];
                xb[t] = nb[t];
            }
            if (b + 1 < C::kKB) {
                load_x_block(i, b + 1);
            } else if (i + 1 < nchunks) {
                load_x_block(i + 1, 0);
            }
            const std::uint8_t* const ss = s_base + b * 512;
            const int pc                 = 2 * b + (c >> 1);
            const int half               = (c & 1) * 8;
#pragma unroll
            for (int mt = 0; mt < MW; ++mt) {
                const int r0l                = (rw * MW + mt) * 16 + g;
                const int r1l                = r0l + 8;
                const std::uint8_t* const q0 = sm + r0l * C::kCB;
                const std::uint8_t* const q1 = sm + r1l * C::kCB;
                const uint2 w0 = *reinterpret_cast<const uint2*>(q0 + ((pc ^ (r0l & 7)) << 4) + half);
                const uint2 w1 = *reinterpret_cast<const uint2*>(q1 + ((pc ^ (r1l & 7)) << 4) + half);
                const int g0   = (row0 & 127) + r0l;
                const int g1   = g0 + 8;
                const __half2 sc0 = wg_e4m3_scale_h2(ss[(g0 & 31) * 16 + (g0 >> 5) * 4 + c]);
                const __half2 sc1 = wg_e4m3_scale_h2(ss[(g1 & 31) * 16 + (g1 >> 5) * 4 + c]);
                unsigned h0[8], h1[8];
                wg_e2m1x8_to_bf16x2_scaled(w0.x, sc0, *reinterpret_cast<unsigned(*)[4]>(h0));
                wg_e2m1x8_to_bf16x2_scaled(w0.y, sc0, *reinterpret_cast<unsigned(*)[4]>(h0 + 4));
                wg_e2m1x8_to_bf16x2_scaled(w1.x, sc1, *reinterpret_cast<unsigned(*)[4]>(h1));
                wg_e2m1x8_to_bf16x2_scaled(w1.y, sc1, *reinterpret_cast<unsigned(*)[4]>(h1 + 4));
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const unsigned xw[8] = {xa[t].x, xa[t].y, xa[t].z, xa[t].w,
                                            xb[t].x, xb[t].y, xb[t].z, xb[t].w};
#pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        sinfer::ops::mma_bf16(acc[mt][t][0], acc[mt][t][1], acc[mt][t][2], acc[mt][t][3],
                                              h0[2 * s], h1[2 * s], h0[2 * s + 1], h1[2 * s + 1],
                                              xw[2 * s], xw[2 * s + 1]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if constexpr (KS > 1) {
        float* const pbase = partials + static_cast<std::int64_t>(ks_id) * T * out_rows;
#pragma unroll
        for (int mt = 0; mt < MW; ++mt)
#pragma unroll
            for (int t = 0; t < NT; ++t)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = ct0 + t * 8 + 2 * c + (j & 1);
                    const int rl  = (rw * MW + mt) * 16 + g + 8 * (j >> 1);
                    if (col < T && row0 + rl < out_rows) {
                        pbase[static_cast<std::int64_t>(col) * out_rows + row0 + rl] = acc[mt][t][j];
                    }
                }
        return;
    }

    if constexpr (SwiGLU) {
        if (wm == 1) {
#pragma unroll
            for (int mt = 0; mt < MW; ++mt)
#pragma unroll
                for (int t = 0; t < NT; ++t)
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int col = ct0 + t * 8 + 2 * c + (j & 1);
                        const int rl  = (rw * MW + mt) * 16 + g + 8 * (j >> 1);
                        if (col < T) {
                            xchg[rl * C::kCols + col] = acc[mt][t][j] * alpha1;
                        }
                    }
        }
        __syncthreads();
        if (wm == 0) {
#pragma unroll
            for (int mt = 0; mt < MW; ++mt)
#pragma unroll
                for (int t = 0; t < NT; ++t)
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int col = ct0 + t * 8 + 2 * c + (j & 1);
                        const int rl  = (rw * MW + mt) * 16 + g + 8 * (j >> 1);
                        if (col < T && row0 + rl < out_rows) {
                            const float gv = acc[mt][t][j] * alpha0;
                            const float uv = xchg[rl * C::kCols + col];
                            const float hv = (gv / (1.0F + expf(-gv))) * uv;
                            out[static_cast<std::int64_t>(col) * out_rows + row0 + rl] =
                                __float2bfloat16_rn(hv);
                        }
                    }
        }
    } else {
#pragma unroll
        for (int mt = 0; mt < MW; ++mt)
#pragma unroll
            for (int t = 0; t < NT; ++t)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = ct0 + t * 8 + 2 * c + (j & 1);
                    const int rl  = (rw * MW + mt) * 16 + g + 8 * (j >> 1);
                    if (col < T && row0 + rl < out_rows) {
                        out[static_cast<std::int64_t>(col) * out_rows + row0 + rl] =
                            __float2bfloat16_rn(acc[mt][t][j] * alpha0);
                    }
                }
    }
}

// Coalesced float4 reduction over deterministic KS slices (0..KS-1), writing contiguous out
// or directly into 2..4 split destinations (eliminates qkvg nvfp4_split_rows_bf16_kernel).
template <int KS, bool SplitOut>
__global__ __launch_bounds__(256)
void nvfp4_window_reduce_ks_kernel(
    const float* __restrict__ partials,
    float alpha,
    int out_rows,
    int T,
    __nv_bfloat16* __restrict__ out,
    const __grid_constant__ Nvfp4WgSplitDest4 dst) {
    sinfer::pdl::wait_for_dependencies();
    sinfer::pdl::trigger_dependents();
    const int idx   = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                       static_cast<int>(threadIdx.x)) * 4;
    const int total = out_rows * T;
    if (idx >= total) { return; }
    float4 acc = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
#pragma unroll
    for (int k = 0; k < KS; ++k) {
        const float4 v = *reinterpret_cast<const float4*>(
            partials + static_cast<std::int64_t>(k) * total + idx);
        acc.x += v.x;
        acc.y += v.y;
        acc.z += v.z;
        acc.w += v.w;
    }
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(acc.x * alpha, acc.y * alpha);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(acc.z * alpha, acc.w * alpha);
    const uint2 pk = make_uint2(*reinterpret_cast<const unsigned*>(&b0),
                                *reinterpret_cast<const unsigned*>(&b1));
    if constexpr (SplitOut) {
        const int col = idx / out_rows;
        const int row = idx - col * out_rows;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < dst.count && row >= dst.offset[m] && row + 4 <= dst.offset[m] + dst.rows[m]) {
                *reinterpret_cast<uint2*>(dst.ptr[m] +
                                          static_cast<std::int64_t>(col) * dst.rows[m] +
                                          (row - dst.offset[m])) = pk;
                return;
            }
        }
    } else {
        *reinterpret_cast<uint2*>(out + idx) = pk;
    }
}

} // namespace sinfer::ops::detail
