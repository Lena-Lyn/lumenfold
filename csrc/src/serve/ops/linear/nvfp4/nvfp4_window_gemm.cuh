#pragma once

// Blackwell (sm_120a) TMA-staged NVFP4 W4A16 wide window GEMM, fused SwiGLU, and LM-head
// kernels (T in [2, 32], with compact exact 24-token NT=1, CS=3 schedules for T in [17, 24]).
//
// Design (RTX 5090, 170 SMs):
//   - RS=64/128, MW=2 (reuses each activation load across 2 weight tiles, halves/quarters 512 B
//     M128x4 scale-line amplification), ST=2; T<=8 (NT=1, CS=1), T<=16 (CS=2/NT=1 or NT=2/CS=1),
//     T<=24 (NT=1, CS=3: exact 24 cols, zero wasted tokens, <=95 regs, 0 spills), T<=32 (NT=2, CS=2).
//   - 1-block (64-K) kAhead activation double-buffering overlaps __ldg(x) with TMA wait and MMA.
//   - Deterministic Split-K (KS=2, 3, 4, or 6) with preallocated per-slot L2 partials + coalesced
//     float4 reduction in exact slice order 0..KS-1 (zero tickets, zero atomics, CUDA Graph safe).
//   - SwiGLU uses KS=1 (312 CTAs at RS=64, 2 CTAs/SM) fusing SiLU*mul in shared memory
//     with zero partials buffer and zero intermediate activation traffic.
//   - Large-vocab LM head (K=6656, e.g. [202112, 6656]) uses static-SMEM L2::evict_first sliced-K
//     MMA (W8S2R2 for T<=8, W4S2R4 for T<=16, W4S1R4 for T<=24/32) with exact tanhf softcap.

#include "core/pdl.cuh"
#include "ops/common/mma.cuh"
#include "ops/linear/nvfp4/nvfp4_codec.cuh"
#include "ops/linear/nvfp4/nvfp4_sliced_k_mma.cuh"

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

__device__ __forceinline__ std::uint64_t wg_evict_first_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    std::uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
#else
    return 0ULL;
#endif
}

template <bool EvictFirst = false>
__device__ __forceinline__ void wg_tma_2d(void* dst, const Nvfp4WgMap* map, int c0, int c1,
                                          unsigned long long* bar, std::uint64_t policy = 0ULL) {
    if constexpr (EvictFirst) {
        asm volatile(
            "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
            "[%0], [%1, {%2, %3}], [%4], %5;"
            :
            : "r"(wg_smem_u32(dst)), "l"(map), "r"(c0), "r"(c1), "r"(wg_smem_u32(bar)), "l"(policy)
            : "memory");
    } else {
        (void)policy;
        asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
                     "[%0], [%1, {%2, %3}], [%4];"
                     :
                     : "r"(wg_smem_u32(dst)), "l"(map), "r"(c0), "r"(c1), "r"(wg_smem_u32(bar))
                     : "memory");
    }
}

template <bool EvictFirst = false>
__device__ __forceinline__ void wg_bulk_copy(void* dst, const void* src, unsigned bytes,
                                             unsigned long long* bar, std::uint64_t policy = 0ULL) {
    if constexpr (EvictFirst) {
        asm volatile(
            "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
            "[%0], [%1], %2, [%3], %4;"
            :
            : "r"(wg_smem_u32(dst)), "l"(src), "r"(bytes), "r"(wg_smem_u32(bar)), "l"(policy)
            : "memory");
    } else {
        (void)policy;
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
                     "[%0], [%1], %2, [%3];"
                     :
                     : "r"(wg_smem_u32(dst)), "l"(src), "r"(bytes), "r"(wg_smem_u32(bar))
                     : "memory");
    }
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
    static_assert(NT >= 1 && NT <= 3);
    static_assert(CS >= 1 && CS <= 3);
    static_assert(kCols <= 32);
    static_assert(kXchgBytes <= ST * kStage);
    static_assert(kSmemBytes <= 99 * 1024);
};

// Grid: (out_rows / RS, KS, 1). When KS > 1, writes coalesced partials [KS, T, out_rows]
// reduced deterministically by nvfp4_window_reduce_ks_kernel<KS, SplitOut>.
template <int RS, int MW, int ST, int NT, int CS, bool SwiGLU, int KS, int MinBlocksPerSm = 2,
          bool SplitOut = false, bool HasSoftcap = false, bool EvictFirst = false>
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
    float* __restrict__ partials,
    const __grid_constant__ Nvfp4WgSplitDest4 dst,
    float softcap,
    float inv_softcap) {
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
    const std::int64_t scale_row_base =
        static_cast<std::int64_t>(row0 >> 7) * static_cast<std::int64_t>(K / 64) * 512;
    const std::uint64_t l2_policy = EvictFirst ? wg_evict_first_policy() : 0ULL;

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
            wg_tma_2d<EvictFirst>(st, &map0, kc * C::kCB, row0, &full[stage], l2_policy);
            wg_bulk_copy<EvictFirst>(
                st + RS * C::kCB,
                sp0 + scale_row_base + static_cast<std::int64_t>(kc) * C::kKB * 512,
                C::kKB * 512, &full[stage], l2_policy);
            if constexpr (SwiGLU) {
                std::uint8_t* const st1 = st + C::kMBP;
                wg_tma_2d<EvictFirst>(st1, &map1, kc * C::kCB, row0, &full[stage], l2_policy);
                wg_bulk_copy<EvictFirst>(
                    st1 + RS * C::kCB,
                    sp1 + scale_row_base + static_cast<std::int64_t>(kc) * C::kKB * 512,
                    C::kKB * 512, &full[stage], l2_policy);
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
    } else if constexpr (SplitOut) {
#pragma unroll
        for (int mt = 0; mt < MW; ++mt)
#pragma unroll
            for (int t = 0; t < NT; ++t)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = ct0 + t * 8 + 2 * c + (j & 1);
                    const int rl  = (rw * MW + mt) * 16 + g + 8 * (j >> 1);
                    const int row = row0 + rl;
                    if (col < T && row < out_rows) {
#pragma unroll
                        for (int m = 0; m < 4; ++m) {
                            if (m < dst.count && row >= dst.offset[m] &&
                                row < dst.offset[m] + dst.rows[m]) {
                                dst.ptr[m][static_cast<std::int64_t>(col) * dst.rows[m] +
                                           (row - dst.offset[m])] =
                                    __float2bfloat16_rn(acc[mt][t][j] * alpha0);
                                break;
                            }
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
                        float val = acc[mt][t][j] * alpha0;
                        if constexpr (HasSoftcap) {
                            val = tanhf(val * inv_softcap) * softcap;
                        }
                        out[static_cast<std::int64_t>(col) * out_rows + row0 + rl] =
                            __float2bfloat16_rn(val);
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

__device__ __forceinline__ void wg_head_cp_async16_codes(void* smem_dst, const void* gmem_src,
                                                         std::uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("cp.async.cg.shared.global.L2::256B.L2::cache_hint [%0], [%1], 16, %2;\n"
                 :
                 : "r"(smem_addr(smem_dst)), "l"(gmem_src), "l"(policy));
#else
    (void)policy;
    cp_async<16, Cache::cg>(smem_dst, gmem_src);
#endif
}

// Static-SMEM L2::evict_first sliced-K W4A16 MMA kernel for large-vocab LM heads (e.g.
// [202112, 6656], 757 MB). Streams weight codes with L2::evict_first so BF16 activations stay
// L2-resident across all 3,158 CTAs, supports single-pass T in [2, 32] in <=48 KiB static SMEM
// (W8S2R2 for T<=8, W4S2R4 for T<=16, W4S1R4 for T<=24 and T<=32), and fuses exact logit_scale
// + tanhf softcap in the epilogue with zero register spills.
template <int StaticK, int TileTokens, int KWarps, int Stages, int RowTiles, int MinBlocksPerSm,
          bool HasSoftcap = false>
__global__ __launch_bounds__(KWarps * 32, MinBlocksPerSm) void
nvfp4_window_head_sliced_k_kernel(const __nv_bfloat16* __restrict__ x,
                                  const std::uint8_t* __restrict__ weight_codes,
                                  const std::uint8_t* __restrict__ weight_scales,
                                  std::int32_t rows, std::int32_t tokens, float alpha,
                                  __nv_bfloat16* __restrict__ out,
                                  float softcap = 0.0F, float inv_softcap = 0.0F) {
    static_assert(StaticK > 0 && (TileTokens % 8) == 0);
    static_assert(KWarps == 4 || KWarps == 8);
    static_assert(Stages == 1 || Stages == 2);
    static_assert(RowTiles == 2 || RowTiles == 4);

    constexpr int kHidden       = StaticK;
    constexpr int kTileK        = 64;
    constexpr int kBlockK       = KWarps * kTileK;
    constexpr int kGroups       = kHidden / kBlockK;
    constexpr int kBlockRows    = 16 * RowTiles;
    constexpr int kRowsPerWarp  = kBlockRows / KWarps;
    constexpr int kTokenMmas    = TileTokens / 8;
    constexpr int kScaleTilesK  = kHidden / 64;
    constexpr int kCodeChunks   = kBlockK / 32;
    constexpr int kCodeSwizzle  = kCodeChunks < 8 ? kCodeChunks - 1 : 7;
    static_assert((kHidden % kBlockK) == 0);
    static_assert(kRowsPerWarp * KWarps == kBlockRows);

    union SharedStorage {
        struct {
            alignas(16) std::uint8_t codes[Stages][kBlockRows][kBlockK / 2];
            alignas(16) std::uint8_t scales[Stages][kBlockRows][kBlockK / 16];
            alignas(16) __nv_bfloat16 activations[Stages][KWarps][TileTokens * kTileK];
        } staging;
        alignas(16) float partial[KWarps * RowTiles * kTokenMmas * 32 * 4];
    };
    static_assert(sizeof(SharedStorage) <= 48 * 1024);
    __shared__ SharedStorage shared;

    auto& code_shared  = shared.staging.codes;
    auto& scale_shared = shared.staging.scales;
    auto& x_shared     = shared.staging.activations;

    const int tid          = static_cast<int>(threadIdx.x);
    const int warp         = tid >> 5;
    const int lane         = tid & 31;
    const int gid          = lane >> 2;
    const int lid          = lane & 3;
    const int row0         = static_cast<int>(blockIdx.x) * kBlockRows;
    const int token_begin  = static_cast<int>(blockIdx.y) * TileTokens;
    const int live_columns = min(TileTokens, tokens - token_begin);
    const std::uint64_t code_policy = wg_evict_first_policy();

    const auto stage_activation = [&](int stage, int group_k0) {
        constexpr int kItems = TileTokens * (kTileK / 8);
        for (int item = lane; item < kItems; item += 32) {
            const int tok = item / (kTileK / 8);
            const int k8  = item - tok * (kTileK / 8);
            auto* dst =
                &x_shared[stage][warp][tok * kTileK + nvfp4_sliced_shared_col_64(tok, k8 * 8)];
            const int src_tok = tok < live_columns ? tok : 0;
            cp_async_zfill<16, Cache::ca>(
                dst,
                x + static_cast<std::int64_t>(token_begin + src_tok) * kHidden + group_k0 +
                    warp * kTileK + k8 * 8,
                tok < live_columns ? 16 : 0);
        }
    };

    const auto stage_codes = [&](int stage, int group_k0) {
        constexpr int kItems      = kRowsPerWarp * kCodeChunks;
        constexpr int kScaleItems = kRowsPerWarp * (kBlockK / 64);
        for (int item = lane; item < kItems; item += 32) {
            const int ri     = item / kCodeChunks;
            const int chunk  = item - ri * kCodeChunks;
            const int row    = warp * kRowsPerWarp + ri;
            const int parent = row0 + row;
            wg_head_cp_async16_codes(
                &code_shared[stage][row][(chunk ^ (row & kCodeSwizzle)) * 16],
                weight_codes + static_cast<std::int64_t>(parent) * (kHidden / 2) + group_k0 / 2 +
                    chunk * 16,
                code_policy);
        }
        for (int item = lane; item < kScaleItems; item += 32) {
            const int ri     = item / (kBlockK / 64);
            const int tile   = item - ri * (kBlockK / 64);
            const int row    = warp * kRowsPerWarp + ri;
            const int parent = row0 + row;
            cp_async<4>(&scale_shared[stage][row][tile * 4],
                        weight_scales +
                            nvfp4_tiled_scale_offset(parent, group_k0 / 16 + tile * 4, kScaleTilesK));
        }
    };

    const int b_row      = lane & 7;
    const int b_k_offset = ((lane >> 3) & 1) << 3;
    const int warp_k0    = warp * kTileK;
    float accumulators[RowTiles][kTokenMmas][4] = {};

#pragma unroll
    for (int stage = 0; stage < Stages; ++stage) {
        if (stage < kGroups) { stage_codes(stage, stage * kBlockK); }
    }
    sinfer::pdl::wait_for_dependencies();
    sinfer::pdl::trigger_dependents();
#pragma unroll
    for (int stage = 0; stage < Stages; ++stage) {
        if (stage < kGroups) {
            stage_activation(stage, stage * kBlockK);
            cp_commit();
        }
    }

#pragma unroll 8
    for (int group_index = 0; group_index < kGroups; ++group_index) {
        const int stage = group_index % Stages;
        if (group_index + Stages - 1 < kGroups) {
            cp_wait<Stages - 1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();
#pragma unroll
        for (int k_step = 0; k_step < kTileK / 16; ++k_step) {
            const int code_col  = k_step * 16 + lid * 2;
            const int scale_col = (warp_k0 + code_col) / 16;
            const auto load_pair = [&](int row, int col, __half2 sh2, float sf32) {
                const int byte   = (warp_k0 + col) / 2;
                const int offset = ((byte / 16) ^ (row & kCodeSwizzle)) * 16 + (byte & 15);
                return nvfp4_scaled_pair_bf16_with_scale(code_shared[stage][row][offset], sh2, sf32);
            };
            unsigned b0[kTokenMmas];
            unsigned b1[kTokenMmas];
#pragma unroll
            for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                const int tok_row = token_mma * 8 + b_row;
                ldmatrix_x2(b0[token_mma], b1[token_mma],
                            smem_addr(&x_shared[stage][warp]
                                               [tok_row * kTileK +
                                                nvfp4_sliced_shared_col_64(
                                                    tok_row, k_step * 16 + b_k_offset)]));
            }
#pragma unroll
            for (int rt = 0; rt < RowTiles; ++rt) {
                const int r_lo    = rt * 16 + gid;
                const auto raw_lo = scale_shared[stage][r_lo][scale_col];
                const auto raw_hi = scale_shared[stage][r_lo + 8][scale_col];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                const __half2 sh_lo = nvfp4_e4m3_scale_half2(raw_lo);
                const __half2 sh_hi = nvfp4_e4m3_scale_half2(raw_hi);
                const float sf_lo   = 0.0F;
                const float sf_hi   = 0.0F;
#else
                const __half2 sh_lo{};
                const __half2 sh_hi{};
                const float sf_lo = decode_nvfp4_e4m3(raw_lo);
                const float sf_hi = decode_nvfp4_e4m3(raw_hi);
#endif
                const unsigned a0 = load_pair(r_lo, code_col, sh_lo, sf_lo);
                const unsigned a1 = load_pair(r_lo + 8, code_col, sh_hi, sf_hi);
                const unsigned a2 = load_pair(r_lo, code_col + 8, sh_lo, sf_lo);
                const unsigned a3 = load_pair(r_lo + 8, code_col + 8, sh_hi, sf_hi);
#pragma unroll
                for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                    mma_bf16(accumulators[rt][token_mma][0], accumulators[rt][token_mma][1],
                             accumulators[rt][token_mma][2], accumulators[rt][token_mma][3],
                             a0, a1, a2, a3, b0[token_mma], b1[token_mma]);
                }
            }
        }
        __syncthreads();
        const int next = group_index + Stages;
        if (next < kGroups) {
            stage_codes(stage, next * kBlockK);
            stage_activation(stage, next * kBlockK);
            cp_commit();
        }
    }

    __syncthreads();
    auto* partial = shared.partial;
    const auto slot = [&](int w, int rt, int token_mma) {
        return partial + (((w * RowTiles + rt) * kTokenMmas + token_mma) * 32 + lane) * 4;
    };
    if ((warp & 1) != 0) {
#pragma unroll
        for (int rt = 0; rt < RowTiles; ++rt) {
#pragma unroll
            for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                store_vec(slot(warp, rt, token_mma),
                          make_float4(accumulators[rt][token_mma][0], accumulators[rt][token_mma][1],
                                      accumulators[rt][token_mma][2],
                                      accumulators[rt][token_mma][3]));
            }
        }
    }
    __syncthreads();

    if ((warp & 1) == 0) {
#pragma unroll
        for (int rt = 0; rt < RowTiles; ++rt) {
#pragma unroll
            for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                const float4 partner = load_vec<float4>(slot(warp + 1, rt, token_mma));
                accumulators[rt][token_mma][0] += partner.x;
                accumulators[rt][token_mma][1] += partner.y;
                accumulators[rt][token_mma][2] += partner.z;
                accumulators[rt][token_mma][3] += partner.w;
                if (warp != 0) {
                    store_vec(slot(warp, rt, token_mma),
                              make_float4(accumulators[rt][token_mma][0],
                                          accumulators[rt][token_mma][1],
                                          accumulators[rt][token_mma][2],
                                          accumulators[rt][token_mma][3]));
                }
            }
        }
    }
    __syncthreads();

    if (warp == 0) {
        const Nvfp4ContiguousOutput dst{out, rows};
#pragma unroll
        for (int rt = 0; rt < RowTiles; ++rt) {
            const int row_a = row0 + rt * 16 + gid;
            const int row_b = row_a + 8;
#pragma unroll
            for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                float4 sum = make_float4(accumulators[rt][token_mma][0],
                                         accumulators[rt][token_mma][1],
                                         accumulators[rt][token_mma][2],
                                         accumulators[rt][token_mma][3]);
#pragma unroll
                for (int split = 2; split < KWarps; split += 2) {
                    const float4 val = load_vec<float4>(slot(split, rt, token_mma));
                    sum.x += val.x;
                    sum.y += val.y;
                    sum.z += val.z;
                    sum.w += val.w;
                }
                const auto apply_epilogue = [&](float raw) -> float {
                    const float scaled = raw * alpha;
                    if constexpr (HasSoftcap) {
                        return tanhf(scaled * inv_softcap) * softcap;
                    }
                    return scaled;
                };
                const int local_tok = token_mma * 8 + 2 * lid;
                const int tok0      = token_begin + local_tok;
                if (local_tok < live_columns) {
                    dst.store(row_a, tok0, apply_epilogue(sum.x));
                    dst.store(row_b, tok0, apply_epilogue(sum.z));
                }
                if (local_tok + 1 < live_columns) {
                    dst.store(row_a, tok0 + 1, apply_epilogue(sum.y));
                    dst.store(row_b, tok0 + 1, apply_epilogue(sum.w));
                }
            }
        }
    }
}

} // namespace sinfer::ops::detail
