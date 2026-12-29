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

__device__ __forceinline__ bool wg_elect_one() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    unsigned pred = 0;
    asm volatile("{ .reg .pred p; elect.sync _|p, 0xFFFFFFFF; selp.b32 %0, 1, 0, p; }"
                 : "=r"(pred));
    return pred != 0;
#else
    return (threadIdx.x & 31) == 0;
#endif
}

__device__ __forceinline__ void wg_mbar_init_u32(unsigned bar_smem, unsigned count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
                 :
                 : "r"(bar_smem), "r"(count)
                 : "memory");
}

__device__ __forceinline__ void wg_mbar_expect_tx_u32(unsigned bar_smem, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :
                 : "r"(bar_smem), "r"(bytes)
                 : "memory");
}

__device__ __forceinline__ void wg_mbar_expect_tx(unsigned long long* bar, unsigned bytes) {
    wg_mbar_expect_tx_u32(wg_smem_u32(bar), bytes);
}

__device__ __forceinline__ void wg_mbar_arrive_u32(unsigned bar_smem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];"
                 :
                 : "r"(bar_smem)
                 : "memory");
#else
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"
                 :
                 : "r"(bar_smem)
                 : "memory");
#endif
}

__device__ __forceinline__ void wg_mbar_wait_u32(unsigned bar_smem, unsigned phase) {
    constexpr unsigned kSuspendTicks = 0x989680U;
    asm volatile("{\n"
                 "  .reg .pred done;\n"
                 "  WG_W_%=:\n"
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
                 "  mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 done, [%0], %1, %2;\n"
#else
                 "  mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1, %2;\n"
#endif
                 "  @done bra WG_D_%=;\n"
                 "  bra WG_W_%=;\n"
                 "  WG_D_%=:\n"
                 "}\n"
                 :
                 : "r"(bar_smem), "r"(phase), "r"(kSuspendTicks)
                 : "memory");
}

__device__ __forceinline__ void wg_mbar_wait(unsigned long long* bar, unsigned phase) {
    wg_mbar_wait_u32(wg_smem_u32(bar), phase);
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
__device__ __forceinline__ void wg_tma_2d_u32(unsigned dst_smem, const Nvfp4WgMap* map, int c0, int c1,
                                              unsigned bar_smem, std::uint64_t policy = 0ULL) {
    if constexpr (EvictFirst) {
        asm volatile(
            "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
            "[%0], [%1, {%2, %3}], [%4], %5;"
            :
            : "r"(dst_smem), "l"(map), "r"(c0), "r"(c1), "r"(bar_smem), "l"(policy)
            : "memory");
    } else {
        (void)policy;
        asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
                     "[%0], [%1, {%2, %3}], [%4];"
                     :
                     : "r"(dst_smem), "l"(map), "r"(c0), "r"(c1), "r"(bar_smem)
                     : "memory");
    }
}

template <bool EvictFirst = false>
__device__ __forceinline__ void wg_tma_2d(void* dst, const Nvfp4WgMap* map, int c0, int c1,
                                          unsigned long long* bar, std::uint64_t policy = 0ULL) {
    wg_tma_2d_u32<EvictFirst>(wg_smem_u32(dst), map, c0, c1, wg_smem_u32(bar), policy);
}

template <bool EvictFirst = false>
__device__ __forceinline__ void wg_bulk_copy_u32(unsigned dst_smem, const void* src, unsigned bytes,
                                                 unsigned bar_smem, std::uint64_t policy = 0ULL) {
    if constexpr (EvictFirst) {
        asm volatile(
            "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
            "[%0], [%1], %2, [%3], %4;"
            :
            : "r"(dst_smem), "l"(src), "r"(bytes), "r"(bar_smem), "l"(policy)
            : "memory");
    } else {
        (void)policy;
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
                     "[%0], [%1], %2, [%3];"
                     :
                     : "r"(dst_smem), "l"(src), "r"(bytes), "r"(bar_smem)
                     : "memory");
    }
}

template <bool EvictFirst = false>
__device__ __forceinline__ void wg_bulk_copy(void* dst, const void* src, unsigned bytes,
                                             unsigned long long* bar, std::uint64_t policy = 0ULL) {
    wg_bulk_copy_u32<EvictFirst>(wg_smem_u32(dst), src, bytes, wg_smem_u32(bar), policy);
}

__device__ __forceinline__ uint4 wg_ldg_x_u4(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint4 v;
    asm volatile("ld.global.nc.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
#else
    return __ldg(reinterpret_cast<const uint4*>(ptr));
#endif
}

__device__ __forceinline__ __half2 wg_e4m3_scale_h2(std::uint8_t s) {
    const std::uint16_t raw2 = static_cast<std::uint16_t>(s) | (static_cast<std::uint16_t>(s) << 8);
    const __half2_raw hr =
        __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw2), __NV_E4M3);
    return *reinterpret_cast<const __half2*>(&hr);
}

__device__ __forceinline__ __half2 wg_e4m3x2_to_h2(std::uint8_t s0, std::uint8_t s1) {
    const std::uint16_t raw2 =
        static_cast<std::uint16_t>(s0) | (static_cast<std::uint16_t>(s1) << 8);
    const __half2_raw hr =
        __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw2), __NV_E4M3);
    return *reinterpret_cast<const __half2*>(&hr);
}

__device__ __forceinline__ unsigned wg_bf16x2_to_f16x2(unsigned bf2) {
    const float f0 = __uint_as_float(bf2 << 16);
    const float f1 = __uint_as_float(bf2 & 0xFFFF0000U);
    const __half2 h = __floats2half2_rn(f0, f1);
    return *reinterpret_cast<const unsigned*>(&h);
}

__device__ __forceinline__ uint4 wg_bf16x8_to_f16x8(uint4 raw) {
    return make_uint4(wg_bf16x2_to_f16x2(raw.x), wg_bf16x2_to_f16x2(raw.y),
                      wg_bf16x2_to_f16x2(raw.z), wg_bf16x2_to_f16x2(raw.w));
}

__device__ __forceinline__ float wg_rcp_approx(float x) {
    float r;
    asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ void wg_st_global_cg_f4(float4* ptr, float4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("st.global.cg.v4.f32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
#else
    *ptr = v;
#endif
}

__device__ __forceinline__ void wg_mma_f16(
    float& d0, float& d1, float& d2, float& d3,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void wg_e2m1x4_lo_to_f16x2_scaled(unsigned packed4, __half2 scale_h2,
                                                             unsigned& out0, unsigned& out1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    unsigned h01, h23;
    asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %2;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1; }"
        : "=r"(h01), "=r"(h23)
        : "r"(packed4));
    const __half2 p0 = __hmul2(*reinterpret_cast<const __half2*>(&h01), scale_h2);
    const __half2 p1 = __hmul2(*reinterpret_cast<const __half2*>(&h23), scale_h2);
    out0 = *reinterpret_cast<const unsigned*>(&p0);
    out1 = *reinterpret_cast<const unsigned*>(&p1);
#else
    const float2 v0 = decode_nvfp4_e2m1x2(static_cast<std::uint8_t>(packed4 & 0xFFU));
    const float2 v1 = decode_nvfp4_e2m1x2(static_cast<std::uint8_t>((packed4 >> 8) & 0xFFU));
    const __half2 p0 = __hmul2(__floats2half2_rn(v0.x, v0.y), scale_h2);
    const __half2 p1 = __hmul2(__floats2half2_rn(v1.x, v1.y), scale_h2);
    out0 = *reinterpret_cast<const unsigned*>(&p0);
    out1 = *reinterpret_cast<const unsigned*>(&p1);
#endif
}

__device__ __forceinline__ void wg_e2m1x4_hi_to_f16x2_scaled(unsigned packed4, __half2 scale_h2,
                                                             unsigned& out0, unsigned& out1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    unsigned h45, h67;
    asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %2;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b3; }"
        : "=r"(h45), "=r"(h67)
        : "r"(packed4));
    const __half2 p0 = __hmul2(*reinterpret_cast<const __half2*>(&h45), scale_h2);
    const __half2 p1 = __hmul2(*reinterpret_cast<const __half2*>(&h67), scale_h2);
    out0 = *reinterpret_cast<const unsigned*>(&p0);
    out1 = *reinterpret_cast<const unsigned*>(&p1);
#else
    const float2 v0 = decode_nvfp4_e2m1x2(static_cast<std::uint8_t>((packed4 >> 16) & 0xFFU));
    const float2 v1 = decode_nvfp4_e2m1x2(static_cast<std::uint8_t>((packed4 >> 24) & 0xFFU));
    const __half2 p0 = __hmul2(__floats2half2_rn(v0.x, v0.y), scale_h2);
    const __half2 p1 = __hmul2(__floats2half2_rn(v1.x, v1.y), scale_h2);
    out0 = *reinterpret_cast<const unsigned*>(&p0);
    out1 = *reinterpret_cast<const unsigned*>(&p1);
#endif
}

__device__ __forceinline__ void wg_e2m1x8_to_f16x2_scaled(unsigned packed4, __half2 scale_h2,
                                                          unsigned (&out)[4]) {
    wg_e2m1x4_lo_to_f16x2_scaled(packed4, scale_h2, out[0], out[1]);
    wg_e2m1x4_hi_to_f16x2_scaled(packed4, scale_h2, out[2], out[3]);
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
    static constexpr int kEffST     = (!SwiGLU && ST == 2 && RS == 64) ? 3 : ST;
    static constexpr int kEpiStride = RS + 4;
    static constexpr int kXchgBytes = SwiGLU ? (2 * kEpiStride * kCols * 4) : (kEpiStride * kCols * 4);
    // Static SMEM is 0 bytes so dynamic smem_raw starts at offset 0 (1024-byte aligned for 128B swizzle).
    // Trailing 64 bytes hold full[kEffST] and empty[kEffST] mbarriers (each <= 4 * 8 = 32 B).
    static constexpr int kSmemBytes = kEffST * kStage + 64;

    static_assert(RS == 32 || RS == 64 || RS == 128);
    static_assert(RS % (16 * MW) == 0);
    static_assert(ST >= 2 && ST <= 4);
    static_assert(kEffST >= 2 && kEffST <= 4);
    static_assert(NT >= 1 && NT <= 3);
    static_assert(CS >= 1 && CS <= 3);
    static_assert(kCols <= 32);
    static_assert(kXchgBytes <= kEffST * kStage);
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

    // Remap CS=2, NT=1, MW=2 (2M x 2N warps) -> (4M x 1N warps): halves weight LDS & dequant!
    static constexpr bool kRemapCS2    = (CS == 2 && NT == 1 && MW == 2 && C::kWarpsPerM == 2);
    static constexpr int kEffMW        = kRemapCS2 ? 1 : MW;
    static constexpr int kEffNT        = kRemapCS2 ? 2 : NT;
    static constexpr int kEffWarpsPerM = kRemapCS2 ? 4 : C::kWarpsPerM;
    static constexpr int kWarps        = C::kThreads / 32;
    static constexpr int kEffST        = C::kEffST;

    // Zero static __shared__ variables => smem_raw begins at CTA SMEM offset 0 (1024-byte aligned).
    extern __shared__ __align__(1024) std::uint8_t smem_raw[];
    const unsigned smem_base      = wg_smem_u32(smem_raw);
    const unsigned full_bar_base  = smem_base + static_cast<unsigned>(kEffST * C::kStage);
    const unsigned empty_bar_base = full_bar_base + 32U;

    const int warp         = static_cast<int>(threadIdx.x) >> 5;
    const int lane         = static_cast<int>(threadIdx.x) & 31;
    const int g            = lane >> 2;
    const int c            = lane & 3;
    const int row0         = static_cast<int>(blockIdx.x) * RS;
    const int ks_id        = (KS > 1) ? static_cast<int>(blockIdx.y) : 0;
    const int total_chunks = K / C::kCH;
    const int cps          = (total_chunks + KS - 1) / KS;
    const int kc0          = ks_id * cps;
    const int nchunks      = min(cps, max(0, total_chunks - kc0));
    const std::int64_t scale_row_base =
        static_cast<std::int64_t>(row0 >> 7) * static_cast<std::int64_t>(K / 64) * 512;
    const std::uint64_t l2_evict_policy = wg_evict_first_policy();

    if (warp == 0 && wg_elect_one()) {
#pragma unroll
        for (int j = 0; j < kEffST; ++j) {
            wg_mbar_init_u32(full_bar_base + static_cast<unsigned>(j * 8), 1U);
            wg_mbar_init_u32(empty_bar_base + static_cast<unsigned>(j * 8),
                             static_cast<unsigned>(kWarps));
        }
        asm volatile("fence.mbarrier_init.release.cluster;" : : : "memory");
    }
    __syncthreads();

    auto issue_stage = [&](int kc_local, unsigned stage_off, unsigned full_bar) {
        const int kc             = kc0 + kc_local;
        const unsigned st_addr   = smem_base + stage_off;
        const std::int64_t s_off = scale_row_base + static_cast<std::int64_t>(kc) * C::kKB * 512;
        wg_mbar_expect_tx_u32(full_bar, static_cast<unsigned>(C::kNM * C::kMBP));
        // Weight codes are streamed once and never reused -> evict_first preserves L2 for x/scales/partials.
        wg_tma_2d_u32<true>(st_addr, &map0, kc * C::kCB, row0, full_bar, l2_evict_policy);
        // Scale lines are shared by adjacent 64-row CTAs (2m, 2m+1) -> follow EvictFirst policy.
        wg_bulk_copy_u32<EvictFirst>(st_addr + static_cast<unsigned>(RS * C::kCB),
                                     sp0 + s_off, static_cast<unsigned>(C::kKB * 512),
                                     full_bar, l2_evict_policy);
        if constexpr (SwiGLU) {
            const unsigned st1_addr = st_addr + static_cast<unsigned>(C::kMBP);
            wg_tma_2d_u32<true>(st1_addr, &map1, kc * C::kCB, row0, full_bar, l2_evict_policy);
            wg_bulk_copy_u32<EvictFirst>(st1_addr + static_cast<unsigned>(RS * C::kCB),
                                         sp1 + s_off, static_cast<unsigned>(C::kKB * 512),
                                         full_bar, l2_evict_policy);
        }
    };

    // Prefetch ALL kEffST TMA stages before waiting on PDL dependencies!
    if (warp == 0 && wg_elect_one()) {
#pragma unroll
        for (int s = 0; s < kEffST; ++s) {
            if (s < nchunks) {
                issue_stage(s, static_cast<unsigned>(s * C::kStage),
                            full_bar_base + static_cast<unsigned>(s * 8));
            }
        }
    }

    // Hide all warp indexing, SMEM offset precomputation, and accumulator zeroing behind PDL wait.
    const int wl  = warp % (C::kNM * kEffWarpsPerM);
    const int ct0 = (warp / (C::kNM * kEffWarpsPerM)) * kEffNT * 8;
    const int wm  = SwiGLU ? (wl / kEffWarpsPerM) : 0;
    const int rw  = wl % kEffWarpsPerM;

    const __nv_bfloat16* xptr[kEffNT];
#pragma unroll
    for (int t = 0; t < kEffNT; ++t) {
        const int col = ct0 + t * 8 + g;
        xptr[t] = x + static_cast<std::int64_t>(col < T ? col : 0) * K + kc0 * C::kCH + 16 * c;
    }

    // Precompute loop-invariant SMEM offsets inside smem_raw (direct shared pointer => true LDS!).
    const unsigned wm_off = static_cast<unsigned>(wm * C::kMBP);
    const unsigned w_b0_off =
        wm_off +
        static_cast<unsigned>((rw * kEffMW * 16 + g) * C::kCB +
                              (((c >> 1) ^ (g & 1)) << 4) + (c & 1) * 8 + ((g >> 1) << 5));
    unsigned s_base_off[kEffMW == 2 ? 1 : kEffMW];
    if constexpr (kEffMW == 2) {
        const int g0 = (row0 & 127) + rw * 32 + g;
        s_base_off[0] =
            wm_off + static_cast<unsigned>(RS * C::kCB + (g0 & 31) * 16 + (g0 >> 5) * 4 + c);
    } else {
#pragma unroll
        for (int mt = 0; mt < kEffMW; ++mt) {
            const int g0 = (row0 & 127) + (rw * kEffMW + mt) * 16 + g;
            s_base_off[mt] =
                wm_off + static_cast<unsigned>(RS * C::kCB + (g0 & 31) * 16 + (g0 >> 5) * 4 + c);
        }
    }

    float acc[kEffMW][kEffNT][4];
#pragma unroll
    for (int mt = 0; mt < kEffMW; ++mt)
#pragma unroll
        for (int t = 0; t < kEffNT; ++t)
            acc[mt][t][0] = acc[mt][t][1] = acc[mt][t][2] = acc[mt][t][3] = 0.0F;

    sinfer::pdl::wait_for_dependencies();
    sinfer::pdl::trigger_dependents();

    if (T <= 0) { return; }

    uint4 na[kEffNT], nb[kEffNT];
    auto load_x_at = [&](int k_off) {
#pragma unroll
        for (int t = 0; t < kEffNT; ++t) {
            const __nv_bfloat16* const xp = xptr[t] + k_off;
            na[t] = wg_ldg_x_u4(xp);
            nb[t] = wg_ldg_x_u4(xp + 8);
        }
    };
    if (nchunks > 0) { load_x_at(0); }

    int stage          = 0;
    unsigned stage_off = 0U;
    unsigned phase     = 0U;

    for (int i = 0; i < nchunks; ++i) {
        const unsigned full_bar = full_bar_base + static_cast<unsigned>(stage * 8);
        wg_mbar_wait_u32(full_bar, phase);

        const unsigned w_st = stage_off + w_b0_off;

#pragma unroll
        for (int b = 0; b < C::kKB; ++b) {
            uint4 xa[kEffNT], xb[kEffNT];
#pragma unroll
            for (int t = 0; t < kEffNT; ++t) {
                xa[t] = na[t];
                xb[t] = nb[t];
            }
            if (b + 1 < C::kKB) {
                load_x_at((b + 1) * 64);
            } else {
#pragma unroll
                for (int t = 0; t < kEffNT; ++t) {
                    xptr[t] += C::kCH;
                }
                if (i + 1 < nchunks) {
                    load_x_at(0);
                }
            }

            // Issue SMEM weight & scale loads BEFORE BF16->FP16 activation conversion to hide LDS latency.
            const unsigned w_b = (b == 0) ? w_st : (w_st ^ static_cast<unsigned>(b * 32));
            uint2 w0_arr[kEffMW], w1_arr[kEffMW];
            std::uint8_t rs0_arr[kEffMW], rs1_arr[kEffMW];
#pragma unroll
            for (int mt = 0; mt < kEffMW; ++mt) {
                const unsigned w_off = w_b + static_cast<unsigned>(mt * 2048);
                w0_arr[mt] = *reinterpret_cast<const uint2*>(smem_raw + w_off);
                w1_arr[mt] = *reinterpret_cast<const uint2*>(smem_raw + w_off + 1024U);
                const unsigned s_off =
                    stage_off + ((kEffMW == 2) ? (s_base_off[0] + static_cast<unsigned>(mt * 256))
                                               : s_base_off[mt]) +
                    static_cast<unsigned>(b * 512);
                rs0_arr[mt] = smem_raw[s_off];
                rs1_arr[mt] = smem_raw[s_off + 128U];
            }

            // Convert BF16 activations to FP16 once per b (reused across kEffMW weight tiles).
            unsigned xf[kEffNT][8];
#pragma unroll
            for (int t = 0; t < kEffNT; ++t) {
                xf[t][0] = wg_bf16x2_to_f16x2(xa[t].x);
                xf[t][1] = wg_bf16x2_to_f16x2(xa[t].y);
                xf[t][2] = wg_bf16x2_to_f16x2(xa[t].z);
                xf[t][3] = wg_bf16x2_to_f16x2(xa[t].w);
                xf[t][4] = wg_bf16x2_to_f16x2(xb[t].x);
                xf[t][5] = wg_bf16x2_to_f16x2(xb[t].y);
                xf[t][6] = wg_bf16x2_to_f16x2(xb[t].z);
                xf[t][7] = wg_bf16x2_to_f16x2(xb[t].w);
            }

#pragma unroll
            for (int mt = 0; mt < kEffMW; ++mt) {
                const __half2 sc01 = wg_e4m3x2_to_h2(rs0_arr[mt], rs1_arr[mt]);
                const __half2 sc0  = __low2half2(sc01);
                const __half2 sc1  = __high2half2(sc01);
                unsigned a0[4], a1[4];
                wg_e2m1x8_to_f16x2_scaled(w0_arr[mt].x, sc0, a0);
                wg_e2m1x8_to_f16x2_scaled(w1_arr[mt].x, sc1, a1);
#pragma unroll
                for (int t = 0; t < kEffNT; ++t) {
                    wg_mma_f16(acc[mt][t][0], acc[mt][t][1], acc[mt][t][2], acc[mt][t][3],
                               a0[0], a1[0], a0[1], a1[1], xf[t][0], xf[t][1]);
                    wg_mma_f16(acc[mt][t][0], acc[mt][t][1], acc[mt][t][2], acc[mt][t][3],
                               a0[2], a1[2], a0[3], a1[3], xf[t][2], xf[t][3]);
                }
                wg_e2m1x8_to_f16x2_scaled(w0_arr[mt].y, sc0, a0);
                wg_e2m1x8_to_f16x2_scaled(w1_arr[mt].y, sc1, a1);
#pragma unroll
                for (int t = 0; t < kEffNT; ++t) {
                    wg_mma_f16(acc[mt][t][0], acc[mt][t][1], acc[mt][t][2], acc[mt][t][3],
                               a0[0], a1[0], a0[1], a1[1], xf[t][4], xf[t][5]);
                    wg_mma_f16(acc[mt][t][0], acc[mt][t][1], acc[mt][t][2], acc[mt][t][3],
                               a0[2], a1[2], a0[3], a1[3], xf[t][6], xf[t][7]);
                }
            }
        }

        // Non-blocking consumer release: warps 1..kWarps-1 advance immediately to next stage!
        const unsigned empty_bar = empty_bar_base + static_cast<unsigned>(stage * 8);
        __syncwarp();
        if (wg_elect_one()) {
            wg_mbar_arrive_u32(empty_bar);
        }
        if (warp == 0 && i + kEffST < nchunks) {
            wg_mbar_wait_u32(empty_bar, phase);
            if (wg_elect_one()) {
                issue_stage(i + kEffST, stage_off, full_bar);
            }
        }

        if (++stage == kEffST) {
            stage     = 0;
            stage_off = 0U;
            phase ^= 1U;
        } else {
            stage_off += static_cast<unsigned>(C::kStage);
        }
    }

    // All TMA loads have retired; synchronize before aliasing smem_raw for coalesced epilogues.
    __syncthreads();
    constexpr int kStride = C::kEpiStride;
    float* const epi_smem = reinterpret_cast<float*>(smem_raw);
    const bool aligned4   = ((out_rows & 3) == 0) && (row0 + RS <= out_rows);

    if constexpr (KS > 1) {
        float* const pbase = partials + static_cast<std::int64_t>(ks_id) * T * out_rows;
        if (aligned4) {
#pragma unroll
            for (int mt = 0; mt < kEffMW; ++mt)
#pragma unroll
                for (int t = 0; t < kEffNT; ++t)
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int col = ct0 + t * 8 + 2 * c + (j & 1);
                        const int rl  = (rw * kEffMW + mt) * 16 + g + 8 * (j >> 1);
                        if (col < T) {
                            epi_smem[col * kStride + rl] = acc[mt][t][j];
                        }
                    }
            __syncthreads();
            constexpr int kVecsPerCol = RS / 4;
            const int nvec            = T * kVecsPerCol;
            for (int idx = static_cast<int>(threadIdx.x); idx < nvec; idx += C::kThreads) {
                const int col = idx / kVecsPerCol;
                const int r4  = (idx & (kVecsPerCol - 1)) * 4;
                const float4 v = *reinterpret_cast<const float4*>(epi_smem + col * kStride + r4);
                *reinterpret_cast<float4*>(pbase + static_cast<std::int64_t>(col) * out_rows +
                                           row0 + r4) = v;
            }
        } else {
#pragma unroll
            for (int mt = 0; mt < kEffMW; ++mt)
#pragma unroll
                for (int t = 0; t < kEffNT; ++t)
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int col = ct0 + t * 8 + 2 * c + (j & 1);
                        const int rl  = (rw * kEffMW + mt) * 16 + g + 8 * (j >> 1);
                        if (col < T && row0 + rl < out_rows) {
                            pbase[static_cast<std::int64_t>(col) * out_rows + row0 + rl] =
                                acc[mt][t][j];
                        }
                    }
        }
        return;
    }

    if constexpr (SwiGLU) {
        float* const g_smem = epi_smem;
        float* const u_smem = epi_smem + C::kCols * kStride;
        const float alpha   = (wm == 0) ? alpha0 : alpha1;
        float* const dst_s  = (wm == 0) ? g_smem : u_smem;
#pragma unroll
        for (int mt = 0; mt < kEffMW; ++mt)
#pragma unroll
            for (int t = 0; t < kEffNT; ++t)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = ct0 + t * 8 + 2 * c + (j & 1);
                    const int rl  = (rw * kEffMW + mt) * 16 + g + 8 * (j >> 1);
                    if (col < T) {
                        dst_s[col * kStride + rl] = acc[mt][t][j] * alpha;
                    }
                }
        __syncthreads();
        if (aligned4) {
            constexpr int kVecsPerCol = RS / 4;
            const int nvec            = T * kVecsPerCol;
            for (int idx = static_cast<int>(threadIdx.x); idx < nvec; idx += C::kThreads) {
                const int col  = idx / kVecsPerCol;
                const int r4   = (idx & (kVecsPerCol - 1)) * 4;
                const float4 gv = *reinterpret_cast<const float4*>(g_smem + col * kStride + r4);
                const float4 uv = *reinterpret_cast<const float4*>(u_smem + col * kStride + r4);
                const float h0  = (gv.x / (1.0F + __expf(-gv.x))) * uv.x;
                const float h1  = (gv.y / (1.0F + __expf(-gv.y))) * uv.y;
                const float h2  = (gv.z / (1.0F + __expf(-gv.z))) * uv.z;
                const float h3  = (gv.w / (1.0F + __expf(-gv.w))) * uv.w;
                const __nv_bfloat162 b0 = __floats2bfloat162_rn(h0, h1);
                const __nv_bfloat162 b1 = __floats2bfloat162_rn(h2, h3);
                const uint2 pk = make_uint2(*reinterpret_cast<const unsigned*>(&b0),
                                            *reinterpret_cast<const unsigned*>(&b1));
                *reinterpret_cast<uint2*>(out + static_cast<std::int64_t>(col) * out_rows +
                                          row0 + r4) = pk;
            }
        } else {
            const int nels = T * RS;
            for (int idx = static_cast<int>(threadIdx.x); idx < nels; idx += C::kThreads) {
                const int col = idx / RS;
                const int rl  = idx & (RS - 1);
                if (row0 + rl < out_rows) {
                    const float gv = g_smem[col * kStride + rl];
                    const float uv = u_smem[col * kStride + rl];
                    out[static_cast<std::int64_t>(col) * out_rows + row0 + rl] =
                        __float2bfloat16_rn((gv / (1.0F + __expf(-gv))) * uv);
                }
            }
        }
    } else if constexpr (SplitOut) {
#pragma unroll
        for (int mt = 0; mt < kEffMW; ++mt)
#pragma unroll
            for (int t = 0; t < kEffNT; ++t)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = ct0 + t * 8 + 2 * c + (j & 1);
                    const int rl  = (rw * kEffMW + mt) * 16 + g + 8 * (j >> 1);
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
        if (aligned4) {
#pragma unroll
            for (int mt = 0; mt < kEffMW; ++mt)
#pragma unroll
                for (int t = 0; t < kEffNT; ++t)
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int col = ct0 + t * 8 + 2 * c + (j & 1);
                        const int rl  = (rw * kEffMW + mt) * 16 + g + 8 * (j >> 1);
                        if (col < T) {
                            epi_smem[col * kStride + rl] = acc[mt][t][j] * alpha0;
                        }
                    }
            __syncthreads();
            constexpr int kVecsPerCol = RS / 4;
            const int nvec            = T * kVecsPerCol;
            for (int idx = static_cast<int>(threadIdx.x); idx < nvec; idx += C::kThreads) {
                const int col = idx / kVecsPerCol;
                const int r4  = (idx & (kVecsPerCol - 1)) * 4;
                float4 v      = *reinterpret_cast<const float4*>(epi_smem + col * kStride + r4);
                if constexpr (HasSoftcap) {
                    v.x = tanhf(v.x * inv_softcap) * softcap;
                    v.y = tanhf(v.y * inv_softcap) * softcap;
                    v.z = tanhf(v.z * inv_softcap) * softcap;
                    v.w = tanhf(v.w * inv_softcap) * softcap;
                }
                const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
                const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
                const uint2 pk = make_uint2(*reinterpret_cast<const unsigned*>(&b0),
                                            *reinterpret_cast<const unsigned*>(&b1));
                *reinterpret_cast<uint2*>(out + static_cast<std::int64_t>(col) * out_rows +
                                          row0 + r4) = pk;
            }
        } else {
#pragma unroll
            for (int mt = 0; mt < kEffMW; ++mt)
#pragma unroll
                for (int t = 0; t < kEffNT; ++t)
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int col = ct0 + t * 8 + 2 * c + (j & 1);
                        const int rl  = (rw * kEffMW + mt) * 16 + g + 8 * (j >> 1);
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
    const int idx   = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                       static_cast<int>(threadIdx.x)) * 4;
    const int total = out_rows * T;
    const std::uint64_t l2_evict_policy = wg_evict_first_policy();
    sinfer::pdl::wait_for_dependencies();
    sinfer::pdl::trigger_dependents();
    if (idx >= total) { return; }
    float4 vs[KS];
#pragma unroll
    for (int k = 0; k < KS; ++k) {
        const float4* ptr = reinterpret_cast<const float4*>(
            partials + static_cast<std::int64_t>(k) * total + idx);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        float x0, x1, x2, x3;
        asm volatile("ld.global.cs.L2::cache_hint.v4.f32 {%0, %1, %2, %3}, [%4], %5;"
                     : "=f"(x0), "=f"(x1), "=f"(x2), "=f"(x3)
                     : "l"(ptr), "l"(l2_evict_policy));
        vs[k] = make_float4(x0, x1, x2, x3);
#else
        (void)l2_evict_policy;
        vs[k] = __ldcs(ptr);
#endif
    }
    float4 acc = vs[0];
#pragma unroll
    for (int k = 1; k < KS; ++k) {
        acc.x += vs[k].x;
        acc.y += vs[k].y;
        acc.z += vs[k].z;
        acc.w += vs[k].w;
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
