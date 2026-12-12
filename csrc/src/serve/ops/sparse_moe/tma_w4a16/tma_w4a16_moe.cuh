#pragma once

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"
#include "ops/kernel/func_attribute.cuh"
#include "ops/sparse_moe/sparse_moe_route.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace sinfer::ops::detail::tma_w4a16 {

/// Byte offset inside `BlockScaleK16M128x4` for `(global_row, k64)` covering 4 consecutive
/// K16 scale bytes (groups `k64 * 4 .. k64 * 4 + 3`).
__device__ __forceinline__ std::int64_t nvfp4_k64_scale_offset(int global_row, int k64,
                                                               int k_per_64) {
    return (static_cast<std::int64_t>(global_row >> 7) * k_per_64 + k64) * 512 +
           (global_row & 31) * 16 + ((global_row & 127) >> 5) * 4;
}

/// Byte offset inside `BlockScaleK16M128x4` for single K16 scale group `group = k / 16`.
__device__ __forceinline__ std::int64_t nvfp4_k16_scale_offset(int global_row, int group,
                                                               int k_per_64) {
    return nvfp4_k64_scale_offset(global_row, group >> 2, k_per_64) + (group & 3);
}

/// Decodes 4 packed bytes (8 E2M1 FP4 nibbles: byte `i` has even in low nibble, odd in high
/// nibble) into 4 packed `__half2` registers (`uint32_t`).
__device__ __forceinline__ void e2m1x8_f16x2(std::uint32_t w, std::uint32_t (&d)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %4;\n"
        " cvt.rn.f16x2.e2m1x2 %0, b0; cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        " cvt.rn.f16x2.e2m1x2 %2, b2; cvt.rn.f16x2.e2m1x2 %3, b3; }"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(w));
#else
    static constexpr float kE2M1Mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const std::uint8_t byte = static_cast<std::uint8_t>((w >> (8 * i)) & 0xffu);
        const std::uint8_t lo   = byte & 0x0fu;
        const std::uint8_t hi   = (byte >> 4) & 0x0fu;
        const float fx          = ((lo & 0x08u) != 0) ? -kE2M1Mag[lo & 0x07u] : kE2M1Mag[lo & 0x07u];
        const float fy          = ((hi & 0x08u) != 0) ? -kE2M1Mag[hi & 0x07u] : kE2M1Mag[hi & 0x07u];
        const __half2 h         = __floats2half2_rn(fx, fy);
        d[i]                    = *reinterpret_cast<const std::uint32_t*>(&h);
    }
#endif
}

/// Decodes 4 packed E4M3FN bytes into 2 packed `__half2` registers (`lo = {s0, s1}`, `hi = {s2, s3}`).
__device__ __forceinline__ void e4m3x4_f16x2(std::uint32_t w, std::uint32_t& lo,
                                             std::uint32_t& hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm("{ .reg .b16 h0, h1; mov.b32 {h0, h1}, %2;\n"
        " cvt.rn.f16x2.e4m3x2 %0, h0; cvt.rn.f16x2.e4m3x2 %1, h1; }"
        : "=r"(lo), "=r"(hi)
        : "r"(w));
#else
    auto cvt_pair = [](std::uint32_t half_word) -> std::uint32_t {
        __nv_fp8x2_e4m3 raw;
        raw.__x         = static_cast<std::uint16_t>(half_word & 0xffffu);
        const float2 f  = static_cast<float2>(raw);
        const __half2 h = __floats2half2_rn(f.x, f.y);
        return *reinterpret_cast<const std::uint32_t*>(&h);
    };
    lo = cvt_pair(w);
    hi = cvt_pair(w >> 16);
#endif
}

/// Decodes 1 E4M3FN scale byte to FP32.
__device__ __forceinline__ float e4m3_to_f32(std::uint8_t b) {
    __nv_fp8x2_e4m3 raw;
    raw.__x = static_cast<std::uint16_t>(b) | (static_cast<std::uint16_t>(b) << 8);
    return static_cast<float2>(raw).x;
}

__device__ __forceinline__ std::uint32_t hmul2_u32(std::uint32_t a, std::uint32_t b) {
    const __half2 r =
        __hmul2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&b));
    return *reinterpret_cast<const std::uint32_t*>(&r);
}

__device__ __forceinline__ std::uint32_t bf16x2_u32_to_f16x2_u32(std::uint32_t bf16_pair) {
    const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&bf16_pair);
    const float2 f         = __bfloat1622float2(b);
    const __half2 h        = __floats2half2_rn(f.x, f.y);
    return *reinterpret_cast<const std::uint32_t*>(&h);
}

__device__ __forceinline__ std::uint32_t float2_to_bf16x2_u32(float lo, float hi) {
    const __nv_bfloat162 b = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const std::uint32_t*>(&b);
}

__device__ __forceinline__ void bar_init(std::uint64_t* b, std::uint32_t expected_arrivals) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
                 :
                 : "r"(smem_addr(b)), "r"(expected_arrivals)
                 : "memory");
#else
    (void)b;
    (void)expected_arrivals;
#endif
}

__device__ __forceinline__ void fence_mbarrier_init() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#elif __CUDA_ARCH__ >= 800
    __threadfence_block();
#endif
}

__device__ __forceinline__ void bar_wait(std::uint64_t* b, std::uint32_t phase) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("{\n.reg .pred done;\nwait_%=:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1, %2;\n"
                 "@done bra end_%=;\nbra wait_%=;\nend_%=:\n}\n"
                 :
                 : "r"(smem_addr(b)), "r"(phase), "r"(0x989680u)
                 : "memory");
#else
    (void)b;
    (void)phase;
#endif
}

__device__ __forceinline__ void bar_arrive(std::uint64_t* b) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" : : "r"(smem_addr(b)) : "memory");
#else
    (void)b;
#endif
}

__device__ __forceinline__ void cp_arrive(std::uint64_t* b) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];"
                 :
                 : "r"(smem_addr(b))
                 : "memory");
#else
    (void)b;
#endif
}

__device__ __forceinline__ void fence_reads() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#elif __CUDA_ARCH__ >= 800
    __threadfence_block();
#endif
}

/// Runtime gate for fused T=1 shared-expert + inline-select routing (`LUMENFOLD_MOE_T1_FUSED=0`
/// disables for A/B profiling).
inline bool t1_fused_enabled() noexcept {
    static const bool enabled = [] {
        const char* raw = std::getenv("LUMENFOLD_MOE_T1_FUSED");
        return raw == nullptr || std::strcmp(raw, "0") != 0;
    }();
    return enabled;
}

/// Configuration for the persistent warp-specialized W4A16 NVFP4 MoE stage buffer.
template <int KDim, int TT_, bool IsGateUp_, int Rows_ = 64, int CW_ = 4, int PW_ = 2,
          int Stages_ = 2>
struct W4A16StageConfig {
    static constexpr int kK          = KDim;
    static constexpr int kTT         = TT_;
    static constexpr int kNC         = (TT_ + 7) / 8;
    static constexpr bool kIsGateUp  = IsGateUp_;
    static constexpr int kRows       = Rows_;
    static constexpr int kBK         = 128;
    static constexpr int kStagesK    = (KDim + kBK - 1) / kBK;
    static constexpr int kStages     = Stages_;
    static constexpr int kCW         = CW_;
    static constexpr int kPW         = PW_;
    static constexpr int kThreads    = (kCW + kPW) * 32;
    static constexpr int kWRowStride = 80;               // 64B codes + 16B pad -> 0 bank conflicts
    static constexpr int kSRowStride = 8;                // 8B (2x uint32_t) scales per BK=128 stage
    static constexpr int kAStride    = 272;              // 256B + 16B pad -> 0 bank conflicts
    static constexpr int kWSlotBytes = kRows * kWRowStride;
    static constexpr int kSSlotBytes = kRows * kSRowStride;
    static constexpr int kASlotBytes = TT_ * kAStride;
    static constexpr int kSlotBytes  = kWSlotBytes + kSSlotBytes + kASlotBytes;
    static constexpr int kBarBytes   = 2 * kStages * 8; // full[kStages] + empty[kStages], 16B aligned
    static constexpr int kSmemBytes  = kBarBytes + kStages * kSlotBytes;

    static_assert(TT_ == 4 || TT_ == 8 || TT_ == 16);
    static_assert(Stages_ >= 2);
    static_assert(kRows == kPW * 32);
    static_assert(kRows == kCW * 16);
    static_assert(kSlotBytes % 16 == 0);
    static_assert(kBarBytes % 16 == 0);
    static_assert(kSmemBytes <= 96 * 1024);
};

} // namespace sinfer::ops::detail::tma_w4a16
