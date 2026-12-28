#pragma once

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"
#include "ops/kernel/func_attribute.cuh"
#include "ops/sparse_moe/sparse_moe_route.cuh"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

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

/// Runtime gate for SM80+/SM120 redux.sync alive-bitmask top-k routing (default ON; `=0` reverts).
inline bool fast_topk_enabled() noexcept {
    static const bool enabled = [] {
        const char* raw = std::getenv("LUMENFOLD_MOE_FAST_TOPK");
        return raw == nullptr || *raw == '\0' || std::strcmp(raw, "0") != 0;
    }();
    return enabled;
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

/// Returns true when the active CUDA device has Blackwell FP4 tensor cores built into this binary.
inline bool current_device_fp4_supported() noexcept {
    int device = 0, major = 0, minor = 0;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess) {
        return false;
    }
    return sinfer::fp4_tensor_cores(major * 10 + minor);
}

/// Policy mode for SM120 block-scaled `mxf4nvf4` persistent decode MMA.
enum class Nvfp4MmaGate : std::uint8_t { Off = 0, Auto = 1, ForceOn = 2 };

/// Reads `LUMENFOLD_SM120_MOE_NVFP4_MMA`: `"0"` disables, `"1"` forces ON for `tokens >= 2`,
/// unset/`"auto"` enables automatically once slice density reaches >= 2.0 tokens/expert
/// (`T >= 64` for `E=256, top_k=8`, or `LUMENFOLD_SM120_MOE_NVFP4_MMA_MIN_T` when set).
inline Nvfp4MmaGate sm120_moe_nvfp4_mma_gate() noexcept {
    static const Nvfp4MmaGate gate = [] {
        const char* raw = std::getenv("LUMENFOLD_SM120_MOE_NVFP4_MMA");
        if (raw == nullptr || *raw == '\0' || std::strcmp(raw, "auto") == 0) {
            return Nvfp4MmaGate::Auto;
        }
        if (std::strcmp(raw, "0") == 0) { return Nvfp4MmaGate::Off; }
        return Nvfp4MmaGate::ForceOn;
    }();
    return gate;
}

inline std::int32_t sm120_moe_nvfp4_mma_min_tokens() noexcept {
    static const std::int32_t min_t = [] {
        const char* raw = std::getenv("LUMENFOLD_SM120_MOE_NVFP4_MMA_MIN_T");
        if (raw == nullptr || *raw == '\0') { return 0; }
        const long parsed = std::strtol(raw, nullptr, 10);
        return parsed > 0 ? static_cast<std::int32_t>(parsed) : 0;
    }();
    return min_t;
}

/// Runtime gate for SM120 block-scaled `mxf4nvf4` persistent decode MMA
/// (`LUMENFOLD_SM120_MOE_NVFP4_MMA=0` falls back to legacy W4A16 `mma_f16`).
inline bool sm120_moe_nvfp4_mma_enabled() noexcept {
    return sm120_moe_nvfp4_mma_gate() != Nvfp4MmaGate::Off;
}

/// Per-slice crossover: keeps weight-BW-bound / sparse small-T (`T <= 32`) on exact
/// FP16-activation `mma_f16`, enabling `mxf4nvf4` MMA once compute density reaches
/// `>= 2` tokens/expert (`T >= 64` for `E=256, K=8`, reachable inside `kSparseMoeTmaW4A16SliceMax`).
inline bool sm120_moe_nvfp4_mma_enabled_for(std::int32_t tokens, std::int32_t experts,
                                              std::int32_t top_k) noexcept {
    const Nvfp4MmaGate gate = sm120_moe_nvfp4_mma_gate();
    if (gate == Nvfp4MmaGate::Off) { return false; }
    if (gate == Nvfp4MmaGate::ForceOn) { return tokens >= 2; }
    const std::int32_t explicit_min = sm120_moe_nvfp4_mma_min_tokens();
    if (explicit_min > 0) { return tokens >= explicit_min; }
    return tokens >= 32 &&
           (static_cast<std::int64_t>(tokens) * top_k) >=
               (static_cast<std::int64_t>(experts) * 2);
}

/// Runtime gate for fusing T<=8 combine directly into the persistent Down epilogue
/// (default OFF; set `LUMENFOLD_MOE_FUSED_COMBINE=1` to opt in).
inline bool fused_combine_enabled() noexcept {
    static const bool enabled = [] {
        const char* raw = std::getenv("LUMENFOLD_MOE_FUSED_COMBINE");
        return raw != nullptr && std::strcmp(raw, "1") == 0;
    }();
    return enabled;
}

__device__ __forceinline__ void bar_sync(int barrier_id, int thread_count) {
    asm volatile("bar.sync %0, %1;" : : "r"(barrier_id), "r"(thread_count) : "memory");
}

__device__ __forceinline__ void mbar_expect_tx(std::uint64_t* b, std::uint32_t bytes) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :
                 : "r"(smem_addr(b)), "r"(bytes)
                 : "memory");
#else
    (void)b;
    (void)bytes;
#endif
}

__device__ __forceinline__ void tma_load_2d(void* dst, const CUtensorMap* desc, std::int32_t c0,
                                            std::int32_t c1, std::uint64_t* bar) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3}], [%4];"
                 :
                 : "r"(smem_addr(dst)), "l"(desc), "r"(c0), "r"(c1), "r"(smem_addr(bar))
                 : "memory");
#else
    (void)dst;
    (void)desc;
    (void)c0;
    (void)c1;
    (void)bar;
#endif
}

/// Clears bit 7 (reserved in `.ue4m3`) and zeroes NaN bytes (`0x7f`/`0xff`) in 4 packed scale bytes.
__device__ __forceinline__ std::uint32_t sanitize_ue4m3x4(std::uint32_t v) {
    const std::uint32_t m = v & 0x7f7f7f7fu;
    return m & ~__vcmpeq4(m, 0x7f7f7f7fu);
}

/// Quantizes 16 float values into E2M1 codes (`codes_lo`, `codes_hi`) + E4M3FN block scale `s_byte`,
/// optionally subtracting the quantized approximation back into `vals` for residual multi-term MMA.
template <bool UpdateResidual>
__device__ __forceinline__ void quant_k16_e2m1_residual(float (&vals)[16],
                                                        std::uint32_t& codes_lo,
                                                        std::uint32_t& codes_hi,
                                                        std::uint8_t& s_byte) {
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) { amax = fmaxf(amax, fabsf(vals[i])); }
    if (!isfinite(amax) || amax <= 0.0f) {
        s_byte   = 0;
        codes_lo = 0;
        codes_hi = 0;
        return;
    }

    const float raw_sc = amax * (1.0f / 6.0f);
    std::uint8_t sb    = static_cast<std::uint8_t>(
        __nv_cvt_float_to_fp8(raw_sc, __NV_SATFINITE, __NV_E4M3));
    if ((sb & 0x7fu) == 0x7fu) { sb = 0x7eu; }
    if ((sb & 0x7fu) == 0u) {
        if (amax <= (1.0f / 2048.0f)) {
            s_byte   = 0;
            codes_lo = 0;
            codes_hi = 0;
            return;
        }
        sb = 0x01u;
    }

    s_byte            = sb & 0x7fu;
    const float sc    = e4m3_to_f32(s_byte);
    const float inv_s = __frcp_rn(sc);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    std::uint32_t bytes[8];
    if constexpr (UpdateResidual) {
        std::uint32_t h_dec[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            asm("{ .reg .b8 q; "
                "cvt.rn.satfinite.e2m1x2.f32 q, %3, %2; "
                "cvt.u32.u8 %0, q; "
                "cvt.rn.f16x2.e2m1x2 %1, q; }"
                : "=r"(bytes[i]), "=r"(h_dec[i])
                : "f"(vals[2 * i] * inv_s), "f"(vals[2 * i + 1] * inv_s));
            const float2 fq = __half22float2(*reinterpret_cast<const __half2*>(&h_dec[i]));
            vals[2 * i]     = fmaf(-sc, fq.x, vals[2 * i]);
            vals[2 * i + 1] = fmaf(-sc, fq.y, vals[2 * i + 1]);
        }
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            asm("{ .reg .b8 q; "
                "cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; "
                "cvt.u32.u8 %0, q; }"
                : "=r"(bytes[i])
                : "f"(vals[2 * i] * inv_s), "f"(vals[2 * i + 1] * inv_s));
        }
    }
    codes_lo = (bytes[0] & 0xffu) | ((bytes[1] & 0xffu) << 8) | ((bytes[2] & 0xffu) << 16) |
               ((bytes[3] & 0xffu) << 24);
    codes_hi = (bytes[4] & 0xffu) | ((bytes[5] & 0xffu) << 8) | ((bytes[6] & 0xffu) << 16) |
               ((bytes[7] & 0xffu) << 24);
#else
    auto encode_sw = [](float x, float& qval) -> std::uint32_t {
        const float a      = fabsf(x);
        const std::uint32_t c = a <= 0.25f  ? 0u
                                : a < 0.75f ? 1u
                                : a <= 1.25f ? 2u
                                : a < 1.75f ? 3u
                                : a <= 2.5f ? 4u
                                : a < 3.5f  ? 5u
                                : a <= 5.0f ? 6u
                                            : 7u;
        constexpr float kV[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
        const std::uint32_t s = __float_as_uint(x) >> 31;
        qval                  = s ? -kV[c] : kV[c];
        return c | (s << 3);
    };
    std::uint32_t packed_lo = 0u;
    std::uint32_t packed_hi = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float q0 = 0.0f, q1 = 0.0f;
        const std::uint32_t c0 = encode_sw(vals[2 * i] * inv_s, q0);
        const std::uint32_t c1 = encode_sw(vals[2 * i + 1] * inv_s, q1);
        const std::uint32_t b  = c0 | (c1 << 4);
        if (i < 4) {
            packed_lo |= (b << (8 * i));
        } else {
            packed_hi |= (b << (8 * (i - 4)));
        }
        if constexpr (UpdateResidual) {
            vals[2 * i]     = fmaf(-sc, q0, vals[2 * i]);
            vals[2 * i + 1] = fmaf(-sc, q1, vals[2 * i + 1]);
        }
    }
    codes_lo = packed_lo;
    codes_hi = packed_hi;
#endif
}

inline CUtensorMap cached_w4a16_weight_tma_2d(const std::uint8_t* ptr, std::uint64_t cols,
                                             std::uint64_t rows, std::uint32_t box_cols,
                                             std::uint32_t box_rows) {
    struct Entry {
        int device;
        const std::uint8_t* ptr;
        std::uint64_t cols;
        std::uint64_t rows;
        std::uint32_t box_cols;
        std::uint32_t box_rows;
        CUtensorMap map;
    };
    static std::mutex mutex;
    static std::vector<Entry> cache;

    int device = 0;
    (void)cudaGetDevice(&device);
    std::lock_guard<std::mutex> lock(mutex);
    for (const auto& e : cache) {
        if (e.device == device && e.ptr == ptr && e.cols == cols && e.rows == rows &&
            e.box_cols == box_cols && e.box_rows == box_rows) {
            return e.map;
        }
    }

    CUtensorMap map{};
    const std::uint64_t dims[2]   = {cols, rows};
    const std::uint64_t stride[1] = {cols};
    const std::uint32_t box[2]    = {box_cols, box_rows};
    const std::uint32_t step[2]   = {1, 1};
    const CUresult st = cuTensorMapEncodeTiled(
        &map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<std::uint8_t*>(ptr), dims, stride, box,
        step, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (st != CUDA_SUCCESS) {
        const char* name = nullptr;
        (void)cuGetErrorName(st, &name);
        throw std::runtime_error(std::string("sparse_moe tma_w4a16 cuTensorMapEncodeTiled: ") +
                                 (name != nullptr ? name : "CUDA error"));
    }
    if (cache.size() >= 1024) { cache.erase(cache.begin(), cache.begin() + 256); }
    cache.push_back(Entry{device, ptr, cols, rows, box_cols, box_rows, map});
    return map;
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

/// Configuration for the SM120 block-scaled (`mxf4nvf4`) 2D-TMA + 3-term residual activation
/// persistent kernel. Places `W_s[kStages]` first at 512B-aligned SMEM offset 0.
template <int KDim, int TT_, bool IsGateUp_, int Rows_ = 64, int CW_ = 4, int PW_ = 1,
          int Stages_ = 2>
struct Nvfp4MmaStageConfig {
    static constexpr int kK          = KDim;
    static constexpr int kTT         = TT_;
    static constexpr int kNC         = (TT_ + 7) / 8;
    static constexpr int kActRows    = kNC * 8;
    static constexpr bool kIsGateUp  = IsGateUp_;
    static constexpr int kRows       = Rows_;
    static constexpr int kBK         = 128;
    static constexpr int kStagesK    = (KDim + kBK - 1) / kBK;
    static constexpr int kStages     = Stages_;
    static constexpr int kCW         = CW_;
    static constexpr int kPW         = PW_;
    static constexpr int kThreads    = (kCW + kPW) * 32;
    static constexpr int kWRowStride = 64;
    static constexpr int kSRowStride = 8;
    static constexpr int kAStride    = 272; // 128 * 2B (BF16) + 16B pad
    static constexpr int kWSlotBytes = kRows * kWRowStride;
    static constexpr int kSSlotBytes = kRows * kSRowStride;
    static constexpr int kASlotBytes = TT_ * kAStride;
    static constexpr int kWAllBytes  = kStages * kWSlotBytes;
    static constexpr int kSAllBytes  = kStages * kSSlotBytes;
    static constexpr int kAAllBytes  = kStages * kASlotBytes;
    static constexpr int kBarOffset =
        ((kWAllBytes + kSAllBytes + kAAllBytes) + 15) & ~15;
    static constexpr int kBarBytes  = 2 * kStages * 8;
    static constexpr int kAQOffset  = ((kBarOffset + kBarBytes) + 15) & ~15;
    static constexpr int kAQBytes   = 3 * kActRows * 64;
    static constexpr int kASFOffset = kAQOffset + kAQBytes;
    static constexpr int kASFBytes  = 3 * kActRows * 8;
    static constexpr int kInvPsOff  = kASFOffset + kASFBytes;
    static constexpr int kInvPsBytes = kActRows * 4;
    static constexpr int kSmemBytes  = ((kInvPsOff + kInvPsBytes) + 15) & ~15;

    static_assert(TT_ == 4 || TT_ == 8 || TT_ == 16);
    static_assert(Stages_ >= 2);
    static_assert(kRows == 32 || kRows == 64);
    static_assert(kRows == kCW * 16);
    static_assert(kWSlotBytes % 512 == 0);
    static_assert(kSmemBytes <= 96 * 1024);
};

__device__ __forceinline__ std::uint64_t evict_first_l2_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    std::uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(policy));
    return policy;
#else
    return 0ULL;
#endif
}

__device__ __forceinline__ void cp_async16_cg_ef(void* smem_dst, const void* gmem_src,
                                                 std::uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                 :
                 : "r"(smem_addr(smem_dst)), "l"(gmem_src), "l"(policy)
                 : "memory");
#else
    (void)policy;
    cp_async<16, Cache::cg>(smem_dst, gmem_src);
#endif
}

} // namespace sinfer::ops::detail::tma_w4a16
