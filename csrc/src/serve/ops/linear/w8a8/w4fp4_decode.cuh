#pragma once

// lumenfold vendor patch (PATCHES.md #22): W4 decode kernel over the derived
// NVFP4 plane (fp4 profile, stage 2).
//
// Twin of w8_k2048_decode.cuh with half the weight traffic: one warp per
// output row, 256 values per phase, 4 e2m1 code bytes per lane per phase
// (one u32 load vs the W8 kernel's uint2), ue4m3 per-16 block scales
// shuffled from the low half-warp, and the f32 per-row scale applied once
// at the end. Decode stays A16 (BF16 activations) — at T=1 the weight
// bytes are the bottleneck, not compute.
//
// Graph discipline: the engine's pre-capture warmup decode derives the
// plane eagerly (program_impl runs one eager decode + synchronize before
// capturing), so capture bakes the plane pointers; w4fp4_plane_for
// refuses to derive or wait on events while a stream is capturing.

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/warp.cuh"
#include "ops/linear/w8/w8_k2048_decode.cuh"  // W8DecodeStoreEpilogue, shared Output types

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <cstdlib>
#include <type_traits>

namespace sinfer::ops::detail {

bool w4fp4_dense_decode_enabled() noexcept;

__device__ __forceinline__ float w4fp4_e2m1_decode(unsigned nib) {
    // Direct fp32 bit assembly (e2m1 is a float format): m >= 2 -> exponent
    // 126 + (m >> 1) with mantissa bit (m & 1); m in {0, 1} -> m * 0.5f.
    const unsigned m    = nib & 7u;
    const unsigned bits = (m >= 2u ? ((126u + (m >> 1)) << 23) | ((m & 1u) << 22)
                                   : m * 0x3F000000u) |
                          ((nib & 8u) << 28);
    return __uint_as_float(bits);
}

__device__ __forceinline__ void w4fp4_e2m1x8_f32(std::uint32_t packed, float (&w)[8]) {
#if (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1000) || \
    (defined(__CUDA_ARCH_SPECIFIC__) && __CUDA_ARCH_SPECIFIC__ >= 1000)
    std::uint32_t h0, h1, h2, h3;
    asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3; }"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
        : "r"(packed));
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
    w[0]            = f0.x;
    w[1]            = f0.y;
    w[2]            = f1.x;
    w[3]            = f1.y;
    w[4]            = f2.x;
    w[5]            = f2.y;
    w[6]            = f3.x;
    w[7]            = f3.y;
#else
#pragma unroll
    for (int i = 0; i < 8; ++i) { w[i] = w4fp4_e2m1_decode((packed >> (4 * i)) & 0xFu); }
#endif
}

__device__ __forceinline__ float w4fp4_ue4m3_decode(unsigned byte) {
    const float normal = __uint_as_float((byte + 0x3C0u) << 20);
    const float sub    = static_cast<float>(byte) * (1.0f / 512.0f);
    return (byte >= 8u) ? normal : sub;
}

struct W4Fp4BatchStoreEpilogue {};

template <std::int32_t Rows, std::int32_t RowsPerCta, class Output,
          class Epilogue = W8DecodeStoreEpilogue, std::int32_t K = 2048,
          int MinBlocks = (RowsPerCta <= 4 ? 4 : 2)>
__global__ __launch_bounds__(RowsPerCta * 32, MinBlocks) void w4fp4_decode_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ sf, const float* __restrict__ row_scales, Output output,
    Epilogue epilogue = {}) {
    static_assert(Rows > 0 && RowsPerCta > 0 && (Rows % RowsPerCta) == 0);
    static_assert(RowsPerCta * 32 <= 1024);
    constexpr int kK                 = K;
    constexpr int kValuesPerLane     = 8;
    constexpr int kValuesPerPhase    = 32 * kValuesPerLane;  // 256
    constexpr int kSfPerPhase        = kValuesPerPhase / 16; // 16 ue4m3 bytes
    constexpr int kPhases            = kK / kValuesPerPhase;
    constexpr unsigned kFullWarpMask = 0xffffffffu;
    static_assert(kK % kValuesPerPhase == 0);

    const int lane               = static_cast<int>(threadIdx.x) & 31;
    const int warp               = static_cast<int>(threadIdx.x) >> 5;
    const int cta_row0           = static_cast<int>(blockIdx.x) * RowsPerCta;
    const int row                = cta_row0 + warp;
    const std::uint8_t* code_row = codes + static_cast<std::int64_t>(row) * (kK / 2);
    const std::uint8_t* sf_row   = sf + static_cast<std::int64_t>(row) * (kK / 16);

    float accumulator = 0.0f;
#pragma unroll
    for (int phase = 0; phase < kPhases; ++phase) {
        // Lane l's 8 values live entirely inside 16-group (l >> 1).
        unsigned sf_bits = 0;
        if (lane < kSfPerPhase) { sf_bits = sf_row[phase * kSfPerPhase + lane]; }
        sf_bits           = __shfl_sync(kFullWarpMask, sf_bits, lane >> 1);
        const float scale = w4fp4_ue4m3_decode(sf_bits);

        const int phase_k = phase * kValuesPerPhase + lane * kValuesPerLane;
        const std::uint32_t packed =
            *reinterpret_cast<const std::uint32_t*>(code_row + phase_k / 2);
        float weightv[kValuesPerLane];
        w4fp4_e2m1x8_f32(packed, weightv);
        const uint4 values = load_vec<uint4>(x + phase_k);
        const float2 x0    = bf16x2_bits_to_float2(values.x);
        const float2 x1    = bf16x2_bits_to_float2(values.y);
        const float2 x2    = bf16x2_bits_to_float2(values.z);
        const float2 x3    = bf16x2_bits_to_float2(values.w);

        float p0    = fmaf(weightv[0], x0.x, 0.0f);
        float p1    = fmaf(weightv[1], x0.y, 0.0f);
        p0          = fmaf(weightv[2], x1.x, p0);
        p1          = fmaf(weightv[3], x1.y, p1);
        p0          = fmaf(weightv[4], x2.x, p0);
        p1          = fmaf(weightv[5], x2.y, p1);
        p0          = fmaf(weightv[6], x3.x, p0);
        p1          = fmaf(weightv[7], x3.y, p1);
        accumulator = fmaf(p0 + p1, scale, accumulator);
    }

    accumulator *= row_scales[row];
    accumulator = warp_reduce_sum(accumulator);
    if (lane == 0) { epilogue(output, cta_row0, row, accumulator); }
}

// lumenfold vendor patch (PATCHES.md #28): batched twin for T=2..16. Weight
// codes and block scales are loaded and decoded ONCE per phase and fanned
// across up to MaxTokens resident accumulators, so the round keeps the W4
// plane's halved weight traffic under batching (activations are tiny and
// L2-resident across the row warps). `tokens` is the runtime batch
// (2..MaxTokens); pick the smallest MaxTokens bucket covering it to bound
// register pressure.
template <std::int32_t Rows, std::int32_t RowsPerCta, class Output, std::int32_t MaxTokens,
          std::int32_t K = 2048, class Epilogue = W4Fp4BatchStoreEpilogue, bool ExactTokens = false,
          int MinBlocks = (RowsPerCta <= 4 ? 4 : 2)>
__global__ __launch_bounds__(RowsPerCta * 32, MinBlocks) void w4fp4_decode_batch_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ sf, const float* __restrict__ row_scales, Output output,
    std::int32_t tokens, Epilogue epilogue = {}) {
    static_assert(Rows > 0 && RowsPerCta > 0 && (Rows % RowsPerCta) == 0);
    static_assert(MaxTokens >= 2 && MaxTokens <= 16); // 32-bucket rejected by measurement (PATCHES.md #29): register spill loses to the tile
    constexpr int kK                 = K;
    constexpr int kValuesPerLane     = 8;
    constexpr int kValuesPerPhase    = 32 * kValuesPerLane;
    constexpr int kSfPerPhase        = kValuesPerPhase / 16;
    constexpr int kPhases            = kK / kValuesPerPhase;
    constexpr unsigned kFullWarpMask = 0xffffffffu;
    static_assert(kK % kValuesPerPhase == 0);

    const int lane               = static_cast<int>(threadIdx.x) & 31;
    const int warp               = static_cast<int>(threadIdx.x) >> 5;
    const int cta_row0           = static_cast<int>(blockIdx.x) * RowsPerCta;
    const int row                = cta_row0 + warp;
    const std::uint8_t* code_row = codes + static_cast<std::int64_t>(row) * (kK / 2);
    const std::uint8_t* sf_row   = sf + static_cast<std::int64_t>(row) * (kK / 16);

    float accumulator[MaxTokens];
#pragma unroll
    for (int t = 0; t < MaxTokens; ++t) { accumulator[t] = 0.0f; }

#pragma unroll
    for (int phase = 0; phase < kPhases; ++phase) {
        unsigned sf_bits = 0;
        if (lane < kSfPerPhase) { sf_bits = sf_row[phase * kSfPerPhase + lane]; }
        sf_bits           = __shfl_sync(kFullWarpMask, sf_bits, lane >> 1);
        const float scale = w4fp4_ue4m3_decode(sf_bits);

        const int phase_k = phase * kValuesPerPhase + lane * kValuesPerLane;
        const std::uint32_t packed =
            *reinterpret_cast<const std::uint32_t*>(code_row + phase_k / 2);
        float weightv[kValuesPerLane];
        w4fp4_e2m1x8_f32(packed, weightv);

        const auto accum_token = [&](int t) {
            const uint4 values = load_vec<uint4>(x + static_cast<std::int64_t>(t) * kK + phase_k);
            const float2 x0    = bf16x2_bits_to_float2(values.x);
            const float2 x1    = bf16x2_bits_to_float2(values.y);
            const float2 x2    = bf16x2_bits_to_float2(values.z);
            const float2 x3    = bf16x2_bits_to_float2(values.w);
            float p0           = fmaf(weightv[0], x0.x, 0.0f);
            float p1           = fmaf(weightv[1], x0.y, 0.0f);
            p0                 = fmaf(weightv[2], x1.x, p0);
            p1                 = fmaf(weightv[3], x1.y, p1);
            p0                 = fmaf(weightv[4], x2.x, p0);
            p1                 = fmaf(weightv[5], x2.y, p1);
            p0                 = fmaf(weightv[6], x3.x, p0);
            p1                 = fmaf(weightv[7], x3.y, p1);
            accumulator[t]     = fmaf(p0 + p1, scale, accumulator[t]);
        };

        if constexpr (ExactTokens) {
#pragma unroll
            for (int t = 0; t < MaxTokens; ++t) { accum_token(t); }
        } else {
            for (int t = 0; t < tokens; ++t) { accum_token(t); }
        }
    }

    const float row_scale = row_scales[row];
    if constexpr (std::is_same_v<Epilogue, W4Fp4BatchStoreEpilogue>) {
        if constexpr (ExactTokens) {
#pragma unroll
            for (int t = 0; t < MaxTokens; ++t) {
                const float value = warp_reduce_sum(accumulator[t]) * row_scale;
                if (lane == 0) { *output.tile(cta_row0).at(row, t) = __float2bfloat16_rn(value); }
            }
        } else {
            for (int t = 0; t < tokens; ++t) {
                const float value = warp_reduce_sum(accumulator[t]) * row_scale;
                if (lane == 0) { *output.tile(cta_row0).at(row, t) = __float2bfloat16_rn(value); }
            }
        }
        (void)epilogue;
    } else {
        static_assert(ExactTokens, "Custom W4Fp4 batch epilogue expects ExactTokens");
#pragma unroll
        for (int t = 0; t < MaxTokens; ++t) {
            accumulator[t] = warp_reduce_sum(accumulator[t]) * row_scale;
        }
        if (lane == 0) { epilogue.store(row, accumulator); }
    }
}

__device__ __forceinline__ float w4fp4_dot8(std::uint32_t packed, float scale,
                                            const __nv_bfloat16* x_ptr, float acc) {
    float w[8];
    w4fp4_e2m1x8_f32(packed, w);
    const uint4 xv  = load_ldg<uint4>(x_ptr);
    const float2 x0 = bf16x2_bits_to_float2(xv.x);
    const float2 x1 = bf16x2_bits_to_float2(xv.y);
    const float2 x2 = bf16x2_bits_to_float2(xv.z);
    const float2 x3 = bf16x2_bits_to_float2(xv.w);
    const float p0  = fmaf(w[3], x1.y, fmaf(w[2], x1.x, fmaf(w[1], x0.y, w[0] * x0.x)));
    const float p1  = fmaf(w[7], x3.y, fmaf(w[6], x3.x, fmaf(w[5], x2.y, w[4] * x2.x)));
    return fmaf(p0 + p1, scale, acc);
}

inline bool w4fp4_u4_enabled() noexcept {
    static const bool enabled = [] {
        const char* raw = std::getenv("LUMENFOLD_W4FP4_U4");
        return raw == nullptr || raw[0] != '0';
    }();
    return enabled;
}

inline bool w4fp4_pdl_enabled() noexcept {
    static const bool enabled = [] {
        const char* raw = std::getenv("LUMENFOLD_W4FP4_PDL");
        return raw != nullptr && raw[0] == '1';
    }();
    return enabled;
}

template <class Kernel, class... Args>
inline void launch_w4fp4_kernel(dim3 grid, dim3 block, cudaStream_t stream, Kernel kernel,
                                Args... args) {
    if (w4fp4_pdl_enabled()) {
        CUDA_CHECK(pdl::launch_dependent({grid, block, 0, stream}, kernel, args...));
    } else {
        kernel<<<grid, block, 0, stream>>>(args...);
        CUDA_CHECK(cudaGetLastError());
    }
}

// High-occupancy vectorized T=1 NVFP4 decode kernel:
// - Streams 128-bit (uint4 = 32 weights) + tail 64-bit (uint2 = 16 weights) loads per iteration
//   to avoid local-memory register spills while issuing PDL dependency wait after first weight load.
// - Supports WarpsPerRow > 1 intra-CTA split-K for very small row counts (e.g. 512x2560).
template <std::int32_t Rows, std::int32_t RowsPerCta, std::int32_t WarpsPerRow, class Output,
          class Epilogue = W8DecodeStoreEpilogue, std::int32_t K = 2048,
          std::int32_t MinBlocks = (RowsPerCta * WarpsPerRow <= 4 ? 8 : 4)>
__global__ __launch_bounds__(RowsPerCta* WarpsPerRow * 32, MinBlocks) void w4fp4_decode_u4_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ sf, const float* __restrict__ row_scales, Output output,
    Epilogue epilogue = {}) {
    static_assert(Rows > 0 && RowsPerCta > 0 && (Rows % RowsPerCta) == 0);
    static_assert(WarpsPerRow >= 1 && WarpsPerRow <= 16);
    static_assert(RowsPerCta * WarpsPerRow <= 32);
    static_assert((K % (WarpsPerRow * 512)) == 0);
    constexpr int kWarpK    = K / WarpsPerRow;
    constexpr int kU4       = kWarpK / 1024;
    constexpr bool kHasTail = (kWarpK % 1024) == 512;

    const int tid         = static_cast<int>(threadIdx.x);
    const int lane        = tid & 31;
    const int warp        = tid >> 5;
    const int local_row   = warp / WarpsPerRow;
    const int warp_in_row = warp - local_row * WarpsPerRow;
    const int cta_row0    = static_cast<int>(blockIdx.x) * RowsPerCta;
    const int row         = cta_row0 + local_row;
    const int warp_k0     = warp_in_row * kWarpK;

    const std::uint8_t* code_base = codes + static_cast<std::int64_t>(row) * (K / 2) + warp_k0 / 2;
    const std::uint8_t* sf_base   = sf + static_cast<std::int64_t>(row) * (K / 16) + warp_k0 / 16;
    const __nv_bfloat16* x_base   = x + warp_k0;

    float accumulator = 0.0f;
    if constexpr (kU4 > 0) {
        for (int i = 0; i < kU4; ++i) {
            const uint4 c_u4        = load_ldg<uint4>(code_base + i * 512 + lane * 16);
            const std::uint16_t sf2 = load_ldg<std::uint16_t>(sf_base + i * 64 + lane * 2);
            if (i == 0) { pdl::wait_for_dependencies(); }
            const float s0            = w4fp4_ue4m3_decode(sf2 & 0xffu);
            const float s1            = w4fp4_ue4m3_decode(sf2 >> 8);
            const __nv_bfloat16* x_u4 = x_base + i * 1024 + lane * 32;
            accumulator               = w4fp4_dot8(c_u4.x, s0, x_u4 + 0, accumulator);
            accumulator               = w4fp4_dot8(c_u4.y, s0, x_u4 + 8, accumulator);
            accumulator               = w4fp4_dot8(c_u4.z, s1, x_u4 + 16, accumulator);
            accumulator               = w4fp4_dot8(c_u4.w, s1, x_u4 + 24, accumulator);
        }
    }
    if constexpr (kHasTail) {
        const uint2 c_tail      = load_ldg<uint2>(code_base + kU4 * 512 + lane * 8);
        const std::uint8_t sf_t = load_ldg<std::uint8_t>(sf_base + kU4 * 64 + lane);
        if constexpr (kU4 == 0) { pdl::wait_for_dependencies(); }
        const float st            = w4fp4_ue4m3_decode(sf_t);
        const __nv_bfloat16* x_u2 = x_base + kU4 * 1024 + lane * 16;
        accumulator               = w4fp4_dot8(c_tail.x, st, x_u2 + 0, accumulator);
        accumulator               = w4fp4_dot8(c_tail.y, st, x_u2 + 8, accumulator);
    }

    accumulator = warp_reduce_sum(accumulator);
    if constexpr (WarpsPerRow == 1) {
        if (lane == 0) { epilogue(output, cta_row0, row, accumulator * row_scales[row]); }
    } else {
        __shared__ float warp_red[RowsPerCta][WarpsPerRow];
        if (lane == 0) { warp_red[local_row][warp_in_row] = accumulator; }
        __syncthreads();
        if (warp_in_row == 0 && lane == 0) {
            float total = 0.0f;
#pragma unroll
            for (int w = 0; w < WarpsPerRow; ++w) { total += warp_red[local_row][w]; }
            epilogue(output, cta_row0, row, total * row_scales[row]);
        }
    }
    if constexpr (RowsPerCta * WarpsPerRow > 1) { __syncthreads(); }
    pdl::trigger_dependents();
}

template <std::int32_t Rows, std::int32_t RowsPerCta, class Output, std::int32_t MaxTokens,
          std::int32_t K = 2048, class Epilogue = W4Fp4BatchStoreEpilogue,
          bool ExactTokens = false,
          std::int32_t MinBlocks =
              (RowsPerCta <= 2 ? 16 : (RowsPerCta <= 4 ? (MaxTokens <= 8 ? 8 : 6) : 4))>
__global__ __launch_bounds__(RowsPerCta * 32, MinBlocks) void w4fp4_decode_u4_batch_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ sf, const float* __restrict__ row_scales, Output output,
    std::int32_t tokens, Epilogue epilogue = {}) {
    static_assert(Rows > 0 && RowsPerCta > 0 && (Rows % RowsPerCta) == 0);
    static_assert(MaxTokens >= 1 && MaxTokens <= 16 && RowsPerCta * 32 <= 1024);
    static_assert((K % 512) == 0);
    constexpr int kU2 = K / 512;

    const int lane                = static_cast<int>(threadIdx.x) & 31;
    const int warp                = static_cast<int>(threadIdx.x) >> 5;
    const int cta_row0            = static_cast<int>(blockIdx.x) * RowsPerCta;
    const int row                 = cta_row0 + warp;
    const std::uint8_t* code_row  = codes + static_cast<std::int64_t>(row) * (K / 2);
    const std::uint8_t* sf_row    = sf + static_cast<std::int64_t>(row) * (K / 16);

    float accumulator[MaxTokens]{};

    const auto accum_word = [&](std::uint32_t packed, float scale, int k_sub) {
        float w[8];
        w4fp4_e2m1x8_f32(packed, w);
        auto accum_tok = [&](int t) {
            const uint4 xv  = load_ldg<uint4>(x + static_cast<std::int64_t>(t) * K + k_sub);
            const float2 x0 = bf16x2_bits_to_float2(xv.x);
            const float2 x1 = bf16x2_bits_to_float2(xv.y);
            const float2 x2 = bf16x2_bits_to_float2(xv.z);
            const float2 x3 = bf16x2_bits_to_float2(xv.w);
            const float p0  = fmaf(w[3], x1.y, fmaf(w[2], x1.x, fmaf(w[1], x0.y, w[0] * x0.x)));
            const float p1  = fmaf(w[7], x3.y, fmaf(w[6], x3.x, fmaf(w[5], x2.y, w[4] * x2.x)));
            accumulator[t]  = fmaf(p0 + p1, scale, accumulator[t]);
        };
        if constexpr (ExactTokens) {
#pragma unroll
            for (int t = 0; t < MaxTokens; ++t) { accum_tok(t); }
        } else {
            for (int t = 0; t < tokens; ++t) { accum_tok(t); }
        }
    };

    for (int i = 0; i < kU2; ++i) {
        const uint2 packed      = load_ldg<uint2>(code_row + i * 256 + lane * 8);
        const std::uint8_t sf_b = load_ldg<std::uint8_t>(sf_row + i * 32 + lane);
        if (i == 0) { pdl::wait_for_dependencies(); }
        const float scale = w4fp4_ue4m3_decode(sf_b);
        const int k_base  = i * 512 + lane * 16;
        accum_word(packed.x, scale, k_base + 0);
        accum_word(packed.y, scale, k_base + 8);
    }

    const float row_scale = row_scales[row];
    if constexpr (std::is_same_v<Epilogue, W4Fp4BatchStoreEpilogue>) {
        if constexpr (ExactTokens) {
#pragma unroll
            for (int t = 0; t < MaxTokens; ++t) {
                const float value = warp_reduce_sum(accumulator[t]) * row_scale;
                if (lane == 0) { *output.tile(cta_row0).at(row, t) = __float2bfloat16_rn(value); }
            }
        } else {
            for (int t = 0; t < tokens; ++t) {
                const float value = warp_reduce_sum(accumulator[t]) * row_scale;
                if (lane == 0) { *output.tile(cta_row0).at(row, t) = __float2bfloat16_rn(value); }
            }
        }
        (void)epilogue;
    } else {
        static_assert(ExactTokens, "Custom W4Fp4 batch epilogue expects ExactTokens");
#pragma unroll
        for (int t = 0; t < MaxTokens; ++t) {
            accumulator[t] = warp_reduce_sum(accumulator[t]) * row_scale;
        }
        if (lane == 0) { epilogue.store(row, accumulator); }
    }
    if constexpr (RowsPerCta > 1) { __syncthreads(); }
    pdl::trigger_dependents();
}

} // namespace sinfer::ops::detail
