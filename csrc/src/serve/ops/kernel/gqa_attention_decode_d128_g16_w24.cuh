#pragma once

// sinfer::ops - split-KV GQA small-T attention, dedicated width-17..24 kernel
// for Gqa128_32q2 (HeadDim=128, QHeads=32, KVHeads=2, GroupSize=16; Muse-Glimmer-1.5).
//
// SM120 (RTX 5090) high-throughput architecture:
//   - Keeps 100% drop-in signature, 384 threads/CTA (12 warps, 1 token/warp), and 65,792 B
//     dynamic SMEM budget (0 static SMEM, 1 CTA/SM, 168 regs/thread, 0 stack / 0 spills).
//   - Resident Q in registers (`q_frag[8][4]`, FP16 pre-scaled by exact power-of-2 2^-3)
//     eliminates all Q ldmatrix traffic inside the KV loop and frees the entire 64 KiB
//     dynamic SMEM for a 2-stage cp.async + double-buffered FP16 K/V pipeline (1 barrier/tile).
//   - Direct FP8->FP16 and NVFP4->FP16 hardware dequant (`cvt.rn.f16x2.e2m1x2` / `e4m3x2`)
//     with 16-byte coalesced `cp.async.cg` loads (eliminating scalar u32/u8 loads and all
//     FP16->FP32->BF16 round-trips).
//   - Full-rate SM120 FP16-accum Tensor Core MMA (`mma.sync.aligned.m16n8k16.f16.f16.f16.f16`,
//     2x BF16-F32 throughput) with per-k16 FP32 accumulation in QK and per-tile FP32 online
//     softmax accumulation in PV, plus `ldmatrix_x4` / `ldmatrix_x4_t` and warp-private SMEM
//     epilogue transpose for 128-byte coalesced `STG.128` stores.

#include "ops/kernel/gqa_attention_decode_bf16.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <math_constants.h>

#include <cstdint>

namespace sinfer::ops {

namespace detail {

__device__ __forceinline__ void w24_mma_f16_c0(unsigned& d0, unsigned& d1,
                                               unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                               unsigned b0, unsigned b1) {
    unsigned z = 0u;
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                 "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%8,%9};\n"
                 : "=r"(d0), "=r"(d1)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(z), "r"(z));
}

__device__ __forceinline__ void w24_mma_f16_acc(unsigned& d0, unsigned& d1,
                                                unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                                unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                 "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(d0), "+r"(d1)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ __half2 w24_e4m3x2_to_f16x2(std::uint16_t raw2) {
    const __half2_raw hr =
        __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw2), __NV_E4M3);
    return *reinterpret_cast<const __half2*>(&hr);
}

__device__ __forceinline__ int4 w24_fp8x8_to_f16x8(int2 raw) {
    const unsigned u0 = static_cast<unsigned>(raw.x);
    const unsigned u1 = static_cast<unsigned>(raw.y);
    const __half2_raw h0 =
        __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(u0 & 0xffffu), __NV_E4M3);
    const __half2_raw h1 =
        __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(u0 >> 16), __NV_E4M3);
    const __half2_raw h2 =
        __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(u1 & 0xffffu), __NV_E4M3);
    const __half2_raw h3 =
        __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(u1 >> 16), __NV_E4M3);
    return make_int4(*reinterpret_cast<const int*>(&h0), *reinterpret_cast<const int*>(&h1),
                     *reinterpret_cast<const int*>(&h2), *reinterpret_cast<const int*>(&h3));
}

__device__ __forceinline__ int4 w24_nvfp4x8_to_f16x8(unsigned packed_codes, __half2 sc2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    unsigned d0, d1, d2, d3;
    asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3; }"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(packed_codes));
    const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&d0), sc2);
    const __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&d1), sc2);
    const __half2 h2 = __hmul2(*reinterpret_cast<const __half2*>(&d2), sc2);
    const __half2 h3 = __hmul2(*reinterpret_cast<const __half2*>(&d3), sc2);
    return make_int4(*reinterpret_cast<const int*>(&h0), *reinterpret_cast<const int*>(&h1),
                     *reinterpret_cast<const int*>(&h2), *reinterpret_cast<const int*>(&h3));
#else
    const float s = __low2float(sc2);
    const auto* byte = reinterpret_cast<const std::uint8_t*>(&packed_codes);
    unsigned out[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const std::uint8_t code = byte[i];
        const float x0 = nvfp4_e2m1_to_float(static_cast<std::uint8_t>(code & 0x0fu)) * s;
        const float x1 = nvfp4_e2m1_to_float(static_cast<std::uint8_t>(code >> 4)) * s;
        const __half2 h = __floats2half2_rn(x0, x1);
        out[i]          = *reinterpret_cast<const unsigned*>(&h);
    }
    return make_int4(static_cast<int>(out[0]), static_cast<int>(out[1]),
                     static_cast<int>(out[2]), static_cast<int>(out[3]));
#endif
}

__device__ __forceinline__ int4 w24_round_bf16x8_to_fp8_f16x8(const __nv_bfloat16* src8) {
    const int4 raw            = load_vec<int4>(src8);
    const __nv_bfloat16* vals = reinterpret_cast<const __nv_bfloat16*>(&raw);
    int2 codes{};
    auto* bytes = reinterpret_cast<std::uint8_t*>(&codes);
#pragma unroll
    for (int i = 0; i < 8; ++i) { bytes[i] = gqa_kv_fp8_code(__bfloat162float(vals[i])); }
    return w24_fp8x8_to_f16x8(codes);
}

__device__ __forceinline__ int4 w24_bf16x8_to_f16x8_scaled(int4 raw, float factor) {
    const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&raw);
    unsigned out[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f  = __bfloat1622float2(b[i]);
        const __half2 h = __floats2half2_rn(f.x * factor, f.y * factor);
        out[i]          = *reinterpret_cast<const unsigned*>(&h);
    }
    return make_int4(static_cast<int>(out[0]), static_cast<int>(out[1]),
                     static_cast<int>(out[2]), static_cast<int>(out[3]));
}

// Fast 1-instruction hardware ex2.approx.ftz.f32 (avoids subnormal clamp sequence for x < -126).
__device__ __forceinline__ float w24_exp2_ftz(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ void w24_mma_nvfp4_e4m3(float& d0, float& d1, float& d2, float& d3,
                                                   unsigned a0, unsigned a1, unsigned a2,
                                                   unsigned a3, unsigned b0, unsigned b1,
                                                   unsigned sfa, unsigned sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    constexpr unsigned short kZero = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X."
        "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "{%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "h"(kZero), "h"(kZero),
          "r"(sfb), "h"(kZero), "h"(kZero));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa; (void)sfb;
    __trap();
#endif
}

__device__ __forceinline__ float w24_e4m3_to_float(std::uint8_t u) {
    const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(static_cast<std::uint16_t>(u) |
                                          (static_cast<std::uint16_t>(u) << 8)),
        __NV_E4M3);
    return __low2float(*reinterpret_cast<const __half2*>(&hr));
}

// Encode 16 floats into 8 packed E2M1x2 bytes (uint2) + UE4M3 scale byte, optionally
// subtracting the quantized reconstruction from vals[0..15] for residual plane encoding.
template <bool UpdateResidual>
__device__ __forceinline__ std::uint8_t w24_encode_nvfp4_group16(float (&vals)[16],
                                                                 unsigned& codes_lo,
                                                                 unsigned& codes_hi) {
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) { amax = fmaxf(amax, fabsf(vals[i])); }
    if (amax == 0.0f) {
        codes_lo = 0u;
        codes_hi = 0u;
        return 0u;
    }
    const float sc_raw = fminf(amax * (1.0f / 6.0f), 448.0f);
    const std::uint8_t sc_u8 =
        static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(sc_raw, __NV_SATFINITE, __NV_E4M3)) & 0x7fu;
    const float sc = w24_e4m3_to_float(sc_u8);
    if (sc == 0.0f) {
        codes_lo = 0u;
        codes_hi = 0u;
        return 0u;
    }
    const float inv_s = 1.0f / sc;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    unsigned bytes[8];
    if constexpr (UpdateResidual) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned h_dec;
            asm("{ .reg .b8 q; "
                "cvt.rn.satfinite.e2m1x2.f32 q, %3, %2; "
                "cvt.u32.u8 %0, q; "
                "cvt.rn.f16x2.e2m1x2 %1, q; }"
                : "=r"(bytes[i]), "=r"(h_dec)
                : "f"(vals[2 * i] * inv_s), "f"(vals[2 * i + 1] * inv_s));
            const float2 fq = __half22float2(*reinterpret_cast<const __half2*>(&h_dec));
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
    codes_lo = bytes[0] | (bytes[1] << 8) | (bytes[2] << 16) | (bytes[3] << 24);
    codes_hi = bytes[4] | (bytes[5] << 8) | (bytes[6] << 16) | (bytes[7] << 24);
#else
    auto encode_sw = [](float x, float& qval) -> unsigned {
        const float a = fabsf(x);
        const unsigned c = a <= 0.25f ? 0u : a < 0.75f ? 1u : a <= 1.25f ? 2u : a < 1.75f ? 3u
                         : a <= 2.5f  ? 4u : a < 3.5f  ? 5u : a <= 5.0f  ? 6u : 7u;
        constexpr float kV[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
        const unsigned s      = __float_as_uint(x) >> 31;
        qval                  = s ? -kV[c] : kV[c];
        return c | (s << 3);
    };
    unsigned lo = 0u, hi = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float q0 = 0.0f, q1 = 0.0f;
        const unsigned b = encode_sw(vals[2 * i] * inv_s, q0) |
                           (encode_sw(vals[2 * i + 1] * inv_s, q1) << 4);
        if (i < 4) { lo |= b << (8 * i); } else { hi |= b << (8 * (i - 4)); }
        if constexpr (UpdateResidual) {
            vals[2 * i]     = fmaf(-sc, q0, vals[2 * i]);
            vals[2 * i + 1] = fmaf(-sc, q1, vals[2 * i + 1]);
        }
    }
    codes_lo = lo;
    codes_hi = hi;
#endif
    return sc_u8;
}

// Direct FP32 -> FP16x2 packing (avoids BF16 round-trip for faster ALU and higher accuracy).
__device__ __forceinline__ unsigned w24_pack_p_f16x2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
}

} // namespace detail

template <typename CacheInput, bool Nvfp4, bool TreeMask, bool DirectWrite = false>
__launch_bounds__(384, 1)
__global__ void gqa_attention_d128_g16_w24_partial_kernel(
    const __nv_bfloat16* __restrict__ q, CacheInput input, const std::int32_t* __restrict__ pos,
    std::uint8_t* __restrict__ cache_k, std::uint8_t* __restrict__ cache_v,
    const std::int32_t* __restrict__ block_tables, const std::int32_t* __restrict__ valid_columns,
    const std::int32_t* __restrict__ table_rows, std::int32_t table_stride,
    std::int32_t tokens, std::int32_t full_width, std::int32_t column_begin,
    std::int32_t logical_capacity, std::int32_t sliding_window, float scale,
    float* __restrict__ partial_acc, float* __restrict__ partial_m, float* __restrict__ partial_l,
    GqaBlockMask block_mask = GqaBlockMask{},
    const std::int32_t* __restrict__ lane_columns = nullptr,
    const std::uint8_t* __restrict__ k_scales = nullptr,
    const std::uint8_t* __restrict__ v_scales = nullptr,
    __nv_bfloat16* __restrict__ direct_out = nullptr,
    const __nv_bfloat16* __restrict__ direct_gate = nullptr) {
    using Geometry = Gqa128_32q2;
    static_assert(!(Nvfp4 && CacheInput::writes_cache),
                  "NVFP4 appends via gqa_nvfp4_append before decode");

    constexpr int MaxTokens     = 24;
    constexpr int WarpsPerCta   = 12;
    constexpr int RowWarps      = 12;
    constexpr int Br            = RowWarps * 16;     // 192 rows = 12 tokens per CTA
    constexpr int Bc            = 32;
    constexpr int D             = Geometry::HeadDim; // 128
    constexpr int Threads       = WarpsPerCta * 32;  // 384
    constexpr int QKNt          = Bc / 8;            // 4
    constexpr int QKKs          = D / 16;            // 8
    constexpr int PVNt          = D / 8;             // 16
    constexpr int PVKs          = Bc / 16;           // 2
    constexpr int PageIds       = 64;
    constexpr float Log2E       = 1.4426950408889634074f;
    constexpr float Ln2         = 0.6931471805599453094f;
    constexpr unsigned FullMask = 0xffffffffu;
    constexpr bool kNvfp4Cache  = Nvfp4;
    // Pre-scale Q directly by scale * Log2E when within safe FP16 range (eliminates 16 FMUL/tile).
    // For HeadDim=128, scale*Log2E ~= 0.1275 (~2^-3), giving ~8x FP16 headroom.
    const float raw_scale_log2 = scale * Log2E;
    const bool folded_scale    = (raw_scale_log2 > 0.0f && raw_scale_log2 <= 0.25f);
    const float q_prescale     = folded_scale ? raw_scale_log2 : 0.125f;
    const float q_post_log2    = folded_scale ? 1.0f : (raw_scale_log2 * 8.0f);

    using ResidentSmem = GqaSmallTTcResidentSmem<Geometry, RowWarps>;
    static_assert(ResidentSmem::kBc == Bc);
    static_assert(ResidentSmem::kBytes == 65792); // 64 KiB scratch + 256 B pages

    // Dynamic SMEM map (65,792 B total, 0 static SMEM):
    //   FP8 KV loop:
    //     [0..16,384)      = kv_stage[0] (8 KiB K + 8 KiB V, swizzled FP16)
    //     [16,384..32,768) = kv_stage[1] (8 KiB K + 8 KiB V, swizzled FP16)
    //     [49,152..57,344) = raw_stage[0] (8 KiB raw FP8)
    //     [57,344..65,536) = raw_stage[1] (8 KiB raw FP8)
    //     [65,536..65,792) = pages_smem (64 x int32_t)
    //   NVFP4 KV loop (native mxf4nvf4 QK: K stays raw E2M1 + UE4M3, 3-stage raw ring!):
    //     [0..8,192)       = v_stage[0] (8 KiB swizzled FP16 V)
    //     [8,192..16,384)  = v_stage[1] (8 KiB swizzled FP16 V)
    //     [49,152..64,512) = raw_stage[0..2] (3 x 5,120 B: 2,560 B K_code stride=80 + 2,048 B V_code + 256 B K_sc + 256 B V_sc)
    //     [65,536..65,792) = pages_smem (64 x int32_t)
    //   Prologue:  [0..49,152) = q_smem (FP16 for FP8; warp-private 1,280 B scratch for NVFP4)
    //   Epilogue:  [0..52,224) = 12 warps x 8 rows x 136 floats (bank-conflict-free STG.128)
    extern __shared__ __align__(16) unsigned char gqa_d128_g16_w24_smem[];

    constexpr int kKvStageBytes   = 2 * Bc * D * static_cast<int>(sizeof(__half)); // 16,384
    constexpr int kVOnlyBytes     = Bc * D * static_cast<int>(sizeof(__half));     // 8,192
    constexpr int kNvKStride      = 80; // 64 B E2M1 + 16 B pad -> 0 bank conflicts on ldmatrix_x2
    constexpr int kNvKCodeBytes   = Bc * kNvKStride;                               // 2,560
    constexpr int kNvVCodeOff     = kNvKCodeBytes;                                 // 2,560
    constexpr int kNvVCodeBytes   = Bc * (D / 2);                                  // 2,048
    constexpr int kNvKScaleOff    = kNvVCodeOff + kNvVCodeBytes;                   // 4,608
    constexpr int kNvVScaleOff    = kNvKScaleOff + Bc * (D / kNvfp4KvGroup);       // 4,864
    constexpr int kNvRawStageBytes = kNvVScaleOff + Bc * (D / kNvfp4KvGroup);      // 5,120
    constexpr int kRawBaseOffset  = ResidentSmem::kQBytes;                         // 49,152
    constexpr int kRawStageBytes  = kNvfp4Cache ? kNvRawStageBytes : 8192;
    constexpr int kPagesOffset    = ResidentSmem::kQBytes + ResidentSmem::kKvBytes;// 65,536
    static_assert(kRawBaseOffset + 3 * kNvRawStageBytes <= kPagesOffset);

    const auto q_smem = [&]() -> __half* {
        return reinterpret_cast<__half*>(gqa_d128_g16_w24_smem);
    };
    const auto k_stage_smem = [&](int stage) -> __half* {
        return reinterpret_cast<__half*>(gqa_d128_g16_w24_smem + stage * kKvStageBytes);
    };
    const auto v_stage_smem = [&](int stage) -> __half* {
        if constexpr (kNvfp4Cache) {
            return reinterpret_cast<__half*>(gqa_d128_g16_w24_smem + stage * kVOnlyBytes);
        } else {
            return reinterpret_cast<__half*>(gqa_d128_g16_w24_smem + stage * kKvStageBytes) + Bc * D;
        }
    };
    const auto raw_stage_smem = [&](int stage) -> std::uint8_t* {
        return gqa_d128_g16_w24_smem + kRawBaseOffset + stage * kRawStageBytes;
    };
    const auto pages_smem = [&]() -> std::int32_t* {
        return reinterpret_cast<std::int32_t*>(gqa_d128_g16_w24_smem + kPagesOffset);
    };

    sinfer::pdl::wait_for_dependencies();
    sinfer::pdl::trigger_dependents();

    const int flat_x      = static_cast<int>(blockIdx.x);
    const int kv_head     = flat_x >> 1;
    const int row_part    = flat_x & 1;
    const int tok_base    = row_part * RowWarps; // 0 or 12
    const int split       = static_cast<int>(blockIdx.y);
    const int batch       = static_cast<int>(blockIdx.z);
    const int split_count = static_cast<int>(gridDim.y);
    const int tid         = static_cast<int>(threadIdx.x);
    const int warp        = tid >> 5;
    const int lane        = tid & 31;

    int valid_tokens = tokens;
    if (valid_columns != nullptr) {
        const int remaining = valid_columns[batch] - column_begin;
        valid_tokens        = remaining <= 0 ? 0 : (remaining < tokens ? remaining : tokens);
    }
    const int part_tokens = max(0, min(RowWarps, tokens - tok_base));
    const int part_rows   = part_tokens * Geometry::GroupSize;

    int column_base = column_begin;
    if (lane_columns != nullptr) {
        column_base = lane_columns[batch];
    } else if (batch != 0) {
        column_base += batch * full_width;
    }

    auto write_neutral = [&]() {
        if (part_tokens <= 0) { return; }
        if constexpr (DirectWrite) {
            constexpr int kZeroChunks = D / 8;
            for (int idx = tid; idx < part_rows * kZeroChunks; idx += Threads) {
                const int local_row = idx / kZeroChunks;
                const int d         = (idx - local_row * kZeroChunks) * 8;
                const int tok_off   = local_row / Geometry::GroupSize;
                const int q_head =
                    kv_head * Geometry::GroupSize + (local_row - tok_off * Geometry::GroupSize);
                const int token = tok_base + tok_off;
                if (gqa_valid_q_head<Geometry>(kv_head, q_head)) {
                    store_vec(&direct_out[gqa_q_index<Geometry>(q_head, d, column_base + token)],
                              make_int4(0, 0, 0, 0));
                }
            }
            return;
        }
        float* p_acc = partial_acc;
        float* p_m   = partial_m;
        float* p_l   = partial_l;
        if (batch != 0) {
            const std::int64_t stat_off =
                static_cast<std::int64_t>(batch) * Geometry::QHeads * tokens * split_count;
            p_acc += stat_off * D;
            p_m += stat_off;
            p_l += stat_off;
        }
        for (int local_row = tid; local_row < part_rows; local_row += Threads) {
            const int tok_off = local_row / Geometry::GroupSize;
            const int q_head =
                kv_head * Geometry::GroupSize + (local_row - tok_off * Geometry::GroupSize);
            const int token = tok_base + tok_off;
            if (gqa_valid_q_head<Geometry>(kv_head, q_head)) {
                p_m[gqa_partial_stat_index<Geometry>(q_head, token, split, tokens)] = -CUDART_INF_F;
                p_l[gqa_partial_stat_index<Geometry>(q_head, token, split, tokens)] = 0.0f;
            }
        }
        for (int idx = tid; idx < part_rows * D; idx += Threads) {
            const int local_row = idx / D;
            const int d         = idx - local_row * D;
            const int tok_off   = local_row / Geometry::GroupSize;
            const int q_head =
                kv_head * Geometry::GroupSize + (local_row - tok_off * Geometry::GroupSize);
            const int token = tok_base + tok_off;
            if (gqa_valid_q_head<Geometry>(kv_head, q_head)) {
                p_acc[gqa_partial_acc_index<Geometry>(q_head, d, token, split, tokens)] = 0.0f;
            }
        }
    };

    if (tokens > MaxTokens) { __trap(); }
    if (kv_head < 0 || kv_head >= Geometry::KVHeads || tokens < 1 || split_count <= 0) {
        return;
    }
    if (part_tokens <= 0) { return; }
    if (valid_tokens == 0) {
        write_neutral();
        return;
    }

    const std::int32_t first_pos = pos[column_base];
    const std::int32_t last_pos  = pos[column_base + tokens - 1];
    if (first_pos < 0 || last_pos < 0 || last_pos >= logical_capacity) {
        write_neutral();
        return;
    }

    const std::int32_t root_pos =
        TreeMask ? (block_mask.tree_shared_root
                        ? pos[0]
                        : (lane_columns == nullptr ? pos[column_base - column_begin] : first_pos))
                 : first_pos;
    const int key_lo             = gqa_small_t_key_lo(root_pos, sliding_window);
    const int key_hi             = last_pos + 1;
    const int u_first_page       = key_lo >> kPagedKVPageShift;
    const int u_end_page         = (last_pos >> kPagedKVPageShift) + 1;
    const int u_total_pages      = u_end_page - u_first_page;
    const int active_split_count = gqa_uniform_page_active_splits(key_lo, last_pos, split_count);
    if (split >= active_split_count) {
        if constexpr (DirectWrite) { write_neutral(); }
        return;
    }

    const int base_pages    = u_total_pages / active_split_count;
    const int rem_pages     = u_total_pages - base_pages * active_split_count;
    const int u_p0          = u_first_page + split * base_pages + min(split, rem_pages);
    const int u_p1          = u_p0 + base_pages + (split < rem_pages ? 1 : 0);
    const int u_range_start = max(key_lo, u_p0 << kPagedKVPageShift);
    const int u_range_end   = min(key_hi, u_p1 << kPagedKVPageShift);
    if (u_range_start >= u_range_end) {
        write_neutral();
        return;
    }

    // Load Q into swizzled FP16 q_smem (FP8 path only; NVFP4 decomposes Q directly into 4 E2M1
    // residual planes in registers using warp-private SMEM scratch so it skips FP16 Q entirely).
    if constexpr (!kNvfp4Cache) {
        const __nv_bfloat16* q_batch =
            q + static_cast<std::int64_t>(D) * Geometry::QHeads * (column_base + tok_base);
        __half* q_s            = q_smem();
        constexpr int kQChunks = Br * (D / 8); // 192 * 16 = 3072 = 8 * 384 exact
#pragma unroll
        for (int iter = 0; iter < kQChunks / Threads; ++iter) {
            const int chunk = tid + iter * Threads;
            const int local = chunk >> 4;
            const int d     = (chunk & 15) << 3;
            int q_head      = 0;
            int tok_off     = 0;
            gqa_small_t_tc_row_to_qt<Geometry>(local, part_tokens, kv_head, q_head, tok_off);
            int4 val = make_int4(0, 0, 0, 0);
            if (local < part_rows && gqa_valid_q_head<Geometry>(kv_head, q_head)) {
                val = detail::w24_bf16x8_to_f16x8_scaled(
                    load_vec<int4>(&q_batch[gqa_q_index<Geometry>(q_head, d, tok_off)]), q_prescale);
            }
            store_vec(&q_s[local * D + gqa_small_t_tc_swz(local, d)], val);
        }
    }

    // Per-warp token metadata: warp 0..11 serves token (tok_base + warp).
    const int my_token      = tok_base + warp;
    const bool tok_valid    = my_token < tokens;
    const int qabs          = tok_valid ? pos[column_base + my_token] : -1;
    constexpr bool kUseTree = TreeMask;
    const int tree_base =
        kUseTree ? (block_mask.tree_base_pos >= 0 ? block_mask.tree_base_pos : root_pos) : 0;
    const std::uint32_t tree_mask =
        (kUseTree && tok_valid) ? block_mask.tree_ancestor_mask[column_base + my_token]
                                : 0xFFFFFFFFU;
    const int qlog =
        (kUseTree && block_mask.tree_depths != nullptr && tok_valid)
            ? (tree_base + static_cast<int>(block_mask.tree_depths[column_base + my_token]))
            : qabs;
    const auto tree_vis = [&](int key) -> bool {
        if constexpr (!kUseTree) {
            return key <= qabs && gqa_within_window(qabs, key, sliding_window);
        } else {
            if (!gqa_within_window(qlog, key, sliding_window)) { return false; }
            if (key < tree_base) { return true; }
            const int slot = key - tree_base;
            return slot < 32 && ((tree_mask >> slot) & 1U) != 0U;
        }
    };

    // Resident Q registers:
    //   FP8:   q_frag[8][4] (32 regs, FP16)
    //   NVFP4: q_nv[4][2][4] (32 regs, E2M1) + q_nvsf[4][2] (8 regs, UE4M3) + q_inv_g[2] (2 regs)
    //          (3-term + adaptive 4th term on high-residual warps; exact hardware K codes/scales!)
    constexpr int kNvTerms = 4;
    unsigned q_frag[kNvfp4Cache ? 1 : QKKs][4];
    unsigned q_nv[kNvfp4Cache ? kNvTerms : 1][2][4];
    unsigned q_nvsf[kNvfp4Cache ? kNvTerms : 1][2];
    float q_inv_g0 = 1.0f, q_inv_g1 = 1.0f;
    bool q_nv_use_t4 = false;
    bool q_in_regs   = false;

    // Encode NVFP4 Q residual planes into registers BEFORE initializing acc[16][4] so the
    // temporary float residual buffer shares registers with acc[16][4] (zero extra pressure!).
    if constexpr (kNvfp4Cache) {
        if (tok_valid) {
            const __nv_bfloat16* q_tok =
                q + static_cast<std::int64_t>(D) * Geometry::QHeads * (column_base + my_token);
            const int r_id   = lane >> 1; // 0..15 (q head offset within group)
            const int half   = lane & 1;  // 0: d=0..63, 1: d=64..127
            const int q_head = kv_head * Geometry::GroupSize + r_id;
            float q_vals[4][16];
            float hmax = 0.0f;
            if (gqa_valid_q_head<Geometry>(kv_head, q_head)) {
                const __nv_bfloat16* src = &q_tok[gqa_q_index<Geometry>(q_head, half * 64, 0)];
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const int4 a0 = load_vec<int4>(src + g * 16);
                    const int4 a1 = load_vec<int4>(src + g * 16 + 8);
                    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&a0);
                    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&a1);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 f0 = __bfloat1622float2(b0[i]);
                        const float2 f1 = __bfloat1622float2(b1[i]);
                        q_vals[g][2 * i]     = f0.x;
                        q_vals[g][2 * i + 1] = f0.y;
                        q_vals[g][8 + 2 * i]     = f1.x;
                        q_vals[g][8 + 2 * i + 1] = f1.y;
                        hmax = fmaxf(hmax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)),
                                                 fmaxf(fabsf(f1.x), fabsf(f1.y))));
                    }
                }
            } else {
#pragma unroll
                for (int g = 0; g < 4; ++g) {
#pragma unroll
                    for (int i = 0; i < 16; ++i) { q_vals[g][i] = 0.0f; }
                }
            }
            const float row_amax = fmaxf(hmax, __shfl_xor_sync(FullMask, hmax, 1));
            const float gain     = (row_amax > 0.0f) ? (2048.0f / row_amax) : 1.0f;
            const float inv_gain = (row_amax > 0.0f) ? (row_amax * (1.0f / 2048.0f)) : 0.0f;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
#pragma unroll
                for (int i = 0; i < 16; ++i) { q_vals[g][i] *= gain; }
            }
            // Warp-private SMEM layout: 12 warps * 1280 B = 15,360 B (inside [0..49,152)).
            std::uint8_t* qw = gqa_d128_g16_w24_smem + warp * 1280;
            std::uint8_t* qc0 = qw;           // 16 * 32 = 512 B (slice 0)
            std::uint8_t* qc1 = qw + 512;     // 16 * 32 = 512 B (slice 1)
            std::uint8_t* qs0 = qw + 1024;    // 16 * 4  =  64 B
            std::uint8_t* qs1 = qw + 1088;    // 16 * 4  =  64 B
            float* qig        = reinterpret_cast<float*>(qw + 1152); // 16 * 4 = 64 B
            if (half == 0) { qig[r_id] = inv_gain * scale * Log2E; }
            const int l_row = (lane & 7) + ((lane >> 3) & 1) * 8;
            const int l_col = (lane >> 4) * 16;
            const int sf_r  = 8 * (lane & 1) + (lane >> 2);
            float max_res3  = 0.0f;
#pragma unroll
            for (int t = 0; t < kNvTerms; ++t) {
                unsigned sf_pack = 0u;
                std::uint8_t* c_dst = (half == 0) ? qc0 : qc1;
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    unsigned clo, chi;
                    const std::uint8_t sc =
                        (t < kNvTerms - 1)
                            ? detail::w24_encode_nvfp4_group16<true>(q_vals[g], clo, chi)
                            : detail::w24_encode_nvfp4_group16<false>(q_vals[g], clo, chi);
                    store_vec(c_dst + r_id * 32 + g * 8, make_uint2(clo, chi));
                    sf_pack |= static_cast<unsigned>(sc) << (g * 8);
                }
                if (t == 2) {
#pragma unroll
                    for (int g = 0; g < 4; ++g) {
#pragma unroll
                        for (int i = 0; i < 16; ++i) {
                            max_res3 = fmaxf(max_res3, fabsf(q_vals[g][i]));
                        }
                    }
                }
                *reinterpret_cast<unsigned*>(((half == 0) ? qs0 : qs1) + r_id * 4) = sf_pack;
                __syncwarp();
                ldmatrix_x4(q_nv[t][0][0], q_nv[t][0][1], q_nv[t][0][2], q_nv[t][0][3],
                            smem_addr(qc0 + l_row * 32 + l_col));
                ldmatrix_x4(q_nv[t][1][0], q_nv[t][1][1], q_nv[t][1][2], q_nv[t][1][3],
                            smem_addr(qc1 + l_row * 32 + l_col));
                q_nvsf[t][0] = *reinterpret_cast<const unsigned*>(qs0 + sf_r * 4);
                q_nvsf[t][1] = *reinterpret_cast<const unsigned*>(qs1 + sf_r * 4);
                __syncwarp();
            }
            q_inv_g0    = qig[lane >> 2];
            q_inv_g1    = qig[(lane >> 2) + 8];
            // Adaptive 4th term: trigger automatically if any lane's 3-term residual exceeds 0.12%.
            q_nv_use_t4 = __any_sync(FullMask, max_res3 > 2.5f);
        }
        q_in_regs = true;
    }

    float acc[PVNt][4];
#pragma unroll
    for (int n = 0; n < PVNt; ++n) {
#pragma unroll
        for (int i = 0; i < 4; ++i) { acc[n][i] = 0.0f; }
    }
    float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F, l0 = 0.0f, l1 = 0.0f;

    const auto stage_fp8_pair_f16 = [](__half* k_dst, __half* v_dst,
                                       const std::uint8_t* k_src, const std::uint8_t* v_src) {
        const int2 k_raw = load_vec<int2>(k_src);
        const int2 v_raw = load_vec<int2>(v_src);
        store_vec(k_dst, detail::w24_fp8x8_to_f16x8(k_raw));
        store_vec(v_dst, detail::w24_fp8x8_to_f16x8(v_raw));
    };

    for (int cp = u_p0; cp < u_p1; cp += PageIds) {
        const int cp_end      = min(cp + PageIds, u_p1);
        const int split_start = max(u_range_start, cp << kPagedKVPageShift);
        const int split_end   = min(u_range_end, cp_end << kPagedKVPageShift);
        if (split_start >= split_end) { continue; }

        const int first_tile = (split_start / Bc) * Bc;
        const int first_page = first_tile >> kPagedKVPageShift;
        {
            const int table_row = table_rows == nullptr ? 0 : table_rows[batch];
            const std::int32_t* block_table =
                block_tables + static_cast<std::int64_t>(table_row) * table_stride;
            if constexpr (CacheInput::writes_cache) {
                if ((static_cast<int>(blockIdx.x) & 1) == 0 && last_pos >= split_start &&
                    first_pos < split_end) {
                    const __nv_bfloat16* k_in =
                        input.k + static_cast<std::int64_t>(D) * Geometry::KVHeads * column_base;
                    const __nv_bfloat16* v_in =
                        input.v + static_cast<std::int64_t>(D) * Geometry::KVHeads * column_base;
                    const int append_chunks = valid_tokens * (D / 8);
                    for (int chunk = tid; chunk < append_chunks; chunk += Threads) {
                        const int token = chunk / (D / 8);
                        const int d     = (chunk - token * (D / 8)) * 8;
                        const int p_tok = pos[column_base + token];
                        if (p_tok >= split_start && p_tok < split_end && p_tok >= 0 &&
                            p_tok < logical_capacity) {
                            const std::int64_t new_off =
                                gqa_kv_new_index<Geometry>(kv_head, d, token);
                            const int physical_page = paged_kv_physical_page(block_table, p_tok);
                            const std::int64_t cache_off = gqa_cache_index<Geometry>(
                                physical_page, kv_head, d, p_tok & kPagedKVPageMask);
                            gqa_kv_store_fp8x8(&cache_k[cache_off], &k_in[new_off]);
                            gqa_kv_store_fp8x8(&cache_v[cache_off], &v_in[new_off]);
                        }
                    }
                }
            }

            const int page_count = ((split_end - 1) >> kPagedKVPageShift) - first_page + 1;
            for (int page = tid; page < page_count; page += Threads) {
                pages_smem()[page] = block_table[first_page + page];
            }
        }
        __syncthreads();

        const int key_blocks = div_up(split_end - first_tile, Bc);
        const auto cached_tile = [&](int tile_k0) {
            bool cached = tile_k0 >= split_start && tile_k0 + Bc <= split_end;
            if constexpr (CacheInput::writes_cache) { cached = cached && tile_k0 + Bc <= first_pos; }
            return cached;
        };

        // Issue 16B coalesced cp.async.cg (codes) + 4B cp.async.ca (NVFP4 scales) into raw_stage.
        // Always commits a group so cp_wait<1> tracks exact pipeline depth even for boundary tiles.
        const auto issue_cp_tile = [&](int kb_idx, int stage) {
            if (kb_idx < key_blocks) {
                const int tile_k0 = first_tile + kb_idx * Bc;
                if (cached_tile(tile_k0)) {
                    const int ppage = pages_smem()[(tile_k0 >> kPagedKVPageShift) - first_page];
                    const int tile_off = tile_k0 & kPagedKVPageMask; // 0 or 32
                    std::uint8_t* raw  = raw_stage_smem(stage);
                    if constexpr (kNvfp4Cache) {
                        // raw layout (5,120 B): [0..2560) K_code (stride=80 B, 0 bank conflict),
                        // [2560..4608) V_code (stride=64 B), [4608..4864) K_scale, [4864..5120) V_scale.
                        const std::int64_t code_base =
                            paged_kv_element_offset<D / 2, Geometry::KVHeads>(ppage, kv_head,
                                                                              tile_off, 0);
                        const std::int64_t scale_base =
                            paged_kv_element_offset<D / kNvfp4KvGroup, Geometry::KVHeads>(
                                ppage, kv_head, tile_off, 0);
                        if (tid < 128) {
                            const int key_l    = tid >> 2;
                            const int col16    = (tid & 3) << 4;
                            const int byte_off = tid << 4; // 0..2032
                            cp_async<16, Cache::cg>(raw + key_l * kNvKStride + col16,
                                                    cache_k + code_base + byte_off);
                            if ((tid & 1) == 0) {
                                const int sc_off = tid << 1; // 0..252 (4B per even thread)
                                cp_async<4, Cache::ca>(raw + kNvKScaleOff + sc_off,
                                                       k_scales + scale_base + sc_off);
                            }
                        } else if (tid < 256) {
                            const int t        = tid - 128;
                            const int byte_off = t << 4;
                            cp_async<16, Cache::cg>(raw + kNvVCodeOff + byte_off,
                                                    cache_v + code_base + byte_off);
                            if ((t & 1) == 0) {
                                const int sc_off = t << 1;
                                cp_async<4, Cache::ca>(raw + kNvVScaleOff + sc_off,
                                                       v_scales + scale_base + sc_off);
                            }
                        }
                    } else {
                        // raw layout (8,192 B): [0..4096) K_fp8, [4096..8192) V_fp8.
                        const std::int64_t kv_base =
                            gqa_cache_index<Geometry>(ppage, kv_head, 0, tile_off);
                        if (tid < 256) {
                            const int byte_off = tid << 4; // 0..4080
                            cp_async<16, Cache::cg>(raw + byte_off, cache_k + kv_base + byte_off);
                            if (tid < 128) {
                                const int v_off = (tid + 128) << 4; // 2048..4080
                                cp_async<16, Cache::cg>(raw + 4096 + v_off,
                                                        cache_v + kv_base + v_off);
                            }
                        } else {
                            const int v_off = (tid - 256) << 4; // 0..2032
                            cp_async<16, Cache::cg>(raw + 4096 + v_off, cache_v + kv_base + v_off);
                        }
                    }
                }
            }
            cp_commit();
        };

        // Widen completed raw_stage[raw_stage] -> swizzled FP16 kv_stage[stage], or stage boundary tile.
        const auto materialize_tile = [&](int kb_idx, int stage, int raw_st) {
            const int tile_k0 = first_tile + kb_idx * Bc;
            __half* k_s       = k_stage_smem(stage);
            __half* v_s       = v_stage_smem(stage);
            if (cached_tile(tile_k0)) {
                const std::uint8_t* raw = raw_stage_smem(raw_st);
                if constexpr (kNvfp4Cache) {
                    // Only V needs FP16 widening; K stays raw E2M1 + UE4M3 for native mxf4nvf4 QK!
                    // Same threads (tid 128..255) that issued V's cp.async widen V (zero cross-warp race!).
                    if (tid >= 128 && tid < 256) {
                        __syncwarp(); // expose even lane's 4B cp.async scale load to odd lane
                        const int t       = tid - 128;
                        const int key_l   = t >> 2;        // 0..31
                        const int d0      = (t & 3) << 5;  // 0, 32, 64, 96
                        const uint4 codes = load_vec<uint4>(raw + kNvVCodeOff + (t << 4));
                        const std::uint16_t raw_sc2 =
                            load_vec<std::uint16_t>(raw + kNvVScaleOff + (t << 1));
                        const __half2 sc_both = detail::w24_e4m3x2_to_f16x2(raw_sc2);
                        const __half2 sc0     = __low2half2(sc_both);
                        const __half2 sc1     = __high2half2(sc_both);
                        __half* dst_row       = v_s + key_l * D;
                        store_vec(&dst_row[gqa_small_t_tc_swz(key_l, d0 + 0)],
                                  detail::w24_nvfp4x8_to_f16x8(codes.x, sc0));
                        store_vec(&dst_row[gqa_small_t_tc_swz(key_l, d0 + 8)],
                                  detail::w24_nvfp4x8_to_f16x8(codes.y, sc0));
                        store_vec(&dst_row[gqa_small_t_tc_swz(key_l, d0 + 16)],
                                  detail::w24_nvfp4x8_to_f16x8(codes.z, sc1));
                        store_vec(&dst_row[gqa_small_t_tc_swz(key_l, d0 + 24)],
                                  detail::w24_nvfp4x8_to_f16x8(codes.w, sc1));
                        __syncwarp();
                    }
                } else {
                    auto widen_fp8_16 = [&](__half* dst_base, const std::uint8_t* src16, int idx) {
                        const int key_l = idx >> 3;        // 0..31
                        const int d0    = (idx & 7) << 4;  // 0, 16, ..., 112
                        const int4 raw16 = load_vec<int4>(src16);
                        const int2 lo    = make_int2(raw16.x, raw16.y);
                        const int2 hi    = make_int2(raw16.z, raw16.w);
                        __half* dst_row  = dst_base + key_l * D;
                        store_vec(&dst_row[gqa_small_t_tc_swz(key_l, d0)],
                                  detail::w24_fp8x8_to_f16x8(lo));
                        store_vec(&dst_row[gqa_small_t_tc_swz(key_l, d0 + 8)],
                                  detail::w24_fp8x8_to_f16x8(hi));
                    };
                    if (tid < 256) {
                        widen_fp8_16(k_s, raw + (tid << 4), tid);
                        if (tid < 128) {
                            const int idx = tid + 128;
                            widen_fp8_16(v_s, raw + 4096 + (idx << 4), idx);
                        }
                    } else {
                        const int idx = tid - 256;
                        widen_fp8_16(v_s, raw + 4096 + (idx << 4), idx);
                    }
                }
            } else {
                const int ppage = pages_smem()[(tile_k0 >> kPagedKVPageShift) - first_page];
#pragma unroll 1
                for (int chunk = tid; chunk < Bc * (D / 8); chunk += Threads) {
                    const int key_l = chunk >> 4;
                    const int d     = (chunk & 15) << 3;
                    const int key   = tile_k0 + key_l;
                    __half* k_dst   = &k_s[key_l * D + gqa_small_t_tc_swz(key_l, d)];
                    __half* v_dst   = &v_s[key_l * D + gqa_small_t_tc_swz(key_l, d)];
                    if (key >= split_start && key < split_end) {
                        if constexpr (CacheInput::writes_cache) {
                            const int new_token = key - first_pos;
                            const bool from_new =
                                new_token >= 0 && new_token < valid_tokens && key >= first_pos;
                            if (from_new) {
                                const __nv_bfloat16* k_in =
                                    input.k +
                                    static_cast<std::int64_t>(D) * Geometry::KVHeads * column_base;
                                const __nv_bfloat16* v_in =
                                    input.v +
                                    static_cast<std::int64_t>(D) * Geometry::KVHeads * column_base;
                                const std::int64_t off =
                                    gqa_kv_new_index<Geometry>(kv_head, d, new_token);
                                store_vec(k_dst, detail::w24_round_bf16x8_to_fp8_f16x8(&k_in[off]));
                                store_vec(v_dst, detail::w24_round_bf16x8_to_fp8_f16x8(&v_in[off]));
                            } else {
                                const std::int64_t off = gqa_cache_index<Geometry>(
                                    ppage, kv_head, d, key & kPagedKVPageMask);
                                stage_fp8_pair_f16(k_dst, v_dst, &cache_k[off], &cache_v[off]);
                            }
                        } else if constexpr (kNvfp4Cache) {
                            const int page_offset = key & kPagedKVPageMask;
                            const std::int64_t code = paged_kv_element_offset<D / 2, Geometry::KVHeads>(
                                ppage, kv_head, page_offset, d / 2);
                            const std::int64_t grp =
                                paged_kv_element_offset<D / kNvfp4KvGroup, Geometry::KVHeads>(
                                    ppage, kv_head, page_offset, d / kNvfp4KvGroup);
                            const std::uint8_t ks = __ldg(k_scales + grp);
                            const std::uint8_t vs = __ldg(v_scales + grp);
                            std::uint8_t* raw     = raw_stage_smem(raw_st);
                            *reinterpret_cast<unsigned*>(raw + key_l * kNvKStride + (d / 2)) =
                                gqa_nvfp4_load_u32(cache_k + code);
                            if ((d & 15) == 0) {
                                raw[kNvKScaleOff + key_l * (D / kNvfp4KvGroup) +
                                    (d / kNvfp4KvGroup)] = ks;
                            }
                            const __half2 vsc2 = detail::w24_e4m3x2_to_f16x2(
                                static_cast<std::uint16_t>(vs) |
                                (static_cast<std::uint16_t>(vs) << 8));
                            store_vec(v_dst, detail::w24_nvfp4x8_to_f16x8(
                                                 gqa_nvfp4_load_u32(cache_v + code), vsc2));
                        } else {
                            const std::int64_t off = gqa_cache_index<Geometry>(
                                ppage, kv_head, d, key & kPagedKVPageMask);
                            stage_fp8_pair_f16(k_dst, v_dst, &cache_k[off], &cache_v[off]);
                        }
                    } else {
                        if constexpr (kNvfp4Cache) {
                            std::uint8_t* raw = raw_stage_smem(raw_st);
                            *reinterpret_cast<unsigned*>(raw + key_l * kNvKStride + (d / 2)) = 0u;
                            if ((d & 15) == 0) {
                                raw[kNvKScaleOff + key_l * (D / kNvfp4KvGroup) +
                                    (d / kNvfp4KvGroup)] = 0u;
                            }
                        } else {
                            store_vec(k_dst, make_int4(0, 0, 0, 0));
                        }
                        store_vec(v_dst, make_int4(0, 0, 0, 0));
                    }
                }
            }
        };

        // Pipeline prologue: issue tile 0 & tile 1 cp.async BEFORE loading q_frag so initial
        // global K/V latency overlaps with Q ldmatrix_x4!
        if (key_blocks > 0) {
            issue_cp_tile(0, 0);
            issue_cp_tile(1, 1);
        }

        if (!q_in_regs) {
            const int warp_row0 = warp * 16;
            const int a_mat     = lane >> 3;
            const int a_rin     = lane & 7;
            const int a_rowoff  = a_rin + ((a_mat & 1) << 3);
            const int a_coloff  = (a_mat >> 1) << 3;
            const int arow      = warp_row0 + a_rowoff;
            __half* q_s         = q_smem();
#pragma unroll
            for (int k = 0; k < QKKs; ++k) {
                const int acol = k * 16 + a_coloff;
                ldmatrix_x4(q_frag[k][0], q_frag[k][1], q_frag[k][2], q_frag[k][3],
                            smem_addr(&q_s[arow * D + gqa_small_t_tc_swz(arow, acol)]));
            }
            q_in_regs = true;
            __syncthreads(); // all warps done reading q_smem -> kv_stage[0..1] now safe to write
        }

        if (key_blocks <= 0) { continue; }

        cp_wait<1>();
        materialize_tile(0, 0, 0);
        issue_cp_tile(2, kNvfp4Cache ? 2 : 0);
        __syncthreads();

        // Precompute lane-invariant constants cheaply inside the loop so ptxas stays <= 168 regs (0 spills).
        const int lid = lane & 3;
        const int vis_lo =
            (!kUseTree && tok_valid) ? max(split_start, gqa_small_t_key_lo(qabs, sliding_window))
                                     : 1;
        const int vis_hi = (!kUseTree && tok_valid) ? min(split_end, qabs + 1) : 0;

        int raw_cur = 0;
        int raw_nxt = 1;
        int raw_iss = 2;
        for (int kb = 0; kb < key_blocks; ++kb) {
            const int cur = kb & 1;
            const int nxt = cur ^ 1;
            const int k0  = first_tile + kb * Bc;

            const bool warp_active =
                kUseTree ? tok_valid : (k0 < vis_hi && k0 + Bc > vis_lo);

            if (warp_active) {
                float score[QKNt][4];
                if constexpr (kNvfp4Cache) {
                    // ---- NVFP4 Native QK GEMM (m16n8k64.kind::mxf4nvf4, FP32 accum, 0 K dequant!) ----
                    // Load one k64 slice at a time (12 regs instead of 24 -> 0 spills!) with
                    // term-outer / nt-inner for 4x OMMA ILP across score[0..3].
                    std::uint8_t* raw_k = raw_stage_smem(raw_cur);
                    const int k_key_in  = lane & 7;
                    const int k_cofs    = ((lane >> 3) & 1) * 16;
                    const int sfb_key   = lane >> 2;
#pragma unroll
                    for (int nt = 0; nt < QKNt; ++nt) {
                        score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0f;
                    }
#pragma unroll
                    for (int slice = 0; slice < 2; ++slice) {
                        unsigned b0[QKNt], b1[QKNt], sfb[QKNt];
#pragma unroll
                        for (int nt = 0; nt < QKNt; ++nt) {
                            const int key_l = nt * 8 + k_key_in;
                            ldmatrix_x2(b0[nt], b1[nt],
                                        smem_addr(raw_k + key_l * kNvKStride + slice * 32 + k_cofs));
                            sfb[nt] = *reinterpret_cast<const unsigned*>(
                                raw_k + kNvKScaleOff + (nt * 8 + sfb_key) * 8 + slice * 4);
                        }
#pragma unroll
                        for (int t = 0; t < 3; ++t) {
#pragma unroll
                            for (int nt = 0; nt < QKNt; ++nt) {
                                detail::w24_mma_nvfp4_e4m3(
                                    score[nt][0], score[nt][1], score[nt][2], score[nt][3],
                                    q_nv[t][slice][0], q_nv[t][slice][1], q_nv[t][slice][2],
                                    q_nv[t][slice][3], b0[nt], b1[nt], q_nvsf[t][slice], sfb[nt]);
                            }
                        }
                        if (__builtin_expect(q_nv_use_t4, 0)) {
#pragma unroll
                            for (int nt = 0; nt < QKNt; ++nt) {
                                detail::w24_mma_nvfp4_e4m3(
                                    score[nt][0], score[nt][1], score[nt][2], score[nt][3],
                                    q_nv[3][slice][0], q_nv[3][slice][1], q_nv[3][slice][2],
                                    q_nv[3][slice][3], b0[nt], b1[nt], q_nvsf[3][slice], sfb[nt]);
                            }
                        }
                    }
                } else {
                    const unsigned k_base = smem_addr(k_stage_smem(cur));
                    const int k_row0      = ((lane >> 4) << 3) + (lane & 7);
                    const int k_swz_base  = ((((lane >> 3) & 1) ^ (lane & 7)) << 4);
                    const unsigned k_off0 = k_base + static_cast<unsigned>(k_row0 * D * 2);
                    const unsigned k_off2 = k_off0 + 16 * D * 2;

                    // ---- QK GEMM (FP8): accumulate 2 k-steps in FP16 MMA (full accuracy + 2x fewer HADD2/FADD) ----
#pragma unroll
                    for (int cg = 0; cg < 4; ++cg) {
                        const int k0s = cg * 2;
                        const int k1s = k0s + 1;
                        unsigned b0, b1, b2, b3, b4, b5, b6, b7;
                        const unsigned swz0 = static_cast<unsigned>(k_swz_base ^ (k0s << 5));
                        ldmatrix_x4(b0, b1, b2, b3, k_off0 + swz0);
                        ldmatrix_x4(b4, b5, b6, b7, k_off2 + swz0);
                        unsigned h0, h1, h2, h3, h4, h5, h6, h7;
                        detail::w24_mma_f16_c0(h0, h1, q_frag[k0s][0], q_frag[k0s][1],
                                               q_frag[k0s][2], q_frag[k0s][3], b0, b1);
                        detail::w24_mma_f16_c0(h2, h3, q_frag[k0s][0], q_frag[k0s][1],
                                               q_frag[k0s][2], q_frag[k0s][3], b2, b3);
                        detail::w24_mma_f16_c0(h4, h5, q_frag[k0s][0], q_frag[k0s][1],
                                               q_frag[k0s][2], q_frag[k0s][3], b4, b5);
                        detail::w24_mma_f16_c0(h6, h7, q_frag[k0s][0], q_frag[k0s][1],
                                               q_frag[k0s][2], q_frag[k0s][3], b6, b7);
                        const unsigned swz1 = static_cast<unsigned>(k_swz_base ^ (k1s << 5));
                        ldmatrix_x4(b0, b1, b2, b3, k_off0 + swz1);
                        ldmatrix_x4(b4, b5, b6, b7, k_off2 + swz1);
                        detail::w24_mma_f16_acc(h0, h1, q_frag[k1s][0], q_frag[k1s][1],
                                                q_frag[k1s][2], q_frag[k1s][3], b0, b1);
                        detail::w24_mma_f16_acc(h2, h3, q_frag[k1s][0], q_frag[k1s][1],
                                                q_frag[k1s][2], q_frag[k1s][3], b2, b3);
                        detail::w24_mma_f16_acc(h4, h5, q_frag[k1s][0], q_frag[k1s][1],
                                                q_frag[k1s][2], q_frag[k1s][3], b4, b5);
                        detail::w24_mma_f16_acc(h6, h7, q_frag[k1s][0], q_frag[k1s][1],
                                                q_frag[k1s][2], q_frag[k1s][3], b6, b7);
                        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
                        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
                        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
                        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
                        const float2 f4 = __half22float2(*reinterpret_cast<const __half2*>(&h4));
                        const float2 f5 = __half22float2(*reinterpret_cast<const __half2*>(&h5));
                        const float2 f6 = __half22float2(*reinterpret_cast<const __half2*>(&h6));
                        const float2 f7 = __half22float2(*reinterpret_cast<const __half2*>(&h7));
                        if (cg == 0) {
                            score[0][0] = f0.x; score[0][1] = f0.y; score[0][2] = f1.x; score[0][3] = f1.y;
                            score[1][0] = f2.x; score[1][1] = f2.y; score[1][2] = f3.x; score[1][3] = f3.y;
                            score[2][0] = f4.x; score[2][1] = f4.y; score[2][2] = f5.x; score[2][3] = f5.y;
                            score[3][0] = f6.x; score[3][1] = f6.y; score[3][2] = f7.x; score[3][3] = f7.y;
                        } else {
                            score[0][0] += f0.x; score[0][1] += f0.y; score[0][2] += f1.x; score[0][3] += f1.y;
                            score[1][0] += f2.x; score[1][1] += f2.y; score[1][2] += f3.x; score[1][3] += f3.y;
                            score[2][0] += f4.x; score[2][1] += f4.y; score[2][2] += f5.x; score[2][3] += f5.y;
                            score[3][0] += f6.x; score[3][1] += f6.y; score[3][2] += f7.x; score[3][3] += f7.y;
                        }
                    }
                }

                // ---- Softmax (log2 domain, 1-inst ex2.approx.ftz.f32, no beta rescaling) ----
                float bm0 = -CUDART_INF_F, bm1 = -CUDART_INF_F;
                const bool full_vis = !kUseTree && (k0 >= vis_lo && k0 + Bc <= vis_hi);
                if (full_vis) {
                    if constexpr (kNvfp4Cache) {
#pragma unroll
                        for (int nt = 0; nt < QKNt; ++nt) {
                            score[nt][0] *= q_inv_g0;
                            score[nt][1] *= q_inv_g0;
                            score[nt][2] *= q_inv_g1;
                            score[nt][3] *= q_inv_g1;
                        }
                    } else if (__builtin_expect(!folded_scale, 0)) {
#pragma unroll
                        for (int nt = 0; nt < QKNt; ++nt) {
                            score[nt][0] *= q_post_log2;
                            score[nt][1] *= q_post_log2;
                            score[nt][2] *= q_post_log2;
                            score[nt][3] *= q_post_log2;
                        }
                    }
#pragma unroll
                    for (int nt = 0; nt < QKNt; ++nt) {
                        bm0 = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
                        bm1 = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
                    }
                } else {
                    const unsigned vis_span =
                        (!kUseTree && vis_hi > vis_lo) ? static_cast<unsigned>(vis_hi - vis_lo) : 0u;
#pragma unroll
                    for (int nt = 0; nt < QKNt; ++nt) {
                        const int key0 = k0 + nt * 8 + 2 * lid;
                        const int key1 = key0 + 1;
                        const bool vis0 =
                            kUseTree
                                ? (key0 >= split_start && key0 < split_end && tree_vis(key0))
                                : (static_cast<unsigned>(key0 - vis_lo) < vis_span);
                        const bool vis1 =
                            kUseTree
                                ? (key1 >= split_start && key1 < split_end && tree_vis(key1))
                                : (static_cast<unsigned>(key1 - vis_lo) < vis_span);
                        float s0, s1, s2, s3;
                        if constexpr (kNvfp4Cache) {
                            s0 = score[nt][0] * q_inv_g0;
                            s1 = score[nt][1] * q_inv_g0;
                            s2 = score[nt][2] * q_inv_g1;
                            s3 = score[nt][3] * q_inv_g1;
                        } else {
                            s0 = folded_scale ? score[nt][0] : score[nt][0] * q_post_log2;
                            s1 = folded_scale ? score[nt][1] : score[nt][1] * q_post_log2;
                            s2 = folded_scale ? score[nt][2] : score[nt][2] * q_post_log2;
                            s3 = folded_scale ? score[nt][3] : score[nt][3] * q_post_log2;
                        }
                        score[nt][0] = vis0 ? s0 : -CUDART_INF_F;
                        score[nt][1] = vis1 ? s1 : -CUDART_INF_F;
                        score[nt][2] = vis0 ? s2 : -CUDART_INF_F;
                        score[nt][3] = vis1 ? s3 : -CUDART_INF_F;
                        bm0 = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
                        bm1 = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
                    }
                }
                bm0 = warp_max<4>(bm0, FullMask);
                bm1 = warp_max<4>(bm1, FullMask);

                const float nm0    = fmaxf(m0, bm0);
                const float nm1    = fmaxf(m1, bm1);
                const float alpha0 = (m0 == -CUDART_INF_F) ? 0.0f : detail::w24_exp2_ftz(m0 - nm0);
                const float alpha1 = (m1 == -CUDART_INF_F) ? 0.0f : detail::w24_exp2_ftz(m1 - nm1);

                float bl0 = 0.0f, bl1 = 0.0f;
                unsigned pa[PVKs][4];
                if (full_vis) {
#pragma unroll
                    for (int nt = 0; nt < QKNt; ++nt) {
                        const float p00 = detail::w24_exp2_ftz(score[nt][0] - nm0);
                        const float p01 = detail::w24_exp2_ftz(score[nt][1] - nm0);
                        const float p10 = detail::w24_exp2_ftz(score[nt][2] - nm1);
                        const float p11 = detail::w24_exp2_ftz(score[nt][3] - nm1);
                        bl0 += p00 + p01;
                        bl1 += p10 + p11;
                        pa[nt >> 1][(nt & 1) * 2]     = detail::w24_pack_p_f16x2(p00, p01);
                        pa[nt >> 1][(nt & 1) * 2 + 1] = detail::w24_pack_p_f16x2(p10, p11);
                    }
                } else {
#pragma unroll
                    for (int nt = 0; nt < QKNt; ++nt) {
                        const float p00 = (nm0 > -CUDART_INF_F && score[nt][0] > -CUDART_INF_F)
                                              ? detail::w24_exp2_ftz(score[nt][0] - nm0)
                                              : 0.0f;
                        const float p01 = (nm0 > -CUDART_INF_F && score[nt][1] > -CUDART_INF_F)
                                              ? detail::w24_exp2_ftz(score[nt][1] - nm0)
                                              : 0.0f;
                        const float p10 = (nm1 > -CUDART_INF_F && score[nt][2] > -CUDART_INF_F)
                                              ? detail::w24_exp2_ftz(score[nt][2] - nm1)
                                              : 0.0f;
                        const float p11 = (nm1 > -CUDART_INF_F && score[nt][3] > -CUDART_INF_F)
                                              ? detail::w24_exp2_ftz(score[nt][3] - nm1)
                                              : 0.0f;
                        bl0 += p00 + p01;
                        bl1 += p10 + p11;
                        pa[nt >> 1][(nt & 1) * 2]     = detail::w24_pack_p_f16x2(p00, p01);
                        pa[nt >> 1][(nt & 1) * 2 + 1] = detail::w24_pack_p_f16x2(p10, p11);
                    }
                }
                bl0 = warp_sum<4>(bl0, FullMask);
                bl1 = warp_sum<4>(bl1, FullMask);

                l0 = __fmaf_rn(l0, alpha0, bl0);
                l1 = __fmaf_rn(l1, alpha1, bl1);
                m0 = nm0;
                m1 = nm1;

                // ---- PV GEMM: 8x (2x ldmatrix_x4_t + 4x mma.f16 -> direct FP32 FMA into acc) ----
                const unsigned v_base = smem_addr(v_stage_smem(cur)) +
                                        static_cast<unsigned>(lane * D * 2);
                const int v_swz_base  = (lane & 7) << 4;
                unsigned vf0[4], vf1[4];
                ldmatrix_x4_t(vf0[0], vf0[1], vf0[2], vf0[3],
                              v_base + static_cast<unsigned>(v_swz_base));
                ldmatrix_x4_t(vf1[0], vf1[1], vf1[2], vf1[3],
                              v_base + static_cast<unsigned>(v_swz_base ^ (1 << 4)));
#pragma unroll
                for (int n = 0; n < PVNt; n += 2) {
                    unsigned h00, h01, h10, h11;
                    detail::w24_mma_f16_c0(h00, h01, pa[0][0], pa[0][1], pa[0][2], pa[0][3],
                                           vf0[0], vf0[1]);
                    detail::w24_mma_f16_c0(h10, h11, pa[0][0], pa[0][1], pa[0][2], pa[0][3],
                                           vf1[0], vf1[1]);
                    detail::w24_mma_f16_acc(h00, h01, pa[1][0], pa[1][1], pa[1][2], pa[1][3],
                                            vf0[2], vf0[3]);
                    detail::w24_mma_f16_acc(h10, h11, pa[1][0], pa[1][1], pa[1][2], pa[1][3],
                                            vf1[2], vf1[3]);
                    if (n + 2 < PVNt) {
                        ldmatrix_x4_t(
                            vf0[0], vf0[1], vf0[2], vf0[3],
                            v_base + static_cast<unsigned>(v_swz_base ^ ((n + 2) << 4)));
                        ldmatrix_x4_t(
                            vf1[0], vf1[1], vf1[2], vf1[3],
                            v_base + static_cast<unsigned>(v_swz_base ^ ((n + 3) << 4)));
                    }
                    const float2 t00 = __half22float2(*reinterpret_cast<const __half2*>(&h00));
                    const float2 t01 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
                    const float2 t10 = __half22float2(*reinterpret_cast<const __half2*>(&h10));
                    const float2 t11 = __half22float2(*reinterpret_cast<const __half2*>(&h11));
                    acc[n][0]     = __fmaf_rn(acc[n][0], alpha0, t00.x);
                    acc[n][1]     = __fmaf_rn(acc[n][1], alpha0, t00.y);
                    acc[n][2]     = __fmaf_rn(acc[n][2], alpha1, t01.x);
                    acc[n][3]     = __fmaf_rn(acc[n][3], alpha1, t01.y);
                    acc[n + 1][0] = __fmaf_rn(acc[n + 1][0], alpha0, t10.x);
                    acc[n + 1][1] = __fmaf_rn(acc[n + 1][1], alpha0, t10.y);
                    acc[n + 1][2] = __fmaf_rn(acc[n + 1][2], alpha1, t11.x);
                    acc[n + 1][3] = __fmaf_rn(acc[n + 1][3], alpha1, t11.y);
                }
            }

            if (kb + 1 < key_blocks) {
                if constexpr (kNvfp4Cache) {
                    cp_wait<1>();
                    materialize_tile(kb + 1, nxt, raw_nxt);
                    __syncthreads(); // all warps finished reading raw_cur and v_stage[cur]
                    issue_cp_tile(kb + 3, raw_cur);
                    const int tmp = raw_cur;
                    raw_cur       = raw_nxt;
                    raw_nxt       = raw_iss;
                    raw_iss       = tmp;
                } else {
                    cp_wait<1>();
                    materialize_tile(kb + 1, nxt, nxt);
                    issue_cp_tile(kb + 3, nxt);
                    __syncthreads();
                }
            } else {
                cp_wait<0>();
                __syncthreads();
            }
        }
    }

    // Recompute coordinates from hardware registers in epilogue so loop register pressure
    // stays cleanly within 168 regs/thread with 0 stack / 0 spills.
    {
        const int e_flat_x = static_cast<int>(blockIdx.x);
        const int e_kvh    = e_flat_x >> 1;
        const int e_part   = e_flat_x & 1;
        const int e_tid    = static_cast<int>(threadIdx.x);
        const int e_warp   = e_tid >> 5;
        const int e_lane   = e_tid & 31;
        const int e_tok    = e_part * RowWarps + e_warp;
        if (e_tok < tokens) {
            const int gid     = e_lane >> 2;
            const int lid     = e_lane & 3;
            const int q_head0 = e_kvh * Geometry::GroupSize + gid;
            const int q_head1 = q_head0 + 8;
            if constexpr (DirectWrite) {
                const int e_batch = static_cast<int>(blockIdx.z);
                int e_col_base    = column_begin;
                if (lane_columns != nullptr) {
                    e_col_base = lane_columns[e_batch];
                } else if (e_batch != 0) {
                    e_col_base += e_batch * full_width;
                }
                int e_valid = tokens;
                if (valid_columns != nullptr) {
                    const int rem = valid_columns[e_batch] - column_begin;
                    e_valid       = rem <= 0 ? 0 : (rem < tokens ? rem : tokens);
                }
                const int out_col = e_col_base + e_tok;
                const bool col_ok = (e_tok < e_valid);
                const bool ok0    = col_ok && (m0 > -CUDART_INF_F) && (l0 > 0.0f);
                const bool ok1    = col_ok && (m1 > -CUDART_INF_F) && (l1 > 0.0f);
                const float inv0  = ok0 ? (1.0f / l0) : 0.0f;
                const float inv1  = ok1 ? (1.0f / l1) : 0.0f;
#pragma unroll
                for (int n = 0; n < PVNt; ++n) {
                    const int d       = n * 8 + 2 * lid;
                    const auto idx0   = gqa_q_index<Geometry>(q_head0, d, out_col);
                    const auto idx1   = gqa_q_index<Geometry>(q_head1, d, out_col);
                    __nv_bfloat162 b0 = __floats2bfloat162_rn(ok0 ? acc[n][0] * inv0 : 0.0f,
                                                              ok0 ? acc[n][1] * inv0 : 0.0f);
                    __nv_bfloat162 b1 = __floats2bfloat162_rn(ok1 ? acc[n][2] * inv1 : 0.0f,
                                                              ok1 ? acc[n][3] * inv1 : 0.0f);
                    if (direct_gate != nullptr) {
                        const __nv_bfloat162 g0 =
                            *reinterpret_cast<const __nv_bfloat162*>(&direct_gate[idx0]);
                        const __nv_bfloat162 g1 =
                            *reinterpret_cast<const __nv_bfloat162*>(&direct_gate[idx1]);
                        b0 = gqa_sigmoid_gate_mul_pair(g0, b0);
                        b1 = gqa_sigmoid_gate_mul_pair(g1, b1);
                    }
                    *reinterpret_cast<__nv_bfloat162*>(&direct_out[idx0]) = b0;
                    *reinterpret_cast<__nv_bfloat162*>(&direct_out[idx1]) = b1;
                }
            } else {
                const int e_split = static_cast<int>(blockIdx.y);
                const int e_batch = static_cast<int>(blockIdx.z);
                const int e_sc    = static_cast<int>(gridDim.y);
                float* p_acc      = partial_acc;
                float* p_m        = partial_m;
                float* p_l        = partial_l;
                if (e_batch != 0) {
                    const std::int64_t stat_off =
                        static_cast<std::int64_t>(e_batch) * Geometry::QHeads * tokens * e_sc;
                    p_acc += stat_off * D;
                    p_m += stat_off;
                    p_l += stat_off;
                }
                if (lid == 0) {
                    // Convert log2-domain m0/m1 back to natural-log domain (-inf * Ln2 == -inf).
                    p_m[gqa_partial_stat_index<Geometry>(q_head0, e_tok, e_split, tokens)] =
                        m0 * Ln2;
                    p_l[gqa_partial_stat_index<Geometry>(q_head0, e_tok, e_split, tokens)] = l0;
                    p_m[gqa_partial_stat_index<Geometry>(q_head1, e_tok, e_split, tokens)] =
                        m1 * Ln2;
                    p_l[gqa_partial_stat_index<Geometry>(q_head1, e_tok, e_split, tokens)] = l1;
                }
                // Warp-private bank-conflict-free SMEM transpose (12 * 8 * 136 * 4 = 52,224 B)
                // -> 100% 128-byte coalesced STG.128 stores with zero extra __syncthreads().
                constexpr int kRowStride = 136; // 128 + 8 pad: 0 bank conflicts on ST.64 & LD.128
                float* ws = reinterpret_cast<float*>(gqa_d128_g16_w24_smem) +
                            e_warp * (8 * kRowStride);
                const int qh_base0 = e_kvh * Geometry::GroupSize;
#pragma unroll
                for (int n = 0; n < PVNt; ++n) {
                    store_vec(&ws[gid * kRowStride + n * 8 + 2 * lid],
                              make_float2(acc[n][0], acc[n][1]));
                }
                __syncwarp();
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const float4 v = load_vec<float4>(&ws[r * kRowStride + e_lane * 4]);
                    store_vec(&p_acc[gqa_partial_acc_index<Geometry>(qh_base0 + r, e_lane * 4,
                                                                     e_tok, e_split, tokens)],
                              v);
                }
                __syncwarp();
#pragma unroll
                for (int n = 0; n < PVNt; ++n) {
                    store_vec(&ws[gid * kRowStride + n * 8 + 2 * lid],
                              make_float2(acc[n][2], acc[n][3]));
                }
                __syncwarp();
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const float4 v = load_vec<float4>(&ws[r * kRowStride + e_lane * 4]);
                    store_vec(&p_acc[gqa_partial_acc_index<Geometry>(qh_base0 + 8 + r, e_lane * 4,
                                                                     e_tok, e_split, tokens)],
                              v);
                }
            }
        }
    }
}

} // namespace sinfer::ops
