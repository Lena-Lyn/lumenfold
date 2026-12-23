#pragma once

// Fast SM120 compact-ID & raw-NVFP4 attention kernels for Qwen4exp QSA sparse attention.
//
// Adapts compact uniform-span decode/verify, 16-head warp-shuffle scatter reduction (`reduce12`),
// and hardware PTX `cvt.rn.f16x2.e2m1x2` + FP16 MMA (`mma.sync.aligned.m16n8k16`) from
// Basalt (MIT) to Lumenfold's paged NVFP4 split-plane layout (`k_pages`/`v_pages` even/odd nibbles
// + separate `k_scale_pages`/`v_scale_pages` E4M3 group-16 scales), adding:
//   - Single-pass SMEM 4-bit warp-ballot radix sequence union (`nvfp4_compact_union_kernel`)
//     so DFlash2 verify widths W=2..16 execute in one pass without the old 5+3 split.
//   - O(1) uniform-span decode (`W=1`) and single-pass verify (`W=2..16`) over compact
//     `selected_blocks` directly (`~2-3 us` invariant from 16K to 1M context).
//   - Raw-NVFP4 cp.async prefill (`<= 50 KB` SMEM -> 2 CTAs/SM on RTX 5090, 0 BF16 K/V
//     widening buffers) sharing K/V across all G=12 query heads of 4 tokens (`nvfp4_compact_prefill_kernel`).

#include "api/ops/gqa_attention.h"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"
#include "ops/kernel/fwht256.cuh"
#include "ops/kernel/gqa_attention_prefill_common.cuh"
#include "ops/kernel/nvfp4_kv.h"
#include "ops/kernel/paged_kv_address.cuh"
#include "ops/linear/nvfp4/nvfp4_codec.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <math_constants.h>

#include <algorithm>
#include <climits>
#include <cstdint>

namespace sinfer::ops::detail {

inline constexpr int kNvfp4CompactVerifyMaxWidth = 16;
inline constexpr int kNvfp4CompactMaxItemsW8     = 4608; // 8 * 513 = 4,104 <= 4,608
inline constexpr int kNvfp4CompactMaxItemsW16    = 8800; // covers 16 * 544 + 80 tree blocks
inline constexpr int kNvfp4CompactPrefillUnion4   = 2064; // 4 * 516 (4B/blk -> 8,256 B)
inline constexpr int kNvfp4CompactPrefillUnion8   = 4128; // 8 * 516

// Decodes 4 packed NVFP4 E2M1 bytes (8 values: low nibble = even elem, high nibble = odd elem)
// into 4 packed __half2 values in register. On SM100+/SM120 uses single-cycle `cvt.rn.f16x2.e2m1x2`.
__device__ __forceinline__ void nvfp4_e2m1x8_to_f16x2(std::uint32_t w, std::uint32_t (&d)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3; }"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(w));
#else
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = decode_nvfp4_e2m1x2(static_cast<std::uint8_t>((w >> (8 * i)) & 0xFFU));
        const __half2 h = __floats2half2_rn(f.x, f.y);
        d[i]            = *reinterpret_cast<const std::uint32_t*>(&h);
    }
#endif
}

// Decodes 2 packed E2M1 bytes `c0`, `c1` directly into two __half2 registers (b0 = c0, b1 = c1).
__device__ __forceinline__ void nvfp4_e2m1x2_pair_to_f16x2(std::uint8_t c0, std::uint8_t c1,
                                                            __half2& h0, __half2& h1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    const std::uint32_t packed =
        static_cast<std::uint32_t>(c0) | (static_cast<std::uint32_t>(c1) << 8);
    std::uint32_t r0, r1;
    asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %2;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1; }"
        : "=r"(r0), "=r"(r1)
        : "r"(packed));
    h0 = *reinterpret_cast<const __half2*>(&r0);
    h1 = *reinterpret_cast<const __half2*>(&r1);
#else
    const float2 f0 = decode_nvfp4_e2m1x2(c0);
    const float2 f1 = decode_nvfp4_e2m1x2(c1);
    h0              = __floats2half2_rn(f0.x, f0.y);
    h1              = __floats2half2_rn(f1.x, f1.y);
#endif
}

// Converts two packed E4M3FN scale bytes (`low byte`, `high byte`) into `__half2`.
// Valid NVFP4 E4M3 scales ([0, 448], no NaN) map cleanly into normal FP16.
__device__ __forceinline__ __half2 nvfp4_e4m3x2_to_f16x2(std::uint16_t raw2) {
    const __half2_raw hr =
        __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw2), __NV_E4M3);
    return *reinterpret_cast<const __half2*>(&hr);
}

__device__ __forceinline__ __half2 nvfp4_e4m3_broadcast_f16x2(std::uint8_t raw) {
    const std::uint16_t raw2 =
        static_cast<std::uint16_t>(raw) | (static_cast<std::uint16_t>(raw) << 8);
    return nvfp4_e4m3x2_to_f16x2(raw2);
}

// Scatter-reduces 16 head partials per lane across all 32 lanes of a warp in 16 shuffles
// (adapted from Basalt's `reduce12`, MIT). Upon return, lanes `2*h` and `2*h+1` hold head `h`.
__device__ __forceinline__ float nvfp4_reduce_heads16(const float (&part)[16], int lane) {
    float r8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const bool hi = (lane & 16) != 0;
        const float a = hi ? part[i + 8] : part[i];
        const float b = __shfl_xor_sync(0xFFFFFFFFU, hi ? part[i] : part[i + 8], 16);
        r8[i]         = a + b;
    }
    float r4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bool hi = (lane & 8) != 0;
        const float a = hi ? r8[i + 4] : r8[i];
        const float b = __shfl_xor_sync(0xFFFFFFFFU, hi ? r8[i] : r8[i + 4], 8);
        r4[i]         = a + b;
    }
    float r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool hi = (lane & 4) != 0;
        const float a = hi ? r4[i + 2] : r4[i];
        const float b = __shfl_xor_sync(0xFFFFFFFFU, hi ? r4[i] : r4[i + 2], 4);
        r2[i]         = a + b;
    }
    const bool hi2 = (lane & 2) != 0;
    const float r1 = (hi2 ? r2[1] : r2[0]) + __shfl_xor_sync(0xFFFFFFFFU, hi2 ? r2[0] : r2[1], 2);
    return r1 + __shfl_xor_sync(0xFFFFFFFFU, r1, 1);
}

// Zero-padding XOR-swizzled raw NVFP4 SMEM layout:
// Each row stores `CodeBytes = HeadDim / 2` bytes (`32, 64, 128` -> `2, 4, 8` 16B chunks).
// Chunk index `chunk` at row `r` is stored at `chunk ^ (r & kChunkMask)` so 16B `cp.async`
// writes directly and 8 rows hit distinct 4-byte SMEM banks with zero padding bytes.
template <int HeadDim>
struct Nvfp4RawRowLayout {
    static constexpr int kCodeBytes   = HeadDim / 2;       // 32, 64, 128
    static constexpr int kCodeStride  = kCodeBytes;        // zero SMEM padding
    static constexpr int kChunkMask   = (kCodeBytes / 16) - 1; // 1, 3, 7
    static constexpr int kSwzShift    = kChunkMask << 4;   // bitmask in bits [6:4] for byte offset
    static constexpr int kScaleBytes  = HeadDim / kNvfp4KvGroup; // 4, 8, 16
    static constexpr int kScaleStride = 16;                // 16B aligned per row

    __device__ __forceinline__ static int swz_code_byte(int row, int byte_off) {
        return byte_off ^ ((row << 4) & kSwzShift);
    }
};

// Loads raw NVFP4 K and V planes into XOR-swizzled SMEM buffers via 16B `cp.async`.
template <int HeadDim, int Bc, int Threads>
__device__ __forceinline__ void nvfp4_stage_kv_raw_tile(
    std::uint8_t* __restrict__ k_codes_smem, std::uint8_t* __restrict__ k_scales_smem,
    std::uint8_t* __restrict__ v_codes_smem, std::uint8_t* __restrict__ v_scales_smem,
    const std::uint8_t* __restrict__ g_k_codes, const std::uint8_t* __restrict__ g_k_scales,
    const std::uint8_t* __restrict__ g_v_codes, const std::uint8_t* __restrict__ g_v_scales,
    const std::int64_t* __restrict__ s_cell, int tid, bool do_k, bool do_v) {
    using L                 = Nvfp4RawRowLayout<HeadDim>;
    constexpr int kCodeVecs = L::kCodeBytes / 16; // 2, 4, 8
    const int4 zero_vec     = make_int4(0, 0, 0, 0);

    if (do_k) {
#pragma unroll
        for (int idx = tid; idx < Bc * kCodeVecs; idx += Threads) {
            const int c             = idx / kCodeVecs;
            const int voff          = (idx % kCodeVecs) * 16;
            const std::int64_t cell = s_cell[c];
            std::uint8_t* dst       = k_codes_smem + c * L::kCodeStride + L::swz_code_byte(c, voff);
            if (cell >= 0) {
                cp_async<16, Cache::cg>(dst, g_k_codes + cell * L::kCodeBytes + voff);
            } else {
                store_vec(dst, zero_vec);
            }
        }
        if (tid < Bc) {
            const std::int64_t cell = s_cell[tid];
            std::uint8_t* dst       = k_scales_smem + tid * L::kScaleStride;
            if (cell >= 0) {
                cp_async<L::kScaleBytes, Cache::ca>(dst, g_k_scales + cell * L::kScaleBytes);
            } else {
                store_vec(dst, zero_vec);
            }
        }
    }
    if (do_v) {
#pragma unroll
        for (int idx = tid; idx < Bc * kCodeVecs; idx += Threads) {
            const int c             = idx / kCodeVecs;
            const int voff          = (idx % kCodeVecs) * 16;
            const std::int64_t cell = s_cell[c];
            std::uint8_t* dst       = v_codes_smem + c * L::kCodeStride + L::swz_code_byte(c, voff);
            if (cell >= 0) {
                cp_async<16, Cache::cg>(dst, g_v_codes + cell * L::kCodeBytes + voff);
            } else {
                store_vec(dst, zero_vec);
            }
        }
        if (tid < Bc) {
            const std::int64_t cell = s_cell[tid];
            std::uint8_t* dst       = v_scales_smem + tid * L::kScaleStride;
            if (cell >= 0) {
                cp_async<L::kScaleBytes, Cache::ca>(dst, g_v_scales + cell * L::kScaleBytes);
            } else {
                store_vec(dst, zero_vec);
            }
        }
    }
}

// Loads BF16 `Q` into FP16 swizzled SMEM with per-row power-of-two exponent scaling so |q*qup|<=256.
// Writes `s_row_scale_log2[row] = scale * Log2E * 2^(qe - 8)`.
template <int Br, int HeadDim, int Threads, bool ApplyFwht256 = false>
__device__ __forceinline__ void nvfp4_stage_q_normalized_half(
    const __nv_bfloat16* __restrict__ q_gmem, int width, int q_heads, int head0, int GPack,
    int valid_tokens, int batch_row, int t0, int row_offset, int active_rows, float scale,
    __half* __restrict__ q_s, float* __restrict__ s_row_scale_log2, int tid) {
    constexpr float kLog2E   = 1.4426950408889634074f;
    constexpr int kVecPerRow = HeadDim / 8;     // 8, 16, 32
    constexpr int kRowsStep  = 32 / kVecPerRow; // 4, 2, 1 rows per warp step
    const int warp           = tid >> 5;
    const int lane           = tid & 31;
    const int num_warps      = Threads >> 5;
    const int row_in_step    = lane / kVecPerRow;
    const int vec_col        = lane % kVecPerRow;
    const int d0             = vec_col * 8;
    const int4 zero_vec      = make_int4(0, 0, 0, 0);

    const std::int64_t q_batch_base =
        (static_cast<std::int64_t>(batch_row) * width + t0) * q_heads * HeadDim;

    for (int base_r = warp * kRowsStep; base_r < Br; base_r += num_warps * kRowsStep) {
        const int lr         = base_r + row_in_step;
        const bool in_bounds = lr < active_rows;
        const int global_r   = row_offset + lr;
        const int lt         = global_r / GPack;
        const int lh         = global_r % GPack;
        const bool valid_row = in_bounds && (lt < valid_tokens);
        float vf[8]          = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float amax           = 0.0f;
        if (valid_row) {
            const std::int64_t off =
                q_batch_base +
                (static_cast<std::int64_t>(lt) * q_heads + (head0 + lh)) * HeadDim + d0;
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(q_gmem + off));
            const auto* b2  = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f2 = __bfloat1622float2(b2[i]);
                vf[2 * i]       = f2.x;
                vf[2 * i + 1]   = f2.y;
                if constexpr (!(ApplyFwht256 && HeadDim == 256)) {
                    amax = fmaxf(amax, fmaxf(fabsf(f2.x), fabsf(f2.y)));
                }
            }
        }
        if constexpr (ApplyFwht256 && HeadDim == 256) {
            // HeadDim == 256 gives kVecPerRow == 32 (one warp per row), so all 32 lanes participate.
            fwht256_contig8(vf, lane, kFwht256NormScale);
            if (valid_row) {
#pragma unroll
                for (int i = 0; i < 8; ++i) { amax = fmaxf(amax, fabsf(vf[i])); }
            }
        }
#pragma unroll
        for (int off_x = kVecPerRow >> 1; off_x > 0; off_x >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, off_x));
        }
        if (lr < Br) {
            __half* dst = &q_s[lr * HeadDim + gqa_prefill_swz(lr, d0)];
            if (valid_row) {
                int qe = 0;
                if (amax > 0.0f) { frexpf(amax, &qe); }
                const float qup  = amax > 0.0f ? ldexpf(1.0f, 8 - qe) : 1.0f;
                const float r_sc = amax > 0.0f ? scale * kLog2E * ldexpf(1.0f, qe - 8) : 0.0f;
                __half2 h2[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    h2[i] = __floats2half2_rn(vf[2 * i] * qup, vf[2 * i + 1] * qup);
                }
                store_vec(dst, *reinterpret_cast<const uint4*>(h2));
                if (vec_col == 0) { s_row_scale_log2[lr] = r_sc; }
            } else {
                store_vec(dst, zero_vec);
                if (vec_col == 0) { s_row_scale_log2[lr] = 0.0f; }
            }
        }
    }
}

template <int Br, int Threads>
__device__ __forceinline__ void nvfp4_stage_q_normalized_half_fwht256(
    const __nv_bfloat16* __restrict__ q_gmem, int width, int q_heads, int head0, int GPack,
    int valid_tokens, int batch_row, int t0, int row_offset, int active_rows, float scale,
    __half* __restrict__ q_s, float* __restrict__ s_row_scale_log2, int tid) {
    constexpr int HeadDim    = 256;
    constexpr float kLog2E   = 1.4426950408889634074f;
    constexpr int kVecPerRow = 32; // HeadDim / 8
    const int warp           = tid >> 5;
    const int lane           = tid & 31;
    const int num_warps      = Threads >> 5;
    const int d0             = lane * 8;
    const int4 zero_vec      = make_int4(0, 0, 0, 0);

    const std::int64_t q_batch_base =
        (static_cast<std::int64_t>(batch_row) * width + t0) * q_heads * HeadDim;

    for (int lr = warp; lr < Br; lr += num_warps) {
        const bool in_bounds = lr < active_rows;
        const int global_r   = row_offset + lr;
        const int lt         = global_r / GPack;
        const int lh         = global_r % GPack;
        const bool valid_row = in_bounds && (lt < valid_tokens);
        float vf[8]          = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (valid_row) {
            const std::int64_t off =
                q_batch_base +
                (static_cast<std::int64_t>(lt) * q_heads + (head0 + lh)) * HeadDim + d0;
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(q_gmem + off));
            const auto* b2  = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f2 = __bfloat1622float2(b2[i]);
                vf[2 * i]       = f2.x;
                vf[2 * i + 1]   = f2.y;
            }
        }
        sinfer::ops::fwht256_contig8(vf, lane);
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) { amax = fmaxf(amax, fabsf(vf[i])); }
#pragma unroll
        for (int off_x = kVecPerRow >> 1; off_x > 0; off_x >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, off_x));
        }
        __half* dst = &q_s[lr * HeadDim + gqa_prefill_swz(lr, d0)];
        if (valid_row) {
            int qe = 0;
            if (amax > 0.0f) { frexpf(amax, &qe); }
            const float qup  = amax > 0.0f ? ldexpf(1.0f, 8 - qe) : 1.0f;
            const float r_sc = amax > 0.0f ? scale * kLog2E * ldexpf(1.0f, qe - 8) : 0.0f;
            __half2 h2[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                h2[i] = __floats2half2_rn(vf[2 * i] * qup, vf[2 * i + 1] * qup);
            }
            store_vec(dst, *reinterpret_cast<const uint4*>(h2));
            if (lane == 0) { s_row_scale_log2[lr] = r_sc; }
        } else {
            store_vec(dst, zero_vec);
            if (lane == 0) { s_row_scale_log2[lr] = 0.0f; }
        }
    }
}

// Computes S = Q_tile[16 x D] * K_tile[NTiles*8 x D]^T using FP16 `m16n8k16` MMA directly from raw SMEM.
template <int HeadDim, int NTiles = 4, int NStart = 0>
__device__ __forceinline__ void nvfp4_warp_qk_f16(
    unsigned q_lane_base, unsigned q_as, unsigned q_r, const std::uint8_t* __restrict__ k_codes,
    const std::uint8_t* __restrict__ k_scales, int lane, float (&score)[NTiles][4]) {
    using L           = Nvfp4RawRowLayout<HeadDim>;
    constexpr int kKs = HeadDim / 16;
    const int gid     = lane >> 2;
    const int lid     = lane & 3;
#pragma unroll
    for (int nt = 0; nt < NTiles; ++nt) {
        score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0f;
    }

#pragma unroll
    for (int g = 0; g < kKs; ++g) {
        unsigned af[4];
        ldmatrix_x4(af[0], af[1], af[2], af[3],
                    gqa_prefill_swz_addr(q_lane_base, static_cast<unsigned>(g << 5), q_as, q_r));
#pragma unroll
        for (int nt = 0; nt < NTiles; ++nt) {
            const int kr          = (NStart + nt) * 8 + gid;
            const std::uint8_t* r = k_codes + kr * L::kCodeStride;
            // Notice bytes 8*g + [0..7] lie strictly within ONE 16-byte chunk (`(8*g)>>4 == g>>1`).
            const std::uint8_t c0 = r[L::swz_code_byte(kr, 8 * g + lid)];
            const std::uint8_t c1 = r[L::swz_code_byte(kr, 8 * g + 4 + lid)];
            __half2 h0, h1;
            nvfp4_e2m1x2_pair_to_f16x2(c0, c1, h0, h1);
            const __half2 sc2 = nvfp4_e4m3_broadcast_f16x2(k_scales[kr * L::kScaleStride + g]);
            const __half2 m0  = __hmul2(h0, sc2);
            const __half2 m1  = __hmul2(h1, sc2);
            mma_f16(score[nt][0], score[nt][1], score[nt][2], score[nt][3], af[0], af[1], af[2],
                    af[3], *reinterpret_cast<const unsigned*>(&m0),
                    *reinterpret_cast<const unsigned*>(&m1));
        }
    }
}

// Computes O[16 x DSlice] += P[16 x Bc] * V[Bc x DSlice] directly from raw XOR-swizzled V SMEM.
template <int HeadDim, int DGroupBegin, int DGroups, int KeySteps = 2, int KeyStart = 0>
__device__ __forceinline__ void nvfp4_warp_pv_f16(
    const unsigned (&pa)[KeySteps][4], const std::uint8_t* __restrict__ v_codes,
    const std::uint8_t* __restrict__ v_scales, int lane, float (&acc)[DGroups * 2][4]) {
    using L                 = Nvfp4RawRowLayout<HeadDim>;
    const int gid           = lane >> 2;
    const int tig           = lane & 3;
    const std::uint32_t sel = (gid & 1) == 0 ? 0x5410U : 0x7632U;

#pragma unroll
    for (int ks = 0; ks < KeySteps; ++ks) {
        const int k_base       = (KeyStart + ks) * 16;
        const int k0           = k_base + 2 * tig;
        const int k1           = k0 + 1;
        const int k8           = k0 + 8;
        const int k9           = k0 + 9;
        const std::uint8_t* v0 = v_codes + k0 * L::kCodeStride;
        const std::uint8_t* v1 = v_codes + k1 * L::kCodeStride;
        const std::uint8_t* v8 = v_codes + k8 * L::kCodeStride;
        const std::uint8_t* v9 = v_codes + k9 * L::kCodeStride;
        const std::uint8_t* s0 = v_scales + k0 * L::kScaleStride;
        const std::uint8_t* s1 = v_scales + k1 * L::kScaleStride;
        const std::uint8_t* s8 = v_scales + k8 * L::kScaleStride;
        const std::uint8_t* s9 = v_scales + k9 * L::kScaleStride;

#pragma unroll
        for (int lg = 0; lg < DGroups; ++lg) {
            const int g = DGroupBegin + lg;
            const std::uint16_t raw01 =
                static_cast<std::uint16_t>(s0[g]) | (static_cast<std::uint16_t>(s1[g]) << 8);
            const std::uint16_t raw89 =
                static_cast<std::uint16_t>(s8[g]) | (static_cast<std::uint16_t>(s9[g]) << 8);
            const __half2 sc01 = nvfp4_e4m3x2_to_f16x2(raw01);
            const __half2 sc89 = nvfp4_e4m3x2_to_f16x2(raw89);
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int nt    = 2 * lg + sub;
                const int cbyte = 4 * (2 * g + sub) + (gid >> 1);
                const std::uint32_t w =
                    static_cast<std::uint32_t>(v0[L::swz_code_byte(k0, cbyte)]) |
                    (static_cast<std::uint32_t>(v1[L::swz_code_byte(k1, cbyte)]) << 8) |
                    (static_cast<std::uint32_t>(v8[L::swz_code_byte(k8, cbyte)]) << 16) |
                    (static_cast<std::uint32_t>(v9[L::swz_code_byte(k9, cbyte)]) << 24);
                std::uint32_t f[4];
                nvfp4_e2m1x8_to_f16x2(w, f);
                const std::uint32_t u01 = __byte_perm(f[0], f[1], sel);
                const std::uint32_t u89 = __byte_perm(f[2], f[3], sel);
                const __half2 vh01      = __hmul2(*reinterpret_cast<const __half2*>(&u01), sc01);
                const __half2 vh89      = __hmul2(*reinterpret_cast<const __half2*>(&u89), sc89);
                mma_f16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], pa[ks][0], pa[ks][1],
                        pa[ks][2], pa[ks][3], *reinterpret_cast<const unsigned*>(&vh01),
                        *reinterpret_cast<const unsigned*>(&vh89));
            }
        }
    }
}

// ============================================================================
// In-CTA 4-bit warp-ballot radix sort + adjacent deduplication over `(blk << kBits) | col_idx`.
// Writes ascending unique block IDs + bitmask (`1u << col_idx`). Works cleanly for up to 16 lists.
// If `MaskInTop4` is true (when IdBits <= 2, i.e. BrTok <= 4), packs `(mask << 28) | blk` directly into
// `out_blocks` (`out_masks` may be nullptr), saving the entire union mask SMEM array.
template <int Threads, int IdBits, typename MaskT, bool MaskInTop4 = false>
__device__ __forceinline__ int nvfp4_radix_union_smem(
    std::uint32_t* s_buf0, std::uint32_t* s_buf1, std::int32_t* s_warp_hist,
    std::int32_t* s_scan, int total_items, int max_key_val, std::int32_t* __restrict__ out_blocks,
    MaskT* __restrict__ out_masks) {
    static_assert(Threads % 32 == 0);
    constexpr int kWarps            = Threads >> 5;
    constexpr std::uint32_t kIdMask = (1U << IdBits) - 1U;
    const int tid                   = static_cast<int>(threadIdx.x);
    const int warp                  = tid >> 5;
    const int lane                  = tid & 31;

    if (total_items <= 0) { return 0; }

    std::uint32_t* src        = s_buf0;
    std::uint32_t* dst        = s_buf1;
    const std::uint32_t max_u = static_cast<std::uint32_t>(max_key_val);
    int passes                = 0;
    for (int sh = 0; sh < 32; sh += 4) {
        if ((max_u >> sh) != 0U) { passes = (sh >> 2) + 1; }
    }
    if (passes == 0) { passes = 1; }

    for (int pass = 0; pass < passes; ++pass) {
        const int shift = pass * 4;
        if (tid < kWarps * 16) { s_warp_hist[tid] = 0; }
        __syncthreads();

        for (int base = 0; base < total_items; base += Threads) {
            const int idx         = base + tid;
            const bool valid      = idx < total_items;
            const std::uint32_t d = valid ? ((src[idx] >> shift) & 15U) : 16U;
#pragma unroll
            for (int b = 0; b < 16; ++b) {
                const unsigned m = __ballot_sync(0xFFFFFFFFU, d == static_cast<std::uint32_t>(b));
                if (lane == b) { s_warp_hist[warp * 16 + b] += __popc(m); }
            }
        }
        __syncthreads();

        // Bucket-major prefix scan across warps preserves radix stability cleanly.
        if (warp == 0) {
            int running = 0;
            for (int b = 0; b < 16; ++b) {
                const int wv = lane < kWarps ? s_warp_hist[lane * 16 + b] : 0;
                int wi       = wv;
#pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const int other = __shfl_up_sync(0xFFFFFFFFU, wi, off);
                    if (lane >= off) { wi += other; }
                }
                const int b_total = __shfl_sync(0xFFFFFFFFU, wi, kWarps - 1);
                if (lane < kWarps) { s_warp_hist[lane * 16 + b] = running + (wi - wv); }
                running += b_total;
            }
        }
        __syncthreads();

        int warp_off[16];
#pragma unroll
        for (int b = 0; b < 16; ++b) { warp_off[b] = s_warp_hist[warp * 16 + b]; }

        const unsigned low_mask = (1U << lane) - 1U;
        for (int base = 0; base < total_items; base += Threads) {
            const int idx           = base + tid;
            const bool valid        = idx < total_items;
            const std::uint32_t val = valid ? src[idx] : 0U;
            const std::uint32_t d   = valid ? ((val >> shift) & 15U) : 16U;
            int out_pos             = -1;
#pragma unroll
            for (int b = 0; b < 16; ++b) {
                const unsigned m = __ballot_sync(0xFFFFFFFFU, d == static_cast<std::uint32_t>(b));
                if (d == static_cast<std::uint32_t>(b)) {
                    out_pos = warp_off[b] + __popc(m & low_mask);
                }
                warp_off[b] += __popc(m);
            }
            if (valid) { dst[out_pos] = val; }
        }
        __syncthreads();
        std::uint32_t* tmp = src;
        src                = dst;
        dst                = tmp;
    }

    int out_cursor = 0;
    for (int base = 0; base < total_items; base += Threads) {
        const int idx          = base + tid;
        const bool valid       = idx < total_items;
        const std::uint32_t v  = valid ? src[idx] : 0U;
        const std::int32_t blk = valid ? static_cast<std::int32_t>(v >> IdBits) : -1;
        const bool is_head =
            valid && (idx == 0 || static_cast<std::int32_t>(src[idx - 1] >> IdBits) != blk);

        MaskT mask = 0;
        if (is_head) {
            const int scan_end = min(total_items, idx + (1 << IdBits));
            for (int j = idx; j < scan_end; ++j) {
                const std::uint32_t sj = src[j];
                if (static_cast<std::int32_t>(sj >> IdBits) != blk) { break; }
                mask |= static_cast<MaskT>(MaskT{1} << (sj & kIdMask));
            }
        }

        const unsigned h_mask = __ballot_sync(0xFFFFFFFFU, is_head);
        const int w_excl      = __popc(h_mask & ((1U << lane) - 1U));
        if (lane == 31) { s_scan[warp] = __popc(h_mask); }
        __syncthreads();
        if (warp == 0) {
            const int v0 = lane < kWarps ? s_scan[lane] : 0;
            int vi       = v0;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int other = __shfl_up_sync(0xFFFFFFFFU, vi, off);
                if (lane >= off) { vi += other; }
            }
            if (lane < kWarps) { s_scan[lane] = vi - v0; }
            if (lane == kWarps - 1) { s_scan[kWarps] = vi; }
        }
        __syncthreads();
        const int win_total = s_scan[kWarps];
        const int w_base    = s_scan[warp];
        if (is_head) {
            const int dst_idx = out_cursor + w_base + w_excl;
            if constexpr (MaskInTop4) {
                out_blocks[dst_idx] =
                    static_cast<std::int32_t>((static_cast<std::uint32_t>(mask) << 28) |
                                              (static_cast<std::uint32_t>(blk) & 0x0FFFFFFFU));
            } else {
                out_blocks[dst_idx] = blk;
                out_masks[dst_idx]  = mask;
            }
        }
        out_cursor += win_total;
        __syncthreads();
    }
    return out_cursor;
}

__device__ __forceinline__ int nvfp4_ctz_u64(std::uint64_t x) {
    const std::uint32_t lo = static_cast<std::uint32_t>(x);
    if (lo != 0U) { return __ffs(static_cast<int>(lo)) - 1; }
    const std::uint32_t hi = static_cast<std::uint32_t>(x >> 32);
    return hi != 0U ? (32 + __ffs(static_cast<int>(hi)) - 1) : -1;
}

__device__ __forceinline__ int nvfp4_popc_u64(std::uint64_t x) {
    return __popc(static_cast<unsigned>(x)) + __popc(static_cast<unsigned>(x >> 32));
}

// Fast shared-memory windowed bitmap union replacing multi-pass radix sort when block IDs
// lie inside `<= 64` windows of `WinBlocks`. Produces strictly ascending blocks & masks.
template <int Threads, int IdBits, typename MaskT, bool MaskInTop4, int WinBlocks,
          int SlotBitsParam = 0>
__device__ __forceinline__ int nvfp4_bitmap_union_smem(
    const std::uint32_t* s_items, std::uint32_t* s_bmp, std::int32_t* s_scan, int total_items,
    int max_blk, std::uint64_t win_mask, std::int32_t* __restrict__ out_blocks,
    MaskT* __restrict__ out_masks) {
    constexpr std::uint32_t kIdMask = (1U << IdBits) - 1U;
    constexpr int kSlotBits =
        MaskInTop4 ? 4 : (SlotBitsParam > 0 ? SlotBitsParam : static_cast<int>(sizeof(MaskT)) * 8);
    constexpr int kSlotsPerWord     = 32 / kSlotBits;
    constexpr std::uint32_t kSlotMask =
        (kSlotBits == 32) ? 0xFFFFFFFFU : ((1U << kSlotBits) - 1U);
    constexpr int kBmpWords = WinBlocks / kSlotsPerWord;
    constexpr int kWarps    = Threads >> 5;
    static_assert((WinBlocks % kSlotsPerWord) == 0);
    static_assert((Threads % 32) == 0 && kWarps <= 32);

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (total_items <= 0 || win_mask == 0ULL) { return 0; }

    int out_cursor = 0;
    while (win_mask != 0ULL) {
        const int w = nvfp4_ctz_u64(win_mask);
        win_mask &= (win_mask - 1ULL);
        const int win_base    = w * WinBlocks;
        const int win_end_blk = min(max_blk, win_base + WinBlocks - 1);
        const int win_blks    = max(1, win_end_blk - win_base + 1);
        const int w_words     = min(kBmpWords, (win_blks + kSlotsPerWord - 1) / kSlotsPerWord);

        for (int i = tid; i < w_words; i += Threads) { s_bmp[i] = 0U; }
        __syncthreads();

        for (int i = tid; i < total_items; i += Threads) {
            const std::uint32_t val = s_items[i];
            const int blk           = static_cast<int>(val >> IdBits);
            const int loc           = blk - win_base;
            if (loc >= 0 && loc < WinBlocks) {
                const int word_idx      = loc / kSlotsPerWord;
                const int slot          = loc - word_idx * kSlotsPerWord;
                const std::uint32_t bit = 1U << (slot * kSlotBits + static_cast<int>(val & kIdMask));
                atomicOr(&s_bmp[word_idx], bit);
            }
        }
        __syncthreads();

        const int per = (w_words + Threads - 1) / Threads;
        const int w0  = min(tid * per, w_words);
        const int w1  = min(w0 + per, w_words);
        int my_cnt    = 0;
        for (int wi = w0; wi < w1; ++wi) {
            const std::uint32_t word = s_bmp[wi];
            if (word == 0U) { continue; }
            if constexpr (kSlotsPerWord == 2) {
                my_cnt += ((word & 0xFFFFU) != 0U) + ((word >> 16) != 0U);
            } else {
#pragma unroll
                for (int s = 0; s < kSlotsPerWord; ++s) {
                    my_cnt += ((word >> (s * kSlotBits)) & kSlotMask) != 0U ? 1 : 0;
                }
            }
        }

        int warp_excl = my_cnt;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int other = __shfl_up_sync(0xFFFFFFFFU, warp_excl, off);
            if (lane >= off) { warp_excl += other; }
        }
        const int my_excl_in_warp = warp_excl - my_cnt;
        if (lane == 31) { s_scan[warp] = warp_excl; }
        __syncthreads();
        if (warp == 0) {
            const int v0 = lane < kWarps ? s_scan[lane] : 0;
            int vi       = v0;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int other = __shfl_up_sync(0xFFFFFFFFU, vi, off);
                if (lane >= off) { vi += other; }
            }
            if (lane < kWarps) { s_scan[lane] = vi - v0; }
            if (lane == kWarps - 1) { s_scan[kWarps] = vi; }
        }
        __syncthreads();

        int dst_idx         = out_cursor + s_scan[warp] + my_excl_in_warp;
        const int win_total = s_scan[kWarps];
        for (int wi = w0; wi < w1; ++wi) {
            const std::uint32_t word = s_bmp[wi];
            if (word == 0U) { continue; }
            const int word_blk = win_base + wi * kSlotsPerWord;
#pragma unroll
            for (int s = 0; s < kSlotsPerWord; ++s) {
                const std::uint32_t m = (word >> (s * kSlotBits)) & kSlotMask;
                if (m != 0U) {
                    const int blk = word_blk + s;
                    if constexpr (MaskInTop4) {
                        out_blocks[dst_idx++] = static_cast<std::int32_t>(
                            (m << 28) | (static_cast<std::uint32_t>(blk) & 0x0FFFFFFFU));
                    } else {
                        out_blocks[dst_idx] = blk;
                        out_masks[dst_idx]  = static_cast<MaskT>(m);
                        ++dst_idx;
                    }
                }
            }
        }
        out_cursor += win_total;
        __syncthreads();
    }
    return out_cursor;
}

// ============================================================================
// Stage 0 for W=2..16 verify: per-sequence sorted union into workspace.
// ============================================================================
template <int MaxItems>
constexpr int nvfp4_compact_union_smem_bytes() {
    constexpr int kWarps      = 16; // 512 / 32
    constexpr int kSortInts   = 2 * MaxItems + kWarps * 16 + kWarps + 4 + kNvfp4CompactVerifyMaxWidth + 8;
    constexpr int kBmpInts    = MaxItems + 4096 + kWarps + 4 + kNvfp4CompactVerifyMaxWidth + 8;
    constexpr int kInts       = kSortInts > kBmpInts ? kSortInts : kBmpInts;
    return kInts * static_cast<int>(sizeof(std::uint32_t));
}

template <int MaxItems>
__global__ void __launch_bounds__(512)
    nvfp4_compact_union_kernel(const std::int32_t* __restrict__ selected_blocks,
                               const std::int32_t* __restrict__ selected_counts,
                               int selected_stride, const std::int32_t* __restrict__ valid_columns,
                               int width, int batch, std::int32_t* __restrict__ out_union_blocks,
                               std::uint16_t* __restrict__ out_union_masks,
                               std::int32_t* __restrict__ out_union_counts, int union_stride,
                               const std::int32_t* __restrict__ tree_positions = nullptr,
                               std::int32_t tree_base_pos = -1,
                               std::int32_t tree_block_size = 0) {
    constexpr int kThreads   = 512;
    constexpr int kWarps     = kThreads >> 5;
    constexpr bool kSlot8    = (MaxItems <= kNvfp4CompactMaxItemsW8);
    constexpr int kSlotBits  = kSlot8 ? 8 : 16;
    constexpr int kWinBlocks = kSlot8 ? 16384 : 8192; // 4096 uint32_t words = 16 KiB
    constexpr int kMaxWins   = kSlot8 ? 10 : 5;
    extern __shared__ __align__(16) std::uint32_t union_smem[];
    std::uint32_t* s_buf0     = union_smem;
    std::uint32_t* s_buf1     = s_buf0 + MaxItems;
    std::int32_t* s_warp_hist = reinterpret_cast<std::int32_t*>(s_buf1 + MaxItems);
    std::int32_t* s_scan      = s_warp_hist + kWarps * 16;
    std::uint32_t* s_bmp      = s_buf0 + MaxItems;
    std::int32_t* s_bmp_scan  = reinterpret_cast<std::int32_t*>(s_bmp + 4096);

    __shared__ std::int32_t s_offs[kNvfp4CompactVerifyMaxWidth + 2];
    __shared__ unsigned long long s_win_mask;
    __shared__ int s_max_blk;
    __shared__ int s_oob;
    __shared__ int s_force_b0;
    __shared__ int s_force_cnt;

    const int b   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (b >= batch) { return; }

    const int valid_w = valid_columns != nullptr ? min(width, max(0, valid_columns[b])) : width;
    if (tid == 0) {
        int f_b0  = 0;
        int f_cnt = 0;
        if (tree_block_size > 0 && valid_w > 0) {
            const int tb = tree_base_pos >= 0
                               ? tree_base_pos
                               : (tree_positions != nullptr ? tree_positions[b * width] : -1);
            if (tb >= 0) {
                f_b0        = tb / tree_block_size;
                const int f_b1 = (tb + valid_w - 1) / tree_block_size;
                f_cnt       = max(0, f_b1 - f_b0 + 1);
            }
        }
        s_force_b0  = f_b0;
        s_force_cnt = f_cnt;
        int total   = 0;
        s_offs[0]   = 0;
        s_win_mask  = 0ULL;
        s_max_blk   = 0;
        s_oob       = 0;
        for (int w = 0; w < valid_w; ++w) {
            const int row = b * width + w;
            const int c   = min(selected_stride, max(0, selected_counts[row]));
            total += c + f_cnt;
            s_offs[w + 1] = total;
        }
    }
    __syncthreads();

    const int total   = valid_w > 0 ? s_offs[valid_w] : 0;
    const int f_b0    = s_force_b0;
    const int f_cnt   = s_force_cnt;
    if (total <= 0) {
        if (tid == 0) { out_union_counts[b] = 0; }
        return;
    }

    unsigned long long my_win = 0ULL;
    int my_max                = 0;
    int my_oob                = 0;
    for (int w = 0; w < valid_w; ++w) {
        const int row   = b * width + w;
        const int off   = s_offs[w];
        const int row_n = s_offs[w + 1] - off;
        const int c     = row_n - f_cnt;
        const std::int32_t* src_row =
            selected_blocks + static_cast<std::int64_t>(row) * selected_stride;
        for (int i = tid; i < row_n; i += kThreads) {
            const int blk = (i < c) ? __ldg(src_row + i) : (f_b0 + (i - c));
            if (blk < 0 || blk >= 64 * kWinBlocks) {
                my_oob = 1;
            } else {
                my_win |= (1ULL << (blk / kWinBlocks));
            }
            if (blk > my_max) { my_max = blk; }
            s_buf0[off + i] =
                (static_cast<std::uint32_t>(blk) << 4) | static_cast<std::uint32_t>(w);
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        my_win |= __shfl_xor_sync(0xFFFFFFFFU, my_win, o);
        my_max = max(my_max, __shfl_xor_sync(0xFFFFFFFFU, my_max, o));
        my_oob |= __shfl_xor_sync(0xFFFFFFFFU, my_oob, o);
    }
    if ((tid & 31) == 0) {
        if (my_win != 0ULL) { atomicOr(&s_win_mask, my_win); }
        if (my_max > 0) { atomicMax(&s_max_blk, my_max); }
        if (my_oob != 0) { atomicOr(&s_oob, 1); }
    }
    __syncthreads();

    const int max_blk  = s_max_blk;
    const int max_key  = (max_blk << 4) | max(0, valid_w - 1);
    const std::uint64_t wmask = static_cast<std::uint64_t>(s_win_mask);
    std::int32_t* dst_blks    = out_union_blocks + static_cast<std::int64_t>(b) * union_stride;
    std::uint16_t* dst_msks   = out_union_masks + static_cast<std::int64_t>(b) * union_stride;
    const int uniq =
        (s_oob == 0 && nvfp4_popc_u64(wmask) <= kMaxWins)
            ? nvfp4_bitmap_union_smem<kThreads, 4, std::uint16_t, false, kWinBlocks, kSlotBits>(
                  s_buf0, s_bmp, s_bmp_scan, total, max_blk, wmask, dst_blks, dst_msks)
            : nvfp4_radix_union_smem<kThreads, 4, std::uint16_t>(
                  s_buf0, s_buf1, s_warp_hist, s_scan, total, max_key, dst_blks, dst_msks);
    if (tid == 0) { out_union_counts[b] = uniq; }
}

// ============================================================================
// Decode (W=1): O(1) uniform spans over compact `selected_blocks` + PTX e2m1x2.
// Supports HeadDim in {64, 128, 256}, GroupSize <= 16 cleanly.
// ============================================================================
template <int HeadDim>
constexpr int nvfp4_compact_w1_smem_bytes(int group_size) {
    constexpr int kTileKeys = 64;
    constexpr int kSubWarps = 256 / HeadDim;
    const int g             = group_size > 16 ? 16 : group_size;
    return (g * HeadDim + g * kTileKeys + 64 + (kSubWarps > 1 ? kSubWarps * g * HeadDim : 0)) *
               static_cast<int>(sizeof(float)) +
           kTileKeys * static_cast<int>(sizeof(std::int64_t)) + 256;
}

template <int HeadDim, bool PreRotatedQ = false>
__global__ void __launch_bounds__(256)
    nvfp4_compact_decode_w1_kernel(const __nv_bfloat16* __restrict__ q,
                                   const std::int32_t* __restrict__ positions,
                                   const std::int32_t* __restrict__ valid_columns,
                                   const std::int32_t* __restrict__ table_rows,
                                   const std::int32_t* __restrict__ block_tables,
                                   std::int32_t table_stride,
                                   const std::uint8_t* __restrict__ k_codes,
                                   const std::uint8_t* __restrict__ v_codes,
                                   const std::uint8_t* __restrict__ k_scales,
                                   const std::uint8_t* __restrict__ v_scales,
                                   const std::int32_t* __restrict__ selected_blocks,
                                   const std::int32_t* __restrict__ selected_counts,
                                   std::int32_t selected_stride, int q_heads, int kv_heads,
                                   int batch, int splits, int block_size, int sliding_window,
                                   float scale, GqaBlockMask selection,
                                   float* __restrict__ partial_acc, float* __restrict__ partial_m,
                                   float* __restrict__ partial_l) {
    constexpr int kThreads   = 256;
    constexpr int kWarps     = kThreads >> 5;
    constexpr int kTileKeys  = 64;
    constexpr int kSubWarps  = kThreads / HeadDim;
    constexpr int kPerLane   = HeadDim / 32;
    constexpr int kCodeBytes = HeadDim / 2;
    constexpr int kScBytes   = HeadDim / kNvfp4KvGroup;
    constexpr int kMaxG      = 16;

    const int kv_head = static_cast<int>(blockIdx.x);
    const int split   = static_cast<int>(blockIdx.y);
    const int b       = static_cast<int>(blockIdx.z);
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int G       = q_heads / kv_heads;
    const int head0   = kv_head * G;
    if (b >= batch || G > kMaxG) { return; }

    const bool has_col = valid_columns == nullptr || valid_columns[b] > 0;
    const int q_abs    = has_col ? positions[b] : -1;
    const int sel_cnt =
        (has_col && q_abs >= 0) ? min(selected_stride, max(0, selected_counts[b])) : 0;
    const int blk_0  = (sel_cnt * split) / splits;
    const int blk_1  = (sel_cnt * (split + 1)) / splits;
    const int n_keys = (blk_1 - blk_0) * block_size;

    if (n_keys <= 0) {
        if (tid < G) {
            const std::int64_t m_off =
                (static_cast<std::int64_t>(b) * q_heads + (head0 + tid)) * splits + split;
            partial_m[m_off] = -CUDART_INF_F;
            partial_l[m_off] = 0.0f;
        }
        return;
    }

    extern __shared__ __align__(16) unsigned char w1_smem[];
    float* sq            = reinterpret_cast<float*>(w1_smem);
    float* sp            = sq + G * HeadDim;
    std::int64_t* s_cell = reinterpret_cast<std::int64_t*>(
        ((reinterpret_cast<std::uintptr_t>(sp + G * kTileKeys) + 7U) & ~std::uintptr_t{7}));
    float* s_m      = reinterpret_cast<float*>(s_cell + kTileKeys);
    float* s_l      = s_m + 16;
    float* s_alpha  = s_l + 16;
    float* s_vmerge = s_alpha + 16;

    const std::int64_t q_base = (static_cast<std::int64_t>(b) * q_heads + head0) * HeadDim;
    for (int i = tid; i < G * HeadDim; i += kThreads) {
        sq[i] = __bfloat162float(__ldg(q + q_base + i));
    }
    if (tid < G) {
        s_m[tid]     = -CUDART_INF_F;
        s_l[tid]     = 0.0f;
        s_alpha[tid] = 1.0f;
    }
    __syncthreads();
    if constexpr (HeadDim == 256 && !PreRotatedQ) {
        for (int h = warp; h < G; h += kWarps) {
            float reg[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) { reg[j] = sq[h * 256 + lane + 32 * j]; }
            fwht256_regs(reg, lane, kFwht256NormScale);
#pragma unroll
            for (int j = 0; j < 8; ++j) { sq[h * 256 + lane + 32 * j] = reg[j]; }
        }
        __syncthreads();
    }

    const int table_row = table_rows != nullptr ? table_rows[b] : 0;
    const std::int32_t* block_table =
        block_tables + static_cast<std::int64_t>(table_row) * table_stride;
    const std::int32_t* sel_row =
        selected_blocks + static_cast<std::int64_t>(b) * selected_stride;
    const int first_key = sliding_window > 0 ? max(0, q_abs + 1 - sliding_window) : 0;
    const int last_key  = selection.last_key(q_abs);

    float acc[kMaxG];
#pragma unroll
    for (int h = 0; h < kMaxG; ++h) { acc[h] = 0.0f; }

    const int my_dim    = tid % HeadDim;
    const int my_subgrp = tid / HeadDim;

    for (int k_off = 0; k_off < n_keys; k_off += kTileKeys) {
        const int tk = min(kTileKeys, n_keys - k_off);
        if (tid < kTileKeys) {
            std::int64_t cell = -1;
            if (tid < tk) {
                const int gk      = k_off + tid;
                const int blk_id  = __ldg(sel_row + blk_0 + (gk / block_size));
                const int abs_pos = blk_id * block_size + (gk % block_size);
                if (abs_pos >= first_key && abs_pos <= last_key) {
                    const int page = paged_kv_physical_page(block_table, abs_pos);
                    cell = (static_cast<std::int64_t>(page) * kv_heads + kv_head) * kPagedKVPageSize +
                           (abs_pos & kPagedKVPageMask);
                }
            }
            s_cell[tid] = cell;
        }
        __syncthreads();

        for (int c = warp; c < tk; c += kWarps) {
            const std::int64_t cell = s_cell[c];
            if (cell < 0) {
                if (lane < G) { sp[lane * kTileKeys + c] = -CUDART_INF_F; }
                continue;
            }
            const int d_elem = lane * kPerLane;
            const std::uint8_t sc_raw =
                __ldg(k_scales + cell * kScBytes + (d_elem / kNvfp4KvGroup));
            const __half2 sc2 = nvfp4_e4m3_broadcast_f16x2(sc_raw);
            float k_val[kPerLane];
            if constexpr (kPerLane == 8) {
                const std::uint32_t w = __ldg(reinterpret_cast<const std::uint32_t*>(
                    k_codes + cell * kCodeBytes + (d_elem >> 1)));
                std::uint32_t d[4];
                nvfp4_e2m1x8_to_f16x2(w, d);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const __half2 hv = __hmul2(*reinterpret_cast<const __half2*>(&d[j]), sc2);
                    const float2 f2  = __half22float2(hv);
                    k_val[2 * j]     = f2.x;
                    k_val[2 * j + 1] = f2.y;
                }
            } else if constexpr (kPerLane == 4) {
                const std::uint16_t raw2 = __ldg(reinterpret_cast<const std::uint16_t*>(
                    k_codes + cell * kCodeBytes + (d_elem >> 1)));
                __half2 h0, h1;
                nvfp4_e2m1x2_pair_to_f16x2(static_cast<std::uint8_t>(raw2 & 0xFFU),
                                           static_cast<std::uint8_t>(raw2 >> 8), h0, h1);
                const float2 f0 = __half22float2(__hmul2(h0, sc2));
                const float2 f1 = __half22float2(__hmul2(h1, sc2));
                k_val[0]        = f0.x;
                k_val[1]        = f0.y;
                k_val[2]        = f1.x;
                k_val[3]        = f1.y;
            } else {
                const std::uint8_t raw1 = __ldg(k_codes + cell * kCodeBytes + (d_elem >> 1));
                __half2 h0, h1;
                nvfp4_e2m1x2_pair_to_f16x2(raw1, 0U, h0, h1);
                const float2 f0 = __half22float2(__hmul2(h0, sc2));
                k_val[0]        = f0.x;
                k_val[1]        = f0.y;
            }

            float part[kMaxG];
#pragma unroll
            for (int h = 0; h < kMaxG; ++h) {
                if (h < G) {
                    const float* qh = sq + h * HeadDim + d_elem;
                    float s         = 0.0f;
                    if constexpr (kPerLane == 8) {
                        const float4 q0 = *reinterpret_cast<const float4*>(qh);
                        const float4 q1 = *reinterpret_cast<const float4*>(qh + 4);
                        s = k_val[0] * q0.x + k_val[1] * q0.y + k_val[2] * q0.z + k_val[3] * q0.w +
                            k_val[4] * q1.x + k_val[5] * q1.y + k_val[6] * q1.z + k_val[7] * q1.w;
                    } else if constexpr (kPerLane == 4) {
                        const float4 q0 = *reinterpret_cast<const float4*>(qh);
                        s = k_val[0] * q0.x + k_val[1] * q0.y + k_val[2] * q0.z + k_val[3] * q0.w;
                    } else {
                        const float2 q0 = *reinterpret_cast<const float2*>(qh);
                        s = k_val[0] * q0.x + k_val[1] * q0.y;
                    }
                    part[h] = s;
                } else {
                    part[h] = 0.0f;
                }
            }
            const float head_sum = nvfp4_reduce_heads16(part, lane);
            if ((lane & 1) == 0 && (lane >> 1) < G) {
                sp[(lane >> 1) * kTileKeys + c] = head_sum * scale;
            }
        }
        __syncthreads();

        for (int h = warp; h < G; h += kWarps) {
            const float a      = lane < tk ? sp[h * kTileKeys + lane] : -CUDART_INF_F;
            const float b_s    = (lane + 32) < tk ? sp[h * kTileKeys + lane + 32] : -CUDART_INF_F;
            const float m_tile = warp_max(fmaxf(a, b_s), 0xFFFFFFFFU);
            const float m_old  = s_m[h];
            const float m_new  = fmaxf(m_old, m_tile);
            const float alpha  = (m_old == -CUDART_INF_F || m_old == m_new)
                                     ? (m_old == m_new ? 1.0f : 0.0f)
                                     : __expf(m_old - m_new);
            const float ea =
                (a > -CUDART_INF_F && m_new > -CUDART_INF_F) ? __expf(a - m_new) : 0.0f;
            const float eb =
                (b_s > -CUDART_INF_F && m_new > -CUDART_INF_F) ? __expf(b_s - m_new) : 0.0f;
            sp[h * kTileKeys + lane]      = ea;
            sp[h * kTileKeys + lane + 32] = eb;
            const float l_tile            = warp_sum(ea + eb, 0xFFFFFFFFU);
            if (lane == 0) {
                s_alpha[h] = alpha;
                s_m[h]     = m_new;
                s_l[h]     = s_l[h] * alpha + l_tile;
            }
        }
        __syncthreads();

        for (int h = 0; h < G; ++h) { acc[h] *= s_alpha[h]; }

        const int v_byte = my_dim >> 1;
        const int v_odd  = my_dim & 1;
        const int v_sc_g = my_dim / kNvfp4KvGroup;
        for (int c = my_subgrp; c < tk; c += kSubWarps) {
            const std::int64_t cell = s_cell[c];
            if (cell < 0) { continue; }
            const std::uint8_t raw_c = __ldg(v_codes + cell * kCodeBytes + v_byte);
            const std::uint8_t raw_s = __ldg(v_scales + cell * kScBytes + v_sc_g);
            __half2 vh, dummy;
            nvfp4_e2m1x2_pair_to_f16x2(raw_c, 0U, vh, dummy);
            const __half2 sc2 = nvfp4_e4m3_broadcast_f16x2(raw_s);
            const float2 vf2  = __half22float2(__hmul2(vh, sc2));
            const float v_val = v_odd ? vf2.y : vf2.x;
            for (int h = 0; h < G; ++h) { acc[h] = fmaf(sp[h * kTileKeys + c], v_val, acc[h]); }
        }
        __syncthreads();
    }

    if constexpr (kSubWarps > 1) {
        for (int h = 0; h < G; ++h) {
            s_vmerge[(my_subgrp * G + h) * HeadDim + my_dim] = acc[h];
        }
        __syncthreads();
        if (tid < HeadDim) {
            for (int h = 0; h < G; ++h) {
                float sum = 0.0f;
#pragma unroll
                for (int sw = 0; sw < kSubWarps; ++sw) {
                    sum += s_vmerge[(sw * G + h) * HeadDim + my_dim];
                }
                const std::int64_t dst_slot =
                    (static_cast<std::int64_t>(b) * q_heads + (head0 + h)) * splits + split;
                partial_acc[dst_slot * HeadDim + my_dim] = sum;
            }
        }
    } else {
        for (int h = 0; h < G; ++h) {
            const std::int64_t dst_slot =
                (static_cast<std::int64_t>(b) * q_heads + (head0 + h)) * splits + split;
            partial_acc[dst_slot * HeadDim + my_dim] = acc[h];
        }
    }
    if (tid < G) {
        const std::int64_t m_off =
            (static_cast<std::int64_t>(b) * q_heads + (head0 + tid)) * splits + split;
        partial_m[m_off] = s_m[tid];
        partial_l[m_off] = s_l[tid];
    }
}

// ============================================================================
// Split-KV Verify (W=2..16): consumes deduplicated `(union_blocks, union_masks)` in 1 pass.
// `Br` is 64 (4 warps) for active_rows <= 64, or 96 (6 warps) for active_rows > 64 (e.g. G=12, W=8).
// ============================================================================
template <int HeadDim, int Br>
constexpr int nvfp4_compact_verify_smem_bytes() {
    using L               = Nvfp4RawRowLayout<HeadDim>;
    constexpr int kBc     = 32;
    constexpr int kQBytes = Br * HeadDim * 2;
    constexpr int kKBytes = kBc * L::kCodeStride;
    constexpr int kVBytes = kBc * L::kCodeStride;
    constexpr int kSBytes = 2 * kBc * L::kScaleStride;
    constexpr int kMeta =
        Br * 4 + 2 * kBc * 4 + 2 * kBc * 2 + 16 + 2 * kBc * 8 +
        3 * kNvfp4CompactVerifyMaxWidth * 4 + 64;
    return kQBytes + kKBytes + kVBytes + kSBytes + kMeta;
}

__global__ void __launch_bounds__(256)
    nvfp4_dense_union_kernel(const std::int32_t* __restrict__ positions,
                             const std::int32_t* __restrict__ valid_columns, int width, int batch,
                             int block_size, std::int32_t tree_base_pos,
                             std::int32_t* __restrict__ out_union_blocks,
                             std::uint16_t* __restrict__ out_union_masks,
                             std::int32_t* __restrict__ out_union_counts, int union_stride) {
    const int b   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (b >= batch) { return; }
    const int valid_w = valid_columns != nullptr ? min(width, max(0, valid_columns[b])) : width;
    if (valid_w <= 0) {
        if (tid == 0) { out_union_counts[b] = 0; }
        return;
    }
    int max_pos = positions[b * width + valid_w - 1];
    const int resolved_base = tree_base_pos >= 0 ? tree_base_pos : positions[b * width];
    if (resolved_base >= 0 && resolved_base + valid_w - 1 > max_pos) {
        max_pos = resolved_base + valid_w - 1;
    }
    const int num_blks = max_pos >= 0 ? min(union_stride, (max_pos / block_size) + 1) : 0;
    std::int32_t* dst_blks  = out_union_blocks + static_cast<std::int64_t>(b) * union_stride;
    std::uint16_t* dst_msks = out_union_masks + static_cast<std::int64_t>(b) * union_stride;
    for (int i = tid; i < num_blks; i += static_cast<int>(blockDim.x)) {
        dst_blks[i] = i;
        dst_msks[i] = 0xFFFFU;
    }
    if (tid == 0) { out_union_counts[b] = num_blks; }
}

template <int HeadDim, int Br>
__global__ void __launch_bounds__((Br / 16) * 32)
    nvfp4_compact_verify_kernel(const __nv_bfloat16* __restrict__ q,
                                const std::int32_t* __restrict__ positions,
                                const std::int32_t* __restrict__ valid_columns,
                                const std::int32_t* __restrict__ table_rows,
                                const std::int32_t* __restrict__ block_tables,
                                std::int32_t table_stride,
                                const std::uint8_t* __restrict__ k_codes,
                                const std::uint8_t* __restrict__ v_codes,
                                const std::uint8_t* __restrict__ k_scales,
                                const std::uint8_t* __restrict__ v_scales,
                                const std::int32_t* __restrict__ union_blocks,
                                const std::uint16_t* __restrict__ union_masks,
                                const std::int32_t* __restrict__ union_counts, int union_stride,
                                int q_heads, int kv_heads, int width, int batch, int splits,
                                int row_passes, int block_size, int sliding_window, float scale,
                                GqaBlockMask selection, float* __restrict__ partial_acc,
                                float* __restrict__ partial_m, float* __restrict__ partial_l) {
    constexpr int kWarps     = Br / 16;
    constexpr int kThreads   = kWarps * 32;
    constexpr int kBc        = 32;
    constexpr int kQKNt      = kBc / 8;  // 4
    constexpr int kPVKs      = kBc / 16; // 2
    constexpr int kPVNt      = HeadDim / 8;
    constexpr int kDGroups   = HeadDim / 16;
    constexpr int kQStgAlign = Br * HeadDim * 2;
    using L                  = Nvfp4RawRowLayout<HeadDim>;

    const int kv_head_and_rp = static_cast<int>(blockIdx.x);
    const int kv_head        = kv_head_and_rp / row_passes;
    const int rp             = kv_head_and_rp - kv_head * row_passes;
    const int split          = static_cast<int>(blockIdx.y);
    const int b              = static_cast<int>(blockIdx.z);
    const int tid            = static_cast<int>(threadIdx.x);
    const int warp           = tid >> 5;
    const int lane           = tid & 31;
    const int G              = q_heads / kv_heads;
    const int head0          = kv_head * G;
    const int row_offset     = rp * Br;
    const int valid_w = valid_columns != nullptr ? min(width, max(0, valid_columns[b])) : width;
    const int total_active = valid_w * G;
    const int active_rows  = max(0, min(Br, total_active - row_offset));

    const auto mark_empty = [&]() {
        for (int lr = tid; lr < active_rows; lr += kThreads) {
            const int gr = row_offset + lr;
            const int lt = gr / G;
            const int lh = head0 + (gr % G);
            const std::int64_t slot =
                ((static_cast<std::int64_t>(b) * width + lt) * q_heads + lh) * splits + split;
            partial_m[slot] = -CUDART_INF_F;
            partial_l[slot] = 0.0f;
        }
    };

    if (b >= batch || active_rows <= 0) {
        mark_empty();
        return;
    }

    const int u_total = max(0, union_counts[b]);
    const int u0      = (u_total * split) / splits;
    const int u1      = (u_total * (split + 1)) / splits;
    const int n_keys  = (u1 - u0) * block_size;
    if (n_keys <= 0) {
        mark_empty();
        return;
    }

    extern __shared__ __align__(16) unsigned char verify_smem[];
    __half* q_s              = reinterpret_cast<__half*>(verify_smem);
    std::uint8_t* k_codes_s  = verify_smem + kQStgAlign;
    std::uint8_t* v_codes_s  = k_codes_s + kBc * L::kCodeStride;
    std::uint8_t* k_scales_s = v_codes_s + kBc * L::kCodeStride;
    std::uint8_t* v_scales_s = k_scales_s + kBc * L::kScaleStride;
    float* s_row_scale_log2  = reinterpret_cast<float*>(v_scales_s + kBc * L::kScaleStride);
    std::int32_t* s_key_pos  = reinterpret_cast<std::int32_t*>(s_row_scale_log2 + Br);
    std::uint16_t* s_key_msk = reinterpret_cast<std::uint16_t*>(s_key_pos + 2 * kBc);
    std::int64_t* s_cell     = reinterpret_cast<std::int64_t*>(
        ((reinterpret_cast<std::uintptr_t>(s_key_msk + 2 * kBc) + 7U) & ~std::uintptr_t{7}));
    std::int32_t* s_q_first = reinterpret_cast<std::int32_t*>(s_cell + 2 * kBc);
    std::int32_t* s_q_last  = s_q_first + kNvfp4CompactVerifyMaxWidth;
    std::uint32_t* s_q_tree =
        reinterpret_cast<std::uint32_t*>(s_q_last + kNvfp4CompactVerifyMaxWidth);

    const bool has_tree = selection.has_tree_mask();
    const int tree_base =
        has_tree ? (selection.tree_base_pos >= 0 ? selection.tree_base_pos : positions[b * width])
                 : 0;
    if (tid < valid_w) {
        const int q_abs = positions[b * width + tid];
        const int q_log =
            (has_tree && selection.tree_depths != nullptr && tree_base >= 0)
                ? (tree_base + static_cast<int>(selection.tree_depths[b * width + tid]))
                : q_abs;
        s_q_first[tid] = (q_log >= 0 && sliding_window > 0) ? max(0, q_log + 1 - sliding_window) : 0;
        s_q_last[tid]  = q_abs >= 0 ? selection.last_key(q_abs) : -1;
        s_q_tree[tid]  = has_tree ? selection.tree_ancestor_mask[b * width + tid] : 0xFFFFFFFFU;
    }

    nvfp4_stage_q_normalized_half<Br, HeadDim, kThreads, (HeadDim == 256)>(
        q, width, q_heads, head0, G, valid_w, b, 0, row_offset, active_rows, scale, q_s,
        s_row_scale_log2, tid);

    const int table_row = table_rows != nullptr ? table_rows[b] : 0;
    const std::int32_t* block_table =
        block_tables + static_cast<std::int64_t>(table_row) * table_stride;
    const std::int32_t* u_blocks  = union_blocks + static_cast<std::int64_t>(b) * union_stride;
    const std::uint16_t* u_masks  = union_masks + static_cast<std::int64_t>(b) * union_stride;

    const auto fill_tile_keys = [&](int k_off, int buf) {
        const int tk            = min(kBc, n_keys - k_off);
        std::int32_t* b_pos     = s_key_pos + buf * kBc;
        std::uint16_t* b_msk    = s_key_msk + buf * kBc;
        std::int64_t* b_cell    = s_cell + buf * kBc;
        if (tid < kBc) {
            if (tid < tk) {
                const int gk      = k_off + tid;
                const int uid     = u0 + (gk / block_size);
                const int blk_id  = __ldg(u_blocks + uid);
                const int abs_pos = blk_id * block_size + (gk % block_size);
                const int page    = paged_kv_physical_page(block_table, abs_pos);
                b_pos[tid]        = abs_pos;
                b_msk[tid]        = __ldg(u_masks + uid);
                b_cell[tid] =
                    (static_cast<std::int64_t>(page) * kv_heads + kv_head) * kPagedKVPageSize +
                    (abs_pos & kPagedKVPageMask);
            } else {
                b_pos[tid]  = -1;
                b_msk[tid]  = 0U;
                b_cell[tid] = -1;
            }
        }
    };

    fill_tile_keys(0, 0);
    __syncthreads();

    nvfp4_stage_kv_raw_tile<HeadDim, kBc, kThreads>(k_codes_s, k_scales_s, v_codes_s, v_scales_s,
                                                    k_codes, k_scales, v_codes, v_scales, s_cell,
                                                    tid, true, false);
    cp_commit();
    nvfp4_stage_kv_raw_tile<HeadDim, kBc, kThreads>(k_codes_s, k_scales_s, v_codes_s, v_scales_s,
                                                    k_codes, k_scales, v_codes, v_scales, s_cell,
                                                    tid, false, true);
    cp_commit();

    const int gid       = lane >> 2;
    const int lid       = lane & 3;
    const int a_mat     = lane >> 3;
    const int a_rin     = lane & 7;
    const int a_rowoff  = a_rin + ((a_mat & 1) << 3);
    const int warp_row0 = warp * 16;

    const unsigned q_lane_base =
        smem_addr(q_s) +
        static_cast<unsigned>(warp_row0 + a_rowoff) * static_cast<unsigned>(HeadDim * 2);
    const unsigned q_as = static_cast<unsigned>((a_mat >> 1) << 4);
    const unsigned q_r  = static_cast<unsigned>(a_rin << 4);

    const int lr0    = warp_row0 + gid;
    const int lr1    = lr0 + 8;
    const int gr0    = row_offset + lr0;
    const int gr1    = row_offset + lr1;
    const int w0     = lr0 < active_rows ? (gr0 / G) : -1;
    const int w1     = lr1 < active_rows ? (gr1 / G) : -1;
    const int qf0    = w0 >= 0 ? s_q_first[w0] : INT_MAX;
    const int ql0    = w0 >= 0 ? s_q_last[w0] : -1;
    const int qf1    = w1 >= 0 ? s_q_first[w1] : INT_MAX;
    const int ql1    = w1 >= 0 ? s_q_last[w1] : -1;
    const float qsc0 = lr0 < active_rows ? s_row_scale_log2[lr0] : 0.0f;
    const float qsc1 = lr1 < active_rows ? s_row_scale_log2[lr1] : 0.0f;

    float acc[kPVNt][4];
#pragma unroll
    for (int nt = 0; nt < kPVNt; ++nt) { acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f; }
    float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F, l0 = 0.0f, l1 = 0.0f;

    for (int k_off = 0, iter = 0; k_off < n_keys; k_off += kBc, ++iter) {
        const int tk                   = min(kBc, n_keys - k_off);
        const int buf                  = iter & 1;
        const int nxt                  = buf ^ 1;
        const int next_off             = k_off + kBc;
        const std::int32_t* cur_pos    = s_key_pos + buf * kBc;
        const std::uint16_t* cur_msk   = s_key_msk + buf * kBc;
        const std::int64_t* nxt_cell   = s_cell + nxt * kBc;
        cp_wait<1>();
        __syncthreads();

        float score[kQKNt][4];
        nvfp4_warp_qk_f16<HeadDim, kQKNt, 0>(q_lane_base, q_as, q_r, k_codes_s, k_scales_s, lane,
                                             score);

        const std::uint32_t tm0 = (has_tree && w0 >= 0 && w0 < valid_w) ? s_q_tree[w0] : 0xFFFFFFFFU;
        const std::uint32_t tm1 = (has_tree && w1 >= 0 && w1 < valid_w) ? s_q_tree[w1] : 0xFFFFFFFFU;
        float bm0 = -CUDART_INF_F, bm1 = -CUDART_INF_F;
#pragma unroll
        for (int nt = 0; nt < kQKNt; ++nt) {
            const int c0            = nt * 8 + 2 * lid;
            const int c1            = c0 + 1;
            const int p0            = cur_pos[c0];
            const int p1            = cur_pos[c1];
            const std::uint16_t km0 = cur_msk[c0];
            const std::uint16_t km1 = cur_msk[c1];
            const bool v00 =
                (c0 < tk) && (w0 >= 0) && (((km0 >> w0) & 1U) != 0U) && p0 >= qf0 && p0 <= ql0 &&
                selection.tree_allows(p0, tree_base, valid_w, tm0);
            const bool v01 =
                (c1 < tk) && (w0 >= 0) && (((km1 >> w0) & 1U) != 0U) && p1 >= qf0 && p1 <= ql0 &&
                selection.tree_allows(p1, tree_base, valid_w, tm0);
            const bool v10 =
                (c0 < tk) && (w1 >= 0) && (((km0 >> w1) & 1U) != 0U) && p0 >= qf1 && p0 <= ql1 &&
                selection.tree_allows(p0, tree_base, valid_w, tm1);
            const bool v11 =
                (c1 < tk) && (w1 >= 0) && (((km1 >> w1) & 1U) != 0U) && p1 >= qf1 && p1 <= ql1 &&
                selection.tree_allows(p1, tree_base, valid_w, tm1);
            score[nt][0] = v00 ? (score[nt][0] * qsc0) : -CUDART_INF_F;
            score[nt][1] = v01 ? (score[nt][1] * qsc0) : -CUDART_INF_F;
            score[nt][2] = v10 ? (score[nt][2] * qsc1) : -CUDART_INF_F;
            score[nt][3] = v11 ? (score[nt][3] * qsc1) : -CUDART_INF_F;
            bm0          = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
            bm1          = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
        }
        bm0 = warp_max<4>(bm0, 0xFFFFFFFFU);
        bm1 = warp_max<4>(bm1, 0xFFFFFFFFU);

        const float nm0    = fmaxf(m0, bm0);
        const float nm1    = fmaxf(m1, bm1);
        const float alpha0 = (m0 == -CUDART_INF_F || m0 == nm0) ? (m0 == nm0 ? 1.0f : 0.0f)
                                                               : exp2_approx(m0 - nm0);
        const float alpha1 = (m1 == -CUDART_INF_F || m1 == nm1) ? (m1 == nm1 ? 1.0f : 0.0f)
                                                               : exp2_approx(m1 - nm1);
        m0                 = nm0;
        m1                 = nm1;

        float bl0 = 0.0f, bl1 = 0.0f;
        unsigned p_frag[kPVKs][4];
#pragma unroll
        for (int nt = 0; nt < kQKNt; ++nt) {
            const float p00 = (score[nt][0] > -CUDART_INF_F && nm0 > -CUDART_INF_F)
                                  ? exp2_approx(score[nt][0] - nm0)
                                  : 0.0f;
            const float p01 = (score[nt][1] > -CUDART_INF_F && nm0 > -CUDART_INF_F)
                                  ? exp2_approx(score[nt][1] - nm0)
                                  : 0.0f;
            const float p10 = (score[nt][2] > -CUDART_INF_F && nm1 > -CUDART_INF_F)
                                  ? exp2_approx(score[nt][2] - nm1)
                                  : 0.0f;
            const float p11 = (score[nt][3] > -CUDART_INF_F && nm1 > -CUDART_INF_F)
                                  ? exp2_approx(score[nt][3] - nm1)
                                  : 0.0f;
            bl0 += p00 + p01;
            bl1 += p10 + p11;
            const __half2 h01 = __floats2half2_rn(p00, p01);
            const __half2 h23 = __floats2half2_rn(p10, p11);
            const int pk      = nt >> 1;
            if ((nt & 1) == 0) {
                p_frag[pk][0] = *reinterpret_cast<const unsigned*>(&h01);
                p_frag[pk][1] = *reinterpret_cast<const unsigned*>(&h23);
            } else {
                p_frag[pk][2] = *reinterpret_cast<const unsigned*>(&h01);
                p_frag[pk][3] = *reinterpret_cast<const unsigned*>(&h23);
            }
        }
        l0 = fmaf(l0, alpha0, bl0);
        l1 = fmaf(l1, alpha1, bl1);

        if (__any_sync(0xFFFFFFFFU, alpha0 != 1.0f || alpha1 != 1.0f)) {
#pragma unroll
            for (int n = 0; n < kPVNt; ++n) {
                acc[n][0] *= alpha0;
                acc[n][1] *= alpha0;
                acc[n][2] *= alpha1;
                acc[n][3] *= alpha1;
            }
        }

        if (next_off < n_keys) { fill_tile_keys(next_off, nxt); }

        cp_wait<0>();
        __syncthreads();

        if (next_off < n_keys) {
            nvfp4_stage_kv_raw_tile<HeadDim, kBc, kThreads>(k_codes_s, k_scales_s, v_codes_s,
                                                            v_scales_s, k_codes, k_scales, v_codes,
                                                            v_scales, nxt_cell, tid, true, false);
            cp_commit();
        }

        nvfp4_warp_pv_f16<HeadDim, 0, kDGroups, kPVKs, 0>(p_frag, v_codes_s, v_scales_s, lane, acc);
        __syncthreads();

        if (next_off < n_keys) {
            nvfp4_stage_kv_raw_tile<HeadDim, kBc, kThreads>(k_codes_s, k_scales_s, v_codes_s,
                                                            v_scales_s, k_codes, k_scales, v_codes,
                                                            v_scales, nxt_cell, tid, false, true);
            cp_commit();
        }
    }

    l0 = warp_sum<4>(l0, 0xFFFFFFFFU);
    l1 = warp_sum<4>(l1, 0xFFFFFFFFU);

    constexpr float kLn2 = 0.6931471805599453094f;
    const float nat_m0   = (m0 > -CUDART_INF_F) ? (m0 * kLn2) : -CUDART_INF_F;
    const float nat_m1   = (m1 > -CUDART_INF_F) ? (m1 * kLn2) : -CUDART_INF_F;

    if (lr0 < active_rows) {
        const int lt0 = gr0 / G;
        const int lh0 = head0 + (gr0 % G);
        const std::int64_t slot0 =
            ((static_cast<std::int64_t>(b) * width + lt0) * q_heads + lh0) * splits + split;
        if (lid == 0) {
            partial_m[slot0] = nat_m0;
            partial_l[slot0] = l0;
        }
        const std::int64_t acc_base0 = slot0 * HeadDim;
#pragma unroll
        for (int n = 0; n < kPVNt; ++n) {
            const int d0                    = n * 8 + 2 * lid;
            partial_acc[acc_base0 + d0]     = acc[n][0];
            partial_acc[acc_base0 + d0 + 1] = acc[n][1];
        }
    }
    if (lr1 < active_rows) {
        const int lt1 = gr1 / G;
        const int lh1 = head0 + (gr1 % G);
        const std::int64_t slot1 =
            ((static_cast<std::int64_t>(b) * width + lt1) * q_heads + lh1) * splits + split;
        if (lid == 0) {
            partial_m[slot1] = nat_m1;
            partial_l[slot1] = l1;
        }
        const std::int64_t acc_base1 = slot1 * HeadDim;
#pragma unroll
        for (int n = 0; n < kPVNt; ++n) {
            const int d0                    = n * 8 + 2 * lid;
            partial_acc[acc_base1 + d0]     = acc[n][2];
            partial_acc[acc_base1 + d0 + 1] = acc[n][3];
        }
    }
}

// ============================================================================
// Unified split merge kernel for W=1..16 (nat-log `partial_m` + `partial_l`).
// ============================================================================
// All-8-warp 256-point FWHT for merge CTAs (`blockDim.x == 256`).
// All 8 warps compute their 5 lane-bit stages concurrently with full-warp masks, sync once
// through `s_row[256]`, then each lane evaluates its target warp's 8-element radix tree with
// bank-conflict-free loads and zero local indexing.
// ============================================================================
__device__ __forceinline__ float fwht256_cta_allwarps(float val, float* s_row, int tid,
                                                        float scale = kFwht256NormScale) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    s_row[tid]     = sinfer::ops::fwht256_lane_bits(val, lane, scale);
    __syncthreads();

    const float x0 = s_row[0 * 32 + lane];
    const float x1 = s_row[1 * 32 + lane];
    const float x2 = s_row[2 * 32 + lane];
    const float x3 = s_row[3 * 32 + lane];
    const float x4 = s_row[4 * 32 + lane];
    const float x5 = s_row[5 * 32 + lane];
    const float x6 = s_row[6 * 32 + lane];
    const float x7 = s_row[7 * 32 + lane];
    const float s0 = (warp & 1) ? -1.0f : 1.0f;
    const float s1 = (warp & 2) ? -1.0f : 1.0f;
    const float s2 = (warp & 4) ? -1.0f : 1.0f;
    const float a0 = x0 + s0 * x1;
    const float a1 = x2 + s0 * x3;
    const float a2 = x4 + s0 * x5;
    const float a3 = x6 + s0 * x7;
    const float b0 = a0 + s1 * a1;
    const float b1 = a2 + s1 * a3;
    return b0 + s2 * b1;
}

template <int HeadDim>
__global__ void __launch_bounds__(HeadDim)
    nvfp4_compact_merge_kernel(const float* __restrict__ partial_acc,
                               const float* __restrict__ partial_m,
                               const float* __restrict__ partial_l,
                               const std::int32_t* __restrict__ valid_columns, int q_heads,
                               int width, int batch, int splits, __nv_bfloat16* __restrict__ out,
                               const __nv_bfloat16* __restrict__ gate = nullptr) {
    const int q_head = static_cast<int>(blockIdx.x);
    const int tok    = static_cast<int>(blockIdx.y);
    const int b      = static_cast<int>(blockIdx.z);
    const int d      = static_cast<int>(threadIdx.x);
    if (q_head >= q_heads || tok >= width || b >= batch || d >= HeadDim) { return; }

    const std::int64_t out_idx =
        ((static_cast<std::int64_t>(b) * width + tok) * q_heads + q_head) * HeadDim + d;
    if (valid_columns != nullptr && tok >= valid_columns[b]) {
        out[out_idx] = __float2bfloat16(0.0f);
        return;
    }

    const std::int64_t slot_base =
        ((static_cast<std::int64_t>(b) * width + tok) * q_heads + q_head) * splits;
    constexpr int kFastSplits = 128;
    if (splits <= kFastSplits && HeadDim >= 64) {
        constexpr int kWarps = (HeadDim + 31) / 32;
        __shared__ float s_w[kFastSplits];
        __shared__ float s_warp[kWarps];
        __shared__ float s_scalar[2]; // [0]=m_max, [1]=inv_l
        __shared__ float s_fwht[HeadDim == 256 ? 256 : 1];
        const int lane = d & 31;
        const int warp = d >> 5;

        float my_m = -CUDART_INF_F;
        for (int s = d; s < splits; s += HeadDim) { my_m = fmaxf(my_m, partial_m[slot_base + s]); }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            my_m = fmaxf(my_m, __shfl_xor_sync(0xFFFFFFFFU, my_m, off));
        }
        if (lane == 0) { s_warp[warp] = my_m; }
        __syncthreads();
        if (warp == 0) {
            float m = lane < kWarps ? s_warp[lane] : -CUDART_INF_F;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFU, m, off));
            }
            if (lane == 0) { s_scalar[0] = m; }
        }
        __syncthreads();
        const float m_max = s_scalar[0];
        if (m_max <= -CUDART_INF_F) {
            out[out_idx] = __float2bfloat16(0.0f);
            return;
        }

        float my_l = 0.0f;
        for (int s = d; s < splits; s += HeadDim) {
            const float ms = partial_m[slot_base + s];
            const float w  = (ms <= -CUDART_INF_F) ? 0.0f : __expf(ms - m_max);
            s_w[s]         = w;
            my_l           = fmaf(w, partial_l[slot_base + s], my_l);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            my_l += __shfl_xor_sync(0xFFFFFFFFU, my_l, off);
        }
        if (lane == 0) { s_warp[warp] = my_l; }
        __syncthreads();
        if (warp == 0) {
            float l_sum = lane < kWarps ? s_warp[lane] : 0.0f;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                l_sum += __shfl_xor_sync(0xFFFFFFFFU, l_sum, off);
            }
            if (lane == 0) { s_scalar[1] = l_sum > 0.0f ? (1.0f / l_sum) : 0.0f; }
        }
        __syncthreads();

        const float inv_l = s_scalar[1];
        float acc         = 0.0f;
        for (int s = 0; s < splits; ++s) {
            const float w = s_w[s];
            if (w != 0.0f) { acc = fmaf(partial_acc[(slot_base + s) * HeadDim + d], w, acc); }
        }
        float out_val = acc * inv_l;
        if constexpr (HeadDim == 256) {
            out_val = fwht256_cta_allwarps(out_val, s_fwht, d, kFwht256NormScale);
        }
        if (gate != nullptr) {
            const float g = __bfloat162float(__ldg(gate + out_idx));
            out_val *= 1.0f / (1.0f + expf(-g));
        }
        out[out_idx] = __float2bfloat16(out_val);
        return;
    }

    __shared__ float s_fwht_slow[HeadDim == 256 ? 256 : 1];
    float m_max = -CUDART_INF_F;
    for (int s = 0; s < splits; ++s) { m_max = fmaxf(m_max, partial_m[slot_base + s]); }
    if (m_max <= -CUDART_INF_F) {
        out[out_idx] = __float2bfloat16(0.0f);
        return;
    }

    float l_sum = 0.0f;
    float acc   = 0.0f;
    for (int s = 0; s < splits; ++s) {
        const std::int64_t slot = slot_base + s;
        const float ms          = partial_m[slot];
        if (ms <= -CUDART_INF_F) { continue; }
        const float w = __expf(ms - m_max);
        l_sum         = fmaf(partial_l[slot], w, l_sum);
        acc           = fmaf(partial_acc[slot * HeadDim + d], w, acc);
    }
    float out_val = l_sum > 0.0f ? (acc / l_sum) : 0.0f;
    if constexpr (HeadDim == 256) {
        out_val = fwht256_cta_allwarps(out_val, s_fwht_slow, d, kFwht256NormScale);
    }
    if (gate != nullptr) {
        const float g = __bfloat162float(__ldg(gate + out_idx));
        out_val *= 1.0f / (1.0f + expf(-g));
    }
    out[out_idx] = __float2bfloat16(out_val);
}

// ============================================================================
// Compact-ID Prefill (`width > 16`, or when compact selection is active):
// Computes exact deduplicated union across `BrTok` tokens directly in SMEM via 4-bit warp-ballot
// radix sort, then shares KV loads across `GPack` query heads using `m16n8k16` FP16 MMA.
//
// `Br` = `BrTok * GPack` (48 for GPack=12, BrTok=4 -> reads K+V once per 4 tokens across ALL
// 12 query heads; 32 for GPack=8/4/2/1).
// Pairs of warps (`w_half = 0, 1`) handle each M-tile (`16` rows), computing `[0..15]` and
// `[16..31]` keys in `QK^T` and `[0..D/2)` and `[D/2..D)` dims in `P*V`.
// Keeps total SMEM <= 50,256 B @ HeadDim=256, Br=48 -> 2 CTAs / SM on RTX 5090 (101,376 B)!
// ============================================================================
// Zero-copy mask packing into top 4 bits of `s_union_blocks` when `BrTok <= 4` keeps SMEM <= 48.5 KB.
template <int HeadDim, int GPack, int BrTok, int MaxUnion>
constexpr int nvfp4_compact_prefill_smem_bytes() {
    using L                  = Nvfp4RawRowLayout<HeadDim>;
    constexpr int Br         = BrTok * GPack;
    constexpr int kWarps     = (Br / 16) * 2;
    constexpr int kBc        = 32;
    constexpr bool kPackTop4 = BrTok <= 4;
    constexpr bool kBigBmp   = !kPackTop4 && (HeadDim >= 256);
    constexpr int kBmpWords  = kBigBmp ? 8192 : 4096;
    constexpr int kUnionBytes =
        ((MaxUnion * static_cast<int>(sizeof(std::int32_t)) +
          (kPackTop4 ? 0 : ((MaxUnion + 15) & ~15))) +
         15) &
        ~15;
    constexpr int kSteadyTail =
        Br * HeadDim * 2 +                           // q_s
        2 * kBc * L::kCodeStride +                   // k_codes_s + v_codes_s
        2 * kBc * L::kScaleStride +                  // k_scales_s + v_scales_s
        Br * kBc * static_cast<int>(sizeof(float)) + // s_sp
        Br * static_cast<int>(sizeof(float)) +       // s_alpha / s_row_scale_log2 (shared)
        BrTok * 8 + 2 * kBc * 4 + 2 * kBc + 16 + 2 * kBc * 8 + 32;
    constexpr int kSortTail =
        (2 * MaxUnion + kWarps * 16 + kWarps + 8 + BrTok + 4) *
        static_cast<int>(sizeof(std::uint32_t));
    constexpr int kBitmapTail =
        (MaxUnion + kBmpWords + kWarps + 8 + BrTok + 4) *
        static_cast<int>(sizeof(std::uint32_t));
    constexpr int kPhase1Max    = kSortTail > kBitmapTail ? kSortTail : kBitmapTail;
    constexpr int kUnionAndWork = kUnionBytes + (kSteadyTail > kPhase1Max ? kSteadyTail : kPhase1Max);
    constexpr int kFwhtOutBytes =
        (HeadDim == 256) ? (Br * 260 * static_cast<int>(sizeof(float))) : 0;
    return kUnionAndWork > kFwhtOutBytes ? kUnionAndWork : kFwhtOutBytes;
}

template <int HeadDim, int GPack, int BrTok, int MaxUnion>
__global__ void __launch_bounds__((BrTok * GPack / 16) * 64)
    nvfp4_compact_prefill_kernel(const __nv_bfloat16* __restrict__ q,
                                 const std::int32_t* __restrict__ positions,
                                 const std::int32_t* __restrict__ valid_columns,
                                 const std::int32_t* __restrict__ table_rows,
                                 const std::int32_t* __restrict__ block_tables,
                                 std::int32_t table_stride,
                                 const std::uint8_t* __restrict__ k_codes,
                                 const std::uint8_t* __restrict__ v_codes,
                                 const std::uint8_t* __restrict__ k_scales,
                                 const std::uint8_t* __restrict__ v_scales,
                                 const std::int32_t* __restrict__ selected_blocks,
                                 const std::int32_t* __restrict__ selected_counts,
                                 std::int32_t selected_stride, int q_heads, int kv_heads,
                                 int width, int batch, int block_size, int sliding_window,
                                 float scale, GqaBlockMask selection, __nv_bfloat16* __restrict__ out) {
    constexpr int Br               = BrTok * GPack;
    constexpr bool kPackTop4       = BrTok <= 4;
    static_assert(Br == 96 || Br == 64 || Br == 48 || Br == 32 || Br == 16);
    static_assert(BrTok <= 8);
    constexpr int kMTiles          = Br / 16;
    constexpr int kWarps           = kMTiles * 2;
    constexpr int kThreads         = kWarps * 32;
    constexpr int kBc              = 32;
    constexpr int kPVKs            = kBc / 16; // 2
    constexpr int kDGroups         = HeadDim / 16;
    constexpr int kPVGroupsPerWarp = kDGroups / 2;
    constexpr int kPVNtWarp        = kPVGroupsPerWarp * 2;
    constexpr int kRowsPerWarpSm   = Br / kWarps; // 8 for Br=96/48/32/16!
    constexpr bool kBigBmp         = !kPackTop4 && (HeadDim >= 256);
    constexpr int kBmpWords        = kBigBmp ? 8192 : 4096;
    constexpr int kWinBlocks       = (kPackTop4 || kBigBmp) ? 32768 : 16384; // 8192 or 4096 words
    using L                        = Nvfp4RawRowLayout<HeadDim>;

    const int t_block   = static_cast<int>(blockIdx.x);
    const int head_pack = static_cast<int>(blockIdx.y);
    const int b         = static_cast<int>(blockIdx.z);
    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;

    const int packs_per_kv = (q_heads / kv_heads) / GPack;
    const int kv_head      = head_pack / packs_per_kv;
    const int head0        = head_pack * GPack;
    const int t0           = t_block * BrTok;
    const int valid_tokens =
        valid_columns != nullptr ? min(width, max(0, valid_columns[b])) : width;
    if (t0 >= width) { return; }

    const auto zero_tail = [&](int tok_begin, int tok_end) {
        if (tok_begin >= tok_end) { return; }
        const int4 zero_vec    = make_int4(0, 0, 0, 0);
        constexpr int kVecRow  = HeadDim / 8;
        const int total_chunks = (tok_end - tok_begin) * GPack * kVecRow;
        for (int idx = tid; idx < total_chunks; idx += kThreads) {
            const int r   = idx / kVecRow;
            const int d   = (idx % kVecRow) * 8;
            const int lt  = r / GPack;
            const int lh  = r % GPack;
            const std::int64_t off =
                ((static_cast<std::int64_t>(b) * width + (tok_begin + lt)) * q_heads +
                 (head0 + lh)) *
                    HeadDim +
                d;
            store_vec(out + off, zero_vec);
        }
    };

    if (t0 >= valid_tokens) {
        zero_tail(t0, min(t0 + BrTok, width));
        return;
    }

    const int tile_tok = min(BrTok, valid_tokens - t0);

    // Pinned union prefix at [0 .. kUnionBytes) NEVER overlaps `work_smem` above it.
    extern __shared__ __align__(16) unsigned char prefill_smem[];
    std::int32_t* s_union_blocks = reinterpret_cast<std::int32_t*>(prefill_smem);
    std::uint8_t* s_union_masks =
        kPackTop4 ? nullptr : reinterpret_cast<std::uint8_t*>(s_union_blocks + MaxUnion);
    constexpr int kUnionBytes =
        ((MaxUnion * static_cast<int>(sizeof(std::int32_t)) +
          (kPackTop4 ? 0 : ((MaxUnion + 15) & ~15))) +
         15) &
        ~15;
    unsigned char* work_smem = prefill_smem + kUnionBytes;

    // Phase 1 scratch inside `work_smem` (freed once `s_union_blocks`/`s_union_masks` is ready):
    std::uint32_t* sort_buf0  = reinterpret_cast<std::uint32_t*>(work_smem);
    std::uint32_t* sort_buf1  = sort_buf0 + MaxUnion;
    std::int32_t* s_warp_hist = reinterpret_cast<std::int32_t*>(sort_buf1 + MaxUnion);
    std::int32_t* s_scan      = s_warp_hist + kWarps * 16;
    std::uint32_t* s_bmp      = sort_buf0 + MaxUnion;
    std::int32_t* s_bmp_scan  = reinterpret_cast<std::int32_t*>(s_bmp + kBmpWords);
    __shared__ std::int32_t s_sort_offs[BrTok + 2];
    __shared__ unsigned long long s_win_mask;
    __shared__ int s_max_blk;
    __shared__ int s_oob;

    if (tid == 0) {
        int total      = 0;
        s_sort_offs[0] = 0;
        s_win_mask     = 0ULL;
        s_max_blk      = 0;
        s_oob          = 0;
        for (int lt = 0; lt < tile_tok; ++lt) {
            const int g_row = b * width + (t0 + lt);
            const int q_abs = positions[g_row];
            const int c     = (q_abs >= 0) ? min(selected_stride, max(0, selected_counts[g_row])) : 0;
            total += c;
            s_sort_offs[lt + 1] = total;
        }
    }
    __syncthreads();

    const int total_items = s_sort_offs[tile_tok];
    if (total_items <= 0) {
        zero_tail(t0, min(t0 + BrTok, width));
        return;
    }

    unsigned long long my_win = 0ULL;
    int my_max                = 0;
    int my_oob                = 0;
    for (int lt = 0; lt < tile_tok; ++lt) {
        const int g_row = b * width + (t0 + lt);
        const int off   = s_sort_offs[lt];
        const int c     = s_sort_offs[lt + 1] - off;
        const std::int32_t* src_row =
            selected_blocks + static_cast<std::int64_t>(g_row) * selected_stride;
        for (int i = tid; i < c; i += kThreads) {
            const int blk = __ldg(src_row + i);
            if (blk < 0 || blk >= 64 * kWinBlocks) {
                my_oob = 1;
            } else {
                my_win |= (1ULL << (blk / kWinBlocks));
            }
            if (blk > my_max) { my_max = blk; }
            sort_buf0[off + i] =
                (static_cast<std::uint32_t>(blk) << 3) | static_cast<std::uint32_t>(lt);
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        my_win |= __shfl_xor_sync(0xFFFFFFFFU, my_win, o);
        my_max = max(my_max, __shfl_xor_sync(0xFFFFFFFFU, my_max, o));
        my_oob |= __shfl_xor_sync(0xFFFFFFFFU, my_oob, o);
    }
    if ((tid & 31) == 0) {
        if (my_win != 0ULL) { atomicOr(&s_win_mask, my_win); }
        if (my_max > 0) { atomicMax(&s_max_blk, my_max); }
        if (my_oob != 0) { atomicOr(&s_oob, 1); }
    }
    __syncthreads();

    const int max_blk         = s_max_blk;
    const int max_key         = (max_blk << 3) | max(0, tile_tok - 1);
    const std::uint64_t wmask = static_cast<std::uint64_t>(s_win_mask);
    constexpr int kMaxBmpWins = (kWinBlocks == 32768) ? 8 : 6;
    const int u_total =
        (s_oob == 0 && nvfp4_popc_u64(wmask) <= kMaxBmpWins)
            ? nvfp4_bitmap_union_smem<kThreads, 3, std::uint8_t, kPackTop4, kWinBlocks>(
                  sort_buf0, s_bmp, s_bmp_scan, total_items, max_blk, wmask, s_union_blocks,
                  s_union_masks)
            : nvfp4_radix_union_smem<kThreads, 3, std::uint8_t, kPackTop4>(
                  sort_buf0, sort_buf1, s_warp_hist, s_scan, total_items, max_key, s_union_blocks,
                  s_union_masks);
    const int n_keys = u_total * block_size;
    __syncthreads();

    // Phase 2 steady-state layout inside `work_smem` (guaranteed disjoint from Phase 1 after sync).
    __half* q_s              = reinterpret_cast<__half*>(work_smem);
    std::uint8_t* k_codes_s  = work_smem + Br * HeadDim * 2;
    std::uint8_t* v_codes_s  = k_codes_s + kBc * L::kCodeStride;
    std::uint8_t* k_scales_s = v_codes_s + kBc * L::kCodeStride;
    std::uint8_t* v_scales_s = k_scales_s + kBc * L::kScaleStride;
    float* s_sp              = reinterpret_cast<float*>(v_scales_s + kBc * L::kScaleStride);
    float* s_alpha           = s_sp + Br * kBc; // holds `row_scale_log2` until latched below
    std::int32_t* s_q_first  = reinterpret_cast<std::int32_t*>(s_alpha + Br);
    std::int32_t* s_q_last   = s_q_first + BrTok;
    std::int32_t* s_key_pos  = s_q_last + BrTok;
    std::uint8_t* s_key_msk  = reinterpret_cast<std::uint8_t*>(s_key_pos + 2 * kBc);
    std::int64_t* s_cell     = reinterpret_cast<std::int64_t*>(
        ((reinterpret_cast<std::uintptr_t>(s_key_msk + 2 * kBc) + 7U) & ~std::uintptr_t{7}));

    if (tid < BrTok) {
        if (tid < tile_tok) {
            const int q_abs = positions[b * width + (t0 + tid)];
            s_q_first[tid]  = (q_abs >= 0 && sliding_window > 0) ? max(0, q_abs + 1 - sliding_window) : 0;
            s_q_last[tid]   = q_abs >= 0 ? selection.last_key(q_abs) : -1;
        } else {
            s_q_first[tid] = INT_MAX;
            s_q_last[tid]  = -1;
        }
    }

    const int active_rows = tile_tok * GPack;
    if constexpr (HeadDim == 256) {
        nvfp4_stage_q_normalized_half_fwht256<Br, kThreads>(
            q, width, q_heads, head0, GPack, valid_tokens, b, t0, 0, active_rows, scale, q_s,
            s_alpha, tid);
    } else {
        nvfp4_stage_q_normalized_half<Br, HeadDim, kThreads>(
            q, width, q_heads, head0, GPack, valid_tokens, b, t0, 0, active_rows, scale, q_s,
            s_alpha, tid);
    }

    const int table_row = table_rows != nullptr ? table_rows[b] : 0;
    const std::int32_t* block_table =
        block_tables + static_cast<std::int64_t>(table_row) * table_stride;

    const auto fill_tile_keys = [&](int k_off, int buf) {
        const int tk           = min(kBc, n_keys - k_off);
        std::int32_t* b_pos    = s_key_pos + buf * kBc;
        std::uint8_t* b_msk    = s_key_msk + buf * kBc;
        std::int64_t* b_cell   = s_cell + buf * kBc;
        if (tid < kBc) {
            if (tid < tk) {
                const int gk              = k_off + tid;
                const int uid             = gk / block_size;
                const std::uint32_t raw_u = static_cast<std::uint32_t>(s_union_blocks[uid]);
                const int blk_id          = kPackTop4 ? static_cast<int>(raw_u & 0x0FFFFFFFU)
                                                      : static_cast<int>(raw_u);
                const std::uint8_t mk     = kPackTop4 ? static_cast<std::uint8_t>(raw_u >> 28)
                                                      : s_union_masks[uid];
                const int abs_pos         = blk_id * block_size + (gk % block_size);
                const int page            = paged_kv_physical_page(block_table, abs_pos);
                b_pos[tid]                = abs_pos;
                b_msk[tid]                = mk;
                b_cell[tid] =
                    (static_cast<std::int64_t>(page) * kv_heads + kv_head) * kPagedKVPageSize +
                    (abs_pos & kPagedKVPageMask);
            } else {
                b_pos[tid]  = -1;
                b_msk[tid]  = 0U;
                b_cell[tid] = -1;
            }
        }
    };

    fill_tile_keys(0, 0);
    __syncthreads();

    nvfp4_stage_kv_raw_tile<HeadDim, kBc, kThreads>(k_codes_s, k_scales_s, v_codes_s, v_scales_s,
                                                    k_codes, k_scales, v_codes, v_scales, s_cell,
                                                    tid, true, false);
    cp_commit();
    nvfp4_stage_kv_raw_tile<HeadDim, kBc, kThreads>(k_codes_s, k_scales_s, v_codes_s, v_scales_s,
                                                    k_codes, k_scales, v_codes, v_scales, s_cell,
                                                    tid, false, true);
    cp_commit();

    const int m_tile    = warp >> 1;
    const int w_half    = warp & 1;
    const int gid       = lane >> 2;
    const int lid       = lane & 3;
    const int a_mat     = lane >> 3;
    const int a_rin     = lane & 7;
    const int a_rowoff  = a_rin + ((a_mat & 1) << 3);
    const int warp_row0 = m_tile * 16;

    const unsigned q_lane_base =
        smem_addr(q_s) +
        static_cast<unsigned>(warp_row0 + a_rowoff) * static_cast<unsigned>(HeadDim * 2);
    const unsigned q_as = static_cast<unsigned>((a_mat >> 1) << 4);
    const unsigned q_r  = static_cast<unsigned>(a_rin << 4);

    const int lr0    = warp_row0 + gid;
    const int lr1    = lr0 + 8;
    const int lt0    = lr0 / GPack;
    const int lt1    = lr1 / GPack;
    const int qf0    = lt0 < tile_tok ? s_q_first[lt0] : INT_MAX;
    const int ql0    = lt0 < tile_tok ? s_q_last[lt0] : -1;
    const int qf1    = lt1 < tile_tok ? s_q_first[lt1] : INT_MAX;
    const int ql1    = lt1 < tile_tok ? s_q_last[lt1] : -1;
    const float qsc0 = lr0 < active_rows ? s_alpha[lr0] : 0.0f;
    const float qsc1 = lr1 < active_rows ? s_alpha[lr1] : 0.0f;
    __syncthreads(); // ensure `s_alpha` is latched before softmax overwrites it

    // Softmax registers owned by this warp across `[warp * kRowsPerWarpSm .. +kRowsPerWarpSm)`.
    float my_m[kRowsPerWarpSm];
    float my_l[kRowsPerWarpSm];
#pragma unroll
    for (int i = 0; i < kRowsPerWarpSm; ++i) {
        my_m[i] = -CUDART_INF_F;
        my_l[i] = 0.0f;
    }

    float acc[kPVNtWarp][4];
#pragma unroll
    for (int nt = 0; nt < kPVNtWarp; ++nt) {
        acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
    }

    __half* s_p_half = reinterpret_cast<__half*>(s_sp);

    for (int k_off = 0, iter = 0; k_off < n_keys; k_off += kBc, ++iter) {
        const int tk                 = min(kBc, n_keys - k_off);
        const int buf                = iter & 1;
        const int nxt                = buf ^ 1;
        const int next_off           = k_off + kBc;
        const std::int32_t* cur_pos  = s_key_pos + buf * kBc;
        const std::uint8_t* cur_msk  = s_key_msk + buf * kBc;
        const std::int64_t* nxt_cell = s_cell + nxt * kBc;
        cp_wait<1>();
        __syncthreads();

        float score[2][4];
        if (w_half == 0) {
            nvfp4_warp_qk_f16<HeadDim, 2, 0>(q_lane_base, q_as, q_r, k_codes_s, k_scales_s, lane,
                                             score);
        } else {
            nvfp4_warp_qk_f16<HeadDim, 2, 2>(q_lane_base, q_as, q_r, k_codes_s, k_scales_s, lane,
                                             score);
        }

#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int c0            = (w_half * 2 + nt) * 8 + 2 * lid;
            const int c1            = c0 + 1;
            const int p0            = cur_pos[c0];
            const int p1            = cur_pos[c1];
            const std::uint8_t km0  = cur_msk[c0];
            const std::uint8_t km1  = cur_msk[c1];
            const bool v00 = (c0 < tk) && (lt0 < tile_tok) && (((km0 >> lt0) & 1U) != 0U) &&
                             p0 >= qf0 && p0 <= ql0;
            const bool v01 = (c1 < tk) && (lt0 < tile_tok) && (((km1 >> lt0) & 1U) != 0U) &&
                             p1 >= qf0 && p1 <= ql0;
            const bool v10 = (c0 < tk) && (lt1 < tile_tok) && (((km0 >> lt1) & 1U) != 0U) &&
                             p0 >= qf1 && p0 <= ql1;
            const bool v11 = (c1 < tk) && (lt1 < tile_tok) && (((km1 >> lt1) & 1U) != 0U) &&
                             p1 >= qf1 && p1 <= ql1;
            s_sp[lr0 * kBc + c0] = v00 ? (score[nt][0] * qsc0) : -CUDART_INF_F;
            s_sp[lr0 * kBc + c1] = v01 ? (score[nt][1] * qsc0) : -CUDART_INF_F;
            s_sp[lr1 * kBc + c0] = v10 ? (score[nt][2] * qsc1) : -CUDART_INF_F;
            s_sp[lr1 * kBc + c1] = v11 ? (score[nt][3] * qsc1) : -CUDART_INF_F;
        }
        __syncthreads();

        // Keep `p_regs` in registers across __syncthreads() so writing `__half` P never aliases `s_sp`.
        float p_regs[kRowsPerWarpSm];
#pragma unroll
        for (int i = 0; i < kRowsPerWarpSm; ++i) {
            const int r       = warp * kRowsPerWarpSm + i;
            const float s_val = (lane < tk && r < active_rows) ? s_sp[r * kBc + lane] : -CUDART_INF_F;
            const float bm    = warp_max(s_val, 0xFFFFFFFFU);
            const float m_old = my_m[i];
            const float m_new = fmaxf(m_old, bm);
            const float alpha = (m_old == -CUDART_INF_F || m_old == m_new)
                                    ? (m_old == m_new ? 1.0f : 0.0f)
                                    : exp2_approx(m_old - m_new);
            const float p_val =
                (s_val > -CUDART_INF_F && m_new > -CUDART_INF_F) ? exp2_approx(s_val - m_new) : 0.0f;
            const float l_tile = warp_sum(p_val, 0xFFFFFFFFU);
            my_m[i]            = m_new;
            my_l[i]            = my_l[i] * alpha + l_tile;
            p_regs[i]          = p_val;
            if (lane == 0) { s_alpha[r] = alpha; }
        }
        __syncthreads();

#pragma unroll
        for (int i = 0; i < kRowsPerWarpSm; ++i) {
            const int r              = warp * kRowsPerWarpSm + i;
            s_p_half[r * kBc + lane] = __float2half_rn(p_regs[i]);
        }

        if (next_off < n_keys) { fill_tile_keys(next_off, nxt); }

        cp_wait<0>();
        __syncthreads();

        if (next_off < n_keys) {
            nvfp4_stage_kv_raw_tile<HeadDim, kBc, kThreads>(k_codes_s, k_scales_s, v_codes_s,
                                                            v_scales_s, k_codes, k_scales, v_codes,
                                                            v_scales, nxt_cell, tid, true, false);
            cp_commit();
        }

        const float alpha0 = s_alpha[lr0];
        const float alpha1 = s_alpha[lr1];
        if (__any_sync(0xFFFFFFFFU, alpha0 != 1.0f || alpha1 != 1.0f)) {
#pragma unroll
            for (int n = 0; n < kPVNtWarp; ++n) {
                acc[n][0] *= alpha0;
                acc[n][1] *= alpha0;
                acc[n][2] *= alpha1;
                acc[n][3] *= alpha1;
            }
        }

        unsigned pa[kPVKs][4];
#pragma unroll
        for (int ks = 0; ks < kPVKs; ++ks) {
            const int c0      = ks * 16 + 2 * lid;
            const int c1      = c0 + 8;
            const __half2 p00 = *reinterpret_cast<const __half2*>(&s_p_half[lr0 * kBc + c0]);
            const __half2 p10 = *reinterpret_cast<const __half2*>(&s_p_half[lr1 * kBc + c0]);
            const __half2 p01 = *reinterpret_cast<const __half2*>(&s_p_half[lr0 * kBc + c1]);
            const __half2 p11 = *reinterpret_cast<const __half2*>(&s_p_half[lr1 * kBc + c1]);
            pa[ks][0]         = *reinterpret_cast<const unsigned*>(&p00);
            pa[ks][1]         = *reinterpret_cast<const unsigned*>(&p10);
            pa[ks][2]         = *reinterpret_cast<const unsigned*>(&p01);
            pa[ks][3]         = *reinterpret_cast<const unsigned*>(&p11);
        }

        if (w_half == 0) {
            nvfp4_warp_pv_f16<HeadDim, 0, kPVGroupsPerWarp, kPVKs, 0>(pa, v_codes_s, v_scales_s,
                                                                      lane, acc);
        } else {
            nvfp4_warp_pv_f16<HeadDim, kPVGroupsPerWarp, kPVGroupsPerWarp, kPVKs, 0>(
                pa, v_codes_s, v_scales_s, lane, acc);
        }
        __syncthreads();

        if (next_off < n_keys) {
            nvfp4_stage_kv_raw_tile<HeadDim, kBc, kThreads>(k_codes_s, k_scales_s, v_codes_s,
                                                            v_scales_s, k_codes, k_scales, v_codes,
                                                            v_scales, nxt_cell, tid, false, true);
            cp_commit();
        }
    }

    // Write `inv_l` into `s_alpha[r]` via owning softmax warps.
#pragma unroll
    for (int i = 0; i < kRowsPerWarpSm; ++i) {
        if (lane == 0) {
            const int r  = warp * kRowsPerWarpSm + i;
            const float lv = my_l[i];
            s_alpha[r]     = lv > 0.0f ? (1.0f / lv) : 0.0f;
        }
    }
    __syncthreads();

    const float inv_l0 = s_alpha[lr0];
    const float inv_l1 = s_alpha[lr1];
    const int d_off    = w_half * (HeadDim / 2);
    const int lh0      = lr0 % GPack;
    const int lh1      = lr1 % GPack;
    if constexpr (HeadDim == 256) {
        __syncthreads();
        constexpr int kOStride = 260;
        float* o_smem          = reinterpret_cast<float*>(prefill_smem);
#pragma unroll
        for (int n = 0; n < kPVNtWarp; ++n) {
            const int d0 = d_off + n * 8 + 2 * lid;
            if (lt0 < tile_tok) {
                *reinterpret_cast<float2*>(&o_smem[lr0 * kOStride + d0]) =
                    make_float2(acc[n][0] * inv_l0, acc[n][1] * inv_l0);
            }
            if (lt1 < tile_tok) {
                *reinterpret_cast<float2*>(&o_smem[lr1 * kOStride + d0]) =
                    make_float2(acc[n][2] * inv_l1, acc[n][3] * inv_l1);
            }
        }
        __syncthreads();
        for (int r = warp; r < active_rows; r += kWarps) {
            float reg[8];
            *reinterpret_cast<float4*>(&reg[0]) =
                *reinterpret_cast<const float4*>(&o_smem[r * kOStride + lane * 8]);
            *reinterpret_cast<float4*>(&reg[4]) =
                *reinterpret_cast<const float4*>(&o_smem[r * kOStride + lane * 8 + 4]);
            sinfer::ops::fwht256_contig8(reg, lane);
            unsigned packed[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                packed[j] = pack_bf16x2(reg[2 * j], reg[2 * j + 1]);
            }
            const int lt = r / GPack;
            const int lh = r % GPack;
            const std::int64_t out_off =
                ((static_cast<std::int64_t>(b) * width + (t0 + lt)) * q_heads + (head0 + lh)) *
                    HeadDim +
                lane * 8;
            store_vec(out + out_off, *reinterpret_cast<const uint4*>(packed));
        }
    } else {
#pragma unroll
        for (int n = 0; n < kPVNtWarp; ++n) {
            const int d0 = d_off + n * 8 + 2 * lid;
            if (lt0 < tile_tok) {
                const std::int64_t out_off =
                    ((static_cast<std::int64_t>(b) * width + (t0 + lt0)) * q_heads +
                     (head0 + lh0)) *
                        HeadDim +
                    d0;
                *reinterpret_cast<unsigned*>(out + out_off) =
                    pack_bf16x2(acc[n][0] * inv_l0, acc[n][1] * inv_l0);
            }
            if (lt1 < tile_tok) {
                const std::int64_t out_off =
                    ((static_cast<std::int64_t>(b) * width + (t0 + lt1)) * q_heads +
                     (head0 + lh1)) *
                        HeadDim +
                    d0;
                *reinterpret_cast<unsigned*>(out + out_off) =
                    pack_bf16x2(acc[n][2] * inv_l1, acc[n][3] * inv_l1);
            }
        }
    }
    zero_tail(t0 + tile_tok, min(t0 + BrTok, width));
}

// ============================================================================
// 1-Token Lock-Free Warp-Split Compact Prefill (G <= 16, adapted from Basalt MIT v3).
// Eliminates multi-token bitmap union bloat (~3-4x fewer KV loads & MMAs at 131K-1M),
// runs 4 independent warps/CTA with zero loop barriers, and fits 3 CTAs/SM (~27 KB SMEM).
// ============================================================================
template <int HeadDim, int MaxG = 16>
constexpr int nvfp4_compact_prefill_warp_smem_bytes() {
    using L                = Nvfp4RawRowLayout<HeadDim>;
    constexpr int kWarps   = 4;
    constexpr int kTile    = 16;
    constexpr int kStageKV = kTile * L::kCodeStride + kTile * L::kScaleStride;
    constexpr int kStageB  = kWarps * 2 * kStageKV;
    constexpr int kPasses  = 4;
    constexpr int kPD      = HeadDim / kPasses;
    constexpr int kOStride = kPD + 4;
    constexpr int kMergeB  = kWarps * MaxG * kOStride * static_cast<int>(sizeof(float));
    constexpr int kBodyB   = kStageB > kMergeB ? kStageB : kMergeB;
    return 16 * HeadDim * 2 + kBodyB + 16 * 4 + kWarps * 16 * 4 + kWarps * 16 * 4 +
           kWarps * kTile * 8 + 128;
}

template <int HeadDim>
__global__ void __launch_bounds__(128, 2)
    nvfp4_compact_prefill_warp_kernel(const __nv_bfloat16* __restrict__ q,
                                      const std::int32_t* __restrict__ positions,
                                      const std::int32_t* __restrict__ valid_columns,
                                      const std::int32_t* __restrict__ table_rows,
                                      const std::int32_t* __restrict__ block_tables,
                                      std::int32_t table_stride,
                                      const std::uint8_t* __restrict__ k_codes,
                                      const std::uint8_t* __restrict__ v_codes,
                                      const std::uint8_t* __restrict__ k_scales,
                                      const std::uint8_t* __restrict__ v_scales,
                                      const std::int32_t* __restrict__ selected_blocks,
                                      const std::int32_t* __restrict__ selected_counts,
                                      std::int32_t selected_stride, int q_heads, int kv_heads,
                                      int width, int t_offset, int batch, int block_size,
                                      int sliding_window, float scale, GqaBlockMask selection,
                                      __nv_bfloat16* __restrict__ out) {
    using L                = Nvfp4RawRowLayout<HeadDim>;
    constexpr int kWarps   = 4;
    constexpr int kThreads = 128;
    constexpr int kTile    = 16;
    constexpr int kMaxG    = 16;
    constexpr int kStageKV = kTile * L::kCodeStride + kTile * L::kScaleStride;
    constexpr int kStageB  = kWarps * 2 * kStageKV;
    constexpr int kPasses  = 4;
    constexpr int kPD      = HeadDim / kPasses;
    constexpr int kOStride = kPD + 4;
    constexpr int kMergeB  = kWarps * kMaxG * kOStride * static_cast<int>(sizeof(float));
    constexpr int kBodyB   = kStageB > kMergeB ? kStageB : kMergeB;

    const int t       = t_offset + static_cast<int>(blockIdx.x);
    const int kv_head = static_cast<int>(blockIdx.y);
    const int b       = static_cast<int>(blockIdx.z);
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int G       = q_heads / kv_heads;
    const int head0   = kv_head * G;
    if (b >= batch || t >= width || G > kMaxG) { return; }

    const int valid_w = valid_columns != nullptr ? min(width, max(0, valid_columns[b])) : width;
    const int q_abs   = (t < valid_w) ? positions[static_cast<std::int64_t>(b) * width + t] : -1;
    const int sel_cnt = q_abs >= 0
                            ? min(selected_stride,
                                  max(0, selected_counts[static_cast<std::int64_t>(b) * width + t]))
                            : 0;
    const int n_keys = sel_cnt * block_size;
    if (t >= valid_w || q_abs < 0 || n_keys <= 0) {
        for (int i = tid; i < G * HeadDim; i += kThreads) {
            const int lh = i / HeadDim;
            const int d  = i - lh * HeadDim;
            const std::int64_t out_off =
                ((static_cast<std::int64_t>(b) * width + t) * q_heads + (head0 + lh)) * HeadDim + d;
            out[out_off] = __float2bfloat16(0.0f);
        }
        return;
    }

    extern __shared__ __align__(16) unsigned char warp_smem[];
    __half* q_s              = reinterpret_cast<__half*>(warp_smem);
    unsigned char* stage_raw = warp_smem + 16 * HeadDim * 2;
    float* s_row_scale_log2  = reinterpret_cast<float*>(stage_raw + kBodyB);
    float* s_mw              = s_row_scale_log2 + 16;
    float* s_lw              = s_mw + kWarps * 16;
    std::int64_t* s_wcell = reinterpret_cast<std::int64_t*>(
        ((reinterpret_cast<std::uintptr_t>(s_lw + kWarps * 16) + 7U) & ~std::uintptr_t{7}));

    if constexpr (HeadDim == 256) {
        nvfp4_stage_q_normalized_half_fwht256<16, kThreads>(
            q, width, q_heads, head0, G, 1, b, t, 0, G, scale, q_s, s_row_scale_log2, tid);
    } else {
        nvfp4_stage_q_normalized_half<16, HeadDim, kThreads>(
            q, width, q_heads, head0, G, 1, b, t, 0, G, scale, q_s, s_row_scale_log2, tid);
    }
    __syncthreads();

    const int table_row = table_rows != nullptr ? table_rows[b] : 0;
    const std::int32_t* block_table =
        block_tables + static_cast<std::int64_t>(table_row) * table_stride;
    const std::int32_t* sel_row =
        selected_blocks +
        (static_cast<std::int64_t>(b) * width + t) * static_cast<std::int64_t>(selected_stride);
    const bool has_tree = selection.has_tree_mask();
    const int tree_base =
        has_tree
            ? (selection.tree_base_pos >= 0 ? selection.tree_base_pos
                                            : positions[static_cast<std::int64_t>(b) * width])
            : 0;
    const int q_log =
        (has_tree && selection.tree_depths != nullptr && tree_base >= 0)
            ? (tree_base +
               static_cast<int>(selection.tree_depths[static_cast<std::int64_t>(b) * width + t]))
            : q_abs;
    const int first_key = sliding_window > 0 ? max(0, q_log + 1 - sliding_window) : 0;
    const int last_key  = selection.last_key(q_abs);
    const std::uint32_t q_tree_mask =
        has_tree ? selection.tree_ancestor_mask[static_cast<std::int64_t>(b) * width + t] : 0xFFFFFFFFU;

    const int gid      = lane >> 2;
    const int lid      = lane & 3;
    const int a_mat    = lane >> 3;
    const int a_rin    = lane & 7;
    const int a_rowoff = a_rin + ((a_mat & 1) << 3);

    const unsigned q_lane_base =
        smem_addr(q_s) + static_cast<unsigned>(a_rowoff) * static_cast<unsigned>(HeadDim * 2);
    const unsigned q_as = static_cast<unsigned>((a_mat >> 1) << 4);
    const unsigned q_r  = static_cast<unsigned>(a_rin << 4);

    const int lr0    = gid;
    const int lr1    = gid + 8;
    const float qsc0 = lr0 < G ? s_row_scale_log2[lr0] : 0.0f;
    const float qsc1 = lr1 < G ? s_row_scale_log2[lr1] : 0.0f;

    float acc[HeadDim / 8][4];
#pragma unroll
    for (int nt = 0; nt < HeadDim / 8; ++nt) {
        acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
    }
    float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F, l0 = 0.0f, l1 = 0.0f;

    const int n_tiles         = (n_keys + kTile - 1) / kTile;
    const int my_tiles        = warp < n_tiles ? (n_tiles - warp + kWarps - 1) / kWarps : 0;
    unsigned char* w_stg      = stage_raw + warp * (2 * kStageKV);
    std::uint8_t* w_k_codes   = w_stg;
    std::uint8_t* w_k_scales  = w_k_codes + kTile * L::kCodeStride;
    std::uint8_t* w_v_codes   = w_stg + kStageKV;
    std::uint8_t* w_v_scales  = w_v_codes + kTile * L::kCodeStride;
    std::int64_t* w_cell      = s_wcell + warp * kTile;

    auto load_tile_meta = [&](int tile_idx, std::int64_t& out_cell, bool& out_valid) {
        out_cell  = -1;
        out_valid = false;
        if (tile_idx < n_tiles && lane < kTile) {
            const int gk = tile_idx * kTile + lane;
            if (gk < n_keys) {
                const int blk_id  = __ldg(sel_row + (gk / block_size));
                const int abs_pos = blk_id * block_size + (gk % block_size);
                if (blk_id >= 0 && abs_pos >= first_key && abs_pos <= last_key &&
                    selection.tree_allows(abs_pos, tree_base, valid_w, q_tree_mask)) {
                    const int page = paged_kv_physical_page(block_table, abs_pos);
                    out_cell = (static_cast<std::int64_t>(page) * kv_heads + kv_head) *
                                   kPagedKVPageSize +
                               (abs_pos & kPagedKVPageMask);
                    out_valid = true;
                }
            }
        }
    };

    std::int64_t cur_cell = -1, nxt_cell = -1;
    bool cur_valid = false, nxt_valid = false;
    if (my_tiles > 0) {
        load_tile_meta(warp, cur_cell, cur_valid);
        if (my_tiles > 1) { load_tile_meta(warp + kWarps, nxt_cell, nxt_valid); }
        if (lane < kTile) { w_cell[lane] = cur_cell; }
        __syncwarp();
        nvfp4_stage_kv_raw_tile<HeadDim, kTile, 32>(w_k_codes, w_k_scales, nullptr, nullptr, k_codes,
                                                    k_scales, v_codes, v_scales, w_cell, lane, true,
                                                    false);
        cp_commit();
        nvfp4_stage_kv_raw_tile<HeadDim, kTile, 32>(nullptr, nullptr, w_v_codes, w_v_scales, k_codes,
                                                    k_scales, v_codes, v_scales, w_cell, lane,
                                                    false, true);
        cp_commit();
    }

    for (int j = 0; j < my_tiles; ++j) {
        const bool has_next = (j + 1) < my_tiles;
        cp_wait<1>();
        __syncwarp();

        float score[2][4];
        nvfp4_warp_qk_f16<HeadDim, 2, 0>(q_lane_base, q_as, q_r, w_k_codes, w_k_scales, lane,
                                         score);
        const unsigned vmask = __ballot_sync(0xFFFFFFFFU, cur_valid);
        __syncwarp();

        if (has_next) {
            if (lane < kTile) { w_cell[lane] = nxt_cell; }
            __syncwarp();
            nvfp4_stage_kv_raw_tile<HeadDim, kTile, 32>(w_k_codes, w_k_scales, nullptr, nullptr,
                                                        k_codes, k_scales, v_codes, v_scales,
                                                        w_cell, lane, true, false);
            cp_commit();
        }

        float bm0 = -CUDART_INF_F, bm1 = -CUDART_INF_F;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int c0  = nt * 8 + 2 * lid;
            const int c1  = c0 + 1;
            const bool k0 = ((vmask >> c0) & 1U) != 0U;
            const bool k1 = ((vmask >> c1) & 1U) != 0U;
            score[nt][0]  = (k0 && lr0 < G) ? (score[nt][0] * qsc0) : -CUDART_INF_F;
            score[nt][1]  = (k1 && lr0 < G) ? (score[nt][1] * qsc0) : -CUDART_INF_F;
            score[nt][2]  = (k0 && lr1 < G) ? (score[nt][2] * qsc1) : -CUDART_INF_F;
            score[nt][3]  = (k1 && lr1 < G) ? (score[nt][3] * qsc1) : -CUDART_INF_F;
            bm0           = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
            bm1           = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
        }
        bm0 = warp_max<4>(bm0, 0xFFFFFFFFU);
        bm1 = warp_max<4>(bm1, 0xFFFFFFFFU);

        const float nm0    = fmaxf(m0, bm0);
        const float nm1    = fmaxf(m1, bm1);
        const float alpha0 = (m0 == -CUDART_INF_F || m0 == nm0) ? (m0 == nm0 ? 1.0f : 0.0f)
                                                               : exp2_approx(m0 - nm0);
        const float alpha1 = (m1 == -CUDART_INF_F || m1 == nm1) ? (m1 == nm1 ? 1.0f : 0.0f)
                                                               : exp2_approx(m1 - nm1);
        m0                 = nm0;
        m1                 = nm1;

        float pr[2][4];
        float bl0 = 0.0f, bl1 = 0.0f;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            pr[nt][0] = (score[nt][0] > -CUDART_INF_F && nm0 > -CUDART_INF_F)
                            ? exp2_approx(score[nt][0] - nm0)
                            : 0.0f;
            pr[nt][1] = (score[nt][1] > -CUDART_INF_F && nm0 > -CUDART_INF_F)
                            ? exp2_approx(score[nt][1] - nm0)
                            : 0.0f;
            pr[nt][2] = (score[nt][2] > -CUDART_INF_F && nm1 > -CUDART_INF_F)
                            ? exp2_approx(score[nt][2] - nm1)
                            : 0.0f;
            pr[nt][3] = (score[nt][3] > -CUDART_INF_F && nm1 > -CUDART_INF_F)
                            ? exp2_approx(score[nt][3] - nm1)
                            : 0.0f;
            bl0 += pr[nt][0] + pr[nt][1];
            bl1 += pr[nt][2] + pr[nt][3];
        }
        l0 = fmaf(l0, alpha0, bl0);
        l1 = fmaf(l1, alpha1, bl1);

        if (!__all_sync(0xFFFFFFFFU, alpha0 == 1.0f && alpha1 == 1.0f)) {
#pragma unroll
            for (int nt = 0; nt < HeadDim / 8; ++nt) {
                acc[nt][0] *= alpha0;
                acc[nt][1] *= alpha0;
                acc[nt][2] *= alpha1;
                acc[nt][3] *= alpha1;
            }
        }

        const auto to_f16x2 = [](float x, float y) -> unsigned {
            const __half2 h = __floats2half2_rn(x, y);
            return *reinterpret_cast<const unsigned*>(&h);
        };
        unsigned pa[1][4];
        pa[0][0] = to_f16x2(pr[0][0], pr[0][1]);
        pa[0][1] = to_f16x2(pr[0][2], pr[0][3]);
        pa[0][2] = to_f16x2(pr[1][0], pr[1][1]);
        pa[0][3] = to_f16x2(pr[1][2], pr[1][3]);

        if (has_next) {
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncwarp();
        nvfp4_warp_pv_f16<HeadDim, 0, HeadDim / 16, 1, 0>(pa, w_v_codes, w_v_scales, lane, acc);
        __syncwarp();

        if (has_next) {
            nvfp4_stage_kv_raw_tile<HeadDim, kTile, 32>(nullptr, nullptr, w_v_codes, w_v_scales,
                                                        k_codes, k_scales, v_codes, v_scales,
                                                        w_cell, lane, false, true);
            cp_commit();
            cur_valid = nxt_valid;
            if ((j + 2) < my_tiles) {
                load_tile_meta(warp + (j + 2) * kWarps, nxt_cell, nxt_valid);
            }
        }
    }

    cp_wait<0>();
    l0 = warp_sum<4>(l0, 0xFFFFFFFFU);
    l1 = warp_sum<4>(l1, 0xFFFFFFFFU);
    if (lid == 0) {
        s_mw[warp * 16 + lr0] = m0;
        s_mw[warp * 16 + lr1] = m1;
        s_lw[warp * 16 + lr0] = l0;
        s_lw[warp * 16 + lr1] = l1;
    }
    __syncthreads();

    float M0 = -CUDART_INF_F, M1 = -CUDART_INF_F;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        M0 = fmaxf(M0, s_mw[w * 16 + lr0]);
        M1 = fmaxf(M1, s_mw[w * 16 + lr1]);
    }
    const float f0 = (m0 == -CUDART_INF_F) ? 0.0f : exp2_approx(m0 - M0);
    const float f1 = (m1 == -CUDART_INF_F) ? 0.0f : exp2_approx(m1 - M1);

    if (tid < G) {
        float Mr = -CUDART_INF_F;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) { Mr = fmaxf(Mr, s_mw[w * 16 + tid]); }
        float Lsum = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            const float mw = s_mw[w * 16 + tid];
            if (mw > -CUDART_INF_F) { Lsum += s_lw[w * 16 + tid] * exp2_approx(mw - Mr); }
        }
        s_row_scale_log2[tid] = Lsum > 0.0f ? (1.0f / Lsum) : 0.0f;
    }

    float* mrg = reinterpret_cast<float*>(stage_raw);
    if constexpr (HeadDim == 256) {
        static_assert(kPasses == 4 && kPD == 64);
        float* o_smem_lo = reinterpret_cast<float*>(warp_smem);
        float* o_smem_hi = o_smem_lo + kMaxG * 128;
        float2 p2_reg[4]{};
        float2 p3_reg[4]{};
        const int pairs_total = G * (kPD / 2);
#pragma unroll
        for (int pass = 0; pass < kPasses; ++pass) {
            __syncthreads();
#pragma unroll
            for (int s = 0; s < kPD / 8; ++s) {
                const int nt = pass * (kPD / 8) + s;
                const int dl = s * 8 + 2 * lid;
                if (lr0 < G) {
                    *reinterpret_cast<float2*>(mrg + (warp * G + lr0) * kOStride + dl) =
                        make_float2(acc[nt][0] * f0, acc[nt][1] * f0);
                }
                if (lr1 < G) {
                    *reinterpret_cast<float2*>(mrg + (warp * G + lr1) * kOStride + dl) =
                        make_float2(acc[nt][2] * f1, acc[nt][3] * f1);
                }
            }
            __syncthreads();
            for (int i = tid, idx = 0; i < pairs_total; i += kThreads, ++idx) {
                const int r     = i / (kPD / 2);
                const int dl    = (i - r * (kPD / 2)) * 2;
                const float inv = s_row_scale_log2[r];
                float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
                for (int w = 0; w < kWarps; ++w) {
                    const float2 v =
                        *reinterpret_cast<const float2*>(mrg + (w * G + r) * kOStride + dl);
                    s0 += v.x;
                    s1 += v.y;
                }
                const float2 scaled = make_float2(s0 * inv, s1 * inv);
                if (pass < 2) {
                    *reinterpret_cast<float2*>(&o_smem_lo[r * 128 + pass * 64 + dl]) = scaled;
                } else if (pass == 2) {
                    p2_reg[idx] = scaled;
                } else {
                    p3_reg[idx] = scaled;
                }
            }
        }
        __syncthreads();
        for (int i = tid, idx = 0; i < pairs_total; i += kThreads, ++idx) {
            const int r  = i / (kPD / 2);
            const int dl = (i - r * (kPD / 2)) * 2;
            *reinterpret_cast<float2*>(&o_smem_hi[r * 128 + dl])      = p2_reg[idx];
            *reinterpret_cast<float2*>(&o_smem_hi[r * 128 + 64 + dl]) = p3_reg[idx];
        }
        __syncthreads();
        for (int r = warp; r < G; r += kWarps) {
            float reg[8];
            const float* src_row = (lane < 16) ? &o_smem_lo[r * 128 + lane * 8]
                                               : &o_smem_hi[r * 128 + (lane - 16) * 8];
            *reinterpret_cast<float4*>(&reg[0]) = *reinterpret_cast<const float4*>(src_row);
            *reinterpret_cast<float4*>(&reg[4]) = *reinterpret_cast<const float4*>(src_row + 4);
            sinfer::ops::fwht256_contig8(reg, lane);
            unsigned packed[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                packed[j] = pack_bf16x2(reg[2 * j], reg[2 * j + 1]);
            }
            const std::int64_t out_off =
                ((static_cast<std::int64_t>(b) * width + t) * q_heads + (head0 + r)) * HeadDim +
                lane * 8;
            store_vec(out + out_off, *reinterpret_cast<const uint4*>(packed));
        }
    } else {
#pragma unroll
        for (int pass = 0; pass < kPasses; ++pass) {
            __syncthreads();
#pragma unroll
            for (int s = 0; s < kPD / 8; ++s) {
                const int nt = pass * (kPD / 8) + s;
                const int dl = s * 8 + 2 * lid;
                if (lr0 < G) {
                    *reinterpret_cast<float2*>(mrg + (warp * G + lr0) * kOStride + dl) =
                        make_float2(acc[nt][0] * f0, acc[nt][1] * f0);
                }
                if (lr1 < G) {
                    *reinterpret_cast<float2*>(mrg + (warp * G + lr1) * kOStride + dl) =
                        make_float2(acc[nt][2] * f1, acc[nt][3] * f1);
                }
            }
            __syncthreads();
            const int pairs_total = G * (kPD / 2);
            for (int i = tid; i < pairs_total; i += kThreads) {
                const int r     = i / (kPD / 2);
                const int dl    = (i - r * (kPD / 2)) * 2;
                const float inv = s_row_scale_log2[r];
                float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
                for (int w = 0; w < kWarps; ++w) {
                    const float2 v =
                        *reinterpret_cast<const float2*>(mrg + (w * G + r) * kOStride + dl);
                    s0 += v.x;
                    s1 += v.y;
                }
                const std::int64_t out_off =
                    ((static_cast<std::int64_t>(b) * width + t) * q_heads + (head0 + r)) * HeadDim +
                    (pass * kPD + dl);
                *reinterpret_cast<unsigned*>(out + out_off) = pack_bf16x2(s0 * inv, s1 * inv);
            }
        }
    }
}

} // namespace sinfer::ops::detail
