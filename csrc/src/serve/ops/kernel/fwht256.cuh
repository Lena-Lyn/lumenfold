#pragma once

// Adapted from jesdga95/basalt (MIT License):
//   src/models/qwen4exp/kernels/fwht256.cuh
//
// In-register 256-point orthonormal Walsh-Hadamard transform (H_256 = (1/16) * H_2^{\otimes 8}),
// symmetric and self-inverse (H_256^T = H_256^{-1} = H_256) so:
//   <H_256 q, H_256 k> == <q, k>   and   H_256 (sum_t p_t (H_256 v_t)) == sum_t p_t v_t.
// Used to orthogonally spread outlier energy across channels prior to 16-element NVFP4 KV
// quantization for HeadDim == 256 full-attention layers.

#include <cmath>
#include <cstdint>

namespace sinfer::ops {

inline constexpr float kFwht256NormScale = 0.0625f; // 1.0f / sqrtf(256.0f)

#if defined(__CUDACC__)

// Five low-bit (or lane-indexed) butterfly stages across the 32 lanes of one warp.
__device__ __forceinline__ float fwht256_lane_bits(float v, int lane, float scale) {
    v *= scale;
#pragma unroll
    for (int h = 1; h < 32; h *= 2) {
        const float v2 = __shfl_xor_sync(0xffffffffu, v, h, 32);
        v              = (lane & h) == 0 ? (v + v2) : (v2 - v);
    }
    return v;
}

// Three butterfly stages across 8 elements held in one lane's registers.
__device__ __forceinline__ void fwht256_high_bits(float (&reg)[8]) {
#pragma unroll
    for (int step = 1; step < 8; step *= 2) {
#pragma unroll
        for (int j = 0; j < 8; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; ++k) {
                const float x  = reg[j + k];
                const float y  = reg[j + k + step];
                reg[j + k]        = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }
}

// Basalt-compatible strided mapping: lane `lane` (0..31) holds element `j * 32 + lane` in
// `reg[j]` (j = 0..7). All 32 lanes in the warp must participate.
__device__ __forceinline__ void fwht256_regs(float (&reg)[8], int lane,
                                             float scale = kFwht256NormScale) {
#pragma unroll
    for (int j = 0; j < 8; ++j) { reg[j] = fwht256_lane_bits(reg[j], lane, scale); }
    fwht256_high_bits(reg);
}

// Contiguous coalesced mapping: lane `lane` (0..31) holds elements `lane * 8 + j` (j = 0..7).
// Because Sylvester Hadamard butterflies commute across index bits (bits 0..2 in `reg`, bits 3..7
// across `lane`), this computes the exact same H_256 * x without any shared-memory transpose.
__device__ __forceinline__ void fwht256_contig8(float (&reg)[8], int lane,
                                                float scale = kFwht256NormScale) {
#pragma unroll
    for (int j = 0; j < 8; ++j) { reg[j] *= scale; }
    fwht256_high_bits(reg);
#pragma unroll
    for (int j = 0; j < 8; ++j) { reg[j] = fwht256_lane_bits(reg[j], lane, 1.0f); }
}

// One-CTA helper for kernels holding 1 element per thread `tid` (0..255) in shared scratch
// `s_row[256]`. Requires blockDim.x >= 256 and uniform control flow across the CTA.
__device__ __forceinline__ float fwht256_cta_row(float val, float* s_row, int tid,
                                                 float scale = kFwht256NormScale) {
    if (tid < 256) { s_row[tid] = val; }
    __syncthreads();
    if (tid < 32) {
        float reg[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) { reg[j] = s_row[tid + 32 * j]; }
        fwht256_regs(reg, tid, scale);
#pragma unroll
        for (int j = 0; j < 8; ++j) { s_row[tid + 32 * j] = reg[j]; }
    }
    __syncthreads();
    return tid < 256 ? s_row[tid] : val;
}

#endif // defined(__CUDACC__)

// Host / device scalar reference in-place or out-of-place 256-point FWHT (used by CPU tests).
inline void fwht256_ref(const float* src, float* dst, float scale = kFwht256NormScale) {
    for (int i = 0; i < 256; ++i) { dst[i] = src[i] * scale; }
    for (int step = 1; step < 256; step <<= 1) {
        for (int j = 0; j < 256; j += (step << 1)) {
            for (int k = 0; k < step; ++k) {
                const float x       = dst[j + k];
                const float y       = dst[j + k + step];
                dst[j + k]          = x + y;
                dst[j + k + step]   = x - y;
            }
        }
    }
}

} // namespace sinfer::ops
