#include "api/ops/hyper_connection.h"

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"
#include "ops/linear/bf16/bf16_cublaslt.h"
#include "ops/linear/w8/w8_rowsplit_storage.cuh"
#include "ops/linear/w8/w8_small_t_mma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace sinfer::ops {
namespace {

constexpr int kThreads    = 256;
constexpr int kMaxStreams = 8;
// The stream norm: eight values per 16-byte load, and two loads per thread in flight per pass,
// which covers a stream of up to 4,096 values in one pass.
constexpr int kNormVec    = 8;
constexpr int kNormChunks = 2;
// W8 projections take the mixer's own kernels up to this many tokens (decode, speculative
// verify); wider rounds dequantise the matrix to BF16 and keep cuBLASLt's tensor cores.
constexpr int kW8DirectTokens = 64;
constexpr int kW8TokenTile    = 8;
// The wide-K projection (down) is sliced so its few rows still spread over every SM.
constexpr int kW8SliceK       = 1280;

__device__ __forceinline__ float block_sum(float value, float* scratch) {
    // scratch holds one float per warp; the result is broadcast to every thread.
    value          = warp_reduce_sum(value);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    __syncthreads();
    if (lane == 0) { scratch[warp] = value; }
    __syncthreads();
    float total = 0.0F;
    constexpr int kBlockWarps = kThreads / 32;
#pragma unroll
    for (int w = 0; w < kBlockWarps; ++w) { total += scratch[w]; }
    return total;
}

// One block per (token, stream): n = x * rsqrt(mean(x^2) + eps) * gamma, stored BF16 for the
// projections. A mixer also keeps the stream's inverse RMS for `finish_kernel` (`inv`, FP32
// [T, streams]) and, when it combines, this stream's share of each inject row's dot with n in
// FP32 (`inject_partial`, [T, streams (this one), streams (the row)]).
// A decode round launches only streams x tokens blocks, so the block's latency is the kernel's:
// each thread takes eight values per 16-byte load and issues every load of a pass (stream,
// gamma, inject rows) before using any, and the inject shares are reduced together. kStreams
// fixes the stream count at compile time (0: up to kMaxStreams at run time), which keeps the
// inject rows in flight within two blocks' worth of registers per SM.
template <bool kInject, int kStreams = 0, bool kSingleChunk = false, bool kTriggerDownstream = true>
__global__ void __launch_bounds__(kThreads, 2)
    stream_norm_kernel(const __nv_bfloat16* __restrict__ residual, const float* __restrict__ gamma,
                       const __nv_bfloat16* __restrict__ inject_weight, int hidden, int streams,
                       float eps, __nv_bfloat16* __restrict__ normalized,
                       float* __restrict__ inv_out, float* __restrict__ inject_partial) {
    __shared__ float scratch[kThreads / 32];
    constexpr int kRows = kStreams > 0 ? kStreams : kMaxStreams;
    __shared__ float warp_shares[kRows][kThreads / 32];
    const int token  = static_cast<int>(blockIdx.x) / streams;
    const int stream = static_cast<int>(blockIdx.x) - token * streams;
    const int width  = hidden * streams;
    const int chunks = hidden / kNormVec; // hidden % kNormVec == 0, checked by the launchers
    const int tid    = static_cast<int>(threadIdx.x);
    const std::int64_t base =
        static_cast<std::int64_t>(token) * width + static_cast<std::int64_t>(stream) * hidden;
    const __nv_bfloat16* x    = residual + base;
    const float* stream_gamma = gamma + static_cast<std::int64_t>(stream) * hidden;

    float sum_sq = 0.0F;
    uint4 single_packed = make_uint4(0U, 0U, 0U, 0U);
    float4 single_scale0{};
    float4 single_scale1{};
    uint4 single_rows[kInject ? kRows : 1];
    if constexpr (kSingleChunk) {
        if (tid < chunks) {
            const int d   = tid * kNormVec;
            // Issue static gamma and inject-row loads before PDL wait so they overlap with the
            // upstream producer (e.g. combine_vec8_kernel) before reading `residual`.
            single_scale0 = __ldg(reinterpret_cast<const float4*>(stream_gamma + d));
            single_scale1 = __ldg(reinterpret_cast<const float4*>(stream_gamma + d + 4));
            if constexpr (kInject) {
                const __nv_bfloat16* column =
                    inject_weight + static_cast<std::int64_t>(stream) * hidden + d;
#pragma unroll
                for (int r = 0; r < kRows; ++r) {
                    if (kStreams > 0 || r < streams) {
                        single_rows[r] = __ldg(reinterpret_cast<const uint4*>(
                            column + static_cast<std::int64_t>(r) * width));
                    }
                }
            }
        }
        pdl::wait_for_dependencies();
        if (tid < chunks) {
            const int d   = tid * kNormVec;
            single_packed = *reinterpret_cast<const uint4*>(x + d);
            const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&single_packed);
#pragma unroll
            for (int i = 0; i < kNormVec / 2; ++i) {
                const float2 v = __bfloat1622float2(pairs[i]);
                sum_sq         = fmaf(v.x, v.x, sum_sq);
                sum_sq         = fmaf(v.y, v.y, sum_sq);
            }
        }
    } else {
        pdl::wait_for_dependencies();
        for (int first = 0; first < chunks; first += kThreads * kNormChunks) {
            uint4 packed[kNormChunks];
#pragma unroll
            for (int c = 0; c < kNormChunks; ++c) {
                const int chunk = first + c * kThreads + tid;
                packed[c] = chunk < chunks ? *reinterpret_cast<const uint4*>(x + chunk * kNormVec)
                                           : make_uint4(0U, 0U, 0U, 0U);
            }
#pragma unroll
            for (int c = 0; c < kNormChunks; ++c) {
                const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&packed[c]);
#pragma unroll
                for (int i = 0; i < kNormVec / 2; ++i) {
                    const float2 v = __bfloat1622float2(pairs[i]);
                    sum_sq         = fmaf(v.x, v.x, sum_sq);
                    sum_sq         = fmaf(v.y, v.y, sum_sq);
                }
            }
        }
    }
    const float total = block_sum(sum_sq, scratch);
    const float inv   = rsqrtf(total / static_cast<float>(hidden) + eps);
    if (inv_out != nullptr && tid == 0) { inv_out[blockIdx.x] = inv; }
    if constexpr (kTriggerDownstream) { pdl::trigger_dependents(); }

    float dots[kRows] = {};
    if constexpr (kSingleChunk) {
        if (tid < chunks) {
            const int d = tid * kNormVec;
            const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&single_packed);
            const float g[kNormVec] = {single_scale0.x, single_scale0.y, single_scale0.z, single_scale0.w,
                                       single_scale1.x, single_scale1.y, single_scale1.z, single_scale1.w};
            float v[kNormVec];
            uint4 out;
            auto* out_pairs = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
            for (int i = 0; i < kNormVec / 2; ++i) {
                const float2 pair = __bfloat1622float2(pairs[i]);
                v[2 * i]          = pair.x * inv * g[2 * i];
                v[2 * i + 1]      = pair.y * inv * g[2 * i + 1];
                out_pairs[i]      = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);
            }
            *reinterpret_cast<uint4*>(normalized + base + d) = out;
            if constexpr (kInject) {
#pragma unroll
                for (int r = 0; r < kRows; ++r) {
                    if (kStreams > 0 || r < streams) {
                        const auto* weight = reinterpret_cast<const __nv_bfloat162*>(&single_rows[r]);
#pragma unroll
                        for (int i = 0; i < kNormVec / 2; ++i) {
                            const float2 w = __bfloat1622float2(weight[i]);
                            dots[r]        = fmaf(w.x, v[2 * i], dots[r]);
                            dots[r]        = fmaf(w.y, v[2 * i + 1], dots[r]);
                        }
                    }
                }
            }
        }
    } else {
        for (int first = 0; first < chunks; first += kThreads * kNormChunks) {
            uint4 packed[kNormChunks];
            float4 scale[kNormChunks][2];
            uint4 rows[kInject ? kNormChunks : 1][kInject ? kRows : 1];
#pragma unroll
            for (int c = 0; c < kNormChunks; ++c) {
                const int chunk = first + c * kThreads + tid;
                if (chunk >= chunks) { continue; }
                const int d = chunk * kNormVec;
                packed[c]   = *reinterpret_cast<const uint4*>(x + d);
                scale[c][0] = *reinterpret_cast<const float4*>(stream_gamma + d);
                scale[c][1] = *reinterpret_cast<const float4*>(stream_gamma + d + 4);
                if constexpr (kInject) {
                    const __nv_bfloat16* column =
                        inject_weight + static_cast<std::int64_t>(stream) * hidden + d;
#pragma unroll
                    for (int r = 0; r < kRows; ++r) {
                        if (kStreams > 0 || r < streams) {
                            rows[c][r] = *reinterpret_cast<const uint4*>(
                                column + static_cast<std::int64_t>(r) * width);
                        }
                    }
                }
            }
#pragma unroll
            for (int c = 0; c < kNormChunks; ++c) {
                const int chunk = first + c * kThreads + tid;
                if (chunk >= chunks) { continue; }
                const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&packed[c]);
                const float g[kNormVec] = {scale[c][0].x, scale[c][0].y, scale[c][0].z, scale[c][0].w,
                                           scale[c][1].x, scale[c][1].y, scale[c][1].z, scale[c][1].w};
                float v[kNormVec];
                uint4 out;
                auto* out_pairs = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
                for (int i = 0; i < kNormVec / 2; ++i) {
                    const float2 pair = __bfloat1622float2(pairs[i]);
                    v[2 * i]          = pair.x * inv * g[2 * i];
                    v[2 * i + 1]      = pair.y * inv * g[2 * i + 1];
                    out_pairs[i]      = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);
                }
                *reinterpret_cast<uint4*>(normalized + base + chunk * kNormVec) = out;
                if constexpr (kInject) {
#pragma unroll
                    for (int r = 0; r < kRows; ++r) {
                        if (kStreams > 0 || r < streams) {
                            const auto* weight = reinterpret_cast<const __nv_bfloat162*>(&rows[c][r]);
#pragma unroll
                            for (int i = 0; i < kNormVec / 2; ++i) {
                                const float2 w = __bfloat1622float2(weight[i]);
                                dots[r]        = fmaf(w.x, v[2 * i], dots[r]);
                                dots[r]        = fmaf(w.y, v[2 * i + 1], dots[r]);
                            }
                        }
                    }
                }
            }
        }
    }
    if constexpr (kInject) {
        const int lane = tid & 31;
        const int warp = tid >> 5;
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            if (kStreams > 0 || r < streams) {
                const float share = warp_reduce_sum(dots[r]);
                if (lane == 0) { warp_shares[r][warp] = share; }
            }
        }
        __syncthreads();
        if (tid < streams) {
            float share = 0.0F;
#pragma unroll
            for (int w = 0; w < kThreads / 32; ++w) { share += warp_shares[tid][w]; }
            inject_partial[static_cast<std::int64_t>(blockIdx.x) * streams + tid] = share;
        }
    }
}

// lo = silu(lo / streams), in place.
__global__ void silu_scale_kernel(__nv_bfloat16* __restrict__ values, std::int64_t count,
                                  float scale) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) { return; }
    values[i] = __float2bfloat16_rn(silu(__bfloat162float(values[i]) * scale));
}

// W8 (row-split, 32-value groups, FP16 scales) projections for rounds of at most
// kW8DirectTokens. One block covers rows_per_block rows over one K slice for up to TT tokens:
// the slice's activations are staged in shared memory so the block's rows read them once, LPR
// lanes share a row, and each lane takes eight codes at a time, so a load never straddles a
// scale group. A sliced projection writes each slice's FP32 dot to `partial` ([slices, T, n]);
// an unsliced one writes BF16 to `out` ([n, T]). Weights are rounded to BF16 before the dot, as
// every A16 W8 GEMM rounds them.
template <int LPR, int TT>
__global__ void __launch_bounds__(kThreads)
w8_projection_kernel(const std::uint8_t* __restrict__ codes, const std::uint8_t* __restrict__ scales,
                     int n, int k, int padded_k, int rows_per_block, int k_slice,
                     const __nv_bfloat16* __restrict__ x, int tokens, float* __restrict__ partial,
                     __nv_bfloat16* __restrict__ out) {
    extern __shared__ __align__(16) unsigned char staged_raw[];
    auto* staged = reinterpret_cast<__nv_bfloat16*>(staged_raw); // [TT][k_slice]
    const int k0      = static_cast<int>(blockIdx.y) * k_slice;
    const int k_len   = min(k_slice, k - k0);
    const int t0      = static_cast<int>(blockIdx.z) * TT;
    const int t_count = min(TT, tokens - t0);

    const int chunks = k_len / 8;
    for (int c = static_cast<int>(threadIdx.x); c < TT * chunks; c += kThreads) {
        const int t = c / chunks;
        const int j = c - t * chunks;
        uint4 v     = make_uint4(0u, 0u, 0u, 0u);
        if (t < t_count) {
            v = *reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(t0 + t) * k + k0 + j * 8);
        }
        *reinterpret_cast<uint4*>(staged + t * k_slice + j * 8) = v;
    }
    __syncthreads();

    constexpr int kRowsPerWarp = 32 / LPR;
    constexpr int kRowsPerPass = (kThreads / 32) * kRowsPerWarp;
    const int lane          = static_cast<int>(threadIdx.x) & 31;
    const int warp          = static_cast<int>(threadIdx.x) >> 5;
    const int group         = lane / LPR;
    const int sub           = lane - group * LPR;
    const int row_base      = static_cast<int>(blockIdx.x) * rows_per_block;
    const int scale_stride  = (padded_k / 32) * 2;
    for (int slot = warp * kRowsPerWarp; slot < rows_per_block; slot += kRowsPerPass) {
        const int row    = row_base + slot + group;
        const bool valid = row < n && slot + group < rows_per_block;
        float acc[TT]    = {};
        if (valid) {
            const std::uint8_t* code_row  = codes + static_cast<std::int64_t>(row) * padded_k + k0;
            const std::uint8_t* scale_row = scales + static_cast<std::int64_t>(row) * scale_stride;
#pragma unroll 4
            for (int kk = sub * 8; kk < k_len; kk += LPR * 8) {
                const uint2 packed = *reinterpret_cast<const uint2*>(code_row + kk);
                const float scale  = __half2float(
                    *reinterpret_cast<const __half*>(scale_row + ((k0 + kk) >> 5) * 2));
                float w[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const std::uint32_t word = j < 4 ? packed.x : packed.y;
                    w[j] = detail::w8_a16_weight(static_cast<std::int8_t>(word >> ((j & 3) * 8)), scale);
                }
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(staged + t * k_slice + kk);
                    const float2 a = bf16x2_bits_to_float2(xv.x);
                    const float2 b = bf16x2_bits_to_float2(xv.y);
                    const float2 c = bf16x2_bits_to_float2(xv.z);
                    const float2 d = bf16x2_bits_to_float2(xv.w);
                    float sum      = acc[t];
                    sum            = fmaf(w[0], a.x, sum);
                    sum            = fmaf(w[1], a.y, sum);
                    sum            = fmaf(w[2], b.x, sum);
                    sum            = fmaf(w[3], b.y, sum);
                    sum            = fmaf(w[4], c.x, sum);
                    sum            = fmaf(w[5], c.y, sum);
                    sum            = fmaf(w[6], d.x, sum);
                    sum            = fmaf(w[7], d.y, sum);
                    acc[t]         = sum;
                }
            }
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) {
#pragma unroll
            for (int offset = LPR / 2; offset > 0; offset >>= 1) {
                acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], offset);
            }
        }
        if (!valid || sub != 0) { continue; }
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            if (t >= t_count) { break; }
            const std::int64_t at = static_cast<std::int64_t>(t0 + t) * n + row;
            if (partial != nullptr) {
                partial[static_cast<std::int64_t>(blockIdx.y) * tokens * n + at] = acc[t];
            } else {
                out[at] = __float2bfloat16_rn(acc[t]);
            }
        }
    }
}

// lo = silu(bf16(sum of the slices' dots) / streams): the BF16 route's rounding of the
// projection, then its silu_scale_kernel.
__global__ void w8_low_finish_kernel(const float* __restrict__ partial, int slices,
                                     std::int64_t count, float scale,
                                     __nv_bfloat16* __restrict__ low) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) { return; }
    float dot = 0.0F;
    for (int s = 0; s < slices; ++s) { dot += partial[static_cast<std::int64_t>(s) * count + i]; }
    const float rounded = __bfloat162float(__float2bfloat16_rn(dot));
    low[i]              = __float2bfloat16_rn(silu(rounded * scale));
}

// The BF16 matrix a W8 one stands for, eight values a thread, for the wide rounds' GEMM.
__global__ void w8_dequantize_kernel(const std::uint8_t* __restrict__ codes,
                                     const std::uint8_t* __restrict__ scales, int n, int k,
                                     int padded_k, __nv_bfloat16* __restrict__ out) {
    const std::int64_t i      = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int chunks          = k / 8;
    if (i >= static_cast<std::int64_t>(n) * chunks) { return; }
    const int row             = static_cast<int>(i / chunks);
    const int column          = static_cast<int>(i - static_cast<std::int64_t>(row) * chunks) * 8;
    const uint2 packed        = *reinterpret_cast<const uint2*>(codes + static_cast<std::int64_t>(row) * padded_k + column);
    const float scale         = __half2float(*reinterpret_cast<const __half*>(
        scales + static_cast<std::int64_t>(row) * (padded_k / 32) * 2 + (column >> 5) * 2));
    __align__(16) __nv_bfloat16 values[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const std::uint32_t word = j < 4 ? packed.x : packed.y;
        values[j] = __float2bfloat16_rn(
            detail::w8_a16_weight(static_cast<std::int8_t>(word >> ((j & 3) * 8)), scale));
    }
    *reinterpret_cast<uint4*>(out + static_cast<std::int64_t>(row) * k + column) =
        *reinterpret_cast<const uint4*>(values);
}

// Grid (token, hidden slice), one thread per hidden index: the stream mean of gate * n, with n
// recomputed in FP32 from the residual and the norm's inverse RMS so the mixed input does not
// inherit the BF16 rounding of the projection operand. The first slice of each token also sums
// the norm's per-stream shares into the inject gates. Spreading a token over its hidden slices
// matters at decode, where one block per token left all but one SM idle.
__global__ void finish_kernel(const __nv_bfloat16* __restrict__ residual,
                              const float* __restrict__ gamma,
                              const __nv_bfloat16* __restrict__ gate_logits,
                              const float* __restrict__ inv, const float* __restrict__ inject_partial,
                              int hidden, int streams, __nv_bfloat16* __restrict__ mixed,
                              float* __restrict__ inject) {
    const int token         = static_cast<int>(blockIdx.x);
    const int d             = static_cast<int>(blockIdx.y) * kThreads + static_cast<int>(threadIdx.x);
    const int width         = hidden * streams;
    const std::int64_t base = static_cast<std::int64_t>(token) * width;
    const float* token_inv  = inv + static_cast<std::int64_t>(token) * streams;
    const float mean_scale  = 1.0F / static_cast<float>(streams);
    if (d < hidden) {
        float acc = 0.0F;
        for (int s = 0; s < streams; ++s) {
            const std::int64_t i = base + static_cast<std::int64_t>(s) * hidden + d;
            const float n        = __bfloat162float(residual[i]) * token_inv[s] * gamma[s * hidden + d];
            acc                  = fmaf(sigmoid(__bfloat162float(gate_logits[i])), n, acc);
        }
        mixed[static_cast<std::int64_t>(token) * hidden + d] = __float2bfloat16_rn(acc * mean_scale);
    }
    if (inject == nullptr || blockIdx.y != 0 || static_cast<int>(threadIdx.x) >= streams) { return; }
    const int row = static_cast<int>(threadIdx.x);
    float total   = 0.0F;
    for (int s = 0; s < streams; ++s) {
        total += inject_partial[(static_cast<std::int64_t>(token) * streams + s) * streams + row];
    }
    inject[static_cast<std::int64_t>(token) * streams + row] = 2.0F * sigmoid(total * mean_scale);
}

// The wide mixer's up projection and finish in one pass, for BF16 up rows and four streams: a
// block computes the gate logits of 32 hidden indices x four streams for 64 tokens on the tensor
// cores and finishes them from its registers, so the [T, streams * hidden] gate plane is neither
// written nor read back (at 4,096 tokens and hidden 2,560 that is 84 MB each way, twice a
// layer). Each gate is rounded to BF16 before its sigmoid, as the stored plane was, and the
// finish is finish_kernel's arithmetic; only the logits' sums run in the MMA's order instead of
// cuBLASLt's.
constexpr int kUpHidden = 32;            // hidden indices a block (x 4 streams = 128 gate rows)
constexpr int kUpTokens = 64;
constexpr int kUpK      = 32;            // rank values a stage
constexpr int kUpStride = kUpK + 8;      // BF16 row stride (80 bytes): conflict-free ldmatrix
constexpr int kUpMinTokens   = 128;        // narrower BF16 rounds keep cuBLASLt and finish_kernel
constexpr int kUpW8CodeStride = kUpK + 16; // 48B int8 row stride: 16B cp.async + conflict-free reads
constexpr int kUpW8MinTokens  = 49;        // runs immediately above w8_decode_mix (1..48)

__device__ __forceinline__ unsigned w8_pair_to_bf16x2(std::uint16_t raw2, float scale) {
    return detail::w8_small_t_bf16_pair_from_s8(raw2, scale);
}

// Fused W8G32 down projection + silu(bf16(dot) / streams) for prefill (`T > 64`), eliminating
// the BF16 weight dequantisation pass, 4 MiB temporary weight plane, and standalone `silu_scale`.
template <int kDownN>
__global__ __launch_bounds__(128) void w8_down_silu_mma_prefill_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, int low_rank, int width, int padded_width,
    int tokens, float silu_scale, __nv_bfloat16* __restrict__ low) {
    static_assert(kDownN == 32 || kDownN == 64);
    constexpr int kDownM        = 16;
    constexpr int kDownK        = 32;
    constexpr int kBStride      = kDownK + 8;  // 40 BF16s (80B): conflict-free ldmatrix
    constexpr int kW8CodeStride = kDownK + 16; // 48B: 16B cp.async + conflict-free reads
    constexpr int kNt           = kDownN / 32; // 4 warps across N

    __shared__ __align__(16) std::uint8_t Cs[2][kDownM * kW8CodeStride];
    __shared__ float Ss[2][kDownM];
    __shared__ __align__(16) __nv_bfloat16 Bs[2][kDownN * kBStride];

    const int tid          = static_cast<int>(threadIdx.x);
    const int lane         = tid & 31;
    const int warp         = tid >> 5;
    const int gid          = lane >> 2;
    const int lid          = lane & 3;
    const int row0         = static_cast<int>(blockIdx.x) * kDownM;
    const int t0           = static_cast<int>(blockIdx.y) * kDownN;
    const int scale_stride = padded_width / kDownK;
    const auto* scales_u16 = reinterpret_cast<const std::uint16_t*>(scales);

    auto stage_weights = [&](int buf, int step_idx) {
        const int k0 = step_idx * kDownK;
        if (tid < 32) {
            const int row   = tid >> 1;
            const int piece = tid & 1;
            cp_async<16, Cache::cg>(&Cs[buf][row * kW8CodeStride + piece * 16],
                                    codes + static_cast<std::int64_t>(row0 + row) * padded_width +
                                        k0 + piece * 16);
        }
        if (tid < kDownM) {
            Ss[buf][tid] = __half2float(__ushort_as_half(
                __ldg(scales_u16 + static_cast<std::int64_t>(row0 + tid) * scale_stride +
                      step_idx)));
        }
    };
    auto stage_acts = [&](int buf, int step_idx) {
        const int k0 = step_idx * kDownK;
#pragma unroll
        for (int c = 0; c < kNt; ++c) {
            const int item   = tid + c * 128;
            const int t      = item >> 2;
            const int piece  = item & 3;
            const bool valid = t0 + t < tokens;
            cp_async_zfill<16, Cache::cg>(
                &Bs[buf][t * kBStride + 8 * piece],
                x + (valid ? static_cast<std::int64_t>(t0 + t) * width + k0 + 8 * piece : 0),
                valid ? 16 : 0);
        }
    };

    float acc[kNt][4] = {};
    const int steps   = width / kDownK;
    stage_weights(0, 0);
    pdl::wait_for_dependencies();
    stage_acts(0, 0);
    cp_commit();
    const int col2 = 2 * lid;
    for (int step = 0; step < steps; ++step) {
        const int buf = step & 1;
        cp_wait<0>();
        __syncthreads();
        if (step + 1 < steps) {
            stage_weights(buf ^ 1, step + 1);
            stage_acts(buf ^ 1, step + 1);
        }
        cp_commit();
#pragma unroll
        for (int kk = 0; kk < kDownK; kk += 16) {
            unsigned b[kNt == 2 ? 4 : 2];
            if constexpr (kNt == 2) {
                const int m = lane >> 3;
                const int t = 16 * warp + (m >> 1) * 8 + (lane & 7);
                ldmatrix_x4(b[0], b[1], b[2], b[3],
                            smem_addr(&Bs[buf][t * kBStride + kk + (m & 1) * 8]));
            } else {
                const int t = 8 * warp + (lane & 7);
                ldmatrix_x2(b[0], b[1],
                            smem_addr(&Bs[buf][t * kBStride + kk + ((lane >> 3) & 1) * 8]));
            }
            const int r0    = gid;
            const int r1    = gid + 8;
            const float sc0 = Ss[buf][r0];
            const float sc1 = Ss[buf][r1];
            const unsigned a0 = detail::w8_small_t_bf16_pair_from_s8(
                *reinterpret_cast<const std::uint16_t*>(&Cs[buf][r0 * kW8CodeStride + kk + col2]),
                sc0);
            const unsigned a1 = detail::w8_small_t_bf16_pair_from_s8(
                *reinterpret_cast<const std::uint16_t*>(&Cs[buf][r1 * kW8CodeStride + kk + col2]),
                sc1);
            const unsigned a2 = detail::w8_small_t_bf16_pair_from_s8(
                *reinterpret_cast<const std::uint16_t*>(
                    &Cs[buf][r0 * kW8CodeStride + kk + 8 + col2]),
                sc0);
            const unsigned a3 = detail::w8_small_t_bf16_pair_from_s8(
                *reinterpret_cast<const std::uint16_t*>(
                    &Cs[buf][r1 * kW8CodeStride + kk + 8 + col2]),
                sc1);
            mma_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b[0], b[1]);
            if constexpr (kNt == 2) {
                mma_bf16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b[2], b[3]);
            }
        }
    }
    pdl::trigger_dependents();

#pragma unroll
    for (int nt = 0; nt < kNt; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int row = row0 + gid + 8 * (e >> 1);
            const int t   = t0 + warp * (8 * kNt) + 8 * nt + 2 * lid + (e & 1);
            if (t >= tokens) { continue; }
            const float dot = __bfloat162float(__float2bfloat16_rn(acc[nt][e]));
            low[static_cast<std::int64_t>(t) * low_rank + row] =
                __float2bfloat16_rn(silu(dot * silu_scale));
        }
    }
}

__global__ void __launch_bounds__(256) w8_up_finish_kernel(
    const __nv_bfloat16* __restrict__ low, const std::uint8_t* __restrict__ up_codes,
    const std::uint8_t* __restrict__ up_scales, const __nv_bfloat16* __restrict__ residual,
    const float* __restrict__ gamma, const float* __restrict__ inv,
    const float* __restrict__ inject_partial, int hidden, int rank, int padded_rank,
    int tokens, __nv_bfloat16* __restrict__ mixed, float* __restrict__ inject) {
    constexpr int S = 4;
    __shared__ __align__(16) std::uint8_t Cs[2][S * kUpHidden * kUpW8CodeStride];
    __shared__ float Ss[2][S * kUpHidden];
    __shared__ __align__(16) __nv_bfloat16 Bs[2][kUpTokens * kUpStride];
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int gid = lane >> 2, lid = lane & 3;
    const int d0 = static_cast<int>(blockIdx.x) * kUpHidden;
    const int t0 = static_cast<int>(blockIdx.y) * kUpTokens;
    const int j = warp & 1, q = warp >> 1;
    const int width        = S * hidden;
    const int scale_stride = padded_rank / kUpK;
    const auto* scales_u16 = reinterpret_cast<const std::uint16_t*>(up_scales);

    auto stage_weights = [&](int buf, int step_idx) {
        const int k0 = step_idx * kUpK;
        { // 128 rows x two 16-byte int8 pieces == 256 chunks
            const int row = tid >> 1, piece = tid & 1;
            const int s = row / kUpHidden, d = row - s * kUpHidden;
            cp_async<16, Cache::cg>(
                &Cs[buf][row * kUpW8CodeStride + piece * 16],
                up_codes + static_cast<std::int64_t>(s * hidden + d0 + d) * padded_rank + k0 +
                    piece * 16);
        }
        if (tid < S * kUpHidden) {
            const int s = tid / kUpHidden, d = tid - s * kUpHidden;
            Ss[buf][tid] = __half2float(__ushort_as_half(
                __ldg(scales_u16 + static_cast<std::int64_t>(s * hidden + d0 + d) * scale_stride +
                      step_idx)));
        }
    };
    auto stage_acts = [&](int buf, int step_idx) {
        const int k0 = step_idx * kUpK;
        { // 64 tokens x four 16-byte BF16 pieces
            const int t = tid >> 2, piece = tid & 3;
            const bool valid = t0 + t < tokens;
            cp_async_zfill<16, Cache::cg>(
                &Bs[buf][t * kUpStride + 8 * piece],
                low + (valid ? static_cast<std::int64_t>(t0 + t) * rank + k0 + 8 * piece : 0),
                valid ? 16 : 0);
        }
    };
    auto stage = [&](int buf, int step_idx) {
        stage_weights(buf, step_idx);
        stage_acts(buf, step_idx);
    };

    float acc[S][2][4] = {};
    const int steps    = rank / kUpK;
    stage_weights(0, 0);
    pdl::wait_for_dependencies();
    stage_acts(0, 0);
    cp_commit();
    const int row0_in_stream = 16 * j + gid;
    const int col2           = 2 * lid;
    for (int step = 0; step < steps; ++step) {
        const int buf = step & 1;
        cp_wait<0>();
        __syncthreads();
        if (step + 1 < steps) { stage(buf ^ 1, step + 1); }
        cp_commit();
#pragma unroll
        for (int kk = 0; kk < kUpK; kk += 16) {
            unsigned b[4];
            {
                const int m = lane >> 3;
                const int t = 16 * q + (m >> 1) * 8 + (lane & 7);
                ldmatrix_x4(b[0], b[1], b[2], b[3],
                            smem_addr(&Bs[buf][t * kUpStride + kk + (m & 1) * 8]));
            }
#pragma unroll
            for (int s = 0; s < S; ++s) {
                const int r0    = s * kUpHidden + row0_in_stream;
                const int r1    = r0 + 8;
                const float sc0 = Ss[buf][r0];
                const float sc1 = Ss[buf][r1];
                const unsigned a0 = w8_pair_to_bf16x2(
                    *reinterpret_cast<const std::uint16_t*>(&Cs[buf][r0 * kUpW8CodeStride + kk + col2]),
                    sc0);
                const unsigned a1 = w8_pair_to_bf16x2(
                    *reinterpret_cast<const std::uint16_t*>(&Cs[buf][r1 * kUpW8CodeStride + kk + col2]),
                    sc1);
                const unsigned a2 = w8_pair_to_bf16x2(
                    *reinterpret_cast<const std::uint16_t*>(
                        &Cs[buf][r0 * kUpW8CodeStride + kk + 8 + col2]),
                    sc0);
                const unsigned a3 = w8_pair_to_bf16x2(
                    *reinterpret_cast<const std::uint16_t*>(
                        &Cs[buf][r1 * kUpW8CodeStride + kk + 8 + col2]),
                    sc1);
                mma_bf16(acc[s][0][0], acc[s][0][1], acc[s][0][2], acc[s][0][3], a0, a1, a2, a3, b[0],
                         b[1]);
                mma_bf16(acc[s][1][0], acc[s][1][1], acc[s][1][2], acc[s][1][3], a0, a1, a2, a3, b[2],
                         b[3]);
            }
        }
    }
    pdl::trigger_dependents();

    const float mean_scale = 1.0F / static_cast<float>(S);
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int d = d0 + 16 * j + gid + 8 * (e >> 1);
            const int t = t0 + 16 * q + 8 * nt + 2 * lid + (e & 1);
            if (t >= tokens) { continue; }
            const std::int64_t base = static_cast<std::int64_t>(t) * width;
            float sum               = 0.0F;
#pragma unroll
            for (int s = 0; s < S; ++s) {
                const float logit = __bfloat162float(__float2bfloat16_rn(acc[s][nt][e]));
                const float n = __bfloat162float(residual[base + s * hidden + d]) * inv[t * S + s] *
                                gamma[s * hidden + d];
                sum = fmaf(sigmoid(logit), n, sum);
            }
            mixed[static_cast<std::int64_t>(t) * hidden + d] = __float2bfloat16_rn(sum * mean_scale);
        }
    }
    if (inject != nullptr && blockIdx.x == 0) {
        const int t = t0 + (tid >> 2), row = tid & 3;
        if (t < tokens) {
            float total = 0.0F;
            for (int s = 0; s < S; ++s) {
                total += inject_partial[(static_cast<std::int64_t>(t) * S + s) * S + row];
            }
            inject[static_cast<std::int64_t>(t) * S + row] = 2.0F * sigmoid(total * mean_scale);
        }
    }
}

__global__ void __launch_bounds__(256) up_finish_kernel(
    const __nv_bfloat16* __restrict__ low, const __nv_bfloat16* __restrict__ up,
    const __nv_bfloat16* __restrict__ residual, const float* __restrict__ gamma,
    const float* __restrict__ inv, const float* __restrict__ inject_partial, int hidden, int rank,
    int tokens, __nv_bfloat16* __restrict__ mixed, float* __restrict__ inject) {
    constexpr int S = 4;
    __shared__ __align__(16) __nv_bfloat16 As[2][S * kUpHidden * kUpStride];
    __shared__ __align__(16) __nv_bfloat16 Bs[2][kUpTokens * kUpStride];
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int gid = lane >> 2, lid = lane & 3;
    const int d0 = static_cast<int>(blockIdx.x) * kUpHidden;
    const int t0 = static_cast<int>(blockIdx.y) * kUpTokens;
    const int j = warp & 1, q = warp >> 1; // 16 hidden indices x 16 tokens a warp, four streams
    const int width = S * hidden;

    auto stage_weights = [&](int buf, int k0) {
#pragma unroll
        for (int i = 0; i < 2; ++i) { // 128 rows x four 16-byte pieces
            const int item = tid + i * 256;
            const int row = item >> 2, piece = item & 3;
            const int s = row / kUpHidden, d = row - s * kUpHidden;
            cp_async<16, Cache::cg>(&As[buf][row * kUpStride + 8 * piece],
                                    up + static_cast<std::int64_t>(s * hidden + d0 + d) * rank + k0 + 8 * piece);
        }
    };
    auto stage_acts = [&](int buf, int k0) {
        { // 64 tokens x four pieces
            const int t = tid >> 2, piece = tid & 3;
            const bool valid = t0 + t < tokens;
            cp_async_zfill<16, Cache::cg>(&Bs[buf][t * kUpStride + 8 * piece],
                low + (valid ? static_cast<std::int64_t>(t0 + t) * rank + k0 + 8 * piece : 0), valid ? 16 : 0);
        }
    };
    auto stage = [&](int buf, int k0) {
        stage_weights(buf, k0);
        stage_acts(buf, k0);
    };

    float acc[S][2][4] = {};
    const int steps = rank / kUpK;
    stage_weights(0, 0);
    pdl::wait_for_dependencies();
    stage_acts(0, 0);
    cp_commit();
    for (int step = 0; step < steps; ++step) {
        const int buf = step & 1;
        cp_wait<0>();
        __syncthreads();
        if (step + 1 < steps) { stage(buf ^ 1, (step + 1) * kUpK); }
        cp_commit();
#pragma unroll
        for (int kk = 0; kk < kUpK; kk += 16) {
            unsigned b[4];
            {
                const int m = lane >> 3;
                const int t = 16 * q + (m >> 1) * 8 + (lane & 7);
                ldmatrix_x4(b[0], b[1], b[2], b[3],
                            smem_addr(&Bs[buf][t * kUpStride + kk + (m & 1) * 8]));
            }
#pragma unroll
            for (int s = 0; s < S; ++s) {
                unsigned a0, a1, a2, a3;
                const int m = lane >> 3;
                const int row = s * kUpHidden + 16 * j + (m & 1) * 8 + (lane & 7);
                ldmatrix_x4(a0, a1, a2, a3, smem_addr(&As[buf][row * kUpStride + kk + (m >> 1) * 8]));
                mma_bf16(acc[s][0][0], acc[s][0][1], acc[s][0][2], acc[s][0][3], a0, a1, a2, a3, b[0], b[1]);
                mma_bf16(acc[s][1][0], acc[s][1][1], acc[s][1][2], acc[s][1][3], a0, a1, a2, a3, b[2], b[3]);
            }
        }
    }
    pdl::trigger_dependents();

    const float mean_scale = 1.0F / static_cast<float>(S);
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int d = d0 + 16 * j + gid + 8 * (e >> 1);
            const int t = t0 + 16 * q + 8 * nt + 2 * lid + (e & 1);
            if (t >= tokens) { continue; }
            const std::int64_t base = static_cast<std::int64_t>(t) * width;
            float sum = 0.0F;
#pragma unroll
            for (int s = 0; s < S; ++s) {
                const float logit = __bfloat162float(__float2bfloat16_rn(acc[s][nt][e]));
                const float n = __bfloat162float(residual[base + s * hidden + d]) * inv[t * S + s] *
                                gamma[s * hidden + d];
                sum = fmaf(sigmoid(logit), n, sum);
            }
            mixed[static_cast<std::int64_t>(t) * hidden + d] = __float2bfloat16_rn(sum * mean_scale);
        }
    }
    if (inject != nullptr && blockIdx.x == 0) {
        const int t = t0 + (tid >> 2), row = tid & 3;
        if (t < tokens) {
            float total = 0.0F;
            for (int s = 0; s < S; ++s) {
                total += inject_partial[(static_cast<std::int64_t>(t) * S + s) * S + row];
            }
            inject[static_cast<std::int64_t>(t) * S + row] = 2.0F * sigmoid(total * mean_scale);
        }
    }
}

__global__ void combine_kernel(const float* __restrict__ extra,
                               const __nv_bfloat16* __restrict__ block_output,
                               const float* __restrict__ inject, int hidden, int streams,
                               std::int64_t count, __nv_bfloat16* __restrict__ residual) {
    pdl::wait_for_dependencies();
    pdl::trigger_dependents();
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) { return; }
    const int width         = hidden * streams;
    const std::int64_t tok  = i / width;
    const int within        = static_cast<int>(i - tok * width);
    const int stream        = within / hidden;
    const int d             = within - stream * hidden;
    const float weight      = inject[tok * streams + stream];
    float block = __bfloat162float(block_output[tok * hidden + d]);
    if (extra != nullptr) { block += extra[tok * hidden + d]; }
    const float value = __bfloat162float(residual[i]) + weight * block;
    residual[i] = __float2bfloat16_rn(value);
}

__global__ void combine_vec8_kernel(const float* __restrict__ extra,
                                    const __nv_bfloat16* __restrict__ block_output,
                                    const float* __restrict__ inject, int hidden_vec8, int streams,
                                    std::int64_t vec_count, __nv_bfloat16* __restrict__ residual) {
    pdl::wait_for_dependencies();
    pdl::trigger_dependents();
    const std::int64_t v = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (v >= vec_count) { return; }
    const int width_vec8   = hidden_vec8 * streams;
    const std::int64_t tok = v / width_vec8;
    const int within       = static_cast<int>(v - tok * width_vec8);
    const int stream       = within / hidden_vec8;
    const int d8           = within - stream * hidden_vec8;
    const int d            = d8 * 8;
    const int hidden       = hidden_vec8 * 8;
    const float weight     = inject[tok * streams + stream];

    const uint4 res_vec = *reinterpret_cast<const uint4*>(residual + v * 8);
    const uint4 blk_vec =
        *reinterpret_cast<const uint4*>(block_output + tok * hidden + d);
    float4 e0{}, e1{};
    if (extra != nullptr) {
        const std::int64_t e_idx = tok * hidden + d;
        e0 = *reinterpret_cast<const float4*>(extra + e_idx);
        e1 = *reinterpret_cast<const float4*>(extra + e_idx + 4);
    }

    const auto* rp = reinterpret_cast<const __nv_bfloat162*>(&res_vec);
    const auto* bp = reinterpret_cast<const __nv_bfloat162*>(&blk_vec);
    uint4 out_vec;
    auto* op = reinterpret_cast<__nv_bfloat162*>(&out_vec);
    const float ex[8] = {e0.x, e0.y, e0.z, e0.w, e1.x, e1.y, e1.z, e1.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 rv = __bfloat1622float2(rp[j]);
        const float2 bv = __bfloat1622float2(bp[j]);
        const float b0  = extra != nullptr ? bv.x + ex[2 * j] : bv.x;
        const float b1  = extra != nullptr ? bv.y + ex[2 * j + 1] : bv.y;
        op[j] = __floats2bfloat162_rn(rv.x + weight * b0, rv.y + weight * b1);
    }
    *reinterpret_cast<uint4*>(residual + v * 8) = out_vec;
}

__global__ void broadcast_kernel(const __nv_bfloat16* __restrict__ source, int hidden,
                                 int streams, std::int64_t count,
                                 __nv_bfloat16* __restrict__ residual) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) { return; }
    const int width        = hidden * streams;
    const std::int64_t tok = i / width;
    const int d            = static_cast<int>(i - tok * width) % hidden;
    residual[i]            = source[tok * hidden + d];
}

void require_contiguous(const Tensor& tensor, DType dtype, std::int32_t rows, std::int32_t tokens,
                        const char* name) {
    if (tensor.dtype != dtype || tensor.ne[0] != rows || tensor.ne[1] != tokens ||
        tensor.ne[2] != 1 || tensor.ne[3] != 1 || !tensor.is_contiguous() ||
        tensor.data == nullptr || (reinterpret_cast<std::uintptr_t>(tensor.data) & 15u) != 0) {
        throw std::invalid_argument(std::string("hyper_connection: invalid ") + name);
    }
}

void require_bf16_weight(const Weight& weight, std::int32_t n, std::int32_t k, const char* name) {
    if (weight.qtype != QType::BF16_CTRL || weight.layout != QuantLayout::Contiguous ||
        weight.qdata == nullptr || weight.ndim != 2 || weight.n != n || weight.k != k ||
        weight.payload_bytes < static_cast<std::uint64_t>(n) * k * 2) {
        throw std::invalid_argument(std::string("hyper_connection: ") + name +
                                    " must be contiguous BF16 [" + std::to_string(n) + "," +
                                    std::to_string(k) + "]");
    }
}

unsigned grid_for(std::int64_t count) {
    return static_cast<unsigned>((count + kThreads - 1) / kThreads);
}

bool is_w8(const Weight& weight) { return weight.qtype == QType::W8G32_F16S; }

// LUMENFOLD_HC_UP_FINISH=0 keeps the wide mixer on cuBLASLt's up projection and finish_kernel.
bool up_finish_allowed() {
    static const bool allowed = [] {
        const char* raw = std::getenv("LUMENFOLD_HC_UP_FINISH");
        return raw == nullptr || *raw == '\0' || std::string(raw) != "0";
    }();
    return allowed;
}

// The low-rank projections are BF16 or W8 row-split; the inject rows are read by the norm
// kernel and stay BF16.
void require_projection_weight(const Weight& weight, std::int32_t n, std::int32_t k,
                               const char* name) {
    if (!is_w8(weight)) {
        require_bf16_weight(weight, n, k, name);
        return;
    }
    const std::int32_t padded_k = weight.padded_shape[1];
    if (weight.layout != QuantLayout::RowSplit || weight.qdata == nullptr ||
        weight.scales == nullptr || weight.n != n || weight.k != k || padded_k < k ||
        (padded_k % 32) != 0 || (reinterpret_cast<std::uintptr_t>(weight.qdata) & 7u) != 0 ||
        (reinterpret_cast<std::uintptr_t>(weight.scales) & 1u) != 0) {
        throw std::invalid_argument(std::string("hyper_connection: ") + name +
                                    " must be BF16 or W8 row-split [" + std::to_string(n) + "," +
                                    std::to_string(k) + "]");
    }
}

// Slices of the K extent for a W8 projection: enough to spread a short matrix over the GPU.
std::int32_t w8_slices(std::int32_t k) { return std::max(1, k / kW8SliceK); }

std::int32_t w8_slice_k(std::int32_t k, std::int32_t slices) {
    const std::int32_t per = (k + slices - 1) / slices;
    return (per + 7) / 8 * 8;
}

std::size_t round_256(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

// Whether the W8 kernels take this projection at this width. Their staged activations, a
// token tile of one K slice, must fit the default 48 KiB of shared memory: a sliced projection's
// slice is always under 2 * kW8SliceK values, and an unsliced one is held to the same bound.
bool w8_direct(const Weight& weight, std::int32_t tokens, std::int32_t slices) {
    return is_w8(weight) && tokens <= kW8DirectTokens &&
           w8_slice_k(weight.k, slices) <= 2 * kW8SliceK;
}

template <int LPR, int TT>
void launch_w8_projection(const Weight& w, const Tensor& x, std::int32_t slices, float* partial,
                          __nv_bfloat16* out, cudaStream_t stream) {
    const std::int32_t n      = w.n;
    const std::int32_t k      = w.k;
    const std::int32_t tokens = x.ne[1];
    const std::int32_t slice  = w8_slice_k(k, slices);
    // Two passes of rows per block (measured faster on RTX 5090 across B=1..4;
    // LUMENFOLD_HC_PASSES=1 drops to one pass per block).
    static const std::int32_t passes = [] {
        const char* raw = std::getenv("LUMENFOLD_HC_PASSES");
        if (raw != nullptr && std::atoi(raw) == 1) { return 1; }
        return 2;
    }();
    const std::int32_t rows_per_block = passes * (kThreads / 32) * (32 / LPR);
    const dim3 grid(static_cast<unsigned>((n + rows_per_block - 1) / rows_per_block),
                    static_cast<unsigned>((k + slice - 1) / slice),
                    static_cast<unsigned>((tokens + TT - 1) / TT));
    const std::size_t staged = static_cast<std::size_t>(slice) * TT * sizeof(__nv_bfloat16);
    w8_projection_kernel<LPR, TT><<<grid, kThreads, staged, stream>>>(
        static_cast<const std::uint8_t*>(w.qdata), static_cast<const std::uint8_t*>(w.scales), n,
        k, w.padded_shape[1], rows_per_block, slice, static_cast<const __nv_bfloat16*>(x.data),
        tokens, partial, out);
    CUDA_CHECK(cudaGetLastError());
}

template <int LPR>
void launch_w8_projection_tokens(const Weight& w, const Tensor& x, std::int32_t slices,
                                 float* partial, __nv_bfloat16* out, cudaStream_t stream) {
    const std::int32_t tokens = x.ne[1];
    if (tokens == 1) { launch_w8_projection<LPR, 1>(w, x, slices, partial, out, stream); }
    else if (tokens == 2) { launch_w8_projection<LPR, 2>(w, x, slices, partial, out, stream); }
    else if (tokens <= 4) { launch_w8_projection<LPR, 4>(w, x, slices, partial, out, stream); }
    else { launch_w8_projection<LPR, kW8TokenTile>(w, x, slices, partial, out, stream); }
}

// A W8 projection on the mixer's kernels: a warp a row when its K slice is long, eight lanes a
// row when it is short (the up projection's K is the low rank).
void w8_projection(const Weight& w, const Tensor& x, std::int32_t slices, float* partial,
                   __nv_bfloat16* out, cudaStream_t stream) {
    if (w8_slice_k(w.k, slices) >= 1024) {
        launch_w8_projection_tokens<32>(w, x, slices, partial, out, stream);
    } else {
        launch_w8_projection_tokens<8>(w, x, slices, partial, out, stream);
    }
}

// out = w · x through cuBLASLt; a W8 matrix is first dequantised into the workspace.
void cublaslt_projection(const Weight& w, const Tensor& x, Tensor& out, WorkspaceArena& workspace,
                         cudaStream_t stream) {
    if (!is_w8(w)) {
        detail::bf16_cublaslt_gemm(w, x, out, stream);
        return;
    }
    auto scope     = workspace.scope();
    Tensor matrix  = workspace.alloc(DType::BF16, {w.k, w.n});
    const std::int64_t chunks = static_cast<std::int64_t>(w.n) * (w.k / 8);
    w8_dequantize_kernel<<<grid_for(chunks), kThreads, 0, stream>>>(
        static_cast<const std::uint8_t*>(w.qdata), static_cast<const std::uint8_t*>(w.scales), w.n,
        w.k, w.padded_shape[1], static_cast<__nv_bfloat16*>(matrix.data));
    CUDA_CHECK(cudaGetLastError());
    Weight dense{};
    dense.qtype           = QType::BF16_CTRL;
    dense.layout          = QuantLayout::Contiguous;
    dense.payload         = matrix.data;
    dense.qdata           = matrix.data;
    dense.payload_bytes   = static_cast<std::uint64_t>(w.n) * w.k * 2;
    dense.ndim            = 2;
    dense.n               = w.n;
    dense.k               = w.k;
    dense.shape[0]        = w.n;
    dense.shape[1]        = w.k;
    dense.padded_shape[0] = w.n;
    dense.padded_shape[1] = w.k;
    detail::bf16_cublaslt_gemm(dense, x, out, stream);
}

void require_geometry(std::int32_t streams, std::int32_t hidden, std::int32_t low_rank) {
    if (streams < 1 || streams > kMaxStreams || hidden <= 0 || (hidden % 8) != 0 || low_rank <= 0 ||
        (low_rank % 8) != 0) {
        throw std::invalid_argument("hyper_connection: unsupported stream/hidden/low-rank geometry");
    }
}

} // namespace

std::size_t hyper_connection_mix_workspace_capacity_bytes(std::int32_t streams,
                                                          std::int32_t hidden,
                                                          std::int32_t low_rank,
                                                          std::int32_t min_tokens,
                                                          std::int32_t max_tokens) {
    require_geometry(streams, hidden, low_rank);
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("hyper_connection: invalid token interval");
    }
    const std::size_t width = static_cast<std::size_t>(streams) * hidden;
    const std::size_t tokens = static_cast<std::size_t>(max_tokens);
    // normalized [width,T], low-rank [low_rank,T], gate logits [width,T], the inverse RMS
    // [streams,T] and the inject shares [streams,streams,T]; 256-byte rounded. W8 projections
    // add the down projection's sliced dots on the narrow rounds and one dequantised matrix on
    // the wide ones; the capacity covers them whatever the weights' format.
    const std::size_t per_stream = static_cast<std::size_t>(streams) * tokens * sizeof(float);
    std::size_t bytes = round_256(width * tokens * 2) +
                        round_256(static_cast<std::size_t>(low_rank) * tokens * 2) +
                        round_256(width * tokens * 2) + round_256(per_stream) +
                        round_256(per_stream * streams) + 5 * 256;
    if (min_tokens <= kW8DirectTokens) {
        const std::size_t narrow = std::min<std::size_t>(tokens, kW8DirectTokens);
        bytes += round_256(static_cast<std::size_t>(w8_slices(static_cast<std::int32_t>(width))) *
                           narrow * low_rank * sizeof(float)) + 256;
    }
    if (max_tokens > kW8DirectTokens || low_rank > 2 * kW8SliceK) {
        bytes += round_256(width * static_cast<std::size_t>(low_rank) * 2) + 256;
    }
    return bytes;
}

void hyper_connection_norm(const Tensor& residual, const Tensor& norm, std::int32_t streams,
                           float eps, Tensor& normalized, cudaStream_t stream) {
    const std::int32_t width  = residual.ne[0];
    const std::int32_t tokens = residual.ne[1];
    if (streams < 1 || (width % streams) != 0) {
        throw std::invalid_argument("hyper_connection: residual width is not a stream multiple");
    }
    if (!(eps > 0.0F)) { throw std::invalid_argument("hyper_connection: eps must be positive"); }
    require_contiguous(residual, DType::BF16, width, tokens, "residual");
    require_contiguous(normalized, DType::BF16, width, tokens, "normalized");
    if (norm.dtype != DType::FP32 || norm.ne[0] != width || norm.numel() != width ||
        norm.data == nullptr) {
        throw std::invalid_argument("hyper_connection: norm must be FP32 [streams*hidden]");
    }
    if (streams > kMaxStreams) { throw std::invalid_argument("hyper_connection: too many streams"); }
    if (((width / streams) % kNormVec) != 0) {
        throw std::invalid_argument("hyper_connection: stream width must be a multiple of 8");
    }
    const std::int32_t stream_hidden = width / streams;
    const unsigned norm_blocks       = static_cast<unsigned>(tokens) * streams;
    if (stream_hidden <= kThreads * kNormVec) {
        stream_norm_kernel<false, 0, true, false><<<norm_blocks, kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(residual.data), static_cast<const float*>(norm.data),
            nullptr, stream_hidden, streams, eps, static_cast<__nv_bfloat16*>(normalized.data),
            nullptr, nullptr);
    } else {
        stream_norm_kernel<false, 0, false, false><<<norm_blocks, kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(residual.data), static_cast<const float*>(norm.data),
            nullptr, stream_hidden, streams, eps, static_cast<__nv_bfloat16*>(normalized.data),
            nullptr, nullptr);
    }
    CUDA_CHECK(cudaGetLastError());
}

// Decode rounds are a handful of tokens, and the W8 mixer otherwise launches a sliced down
// projection, a slice reduction, an up projection and finish_kernel. At four streams those
// four short grids do not fill the GPU, and a step runs the mixer twice per layer. This path
// keeps the same BF16-rounded weights and the same silu / sigmoid rounding as those kernels,
// and folds each projection together with the epilogue that used to be its own launch.
// LUMENFOLD_HC_DECODE_MIX=0 keeps the sliced kernels.

bool w8_decode_mix_allowed() {
    static const bool allowed = [] {
        const char* raw = std::getenv("LUMENFOLD_HC_DECODE_MIX");
        return raw == nullptr || *raw == '\0' || std::string(raw) != "0";
    }();
    return allowed;
}

__device__ __forceinline__ void warp_sum(float& value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    }
}

__device__ __forceinline__ void load_w8_raw(const std::uint8_t* code_row,
                                            const std::uint8_t* scale_row, int kk, uint2& packed,
                                            std::uint16_t& scale_bits) {
    packed     = *reinterpret_cast<const uint2*>(code_row + kk);
    scale_bits = *reinterpret_cast<const std::uint16_t*>(scale_row + (kk >> 5) * 2);
}

__device__ __forceinline__ void decode_w8_eight(uint2 packed, std::uint16_t scale_bits,
                                                float w[8]) {
    const float scale = __half2float(__ushort_as_half(scale_bits));
    const float2 p0   = bf16x2_bits_to_float2(detail::w8_small_t_bf16_pair_from_s8(packed.x & 0xffffu, scale));
    const float2 p1   = bf16x2_bits_to_float2(detail::w8_small_t_bf16_pair_from_s8(packed.x >> 16, scale));
    const float2 p2   = bf16x2_bits_to_float2(detail::w8_small_t_bf16_pair_from_s8(packed.y & 0xffffu, scale));
    const float2 p3   = bf16x2_bits_to_float2(detail::w8_small_t_bf16_pair_from_s8(packed.y >> 16, scale));
    w[0]              = p0.x;
    w[1]              = p0.y;
    w[2]              = p1.x;
    w[3]              = p1.y;
    w[4]              = p2.x;
    w[5]              = p2.y;
    w[6]              = p3.x;
    w[7]              = p3.y;
}

__device__ __forceinline__ void load_w8_eight(const std::uint8_t* code_row,
                                              const std::uint8_t* scale_row, int kk, float w[8]) {
    uint2 packed;
    std::uint16_t scale_bits;
    load_w8_raw(code_row, scale_row, kk, packed, scale_bits);
    decode_w8_eight(packed, scale_bits, w);
}

__device__ __forceinline__ float dot8(const float w[8], uint4 xv) {
    const float2 a = bf16x2_bits_to_float2(xv.x);
    const float2 b = bf16x2_bits_to_float2(xv.y);
    const float2 c = bf16x2_bits_to_float2(xv.z);
    const float2 d = bf16x2_bits_to_float2(xv.w);
    float sum      = 0.0F;
    sum            = fmaf(w[0], a.x, sum);
    sum            = fmaf(w[1], a.y, sum);
    sum            = fmaf(w[2], b.x, sum);
    sum            = fmaf(w[3], b.y, sum);
    sum            = fmaf(w[4], c.x, sum);
    sum            = fmaf(w[5], c.y, sum);
    sum            = fmaf(w[6], d.x, sum);
    sum            = fmaf(w[7], d.y, sum);
    return sum;
}

// 2D CTA grid over (low-rank row, token tile): KWarps K-split warps read weights once per
// token tile of up to Chunk tokens without register pressure or multi-pass loops.
template <int KWarps, int Chunk, bool UsePdl = true>
__global__ void __launch_bounds__(KWarps * 32) w8_down_silu_decode(
    const std::uint8_t* __restrict__ codes, const std::uint8_t* __restrict__ scales, int n, int k,
    int padded_k, const __nv_bfloat16* __restrict__ x, int tokens, float silu_scale,
    __nv_bfloat16* __restrict__ low) {
    static_assert(Chunk >= 1 && Chunk <= 16);
    const int row = static_cast<int>(blockIdx.x);
    const int t0  = static_cast<int>(blockIdx.y) * Chunk;
    if (row >= n || t0 >= tokens) {
        if constexpr (UsePdl) { pdl::trigger_dependents(); }
        return;
    }
    const int active = tokens - t0 < Chunk ? tokens - t0 : Chunk;
    const int tid    = static_cast<int>(threadIdx.x);
    const int lane   = tid & 31;
    const int warp   = tid >> 5;
    const std::uint8_t* code_row  = codes + static_cast<std::int64_t>(row) * padded_k;
    const std::uint8_t* scale_row = scales + static_cast<std::int64_t>(row) * (padded_k / 32) * 2;
    __shared__ float smem[KWarps][Chunk];

    const int first_kk = tid * 8;
    uint2 first_packed{};
    std::uint16_t first_scale = 0;
    if (first_kk < k) {
        load_w8_raw(code_row, scale_row, first_kk, first_packed, first_scale);
    }
    if constexpr (UsePdl) { pdl::wait_for_dependencies(); }

    float acc[Chunk] = {};
    uint2 cur_packed         = first_packed;
    std::uint16_t cur_scale  = first_scale;
#pragma unroll 2
    for (int kk = first_kk; kk < k; kk += KWarps * 256) {
        uint2 next_packed{};
        std::uint16_t next_scale = 0;
        const int next_kk        = kk + KWarps * 256;
        if (next_kk < k) {
            load_w8_raw(code_row, scale_row, next_kk, next_packed, next_scale);
        }
        float w[8];
        decode_w8_eight(cur_packed, cur_scale, w);
#pragma unroll
        for (int ti = 0; ti < Chunk; ++ti) {
            if (ti >= active) { break; }
            const uint4 xv = *reinterpret_cast<const uint4*>(
                x + static_cast<std::int64_t>(t0 + ti) * k + kk);
            acc[ti] += dot8(w, xv);
        }
        cur_packed = next_packed;
        cur_scale  = next_scale;
    }
#pragma unroll
    for (int ti = 0; ti < Chunk; ++ti) {
        if (ti >= active) { break; }
        warp_sum(acc[ti]);
        if (lane == 0) { smem[warp][ti] = acc[ti]; }
    }
    __syncthreads();
    if constexpr (UsePdl) { pdl::trigger_dependents(); }
    if (warp == 0 && lane < active) {
        float total = 0.0F;
#pragma unroll
        for (int w = 0; w < KWarps; ++w) { total += smem[w][lane]; }
        const float rounded = __bfloat162float(__float2bfloat16_rn(total));
        low[static_cast<std::int64_t>(t0 + lane) * n + row] =
            __float2bfloat16_rn(silu(rounded * silu_scale));
    }
}

// Tensor Core MMA up-projection + stream mix epilogue for small batches (`T = 2..64`, `S = 4`).
// One 128-thread CTA covers 16 hidden indices x 4 streams (64 gate rows -> 1 warp per stream),
// reading `up` once across `TT` tokens (8, 16, or 32) instead of 2..6 scalar passes, while
// prefetching Stage 0 weights and `gamma` before `pdl::wait_for_dependencies()`.
template <int TT>
__global__ void __launch_bounds__(128) w8_up_finish_small_t_kernel(
    const __nv_bfloat16* __restrict__ low, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, int rank, int padded_k,
    const __nv_bfloat16* __restrict__ residual, const float* __restrict__ gamma,
    const float* __restrict__ inv, const float* __restrict__ inject_partial, int hidden, int tokens,
    __nv_bfloat16* __restrict__ mixed, float* __restrict__ inject) {
    static_assert(TT == 8 || TT == 16 || TT == 32);
    constexpr int S             = 4;
    constexpr int kHidden       = 16;
    constexpr int kK            = 32;
    constexpr int kStride       = kK + 8;
    constexpr int kW8CodeStride = kK + 16;
    constexpr int kNt           = TT / 8;

    __shared__ __align__(16) std::uint8_t Cs[2][S * kHidden * kW8CodeStride];
    __shared__ float Ss[2][S * kHidden];
    __shared__ __align__(16) __nv_bfloat16 Bs[2][TT * kStride];
    __shared__ __align__(16) __nv_bfloat16 sh_logits[TT][kHidden][S];
    __shared__ float sh_gamma[S][kHidden];
    __shared__ float sh_inv[TT][S];

    const int tid          = static_cast<int>(threadIdx.x);
    const int lane         = tid & 31;
    const int warp         = tid >> 5; // 1 warp owns 1 stream s = 0..3
    const int gid          = lane >> 2;
    const int lid          = lane & 3;
    const int d0           = static_cast<int>(blockIdx.x) * kHidden;
    const int t0           = static_cast<int>(blockIdx.y) * TT;
    const int active       = tokens - t0 < TT ? tokens - t0 : TT;
    const int width        = S * hidden;
    const int scale_stride = padded_k / kK;
    const auto* scales_u16 = reinterpret_cast<const std::uint16_t*>(scales);

    if (tid < S * kHidden) {
        const int s        = tid >> 4;
        const int d_loc    = tid & 15;
        sh_gamma[s][d_loc] = gamma[static_cast<std::int64_t>(s) * hidden + d0 + d_loc];
    }

    auto stage_weights = [&](int buf, int step_idx) {
        const int k0 = step_idx * kK;
        { // 64 rows x two 16B chunks = 128 chunks = 1 chunk/thread
            const int row   = tid >> 1;
            const int piece = tid & 1;
            const int s     = row >> 4;
            const int d_loc = row & 15;
            cp_async<16, Cache::cg>(&Cs[buf][row * kW8CodeStride + piece * 16],
                                    codes + static_cast<std::int64_t>(s * hidden + d0 + d_loc) *
                                                padded_k +
                                        k0 + piece * 16);
        }
        if (tid < S * kHidden) {
            const int s     = tid >> 4;
            const int d_loc = tid & 15;
            Ss[buf][tid]    = __half2float(__ushort_as_half(
                __ldg(scales_u16 + static_cast<std::int64_t>(s * hidden + d0 + d_loc) * scale_stride +
                      step_idx)));
        }
    };
    auto stage_acts = [&](int buf, int step_idx) {
        const int k0 = step_idx * kK;
        if (tid < TT * 4) {
            const int t      = tid >> 2;
            const int piece  = tid & 3;
            const bool valid = t0 + t < tokens;
            cp_async_zfill<16, Cache::cg>(
                &Bs[buf][t * kStride + 8 * piece],
                low + (valid ? static_cast<std::int64_t>(t0 + t) * rank + k0 + 8 * piece : 0),
                valid ? 16 : 0);
        }
    };

    stage_weights(0, 0);
    pdl::wait_for_dependencies();

    if (tid < active * S) {
        const int ti  = tid >> 2;
        const int s   = tid & 3;
        sh_inv[ti][s] = inv[static_cast<std::int64_t>(t0 + ti) * S + s];
    }
    stage_acts(0, 0);
    cp_commit();

    float acc[kNt][4] = {};
    const int steps   = rank / kK;
    const int s       = warp;
    const int r0      = s * kHidden + gid;
    const int r1      = r0 + 8;
    const int col2    = 2 * lid;
    for (int step = 0; step < steps; ++step) {
        const int buf = step & 1;
        cp_wait<0>();
        __syncthreads();
        if (step + 1 < steps) {
            stage_weights(buf ^ 1, step + 1);
            stage_acts(buf ^ 1, step + 1);
        }
        cp_commit();
#pragma unroll
        for (int kk = 0; kk < kK; kk += 16) {
            const float sc0 = Ss[buf][r0];
            const float sc1 = Ss[buf][r1];
            const unsigned a0 = detail::w8_small_t_bf16_pair_from_s8(
                *reinterpret_cast<const std::uint16_t*>(&Cs[buf][r0 * kW8CodeStride + kk + col2]),
                sc0);
            const unsigned a1 = detail::w8_small_t_bf16_pair_from_s8(
                *reinterpret_cast<const std::uint16_t*>(&Cs[buf][r1 * kW8CodeStride + kk + col2]),
                sc1);
            const unsigned a2 = detail::w8_small_t_bf16_pair_from_s8(
                *reinterpret_cast<const std::uint16_t*>(
                    &Cs[buf][r0 * kW8CodeStride + kk + 8 + col2]),
                sc0);
            const unsigned a3 = detail::w8_small_t_bf16_pair_from_s8(
                *reinterpret_cast<const std::uint16_t*>(
                    &Cs[buf][r1 * kW8CodeStride + kk + 8 + col2]),
                sc1);
            if constexpr (kNt == 1) {
                unsigned b0, b1;
                const int t = lane & 7;
                ldmatrix_x2(b0, b1,
                            smem_addr(&Bs[buf][t * kStride + kk + ((lane >> 3) & 1) * 8]));
                mma_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b0, b1);
            } else {
#pragma unroll
                for (int nt_pair = 0; nt_pair < kNt / 2; ++nt_pair) {
                    unsigned b[4];
                    const int m = lane >> 3;
                    const int t = 16 * nt_pair + (m >> 1) * 8 + (lane & 7);
                    ldmatrix_x4(b[0], b[1], b[2], b[3],
                                smem_addr(&Bs[buf][t * kStride + kk + (m & 1) * 8]));
                    mma_bf16(acc[2 * nt_pair][0], acc[2 * nt_pair][1], acc[2 * nt_pair][2],
                             acc[2 * nt_pair][3], a0, a1, a2, a3, b[0], b[1]);
                    mma_bf16(acc[2 * nt_pair + 1][0], acc[2 * nt_pair + 1][1],
                             acc[2 * nt_pair + 1][2], acc[2 * nt_pair + 1][3], a0, a1, a2, a3,
                             b[2], b[3]);
                }
            }
        }
    }

#pragma unroll
    for (int nt = 0; nt < kNt; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int ti = 8 * nt + 2 * lid + (e & 1);
            if (ti < active) {
                const int d_loc          = gid + 8 * (e >> 1);
                sh_logits[ti][d_loc][s] = __float2bfloat16_rn(acc[nt][e]);
            }
        }
    }
    __syncthreads();
    pdl::trigger_dependents();

    constexpr float mean_scale = 1.0F / static_cast<float>(S);
    for (int idx = tid; idx < active * kHidden; idx += 128) {
        const int ti             = idx >> 4;
        const int d_loc          = idx & 15;
        const int t              = t0 + ti;
        const int d              = d0 + d_loc;
        const auto* res_t        = residual + static_cast<std::int64_t>(t) * width;
        float sum                = 0.0F;
#pragma unroll
        for (int st = 0; st < S; ++st) {
            const float logit = __bfloat162float(sh_logits[ti][d_loc][st]);
            const float n_val = __bfloat162float(res_t[static_cast<std::int64_t>(st) * hidden + d]) *
                                sh_inv[ti][st] * sh_gamma[st][d_loc];
            sum = fmaf(sigmoid(logit), n_val, sum);
        }
        mixed[static_cast<std::int64_t>(t) * hidden + d] = __float2bfloat16_rn(sum * mean_scale);
    }

    if (blockIdx.x == 0 && inject != nullptr) {
        for (int idx = tid; idx < active * S; idx += 128) {
            const int tl  = idx >> 2;
            const int row = idx & 3;
            const int t   = t0 + tl;
            float total   = 0.0F;
#pragma unroll
            for (int st = 0; st < S; ++st) {
                total += inject_partial[(static_cast<std::int64_t>(t) * S + st) * S + row];
            }
            inject[static_cast<std::int64_t>(t) * S + row] = 2.0F * sigmoid(total * mean_scale);
        }
    }
}

// 2D CTA grid over (hidden/8, token tile), Chunk <= 8: stages `low`, `inv`, `gamma`, and
// `residual` coalesced in shared memory, prefetches weight rows across streams concurrently while
// awaiting PDL, and coalesces `mixed` output stores to 16-byte `uint4` writes.
template <int Chunk, bool kSingleLowTile, bool UsePdl = true>
__global__ void __launch_bounds__(256) w8_up_finish_decode(
    const __nv_bfloat16* __restrict__ low, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, int rank, int padded_k,
    const __nv_bfloat16* __restrict__ residual, const float* __restrict__ gamma,
    const float* __restrict__ inv, const float* __restrict__ inject_partial, int hidden, int tokens,
    __nv_bfloat16* __restrict__ mixed, float* __restrict__ inject) {
    static_assert(Chunk >= 1 && Chunk <= 8);
    constexpr int S          = 4;
    constexpr int kRows      = 8;
    constexpr int kLowTile   = 256;
    constexpr int kPrefetchS = (kSingleLowTile && Chunk > 4) ? 2 : S;

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int d0   = static_cast<int>(blockIdx.x) * kRows;
    const int d    = d0 + warp;
    const int t0   = static_cast<int>(blockIdx.y) * Chunk;
    if (t0 >= tokens) {
        if constexpr (UsePdl) { pdl::trigger_dependents(); }
        return;
    }
    const int active       = tokens - t0 < Chunk ? tokens - t0 : Chunk;
    const int width        = S * hidden;
    const int scale_stride = (padded_k / 32) * 2;

    __shared__ __align__(16) uint4 sh_low[Chunk][kLowTile / 8];
    __shared__ float sh_inv[Chunk][S];
    __shared__ float sh_gamma[S][kRows];
    __shared__ __align__(16) __nv_bfloat16 sh_res[Chunk][S][kRows];
    __shared__ __align__(16) __nv_bfloat16 sh_mixed[Chunk][kRows];

    if (tid < S * kRows) {
        const int s = tid / kRows;
        const int r = tid - s * kRows;
        sh_gamma[s][r] =
            (d0 + r < hidden) ? gamma[static_cast<std::int64_t>(s) * hidden + d0 + r] : 0.0F;
    }
    const int tile0_k = rank < kLowTile ? rank : kLowTile;
    uint2 first_code[kPrefetchS]{};
    std::uint16_t first_scale[kPrefetchS]{};
    if (d < hidden && lane * 8 < tile0_k) {
#pragma unroll
        for (int s = 0; s < kPrefetchS; ++s) {
            const int row = s * hidden + d;
            load_w8_raw(codes + static_cast<std::int64_t>(row) * padded_k,
                        scales + static_cast<std::int64_t>(row) * scale_stride, lane * 8,
                        first_code[s], first_scale[s]);
        }
    }
    if constexpr (UsePdl) { pdl::wait_for_dependencies(); }

    if (tid < active * S) {
        const int ti  = tid / S;
        const int s   = tid - ti * S;
        sh_inv[ti][s] = inv[static_cast<std::int64_t>(t0 + ti) * S + s];
    }
    if (d0 + kRows <= hidden) {
        if (tid < active * S) {
            const int ti = tid / S;
            const int s  = tid - ti * S;
            *reinterpret_cast<uint4*>(&sh_res[ti][s][0]) = *reinterpret_cast<const uint4*>(
                residual + static_cast<std::int64_t>(t0 + ti) * width +
                static_cast<std::int64_t>(s) * hidden + d0);
        }
    } else if (tid < active * S * kRows) {
        const int rem = tid / kRows;
        const int r   = tid - rem * kRows;
        const int ti  = rem / S;
        const int s   = rem - ti * S;
        sh_res[ti][s][r] = (d0 + r < hidden)
                               ? residual[static_cast<std::int64_t>(t0 + ti) * width +
                                          static_cast<std::int64_t>(s) * hidden + d0 + r]
                               : __float2bfloat16(0.0F);
    }
    const int k0_vecs = tile0_k >> 3;
    for (int idx = tid; idx < active * k0_vecs; idx += 256) {
        const int ti = idx / k0_vecs;
        const int kv = idx - ti * k0_vecs;
        sh_low[ti][kv] = *reinterpret_cast<const uint4*>(
            low + static_cast<std::int64_t>(t0 + ti) * rank + kv * 8);
    }
    __syncthreads();

    if constexpr (kSingleLowTile) {
        if (d < hidden) {
            float my_sum = 0.0F;
            if constexpr (Chunk <= 4) {
                float acc[S][Chunk] = {};
                if (lane * 8 < tile0_k) {
                    uint4 xv[Chunk];
#pragma unroll
                    for (int ti = 0; ti < Chunk; ++ti) {
                        if (ti < active) { xv[ti] = sh_low[ti][lane]; }
                    }
#pragma unroll
                    for (int s = 0; s < S; ++s) {
                        float w[8];
                        decode_w8_eight(first_code[s], first_scale[s], w);
#pragma unroll
                        for (int ti = 0; ti < Chunk; ++ti) {
                            if (ti >= active) { break; }
                            acc[s][ti] = dot8(w, xv[ti]);
                        }
                    }
                }
#pragma unroll
                for (int s = 0; s < S; ++s) {
                    float raw_logit = 0.0F;
#pragma unroll
                    for (int ti = 0; ti < Chunk; ++ti) {
                        if (ti >= active) { break; }
                        warp_sum(acc[s][ti]);
                        if (lane == ti) { raw_logit = acc[s][ti]; }
                    }
                    if (lane < active) {
                        const float logit = __bfloat162float(__float2bfloat16_rn(raw_logit));
                        const float n_val = __bfloat162float(sh_res[lane][s][warp]) *
                                            sh_inv[lane][s] * sh_gamma[s][warp];
                        my_sum = fmaf(sigmoid(logit), n_val, my_sum);
                    }
                }
            } else {
#pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    uint2 pc[2]{};
                    std::uint16_t ps[2]{};
                    if (pair == 0) {
                        pc[0] = first_code[0];
                        ps[0] = first_scale[0];
                        pc[1] = first_code[1];
                        ps[1] = first_scale[1];
                    } else if (lane * 8 < tile0_k) {
#pragma unroll
                        for (int p = 0; p < 2; ++p) {
                            const int row = (2 + p) * hidden + d;
                            load_w8_raw(codes + static_cast<std::int64_t>(row) * padded_k,
                                        scales + static_cast<std::int64_t>(row) * scale_stride,
                                        lane * 8, pc[p], ps[p]);
                        }
                    }
                    float acc[2][Chunk] = {};
                    if (lane * 8 < tile0_k) {
                        uint4 xv[Chunk];
#pragma unroll
                        for (int ti = 0; ti < Chunk; ++ti) {
                            if (ti < active) { xv[ti] = sh_low[ti][lane]; }
                        }
#pragma unroll
                        for (int p = 0; p < 2; ++p) {
                            float w[8];
                            decode_w8_eight(pc[p], ps[p], w);
#pragma unroll
                            for (int ti = 0; ti < Chunk; ++ti) {
                                if (ti >= active) { break; }
                                acc[p][ti] = dot8(w, xv[ti]);
                            }
                        }
                    }
#pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        const int s     = pair * 2 + p;
                        float raw_logit = 0.0F;
#pragma unroll
                        for (int ti = 0; ti < Chunk; ++ti) {
                            if (ti >= active) { break; }
                            warp_sum(acc[p][ti]);
                            if (lane == ti) { raw_logit = acc[p][ti]; }
                        }
                        if (lane < active) {
                            const float logit = __bfloat162float(__float2bfloat16_rn(raw_logit));
                            const float n_val = __bfloat162float(sh_res[lane][s][warp]) *
                                                sh_inv[lane][s] * sh_gamma[s][warp];
                            my_sum = fmaf(sigmoid(logit), n_val, my_sum);
                        }
                    }
                }
            }
            if (lane < active) {
                sh_mixed[lane][warp] = __float2bfloat16_rn(my_sum * (1.0F / static_cast<float>(S)));
            }
        }
    } else {
        float acc[S][Chunk] = {};
        for (int k0 = 0; k0 < rank; k0 += kLowTile) {
            const int tile_k = rank - k0 < kLowTile ? rank - k0 : kLowTile;
            if (k0 > 0) {
                __syncthreads();
                const int k_vecs = tile_k >> 3;
                for (int idx = tid; idx < active * k_vecs; idx += 256) {
                    const int ti = idx / k_vecs;
                    const int kv = idx - ti * k_vecs;
                    sh_low[ti][kv] = *reinterpret_cast<const uint4*>(
                        low + static_cast<std::int64_t>(t0 + ti) * rank + k0 + kv * 8);
                }
                __syncthreads();
            }
            if (d < hidden && lane * 8 < tile_k) {
                uint4 xv[Chunk];
#pragma unroll
                for (int ti = 0; ti < Chunk; ++ti) {
                    if (ti < active) { xv[ti] = sh_low[ti][lane]; }
                }
#pragma unroll
                for (int s = 0; s < S; ++s) {
                    float w[8];
                    if (k0 == 0) {
                        decode_w8_eight(first_code[s], first_scale[s], w);
                    } else {
                        const int row = s * hidden + d;
                        load_w8_eight(codes + static_cast<std::int64_t>(row) * padded_k,
                                      scales + static_cast<std::int64_t>(row) * scale_stride,
                                      k0 + lane * 8, w);
                    }
#pragma unroll
                    for (int ti = 0; ti < Chunk; ++ti) {
                        if (ti >= active) { break; }
                        acc[s][ti] += dot8(w, xv[ti]);
                    }
                }
            }
        }
        if (d < hidden) {
            float my_sum = 0.0F;
#pragma unroll
            for (int s = 0; s < S; ++s) {
                float raw_logit = 0.0F;
#pragma unroll
                for (int ti = 0; ti < Chunk; ++ti) {
                    if (ti >= active) { break; }
                    warp_sum(acc[s][ti]);
                    if (lane == ti) { raw_logit = acc[s][ti]; }
                }
                if (lane < active) {
                    const float logit = __bfloat162float(__float2bfloat16_rn(raw_logit));
                    const float n_val = __bfloat162float(sh_res[lane][s][warp]) *
                                        sh_inv[lane][s] * sh_gamma[s][warp];
                    my_sum = fmaf(sigmoid(logit), n_val, my_sum);
                }
            }
            if (lane < active) {
                sh_mixed[lane][warp] = __float2bfloat16_rn(my_sum * (1.0F / static_cast<float>(S)));
            }
        }
    }

    __syncthreads();
    if constexpr (UsePdl) { pdl::trigger_dependents(); }
    if (d0 + kRows <= hidden) {
        if (tid < active) {
            *reinterpret_cast<uint4*>(mixed + static_cast<std::int64_t>(t0 + tid) * hidden + d0) =
                *reinterpret_cast<const uint4*>(&sh_mixed[tid][0]);
        }
    } else if (tid < active * kRows) {
        const int ti = tid / kRows;
        const int r  = tid - ti * kRows;
        if (d0 + r < hidden) {
            mixed[static_cast<std::int64_t>(t0 + ti) * hidden + d0 + r] = sh_mixed[ti][r];
        }
    }
    if (blockIdx.x == 0 && inject != nullptr) {
        constexpr float mean_scale = 1.0F / static_cast<float>(S);
        const int tile_out         = active * S;
        for (int idx = tid; idx < tile_out; idx += 256) {
            const int tl  = idx / S;
            const int row = idx - tl * S;
            const int t   = t0 + tl;
            float total   = 0.0F;
#pragma unroll
            for (int s = 0; s < S; ++s) {
                total += inject_partial[(static_cast<std::int64_t>(t) * S + s) * S + row];
            }
            inject[static_cast<std::int64_t>(t) * S + row] = 2.0F * sigmoid(total * mean_scale);
        }
    }
}

void launch_w8_decode_mix(const HyperConnectionWeights& weights, const Tensor& normalized,
                          const Tensor& low, const __nv_bfloat16* residual, const float* gamma,
                          const float* inv, const float* shares, std::int32_t hidden,
                          std::int32_t low_rank, std::int32_t tokens, Tensor& mixed, float* inject,
                          cudaStream_t stream) {
    const float silu_scale = 1.0F / 4.0F;
    const int up_x         = (hidden + 7) / 8;
    const bool single_tile = low_rank <= 256;
    const bool use_up_mma = tokens >= 2 && (hidden % 16) == 0 && (low_rank % 32) == 0 &&
                            (weights.up.padded_shape[1] % 32) == 0 &&
                            (reinterpret_cast<std::uintptr_t>(weights.up.qdata) & 15u) == 0 &&
                            up_finish_allowed();
    const auto launch_down = [&]<int DownChunk>() {
        constexpr int kDownWarps = 8;
        const dim3 down_grid(static_cast<unsigned>(low_rank),
                             static_cast<unsigned>((tokens + DownChunk - 1) / DownChunk));
        if constexpr (DownChunk == 1) {
            w8_down_silu_decode<kDownWarps, DownChunk, false>
                <<<down_grid, dim3(kDownWarps * 32), 0, stream>>>(
                    static_cast<const std::uint8_t*>(weights.down.qdata),
                    static_cast<const std::uint8_t*>(weights.down.scales), low_rank, weights.down.k,
                    weights.down.padded_shape[1], static_cast<const __nv_bfloat16*>(normalized.data),
                    tokens, silu_scale, static_cast<__nv_bfloat16*>(low.data));
            CUDA_CHECK(cudaGetLastError());
        } else {
            CUDA_CHECK(pdl::launch_dependent(
                {down_grid, dim3(kDownWarps * 32), 0, stream},
                w8_down_silu_decode<kDownWarps, DownChunk, true>,
                static_cast<const std::uint8_t*>(weights.down.qdata),
                static_cast<const std::uint8_t*>(weights.down.scales), low_rank, weights.down.k,
                weights.down.padded_shape[1], static_cast<const __nv_bfloat16*>(normalized.data),
                tokens, silu_scale, static_cast<__nv_bfloat16*>(low.data)));
        }
    };
    const auto launch_up_simt = [&]<int UpChunk>() {
        const dim3 up_grid(static_cast<unsigned>(up_x),
                           static_cast<unsigned>((tokens + UpChunk - 1) / UpChunk));
        if constexpr (UpChunk == 1) {
            auto* up_kernel = single_tile ? w8_up_finish_decode<UpChunk, true, false>
                                          : w8_up_finish_decode<UpChunk, false, false>;
            up_kernel<<<up_grid, dim3(256), 0, stream>>>(
                static_cast<const __nv_bfloat16*>(low.data),
                static_cast<const std::uint8_t*>(weights.up.qdata),
                static_cast<const std::uint8_t*>(weights.up.scales), low_rank,
                weights.up.padded_shape[1], residual, gamma, inv, shares, hidden, tokens,
                static_cast<__nv_bfloat16*>(mixed.data), inject);
            CUDA_CHECK(cudaGetLastError());
        } else {
            auto* up_kernel = single_tile ? w8_up_finish_decode<UpChunk, true, true>
                                          : w8_up_finish_decode<UpChunk, false, true>;
            CUDA_CHECK(pdl::launch_dependent(
                {up_grid, dim3(256), 0, stream}, up_kernel,
                static_cast<const __nv_bfloat16*>(low.data),
                static_cast<const std::uint8_t*>(weights.up.qdata),
                static_cast<const std::uint8_t*>(weights.up.scales), low_rank,
                weights.up.padded_shape[1], residual, gamma, inv, shares, hidden, tokens,
                static_cast<__nv_bfloat16*>(mixed.data), inject));
        }
    };
    const auto launch_up_mma = [&]<int UpTT>() {
        const dim3 up_grid(static_cast<unsigned>(hidden / 16),
                           static_cast<unsigned>((tokens + UpTT - 1) / UpTT));
        CUDA_CHECK(pdl::launch_dependent(
            {up_grid, dim3(128), 0, stream}, w8_up_finish_small_t_kernel<UpTT>,
            static_cast<const __nv_bfloat16*>(low.data),
            static_cast<const std::uint8_t*>(weights.up.qdata),
            static_cast<const std::uint8_t*>(weights.up.scales), low_rank,
            weights.up.padded_shape[1], residual, gamma, inv, shares, hidden, tokens,
            static_cast<__nv_bfloat16*>(mixed.data), inject));
    };

    if (tokens == 1) {
        launch_down.template operator()<1>();
        launch_up_simt.template operator()<1>();
    } else if (tokens == 2) {
        launch_down.template operator()<2>();
        if (use_up_mma) { launch_up_mma.template operator()<8>(); }
        else { launch_up_simt.template operator()<2>(); }
    } else if (tokens <= 4) {
        launch_down.template operator()<4>();
        if (use_up_mma) { launch_up_mma.template operator()<8>(); }
        else { launch_up_simt.template operator()<4>(); }
    } else if (tokens <= 8) {
        launch_down.template operator()<8>();
        if (use_up_mma) { launch_up_mma.template operator()<8>(); }
        else { launch_up_simt.template operator()<8>(); }
    } else if (tokens <= 16) {
        launch_down.template operator()<16>();
        if (use_up_mma) { launch_up_mma.template operator()<16>(); }
        else { launch_up_simt.template operator()<8>(); }
    } else {
        launch_down.template operator()<16>();
        if (use_up_mma) { launch_up_mma.template operator()<32>(); }
        else { launch_up_simt.template operator()<8>(); }
    }
}

void hyper_connection_mix(const Tensor& residual, const HyperConnectionWeights& weights,
                          std::int32_t streams, float eps, Tensor& mixed, Tensor* inject,
                          WorkspaceArena& workspace, cudaStream_t stream) {
    const std::int32_t width    = residual.ne[0];
    const std::int32_t tokens   = residual.ne[1];
    const std::int32_t low_rank = weights.down.n;
    if (streams < 1 || (width % streams) != 0) {
        throw std::invalid_argument("hyper_connection: residual width is not a stream multiple");
    }
    const std::int32_t hidden = width / streams;
    require_geometry(streams, hidden, low_rank);
    if (!(eps > 0.0F)) { throw std::invalid_argument("hyper_connection: eps must be positive"); }
    require_contiguous(residual, DType::BF16, width, tokens, "residual");
    require_contiguous(mixed, DType::BF16, hidden, tokens, "mixed");
    if (weights.norm.dtype != DType::FP32 || weights.norm.ne[0] != width ||
        weights.norm.numel() != width || weights.norm.data == nullptr) {
        throw std::invalid_argument("hyper_connection: norm must be FP32 [streams*hidden]");
    }
    require_projection_weight(weights.down, low_rank, width, "down");
    require_projection_weight(weights.up, width, low_rank, "up");
    const bool has_inject = weights.inject.n != 0;
    if (has_inject) { require_bf16_weight(weights.inject, streams, width, "inject"); }
    if (inject != nullptr) {
        if (!has_inject) {
            throw std::invalid_argument("hyper_connection: inject requested without inject rows");
        }
        require_contiguous(*inject, DType::FP32, streams, tokens, "inject");
    }

    auto scope        = workspace.scope();
    Tensor normalized = workspace.alloc(DType::BF16, {width, tokens});
    Tensor low        = workspace.alloc(DType::BF16, {low_rank, tokens});
    Tensor inv        = workspace.alloc(DType::FP32, {streams, tokens});
    Tensor shares{};
    if (inject != nullptr) { shares = workspace.alloc(DType::FP32, {streams * streams, tokens}); }

    const unsigned norm_blocks = static_cast<unsigned>(tokens) * streams;
    const auto* residual_data  = static_cast<const __nv_bfloat16*>(residual.data);
    const auto* gamma          = static_cast<const float*>(weights.norm.data);
    const bool single_chunk    = hidden <= kThreads * kNormVec;
    const bool trigger_norm_pdl = tokens > 1;
    const pdl::LaunchConfig norm_launch{dim3(norm_blocks), dim3(kThreads), 0, stream};
    const auto launch_stream_norm = [&]<bool kInject, int kStreams, bool kSingle>() {
        const auto* inject_rows =
            kInject ? static_cast<const __nv_bfloat16*>(weights.inject.qdata) : nullptr;
        auto* norm_out  = static_cast<__nv_bfloat16*>(normalized.data);
        auto* inv_out   = static_cast<float*>(inv.data);
        auto* share_out = kInject ? static_cast<float*>(shares.data) : nullptr;
        if (trigger_norm_pdl) {
            CUDA_CHECK(pdl::launch_dependent(
                norm_launch, stream_norm_kernel<kInject, kStreams, kSingle, true>,
                residual_data, gamma, inject_rows, hidden, streams, eps, norm_out, inv_out,
                share_out));
        } else {
            CUDA_CHECK(pdl::launch_dependent(
                norm_launch, stream_norm_kernel<kInject, kStreams, kSingle, false>,
                residual_data, gamma, inject_rows, hidden, streams, eps, norm_out, inv_out,
                share_out));
        }
    };
    if (inject != nullptr) {
        if (streams == 4) { // Qwen3.8-Flash-Next
            if (single_chunk) {
                launch_stream_norm.template operator()<true, 4, true>();
            } else {
                launch_stream_norm.template operator()<true, 4, false>();
            }
        } else {
            if (single_chunk) {
                launch_stream_norm.template operator()<true, 0, true>();
            } else {
                launch_stream_norm.template operator()<true, 0, false>();
            }
        }
    } else {
        if (streams == 4) {
            if (single_chunk) {
                launch_stream_norm.template operator()<false, 4, true>();
            } else {
                launch_stream_norm.template operator()<false, 4, false>();
            }
        } else {
            if (single_chunk) {
                launch_stream_norm.template operator()<false, 0, true>();
            } else {
                launch_stream_norm.template operator()<false, 0, false>();
            }
        }
    }
    CUDA_CHECK(cudaGetLastError());
    if (streams == 4 && tokens > 0 && tokens <= kW8DirectTokens && is_w8(weights.down) &&
        is_w8(weights.up) &&
        (weights.down.k % 8) == 0 && (weights.up.k % 8) == 0 && w8_decode_mix_allowed()) {
        launch_w8_decode_mix(weights, normalized, low, residual_data, gamma,
                             static_cast<const float*>(inv.data),
                             inject != nullptr ? static_cast<const float*>(shares.data) : nullptr,
                             hidden, low_rank, tokens, mixed,
                             inject != nullptr ? static_cast<float*>(inject->data) : nullptr,
                             stream);
        return;
    }
    const std::int64_t low_count = static_cast<std::int64_t>(low_rank) * tokens;
    const float low_scale        = 1.0F / static_cast<float>(streams);
    const std::int32_t slices = w8_slices(width);
    static const std::int32_t down_mma_max = [] {
        const char* raw = std::getenv("LUMENFOLD_HC_DOWN_MMA_MAX");
        if (raw != nullptr && *raw != '\0') { return std::atoi(raw); }
        return 256;
    }();
    if (w8_direct(weights.down, tokens, slices)) {
        Tensor dots = workspace.alloc(DType::FP32, {low_rank, tokens * slices});
        w8_projection(weights.down, normalized, slices, static_cast<float*>(dots.data), nullptr,
                      stream);
        w8_low_finish_kernel<<<grid_for(low_count), kThreads, 0, stream>>>(
            static_cast<const float*>(dots.data), slices, low_count, low_scale,
            static_cast<__nv_bfloat16*>(low.data));
        CUDA_CHECK(cudaGetLastError());
    } else if (tokens <= down_mma_max && is_w8(weights.down) && (low_rank % 16) == 0 &&
               (width % 32) == 0 && (weights.down.padded_shape[1] % 32) == 0 &&
               (reinterpret_cast<std::uintptr_t>(weights.down.qdata) & 15u) == 0) {
        const auto launch_down_mma = [&]<int kDownN>() {
            const dim3 grid(static_cast<unsigned>(low_rank / 16),
                            static_cast<unsigned>((tokens + kDownN - 1) / kDownN));
            CUDA_CHECK(pdl::launch_dependent(
                {grid, dim3(128), 0, stream}, w8_down_silu_mma_prefill_kernel<kDownN>,
                static_cast<const __nv_bfloat16*>(normalized.data),
                static_cast<const std::uint8_t*>(weights.down.qdata),
                static_cast<const std::uint8_t*>(weights.down.scales), low_rank, width,
                weights.down.padded_shape[1], tokens, low_scale,
                static_cast<__nv_bfloat16*>(low.data)));
        };
        if (tokens <= 256) { launch_down_mma.template operator()<32>(); }
        else { launch_down_mma.template operator()<64>(); }
    } else {
        cublaslt_projection(weights.down, normalized, low, workspace, stream);
        silu_scale_kernel<<<grid_for(low_count), kThreads, 0, stream>>>(
            static_cast<__nv_bfloat16*>(low.data), low_count, low_scale);
        CUDA_CHECK(cudaGetLastError());
    }
    const float* share_ptr = inject != nullptr ? static_cast<const float*>(shares.data) : nullptr;
    if (streams == 4 && is_w8(weights.up) && tokens >= kUpW8MinTokens && (hidden % kUpHidden) == 0 &&
        (low_rank % kUpK) == 0 && (weights.up.padded_shape[1] % kUpK) == 0 &&
        (reinterpret_cast<std::uintptr_t>(weights.up.qdata) & 15u) == 0 && up_finish_allowed()) {
        const dim3 grid(static_cast<unsigned>(hidden / kUpHidden),
                        static_cast<unsigned>((tokens + kUpTokens - 1) / kUpTokens));
        CUDA_CHECK(pdl::launch_dependent(
            {grid, dim3(256), 0, stream}, w8_up_finish_kernel,
            static_cast<const __nv_bfloat16*>(low.data),
            static_cast<const std::uint8_t*>(weights.up.qdata),
            static_cast<const std::uint8_t*>(weights.up.scales), residual_data, gamma,
            static_cast<const float*>(inv.data), share_ptr, hidden, low_rank,
            weights.up.padded_shape[1], tokens, static_cast<__nv_bfloat16*>(mixed.data),
            inject != nullptr ? static_cast<float*>(inject->data) : nullptr));
        return;
    }
    if (streams == 4 && !is_w8(weights.up) && tokens >= kUpMinTokens && (hidden % kUpHidden) == 0 &&
        (low_rank % kUpK) == 0 && up_finish_allowed()) {
        const dim3 grid(static_cast<unsigned>(hidden / kUpHidden),
                        static_cast<unsigned>((tokens + kUpTokens - 1) / kUpTokens));
        CUDA_CHECK(pdl::launch_dependent(
            {grid, dim3(256), 0, stream}, up_finish_kernel,
            static_cast<const __nv_bfloat16*>(low.data),
            static_cast<const __nv_bfloat16*>(weights.up.qdata), residual_data, gamma,
            static_cast<const float*>(inv.data), share_ptr, hidden, low_rank, tokens,
            static_cast<__nv_bfloat16*>(mixed.data),
            inject != nullptr ? static_cast<float*>(inject->data) : nullptr));
        return;
    }
    Tensor gate = workspace.alloc(DType::BF16, {width, tokens});
    if (w8_direct(weights.up, tokens, 1)) {
        w8_projection(weights.up, low, 1, nullptr, static_cast<__nv_bfloat16*>(gate.data), stream);
    } else {
        cublaslt_projection(weights.up, low, gate, workspace, stream);
    }
    const dim3 finish_grid(static_cast<unsigned>(tokens),
                           static_cast<unsigned>((hidden + kThreads - 1) / kThreads));
    finish_kernel<<<finish_grid, kThreads, 0, stream>>>(
        residual_data, gamma, static_cast<const __nv_bfloat16*>(gate.data),
        static_cast<const float*>(inv.data), share_ptr, hidden, streams,
        static_cast<__nv_bfloat16*>(mixed.data),
        inject != nullptr ? static_cast<float*>(inject->data) : nullptr);
    CUDA_CHECK(cudaGetLastError());
}

void hyper_connection_combine(const Tensor& block_output, const Tensor& inject, Tensor& residual,
                              cudaStream_t stream) {
    hyper_connection_combine(block_output, nullptr, inject, residual, stream);
}

void hyper_connection_combine(const Tensor& block_output, const float* extra, const Tensor& inject,
                              Tensor& residual, cudaStream_t stream) {
    const std::int32_t width   = residual.ne[0];
    const std::int32_t tokens  = residual.ne[1];
    const std::int32_t streams = inject.ne[0];
    if (streams < 1 || streams > kMaxStreams || (width % streams) != 0) {
        throw std::invalid_argument("hyper_connection: combine stream count is invalid");
    }
    const std::int32_t hidden = width / streams;
    require_contiguous(residual, DType::BF16, width, tokens, "residual");
    require_contiguous(block_output, DType::BF16, hidden, tokens, "block_output");
    require_contiguous(inject, DType::FP32, streams, tokens, "inject");
    const std::int64_t count = static_cast<std::int64_t>(width) * tokens;
    const bool extra_aligned =
        extra == nullptr || (reinterpret_cast<std::uintptr_t>(extra) & 15u) == 0;
    if ((hidden % 8) == 0 && extra_aligned) {
        constexpr int kCombineThreads = 128;
        const std::int64_t vec_count  = count >> 3;
        const unsigned vec_blocks     =
            static_cast<unsigned>((vec_count + kCombineThreads - 1) / kCombineThreads);
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(vec_blocks), dim3(kCombineThreads), 0, stream}, combine_vec8_kernel, extra,
            static_cast<const __nv_bfloat16*>(block_output.data),
            static_cast<const float*>(inject.data), hidden / 8, streams, vec_count,
            static_cast<__nv_bfloat16*>(residual.data)));
    } else {
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(grid_for(count)), dim3(kThreads), 0, stream}, combine_kernel, extra,
            static_cast<const __nv_bfloat16*>(block_output.data),
            static_cast<const float*>(inject.data), hidden, streams, count,
            static_cast<__nv_bfloat16*>(residual.data)));
    }
}

void broadcast_streams(const Tensor& source, std::int32_t streams, Tensor& residual,
                       cudaStream_t stream) {
    const std::int32_t hidden = source.ne[0];
    const std::int32_t tokens = source.ne[1];
    if (streams < 1 || streams > kMaxStreams) {
        throw std::invalid_argument("hyper_connection: broadcast stream count is invalid");
    }
    require_contiguous(source, DType::BF16, hidden, tokens, "source");
    require_contiguous(residual, DType::BF16, hidden * streams, tokens, "residual");
    const std::int64_t count = static_cast<std::int64_t>(hidden) * streams * tokens;
    broadcast_kernel<<<grid_for(count), kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(source.data), hidden, streams, count,
        static_cast<__nv_bfloat16*>(residual.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace sinfer::ops
