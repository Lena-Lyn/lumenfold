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
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>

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

__device__ __forceinline__ unsigned hc_ld_acquire_u32(const unsigned* p) {
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

template <int kBlockThreads = kThreads>
__device__ __forceinline__ float block_sum(float value, float* scratch) {
    // scratch holds one float per warp; the result is broadcast to every thread.
    value          = warp_reduce_sum(value);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    __syncthreads();
    if (lane == 0) { scratch[warp] = value; }
    __syncthreads();
    float total = 0.0F;
    constexpr int kBlockWarps = kBlockThreads / 32;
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
template <bool kInject, int kStreams = 0, bool kSingleChunk = false, bool kTriggerDownstream = true,
          bool kCombine = false, int kBlockThreads = kThreads, bool kWriteNorm = true,
          bool kWriteNormI8 = false>
__global__ void __launch_bounds__(kBlockThreads, kBlockThreads == 256 ? 2 : 1)
    stream_norm_kernel(const __nv_bfloat16* residual, const float* __restrict__ gamma,
                       const __nv_bfloat16* __restrict__ inject_weight, int hidden, int streams,
                       float eps, __nv_bfloat16* __restrict__ normalized,
                       float* __restrict__ inv_out, float* __restrict__ inject_partial,
                       const __nv_bfloat16* __restrict__ combine_block_output = nullptr,
                       const float* __restrict__ combine_extra = nullptr,
                       const float* __restrict__ combine_inject = nullptr,
                       __nv_bfloat16* residual_out = nullptr,
                       std::int8_t* __restrict__ norm_i8 = nullptr,
                       __half* __restrict__ norm_scales = nullptr) {
    __shared__ float scratch[kBlockThreads / 32];
    constexpr int kRows = kStreams > 0 ? kStreams : kMaxStreams;
    __shared__ float warp_shares[kRows][kBlockThreads / 32];
    const int token  = static_cast<int>(blockIdx.x) / streams;
    const int stream = static_cast<int>(blockIdx.x) - token * streams;
    const int width  = hidden * streams;
    const int chunks = hidden / kNormVec; // hidden % kNormVec == 0, checked by the launchers
    const int tid    = static_cast<int>(threadIdx.x);
    const std::int64_t base =
        static_cast<std::int64_t>(token) * width + static_cast<std::int64_t>(stream) * hidden;
    const __nv_bfloat16* x    = residual + base;
    const float* stream_gamma = gamma + static_cast<std::int64_t>(stream) * hidden;
    float combine_weight      = 0.0F;
    const auto apply_combine_chunk = [&](int d, uint4 res_vec) -> uint4 {
        const std::int64_t blk_idx = static_cast<std::int64_t>(token) * hidden + d;
        const uint4 blk_vec =
            *reinterpret_cast<const uint4*>(combine_block_output + blk_idx);
        float4 e0{}, e1{};
        if (combine_extra != nullptr) {
            e0 = *reinterpret_cast<const float4*>(combine_extra + blk_idx);
            e1 = *reinterpret_cast<const float4*>(combine_extra + blk_idx + 4);
        }
        const auto* rp = reinterpret_cast<const __nv_bfloat162*>(&res_vec);
        const auto* bp = reinterpret_cast<const __nv_bfloat162*>(&blk_vec);
        uint4 out_vec;
        auto* op          = reinterpret_cast<__nv_bfloat162*>(&out_vec);
        const float ex[8] = {e0.x, e0.y, e0.z, e0.w, e1.x, e1.y, e1.z, e1.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 rv = __bfloat1622float2(rp[j]);
            const float2 bv = __bfloat1622float2(bp[j]);
            const float b0  = combine_extra != nullptr ? bv.x + ex[2 * j] : bv.x;
            const float b1  = combine_extra != nullptr ? bv.y + ex[2 * j + 1] : bv.y;
            op[j] = __floats2bfloat162_rn(rv.x + combine_weight * b0, rv.y + combine_weight * b1);
        }
        *reinterpret_cast<uint4*>(residual_out + base + d) = out_vec;
        return out_vec;
    };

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
        if constexpr (kCombine) {
            combine_weight = combine_inject[static_cast<std::int64_t>(token) * streams + stream];
        }
        if (tid < chunks) {
            const int d   = tid * kNormVec;
            single_packed = *reinterpret_cast<const uint4*>(x + d);
            if constexpr (kCombine) {
                single_packed = apply_combine_chunk(d, single_packed);
            }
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
        if constexpr (kCombine) {
            combine_weight = combine_inject[static_cast<std::int64_t>(token) * streams + stream];
        }
        for (int first = 0; first < chunks; first += kBlockThreads * kNormChunks) {
            uint4 packed[kNormChunks];
#pragma unroll
            for (int c = 0; c < kNormChunks; ++c) {
                const int chunk = first + c * kBlockThreads + tid;
                if (chunk < chunks) {
                    const int d = chunk * kNormVec;
                    packed[c]   = *reinterpret_cast<const uint4*>(x + d);
                    if constexpr (kCombine) { packed[c] = apply_combine_chunk(d, packed[c]); }
                } else {
                    packed[c] = make_uint4(0U, 0U, 0U, 0U);
                }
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
    const float total = block_sum<kBlockThreads>(sum_sq, scratch);
    const float inv   = rsqrtf(total / static_cast<float>(hidden) + eps);
    if (inv_out != nullptr && tid == 0) { inv_out[blockIdx.x] = inv; }

    float dots[kRows] = {};
    if constexpr (kSingleChunk) {
        float v_i8[kWriteNormI8 ? kNormVec : 1] = {};
        float group_max                         = 0.0F;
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
                if constexpr (kWriteNorm) {
                    out_pairs[i]  = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);
                }
                if constexpr (kWriteNormI8) {
                    v_i8[2 * i]     = v[2 * i];
                    v_i8[2 * i + 1] = v[2 * i + 1];
                    group_max = fmaxf(group_max, fmaxf(fabsf(v[2 * i]), fabsf(v[2 * i + 1])));
                }
            }
            if constexpr (kWriteNorm) { *reinterpret_cast<uint4*>(normalized + base + d) = out; }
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
        if constexpr (kWriteNormI8) {
            group_max = fmaxf(group_max, __shfl_xor_sync(0xffffffffU, group_max, 1));
            group_max = fmaxf(group_max, __shfl_xor_sync(0xffffffffU, group_max, 2));
            if (tid < chunks) {
                const int d       = tid * kNormVec;
                const float inv_q = group_max > 0.0F ? 127.0F / group_max : 0.0F;
                std::int8_t q[kNormVec];
#pragma unroll
                for (int j = 0; j < kNormVec; ++j) {
                    q[j] = static_cast<std::int8_t>(
                        __float2int_rn(fminf(fmaxf(v_i8[j] * inv_q, -127.0F), 127.0F)));
                }
                uint2 qvec{};
                __builtin_memcpy(&qvec, q, sizeof(qvec));
                *reinterpret_cast<uint2*>(norm_i8 + base + d) = qvec;
                if ((tid & 3) == 0) {
                    const std::int64_t grp = (static_cast<std::int64_t>(stream) * hidden + d) >> 5;
                    norm_scales[static_cast<std::int64_t>(token) * (width >> 5) + grp] =
                        __float2half(group_max > 0.0F ? group_max * (1.0F / 127.0F) : 1.0F);
                }
            }
        }
    } else {
        for (int first = 0; first < chunks; first += kBlockThreads * kNormChunks) {
            uint4 packed[kNormChunks];
            float4 scale[kNormChunks][2];
            uint4 rows[kInject ? kNormChunks : 1][kInject ? kRows : 1];
#pragma unroll
            for (int c = 0; c < kNormChunks; ++c) {
                const int chunk = first + c * kBlockThreads + tid;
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
            float v_i8[kWriteNormI8 ? kNormChunks : 1][kWriteNormI8 ? kNormVec : 1] = {};
            float group_max[kWriteNormI8 ? kNormChunks : 1]                        = {};
#pragma unroll
            for (int c = 0; c < kNormChunks; ++c) {
                const int chunk = first + c * kBlockThreads + tid;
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
                    if constexpr (kWriteNorm) {
                        out_pairs[i]  = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);
                    }
                    if constexpr (kWriteNormI8) {
                        v_i8[c][2 * i]     = v[2 * i];
                        v_i8[c][2 * i + 1] = v[2 * i + 1];
                        group_max[c] =
                            fmaxf(group_max[c], fmaxf(fabsf(v[2 * i]), fabsf(v[2 * i + 1])));
                    }
                }
                if constexpr (kWriteNorm) {
                    *reinterpret_cast<uint4*>(normalized + base + chunk * kNormVec) = out;
                }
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
            if constexpr (kWriteNormI8) {
#pragma unroll
                for (int c = 0; c < kNormChunks; ++c) {
                    float gmax = group_max[c];
                    gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffU, gmax, 1));
                    gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffU, gmax, 2));
                    const int chunk = first + c * kBlockThreads + tid;
                    if (chunk < chunks) {
                        const int d       = chunk * kNormVec;
                        const float inv_q = gmax > 0.0F ? 127.0F / gmax : 0.0F;
                        std::int8_t q[kNormVec];
#pragma unroll
                        for (int j = 0; j < kNormVec; ++j) {
                            q[j] = static_cast<std::int8_t>(
                                __float2int_rn(fminf(fmaxf(v_i8[c][j] * inv_q, -127.0F), 127.0F)));
                        }
                        uint2 qvec{};
                        __builtin_memcpy(&qvec, q, sizeof(qvec));
                        *reinterpret_cast<uint2*>(norm_i8 + base + d) = qvec;
                        if ((tid & 3) == 0) {
                            const std::int64_t grp =
                                (static_cast<std::int64_t>(stream) * hidden + d) >> 5;
                            norm_scales[static_cast<std::int64_t>(token) * (width >> 5) + grp] =
                                __float2half(gmax > 0.0F ? gmax * (1.0F / 127.0F) : 1.0F);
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
            for (int w = 0; w < kBlockThreads / 32; ++w) { share += warp_shares[tid][w]; }
            inject_partial[static_cast<std::int64_t>(blockIdx.x) * streams + tid] = share;
        }
    }
    if constexpr (kTriggerDownstream) {
        __threadfence();
        __syncthreads();
        pdl::trigger_dependents();
    }
}

constexpr int kHcNormRingSlots  = 16;
constexpr int kHcNormMaxEntries = 64;
constexpr int kHcNormMaxSplits  = 32;

struct alignas(128) HcNormSlot {
    unsigned arrive;
    unsigned exit;
    float partial_sq[kHcNormMaxSplits];
    float partial_inj[kHcNormMaxSplits * kMaxStreams];
};

struct HcNormDevState {
    std::atomic<bool> ready{false};
    bool ok = false;
    HcNormSlot* ring = nullptr;
    std::atomic<std::uint32_t> slot{0};
};
HcNormDevState g_hc_norm_dev[16];
std::mutex g_hc_norm_mu;

bool ensure_hc_norm_device(cudaStream_t stream, HcNormSlot** base_out = nullptr,
                           bool allow_init = true) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        (void)cudaGetLastError();
        return false;
    }
    HcNormDevState& d = g_hc_norm_dev[dev];
    if (!d.ready.load(std::memory_order_acquire)) {
        if (!allow_init) { return false; }
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        if (stream != nullptr && cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
            cap_status != cudaStreamCaptureStatusNone) {
            return false;
        }
        std::lock_guard<std::mutex> lock(g_hc_norm_mu);
        if (!d.ready.load(std::memory_order_relaxed)) {
            HcNormSlot* ptr = nullptr;
            const std::size_t bytes =
                static_cast<std::size_t>(kHcNormRingSlots) * kHcNormMaxEntries * sizeof(HcNormSlot);
            const bool ok =
                cudaMalloc(reinterpret_cast<void**>(&ptr), bytes) == cudaSuccess &&
                cudaMemset(ptr, 0, bytes) == cudaSuccess;
            if (!ok && ptr != nullptr) {
                (void)cudaFree(ptr);
                ptr = nullptr;
            }
            (void)cudaGetLastError();
            d.ring = ptr;
            d.ok   = ok;
            d.ready.store(true, std::memory_order_release);
        }
    }
    if (!d.ok) { return false; }
    if (base_out != nullptr) {
        const std::uint32_t idx =
            d.slot.fetch_add(1u, std::memory_order_relaxed) % kHcNormRingSlots;
        *base_out = d.ring + static_cast<std::size_t>(idx) * kHcNormMaxEntries;
    }
    return true;
}

// Multi-CTA warp-split RMSNorm + inject dot for small token counts (`tokens * streams < 64`),
// raising T=1 stream_norm occupancy from 4 CTAs (2.3% GPU) to 64..128 CTAs with 1 warp/CTA.
template <bool kInject, int kStreams, bool kTriggerDownstream, bool kCombine, bool kWriteNorm>
__global__ void __launch_bounds__(32) stream_norm_split_kernel(
    const __nv_bfloat16* residual, const float* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ inject_weight, int hidden, int streams, float eps,
    int k_splits, HcNormSlot* __restrict__ slots, __nv_bfloat16* __restrict__ normalized,
    float* __restrict__ inv_out, float* __restrict__ inject_partial,
    const __nv_bfloat16* __restrict__ combine_block_output = nullptr,
    const float* __restrict__ combine_extra = nullptr,
    const float* __restrict__ combine_inject = nullptr,
    __nv_bfloat16* residual_out = nullptr) {
    constexpr int kRows = kStreams > 0 ? kStreams : kMaxStreams;
    const int split     = static_cast<int>(blockIdx.x);
    const int ts        = static_cast<int>(blockIdx.y);
    const int token     = ts / streams;
    const int stream    = ts - token * streams;
    const int lane      = static_cast<int>(threadIdx.x) & 31;
    const int width     = hidden * streams;
    const int chunks    = hidden / kNormVec;
    const int split_ch  = chunks / k_splits; // exact divisor, <= 32
    const int chunk0    = split * split_ch;
    const std::int64_t base =
        static_cast<std::int64_t>(token) * width + static_cast<std::int64_t>(stream) * hidden;
    const __nv_bfloat16* x    = residual + base;
    const float* stream_gamma = gamma + static_cast<std::int64_t>(stream) * hidden;
    HcNormSlot* slot          = slots + ts;

    float4 g0{}, g1{};
    uint4 inj_rows[kInject ? kRows : 1];
    const bool active = lane < split_ch;
    const int d       = (chunk0 + lane) * kNormVec;
    if (active) {
        g0 = __ldg(reinterpret_cast<const float4*>(stream_gamma + d));
        g1 = __ldg(reinterpret_cast<const float4*>(stream_gamma + d + 4));
        if constexpr (kInject) {
            const __nv_bfloat16* col = inject_weight + static_cast<std::int64_t>(stream) * hidden + d;
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
                if (kStreams > 0 || r < streams) {
                    inj_rows[r] =
                        __ldg(reinterpret_cast<const uint4*>(col + static_cast<std::int64_t>(r) * width));
                }
            }
        }
    }
    pdl::wait_for_dependencies();

    float combine_weight = 0.0F;
    if constexpr (kCombine) {
        combine_weight = combine_inject[static_cast<std::int64_t>(token) * streams + stream];
    }

    uint4 packed = make_uint4(0U, 0U, 0U, 0U);
    float sum_sq = 0.0F;
    if (active) {
        packed = *reinterpret_cast<const uint4*>(x + d);
        if constexpr (kCombine) {
            const std::int64_t blk_idx = static_cast<std::int64_t>(token) * hidden + d;
            const uint4 blk_vec =
                *reinterpret_cast<const uint4*>(combine_block_output + blk_idx);
            float4 e0{}, e1{};
            if (combine_extra != nullptr) {
                e0 = *reinterpret_cast<const float4*>(combine_extra + blk_idx);
                e1 = *reinterpret_cast<const float4*>(combine_extra + blk_idx + 4);
            }
            const auto* rp    = reinterpret_cast<const __nv_bfloat162*>(&packed);
            const auto* bp    = reinterpret_cast<const __nv_bfloat162*>(&blk_vec);
            const float ex[8] = {e0.x, e0.y, e0.z, e0.w, e1.x, e1.y, e1.z, e1.w};
            uint4 out_vec;
            auto* op = reinterpret_cast<__nv_bfloat162*>(&out_vec);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 rv = __bfloat1622float2(rp[j]);
                const float2 bv = __bfloat1622float2(bp[j]);
                const float b0  = combine_extra != nullptr ? bv.x + ex[2 * j] : bv.x;
                const float b1  = combine_extra != nullptr ? bv.y + ex[2 * j + 1] : bv.y;
                op[j] = __floats2bfloat162_rn(rv.x + combine_weight * b0,
                                              rv.y + combine_weight * b1);
            }
            *reinterpret_cast<uint4*>(residual_out + base + d) = out_vec;
            packed                                             = out_vec;
        }
        const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&packed);
#pragma unroll
        for (int i = 0; i < kNormVec / 2; ++i) {
            const float2 v = __bfloat1622float2(pairs[i]);
            sum_sq         = fmaf(v.x, v.x, sum_sq);
            sum_sq         = fmaf(v.y, v.y, sum_sq);
        }
    }
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0) {
        slot->partial_sq[split] = sum_sq;
        __threadfence();
        asm volatile("red.release.gpu.global.add.u32 [%0], 1;" : : "l"(&slot->arrive) : "memory");
        while (hc_ld_acquire_u32(&slot->arrive) < static_cast<unsigned>(k_splits)) {}
    }
    __syncwarp();

    const float my_sq = (lane < k_splits) ? slot->partial_sq[lane] : 0.0F;
    const float total = warp_reduce_sum(my_sq);
    const float inv   = rsqrtf(total / static_cast<float>(hidden) + eps);
    if (inv_out != nullptr && split == 0 && lane == 0) { inv_out[ts] = inv; }

    float dots[kRows] = {};
    if (active) {
        const auto* pairs     = reinterpret_cast<const __nv_bfloat162*>(&packed);
        const float gv[8]     = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
        float v[kNormVec];
        uint4 out;
        auto* out_pairs = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
        for (int i = 0; i < kNormVec / 2; ++i) {
            const float2 pair = __bfloat1622float2(pairs[i]);
            v[2 * i]          = pair.x * inv * gv[2 * i];
            v[2 * i + 1]      = pair.y * inv * gv[2 * i + 1];
            if constexpr (kWriteNorm) {
                out_pairs[i] = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);
            }
        }
        if constexpr (kWriteNorm) { *reinterpret_cast<uint4*>(normalized + base + d) = out; }
        if constexpr (kInject) {
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
                if (kStreams > 0 || r < streams) {
                    const auto* weight = reinterpret_cast<const __nv_bfloat162*>(&inj_rows[r]);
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
    if constexpr (kInject) {
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            if (kStreams > 0 || r < streams) {
                const float share = warp_reduce_sum(dots[r]);
                if (lane == 0) { slot->partial_inj[split * streams + r] = share; }
            }
        }
    }
    __threadfence();
    __syncwarp();

    bool is_last = false;
    if (lane == 0) {
        unsigned prev = 0;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                     : "=r"(prev)
                     : "l"(&slot->exit)
                     : "memory");
        is_last = (prev == static_cast<unsigned>(k_splits - 1));
    }
    is_last = __shfl_sync(0xffffffffU, is_last ? 1 : 0, 0) != 0;
    if (is_last) {
        if constexpr (kInject) {
            if (lane < streams) {
                float tot = 0.0F;
                for (int s = 0; s < k_splits; ++s) {
                    tot += slot->partial_inj[s * streams + lane];
                }
                inject_partial[static_cast<std::int64_t>(ts) * streams + lane] = tot;
            }
        }
        __syncwarp();
        if (lane == 0) {
            slot->arrive = 0u;
            slot->exit   = 0u;
            __threadfence();
        }
    }
    __syncwarp();
    if constexpr (kTriggerDownstream) { pdl::trigger_dependents(); }
}

template <bool kInject, int kStreams, bool kTriggerDownstream, bool kCombine, bool kWriteNorm>
bool try_launch_stream_norm_split(
    const __nv_bfloat16* residual, const float* gamma, const __nv_bfloat16* inject_weight,
    std::int32_t hidden, std::int32_t streams, std::int32_t tokens, float eps,
    __nv_bfloat16* normalized, float* inv_out, float* inject_partial,
    const __nv_bfloat16* combine_block_output, const float* combine_extra,
    const float* combine_inject, __nv_bfloat16* residual_out, cudaStream_t stream) {
    const std::int32_t ts = tokens * streams;
    if (tokens > 16 || ts <= 0 || ts >= 64 || streams > kMaxStreams || (hidden % kNormVec) != 0 ||
        ((reinterpret_cast<std::uintptr_t>(residual) & 15u) != 0) ||
        ((reinterpret_cast<std::uintptr_t>(gamma) & 15u) != 0)) {
        return false;
    }
    const std::int32_t chunks = hidden / kNormVec;
    int k_splits              = 0;
    for (const int cand : {32, 16, 8, 4, 2}) {
        if (ts * cand <= 128 && (chunks % cand) == 0 && (chunks / cand) <= 32) {
            k_splits = cand;
            break;
        }
    }
    if (k_splits < 2) { return false; }
    HcNormSlot* slots = nullptr;
    if (!ensure_hc_norm_device(stream, &slots, true)) { return false; }
    const dim3 grid(static_cast<unsigned>(k_splits), static_cast<unsigned>(ts));
    if constexpr (kTriggerDownstream) {
        CUDA_CHECK(pdl::launch_dependent(
            {grid, dim3(32), 0, stream},
            stream_norm_split_kernel<kInject, kStreams, true, kCombine, kWriteNorm>, residual,
            gamma, inject_weight, hidden, streams, eps, k_splits, slots, normalized, inv_out,
            inject_partial, combine_block_output, combine_extra, combine_inject, residual_out));
    } else {
        stream_norm_split_kernel<kInject, kStreams, false, kCombine, kWriteNorm>
            <<<grid, 32, 0, stream>>>(
                residual, gamma, inject_weight, hidden, streams, eps, k_splits, slots, normalized,
                inv_out, inject_partial, combine_block_output, combine_extra, combine_inject,
                residual_out);
        CUDA_CHECK(cudaGetLastError());
    }
    return true;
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
template <int kDownM, int kDownN, bool kFuseNorm>
__global__ __launch_bounds__((kDownM == 64 || kDownN == 64) ? 256 : 128) void
w8_down_silu_mma_prefill_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, const float* __restrict__ gamma,
    const float* __restrict__ inv, int hidden, int low_rank, int width, int padded_width,
    int tokens, float silu_scale, __nv_bfloat16* __restrict__ low) {
    static_assert((kDownM == 16 && (kDownN == 32 || kDownN == 64)) ||
                  (kDownM == 64 && kDownN == 32));
    static_assert(!(kFuseNorm && kDownM == 64 && kDownN == 64));
    constexpr int kDownK        = 32;
    constexpr int kBStride      = kDownK + 8;  // 40 BF16s (80B): conflict-free ldmatrix
    constexpr int kW8CodeStride = kDownK + 16; // 48B: 16B cp.async + conflict-free reads
    constexpr int kMw           = kDownM / 16; // 1 or 4 warps across M
    constexpr int kNw           = (kDownM == 64) ? 2 : (kDownN / 8); // 2, 4, or 8 warps across N
    constexpr int kThreads      = kMw * kNw * 32;
    constexpr int kNPerWarp     = kDownN / kNw; // 8 (M=16,N=32) or 16 (M=64,N=32 / M=16,N=64)
    constexpr int kNt           = kNPerWarp / 8;

    struct SharedBlock {
        union {
            struct {
                std::uint8_t codes[2][kDownM * kW8CodeStride];
                float scales[2][kDownM];
                __nv_bfloat16 acts[2][kDownN * kBStride];
            } st;
            float ep[kDownN][kDownM + 1];
        } u;
        float inv[kFuseNorm ? kDownN : 1][kFuseNorm ? 4 : 1];
    };
    __shared__ __align__(16) SharedBlock sh;
    auto& Cs = sh.u.st.codes;
    auto& Ss = sh.u.st.scales;
    auto& Bs = sh.u.st.acts;

    const int tid          = static_cast<int>(threadIdx.x);
    const int lane         = tid & 31;
    const int warp         = tid >> 5;
    const int warp_m       = warp / kNw;
    const int warp_n       = warp - warp_m * kNw;
    const int gid          = lane >> 2;
    const int lid          = lane & 3;
    const int row0         = static_cast<int>(blockIdx.x) * kDownM;
    const int t0           = static_cast<int>(blockIdx.y) * kDownN;
    const int scale_stride = padded_width / kDownK;
    const auto* scales_u16 = reinterpret_cast<const std::uint16_t*>(scales);

    auto stage_weights = [&](int buf, int step_idx) {
        const int k0 = step_idx * kDownK;
        if (tid < kDownM * 2) {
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
        if constexpr (kFuseNorm) {
            constexpr int kActChunks = kDownN * 4;
            const int stream_idx     = k0 / hidden;
            for (int item = tid; item < kActChunks; item += kThreads) {
                const int t     = item >> 2;
                const int piece = item & 3;
                if (t0 + t < tokens) {
                    const float sc    = sh.inv[t][stream_idx];
                    const float4 g0   = __ldg(reinterpret_cast<const float4*>(gamma + k0 + 8 * piece));
                    const float4 g1   = __ldg(reinterpret_cast<const float4*>(gamma + k0 + 8 * piece + 4));
                    const uint4 rv    = *reinterpret_cast<const uint4*>(
                        x + static_cast<std::int64_t>(t0 + t) * width + k0 + 8 * piece);
                    const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&rv);
                    uint4 out;
                    auto* op          = reinterpret_cast<__nv_bfloat162*>(&out);
                    const float2 p0   = __bfloat1622float2(pairs[0]);
                    const float2 p1   = __bfloat1622float2(pairs[1]);
                    const float2 p2   = __bfloat1622float2(pairs[2]);
                    const float2 p3   = __bfloat1622float2(pairs[3]);
                    op[0] = __floats2bfloat162_rn(p0.x * sc * g0.x, p0.y * sc * g0.y);
                    op[1] = __floats2bfloat162_rn(p1.x * sc * g0.z, p1.y * sc * g0.w);
                    op[2] = __floats2bfloat162_rn(p2.x * sc * g1.x, p2.y * sc * g1.y);
                    op[3] = __floats2bfloat162_rn(p3.x * sc * g1.z, p3.y * sc * g1.w);
                    *reinterpret_cast<uint4*>(&Bs[buf][t * kBStride + 8 * piece]) = out;
                } else {
                    *reinterpret_cast<uint4*>(&Bs[buf][t * kBStride + 8 * piece]) =
                        make_uint4(0U, 0U, 0U, 0U);
                }
            }
        } else {
#pragma unroll
            for (int item = tid; item < kDownN * 4; item += kThreads) {
                const int t      = item >> 2;
                const int piece  = item & 3;
                const bool valid = t0 + t < tokens;
                cp_async_zfill<16, Cache::cg>(
                    &Bs[buf][t * kBStride + 8 * piece],
                    x + (valid ? static_cast<std::int64_t>(t0 + t) * width + k0 + 8 * piece : 0),
                    valid ? 16 : 0);
            }
        }
    };

    float acc[kNt][4] = {};
    const int steps   = width / kDownK;
    stage_weights(0, 0);
    pdl::wait_for_dependencies();
    if constexpr (kFuseNorm) {
        for (int i = tid; i < kDownN * 4; i += kThreads) {
            const int tl = i >> 2;
            const int s  = i & 3;
            sh.inv[tl][s] =
                (t0 + tl < tokens) ? inv[static_cast<std::int64_t>(t0 + tl) * 4 + s] : 0.0F;
        }
        __syncthreads();
    }
    stage_acts(0, 0);
    cp_commit();
    const int r0   = warp_m * 16 + gid;
    const int r1   = r0 + 8;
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
                const int t = warp_n * 16 + (m >> 1) * 8 + (lane & 7);
                ldmatrix_x4(b[0], b[1], b[2], b[3],
                            smem_addr(&Bs[buf][t * kBStride + kk + (m & 1) * 8]));
            } else {
                const int t = warp_n * 8 + (lane & 7);
                ldmatrix_x2(b[0], b[1],
                            smem_addr(&Bs[buf][t * kBStride + kk + ((lane >> 3) & 1) * 8]));
            }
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

    __syncthreads();
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int row_loc     = warp_m * 16 + gid + 8 * (e >> 1);
            const int tl          = warp_n * kNPerWarp + 8 * nt + 2 * lid + (e & 1);
            sh.u.ep[tl][row_loc]  = acc[nt][e];
        }
    }
    __syncthreads();
    const int active  = tokens - t0 < kDownN ? tokens - t0 : kDownN;
    const int row_loc = tid & (kDownM - 1);
    const int t_step  = tid / kDownM;
    constexpr int kTStride = kThreads / kDownM;
    for (int tl = t_step; tl < active; tl += kTStride) {
        const float dot = __bfloat162float(__float2bfloat16_rn(sh.u.ep[tl][row_loc]));
        low[static_cast<std::int64_t>(t0 + tl) * low_rank + row0 + row_loc] =
            __float2bfloat16_rn(silu(dot * silu_scale));
    }
    __threadfence();
    __syncthreads();
    pdl::trigger_dependents();
}

// High-throughput W8A8 IMMA (`m16n8k32 s8*s8->s32`) prefill down-projection + silu(bf16(dot) / streams)
// for `tokens > 256`, reading W8G32_F16S weights directly (zero BF16 weight expansion, zero cuBLASLt
// fallback) and per-32-group INT8 activations from `stream_norm_kernel<..., kWriteNormI8=true>`.
template <int BM, int BN, int WARPS_M, int WARPS_N>
__global__ __launch_bounds__(WARPS_M * WARPS_N * 32, 2) void
w8a8_imma_down_silu_kernel(const std::int8_t* __restrict__ codes,
                           const std::uint8_t* __restrict__ w_scales,
                           const std::int8_t* __restrict__ x_codes,
                           const __half* __restrict__ x_scales, int rows, int width,
                           int padded_width, int tokens, float silu_scale,
                           __nv_bfloat16* __restrict__ low) {
    static_assert(BM == 16 || BM == 32);
    static_assert(BN == 32 || BN == 64);
    static_assert(BM / WARPS_M == 16);
    constexpr int BK       = 64;
    constexpr int BK_PAD   = 80;
    constexpr int kThreads = WARPS_M * WARPS_N * 32;
    constexpr int kWarpN   = BN / WARPS_N;
    constexpr int kNi      = kWarpN / 8;
    static_assert(kNi == 1 || kNi == 2);

    union SharedStorage {
        struct {
            std::int8_t Ws[2][BM * BK_PAD];
            std::int8_t Xs[2][BN * BK_PAD];
            __half Sws[2][BM * 2];
            __half Sxs[2][BN * 2];
        } st;
        float ep[BN][BM + 1];
    };
    __shared__ __align__(16) SharedStorage sh;

    const int m0   = static_cast<int>(blockIdx.x) * BM;
    const int n0   = static_cast<int>(blockIdx.y) * BN;
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm   = (warp % WARPS_M) * 16;
    const int wn   = (warp / WARPS_M) * kWarpN;
    const int kg_w = padded_width >> 5;
    const int kg_x = width >> 5;
    const auto* w_scale_plane = reinterpret_cast<const __half*>(w_scales);

    const auto stage_weights = [&](int kt, int slot) {
        const int kbase = kt * BK;
        for (int i = tid; i < BM * 4; i += kThreads) {
            const int local  = i >> 2;
            const int col    = (i & 3) << 4;
            const bool valid = (m0 + local) < rows;
            cp_async_zfill<16, Cache::cg>(
                &sh.st.Ws[slot][local * BK_PAD + col],
                codes + (valid ? static_cast<std::int64_t>(m0 + local) * padded_width + kbase + col
                               : 0),
                valid ? 16 : 0);
        }
        for (int i = tid; i < BM * 2; i += kThreads) {
            const int local = i >> 1;
            const int grp   = i & 1;
            sh.st.Sws[slot][i] =
                (m0 + local < rows)
                    ? __ldg(w_scale_plane + static_cast<std::int64_t>(m0 + local) * kg_w + kt * 2 +
                            grp)
                    : __float2half(0.0F);
        }
    };
    const auto stage_acts = [&](int kt, int slot) {
        const int kbase = kt * BK;
        for (int i = tid; i < BN * 4; i += kThreads) {
            const int tok    = i >> 2;
            const int col    = (i & 3) << 4;
            const bool valid = (n0 + tok) < tokens;
            cp_async_zfill<16, Cache::cg>(
                &sh.st.Xs[slot][tok * BK_PAD + col],
                x_codes + (valid ? static_cast<std::int64_t>(n0 + tok) * width + kbase + col : 0),
                valid ? 16 : 0);
        }
        for (int i = tid; i < BN * 2; i += kThreads) {
            const int tok = i >> 1;
            const int grp = i & 1;
            sh.st.Sxs[slot][i] =
                (n0 + tok < tokens)
                    ? __ldg(x_scales + static_cast<std::int64_t>(n0 + tok) * kg_x + kt * 2 + grp)
                    : __float2half(0.0F);
        }
    };

    float acc[kNi][4] = {};
    const int nkt     = width / BK;
    stage_weights(0, 0);
    pdl::wait_for_dependencies();
    stage_acts(0, 0);
    cp_commit();

    const int gid = lane >> 2;
    const int lid = lane & 3;
    for (int kt = 0; kt < nkt; ++kt) {
        const int slot = kt & 1;
        cp_wait<0>();
        __syncthreads();
        if (kt + 1 < nkt) {
            stage_weights(kt + 1, slot ^ 1);
            stage_acts(kt + 1, slot ^ 1);
            cp_commit();
        }
#pragma unroll
        for (int group = 0; group < 2; ++group) {
            const int kb = group * 32;
            unsigned a[4];
            {
                const int local = wm + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int cofs  = kb + (lane >> 4) * 16;
                ldmatrix_x4(a[0], a[1], a[2], a[3],
                            smem_addr(&sh.st.Ws[slot][local * BK_PAD + cofs]));
            }
            const float ws0 = __half2float(sh.st.Sws[slot][(wm + gid) * 2 + group]);
            const float ws8 = __half2float(sh.st.Sws[slot][(wm + gid + 8) * 2 + group]);
#pragma unroll
            for (int ni = 0; ni < kNi; ++ni) {
                const int token0 = wn + ni * 8;
                unsigned b[2];
                {
                    const int tok  = token0 + (lane & 7);
                    const int cofs = kb + ((lane >> 3) & 1) * 16;
                    ldmatrix_x2(b[0], b[1], smem_addr(&sh.st.Xs[slot][tok * BK_PAD + cofs]));
                }
                int d[4] = {};
                mma_s8(d[0], d[1], d[2], d[3], a[0], a[1], a[2], a[3], b[0], b[1]);
                const float as0 = __half2float(sh.st.Sxs[slot][(token0 + lid * 2) * 2 + group]);
                const float as1 = __half2float(sh.st.Sxs[slot][(token0 + lid * 2 + 1) * 2 + group]);
                acc[ni][0] += static_cast<float>(d[0]) * (ws0 * as0);
                acc[ni][1] += static_cast<float>(d[1]) * (ws0 * as1);
                acc[ni][2] += static_cast<float>(d[2]) * (ws8 * as0);
                acc[ni][3] += static_cast<float>(d[3]) * (ws8 * as1);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int ni = 0; ni < kNi; ++ni) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int row_loc   = wm + gid + (q >= 2 ? 8 : 0);
            const int tl        = wn + ni * 8 + lid * 2 + (q & 1);
            sh.ep[tl][row_loc]  = acc[ni][q];
        }
    }
    __syncthreads();
    const int active       = tokens - n0 < BN ? tokens - n0 : BN;
    const int row_loc      = tid & (BM - 1);
    const int t_step       = tid / BM;
    constexpr int kTStride = kThreads / BM;
    if (m0 + row_loc < rows) {
        for (int tl = t_step; tl < active; tl += kTStride) {
            const float dot = __bfloat162float(__float2bfloat16_rn(sh.ep[tl][row_loc]));
            low[static_cast<std::int64_t>(n0 + tl) * rows + m0 + row_loc] =
                __float2bfloat16_rn(silu(dot * silu_scale));
        }
    }
    __threadfence();
    __syncthreads();
    pdl::trigger_dependents();
}

// Split-K Tensor Core MMA W8G32 down-projection for small/medium decode batches (`T = 2..512`).
// Splits `width` across `kKSplits` CTAs and 4 warps/CTA (each warp owns an independent K-slice
// so the mainloop uses warp-local `cp_async` + `__syncwarp()` with zero CTA barriers), eliminating
// global `normalized` writes when `kFuseNorm == true` (`residual * inv * gamma` computed inline).
template <int kDownN, int kKSplits, bool kFuseNorm = false>
__global__ __launch_bounds__(128) void w8_down_silu_mma_splitk_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, const float* __restrict__ gamma,
    const float* __restrict__ inv, int hidden, int low_rank, int width, int padded_width,
    int tokens, float* __restrict__ partial) {
    static_assert(kDownN == 8 || kDownN == 16 || kDownN == 32 || kDownN == 64);
    static_assert(!kFuseNorm || kDownN <= 32);
    constexpr int kWarps        = 4;
    constexpr int kDownM        = 16;
    constexpr int kDownK        = 32;
    constexpr int kBStride      = kDownK + 8;  // 40 BF16s (80B): conflict-free ldmatrix
    constexpr int kW8CodeStride = kDownK + 16; // 48B: 16B cp.async + conflict-free reads
    constexpr int kNt           = kDownN / 8;
    constexpr int kActItems     = kDownN * 4;
    constexpr int kReduceStride = kDownN + 1;

    struct SharedStorage {
        union {
            struct {
                std::uint8_t codes[2][kWarps][kDownM * kW8CodeStride];
                float scales[2][kWarps][kDownM];
                __nv_bfloat16 acts[2][kWarps][kDownN * kBStride];
            } st;
            float reduce[kWarps][kDownM * kReduceStride];
        } u;
        float inv[kFuseNorm ? kDownN : 1][kFuseNorm ? 4 : 1];
    };
    __shared__ __align__(16) SharedStorage sh;

    const int tid          = static_cast<int>(threadIdx.x);
    const int lane         = tid & 31;
    const int warp         = tid >> 5;
    const int gid          = lane >> 2;
    const int lid          = lane & 3;
    const int row0         = static_cast<int>(blockIdx.x) * kDownM;
    const int k_split      = static_cast<int>(blockIdx.y);
    const int t0           = static_cast<int>(blockIdx.z) * kDownN;
    const int active       = tokens - t0 < kDownN ? tokens - t0 : kDownN;
    const int scale_stride = padded_width / kDownK;
    const int total_groups = width / kDownK;
    const int g_begin      = (total_groups * k_split) / kKSplits;
    const int g_end        = (total_groups * (k_split + 1)) / kKSplits;
    const int steps        = (g_end - g_begin + kWarps - 1) / kWarps;
    const auto* scales_u16 = reinterpret_cast<const std::uint16_t*>(scales);

    auto stage_weights = [&](int buf, int g) {
        const bool valid_g = g < g_end;
        const int row      = lane >> 1;
        const int piece    = lane & 1;
        const int k0       = g * kDownK;
        cp_async_zfill<16, Cache::cg>(
            &sh.u.st.codes[buf][warp][row * kW8CodeStride + piece * 16],
            codes + (valid_g ? static_cast<std::int64_t>(row0 + row) * padded_width + k0 +
                                   piece * 16
                             : 0),
            valid_g ? 16 : 0);
        if (lane < kDownM) {
            sh.u.st.scales[buf][warp][lane] =
                valid_g ? __half2float(__ushort_as_half(__ldg(
                              scales_u16 + static_cast<std::int64_t>(row0 + lane) * scale_stride +
                              g)))
                        : 0.0F;
        }
    };
    auto stage_acts = [&](int buf, int g) {
        const bool valid_g   = g < g_end;
        const int k0         = g * kDownK;
        const int stream_idx = valid_g ? (k0 / hidden) : 0;
#pragma unroll
        for (int item = lane; item < kActItems; item += 32) {
            const int t      = item >> 2;
            const int piece  = item & 3;
            const bool valid = valid_g && (t < active);
            if constexpr (kFuseNorm) {
                if (valid) {
                    const float sc    = sh.inv[t][stream_idx];
                    const float4 g0   = __ldg(reinterpret_cast<const float4*>(gamma + k0 + 8 * piece));
                    const float4 g1   = __ldg(reinterpret_cast<const float4*>(gamma + k0 + 8 * piece + 4));
                    const uint4 rv    = *reinterpret_cast<const uint4*>(
                        x + static_cast<std::int64_t>(t0 + t) * width + k0 + 8 * piece);
                    const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&rv);
                    uint4 out;
                    auto* op          = reinterpret_cast<__nv_bfloat162*>(&out);
                    const float2 p0   = __bfloat1622float2(pairs[0]);
                    const float2 p1   = __bfloat1622float2(pairs[1]);
                    const float2 p2   = __bfloat1622float2(pairs[2]);
                    const float2 p3   = __bfloat1622float2(pairs[3]);
                    op[0] = __floats2bfloat162_rn(p0.x * sc * g0.x, p0.y * sc * g0.y);
                    op[1] = __floats2bfloat162_rn(p1.x * sc * g0.z, p1.y * sc * g0.w);
                    op[2] = __floats2bfloat162_rn(p2.x * sc * g1.x, p2.y * sc * g1.y);
                    op[3] = __floats2bfloat162_rn(p3.x * sc * g1.z, p3.y * sc * g1.w);
                    *reinterpret_cast<uint4*>(&sh.u.st.acts[buf][warp][t * kBStride + 8 * piece]) =
                        out;
                } else {
                    *reinterpret_cast<uint4*>(&sh.u.st.acts[buf][warp][t * kBStride + 8 * piece]) =
                        make_uint4(0U, 0U, 0U, 0U);
                }
            } else {
                cp_async_zfill<16, Cache::cg>(
                    &sh.u.st.acts[buf][warp][t * kBStride + 8 * piece],
                    x + (valid ? static_cast<std::int64_t>(t0 + t) * width + k0 + 8 * piece : 0),
                    valid ? 16 : 0);
            }
        }
    };

    float acc[kNt][4] = {};
    if (steps > 0) {
        stage_weights(0, g_begin + warp);
        pdl::wait_for_dependencies();
        if constexpr (kFuseNorm) {
            for (int i = tid; i < kDownN * 4; i += 128) {
                const int tl = i >> 2;
                const int s  = i & 3;
                sh.inv[tl][s] =
                    (t0 + tl < tokens) ? inv[static_cast<std::int64_t>(t0 + tl) * 4 + s] : 0.0F;
            }
            __syncthreads();
        }
        stage_acts(0, g_begin + warp);
        cp_commit();
        const int col2 = 2 * lid;
        for (int step = 0; step < steps; ++step) {
            const int buf = step & 1;
            cp_wait<0>();
            __syncwarp();
            if (step + 1 < steps) {
                const int next_g = g_begin + (step + 1) * kWarps + warp;
                stage_weights(buf ^ 1, next_g);
                stage_acts(buf ^ 1, next_g);
            }
            cp_commit();
#pragma unroll
            for (int kk = 0; kk < kDownK; kk += 16) {
                const int r0      = gid;
                const int r1      = gid + 8;
                const float sc0   = sh.u.st.scales[buf][warp][r0];
                const float sc1   = sh.u.st.scales[buf][warp][r1];
                const unsigned a0 = detail::w8_small_t_bf16_pair_from_s8(
                    *reinterpret_cast<const std::uint16_t*>(
                        &sh.u.st.codes[buf][warp][r0 * kW8CodeStride + kk + col2]),
                    sc0);
                const unsigned a1 = detail::w8_small_t_bf16_pair_from_s8(
                    *reinterpret_cast<const std::uint16_t*>(
                        &sh.u.st.codes[buf][warp][r1 * kW8CodeStride + kk + col2]),
                    sc1);
                const unsigned a2 = detail::w8_small_t_bf16_pair_from_s8(
                    *reinterpret_cast<const std::uint16_t*>(
                        &sh.u.st.codes[buf][warp][r0 * kW8CodeStride + kk + 8 + col2]),
                    sc0);
                const unsigned a3 = detail::w8_small_t_bf16_pair_from_s8(
                    *reinterpret_cast<const std::uint16_t*>(
                        &sh.u.st.codes[buf][warp][r1 * kW8CodeStride + kk + 8 + col2]),
                    sc1);
                if constexpr (kNt == 1) {
                    unsigned b0, b1;
                    const int t = lane & 7;
                    ldmatrix_x2(b0, b1,
                                smem_addr(&sh.u.st.acts[buf][warp][t * kBStride + kk +
                                                                   ((lane >> 3) & 1) * 8]));
                    mma_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b0, b1);
                } else {
#pragma unroll
                    for (int nt_pair = 0; nt_pair < kNt / 2; ++nt_pair) {
                        unsigned b[4];
                        const int m = lane >> 3;
                        const int t = 16 * nt_pair + (m >> 1) * 8 + (lane & 7);
                        ldmatrix_x4(b[0], b[1], b[2], b[3],
                                    smem_addr(&sh.u.st.acts[buf][warp][t * kBStride + kk +
                                                                       (m & 1) * 8]));
                        mma_bf16(acc[2 * nt_pair][0], acc[2 * nt_pair][1], acc[2 * nt_pair][2],
                                 acc[2 * nt_pair][3], a0, a1, a2, a3, b[0], b[1]);
                        mma_bf16(acc[2 * nt_pair + 1][0], acc[2 * nt_pair + 1][1],
                                 acc[2 * nt_pair + 1][2], acc[2 * nt_pair + 1][3], a0, a1, a2, a3,
                                 b[2], b[3]);
                    }
                }
            }
        }
    } else {
        pdl::wait_for_dependencies();
    }
    __syncthreads();
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int tl = 8 * nt + 2 * lid + (e & 1);
            if (tl < active) {
                const int row_loc                             = gid + 8 * (e >> 1);
                sh.u.reduce[warp][row_loc * kReduceStride + tl] = acc[nt][e];
            }
        }
    }
    __syncthreads();
    const int row_loc = tid & 15;
    const int t_step  = tid >> 4;
    for (int tl = t_step; tl < active; tl += 8) {
        float sum = 0.0F;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) { sum += sh.u.reduce[w][row_loc * kReduceStride + tl]; }
        partial[(static_cast<std::int64_t>(k_split) * tokens + (t0 + tl)) * low_rank + row0 +
                row_loc] = sum;
    }
    __threadfence();
    __syncthreads();
    pdl::trigger_dependents();
}

template <int kKSplits>
__global__ __launch_bounds__(256) void w8_down_silu_reduce_kernel(
    const float* __restrict__ partial, int count, float silu_scale,
    __nv_bfloat16* __restrict__ low) {
    pdl::wait_for_dependencies();
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    if (idx < count) {
        float sum = 0.0F;
#pragma unroll
        for (int s = 0; s < kKSplits; ++s) {
            sum += partial[static_cast<std::int64_t>(s) * count + idx];
        }
        const float rounded = __bfloat162float(__float2bfloat16_rn(sum));
        low[idx]            = __float2bfloat16_rn(silu(rounded * silu_scale));
    }
    __threadfence();
    __syncthreads();
    pdl::trigger_dependents();
}

template <int S, int kHidden, int kTokens>
struct UpFinishEpilogueSmem {
    __nv_bfloat16 logits[S][kTokens][kHidden];
    float inv[kTokens][S];
    float gamma[S][kHidden];
};

// Shared coalesced epilogue for both W8 and BF16 `up_finish` kernels: transposes MMA fragments
// through unioned SMEM so every warp sweeps `d_loc = 0..31` contiguously across `residual` and
// `mixed` (eliminating 4x-16x strided L2/DRAM sector traffic at T=4096 prefill & T>=65 decode).
template <int S, int kHidden, int kTokens>
__device__ __forceinline__ void up_finish_coalesced_epilogue(
    UpFinishEpilogueSmem<S, kHidden, kTokens>& ep, const float (&acc)[S][2][4],
    const __nv_bfloat16* __restrict__ residual, const float* __restrict__ gamma,
    const float* __restrict__ inv, const float* __restrict__ inject_partial, int hidden,
    int tokens, int d0, int t0, int tid, int warp, int lane, int gid, int lid, int j, int q,
    __nv_bfloat16* __restrict__ mixed, float* __restrict__ inject) {
    static_assert(S == 4 && kHidden == 32 && kTokens == 64);
    __syncthreads();
    if (tid < S * kHidden) {
        const int s        = tid >> 5;
        const int d_loc    = tid & 31;
        ep.gamma[s][d_loc] = gamma[static_cast<std::int64_t>(s) * hidden + d0 + d_loc];
    }
    if (tid < kTokens * S) {
        const int tl = tid >> 2;
        const int s  = tid & 3;
        const int t  = t0 + tl;
        ep.inv[tl][s] = (t < tokens) ? inv[static_cast<std::int64_t>(t) * S + s] : 0.0F;
    }
#pragma unroll
    for (int s = 0; s < S; ++s) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int d_loc          = 16 * j + gid + 8 * (e >> 1);
                const int tl             = 16 * q + 8 * nt + 2 * lid + (e & 1);
                ep.logits[s][tl][d_loc]  = __float2bfloat16_rn(acc[s][nt][e]);
            }
        }
    }
    __syncthreads();

    const int width            = S * hidden;
    const int d                = d0 + lane;
    const int active           = tokens - t0 < kTokens ? tokens - t0 : kTokens;
    constexpr float mean_scale = 1.0F / static_cast<float>(S);
    float g_reg[S];
#pragma unroll
    for (int s = 0; s < S; ++s) { g_reg[s] = ep.gamma[s][lane]; }
    for (int tl = warp; tl < active; tl += 8) {
        const int t             = t0 + tl;
        const std::int64_t base = static_cast<std::int64_t>(t) * width;
        float sum               = 0.0F;
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const float logit = __bfloat162float(ep.logits[s][tl][lane]);
            const float n =
                __bfloat162float(residual[base + static_cast<std::int64_t>(s) * hidden + d]) *
                ep.inv[tl][s] * g_reg[s];
            sum = fmaf(sigmoid(logit), n, sum);
        }
        mixed[static_cast<std::int64_t>(t) * hidden + d] = __float2bfloat16_rn(sum * mean_scale);
    }
    if (inject != nullptr && blockIdx.x == 0) {
        const int tl = tid >> 2;
        const int r  = tid & 3;
        const int t  = t0 + tl;
        if (t < tokens) {
            float total = 0.0F;
            for (int s = 0; s < S; ++s) {
                total += inject_partial[(static_cast<std::int64_t>(t) * S + s) * S + r];
            }
            inject[static_cast<std::int64_t>(t) * S + r] = 2.0F * sigmoid(total * mean_scale);
        }
    }
    __threadfence();
    __syncthreads();
    pdl::trigger_dependents();
}

__global__ void __launch_bounds__(256) w8_up_finish_kernel(
    const __nv_bfloat16* __restrict__ low, const std::uint8_t* __restrict__ up_codes,
    const std::uint8_t* __restrict__ up_scales, const __nv_bfloat16* __restrict__ residual,
    const float* __restrict__ gamma, const float* __restrict__ inv,
    const float* __restrict__ inject_partial, int hidden, int rank, int padded_rank,
    int tokens, __nv_bfloat16* __restrict__ mixed, float* __restrict__ inject) {
    constexpr int S = 4;
    union SharedStorage {
        struct {
            std::uint8_t Cs[2][S * kUpHidden * kUpW8CodeStride];
            float Ss[2][S * kUpHidden];
            __nv_bfloat16 Bs[2][kUpTokens * kUpStride];
        } st;
        UpFinishEpilogueSmem<S, kUpHidden, kUpTokens> ep;
    };
    __shared__ __align__(16) SharedStorage sh;
    auto& Cs = sh.st.Cs;
    auto& Ss = sh.st.Ss;
    auto& Bs = sh.st.Bs;
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int gid = lane >> 2, lid = lane & 3;
    const int d0 = static_cast<int>(blockIdx.x) * kUpHidden;
    const int t0 = static_cast<int>(blockIdx.y) * kUpTokens;
    const int j = warp & 1, q = warp >> 1;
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

    up_finish_coalesced_epilogue<S, kUpHidden, kUpTokens>(
        sh.ep, acc, residual, gamma, inv, inject_partial, hidden, tokens, d0, t0, tid, warp, lane,
        gid, lid, j, q, mixed, inject);
}

__global__ void __launch_bounds__(256) up_finish_kernel(
    const __nv_bfloat16* __restrict__ low, const __nv_bfloat16* __restrict__ up,
    const __nv_bfloat16* __restrict__ residual, const float* __restrict__ gamma,
    const float* __restrict__ inv, const float* __restrict__ inject_partial, int hidden, int rank,
    int tokens, __nv_bfloat16* __restrict__ mixed, float* __restrict__ inject) {
    constexpr int S = 4;
    union SharedStorage {
        struct {
            __nv_bfloat16 As[2][S * kUpHidden * kUpStride];
            __nv_bfloat16 Bs[2][kUpTokens * kUpStride];
        } st;
        UpFinishEpilogueSmem<S, kUpHidden, kUpTokens> ep;
    };
    __shared__ __align__(16) SharedStorage sh;
    auto& As = sh.st.As;
    auto& Bs = sh.st.Bs;
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int gid = lane >> 2, lid = lane & 3;
    const int d0 = static_cast<int>(blockIdx.x) * kUpHidden;
    const int t0 = static_cast<int>(blockIdx.y) * kUpTokens;
    const int j = warp & 1, q = warp >> 1; // 16 hidden indices x 16 tokens a warp, four streams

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

    up_finish_coalesced_epilogue<S, kUpHidden, kUpTokens>(
        sh.ep, acc, residual, gamma, inv, inject_partial, hidden, tokens, d0, t0, tid, warp, lane,
        gid, lid, j, q, mixed, inject);
}

__global__ void combine_kernel(const float* __restrict__ extra,
                               const __nv_bfloat16* __restrict__ block_output,
                               const float* __restrict__ inject, int hidden, int streams,
                               std::int64_t count, __nv_bfloat16* __restrict__ residual) {
    pdl::wait_for_dependencies();
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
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
    __threadfence();
    __syncthreads();
    pdl::trigger_dependents();
}

__global__ void combine_vec8_kernel(const float* __restrict__ extra,
                                    const __nv_bfloat16* __restrict__ block_output,
                                    const float* __restrict__ inject, int hidden_vec8, int streams,
                                    std::int64_t vec_count, __nv_bfloat16* __restrict__ residual) {
    pdl::wait_for_dependencies();
    const std::int64_t v = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (v < vec_count) {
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
    __threadfence();
    __syncthreads();
    pdl::trigger_dependents();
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

void prewarm_hc_fused_device();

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
    if (min_tokens <= kW8DirectTokens || (low_rank <= 320 && streams == 4 && min_tokens <= 512)) {
        const std::size_t slices_bytes =
            min_tokens <= kW8DirectTokens
                ? static_cast<std::size_t>(w8_slices(static_cast<std::int32_t>(width))) *
                      std::min<std::size_t>(tokens, kW8DirectTokens) * low_rank * sizeof(float)
                : 0;
        std::size_t mma_splitk_bytes = 0;
        if (low_rank <= 64 && streams == 4) {
            if (min_tokens <= 64) {
                mma_splitk_bytes = std::max(mma_splitk_bytes,
                    static_cast<std::size_t>(low_rank) * std::min<std::size_t>(tokens, 64) * 32 *
                        sizeof(float));
            }
            if (min_tokens <= 256 && tokens >= 65) {
                mma_splitk_bytes = std::max(mma_splitk_bytes,
                    static_cast<std::size_t>(low_rank) * std::min<std::size_t>(tokens, 256) * 16 *
                        sizeof(float));
            }
            if (min_tokens <= 512 && tokens >= 257) {
                mma_splitk_bytes = std::max(mma_splitk_bytes,
                    static_cast<std::size_t>(low_rank) * std::min<std::size_t>(tokens, 512) * 8 *
                        sizeof(float));
            }
        } else if (low_rank <= 320 && streams == 4) {
            if (min_tokens <= 64) {
                mma_splitk_bytes = std::max(mma_splitk_bytes,
                    static_cast<std::size_t>(low_rank) * std::min<std::size_t>(tokens, 64) * 16 *
                        sizeof(float));
            }
            if (min_tokens <= 512 && tokens >= 65) {
                mma_splitk_bytes = std::max(mma_splitk_bytes,
                    static_cast<std::size_t>(low_rank) * std::min<std::size_t>(tokens, 512) * 8 *
                        sizeof(float));
            }
        } else {
            mma_splitk_bytes = static_cast<std::size_t>(low_rank) *
                               std::min<std::size_t>(tokens, kW8DirectTokens) * 8 * sizeof(float);
        }
        bytes += round_256(std::max(slices_bytes, mma_splitk_bytes)) + 256;
    }
    if (max_tokens > kW8DirectTokens || low_rank > 2 * kW8SliceK) {
        bytes += round_256(width * static_cast<std::size_t>(low_rank) * 2) + 256;
    }
    if (min_tokens <= 16) {
        (void)ensure_hc_norm_device(nullptr, nullptr, true);
    }
    if (streams == 4 &&
        ((hidden == 2048 && low_rank == 256) || (hidden == 2560 && low_rank == 320)) &&
        min_tokens <= 16 && max_tokens >= 2) {
        // Pre-warm fused device sync/attributes outside graph capture when sizing decode capacity.
        prewarm_hc_fused_device();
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
    if (try_launch_stream_norm_split<false, 0, false, false, true>(
            static_cast<const __nv_bfloat16*>(residual.data),
            static_cast<const float*>(norm.data), nullptr, stream_hidden, streams, tokens, eps,
            static_cast<__nv_bfloat16*>(normalized.data), nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, stream)) {
        return;
    }
    if (stream_hidden <= kThreads * kNormVec) {
        stream_norm_kernel<false, 0, true, false, false, kThreads><<<norm_blocks, kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(residual.data), static_cast<const float*>(norm.data),
            nullptr, stream_hidden, streams, eps, static_cast<__nv_bfloat16*>(normalized.data),
            nullptr, nullptr);
    } else if (stream_hidden <= 512 * kNormVec) {
        stream_norm_kernel<false, 0, true, false, false, 512><<<norm_blocks, 512, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(residual.data), static_cast<const float*>(norm.data),
            nullptr, stream_hidden, streams, eps, static_cast<__nv_bfloat16*>(normalized.data),
            nullptr, nullptr);
    } else {
        stream_norm_kernel<false, 0, false, false, false, kThreads><<<norm_blocks, kThreads, 0, stream>>>(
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
namespace {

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
    if (warp == 0 && lane < active) {
        float total = 0.0F;
#pragma unroll
        for (int w = 0; w < KWarps; ++w) { total += smem[w][lane]; }
        const float rounded = __bfloat162float(__float2bfloat16_rn(total));
        low[static_cast<std::int64_t>(t0 + lane) * n + row] =
            __float2bfloat16_rn(silu(rounded * silu_scale));
    }
    if constexpr (UsePdl) {
        __threadfence();
        __syncthreads();
        pdl::trigger_dependents();
    }
}

// T=1 paired-row variant: 2 rows per CTA halving normalized-input L2 reads and cutting grid
// blocks from 320 (2 waves) to 160 (1 wave on 170 SMs).
template <int KWarps, bool UsePdl = true>
__global__ void __launch_bounds__(KWarps * 32) w8_down_silu_t1_pair(
    const std::uint8_t* __restrict__ codes, const std::uint8_t* __restrict__ scales, int n, int k,
    int padded_k, const __nv_bfloat16* __restrict__ x, float silu_scale,
    __nv_bfloat16* __restrict__ low) {
    const int pair = static_cast<int>(blockIdx.x);
    const int row0 = pair * 2;
    const int row1 = row0 + 1;
    if (row1 >= n) {
        if constexpr (UsePdl) { pdl::trigger_dependents(); }
        return;
    }
    const int tid          = static_cast<int>(threadIdx.x);
    const int lane         = tid & 31;
    const int warp         = tid >> 5;
    const int scale_stride = (padded_k / 32) * 2;
    const std::uint8_t* code_row0  = codes + static_cast<std::int64_t>(row0) * padded_k;
    const std::uint8_t* scale_row0 = scales + static_cast<std::int64_t>(row0) * scale_stride;
    const std::uint8_t* code_row1  = code_row0 + padded_k;
    const std::uint8_t* scale_row1 = scale_row0 + scale_stride;
    __shared__ float smem[KWarps][2];

    const int first_kk = tid * 8;
    uint2 first_packed0{}, first_packed1{};
    std::uint16_t first_scale0 = 0, first_scale1 = 0;
    if (first_kk < k) {
        load_w8_raw(code_row0, scale_row0, first_kk, first_packed0, first_scale0);
        load_w8_raw(code_row1, scale_row1, first_kk, first_packed1, first_scale1);
    }
    if constexpr (UsePdl) { pdl::wait_for_dependencies(); }

    float acc0 = 0.0F, acc1 = 0.0F;
    uint2 cur_p0 = first_packed0, cur_p1 = first_packed1;
    std::uint16_t cur_s0 = first_scale0, cur_s1 = first_scale1;
#pragma unroll 2
    for (int kk = first_kk; kk < k; kk += KWarps * 256) {
        uint2 next_p0{}, next_p1{};
        std::uint16_t next_s0 = 0, next_s1 = 0;
        const int next_kk = kk + KWarps * 256;
        if (next_kk < k) {
            load_w8_raw(code_row0, scale_row0, next_kk, next_p0, next_s0);
            load_w8_raw(code_row1, scale_row1, next_kk, next_p1, next_s1);
        }
        const uint4 xv = *reinterpret_cast<const uint4*>(x + kk);
        float w0[8], w1[8];
        decode_w8_eight(cur_p0, cur_s0, w0);
        acc0 += dot8(w0, xv);
        decode_w8_eight(cur_p1, cur_s1, w1);
        acc1 += dot8(w1, xv);
        cur_p0 = next_p0;
        cur_s0 = next_s0;
        cur_p1 = next_p1;
        cur_s1 = next_s1;
    }
    warp_sum(acc0);
    warp_sum(acc1);
    if (lane == 0) {
        smem[warp][0] = acc0;
        smem[warp][1] = acc1;
    }
    __syncthreads();
    if (warp == 0 && lane < 2) {
        float total = 0.0F;
#pragma unroll
        for (int w = 0; w < KWarps; ++w) { total += smem[w][lane]; }
        const float rounded = __bfloat162float(__float2bfloat16_rn(total));
        low[row0 + lane]    = __float2bfloat16_rn(silu(rounded * silu_scale));
    }
    if constexpr (UsePdl) {
        __threadfence();
        __syncthreads();
        pdl::trigger_dependents();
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
    __threadfence();
    __syncthreads();
    pdl::trigger_dependents();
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
    if constexpr (UsePdl) {
        __threadfence();
        __syncthreads();
        pdl::trigger_dependents();
    }
}

// T=1 single-wave (hidden/16 = 160 CTAs on 5090) W8 up-projection + stream mix epilogue for
// rank <= 512 (covers rank=320 with zero outer k0 loop and pre-PDL prefetch of 100% of weights).
template <bool UsePdl = true>
__global__ void __launch_bounds__(512, 1) w8_up_finish_t1_kernel(
    const __nv_bfloat16* __restrict__ low, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, int rank, int padded_k,
    const __nv_bfloat16* __restrict__ residual, const float* __restrict__ gamma,
    const float* __restrict__ inv, const float* __restrict__ inject_partial, int hidden,
    __nv_bfloat16* __restrict__ mixed, float* __restrict__ inject) {
    constexpr int S        = 4;
    constexpr int kRows    = 16;
    constexpr int kLowCap  = 512;

    const int tid          = static_cast<int>(threadIdx.x);
    const int warp         = tid >> 5; // 0..15 -> 16 hidden rows per CTA
    const int lane         = tid & 31;
    const int d0           = static_cast<int>(blockIdx.x) * kRows;
    const int d            = d0 + warp;
    const int scale_stride = (padded_k / 32) * 2;

    __shared__ __align__(16) __nv_bfloat16 sh_low[kLowCap];
    __shared__ float sh_gamma[S][kRows];
    __shared__ float sh_inv[S];
    __shared__ __align__(16) __nv_bfloat16 sh_res[S][kRows];
    __shared__ __align__(16) __nv_bfloat16 sh_mixed[kRows];

    if (tid < S * kRows) {
        const int s    = tid >> 4;
        const int r    = tid & 15;
        sh_gamma[s][r] = gamma[static_cast<std::int64_t>(s) * hidden + d0 + r];
    }
    const int k0 = lane * 8;
    const int k1 = 256 + lane * 8;
    uint2 code0[S]{}, code1[S]{};
    std::uint16_t scale0[S]{}, scale1[S]{};
#pragma unroll
    for (int s = 0; s < S; ++s) {
        const int row                   = s * hidden + d;
        const std::uint8_t* code_row    = codes + static_cast<std::int64_t>(row) * padded_k;
        const std::uint8_t* scale_row   = scales + static_cast<std::int64_t>(row) * scale_stride;
        if (k0 < rank) { load_w8_raw(code_row, scale_row, k0, code0[s], scale0[s]); }
        if (k1 < rank) { load_w8_raw(code_row, scale_row, k1, code1[s], scale1[s]); }
    }
    if constexpr (UsePdl) { pdl::wait_for_dependencies(); }

    if (tid < S) { sh_inv[tid] = inv[tid]; }
    if (tid < S * kRows) {
        const int s  = tid >> 4;
        const int r  = tid & 15;
        sh_res[s][r] = residual[static_cast<std::int64_t>(s) * hidden + d0 + r];
    }
    if (tid < (rank >> 3)) {
        *reinterpret_cast<uint4*>(&sh_low[tid * 8]) =
            *reinterpret_cast<const uint4*>(low + tid * 8);
    }
    __syncthreads();

    float acc[S] = {};
    if (k0 < rank) {
        const uint4 xv0 = *reinterpret_cast<const uint4*>(&sh_low[k0]);
#pragma unroll
        for (int s = 0; s < S; ++s) {
            float w[8];
            decode_w8_eight(code0[s], scale0[s], w);
            acc[s] += dot8(w, xv0);
        }
    }
    if (k1 < rank) {
        const uint4 xv1 = *reinterpret_cast<const uint4*>(&sh_low[k1]);
#pragma unroll
        for (int s = 0; s < S; ++s) {
            float w[8];
            decode_w8_eight(code1[s], scale1[s], w);
            acc[s] += dot8(w, xv1);
        }
    }
#pragma unroll
    for (int s = 0; s < S; ++s) { warp_sum(acc[s]); }
    if (lane == 0) {
        float my_sum = 0.0F;
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const float logit = __bfloat162float(__float2bfloat16_rn(acc[s]));
            const float n_val =
                __bfloat162float(sh_res[s][warp]) * sh_inv[s] * sh_gamma[s][warp];
            my_sum = fmaf(sigmoid(logit), n_val, my_sum);
        }
        sh_mixed[warp] = __float2bfloat16_rn(my_sum * 0.25F);
    }
    __syncthreads();

    if (tid < 2) {
        *reinterpret_cast<uint4*>(mixed + d0 + tid * 8) =
            *reinterpret_cast<const uint4*>(&sh_mixed[tid * 8]);
    }
    if (blockIdx.x == 0 && inject != nullptr && tid < S) {
        float total = 0.0F;
#pragma unroll
        for (int s = 0; s < S; ++s) { total += inject_partial[s * S + tid]; }
        inject[tid] = 2.0F * sigmoid(total * 0.25F);
    }
    if constexpr (UsePdl) {
        __threadfence();
        __syncthreads();
        pdl::trigger_dependents();
    }
}

template <bool UsePdl = true>
__global__ void __launch_bounds__(256) w8_up_finish_t1_small_rank_kernel(
    const __nv_bfloat16* __restrict__ low, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, int rank, int padded_k,
    const __nv_bfloat16* __restrict__ residual, const float* __restrict__ gamma,
    const float* __restrict__ inv, const float* __restrict__ inject_partial, int hidden,
    __nv_bfloat16* __restrict__ mixed, float* __restrict__ inject) {
    constexpr int S       = 4;
    constexpr int kRows   = 16;
    constexpr int kLowCap = 64;

    const int tid          = static_cast<int>(threadIdx.x);
    const int warp         = tid >> 5;
    const int lane         = tid & 31;
    const int slot         = lane >> 2;
    const int d_pair       = slot >> 2;
    const int s            = slot & 3;
    const int k_sub        = lane & 3;
    const int d0           = static_cast<int>(blockIdx.x) * kRows;
    const int d            = d0 + 2 * warp + d_pair;
    const int scale_stride = (padded_k / 32) * 2;

    __shared__ __align__(16) __nv_bfloat16 sh_low[kLowCap];
    __shared__ float sh_gamma[S][kRows];
    __shared__ float sh_inv[S];
    __shared__ __align__(16) __nv_bfloat16 sh_res[S][kRows];
    __shared__ __align__(16) __nv_bfloat16 sh_mixed[kRows];

    if (tid < S * kRows) {
        const int sr   = tid >> 4;
        const int r    = tid & 15;
        sh_gamma[sr][r] = gamma[static_cast<std::int64_t>(sr) * hidden + d0 + r];
    }
    const int k0                 = k_sub * 8;
    const int k1                 = 32 + k_sub * 8;
    const std::int64_t row       = static_cast<std::int64_t>(s) * hidden + d;
    const std::uint8_t* code_row = codes + row * padded_k;
    const std::uint8_t* scale_row = scales + row * scale_stride;
    uint2 code0{}, code1{};
    std::uint16_t scale0 = 0, scale1 = 0;
    load_w8_raw(code_row, scale_row, k0, code0, scale0);
    if (rank > 32) { load_w8_raw(code_row, scale_row, k1, code1, scale1); }
    if constexpr (UsePdl) { pdl::wait_for_dependencies(); }

    if (tid < S) { sh_inv[tid] = inv[tid]; }
    if (tid < S * kRows) {
        const int sr = tid >> 4;
        const int r  = tid & 15;
        sh_res[sr][r] = residual[static_cast<std::int64_t>(sr) * hidden + d0 + r];
    }
    if (tid < (rank >> 3)) {
        *reinterpret_cast<uint4*>(&sh_low[tid * 8]) =
            *reinterpret_cast<const uint4*>(low + tid * 8);
    }
    __syncthreads();

    float w[8];
    decode_w8_eight(code0, scale0, w);
    float acc = dot8(w, *reinterpret_cast<const uint4*>(&sh_low[k0]));
    if (rank > 32) {
        decode_w8_eight(code1, scale1, w);
        acc += dot8(w, *reinterpret_cast<const uint4*>(&sh_low[k1]));
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);

    float contrib = 0.0F;
    if (k_sub == 0) {
        const int dl      = 2 * warp + d_pair;
        const float logit = __bfloat162float(__float2bfloat16_rn(acc));
        const float n_val =
            __bfloat162float(sh_res[s][dl]) * sh_inv[s] * sh_gamma[s][dl];
        contrib = sigmoid(logit) * n_val;
    }
    contrib += __shfl_xor_sync(0xffffffffu, contrib, 4);
    contrib += __shfl_xor_sync(0xffffffffu, contrib, 8);
    if ((lane & 15) == 0) {
        sh_mixed[2 * warp + d_pair] = __float2bfloat16_rn(contrib * 0.25F);
    }
    __syncthreads();

    if (tid < 2) {
        *reinterpret_cast<uint4*>(mixed + d0 + tid * 8) =
            *reinterpret_cast<const uint4*>(&sh_mixed[tid * 8]);
    }
    if (blockIdx.x == 0 && inject != nullptr && tid < S) {
        float total = 0.0F;
#pragma unroll
        for (int sr = 0; sr < S; ++sr) { total += inject_partial[sr * S + tid]; }
        inject[tid] = 2.0F * sigmoid(total * 0.25F);
    }
    if constexpr (UsePdl) {
        __threadfence();
        __syncthreads();
        pdl::trigger_dependents();
    }
}

// T=1 full-170-SM W8 up-projection + stream mix epilogue for rank 128 or 256 (`S = 4`):
// 8 warps = 8 hidden rows per CTA (`hidden / 8 = 256` CTAs across 170 SMs), 1 warp per row
// covering all 256 weights in a single pass with zero dead `k1` registers and half the SMEM.
template <bool UsePdl = true>
__global__ void __launch_bounds__(256) w8_up_finish_t1_mid_rank_kernel(
    const __nv_bfloat16* __restrict__ low, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, int rank, int padded_k,
    const __nv_bfloat16* __restrict__ residual, const float* __restrict__ gamma,
    const float* __restrict__ inv, const float* __restrict__ inject_partial, int hidden,
    __nv_bfloat16* __restrict__ mixed, float* __restrict__ inject) {
    constexpr int S       = 4;
    constexpr int kRows   = 8;
    constexpr int kLowCap = 256;

    const int tid          = static_cast<int>(threadIdx.x);
    const int warp         = tid >> 5;
    const int lane         = tid & 31;
    const int d0           = static_cast<int>(blockIdx.x) * kRows;
    const int d            = d0 + warp;
    const int scale_stride = (padded_k / 32) * 2;

    __shared__ __align__(16) __nv_bfloat16 sh_low[kLowCap];
    __shared__ float sh_gamma[S][kRows];
    __shared__ float sh_inv[S];
    __shared__ __align__(16) __nv_bfloat16 sh_res[S][kRows];
    __shared__ __align__(16) __nv_bfloat16 sh_mixed[kRows];

    if (tid < S * kRows) {
        const int sr    = tid >> 3;
        const int r     = tid & 7;
        sh_gamma[sr][r] = gamma[static_cast<std::int64_t>(sr) * hidden + d0 + r];
    }
    const int k0 = lane * 8;
    uint2 code0[S]{};
    std::uint16_t scale0[S]{};
#pragma unroll
    for (int s = 0; s < S; ++s) {
        const std::int64_t row        = static_cast<std::int64_t>(s) * hidden + d;
        const std::uint8_t* code_row  = codes + row * padded_k;
        const std::uint8_t* scale_row = scales + row * scale_stride;
        if (k0 < rank) { load_w8_raw(code_row, scale_row, k0, code0[s], scale0[s]); }
    }
    if constexpr (UsePdl) { pdl::wait_for_dependencies(); }

    if (tid < S) { sh_inv[tid] = inv[tid]; }
    if (tid < S * kRows) {
        const int sr  = tid >> 3;
        const int r   = tid & 7;
        sh_res[sr][r] = residual[static_cast<std::int64_t>(sr) * hidden + d0 + r];
    }
    if (tid < (rank >> 3)) {
        *reinterpret_cast<uint4*>(&sh_low[tid * 8]) =
            *reinterpret_cast<const uint4*>(low + tid * 8);
    }
    __syncthreads();

    float acc[S] = {};
    if (k0 < rank) {
        const uint4 xv = *reinterpret_cast<const uint4*>(&sh_low[k0]);
#pragma unroll
        for (int s = 0; s < S; ++s) {
            float w[8];
            decode_w8_eight(code0[s], scale0[s], w);
            acc[s] = dot8(w, xv);
        }
    }
#pragma unroll
    for (int s = 0; s < S; ++s) { warp_sum(acc[s]); }
    if (lane == 0) {
        float my_sum = 0.0F;
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const float logit = __bfloat162float(__float2bfloat16_rn(acc[s]));
            const float n_val =
                __bfloat162float(sh_res[s][warp]) * sh_inv[s] * sh_gamma[s][warp];
            my_sum = fmaf(sigmoid(logit), n_val, my_sum);
        }
        sh_mixed[warp] = __float2bfloat16_rn(my_sum * 0.25F);
    }
    __syncthreads();

    if (tid == 0) {
        *reinterpret_cast<uint4*>(mixed + d0) = *reinterpret_cast<const uint4*>(&sh_mixed[0]);
    }
    if (blockIdx.x == 0 && inject != nullptr && tid < S) {
        float total = 0.0F;
#pragma unroll
        for (int s = 0; s < S; ++s) { total += inject_partial[s * S + tid]; }
        inject[tid] = 2.0F * sigmoid(total * 0.25F);
    }
    if constexpr (UsePdl) {
        __threadfence();
        __syncthreads();
        pdl::trigger_dependents();
    }
}

void launch_w8_decode_mix(const HyperConnectionWeights& weights, const Tensor& normalized,
                          const Tensor& low, const __nv_bfloat16* residual, const float* gamma,
                          const float* inv, const float* shares, std::int32_t hidden,
                          std::int32_t low_rank, std::int32_t tokens, Tensor& mixed, float* inject,
                          float* down_partial, std::int32_t down_k_splits, bool fuse_norm_down,
                          cudaStream_t stream) {
    const float silu_scale = 1.0F / 4.0F;
    const int up_x         = (hidden + 7) / 8;
    const bool single_tile = low_rank <= 256;
    const bool use_up_mma = tokens >= 2 && (hidden % 16) == 0 && (low_rank % 32) == 0 &&
                            (weights.up.padded_shape[1] % 32) == 0 &&
                            (reinterpret_cast<std::uintptr_t>(weights.up.qdata) & 15u) == 0 &&
                            up_finish_allowed();
    const auto launch_down_mma = [&]<int kDownN>() {
        const auto run_splitk = [&]<int kSplits, bool kFuse>() {
            const dim3 grid(static_cast<unsigned>(low_rank / 16),
                            static_cast<unsigned>(kSplits),
                            static_cast<unsigned>((tokens + kDownN - 1) / kDownN));
            CUDA_CHECK(pdl::launch_dependent(
                {grid, dim3(128), 0, stream},
                w8_down_silu_mma_splitk_kernel<kDownN, kSplits, kFuse>,
                kFuse ? residual : static_cast<const __nv_bfloat16*>(normalized.data),
                static_cast<const std::uint8_t*>(weights.down.qdata),
                static_cast<const std::uint8_t*>(weights.down.scales),
                kFuse ? gamma : nullptr, kFuse ? inv : nullptr, hidden, low_rank,
                weights.down.k, weights.down.padded_shape[1], tokens, down_partial));
            const std::int32_t count = low_rank * tokens;
            CUDA_CHECK(pdl::launch_dependent(
                {dim3(static_cast<unsigned>((count + 255) / 256)), dim3(256), 0, stream},
                w8_down_silu_reduce_kernel<kSplits>, down_partial, count, silu_scale,
                static_cast<__nv_bfloat16*>(low.data)));
        };
        if (fuse_norm_down) {
            if constexpr (kDownN <= 32) {
                if (down_k_splits == 32) { run_splitk.template operator()<32, true>(); }
                else if (down_k_splits == 16) { run_splitk.template operator()<16, true>(); }
                else { run_splitk.template operator()<8, true>(); }
            }
        } else {
            if (down_k_splits == 32) { run_splitk.template operator()<32, false>(); }
            else if (down_k_splits == 16) { run_splitk.template operator()<16, false>(); }
            else { run_splitk.template operator()<8, false>(); }
        }
    };
    const auto launch_down = [&]<int DownChunk>() {
        constexpr int kDownWarps = 8;
        if constexpr (DownChunk == 1) {
            if (low_rank > 170 && (low_rank % 2) == 0) {
                const dim3 down_grid(static_cast<unsigned>(low_rank / 2), 1U);
                CUDA_CHECK(pdl::launch_dependent(
                    {down_grid, dim3(kDownWarps * 32), 0, stream},
                    w8_down_silu_t1_pair<kDownWarps, true>,
                    static_cast<const std::uint8_t*>(weights.down.qdata),
                    static_cast<const std::uint8_t*>(weights.down.scales), low_rank,
                    weights.down.k, weights.down.padded_shape[1],
                    static_cast<const __nv_bfloat16*>(normalized.data), silu_scale,
                    static_cast<__nv_bfloat16*>(low.data)));
                return;
            }
        }
        const dim3 down_grid(static_cast<unsigned>(low_rank),
                             static_cast<unsigned>((tokens + DownChunk - 1) / DownChunk));
        CUDA_CHECK(pdl::launch_dependent(
            {down_grid, dim3(kDownWarps * 32), 0, stream},
            w8_down_silu_decode<kDownWarps, DownChunk, true>,
            static_cast<const std::uint8_t*>(weights.down.qdata),
            static_cast<const std::uint8_t*>(weights.down.scales), low_rank, weights.down.k,
            weights.down.padded_shape[1], static_cast<const __nv_bfloat16*>(normalized.data),
            tokens, silu_scale, static_cast<__nv_bfloat16*>(low.data)));
    };
    const auto launch_up_simt = [&]<int UpChunk>() {
        if constexpr (UpChunk == 1) {
            if ((hidden % 16) == 0 && (low_rank == 32 || low_rank == 64) && up_finish_allowed()) {
                const dim3 up_grid(static_cast<unsigned>(hidden / 16), 1U);
                CUDA_CHECK(pdl::launch_dependent(
                    {up_grid, dim3(256), 0, stream}, w8_up_finish_t1_small_rank_kernel<true>,
                    static_cast<const __nv_bfloat16*>(low.data),
                    static_cast<const std::uint8_t*>(weights.up.qdata),
                    static_cast<const std::uint8_t*>(weights.up.scales), low_rank,
                    weights.up.padded_shape[1], residual, gamma, inv, shares, hidden,
                    static_cast<__nv_bfloat16*>(mixed.data), inject));
                return;
            }
            if ((hidden % 8) == 0 && (low_rank == 128 || low_rank == 256) && up_finish_allowed()) {
                const dim3 up_grid(static_cast<unsigned>(hidden / 8), 1U);
                CUDA_CHECK(pdl::launch_dependent(
                    {up_grid, dim3(256), 0, stream}, w8_up_finish_t1_mid_rank_kernel<true>,
                    static_cast<const __nv_bfloat16*>(low.data),
                    static_cast<const std::uint8_t*>(weights.up.qdata),
                    static_cast<const std::uint8_t*>(weights.up.scales), low_rank,
                    weights.up.padded_shape[1], residual, gamma, inv, shares, hidden,
                    static_cast<__nv_bfloat16*>(mixed.data), inject));
                return;
            }
            if ((hidden % 16) == 0 && low_rank <= 512 && (low_rank % 8) == 0 &&
                up_finish_allowed()) {
                const dim3 up_grid(static_cast<unsigned>(hidden / 16), 1U);
                CUDA_CHECK(pdl::launch_dependent(
                    {up_grid, dim3(512), 0, stream}, w8_up_finish_t1_kernel<true>,
                    static_cast<const __nv_bfloat16*>(low.data),
                    static_cast<const std::uint8_t*>(weights.up.qdata),
                    static_cast<const std::uint8_t*>(weights.up.scales), low_rank,
                    weights.up.padded_shape[1], residual, gamma, inv, shares, hidden,
                    static_cast<__nv_bfloat16*>(mixed.data), inject));
                return;
            }
        }
        const dim3 up_grid(static_cast<unsigned>(up_x),
                           static_cast<unsigned>((tokens + UpChunk - 1) / UpChunk));
        auto* up_kernel = single_tile ? w8_up_finish_decode<UpChunk, true, true>
                                      : w8_up_finish_decode<UpChunk, false, true>;
        CUDA_CHECK(pdl::launch_dependent(
            {up_grid, dim3(256), 0, stream}, up_kernel,
            static_cast<const __nv_bfloat16*>(low.data),
            static_cast<const std::uint8_t*>(weights.up.qdata),
            static_cast<const std::uint8_t*>(weights.up.scales), low_rank,
            weights.up.padded_shape[1], residual, gamma, inv, shares, hidden, tokens,
            static_cast<__nv_bfloat16*>(mixed.data), inject));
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
        if (down_partial != nullptr) { launch_down_mma.template operator()<8>(); }
        else { launch_down.template operator()<2>(); }
        if (use_up_mma) { launch_up_mma.template operator()<8>(); }
        else { launch_up_simt.template operator()<2>(); }
    } else if (tokens <= 4) {
        if (down_partial != nullptr) { launch_down_mma.template operator()<8>(); }
        else { launch_down.template operator()<4>(); }
        if (use_up_mma) { launch_up_mma.template operator()<8>(); }
        else { launch_up_simt.template operator()<4>(); }
    } else if (tokens <= 8) {
        if (down_partial != nullptr) { launch_down_mma.template operator()<8>(); }
        else { launch_down.template operator()<8>(); }
        if (use_up_mma) { launch_up_mma.template operator()<8>(); }
        else { launch_up_simt.template operator()<8>(); }
    } else if (tokens <= 16) {
        if (down_partial != nullptr) { launch_down_mma.template operator()<16>(); }
        else { launch_down.template operator()<16>(); }
        if (use_up_mma) { launch_up_mma.template operator()<16>(); }
        else { launch_up_simt.template operator()<8>(); }
    } else if (tokens <= 32) {
        if (down_partial != nullptr) { launch_down_mma.template operator()<32>(); }
        else { launch_down.template operator()<16>(); }
        if (use_up_mma) { launch_up_mma.template operator()<32>(); }
        else { launch_up_simt.template operator()<8>(); }
    } else {
        if (down_partial != nullptr) {
            if (fuse_norm_down) { launch_down_mma.template operator()<32>(); }
            else { launch_down_mma.template operator()<64>(); }
        } else {
            launch_down.template operator()<16>();
        }
        if (use_up_mma) { launch_up_mma.template operator()<32>(); }
        else { launch_up_simt.template operator()<8>(); }
    }
}

// Single-kernel queue-based fused Hyper-Connection (Basalt hc_fused_a3b style, zero grid.sync())
// supporting streams=4 decode/verify widths (T <= 16) with W8G32_F16S weights across
// (hidden=2048, low_rank=256) and Qwen4-35B-A3B (hidden=2560, low_rank=320).
// `T=1` defaults to high-occupancy 128-CTA stream_norm_split + w8_down_silu_t1_pair +
// w8_up_finish_t1 (`LUMENFOLD_HC_T1_FUSED=1` opts T=1 into persistent fused kernel for tuning).
constexpr int kHcFusedHC    = 4;
constexpr int kHcFusedSlots = 64;

template <int kHcN, int kHcLR>
struct HcFusedGeo {
    static constexpr int N      = kHcN;
    static constexpr int HC     = 4;
    static constexpr int D      = kHcN * HC;
    static constexpr int LR     = kHcLR;
    static constexpr int CnHS   = 2 * HC;
    static constexpr int CnW    = kHcN / 2;
    static constexpr int CnRG   = 32;
    static constexpr int CnG    = kHcLR / CnRG;
    static constexpr int CnDown = CnG * CnHS;
    static constexpr int CnInj  = CnHS;
    static constexpr int MinNu  = kHcN / 32;
    static constexpr int MaxNu  = kHcN / 16;
};

struct alignas(256) HcFusedCtr {
    unsigned v;
    unsigned pad[63];
};
struct HcFusedSync {
    HcFusedCtr q;
    HcFusedCtr norm;
    HcFusedCtr down;
    HcFusedCtr exit;
};
static_assert(sizeof(HcFusedSync) == 1024);

struct HcFusedParams {
    const __nv_bfloat16* residual; // No __restrict__: may alias residual_out in combine_and_mix.
    __nv_bfloat16* residual_out;   // No __restrict__: may alias residual in combine_and_mix.
    const __nv_bfloat16* __restrict__ combine_block_output;
    const float* __restrict__ combine_extra;
    const float* __restrict__ combine_inject;
    const float* __restrict__ gamma;
    const std::uint8_t* __restrict__ down_codes;
    const std::uint8_t* __restrict__ down_scales;
    const std::uint8_t* __restrict__ up_codes;
    const std::uint8_t* __restrict__ up_scales;
    const __nv_bfloat16* __restrict__ inject_weight;
    float* __restrict__ cnp;
    float* __restrict__ cnp_inj;
    float* __restrict__ inv;
    __nv_bfloat16* __restrict__ mixed;
    float* __restrict__ inject_out;
    HcFusedSync* __restrict__ sync;
    float eps;
    int tokens;
    int nb;
    int norm_items;
    int nu;
    int down_padded_k;
    int up_padded_k;
};

template <int kHcN, int kHcLR, int kMaxT>
union HcFusedSmem {
    using G                        = HcFusedGeo<kHcN, kHcLR>;
    static_assert(kMaxT == 4 || kMaxT == 8 || kMaxT == 16);
    static constexpr int kXStride  = G::CnW + 8;
    static constexpr int kLoStride = G::LR + 8;
    struct {
        float ssp[8];
    } norm;
    struct {
        alignas(16) std::uint8_t codes[G::CnRG * G::CnW];
        alignas(16) std::uint16_t scales[G::CnRG * (G::CnW / 32)];
        alignas(16) __nv_bfloat16 x_bf16[kMaxT * kXStride];
    } down;
    struct {
        alignas(16) __nv_bfloat16 w[G::HC * G::CnW];
        alignas(16) float x_f32[kMaxT * G::CnW];
        float inj_half[G::HC][2][kMaxT];
    } inj;
    struct {
        float red[2][4][16][kMaxT + 1];
    } red;
    struct {
        alignas(16) std::uint8_t codes[G::HC * 32 * G::LR];
        alignas(16) std::uint16_t scales[G::HC * 32 * (G::LR / 32)];
        alignas(16) float gamma[G::HC][32];
        alignas(16) __nv_bfloat16 rp[kMaxT * G::HC * 32];
        alignas(16) float px[kMaxT * G::HC * 32];
        float rs[kMaxT][G::HC];
        alignas(16) __nv_bfloat16 lo[kMaxT * kLoStride];
        alignas(16) __nv_bfloat16 logits[G::HC][kMaxT][32];
        alignas(16) __nv_bfloat16 mixed[kMaxT * 32];
    } up;
};

__device__ __forceinline__ void hc_cta_signal_u32(unsigned* ctr, int tid) {
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        asm volatile("red.release.gpu.global.add.u32 [%0], 1;" : : "l"(ctr) : "memory");
    }
}

__device__ __forceinline__ void hc_cta_wait_u32(const unsigned* ctr, unsigned target, int tid) {
    if (tid == 0) {
        while (hc_ld_acquire_u32(ctr) < target) {}
    }
    __syncthreads();
}

template <int kHcN>
__device__ __forceinline__ void hc_up_slice(int u, int nu, int& c0, int& nc) {
    constexpr int kChunks8 = kHcN / 8;
    c0                     = (u * kChunks8 / nu) * 8;
    const int c1           = ((u + 1) * kChunks8 / nu) * 8;
    nc                     = c1 - c0;
}

__device__ __forceinline__ uint2 hc_load_rp4(const __nv_bfloat16* res_ptr,
                                             const __nv_bfloat16* bo_ptr, const float* extra_ptr,
                                             float combine_w, bool do_combine) {
    const uint2 rv = *reinterpret_cast<const uint2*>(res_ptr);
    if (!do_combine) { return rv; }
    const uint2 bv = *reinterpret_cast<const uint2*>(bo_ptr);
    float4 ex{};
    if (extra_ptr != nullptr) { ex = *reinterpret_cast<const float4*>(extra_ptr); }
    const auto* rp  = reinterpret_cast<const __nv_bfloat162*>(&rv);
    const auto* bp  = reinterpret_cast<const __nv_bfloat162*>(&bv);
    const float2 r0 = __bfloat1622float2(rp[0]);
    const float2 r1 = __bfloat1622float2(rp[1]);
    const float2 b0 = __bfloat1622float2(bp[0]);
    const float2 b1 = __bfloat1622float2(bp[1]);
    const float e0  = extra_ptr != nullptr ? b0.x + ex.x : b0.x;
    const float e1  = extra_ptr != nullptr ? b0.y + ex.y : b0.y;
    const float e2  = extra_ptr != nullptr ? b1.x + ex.z : b1.x;
    const float e3  = extra_ptr != nullptr ? b1.y + ex.w : b1.y;
    uint2 out;
    auto* op = reinterpret_cast<__nv_bfloat162*>(&out);
    op[0]    = __floats2bfloat162_rn(r0.x + combine_w * e0, r0.y + combine_w * e1);
    op[1]    = __floats2bfloat162_rn(r1.x + combine_w * e2, r1.y + combine_w * e3);
    return out;
}

template <int kHcN, int kHcLR, int kMaxT>
__device__ __forceinline__ void hc_issue_down_weights(const HcFusedParams& p, int d, int tid,
                                                      HcFusedSmem<kHcN, kHcLR, kMaxT>& sh) {
    using G                     = HcFusedGeo<kHcN, kHcLR>;
    const int g                 = d >> 3;
    const int hs                = d & 7;
    const int row0              = g * G::CnRG;
    const int col0              = hs * G::CnW;
    constexpr int kDownChunks   = G::CnW / 16;
    constexpr int kTotalChunks  = G::CnRG * kDownChunks;
    constexpr int kDownScChunks = G::CnW / 32 / 8;
    static_assert((kDownChunks % 8) == 0);
    for (int item = tid; item < kTotalChunks; item += kThreads) {
        const int r     = item / kDownChunks;
        const int chunk = item - r * kDownChunks;
        const int dst_c = chunk ^ (r & 7);
        cp_async<16, Cache::cg>(&sh.down.codes[r * G::CnW + dst_c * 16],
                                p.down_codes +
                                    static_cast<std::int64_t>(row0 + r) * p.down_padded_k + col0 +
                                    chunk * 16);
    }
    if (tid < G::CnRG * kDownScChunks) {
        const int r   = tid / kDownScChunks;
        const int sc4 = tid - r * kDownScChunks;
        cp_async<16, Cache::ca>(&sh.down.scales[r * (G::CnW / 32) + sc4 * 8],
                                p.down_scales +
                                    (static_cast<std::int64_t>(row0 + r) * (p.down_padded_k / 32) +
                                     hs * (G::CnW / 32) + sc4 * 8) *
                                        2);
    }
}

template <int kHcN, int kHcLR, int kMaxT>
__device__ __forceinline__ void hc_issue_inj_weights(const HcFusedParams& p, int hs, int tid,
                                                     HcFusedSmem<kHcN, kHcLR, kMaxT>& sh) {
    using G                    = HcFusedGeo<kHcN, kHcLR>;
    const int col0             = hs * G::CnW;
    constexpr int kInjChunks   = G::CnW / 8;
    constexpr int kTotalChunks = G::HC * kInjChunks;
    for (int item = tid; item < kTotalChunks; item += kThreads) {
        const int row   = item / kInjChunks;
        const int chunk = item - row * kInjChunks;
        cp_async<16, Cache::cg>(&sh.inj.w[row * G::CnW + chunk * 8],
                                p.inject_weight +
                                    static_cast<std::int64_t>(row) * G::D + col0 + chunk * 8);
    }
}

template <int kHcN, int kHcLR, int kMaxT>
__device__ __forceinline__ void hc_issue_up_weights(const HcFusedParams& p, int u, int nu, int tid,
                                                    HcFusedSmem<kHcN, kHcLR, kMaxT>& sh) {
    using G = HcFusedGeo<kHcN, kHcLR>;
    int c0 = 0, nc = 0;
    hc_up_slice<kHcN>(u, nu, c0, nc);
    constexpr int kUpChunks = G::LR / 16;
    constexpr int kXorMask  = (kUpChunks % 8 == 0) ? 7 : 3;
    const int total_chunks  = G::HC * nc * kUpChunks;
    for (int item = tid; item < total_chunks; item += kThreads) {
        const int r     = item / kUpChunks;
        const int chunk = item - r * kUpChunks;
        const int s     = r / nc;
        const int dd    = r - s * nc;
        const int dst_c = chunk ^ (dd & kXorMask);
        cp_async<16, Cache::cg>(&sh.up.codes[r * G::LR + dst_c * 16],
                                p.up_codes +
                                    static_cast<std::int64_t>(s * G::N + c0 + dd) * p.up_padded_k +
                                    chunk * 16);
    }
    constexpr int kScGroups = G::LR / 32;
    const int total_scales  = G::HC * nc * kScGroups;
    const int p_sc_groups   = p.up_padded_k / 32;
    const auto* sc_ptr      = reinterpret_cast<const std::uint16_t*>(p.up_scales);
    for (int item = tid; item < total_scales; item += kThreads) {
        const int r  = item / kScGroups;
        const int g  = item - r * kScGroups;
        const int s  = r / nc;
        const int dd = r - s * nc;
        sh.up.scales[item] =
            __ldg(&sc_ptr[static_cast<std::int64_t>(s * G::N + c0 + dd) * p_sc_groups + g]);
    }
    if (tid < G::HC * nc) {
        const int s  = tid / nc;
        const int dd = tid - s * nc;
        sh.up.gamma[s][dd] = __ldg(p.gamma + static_cast<std::int64_t>(s) * G::N + c0 + dd);
    }
}

// Computes per-(token, stream) inverse RMS before down/inject projections so W_down quantizes
// BF16(x * inv * gamma) identically to stream_norm_kernel + launch_w8_decode_mix.
template <int kHcN, bool kCombine>
__device__ __forceinline__ void hc_run_norm_item(const HcFusedParams& p, int item, int tid,
                                                 int warp, int lane, float* ssp) {
    constexpr int kD   = kHcN * kHcFusedHC;
    constexpr int kV4  = kHcN / 4;
    const int t        = item >> 2;
    const int c        = item & 3;
    const float cw     = kCombine ? p.combine_inject[t * kHcFusedHC + c] : 0.0F;
    float sum_sq       = 0.0F;
    for (int idx = tid; idx < kV4; idx += kThreads) {
        const int d_in_stream = idx * 4;
        const int col_in_res  = c * kHcN + d_in_stream;
        const __nv_bfloat16* res_t =
            p.residual + static_cast<std::int64_t>(t) * kD + col_in_res;
        const __nv_bfloat16* bo_t =
            kCombine
                ? (p.combine_block_output + static_cast<std::int64_t>(t) * kHcN + d_in_stream)
                : nullptr;
        const float* ex_t =
            (kCombine && p.combine_extra != nullptr)
                ? (p.combine_extra + static_cast<std::int64_t>(t) * kHcN + d_in_stream)
                : nullptr;
        const uint2 rp    = hc_load_rp4(res_t, bo_t, ex_t, cw, kCombine);
        const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&rp);
        const float2 f0   = __bfloat1622float2(pairs[0]);
        const float2 f1   = __bfloat1622float2(pairs[1]);
        sum_sq            = fmaf(f0.x, f0.x, sum_sq);
        sum_sq            = fmaf(f0.y, f0.y, sum_sq);
        sum_sq            = fmaf(f1.x, f1.x, sum_sq);
        sum_sq            = fmaf(f1.y, f1.y, sum_sq);
    }
    warp_sum(sum_sq);
    if (lane == 0) { ssp[warp] = sum_sq; }
    __syncthreads();
    if (tid == 0) {
        float total = 0.0F;
#pragma unroll
        for (int w = 0; w < 8; ++w) { total += ssp[w]; }
        p.inv[t * kHcFusedHC + c] = rsqrtf(total / static_cast<float>(kHcN) + p.eps);
    }
}

template <int kHcN, int kHcLR, int kMaxT, bool kCombine, bool kAsFloat>
__device__ __forceinline__ void hc_compute_cn_x(
    const HcFusedParams& p, int hs, int tid,
    typename std::conditional_t<kAsFloat, float, __nv_bfloat16>* x_dst) {
    using G                = HcFusedGeo<kHcN, kHcLR>;
    constexpr int kXStride = kAsFloat ? G::CnW : HcFusedSmem<kHcN, kHcLR, kMaxT>::kXStride;
    constexpr int kCnVec4  = G::CnW / 4;
    const int c            = hs >> 1;
    for (int idx = tid; idx < kCnVec4; idx += kThreads) {
        const int d_in_stream = (hs & 1) * G::CnW + idx * 4;
        const int col_in_res  = c * G::N + d_in_stream;
        const float4 g4       = __ldg(reinterpret_cast<const float4*>(p.gamma + col_in_res));
        uint2 rp[kMaxT];
        float inv[kMaxT];
#pragma unroll
        for (int t = 0; t < kMaxT; ++t) {
            if (t < p.tokens) {
                inv[t]         = __ldcg(&p.inv[t * G::HC + c]);
                const float cw = kCombine ? p.combine_inject[t * G::HC + c] : 0.0F;
                const __nv_bfloat16* res_t =
                    p.residual + static_cast<std::int64_t>(t) * G::D + col_in_res;
                const __nv_bfloat16* bo_t =
                    kCombine ? (p.combine_block_output + static_cast<std::int64_t>(t) * G::N +
                                d_in_stream)
                             : nullptr;
                const float* ex_t =
                    (kCombine && p.combine_extra != nullptr)
                        ? (p.combine_extra + static_cast<std::int64_t>(t) * G::N + d_in_stream)
                        : nullptr;
                rp[t] = hc_load_rp4(res_t, bo_t, ex_t, cw, kCombine);
            }
        }
#pragma unroll
        for (int t = 0; t < kMaxT; ++t) {
            if (t < p.tokens) {
                const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&rp[t]);
                const float2 f0   = __bfloat1622float2(pairs[0]);
                const float2 f1   = __bfloat1622float2(pairs[1]);
                const float sc    = inv[t];
                const float x0    = f0.x * sc * g4.x;
                const float x1    = f0.y * sc * g4.y;
                const float x2    = f1.x * sc * g4.z;
                const float x3    = f1.y * sc * g4.w;
                if constexpr (kAsFloat) {
                    *reinterpret_cast<float4*>(x_dst + t * kXStride + idx * 4) =
                        make_float4(x0, x1, x2, x3);
                } else {
                    uint2 x_out;
                    auto* op = reinterpret_cast<__nv_bfloat162*>(&x_out);
                    op[0]    = __floats2bfloat162_rn(x0, x1);
                    op[1]    = __floats2bfloat162_rn(x2, x3);
                    *reinterpret_cast<uint2*>(x_dst + t * kXStride + idx * 4) = x_out;
                }
            }
        }
    }
}

template <int kHcN, int kHcLR, int kMaxT, bool kCombine>
__device__ __forceinline__ void hc_run_down_item(const HcFusedParams& p, int d, int tid, int warp,
                                                  int lane, HcFusedSync* sy,
                                                  HcFusedSmem<kHcN, kHcLR, kMaxT>& sh) {
    using G                = HcFusedGeo<kHcN, kHcLR>;
    constexpr int kTB      = (kMaxT + 7) / 8;
    constexpr int kDownSG  = G::CnW / 128;
    constexpr int kScStr   = G::CnW / 32;
    const int g            = d >> 3;
    const int hs           = d & 7;
    const int row0         = g * G::CnRG;
    hc_cta_wait_u32(&sy->norm.v, static_cast<unsigned>(p.norm_items), tid);
    hc_compute_cn_x<kHcN, kHcLR, kMaxT, kCombine, false>(p, hs, tid, sh.down.x_bf16);
    cp_wait<0>();
    __syncthreads();

    const int gid    = lane >> 2;
    const int lid    = lane & 3;
    const int warp_m = warp >> 2;
    const int warp_k = warp & 3;
    const int r0     = warp_m * 16 + gid;
    const int r1     = r0 + 8;
    const int col2   = lid * 2;
    const int k_base = warp_k * (kDownSG * 32);
    float acc[kTB][4] = {};
#pragma unroll
    for (int sg = 0; sg < kDownSG; ++sg) {
        const int k32   = k_base + sg * 32;
        const float sc0 = __half2float(__ushort_as_half(sh.down.scales[r0 * kScStr + (k32 >> 5)]));
        const float sc1 = __half2float(__ushort_as_half(sh.down.scales[r1 * kScStr + (k32 >> 5)]));
#pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            const int chunk     = (k32 + kk) >> 4;
            const int off0      = (chunk ^ (r0 & 7)) * 16 + col2;
            const int off1      = (chunk ^ (r1 & 7)) * 16 + col2;
            const unsigned a0   = detail::w8_small_t_bf16_pair_from_s8(
                *reinterpret_cast<const std::uint16_t*>(&sh.down.codes[r0 * G::CnW + off0]),
                sc0);
            const unsigned a1   = detail::w8_small_t_bf16_pair_from_s8(
                *reinterpret_cast<const std::uint16_t*>(&sh.down.codes[r1 * G::CnW + off1]),
                sc1);
            const unsigned a2   = detail::w8_small_t_bf16_pair_from_s8(
                *reinterpret_cast<const std::uint16_t*>(&sh.down.codes[r0 * G::CnW + off0 + 8]),
                sc0);
            const unsigned a3   = detail::w8_small_t_bf16_pair_from_s8(
                *reinterpret_cast<const std::uint16_t*>(&sh.down.codes[r1 * G::CnW + off1 + 8]),
                sc1);
#pragma unroll
            for (int tb = 0; tb < kTB; ++tb) {
                const int raw_t = tb * 8 + (lane & 7);
                const int t_b   = raw_t < p.tokens ? raw_t : 0;
                unsigned b0, b1;
                ldmatrix_x2(
                    b0, b1,
                    smem_addr(&sh.down.x_bf16[t_b * HcFusedSmem<kHcN, kHcLR, kMaxT>::kXStride +
                                              k32 + kk + ((lane >> 3) & 1) * 8]));
                mma_bf16(acc[tb][0], acc[tb][1], acc[tb][2], acc[tb][3], a0, a1, a2, a3, b0, b1);
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int tb = 0; tb < kTB; ++tb) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int tl = tb * 8 + 2 * lid + (e & 1);
            if (tl < p.tokens) {
                sh.red.red[warp_m][warp_k][gid + 8 * (e >> 1)][tl] = acc[tb][e];
            }
        }
    }
    __syncthreads();
    const int total_out = p.tokens * G::CnRG;
    for (int idx = tid; idx < total_out; idx += kThreads) {
        const int t   = idx >> 5;
        const int r   = idx & 31;
        const int wm  = r >> 4;
        const int rl  = r & 15;
        const float s = sh.red.red[wm][0][rl][t] + sh.red.red[wm][1][rl][t] +
                        sh.red.red[wm][2][rl][t] + sh.red.red[wm][3][rl][t];
        p.cnp[(t * G::CnHS + hs) * G::LR + row0 + r] = s;
    }
}

template <int kHcN, int kHcLR, int kMaxT, bool kCombine>
__device__ __forceinline__ void hc_run_inj_item(const HcFusedParams& p, int hs, int tid, int warp,
                                                 int lane, HcFusedSync* sy,
                                                 HcFusedSmem<kHcN, kHcLR, kMaxT>& sh) {
    using G = HcFusedGeo<kHcN, kHcLR>;
    hc_cta_wait_u32(&sy->norm.v, static_cast<unsigned>(p.norm_items), tid);
    hc_compute_cn_x<kHcN, kHcLR, kMaxT, kCombine, true>(p, hs, tid, sh.inj.x_f32);
    cp_wait<0>();
    __syncthreads();
    const int row         = warp >> 1;
    const int khalf       = warp & 1;
    constexpr int kHalfW  = G::CnW / 2;
    constexpr int kIters  = kHalfW / 128;
    const int k_off       = khalf * kHalfW;
    float acc[kMaxT]      = {};
#pragma unroll
    for (int iter = 0; iter < kIters; ++iter) {
        const int d     = k_off + iter * 128 + lane * 4;
        const uint2 wv  = *reinterpret_cast<const uint2*>(&sh.inj.w[row * G::CnW + d]);
        const auto* wp  = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const float2 w0 = __bfloat1622float2(wp[0]);
        const float2 w1 = __bfloat1622float2(wp[1]);
#pragma unroll
        for (int t = 0; t < kMaxT; ++t) {
            if (t < p.tokens) {
                const float4 xv = *reinterpret_cast<const float4*>(&sh.inj.x_f32[t * G::CnW + d]);
                acc[t]          = fmaf(w0.x, xv.x, acc[t]);
                acc[t]          = fmaf(w0.y, xv.y, acc[t]);
                acc[t]          = fmaf(w1.x, xv.z, acc[t]);
                acc[t]          = fmaf(w1.y, xv.w, acc[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < kMaxT; ++t) {
        if (t < p.tokens) {
            warp_sum(acc[t]);
            if (lane == 0) { sh.inj.inj_half[row][khalf][t] = acc[t]; }
        }
    }
    __syncthreads();
    const int inj_cnt = p.tokens * G::HC;
    for (int idx = tid; idx < inj_cnt; idx += kThreads) {
        const int t = idx >> 2;
        const int r = idx & 3;
        p.cnp_inj[(t * G::CnHS + hs) * G::HC + r] =
            sh.inj.inj_half[r][0][t] + sh.inj.inj_half[r][1][t];
    }
}

template <int kHcN, int kHcLR, int kMaxT, bool kCombine, bool kInject>
__device__ __forceinline__ void hc_run_up_item(const HcFusedParams& p, int u, int nu, int tid,
                                                int warp, int lane, HcFusedSync* sy,
                                                HcFusedSmem<kHcN, kHcLR, kMaxT>& sh) {
    using G = HcFusedGeo<kHcN, kHcLR>;
    int c0 = 0, nc = 0;
    hc_up_slice<kHcN>(u, nu, c0, nc);
    __syncthreads();

    const int n4      = nc >> 2;
    const int pre_cnt = p.tokens * G::HC * n4;
    for (int idx = tid; idx < pre_cnt; idx += kThreads) {
        const int t    = idx / (G::HC * n4);
        const int rem  = idx - t * G::HC * n4;
        const int s    = rem / n4;
        const int d4   = rem - s * n4;
        const int dd   = d4 * 4;
        const float cw = kCombine ? p.combine_inject[t * G::HC + s] : 0.0F;
        const __nv_bfloat16* res_t =
            p.residual + static_cast<std::int64_t>(t) * G::D + static_cast<std::int64_t>(s) * G::N +
            c0 + dd;
        const __nv_bfloat16* bo_t =
            kCombine ? (p.combine_block_output + static_cast<std::int64_t>(t) * G::N + c0 + dd)
                     : nullptr;
        const float* ex_t =
            (kCombine && p.combine_extra != nullptr)
                ? (p.combine_extra + static_cast<std::int64_t>(t) * G::N + c0 + dd)
                : nullptr;
        const uint2 rp = hc_load_rp4(res_t, bo_t, ex_t, cw, kCombine);
        if constexpr (kCombine) {
            *reinterpret_cast<uint2*>(&sh.up.rp[(t * G::HC + s) * 32 + dd]) = rp;
        }
        const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&rp);
        const float2 f0   = __bfloat1622float2(pairs[0]);
        const float2 f1   = __bfloat1622float2(pairs[1]);
        const float4 g4   = *reinterpret_cast<const float4*>(&sh.up.gamma[s][dd]);
        *reinterpret_cast<float4*>(&sh.up.px[(t * G::HC + s) * 32 + dd]) =
            make_float4(f0.x * g4.x, f0.y * g4.y, f1.x * g4.z, f1.y * g4.w);
    }

    constexpr unsigned kTargetDown = kInject ? (G::CnDown + G::CnInj) : G::CnDown;
    hc_cta_wait_u32(&sy->down.v, kTargetDown, tid);

    if constexpr (kCombine) {
        const int n8    = nc >> 3;
        const int r_cnt = p.tokens * G::HC * n8;
        for (int idx = tid; idx < r_cnt; idx += kThreads) {
            const int t   = idx / (G::HC * n8);
            const int rem = idx - t * G::HC * n8;
            const int s   = rem / n8;
            const int d8  = rem - s * n8;
            const int dd  = d8 * 8;
            *reinterpret_cast<uint4*>(p.residual_out + static_cast<std::int64_t>(t) * G::D +
                                      static_cast<std::int64_t>(s) * G::N + c0 + dd) =
                *reinterpret_cast<const uint4*>(&sh.up.rp[(t * G::HC + s) * 32 + dd]);
        }
    }

    if (tid < p.tokens * G::HC) {
        const int t    = tid >> 2;
        const int s    = tid & 3;
        sh.up.rs[t][s] = __ldcg(&p.inv[t * G::HC + s]);
    }
    for (int r = tid; r < G::LR; r += kThreads) {
        float dot_acc[kMaxT];
#pragma unroll
        for (int t = 0; t < kMaxT; ++t) {
            if (t < p.tokens) {
                const float* base = p.cnp + (t * G::CnHS) * G::LR + r;
                float sum         = 0.0F;
#pragma unroll
                for (int s = 0; s < G::HC; ++s) {
                    sum += __ldcg(base + (2 * s) * G::LR) + __ldcg(base + (2 * s + 1) * G::LR);
                }
                dot_acc[t] = sum;
            }
        }
#pragma unroll
        for (int t = 0; t < kMaxT; ++t) {
            if (t < p.tokens) {
                const float rounded = __bfloat162float(__float2bfloat16_rn(dot_acc[t]));
                sh.up.lo[t * HcFusedSmem<kHcN, kHcLR, kMaxT>::kLoStride + r] =
                    __float2bfloat16_rn(silu(rounded * 0.25F));
            }
        }
    }
    if constexpr (kInject) {
        if (u == 0 && tid < p.tokens * G::HC) {
            const int t        = tid >> 2;
            const int row      = tid & 3;
            float dot          = 0.0F;
            const float* ibase = p.cnp_inj + (t * G::CnHS) * G::HC + row;
#pragma unroll
            for (int s = 0; s < G::HC; ++s) {
                dot += __ldcg(ibase + (2 * s) * G::HC) + __ldcg(ibase + (2 * s + 1) * G::HC);
            }
            p.inject_out[t * G::HC + row] = 2.0F * sigmoid(dot * 0.25F);
        }
    }
    cp_wait<0>();
    __syncthreads();

    constexpr int kUpChunks = G::LR / 16;
    constexpr int kXorMask  = (kUpChunks % 8 == 0) ? 7 : 3;
    constexpr int kScGroups = G::LR / 32;
    constexpr int kTB       = (kMaxT + 7) / 8;
    const int gid           = lane >> 2;
    const int lid           = lane & 3;
    const int s             = warp >> 1;
    const int m             = warp & 1;
    const int dd_base       = 16 * m;
    if (dd_base < nc) {
        const int r0     = dd_base + gid;
        const int r1     = r0 + 8;
        const int d0_loc = r0 < nc ? r0 : 0;
        const int d1_loc = r1 < nc ? r1 : 0;
        const int row0_i = s * nc + d0_loc;
        const int row1_i = s * nc + d1_loc;
        const int col2   = lid * 2;
        float acc[kTB][4] = {};
#pragma unroll
        for (int g = 0; g < kScGroups; ++g) {
            const int k32   = g * 32;
            const float sc0 = __half2float(__ushort_as_half(sh.up.scales[row0_i * kScGroups + g]));
            const float sc1 = __half2float(__ushort_as_half(sh.up.scales[row1_i * kScGroups + g]));
#pragma unroll
            for (int kk = 0; kk < 32; kk += 16) {
                const int chunk   = (k32 + kk) >> 4;
                const int off0    = (chunk ^ (d0_loc & kXorMask)) * 16 + col2;
                const int off1    = (chunk ^ (d1_loc & kXorMask)) * 16 + col2;
                const unsigned a0 = detail::w8_small_t_bf16_pair_from_s8(
                    *reinterpret_cast<const std::uint16_t*>(&sh.up.codes[row0_i * G::LR + off0]),
                    sc0);
                const unsigned a1 = detail::w8_small_t_bf16_pair_from_s8(
                    *reinterpret_cast<const std::uint16_t*>(&sh.up.codes[row1_i * G::LR + off1]),
                    sc1);
                const unsigned a2 = detail::w8_small_t_bf16_pair_from_s8(
                    *reinterpret_cast<const std::uint16_t*>(
                        &sh.up.codes[row0_i * G::LR + off0 + 8]),
                    sc0);
                const unsigned a3 = detail::w8_small_t_bf16_pair_from_s8(
                    *reinterpret_cast<const std::uint16_t*>(
                        &sh.up.codes[row1_i * G::LR + off1 + 8]),
                    sc1);
#pragma unroll
                for (int tb = 0; tb < kTB; ++tb) {
                    const int raw_t = tb * 8 + (lane & 7);
                    const int t_b   = raw_t < p.tokens ? raw_t : 0;
                    unsigned b0, b1;
                    ldmatrix_x2(
                        b0, b1,
                        smem_addr(&sh.up.lo[t_b * HcFusedSmem<kHcN, kHcLR, kMaxT>::kLoStride + k32 +
                                            kk + ((lane >> 3) & 1) * 8]));
                    mma_bf16(acc[tb][0], acc[tb][1], acc[tb][2], acc[tb][3], a0, a1, a2, a3, b0,
                             b1);
                }
            }
        }
#pragma unroll
        for (int tb = 0; tb < kTB; ++tb) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int dd = dd_base + gid + 8 * (e >> 1);
                const int t  = tb * 8 + 2 * lid + (e & 1);
                if (dd < nc && t < p.tokens) {
                    sh.up.logits[s][t][dd] = __float2bfloat16_rn(acc[tb][e]);
                }
            }
        }
    }
    __syncthreads();
    const int ep_cnt = p.tokens * nc;
    for (int idx = tid; idx < ep_cnt; idx += kThreads) {
        const int t  = idx / nc;
        const int dd = idx - t * nc;
        float sum    = 0.0F;
#pragma unroll
        for (int st = 0; st < G::HC; ++st) {
            const float logit = __bfloat162float(sh.up.logits[st][t][dd]);
            const float n_val = sh.up.px[(t * G::HC + st) * 32 + dd] * sh.up.rs[t][st];
            sum               = fmaf(sigmoid(logit), n_val, sum);
        }
        sh.up.mixed[t * 32 + dd] = __float2bfloat16_rn(sum * 0.25F);
    }
    __syncthreads();
    const int n8    = nc >> 3;
    const int w_cnt = p.tokens * n8;
    for (int idx = tid; idx < w_cnt; idx += kThreads) {
        const int t  = idx / n8;
        const int d8 = idx - t * n8;
        *reinterpret_cast<uint4*>(p.mixed + static_cast<std::int64_t>(t) * G::N + c0 + d8 * 8) =
            *reinterpret_cast<const uint4*>(&sh.up.mixed[t * 32 + d8 * 8]);
    }
}

template <int kHcN, int kHcLR, int kMaxT, bool kCombine, bool kInject>
__global__ void __launch_bounds__(kThreads, 1) w8_hc_fused_kernel(
    const __grid_constant__ HcFusedParams p) {
    using G = HcFusedGeo<kHcN, kHcLR>;
    extern __shared__ __align__(16) unsigned char raw_smem[];
    __shared__ int s_item;
    auto& sh              = *reinterpret_cast<HcFusedSmem<kHcN, kHcLR, kMaxT>*>(raw_smem);
    const int tid         = static_cast<int>(threadIdx.x);
    const int lane        = tid & 31;
    const int warp        = tid >> 5;
    const int nb          = p.nb;
    HcFusedSync* const sy = p.sync;
    constexpr int kCnND   = kInject ? (G::CnDown + G::CnInj) : G::CnDown;
    const int norm_items  = p.norm_items;
    const int down_end    = norm_items + G::CnDown;
    const int cnd_end     = norm_items + kCnND;
    const int end_item    = cnd_end + p.nu;

    if (tid == 0) { s_item = static_cast<int>(atomicAdd(&sy->q.v, 1u)); }
    __syncthreads();
    int item    = s_item;
    bool staged = false;
    if (item >= norm_items && item < end_item) {
        if (item < down_end) {
            hc_issue_down_weights<kHcN, kHcLR, kMaxT>(p, item - norm_items, tid, sh);
        } else if (kInject && item < cnd_end) {
            hc_issue_inj_weights<kHcN, kHcLR, kMaxT>(p, item - down_end, tid, sh);
        } else {
            hc_issue_up_weights<kHcN, kHcLR, kMaxT>(p, item - cnd_end, p.nu, tid, sh);
        }
        cp_commit();
        staged = true;
    }
    pdl::wait_for_dependencies();

    while (item < end_item) {
        if (item < norm_items) {
            hc_run_norm_item<kHcN, kCombine>(p, item, tid, warp, lane, sh.norm.ssp);
            hc_cta_signal_u32(&sy->norm.v, tid);
        } else if (item < down_end) {
            if (!staged) {
                hc_issue_down_weights<kHcN, kHcLR, kMaxT>(p, item - norm_items, tid, sh);
                cp_commit();
            }
            hc_run_down_item<kHcN, kHcLR, kMaxT, kCombine>(p, item - norm_items, tid, warp, lane, sy,
                                                           sh);
            hc_cta_signal_u32(&sy->down.v, tid);
        } else if (kInject && item < cnd_end) {
            if (!staged) {
                hc_issue_inj_weights<kHcN, kHcLR, kMaxT>(p, item - down_end, tid, sh);
                cp_commit();
            }
            hc_run_inj_item<kHcN, kHcLR, kMaxT, kCombine>(p, item - down_end, tid, warp, lane, sy,
                                                          sh);
            hc_cta_signal_u32(&sy->down.v, tid);
        } else {
            if (!staged) {
                hc_issue_up_weights<kHcN, kHcLR, kMaxT>(p, item - cnd_end, p.nu, tid, sh);
                cp_commit();
            }
            hc_run_up_item<kHcN, kHcLR, kMaxT, kCombine, kInject>(p, item - cnd_end, p.nu, tid,
                                                                  warp, lane, sy, sh);
        }
        staged = false;
        __syncthreads();
        if (tid == 0) {
            const unsigned q_cur = *reinterpret_cast<const volatile unsigned*>(&sy->q.v);
            s_item = (q_cur >= static_cast<unsigned>(end_item))
                         ? end_item
                         : static_cast<int>(atomicAdd(&sy->q.v, 1u));
        }
        __syncthreads();
        item = s_item;
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        if (atomicAdd(&sy->exit.v, 1u) == static_cast<unsigned>(nb - 1)) {
            sy->q.v    = 0u;
            sy->norm.v = 0u;
            sy->down.v = 0u;
            sy->exit.v = 0u;
            __threadfence();
        }
    }
    __syncthreads();
    pdl::trigger_dependents();
}

struct HcFusedDevState {
    std::atomic<bool> ready{false};
    bool ok = false;
    int sms = 0;
    int max_smem = 0;
    bool shape_ok[2][3] = {}; // [0=(2048,256), 1=(2560,320)] x [0=T4, 1=T8, 2=T16]
    HcFusedSync* sync = nullptr;
    std::atomic<std::uint32_t> slot{0};
};
HcFusedDevState g_hc_fused_dev[16];
std::mutex g_hc_fused_mu;

bool ensure_hc_fused_device(cudaStream_t stream, int shape_idx = -1, int t_idx = -1,
                            int* sms_out = nullptr, HcFusedSync** sync_out = nullptr,
                            bool allow_init = true) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        (void)cudaGetLastError();
        return false;
    }
    HcFusedDevState& d = g_hc_fused_dev[dev];
    if (!d.ready.load(std::memory_order_acquire)) {
        if (!allow_init) { return false; }
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        if (stream != nullptr && cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
            cap_status != cudaStreamCaptureStatusNone) {
            return false;
        }
        std::lock_guard<std::mutex> lock(g_hc_fused_mu);
        if (!d.ready.load(std::memory_order_relaxed)) {
            int sms = 0, optin = 0;
            bool ok = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
                      cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) ==
                          cudaSuccess &&
                      sms > 0;
            HcFusedSync* sync_ptr = nullptr;
            if (ok) {
                const std::size_t sync_bytes = static_cast<std::size_t>(kHcFusedSlots) * sizeof(HcFusedSync);
                ok = cudaMalloc(reinterpret_cast<void**>(&sync_ptr), sync_bytes) == cudaSuccess &&
                     cudaMemset(sync_ptr, 0, sync_bytes) == cudaSuccess;
            }
            const auto set_attr = [&](auto* fn, std::size_t smem) {
                return static_cast<std::size_t>(optin) >= smem &&
                       cudaFuncSetAttribute(reinterpret_cast<const void*>(fn),
                                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            static_cast<int>(smem)) == cudaSuccess;
            };
            const auto cfg_group = [&]<int kHcN, int kHcLR, int kMaxT>() {
                constexpr std::size_t kSmem = sizeof(HcFusedSmem<kHcN, kHcLR, kMaxT>);
                return set_attr(w8_hc_fused_kernel<kHcN, kHcLR, kMaxT, false, false>, kSmem) &&
                       set_attr(w8_hc_fused_kernel<kHcN, kHcLR, kMaxT, false, true>, kSmem) &&
                       set_attr(w8_hc_fused_kernel<kHcN, kHcLR, kMaxT, true, false>, kSmem) &&
                       set_attr(w8_hc_fused_kernel<kHcN, kHcLR, kMaxT, true, true>, kSmem);
            };
            if (ok) {
                d.shape_ok[0][0] = cfg_group.template operator()<2048, 256, 4>();
                d.shape_ok[0][1] = cfg_group.template operator()<2048, 256, 8>();
                d.shape_ok[0][2] = cfg_group.template operator()<2048, 256, 16>();
                d.shape_ok[1][0] = cfg_group.template operator()<2560, 320, 4>();
                d.shape_ok[1][1] = cfg_group.template operator()<2560, 320, 8>();
                d.shape_ok[1][2] = cfg_group.template operator()<2560, 320, 16>();
                (void)cudaGetLastError();
                const bool any_shape = d.shape_ok[0][0] || d.shape_ok[0][1] || d.shape_ok[0][2] ||
                                       d.shape_ok[1][0] || d.shape_ok[1][1] || d.shape_ok[1][2];
                if (!any_shape) { ok = false; }
            }
            if (!ok && sync_ptr != nullptr) {
                (void)cudaFree(sync_ptr);
                sync_ptr = nullptr;
            }
            (void)cudaGetLastError();
            d.sms      = sms;
            d.max_smem = optin;
            d.sync     = sync_ptr;
            d.ok       = ok;
            d.ready.store(true, std::memory_order_release);
        }
    }
    if (!d.ok) { return false; }
    if (shape_idx >= 0 && t_idx >= 0 && !d.shape_ok[shape_idx][t_idx]) { return false; }
    if (sms_out != nullptr) { *sms_out = d.sms; }
    if (sync_out != nullptr) {
        const std::uint32_t slot = d.slot.fetch_add(1u, std::memory_order_relaxed) % kHcFusedSlots;
        *sync_out = d.sync + slot;
    }
    return true;
}

void prewarm_hc_fused_device() { (void)ensure_hc_fused_device(nullptr, -1, -1, nullptr, nullptr, true); }

bool hc_t1_fused_enabled() noexcept {
    static const bool enabled = [] {
        const char* raw = std::getenv("LUMENFOLD_HC_T1_FUSED");
        return raw != nullptr && std::strcmp(raw, "1") == 0;
    }();
    return enabled;
}

bool try_launch_w8_hc_fused(
    const __nv_bfloat16* combine_block_output, const float* combine_extra,
    const float* combine_inject, const Tensor& residual, __nv_bfloat16* residual_out,
    const HyperConnectionWeights& weights, std::int32_t streams, std::int32_t hidden,
    std::int32_t low_rank, std::int32_t tokens, float eps, Tensor& mixed, Tensor* inject,
    WorkspaceArena& workspace, cudaStream_t stream) {
    const bool is_2048 = (hidden == 2048 && low_rank == 256);
    const bool is_2560 = (hidden == 2560 && low_rank == 320);
    const int min_tokens = hc_t1_fused_enabled() ? 1 : 2;
    if (streams != kHcFusedHC || (!is_2048 && !is_2560) || tokens < min_tokens || tokens > 16 ||
        !is_w8(weights.down) || !is_w8(weights.up) ||
        weights.down.padded_shape[1] < hidden * kHcFusedHC ||
        (weights.down.padded_shape[1] % 32) != 0 ||
        weights.up.padded_shape[1] < low_rank || (weights.up.padded_shape[1] % 32) != 0 ||
        !w8_decode_mix_allowed()) {
        return false;
    }
    const bool has_combine = combine_block_output != nullptr;
    const bool has_inject  = inject != nullptr;
    if ((reinterpret_cast<std::uintptr_t>(residual.data) & 15u) != 0 ||
        (reinterpret_cast<std::uintptr_t>(weights.norm.data) & 15u) != 0 ||
        (reinterpret_cast<std::uintptr_t>(mixed.data) & 15u) != 0 ||
        (reinterpret_cast<std::uintptr_t>(weights.down.qdata) & 15u) != 0 ||
        (reinterpret_cast<std::uintptr_t>(weights.down.scales) & 15u) != 0 ||
        (reinterpret_cast<std::uintptr_t>(weights.up.qdata) & 15u) != 0 ||
        (reinterpret_cast<std::uintptr_t>(weights.up.scales) & 1u) != 0) {
        return false;
    }
    if (has_combine) {
        if ((reinterpret_cast<std::uintptr_t>(combine_block_output) & 15u) != 0 ||
            (combine_extra != nullptr && (reinterpret_cast<std::uintptr_t>(combine_extra) & 15u) != 0) ||
            combine_inject == nullptr ||
            (has_inject && combine_inject == static_cast<const float*>(inject->data))) {
            return false;
        }
    }
    if (has_inject && ((reinterpret_cast<std::uintptr_t>(weights.inject.qdata) & 15u) != 0)) {
        return false;
    }
    const int shape_idx = is_2048 ? 0 : 1;
    const int t_idx     = (tokens <= 4) ? 0 : (tokens <= 8 ? 1 : 2);
    const std::size_t cnp_bytes =
        round_256(static_cast<std::size_t>(tokens) * (2 * kHcFusedHC) * low_rank * sizeof(float));
    const std::size_t inj_bytes =
        has_inject ? round_256(static_cast<std::size_t>(tokens) * (2 * kHcFusedHC) * kHcFusedHC *
                               sizeof(float))
                   : 0;
    const std::size_t inv_bytes =
        round_256(static_cast<std::size_t>(tokens) * kHcFusedHC * sizeof(float));
    const std::size_t need_bytes = cnp_bytes + inj_bytes + inv_bytes + 3 * 256;
    if (workspace.used() + need_bytes > workspace.capacity()) { return false; }

    int nb            = 0;
    HcFusedSync* sync = nullptr;
    if (!ensure_hc_fused_device(stream, shape_idx, t_idx, &nb, &sync, true)) { return false; }

    auto scope         = workspace.scope();
    DeviceSpan cnp_s   = workspace.alloc_bytes(cnp_bytes);
    DeviceSpan inj_s   = has_inject ? workspace.alloc_bytes(inj_bytes) : DeviceSpan{};
    DeviceSpan inv_s   = workspace.alloc_bytes(inv_bytes);

    const int norm_items = tokens * kHcFusedHC;
    const int cn_down    = (low_rank / 32) * (2 * kHcFusedHC);
    const int cn_nd      = has_inject ? (cn_down + (2 * kHcFusedHC)) : cn_down;
    const int min_nu     = hidden / 32;
    const int max_nu     = hidden / 16;
    const int nu         = std::max(min_nu, std::min(max_nu, nb - norm_items - cn_nd));

    HcFusedParams p{};
    p.residual             = static_cast<const __nv_bfloat16*>(residual.data);
    p.residual_out         = has_combine ? residual_out : nullptr;
    p.combine_block_output = combine_block_output;
    p.combine_extra        = combine_extra;
    p.combine_inject       = combine_inject;
    p.gamma                = static_cast<const float*>(weights.norm.data);
    p.down_codes           = static_cast<const std::uint8_t*>(weights.down.qdata);
    p.down_scales          = static_cast<const std::uint8_t*>(weights.down.scales);
    p.up_codes             = static_cast<const std::uint8_t*>(weights.up.qdata);
    p.up_scales            = static_cast<const std::uint8_t*>(weights.up.scales);
    p.inject_weight        = has_inject ? static_cast<const __nv_bfloat16*>(weights.inject.qdata)
                                        : nullptr;
    p.cnp                  = static_cast<float*>(cnp_s.data);
    p.cnp_inj              = has_inject ? static_cast<float*>(inj_s.data) : nullptr;
    p.inv                  = static_cast<float*>(inv_s.data);
    p.mixed                = static_cast<__nv_bfloat16*>(mixed.data);
    p.inject_out           = has_inject ? static_cast<float*>(inject->data) : nullptr;
    p.sync                 = sync;
    p.eps                  = eps;
    p.tokens               = tokens;
    p.nb                   = nb;
    p.norm_items           = norm_items;
    p.nu                   = nu;
    p.down_padded_k        = weights.down.padded_shape[1];
    p.up_padded_k          = weights.up.padded_shape[1];

    const auto launch = [&]<int kHcN, int kHcLR, int kMaxT>() {
        const pdl::LaunchConfig cfg{dim3(static_cast<unsigned>(nb)), dim3(kThreads),
                                    sizeof(HcFusedSmem<kHcN, kHcLR, kMaxT>), stream};
        if (has_combine) {
            if (has_inject) {
                CUDA_CHECK(pdl::launch_dependent(
                    cfg, w8_hc_fused_kernel<kHcN, kHcLR, kMaxT, true, true>, p));
            } else {
                CUDA_CHECK(pdl::launch_dependent(
                    cfg, w8_hc_fused_kernel<kHcN, kHcLR, kMaxT, true, false>, p));
            }
        } else {
            if (has_inject) {
                CUDA_CHECK(pdl::launch_dependent(
                    cfg, w8_hc_fused_kernel<kHcN, kHcLR, kMaxT, false, true>, p));
            } else {
                CUDA_CHECK(pdl::launch_dependent(
                    cfg, w8_hc_fused_kernel<kHcN, kHcLR, kMaxT, false, false>, p));
            }
        }
    };
    if (is_2048) {
        if (tokens <= 4) { launch.template operator()<2048, 256, 4>(); }
        else if (tokens <= 8) { launch.template operator()<2048, 256, 8>(); }
        else { launch.template operator()<2048, 256, 16>(); }
    } else {
        if (tokens <= 4) { launch.template operator()<2560, 320, 4>(); }
        else if (tokens <= 8) { launch.template operator()<2560, 320, 8>(); }
        else { launch.template operator()<2560, 320, 16>(); }
    }
    return true;
}

void launch_hyper_connection_mix_impl(
    const __nv_bfloat16* combine_block_output, const float* combine_extra,
    const float* combine_inject, const Tensor& residual, __nv_bfloat16* residual_out,
    const HyperConnectionWeights& weights, std::int32_t streams, float eps, Tensor& mixed,
    Tensor* inject, WorkspaceArena& workspace, cudaStream_t stream) {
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

    if (try_launch_w8_hc_fused(combine_block_output, combine_extra, combine_inject, residual,
                               residual_out, weights, streams, hidden, low_rank, tokens, eps,
                               mixed, inject, workspace, stream)) {
        return;
    }

    static const std::int32_t down_mma_min = [] {
        const char* raw = std::getenv("LUMENFOLD_HC_DOWN_MMA_MIN");
        if (raw != nullptr && *raw != '\0') { return std::atoi(raw); }
        return 2;
    }();
    static const std::int32_t down_mma_max = [] {
        const char* raw = std::getenv("LUMENFOLD_HC_DOWN_MMA_MAX");
        if (raw != nullptr && *raw != '\0') { return std::atoi(raw); }
        return std::numeric_limits<std::int32_t>::max();
    }();
    const bool decode_mix_eligible =
        streams == 4 && tokens > 0 && tokens <= kW8DirectTokens && is_w8(weights.down) &&
        is_w8(weights.up) && (weights.down.k % 8) == 0 && (weights.up.k % 8) == 0 &&
        w8_decode_mix_allowed();
    const bool down_splitk_shape =
        is_w8(weights.down) && (low_rank % 16) == 0 && (width % 32) == 0 &&
        (weights.down.padded_shape[1] % 32) == 0 &&
        (reinterpret_cast<std::uintptr_t>(weights.down.qdata) & 15u) == 0;
    const bool prefill_splitk_eligible =
        streams == 4 && tokens > kW8DirectTokens && tokens <= std::min(down_mma_max, 256) &&
        low_rank <= 320 && down_splitk_shape && w8_decode_mix_allowed();

    const std::size_t base_allocs =
        round_256(static_cast<std::size_t>(low_rank) * tokens * 2) +
        round_256(static_cast<std::size_t>(streams) * tokens * sizeof(float)) +
        (inject != nullptr ? round_256(static_cast<std::size_t>(streams) * streams * tokens *
                                       sizeof(float))
                           : 0) +
        3 * 256;
    std::int32_t down_k_splits = 0;
    const auto fits_splits = [&](std::int32_t splits) {
        const std::size_t partial_need =
            round_256(static_cast<std::size_t>(low_rank) * tokens * splits * sizeof(float)) + 256;
        return workspace.used() + base_allocs + partial_need <= workspace.capacity();
    };
    if (down_splitk_shape && tokens >= down_mma_min &&
        ((decode_mix_eligible && tokens >= 2) || prefill_splitk_eligible)) {
        const std::int32_t target_splits =
            (low_rank <= 64 && streams == 4)
                ? (tokens <= kW8DirectTokens ? ((width / 32) >= 128 ? 32 : 8)
                                             : (tokens <= 256 && (width / 32) >= 64 ? 16 : 8))
                : ((low_rank <= 320 && streams == 4 && tokens <= kW8DirectTokens &&
                    (width / 32) >= 128)
                       ? 16
                       : 8);
        if (fits_splits(target_splits)) {
            down_k_splits = target_splits;
        } else if (target_splits > 8 && fits_splits(8)) {
            down_k_splits = 8;
        }
    }

    const bool norm_ptr_aligned =
        (hidden % 32) == 0 &&
        ((reinterpret_cast<std::uintptr_t>(residual.data) & 15u) == 0) &&
        ((reinterpret_cast<std::uintptr_t>(weights.norm.data) & 15u) == 0);
    const bool norm_aligned = streams == 4 && norm_ptr_aligned;
    static const bool w8a8_imma_allowed = [] {
        const char* raw = std::getenv("LUMENFOLD_HC_DOWN_W8A8");
        return raw == nullptr || *raw == '\0' || std::atoi(raw) != 0;
    }();
    const bool use_down_w8a8_imma =
        w8a8_imma_allowed && tokens > 256 && tokens <= down_mma_max && down_splitk_shape &&
        (width % 64) == 0 && (weights.down.padded_shape[1] % 64) == 0 && norm_ptr_aligned;
    const bool use_down_mma =
        !use_down_w8a8_imma && tokens > kW8DirectTokens && tokens <= down_mma_max &&
        down_splitk_shape && norm_aligned;
    const bool splitk_fuse_norm = down_k_splits > 0 && norm_aligned;
    const bool fuse_norm_down =
        !use_down_w8a8_imma && norm_aligned &&
        (splitk_fuse_norm ||
         (use_down_mma && !(prefill_splitk_eligible && down_k_splits > 0)));
    const bool pdl_downstream =
        decode_mix_eligible || (prefill_splitk_eligible && down_k_splits > 0) || use_down_mma ||
        use_down_w8a8_imma;

    auto scope = workspace.scope();
    Tensor normalized =
        (fuse_norm_down || use_down_w8a8_imma) ? Tensor{} : workspace.alloc(DType::BF16, {width, tokens});
    Tensor norm_i8 =
        use_down_w8a8_imma ? workspace.alloc(DType::I8, {width, tokens}) : Tensor{};
    Tensor norm_scales =
        use_down_w8a8_imma ? workspace.alloc(DType::FP16, {width / 32, tokens}) : Tensor{};
    Tensor low        = workspace.alloc(DType::BF16, {low_rank, tokens});
    Tensor inv        = workspace.alloc(DType::FP32, {streams, tokens});
    Tensor shares{};
    if (inject != nullptr) { shares = workspace.alloc(DType::FP32, {streams * streams, tokens}); }

    const unsigned norm_blocks = static_cast<unsigned>(tokens) * streams;
    const auto* residual_data  = static_cast<const __nv_bfloat16*>(residual.data);
    const auto* gamma          = static_cast<const float*>(weights.norm.data);
    const bool has_combine     = combine_block_output != nullptr;
    const auto dispatch_norm   = [&]<bool kInject, int kStreams>() {
        const auto run = [&]<bool kSingle, int kNormThreads, bool kDoCombine>() {
            const auto* inject_rows =
                kInject ? static_cast<const __nv_bfloat16*>(weights.inject.qdata) : nullptr;
            auto* norm_out = (fuse_norm_down || use_down_w8a8_imma)
                                 ? nullptr
                                 : static_cast<__nv_bfloat16*>(normalized.data);
            auto* i8_out   = use_down_w8a8_imma ? static_cast<std::int8_t*>(norm_i8.data) : nullptr;
            auto* i8_sc    = use_down_w8a8_imma ? static_cast<__half*>(norm_scales.data) : nullptr;
            auto* inv_out  = static_cast<float*>(inv.data);
            auto* share_out = kInject ? static_cast<float*>(shares.data) : nullptr;
            const pdl::LaunchConfig norm_launch{dim3(norm_blocks), dim3(kNormThreads), 0, stream};
            const auto launch_norm = [&]<bool kWriteNorm, bool kWriteNormI8, bool kTrigger>() {
                if constexpr (!kWriteNormI8) {
                    if (try_launch_stream_norm_split<kInject, kStreams, kTrigger, kDoCombine,
                                                     kWriteNorm>(
                            residual_data, gamma, inject_rows, hidden, streams, tokens, eps,
                            norm_out, inv_out, share_out, combine_block_output, combine_extra,
                            combine_inject, residual_out, stream)) {
                        return;
                    }
                }
                if constexpr (kTrigger) {
                    CUDA_CHECK(pdl::launch_dependent(
                        norm_launch,
                        stream_norm_kernel<kInject, kStreams, kSingle, true, kDoCombine,
                                           kNormThreads, kWriteNorm, kWriteNormI8>,
                        residual_data, gamma, inject_rows, hidden, streams, eps, norm_out, inv_out,
                        share_out, combine_block_output, combine_extra, combine_inject,
                        residual_out, i8_out, i8_sc));
                } else {
                    stream_norm_kernel<kInject, kStreams, kSingle, false, kDoCombine,
                                       kNormThreads, kWriteNorm, kWriteNormI8>
                        <<<norm_blocks, kNormThreads, 0, stream>>>(
                            residual_data, gamma, inject_rows, hidden, streams, eps, norm_out,
                            inv_out, share_out, combine_block_output, combine_extra, combine_inject,
                            residual_out, i8_out, i8_sc);
                    CUDA_CHECK(cudaGetLastError());
                }
            };
            if (use_down_w8a8_imma) {
                launch_norm.template operator()<false, true, true>();
            } else if (fuse_norm_down) {
                if (pdl_downstream) { launch_norm.template operator()<false, false, true>(); }
                else { launch_norm.template operator()<false, false, false>(); }
            } else {
                if (pdl_downstream) { launch_norm.template operator()<true, false, true>(); }
                else { launch_norm.template operator()<true, false, false>(); }
            }
        };
        const auto dispatch_combine = [&]<bool kSingle, int kNormThreads>() {
            if (has_combine) {
                run.template operator()<kSingle, kNormThreads, true>();
            } else {
                run.template operator()<kSingle, kNormThreads, false>();
            }
        };
        if (hidden <= kThreads * kNormVec) {
            dispatch_combine.template operator()<true, kThreads>();
        } else if (hidden <= 320 * kNormVec) {
            dispatch_combine.template operator()<true, 320>();
        } else if (hidden <= 512 * kNormVec) {
            dispatch_combine.template operator()<true, 512>();
        } else {
            dispatch_combine.template operator()<false, kThreads>();
        }
    };
    if (inject != nullptr) {
        if (streams == 4) { // Qwen3.8-Flash-Next
            dispatch_norm.template operator()<true, 4>();
        } else {
            dispatch_norm.template operator()<true, 0>();
        }
    } else {
        if (streams == 4) {
            dispatch_norm.template operator()<false, 4>();
        } else {
            dispatch_norm.template operator()<false, 0>();
        }
    }
    CUDA_CHECK(cudaGetLastError());
    if (decode_mix_eligible) {
        float* down_partial = nullptr;
        if (down_k_splits > 0) {
            Tensor partial_t =
                workspace.alloc(DType::FP32, {low_rank, tokens * down_k_splits});
            down_partial = static_cast<float*>(partial_t.data);
        }
        launch_w8_decode_mix(weights, normalized, low, residual_data, gamma,
                             static_cast<const float*>(inv.data),
                             inject != nullptr ? static_cast<const float*>(shares.data) : nullptr,
                             hidden, low_rank, tokens, mixed,
                             inject != nullptr ? static_cast<float*>(inject->data) : nullptr,
                             down_partial, down_k_splits, splitk_fuse_norm, stream);
        return;
    }
    const std::int64_t low_count = static_cast<std::int64_t>(low_rank) * tokens;
    const float low_scale        = 1.0F / static_cast<float>(streams);
    const std::int32_t slices = w8_slices(width);
    if (prefill_splitk_eligible && down_k_splits > 0) {
        Tensor partial_t = workspace.alloc(DType::FP32, {low_rank, tokens * down_k_splits});
        auto* partial_p  = static_cast<float*>(partial_t.data);
        const auto run_prefill_splitk = [&]<int kSplits, bool kFuse>() {
            const dim3 grid(static_cast<unsigned>(low_rank / 16),
                            static_cast<unsigned>(kSplits),
                            static_cast<unsigned>((tokens + 31) / 32));
            CUDA_CHECK(pdl::launch_dependent(
                {grid, dim3(128), 0, stream},
                w8_down_silu_mma_splitk_kernel<32, kSplits, kFuse>,
                kFuse ? residual_data : static_cast<const __nv_bfloat16*>(normalized.data),
                static_cast<const std::uint8_t*>(weights.down.qdata),
                static_cast<const std::uint8_t*>(weights.down.scales),
                kFuse ? gamma : nullptr,
                kFuse ? static_cast<const float*>(inv.data) : nullptr, hidden, low_rank, width,
                weights.down.padded_shape[1], tokens, partial_p));
            const std::int32_t count = static_cast<std::int32_t>(low_count);
            CUDA_CHECK(pdl::launch_dependent(
                {dim3(static_cast<unsigned>((count + 255) / 256)), dim3(256), 0, stream},
                w8_down_silu_reduce_kernel<kSplits>, partial_p, count, low_scale,
                static_cast<__nv_bfloat16*>(low.data)));
        };
        if (splitk_fuse_norm) {
            if (down_k_splits == 16) { run_prefill_splitk.template operator()<16, true>(); }
            else { run_prefill_splitk.template operator()<8, true>(); }
        } else {
            if (down_k_splits == 16) { run_prefill_splitk.template operator()<16, false>(); }
            else { run_prefill_splitk.template operator()<8, false>(); }
        }
    } else if (w8_direct(weights.down, tokens, slices)) {
        Tensor dots = workspace.alloc(DType::FP32, {low_rank, tokens * slices});
        w8_projection(weights.down, normalized, slices, static_cast<float*>(dots.data), nullptr,
                      stream);
        w8_low_finish_kernel<<<grid_for(low_count), kThreads, 0, stream>>>(
            static_cast<const float*>(dots.data), slices, low_count, low_scale,
            static_cast<__nv_bfloat16*>(low.data));
        CUDA_CHECK(cudaGetLastError());
    } else if (use_down_w8a8_imma) {
        const auto launch_down_imma = [&]<int BM, int BN, int WM, int WN>() {
            const dim3 grid(static_cast<unsigned>((low_rank + BM - 1) / BM),
                            static_cast<unsigned>((tokens + BN - 1) / BN));
            constexpr int kBlock = WM * WN * 32;
            CUDA_CHECK(pdl::launch_dependent(
                {grid, dim3(kBlock), 0, stream},
                w8a8_imma_down_silu_kernel<BM, BN, WM, WN>,
                static_cast<const std::int8_t*>(weights.down.qdata),
                static_cast<const std::uint8_t*>(weights.down.scales),
                static_cast<const std::int8_t*>(norm_i8.data),
                static_cast<const __half*>(norm_scales.data), low_rank, width,
                weights.down.padded_shape[1], tokens, low_scale,
                static_cast<__nv_bfloat16*>(low.data)));
        };
        if ((low_rank % 32) != 0 || low_rank <= 64) {
            launch_down_imma.template operator()<16, 32, 1, 4>();
        } else if (tokens > 1024) {
            launch_down_imma.template operator()<32, 64, 2, 4>();
        } else {
            launch_down_imma.template operator()<32, 32, 2, 2>();
        }
    } else if (use_down_mma) {
        const auto launch_down_mma = [&]<int kDownM, int kDownN, bool kFuse>() {
            const dim3 grid(static_cast<unsigned>(low_rank / kDownM),
                            static_cast<unsigned>((tokens + kDownN - 1) / kDownN));
            constexpr int kBlock = (kDownM == 64 || kDownN == 64) ? 256 : 128;
            CUDA_CHECK(pdl::launch_dependent(
                {grid, dim3(kBlock), 0, stream},
                w8_down_silu_mma_prefill_kernel<kDownM, kDownN, kFuse>,
                kFuse ? residual_data : static_cast<const __nv_bfloat16*>(normalized.data),
                static_cast<const std::uint8_t*>(weights.down.qdata),
                static_cast<const std::uint8_t*>(weights.down.scales),
                kFuse ? gamma : nullptr,
                kFuse ? static_cast<const float*>(inv.data) : nullptr, hidden, low_rank, width,
                weights.down.padded_shape[1], tokens, low_scale,
                static_cast<__nv_bfloat16*>(low.data)));
        };
        if (fuse_norm_down) {
            if (tokens > 512 && (low_rank % 64) == 0) {
                launch_down_mma.template operator()<64, 32, true>();
            } else if (tokens > 512 && low_rank <= 64) {
                launch_down_mma.template operator()<16, 64, true>();
            } else {
                launch_down_mma.template operator()<16, 32, true>();
            }
        } else {
            if (tokens <= 512) { launch_down_mma.template operator()<16, 32, false>(); }
            else { launch_down_mma.template operator()<16, 64, false>(); }
        }
    } else {
        cublaslt_projection(weights.down, normalized, low, workspace, stream);
        silu_scale_kernel<<<grid_for(low_count), kThreads, 0, stream>>>(
            static_cast<__nv_bfloat16*>(low.data), low_count, low_scale);
        CUDA_CHECK(cudaGetLastError());
    }
    const float* share_ptr = inject != nullptr ? static_cast<const float*>(shares.data) : nullptr;
    static const bool small_up_128 = [] {
        const char* raw = std::getenv("LUMENFOLD_HC_UP_SMALL_T");
        return raw == nullptr || *raw == '\0' || std::atoi(raw) != 0;
    }();
    if (small_up_128 && streams == 4 && is_w8(weights.up) && tokens > kW8DirectTokens &&
        tokens <= 128 && (hidden % 16) == 0 && (low_rank % 32) == 0 &&
        (weights.up.padded_shape[1] % 32) == 0 &&
        (reinterpret_cast<std::uintptr_t>(weights.up.qdata) & 15u) == 0 && up_finish_allowed()) {
        const dim3 up_grid(static_cast<unsigned>(hidden / 16),
                           static_cast<unsigned>((tokens + 31) / 32));
        CUDA_CHECK(pdl::launch_dependent(
            {up_grid, dim3(128), 0, stream}, w8_up_finish_small_t_kernel<32>,
            static_cast<const __nv_bfloat16*>(low.data),
            static_cast<const std::uint8_t*>(weights.up.qdata),
            static_cast<const std::uint8_t*>(weights.up.scales), low_rank,
            weights.up.padded_shape[1], residual_data, gamma, static_cast<const float*>(inv.data),
            share_ptr, hidden, tokens, static_cast<__nv_bfloat16*>(mixed.data),
            inject != nullptr ? static_cast<float*>(inject->data) : nullptr));
        return;
    }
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

} // namespace

void hyper_connection_mix(const Tensor& residual, const HyperConnectionWeights& weights,
                          std::int32_t streams, float eps, Tensor& mixed, Tensor* inject,
                          WorkspaceArena& workspace, cudaStream_t stream) {
    launch_hyper_connection_mix_impl(nullptr, nullptr, nullptr, residual, nullptr, weights, streams,
                                     eps, mixed, inject, workspace, stream);
}

namespace detail {

void hyper_connection_combine_and_mix(const Tensor& block_output, const float* extra,
                                      const Tensor& combine_inject, Tensor& residual,
                                      const HyperConnectionWeights& weights, std::int32_t streams,
                                      float eps, Tensor& mixed, Tensor* inject_out,
                                      WorkspaceArena& workspace, cudaStream_t stream) {
    const std::int32_t width  = residual.ne[0];
    const std::int32_t tokens = residual.ne[1];
    if (streams < 1 || streams > kMaxStreams || (width % streams) != 0) {
        throw std::invalid_argument("hyper_connection: combine stream count is invalid");
    }
    const std::int32_t hidden = width / streams;
    require_contiguous(residual, DType::BF16, width, tokens, "residual");
    require_contiguous(block_output, DType::BF16, hidden, tokens, "block_output");
    require_contiguous(combine_inject, DType::FP32, streams, tokens, "combine_inject");
    const bool extra_aligned =
        extra == nullptr || (reinterpret_cast<std::uintptr_t>(extra) & 15u) == 0;
    if ((hidden % kNormVec) != 0 || !extra_aligned) {
        hyper_connection_combine(block_output, extra, combine_inject, residual, stream);
        launch_hyper_connection_mix_impl(nullptr, nullptr, nullptr, residual, nullptr, weights,
                                         streams, eps, mixed, inject_out, workspace, stream);
        return;
    }
    launch_hyper_connection_mix_impl(
        static_cast<const __nv_bfloat16*>(block_output.data), extra,
        static_cast<const float*>(combine_inject.data), residual,
        static_cast<__nv_bfloat16*>(residual.data), weights, streams, eps, mixed, inject_out,
        workspace, stream);
}

} // namespace detail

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
