#pragma once

#include "core/pdl.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/kernel/sampling_device.cuh"
#include "ops/linear/w8/w8_rowsplit_storage.cuh"
#include "ops/linear/w8/w8_small_t_mma.cuh"
#include "ops/linear/nvfp4/nvfp4_codec.cuh"
#include "ops/linear/nvfp4/nvfp4_config.h"

#include <cub/block/block_merge_sort.cuh>
#include <cub/warp/warp_merge_sort.cuh>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <math_constants.h>

#include <climits>
#include <cmath>
#include <cstdint>

namespace sinfer::ops {

// DFlash 2's dynamic convolution. One thread writes eight channels of one block row: the eight
// share a channel group (H/G is a multiple of 8), so one pair of dynamic weights per thread.
__global__ void dflash_conv_kernel(const __nv_bfloat16* __restrict__ input,
                                   const __nv_bfloat16* __restrict__ dynamic,
                                   const __nv_bfloat16* __restrict__ base,
                                   const __nv_bfloat16* residual, __nv_bfloat16* out,
                                   int hidden, int columns, int groups, int stage, int width) {
    const int vectors = hidden / 8;
    const long long index = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const bool active     = index < static_cast<long long>(vectors) * columns;

    const auto load = [](const __nv_bfloat16* source, float (&values)[8]) {
        const uint4 packed = *reinterpret_cast<const uint4*>(source);
        const auto* pairs  = reinterpret_cast<const __nv_bfloat162*>(&packed);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 pair = __bfloat1622float2(pairs[i]);
            values[2 * i]     = pair.x;
            values[2 * i + 1] = pair.y;
        }
    };

    int column = 0;
    int channel = 0;
    int row = 0;
    int group = 0;
    long long offset = 0;
    float current[8]{};
    float previous[8]{};
    if (active) {
        column  = static_cast<int>(index / vectors);
        channel = static_cast<int>(index % vectors) * 8;
        row     = column % width;
        group   = channel / (hidden / groups);
        offset  = static_cast<long long>(column) * hidden + channel;
        // Static base conv weights can be preloaded while waiting on upstream PDL producers.
        load(base + (stage * 2) * hidden + channel, current);
        if (row > 0) { load(base + (stage * 2 + 1) * hidden + channel, previous); }
    }
    pdl::wait_for_dependencies();

    if (active) {
        const __nv_bfloat16* weights = dynamic + static_cast<long long>(column) * 4 * groups;
        const float current_dynamic  = __bfloat162float(weights[(stage * 2) * groups + group]);
        const float previous_dynamic = __bfloat162float(weights[(stage * 2 + 1) * groups + group]);
        float x[8], value[8];
        load(input + offset, x);
#pragma unroll
        for (int i = 0; i < 8; ++i) { value[i] = x[i] * (current[i] + current_dynamic); }
        if (row > 0) {
            float before[8];
            load(input + offset - hidden, before);
#pragma unroll
            for (int i = 0; i < 8; ++i) { value[i] += before[i] * (previous[i] + previous_dynamic); }
        }
        if (residual != nullptr) {
            float stream[8];
            load(residual + offset, stream);
#pragma unroll
            for (int i = 0; i < 8; ++i) { value[i] += stream[i]; }
        }
        uint4 packed;
        auto* pairs = reinterpret_cast<__nv_bfloat162*>(&packed);
#pragma unroll
        for (int i = 0; i < 4; ++i) { pairs[i] = __floats2bfloat162_rn(value[2 * i], value[2 * i + 1]); }
        *reinterpret_cast<uint4*>(out + offset) = packed;
    }
    __threadfence();
    __syncthreads();
    pdl::trigger_dependents();
}

// Fused DFlash2 post-sublayer conv(stage, residual) + RMSNorm into the next sublayer's
// normalized hidden buffer. One 256-thread CTA owns one column across all `hidden` channels:
// writes the bit-exact BF16-rounded `residual` update, reduces sum-of-squares in SMEM with
// uniform warp collectives, and emits `norm_out` directly from registers when `hidden <= 2048`.
template <bool DoAblate>
__global__ __launch_bounds__(256) void dflash_conv_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ input, const __nv_bfloat16* __restrict__ dynamic,
    const __nv_bfloat16* __restrict__ base, const __nv_bfloat16* __restrict__ norm_weight,
    float rms_eps, __nv_bfloat16* __restrict__ residual, __nv_bfloat16* __restrict__ norm_out,
    int hidden, int columns, int groups, int stage, int width,
    const float* __restrict__ abl_vec = nullptr, float abl_strength = 0.0F) {
    const int tid          = static_cast<int>(threadIdx.x);
    const int lane         = tid & 31;
    const int warp         = tid >> 5;
    const int column       = static_cast<int>(blockIdx.x);
    const int vectors      = hidden >> 3;
    const int ch_per_group = hidden / groups;
    const int row          = column % width;

    __shared__ float warp_sums[8];
    __shared__ float warp_dot[DoAblate ? 8 : 1];
    __shared__ float warp_vv[DoAblate ? 8 : 1];
    __shared__ float inv_rms_sh;
    __shared__ float abl_coeff_sh;

    const auto load_f8 = [](const __nv_bfloat16* source, float (&values)[8]) {
        const uint4 packed = *reinterpret_cast<const uint4*>(source);
        const auto* pairs  = reinterpret_cast<const __nv_bfloat162*>(&packed);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 pair = __bfloat1622float2(pairs[i]);
            values[2 * i]     = pair.x;
            values[2 * i + 1] = pair.y;
        }
    };

    float pre_cur[8]{};
    float pre_prev[8]{};
    const bool preload_base = (column < columns) && (tid < vectors);
    if (preload_base) {
        const int channel = tid * 8;
        load_f8(base + (stage * 2) * hidden + channel, pre_cur);
        if (row > 0) { load_f8(base + (stage * 2 + 1) * hidden + channel, pre_prev); }
    }
    pdl::wait_for_dependencies();

    float sum_sq                 = 0.0F;
    float dot_xv                 = 0.0F;
    float sum_vv                 = 0.0F;
    uint4 cached_r               = {0U, 0U, 0U, 0U};
    const __nv_bfloat16* weights = dynamic + static_cast<long long>(column) * 4 * groups;
    if (column < columns) {
        for (int vec = tid; vec < vectors; vec += 256) {
            const int channel   = vec * 8;
            const int group     = channel / ch_per_group;
            const long long off = static_cast<long long>(column) * hidden + channel;
            float current[8];
            float previous[8];
            if (vec == tid) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    current[i]  = pre_cur[i];
                    previous[i] = pre_prev[i];
                }
            } else {
                load_f8(base + (stage * 2) * hidden + channel, current);
                if (row > 0) { load_f8(base + (stage * 2 + 1) * hidden + channel, previous); }
            }
            const float current_dynamic =
                __bfloat162float(weights[(stage * 2) * groups + group]);
            const float previous_dynamic =
                __bfloat162float(weights[(stage * 2 + 1) * groups + group]);
            float x[8];
            float value[8];
            load_f8(input + off, x);
#pragma unroll
            for (int i = 0; i < 8; ++i) { value[i] = x[i] * (current[i] + current_dynamic); }
            if (row > 0) {
                float before[8];
                load_f8(input + off - hidden, before);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    value[i] += before[i] * (previous[i] + previous_dynamic);
                }
            }
            float stream[8];
            load_f8(residual + off, stream);
#pragma unroll
            for (int i = 0; i < 8; ++i) { value[i] += stream[i]; }

            uint4 packed_res;
            auto* res_pairs = reinterpret_cast<__nv_bfloat162*>(&packed_res);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                res_pairs[i] = __floats2bfloat162_rn(value[2 * i], value[2 * i + 1]);
            }
            *reinterpret_cast<uint4*>(residual + off) = packed_res;
            if (vec == tid) { cached_r = packed_res; }
            if constexpr (DoAblate) {
                const float4 va = *reinterpret_cast<const float4*>(abl_vec + channel);
                const float4 vb = *reinterpret_cast<const float4*>(abl_vec + channel + 4);
                const float vx[8] = {va.x, va.y, va.z, va.w, vb.x, vb.y, vb.z, vb.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 rp = __bfloat1622float2(res_pairs[i]);
                    const float v0  = vx[2 * i];
                    const float v1  = vx[2 * i + 1];
                    sum_sq += rp.x * rp.x + rp.y * rp.y;
                    dot_xv += rp.x * v0 + rp.y * v1;
                    sum_vv += v0 * v0 + v1 * v1;
                }
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 rp = __bfloat1622float2(res_pairs[i]);
                    sum_sq += rp.x * rp.x + rp.y * rp.y;
                }
            }
        }
    }

    float wsum = sum_sq;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        wsum += __shfl_xor_sync(0xffffffffU, wsum, off);
    }
    if (lane == 0) { warp_sums[warp] = wsum; }
    if constexpr (DoAblate) {
        float wdot = dot_xv;
        float wvv  = sum_vv;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            wdot += __shfl_xor_sync(0xffffffffU, wdot, off);
            wvv  += __shfl_xor_sync(0xffffffffU, wvv, off);
        }
        if (lane == 0) {
            warp_dot[warp] = wdot;
            warp_vv[warp]  = wvv;
        }
    }
    __syncthreads();
    if (tid == 0) {
        float total_sq = 0.0F;
#pragma unroll
        for (int w = 0; w < 8; ++w) { total_sq += warp_sums[w]; }
        if constexpr (DoAblate) {
            float total_dot = 0.0F;
            float total_vv  = 0.0F;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                total_dot += warp_dot[w];
                total_vv  += warp_vv[w];
            }
            const float coeff = abl_strength * total_dot;
            const float total_abl_sq =
                fmaxf(0.0F, total_sq - 2.0F * coeff * total_dot + coeff * coeff * total_vv);
            inv_rms_sh   = rsqrtf(total_abl_sq / static_cast<float>(hidden) + rms_eps);
            abl_coeff_sh = coeff;
        } else {
            inv_rms_sh   = rsqrtf(total_sq / static_cast<float>(hidden) + rms_eps);
            abl_coeff_sh = 0.0F;
        }
    }
    __syncthreads();

    if (column < columns) {
        const float inv_rms = inv_rms_sh;
        const float coeff   = abl_coeff_sh;
        for (int vec = tid; vec < vectors; vec += 256) {
            const int channel   = vec * 8;
            const long long off = static_cast<long long>(column) * hidden + channel;
            const uint4 res_vec =
                (vec == tid) ? cached_r : *reinterpret_cast<const uint4*>(residual + off);
            const uint4 nw_vec    = *reinterpret_cast<const uint4*>(norm_weight + channel);
            const auto* res_pairs = reinterpret_cast<const __nv_bfloat162*>(&res_vec);
            const auto* nw_pairs  = reinterpret_cast<const __nv_bfloat162*>(&nw_vec);
            uint4 out_vec;
            auto* out_pairs = reinterpret_cast<__nv_bfloat162*>(&out_vec);
            if constexpr (DoAblate) {
                const float4 va = *reinterpret_cast<const float4*>(abl_vec + channel);
                const float4 vb = *reinterpret_cast<const float4*>(abl_vec + channel + 4);
                const float vx[8] = {va.x, va.y, va.z, va.w, vb.x, vb.y, vb.z, vb.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 rp = __bfloat1622float2(res_pairs[i]);
                    const float2 np = __bfloat1622float2(nw_pairs[i]);
                    const float ax  = __fmaf_rn(-coeff, vx[2 * i], rp.x);
                    const float ay  = __fmaf_rn(-coeff, vx[2 * i + 1], rp.y);
                    out_pairs[i] =
                        __floats2bfloat162_rn(ax * inv_rms * np.x, ay * inv_rms * np.y);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 rp = __bfloat1622float2(res_pairs[i]);
                    const float2 np = __bfloat1622float2(nw_pairs[i]);
                    out_pairs[i] =
                        __floats2bfloat162_rn(rp.x * inv_rms * np.x, rp.y * inv_rms * np.y);
                }
            }
            *reinterpret_cast<uint4*>(norm_out + off) = out_vec;
        }
    }
    __threadfence();
    __syncthreads();
    pdl::trigger_dependents();
}

namespace dflash2 {

/// The selector's total order: a larger value first, then the lower id.
__device__ __forceinline__ bool beats(float value, int id, float other, int other_id) {
    return value > other || (value == other && id < other_id);
}

template <int MaxK>
__device__ __forceinline__ void insert(float (&values)[MaxK], int (&ids)[MaxK], float value, int id) {
    if (!beats(value, id, values[MaxK - 1], ids[MaxK - 1])) return;
    bool placed = false;
#pragma unroll
    for (int i = MaxK - 1; i > 0; --i) {
        const bool shift = !placed && beats(value, id, values[i - 1], ids[i - 1]);
        if (!placed) {
            values[i] = shift ? values[i - 1] : value;
            ids[i]    = shift ? ids[i - 1] : id;
            placed    = !shift;
        }
    }
    if (!placed) {
        values[0] = value;
        ids[0]    = id;
    }
}

template <int MaxK>
__device__ __forceinline__ void drop_head(float (&values)[MaxK], int (&ids)[MaxK]) {
#pragma unroll
    for (int i = 0; i + 1 < MaxK; ++i) {
        values[i] = values[i + 1];
        ids[i]    = ids[i + 1];
    }
    values[MaxK - 1] = -INFINITY;
    ids[MaxK - 1]    = INT_MAX;
}

/// `k` rounds of a warp-wide merge of each lane's sorted list; round r's winner is passed to
/// `emit(r, value, id)` on lane 0.
template <int MaxK, class Emit>
__device__ __forceinline__ void warp_merge(float (&values)[MaxK], int (&ids)[MaxK], int k, Emit emit) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    for (int round = 0; round < k; ++round) {
        float best = values[0];
        int best_id = ids[0], best_lane = lane;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float other     = __shfl_xor_sync(0xffffffffu, best, offset);
            const int other_id    = __shfl_xor_sync(0xffffffffu, best_id, offset);
            const int other_lane  = __shfl_xor_sync(0xffffffffu, best_lane, offset);
            if (beats(other, other_id, best, best_id) ||
                (other == best && other_id == best_id && other_lane < best_lane)) {
                best = other;
                best_id = other_id;
                best_lane = other_lane;
            }
        }
        if (lane == 0) emit(round, best, best_id);
        if (lane == best_lane) drop_head(values, ids);
    }
}

} // namespace dflash2

template <int MaxK>
__global__ void __launch_bounds__(256)
    dflash_top_k_kernel(const __nv_bfloat16* __restrict__ logits, int rows, int domain, int k,
                        int* __restrict__ ids_out, float* __restrict__ values_out) {
    constexpr int kWarps = 8;
    __shared__ float warp_values[kWarps][MaxK];
    __shared__ int warp_ids[kWarps][MaxK];
    const int column = static_cast<int>(blockIdx.x);
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const __nv_bfloat16* source = logits + static_cast<long long>(column) * rows;

    float values[MaxK];
    int ids[MaxK];
#pragma unroll
    for (int i = 0; i < MaxK; ++i) {
        values[i] = -INFINITY;
        ids[i]    = INT_MAX;
    }
    const auto offer = [&](float value, int row) {
        dflash2::insert(values, ids, value != value ? -INFINITY : value, row);
    };
    pdl::wait_for_dependencies();
    // Eight rows a load when a column starts on 16 bytes; the tail and odd heights go one by one.
    const int vector_end = (rows % 8 == 0) ? (domain / 8) * 8 : 0;
    for (int row = static_cast<int>(threadIdx.x) * 8; row < vector_end; row += 256 * 8) {
        const uint4 packed = __ldcg(reinterpret_cast<const uint4*>(source + row));
        const auto* pairs  = reinterpret_cast<const __nv_bfloat162*>(&packed);
        const float min_v  = values[MaxK - 1];
        if (min_v > -INFINITY) {
            const float2 m = __bfloat1622float2(
                __hmax2(__hmax2(pairs[0], pairs[1]), __hmax2(pairs[2], pairs[3])));
            if (fmaxf(m.x, m.y) < min_v) { continue; }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 pair = __bfloat1622float2(pairs[i]);
            offer(pair.x, row + 2 * i);
            offer(pair.y, row + 2 * i + 1);
        }
    }
    for (int row = vector_end + static_cast<int>(threadIdx.x); row < domain; row += 256) {
        offer(__bfloat162float(source[row]), row);
    }

    dflash2::warp_merge(values, ids, k, [&](int round, float value, int id) {
        warp_values[warp][round] = value;
        warp_ids[warp][round]    = id;
    });
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int i = 0; i < MaxK; ++i) {
            const bool mine = lane < kWarps && i < k;
            values[i]       = mine ? warp_values[lane < kWarps ? lane : 0][i] : -INFINITY;
            ids[i]          = mine ? warp_ids[lane < kWarps ? lane : 0][i] : INT_MAX;
        }
        dflash2::warp_merge(values, ids, k, [&](int round, float value, int id) {
            const long long at = static_cast<long long>(column) * k + round;
            ids_out[at]        = id == INT_MAX ? 0 : id;
            values_out[at]     = value;
        });
    }
    __threadfence();
    __syncthreads();
    pdl::trigger_dependents();
}

// Two-pass row-split DFlash2 top-k for wide vocabularies across narrow decode/verify batches
// (adapted from gpillon/ignis & invergent-ai/surogate, Apache-2.0). Splits each column into
// adaptive power-of-2 chunks (up to kTopKMaxChunks = 64) to saturate 170-SM Blackwell SMs without
// per-launch resets or scratch allocations inside CUDA graphs.
namespace dflash2 {
constexpr int kTopKMaxChunks   = 64;
constexpr int kTopKMaxColumns  = 256;
constexpr int kTopKChunkStride = 32;
__device__ float g_chunk_values[kTopKMaxColumns * kTopKMaxChunks * kTopKChunkStride];
__device__ int g_chunk_ids[kTopKMaxColumns * kTopKMaxChunks * kTopKChunkStride];
__device__ unsigned g_chunk_arrivals[kTopKMaxColumns];
} // namespace dflash2

template <int MaxK>
__global__ void __launch_bounds__(256)
    dflash_top_k_split_kernel(const __nv_bfloat16* __restrict__ logits, int rows, int domain, int k,
                              int chunks, int* __restrict__ ids_out,
                              float* __restrict__ values_out) {
    constexpr int kWarps = 8;
    __shared__ float warp_values[kWarps][MaxK];
    __shared__ int warp_ids[kWarps][MaxK];
    __shared__ int is_last;
    const int chunk             = static_cast<int>(blockIdx.x);
    const int column            = static_cast<int>(blockIdx.y);
    const int warp              = static_cast<int>(threadIdx.x) >> 5;
    const int lane              = static_cast<int>(threadIdx.x) & 31;
    const __nv_bfloat16* source = logits + static_cast<long long>(column) * rows;
    const int span              = ((domain + chunks - 1) / chunks + 7) / 8 * 8;
    const int begin             = min(domain, chunk * span);
    const int end               = min(domain, begin + span);

    float values[MaxK];
    int ids[MaxK];
#pragma unroll
    for (int i = 0; i < MaxK; ++i) {
        values[i] = -INFINITY;
        ids[i]    = INT_MAX;
    }
    const auto offer = [&](float value, int row) {
        dflash2::insert(values, ids, value != value ? -INFINITY : value, row);
    };
    pdl::wait_for_dependencies();
    const int vector_end = (rows % 8 == 0) ? begin + ((end - begin) / 8) * 8 : begin;
    for (int row = begin + static_cast<int>(threadIdx.x) * 8; row < vector_end; row += 256 * 8) {
        const uint4 packed = __ldcg(reinterpret_cast<const uint4*>(source + row));
        const auto* pairs  = reinterpret_cast<const __nv_bfloat162*>(&packed);
        const float min_v  = values[MaxK - 1];
        if (min_v > -INFINITY) {
            const float2 m = __bfloat1622float2(
                __hmax2(__hmax2(pairs[0], pairs[1]), __hmax2(pairs[2], pairs[3])));
            if (fmaxf(m.x, m.y) < min_v) { continue; }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 pair = __bfloat1622float2(pairs[i]);
            offer(pair.x, row + 2 * i);
            offer(pair.y, row + 2 * i + 1);
        }
    }
    for (int row = vector_end + static_cast<int>(threadIdx.x); row < end; row += 256) {
        offer(__bfloat162float(source[row]), row);
    }

    dflash2::warp_merge(values, ids, k, [&](int round, float value, int id) {
        warp_values[warp][round] = value;
        warp_ids[warp][round]    = id;
    });
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int i = 0; i < MaxK; ++i) {
            const bool mine = lane < kWarps && i < k;
            values[i] = mine ? warp_values[lane < kWarps ? lane : 0][i] : -INFINITY;
            ids[i]    = mine ? warp_ids[lane < kWarps ? lane : 0][i] : INT_MAX;
        }
        const long long list =
            (static_cast<long long>(column) * dflash2::kTopKMaxChunks + chunk) *
            dflash2::kTopKChunkStride;
        dflash2::warp_merge(values, ids, k, [&](int round, float value, int id) {
            dflash2::g_chunk_values[list + round] = value;
            dflash2::g_chunk_ids[list + round]    = id;
        });
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        const unsigned arrival = atomicAdd(&dflash2::g_chunk_arrivals[column], 1U);
        const bool last        = (arrival == static_cast<unsigned>(chunks - 1));
        if (last) { atomicExch(&dflash2::g_chunk_arrivals[column], 0U); }
        is_last = last ? 1 : 0;
    }
    __syncthreads();
    if (!is_last) {
        __threadfence();
        pdl::trigger_dependents();
        return;
    }

#pragma unroll
    for (int i = 0; i < MaxK; ++i) {
        values[i] = -INFINITY;
        ids[i]    = INT_MAX;
    }
    const long long col_base =
        static_cast<long long>(column) * dflash2::kTopKMaxChunks * dflash2::kTopKChunkStride;
    for (int idx = static_cast<int>(threadIdx.x); idx < chunks * k; idx += 256) {
        const int c         = idx / k;
        const int r         = idx - c * k;
        const long long off = col_base + static_cast<long long>(c) * dflash2::kTopKChunkStride + r;
        const float v       = __ldcg(&dflash2::g_chunk_values[off]);
        const int id        = __ldcg(&dflash2::g_chunk_ids[off]);
        if (id != INT_MAX) { offer(v, id); }
    }
    dflash2::warp_merge(values, ids, k, [&](int round, float value, int id) {
        warp_values[warp][round] = value;
        warp_ids[warp][round]    = id;
    });
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int i = 0; i < MaxK; ++i) {
            const bool mine = lane < kWarps && i < k;
            values[i]       = mine ? warp_values[lane < kWarps ? lane : 0][i] : -INFINITY;
            ids[i]          = mine ? warp_ids[lane < kWarps ? lane : 0][i] : INT_MAX;
        }
        dflash2::warp_merge(values, ids, k, [&](int round, float value, int id) {
            const long long at = static_cast<long long>(column) * k + round;
            ids_out[at]        = id == INT_MAX ? 0 : id;
            values_out[at]     = value;
        });
    }
    __threadfence();
    __syncthreads();
    pdl::trigger_dependents();
}

inline constexpr int kDFlashSamplePurposeDraft = 5;

template <int StreamsFixed>
__global__ void __launch_bounds__(256) dflash_hc_mean_streams_kernel(
    const __nv_bfloat16* __restrict__ residual, __nv_bfloat16* __restrict__ out,
    int hidden_width, int streams, int columns) {
    const int vectors     = hidden_width / 8;
    const long long index = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long total = static_cast<long long>(vectors) * columns;
    if (index >= total) { return; }
    const int col        = static_cast<int>(index / vectors);
    const int channel    = static_cast<int>(index % vectors) * 8;
    const int eff_s      = StreamsFixed > 0 ? StreamsFixed : streams;
    const float inv_s    = 1.0F / static_cast<float>(eff_s);
    const long long base = static_cast<long long>(col) * eff_s * hidden_width + channel;
    float acc[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
    for (int s = 0; s < (StreamsFixed > 0 ? StreamsFixed : eff_s); ++s) {
        const uint4 packed = *reinterpret_cast<const uint4*>(
            residual + base + static_cast<long long>(s) * hidden_width);
        const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&packed);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 pair = __bfloat1622float2(pairs[i]);
            acc[2 * i] += pair.x;
            acc[2 * i + 1] += pair.y;
        }
    }
    uint4 out_pack;
    auto* out_pairs = reinterpret_cast<__nv_bfloat162*>(&out_pack);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        out_pairs[i] = __floats2bfloat162_rn(acc[2 * i] * inv_s, acc[2 * i + 1] * inv_s);
    }
    *reinterpret_cast<uint4*>(out + static_cast<long long>(col) * hidden_width + channel) = out_pack;
}

// One block per lane, one warp per candidate: a position's K edge scores in parallel, then
// greedy argmax (T<=0 / no sampling) or top-K normalized stochastic draft draw (T>0).
__global__ void dflash_apply_suffix_overrides_kernel(std::int32_t* __restrict__ drafts,
                                                     float* __restrict__ draft_chosen_prob,
                                                     const std::int32_t* __restrict__ override_tokens,
                                                     const std::uint8_t* __restrict__ override_valid,
                                                     std::int32_t draft_stride, std::int32_t k,
                                                     std::int32_t batch_size) {
    const int idx   = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    const int total = k * batch_size;
    if (idx >= total) { return; }
    const int row = idx / k;
    const int col = idx - row * k;
    if (override_valid[idx] != 0) {
        drafts[static_cast<std::int64_t>(row) * draft_stride + col] = override_tokens[idx];
        if (draft_chosen_prob != nullptr) { draft_chosen_prob[idx] = 0.0F; }
    }
}

inline constexpr int kDFlashTreeMaxNodes = 32;

struct DFlashTreeKernelArgs {
    std::int32_t* verify_ids        = nullptr; // [max_nodes * batch]
    std::int8_t* parents            = nullptr; // [max_nodes * batch]
    std::int8_t* depths             = nullptr; // [max_nodes * batch]
    std::uint32_t* ancestor_masks   = nullptr; // [max_nodes * batch]
    std::int32_t* active            = nullptr; // [batch]: 1 if branched tree, 0 if linear chain
    std::int32_t* width_out         = nullptr; // [batch]: emitted verify width <= max_nodes
    std::int32_t* policy_extents    = nullptr; // optional [batch]: width_out - 1
    std::int32_t* policy_valid_cols = nullptr; // optional [batch]: width_out
    const std::int32_t* node_cap    = nullptr; // optional [batch]: dynamic upper cap <= max_nodes
    std::int32_t* q_ids             = nullptr; // optional [max_nodes * q_top_k * batch]
    float* q_probs                  = nullptr; // optional [max_nodes * q_top_k * batch]
    std::int32_t q_top_k            = 0;       // <= 32, selector top-k for Sequoia exact walk
    std::int32_t max_nodes          = 0;       // M in [2, kDFlashTreeMaxNodes]
    float conf_threshold            = 0.88F;
    float edge_scale                = 0.60F;
    const std::int32_t* suffix_branch_tokens = nullptr; // optional [max_nodes * batch] I32
    const std::int32_t* suffix_branch_len    = nullptr; // optional [batch] I32
    bool force_tree                          = false;
};

__device__ __forceinline__ void dflash_walk_score_step(
    int before, const __nv_bfloat16* __restrict__ mid, const __nv_bfloat16* __restrict__ predecessor,
    const __nv_bfloat16* __restrict__ successor, const std::int32_t* __restrict__ col_ids,
    const float* __restrict__ col_values, int k, int dims, int vocab, bool cache_lm, int dvec,
    int tid, int warp, int lane, float4 (&lm_lo)[128], float4 (&lm_hi)[128], float (&scores)[32]) {
    const int clamped_before  = before < 0 ? 0 : (before >= vocab ? vocab - 1 : before);
    const __nv_bfloat16* left = predecessor + static_cast<long long>(clamped_before) * dims;
    if (cache_lm) {
        const auto* l4 = reinterpret_cast<const uint4*>(left);
        const auto* m4 = reinterpret_cast<const uint4*>(mid);
        for (int dv = tid; dv < dvec; dv += blockDim.x) {
            const uint4 lv  = l4[dv];
            const uint4 mv  = m4[dv];
            const auto* lp  = reinterpret_cast<const __nv_bfloat162*>(&lv);
            const auto* mp  = reinterpret_cast<const __nv_bfloat162*>(&mv);
            const float2 p0 = __bfloat1622float2(lp[0]);
            const float2 q0 = __bfloat1622float2(mp[0]);
            const float2 p1 = __bfloat1622float2(lp[1]);
            const float2 q1 = __bfloat1622float2(mp[1]);
            const float2 p2 = __bfloat1622float2(lp[2]);
            const float2 q2 = __bfloat1622float2(mp[2]);
            const float2 p3 = __bfloat1622float2(lp[3]);
            const float2 q3 = __bfloat1622float2(mp[3]);
            lm_lo[dv]       = make_float4(p0.x * q0.x, p0.y * q0.y, p1.x * q1.x, p1.y * q1.y);
            lm_hi[dv]       = make_float4(p2.x * q2.x, p2.y * q2.y, p3.x * q3.x, p3.y * q3.y);
        }
        __syncthreads();
    }
    if (warp < k) {
        const int raw_id           = col_ids[warp];
        const int candidate        = raw_id < 0 ? 0 : (raw_id >= vocab ? vocab - 1 : raw_id);
        const __nv_bfloat16* right = successor + static_cast<long long>(candidate) * dims;
        float sum                  = 0.0F;
        if (cache_lm) {
            const auto* r4 = reinterpret_cast<const uint4*>(right);
            for (int dv = lane; dv < dvec; dv += 32) {
                const float4 a0 = lm_lo[dv];
                const float4 a1 = lm_hi[dv];
                const uint4 rv  = r4[dv];
                const auto* rp  = reinterpret_cast<const __nv_bfloat162*>(&rv);
                const float2 r0 = __bfloat1622float2(rp[0]);
                const float2 r1 = __bfloat1622float2(rp[1]);
                const float2 r2 = __bfloat1622float2(rp[2]);
                const float2 r3 = __bfloat1622float2(rp[3]);
                sum             = fmaf(a0.x, r0.x, sum);
                sum             = fmaf(a0.y, r0.y, sum);
                sum             = fmaf(a0.z, r1.x, sum);
                sum             = fmaf(a0.w, r1.y, sum);
                sum             = fmaf(a1.x, r2.x, sum);
                sum             = fmaf(a1.y, r2.y, sum);
                sum             = fmaf(a1.z, r3.x, sum);
                sum             = fmaf(a1.w, r3.y, sum);
            }
        } else if ((dims & 7) == 0) {
            const auto* l4 = reinterpret_cast<const uint4*>(left);
            const auto* m4 = reinterpret_cast<const uint4*>(mid);
            const auto* r4 = reinterpret_cast<const uint4*>(right);
            for (int dv = lane; dv < dvec; dv += 32) {
                const uint4 lv = l4[dv];
                const uint4 mv = m4[dv];
                const uint4 rv = r4[dv];
                const auto* lp = reinterpret_cast<const __nv_bfloat162*>(&lv);
                const auto* mp = reinterpret_cast<const __nv_bfloat162*>(&mv);
                const auto* rp = reinterpret_cast<const __nv_bfloat162*>(&rv);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 lf = __bfloat1622float2(lp[i]);
                    const float2 mf = __bfloat1622float2(mp[i]);
                    const float2 rf = __bfloat1622float2(rp[i]);
                    sum             = fmaf(lf.x * mf.x, rf.x, sum);
                    sum             = fmaf(lf.y * mf.y, rf.y, sum);
                }
            }
        } else {
            for (int d = lane; d < dims; d += 32) {
                sum += __bfloat162float(left[d]) * __bfloat162float(mid[d]) *
                       __bfloat162float(right[d]);
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_xor_sync(0xffffffffu, sum, offset);
        }
        if (lane == 0) { scores[warp] = col_values[warp] + sum; }
    }
    __syncthreads();
}

__device__ __forceinline__ int dflash_extract_top_distinct(
    const float (&scores)[32], const std::int32_t* __restrict__ col_ids, int k, float temp,
    std::int32_t* __restrict__ out_ids, float* __restrict__ out_probs, int max_out,
    float& out_uncooled_conf, int (&ord)[32]) {
    int n_valid   = 0;
    float best_s  = -CUDART_INF_F;
    for (int j = 0; j < k; ++j) {
        const int id = col_ids[j];
        const float s = scores[j];
        if (id >= 0 && isfinite(s)) {
            ord[n_valid++] = j;
            best_s         = fmaxf(best_s, s);
        }
    }
    if (n_valid == 0 || !isfinite(best_s)) {
        out_uncooled_conf = 0.0F;
        out_ids[0]        = max(0, col_ids[0]);
        out_probs[0]      = 1.0F;
        return 1;
    }
    float uncooled_z = 0.0F;
    float eval_z     = 0.0F;
    const float inv_t = temp > 0.0F ? (1.0F / temp) : 1.0F;
    for (int i = 0; i < n_valid; ++i) {
        const int j   = ord[i];
        const float s = scores[j];
        uncooled_z += (s == best_s) ? 1.0F : expf(s - best_s);
        eval_z     += (s == best_s) ? 1.0F : expf((s - best_s) * inv_t);
    }
    out_uncooled_conf = uncooled_z > 0.0F ? (1.0F / uncooled_z) : 0.0F;
    // Insertion sort descending by score, tie-breaking lower token id.
    for (int a = 1; a < n_valid; ++a) {
        const int key_j = ord[a];
        const float ks  = scores[key_j];
        const int kid   = col_ids[key_j];
        int b           = a - 1;
        while (b >= 0) {
            const int bj   = ord[b];
            const float bs = scores[bj];
            const int bid  = col_ids[bj];
            if (ks > bs || (ks == bs && kid < bid)) {
                ord[b + 1] = bj;
                --b;
            } else {
                break;
            }
        }
        ord[b + 1] = key_j;
    }
    int kept = 0;
    for (int i = 0; i < n_valid && kept < max_out; ++i) {
        const int j   = ord[i];
        const int tok = col_ids[j];
        bool dup      = false;
        for (int p = 0; p < kept; ++p) {
            if (out_ids[p] == tok) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            out_ids[kept]   = tok;
            const float e   = (scores[j] == best_s) ? 1.0F : expf((scores[j] - best_s) * inv_t);
            out_probs[kept] = eval_z > 0.0F ? (e / eval_z) : ((kept == 0) ? 1.0F : 0.0F);
            ++kept;
        }
    }
    if (kept == 0) {
        out_ids[0]   = max(0, col_ids[0]);
        out_probs[0] = 1.0F;
        return 1;
    }
    return kept;
}

__device__ __forceinline__ int dflash_build_aligned_q(
    const float (&scores)[32], const std::int32_t* __restrict__ col_ids, int k,
    const SamplingConfig& cfg, float eff_temp, bool apply_target_filters,
    std::int32_t* __restrict__ out_ids, float* __restrict__ out_probs,
    float& out_uncooled_conf, int (&ord)[32]) {
    int raw[32];
    int raw_cnt = 0;
    for (int j = 0; j < k; ++j) {
        const int id  = col_ids[j];
        const float s = scores[j];
        if (id >= 0 && isfinite(s)) { raw[raw_cnt++] = j; }
    }
    if (raw_cnt == 0) {
        out_uncooled_conf = 0.0F;
        out_ids[0]        = max(0, col_ids[0]);
        out_probs[0]      = 1.0F;
        for (int j = 1; j < k; ++j) {
            out_ids[j]   = -1;
            out_probs[j] = 0.0F;
        }
        return 1;
    }
    for (int a = 1; a < raw_cnt; ++a) {
        const int key_j = raw[a];
        const float ks  = scores[key_j];
        const int kid   = col_ids[key_j];
        int b           = a - 1;
        while (b >= 0) {
            const int bj   = raw[b];
            const float bs = scores[bj];
            const int bid  = col_ids[bj];
            if (ks > bs || (ks == bs && kid < bid)) {
                raw[b + 1] = bj;
                --b;
            } else {
                break;
            }
        }
        raw[b + 1] = key_j;
    }
    int n_dist   = 0;
    float best_s = -CUDART_INF_F;
    for (int a = 0; a < raw_cnt; ++a) {
        const int j   = raw[a];
        const int tok = col_ids[j];
        bool dup      = false;
        for (int p = 0; p < n_dist; ++p) {
            if (col_ids[ord[p]] == tok) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            ord[n_dist++] = j;
            best_s        = fmaxf(best_s, scores[j]);
        }
    }
    float uncooled_z = 0.0F;
    for (int r = 0; r < n_dist; ++r) {
        const float s = scores[ord[r]];
        uncooled_z += (s == best_s) ? 1.0F : expf(s - best_s);
    }
    out_uncooled_conf = uncooled_z > 0.0F ? (1.0F / uncooled_z) : 0.0F;

    int support = n_dist;
    if (apply_target_filters && cfg.temperature > 0.0F) {
        const float filter_t   = (eff_temp > cfg.temperature) ? eff_temp : cfg.temperature;
        const float inv_filter_t = 1.0F / filter_t;
        const int eff_k =
            (cfg.top_k > 0 && cfg.top_k < n_dist) ? cfg.top_k : n_dist;
        const float minp_floor = (cfg.min_p > 0.0F) ? cfg.min_p : -1.0F;
        float sum_minp         = 0.0F;
        for (int r = 0; r < eff_k; ++r) {
            const float s  = scores[ord[r]];
            const float wt = (s == best_s) ? 1.0F : expf((s - best_s) * inv_filter_t);
            if (r == 0 || minp_floor < 0.0F || wt >= minp_floor) { sum_minp += wt; }
        }
        const bool top_p_active = (cfg.top_p > 0.0F && cfg.top_p < 1.0F);
        const float top_p_goal  = cfg.top_p * sum_minp;
        float cum               = 0.0F;
        support                 = 0;
        for (int r = 0; r < eff_k; ++r) {
            const float s  = scores[ord[r]];
            const float wt = (s == best_s) ? 1.0F : expf((s - best_s) * inv_filter_t);
            if (r > 0 && minp_floor >= 0.0F && wt < minp_floor) { break; }
            cum += wt;
            support = r + 1;
            if (top_p_active && cum >= top_p_goal) { break; }
        }
        if (support < 1) { support = 1; }
    }

    const float inv_draw_t = eff_temp > 0.0F ? (1.0F / eff_temp) : 1.0F;
    float zt               = 0.0F;
    for (int r = 0; r < support; ++r) {
        const int j   = ord[r];
        const float s = scores[j];
        const float e = (s == best_s) ? 1.0F : expf((s - best_s) * inv_draw_t);
        out_ids[r]    = col_ids[j];
        out_probs[r]  = e;
        zt += e;
    }
    for (int r = 0; r < support; ++r) {
        out_probs[r] = (zt > 0.0F) ? (out_probs[r] / zt) : (r == 0 ? 1.0F : 0.0F);
    }
    for (int r = support; r < k; ++r) {
        out_ids[r]   = -1;
        out_probs[r] = 0.0F;
    }
    return support;
}

__device__ __forceinline__ int dflash_sample_without_replacement(
    const std::int32_t* q_ids, const float* q_probs, int support, int count,
    unsigned long long seed, int rng_pos, unsigned int rng_sub_base,
    std::int32_t* out_tokens) {
    bool used[32];
    for (int i = 0; i < support; ++i) { used[i] = false; }
    int drawn      = 0;
    float rem_mass = 0.0F;
    for (int i = 0; i < support; ++i) {
        if (q_ids[i] >= 0 && q_probs[i] > 0.0F) { rem_mass += q_probs[i]; }
    }
    const int target = min(count, support);
    for (int m = 0; m < target; ++m) {
        if (m > 0 && !(rem_mass > 1e-7F)) { break; }
        int first_avail = -1;
        for (int i = 0; i < support; ++i) {
            if (!used[i] && q_ids[i] >= 0 && (m == 0 || q_probs[i] > 0.0F)) {
                first_avail = i;
                break;
            }
        }
        if (first_avail < 0) { break; }
        int chosen = first_avail;
        if (rem_mass > 0.0F) {
            const float u =
                sampling_uniform(seed, rng_pos, kDFlashSamplePurposeDraft, rng_sub_base + m) *
                rem_mass;
            float acc = 0.0F;
            for (int i = first_avail; i < support; ++i) {
                if (used[i] || q_ids[i] < 0) { continue; }
                const float p = q_probs[i];
                if (p > 0.0F) {
                    acc += p;
                    chosen = i;
                    if (u < acc) { break; }
                }
            }
        }
        used[chosen]        = true;
        rem_mass            = fmaxf(0.0F, rem_mass - q_probs[chosen]);
        out_tokens[drawn++] = q_ids[chosen];
    }
    return drawn;
}

__global__ void __launch_bounds__(1024, 1) dflash_walk_kernel(const std::int32_t* __restrict__ anchors,
                                   const std::int32_t* __restrict__ ids,
                                   const float* __restrict__ values,
                                   const __nv_bfloat16* __restrict__ hidden,
                                   const __nv_bfloat16* __restrict__ predecessor,
                                   const __nv_bfloat16* __restrict__ successor, int k, int positions,
                                   int dims, int vocab, std::int32_t* __restrict__ drafts,
                                   const std::int32_t* __restrict__ frontiers,
                                   const SamplingConfig* __restrict__ sampling,
                                   std::int32_t* __restrict__ draft_dist_ids,
                                   float* __restrict__ draft_dist_probs,
                                   float* __restrict__ draft_chosen_prob,
                                   float draw_temp_scale,
                                   float* __restrict__ draft_conf = nullptr,
                                   bool aligned_walk              = true,
                                   DFlashTreeKernelArgs tree      = {}) {
    __shared__ float scores[32];
    __shared__ float walk_s[32];
    __shared__ int walk_ids[32];
    __shared__ float walk_wt[32];
    __shared__ float walk_ed[32];
    __shared__ float walk_zt;
    __shared__ float4 lm_lo[128];
    __shared__ float4 lm_hi[128];
    __shared__ int previous;
    __shared__ int sh_want_tree;
    __shared__ int sh_eval_before;
    __shared__ int sh_eval_steps;
    __shared__ int sh_actual_b1;
    __shared__ int sh_cur_node;
    __shared__ int sh_ord[32];
    __shared__ bool sh_kept[32];
    __shared__ std::int32_t sh_tmp_ids[4];
    __shared__ float sh_tmp_probs[4];
    __shared__ std::int32_t sh_root_toks[4];
    __shared__ int sh_sub_extra[4];
    __shared__ int sh_branch_carry;
    __shared__ int sh_drawn2;
    __shared__ std::int32_t sh_d2_toks[2];
    __shared__ int sh_ch0_steps;
    __shared__ int sh_ch1_steps;
    __shared__ int sh_branch_root_node;
    __shared__ float sh_spine_conf[kDFlashTreeMaxNodes];
    __shared__ std::int32_t sh_node_q_ids[kDFlashTreeMaxNodes][32];
    __shared__ float sh_node_q_probs[kDFlashTreeMaxNodes][32];
    __shared__ std::int8_t sh_node_q_cnt[kDFlashTreeMaxNodes];
    __shared__ std::int32_t sh_tree_tok[kDFlashTreeMaxNodes];
    __shared__ std::int8_t sh_tree_par[kDFlashTreeMaxNodes];
    __shared__ std::int8_t sh_tree_dep[kDFlashTreeMaxNodes];
    __shared__ std::uint32_t sh_tree_msk[kDFlashTreeMaxNodes];
    __shared__ int sh_tree_n;
    __shared__ int sh_tree_branched;

    const int lane_index = static_cast<int>(blockIdx.x);
    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const auto clamp     = [vocab](int token) { return token < 0 ? 0 : (token >= vocab ? vocab - 1 : token); };
    pdl::wait_for_dependencies();
    if (tid == 0) {
        previous     = clamp(anchors[lane_index]);
        sh_want_tree = 0;
    }
    __syncthreads();
    const bool has_sampling   = sampling != nullptr && frontiers != nullptr;
    const SamplingConfig cfg  = sampling != nullptr ? sampling[lane_index] : SamplingConfig{};
    const bool use_stochastic = has_sampling && cfg.temperature > 0.0F && draw_temp_scale > 0.0F;
    const int base_frontier   = frontiers != nullptr ? frontiers[lane_index] : 0;
    const bool cache_lm       = (dims & 7) == 0 && dims <= 1024;
    const int dvec            = dims >> 3;

    // Score position 0 first using the anchor token so both linear and tree modes share the pass.
    {
        const int column0        = lane_index * positions;
        const long long col0_off = static_cast<long long>(column0) * k;
        dflash_walk_score_step(previous, hidden + static_cast<long long>(column0) * dims,
                               predecessor, successor, ids + col0_off, values + col0_off, k, dims,
                               vocab, cache_lm, dvec, tid, warp, lane, lm_lo, lm_hi, scores);
    }

    if (tid == 0) {
        const int column0        = lane_index * positions;
        const long long col0_off = static_cast<long long>(column0) * k;
        float p0_uncooled        = 0.0F;
        const float eval_t       = (cfg.temperature > 0.0F) ? cfg.temperature : 1.0F;
        const int root_cnt       = dflash_extract_top_distinct(
            scores, ids + col0_off, k, eval_t, sh_tmp_ids, sh_tmp_probs, 4, p0_uncooled, sh_ord);
        const bool is_sequoia_tree =
            tree.q_ids != nullptr && tree.q_probs != nullptr && tree.q_top_k > 0;
        const bool allow_by_sampling =
            is_sequoia_tree ? (use_stochastic && cfg.top_k != 1)
                            : (!use_stochastic || cfg.top_k != 1);
        const bool stoch_or_forced =
            tree.force_tree ||
            (allow_by_sampling && isfinite(p0_uncooled) && p0_uncooled < tree.conf_threshold &&
             root_cnt >= 2);
        const bool can_tree = tree.verify_ids != nullptr && tree.parents != nullptr &&
                              tree.depths != nullptr && tree.ancestor_masks != nullptr &&
                              tree.max_nodes >= 2 && tree.max_nodes <= kDFlashTreeMaxNodes &&
                              stoch_or_forced;
        sh_want_tree = can_tree ? 1 : 0;
    }
    __syncthreads();

    if (sh_want_tree == 0) {
        for (int position = 0; position < positions; ++position) {
            const int column        = lane_index * positions + position;
            const long long col_off = static_cast<long long>(column) * k;
            if (position > 0) {
                dflash_walk_score_step(previous, hidden + static_cast<long long>(column) * dims,
                                       predecessor, successor, ids + col_off, values + col_off, k,
                                       dims, vocab, cache_lm, dvec, tid, warp, lane, lm_lo, lm_hi,
                                       scores);
            }
            if (warp == 0) {
                const int cand_id = (lane < k) ? ids[col_off + lane] : -1;
                const float s_val = (lane < k) ? scores[lane] : -CUDART_INF_F;
                if (draft_conf != nullptr) {
                    const bool conf_valid = (lane < k) && isfinite(s_val) && (cand_id >= 0);
                    float best_conf_s     = conf_valid ? s_val : -CUDART_INF_F;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        best_conf_s =
                            fmaxf(best_conf_s, __shfl_xor_sync(0xffffffffu, best_conf_s, off));
                    }
                    const float conf_e =
                        (conf_valid && isfinite(best_conf_s))
                            ? ((s_val == best_conf_s) ? 1.0F : expf(s_val - best_conf_s))
                            : 0.0F;
                    float conf_z = conf_e;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        conf_z += __shfl_xor_sync(0xffffffffu, conf_z, off);
                    }
                    if (lane == 0) {
                        draft_conf[column] = (conf_z > 0.0F) ? (1.0F / conf_z) : 0.0F;
                    }
                }
                if (!use_stochastic) {
                    int chosen_tok = 0;
                    if (lane == 0) {
                        int best = 0;
                        for (int j = 1; j < k; ++j) {
                            if (scores[j] > scores[best]) best = j;
                        }
                        chosen_tok     = ids[col_off + best];
                        drafts[column] = chosen_tok;
                        previous       = chosen_tok;
                        if (draft_chosen_prob != nullptr) { draft_chosen_prob[column] = 0.0F; }
                    }
                    chosen_tok = __shfl_sync(0xffffffffu, chosen_tok, 0);
                    if (lane < k && draft_dist_ids != nullptr && draft_dist_probs != nullptr) {
                        draft_dist_ids[col_off + lane]   = cand_id;
                        draft_dist_probs[col_off + lane] = 0.0F;
                    }
                    if (tree.q_ids != nullptr && tree.q_probs != nullptr && tree.q_top_k > 0 &&
                        position < tree.max_nodes - 1 && lane < tree.q_top_k) {
                        const long long q_off =
                            (static_cast<long long>(lane_index) * tree.max_nodes + position) *
                                tree.q_top_k +
                            lane;
                        tree.q_ids[q_off]   = (lane == 0) ? chosen_tok : -1;
                        tree.q_probs[q_off] = (lane == 0) ? 1.0F : 0.0F;
                    }
                } else {
                    const bool valid = (lane < k) && isfinite(s_val) && (cand_id >= 0);
                    float best_s     = valid ? s_val : -CUDART_INF_F;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        best_s = fmaxf(best_s, __shfl_xor_sync(0xffffffffu, best_s, off));
                    }
                    if (!isfinite(best_s)) {
                        int fallback_tok = 0;
                        if (lane == 0) {
                            fallback_tok   = ids[col_off];
                            drafts[column] = fallback_tok;
                            previous       = fallback_tok;
                            if (draft_chosen_prob != nullptr) { draft_chosen_prob[column] = 0.0F; }
                        }
                        fallback_tok = __shfl_sync(0xffffffffu, fallback_tok, 0);
                        if (lane < k && draft_dist_ids != nullptr && draft_dist_probs != nullptr) {
                            draft_dist_ids[col_off + lane]   = cand_id;
                            draft_dist_probs[col_off + lane] = 0.0F;
                        }
                        if (tree.q_ids != nullptr && tree.q_probs != nullptr &&
                            tree.q_top_k > 0 && position < tree.max_nodes - 1 &&
                            lane < tree.q_top_k) {
                            const long long q_off =
                                (static_cast<long long>(lane_index) * tree.max_nodes + position) *
                                    tree.q_top_k +
                                lane;
                            tree.q_ids[q_off]   = (lane == 0) ? fallback_tok : -1;
                            tree.q_probs[q_off] = (lane == 0) ? 1.0F : 0.0F;
                        }
                    } else if (cfg.top_k == 1) {
                        const float e = (valid && s_val == best_s) ? 1.0F : 0.0F;
                        scores[lane]  = e;
                        __syncwarp();
                        int chosen = 0;
                        if (lane == 0) {
                            int best_id = INT_MAX;
                            for (int j = 0; j < k; ++j) {
                                if (scores[j] > 0.0F) {
                                    const int id = ids[col_off + j];
                                    if (id < best_id) {
                                        best_id = id;
                                        chosen  = j;
                                    }
                                }
                            }
                            const int token = ids[col_off + chosen];
                            drafts[column]  = token;
                            previous        = token;
                            if (draft_chosen_prob != nullptr) { draft_chosen_prob[column] = 1.0F; }
                        }
                        chosen = __shfl_sync(0xffffffffu, chosen, 0);
                        if (lane < k && draft_dist_ids != nullptr && draft_dist_probs != nullptr) {
                            draft_dist_ids[col_off + lane]   = cand_id;
                            draft_dist_probs[col_off + lane] = (lane == chosen) ? 1.0F : 0.0F;
                        }
                        if (tree.q_ids != nullptr && tree.q_probs != nullptr &&
                            tree.q_top_k > 0 && position < tree.max_nodes - 1 &&
                            lane < tree.q_top_k) {
                            const long long q_off =
                                (static_cast<long long>(lane_index) * tree.max_nodes + position) *
                                    tree.q_top_k +
                                lane;
                            tree.q_ids[q_off]   = (lane == 0) ? ids[col_off + chosen] : -1;
                            tree.q_probs[q_off] = (lane == 0) ? 1.0F : 0.0F;
                        }
                    } else if (aligned_walk) {
                        const float filter_scale = (draw_temp_scale > 1.0F) ? draw_temp_scale : 1.0F;
                        const float inv_filter_t = 1.0F / (cfg.temperature * filter_scale);
                        const float inv_draw_t   = 1.0F / (cfg.temperature * draw_temp_scale);
                        const float w_tgt =
                            valid ? ((s_val == best_s) ? 1.0F : expf((s_val - best_s) * inv_filter_t))
                                  : 0.0F;
                        const float e_drw =
                            valid ? ((draw_temp_scale >= 1.0F)
                                         ? w_tgt
                                         : ((s_val == best_s) ? 1.0F : expf((s_val - best_s) * inv_draw_t)))
                                  : 0.0F;
                        walk_s[lane]   = valid ? s_val : -CUDART_INF_F;
                        walk_ids[lane] = valid ? cand_id : -1;
                        walk_wt[lane]  = w_tgt;
                        walk_ed[lane]  = e_drw;
                        __syncwarp();
                        int chosen_slot = 0;
                        if (lane == 0) {
                            int (&ord)[32] = sh_ord;
                            int valid_cnt  = 0;
                            for (int j = 0; j < k; ++j) {
                                if (walk_ids[j] >= 0 && isfinite(walk_s[j])) { ord[valid_cnt++] = j; }
                            }
                            for (int a = 1; a < valid_cnt; ++a) {
                                const int key_j = ord[a];
                                const float ks  = walk_s[key_j];
                                const int kid   = walk_ids[key_j];
                                int b           = a - 1;
                                while (b >= 0) {
                                    const float bs = walk_s[ord[b]];
                                    const int bid  = walk_ids[ord[b]];
                                    if (ks > bs || (ks == bs && kid < bid)) {
                                        ord[b + 1] = ord[b];
                                        --b;
                                    } else {
                                        break;
                                    }
                                }
                                ord[b + 1] = key_j;
                            }
                            const int eff_k =
                                (cfg.top_k > 0 && cfg.top_k < valid_cnt) ? cfg.top_k : valid_cnt;
                            const float minp_floor = (cfg.min_p > 0.0F) ? cfg.min_p : -1.0F;
                            float sum_minp         = 0.0F;
                            for (int r = 0; r < eff_k; ++r) {
                                const float wt = walk_wt[ord[r]];
                                if (r == 0 || minp_floor < 0.0F || wt >= minp_floor) {
                                    sum_minp += wt;
                                }
                            }
                            const bool top_p_active = (cfg.top_p > 0.0F && cfg.top_p < 1.0F);
                            const float top_p_goal  = cfg.top_p * sum_minp;
                            float cum               = 0.0F;
                            int support             = 0;
                            for (int r = 0; r < eff_k; ++r) {
                                const float wt = walk_wt[ord[r]];
                                if (r > 0 && minp_floor >= 0.0F && wt < minp_floor) { break; }
                                cum += wt;
                                support = r + 1;
                                if (top_p_active && cum >= top_p_goal) { break; }
                            }
                            if (support < 1) { support = 1; }
                            bool (&kept)[32] = sh_kept;
                            for (int j = 0; j < k; ++j) { kept[j] = false; }
                            float zt = 0.0F;
                            for (int r = 0; r < support; ++r) {
                                const int j = ord[r];
                                kept[j]     = true;
                                zt += walk_ed[j];
                            }
                            for (int j = 0; j < k; ++j) {
                                if (!kept[j]) { walk_ed[j] = 0.0F; }
                            }
                            walk_zt = zt;
                            const float u =
                                sampling_uniform(cfg.seed, base_frontier + position + 1,
                                                 kDFlashSamplePurposeDraft, 0u) *
                                zt;
                            float acc  = 0.0F;
                            int chosen = ord[0];
                            bool found = false;
                            for (int r = 0; r < support; ++r) {
                                const int j    = ord[r];
                                const float ej = walk_ed[j];
                                if (ej > 0.0F) {
                                    if (!found) { chosen = j; }
                                    acc += ej;
                                    if (u < acc) {
                                        chosen = j;
                                        found  = true;
                                        break;
                                    }
                                }
                            }
                            chosen_slot     = chosen;
                            const int token = ids[col_off + chosen];
                            drafts[column]  = token;
                            previous        = token;
                            if (draft_chosen_prob != nullptr) {
                                draft_chosen_prob[column] =
                                    (zt > 0.0F) ? (walk_ed[chosen] / zt) : 1.0F;
                            }
                        }
                        __syncwarp();
                        chosen_slot        = __shfl_sync(0xffffffffu, chosen_slot, 0);
                        const float zt_val = walk_zt;
                        const float qp     = (zt_val > 0.0F)
                                                 ? (walk_ed[lane] / zt_val)
                                                 : ((lane == chosen_slot) ? 1.0F : 0.0F);
                        if (lane < k && draft_dist_ids != nullptr && draft_dist_probs != nullptr) {
                            draft_dist_ids[col_off + lane]   = cand_id;
                            draft_dist_probs[col_off + lane] = qp;
                        }
                        if (tree.q_ids != nullptr && tree.q_probs != nullptr &&
                            tree.q_top_k > 0 && position < tree.max_nodes - 1 &&
                            lane < tree.q_top_k) {
                            const long long q_off =
                                (static_cast<long long>(lane_index) * tree.max_nodes + position) *
                                    tree.q_top_k +
                                lane;
                            tree.q_ids[q_off]   = (qp > 0.0F) ? cand_id : -1;
                            tree.q_probs[q_off] = qp;
                        }
                    } else {
                        const float inv_t = 1.0F / (cfg.temperature * draw_temp_scale);
                        const float e =
                            valid ? ((s_val == best_s) ? 1.0F : expf((s_val - best_s) * inv_t)) : 0.0F;
                        float zt = e;
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            zt += __shfl_xor_sync(0xffffffffu, zt, off);
                        }
                        const float qp = (zt > 0.0F) ? (e / zt) : ((lane == 0) ? 1.0F : 0.0F);
                        if (lane < k && draft_dist_ids != nullptr && draft_dist_probs != nullptr) {
                            draft_dist_ids[col_off + lane]   = cand_id;
                            draft_dist_probs[col_off + lane] = qp;
                        }
                        if (tree.q_ids != nullptr && tree.q_probs != nullptr &&
                            tree.q_top_k > 0 && position < tree.max_nodes - 1 &&
                            lane < tree.q_top_k) {
                            const long long q_off =
                                (static_cast<long long>(lane_index) * tree.max_nodes + position) *
                                    tree.q_top_k +
                                lane;
                            tree.q_ids[q_off]   = (qp > 0.0F) ? cand_id : -1;
                            tree.q_probs[q_off] = qp;
                        }
                        scores[lane] = e;
                        __syncwarp();
                        if (lane == 0) {
                            const float u =
                                sampling_uniform(cfg.seed, base_frontier + position + 1,
                                                 kDFlashSamplePurposeDraft, 0u) *
                                zt;
                            float acc  = 0.0F;
                            int chosen = 0;
                            bool found = false;
                            for (int j = 0; j < k; ++j) {
                                const float ej = scores[j];
                                if (ej > 0.0F) {
                                    if (!found) { chosen = j; }
                                    acc += ej;
                                    if (!found && u < acc) {
                                        chosen = j;
                                        found  = true;
                                        break;
                                    }
                                }
                            }
                            const int token = ids[col_off + chosen];
                            drafts[column]  = token;
                            previous        = token;
                            if (draft_chosen_prob != nullptr) {
                                const float ce = scores[chosen];
                                draft_chosen_prob[column] = (zt > 0.0F) ? (ce / zt) : 1.0F;
                            }
                        }
                    }
                }
            }
            if (position + 1 < positions) { __syncthreads(); }
        }
        if (tree.verify_ids != nullptr) {
            __syncthreads();
            const int cap_m =
                (tree.node_cap != nullptr)
                    ? min(tree.max_nodes, max(2, tree.node_cap[lane_index]))
                    : tree.max_nodes;
            const int lin_w          = min(cap_m, positions + 1);
            const long long tree_off = static_cast<long long>(lane_index) * tree.max_nodes;
            for (int i = tid; i < tree.max_nodes; i += blockDim.x) {
                if (i < lin_w) {
                    tree.verify_ids[tree_off + i] =
                        (i == 0) ? clamp(anchors[lane_index])
                                 : drafts[lane_index * positions + (i - 1)];
                    tree.parents[tree_off + i]        = static_cast<std::int8_t>(i - 1);
                    tree.depths[tree_off + i]         = static_cast<std::int8_t>(i);
                    tree.ancestor_masks[tree_off + i] = (i + 1 >= 32) ? 0xFFFFFFFFU : ((1U << (i + 1)) - 1U);
                } else {
                    tree.verify_ids[tree_off + i]     = 0;
                    tree.parents[tree_off + i]        = -1;
                    tree.depths[tree_off + i]         = 0;
                    tree.ancestor_masks[tree_off + i] = 1U;
                }
            }
            if (tid == 0) {
                if (tree.active != nullptr) { tree.active[lane_index] = 0; }
                if (tree.width_out != nullptr) { tree.width_out[lane_index] = lin_w; }
                if (tree.policy_extents != nullptr) { tree.policy_extents[lane_index] = lin_w - 1; }
                if (tree.policy_valid_cols != nullptr) { tree.policy_valid_cols[lane_index] = lin_w; }
            }
            if (tree.q_ids != nullptr && tree.q_probs != nullptr && tree.q_top_k > 0) {
                const int qk          = tree.q_top_k;
                const int clear_start = max(0, lin_w - 1);
                const long long q_row = static_cast<long long>(lane_index) * tree.max_nodes * qk;
                for (int u = clear_start; u < tree.max_nodes; ++u) {
                    for (int j = tid; j < qk; j += blockDim.x) {
                        tree.q_ids[q_row + static_cast<long long>(u) * qk + j]   = -1;
                        tree.q_probs[q_row + static_cast<long long>(u) * qk + j] = 0.0F;
                    }
                }
            }
        }
    } else {
        // Branch B: Sequoia stochastic without-replacement DFS pre-order tree construction.
        const float eff_temp =
            (cfg.temperature > 0.0F)
                ? (cfg.temperature * (draw_temp_scale > 0.0F ? draw_temp_scale : 1.0F))
                : 1.0F;
        const bool apply_target_filters = aligned_walk && (cfg.temperature > 0.0F);
        const auto pick_branch_tokens = [&](const std::int32_t* q_ids, const float* q_probs,
                                            int support, int count, int rng_pos,
                                            unsigned int rng_sub_base,
                                            std::int32_t* out_tokens) -> int {
            if (!use_stochastic) {
                const int target = min(count, support);
                int drawn        = 0;
                for (int i = 0; i < target; ++i) {
                    if (q_ids[i] >= 0) { out_tokens[drawn++] = q_ids[i]; }
                }
                return drawn;
            }
            return dflash_sample_without_replacement(
                q_ids, q_probs, support, count, cfg.seed, rng_pos, rng_sub_base, out_tokens);
        };
        const int cap_m =
            (tree.node_cap != nullptr)
                ? min(tree.max_nodes, max(2, tree.node_cap[lane_index]))
                : tree.max_nodes;

        for (int u = tid; u < kDFlashTreeMaxNodes * 32; u += blockDim.x) {
            const int node = u >> 5;
            const int j    = u & 31;
            sh_node_q_ids[node][j]   = -1;
            sh_node_q_probs[node][j] = 0.0F;
        }
        if (tid < kDFlashTreeMaxNodes) {
            sh_node_q_cnt[tid] = 0;
            sh_spine_conf[tid] = 0.0F;
        }
        __syncthreads();

        if (tid == 0) {
            sh_tree_n       = 0;
            sh_branch_carry = 0;
            const auto push_node = [&](std::int32_t tok, std::int8_t par, std::int8_t dep) {
                const int idx    = sh_tree_n++;
                sh_tree_tok[idx] = tok;
                sh_tree_par[idx] = par;
                sh_tree_dep[idx] = dep;
                sh_tree_msk[idx] =
                    (par < 0) ? 1U : static_cast<std::uint32_t>(sh_tree_msk[par] | ((idx < 32) ? (std::uint32_t{1U} << static_cast<unsigned>(idx)) : 0U));
                return idx;
            };
            push_node(clamp(anchors[lane_index]), -1, 0);

            const long long col0_off = static_cast<long long>(lane_index * positions) * k;
            float p0_conf            = 0.0F;
            const int q0_supp        = dflash_build_aligned_q(
                scores, ids + col0_off, k, cfg, eff_temp, apply_target_filters, sh_node_q_ids[0],
                sh_node_q_probs[0], p0_conf, sh_ord);
            sh_node_q_cnt[0] = static_cast<std::int8_t>(q0_supp);
            sh_spine_conf[0] = p0_conf;

            int want_b1 = 2;
            if (positions <= 1) {
                want_b1 = min(q0_supp, cap_m - 1);
            } else if (cap_m > 5 && p0_conf < 0.55F) {
                want_b1 = (cap_m >= 14) ? 4 : 3;
            }
            want_b1 = max(1, min(want_b1, min(q0_supp, cap_m - 1)));
            sh_actual_b1 = pick_branch_tokens(
                sh_node_q_ids[0], sh_node_q_probs[0], q0_supp, want_b1,
                base_frontier + 1, 0u, sh_root_toks);

            for (int b = 0; b < 4; ++b) { sh_sub_extra[b] = 0; }
            if (positions >= 2) {
                const int rem = max(0, cap_m - 1 - sh_actual_b1);
                if (sh_actual_b1 == 4) {
                    sh_sub_extra[1] = min(rem, 3);
                    sh_sub_extra[2] = min(max(0, rem - sh_sub_extra[1]), 1);
                    sh_sub_extra[3] = min(max(0, rem - sh_sub_extra[1] - sh_sub_extra[2]), 1);
                    sh_sub_extra[0] =
                        max(0, rem - sh_sub_extra[1] - sh_sub_extra[2] - sh_sub_extra[3]);
                } else if (sh_actual_b1 == 3) {
                    sh_sub_extra[1] = min(rem, (cap_m >= 11) ? 2 : ((cap_m >= 8) ? 1 : 0));
                    sh_sub_extra[2] =
                        min(max(0, rem - sh_sub_extra[1]), (cap_m >= 10) ? 1 : 0);
                    sh_sub_extra[0] = max(0, rem - sh_sub_extra[1] - sh_sub_extra[2]);
                } else if (sh_actual_b1 == 2) {
                    sh_sub_extra[1] = min(rem, (cap_m >= 10) ? 2 : ((cap_m >= 8) ? 1 : 0));
                    sh_sub_extra[0] = max(0, rem - sh_sub_extra[1]);
                } else {
                    sh_sub_extra[0] = rem;
                }
            }
        }
        __syncthreads();

        for (int b = 0; b < sh_actual_b1; ++b) {
            if (tid == 0) {
                const int r_idx    = sh_tree_n++;
                sh_tree_tok[r_idx] = sh_root_toks[b];
                sh_tree_par[r_idx] = 0;
                sh_tree_dep[r_idx] = 1;
                sh_tree_msk[r_idx] = static_cast<std::uint32_t>(sh_tree_msk[0] | ((r_idx < 32) ? (std::uint32_t{1U} << static_cast<unsigned>(r_idx)) : 0U));
                sh_branch_root_node = r_idx;
                const int rem_roots = sh_actual_b1 - 1 - b;
                const int room      = max(0, cap_m - sh_tree_n - rem_roots);
                const int budget    = min(sh_sub_extra[b] + sh_branch_carry, room);
                sh_eval_steps       = (positions >= 2 && budget > 0) ? 1 : 0;
                sh_eval_before      = sh_root_toks[b];
                sh_ch0_steps        = 0;
                sh_ch1_steps        = 0;
                sh_drawn2           = 0;
                if (sh_eval_steps == 0) { sh_branch_carry = budget; }
            }
            __syncthreads();

            if (sh_eval_steps != 0) {
                const int col1           = lane_index * positions + 1;
                const long long col1_off = static_cast<long long>(col1) * k;
                dflash_walk_score_step(sh_eval_before, hidden + static_cast<long long>(col1) * dims,
                                       predecessor, successor, ids + col1_off, values + col1_off,
                                       k, dims, vocab, cache_lm, dvec, tid, warp, lane, lm_lo,
                                       lm_hi, scores);
                if (tid == 0) {
                    const int r_node    = sh_branch_root_node;
                    const int rem_roots = sh_actual_b1 - 1 - b;
                    const int room      = max(0, cap_m - sh_tree_n - rem_roots);
                    const int budget    = min(sh_sub_extra[b] + sh_branch_carry, room);
                    float p_conf        = 0.0F;
                    const int supp      = dflash_build_aligned_q(
                        scores, ids + col1_off, k, cfg, eff_temp, apply_target_filters,
                        sh_node_q_ids[r_node], sh_node_q_probs[r_node], p_conf, sh_ord);
                    sh_node_q_cnt[r_node] = static_cast<std::int8_t>(supp);
                    if (b == 0) { sh_spine_conf[1] = p_conf; }

                    int want_deg2 = (b <= 1 && budget >= 3) ? 2 : 1;
                    want_deg2     = max(1, min(want_deg2, min(budget, supp)));
                    sh_drawn2     = pick_branch_tokens(
                        sh_node_q_ids[r_node], sh_node_q_probs[r_node], supp, want_deg2,
                        base_frontier + 2, static_cast<unsigned>(r_node) * 16u, sh_d2_toks);

                    const int rem_b   = max(0, budget - sh_drawn2);
                    const int ch1_len = (sh_drawn2 == 2 && rem_b >= 4 && positions >= 3) ? 1 : 0;
                    const int ch0_len = min(max(0, positions - 2), rem_b - ch1_len);
                    sh_ch0_steps      = ch0_len;
                    sh_ch1_steps      = ch1_len;
                    sh_branch_carry   = max(0, rem_b - ch0_len - ch1_len);

                    const int ch0_idx    = sh_tree_n++;
                    sh_tree_tok[ch0_idx] = sh_d2_toks[0];
                    sh_tree_par[ch0_idx] = static_cast<std::int8_t>(r_node);
                    sh_tree_dep[ch0_idx] = 2;
                    sh_tree_msk[ch0_idx] =
                        static_cast<std::uint32_t>(sh_tree_msk[r_node] | ((ch0_idx < 32) ? (std::uint32_t{1U} << static_cast<unsigned>(ch0_idx)) : 0U));
                    sh_cur_node    = ch0_idx;
                    sh_eval_before = sh_d2_toks[0];
                }
                __syncthreads();

                for (int step = 0; step < sh_ch0_steps; ++step) {
                    const int pos           = 2 + step;
                    const int col           = lane_index * positions + pos;
                    const long long col_off = static_cast<long long>(col) * k;
                    dflash_walk_score_step(sh_eval_before, hidden + static_cast<long long>(col) * dims,
                                           predecessor, successor, ids + col_off, values + col_off,
                                           k, dims, vocab, cache_lm, dvec, tid, warp, lane, lm_lo,
                                           lm_hi, scores);
                    if (tid == 0) {
                        const int par  = sh_cur_node;
                        float p_conf   = 0.0F;
                        const int supp = dflash_build_aligned_q(
                            scores, ids + col_off, k, cfg, eff_temp, apply_target_filters,
                            sh_node_q_ids[par], sh_node_q_probs[par], p_conf, sh_ord);
                        sh_node_q_cnt[par] = static_cast<std::int8_t>(supp);
                        if (b == 0 && pos < kDFlashTreeMaxNodes) { sh_spine_conf[pos] = p_conf; }
                        std::int32_t next_tok = sh_node_q_ids[par][0];
                        (void)pick_branch_tokens(
                            sh_node_q_ids[par], sh_node_q_probs[par], supp, 1,
                            base_frontier + pos + 1, static_cast<unsigned>(par) * 16u, &next_tok);
                        const int child_idx    = sh_tree_n++;
                        sh_tree_tok[child_idx] = next_tok;
                        sh_tree_par[child_idx] = static_cast<std::int8_t>(par);
                        sh_tree_dep[child_idx] = static_cast<std::int8_t>(pos + 1);
                        sh_tree_msk[child_idx] =
                            static_cast<std::uint32_t>(sh_tree_msk[par] | ((child_idx < 32) ? (std::uint32_t{1U} << static_cast<unsigned>(child_idx)) : 0U));
                        sh_cur_node    = child_idx;
                        sh_eval_before = next_tok;
                    }
                    __syncthreads();
                }

                if (sh_drawn2 == 2) {
                    if (tid == 0) {
                        const int r_node     = sh_branch_root_node;
                        const int ch1_idx    = sh_tree_n++;
                        sh_tree_tok[ch1_idx] = sh_d2_toks[1];
                        sh_tree_par[ch1_idx] = static_cast<std::int8_t>(r_node);
                        sh_tree_dep[ch1_idx] = 2;
                        sh_tree_msk[ch1_idx] =
                            static_cast<std::uint32_t>(sh_tree_msk[r_node] | ((ch1_idx < 32) ? (std::uint32_t{1U} << static_cast<unsigned>(ch1_idx)) : 0U));
                        sh_cur_node    = ch1_idx;
                        sh_eval_before = sh_d2_toks[1];
                    }
                    __syncthreads();

                    for (int step = 0; step < sh_ch1_steps; ++step) {
                        const int pos           = 2 + step;
                        const int col           = lane_index * positions + pos;
                        const long long col_off = static_cast<long long>(col) * k;
                        dflash_walk_score_step(sh_eval_before,
                                               hidden + static_cast<long long>(col) * dims,
                                               predecessor, successor, ids + col_off,
                                               values + col_off, k, dims, vocab, cache_lm, dvec,
                                               tid, warp, lane, lm_lo, lm_hi, scores);
                        if (tid == 0) {
                            const int par  = sh_cur_node;
                            float p_conf   = 0.0F;
                            const int supp = dflash_build_aligned_q(
                                scores, ids + col_off, k, cfg, eff_temp, apply_target_filters,
                                sh_node_q_ids[par], sh_node_q_probs[par], p_conf, sh_ord);
                            sh_node_q_cnt[par] = static_cast<std::int8_t>(supp);
                            std::int32_t next_tok = sh_node_q_ids[par][0];
                            (void)pick_branch_tokens(
                                sh_node_q_ids[par], sh_node_q_probs[par], supp, 1,
                                base_frontier + pos + 1, static_cast<unsigned>(par) * 16u, &next_tok);
                            const int child_idx    = sh_tree_n++;
                            sh_tree_tok[child_idx] = next_tok;
                            sh_tree_par[child_idx] = static_cast<std::int8_t>(par);
                            sh_tree_dep[child_idx] = static_cast<std::int8_t>(pos + 1);
                            sh_tree_msk[child_idx] =
                                static_cast<std::uint32_t>(sh_tree_msk[par] | ((child_idx < 32) ? (std::uint32_t{1U} << static_cast<unsigned>(child_idx)) : 0U));
                            sh_cur_node    = child_idx;
                            sh_eval_before = next_tok;
                        }
                        __syncthreads();
                    }
                }
            }
        }

        if (tid == 0) {
            const int n  = sh_tree_n;
            int branched = 0;
            for (int i = 0; i < n; ++i) {
                if (sh_tree_par[i] != i - 1) {
                    branched = 1;
                    break;
                }
            }
            sh_tree_branched = branched;

            int spine_toks[kDFlashTreeMaxNodes];
            float spine_probs[kDFlashTreeMaxNodes];
            for (int i = 0; i < kDFlashTreeMaxNodes; ++i) {
                spine_toks[i]  = clamp(anchors[lane_index]);
                spine_probs[i] = 1.0F;
            }
            int cur_u = 0;
            for (int pos = 0; pos < positions; ++pos) {
                int next_u = -1;
                for (int v = cur_u + 1; v < n; ++v) {
                    if (sh_tree_par[v] == cur_u) {
                        next_u = v;
                        break;
                    }
                }
                if (next_u < 0) { break; }
                const int tok   = sh_tree_tok[next_u];
                spine_toks[pos] = tok;
                float qp        = 0.0F;
                for (int j = 0; j < sh_node_q_cnt[cur_u]; ++j) {
                    if (sh_node_q_ids[cur_u][j] == tok) {
                        qp = sh_node_q_probs[cur_u][j];
                        break;
                    }
                }
                spine_probs[pos] = qp;
                cur_u            = next_u;
            }
            for (int pos = 0; pos < positions; ++pos) {
                const int col = lane_index * positions + pos;
                drafts[col]   = spine_toks[pos];
                if (draft_chosen_prob != nullptr) { draft_chosen_prob[col] = spine_probs[pos]; }
                if (draft_conf != nullptr) {
                    draft_conf[col] = (pos < kDFlashTreeMaxNodes && sh_spine_conf[pos] > 0.0F)
                                          ? sh_spine_conf[pos]
                                          : sh_spine_conf[0];
                }
            }
        }
        __syncthreads();

        if (warp == 0 && lane < k && draft_dist_ids != nullptr && draft_dist_probs != nullptr) {
            for (int position = 0; position < positions; ++position) {
                const int column        = lane_index * positions + position;
                const long long col_off = static_cast<long long>(column) * k;
                draft_dist_ids[col_off + lane]   = ids[col_off + lane];
                draft_dist_probs[col_off + lane] = 0.0F;
            }
        }
        const int n              = sh_tree_n;
        const long long tree_off = static_cast<long long>(lane_index) * tree.max_nodes;
        for (int i = tid; i < tree.max_nodes; i += blockDim.x) {
            if (i < n) {
                tree.verify_ids[tree_off + i]     = sh_tree_tok[i];
                tree.parents[tree_off + i]        = sh_tree_par[i];
                tree.depths[tree_off + i]         = sh_tree_dep[i];
                tree.ancestor_masks[tree_off + i] = sh_tree_msk[i];
            } else {
                tree.verify_ids[tree_off + i]     = 0;
                tree.parents[tree_off + i]        = -1;
                tree.depths[tree_off + i]         = 0;
                tree.ancestor_masks[tree_off + i] = 1U;
            }
        }
        if (tree.q_ids != nullptr && tree.q_probs != nullptr && tree.q_top_k > 0) {
            const int qk          = tree.q_top_k;
            const long long q_row = static_cast<long long>(lane_index) * tree.max_nodes * qk;
            const int total_q     = tree.max_nodes * qk;
            for (int idx = tid; idx < total_q; idx += blockDim.x) {
                const int node = idx / qk;
                const int j    = idx - node * qk;
                if (node < n && j < k) {
                    tree.q_ids[q_row + idx]   = sh_node_q_ids[node][j];
                    tree.q_probs[q_row + idx] = sh_node_q_probs[node][j];
                } else {
                    tree.q_ids[q_row + idx]   = -1;
                    tree.q_probs[q_row + idx] = 0.0F;
                }
            }
        }
        if (tid == 0) {
            if (tree.active != nullptr) { tree.active[lane_index] = sh_tree_branched; }
            if (tree.width_out != nullptr) { tree.width_out[lane_index] = n; }
            if (tree.policy_extents != nullptr) { tree.policy_extents[lane_index] = n - 1; }
            if (tree.policy_valid_cols != nullptr) { tree.policy_valid_cols[lane_index] = n; }
        }
    }
    __threadfence();
    __syncthreads();
    pdl::trigger_dependents();
}

__global__ void dflash_prepare_commit_kernel(
    const uint4* __restrict__ source, const std::int32_t* __restrict__ lanes,
    const std::int32_t* __restrict__ frontiers, const std::int32_t* __restrict__ valid_columns,
    uint4* __restrict__ destination, std::int32_t* __restrict__ positions,
    std::int32_t* __restrict__ counts, std::int32_t vectors_per_column, std::int32_t width,
    std::int64_t source_column_stride, std::int64_t source_lane_stride) {
    const std::int32_t column = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t batch  = static_cast<std::int32_t>(blockIdx.y);
    pdl::wait_for_dependencies();
    const std::int32_t raw    = valid_columns[batch];
    const std::int32_t count  = raw < 0 ? 0 : (raw > width ? width : raw);
    const bool live           = column < count;
    const std::int64_t source_base = static_cast<std::int64_t>(lanes[batch]) * source_lane_stride +
                                     static_cast<std::int64_t>(column) * source_column_stride;
    const std::int64_t destination_base =
        (static_cast<std::int64_t>(batch) * width + column) * vectors_per_column;
    const uint4 zero{};
    for (std::int32_t vector = static_cast<std::int32_t>(threadIdx.x); vector < vectors_per_column;
         vector += static_cast<std::int32_t>(blockDim.x)) {
        destination[destination_base + vector] = live ? source[source_base + vector] : zero;
    }
    if (threadIdx.x == 0) {
        const std::int32_t clamped = live ? column : (count > 0 ? count - 1 : 0);
        positions[column + width * batch] = frontiers[batch] + clamped;
        if (column == 0) { counts[batch] = count; }
    }
    __threadfence();
    __syncthreads();
    pdl::trigger_dependents();
}

__global__ void dflash_clamp_committed_counts_kernel(const std::int32_t* __restrict__ raw_counts,
                                                     const std::int32_t* __restrict__ accepted_drafts,
                                                     std::int32_t* __restrict__ committed_counts,
                                                     std::int32_t batch) {
    const std::int32_t row = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    pdl::wait_for_dependencies();
    if (row < batch) {
        const std::int32_t accepted = accepted_drafts[row] < 0 ? 0 : accepted_drafts[row];
        const std::int32_t raw      = raw_counts[row] < 0 ? 0 : raw_counts[row];
        const std::int32_t want     = accepted + 1;
        committed_counts[row]       = want < raw ? want : raw;
    }
    __threadfence();
    __syncthreads();
    pdl::trigger_dependents();
}

__global__ void __launch_bounds__(256) dflash_shortlist_append_kernel(
    const std::int32_t* __restrict__ tokens, const std::int32_t* __restrict__ counts,
    std::int32_t row_stride, std::int32_t batch_or_count, bool use_counts,
    const std::uint32_t* __restrict__ base_bits, std::int32_t token_domain,
    std::int32_t* __restrict__ ring, std::int32_t ring_cap, std::uint32_t* __restrict__ cursor) {
    constexpr int kShortlistMaxRing = 4096;
    if (ring_cap <= 0 || ring_cap > kShortlistMaxRing) { return; }
    __shared__ std::int32_t s_ring[kShortlistMaxRing];
    __shared__ std::uint32_t s_cur;
    const int tid = static_cast<int>(threadIdx.x);
    for (int i = tid; i < kShortlistMaxRing; i += 256) {
        s_ring[i] = (i < ring_cap) ? ring[i] : -1;
    }
    if (tid == 0) { s_cur = *cursor; }
    __syncthreads();

    const auto push_one = [&](std::int32_t tok) {
        if (tok < 0 || tok >= token_domain) { return; }
        if (((__ldg(&base_bits[tok >> 5]) >> (tok & 31)) & 1U) != 0U) { return; }
        bool found = false;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            if (s_ring[k * 256 + tid] == tok) { found = true; }
        }
        if (__syncthreads_or(found) == 0) {
            const std::uint32_t slot = s_cur % static_cast<std::uint32_t>(ring_cap);
            if (tid == 0) {
                s_ring[slot] = tok;
                ring[slot]   = tok;
                ++s_cur;
            }
            __syncthreads();
        }
    };

    if (use_counts) {
        for (std::int32_t r = 0; r < batch_or_count; ++r) {
            const std::int32_t cnt = counts != nullptr ? counts[r] : 0;
            const std::int32_t lim = cnt < row_stride ? cnt : row_stride;
            for (std::int32_t c = 0; c < lim; ++c) {
                push_one(tokens[static_cast<std::int64_t>(r) * row_stride + c]);
            }
        }
    } else {
        for (std::int32_t i = 0; i < batch_or_count; ++i) {
            push_one(tokens[i]);
        }
    }
    if (tid == 0) { *cursor = s_cur; }
}

// Fused W8G32 RowSplit linear + top-k draft head (adapted from basalt src/kernels/cuda/head_topk.cu,
// MIT, which builds on NInfer's fp8_mma_linear_topk_kernel / grouped_ksplit_topk_kernel / merge, Apache-2.0).
// Decodes int8 weights with group-32 FP16 scales to BF16 via w8_small_t_bf16_pair_from_s8, then
// accumulates exact FP32 m16n8k16 MMA and reduces top-K without materializing [vocab, cols] logits.
namespace head_topk {

inline constexpr int kRowsPerProducer   = 64;
inline constexpr int kMaxChunk          = 128;
inline constexpr int kMergeThreads      = 256;
inline constexpr int kMergeItems        = 2;
inline constexpr int kSlicedRows        = 128;
inline constexpr int kSlicedTileRows    = 16;
inline constexpr int kSlicedWarps       = 8;
inline constexpr int kSlicedTileK       = 64;
inline constexpr int kSlicedBlockK      = kSlicedWarps * kSlicedTileK;
inline constexpr int kSlicedMaxColumns  = 24;

template <int MaxK>
inline constexpr int kMergeFanIn = (MaxK <= 16) ? 32 : 16;

struct Greater {
    __device__ __forceinline__ bool operator()(std::uint64_t l, std::uint64_t r) const {
        return l > r;
    }
};

__device__ __forceinline__ int swizzle_xor_64(int row, int col) {
    return col ^ ((row & 7) << 3);
}

__device__ __forceinline__ std::uint32_t ordered_score_bits(float v) {
    if (isnan(v)) { v = -CUDART_INF_F; }
    if (v == 0.0F) { v = 0.0F; }
    const std::uint32_t b = __float_as_uint(v);
    return (b & 0x80000000U) != 0U ? ~b : (b ^ 0x80000000U);
}

__device__ __forceinline__ std::uint64_t order_key(float v, std::int32_t id) {
    return (static_cast<std::uint64_t>(ordered_score_bits(v)) << 32) |
           static_cast<std::uint32_t>(0xffffffffU - static_cast<std::uint32_t>(id));
}

__device__ __forceinline__ float score_of(std::uint64_t key) {
    const std::uint32_t o = static_cast<std::uint32_t>(key >> 32);
    return __uint_as_float((o & 0x80000000U) != 0U ? (o ^ 0x80000000U) : ~o);
}

__device__ __forceinline__ std::int32_t id_of(std::uint64_t key) {
    return key == 0ULL ? -1
                       : static_cast<std::int32_t>(0xffffffffU - static_cast<std::uint32_t>(key));
}

__device__ __forceinline__ int head_row(const std::int32_t* __restrict__ ids, int pos,
                                        int valid_rows) {
    if (pos >= valid_rows) { return -1; }
    return ids != nullptr ? ids[pos] : pos;
}

using WarpSort  = cub::WarpMergeSort<std::uint64_t, 2, 32>;
using MergeSort = cub::BlockMergeSort<std::uint64_t, kMergeThreads, kMergeItems>;

template <int TileColumns, int kBlockK>
struct Schedule {
    static constexpr int kColumnWarps = TileColumns == 120 ? 3 : TileColumns <= 48 ? TileColumns / 8 : 2;
    static constexpr int kWarps       = 4 * kColumnWarps;
    static constexpr int kThreads     = kWarps * 32;
};

template <int TileColumns, int kBlockK>
struct alignas(16) MmaMainloop {
    __nv_bfloat16 weights[kRowsPerProducer][kBlockK];
    __nv_bfloat16 activations[TileColumns][kBlockK];
    std::uint8_t codes[kRowsPerProducer][kBlockK];
};

template <int TileColumns, int kBlockK>
struct MmaReduction {
    float scores[TileColumns][kRowsPerProducer];
    typename WarpSort::TempStorage sort[Schedule<TileColumns, kBlockK>::kWarps];
};

template <int TileColumns, int kBlockK>
struct alignas(16) MmaShared {
    std::int32_t row_ids_cache[kRowsPerProducer];
    union alignas(16) Payload {
        MmaMainloop<TileColumns, kBlockK> mainloop;
        MmaReduction<TileColumns, kBlockK> reduction;
    } payload;
};

// Decodes packed E4M3 pairs to packed BF16x2 for mma_bf16 (E4M3FN max=448 fits cleanly in FP16/BF16).
__device__ __forceinline__ unsigned fp8_pair_to_bf16x2(std::uint16_t packed) {
    __nv_fp8x2_e4m3 fp8;
    fp8.__x                = packed;
    const __half2 h2       = static_cast<__half2>(fp8);
    const __nv_bfloat162 b = __halves2bfloat162(__nv_bfloat16(__low2half(h2)),
                                                __nv_bfloat16(__high2half(h2)));
    return *reinterpret_cast<const unsigned*>(&b);
}

// Q4G64_F16S two's-complement nibble pair decode (matches q4_small_t_mma.cuh: low nibble even,
// high nibble odd, xor-8 minus-8 -> int4 [-8, 7]) scaled into packed BF16x2 for mma_bf16.
__device__ __forceinline__ unsigned q4_pair_to_bf16x2(std::uint8_t packed, float scale) {
    const int q0 = (static_cast<int>(packed & 0x0FU) ^ 0x08) - 0x08;
    const int q1 = (static_cast<int>(packed >> 4) ^ 0x08) - 0x08;
    const __nv_bfloat162 p =
        __floats2bfloat162_rn(static_cast<float>(q0) * scale, static_cast<float>(q1) * scale);
    return *reinterpret_cast<const unsigned*>(&p);
}

// Quantizes `n_rows` sparse W8G32_F16S head rows indexed by `row_ids` into contiguous Q4G64_F16S.
__global__ __launch_bounds__(128) void quantize_w8_rows_to_q4g64_kernel(
    const std::int8_t* __restrict__ w8_codes, const __half* __restrict__ w8_scales,
    const std::int32_t* __restrict__ row_ids, std::int32_t n_rows, std::int32_t padded_k,
    std::uint8_t* __restrict__ q4_codes, __half* __restrict__ q4_scales) {
    const int g64_count = padded_k >> 6;
    const int w         = (static_cast<int>(blockIdx.x) * 4) + (static_cast<int>(threadIdx.x) >> 5);
    const int lane      = static_cast<int>(threadIdx.x) & 31;
    const int row       = w / g64_count;
    if (row >= n_rows) { return; }
    const int g64     = w - row * g64_count;
    const int src_row = row_ids[row];
    if (src_row < 0) {
        if (lane == 0) { q4_scales[static_cast<std::int64_t>(row) * g64_count + g64] = __float2half(0.0F); }
        q4_codes[static_cast<std::int64_t>(row) * (padded_k >> 1) + g64 * 32 + lane] = 0U;
        return;
    }
    const int w8_g        = (g64 << 1) + (lane >> 4);
    const float w8_sc     = __half2float(__ldg(&w8_scales[static_cast<std::int64_t>(src_row) * (padded_k >> 5) + w8_g]));
    const std::int64_t k0 = static_cast<std::int64_t>(src_row) * padded_k + g64 * 64 + lane * 2;
    const float v0        = detail::w8_a16_weight(w8_codes[k0], w8_sc);
    const float v1        = detail::w8_a16_weight(w8_codes[k0 + 1], w8_sc);
    float amax            = fmaxf(fabsf(v0), fabsf(v1));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, off));
    }
    const __half h_sc = __float2half(amax > 0.0F ? (amax / 7.0F) : 0.0F);
    const float sc    = __half2float(h_sc);
    int q0            = 0;
    int q1            = 0;
    if (sc > 0.0F) {
        q0 = static_cast<int>(rintf(fminf(7.0F, fmaxf(-8.0F, v0 / sc))));
        q1 = static_cast<int>(rintf(fminf(7.0F, fmaxf(-8.0F, v1 / sc))));
    }
    q4_codes[static_cast<std::int64_t>(row) * (padded_k >> 1) + g64 * 32 + lane] =
        static_cast<std::uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
    if (lane == 0) { q4_scales[static_cast<std::int64_t>(row) * g64_count + g64] = h_sc; }
}

template <int TileColumns, int kBlockK, int MaxK>
__global__ __launch_bounds__(Schedule<TileColumns, kBlockK>::kThreads, 2) void dflash_head_topk_mma_kernel(
    const __nv_bfloat16* __restrict__ hidden, int first_col, int hidden_dim,
    const std::uint8_t* __restrict__ weight_codes, const __half* __restrict__ scales, int padded_k,
    const std::int32_t* __restrict__ row_ids, int valid_rows, int req_k,
    std::uint64_t* __restrict__ partial_keys, int producer_groups, int columns,
    bool head_is_q4 = false, const std::uint8_t* __restrict__ q4_base_codes = nullptr,
    const __half* __restrict__ q4_base_scales = nullptr, int q4_base_rows = 0,
    int q4_base_padded_k = 0, bool head_is_fp8 = false) {
    const int kKTiles                  = hidden_dim / kBlockK;
    constexpr int kBlockRows           = kRowsPerProducer;
    constexpr int kSortItems           = 2;
    constexpr int kWarps               = Schedule<TileColumns, kBlockK>::kWarps;
    constexpr int kThreads             = Schedule<TileColumns, kBlockK>::kThreads;
    constexpr int kColumnWarps         = Schedule<TileColumns, kBlockK>::kColumnWarps;
    constexpr int kWarpColumns         = TileColumns / kColumnWarps;
    constexpr int kTokenMmas           = kWarpColumns / 8;
    static_assert(TileColumns % 8 == 0 && TileColumns <= 128 && (kBlockK % 64) == 0);
    extern __shared__ __align__(16) unsigned char shared_bytes[];
    auto& shared         = *reinterpret_cast<MmaShared<TileColumns, kBlockK>*>(shared_bytes);
    auto& mainloop       = shared.payload.mainloop;
    const int producer   = static_cast<int>(blockIdx.x);
    const int col_begin  = static_cast<int>(blockIdx.y) * TileColumns;
    const int live_cols  = min(TileColumns, columns - col_begin);
    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int warp_row   = warp / kColumnWarps;
    const int warp_col   = warp - warp_row * kColumnWarps;
    const int gid        = lane >> 2;
    const int lid        = lane & 3;
    const int a_matrix   = lane >> 3;
    const int a_rowoff   = (lane & 7) + ((a_matrix & 1) << 3);
    const int a_coloff   = (a_matrix >> 1) << 3;
    const int b_row      = lane & 7;
    const int b_coloff   = ((lane >> 3) & 1) << 3;
    const int row_begin  = producer * kBlockRows;
    const bool use_q4_base = !head_is_q4 && !head_is_fp8 && q4_base_codes != nullptr &&
                             q4_base_scales != nullptr &&
                             (row_begin + kBlockRows) <= q4_base_rows;
    const bool cta_q4                 = head_is_q4 || use_q4_base;
    const bool cta_fp8                = head_is_fp8 && !cta_q4;
    const std::uint8_t* active_codes  = use_q4_base ? q4_base_codes : weight_codes;
    const __half* active_scales       = use_q4_base ? q4_base_scales : scales;
    const int active_padded_k         = use_q4_base ? q4_base_padded_k : padded_k;
    const int active_code_stride      = cta_q4 ? (active_padded_k >> 1) : active_padded_k;
    const int n_scale_groups          = cta_q4 ? (active_padded_k >> 6) : (active_padded_k >> 5);

    if (tid < kBlockRows) {
        shared.row_ids_cache[tid] = head_row(row_ids, row_begin + tid, valid_rows);
    }
    __syncthreads();

    {
        float accumulators[kTokenMmas][4] = {};

        const auto stage_activation = [&](int k_tile) {
            const int k_begin    = k_tile * kBlockK;
            constexpr int kItems = TileColumns * (kBlockK / 8);
            for (int item = tid; item < kItems; item += kThreads) {
                const int column  = item / (kBlockK / 8);
                const int k8      = item - column * (kBlockK / 8);
                auto* destination = &mainloop.activations[column][swizzle_xor_64(column, k8 * 8)];
                const int src_col = first_col + col_begin + (column < live_cols ? column : 0);
                cp_async_zfill<16, Cache::ca>(
                    destination,
                    hidden + static_cast<std::int64_t>(src_col) * hidden_dim + k_begin + k8 * 8,
                    column < live_cols ? 16 : 0);
            }
        };
        const auto stage_codes = [&](int k_tile) {
            const int k_begin = k_tile * kBlockK;
            if (cta_q4) {
                constexpr int kQ4Chunks = kBlockRows * (kBlockK / 32);
                for (int item = tid; item < kQ4Chunks; item += kThreads) {
                    const int local_row = item / (kBlockK / 32);
                    const int chunk     = item - local_row * (kBlockK / 32);
                    const int cache_row = shared.row_ids_cache[local_row];
                    const int wrow      = use_q4_base ? (cache_row >= 0 ? (row_begin + local_row) : 0)
                                                      : max(cache_row, 0);
                    cp_async<16, Cache::cg>(
                        &mainloop.codes[local_row][chunk * 16],
                        active_codes + static_cast<std::int64_t>(wrow) * active_code_stride +
                            (k_begin >> 1) + chunk * 16);
                }
            } else {
                constexpr int kChunks = kBlockRows * (kBlockK / 16);
                for (int item = tid; item < kChunks; item += kThreads) {
                    const int local_row = item / (kBlockK / 16);
                    const int chunk     = item - local_row * (kBlockK / 16);
                    const int row       = max(shared.row_ids_cache[local_row], 0);
                    cp_async<16, Cache::cg>(
                        &mainloop.codes[local_row][chunk * 16],
                        active_codes + static_cast<std::int64_t>(row) * active_code_stride +
                            k_begin + chunk * 16);
                }
            }
        };
        const auto decode_codes = [&](int k_tile) {
            const int k_begin        = k_tile * kBlockK;
            constexpr int kChunksRow = kBlockK / 8;
            for (int item = tid; item < kBlockRows * kChunksRow; item += kThreads) {
                const int local_row = item / kChunksRow;
                const int chunk     = item - local_row * kChunksRow;
                const int col       = chunk * 8;
                const int row       = shared.row_ids_cache[local_row];
                const int wrow      = use_q4_base ? (row_begin + local_row) : row;
                uint4 decoded{0U, 0U, 0U, 0U};
                if (row >= 0) {
                    if (cta_q4) {
                        const int g = (k_begin + col) >> 6;
                        const float sc = __half2float(__ldg(
                            &active_scales[static_cast<std::int64_t>(wrow) * n_scale_groups + g]));
                        const std::uint32_t packed = *reinterpret_cast<const std::uint32_t*>(
                            &mainloop.codes[local_row][col >> 1]);
                        decoded.x = q4_pair_to_bf16x2(static_cast<std::uint8_t>(packed & 0xffU), sc);
                        decoded.y = q4_pair_to_bf16x2(
                            static_cast<std::uint8_t>((packed >> 8) & 0xffU), sc);
                        decoded.z = q4_pair_to_bf16x2(
                            static_cast<std::uint8_t>((packed >> 16) & 0xffU), sc);
                        decoded.w = q4_pair_to_bf16x2(
                            static_cast<std::uint8_t>((packed >> 24) & 0xffU), sc);
                    } else if (cta_fp8) {
                        const uint2 packed =
                            *reinterpret_cast<const uint2*>(&mainloop.codes[local_row][col]);
                        decoded.x = fp8_pair_to_bf16x2(static_cast<std::uint16_t>(packed.x & 0xffffU));
                        decoded.y = fp8_pair_to_bf16x2(static_cast<std::uint16_t>(packed.x >> 16));
                        decoded.z = fp8_pair_to_bf16x2(static_cast<std::uint16_t>(packed.y & 0xffffU));
                        decoded.w = fp8_pair_to_bf16x2(static_cast<std::uint16_t>(packed.y >> 16));
                    } else {
                        const uint2 packed =
                            *reinterpret_cast<const uint2*>(&mainloop.codes[local_row][col]);
                        const int g    = (k_begin + col) >> 5;
                        const float sc = __half2float(__ldg(
                            &active_scales[static_cast<std::int64_t>(row) * n_scale_groups + g]));
                        decoded.x = detail::w8_small_t_bf16_pair_from_s8(packed.x & 0xffffU, sc);
                        decoded.y = detail::w8_small_t_bf16_pair_from_s8(packed.x >> 16, sc);
                        decoded.z = detail::w8_small_t_bf16_pair_from_s8(packed.y & 0xffffU, sc);
                        decoded.w = detail::w8_small_t_bf16_pair_from_s8(packed.y >> 16, sc);
                    }
                }
                *reinterpret_cast<uint4*>(
                    &mainloop.weights[local_row][swizzle_xor_64(local_row, col)]) = decoded;
            }
        };

        stage_codes(0);
        pdl::wait_for_dependencies();
        stage_activation(0);
        cp_commit();

#pragma unroll 1
        for (int k_tile = 0; k_tile < kKTiles; ++k_tile) {
            cp_wait<0>();
            __syncthreads();
            decode_codes(k_tile);
            __syncthreads();

            const int next = k_tile + 1;
            if (next < kKTiles) {
                stage_codes(next);
                cp_commit();
            }

            const auto load_fragments = [&](int k_step, unsigned (&a)[4],
                                            unsigned (&b)[kTokenMmas][2]) {
                const int weight_row = warp_row * 16 + a_rowoff;
                const int weight_col = k_step * 16 + a_coloff;
                ldmatrix_x4(a[0], a[1], a[2], a[3],
                            smem_addr(&mainloop.weights[weight_row]
                                                       [swizzle_xor_64(weight_row, weight_col)]));
#pragma unroll
                for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                    const int activation_row = warp_col * kWarpColumns + token_mma * 8 + b_row;
                    const int activation_col = k_step * 16 + b_coloff;
                    ldmatrix_x2(
                        b[token_mma][0], b[token_mma][1],
                        smem_addr(&mainloop.activations[activation_row]
                                                       [swizzle_xor_64(activation_row,
                                                                       activation_col)]));
                }
            };

            unsigned a_fragments[2][4];
            unsigned b_fragments[2][kTokenMmas][2];
            load_fragments(0, a_fragments[0], b_fragments[0]);
#pragma unroll
            for (int k_step = 0; k_step < kBlockK / 16; ++k_step) {
                const int slot = k_step & 1;
                if (k_step + 1 < kBlockK / 16) {
                    load_fragments(k_step + 1, a_fragments[slot ^ 1], b_fragments[slot ^ 1]);
                }
#pragma unroll
                for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                    mma_bf16(accumulators[token_mma][0], accumulators[token_mma][1],
                             accumulators[token_mma][2], accumulators[token_mma][3],
                             a_fragments[slot][0], a_fragments[slot][1], a_fragments[slot][2],
                             a_fragments[slot][3], b_fragments[slot][token_mma][0],
                             b_fragments[slot][token_mma][1]);
                }
            }

            if (next < kKTiles) {
                __syncthreads();
                stage_activation(next);
                cp_commit();
            }
        }

        __syncthreads();
        auto& scores         = shared.payload.reduction.scores;
        const int local_row0 = warp_row * 16 + gid;
        const int local_row1 = local_row0 + 8;
        float fp8_sc0        = 1.0F;
        float fp8_sc1        = 1.0F;
        if (cta_fp8) {
            const auto* fp8_scales = reinterpret_cast<const __nv_bfloat16*>(active_scales);
            const int r0           = shared.row_ids_cache[local_row0];
            const int r1           = shared.row_ids_cache[local_row1];
            if (r0 >= 0) { fp8_sc0 = __bfloat162float(__ldg(&fp8_scales[r0])); }
            if (r1 >= 0) { fp8_sc1 = __bfloat162float(__ldg(&fp8_scales[r1])); }
        }
#pragma unroll
        for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
            const int column0               = warp_col * kWarpColumns + token_mma * 8 + 2 * lid;
            scores[column0][local_row0]     = accumulators[token_mma][0] * fp8_sc0;
            scores[column0][local_row1]     = accumulators[token_mma][2] * fp8_sc1;
            scores[column0 + 1][local_row0] = accumulators[token_mma][1] * fp8_sc0;
            scores[column0 + 1][local_row1] = accumulators[token_mma][3] * fp8_sc1;
        }
    }
    __syncthreads();

    const int reducer_warp = tid >> 5;
    const int reducer_lane = tid & 31;
    for (int column = reducer_warp; column < live_cols; column += kWarps) {
        std::uint64_t keys[kSortItems] = {};
#pragma unroll
        for (int item = 0; item < kSortItems; ++item) {
            const int local_row = reducer_lane * kSortItems + item;
            const int head      = shared.row_ids_cache[local_row];
            if (head >= 0) {
                keys[item] = order_key(shared.payload.reduction.scores[column][local_row], head);
            }
        }
        WarpSort(shared.payload.reduction.sort[reducer_warp]).Sort(keys, Greater{});
#pragma unroll
        for (int item = 0; item < kSortItems; ++item) {
            const int rank = reducer_lane * kSortItems + item;
            if (rank < MaxK) {
                partial_keys[(static_cast<std::int64_t>(col_begin + column) * producer_groups +
                              producer) *
                                 MaxK +
                             rank] = (rank < req_k) ? keys[item] : 0ULL;
            }
        }
    }
    __threadfence();
    __syncthreads();
    pdl::trigger_dependents();
}

template <int Capacity, int MaxK>
__global__ __launch_bounds__(kSlicedWarps * 32, 2) void dflash_head_topk_sliced_kernel(
    const __nv_bfloat16* __restrict__ hidden, int first_col, int hidden_dim,
    const std::uint8_t* __restrict__ weight_codes, const __half* __restrict__ scales, int padded_k,
    const std::int32_t* __restrict__ row_ids, int valid_rows, int req_k,
    std::uint64_t* __restrict__ partial_keys, int producer_groups, int columns,
    bool head_is_q4 = false, const std::uint8_t* __restrict__ q4_base_codes = nullptr,
    const __half* __restrict__ q4_base_scales = nullptr, int q4_base_rows = 0,
    int q4_base_padded_k = 0, bool head_is_fp8 = false) {
    constexpr int kTileK           = kSlicedTileK;
    constexpr int kWarps           = kSlicedWarps;
    constexpr int kRows            = kSlicedTileRows;
    constexpr int kBlockK          = kSlicedBlockK;
    constexpr int kTileCols        = Capacity;
    constexpr int kTokenMmas       = kTileCols / 8;
    constexpr int kRowTiles        = kSlicedRows / kRows;
    constexpr int kRowsPerLoader   = kRows / kWarps;
    constexpr int kCodeStages      = (Capacity <= 16 || MaxK <= 16) ? 2 : 1;
    constexpr int kActStages       = (Capacity <= 8 && kCodeStages == 2) ? 2 : 1;
    const int kGroups              = hidden_dim / kBlockK;
    const int block_row_begin      = static_cast<int>(blockIdx.x) * kSlicedRows;
    const bool use_q4_base         = !head_is_q4 && !head_is_fp8 && q4_base_codes != nullptr &&
                                     q4_base_scales != nullptr &&
                                     (block_row_begin + kSlicedRows) <= q4_base_rows;
    const bool cta_q4              = head_is_q4 || use_q4_base;
    const bool cta_fp8             = head_is_fp8 && !cta_q4;
    const std::uint8_t* active_codes = use_q4_base ? q4_base_codes : weight_codes;
    const __half* active_scales      = use_q4_base ? q4_base_scales : scales;
    const int active_padded_k        = use_q4_base ? q4_base_padded_k : padded_k;
    const int active_code_stride     = cta_q4 ? (active_padded_k >> 1) : active_padded_k;
    const int n_scale_groups         = cta_q4 ? (active_padded_k >> 6) : (active_padded_k >> 5);
    static_assert((Capacity % 8) == 0);
    using PairSort = cub::WarpMergeSort<std::uint64_t, MaxK <= 16 ? 1 : 2, 32>;

    union SharedStorage {
        struct {
            std::uint8_t codes[kCodeStages][kRows][kBlockK];
            __nv_bfloat16 activations[kActStages][kWarps][kTileCols * kTileK];
        } staging;
        float partial[kWarps * kTokenMmas * 32 * 4];
    };
    struct TopK {
        std::int32_t row_ids_cache[kRows];
        std::uint64_t top_keys[Capacity][MaxK];
        typename PairSort::TempStorage sort[kWarps];
    };
    __shared__ __align__(16) SharedStorage shared;
    __shared__ TopK topk;
    auto& code_shared = shared.staging.codes;
    auto& x_shared    = shared.staging.activations;
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, lid = lane & 3;
    const int b_row = lane & 7, b_k_offset = ((lane >> 3) & 1) << 3, warp_k0 = warp * kTileK;

    for (int p = tid; p < Capacity * MaxK; p += blockDim.x) {
        topk.top_keys[p / MaxK][p % MaxK] = 0ULL;
    }
    __syncthreads();

    for (int row_tile = 0; row_tile < kRowTiles; ++row_tile) {
        const int row_begin = static_cast<int>(blockIdx.x) * kSlicedRows + row_tile * kRows;
        if (row_begin >= valid_rows) { break; }
        if (tid < kRows) {
            topk.row_ids_cache[tid] = head_row(row_ids, row_begin + tid, valid_rows);
        }
        __syncthreads();

        const auto stage_activation = [&](int group_k0, int stage) {
            constexpr int kItems = Capacity * (kTileK / 8);
            for (int item = lane; item < kItems; item += 32) {
                const int column  = item / (kTileK / 8);
                const int k8      = item - column * (kTileK / 8);
                const int src_col = first_col + (column < columns ? column : 0);
                cp_async_zfill<16, Cache::ca>(
                    &x_shared[stage][warp][column * kTileK + swizzle_xor_64(column, k8 * 8)],
                    hidden + static_cast<std::int64_t>(src_col) * hidden_dim + group_k0 +
                        warp * kTileK + k8 * 8,
                    column < columns ? 16 : 0);
            }
        };
        const auto stage_codes = [&](int group_k0, int stage) {
#pragma unroll
            for (int row_item = 0; row_item < kRowsPerLoader; ++row_item) {
                const int local_row = warp * kRowsPerLoader + row_item;
                const int cache_row = topk.row_ids_cache[local_row];
                const int wrow      = use_q4_base ? (cache_row >= 0 ? (row_begin + local_row) : 0)
                                                  : max(cache_row, 0);
                if (cta_q4) {
                    constexpr int kQ4Chunks = (kBlockK / 2) / 16;
                    if (lane < kQ4Chunks) {
                        const int swizzled_chunk = lane ^ (local_row & 7);
                        cp_async<16, Cache::cg>(
                            &code_shared[stage][local_row][swizzled_chunk * 16],
                            active_codes + static_cast<std::int64_t>(wrow) * active_code_stride +
                                (group_k0 >> 1) + lane * 16);
                    }
                } else {
                    for (int chunk = lane; chunk < kBlockK / 16; chunk += 32) {
                        const int swizzled_chunk = chunk ^ (local_row & 7);
                        cp_async<16, Cache::cg>(
                            &code_shared[stage][local_row][swizzled_chunk * 16],
                            active_codes + static_cast<std::int64_t>(wrow) * active_code_stride +
                                group_k0 + chunk * 16);
                    }
                }
            }
        };
        float accumulators[kTokenMmas][4] = {};
        stage_codes(0, 0);
        if (row_tile == 0) { pdl::wait_for_dependencies(); }
        stage_activation(0, 0);
        cp_commit();
        if constexpr (kActStages == 2) {
            if (kGroups > 1) {
                stage_codes(kBlockK, 1);
                stage_activation(kBlockK, 1);
                cp_commit();
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
        } else {
            cp_wait<0>();
        }
        __syncthreads();

        const int row_top       = topk.row_ids_cache[gid];
        const int row_bot       = topk.row_ids_cache[gid + 8];
        const int wrow_top      = use_q4_base ? (row_begin + gid) : row_top;
        const int wrow_bot      = use_q4_base ? (row_begin + gid + 8) : row_bot;
        const bool packed_scale = !cta_q4 &&
                                  ((reinterpret_cast<std::uintptr_t>(active_scales) & 3U) == 0U) &&
                                  ((n_scale_groups & 1) == 0);
#pragma unroll 1
        for (int group_index = 0; group_index < kGroups; ++group_index) {
            const int buf     = kCodeStages == 2 ? (group_index & 1) : 0;
            const int act_buf = kActStages == 2 ? (group_index & 1) : 0;
            if constexpr (kActStages == 1) {
                if (kCodeStages == 2 && group_index + 1 < kGroups) {
                    stage_codes((group_index + 1) * kBlockK, buf ^ 1);
                    cp_commit();
                }
            }
            float sc_top_0 = 0.0F, sc_top_1 = 0.0F;
            float sc_bot_0 = 0.0F, sc_bot_1 = 0.0F;
            if (cta_q4) {
                const int q4_g = (group_index * kBlockK + warp_k0) >> 6;
                if (row_top >= 0) {
                    sc_top_0 = __half2float(__ldg(
                        &active_scales[static_cast<std::int64_t>(wrow_top) * n_scale_groups + q4_g]));
                    sc_top_1 = sc_top_0;
                }
                if (row_bot >= 0) {
                    sc_bot_0 = __half2float(__ldg(
                        &active_scales[static_cast<std::int64_t>(wrow_bot) * n_scale_groups + q4_g]));
                    sc_bot_1 = sc_bot_0;
                }
            } else if (!cta_fp8) {
                const int g_base = (group_index * kBlockK + warp_k0) >> 5;
                if (packed_scale) {
                    if (row_top >= 0) {
                        const std::uint32_t raw = __ldg(reinterpret_cast<const std::uint32_t*>(
                            &active_scales[static_cast<std::int64_t>(wrow_top) * n_scale_groups +
                                           g_base]));
                        sc_top_0 = __half2float(__ushort_as_half(raw & 0xffffU));
                        sc_top_1 = __half2float(__ushort_as_half(raw >> 16));
                    }
                    if (row_bot >= 0) {
                        const std::uint32_t raw = __ldg(reinterpret_cast<const std::uint32_t*>(
                            &active_scales[static_cast<std::int64_t>(wrow_bot) * n_scale_groups +
                                           g_base]));
                        sc_bot_0 = __half2float(__ushort_as_half(raw & 0xffffU));
                        sc_bot_1 = __half2float(__ushort_as_half(raw >> 16));
                    }
                } else {
                    if (row_top >= 0) {
                        sc_top_0 = __half2float(__ldg(
                            &active_scales[static_cast<std::int64_t>(wrow_top) * n_scale_groups +
                                           g_base]));
                        sc_top_1 = __half2float(__ldg(
                            &active_scales[static_cast<std::int64_t>(wrow_top) * n_scale_groups +
                                           g_base + 1]));
                    }
                    if (row_bot >= 0) {
                        sc_bot_0 = __half2float(__ldg(
                            &active_scales[static_cast<std::int64_t>(wrow_bot) * n_scale_groups +
                                           g_base]));
                        sc_bot_1 = __half2float(__ldg(
                            &active_scales[static_cast<std::int64_t>(wrow_bot) * n_scale_groups +
                                           g_base + 1]));
                    }
                }
            }
#pragma unroll
            for (int k_step = 0; k_step < kTileK / 16; ++k_step) {
                const int code_col = k_step * 16 + lid * 2;
                const float sc_top = (k_step < 2) ? sc_top_0 : sc_top_1;
                const float sc_bot = (k_step < 2) ? sc_bot_0 : sc_bot_1;
                unsigned a0, a1, a2, a3;
                if (cta_q4) {
                    const auto load_q4 = [&](int local_row, int col) {
                        const int bidx   = (warp_k0 + col) >> 1;
                        const int chunk  = bidx >> 4;
                        const int offset = (chunk ^ (local_row & 7)) * 16 + (bidx & 15);
                        return code_shared[buf][local_row][offset];
                    };
                    a0 = q4_pair_to_bf16x2(load_q4(gid, code_col), sc_top);
                    a1 = q4_pair_to_bf16x2(load_q4(gid + 8, code_col), sc_bot);
                    a2 = q4_pair_to_bf16x2(load_q4(gid, code_col + 8), sc_top);
                    a3 = q4_pair_to_bf16x2(load_q4(gid + 8, code_col + 8), sc_bot);
                } else if (cta_fp8) {
                    const auto load_pair = [&](int local_row, int col) {
                        const int chunk  = (warp_k0 + col) >> 4;
                        const int offset = (chunk ^ (local_row & 7)) * 16 + (col & 15);
                        return *reinterpret_cast<const std::uint16_t*>(
                            &code_shared[buf][local_row][offset]);
                    };
                    a0 = fp8_pair_to_bf16x2(load_pair(gid, code_col));
                    a1 = fp8_pair_to_bf16x2(load_pair(gid + 8, code_col));
                    a2 = fp8_pair_to_bf16x2(load_pair(gid, code_col + 8));
                    a3 = fp8_pair_to_bf16x2(load_pair(gid + 8, code_col + 8));
                } else {
                    const auto load_pair = [&](int local_row, int col) {
                        const int chunk  = (warp_k0 + col) >> 4;
                        const int offset = (chunk ^ (local_row & 7)) * 16 + (col & 15);
                        return static_cast<unsigned>(*reinterpret_cast<const std::uint16_t*>(
                            &code_shared[buf][local_row][offset]));
                    };
                    a0 = detail::w8_small_t_bf16_pair_from_s8(load_pair(gid, code_col), sc_top);
                    a1 = detail::w8_small_t_bf16_pair_from_s8(load_pair(gid + 8, code_col), sc_bot);
                    a2 = detail::w8_small_t_bf16_pair_from_s8(load_pair(gid, code_col + 8), sc_top);
                    a3 = detail::w8_small_t_bf16_pair_from_s8(load_pair(gid + 8, code_col + 8),
                                                              sc_bot);
                }
#pragma unroll
                for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                    unsigned b0, b1;
                    const int row = token_mma * 8 + b_row;
                    ldmatrix_x2(
                        b0, b1,
                        smem_addr(&x_shared[act_buf][warp][row * kTileK +
                                                           swizzle_xor_64(row, k_step * 16 + b_k_offset)]));
                    mma_bf16(accumulators[token_mma][0], accumulators[token_mma][1],
                             accumulators[token_mma][2], accumulators[token_mma][3], a0, a1, a2,
                             a3, b0, b1);
                }
            }
            if (group_index + 1 < kGroups) {
                if constexpr (kActStages == 2) {
                    if (group_index + 2 < kGroups) {
                        __syncthreads();
                        const int preload_k0 = (group_index + 2) * kBlockK;
                        stage_codes(preload_k0, buf);
                        stage_activation(preload_k0, act_buf);
                        cp_commit();
                        cp_wait<1>();
                        __syncthreads();
                    } else {
                        cp_wait<0>();
                        __syncthreads();
                    }
                } else {
                    __syncthreads();
                    const int next_k0 = (group_index + 1) * kBlockK;
                    if constexpr (kCodeStages == 1) { stage_codes(next_k0, 0); }
                    stage_activation(next_k0, 0);
                    cp_commit();
                    cp_wait<0>();
                    __syncthreads();
                }
            }
        }
        __syncthreads();
        float* partial = shared.partial;
        if (warp != 0) {
#pragma unroll
            for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                *reinterpret_cast<float4*>(
                    partial + ((warp * kTokenMmas + token_mma) * 32 + lane) * 4) =
                    make_float4(accumulators[token_mma][0], accumulators[token_mma][1],
                                accumulators[token_mma][2], accumulators[token_mma][3]);
            }
        }
        __syncthreads();
        if (warp == 0) {
            float fp8_sc_top = 1.0F;
            float fp8_sc_bot = 1.0F;
            if (cta_fp8) {
                const auto* fp8_scales = reinterpret_cast<const __nv_bfloat16*>(active_scales);
                if (row_top >= 0) { fp8_sc_top = __bfloat162float(__ldg(&fp8_scales[row_top])); }
                if (row_bot >= 0) { fp8_sc_bot = __bfloat162float(__ldg(&fp8_scales[row_bot])); }
            }
#pragma unroll
            for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                float4 sum = make_float4(accumulators[token_mma][0], accumulators[token_mma][1],
                                         accumulators[token_mma][2], accumulators[token_mma][3]);
#pragma unroll
                for (int split = 1; split < kWarps; ++split) {
                    const float4 value = *reinterpret_cast<const float4*>(
                        partial + ((split * kTokenMmas + token_mma) * 32 + lane) * 4);
                    sum.x += value.x;
                    sum.y += value.y;
                    sum.z += value.z;
                    sum.w += value.w;
                }
                if (cta_fp8) {
                    sum.x *= fp8_sc_top;
                    sum.y *= fp8_sc_top;
                    sum.z *= fp8_sc_bot;
                    sum.w *= fp8_sc_bot;
                }
                const int column0 = token_mma * 8 + 2 * lid;
                if (column0 < Capacity) {
                    partial[gid * kTileCols + column0]       = sum.x;
                    partial[(gid + 8) * kTileCols + column0] = sum.z;
                }
                if (column0 + 1 < Capacity) {
                    partial[gid * kTileCols + column0 + 1]       = sum.y;
                    partial[(gid + 8) * kTileCols + column0 + 1] = sum.w;
                }
            }
        }
        __syncthreads();
        for (int column = warp; column < columns; column += kWarps) {
            if constexpr (MaxK <= 16) {
                std::uint64_t key[1] = {0ULL};
                if (lane < kRows) {
                    const int head = topk.row_ids_cache[lane];
                    if (head >= 0) { key[0] = order_key(partial[lane * kTileCols + column], head); }
                } else {
                    key[0] = topk.top_keys[column][lane - kRows];
                }
                PairSort(topk.sort[warp]).Sort(key, Greater{});
                if (lane < MaxK) { topk.top_keys[column][lane] = (lane < req_k) ? key[0] : 0ULL; }
            } else {
                std::uint64_t key[2] = {0ULL, topk.top_keys[column][lane]};
                if (lane < kRows) {
                    const int head = topk.row_ids_cache[lane];
                    if (head >= 0) { key[0] = order_key(partial[lane * kTileCols + column], head); }
                }
                PairSort(topk.sort[warp]).Sort(key, Greater{});
                if (lane < 16) {
                    const int r0               = lane * 2;
                    const int r1               = r0 + 1;
                    topk.top_keys[column][r0]  = (r0 < req_k) ? key[0] : 0ULL;
                    topk.top_keys[column][r1]  = (r1 < req_k) ? key[1] : 0ULL;
                }
            }
        }
        __syncthreads();
    }
    for (int p = tid; p < columns * MaxK; p += blockDim.x) {
        const int column = p / MaxK, rank = p - column * MaxK;
        partial_keys[(static_cast<std::int64_t>(column) * producer_groups + blockIdx.x) * MaxK +
                     rank] = topk.top_keys[column][rank];
    }
    __threadfence();
    __syncthreads();
    pdl::trigger_dependents();
}

template <int MaxK>
__global__ __launch_bounds__(kMergeThreads, 2) void dflash_head_topk_reduce_kernel(
    const std::uint64_t* __restrict__ input_keys, std::uint64_t* __restrict__ output_keys,
    int input_groups, int output_groups) {
    constexpr int FanIn = kMergeFanIn<MaxK>;
    const int output_group = static_cast<int>(blockIdx.x);
    const int column       = static_cast<int>(blockIdx.y);
    const int tid          = static_cast<int>(threadIdx.x);
    __shared__ typename MergeSort::TempStorage sort_storage;
    std::uint64_t keys[kMergeItems];
    pdl::wait_for_dependencies();
#pragma unroll
    for (int item = 0; item < kMergeItems; ++item) {
        const int p             = tid * kMergeItems + item;
        const int local_partial = p / MaxK;
        const int rank          = p - local_partial * MaxK;
        const int input_group   = output_group * FanIn + local_partial;
        keys[item]              = (local_partial < FanIn && input_group < input_groups)
                                      ? input_keys[(static_cast<std::int64_t>(column) * input_groups +
                                                    input_group) *
                                                       MaxK +
                                                   rank]
                                      : 0ULL;
    }
    MergeSort(sort_storage).Sort(keys, Greater{});
#pragma unroll
    for (int item = 0; item < kMergeItems; ++item) {
        const int rank = tid * kMergeItems + item;
        if (rank < MaxK) {
            output_keys[(static_cast<std::int64_t>(column) * output_groups + output_group) * MaxK +
                        rank] = keys[item];
        }
    }
    __threadfence();
    __syncthreads();
    pdl::trigger_dependents();
}

template <int MaxK>
__global__ __launch_bounds__(kMergeThreads, 2) void dflash_head_topk_final_kernel(
    const std::uint64_t* __restrict__ input, int input_groups, int first_col, int req_k,
    std::int32_t* __restrict__ ids_out, float* __restrict__ values_out,
    const std::int32_t* __restrict__ remap_ids = nullptr) {
    __shared__ typename MergeSort::TempStorage storage;
    const int column = static_cast<int>(blockIdx.x);
    std::uint64_t keys[kMergeItems];
    pdl::wait_for_dependencies();
#pragma unroll
    for (int item = 0; item < kMergeItems; ++item) {
        const int rank = static_cast<int>(threadIdx.x) * kMergeItems + item;
        keys[item]     = rank < input_groups * MaxK
                             ? input[(static_cast<std::int64_t>(column) * input_groups) * MaxK + rank]
                             : 0ULL;
    }
    MergeSort(storage).Sort(keys, Greater{});
#pragma unroll
    for (int item = 0; item < kMergeItems; ++item) {
        const int rank = static_cast<int>(threadIdx.x) * kMergeItems + item;
        if (rank < req_k) {
            const std::int32_t id = id_of(keys[item]);
            const std::int64_t at = static_cast<std::int64_t>(first_col + column) * req_k + rank;
            ids_out[at]           = (id >= 0) ? (remap_ids != nullptr ? __ldg(remap_ids + id) : id) : 0;
            values_out[at]        = id >= 0 ? score_of(keys[item]) : -CUDART_INF_F;
        }
    }
    __threadfence();
    __syncthreads();
    pdl::trigger_dependents();
}

// One-time load kernel: packs static NVFP4 shortlist rows (codes + BlockScaleK16M128x4 scales)
// into a contiguous matrix so nvfp4_head_topk_kernel<HasRowIds=false> streams at full HBM speed.
__global__ void __launch_bounds__(256) dflash_pack_nvfp4_shortlist_kernel(
    const std::uint8_t* __restrict__ src_codes, const std::uint8_t* __restrict__ src_scales,
    const std::int32_t* __restrict__ row_ids, std::int32_t src_rows, std::int32_t packed_rows,
    std::int32_t k, std::uint8_t* __restrict__ dst_codes, std::uint8_t* __restrict__ dst_scales) {
    const int dst_row = static_cast<int>(blockIdx.x);
    if (dst_row >= packed_rows) { return; }
    const int tid          = static_cast<int>(threadIdx.x);
    const int raw_parent   = __ldg(row_ids + dst_row);
    const bool valid       = (raw_parent >= 0 && raw_parent < src_rows);
    const int parent       = valid ? raw_parent : 0;
    const int code_vec_cnt = (k / 2) / 16;
    const auto* src_v      = reinterpret_cast<const uint4*>(
        src_codes + static_cast<std::int64_t>(parent) * (k / 2));
    auto* dst_v = reinterpret_cast<uint4*>(
        dst_codes + static_cast<std::int64_t>(dst_row) * (k / 2));
    for (int i = tid; i < code_vec_cnt; i += 256) {
        dst_v[i] = valid ? __ldg(src_v + i) : make_uint4(0u, 0u, 0u, 0u);
    }
    const int groups      = k / 16;
    const int tiles_per_r = k / 64;
    for (int g = tid; g < groups; g += 256) {
        const std::uint8_t sc =
            valid ? __ldg(src_scales + detail::nvfp4_tiled_scale_offset(parent, g, tiles_per_r))
                  : std::uint8_t{0};
        dst_scales[detail::nvfp4_tiled_scale_offset(dst_row, g, tiles_per_r)] = sc;
    }
}

// One-time load kernel (Pass 1): global amax of a [rows, k] BF16 matrix.
__global__ void __launch_bounds__(256) dflash_bf16_amax_kernel(
    const __nv_bfloat16* __restrict__ src, std::int64_t total_elems,
    std::uint32_t* __restrict__ amax_bits) {
    float local_max        = 0.0F;
    const std::int64_t vec = total_elems / 8;
    const auto* src4       = reinterpret_cast<const uint4*>(src);
    const std::int64_t tid = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t str = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = tid; i < vec; i += str) {
        const uint4 v = __ldg(src4 + i);
        const auto* p = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(p[j]);
            local_max      = fmaxf(local_max, fabsf(f.x));
            local_max      = fmaxf(local_max, fabsf(f.y));
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
    }
    __shared__ float warp_max[8];
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (lane == 0) { warp_max[warp] = local_max; }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? warp_max[lane] : 0.0F;
        for (int off = 4; off > 0; off >>= 1) {
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
        }
        if (lane == 0 && v > 0.0F) {
            atomicMax(amax_bits, __float_as_uint(v));
        }
    }
}

// One-time load kernel (Pass 2): quantizes [rows, k] BF16 -> NVFP4_A16 BlockScaleK16M128x4.
__global__ void __launch_bounds__(256) dflash_bf16_to_nvfp4_a16_kernel(
    const __nv_bfloat16* __restrict__ src, std::int32_t rows, std::int32_t k,
    float scale_divisor, std::uint8_t* __restrict__ dst_codes,
    std::uint8_t* __restrict__ dst_scales) {
    const int groups_per_row = k / 16;
    const int tiles_per_row  = k / 64;
    const std::int64_t total = static_cast<std::int64_t>(rows) * groups_per_row;
    const std::int64_t idx   = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) { return; }
    const int row   = static_cast<int>(idx / groups_per_row);
    const int group = static_cast<int>(idx - static_cast<std::int64_t>(row) * groups_per_row);
    const __nv_bfloat16* gsrc =
        src + static_cast<std::int64_t>(row) * k + static_cast<std::int64_t>(group) * 16;
    const detail::Nvfp4QuantizedK16 q = detail::quantize_nvfp4_k16<true>(gsrc, scale_divisor);
    auto* cdst = reinterpret_cast<uint2*>(
        dst_codes + static_cast<std::int64_t>(row) * (k / 2) + static_cast<std::int64_t>(group) * 8);
    *cdst = make_uint2(q.codes_lo, q.codes_hi);
    dst_scales[detail::nvfp4_tiled_scale_offset(row, group, tiles_per_row)] = q.scale;
}

} // namespace head_topk

namespace dflash2 {
constexpr int kWalkMaxLanes = 64;
constexpr int kWalkMaxPos   = 16;
constexpr int kWalkMaxK     = 16;
// Per-lane precomputed [pos][prev_slot][cand_slot] edge+logit scores (1 MiB static BSS).
__device__ float g_walk_scores[kWalkMaxLanes * kWalkMaxPos * kWalkMaxK * kWalkMaxK];
__device__ unsigned g_walk_arrivals[kWalkMaxLanes];
} // namespace dflash2

// Parallelized linear DFlash-2 selector walk (bit-exact vs dflash_walk_kernel).
// Fetches all (pos, prev_i) predecessor rows and (pos, cand_j) successor rows across
// (positions * split) CTAs concurrently, writes exact FP32 transition scores to L2,
// and runs the P-step walk inside the last-arriving CTA's warp 0 with warp-parallel rank sort.
template <int MaxK, int MaxDvec>
__global__ void __launch_bounds__(512) dflash_walk_parallel_kernel(
    const std::int32_t* __restrict__ anchors, const std::int32_t* __restrict__ ids,
    const float* __restrict__ values, const __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ predecessor, const __nv_bfloat16* __restrict__ successor,
    int k, int positions, int dims, int vocab, int split, std::int32_t* __restrict__ drafts,
    const std::int32_t* __restrict__ frontiers, const SamplingConfig* __restrict__ sampling,
    std::int32_t* __restrict__ draft_dist_ids, float* __restrict__ draft_dist_probs,
    float* __restrict__ draft_chosen_prob, float draw_temp_scale, float* __restrict__ draft_conf,
    bool aligned_walk, DFlashTreeKernelArgs tree = {}) {
    __shared__ uint4 pred_shared[MaxK][MaxDvec];
    __shared__ uint4 h_shared[MaxDvec];
    __shared__ int is_last;
    __shared__ float scores[32];
    __shared__ float walk_wt[32];
    __shared__ float walk_ed[32];
    __shared__ int sh_ord[32];

    const int pos        = static_cast<int>(blockIdx.x) / split;
    const int part       = static_cast<int>(blockIdx.x) - pos * split;
    const int lane_index = static_cast<int>(blockIdx.y);
    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int dvec       = dims >> 3;
    const auto clamp     = [vocab](int token) {
        return token < 0 ? 0 : (token >= vocab ? vocab - 1 : token);
    };

    const int k_per   = (k + split - 1) / split;
    const int j_begin = part * k_per;
    const int j_end   = min(k, j_begin + k_per);
    const int j_idx   = j_begin + warp;
    const bool need_s = (j_idx < j_end);
    const bool need_h = (warp == 0);
    const bool need_p = (pos == 0) ? (warp == 0) : (warp < k);

    const int col             = lane_index * positions + pos;
    const long long col_off   = static_cast<long long>(col) * k;
    const long long prev_off  = static_cast<long long>(col - 1) * k;
    float* const scores_base  = dflash2::g_walk_scores +
                               static_cast<long long>(lane_index) * dflash2::kWalkMaxPos *
                                   dflash2::kWalkMaxK * dflash2::kWalkMaxK;

    pdl::wait_for_dependencies();

    // Issue hidden, predecessor, and successor DRAM loads simultaneously across all SMs.
    constexpr int kIter = (MaxDvec + 31) / 32;
    uint4 hv_reg[kIter];
    uint4 pv_reg[kIter];
    uint4 sv_reg[kIter];
    int s_tok_reg = 0;
    if (need_h) {
        const auto* h4 = reinterpret_cast<const uint4*>(hidden + static_cast<long long>(col) * dims);
#pragma unroll
        for (int it = 0; it < kIter; ++it) {
            const int dv = lane + it * 32;
            if (dv < dvec) { hv_reg[it] = __ldg(h4 + dv); }
        }
    }
    if (need_p) {
        const int raw_p = (pos == 0) ? anchors[lane_index] : ids[prev_off + warp];
        const int p_tok = clamp(raw_p);
        const auto* p4 =
            reinterpret_cast<const uint4*>(predecessor + static_cast<long long>(p_tok) * dims);
#pragma unroll
        for (int it = 0; it < kIter; ++it) {
            const int dv = lane + it * 32;
            if (dv < dvec) {
                uint4 v;
                asm volatile("ld.global.nc.L1::evict_first.v4.u32 {%0,%1,%2,%3}, [%4];"
                             : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                             : "l"(p4 + dv));
                pv_reg[it] = v;
            }
        }
    }
    if (need_s) {
        const int raw_s = ids[col_off + j_idx];
        s_tok_reg       = clamp(raw_s);
        const auto* s4 =
            reinterpret_cast<const uint4*>(successor + static_cast<long long>(s_tok_reg) * dims);
#pragma unroll
        for (int it = 0; it < kIter; ++it) {
            const int dv = lane + it * 32;
            if (dv < dvec) {
                uint4 v;
                asm volatile("ld.global.nc.L1::evict_first.v4.u32 {%0,%1,%2,%3}, [%4];"
                             : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                             : "l"(s4 + dv));
                sv_reg[it] = v;
            }
        }
    }

    if (need_h) {
#pragma unroll
        for (int it = 0; it < kIter; ++it) {
            const int dv = lane + it * 32;
            if (dv < dvec) { h_shared[dv] = hv_reg[it]; }
        }
    }
    if (need_p) {
#pragma unroll
        for (int it = 0; it < kIter; ++it) {
            const int dv = lane + it * 32;
            if (dv < dvec) { pred_shared[warp][dv] = pv_reg[it]; }
        }
    }
    __syncthreads();

    if (need_s) {
        float2 q0[kIter], q1[kIter], q2[kIter], q3[kIter];
        float2 r0[kIter], r1[kIter], r2[kIter], r3[kIter];
#pragma unroll
        for (int it = 0; it < kIter; ++it) {
            const int dv = lane + it * 32;
            if (dv < dvec) {
                const uint4 hv = h_shared[dv];
                const uint4 rv = sv_reg[it];
                const auto* hp = reinterpret_cast<const __nv_bfloat162*>(&hv);
                const auto* rp = reinterpret_cast<const __nv_bfloat162*>(&rv);
                q0[it]         = __bfloat1622float2(hp[0]);
                q1[it]         = __bfloat1622float2(hp[1]);
                q2[it]         = __bfloat1622float2(hp[2]);
                q3[it]         = __bfloat1622float2(hp[3]);
                r0[it]         = __bfloat1622float2(rp[0]);
                r1[it]         = __bfloat1622float2(rp[1]);
                r2[it]         = __bfloat1622float2(rp[2]);
                r3[it]         = __bfloat1622float2(rp[3]);
            }
        }
        const float base_val = values[col_off + j_idx];
        const int i_count    = (pos == 0) ? 1 : k;
        for (int i = 0; i < i_count; ++i) {
            float sum = 0.0F;
#pragma unroll
            for (int it = 0; it < kIter; ++it) {
                const int dv = lane + it * 32;
                if (dv < dvec) {
                    const uint4 pv = pred_shared[i][dv];
                    const auto* pp = reinterpret_cast<const __nv_bfloat162*>(&pv);
                    const float2 p0 = __bfloat1622float2(pp[0]);
                    const float2 p1 = __bfloat1622float2(pp[1]);
                    const float2 p2 = __bfloat1622float2(pp[2]);
                    const float2 p3 = __bfloat1622float2(pp[3]);
                    sum             = fmaf(p0.x * q0[it].x, r0[it].x, sum);
                    sum             = fmaf(p0.y * q0[it].y, r0[it].y, sum);
                    sum             = fmaf(p1.x * q1[it].x, r1[it].x, sum);
                    sum             = fmaf(p1.y * q1[it].y, r1[it].y, sum);
                    sum             = fmaf(p2.x * q2[it].x, r2[it].x, sum);
                    sum             = fmaf(p2.y * q2[it].y, r2[it].y, sum);
                    sum             = fmaf(p3.x * q3[it].x, r3[it].x, sum);
                    sum             = fmaf(p3.y * q3[it].y, r3[it].y, sum);
                }
            }
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                sum += __shfl_xor_sync(0xffffffffu, sum, offset);
            }
            if (lane == 0) {
                scores_base[(pos * dflash2::kWalkMaxK + i) * dflash2::kWalkMaxK + j_idx] =
                    base_val + sum;
            }
        }
    }

    __syncthreads();
    if (tid == 0) {
        __threadfence();
        const unsigned total   = static_cast<unsigned>(positions * split);
        const unsigned arrival = atomicAdd(&dflash2::g_walk_arrivals[lane_index], 1U);
        const bool last        = (arrival == total - 1U);
        if (last) { atomicExch(&dflash2::g_walk_arrivals[lane_index], 0U); }
        is_last = last ? 1 : 0;
    }
    __syncthreads();
    if (!is_last) {
        __threadfence();
        pdl::trigger_dependents();
        return;
    }

    // Cooperatively preload all [positions][k][k] transition scores into SMEM once (no L2 stall per step!).
    __shared__ float smem_ws[dflash2::kWalkMaxPos * dflash2::kWalkMaxK * dflash2::kWalkMaxK];
    const int ws_elems = positions * dflash2::kWalkMaxK * dflash2::kWalkMaxK;
    for (int idx = tid; idx < ws_elems; idx += blockDim.x) {
        smem_ws[idx] = __ldcg(&scores_base[idx]);
    }
    __syncthreads();

    if (warp == 0 && tree.verify_ids != nullptr && tree.parents != nullptr &&
        tree.depths != nullptr && tree.ancestor_masks != nullptr &&
        tree.max_nodes >= 2 && tree.max_nodes <= kDFlashTreeMaxNodes) {
        // Fast in-SMEM Best-First Tree (T==0 / top_k==1 exact Basalt candidate_tree;
        // T>0 exact zero-bias dynamic-degree Sequoia without-replacement tree).
        const bool has_sampling      = sampling != nullptr && frontiers != nullptr;
        const SamplingConfig cfg     = sampling != nullptr ? sampling[lane_index] : SamplingConfig{};
        const bool is_stochastic_cfg = has_sampling && cfg.temperature > 0.0F && cfg.top_k != 1;
        const bool use_stochastic =
            is_stochastic_cfg && draw_temp_scale > 0.0F &&
            tree.q_ids != nullptr && tree.q_probs != nullptr && tree.q_top_k > 0;
        const int base_frontier   = frontiers != nullptr ? frontiers[lane_index] : 0;
        const int cap_m =
            (tree.node_cap != nullptr)
                ? min(tree.max_nodes, max(2, tree.node_cap[lane_index]))
                : tree.max_nodes;
        const long long tree_off = static_cast<long long>(lane_index) * tree.max_nodes;

        __shared__ std::int32_t t_tok[kDFlashTreeMaxNodes];
        __shared__ std::int8_t t_par[kDFlashTreeMaxNodes];
        __shared__ std::int8_t t_dep[kDFlashTreeMaxNodes];
        __shared__ std::int8_t t_slot[kDFlashTreeMaxNodes];
        __shared__ std::uint32_t t_msk[kDFlashTreeMaxNodes];
        __shared__ float t_score[kDFlashTreeMaxNodes];
        __shared__ std::int8_t t_exp[kDFlashTreeMaxNodes];
        __shared__ std::int8_t t_sfx_on[kDFlashTreeMaxNodes];
        __shared__ float sfx_pool_score[kDFlashTreeMaxNodes];
        __shared__ std::int32_t sfx_pool_tok[kDFlashTreeMaxNodes];
        __shared__ std::int8_t sfx_pool_slot[kDFlashTreeMaxNodes];
        __shared__ std::int8_t sfx_pool_act[kDFlashTreeMaxNodes];
        __shared__ float p_score[kDFlashTreeMaxNodes * MaxK];
        __shared__ std::int32_t p_tok[kDFlashTreeMaxNodes * MaxK];
        __shared__ std::int8_t p_slot[kDFlashTreeMaxNodes * MaxK];
        __shared__ std::int8_t p_act[kDFlashTreeMaxNodes * MaxK];
        __shared__ std::int32_t q_ids_tmp[32];
        __shared__ float q_probs_tmp[32];

        const int pool_total = kDFlashTreeMaxNodes * MaxK;
        for (int idx = lane; idx < pool_total; idx += 32) { p_act[idx] = 0; }
        if (lane < kDFlashTreeMaxNodes) {
            t_exp[lane]        = 0;
            t_sfx_on[lane]     = 0;
            sfx_pool_act[lane] = 0;
            t_par[lane]        = -1;
            t_dep[lane]        = 0;
            t_msk[lane]        = 1U;
        }
        if (tree.q_ids != nullptr && tree.q_probs != nullptr && tree.q_top_k > 0) {
            const int q_total = tree.max_nodes * tree.q_top_k;
            const long long q_base =
                static_cast<long long>(lane_index) * tree.max_nodes * tree.q_top_k;
            for (int idx = lane; idx < q_total; idx += 32) {
                tree.q_ids[q_base + idx]   = -1;
                tree.q_probs[q_base + idx] = 0.0F;
            }
        }
        __syncwarp();

        int tree_n = 1;
        if (lane == 0) {
            t_tok[0]   = clamp(anchors[lane_index]);
            t_par[0]   = -1;
            t_dep[0]   = 0;
            t_slot[0]  = 0;
            t_msk[0]   = 1U;
            t_score[0] = 0.0F;
        }
        __syncwarp();

        // In-kernel uncooled (scale=1.0) greedy spine evaluation across all positions:
        // populates true uncooled draft_conf[0..positions-1] with zero host lag and informs
        // high-confidence linear chain preservation + smooth confidence-adaptive edge scaling.
        __shared__ float raw_p[dflash2::kWalkMaxPos];
        __shared__ std::int32_t chain_tok[dflash2::kWalkMaxPos];
        __shared__ std::int8_t chain_slot[dflash2::kWalkMaxPos];
        int spine_prev_s = 0;
        for (int p = 0; p < positions; ++p) {
            const int column         = lane_index * positions + p;
            const long long wcol_off = static_cast<long long>(column) * k;
            const int cid            = (lane < k) ? ids[wcol_off + lane] : -1;
            const float raw_sv =
                (lane < k)
                    ? smem_ws[(p * dflash2::kWalkMaxK + spine_prev_s) * dflash2::kWalkMaxK + lane]
                    : -CUDART_INF_F;
            const bool valid = (lane < k) && (cid >= 0) && isfinite(raw_sv);
            float max_raw    = valid ? raw_sv : -CUDART_INF_F;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                max_raw = fmaxf(max_raw, __shfl_xor_sync(0xffffffffu, max_raw, off));
            }
            const float e_raw = (valid && isfinite(max_raw))
                                    ? ((raw_sv == max_raw) ? 1.0F : __expf(raw_sv - max_raw))
                                    : 0.0F;
            float z_raw = e_raw;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                z_raw += __shfl_xor_sync(0xffffffffu, z_raw, off);
            }
            const unsigned best_mask =
                __ballot_sync(0xffffffffu, valid && isfinite(max_raw) && raw_sv == max_raw);
            const int best_slot = best_mask ? (__ffs(best_mask) - 1) : 0;
            const int shfl_tok  = __shfl_sync(0xffffffffu, cid, best_slot);
            if (lane == 0) {
                const float step_p =
                    (isfinite(max_raw) && z_raw > 0.0F) ? (1.0F / z_raw) : 0.0F;
                raw_p[p]      = step_p;
                chain_tok[p]  = best_mask ? shfl_tok : ids[wcol_off];
                chain_slot[p] = static_cast<std::int8_t>(best_slot);
                if (draft_conf != nullptr) { draft_conf[column] = step_p; }
            }
            spine_prev_s = best_slot;
        }
        __syncwarp();

        // Unpack optional suffix branch length + continuous Bayesian posterior + 3-way
        // LookupAcceptance agreement posteriors (packed in tail slot suffix_branch_tokens[max_nodes-1]).
        const int sfx_packed =
            (tree.suffix_branch_tokens != nullptr && tree.suffix_branch_len != nullptr)
                ? max(0, tree.suffix_branch_len[lane_index])
                : 0;
        const int sfx_raw_len = sfx_packed & 0xFFFF;
        const int sfx_post_q  = (sfx_packed >> 16) & 0xFFFF;
        const int sfx_len     = min(sfx_raw_len, min(positions, cap_m - 1));
        const float sfx_post =
            (sfx_len >= 2)
                ? (sfx_post_q > 0
                       ? fminf(0.98F, fmaxf(0.05F, static_cast<float>(sfx_post_q) * (1.0F / 1024.0F)))
                       : fminf(0.85F, fmaxf(0.20F, static_cast<float>(sfx_len) / 12.0F)))
                : 0.0F;
        const std::int32_t* const sfx_ptr =
            (sfx_len >= 2 && tree.suffix_branch_tokens != nullptr)
                ? (tree.suffix_branch_tokens +
                   static_cast<std::size_t>(lane_index) * static_cast<std::size_t>(tree.max_nodes))
                : nullptr;
        float sfx_p_ag0 = fminf(0.97F, fmaxf(0.65F, 0.65F + 0.30F * sfx_post));
        float sfx_p_ag1 = fminf(0.92F, fmaxf(0.35F, 0.30F + 0.50F * sfx_post));
        float sfx_p_ag2 = fminf(0.90F, fmaxf(0.15F, sfx_post));
        if (sfx_ptr != nullptr && tree.max_nodes >= 2) {
            const std::uint32_t ag_pack =
                static_cast<std::uint32_t>(sfx_ptr[tree.max_nodes - 1]);
            if ((ag_pack & (1U << 30)) != 0U) {
                sfx_p_ag0 = static_cast<float>(ag_pack & 1023U) * (1.0F / 1023.0F);
                sfx_p_ag1 = static_cast<float>((ag_pack >> 10) & 1023U) * (1.0F / 1023.0F);
                sfx_p_ag2 = static_cast<float>((ag_pack >> 20) & 1023U) * (1.0F / 1023.0F);
            }
        }
        // Tag live per-position DFlash Top-1 / Top-K / Out-of-Top-K agreement into draft_conf so
        // the host 4D LookupAcceptance calibrator observes exact agreement with zero extra copies.
        if (sfx_ptr != nullptr && draft_conf != nullptr && lane == 0) {
            for (int p = 0; p < sfx_len; ++p) {
                const int column         = lane_index * positions + p;
                const long long wcol_off = static_cast<long long>(column) * k;
                const int st             = sfx_ptr[p];
                int ag                   = 2;
                if (st == chain_tok[p]) {
                    ag = 0;
                } else {
                    for (int j = 0; j < k; ++j) {
                        if (ids[wcol_off + j] == st) {
                            ag = 1;
                            break;
                        }
                    }
                }
                draft_conf[column] = raw_p[p] + static_cast<float>((ag + 1) * 2);
            }
        }
        __syncwarp();

        if (!use_stochastic) {
            float chain_cum      = 1.0F;
            float expected_spine = 0.0F;
            float sum_p          = 0.0F;
            for (int p = 0; p < positions; ++p) {
                chain_cum *= raw_p[p];
                expected_spine += chain_cum;
                sum_p += raw_p[p];
            }
            const float mean_p =
                (positions > 0) ? (sum_p / static_cast<float>(positions)) : 0.0F;
            // Only bypass best-first expansion for pure high-confidence linear chains when NO
            // suffix candidate is present; whenever a suffix match exists, run the Unified
            // Best-First Priority Tree so DFlash2 & suffix candidates compete fairly up to cap_m.
            const bool high_conf_chain =
                !is_stochastic_cfg && !tree.force_tree && (sfx_ptr == nullptr || sfx_post < 0.65F) &&
                (positions >= 8) &&
                ((expected_spine >= 6.5F) || (mean_p >= 0.86F && raw_p[0] >= 0.85F));

            const float eff_edge_scale = tree.edge_scale;

            // Unified Best-First candidate expander: fuses DFlash2 top-K edges and suffix chain
            // continuations (with 3-way LookupAcceptance calibration) into one priority queue.
            auto expand_greedy = [&](int u) {
                const int p = static_cast<int>(t_dep[u]);
                if (p >= positions) { return; }
                const int prev_s         = static_cast<int>(t_slot[u]);
                const int column         = lane_index * positions + p;
                const long long wcol_off = static_cast<long long>(column) * k;
                const bool on_sfx =
                    (t_sfx_on[u] != 0 && sfx_ptr != nullptr && p < sfx_len &&
                     sfx_ptr[p] >= 0 && sfx_ptr[p] < vocab);

                if (prev_s < 0) {
                    // Out-of-Top-K suffix node: continue extending along the calibrated suffix chain
                    // (and re-anchor to DFlash slot if the next suffix token re-enters Top-K).
                    if (lane == 0 && on_sfx) {
                        const int st = sfx_ptr[p];
                        int hit_slot = -1;
                        for (int j = 0; j < k; ++j) {
                            if (ids[wcol_off + j] == st) {
                                hit_slot = j;
                                break;
                            }
                        }
                        const float p_use = (hit_slot >= 0) ? sfx_p_ag1 : sfx_p_ag2;
                        sfx_pool_score[u] = t_score[u] + logf(fmaxf(p_use, 1e-6F));
                        sfx_pool_tok[u]   = st;
                        sfx_pool_slot[u]  = static_cast<std::int8_t>(hit_slot);
                        sfx_pool_act[u]   = 1;
                    }
                    __syncwarp();
                    return;
                }

                const int cid = (lane < k) ? ids[wcol_off + lane] : -1;
                const float raw_sv =
                    (lane < k)
                        ? smem_ws[(p * dflash2::kWalkMaxK + prev_s) * dflash2::kWalkMaxK + lane]
                        : -CUDART_INF_F;
                const float sv =
                    (lane < k && isfinite(raw_sv)) ? (raw_sv * eff_edge_scale) : raw_sv;
                scores[lane] = sv;
                __syncwarp();
                const bool valid = (lane < k) && (cid >= 0) && isfinite(sv);
                float max_s      = valid ? sv : -CUDART_INF_F;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    max_s = fmaxf(max_s, __shfl_xor_sync(0xffffffffu, max_s, off));
                }
                const float e_v = (valid && isfinite(max_s))
                                      ? ((sv == max_s) ? 1.0F : __expf(sv - max_s))
                                      : 0.0F;
                float z_v = e_v;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    z_v += __shfl_xor_sync(0xffffffffu, z_v, off);
                }
                const float lse = (isfinite(max_s) && z_v > 0.0F) ? (max_s + logf(z_v)) : 0.0F;
                const unsigned top1_mask =
                    __ballot_sync(0xffffffffu, valid && isfinite(max_s) && sv == max_s);
                const int top1_lane = top1_mask ? (__ffs(top1_mask) - 1) : 0;

                if (lane < k) {
                    const int pidx = u * MaxK + lane;
                    if (valid && isfinite(max_s) && z_v > 0.0F) {
                        bool dup = false;
                        for (int q = 0; q < lane; ++q) {
                            if (ids[wcol_off + q] == cid && isfinite(scores[q])) {
                                dup = true;
                                break;
                            }
                        }
                        if (!dup) {
                            p_score[pidx] = t_score[u] + (sv - lse);
                            p_tok[pidx]   = cid;
                            p_slot[pidx]  = static_cast<std::int8_t>(lane);
                            p_act[pidx]   = 1;
                        }
                    }
                }
                __syncwarp();

                if (lane == 0 && on_sfx) {
                    const int st = sfx_ptr[p];
                    int found_j  = -1;
                    for (int q = 0; q < k; ++q) {
                        if (p_act[u * MaxK + q] != 0 && p_tok[u * MaxK + q] == st) {
                            found_j = q;
                            break;
                        }
                    }
                    if (found_j >= 0) {
                        const int pidx  = u * MaxK + found_j;
                        const float lp  = p_score[pidx] - t_score[u];
                        const float pdf = expf(fminf(0.0F, lp));
                        if (found_j == top1_lane) {
                            // Agreement 0 (DFlash Top-1 == suffix): corroborate primary spine.
                            const float p_hi   = fmaxf(pdf, sfx_p_ag0);
                            const float p_lo   = fminf(pdf, sfx_p_ag0);
                            const float p_comb = fminf(0.995F, p_hi + 0.25F * p_lo * (1.0F - p_hi));
                            p_score[pidx]      = t_score[u] + logf(fmaxf(p_comb, 1e-6F));
                        } else {
                            // Agreement 1 (suffix in DFlash Top-2..K): secondary agreement boost.
                            const float p_comb = fminf(0.98F, fmaxf(pdf, sfx_p_ag1));
                            p_score[pidx]      = t_score[u] + logf(fmaxf(p_comb, 1e-6F));
                        }
                    } else {
                        // Agreement 2 (suffix outside DFlash Top-K / 2048-window blind spot):
                        // inject directly into the unified priority queue at calibrated log(p_ag2).
                        sfx_pool_score[u] = t_score[u] + logf(fmaxf(sfx_p_ag2, 1e-6F));
                        sfx_pool_tok[u]   = st;
                        sfx_pool_slot[u]  = -1;
                        sfx_pool_act[u]   = 1;
                    }
                }
                __syncwarp();
            };

            if (lane == 0) { t_sfx_on[0] = (sfx_ptr != nullptr) ? 1 : 0; }
            __syncwarp();

            int start_node = 1;
            if (high_conf_chain) {
                const int chain_n = min(cap_m, positions + 1);
                if (lane > 0 && lane < chain_n) {
                    t_tok[lane]  = chain_tok[lane - 1];
                    t_par[lane]  = static_cast<std::int8_t>(lane - 1);
                    t_dep[lane]  = static_cast<std::int8_t>(lane);
                    t_slot[lane] = chain_slot[lane - 1];
                    t_msk[lane] =
                        (lane >= 31) ? 0xFFFFFFFFU
                                     : ((std::uint32_t{1U} << static_cast<unsigned>(lane + 1)) - 1U);
                }
                tree_n = chain_n;
                __syncwarp();
                if (cap_m > chain_n) {
                    for (int u = 0; u < chain_n - 1; ++u) {
                        expand_greedy(u);
                        if (lane == 0) {
                            const int sp_slot = static_cast<int>(chain_slot[u]);
                            int match_pidx    = u * MaxK + sp_slot;
                            if (p_act[match_pidx] == 0) {
                                for (int q = 0; q < k; ++q) {
                                    if (p_act[u * MaxK + q] != 0 &&
                                        p_tok[u * MaxK + q] == chain_tok[u]) {
                                        match_pidx = u * MaxK + q;
                                        break;
                                    }
                                }
                            }
                            if (p_act[match_pidx] != 0) {
                                t_score[u + 1]    = p_score[match_pidx];
                                p_act[match_pidx] = 0;
                            } else {
                                t_score[u + 1] = t_score[u];
                            }
                        }
                        __syncwarp();
                    }
                    start_node = chain_n;
                } else {
                    start_node = cap_m;
                }
            } else {
                if (positions > 0 && cap_m > 1) { expand_greedy(0); }
            }

            // Unified Best-First extraction: DFlash2 candidates and out-of-Top-K suffix candidates
            // compete fairly in one priority queue all the way to cap_m (zero 4-slot cap!).
            for (int node = start_node; node < cap_m; ++node) {
                float best_s  = -CUDART_INF_F;
                int best_code = -1; // >=0: p_act[code], encoded suffix pool as (pool_base + par)
                const int lim = node * MaxK;
                const int sfx_code_base = kDFlashTreeMaxNodes * MaxK;
                for (int idx = lane; idx < lim; idx += 32) {
                    if (p_act[idx] != 0) {
                        const float sc = p_score[idx];
                        if (sc > best_s || (sc == best_s && (best_code < 0 || idx < best_code))) {
                            best_s    = sc;
                            best_code = idx;
                        }
                    }
                }
                if (lane < node && sfx_pool_act[lane] != 0) {
                    const float sc = sfx_pool_score[lane];
                    const int code = sfx_code_base + lane;
                    if (sc > best_s || (sc == best_s && (best_code < 0 || code < best_code))) {
                        best_s    = sc;
                        best_code = code;
                    }
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float os = __shfl_xor_sync(0xffffffffu, best_s, off);
                    const int oc   = __shfl_xor_sync(0xffffffffu, best_code, off);
                    if (oc >= 0 && (os > best_s || (os == best_s && (best_code < 0 || oc < best_code)))) {
                        best_s    = os;
                        best_code = oc;
                    }
                }
                if (best_code < 0) { break; }
                if (lane == 0) {
                    if (best_code >= sfx_code_base) {
                        const int par      = best_code - sfx_code_base;
                        sfx_pool_act[par]  = 0;
                        t_tok[node]        = sfx_pool_tok[par];
                        t_par[node]        = static_cast<std::int8_t>(par);
                        t_dep[node]        = static_cast<std::int8_t>(t_dep[par] + 1);
                        t_slot[node]       = sfx_pool_slot[par];
                        t_score[node]      = best_s;
                        t_sfx_on[node]     = 1;
                        t_msk[node]        = static_cast<std::uint32_t>(
                            t_msk[par] | ((node < 32) ? (std::uint32_t{1U} << static_cast<unsigned>(node)) : 0U));
                    } else {
                        p_act[best_code] = 0;
                        const int par    = best_code / MaxK;
                        const int tok    = p_tok[best_code];
                        const int p_par  = static_cast<int>(t_dep[par]);
                        t_tok[node]      = tok;
                        t_par[node]      = static_cast<std::int8_t>(par);
                        t_dep[node]      = static_cast<std::int8_t>(p_par + 1);
                        t_slot[node]     = p_slot[best_code];
                        t_score[node]    = best_s;
                        t_sfx_on[node]   =
                            (t_sfx_on[par] != 0 && sfx_ptr != nullptr && p_par < sfx_len &&
                             tok == sfx_ptr[p_par])
                                ? 1
                                : 0;
                        t_msk[node]      = static_cast<std::uint32_t>(
                            t_msk[par] | ((node < 32) ? (std::uint32_t{1U} << static_cast<unsigned>(node)) : 0U));
                    }
                }
                __syncwarp();
                tree_n = node + 1;
                if (node + 1 < cap_m && static_cast<int>(t_dep[node]) < positions) {
                    expand_greedy(node);
                }
            }
        } else {
            // Stochastic (T > 0): Zero-bias dynamic-degree Best-First Sequoia tree with 4D
            // agreement-calibrated convex-mixture suffix fusion. At each expanded node u,
            // q'(.|u) = (1 - lam) q(.|u) + lam * delta(sfx_tok) depends ONLY on deterministic
            // history & path, is persisted to tree.q_ids/q_probs, and all b(u) children are drawn
            // without replacement from q'(.|u) -> 100.000% mathematically unbiased!
            if (lane == 0) {
                const float eff_temp            = cfg.temperature * draw_temp_scale;
                const bool apply_target_filters = aligned_walk && (cfg.temperature > 0.0F);
                const int max_q_cap =
                    (tree.q_top_k > 0) ? min(k, min(tree.q_top_k, 32)) : min(k, 32);
                for (int u = 0; u < kDFlashTreeMaxNodes; ++u) { t_sfx_on[u] = 0; }
                t_sfx_on[0] = (sfx_ptr != nullptr) ? 1 : 0;

                while (tree_n < cap_m) {
                    int best_u   = -1;
                    float best_s = -CUDART_INF_F;
                    for (int u = 0; u < tree_n; ++u) {
                        if (t_exp[u] == 0 && static_cast<int>(t_dep[u]) < positions) {
                            if (t_score[u] > best_s) {
                                best_s = t_score[u];
                                best_u = u;
                            }
                        }
                    }
                    if (best_u < 0) { break; }
                    t_exp[best_u] = 1;
                    const int p              = static_cast<int>(t_dep[best_u]);
                    const int prev_s         = static_cast<int>(t_slot[best_u]);
                    const int column         = lane_index * positions + p;
                    const long long wcol_off = static_cast<long long>(column) * k;
                    for (int j = 0; j < k; ++j) {
                        scores[j] =
                            smem_ws[(p * dflash2::kWalkMaxK + prev_s) * dflash2::kWalkMaxK + j];
                    }
                    float uncooled_conf = 0.0F;
                    int supp            = dflash_build_aligned_q(
                        scores, ids + wcol_off, k, cfg, eff_temp, apply_target_filters, q_ids_tmp,
                        q_probs_tmp, uncooled_conf, sh_ord);
                    if (supp > max_q_cap && max_q_cap > 0) {
                        supp     = max_q_cap;
                        float zs = 0.0F;
                        for (int j = 0; j < supp; ++j) { zs += q_probs_tmp[j]; }
                        if (zs > 0.0F) {
                            const float inv_z = 1.0F / zs;
                            for (int j = 0; j < supp; ++j) { q_probs_tmp[j] *= inv_z; }
                        }
                    }

                    const bool on_sfx =
                        (t_sfx_on[best_u] != 0 && sfx_ptr != nullptr && p < sfx_len &&
                         sfx_ptr[p] >= 0 && sfx_ptr[p] < vocab);
                    float node_sfx_post = sfx_post;
                    if (on_sfx) {
                        const int sfx_tok = sfx_ptr[p];
                        int found_j       = -1;
                        for (int j = 0; j < supp; ++j) {
                            if (q_ids_tmp[j] == sfx_tok) {
                                found_j = j;
                                break;
                            }
                        }
                        // Agreement-aware calibrated posterior & convex mixture weight lam.
                        const float p_lookup =
                            (found_j == 0) ? sfx_p_ag0 : ((found_j > 0) ? sfx_p_ag1 : sfx_p_ag2);
                        node_sfx_post = p_lookup;
                        const float sfx_lam =
                            (found_j == 0)
                                ? fminf(0.75F, fmaxf(0.05F, 0.70F * p_lookup))
                                : ((found_j > 0)
                                       ? fminf(0.70F, fmaxf(0.05F, 0.72F * p_lookup))
                                       : fminf(0.75F, fmaxf(0.03F, 0.75F * p_lookup)));
                        if (found_j >= 0) {
                            for (int j = 0; j < supp; ++j) { q_probs_tmp[j] *= (1.0F - sfx_lam); }
                            q_probs_tmp[found_j] += sfx_lam;
                        } else if (supp < max_q_cap) {
                            for (int j = 0; j < supp; ++j) { q_probs_tmp[j] *= (1.0F - sfx_lam); }
                            q_ids_tmp[supp]   = sfx_tok;
                            q_probs_tmp[supp] = sfx_lam;
                            ++supp;
                        } else if (supp > 0) {
                            int min_j = supp - 1;
                            for (int j = 0; j < supp; ++j) {
                                if (q_probs_tmp[j] < q_probs_tmp[min_j]) { min_j = j; }
                            }
                            float kept_sum = 0.0F;
                            for (int j = 0; j < supp; ++j) {
                                if (j != min_j) { kept_sum += q_probs_tmp[j]; }
                            }
                            if (kept_sum > 0.0F) {
                                const float sc = (1.0F - sfx_lam) / kept_sum;
                                for (int j = 0; j < supp; ++j) {
                                    if (j != min_j) { q_probs_tmp[j] *= sc; }
                                }
                                q_ids_tmp[min_j]   = sfx_tok;
                                q_probs_tmp[min_j] = sfx_lam;
                            } else {
                                q_ids_tmp[0]   = sfx_tok;
                                q_probs_tmp[0] = 1.0F;
                                supp           = 1;
                            }
                        }
                        // Exact renormalization & descending sort so q_probs_tmp[0] == p_top1.
                        float z_mix = 0.0F;
                        for (int j = 0; j < supp; ++j) { z_mix += q_probs_tmp[j]; }
                        if (z_mix > 0.0F) {
                            const float inv_zm = 1.0F / z_mix;
                            for (int j = 0; j < supp; ++j) { q_probs_tmp[j] *= inv_zm; }
                        }
                        for (int a = 1; a < supp; ++a) {
                            const float kp = q_probs_tmp[a];
                            const int kid  = q_ids_tmp[a];
                            int b          = a - 1;
                            while (b >= 0 && (kp > q_probs_tmp[b] ||
                                              (kp == q_probs_tmp[b] && kid < q_ids_tmp[b]))) {
                                q_probs_tmp[b + 1] = q_probs_tmp[b];
                                q_ids_tmp[b + 1]   = q_ids_tmp[b];
                                --b;
                            }
                            q_probs_tmp[b + 1] = kp;
                            q_ids_tmp[b + 1]   = kid;
                        }
                    }

                    if (tree.q_ids != nullptr && tree.q_probs != nullptr && tree.q_top_k > 0) {
                        const long long q_off =
                            (static_cast<long long>(lane_index) * tree.max_nodes + best_u) *
                            tree.q_top_k;
                        const int q_lim = min(k, tree.q_top_k);
                        for (int j = 0; j < q_lim; ++j) {
                            tree.q_ids[q_off + j]   = (j < supp) ? q_ids_tmp[j] : -1;
                            tree.q_probs[q_off + j] = (j < supp) ? q_probs_tmp[j] : 0.0F;
                        }
                    }
                    if (best_u == 0 && draft_conf != nullptr) {
                        const float cur_c = draft_conf[lane_index * positions];
                        const float tag   = (sfx_ptr != nullptr && cur_c >= 2.0F && cur_c < 8.0F)
                                                ? (floorf(cur_c * 0.5F) * 2.0F)
                                                : 0.0F;
                        draft_conf[lane_index * positions] = uncooled_conf + tag;
                    }
                    const int rem                = cap_m - tree_n;
                    const float p_top1           = supp > 0 ? q_probs_tmp[0] : 1.0F;
                    const float sfx_chain_thresh = fmaxf(0.45F, 0.72F - 0.30F * node_sfx_post);
                    int want_b                   = 1;
                    if (p_top1 >= 0.72F || (on_sfx && p_top1 >= sfx_chain_thresh)) {
                        want_b = 1;
                    } else if (best_u == 0) {
                        if (cap_m >= 24) {
                            if (p_top1 < 0.25F)      { want_b = 5; }
                            else if (p_top1 < 0.40F) { want_b = 4; }
                            else if (p_top1 < 0.58F) { want_b = 3; }
                            else                     { want_b = 2; }
                        } else {
                            if (p_top1 < 0.35F)      { want_b = 3; }
                            else if (p_top1 < 0.65F) { want_b = 2; }
                            else                     { want_b = 1; }
                        }
                    } else if (p == 1) {
                        if (cap_m >= 24 && p_top1 < 0.35F) { want_b = 3; }
                        else if (p_top1 < 0.58F)           { want_b = 2; }
                        else                               { want_b = 1; }
                    } else if (p <= 4) {
                        want_b = (rem >= 6 && p_top1 < 0.48F) ? 2 : 1;
                    } else {
                        want_b = 1;
                    }
                    want_b = max(1, min(want_b, min(supp, rem)));
                    bool used[32];
                    for (int j = 0; j < supp; ++j) { used[j] = false; }
                    float q_rem = 0.0F;
                    for (int j = 0; j < supp; ++j) { q_rem += q_probs_tmp[j]; }
                    for (int m = 0; m < want_b && tree_n < cap_m; ++m) {
                        if (m > 0 && !(q_rem > 1e-7F)) { break; }
                        int pick_j = -1;
                        if (q_rem > 0.0F) {
                            const float u01 = sampling_uniform(
                                cfg.seed, base_frontier + p + 1, kDFlashSamplePurposeDraft,
                                static_cast<unsigned int>((best_u << 5) | m)) * q_rem;
                            float acc = 0.0F;
                            for (int j = 0; j < supp; ++j) {
                                if (used[j] || q_probs_tmp[j] <= 0.0F) { continue; }
                                if (pick_j < 0) { pick_j = j; }
                                acc += q_probs_tmp[j];
                                if (u01 < acc) {
                                    pick_j = j;
                                    break;
                                }
                            }
                        }
                        if (pick_j < 0) {
                            for (int j = 0; j < supp; ++j) {
                                if (!used[j]) {
                                    pick_j = j;
                                    break;
                                }
                            }
                        }
                        if (pick_j < 0) { break; }
                        used[pick_j]    = true;
                        q_rem           = fmaxf(0.0F, q_rem - q_probs_tmp[pick_j]);
                        const int tok_m = q_ids_tmp[pick_j];
                        int orig_s      = 0;
                        for (int j = 0; j < k; ++j) {
                            if (ids[wcol_off + j] == tok_m) {
                                orig_s = j;
                                break;
                            }
                        }
                        const int v = tree_n++;
                        t_tok[v]    = tok_m;
                        t_par[v]    = static_cast<std::int8_t>(best_u);
                        t_dep[v]    = static_cast<std::int8_t>(p + 1);
                        t_slot[v]   = static_cast<std::int8_t>(orig_s);
                        t_msk[v]    = static_cast<std::uint32_t>(t_msk[best_u] | ((v < 32) ? (std::uint32_t{1U} << static_cast<unsigned>(v)) : 0U));
                        t_score[v]  = t_score[best_u] + logf(fmaxf(q_probs_tmp[pick_j], 1e-7F));
                        t_sfx_on[v] = (on_sfx && tok_m == sfx_ptr[p]) ? 1 : 0;
                    }
                }
            }
            __syncwarp();
            tree_n = __shfl_sync(0xffffffffu, tree_n, 0);
        }

        if (lane < tree.max_nodes) {
            if (lane < tree_n) {
                tree.verify_ids[tree_off + lane]     = t_tok[lane];
                tree.parents[tree_off + lane]        = t_par[lane];
                tree.depths[tree_off + lane]         = t_dep[lane];
                tree.ancestor_masks[tree_off + lane] = t_msk[lane];
            } else {
                tree.verify_ids[tree_off + lane]     = 0;
                tree.parents[tree_off + lane]        = -1;
                tree.depths[tree_off + lane]         = 0;
                tree.ancestor_masks[tree_off + lane] = 1U;
            }
        }
        if (lane == 0) {
            bool branched = false;
            for (int i = 1; i < tree_n; ++i) {
                if (static_cast<int>(t_par[i]) != i - 1) {
                    branched = true;
                    break;
                }
            }
            if (tree.active != nullptr) { tree.active[lane_index] = branched ? 1 : 0; }
            if (tree.width_out != nullptr) { tree.width_out[lane_index] = tree_n; }
            if (tree.policy_extents != nullptr) {
                tree.policy_extents[lane_index] = max(1, tree_n - 1);
            }
            if (tree.policy_valid_cols != nullptr) {
                tree.policy_valid_cols[lane_index] = tree_n;
            }
            int cur = 0;
            for (int pos_i = 0; pos_i < positions; ++pos_i) {
                int nxt = -1;
                for (int v = cur + 1; v < tree_n; ++v) {
                    if (static_cast<int>(t_par[v]) == cur) {
                        nxt = v;
                        break;
                    }
                }
                if (nxt >= 0) {
                    drafts[lane_index * positions + pos_i] = t_tok[nxt];
                    cur                                    = nxt;
                } else {
                    drafts[lane_index * positions + pos_i] =
                        ids[(lane_index * positions + pos_i) * k];
                }
            }
        }
    } else if (warp == 0) {
        const bool has_sampling   = sampling != nullptr && frontiers != nullptr;
        const SamplingConfig cfg  = sampling != nullptr ? sampling[lane_index] : SamplingConfig{};
        const bool use_stochastic = has_sampling && cfg.temperature > 0.0F && draw_temp_scale > 0.0F;
        const int base_frontier   = frontiers != nullptr ? frontiers[lane_index] : 0;
        const float filter_scale  = (draw_temp_scale > 1.0F) ? draw_temp_scale : 1.0F;
        const float inv_filter_t  = (use_stochastic) ? (1.0F / (cfg.temperature * filter_scale)) : 0.0F;
        const float inv_draw_t    = (use_stochastic) ? (1.0F / (cfg.temperature * draw_temp_scale)) : 0.0F;
        const bool same_temp      = (draw_temp_scale >= 1.0F);
        const bool unit_temp      = (cfg.temperature == 1.0F) && (filter_scale == 1.0F);
        const float minp_floor    = (cfg.min_p > 0.0F) ? cfg.min_p : -1.0F;
        const bool top_p_active   = (cfg.top_p > 0.0F && cfg.top_p < 1.0F);
        int prev_slot             = 0;

        for (int position = 0; position < positions; ++position) {
            const int column         = lane_index * positions + position;
            const long long wcol_off = static_cast<long long>(column) * k;
            const int cand_id        = (lane < k) ? ids[wcol_off + lane] : -1;
            const float s_val =
                (lane < k)
                    ? smem_ws[(position * dflash2::kWalkMaxK + prev_slot) * dflash2::kWalkMaxK + lane]
                    : -CUDART_INF_F;
            scores[lane] = s_val;
            __syncwarp();

            if (!use_stochastic) {
                if (draft_conf != nullptr) {
                    const bool conf_valid = (lane < k) && isfinite(s_val) && (cand_id >= 0);
                    float best_conf_s     = conf_valid ? s_val : -CUDART_INF_F;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        best_conf_s =
                            fmaxf(best_conf_s, __shfl_xor_sync(0xffffffffu, best_conf_s, off));
                    }
                    const float conf_e =
                        (conf_valid && isfinite(best_conf_s))
                            ? ((s_val == best_conf_s) ? 1.0F : __expf(s_val - best_conf_s))
                            : 0.0F;
                    float conf_z = conf_e;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        conf_z += __shfl_xor_sync(0xffffffffu, conf_z, off);
                    }
                    if (lane == 0) {
                        draft_conf[column] = (conf_z > 0.0F) ? (1.0F / conf_z) : 0.0F;
                    }
                }
                int chosen_slot = 0;
                if (lane == 0) {
                    int best = 0;
                    for (int j = 1; j < k; ++j) {
                        if (scores[j] > scores[best]) { best = j; }
                    }
                    chosen_slot    = best;
                    drafts[column] = ids[wcol_off + best];
                    if (draft_chosen_prob != nullptr) { draft_chosen_prob[column] = 0.0F; }
                }
                prev_slot = __shfl_sync(0xffffffffu, chosen_slot, 0);
                if (lane < k && draft_dist_ids != nullptr && draft_dist_probs != nullptr) {
                    draft_dist_ids[wcol_off + lane]   = cand_id;
                    draft_dist_probs[wcol_off + lane] = 0.0F;
                }
            } else {
                const bool valid = (lane < k) && isfinite(s_val) && (cand_id >= 0);
                float best_s     = valid ? s_val : -CUDART_INF_F;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    best_s = fmaxf(best_s, __shfl_xor_sync(0xffffffffu, best_s, off));
                }
                const float ds       = valid ? (s_val - best_s) : 0.0F;
                const float e_unnorm = (valid && isfinite(best_s))
                                           ? ((s_val == best_s) ? 1.0F : __expf(ds))
                                           : 0.0F;
                if (draft_conf != nullptr) {
                    float conf_z = e_unnorm;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        conf_z += __shfl_xor_sync(0xffffffffu, conf_z, off);
                    }
                    if (lane == 0) {
                        draft_conf[column] = (conf_z > 0.0F) ? (1.0F / conf_z) : 0.0F;
                    }
                }
                if (!isfinite(best_s)) {
                    if (lane == 0) {
                        drafts[column] = ids[wcol_off];
                        if (draft_chosen_prob != nullptr) { draft_chosen_prob[column] = 0.0F; }
                    }
                    prev_slot = 0;
                    if (lane < k && draft_dist_ids != nullptr && draft_dist_probs != nullptr) {
                        draft_dist_ids[wcol_off + lane]   = cand_id;
                        draft_dist_probs[wcol_off + lane] = 0.0F;
                    }
                } else if (cfg.top_k == 1) {
                    const float e = (valid && s_val == best_s) ? 1.0F : 0.0F;
                    scores[lane]  = e;
                    __syncwarp();
                    int chosen = 0;
                    if (lane == 0) {
                        int best_id = INT_MAX;
                        for (int j = 0; j < k; ++j) {
                            if (scores[j] > 0.0F) {
                                const int id = ids[wcol_off + j];
                                if (id < best_id) {
                                    best_id = id;
                                    chosen  = j;
                                }
                            }
                        }
                        drafts[column] = ids[wcol_off + chosen];
                        if (draft_chosen_prob != nullptr) { draft_chosen_prob[column] = 1.0F; }
                    }
                    prev_slot = __shfl_sync(0xffffffffu, chosen, 0);
                    if (lane < k && draft_dist_ids != nullptr && draft_dist_probs != nullptr) {
                        draft_dist_ids[wcol_off + lane]   = cand_id;
                        draft_dist_probs[wcol_off + lane] = (lane == prev_slot) ? 1.0F : 0.0F;
                    }
                } else if (aligned_walk) {
                    // Reuse e_unnorm directly when T=1.0 & draw_temp_scale=1.0 (eliminates 2 redundant expf!).
                    const float w_tgt =
                        valid ? (unit_temp ? e_unnorm
                                           : ((s_val == best_s) ? 1.0F : __expf(ds * inv_filter_t)))
                              : 0.0F;
                    const float e_drw =
                        valid ? (same_temp ? w_tgt
                                           : ((s_val == best_s) ? 1.0F : __expf(ds * inv_draw_t)))
                              : 0.0F;
                    walk_wt[lane] = w_tgt;
                    walk_ed[lane] = e_drw;
                    // Warp-parallel stable rank sort matching dflash_walk_kernel insertion sort.
                    int my_rank       = 0;
                    int valid_cnt     = 0;
                    const int mv_self = valid ? 1 : 0;
                    for (int m = 0; m < k; ++m) {
                        const int mv   = __shfl_sync(0xffffffffu, mv_self, m);
                        const float ms = __shfl_sync(0xffffffffu, s_val, m);
                        const int mid  = __shfl_sync(0xffffffffu, cand_id, m);
                        if (mv) {
                            ++valid_cnt;
                            if (valid && (ms > s_val || (ms == s_val && mid < cand_id) ||
                                          (ms == s_val && mid == cand_id && m < lane))) {
                                ++my_rank;
                            }
                        }
                    }
                    if (valid) { sh_ord[my_rank] = lane; }
                    __syncwarp();
                    // Warp-parallel min_p / top_k / top_p prefix scan + ballot sampling (zero lane-0 serial loops!).
                    const int eff_k =
                        (cfg.top_k > 0 && cfg.top_k < valid_cnt) ? cfg.top_k : valid_cnt;
                    const int ord_r     = (lane < eff_k) ? sh_ord[lane] : 0;
                    const float wt_r    = (lane < eff_k) ? walk_wt[ord_r] : 0.0F;
                    const bool mp_fail  = (lane > 0) && (lane < eff_k) && (minp_floor >= 0.0F) &&
                                          (wt_r < minp_floor);
                    const unsigned mp_m = __ballot_sync(0xffffffffu, mp_fail);
                    const int mp_lim    = mp_m ? (__ffs(mp_m) - 1) : eff_k;
                    const float wt_mp   = (lane < mp_lim) ? wt_r : 0.0F;
                    float sum_minp      = wt_mp;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        sum_minp += __shfl_xor_sync(0xffffffffu, sum_minp, off);
                    }
                    float cum = wt_mp;
#pragma unroll
                    for (int off = 1; off < 32; off <<= 1) {
                        const float n = __shfl_up_sync(0xffffffffu, cum, off);
                        if (lane >= off) { cum += n; }
                    }
                    const float prev_cum = cum - wt_mp;
                    const float goal     = cfg.top_p * sum_minp;
                    const bool keep_r    = (lane < mp_lim) &&
                                           (lane == 0 || !top_p_active || prev_cum < goal);
                    const float ed_r = keep_r ? walk_ed[ord_r] : 0.0F;
                    float zt         = ed_r;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        zt += __shfl_xor_sync(0xffffffffu, zt, off);
                    }
                    float ecum = ed_r;
#pragma unroll
                    for (int off = 1; off < 32; off <<= 1) {
                        const float n = __shfl_up_sync(0xffffffffu, ecum, off);
                        if (lane >= off) { ecum += n; }
                    }
                    const float u = sampling_uniform(cfg.seed, base_frontier + position + 1,
                                                     kDFlashSamplePurposeDraft, 0u) *
                                    zt;
                    const unsigned hit_m = __ballot_sync(0xffffffffu, keep_r && ed_r > 0.0F && u < ecum);
                    const int win_r      = hit_m ? (__ffs(hit_m) - 1) : 0;
                    const int chosen_slot = __shfl_sync(0xffffffffu, ord_r, win_r);
                    const float qp_r      = (zt > 0.0F) ? (ed_r / zt)
                                                        : ((lane == 0) ? 1.0F : 0.0F);
                    if (lane < k) { walk_ed[lane] = 0.0F; }
                    __syncwarp();
                    if (keep_r) { walk_ed[ord_r] = qp_r; }
                    else if (zt <= 0.0F && lane == 0) { walk_ed[chosen_slot] = 1.0F; }
                    __syncwarp();
                    prev_slot = chosen_slot;
                    if (lane < k && draft_dist_ids != nullptr && draft_dist_probs != nullptr) {
                        draft_dist_ids[wcol_off + lane]   = cand_id;
                        draft_dist_probs[wcol_off + lane] = walk_ed[lane];
                    }
                    if (lane == 0) {
                        drafts[column] = ids[wcol_off + chosen_slot];
                        if (draft_chosen_prob != nullptr) {
                            draft_chosen_prob[column] =
                                (zt > 0.0F) ? walk_ed[chosen_slot] : 1.0F;
                        }
                    }
                } else {
                    const float inv_t = inv_draw_t;
                    const float e =
                        valid ? (same_temp && unit_temp
                                     ? e_unnorm
                                     : ((s_val == best_s) ? 1.0F : __expf(ds * inv_t)))
                              : 0.0F;
                    float zt = e;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        zt += __shfl_xor_sync(0xffffffffu, zt, off);
                    }
                    const float qp = (zt > 0.0F) ? (e / zt) : ((lane == 0) ? 1.0F : 0.0F);
                    if (lane < k && draft_dist_ids != nullptr && draft_dist_probs != nullptr) {
                        draft_dist_ids[wcol_off + lane]   = cand_id;
                        draft_dist_probs[wcol_off + lane] = qp;
                    }
                    float ecum = e;
#pragma unroll
                    for (int off = 1; off < 32; off <<= 1) {
                        const float n = __shfl_up_sync(0xffffffffu, ecum, off);
                        if (lane >= off) { ecum += n; }
                    }
                    const float u = sampling_uniform(cfg.seed, base_frontier + position + 1,
                                                     kDFlashSamplePurposeDraft, 0u) *
                                    zt;
                    const unsigned hit_m = __ballot_sync(0xffffffffu, e > 0.0F && u < ecum);
                    const int chosen     = hit_m ? (__ffs(hit_m) - 1) : 0;
                    prev_slot            = chosen;
                    if (lane == 0) {
                        drafts[column] = ids[wcol_off + chosen];
                        if (draft_chosen_prob != nullptr) {
                            draft_chosen_prob[column] = __shfl_sync(0xffffffffu, qp, chosen);
                        }
                    }
                }
            }
            __syncwarp();
        }
    }
    __threadfence();
    __syncthreads();
    pdl::trigger_dependents();
}


__device__ __forceinline__ int dflash_solo_policy_bin(float conf) {
    static constexpr float kEdges[8] = {0.30F, 0.50F, 0.70F, 0.80F, 0.90F, 0.95F, 0.98F, 0.995F};
    if (!isfinite(conf) || conf <= 0.0F) { return 0; }
    for (int b = 0; b < 8; ++b) {
        if (conf < kEdges[b]) { return b; }
    }
    return 8;
}

__global__ __launch_bounds__(1) void dflash_solo_policy_select_kernel(
    const ops::detail::DFlashSoloPolicyParams* __restrict__ d_policy,
    const float* __restrict__ d_conf, std::int32_t* __restrict__ d_proposal_extents,
    std::int32_t* __restrict__ d_target_valid_columns, std::int32_t* __restrict__ d_chosen_t) {
    if (blockIdx.x != 0 || threadIdx.x != 0) { return; }
    const ops::detail::DFlashSoloPolicyParams p = *d_policy;
    const int k_cap =
        p.orig_extent < 1 ? 1 : (p.orig_extent > p.k_max ? p.k_max : p.orig_extent);
    int max_t = k_cap + 1;
    if (max_t < 2) { max_t = 2; }
    if (max_t > 16) { max_t = 16; }

    double expected[17];
    expected[1]    = 1.0;
    double survive = 1.0;
    for (int t = 2; t <= max_t; ++t) {
        const float raw_c = (d_conf != nullptr) ? d_conf[t - 2] : 1.0F;
        const float c     = isfinite(raw_c) ? fminf(1.0F, fmaxf(0.0F, raw_c)) : 0.0F;
        const int b       = dflash_solo_policy_bin(c);
        const float rate  = fminf(1.0F, fmaxf(0.0F, (p.c_ok[b] + 4.0F * c) / (p.c_n[b] + 4.0F)));
        survive *= static_cast<double>(rate);
        expected[t] = expected[t - 1] + survive;
    }

    int chosen_a      = 0;
    double best_score = -1.0;
    for (int a = 0; a < p.num_arms; ++a) {
        const int ak = p.arm_k[a];
        if (a > 0 && ak > k_cap) { continue; }
        const int eff_k  = ak < k_cap ? (ak > 1 ? ak : 1) : k_cap;
        const int t_a    = (eff_k + 1) <= max_t ? (eff_k + 1) : max_t;
        const float cost = p.arm_cost_ms[a] > 0.0F ? p.arm_cost_ms[a] : 1.0F;
        const double sc  = expected[t_a] / static_cast<double>(cost);
        if (sc > best_score) {
            best_score = sc;
            chosen_a   = a;
        }
    }
    if (p.force_arm >= 0 && p.force_arm < p.num_arms &&
        (p.force_arm == 0 || p.arm_k[p.force_arm] <= k_cap)) {
        chosen_a = p.force_arm;
    }
    const int chosen_k =
        p.arm_k[chosen_a] < k_cap ? (p.arm_k[chosen_a] > 1 ? p.arm_k[chosen_a] : 1) : k_cap;
    *d_proposal_extents     = chosen_k;
    *d_target_valid_columns = chosen_k + 1;
    *d_chosen_t             = chosen_k + 1;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    for (int a = 0; a < p.num_arms; ++a) {
        if (p.cond_handles[a] != 0ULL) {
            cudaGraphSetConditional((cudaGraphConditionalHandle)p.cond_handles[a],
                                    (a == chosen_a) ? 1U : 0U);
        }
    }
#endif
}

} // namespace sinfer::ops
