#pragma once

#include "core/pdl.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/kernel/sampling_device.cuh"
#include "ops/linear/w8/w8_rowsplit_storage.cuh"
#include "ops/linear/w8/w8_small_t_mma.cuh"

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
__global__ __launch_bounds__(256) void dflash_conv_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ input, const __nv_bfloat16* __restrict__ dynamic,
    const __nv_bfloat16* __restrict__ base, const __nv_bfloat16* __restrict__ norm_weight,
    float rms_eps, __nv_bfloat16* __restrict__ residual, __nv_bfloat16* __restrict__ norm_out,
    int hidden, int columns, int groups, int stage, int width) {
    const int tid          = static_cast<int>(threadIdx.x);
    const int lane         = tid & 31;
    const int warp         = tid >> 5;
    const int column       = static_cast<int>(blockIdx.x);
    const int vectors      = hidden >> 3;
    const int ch_per_group = hidden / groups;
    const int row          = column % width;

    __shared__ float warp_sums[8];
    __shared__ float inv_rms_sh;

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
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 rp = __bfloat1622float2(res_pairs[i]);
                sum_sq += rp.x * rp.x + rp.y * rp.y;
            }
        }
    }

    float wsum = sum_sq;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        wsum += __shfl_xor_sync(0xffffffffU, wsum, off);
    }
    if (lane == 0) { warp_sums[warp] = wsum; }
    __syncthreads();
    if (tid == 0) {
        float total = 0.0F;
#pragma unroll
        for (int w = 0; w < 8; ++w) { total += warp_sums[w]; }
        inv_rms_sh = rsqrtf(total / static_cast<float>(hidden) + rms_eps);
    }
    __syncthreads();

    if (column < columns) {
        const float inv_rms = inv_rms_sh;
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
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 rp = __bfloat1622float2(res_pairs[i]);
                const float2 np = __bfloat1622float2(nw_pairs[i]);
                out_pairs[i] =
                    __floats2bfloat162_rn(rp.x * inv_rms * np.x, rp.y * inv_rms * np.y);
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

__global__ void dflash_walk_kernel(const std::int32_t* __restrict__ anchors,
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
                                   bool aligned_walk              = true) {
    __shared__ float scores[32];
    __shared__ float walk_s[32];
    __shared__ int walk_ids[32];
    __shared__ float walk_wt[32];
    __shared__ float walk_ed[32];
    __shared__ float walk_zt;
    __shared__ float4 lm_lo[128];
    __shared__ float4 lm_hi[128];
    __shared__ int previous;
    const int lane_index = static_cast<int>(blockIdx.x);
    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const auto clamp     = [vocab](int token) { return token < 0 ? 0 : (token >= vocab ? vocab - 1 : token); };
    pdl::wait_for_dependencies();
    if (tid == 0) previous = anchors[lane_index];
    __syncthreads();
    const bool use_stochastic = sampling != nullptr && frontiers != nullptr &&
                                sampling[lane_index].temperature > 0.0F && draw_temp_scale > 0.0F;
    const SamplingConfig cfg = sampling != nullptr ? sampling[lane_index] : SamplingConfig{};
    const int base_frontier  = frontiers != nullptr ? frontiers[lane_index] : 0;
    const bool cache_lm      = (dims & 7) == 0 && dims <= 1024;
    const int dvec           = dims >> 3;
    for (int position = 0; position < positions; ++position) {
        const int column        = lane_index * positions + position;
        const long long col_off = static_cast<long long>(column) * k;
        const int before        = clamp(previous);
        const __nv_bfloat16* left = predecessor + static_cast<long long>(before) * dims;
        const __nv_bfloat16* mid  = hidden + static_cast<long long>(column) * dims;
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
                lm_lo[dv] = make_float4(p0.x * q0.x, p0.y * q0.y, p1.x * q1.x, p1.y * q1.y);
                lm_hi[dv] = make_float4(p2.x * q2.x, p2.y * q2.y, p3.x * q3.x, p3.y * q3.y);
            }
            __syncthreads();
        }
        if (warp < k) {
            const int candidate        = clamp(ids[col_off + warp]);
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
                    sum = fmaf(a0.x, r0.x, sum);
                    sum = fmaf(a0.y, r0.y, sum);
                    sum = fmaf(a0.z, r1.x, sum);
                    sum = fmaf(a0.w, r1.y, sum);
                    sum = fmaf(a1.x, r2.x, sum);
                    sum = fmaf(a1.y, r2.y, sum);
                    sum = fmaf(a1.z, r3.x, sum);
                    sum = fmaf(a1.w, r3.y, sum);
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
            if (lane == 0) scores[warp] = values[col_off + warp] + sum;
        }
        __syncthreads();
        if (warp == 0) {
            const int cand_id = (lane < k) ? ids[col_off + lane] : -1;
            const float s_val = (lane < k) ? scores[lane] : -CUDART_INF_F;
            if (draft_conf != nullptr) {
                // Export uncooled softmax confidence 1/Z over valid selector candidates before any
                // stochastic temperature scaling mutates `scores` (adapted from basalt candidate_pick, MIT).
                const bool conf_valid = (lane < k) && isfinite(s_val) && (cand_id >= 0);
                float best_conf_s     = conf_valid ? s_val : -CUDART_INF_F;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    best_conf_s = fmaxf(best_conf_s, __shfl_xor_sync(0xffffffffu, best_conf_s, off));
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
                if (lane == 0) {
                    int best = 0;
                    for (int j = 1; j < k; ++j) {
                        if (scores[j] > scores[best]) best = j;
                    }
                    const int token = ids[col_off + best];
                    drafts[column]  = token;
                    previous        = token;
                    if (draft_chosen_prob != nullptr) { draft_chosen_prob[column] = 0.0F; }
                }
                if (lane < k && draft_dist_ids != nullptr && draft_dist_probs != nullptr) {
                    draft_dist_ids[col_off + lane]   = cand_id;
                    draft_dist_probs[col_off + lane] = 0.0F;
                }
            } else {
                const bool valid = (lane < k) && isfinite(s_val) && (cand_id >= 0);
                float best_s     = valid ? s_val : -CUDART_INF_F;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    best_s = fmaxf(best_s, __shfl_xor_sync(0xffffffffu, best_s, off));
                }
                if (!isfinite(best_s)) {
                    if (lane == 0) {
                        const int token = ids[col_off];
                        drafts[column]  = token;
                        previous        = token;
                        if (draft_chosen_prob != nullptr) { draft_chosen_prob[column] = 0.0F; }
                    }
                    if (lane < k && draft_dist_ids != nullptr && draft_dist_probs != nullptr) {
                        draft_dist_ids[col_off + lane]   = cand_id;
                        draft_dist_probs[col_off + lane] = 0.0F;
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
                } else if (aligned_walk) {
                    // Target-aligned top_k / min_p / top_p truncation evaluated at target temperature
                    // so candidate support aligns with target verification even under cooled draws,
                    // followed by cooled-temperature normalization over the surviving support.
                    const float inv_target_t = 1.0F / cfg.temperature;
                    const float inv_draw_t   = 1.0F / (cfg.temperature * draw_temp_scale);
                    const float w_tgt =
                        valid ? ((s_val == best_s) ? 1.0F : expf((s_val - best_s) * inv_target_t))
                              : 0.0F;
                    const float e_drw =
                        valid ? ((s_val == best_s) ? 1.0F : expf((s_val - best_s) * inv_draw_t))
                              : 0.0F;
                    walk_s[lane]   = valid ? s_val : -CUDART_INF_F;
                    walk_ids[lane] = valid ? cand_id : -1;
                    walk_wt[lane]  = w_tgt;
                    walk_ed[lane]  = e_drw;
                    __syncwarp();
                    int chosen_slot = 0;
                    if (lane == 0) {
                        int ord[32];
                        int valid_cnt = 0;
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
                        bool kept[32];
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
                } else {
                    // Legacy untruncated cooled softmax across valid shortlist/selector candidates.
                    const float inv_t =
                        1.0F / (cfg.temperature * draw_temp_scale);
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
    if (ring_cap <= 0 || ring_cap > 1024) { return; }
    __shared__ std::int32_t s_ring[1024];
    __shared__ std::uint32_t s_cur;
    const int tid = static_cast<int>(threadIdx.x);
    for (int i = tid; i < 1024; i += 256) {
        s_ring[i] = (i < ring_cap) ? ring[i] : -1;
    }
    if (tid == 0) { s_cur = *cursor; }
    __syncthreads();

    const auto push_one = [&](std::int32_t tok) {
        if (tok < 0 || tok >= token_domain) { return; }
        if (((__ldg(&base_bits[tok >> 5]) >> (tok & 31)) & 1U) != 0U) { return; }
        bool found = false;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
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
    std::int32_t* __restrict__ ids_out, float* __restrict__ values_out) {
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
            ids_out[at]           = id >= 0 ? id : 0;
            values_out[at]        = id >= 0 ? score_of(keys[item]) : -CUDART_INF_F;
        }
    }
    __threadfence();
    __syncthreads();
    pdl::trigger_dependents();
}

} // namespace head_topk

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
