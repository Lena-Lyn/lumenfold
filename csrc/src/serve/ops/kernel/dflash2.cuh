#pragma once

#include "core/pdl.cuh"
#include "ops/kernel/sampling_device.cuh"

#include <cuda_bf16.h>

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
    if (index >= static_cast<long long>(vectors) * columns) return;
    const int column  = static_cast<int>(index / vectors);
    const int channel = static_cast<int>(index % vectors) * 8;
    const int row     = column % width;
    const int group   = channel / (hidden / groups);
    const __nv_bfloat16* weights = dynamic + static_cast<long long>(column) * 4 * groups;
    const float current_dynamic  = __bfloat162float(weights[(stage * 2) * groups + group]);
    const float previous_dynamic = __bfloat162float(weights[(stage * 2 + 1) * groups + group]);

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
    const long long offset = static_cast<long long>(column) * hidden + channel;
    float x[8], current[8], value[8];
    load(input + offset, x);
    load(base + (stage * 2) * hidden + channel, current);
#pragma unroll
    for (int i = 0; i < 8; ++i) { value[i] = x[i] * (current[i] + current_dynamic); }
    if (row > 0) {
        float before[8], previous[8];
        load(input + offset - hidden, before);
        load(base + (stage * 2 + 1) * hidden + channel, previous);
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
    if (!is_last) { return; }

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
                                   float* __restrict__ draft_chosen_prob) {
    __shared__ float scores[32];
    __shared__ int previous;
    const int lane_index = static_cast<int>(blockIdx.x);
    const int warp       = static_cast<int>(threadIdx.x) >> 5;
    const int lane       = static_cast<int>(threadIdx.x) & 31;
    const auto clamp     = [vocab](int token) { return token < 0 ? 0 : (token >= vocab ? vocab - 1 : token); };
    if (threadIdx.x == 0) previous = anchors[lane_index];
    __syncthreads();
    const bool use_stochastic = sampling != nullptr && frontiers != nullptr &&
                                sampling[lane_index].temperature > 0.0F;
    const SamplingConfig cfg = sampling != nullptr ? sampling[lane_index] : SamplingConfig{};
    const int base_frontier  = frontiers != nullptr ? frontiers[lane_index] : 0;
    for (int position = 0; position < positions; ++position) {
        const int column         = lane_index * positions + position;
        const long long col_off  = static_cast<long long>(column) * k;
        if (warp < k) {
            const int before    = clamp(previous);
            const int candidate = clamp(ids[col_off + warp]);
            const __nv_bfloat16* left  = predecessor + static_cast<long long>(before) * dims;
            const __nv_bfloat16* mid   = hidden + static_cast<long long>(column) * dims;
            const __nv_bfloat16* right = successor + static_cast<long long>(candidate) * dims;
            float sum = 0.0F;
            if ((dims & 7) == 0) {
                const auto* l4 = reinterpret_cast<const uint4*>(left);
                const auto* m4 = reinterpret_cast<const uint4*>(mid);
                const auto* r4 = reinterpret_cast<const uint4*>(right);
                const int dvec = dims >> 3;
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
                        sum = fmaf(lf.x * mf.x, rf.x, sum);
                        sum = fmaf(lf.y * mf.y, rf.y, sum);
                    }
                }
            } else {
                for (int d = lane; d < dims; d += 32) {
                    sum += __bfloat162float(left[d]) * __bfloat162float(mid[d]) *
                           __bfloat162float(right[d]);
                }
            }
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) { sum += __shfl_xor_sync(0xffffffffu, sum, offset); }
            if (lane == 0) scores[warp] = values[col_off + warp] + sum;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            if (!use_stochastic) {
                int best = 0;
                for (int j = 1; j < k; ++j) {
                    if (scores[j] > scores[best]) best = j;
                }
                const int token = ids[col_off + best];
                drafts[column]  = token;
                previous        = token;
                if (draft_chosen_prob != nullptr) { draft_chosen_prob[column] = 0.0F; }
                if (draft_dist_ids != nullptr && draft_dist_probs != nullptr) {
                    for (int j = 0; j < k; ++j) {
                        draft_dist_ids[col_off + j]   = ids[col_off + j];
                        draft_dist_probs[col_off + j] = 0.0F;
                    }
                }
            } else {
                int ord[32];
                int valid = 0;
                for (int j = 0; j < k; ++j) {
                    const float s = scores[j];
                    const int id  = ids[col_off + j];
                    if (isfinite(s) && id >= 0) {
                        ord[valid++] = j;
                    }
                }
                if (valid == 0) {
                    const int token = ids[col_off];
                    drafts[column]  = token;
                    previous        = token;
                    if (draft_chosen_prob != nullptr) { draft_chosen_prob[column] = 0.0F; }
                    if (draft_dist_ids != nullptr && draft_dist_probs != nullptr) {
                        for (int j = 0; j < k; ++j) {
                            draft_dist_ids[col_off + j]   = ids[col_off + j];
                            draft_dist_probs[col_off + j] = 0.0F;
                        }
                    }
                } else {
                    for (int a = 1; a < valid; ++a) {
                        const int key_j = ord[a];
                        const float ks  = scores[key_j];
                        const int kid   = ids[col_off + key_j];
                        int b           = a - 1;
                        while (b >= 0) {
                            const float bs = scores[ord[b]];
                            const int bid  = ids[col_off + ord[b]];
                            if (ks > bs || (ks == bs && kid < bid)) {
                                ord[b + 1] = ord[b];
                                --b;
                            } else {
                                break;
                            }
                        }
                        ord[b + 1] = key_j;
                    }
                    const double max_s = static_cast<double>(scores[ord[0]]);
                    const double inv_t = 1.0 / static_cast<double>(cfg.temperature);
                    const int eff_k    = (cfg.top_k > 0 && cfg.top_k < valid) ? cfg.top_k : valid;
                    double unnorm[32];
                    double sum_minp = 0.0;
                    for (int r = 0; r < eff_k; ++r) {
                        const double e = exp((static_cast<double>(scores[ord[r]]) - max_s) * inv_t);
                        unnorm[r]      = e;
                        if (cfg.min_p <= 0.0F || e >= static_cast<double>(cfg.min_p) * unnorm[0]) {
                            sum_minp += e;
                        }
                    }
                    const double minp_floor =
                        (cfg.min_p > 0.0F) ? static_cast<double>(cfg.min_p) * unnorm[0] : -1.0;
                    const bool top_p_active = (cfg.top_p > 0.0F && cfg.top_p < 1.0F);
                    const double top_p_goal = static_cast<double>(cfg.top_p) * sum_minp;
                    double cum              = 0.0;
                    int support             = 0;
                    for (int r = 0; r < eff_k; ++r) {
                        if (minp_floor >= 0.0 && unnorm[r] < minp_floor) { break; }
                        cum += unnorm[r];
                        support = r + 1;
                        if (top_p_active && cum >= top_p_goal) { break; }
                    }
                    if (support < 1) { support = 1; }
                    double ssum = 0.0;
                    for (int r = 0; r < support; ++r) { ssum += unnorm[r]; }
                    const double inv_sum = ssum > 0.0 ? (1.0 / ssum) : 0.0;
                    float q_probs[32];
                    for (int j = 0; j < k; ++j) { q_probs[j] = 0.0F; }
                    for (int r = 0; r < support; ++r) {
                        q_probs[ord[r]] = static_cast<float>(unnorm[r] * inv_sum);
                    }
                    if (!(q_probs[ord[0]] > 0.0F)) { q_probs[ord[0]] = 1.0F; }
                    const float u =
                        sampling_uniform(cfg.seed, base_frontier + position + 1, kDFlashSamplePurposeDraft, 0u);
                    float acc  = 0.0F;
                    int chosen = ord[0];
                    for (int r = 0; r < support; ++r) {
                        const int cand = ord[r];
                        const float p  = q_probs[cand];
                        if (p > 0.0F) { chosen = cand; }
                        acc += p;
                        if (u < acc && p > 0.0F) {
                            chosen = cand;
                            break;
                        }
                    }
                    const int token = ids[col_off + chosen];
                    drafts[column]  = token;
                    previous        = token;
                    if (draft_chosen_prob != nullptr) { draft_chosen_prob[column] = q_probs[chosen]; }
                    if (draft_dist_ids != nullptr && draft_dist_probs != nullptr) {
                        for (int j = 0; j < k; ++j) {
                            draft_dist_ids[col_off + j]   = ids[col_off + j];
                            draft_dist_probs[col_off + j] = q_probs[j];
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

} // namespace sinfer::ops
