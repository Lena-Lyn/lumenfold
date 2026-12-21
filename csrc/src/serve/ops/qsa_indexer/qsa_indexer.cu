// QSA sparse indexer: pooled FP8 block keys (48 B/token) + compact Top-K selection.
#include "api/ops/qsa_indexer.h"

#include "core/device.h"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"
#include "ops/kernel/paged_kv_address.cuh"
#include "ops/qsa_indexer/qsa_topk.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace sinfer::ops {
namespace {

constexpr int kHeadDim  = 128; // the only registered indexer width
constexpr int kBlock    = 4;   // the only registered compress ratio
constexpr int kWarp     = 32;
constexpr int kPerLane  = kHeadDim / kWarp; // 4 values of the head per lane
constexpr int kWarps    = 4;
// Chunked score buffer budget for prefill: 64 MiB (`chunk_blocks <= 65536`) keeps up to
// `262K` tokens single-chunk (`0` carry merges) and halves multi-chunk merge rounds at `500K`–`1M`.
constexpr std::int64_t kSelectScoreChunkMaxBytes = 64LL << 20;
constexpr int kMaxScoreChunkBlocks               = 65536; // 16 partitions of PART=4096 blocks
constexpr int kMaxPrefillTileRows                = 1024;
constexpr int kThreads                           = kWarps * kWarp;

// Scoring: eight lanes share one block key, two 16-byte loads each, and a warp step covers
// the sixteen pooled keys of one page. Decode (`ScoreWarps=4, ScorePages=4`) uses 128 threads /
// 17.5 KiB SMEM for high split occupancy; prefill (`ScoreWarps=8, ScorePages=8`) doubles Q reuse
// per `smem_k` load and halves CTA barrier frequency.
constexpr int kScoreThreads   = 128;
constexpr int kScoreLanes     = 8;
constexpr int kScoreGroups    = kWarp / kScoreLanes;          // blocks per warp per unrolled step
constexpr int kScoreUnroll    = 4;
constexpr int kWarpBlocks     = kScoreGroups * kScoreUnroll;  // 16
constexpr int kScoreStep      = kScoreThreads / kWarp * kWarpBlocks; // 64
constexpr int kMinScoreSpan   = 4 * kScoreStep; // 256
constexpr int kGroupSize      = 32;
constexpr int kGroupsPerKey   = kHeadDim / kGroupSize; // 4
constexpr int kBlocksPerPage  = kPagedKVPageSize / kBlock; // 16
constexpr int kPooledBytesOffset      = kQsaIndexerPooledKeysPageOffset;      // 0
constexpr int kPooledScaleBytesOffset = kQsaIndexerPooledScalesPageOffset;    // 2048
constexpr int kPageTailFallbackOffset = kQsaIndexerPageTailFallbackOffset;    // 2176
constexpr int kTailRowElems           = qsa_indexer_tail_row_bf16_elems(kHeadDim); // 136 BF16 (272 B)
constexpr int kTailSlotBytes          = kTailRowElems * static_cast<int>(sizeof(__nv_bfloat16)); // 272 B
static_assert(kWarpBlocks * kBlock == kPagedKVPageSize, "a warp step reads one page's pooled keys");
static_assert(kPageTailFallbackOffset + (kBlock - 1) * kTailSlotBytes <=
                  kPagedKVPageSize * kQsaIndexerStorageHeadDim,
              "pooled FP8 keys, BF16 scales, and boundary tail fallback fit in 48 B/token");
static_assert((kPooledBytesOffset % 16) == 0 && (kPooledScaleBytesOffset % 16) == 0 &&
                  (kPageTailFallbackOffset % 16) == 0 && (kTailSlotBytes % 16) == 0,
              "16-byte aligned offsets within indexer page");

__device__ __forceinline__ std::int64_t indexer_page_base(const std::int32_t* block_table,
                                                          std::int32_t position) {
    const int cell = position % kPagedKVPageSize;
    return paged_kv_element_offset<kQsaIndexerStorageHeadDim, 1>(
        block_table, 0, position - cell, 0);
}

template <bool Pooled = true>
__device__ __forceinline__ std::int64_t indexer_offset(const std::int32_t* block_table,
                                                       std::int32_t position) {
    const int cell  = position % kPagedKVPageSize;
    const auto page = indexer_page_base(block_table, position);
    return page + kPooledBytesOffset + (cell / kBlock) * kHeadDim;
}

template <bool Pooled = true>
__device__ __forceinline__ std::int64_t indexer_scale_offset(const std::int32_t* block_table,
                                                             std::int32_t position) {
    const int cell  = position % kPagedKVPageSize;
    const auto page = indexer_page_base(block_table, position);
    return page + kPooledScaleBytesOffset +
           (cell / kBlock) * kGroupsPerKey * static_cast<int>(sizeof(__nv_bfloat16));
}

__device__ __forceinline__ void quantize_store_group32_fp8(
    int lane, const float (&v)[kPerLane], std::uint8_t* __restrict__ key_dst,
    __nv_bfloat16* __restrict__ scale_dst) {
    float amax = 0.0F;
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) { amax = fmaxf(amax, fabsf(v[i])); }
    amax = fmaxf(amax, __shfl_xor_sync(kFullWarpMask, amax, 4, 8));
    amax = fmaxf(amax, __shfl_xor_sync(kFullWarpMask, amax, 2, 8));
    amax = fmaxf(amax, __shfl_xor_sync(kFullWarpMask, amax, 1, 8));
    const __nv_bfloat16 scale_bf16 =
        amax > 0.0F ? __float2bfloat16(fmaxf(amax / 448.0F, 1.0e-30F)) : __float2bfloat16(1.0F);
    const float q_scale   = __bfloat162float(scale_bf16);
    const float inv_scale = 1.0F / q_scale;
    std::uint8_t qbytes[kPerLane];
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
        const float clamped = fminf(fmaxf(v[i] * inv_scale, -448.0F), 448.0F);
        const __nv_fp8_e4m3 q(clamped);
        qbytes[i] = q.__x;
    }
    std::uint32_t packed = 0;
    memcpy(&packed, qbytes, sizeof(packed));
    *reinterpret_cast<std::uint32_t*>(key_dst + lane * kPerLane) = packed;
    if ((lane & 7) == 0) { scale_dst[lane >> 3] = scale_bf16; }
}

__device__ __forceinline__ void rope_sincos(float position, int pair, int rotary_dim, float theta,
                                            float* sine, float* cosine) {
    const float frequency =
        powf(theta, -2.0F * static_cast<float>(pair) / static_cast<float>(rotary_dim));
    sincosf(position * frequency, sine, cosine);
}

__device__ __forceinline__ void rope_yarn_sincos(std::int32_t position, int pair,
                                                 const RopeYarn& yarn, float* sine, float* cosine) {
    constexpr double kInvTwoPi = 1.59154943091895336e-01;
    constexpr double kTwoPi    = 6.28318530717958648e+00;
    const double angle =
        static_cast<double>(position) * static_cast<double>(yarn.inv_frequency[pair]);
    const float reduced = static_cast<float>(angle - nearbyint(angle * kInvTwoPi) * kTwoPi);
    float s, c;
    sincosf(reduced, &s, &c);
    *sine   = s * yarn.attention_factor;
    *cosine = c * yarn.attention_factor;
}

__device__ __forceinline__ __nv_bfloat16* page_tail_slot_ptr(
    std::uint8_t* plane, const std::int32_t* block_table, std::int32_t position) {
    const auto page = indexer_page_base(block_table, position);
    const int slot  = position % kBlock;
    return reinterpret_cast<__nv_bfloat16*>(
        plane + page + kPageTailFallbackOffset + slot * kTailSlotBytes);
}

__device__ __forceinline__ __nv_bfloat16* ring_tail_slot_ptr(
    __nv_bfloat16* tail_plane, std::int32_t tail_stride, std::int64_t tail_slot_stride,
    std::int32_t slot, std::int32_t position) {
    const int ring = position & (kQsaIndexerTailRingTokens - 1);
    return tail_plane + static_cast<std::int64_t>(slot) * tail_slot_stride +
           static_cast<std::int64_t>(ring) * tail_stride;
}

// Fused append + tail kernel: one warp per new column writes trailing raw BF16 keys + MRoPE
// coordinates into `idx_tail` (or the page fallback slot) when needed, and if the column
// completed a 4-cell block, folds all 4 keys (using intra-batch `keys` or prior-step `idx_tail`)
// into a quantized FP8 pooled block key + group-32 BF16 scales.
// When `DoTail` and `DoFold` are separated for wide chunks with a ring tail buffer, the tail
// pass completes before any folding warp reads prior tail slots, preventing modular ring collisions.
template <bool DoTail, bool DoFold>
__global__ void qsa_append_fold_kernel(const __nv_bfloat16* __restrict__ keys,
                                       const std::int32_t* __restrict__ positions,
                                       const std::int32_t* __restrict__ table_rows,
                                       std::int32_t columns_per_row,
                                       const std::int32_t* __restrict__ valid_columns,
                                       const std::int32_t* __restrict__ block_tables,
                                       std::int32_t table_stride,
                                       const __nv_bfloat16* __restrict__ key_norm,
                                       std::uint8_t* __restrict__ plane,
                                       __nv_bfloat16* __restrict__ tail_plane,
                                       std::int32_t tail_stride, std::int64_t tail_slot_stride,
                                       int tokens, const std::int32_t* rope_positions,
                                       std::int64_t rope_axis_stride, int rope_axes,
                                       int rotary_dim, float theta, float eps,
                                       int height_pairs, int width_pairs, RopeYarn yarn,
                                       bool use_yarn) {
    const int warp  = static_cast<int>(threadIdx.x) / kWarp;
    const int lane  = static_cast<int>(threadIdx.x) % kWarp;
    const int token = static_cast<int>(blockIdx.x) * kWarps + warp;
    if (token >= tokens) { return; }
    const int row     = token / columns_per_row;
    const int col     = token - row * columns_per_row;
    const int seq_len = valid_columns != nullptr ? min(columns_per_row, max(0, valid_columns[row]))
                                                 : columns_per_row;
    if (col >= seq_len) { return; }
    const int position = positions[token];
    if (position < 0) { return; }

    const int d0                    = lane * kPerLane;
    const std::int32_t seq_slot     = table_rows[row];
    const std::int32_t* block_table = block_tables + static_cast<std::int64_t>(seq_slot) * table_stride;

    const int rem_in_block = (kBlock - 1) - (position % kBlock);
    const bool is_open_partial =
        (position % kBlock) < (kBlock - 1) && (col + rem_in_block >= seq_len);
    const bool write_ring =
        DoTail && tail_plane != nullptr &&
        !(seq_len > kQsaIndexerTailRingTokens && col < seq_len - kQsaIndexerTailRingTokens);
    const bool write_page = DoTail && is_open_partial;
    const bool do_fold    = DoFold && ((position + 1) % kBlock == 0);
    if (!write_ring && !write_page && !do_fold) { return; }

    const uint2 cur_k2 = *reinterpret_cast<const uint2*>(
        keys + static_cast<std::int64_t>(token) * kHeadDim + d0);
    if (write_ring || write_page) {
        int4 hdr{};
        if (lane == 0) {
            const std::int32_t rx = rope_positions[token];
            const std::int32_t ry = rope_axes == 3 ? rope_positions[token + rope_axis_stride] : rx;
            const std::int32_t rz = rope_axes == 3 ? rope_positions[token + 2 * rope_axis_stride] : rx;
            hdr = int4{rx, ry, rz, position + 1};
        }
        if (write_ring) {
            __nv_bfloat16* dst = ring_tail_slot_ptr(tail_plane, tail_stride, tail_slot_stride,
                                                    seq_slot, position);
            *reinterpret_cast<uint2*>(dst + d0) = cur_k2;
            if (lane == 0) { *reinterpret_cast<int4*>(dst + kHeadDim) = hdr; }
        }
        if (write_page) {
            __nv_bfloat16* dst = page_tail_slot_ptr(plane, block_table, position);
            *reinterpret_cast<uint2*>(dst + d0) = cur_k2;
            if (lane == 0) { *reinterpret_cast<int4*>(dst + kHeadDim) = hdr; }
        }
    }
    if (!do_fold) { return; }

    const int first = position - (kBlock - 1);
    float value[kPerLane];
    {
        const auto* b2  = reinterpret_cast<const __nv_bfloat162*>(&cur_k2);
        const float2 f0 = __bfloat1622float2(b2[0]);
        const float2 f1 = __bfloat1622float2(b2[1]);
        value[0] = f0.x;
        value[1] = f0.y;
        value[2] = f1.x;
        value[3] = f1.y;
    }
    int4 first_axes{first, first, first, first};

    for (int c = 0; c < kBlock - 1; ++c) {
        const int cell_pos        = first + c;
        const int delta           = (kBlock - 1) - c;
        const int src_col         = col - delta;
        const __nv_bfloat16* cell = nullptr;
        if (src_col >= 0 && positions[token - delta] == cell_pos) {
            const int src_tok = token - delta;
            cell              = keys + static_cast<std::int64_t>(src_tok) * kHeadDim + d0;
            if (c == 0) {
                const std::int32_t rx = rope_positions[src_tok];
                first_axes = int4{
                    rx, rope_axes == 3 ? rope_positions[src_tok + rope_axis_stride] : rx,
                    rope_axes == 3 ? rope_positions[src_tok + 2 * rope_axis_stride] : rx, cell_pos};
            }
        } else {
            const __nv_bfloat16* slot_ptr = page_tail_slot_ptr(plane, block_table, cell_pos);
            int4 meta{};
            if (tail_plane != nullptr) {
                const __nv_bfloat16* ring_ptr =
                    ring_tail_slot_ptr(tail_plane, tail_stride, tail_slot_stride, seq_slot, cell_pos);
                meta = *reinterpret_cast<const int4*>(ring_ptr + kHeadDim);
                if (meta.w == cell_pos + 1) { slot_ptr = ring_ptr; }
            }
            if (c == 0) {
                first_axes = (slot_ptr == page_tail_slot_ptr(plane, block_table, cell_pos))
                                 ? *reinterpret_cast<const int4*>(slot_ptr + kHeadDim)
                                 : meta;
            }
            cell = slot_ptr + d0;
        }
        const uint2 u   = *reinterpret_cast<const uint2*>(cell);
        const auto* b2  = reinterpret_cast<const __nv_bfloat162*>(&u);
        const float2 f0 = __bfloat1622float2(b2[0]);
        const float2 f1 = __bfloat1622float2(b2[1]);
        value[0] += f0.x;
        value[1] += f0.y;
        value[2] += f1.x;
        value[3] += f1.y;
    }

    float square = 0.0F;
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
        value[i] /= static_cast<float>(kBlock);
        square += value[i] * value[i];
    }
    square            = warp_reduce_sum(square);
    square            = __shfl_sync(0xFFFFFFFFU, square, 0);
    const float scale = rsqrtf(square / static_cast<float>(kHeadDim) + eps);
    const uint2 gain2 = *reinterpret_cast<const uint2*>(key_norm + d0);
    const auto* gb2   = reinterpret_cast<const __nv_bfloat162*>(&gain2);
    const float2 g0   = __bfloat1622float2(gb2[0]);
    const float2 g1   = __bfloat1622float2(gb2[1]);
    value[0] *= scale * g0.x;
    value[1] *= scale * g0.y;
    value[2] *= scale * g1.x;
    value[3] *= scale * g1.y;

    const int half = rotary_dim / 2;
    float partner[kPerLane];
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
        const int d      = d0 + i;
        const int mate   = d < half ? d + half : d - half;
        float mate_value = 0.0F;
#pragma unroll
        for (int j = 0; j < kPerLane; ++j) {
            const float candidate = __shfl_sync(kFullWarpMask, value[j], mate / kPerLane);
            if (mate % kPerLane == j) { mate_value = candidate; }
        }
        partner[i] = mate_value;
    }
    const std::int32_t axes_arr[3] = {first_axes.x, first_axes.y, first_axes.z};
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
        const int d = d0 + i;
        if (d >= rotary_dim) { continue; }
        const int pair = d < half ? d : d - half;
        float sin_a, cos_a;
        const int axis = pair % 3 == 1 && pair < 3 * height_pairs ? 1
                       : pair % 3 == 2 && pair < 3 * width_pairs  ? 2
                                                                  : 0;
        if (use_yarn) {
            rope_yarn_sincos(axes_arr[axis], pair, yarn, &sin_a, &cos_a);
        } else {
            rope_sincos(static_cast<float>(axes_arr[axis]), pair, rotary_dim, theta, &sin_a, &cos_a);
        }
        value[i] = d < half ? value[i] * cos_a - partner[i] * sin_a
                            : value[i] * cos_a + partner[i] * sin_a;
    }
    std::uint8_t* block_dst = plane + indexer_offset<true>(block_table, first);
    auto* block_scale_dst =
        reinterpret_cast<__nv_bfloat16*>(plane + indexer_scale_offset<true>(block_table, first));
    quantize_store_group32_fp8(lane, value, block_dst, block_scale_dst);
}

// Control kernel behind LUMENFOLD_QSA_SELECT=bisect.
template <int Heads>
__global__ void qsa_select_kernel(const __nv_bfloat16* __restrict__ q,
                                  const std::int32_t* __restrict__ positions,
                                  const std::int32_t* __restrict__ table_rows,
                                  std::int32_t columns_per_row, std::int32_t row_offset,
                                  const std::int32_t* __restrict__ block_tables,
                                  std::int32_t table_stride,
                                  const std::uint8_t* __restrict__ plane,
                                  std::uint32_t* __restrict__ mask, int words, int budget_blocks,
                                  float* __restrict__ scores, int score_stride) {
    const int row      = static_cast<int>(blockIdx.x);
    const int position = positions[row];
    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid / kWarp;
    const int lane     = tid % kWarp;
    const int d0       = lane * kPerLane;
    const std::int32_t* block_table =
        block_tables +
        static_cast<std::int64_t>(table_rows[(row_offset + row) / columns_per_row]) * table_stride;
    std::uint32_t* row_mask = mask + static_cast<std::int64_t>(row) * words;

    const int visible = position + 1;
    const int scored  = visible / kBlock;
    const int touched = (visible + kBlock - 1) / kBlock;

    for (int w = tid; w < words; w += kThreads) { row_mask[w] = 0U; }
    __syncthreads();
    for (int b = scored + tid; b < touched; b += kThreads) {
        atomicOr(&row_mask[b >> 5], 1U << (b & 31));
    }
    if (scored <= budget_blocks) {
        for (int b = tid; b < scored; b += kThreads) {
            atomicOr(&row_mask[b >> 5], 1U << (b & 31));
        }
        return;
    }

    float qv[Heads][kPerLane];
#pragma unroll
    for (int h = 0; h < Heads; ++h) {
        const __nv_bfloat16* src =
            q + (static_cast<std::int64_t>(row) * Heads + h) * kHeadDim + d0;
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) { qv[h][i] = __bfloat162float(src[i]); }
    }

    float* row_scores = scores + static_cast<std::int64_t>(row) * score_stride;
    const int group   = lane >> 3;
    for (int b = warp; b < scored; b += kWarps) {
        const std::uint8_t* k = plane + indexer_offset<true>(block_table, b * kBlock) + d0;
        const auto* k_scales = reinterpret_cast<const __nv_bfloat16*>(
            plane + indexer_scale_offset<true>(block_table, b * kBlock));
        const float s              = __bfloat162float(k_scales[group]);
        const std::uint32_t packed = *reinterpret_cast<const std::uint32_t*>(k);
        std::uint8_t bytes[kPerLane];
        memcpy(bytes, &packed, sizeof(bytes));
        float kv[kPerLane];
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) {
            __nv_fp8_e4m3 fq;
            fq.__x = bytes[i];
            kv[i]  = static_cast<float>(fq) * s;
        }
        float total = 0.0F;
#pragma unroll
        for (int h = 0; h < Heads; ++h) {
            float dot = 0.0F;
#pragma unroll
            for (int i = 0; i < kPerLane; ++i) { dot += qv[h][i] * kv[i]; }
            dot = warp_reduce_sum(dot);
            total += fmaxf(dot, 0.0F);
        }
        if (lane == 0) { row_scores[b] = total; }
    }
    __syncthreads();

    __shared__ unsigned threshold;
    __shared__ int reduce[kWarps];
    if (tid == 0) { threshold = 0U; }
    __syncthreads();
    for (int bit = 31; bit >= 0; --bit) {
        const unsigned candidate = threshold | (1U << bit);
        int local                = 0;
        for (int b = tid; b < scored; b += kThreads) {
            if (__float_as_uint(row_scores[b]) >= candidate) { ++local; }
        }
        local = static_cast<int>(warp_reduce_sum(static_cast<float>(local)));
        if (lane == 0) { reduce[warp] = local; }
        __syncthreads();
        if (tid == 0) {
            int total = 0;
            for (int w = 0; w < kWarps; ++w) { total += reduce[w]; }
            if (total >= budget_blocks) { threshold = candidate; }
        }
        __syncthreads();
    }

    __shared__ int ties_left;
    if (tid == 0) { ties_left = budget_blocks; }
    __syncthreads();
    for (int b = tid; b < scored; b += kThreads) {
        const unsigned bits = __float_as_uint(row_scores[b]);
        if (bits > threshold) {
            atomicSub(&ties_left, 1);
            atomicOr(&row_mask[b >> 5], 1U << (b & 31));
        }
    }
    __syncthreads();
    for (int b = tid; b < scored; b += kThreads) {
        if (__float_as_uint(row_scores[b]) != threshold) { continue; }
        if (atomicSub(&ties_left, 1) > 0) { atomicOr(&row_mask[b >> 5], 1U << (b & 31)); }
    }
}

__device__ __forceinline__ void qsa_cta_row_range(int block_y, int row_count,
                                                  std::int32_t columns_per_row,
                                                  std::int32_t row_offset, int first_seq,
                                                  int seq_stride_groups, int max_q_tile,
                                                  int& r_begin, int& r_end) {
    if (seq_stride_groups == 0) {
        r_begin = block_y * max_q_tile;
        r_end   = min(row_count, r_begin + max_q_tile);
    } else {
        const int local_seq = block_y / seq_stride_groups;
        const int local_grp = block_y % seq_stride_groups;
        const std::int64_t seq_start =
            static_cast<std::int64_t>(first_seq + local_seq) * columns_per_row +
            static_cast<std::int64_t>(local_grp) * max_q_tile - row_offset;
        const std::int64_t seq_end_all =
            static_cast<std::int64_t>(first_seq + local_seq + 1) * columns_per_row - row_offset;
        const std::int64_t r0 = seq_start > 0 ? seq_start : 0;
        const std::int64_t r1 =
            seq_end_all < (seq_start + max_q_tile) ? seq_end_all : (seq_start + max_q_tile);
        r_begin               = static_cast<int>(r0);
        r_end                 = static_cast<int>(r1 < row_count ? r1 : static_cast<std::int64_t>(row_count));
    }
}

// Fused indexer query RMSNorm + RoPE (1D / 3D MRoPE / YaRN), reading contiguous or strided
// `[tokens, 3]` positions directly and writing in-place or out-of-place across all Heads per CTA.
template <int Heads>
__global__ void __launch_bounds__(Heads * kWarp)
    qsa_query_norm_rope_kernel(const __nv_bfloat16* in, const __nv_bfloat16* __restrict__ gain,
                               const std::int32_t* __restrict__ rope_positions,
                               std::int64_t rope_axis_stride, int rope_axes, int rotary_dim,
                               float theta, float eps, int height_pairs, int width_pairs,
                               RopeYarn yarn, bool use_yarn, __nv_bfloat16* out) {
    const int tok  = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int head = tid / kWarp;
    const int lane = tid % kWarp;
    const int d0   = lane * kPerLane;
    const int half = rotary_dim / 2;

    const std::int64_t row_off = (static_cast<std::int64_t>(tok) * Heads + head) * kHeadDim;
    const uint2 raw            = *reinterpret_cast<const uint2*>(in + row_off + d0);
    const uint2 gn_raw         = *reinterpret_cast<const uint2*>(gain + d0);

    const auto* vb2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 vf0 = __bfloat1622float2(vb2[0]);
    const float2 vf1 = __bfloat1622float2(vb2[1]);
    float sq         = vf0.x * vf0.x + vf0.y * vf0.y + vf1.x * vf1.x + vf1.y * vf1.y;
    sq               = warp_reduce_sum(sq);
    sq               = __shfl_sync(kFullWarpMask, sq, 0);
    const float inv  = rsqrtf(sq / static_cast<float>(kHeadDim) + eps);

    const auto* gb2  = reinterpret_cast<const __nv_bfloat162*>(&gn_raw);
    const float2 g0  = __bfloat1622float2(gb2[0]);
    const float2 g1  = __bfloat1622float2(gb2[1]);
    const float2 nb0 = __bfloat1622float2(__floats2bfloat162_rn(vf0.x * inv * g0.x,
                                                                 vf0.y * inv * g0.y));
    const float2 nb1 = __bfloat1622float2(__floats2bfloat162_rn(vf1.x * inv * g1.x,
                                                                 vf1.y * inv * g1.y));
    float value[kPerLane] = {nb0.x, nb0.y, nb1.x, nb1.y};

    __shared__ float s_cos[kHeadDim / 2];
    __shared__ float s_sin[kHeadDim / 2];
    if (tid < half) {
        const int pair = tid;
        int axis       = 0;
        if (rope_axes == 3) {
            const int hp = use_yarn ? yarn.height_pairs : height_pairs;
            const int wp = use_yarn ? yarn.width_pairs : width_pairs;
            if (hp >= 0) {
                axis = (pair % 3 == 1 && pair / 3 < hp) ? 1
                     : (pair % 3 == 2 && pair / 3 < wp) ? 2 : 0;
            } else {
                axis = pair % 3;
            }
        }
        const std::int32_t pos =
            rope_positions[tok + static_cast<std::int64_t>(axis) * rope_axis_stride];
        if (use_yarn) {
            rope_yarn_sincos(pos, pair, yarn, &s_sin[pair], &s_cos[pair]);
        } else {
            const double freq  = pow(static_cast<double>(theta),
                                     -2.0 * static_cast<double>(pair) /
                                         static_cast<double>(rotary_dim));
            const double angle = static_cast<double>(pos) * freq;
            double sv = 0.0, cv = 1.0;
            sincos(angle, &sv, &cv);
            s_sin[pair] = static_cast<float>(sv);
            s_cos[pair] = static_cast<float>(cv);
        }
    }
    __syncthreads();

    float out_v[kPerLane];
    if ((half & 3) == 0) {
        const int mate_lane = (d0 < half ? d0 + half : d0 - half) >> 2;
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) {
            const float partner_v = __shfl_sync(kFullWarpMask, value[i], mate_lane);
            const int d           = d0 + i;
            if (d < rotary_dim) {
                const int pair = d < half ? d : d - half;
                const float c  = s_cos[pair];
                const float sn = s_sin[pair];
                out_v[i]       = d < half ? (value[i] * c - partner_v * sn)
                                          : (value[i] * c + partner_v * sn);
            } else {
                out_v[i] = value[i];
            }
        }
    } else {
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) {
            const int d     = d0 + i;
            const int mate  = d < half ? d + half : d - half;
            float partner_v = 0.0F;
#pragma unroll
            for (int j = 0; j < kPerLane; ++j) {
                const float cand = __shfl_sync(kFullWarpMask, value[j], mate / kPerLane);
                if (mate % kPerLane == j) { partner_v = cand; }
            }
            if (d < rotary_dim) {
                const int pair = d < half ? d : d - half;
                const float c  = s_cos[pair];
                const float sn = s_sin[pair];
                out_v[i]       = d < half ? (value[i] * c - partner_v * sn)
                                          : (value[i] * c + partner_v * sn);
            } else {
                out_v[i] = value[i];
            }
        }
    }

    const __nv_bfloat162 out2[2] = {__floats2bfloat162_rn(out_v[0], out_v[1]),
                                    __floats2bfloat162_rn(out_v[2], out_v[3])};
    uint2 packed;
    memcpy(&packed, out2, sizeof(packed));
    *reinterpret_cast<uint2*>(out + row_off + d0) = packed;
}

__device__ __forceinline__ float qsa_load_bf16x4(const __nv_bfloat16* ptr, float (&dst)[4]) {
    const uint32_t raw_a = *reinterpret_cast<const uint32_t*>(ptr);
    const uint32_t raw_b = *reinterpret_cast<const uint32_t*>(ptr + 2);
    const float2 fa      = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_a));
    const float2 fb      = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_b));
    dst[0]               = fa.x;
    dst[1]               = fa.y;
    dst[2]               = fb.x;
    dst[3]               = fb.y;
    return fmaxf(fmaxf(fabsf(fa.x), fabsf(fa.y)), fmaxf(fabsf(fb.x), fabsf(fb.y)));
}

__device__ __forceinline__ unsigned qsa_quant_fp8x4(const float (&v)[4], float scale_up) {
    const std::uint16_t b01 = static_cast<std::uint16_t>(__nv_cvt_float2_to_fp8x2(
        make_float2(v[0] * scale_up, v[1] * scale_up), __NV_SATFINITE, __NV_E4M3));
    const std::uint16_t b23 = static_cast<std::uint16_t>(__nv_cvt_float2_to_fp8x2(
        make_float2(v[2] * scale_up, v[3] * scale_up), __NV_SATFINITE, __NV_E4M3));
    return static_cast<unsigned>(b01) | (static_cast<unsigned>(b23) << 16);
}

// Single-pass Tensor Core block scorer over [block_begin, block_end).
// Uses double-buffered cp.async into swizzled shared memory + either exact `m16n8k16` FP16 MMA
// (`UseFp8Mma = false`, default for exact `< 1e-5` Top-K parity) or optional single-pass SM120 FP8
// `m16n8k32.f32.e4m3.e4m3.f32` (`UseFp8Mma = true` via `LUMENFOLD_QSA_FP8_MMA=1`), with optional
// exact lower-bound candidate filtering (`FilterMode`) and GPU-predicated overflow fallback skipping.
template <int Heads, int ScoreWarps = 4, int ScorePages = 4, int QTilesPerWarp = 1,
          bool FilterMode = false, bool UseFp8Mma = false>
__global__ void __launch_bounds__(ScoreWarps * kWarp)
    qsa_score_kernel(const __nv_bfloat16* __restrict__ q,
                     const std::int32_t* __restrict__ positions,
                     const std::int32_t* __restrict__ table_rows, std::int32_t columns_per_row,
                     std::int32_t row_offset, int first_seq, int seq_stride_groups,
                     const std::int32_t* __restrict__ block_tables, std::int32_t table_stride,
                     const std::uint8_t* __restrict__ plane, int row_count, int budget_blocks,
                     int span, float* __restrict__ scores, int score_stride,
                     int block_begin, int block_end,
                     const std::uint32_t* __restrict__ tile_tau       = nullptr,
                     const std::int32_t* __restrict__ tile_tau_max_id = nullptr,
                     std::uint32_t* __restrict__ cand_keys            = nullptr,
                     std::int32_t* __restrict__ cand_ids              = nullptr,
                     std::int32_t* __restrict__ cand_counts           = nullptr,
                     std::int32_t cand_cap                            = 0,
                     std::int32_t* __restrict__ overflow_tile_rows    = nullptr,
                     std::int32_t* __restrict__ any_overflow          = nullptr) {
    if constexpr (!FilterMode) {
        if (any_overflow != nullptr && *any_overflow == 0) { return; }
    }
    constexpr int kStepBlocks      = ScorePages * kBlocksPerPage;
    constexpr int kMaxQTile        = (ScoreWarps * 16 * QTilesPerWarp) / Heads;
    static_assert(ScoreWarps == 4 || ScoreWarps == 8);
    static_assert(ScorePages == 2 || ScorePages == 4 || ScorePages == 8);
    static_assert(QTilesPerWarp == 1 ||
                  (QTilesPerWarp == 2 && ScoreWarps == 8 && Heads == 4));
    int r_begin = 0, r_end = 0;
    qsa_cta_row_range(static_cast<int>(blockIdx.y), row_count, columns_per_row, row_offset,
                      first_seq, seq_stride_groups, kMaxQTile, r_begin, r_end);
    if (r_begin >= r_end) { return; }

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid / kWarp;
    const int lane     = tid % kWarp;
    const int cta_rows = r_end - r_begin;

    int local_max = 0;
    for (int off = tid; off < cta_rows; off += ScoreWarps * kWarp) {
        const int r = r_begin + off;
        if constexpr (!FilterMode) {
            if (overflow_tile_rows != nullptr && overflow_tile_rows[r] == 0) { continue; }
        }
        const int pos = positions[r];
        if (pos < 0) { continue; }
        const int scored_r = (pos + 1) / kBlock;
        if (scored_r > budget_blocks) { local_max = max(local_max, scored_r); }
    }
    for (int mask = 16; mask > 0; mask >>= 1) {
        local_max = max(local_max, __shfl_xor_sync(kFullWarpMask, local_max, mask));
    }
    __shared__ int s_warp_max[ScoreWarps];
    if (lane == 0) { s_warp_max[warp] = local_max; }
    __syncthreads();
    if (warp == 0) {
        int wv = (lane < ScoreWarps) ? s_warp_max[lane] : 0;
        for (int mask = 4; mask > 0; mask >>= 1) {
            wv = max(wv, __shfl_xor_sync(kFullWarpMask, wv, mask));
        }
        if (lane == 0) { s_warp_max[0] = wv; }
    }
    __syncthreads();
    const int max_scored = s_warp_max[0];
    const int begin      = block_begin + static_cast<int>(blockIdx.x) * span;
    const int upper      = min(max_scored, block_end);
    if (max_scored <= budget_blocks || begin >= upper) { return; }
    const int end = min(begin + span, upper);
    const std::int32_t* block_table =
        block_tables +
        static_cast<std::int64_t>(table_rows[(row_offset + r_begin) / columns_per_row]) *
            table_stride;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
    const int group  = lane / kScoreLanes;
    const int member = lane % kScoreLanes;
    constexpr int kScoreDims = kHeadDim / kScoreLanes;
    for (int r = r_begin; r < r_end; ++r) {
        if constexpr (!FilterMode) {
            if (overflow_tile_rows != nullptr && overflow_tile_rows[r] == 0) { continue; }
        }
        const int pos      = positions[r];
        const int scored_r = pos >= 0 ? (pos + 1) / kBlock : 0;
        if (scored_r <= budget_blocks || begin >= min(scored_r, block_end)) { continue; }
        const int r_end_blk          = min(end, scored_r);
        const std::uint32_t tau_r    = FilterMode ? tile_tau[r] : 0U;
        const std::int32_t tau_id_r  = FilterMode ? tile_tau_max_id[r] : -1;
        float qv[Heads][kScoreDims];
#pragma unroll
        for (int h = 0; h < Heads; ++h) {
            const __nv_bfloat16* src =
                q + (static_cast<std::int64_t>(r) * Heads + h) * kHeadDim + member * 8;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const uint4 packed = *reinterpret_cast<const uint4*>(src + half * (kHeadDim / 2));
                const auto* pairs  = reinterpret_cast<const __nv_bfloat162*>(&packed);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 v              = __bfloat1622float2(pairs[i]);
                    qv[h][half * 8 + 2 * i]     = v.x;
                    qv[h][half * 8 + 2 * i + 1] = v.y;
                }
            }
        }
        float* row_scores = scores + static_cast<std::int64_t>(r) * score_stride;
        for (int first = begin + warp * kWarpBlocks; first < r_end_blk; first += ScoreWarps * kWarpBlocks) {
            const std::uint8_t* page_keys =
                plane + indexer_offset<true>(block_table, first * kBlock) + member * 8;
            const auto* page_scales = reinterpret_cast<const uint2*>(
                plane + indexer_scale_offset<true>(block_table, first * kBlock));
            for (int u = 0; u < kScoreUnroll; ++u) {
                const int slot = u * kScoreGroups + group;
                const int blk  = first + slot;
                if (blk >= r_end_blk) { continue; }
                const uint2 k0_v  = *reinterpret_cast<const uint2*>(page_keys + slot * kHeadDim);
                const uint2 k1_v  = *reinterpret_cast<const uint2*>(page_keys + slot * kHeadDim + kHeadDim / 2);
                const uint2 sc_v  = page_scales[slot];
                const auto* sc2   = reinterpret_cast<const __nv_bfloat162*>(&sc_v);
                const float2 s_lo = __bfloat1622float2(sc2[0]);
                const float2 s_hi = __bfloat1622float2(sc2[1]);
                const float half_s[2] = {member < 4 ? s_lo.x : s_lo.y, member < 4 ? s_hi.x : s_hi.y};
                float kv[kScoreDims];
                const uint2 halves[2] = {k0_v, k1_v};
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    std::uint8_t bytes[8];
                    memcpy(bytes, &halves[half], 8);
                    const float sc = half_s[half];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        __nv_fp8_e4m3 fq;
                        fq.__x           = bytes[i];
                        kv[half * 8 + i] = static_cast<float>(fq) * sc;
                    }
                }
                float total = 0.0F;
#pragma unroll
                for (int h = 0; h < Heads; ++h) {
                    float dot = 0.0F;
#pragma unroll
                    for (int i = 0; i < kScoreDims; ++i) { dot += qv[h][i] * kv[i]; }
                    dot = warp_sum<kScoreLanes>(dot);
                    total += fmaxf(dot, 0.0F);
                }
                if (member == 0) {
                    if constexpr (FilterMode) {
                        const std::uint32_t k = qsa_detail::ordered_score_key(total);
                        if ((k > tau_r) || (k == tau_r && blk < tau_id_r)) {
                            const int slot = atomicAdd(&cand_counts[r], 1);
                            if (slot < cand_cap) {
                                const std::int64_t idx = static_cast<std::int64_t>(r) * cand_cap + slot;
                                cand_keys[idx]         = k;
                                cand_ids[idx]          = blk;
                            } else {
                                atomicOr(&overflow_tile_rows[r], 1);
                                atomicOr(any_overflow, 1);
                            }
                        }
                    } else {
                        row_scores[blk - block_begin] = total;
                    }
                }
            }
        }
    }
#else
    const int cta_m        = cta_rows * Heads;
    const int m_tiles_pow2 = cta_m <= 16 ? 1 : (cta_m <= 32 ? 2 : (cta_m <= 64 ? 4 : 8));
    const int warps_per_mt = (QTilesPerWarp > 1) ? 1 : (ScoreWarps / m_tiles_pow2);
    const int my_mt_base   = (QTilesPerWarp > 1) ? warp : (warp / warps_per_mt);
    const int my_page_sub  = (QTilesPerWarp > 1) ? 0 : (warp % warps_per_mt);
    const int gid          = lane >> 2;
    const int lid          = lane & 3;
    constexpr int kKSteps  = UseFp8Mma ? kGroupsPerKey : (kHeadDim / 16);

    unsigned a_q[QTilesPerWarp][kKSteps][4];
    float q_down0[QTilesPerWarp];
    float q_down1[QTilesPerWarp];

#pragma unroll
    for (int qt = 0; qt < QTilesPerWarp; ++qt) {
        const int mt    = my_mt_base + qt * ScoreWarps;
        const int m0    = mt * 16 + gid;
        const int m1    = m0 + 8;
        const int lr0   = m0 / Heads;
        const int head0 = m0 - lr0 * Heads;
        const int lr1   = m1 / Heads;
        const int head1 = m1 - lr1 * Heads;
        const bool v0   = lr0 < cta_rows;
        const bool v1   = lr1 < cta_rows;

        const __nv_bfloat16* rq0 =
            v0 ? (q + (static_cast<std::int64_t>(r_begin + lr0) * Heads + head0) * kHeadDim)
               : nullptr;
        const __nv_bfloat16* rq1 =
            v1 ? (q + (static_cast<std::int64_t>(r_begin + lr1) * Heads + head1) * kHeadDim)
               : nullptr;

        if constexpr (UseFp8Mma) {
            float f0_lo[kGroupsPerKey][4];
            float f0_hi[kGroupsPerKey][4];
            float f1_lo[kGroupsPerKey][4];
            float f1_hi[kGroupsPerKey][4];
            float amax0 = 0.0F;
            float amax1 = 0.0F;
#pragma unroll
            for (int g = 0; g < kGroupsPerKey; ++g) {
                if (v0) {
                    const __nv_bfloat16* g0 = rq0 + g * kGroupSize + 4 * lid;
                    amax0 = fmaxf(amax0,
                                  fmaxf(qsa_load_bf16x4(g0, f0_lo[g]),
                                        qsa_load_bf16x4(g0 + 16, f0_hi[g])));
                } else {
                    for (int i = 0; i < 4; ++i) { f0_lo[g][i] = f0_hi[g][i] = 0.0F; }
                }
                if (v1) {
                    const __nv_bfloat16* g1 = rq1 + g * kGroupSize + 4 * lid;
                    amax1 = fmaxf(amax1,
                                  fmaxf(qsa_load_bf16x4(g1, f1_lo[g]),
                                        qsa_load_bf16x4(g1 + 16, f1_hi[g])));
                } else {
                    for (int i = 0; i < 4; ++i) { f1_lo[g][i] = f1_hi[g][i] = 0.0F; }
                }
            }
            amax0 = fmaxf(amax0, __shfl_xor_sync(kFullWarpMask, amax0, 1, 4));
            amax0 = fmaxf(amax0, __shfl_xor_sync(kFullWarpMask, amax0, 2, 4));
            amax1 = fmaxf(amax1, __shfl_xor_sync(kFullWarpMask, amax1, 1, 4));
            amax1 = fmaxf(amax1, __shfl_xor_sync(kFullWarpMask, amax1, 2, 4));

            float qup0 = 0.0F, qdn0 = 0.0F;
            if (amax0 > 0.0F) {
                int e0 = 0;
                frexpf(amax0, &e0);
                qup0 = ldexpf(1.0F, 8 - e0);
                qdn0 = ldexpf(1.0F, e0 - 8);
            }
            float qup1 = 0.0F, qdn1 = 0.0F;
            if (amax1 > 0.0F) {
                int e1 = 0;
                frexpf(amax1, &e1);
                qup1 = ldexpf(1.0F, 8 - e1);
                qdn1 = ldexpf(1.0F, e1 - 8);
            }
            q_down0[qt] = qdn0;
            q_down1[qt] = qdn1;
#pragma unroll
            for (int g = 0; g < kGroupsPerKey; ++g) {
                a_q[qt][g][0] = qsa_quant_fp8x4(f0_lo[g], qup0);
                a_q[qt][g][1] = qsa_quant_fp8x4(f1_lo[g], qup1);
                a_q[qt][g][2] = qsa_quant_fp8x4(f0_hi[g], qup0);
                a_q[qt][g][3] = qsa_quant_fp8x4(f1_hi[g], qup1);
            }
        } else {
            float f0[kKSteps][4];
            float f1[kKSteps][4];
            float amax0 = 0.0F;
            float amax1 = 0.0F;
#pragma unroll
            for (int ks = 0; ks < kKSteps; ++ks) {
                if (v0) {
                    const uint32_t raw_a = *reinterpret_cast<const uint32_t*>(rq0 + ks * 16 + 2 * lid);
                    const uint32_t raw_b =
                        *reinterpret_cast<const uint32_t*>(rq0 + ks * 16 + 8 + 2 * lid);
                    const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_a));
                    const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_b));
                    f0[ks][0] = fa.x; f0[ks][1] = fa.y;
                    f0[ks][2] = fb.x; f0[ks][3] = fb.y;
                    amax0     = fmaxf(amax0, fmaxf(fmaxf(fabsf(fa.x), fabsf(fa.y)),
                                                   fmaxf(fabsf(fb.x), fabsf(fb.y))));
                } else {
                    f0[ks][0] = f0[ks][1] = f0[ks][2] = f0[ks][3] = 0.0F;
                }
                if (v1) {
                    const uint32_t raw_a = *reinterpret_cast<const uint32_t*>(rq1 + ks * 16 + 2 * lid);
                    const uint32_t raw_b =
                        *reinterpret_cast<const uint32_t*>(rq1 + ks * 16 + 8 + 2 * lid);
                    const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_a));
                    const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_b));
                    f1[ks][0] = fa.x; f1[ks][1] = fa.y;
                    f1[ks][2] = fb.x; f1[ks][3] = fb.y;
                    amax1     = fmaxf(amax1, fmaxf(fmaxf(fabsf(fa.x), fabsf(fa.y)),
                                                   fmaxf(fabsf(fb.x), fabsf(fb.y))));
                } else {
                    f1[ks][0] = f1[ks][1] = f1[ks][2] = f1[ks][3] = 0.0F;
                }
            }
            amax0 = fmaxf(amax0, __shfl_xor_sync(kFullWarpMask, amax0, 1, 4));
            amax0 = fmaxf(amax0, __shfl_xor_sync(kFullWarpMask, amax0, 2, 4));
            amax1 = fmaxf(amax1, __shfl_xor_sync(kFullWarpMask, amax1, 1, 4));
            amax1 = fmaxf(amax1, __shfl_xor_sync(kFullWarpMask, amax1, 2, 4));

            float qup0 = 0.0F, qdn0 = 0.0F;
            if (amax0 > 0.0F) {
                int e0 = 0;
                frexpf(amax0, &e0);
                qup0 = ldexpf(1.0F, 8 - e0);
                qdn0 = ldexpf(1.0F, e0 - 8);
            }
            float qup1 = 0.0F, qdn1 = 0.0F;
            if (amax1 > 0.0F) {
                int e1 = 0;
                frexpf(amax1, &e1);
                qup1 = ldexpf(1.0F, 8 - e1);
                qdn1 = ldexpf(1.0F, e1 - 8);
            }
            q_down0[qt] = qdn0;
            q_down1[qt] = qdn1;

#pragma unroll
            for (int ks = 0; ks < kKSteps; ++ks) {
                const __half2 h0a = __floats2half2_rn(f0[ks][0] * qup0, f0[ks][1] * qup0);
                const __half2 h1a = __floats2half2_rn(f1[ks][0] * qup1, f1[ks][1] * qup1);
                const __half2 h0b = __floats2half2_rn(f0[ks][2] * qup0, f0[ks][3] * qup0);
                const __half2 h1b = __floats2half2_rn(f1[ks][2] * qup1, f1[ks][3] * qup1);
                a_q[qt][ks][0]    = *reinterpret_cast<const unsigned*>(&h0a);
                a_q[qt][ks][1]    = *reinterpret_cast<const unsigned*>(&h1a);
                a_q[qt][ks][2]    = *reinterpret_cast<const unsigned*>(&h0b);
                a_q[qt][ks][3]    = *reinterpret_cast<const unsigned*>(&h1b);
            }
        }
    }

    __shared__ __align__(16) std::uint8_t smem_k[2][ScorePages * kBlocksPerPage * kHeadDim];
    __shared__ __align__(16) std::uint16_t smem_s[2][ScorePages * kBlocksPerPage * kGroupsPerKey];
    __shared__ int s_r_upper[kMaxQTile];
    __shared__ std::uint32_t s_tau[kMaxQTile];
    __shared__ std::int32_t s_tau_max_id[kMaxQTile];

    if (tid < kMaxQTile) {
        int ru                  = 0;
        std::uint32_t r_tau     = 0U;
        std::int32_t r_tau_id   = -1;
        if (tid < cta_rows) {
            const bool skip_r =
                !FilterMode && overflow_tile_rows != nullptr && overflow_tile_rows[r_begin + tid] == 0;
            const int pos         = positions[r_begin + tid];
            const int full_scored = pos >= 0 ? (pos + 1) / kBlock : 0;
            if (!skip_r && full_scored > budget_blocks) { ru = min(full_scored, block_end); }
            if constexpr (FilterMode) {
                r_tau    = tile_tau[r_begin + tid];
                r_tau_id = tile_tau_max_id[r_begin + tid];
            }
        }
        s_r_upper[tid]    = ru;
        s_tau[tid]        = r_tau;
        s_tau_max_id[tid] = r_tau_id;
    }

    const auto issue_cp_async = [&](int buf, int s_base) {
        constexpr int kPageChunk = ScoreWarps / 4; // 1 for 128 threads, 2 for 256 threads
        const int p_chunk_off    = tid >> 7;
        const int t128           = tid & 127;
        const int key_l          = t128 >> 3;
        const int c16            = t128 & 7;
#pragma unroll
        for (int p = p_chunk_off; p < ScorePages; p += kPageChunk) {
            const int page_blk0 = s_base + p * kBlocksPerPage;
            if (page_blk0 < end) {
                const std::int32_t phys = __ldg(block_table + (page_blk0 >> 4));
                const std::uint8_t* page_ptr =
                    plane +
                    static_cast<std::int64_t>(phys) * kPagedKVPageSize * kQsaIndexerStorageHeadDim;
                const int blk = page_blk0 + key_l;
                std::uint8_t* dst_k =
                    &smem_k[buf][p * kBlocksPerPage * kHeadDim + key_l * kHeadDim +
                                 ((c16 ^ (key_l & 7)) << 4)];
                const std::uint8_t* src_k =
                    page_ptr + kPooledBytesOffset + key_l * kHeadDim + c16 * 16;
                cp_async_zfill<16, Cache::cg>(dst_k,
                                              blk < end ? src_k : page_ptr + kPooledBytesOffset,
                                              blk < end ? 16 : 0);
            }
        }
        if (tid < ScorePages * 8) {
            const int p_sc      = tid >> 3;
            const int c_sc      = tid & 7;
            const int page_blk0 = s_base + p_sc * kBlocksPerPage;
            if (page_blk0 < end) {
                const std::int32_t phys = __ldg(block_table + (page_blk0 >> 4));
                const std::uint8_t* page_ptr =
                    plane +
                    static_cast<std::int64_t>(phys) * kPagedKVPageSize * kQsaIndexerStorageHeadDim;
                const int blk_sc = page_blk0 + 2 * c_sc;
                auto* dst_s = reinterpret_cast<__nv_bfloat16*>(
                    &smem_s[buf][p_sc * kBlocksPerPage * kGroupsPerKey + c_sc * 8]);
                const std::uint8_t* src_s = page_ptr + kPooledScaleBytesOffset + c_sc * 16;
                cp_async_zfill<16, Cache::cg>(
                    dst_s, blk_sc < end ? src_s : page_ptr + kPooledScaleBytesOffset,
                    blk_sc < end ? 16 : 0);
            }
        }
    };

    issue_cp_async(0, begin);
    cp_commit();
    cp_wait<0>();
    __syncthreads();

    const auto emit_filter_row4 = [&](bool valid_group, int lr, int b0, float v0, int b1, float v1,
                                      int b2, float v2, int b3, float v3) {
        const bool in_row          = valid_group && (lr < cta_rows);
        const int ru               = in_row ? s_r_upper[lr] : 0;
        const std::uint32_t tau_r  = in_row ? s_tau[lr] : 0U;
        const std::int32_t tau_idr = in_row ? s_tau_max_id[lr] : -1;
        const bool p0              = in_row && (b0 >= block_begin && b0 < ru);
        const bool p1              = in_row && (b1 >= block_begin && b1 < ru);
        const bool p2              = in_row && (b2 >= block_begin && b2 < ru);
        const bool p3              = in_row && (b3 >= block_begin && b3 < ru);
        const std::uint32_t k0     = p0 ? qsa_detail::ordered_score_key(v0) : 0U;
        const std::uint32_t k1     = p1 ? qsa_detail::ordered_score_key(v1) : 0U;
        const std::uint32_t k2     = p2 ? qsa_detail::ordered_score_key(v2) : 0U;
        const std::uint32_t k3     = p3 ? qsa_detail::ordered_score_key(v3) : 0U;
        const bool kp0             = p0 && ((k0 > tau_r) || (k0 == tau_r && b0 < tau_idr));
        const bool kp1             = p1 && ((k1 > tau_r) || (k1 == tau_r && b1 < tau_idr));
        const bool kp2             = p2 && ((k2 > tau_r) || (k2 == tau_r && b2 < tau_idr));
        const bool kp3             = p3 && ((k3 > tau_r) || (k3 == tau_r && b3 < tau_idr));
        const int my_cnt          = (kp0 ? 1 : 0) + (kp1 ? 1 : 0) + (kp2 ? 1 : 0) + (kp3 ? 1 : 0);

        int incl     = my_cnt;
        const int u1 = __shfl_up_sync(kFullWarpMask, incl, 1, 4);
        if (lid >= 1) { incl += u1; }
        const int u2 = __shfl_up_sync(kFullWarpMask, incl, 2, 4);
        if (lid >= 2) { incl += u2; }
        const int excl        = incl - my_cnt;
        const int group_total = __shfl_sync(kFullWarpMask, incl, 3, 4);

        const int tile_row = r_begin + lr;
        int base_slot      = 0;
        if (valid_group && group_total > 0 && lid == 0) {
            base_slot = atomicAdd(&cand_counts[tile_row], group_total);
            if (base_slot + group_total > cand_cap) {
                atomicOr(&overflow_tile_rows[tile_row], 1);
                atomicOr(any_overflow, 1);
            }
        }
        base_slot = __shfl_sync(kFullWarpMask, base_slot, 0, 4);
        if (valid_group && my_cnt > 0) {
            const std::int64_t row_base = static_cast<std::int64_t>(tile_row) * cand_cap;
            int cur                     = base_slot + excl;
            const auto push = [&](bool keep, std::uint32_t k, int b) {
                if (keep) {
                    if (cur < cand_cap) {
                        cand_keys[row_base + cur] = k;
                        cand_ids[row_base + cur]  = b;
                    }
                    ++cur;
                }
            };
            push(kp0, k0, b0);
            push(kp1, k1, b1);
            push(kp2, k2, b2);
            push(kp3, k3, b3);
        }
    };
    const auto write_score_pair = [&](int lr, int b0, float v0, float v1) {
        if (lr >= cta_rows) { return; }
        const int r_upper = s_r_upper[lr];
        if (b0 < block_begin || b0 >= r_upper) { return; }
        float* r_scores = scores + static_cast<std::int64_t>(r_begin + lr) * score_stride;
        float* dst      = r_scores + (b0 - block_begin);
        if (b0 + 1 < r_upper) {
            if ((reinterpret_cast<std::uintptr_t>(dst) & 7U) == 0U) {
                *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
            } else {
                dst[0] = v0;
                dst[1] = v1;
            }
        } else {
            dst[0] = v0;
        }
    };

    int iter = 0;
    for (int step_base = begin; step_base < end; step_base += kStepBlocks, ++iter) {
        const int buf       = iter & 1;
        const int next_base = step_base + kStepBlocks;
        if (next_base < end) {
            issue_cp_async(buf ^ 1, next_base);
            cp_commit();
        }

        for (int p = my_page_sub; p < ScorePages; p += warps_per_mt) {
            const int page_blk0 = step_base + p * kBlocksPerPage;
            if (page_blk0 >= end) { break; }

            const std::uint8_t* k_tile = &smem_k[buf][p * kBlocksPerPage * kHeadDim];
            const auto* s_tile = reinterpret_cast<const __nv_bfloat16*>(
                &smem_s[buf][p * kBlocksPerPage * kGroupsPerKey]);

            float dot0[QTilesPerWarp][4];
            float dot1[QTilesPerWarp][4];
#pragma unroll
            for (int qt = 0; qt < QTilesPerWarp; ++qt) {
                dot0[qt][0] = dot0[qt][1] = dot0[qt][2] = dot0[qt][3] = 0.0F;
                dot1[qt][0] = dot1[qt][1] = dot1[qt][2] = dot1[qt][3] = 0.0F;
            }
            float kdn0_ev = 1.0F, kdn0_od = 1.0F, kdn1_ev = 1.0F, kdn1_od = 1.0F;
            const int kr0 = gid;
            const int kr1 = 8 + gid;

            if constexpr (UseFp8Mma) {
                const uint2 ks0_ev_raw = *reinterpret_cast<const uint2*>(&s_tile[(2 * lid) * 4]);
                const uint2 ks0_od_raw =
                    *reinterpret_cast<const uint2*>(&s_tile[(2 * lid + 1) * 4]);
                const uint2 ks1_ev_raw =
                    *reinterpret_cast<const uint2*>(&s_tile[(8 + 2 * lid) * 4]);
                const uint2 ks1_od_raw =
                    *reinterpret_cast<const uint2*>(&s_tile[(8 + 2 * lid + 1) * 4]);
                const auto unpack_scales = [](uint2 raw, float (&out)[kGroupsPerKey]) {
                    const auto* p2  = reinterpret_cast<const __nv_bfloat162*>(&raw);
                    const float2 lo = __bfloat1622float2(p2[0]);
                    const float2 hi = __bfloat1622float2(p2[1]);
                    out[0]          = lo.x;
                    out[1]          = lo.y;
                    out[2]          = hi.x;
                    out[3]          = hi.y;
                };
                float k_sc0_ev[kGroupsPerKey], k_sc0_od[kGroupsPerKey];
                float k_sc1_ev[kGroupsPerKey], k_sc1_od[kGroupsPerKey];
                unpack_scales(ks0_ev_raw, k_sc0_ev);
                unpack_scales(ks0_od_raw, k_sc0_od);
                unpack_scales(ks1_ev_raw, k_sc1_ev);
                unpack_scales(ks1_od_raw, k_sc1_od);

                const std::uint8_t* kp0 = k_tile + kr0 * kHeadDim + 4 * lid;
                const std::uint8_t* kp1 = k_tile + kr1 * kHeadDim + 4 * lid;
#pragma unroll
                for (int g = 0; g < kGroupsPerKey; ++g) {
                    const int o0_0     = (((2 * g) ^ (kr0 & 7)) << 4);
                    const int o0_1     = (((2 * g + 1) ^ (kr0 & 7)) << 4);
                    const int o1_0     = (((2 * g) ^ (kr1 & 7)) << 4);
                    const int o1_1     = (((2 * g + 1) ^ (kr1 & 7)) << 4);
                    const unsigned b00 = *reinterpret_cast<const unsigned*>(kp0 + o0_0);
                    const unsigned b01 = *reinterpret_cast<const unsigned*>(kp0 + o0_1);
                    const unsigned b10 = *reinterpret_cast<const unsigned*>(kp1 + o1_0);
                    const unsigned b11 = *reinterpret_cast<const unsigned*>(kp1 + o1_1);
                    const float k0e    = k_sc0_ev[g];
                    const float k0o    = k_sc0_od[g];
                    const float k1e    = k_sc1_ev[g];
                    const float k1o    = k_sc1_od[g];
#pragma unroll
                    for (int qt = 0; qt < QTilesPerWarp; ++qt) {
                        float t0[4] = {0.0F, 0.0F, 0.0F, 0.0F};
                        float t1[4] = {0.0F, 0.0F, 0.0F, 0.0F};
                        mma_fp8_e4m3(t0[0], t0[1], t0[2], t0[3], a_q[qt][g][0], a_q[qt][g][1],
                                     a_q[qt][g][2], a_q[qt][g][3], b00, b01);
                        mma_fp8_e4m3(t1[0], t1[1], t1[2], t1[3], a_q[qt][g][0], a_q[qt][g][1],
                                     a_q[qt][g][2], a_q[qt][g][3], b10, b11);
                        dot0[qt][0] = fmaf(t0[0], k0e, dot0[qt][0]);
                        dot0[qt][1] = fmaf(t0[1], k0o, dot0[qt][1]);
                        dot0[qt][2] = fmaf(t0[2], k0e, dot0[qt][2]);
                        dot0[qt][3] = fmaf(t0[3], k0o, dot0[qt][3]);
                        dot1[qt][0] = fmaf(t1[0], k1e, dot1[qt][0]);
                        dot1[qt][1] = fmaf(t1[1], k1o, dot1[qt][1]);
                        dot1[qt][2] = fmaf(t1[2], k1e, dot1[qt][2]);
                        dot1[qt][3] = fmaf(t1[3], k1o, dot1[qt][3]);
                    }
                }
            } else {
                const uint2 sc0_raw = *reinterpret_cast<const uint2*>(&s_tile[gid * 4]);
                const uint2 sc1_raw = *reinterpret_cast<const uint2*>(&s_tile[(8 + gid) * 4]);
                const auto* s0p     = reinterpret_cast<const __nv_bfloat162*>(&sc0_raw);
                const auto* s1p     = reinterpret_cast<const __nv_bfloat162*>(&sc1_raw);
                const float2 f0_lo  = __bfloat1622float2(s0p[0]);
                const float2 f0_hi  = __bfloat1622float2(s0p[1]);
                const float2 f1_lo  = __bfloat1622float2(s1p[0]);
                const float2 f1_hi  = __bfloat1622float2(s1p[1]);
                const float max_s0  = fmaxf(fmaxf(fabsf(f0_lo.x), fabsf(f0_lo.y)),
                                            fmaxf(fabsf(f0_hi.x), fabsf(f0_hi.y)));
                const float max_s1  = fmaxf(fmaxf(fabsf(f1_lo.x), fabsf(f1_lo.y)),
                                            fmaxf(fabsf(f1_hi.x), fabsf(f1_hi.y)));
                float kup0 = 0.0F, kdn0 = 0.0F;
                if (max_s0 > 0.0F) {
                    int es0 = 0;
                    frexpf(max_s0, &es0);
                    kup0 = ldexpf(1.0F, 5 - es0);
                    kdn0 = ldexpf(1.0F, es0 - 5);
                }
                float kup1 = 0.0F, kdn1 = 0.0F;
                if (max_s1 > 0.0F) {
                    int es1 = 0;
                    frexpf(max_s1, &es1);
                    kup1 = ldexpf(1.0F, 5 - es1);
                    kdn1 = ldexpf(1.0F, es1 - 5);
                }
                const __half2 sc0_lo = __floats2half2_rn(f0_lo.x * kup0, f0_lo.y * kup0);
                const __half2 sc0_hi = __floats2half2_rn(f0_hi.x * kup0, f0_hi.y * kup0);
                const __half2 sc1_lo = __floats2half2_rn(f1_lo.x * kup1, f1_lo.y * kup1);
                const __half2 sc1_hi = __floats2half2_rn(f1_hi.x * kup1, f1_hi.y * kup1);
                const __half2 sc0[4] = {__low2half2(sc0_lo), __high2half2(sc0_lo),
                                        __low2half2(sc0_hi), __high2half2(sc0_hi)};
                const __half2 sc1[4] = {__low2half2(sc1_lo), __high2half2(sc1_lo),
                                        __low2half2(sc1_hi), __high2half2(sc1_hi)};
                kdn0_ev = __shfl_sync(kFullWarpMask, kdn0, (2 * lid) * 4);
                kdn0_od = __shfl_sync(kFullWarpMask, kdn0, (2 * lid + 1) * 4);
                kdn1_ev = __shfl_sync(kFullWarpMask, kdn1, (2 * lid) * 4);
                kdn1_od = __shfl_sync(kFullWarpMask, kdn1, (2 * lid + 1) * 4);

                const std::uint8_t* kp0 = k_tile + kr0 * kHeadDim + 2 * lid;
                const std::uint8_t* kp1 = k_tile + kr1 * kHeadDim + 2 * lid;
#pragma unroll
                for (int g = 0; g < kGroupsPerKey; ++g) {
                    const __half2 s0g = sc0[g];
                    const __half2 s1g = sc1[g];
#pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const int ks = 2 * g + sub;
                        const int o0 = (ks ^ (kr0 & 7)) << 4;
                        const int o1 = (ks ^ (kr1 & 7)) << 4;
                        const std::uint16_t raw0a =
                            *reinterpret_cast<const std::uint16_t*>(kp0 + o0);
                        const std::uint16_t raw0b =
                            *reinterpret_cast<const std::uint16_t*>(kp0 + o0 + 8);
                        const std::uint16_t raw1a =
                            *reinterpret_cast<const std::uint16_t*>(kp1 + o1);
                        const std::uint16_t raw1b =
                            *reinterpret_cast<const std::uint16_t*>(kp1 + o1 + 8);
                        const __half2_raw h0a = __nv_cvt_fp8x2_to_halfraw2(
                            static_cast<__nv_fp8x2_storage_t>(raw0a), __NV_E4M3);
                        const __half2_raw h0b = __nv_cvt_fp8x2_to_halfraw2(
                            static_cast<__nv_fp8x2_storage_t>(raw0b), __NV_E4M3);
                        const __half2_raw h1a = __nv_cvt_fp8x2_to_halfraw2(
                            static_cast<__nv_fp8x2_storage_t>(raw1a), __NV_E4M3);
                        const __half2_raw h1b = __nv_cvt_fp8x2_to_halfraw2(
                            static_cast<__nv_fp8x2_storage_t>(raw1b), __NV_E4M3);
                        const __half2 m0a = __hmul2(*reinterpret_cast<const __half2*>(&h0a), s0g);
                        const __half2 m0b = __hmul2(*reinterpret_cast<const __half2*>(&h0b), s0g);
                        const __half2 m1a = __hmul2(*reinterpret_cast<const __half2*>(&h1a), s1g);
                        const __half2 m1b = __hmul2(*reinterpret_cast<const __half2*>(&h1b), s1g);
                        const unsigned b00 = *reinterpret_cast<const unsigned*>(&m0a);
                        const unsigned b01 = *reinterpret_cast<const unsigned*>(&m0b);
                        const unsigned b10 = *reinterpret_cast<const unsigned*>(&m1a);
                        const unsigned b11 = *reinterpret_cast<const unsigned*>(&m1b);
#pragma unroll
                        for (int qt = 0; qt < QTilesPerWarp; ++qt) {
                            mma_f16(dot0[qt][0], dot0[qt][1], dot0[qt][2], dot0[qt][3],
                                    a_q[qt][ks][0], a_q[qt][ks][1], a_q[qt][ks][2], a_q[qt][ks][3],
                                    b00, b01);
                            mma_f16(dot1[qt][0], dot1[qt][1], dot1[qt][2], dot1[qt][3],
                                    a_q[qt][ks][0], a_q[qt][ks][1], a_q[qt][ks][2], a_q[qt][ks][3],
                                    b10, b11);
                        }
                    }
                }
            }

            const auto reduce_heads = [&](float& x) {
                x += __shfl_xor_sync(kFullWarpMask, x, 4);
                x += __shfl_xor_sync(kFullWarpMask, x, 8);
                if constexpr (Heads == 8) { x += __shfl_xor_sync(kFullWarpMask, x, 16); }
            };
#pragma unroll
            for (int qt = 0; qt < QTilesPerWarp; ++qt) {
                const float q0d = q_down0[qt];
                const float q1d = q_down1[qt];
                float s0_a = fmaxf(UseFp8Mma ? dot0[qt][0] * q0d : dot0[qt][0] * (q0d * kdn0_ev), 0.0F);
                float s0_b = fmaxf(UseFp8Mma ? dot0[qt][1] * q0d : dot0[qt][1] * (q0d * kdn0_od), 0.0F);
                float s0_c = fmaxf(UseFp8Mma ? dot0[qt][2] * q1d : dot0[qt][2] * (q1d * kdn0_ev), 0.0F);
                float s0_d = fmaxf(UseFp8Mma ? dot0[qt][3] * q1d : dot0[qt][3] * (q1d * kdn0_od), 0.0F);
                float s1_a = fmaxf(UseFp8Mma ? dot1[qt][0] * q0d : dot1[qt][0] * (q0d * kdn1_ev), 0.0F);
                float s1_b = fmaxf(UseFp8Mma ? dot1[qt][1] * q0d : dot1[qt][1] * (q0d * kdn1_od), 0.0F);
                float s1_c = fmaxf(UseFp8Mma ? dot1[qt][2] * q1d : dot1[qt][2] * (q1d * kdn1_ev), 0.0F);
                float s1_d = fmaxf(UseFp8Mma ? dot1[qt][3] * q1d : dot1[qt][3] * (q1d * kdn1_od), 0.0F);

                reduce_heads(s0_a); reduce_heads(s0_b); reduce_heads(s0_c); reduce_heads(s0_d);
                reduce_heads(s1_a); reduce_heads(s1_b); reduce_heads(s1_c); reduce_heads(s1_d);

                if constexpr (FilterMode) {
                    const bool active_g = (gid == 0) || (Heads == 4 && gid == 4);
                    const int mt        = my_mt_base + qt * ScoreWarps;
                    const int tok_even =
                        active_g ? (Heads == 4 ? (mt * 4 + (gid == 0 ? 0 : 1)) : (mt * 2)) : 0;
                    const int tok_odd = active_g ? (tok_even + (Heads == 4 ? 2 : 1)) : 0;
                    emit_filter_row4(active_g, tok_even, page_blk0 + 2 * lid, s0_a,
                                     page_blk0 + 2 * lid + 1, s0_b, page_blk0 + 8 + 2 * lid, s1_a,
                                     page_blk0 + 8 + 2 * lid + 1, s1_b);
                    emit_filter_row4(active_g, tok_odd, page_blk0 + 2 * lid, s0_c,
                                     page_blk0 + 2 * lid + 1, s0_d, page_blk0 + 8 + 2 * lid, s1_c,
                                     page_blk0 + 8 + 2 * lid + 1, s1_d);
                } else if (gid == 0 || (Heads == 4 && gid == 4)) {
                    const int mt = my_mt_base + qt * ScoreWarps;
                    const int tok_even =
                        Heads == 4 ? (mt * 4 + (gid == 0 ? 0 : 1)) : (mt * 2);
                    const int tok_odd = tok_even + (Heads == 4 ? 2 : 1);
                    write_score_pair(tok_even, page_blk0 + 2 * lid, s0_a, s0_b);
                    write_score_pair(tok_even, page_blk0 + 8 + 2 * lid, s1_a, s1_b);
                    write_score_pair(tok_odd, page_blk0 + 2 * lid, s0_c, s0_d);
                    write_score_pair(tok_odd, page_blk0 + 8 + 2 * lid, s1_c, s1_d);
                }
            }
        }

        if (next_base < end) {
            cp_wait<0>();
            __syncthreads();
        }
    }
#endif
}

/// 9-shuffle transposed butterfly ReLU+head sum across 4 heads (`qsa_heads4_relu_sum` adapted
/// from Basalt MIT `heads_score` in `qsa_select.cu`).
__device__ __forceinline__ float qsa_heads4_relu_sum(float a0, float a1, float a2, float a3,
                                                     int lane) {
    const bool hi  = (lane & 16) != 0;
    const bool mid = (lane & 8) != 0;
    const float r0 = __shfl_xor_sync(kFullWarpMask, hi ? a0 : a2, 16);
    const float r1 = __shfl_xor_sync(kFullWarpMask, hi ? a1 : a3, 16);
    const float e0 = (hi ? a2 : a0) + r0;
    const float e1 = (hi ? a3 : a1) + r1;
    const float r2 = __shfl_xor_sync(kFullWarpMask, mid ? e0 : e1, 8);
    float f        = (mid ? e1 : e0) + r2;
    f += __shfl_xor_sync(kFullWarpMask, f, 4);
    f += __shfl_xor_sync(kFullWarpMask, f, 2);
    f += __shfl_xor_sync(kFullWarpMask, f, 1);
    const float r  = f > 0.0F ? f : 0.0F;
    const float g1 = __shfl_sync(kFullWarpMask, r, 8);
    const float g2 = __shfl_sync(kFullWarpMask, r, 16);
    const float g3 = __shfl_sync(kFullWarpMask, r, 24);
    return ((r + g1) + g2) + g3;
}

/// Zero-SMEM register-resident decode / small-T block scorer (`rows <= 8`).
/// Adapted from Basalt MIT `block_scores_rg_kernel` (`qsa_select.cu`), reading Lumenfold's
/// 128 B/block FP8 pooled keys + 8 B BF16 scales directly with 1-block prefetch.
template <int Heads, int MaxRows>
__global__ void __launch_bounds__(256)
    qsa_score_small_rows_kernel(const __nv_bfloat16* __restrict__ q,
                                const std::int32_t* __restrict__ positions,
                                const std::int32_t* __restrict__ table_rows,
                                std::int32_t columns_per_row, std::int32_t row_offset,
                                int first_seq, int seq_stride_groups,
                                const std::int32_t* __restrict__ block_tables,
                                std::int32_t table_stride, const std::uint8_t* __restrict__ plane,
                                int row_count, int budget_blocks, float* __restrict__ scores,
                                int score_stride, int block_begin, int block_end) {
    static_assert(MaxRows >= 1 && MaxRows <= 8);
    static_assert(Heads == 4 || Heads == 8);
    constexpr int kSmallWarps = 8;

    int r_begin = 0, r_end = 0;
    qsa_cta_row_range(static_cast<int>(blockIdx.y), row_count, columns_per_row, row_offset,
                      first_seq, seq_stride_groups, MaxRows, r_begin, r_end);
    if (r_begin >= r_end) { return; }

    const int cta_rows = r_end - r_begin;
    int r_upper[MaxRows];
    int upper = 0;
#pragma unroll
    for (int i = 0; i < MaxRows; ++i) {
        int ru = 0;
        if (i < cta_rows) {
            const int pos = positions[r_begin + i];
            const int sr  = pos >= 0 ? (pos + 1) / kBlock : 0;
            if (sr > budget_blocks) { ru = min(sr, block_end); }
        }
        r_upper[i] = ru;
        upper      = max(upper, ru);
    }
    if (upper <= block_begin) { return; }

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::int32_t* block_table =
        block_tables +
        static_cast<std::int64_t>(table_rows[(row_offset + r_begin) / columns_per_row]) *
            table_stride;

    float q1[MaxRows == 1 ? Heads : 1][4];
    uint2 qp[MaxRows > 1 ? MaxRows : 1][MaxRows > 1 ? Heads : 1];
    if constexpr (MaxRows == 1) {
#pragma unroll
        for (int h = 0; h < Heads; ++h) {
            const uint2 raw = __ldg(reinterpret_cast<const uint2*>(
                q + (static_cast<std::int64_t>(r_begin) * Heads + h) * kHeadDim + lane * 4));
            const auto* bp  = reinterpret_cast<const __nv_bfloat162*>(&raw);
            const float2 f0 = __bfloat1622float2(bp[0]);
            const float2 f1 = __bfloat1622float2(bp[1]);
            q1[h][0]        = f0.x;
            q1[h][1]        = f0.y;
            q1[h][2]        = f1.x;
            q1[h][3]        = f1.y;
        }
    } else {
#pragma unroll
        for (int i = 0; i < MaxRows; ++i) {
            const bool active_r = (i < cta_rows) && (r_upper[i] > block_begin);
#pragma unroll
            for (int h = 0; h < Heads; ++h) {
                qp[i][h] = active_r
                               ? __ldg(reinterpret_cast<const uint2*>(
                                     q +
                                     (static_cast<std::int64_t>(r_begin + i) * Heads + h) *
                                         kHeadDim +
                                     lane * 4))
                               : make_uint2(0U, 0U);
            }
        }
    }

    const int scale_grp   = lane >> 3;
    const auto load_block = [&](int blk, std::uint32_t& out_k4, __nv_bfloat16& out_sc) {
        const std::int32_t phys = __ldg(block_table + (blk >> 4));
        const std::uint8_t* pg =
            plane + static_cast<std::int64_t>(phys) * kPagedKVPageSize * kQsaIndexerStorageHeadDim;
        const int bip = blk & 15;
        out_k4        = __ldg(
            reinterpret_cast<const std::uint32_t*>(pg + kPooledBytesOffset + bip * kHeadDim) +
            lane);
        out_sc = __ldg(reinterpret_cast<const __nv_bfloat16*>(pg + kPooledScaleBytesOffset) +
                       bip * kGroupsPerKey + scale_grp);
    };

    const int wstride = static_cast<int>(gridDim.x) * kSmallWarps;
    int b             = block_begin + static_cast<int>(blockIdx.x) * kSmallWarps + warp;
    if (b >= upper) { return; }

    std::uint32_t cur_k4 = 0U, nxt_k4 = 0U;
    __nv_bfloat16 cur_sc{}, nxt_sc{};
    load_block(b, cur_k4, cur_sc);

    for (; b < upper; b += wstride) {
        const int next_b = b + wstride;
        if (next_b < upper) { load_block(next_b, nxt_k4, nxt_sc); }

        const float sf = __bfloat162float(cur_sc);
        float k0 = 0.0F, k1 = 0.0F, k2 = 0.0F, k3 = 0.0F;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        const __nv_fp8x2_storage_t lo2 = static_cast<__nv_fp8x2_storage_t>(cur_k4 & 0xFFFFU);
        const __nv_fp8x2_storage_t hi2 = static_cast<__nv_fp8x2_storage_t>(cur_k4 >> 16);
        const __half2_raw h0           = __nv_cvt_fp8x2_to_halfraw2(lo2, __NV_E4M3);
        const __half2_raw h1           = __nv_cvt_fp8x2_to_halfraw2(hi2, __NV_E4M3);
        const float2 f0                = __half22float2(*reinterpret_cast<const __half2*>(&h0));
        const float2 f1                = __half22float2(*reinterpret_cast<const __half2*>(&h1));
        k0                             = f0.x * sf;
        k1                             = f0.y * sf;
        k2                             = f1.x * sf;
        k3                             = f1.y * sf;
#else
        std::uint8_t bytes[4];
        memcpy(bytes, &cur_k4, 4);
        __nv_fp8_e4m3 fqs[4];
        fqs[0].__x = bytes[0];
        fqs[1].__x = bytes[1];
        fqs[2].__x = bytes[2];
        fqs[3].__x = bytes[3];
        k0         = static_cast<float>(fqs[0]) * sf;
        k1         = static_cast<float>(fqs[1]) * sf;
        k2         = static_cast<float>(fqs[2]) * sf;
        k3         = static_cast<float>(fqs[3]) * sf;
#endif

        if constexpr (MaxRows == 1) {
            float d[Heads];
#pragma unroll
            for (int h = 0; h < Heads; ++h) {
                d[h] = q1[h][0] * k0 + q1[h][1] * k1 + q1[h][2] * k2 + q1[h][3] * k3;
            }
            float score = qsa_heads4_relu_sum(d[0], d[1], d[2], d[3], lane);
            if constexpr (Heads == 8) {
                score += qsa_heads4_relu_sum(d[4], d[5], d[6], d[7], lane);
            }
            if (lane == 0 && b < r_upper[0]) {
                scores[static_cast<std::int64_t>(r_begin) * score_stride + (b - block_begin)] =
                    score;
            }
        } else {
#pragma unroll
            for (int i = 0; i < MaxRows; ++i) {
                if (i >= cta_rows) { break; }
                float d[Heads];
#pragma unroll
                for (int h = 0; h < Heads; ++h) {
                    const uint2 raw = qp[i][h];
                    const auto* bp  = reinterpret_cast<const __nv_bfloat162*>(&raw);
                    const float2 f0 = __bfloat1622float2(bp[0]);
                    const float2 f1 = __bfloat1622float2(bp[1]);
                    d[h]            = f0.x * k0 + f0.y * k1 + f1.x * k2 + f1.y * k3;
                }
                float score = qsa_heads4_relu_sum(d[0], d[1], d[2], d[3], lane);
                if constexpr (Heads == 8) {
                    score += qsa_heads4_relu_sum(d[4], d[5], d[6], d[7], lane);
                }
                if (lane == 0 && b < r_upper[i]) {
                    scores[static_cast<std::int64_t>(r_begin + i) * score_stride +
                           (b - block_begin)] = score;
                }
            }
        }

        cur_k4 = nxt_k4;
        cur_sc = nxt_sc;
    }
}

int multiprocessors() {
    static const int sms = []() -> int {
        int device = 0, count = 0;
        if (cudaGetDevice(&device) != cudaSuccess ||
            cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) {
            return 1;
        }
        return std::max(count, 1);
    }();
    return sms;
}

bool cluster_topk_supported(cudaStream_t stream) {
    static const int device_ok = []() -> int {
        int device = 0, major = 0, minor = 0;
        cudaFuncAttributes fa{};
        if (cudaGetDevice(&device) != cudaSuccess ||
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess ||
            major * 10 + minor < 90 ||
            cudaFuncGetAttributes(&fa, qsa_detail::qsa_topk_cluster_kernel<0>) != cudaSuccess ||
            fa.ptxVersion < 90 || fa.binaryVersion < 90) {
            (void)cudaGetLastError();
            return 0;
        }
        return 1;
    }();
    if (!device_ok) { return false; }
    return qsa_detail::cluster_topk_configure_all(stream);
}

int score_span(int y_groups, int chunk_len, int rows, int step) {
    const int sms         = multiprocessors();
    const int min_span    = rows <= 16 ? step : kMinScoreSpan;
    const int target_ctas = 4 * sms;
    const std::int64_t max_splits =
        (rows > 16 && target_ctas >= y_groups)
            ? std::max<std::int64_t>(1, target_ctas / y_groups)
            : std::max<std::int64_t>(1, (target_ctas + y_groups - 1) / y_groups);
    const std::int64_t most   = std::max<std::int64_t>(1, (chunk_len + min_span - 1) / min_span);
    const std::int64_t splits = std::min(max_splits, most);
    const std::int64_t span   = (chunk_len + splits - 1) / splits;
    return static_cast<int>(std::max<std::int64_t>(min_span, ((span + step - 1) / step) * step));
}

struct SelectChunkPlan {
    int blocks                = 0;
    int budget                = 0;
    int chunk_blocks          = 0;
    int fallback_chunk_blocks = 0;
    int tile                  = 1;
    int parts_per_chunk       = 1;
    bool use_cluster          = false;
    bool use_exact_filter     = false;
    bool need_partition       = false;
    bool multi_chunk          = false;
};

int qsa_cluster_topk_max_rows() noexcept {
    static const int max_rows = [] {
        const char* raw = std::getenv("LUMENFOLD_QSA_CLUSTER_TOPK_MAX_ROWS");
        if (raw == nullptr || *raw == '\0') { return 512; }
        const long parsed = std::strtol(raw, nullptr, 10);
        return parsed >= 1 ? static_cast<int>(parsed) : 512;
    }();
    return max_rows;
}

int qsa_exact_filter_min_cpr() noexcept {
    static const int min_cpr = [] {
        const char* raw = std::getenv("LUMENFOLD_QSA_EXACT_FILTER_MIN_CPR");
        if (raw == nullptr || *raw == '\0') { return 1; }
        const long parsed = std::strtol(raw, nullptr, 10);
        return parsed >= 1 ? static_cast<int>(parsed) : 1;
    }();
    return min_cpr;
}

SelectChunkPlan plan_select_chunks(std::int32_t rows, std::int32_t keys,
                                   const QsaIndexerGeometry& geometry, bool allow_cluster,
                                   cudaStream_t stream, std::int32_t columns_per_row = 0,
                                   bool check_cluster_device = true) {
    SelectChunkPlan p{};
    p.blocks = (keys + geometry.block - 1) / geometry.block;
    p.budget = geometry.top_k / geometry.block;
    if (p.blocks <= 0 || rows <= 0) { return p; }
    const int max_cluster_rows  = qsa_cluster_topk_max_rows();
    const bool can_exact_filter = (rows >= 64) &&
                                  (columns_per_row >= qsa_exact_filter_min_cpr()) &&
                                  (p.blocks > 49152) &&
                                  (p.budget <= qsa_detail::kTopkCandMaxBudget);
    const bool in_cluster_domain =
        !can_exact_filter && (rows <= max_cluster_rows) &&
        (p.blocks <= qsa_detail::kTopkClusterMaxBlocks);
    const bool single_small =
        in_cluster_domain &&
        ((p.blocks <= 1024) || (rows >= 2 && p.blocks <= qsa_detail::kTopkSingleMaxBlocks));
    const bool use_cluster =
        in_cluster_domain && !single_small && allow_cluster &&
        (!check_cluster_device || cluster_topk_supported(stream));

    if (can_exact_filter) {
        p.use_exact_filter      = true;
        p.chunk_blocks          = 32768;
        p.fallback_chunk_blocks = std::min(p.blocks, 32768);
        p.tile                  = std::min(rows, 512);
        p.need_partition        = true;
    } else if (single_small || use_cluster) {
        p.chunk_blocks   = p.blocks;
        const int fit    = static_cast<int>((kSelectScoreChunkMaxBytes / sizeof(float)) /
                                            std::max(p.blocks, 1));
        p.tile           = std::max(1, std::min(rows, fit));
        p.use_cluster    = use_cluster;
        p.need_partition = false;
    } else {
        p.chunk_blocks   = std::min(p.blocks, kMaxScoreChunkBlocks);
        const int fit    = static_cast<int>((kSelectScoreChunkMaxBytes / sizeof(float)) /
                                            std::max(p.chunk_blocks, 1));
        p.tile           = std::max(1, std::min({rows, fit, kMaxPrefillTileRows}));
        p.need_partition = p.blocks > qsa_detail::kTopkSingleMaxBlocks;
    }
    const int part_blocks = p.use_exact_filter ? p.fallback_chunk_blocks : p.chunk_blocks;
    p.multi_chunk         = p.blocks > part_blocks;
    p.parts_per_chunk     = p.need_partition
                                ? (part_blocks + qsa_detail::kTopkPartBlocks - 1) /
                                      qsa_detail::kTopkPartBlocks
                                : 1;
    return p;
}

constexpr int kUnionThreads = 256;

__global__ void __launch_bounds__(kUnionThreads)
    qsa_tile_union_kernel(const std::uint32_t* __restrict__ mask, int words, int rows,
                          std::int32_t* __restrict__ blocks, int stride,
                          std::int32_t* __restrict__ counts) {
    extern __shared__ std::uint32_t union_words[];
    __shared__ int warp_counts[kUnionThreads / kWarp];
    const int tile  = static_cast<int>(blockIdx.x);
    const int first = tile * kQsaTileRows;
    const int last  = min(first + kQsaTileRows, rows);
    const int tid   = static_cast<int>(threadIdx.x);
    for (int w = tid; w < words; w += kUnionThreads) {
        std::uint32_t bits = 0U;
        for (int row = first; row < last; ++row) {
            bits |= mask[static_cast<std::int64_t>(row) * words + w];
        }
        union_words[w] = bits;
    }
    __syncthreads();
    const int per     = (words + kUnionThreads - 1) / kUnionThreads;
    const int w_begin = min(tid * per, words);
    const int w_end   = min(w_begin + per, words);
    int count = 0;
    for (int w = w_begin; w < w_end; ++w) { count += __popc(union_words[w]); }
    const int lane = tid % kWarp;
    const int warp = tid / kWarp;
    int inclusive  = count;
#pragma unroll
    for (int offset = 1; offset < kWarp; offset <<= 1) {
        const int below = __shfl_up_sync(kFullWarpMask, inclusive, offset);
        if (lane >= offset) { inclusive += below; }
    }
    if (lane == kWarp - 1) { warp_counts[warp] = inclusive; }
    __syncthreads();
    int slot = inclusive - count, total = 0;
    for (int w = 0; w < kUnionThreads / kWarp; ++w) {
        if (w < warp) { slot += warp_counts[w]; }
        total += warp_counts[w];
    }
    std::int32_t* list = blocks + static_cast<std::int64_t>(tile) * stride;
    for (int w = w_begin; w < w_end; ++w) {
        for (std::uint32_t bits = union_words[w]; bits != 0U; bits &= bits - 1U) {
            list[slot++] = w * kWarp + __ffs(static_cast<int>(bits)) - 1;
        }
    }
    if (tid == 0) { counts[tile] = total; }
}

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("qsa_indexer: ") + message); }
}

bool qsa_fp8_mma_enabled() {
    static const bool enabled = []() -> bool {
        const char* raw = std::getenv("LUMENFOLD_QSA_FP8_MMA");
        if (raw != nullptr && *raw != '\0') { return std::strcmp(raw, "0") != 0; }
        int device = 0, major = 0;
        if (cudaGetDevice(&device) == cudaSuccess &&
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) ==
                cudaSuccess) {
            return major >= 12;
        }
        (void)cudaGetLastError();
        return false;
    }();
    return enabled;
}

template <int Heads, int ScoreWarps, int ScorePages, int QTilesPerWarp, bool FilterMode>
void launch_qsa_score(const dim3& grid, cudaStream_t stream, bool fp8_mma,
                      const __nv_bfloat16* q, const std::int32_t* positions,
                      const std::int32_t* table_rows, std::int32_t columns_per_row,
                      std::int32_t row_offset, int first_seq, int seq_stride_groups,
                      const std::int32_t* block_tables, std::int32_t table_stride,
                      const std::uint8_t* plane, int row_count, int budget_blocks, int span,
                      float* scores, int score_stride, int block_begin, int block_end,
                      const std::uint32_t* tile_tau = nullptr,
                      const std::int32_t* tile_tau_max_id = nullptr,
                      std::uint32_t* cand_keys = nullptr, std::int32_t* cand_ids = nullptr,
                      std::int32_t* cand_counts = nullptr, std::int32_t cand_cap = 0,
                      std::int32_t* overflow_tile_rows = nullptr,
                      std::int32_t* any_overflow = nullptr) {
    constexpr int kThreadsScore = ScoreWarps * kWarp;
    if (fp8_mma) {
        qsa_score_kernel<Heads, ScoreWarps, ScorePages, QTilesPerWarp, FilterMode, true>
            <<<grid, kThreadsScore, 0, stream>>>(
                q, positions, table_rows, columns_per_row, row_offset, first_seq,
                seq_stride_groups, block_tables, table_stride, plane, row_count, budget_blocks,
                span, scores, score_stride, block_begin, block_end, tile_tau, tile_tau_max_id,
                cand_keys, cand_ids, cand_counts, cand_cap, overflow_tile_rows, any_overflow);
    } else {
        qsa_score_kernel<Heads, ScoreWarps, ScorePages, QTilesPerWarp, FilterMode, false>
            <<<grid, kThreadsScore, 0, stream>>>(
                q, positions, table_rows, columns_per_row, row_offset, first_seq,
                seq_stride_groups, block_tables, table_stride, plane, row_count, budget_blocks,
                span, scores, score_stride, block_begin, block_end, tile_tau, tile_tau_max_id,
                cand_keys, cand_ids, cand_counts, cand_cap, overflow_tile_rows, any_overflow);
    }
}

void select_compact_impl(const Tensor& q, const Tensor& positions, const Tensor& table_rows,
                         std::int32_t columns_per_row, const QsaIndexerGeometry& geometry,
                         PagedKVBatchLayerView cache, std::int32_t keys, WorkspaceArena& workspace,
                         Tensor& selected_blocks, Tensor& selected_counts, cudaStream_t stream) {
    require(geometry.head_dim == kHeadDim && geometry.block == kBlock && geometry.top_k > 0 &&
                (geometry.top_k % geometry.block) == 0,
            "only the 128-wide, 4-cell indexer with aligned top_k is registered");
    require(q.dtype == DType::BF16 && positions.dtype == DType::I32 &&
                table_rows.dtype == DType::I32 && selected_blocks.dtype == DType::I32 &&
                selected_counts.dtype == DType::I32,
            "select tensor dtypes are wrong");
    require(cache.indexer_pages.data != nullptr, "the cache carries no indexer plane");
    require(cache.indexer_pages.dtype == DType::FP8_E4M3FN &&
                cache.indexer_pages.ne[0] == kQsaIndexerStorageHeadDim &&
                cache.indexer_pages.ne[1] == kPagedKVPageSize,
            "indexer pages must hold FP8 pooled keys at kQsaIndexerStorageHeadDim");
    require(q.ne[0] == kHeadDim && q.ne[1] == geometry.heads, "q must be [head_dim, heads, rows]");
    require(geometry.heads == 4 || geometry.heads == 8,
            "qsa_indexer: unregistered indexer head count");
    const int rows = static_cast<int>(q.ne[2]);
    if (rows == 0) { return; }
    const int out_stride = qsa_compact_selected_stride(geometry);
    require(selected_blocks.ne[0] >= out_stride && selected_blocks.ne[1] == rows &&
                selected_counts.ne[0] == rows,
            "compact selection outputs have invalid shape");
    require(positions.ne[0] == rows, "positions must match the query rows");
    require(table_rows.data != nullptr && columns_per_row > 0 &&
                (rows + columns_per_row - 1) / columns_per_row <=
                    static_cast<std::int32_t>(table_rows.ne[0]),
            "table rows must cover every query row's sequence");
    if (keys == 0) {
        CUDA_CHECK(cudaMemsetAsync(selected_counts.data, 0,
                                   static_cast<std::size_t>(rows) * sizeof(std::int32_t), stream));
        return;
    }

    const SelectChunkPlan plan =
        plan_select_chunks(rows, keys, geometry, true, stream, columns_per_row);
    auto* out_blocks_ptr = static_cast<std::int32_t*>(selected_blocks.data);
    auto* out_counts_ptr = static_cast<std::int32_t*>(selected_counts.data);

    // Dense path when the whole history fits in budget.
    if (plan.blocks <= plan.budget) {
        qsa_detail::launch_qsa_topk_single_cta(plan.blocks, nullptr, 0,
                                               static_cast<const std::int32_t*>(positions.data),
                                               rows, geometry.block, plan.budget, out_blocks_ptr,
                                               out_stride, out_counts_ptr, stream);
        return;
    }

    auto scope = workspace.scope();
    Tensor scores{};
    Tensor shared_cand_or_fb{};
    Tensor tau_buf{}, tau_max_id_buf{}, filter_cnt_buf{}, overflow_buf{}, any_overflow_buf{};
    Tensor cand_scores{}, cand_ids{}, cand_counts{};
    Tensor carry_scores[2], carry_ids[2], carry_counts[2];
    if (plan.use_exact_filter) {
        const std::int32_t shared_cols =
            std::max(2 * qsa_detail::kTopkCandCap, plan.chunk_blocks);
        shared_cand_or_fb = workspace.alloc(DType::I32, {shared_cols, plan.tile});
        tau_buf           = workspace.alloc(DType::I32, {plan.tile});
        tau_max_id_buf    = workspace.alloc(DType::I32, {plan.tile});
        filter_cnt_buf    = workspace.alloc(DType::I32, {plan.tile});
        overflow_buf      = workspace.alloc(DType::I32, {plan.tile});
        any_overflow_buf  = workspace.alloc(DType::I32, {1});
    } else {
        scores = workspace.alloc(DType::FP32, {plan.chunk_blocks, plan.tile});
    }
    if (plan.need_partition) {
        const std::int32_t total_cand =
            static_cast<std::int32_t>(plan.parts_per_chunk) * plan.budget;
        cand_scores = workspace.alloc(DType::I32, {total_cand, plan.tile});
        cand_ids    = workspace.alloc(DType::I32, {total_cand, plan.tile});
        cand_counts = workspace.alloc(DType::I32, {plan.parts_per_chunk, plan.tile});
        if (plan.multi_chunk) {
            for (int c = 0; c < 2; ++c) {
                carry_scores[c] = workspace.alloc(DType::I32, {plan.budget, plan.tile});
                carry_ids[c]    = workspace.alloc(DType::I32, {plan.budget, plan.tile});
                carry_counts[c] = workspace.alloc(DType::I32, {plan.tile});
            }
        }
    }

    const bool mega64_score = geometry.heads == 4 && rows > 32 && columns_per_row > 32;
    const bool mega_score   = !mega64_score && rows > 32 && geometry.heads == 4;
    const bool wide_score   = !mega64_score && !mega_score && rows > 16;
    const bool fine_small   = !mega64_score && !mega_score && !wide_score && plan.blocks <= 16384;
    const int max_q_tile    = mega64_score ? 64
                            : (mega_score ? 32 : ((wide_score ? 128 : 64) / geometry.heads));
    const bool clamp_to_seq = columns_per_row > max_q_tile;

    const auto launch_tile = [&](auto heads, int first, int count) {
        constexpr int kHeads = decltype(heads)::value;
        const auto* q_rows   = static_cast<const __nv_bfloat16*>(q.data) +
                             static_cast<std::int64_t>(first) * kHeadDim * geometry.heads;
        const auto* all_pos         = static_cast<const std::int32_t*>(positions.data);
        const auto* row_positions   = all_pos + first;
        const auto* table_rows_ptr  = static_cast<const std::int32_t*>(table_rows.data);
        const auto* tables          = static_cast<const std::int32_t*>(cache.block_tables.data);
        const auto table_stride     = static_cast<std::int32_t>(cache.block_tables.ne[0]);
        const auto* plane           = static_cast<const std::uint8_t*>(cache.indexer_pages.data);
        float* row_scores           = static_cast<float*>(scores.data);

        const int first_seq         = first / columns_per_row;
        const int last_seq          = (first + count - 1) / columns_per_row;
        const int seq_stride_groups = (first_seq == last_seq) ? 0 : 1;
        const int y_groups =
            seq_stride_groups == 0 ? ((count + max_q_tile - 1) / max_q_tile)
                                   : (last_seq - first_seq + 1);
        const int score_step = (mega64_score || wide_score) ? 128 : (fine_small ? 32 : 64);

        const bool fp8_mma = qsa_fp8_mma_enabled();
        const auto launch_score_base = [&](const dim3& grid, int span, float* dst_scores,
                                           int score_stride, int chunk_begin, int chunk_end,
                                           const std::int32_t* ov_rows,
                                           const std::int32_t* ov_any) {
            if constexpr (kHeads == 4) {
                if (mega64_score) {
                    launch_qsa_score<kHeads, 8, 8, 2, false>(
                        grid, stream, fp8_mma, q_rows, row_positions, table_rows_ptr,
                        columns_per_row, first, first_seq, seq_stride_groups, tables, table_stride,
                        plane, count, plan.budget, span, dst_scores, score_stride, chunk_begin,
                        chunk_end, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                        const_cast<std::int32_t*>(ov_rows), const_cast<std::int32_t*>(ov_any));
                    return;
                }
                if (mega_score) {
                    launch_qsa_score<kHeads, 8, 4, 1, false>(
                        grid, stream, fp8_mma, q_rows, row_positions, table_rows_ptr,
                        columns_per_row, first, first_seq, seq_stride_groups, tables, table_stride,
                        plane, count, plan.budget, span, dst_scores, score_stride, chunk_begin,
                        chunk_end, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                        const_cast<std::int32_t*>(ov_rows), const_cast<std::int32_t*>(ov_any));
                    return;
                }
            }
            if (rows <= 8) {
                const auto launch_small = [&](auto max_rows_tag) {
                    constexpr int kMaxSmall = decltype(max_rows_tag)::value;
                    const int sm_stride_groups =
                        (first_seq == last_seq)
                            ? 0
                            : ((columns_per_row + kMaxSmall - 1) / kMaxSmall);
                    const int sm_y_groups =
                        sm_stride_groups == 0 ? ((count + kMaxSmall - 1) / kMaxSmall)
                                              : (last_seq - first_seq + 1) * sm_stride_groups;
                    const int max_cx = std::max(1, (chunk_end - chunk_begin + 7) / 8);
                    const int cx =
                        std::min(max_cx, std::max(1, (4 * multiprocessors()) / sm_y_groups));
                    const dim3 sm_grid(static_cast<unsigned>(cx),
                                       static_cast<unsigned>(sm_y_groups));
                    qsa_score_small_rows_kernel<kHeads, kMaxSmall><<<sm_grid, 256, 0, stream>>>(
                        q_rows, row_positions, table_rows_ptr, columns_per_row, first, first_seq,
                        sm_stride_groups, tables, table_stride, plane, count, plan.budget,
                        dst_scores, score_stride, chunk_begin, chunk_end);
                };
                if (count == 1) {
                    launch_small(std::integral_constant<int, 1>{});
                } else if (count <= 4) {
                    launch_small(std::integral_constant<int, 4>{});
                } else {
                    constexpr int kMaxSmallRows = (kHeads == 4) ? 8 : 4;
                    launch_small(std::integral_constant<int, kMaxSmallRows>{});
                }
                return;
            }
            if (wide_score) {
                launch_qsa_score<kHeads, 8, 8, 1, false>(
                    grid, stream, fp8_mma, q_rows, row_positions, table_rows_ptr, columns_per_row,
                    first, first_seq, seq_stride_groups, tables, table_stride, plane, count,
                    plan.budget, span, dst_scores, score_stride, chunk_begin, chunk_end, nullptr,
                    nullptr, nullptr, nullptr, nullptr, 0, const_cast<std::int32_t*>(ov_rows),
                    const_cast<std::int32_t*>(ov_any));
            } else if (fine_small) {
                launch_qsa_score<kHeads, 4, 2, 1, false>(
                    grid, stream, fp8_mma, q_rows, row_positions, table_rows_ptr, columns_per_row,
                    first, first_seq, seq_stride_groups, tables, table_stride, plane, count,
                    plan.budget, span, dst_scores, score_stride, chunk_begin, chunk_end, nullptr,
                    nullptr, nullptr, nullptr, nullptr, 0, const_cast<std::int32_t*>(ov_rows),
                    const_cast<std::int32_t*>(ov_any));
            } else {
                launch_qsa_score<kHeads, 4, 4, 1, false>(
                    grid, stream, fp8_mma, q_rows, row_positions, table_rows_ptr, columns_per_row,
                    first, first_seq, seq_stride_groups, tables, table_stride, plane, count,
                    plan.budget, span, dst_scores, score_stride, chunk_begin, chunk_end, nullptr,
                    nullptr, nullptr, nullptr, nullptr, 0, const_cast<std::int32_t*>(ov_rows),
                    const_cast<std::int32_t*>(ov_any));
            }
        };

        const auto launch_score = [&](const dim3& grid, int span, int chunk_len, int chunk_begin,
                                      int chunk_end) {
            launch_score_base(grid, span, row_scores, chunk_len, chunk_begin, chunk_end, nullptr,
                              nullptr);
        };

        if (plan.use_exact_filter) {
            constexpr int kSeedFront    = 16384;
            const int seed_back_begin   = std::max(kSeedFront, (plan.blocks - 16384 + 15) & ~15);
            const int seed_back_len     = plan.blocks - seed_back_begin;
            const int seed_stride       = ((kSeedFront + seed_back_len + 3) & ~3);
            auto* seed_ptr              = static_cast<float*>(shared_cand_or_fb.data);
            auto* c_scores              = static_cast<std::uint32_t*>(cand_scores.data);
            auto* c_ids                 = static_cast<std::int32_t*>(cand_ids.data);
            auto* c_counts              = static_cast<std::int32_t*>(cand_counts.data);
            auto* seed_carry_k          = static_cast<std::uint32_t*>(carry_scores[0].data);
            auto* seed_carry_id         = static_cast<std::int32_t*>(carry_ids[0].data);
            auto* seed_carry_cnt        = static_cast<std::int32_t*>(carry_counts[0].data);

            const int front_span = score_span(y_groups, kSeedFront, count, score_step);
            const dim3 front_grid((kSeedFront + front_span - 1) / front_span, y_groups);
            launch_score_base(front_grid, front_span, seed_ptr, seed_stride, 0, kSeedFront, nullptr,
                              nullptr);
            const int parts_front =
                (kSeedFront + qsa_detail::kTopkPartBlocks - 1) / qsa_detail::kTopkPartBlocks;
            qsa_detail::qsa_topk_partition_kernel<<<dim3(parts_front, count),
                                                    qsa_detail::kTopkPartThreads, 0, stream>>>(
                seed_ptr, seed_stride, all_pos, first, count, 0, kSeedFront, geometry.block,
                plan.budget, plan.parts_per_chunk, 0, c_scores, c_ids, c_counts);

            int parts_back = 0;
            if (seed_back_len > 0) {
                const int back_span = score_span(y_groups, seed_back_len, count, score_step);
                const dim3 back_grid((seed_back_len + back_span - 1) / back_span, y_groups);
                launch_score_base(back_grid, back_span, seed_ptr + kSeedFront, seed_stride,
                                  seed_back_begin, plan.blocks, nullptr, nullptr);
                parts_back =
                    (seed_back_len + qsa_detail::kTopkPartBlocks - 1) / qsa_detail::kTopkPartBlocks;
                qsa_detail::qsa_topk_partition_kernel<<<dim3(parts_back, count),
                                                        qsa_detail::kTopkPartThreads, 0, stream>>>(
                    seed_ptr + kSeedFront, seed_stride, all_pos, first, count, seed_back_begin,
                    seed_back_len, geometry.block, plan.budget, plan.parts_per_chunk, parts_front,
                    c_scores, c_ids, c_counts);
            }

            auto* tau_ptr    = static_cast<std::uint32_t*>(tau_buf.data);
            auto* tau_id_ptr = static_cast<std::int32_t*>(tau_max_id_buf.data);
            auto* fcnt_ptr   = static_cast<std::int32_t*>(filter_cnt_buf.data);
            auto* ov_ptr     = static_cast<std::int32_t*>(overflow_buf.data);
            auto* any_ptr    = static_cast<std::int32_t*>(any_overflow_buf.data);
            qsa_detail::qsa_topk_merge_kernel<false>
                <<<count, qsa_detail::kTopkPartThreads, 0, stream>>>(
                    nullptr, nullptr, nullptr, c_scores, c_ids, c_counts, plan.parts_per_chunk,
                    parts_front + parts_back, all_pos, first, count, geometry.block, plan.budget,
                    seed_carry_k, seed_carry_id, seed_carry_cnt, nullptr, 0, nullptr, nullptr,
                    nullptr, tau_ptr, tau_id_ptr, fcnt_ptr, ov_ptr, any_ptr);

            auto* f_keys     = static_cast<std::uint32_t*>(shared_cand_or_fb.data);
            auto* f_ids      = reinterpret_cast<std::int32_t*>(
                f_keys + static_cast<std::size_t>(count) * qsa_detail::kTopkCandCap);
            const int mid_len = seed_back_begin - kSeedFront;
            if (mid_len > 0) {
                const int f_span = score_span(y_groups, mid_len, count, score_step);
                const dim3 f_grid((mid_len + f_span - 1) / f_span, y_groups);
                if constexpr (kHeads == 4) {
                    if (mega64_score) {
                        launch_qsa_score<kHeads, 8, 8, 2, true>(
                            f_grid, stream, fp8_mma, q_rows, row_positions, table_rows_ptr,
                            columns_per_row, first, first_seq, seq_stride_groups, tables,
                            table_stride, plane, count, plan.budget, f_span, nullptr, 0,
                            kSeedFront, seed_back_begin, tau_ptr, tau_id_ptr, f_keys, f_ids,
                            fcnt_ptr, qsa_detail::kTopkCandCap, ov_ptr, any_ptr);
                    } else if (mega_score) {
                        launch_qsa_score<kHeads, 8, 4, 1, true>(
                            f_grid, stream, fp8_mma, q_rows, row_positions, table_rows_ptr,
                            columns_per_row, first, first_seq, seq_stride_groups, tables,
                            table_stride, plane, count, plan.budget, f_span, nullptr, 0,
                            kSeedFront, seed_back_begin, tau_ptr, tau_id_ptr, f_keys, f_ids,
                            fcnt_ptr, qsa_detail::kTopkCandCap, ov_ptr, any_ptr);
                    } else {
                        launch_qsa_score<kHeads, 8, 8, 1, true>(
                            f_grid, stream, fp8_mma, q_rows, row_positions, table_rows_ptr,
                            columns_per_row, first, first_seq, seq_stride_groups, tables,
                            table_stride, plane, count, plan.budget, f_span, nullptr, 0,
                            kSeedFront, seed_back_begin, tau_ptr, tau_id_ptr, f_keys, f_ids,
                            fcnt_ptr, qsa_detail::kTopkCandCap, ov_ptr, any_ptr);
                    }
                } else {
                    launch_qsa_score<kHeads, 8, 8, 1, true>(
                        f_grid, stream, fp8_mma, q_rows, row_positions, table_rows_ptr,
                        columns_per_row, first, first_seq, seq_stride_groups, tables,
                        table_stride, plane, count, plan.budget, f_span, nullptr, 0, kSeedFront,
                        seed_back_begin, tau_ptr, tau_id_ptr, f_keys, f_ids, fcnt_ptr,
                        qsa_detail::kTopkCandCap, ov_ptr, any_ptr);
                }
            }

            qsa_detail::qsa_topk_cand_kernel<qsa_detail::kTopkCandCap, qsa_detail::kTopkCandMaxTotal,
                                             qsa_detail::kTopkPartThreads>
                <<<count, qsa_detail::kTopkPartThreads, 0, stream>>>(
                    seed_carry_k, seed_carry_id, seed_carry_cnt, f_keys, f_ids, fcnt_ptr, ov_ptr,
                    any_ptr, all_pos, first, count, geometry.block, plan.budget, out_blocks_ptr,
                    out_stride, out_counts_ptr);

            // GPU-predicated zero-sync fallback reusing `shared_cand_or_fb` (`<= 64 MiB`) if any
            // row overflowed `kTopkCandCap` (no-op single cycle when `*any_ptr == 0`).
            auto* fb_scores = static_cast<float*>(shared_cand_or_fb.data);
            int carry_idx   = 0;
            for (int chunk_begin = 0; chunk_begin < plan.blocks;
                 chunk_begin += plan.fallback_chunk_blocks) {
                const int chunk_end =
                    std::min(plan.blocks, chunk_begin + plan.fallback_chunk_blocks);
                const int chunk_len = chunk_end - chunk_begin;
                const int parts =
                    (chunk_len + qsa_detail::kTopkPartBlocks - 1) / qsa_detail::kTopkPartBlocks;
                const int fb_span = score_span(y_groups, chunk_len, count, score_step);
                const dim3 fb_grid((chunk_len + fb_span - 1) / fb_span, y_groups);
                launch_score_base(fb_grid, fb_span, fb_scores, chunk_len, chunk_begin, chunk_end,
                                  ov_ptr, any_ptr);

                const dim3 p_grid(parts, count);
                qsa_detail::qsa_topk_partition_kernel<<<p_grid, qsa_detail::kTopkPartThreads, 0,
                                                        stream>>>(
                    fb_scores, chunk_len, all_pos, first, count, chunk_begin, chunk_len,
                    geometry.block, plan.budget, plan.parts_per_chunk, 0, c_scores, c_ids,
                    c_counts, ov_ptr, any_ptr);

                const bool is_first = (chunk_begin == 0);
                const bool is_last  = (chunk_end >= plan.blocks);
                const std::uint32_t* in_c_sc =
                    is_first ? nullptr
                             : static_cast<const std::uint32_t*>(carry_scores[carry_idx].data);
                const std::int32_t* in_c_id =
                    is_first ? nullptr
                             : static_cast<const std::int32_t*>(carry_ids[carry_idx].data);
                const std::int32_t* in_c_cn =
                    is_first ? nullptr
                             : static_cast<const std::int32_t*>(carry_counts[carry_idx].data);

                if (is_last) {
                    qsa_detail::qsa_topk_merge_kernel<true>
                        <<<count, qsa_detail::kTopkPartThreads, 0, stream>>>(
                            in_c_sc, in_c_id, in_c_cn, c_scores, c_ids, c_counts,
                            plan.parts_per_chunk, parts, all_pos, first, count, geometry.block,
                            plan.budget, nullptr, nullptr, nullptr, out_blocks_ptr, out_stride,
                            out_counts_ptr, ov_ptr, any_ptr);
                } else {
                    const int next_idx = carry_idx ^ 1;
                    qsa_detail::qsa_topk_merge_kernel<false>
                        <<<count, qsa_detail::kTopkPartThreads, 0, stream>>>(
                            in_c_sc, in_c_id, in_c_cn, c_scores, c_ids, c_counts,
                            plan.parts_per_chunk, parts, all_pos, first, count, geometry.block,
                            plan.budget, static_cast<std::uint32_t*>(carry_scores[next_idx].data),
                            static_cast<std::int32_t*>(carry_ids[next_idx].data),
                            static_cast<std::int32_t*>(carry_counts[next_idx].data), nullptr, 0,
                            nullptr, ov_ptr, any_ptr);
                    carry_idx = next_idx;
                }
            }
            return;
        }

        if (!plan.need_partition && !plan.use_cluster) {
            const int span = score_span(y_groups, plan.blocks, count, score_step);
            const dim3 grid((plan.blocks + span - 1) / span, y_groups);
            launch_score(grid, span, plan.blocks, 0, plan.blocks);
            qsa_detail::launch_qsa_topk_single_cta(
                plan.blocks, row_scores, plan.blocks, row_positions, count, geometry.block,
                plan.budget, out_blocks_ptr + static_cast<std::int64_t>(first) * out_stride,
                out_stride, out_counts_ptr + first, stream);
            return;
        }

        if (plan.use_cluster) {
            const int span = score_span(y_groups, plan.blocks, count, score_step);
            const dim3 grid((plan.blocks + span - 1) / span, y_groups);
            launch_score(grid, span, plan.blocks, 0, plan.blocks);
            cudaLaunchAttribute attrs[1]{};
            attrs[0].id               = cudaLaunchAttributeClusterDimension;
            attrs[0].val.clusterDim.x = qsa_detail::kTopkClusterN;
            attrs[0].val.clusterDim.y = 1;
            attrs[0].val.clusterDim.z = 1;
            cudaLaunchConfig_t cfg{};
            cfg.gridDim          = dim3(static_cast<unsigned>(count * qsa_detail::kTopkClusterN), 1, 1);
            cfg.blockDim         = dim3(qsa_detail::kTopkClusterThreads, 1, 1);
            cfg.dynamicSmemBytes = 0;
            cfg.stream           = stream;
            cfg.attrs            = attrs;
            cfg.numAttrs         = 1;
            std::int32_t* tile_blocks_out =
                out_blocks_ptr + static_cast<std::int64_t>(first) * out_stride;
            std::int32_t* tile_counts_out = out_counts_ptr + first;
            std::int32_t b_stride         = plan.blocks;
            std::int32_t blk_sz           = geometry.block;
            std::int32_t bgt              = plan.budget;
            std::int32_t o_stride         = out_stride;
            std::int32_t cnt_i32          = count;
            CUDA_CHECK(qsa_detail::launch_qsa_topk_cluster(
                cfg, b_stride, row_scores, b_stride, row_positions, cnt_i32, blk_sz, bgt,
                tile_blocks_out, o_stride, tile_counts_out));
            return;
        }

        // Multi-CTA Partitioned Top-K (`PART = 4096`), single-chunk or streaming multi-chunk.
        auto* c_scores = static_cast<std::uint32_t*>(cand_scores.data);
        auto* c_ids    = static_cast<std::int32_t*>(cand_ids.data);
        auto* c_counts = static_cast<std::int32_t*>(cand_counts.data);
        int carry_idx  = 0;
        for (int chunk_begin = 0; chunk_begin < plan.blocks; chunk_begin += plan.chunk_blocks) {
            const int chunk_end = std::min(plan.blocks, chunk_begin + plan.chunk_blocks);
            const int chunk_len = chunk_end - chunk_begin;
            const int parts =
                (chunk_len + qsa_detail::kTopkPartBlocks - 1) / qsa_detail::kTopkPartBlocks;
            const int span = score_span(y_groups, chunk_len, count, score_step);
            const dim3 s_grid((chunk_len + span - 1) / span, y_groups);
            launch_score(s_grid, span, chunk_len, chunk_begin, chunk_end);

            const dim3 p_grid(parts, count);
            qsa_detail::qsa_topk_partition_kernel<<<p_grid, qsa_detail::kTopkPartThreads, 0,
                                                    stream>>>(
                row_scores, chunk_len, all_pos, first, count, chunk_begin, chunk_len, geometry.block,
                plan.budget, plan.parts_per_chunk, 0, c_scores, c_ids, c_counts);

            const bool is_first = (chunk_begin == 0);
            const bool is_last  = (chunk_end >= plan.blocks);
            const std::uint32_t* in_c_sc =
                is_first ? nullptr : static_cast<const std::uint32_t*>(carry_scores[carry_idx].data);
            const std::int32_t* in_c_id =
                is_first ? nullptr : static_cast<const std::int32_t*>(carry_ids[carry_idx].data);
            const std::int32_t* in_c_cn =
                is_first ? nullptr : static_cast<const std::int32_t*>(carry_counts[carry_idx].data);

            if (is_last) {
                qsa_detail::qsa_topk_merge_kernel<true>
                    <<<count, qsa_detail::kTopkPartThreads, 0, stream>>>(
                        in_c_sc, in_c_id, in_c_cn, c_scores, c_ids, c_counts, plan.parts_per_chunk,
                        parts, all_pos, first, count, geometry.block, plan.budget, nullptr, nullptr,
                        nullptr, out_blocks_ptr, out_stride, out_counts_ptr);
            } else {
                const int next_idx = carry_idx ^ 1;
                qsa_detail::qsa_topk_merge_kernel<false>
                    <<<count, qsa_detail::kTopkPartThreads, 0, stream>>>(
                        in_c_sc, in_c_id, in_c_cn, c_scores, c_ids, c_counts, plan.parts_per_chunk,
                        parts, all_pos, first, count, geometry.block, plan.budget,
                        static_cast<std::uint32_t*>(carry_scores[next_idx].data),
                        static_cast<std::int32_t*>(carry_ids[next_idx].data),
                        static_cast<std::int32_t*>(carry_counts[next_idx].data), nullptr, 0, nullptr);
                carry_idx = next_idx;
            }
        }
    };

    for (int first = 0; first < rows;) {
        int count = std::min(plan.tile, rows - first);
        if (clamp_to_seq) {
            const int seq_end = (first / columns_per_row + 1) * columns_per_row;
            count             = std::min(count, seq_end - first);
        }
        switch (geometry.heads) {
        case 4: launch_tile(std::integral_constant<int, 4>{}, first, count); break;
        case 8: launch_tile(std::integral_constant<int, 8>{}, first, count); break;
        default: throw std::invalid_argument("qsa_indexer: unregistered indexer head count");
        }
        first += count;
    }
}

} // namespace

std::int32_t qsa_block_mask_words(std::int32_t keys, std::int32_t block) {
    require(keys >= 0 && block > 0, "mask geometry must be positive");
    const std::int32_t blocks = (keys + block - 1) / block;
    return (blocks + 31) / 32;
}

bool qsa_selection_is_dense(std::int32_t keys, const QsaIndexerGeometry& geometry) {
    require(geometry.block > 0 && geometry.top_k > 0, "geometry must be positive");
    return keys <= geometry.top_k + geometry.block - 1;
}

std::int32_t qsa_tile_union_stride(std::int32_t keys, std::int32_t block) {
    return qsa_block_mask_words(keys, block) * kWarp;
}

std::size_t qsa_tile_union_bytes(std::int32_t rows, std::int32_t keys, std::int32_t block) {
    const auto round_up = [](std::size_t bytes) { return (bytes + 255U) / 256U * 256U; };
    const auto tiles    = static_cast<std::size_t>((std::max(rows, 1) + kQsaTileRows - 1) / kQsaTileRows);
    return round_up(static_cast<std::size_t>(qsa_tile_union_stride(keys, block)) * tiles *
                    sizeof(std::int32_t)) +
           round_up(tiles * sizeof(std::int32_t));
}

void qsa_tile_union(const Tensor& mask, Tensor& blocks, Tensor& counts, cudaStream_t stream) {
    require(mask.dtype == DType::I32 && blocks.dtype == DType::I32 && counts.dtype == DType::I32,
            "tile union tensors must be I32");
    const int words = static_cast<int>(mask.ne[0]);
    const int rows  = static_cast<int>(mask.ne[1]);
    const int tiles = (rows + kQsaTileRows - 1) / kQsaTileRows;
    require(blocks.ne[0] == words * kWarp && blocks.ne[1] == tiles && counts.ne[0] == tiles,
            "tile union lists must be [words * 32, tiles] and counts [tiles]");
    if (tiles == 0) { return; }
    const auto smem        = static_cast<int>(words * sizeof(std::uint32_t));
    const auto static_smem = static_cast<int>(sizeof(int) * (kUnionThreads / kWarp));
    require(smem + static_smem <= 48 * 1024, "tile union: the history's mask row exceeds 48 KiB");
    qsa_tile_union_kernel<<<tiles, kUnionThreads, smem, stream>>>(
        static_cast<const std::uint32_t*>(mask.data), words, rows,
        static_cast<std::int32_t*>(blocks.data), static_cast<int>(blocks.ne[0]),
        static_cast<std::int32_t*>(counts.data));
}

std::size_t qsa_compact_selection_bytes(std::int32_t rows, const QsaIndexerGeometry& geometry) {
    require(rows >= 0 && geometry.block > 0 && geometry.top_k > 0, "compact geometry must be positive");
    const auto round_up  = [](std::size_t bytes) { return (bytes + 255U) / 256U * 256U; };
    const auto max_rows  = static_cast<std::size_t>(std::max(rows, 1));
    const auto stride    = static_cast<std::size_t>(qsa_compact_selected_stride(geometry));
    return round_up(stride * max_rows * sizeof(std::int32_t)) +
           round_up(max_rows * sizeof(std::int32_t));
}

std::size_t qsa_indexer_select_compact_workspace_capacity_bytes(
    std::int32_t rows, std::int32_t keys, const QsaIndexerGeometry& geometry) {
    require(rows >= 0 && keys >= 0 && geometry.block > 0 && geometry.top_k > 0,
            "workspace geometry must be positive");
    if (rows == 0 || keys == 0) { return 256U; }
    const auto round_up = [](std::size_t bytes) { return (bytes + 255U) / 256U * 256U; };
    const SelectChunkPlan plan_cl =
        plan_select_chunks(rows, keys, geometry, true, nullptr, 0, false);
    const SelectChunkPlan plan_ef = plan_select_chunks(
        rows, keys, geometry, false, nullptr, std::max(rows, qsa_exact_filter_min_cpr()), false);
    const SelectChunkPlan plan_lg =
        plan_select_chunks(rows, keys, geometry, false, nullptr, 0, false);
    if (plan_ef.blocks <= plan_ef.budget) { return 256U; }
    const auto bytes_for_plan = [&](const SelectChunkPlan& plan) {
        std::size_t total = 0U;
        if (plan.use_exact_filter) {
            const std::size_t shared_rows =
                static_cast<std::size_t>(std::max(2 * qsa_detail::kTopkCandCap, plan.chunk_blocks));
            total += round_up(shared_rows * plan.tile * sizeof(std::int32_t));
            total += 4U * round_up(static_cast<std::size_t>(plan.tile) * sizeof(std::int32_t)) +
                     256U;
        } else {
            total +=
                round_up(static_cast<std::size_t>(plan.chunk_blocks) * plan.tile * sizeof(float)) +
                256U;
        }
        if (plan.need_partition) {
            const std::size_t cand_elems =
                static_cast<std::size_t>(plan.parts_per_chunk) * plan.budget * plan.tile;
            total += 2U * round_up(cand_elems * sizeof(std::int32_t));
            total += round_up(static_cast<std::size_t>(plan.parts_per_chunk) * plan.tile *
                              sizeof(std::int32_t));
            if (plan.multi_chunk) {
                const std::size_t carry_elems =
                    static_cast<std::size_t>(plan.budget) * plan.tile;
                total += 4U * round_up(carry_elems * sizeof(std::int32_t));
                total +=
                    2U * round_up(static_cast<std::size_t>(plan.tile) * sizeof(std::int32_t));
            }
        }
        return total;
    };
    return std::max({bytes_for_plan(plan_cl), bytes_for_plan(plan_ef), bytes_for_plan(plan_lg)});
}

std::size_t qsa_indexer_select_workspace_capacity_bytes(std::int32_t rows, std::int32_t keys,
                                                        const QsaIndexerGeometry& geometry) {
    return qsa_compact_selection_bytes(rows, geometry) +
           qsa_indexer_select_compact_workspace_capacity_bytes(rows, keys, geometry) + 256U;
}

void qsa_indexer_append(const Tensor& keys, const Tensor& positions, const Tensor& table_rows,
                        std::int32_t columns_per_row, const Tensor& key_norm,
                        const QsaIndexerGeometry& geometry, PagedKVBatchLayerView cache,
                        cudaStream_t stream, const Tensor& rope_positions,
                        const Tensor& valid_columns) {
    require(geometry.head_dim == kHeadDim && geometry.block == kBlock,
            "only the 128-wide, 4-cell indexer is registered");
    require(geometry.rotary_dim > 0 && geometry.rotary_dim <= kHeadDim &&
                (geometry.rotary_dim % 2) == 0,
            "rotary_dim must be even and within the head");
    require(geometry.yarn == nullptr || geometry.rotary_dim == 2 * RopeYarn::kPairs,
            "YaRN block keys need rotary_dim 64");
    require(keys.dtype == DType::BF16 && key_norm.dtype == DType::BF16, "keys must be BF16");
    require(positions.dtype == DType::I32, "positions must be I32");
    require(keys.ne[0] == kHeadDim, "keys must be [head_dim, T]");
    require(cache.indexer_pages.data != nullptr, "the cache carries no indexer plane");
    require(cache.indexer_pages.dtype == DType::FP8_E4M3FN &&
                cache.indexer_pages.ne[0] == kQsaIndexerStorageHeadDim &&
                cache.indexer_pages.ne[1] == kPagedKVPageSize,
            "indexer pages must hold FP8 pooled keys at kQsaIndexerStorageHeadDim");
    require(cache.block_tables.data != nullptr, "the cache view has no block tables");
    __nv_bfloat16* tail_ptr        = nullptr;
    std::int32_t tail_stride       = 0;
    std::int64_t tail_slot_stride  = 0;
    if (cache.indexer_tail.data != nullptr) {
        const std::int64_t expected_slot_bytes =
            static_cast<std::int64_t>(cache.indexer_tail.ne[0]) *
            static_cast<std::int64_t>(kQsaIndexerTailRingTokens) *
            static_cast<std::int64_t>(sizeof(__nv_bfloat16));
        require(cache.indexer_tail.dtype == DType::BF16 &&
                    cache.indexer_tail.ne[0] >= kTailRowElems &&
                    cache.indexer_tail.ne[1] == kQsaIndexerTailRingTokens &&
                    cache.indexer_tail.ne[2] > 0 &&
                    cache.indexer_tail.nb[0] == static_cast<std::int64_t>(sizeof(__nv_bfloat16)) &&
                    cache.indexer_tail.nb[1] ==
                        static_cast<std::int64_t>(cache.indexer_tail.ne[0]) *
                            static_cast<std::int64_t>(sizeof(__nv_bfloat16)) &&
                    cache.indexer_tail.nb[2] >= expected_slot_bytes &&
                    (cache.indexer_tail.nb[2] % static_cast<std::int64_t>(sizeof(__nv_bfloat16))) == 0,
                "indexer_tail must be slot-major BF16 [>=head_dim+8, kQsaIndexerTailRingTokens, slots]");
        tail_ptr         = static_cast<__nv_bfloat16*>(cache.indexer_tail.data);
        tail_stride      = cache.indexer_tail.ne[0];
        tail_slot_stride = cache.indexer_tail.nb[2] / static_cast<std::int64_t>(sizeof(__nv_bfloat16));
    }
    const int tokens = static_cast<int>(keys.ne[1]);
    if (tokens == 0) { return; }
    require(positions.ne[0] == tokens, "positions must match the columns");
    const Tensor& rope = rope_positions.data ? rope_positions : positions;
    require(rope.dtype == DType::I32 && rope.ne[0] == tokens &&
                (rope.ne[1] == 1 || rope.ne[1] == 3) && rope.ne[2] == 1 && rope.ne[3] == 1 &&
                rope.nb[0] == sizeof(std::int32_t),
            "rope positions must be I32 [T] or [T,3]");
    require(geometry.mrope_height >= 0 && geometry.mrope_width >= 0 &&
                geometry.mrope_height <= (geometry.rotary_dim / 2 + 1) / 3 &&
                geometry.mrope_width <= geometry.rotary_dim / 6,
            "invalid mRoPE sections");
    const int blocks    = (tokens + kWarps - 1) / kWarps;
    const int sequences = (tokens + columns_per_row - 1) / columns_per_row;
    require(table_rows.data != nullptr && table_rows.dtype == DType::I32,
            "table rows must be a non-null I32 vector");
    require(columns_per_row > 0 && sequences <= static_cast<std::int32_t>(table_rows.ne[0]),
            "table rows must cover every column's sequence");
    const std::int32_t* valid_ptr = nullptr;
    if (valid_columns.data != nullptr) {
        require(valid_columns.dtype == DType::I32 && valid_columns.is_contiguous() &&
                    static_cast<std::int32_t>(valid_columns.numel()) >= sequences,
                "qsa_indexer_append: valid_columns must be a contiguous I32 tensor covering sequences");
        valid_ptr = static_cast<const std::int32_t*>(valid_columns.data);
    }
    const auto rope_axis_stride =
        static_cast<std::int64_t>(rope.nb[1] / sizeof(std::int32_t));
    const RopeYarn yarn_val = geometry.yarn != nullptr ? *geometry.yarn : RopeYarn{};
    const bool use_yarn     = geometry.yarn != nullptr;
    const bool split_tail_fold =
        tail_ptr != nullptr && columns_per_row > (kQsaIndexerTailRingTokens - kBlock);
    auto launch_append_fold = [&]<bool DoTail, bool DoFold>() {
        qsa_append_fold_kernel<DoTail, DoFold><<<blocks, kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(keys.data),
            static_cast<const std::int32_t*>(positions.data),
            static_cast<const std::int32_t*>(table_rows.data), columns_per_row, valid_ptr,
            static_cast<const std::int32_t*>(cache.block_tables.data), cache.block_tables.ne[0],
            static_cast<const __nv_bfloat16*>(key_norm.data),
            static_cast<std::uint8_t*>(cache.indexer_pages.data), tail_ptr, tail_stride,
            tail_slot_stride, tokens,
            static_cast<const std::int32_t*>(rope.data), rope_axis_stride, rope.ne[1],
            geometry.rotary_dim, geometry.rope_theta, geometry.rms_eps, geometry.mrope_height,
            geometry.mrope_width, yarn_val, use_yarn);
    };
    if (split_tail_fold) {
        launch_append_fold.template operator()<true, false>();
        launch_append_fold.template operator()<false, true>();
    } else {
        launch_append_fold.template operator()<true, true>();
    }
}

void qsa_query_norm_rope(const Tensor& queries, const Tensor& query_norm,
                         const Tensor& rope_positions, const QsaIndexerGeometry& geometry,
                         Tensor& out, cudaStream_t stream) {
    require(geometry.head_dim == kHeadDim && (geometry.heads == 4 || geometry.heads == 8),
            "qsa_query_norm_rope: unregistered indexer geometry");
    require(geometry.rotary_dim > 0 && geometry.rotary_dim <= kHeadDim &&
                (geometry.rotary_dim & 1) == 0 && geometry.rms_eps > 0.0F,
            "qsa_query_norm_rope: invalid rotary_dim or rms_eps");
    require(queries.dtype == DType::BF16 && query_norm.dtype == DType::BF16 &&
                out.dtype == DType::BF16,
            "qsa_query_norm_rope: queries/norm/out must be BF16");
    const std::int32_t tokens = queries.ne[2];
    require(queries.ne[0] == kHeadDim && queries.ne[1] == geometry.heads && queries.ne[3] == 1 &&
                out.ne[0] == kHeadDim && out.ne[1] == geometry.heads && out.ne[2] == tokens &&
                out.ne[3] == 1 && queries.is_contiguous() && out.is_contiguous(),
            "qsa_query_norm_rope: queries and out must be contiguous [head_dim, heads, tokens]");
    require(query_norm.ne[0] == kHeadDim && query_norm.ne[1] == 1 && query_norm.ne[2] == 1 &&
                query_norm.ne[3] == 1 && query_norm.is_contiguous(),
            "qsa_query_norm_rope: query_norm must be contiguous [head_dim]");
    require(rope_positions.dtype == DType::I32 && rope_positions.ne[0] == tokens &&
                (rope_positions.ne[1] == 1 || rope_positions.ne[1] == 3) &&
                rope_positions.ne[2] == 1 && rope_positions.ne[3] == 1 &&
                rope_positions.nb[0] == sizeof(std::int32_t),
            "qsa_query_norm_rope: positions must be I32 [T] or [T,3]");
    if (tokens == 0) { return; }
    require(queries.data != nullptr && query_norm.data != nullptr && out.data != nullptr &&
                rope_positions.data != nullptr,
            "qsa_query_norm_rope: null tensor data");
    const auto rope_axis_stride =
        static_cast<std::int64_t>(rope_positions.nb[1] / sizeof(std::int32_t));
    const auto* yarn = geometry.yarn;
    const RopeYarn yarn_val = yarn != nullptr ? *yarn : RopeYarn{};
    if (geometry.heads == 4) {
        qsa_query_norm_rope_kernel<4><<<static_cast<unsigned>(tokens), 4 * kWarp, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(queries.data),
            static_cast<const __nv_bfloat16*>(query_norm.data),
            static_cast<const std::int32_t*>(rope_positions.data), rope_axis_stride,
            rope_positions.ne[1], geometry.rotary_dim, geometry.rope_theta, geometry.rms_eps,
            geometry.mrope_height, geometry.mrope_width, yarn_val, yarn != nullptr,
            static_cast<__nv_bfloat16*>(out.data));
    } else {
        qsa_query_norm_rope_kernel<8><<<static_cast<unsigned>(tokens), 8 * kWarp, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(queries.data),
            static_cast<const __nv_bfloat16*>(query_norm.data),
            static_cast<const std::int32_t*>(rope_positions.data), rope_axis_stride,
            rope_positions.ne[1], geometry.rotary_dim, geometry.rope_theta, geometry.rms_eps,
            geometry.mrope_height, geometry.mrope_width, yarn_val, yarn != nullptr,
            static_cast<__nv_bfloat16*>(out.data));
    }
    CUDA_CHECK(cudaGetLastError());
}

void qsa_indexer_select_compact(const Tensor& q, const Tensor& positions, const Tensor& table_rows,
                                std::int32_t columns_per_row, const QsaIndexerGeometry& geometry,
                                PagedKVBatchLayerView cache, std::int32_t keys,
                                WorkspaceArena& workspace, Tensor& selected_blocks,
                                Tensor& selected_counts, cudaStream_t stream) {
    select_compact_impl(q, positions, table_rows, columns_per_row, geometry, cache, keys, workspace,
                        selected_blocks, selected_counts, stream);
}

void qsa_indexer_select(const Tensor& q, const Tensor& positions, const Tensor& table_rows,
                        std::int32_t columns_per_row, const QsaIndexerGeometry& geometry,
                        PagedKVBatchLayerView cache, std::int32_t keys, WorkspaceArena& workspace,
                        Tensor& mask, cudaStream_t stream) {
    require(mask.dtype == DType::I32, "mask must be I32");
    const int rows = static_cast<int>(q.ne[2]);
    if (rows == 0) { return; }
    const int words = qsa_block_mask_words(keys, geometry.block);
    require(mask.ne[0] == words && mask.ne[1] == rows, "mask must be [words, rows]");

    static const bool bisect = [] {
        const char* value = std::getenv("LUMENFOLD_QSA_SELECT");
        return value != nullptr && std::string(value) == "bisect";
    }();
    if (bisect) {
        require(geometry.head_dim == kHeadDim && geometry.block == kBlock && geometry.top_k > 0 &&
                    (geometry.top_k % geometry.block) == 0,
                "only the 128-wide, 4-cell indexer is registered");
        require(geometry.heads == 4 || geometry.heads == 8,
                "qsa_indexer: unregistered indexer head count");
        const int blocks = (keys + geometry.block - 1) / geometry.block;
        const int budget = geometry.top_k / geometry.block;
        auto scope       = workspace.scope();
        Tensor scores    = workspace.alloc(DType::FP32, {std::max(blocks, 1), 1});
        const auto run_bisect = [&](auto heads) {
            constexpr int kHeads = decltype(heads)::value;
            for (int r = 0; r < rows; ++r) {
                qsa_select_kernel<kHeads><<<1, kThreads, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(q.data) +
                        static_cast<std::int64_t>(r) * kHeadDim * geometry.heads,
                    static_cast<const std::int32_t*>(positions.data) + r,
                    static_cast<const std::int32_t*>(table_rows.data), columns_per_row, r,
                    static_cast<const std::int32_t*>(cache.block_tables.data),
                    static_cast<std::int32_t>(cache.block_tables.ne[0]),
                    static_cast<const std::uint8_t*>(cache.indexer_pages.data),
                    static_cast<std::uint32_t*>(mask.data) + static_cast<std::int64_t>(r) * words,
                    words, budget, static_cast<float*>(scores.data), std::max(blocks, 1));
            }
        };
        if (geometry.heads == 4) { run_bisect(std::integral_constant<int, 4>{}); }
        else { run_bisect(std::integral_constant<int, 8>{}); }
        return;
    }

    auto scope             = workspace.scope();
    const int out_stride   = qsa_compact_selected_stride(geometry);
    Tensor selected_blocks = workspace.alloc(DType::I32, {out_stride, rows});
    Tensor selected_counts = workspace.alloc(DType::I32, {rows});
    select_compact_impl(q, positions, table_rows, columns_per_row, geometry, cache, keys, workspace,
                        selected_blocks, selected_counts, stream);
    qsa_detail::qsa_scatter_mask_kernel<<<rows, 256, 0, stream>>>(
        static_cast<const std::int32_t*>(selected_blocks.data),
        static_cast<const std::int32_t*>(selected_counts.data), out_stride, rows, words,
        static_cast<std::uint32_t*>(mask.data));
}

} // namespace sinfer::ops
