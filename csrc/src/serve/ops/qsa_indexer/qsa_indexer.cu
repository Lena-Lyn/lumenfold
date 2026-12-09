#include <cstring>
#include "api/ops/qsa_indexer.h"

#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"
#include "ops/kernel/paged_kv_address.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cstdlib>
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
// Scratch the selection may use for block scores, whatever the context length. Small enough to
// stay in L2 between the scoring kernel that writes it and the cut that reads it four times.
constexpr std::int64_t kSelectScratchBytes = 16LL << 20;
constexpr int kThreads  = kWarps * kWarp;

// Scoring: eight lanes share one block key, two 16-byte loads each, and a warp step covers
// the sixteen pooled keys of one page.
constexpr int kScoreThreads = 128;
constexpr int kScoreLanes   = 8;
constexpr int kScoreGroups  = kWarp / kScoreLanes;          // blocks per warp per unrolled step
constexpr int kScoreUnroll  = 4;
constexpr int kWarpBlocks   = kScoreGroups * kScoreUnroll;  // 16
constexpr int kScoreStep    = kScoreThreads / kWarp * kWarpBlocks;
constexpr int kMinScoreSpan = 4 * kScoreStep;
constexpr int kGroupSize          = 32;
constexpr int kGroupsPerKey       = kHeadDim / kGroupSize; // 4
constexpr int kBlocksPerPage      = kPagedKVPageSize / kBlock; // 16
constexpr int kRawBytesOffset     = 0;
constexpr int kRawScaleBytesOffset = kPagedKVPageSize * kHeadDim; // 8192
constexpr int kPooledBytesOffset  = kRawScaleBytesOffset + kPagedKVPageSize * kGroupsPerKey * static_cast<int>(sizeof(__nv_bfloat16)); // 8704
constexpr int kPooledScaleBytesOffset = kPooledBytesOffset + kBlocksPerPage * kHeadDim; // 10752
constexpr int kPositionsBytesOffset   = kPooledScaleBytesOffset + kBlocksPerPage * kGroupsPerKey * static_cast<int>(sizeof(__nv_bfloat16)); // 10880
constexpr int kPageBytesUsed          = kPositionsBytesOffset + kBlocksPerPage * 4 * static_cast<int>(sizeof(std::int32_t)); // 11136
constexpr int kPageMinBytesOffset     = kPageBytesUsed; // 11136
constexpr int kPageMaxBytesOffset     = kPageMinBytesOffset + kHeadDim * static_cast<int>(sizeof(__nv_bfloat16)); // 11392
constexpr int kPageBoundsMagicOffset  = kPageMaxBytesOffset + kHeadDim * static_cast<int>(sizeof(__nv_bfloat16)); // 11648
constexpr std::uint64_t kQsaPageBoundsMagic = 0x515341424E445331ULL;
constexpr int kPruneMinBlocks         = 8192; // >32K context enables two-stage exact page-bound pruning
constexpr int kMaxSeedPages           = 128;   // up to 2,048 seed blocks in SMEM
constexpr int kUbStepPages            = 8;
constexpr int kScoreStepPages         = kScoreStep / kBlocksPerPage; // 4 pages per CTA step
constexpr int kCutPageMaskPages       = 32768; // 1-bit-per-page SMEM active mask (covers up to 2M tokens)
constexpr int kCutPageMaskWords       = kCutPageMaskPages / kWarp; // 1024 uint32s = 4 KiB
static_assert(kWarpBlocks * kBlock == kPagedKVPageSize, "a warp step reads one page's pooled keys");
static_assert(kPageBoundsMagicOffset + static_cast<int>(sizeof(std::uint64_t)) <=
                  kPagedKVPageSize * kQsaIndexerStorageHeadDim,
              "FP8 raw/pooled keys, scales, positions, and page bounds fit in a page");
static_assert((kPooledBytesOffset % 16) == 0 && (kPooledScaleBytesOffset % 16) == 0 &&
                  (kPositionsBytesOffset % 16) == 0 && (kPageMinBytesOffset % 16) == 0 &&
                  (kPageMaxBytesOffset % 16) == 0 && (kPageBoundsMagicOffset % 16) == 0,
              "aligned offsets within indexer page");

// The cut: radix selection of each row's budget-th largest score, 8 bits per pass.
constexpr int kCutThreads = 512;
constexpr int kCutWarps   = kCutThreads / kWarp;
constexpr int kCutUnroll  = 8; // loads in flight per thread: the cut is latency bound
constexpr int kRadixBits  = 8;
constexpr int kRadixBins  = 1 << kRadixBits;
constexpr int kLaneBins   = kRadixBins / kWarp;

__device__ __forceinline__ bool qsa_row_prunable(int scored, int budget_blocks) {
    return scored > kPruneMinBlocks && scored > budget_blocks && budget_blocks > 0 &&
           budget_blocks <= kMaxSeedPages * kBlocksPerPage;
}

__device__ __forceinline__ bool qsa_page_pruned(float page_ub, float row_thresh) {
    return page_ub >= 0.0F && (page_ub * (1.0F + 1.0e-4F) + 1.0e-5F) < row_thresh;
}

__device__ __forceinline__ std::int64_t indexer_page_base(const std::int32_t* block_table,
                                                          std::int32_t position) {
    const int cell = position % kPagedKVPageSize;
    return paged_kv_element_offset<kQsaIndexerStorageHeadDim, 1>(
        block_table, 0, position - cell, 0);
}

// Raw keys, raw scales, pooled keys, pooled scales, and mRoPE positions occupy disjoint aligned segments.
template <bool Pooled = false>
__device__ __forceinline__ std::int64_t indexer_offset(const std::int32_t* block_table,
                                                       std::int32_t position) {
    const int cell = position % kPagedKVPageSize;
    const auto page = indexer_page_base(block_table, position);
    return page + (Pooled ? kPooledBytesOffset + (cell / kBlock) * kHeadDim
                          : kRawBytesOffset + cell * kHeadDim);
}

template <bool Pooled = false>
__device__ __forceinline__ std::int64_t indexer_scale_offset(const std::int32_t* block_table,
                                                             std::int32_t position) {
    const int cell = position % kPagedKVPageSize;
    const auto page = indexer_page_base(block_table, position);
    return page + (Pooled ? kPooledScaleBytesOffset + (cell / kBlock) * kGroupsPerKey * static_cast<int>(sizeof(__nv_bfloat16))
                          : kRawScaleBytesOffset + cell * kGroupsPerKey * static_cast<int>(sizeof(__nv_bfloat16)));
}

__device__ __forceinline__ void quantize_store_group32_fp8(
    int lane, const float (&v)[kPerLane], std::uint8_t* __restrict__ key_dst,
    __nv_bfloat16* __restrict__ scale_dst) {
    float amax = 0.0F;
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) { amax = fmaxf(amax, fabsf(v[i])); }
    // 8 lanes cover one group of 32 dims.
    amax = fmaxf(amax, __shfl_xor_sync(kFullWarpMask, amax, 4, 8));
    amax = fmaxf(amax, __shfl_xor_sync(kFullWarpMask, amax, 2, 8));
    amax = fmaxf(amax, __shfl_xor_sync(kFullWarpMask, amax, 1, 8));
    const __nv_bfloat16 scale_bf16 = amax > 0.0F ? __float2bfloat16(fmaxf(amax / 448.0F, 1.0e-30F)) : __float2bfloat16(1.0F);
    const float q_scale = __bfloat162float(scale_bf16);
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
    if ((lane & 7) == 0) {
        scale_dst[lane >> 3] = scale_bf16;
    }
}

// Same arithmetic as the engine's rope kernel (ops/kernel/rope.cuh): an accurate `powf` for the
// frequency and `sincosf` for the rotation — the fast intrinsics lose the low-frequency pairs,
// whose angle grows with the position.
__device__ __forceinline__ void rope_sincos(float position, int pair, int rotary_dim, float theta,
                                            float* sine, float* cosine) {
    const float frequency =
        powf(theta, -2.0F * static_cast<float>(pair) / static_cast<float>(rotary_dim));
    sincosf(position * frequency, sine, cosine);
}

// YaRN's form, the arithmetic of rope.cuh's rope_yarn_sincos (which turns the indexer queries):
// the pair's own frequency, the angle in double reduced before sincosf, both coefficients scaled
// by the attention factor.
__device__ __forceinline__ void rope_yarn_sincos(std::int32_t position, int pair,
                                                 const RopeYarn& yarn, float* sine, float* cosine) {
    constexpr double kInvTwoPi = 1.59154943091895336e-01;
    constexpr double kTwoPi    = 6.28318530717958648e+00;
    const double angle  = static_cast<double>(position) * static_cast<double>(yarn.inv_frequency[pair]);
    const float reduced = static_cast<float>(angle - nearbyint(angle * kInvTwoPi) * kTwoPi);
    float s, c;
    sincosf(reduced, &s, &c);
    *sine   = s * yarn.attention_factor;
    *cosine = c * yarn.attention_factor;
}

__device__ __forceinline__ std::int32_t* block_positions(std::uint8_t* plane,
                                                        const std::int32_t* table, int position) {
    const auto page = indexer_page_base(table, position);
    return reinterpret_cast<std::int32_t*>(plane + page + kPositionsBytesOffset) +
           (position % kPagedKVPageSize / kBlock) * 4;
}

// One warp per new column: writes the token's raw indexer key into its cell.
__global__ void qsa_append_raw_kernel(const __nv_bfloat16* __restrict__ keys,
                                      const std::int32_t* __restrict__ positions,
                                      const std::int32_t* __restrict__ table_rows,
                                      std::int32_t columns_per_row,
                                      const std::int32_t* __restrict__ valid_columns,
                                      const std::int32_t* __restrict__ block_tables,
                                      std::int32_t table_stride, std::uint8_t* __restrict__ plane,
                                      int tokens, const std::int32_t* rope_positions,
                                      std::int64_t rope_axis_stride, int rope_axes) {
    const int warp  = static_cast<int>(threadIdx.x) / kWarp;
    const int lane  = static_cast<int>(threadIdx.x) % kWarp;
    const int token = static_cast<int>(blockIdx.x) * kWarps + warp;
    if (token >= tokens) { return; }
    const int row = token / columns_per_row;
    if (valid_columns != nullptr && (token - row * columns_per_row) >= valid_columns[row]) {
        return;
    }
    const int d0                    = lane * kPerLane;
    const std::int32_t* block_table = block_tables + static_cast<std::int64_t>(
                                                         table_rows[row]) *
                                                         table_stride;
    const __nv_bfloat16* src = keys + static_cast<std::int64_t>(token) * kHeadDim + d0;
    float v[kPerLane];
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) { v[i] = __bfloat162float(src[i]); }
    const int position = positions[token];
    std::uint8_t* dst = plane + indexer_offset<false>(block_table, position);
    auto* scale_dst   = reinterpret_cast<__nv_bfloat16*>(plane + indexer_scale_offset<false>(block_table, position));
    quantize_store_group32_fp8(lane, v, dst, scale_dst);
    if (position % kPagedKVPageSize == 0 && lane == 0) {
        *reinterpret_cast<std::uint64_t*>(
            plane + indexer_page_base(block_table, position) + kPageBoundsMagicOffset) = 0ULL;
    }
    if (position % kBlock == 0 && lane < 4) {
        block_positions(plane, block_table, position)[lane] = lane == 3 ? 0 :
            rope_positions[token + (rope_axes == 3 ? lane * rope_axis_stride : 0)];
    }
}

// One warp per new column: if the column completed a block, folds that block's raw keys into the
// separate block key — mean, RMSNorm, rope at the first position. A
// separate launch from the raw writes above: a block's cells can be written by warps of other
// CTAs, and only a launch boundary orders those against this read.
__global__ void qsa_append_fold_kernel(const std::int32_t* __restrict__ positions,
                                       const std::int32_t* __restrict__ table_rows,
                                       std::int32_t columns_per_row,
                                       const std::int32_t* __restrict__ valid_columns,
                                       const std::int32_t* __restrict__ block_tables,
                                       std::int32_t table_stride,
                                       const __nv_bfloat16* __restrict__ key_norm,
                                       std::uint8_t* __restrict__ plane, int tokens,
                                       int rotary_dim, float theta, float eps,
                                       int height_pairs, int width_pairs, RopeYarn yarn,
                                       bool use_yarn) {
    const int warp  = static_cast<int>(threadIdx.x) / kWarp;
    const int lane  = static_cast<int>(threadIdx.x) % kWarp;
    const int token = static_cast<int>(blockIdx.x) * kWarps + warp;
    if (token >= tokens) { return; }
    const int row = token / columns_per_row;
    if (valid_columns != nullptr && (token - row * columns_per_row) >= valid_columns[row]) {
        return;
    }
    const int position = positions[token];
    if ((position + 1) % kBlock != 0) { return; } // the block is still open
    const int d0                    = lane * kPerLane;
    const std::int32_t* block_table = block_tables + static_cast<std::int64_t>(
                                                         table_rows[row]) *
                                                         table_stride;
    const int first = position - (kBlock - 1);
    float value[kPerLane];
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) { value[i] = 0.0F; }
    const int group = lane >> 3;
    for (int c = 0; c < kBlock; ++c) {
        const std::uint8_t* cell = plane + indexer_offset<false>(block_table, first + c) + d0;
        const auto* cell_scales  = reinterpret_cast<const __nv_bfloat16*>(
            plane + indexer_scale_offset<false>(block_table, first + c));
        const float s            = __bfloat162float(cell_scales[group]);
        const std::uint32_t packed = *reinterpret_cast<const std::uint32_t*>(cell);
        std::uint8_t bytes[kPerLane];
        memcpy(bytes, &packed, sizeof(bytes));
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) {
            __nv_fp8_e4m3 q;
            q.__x = bytes[i];
            value[i] += static_cast<float>(q) * s;
        }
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
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) { value[i] *= scale * __bfloat162float(key_norm[d0 + i]); }

    // Split-half NeoX rope at the block's first position; the partner dimension lives in this
    // warp, so a shuffle fetches it.
    const int half = rotary_dim / 2;
    float partner[kPerLane];
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
        const int d      = d0 + i;
        const int mate   = d < half ? d + half : d - half;
        float mate_value = 0.0F;
#pragma unroll
        for (int j = 0; j < kPerLane; ++j) {
            const float candidate = __shfl_sync(0xFFFFFFFFU, value[j], mate / kPerLane);
            if (mate % kPerLane == j) { mate_value = candidate; }
        }
        partner[i] = mate_value;
    }
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
        const int d = d0 + i;
        if (d >= rotary_dim) { continue; }
        const int pair = d < half ? d : d - half;
        float sin_a, cos_a;
        const int axis = pair % 3 == 1 && pair < 3 * height_pairs ? 1 :
                         pair % 3 == 2 && pair < 3 * width_pairs ? 2 : 0;
        const auto* axes = block_positions(plane, block_table, first);
        if (use_yarn) {
            rope_yarn_sincos(axes[axis], pair, yarn, &sin_a, &cos_a);
        } else {
            rope_sincos(static_cast<float>(axes[axis]), pair, rotary_dim, theta, &sin_a, &cos_a);
        }
        value[i] = d < half ? value[i] * cos_a - partner[i] * sin_a
                            : value[i] * cos_a + partner[i] * sin_a;
    }
    std::uint8_t* block_dst = plane + indexer_offset<true>(block_table, first);
    auto* block_scale_dst   = reinterpret_cast<__nv_bfloat16*>(
        plane + indexer_scale_offset<true>(block_table, first));
    quantize_store_group32_fp8(lane, value, block_dst, block_scale_dst);
}

__device__ __forceinline__ __nv_bfloat16 float_to_bf16_down(float x, bool& ok) {
    if (!isfinite(x)) {
        ok = false;
        return __float2bfloat16(0.0F);
    }
    const unsigned bits = __float_as_uint(x);
    if ((bits & 0x7fffffffU) == 0U) { return __float2bfloat16(0.0F); }
    unsigned short hi = static_cast<unsigned short>(bits >> 16);
    if ((bits & 0xffffU) != 0U && (bits >> 31) != 0U) {
        if ((hi & 0x7fffU) >= 0x7f7fU) {
            ok = false;
        } else {
            ++hi;
        }
    }
    if ((hi & 0x7f80U) == 0U) { hi = (bits >> 31) != 0U ? 0x8080U : 0x0000U; }
    __nv_bfloat16 out;
    memcpy(&out, &hi, sizeof(out));
    return out;
}

__device__ __forceinline__ __nv_bfloat16 float_to_bf16_up(float x, bool& ok) {
    if (!isfinite(x)) {
        ok = false;
        return __float2bfloat16(0.0F);
    }
    const unsigned bits = __float_as_uint(x);
    if ((bits & 0x7fffffffU) == 0U) { return __float2bfloat16(0.0F); }
    unsigned short hi = static_cast<unsigned short>(bits >> 16);
    if ((bits & 0xffffU) != 0U && (bits >> 31) == 0U) {
        if ((hi & 0x7fffU) >= 0x7f7fU) {
            ok = false;
        } else {
            ++hi;
        }
    }
    if ((hi & 0x7f80U) == 0U) { hi = (bits >> 31) != 0U ? 0x8000U : 0x0080U; }
    __nv_bfloat16 out;
    memcpy(&out, &hi, sizeof(out));
    return out;
}

// Separate launch after `qsa_append_fold_kernel` so every block on a page has finished
// writing its pooled key. Computes exact per-page min/max bounds over all 16 pooled keys
// when a page closes (pos % 64 == 63) or when speculative rollback updates an already-bounded
// page; incomplete pages keep magic == 0 and are never pruned.
__global__ void qsa_append_bounds_kernel(const std::int32_t* __restrict__ positions,
                                         const std::int32_t* __restrict__ table_rows,
                                         std::int32_t columns_per_row,
                                         const std::int32_t* __restrict__ valid_columns,
                                         const std::int32_t* __restrict__ block_tables,
                                         std::int32_t table_stride,
                                         std::uint8_t* __restrict__ plane, int tokens) {
    const int warp  = static_cast<int>(threadIdx.x) / kWarp;
    const int lane  = static_cast<int>(threadIdx.x) % kWarp;
    const int token = static_cast<int>(blockIdx.x) * kWarps + warp;
    if (token >= tokens) { return; }
    const int row = token / columns_per_row;
    const int row_valid =
        valid_columns != nullptr ? min(columns_per_row, max(0, valid_columns[row]))
                                 : columns_per_row;
    if ((token - row * columns_per_row) >= row_valid) { return; }
    const int position = positions[token];
    if ((position + 1) % kBlock != 0) { return; }

    const int seq_end  = min(tokens, row * columns_per_row + row_valid);
    const int page_idx = position / kPagedKVPageSize;
    bool has_later     = false;
    for (int base = token + 1; base < seq_end; base += kWarp) {
        if (positions[base] / kPagedKVPageSize > page_idx) { break; }
        const int t2 = base + lane;
        if (t2 < seq_end) {
            const int p2 = positions[t2];
            if ((p2 / kPagedKVPageSize) == page_idx && ((p2 + 1) % kBlock) == 0) {
                has_later = true;
            }
        }
    }
    if (__any_sync(kFullWarpMask, has_later)) { return; }

    const std::int32_t* block_table =
        block_tables +
        static_cast<std::int64_t>(table_rows[token / columns_per_row]) * table_stride;
    std::uint8_t* page_ptr = plane + indexer_page_base(block_table, position);
    auto* magic_ptr        = reinterpret_cast<std::uint64_t*>(page_ptr + kPageBoundsMagicOffset);
    const bool page_closed = (position + 1) % kPagedKVPageSize == 0;
    const bool need_bounds =
        __shfl_sync(kFullWarpMask, (page_closed || *magic_ptr == kQsaPageBoundsMagic) ? 1 : 0, 0) != 0;
    if (!need_bounds) { return; }

    const int d0    = lane * kPerLane;
    const int group = lane >> 3;
    float lo[kPerLane];
    float hi[kPerLane];
    bool ok = true;
    for (int b = 0; b < kBlocksPerPage; ++b) {
        const std::uint8_t* kptr = page_ptr + kPooledBytesOffset + b * kHeadDim + d0;
        const auto* sptr         = reinterpret_cast<const __nv_bfloat16*>(
            page_ptr + kPooledScaleBytesOffset +
            b * kGroupsPerKey * static_cast<int>(sizeof(__nv_bfloat16)));
        const float s            = __bfloat162float(sptr[group]);
        const std::uint32_t packed = *reinterpret_cast<const std::uint32_t*>(kptr);
        std::uint8_t bytes[kPerLane];
        memcpy(bytes, &packed, sizeof(bytes));
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) {
            __nv_fp8_e4m3 q;
            q.__x           = bytes[i];
            const float val = static_cast<float>(q) * s;
            if (!isfinite(val)) { ok = false; }
            if (b == 0) {
                lo[i] = hi[i] = val;
            } else {
                lo[i] = fminf(lo[i], val);
                hi[i] = fmaxf(hi[i], val);
            }
        }
    }
    __nv_bfloat16 lo_bf16[kPerLane];
    __nv_bfloat16 hi_bf16[kPerLane];
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
        lo_bf16[i] = float_to_bf16_down(lo[i], ok);
        hi_bf16[i] = float_to_bf16_up(hi[i], ok);
    }
    uint2 lo_pack, hi_pack;
    memcpy(&lo_pack, lo_bf16, sizeof(lo_pack));
    memcpy(&hi_pack, hi_bf16, sizeof(hi_pack));
    *reinterpret_cast<uint2*>(page_ptr + kPageMinBytesOffset + d0 * sizeof(__nv_bfloat16)) = lo_pack;
    *reinterpret_cast<uint2*>(page_ptr + kPageMaxBytesOffset + d0 * sizeof(__nv_bfloat16)) = hi_pack;
    const bool all_ok = __all_sync(kFullWarpMask, ok);
    __syncwarp();
    if (lane == 0) { *magic_ptr = all_ok ? kQsaPageBoundsMagic : 0ULL; }
}

// The first selection, kept as the control behind LUMENFOLD_QSA_SELECT=bisect. One CTA per
// query row: scores every complete block, finds the budget's threshold, and writes the row's
// block bitmask. One warp handles one block at a time. A decode round has one row per sequence,
// so a long history was read by one SM.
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

    const int visible = position + 1;                    // cells 0..position are populated
    const int scored  = visible / kBlock;                // complete blocks
    const int touched = (visible + kBlock - 1) / kBlock; // complete blocks plus the open tail

    for (int w = tid; w < words; w += kThreads) { row_mask[w] = 0U; }
    __syncthreads();
    for (int b = scored + tid; b < touched; b += kThreads) { // the tail is always visible
        atomicOr(&row_mask[b >> 5], 1U << (b & 31));
    }
    if (scored <= budget_blocks) { // the budget covers everything: the selection is the identity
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
    const int group = lane >> 3;
    for (int b = warp; b < scored; b += kWarps) {
        const std::uint8_t* k = plane + indexer_offset<true>(block_table, b * kBlock) + d0;
        const auto* k_scales  = reinterpret_cast<const __nv_bfloat16*>(
            plane + indexer_scale_offset<true>(block_table, b * kBlock));
        const float s         = __bfloat162float(k_scales[group]);
        const std::uint32_t packed = *reinterpret_cast<const std::uint32_t*>(k);
        std::uint8_t bytes[kPerLane];
        memcpy(bytes, &packed, sizeof(bytes));
        float kv[kPerLane];
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) {
            __nv_fp8_e4m3 q;
            q.__x = bytes[i];
            kv[i] = static_cast<float>(q) * s;
        }
        float total = 0.0F;
#pragma unroll
        for (int h = 0; h < Heads; ++h) {
            float dot = 0.0F;
#pragma unroll
            for (int i = 0; i < kPerLane; ++i) { dot += qv[h][i] * kv[i]; }
            dot = warp_reduce_sum(dot);
            total += fmaxf(dot, 0.0F); // rectified per head, as in the reference
        }
        if (lane == 0) { row_scores[b] = total; }
    }
    __syncthreads();

    // Threshold: the budget-th largest score. The scores are non-negative, so their bit patterns
    // order like the floats and 32 counting passes bisect the threshold exactly.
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

    // Everything strictly above the threshold is in; blocks exactly on it fill the remaining
    // budget. Which of several equally scoring blocks gets in is unspecified — the reference
    // breaks those ties by cell index, we by arrival, and the scores are floats.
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
        const int seq_abs   = first_seq + local_seq;
        const std::int64_t seq_r0 =
            static_cast<std::int64_t>(seq_abs) * columns_per_row - row_offset;
        const std::int64_t r0 = seq_r0 + static_cast<std::int64_t>(local_grp) * max_q_tile;
        const std::int64_t seq_lim = seq_r0 + columns_per_row;
        const std::int64_t r1 = min(seq_lim, r0 + max_q_tile);
        r_begin = static_cast<int>(r0 > 0 ? r0 : std::int64_t{0});
        r_end   = static_cast<int>(r1 < row_count ? r1 : static_cast<std::int64_t>(row_count));
    }
}

// Stage 1 of two-stage page-bound pruning (>64K context): computes per-page upper bound
// sum_h max(0, sum_d max(q_{h,d}*min_k_d, q_{h,d}*max_k_d)) for complete bounded pages.
// Unbounded pages (magic != kQsaPageBoundsMagic) conservatively receive +inf.
template <int Heads>
__global__ void __launch_bounds__(kScoreThreads)
    qsa_page_bounds_ub_kernel(const __nv_bfloat16* __restrict__ q,
                              const std::int32_t* __restrict__ positions,
                              const std::int32_t* __restrict__ table_rows,
                              std::int32_t columns_per_row, std::int32_t row_offset,
                              int first_seq, int seq_stride_groups,
                              const std::int32_t* __restrict__ block_tables,
                              std::int32_t table_stride, const std::uint8_t* __restrict__ plane,
                              int row_count, int budget_blocks, int ub_span_pages,
                              float* __restrict__ ub, int ub_stride) {
    constexpr int kMaxQTile = 64 / Heads;
    int r_begin = 0, r_end = 0;
    qsa_cta_row_range(static_cast<int>(blockIdx.y), row_count, columns_per_row, row_offset,
                      first_seq, seq_stride_groups, kMaxQTile, r_begin, r_end);
    if (r_begin >= r_end) { return; }

    int max_pages_needed = 0;
    for (int r = r_begin; r < r_end; ++r) {
        const int scored_r = (positions[r] + 1) / kBlock;
        if (qsa_row_prunable(scored_r, budget_blocks)) {
            max_pages_needed = max(max_pages_needed, scored_r >> 4);
        }
    }
    const int begin_page = static_cast<int>(blockIdx.x) * ub_span_pages;
    if (max_pages_needed == 0 || begin_page >= max_pages_needed) { return; }
    const int end_page = min(begin_page + ub_span_pages, max_pages_needed);

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid / kWarp;
    const int lane     = tid % kWarp;
    const int d0       = lane * kPerLane;
    const int cta_rows = r_end - r_begin;
    const std::int32_t* block_table =
        block_tables +
        static_cast<std::int64_t>(table_rows[(row_offset + r_begin) / columns_per_row]) *
            table_stride;

    constexpr int kRowsPerWarpMax = (kMaxQTile + kWarps - 1) / kWarps; // 4 for H=4, 2 for H=8
    float qv[kRowsPerWarpMax][Heads][kPerLane];
    int my_rows = 0;
    if (cta_rows == 1) {
        my_rows = 1;
        for (int h = 0; h < Heads; ++h) {
            const uint2 packed = *reinterpret_cast<const uint2*>(
                q + (static_cast<std::int64_t>(r_begin) * Heads + h) * kHeadDim + d0);
            const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&packed);
            const float2 f0   = __bfloat1622float2(pairs[0]);
            const float2 f1   = __bfloat1622float2(pairs[1]);
            qv[0][h][0] = f0.x; qv[0][h][1] = f0.y;
            qv[0][h][2] = f1.x; qv[0][h][3] = f1.y;
        }
    } else if (cta_rows == 2) {
        my_rows      = 1;
        const int lr = warp >> 1;
        for (int h = 0; h < Heads; ++h) {
            const uint2 packed = *reinterpret_cast<const uint2*>(
                q + (static_cast<std::int64_t>(r_begin + lr) * Heads + h) * kHeadDim + d0);
            const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&packed);
            const float2 f0   = __bfloat1622float2(pairs[0]);
            const float2 f1   = __bfloat1622float2(pairs[1]);
            qv[0][h][0] = f0.x; qv[0][h][1] = f0.y;
            qv[0][h][2] = f1.x; qv[0][h][3] = f1.y;
        }
    } else {
        for (int lr = warp, slot = 0; lr < cta_rows; lr += kWarps, ++slot) {
            ++my_rows;
            for (int h = 0; h < Heads; ++h) {
                const uint2 packed = *reinterpret_cast<const uint2*>(
                    q + (static_cast<std::int64_t>(r_begin + lr) * Heads + h) * kHeadDim + d0);
                const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&packed);
                const float2 f0   = __bfloat1622float2(pairs[0]);
                const float2 f1   = __bfloat1622float2(pairs[1]);
                qv[slot][h][0] = f0.x; qv[slot][h][1] = f0.y;
                qv[slot][h][2] = f1.x; qv[slot][h][3] = f1.y;
            }
        }
    }

    __shared__ __align__(16) __nv_bfloat16 smem_bounds[2][kUbStepPages][2 * kHeadDim];
    __shared__ std::int8_t smem_valid[3][kUbStepPages];

    const auto check_valid = [&](int slot, int step_p0) {
        if (tid < kUbStepPages) {
            const int p_idx = step_p0 + tid;
            std::int8_t v   = 0;
            if (p_idx < end_page) {
                const std::int32_t phys = block_table[p_idx];
                const std::uint8_t* p_ptr =
                    plane +
                    static_cast<std::int64_t>(phys) * kPagedKVPageSize * kQsaIndexerStorageHeadDim;
                const auto magic =
                    *reinterpret_cast<const std::uint64_t*>(p_ptr + kPageBoundsMagicOffset);
                v = (magic == kQsaPageBoundsMagic) ? 1 : 0;
            }
            smem_valid[slot][tid] = v;
        }
    };
    const auto issue_bounds = [&](int buf, int step_p0, int slot) {
        // 8 pages * 512 B = 4096 B = 256 chunks of 16 B -> 2 iterations across 128 threads.
        for (int c = tid; c < kUbStepPages * 32; c += kScoreThreads) {
            const int p   = c >> 5;
            const int c16 = c & 31;
            const int p_idx = step_p0 + p;
            if (p_idx < end_page && smem_valid[slot][p] != 0) {
                const std::int32_t phys = block_table[p_idx];
                const std::uint8_t* src =
                    plane +
                    static_cast<std::int64_t>(phys) * kPagedKVPageSize * kQsaIndexerStorageHeadDim +
                    kPageMinBytesOffset + c16 * 16;
                cp_async<16, Cache::cg>(&smem_bounds[buf][p][c16 * 8], src);
            }
        }
    };

    check_valid(0, begin_page);
    __syncthreads();
    issue_bounds(0, begin_page, 0);
    cp_commit();
    if (begin_page + kUbStepPages < end_page) { check_valid(1, begin_page + kUbStepPages); }
    cp_wait<0>();
    __syncthreads();

    int iter = 0;
    for (int step_p0 = begin_page; step_p0 < end_page; step_p0 += kUbStepPages, ++iter) {
        const int buf      = iter & 1;
        const int s0       = iter % 3;
        const int s1       = (iter + 1) % 3;
        const int s2       = (iter + 2) % 3;
        const int next_p0  = step_p0 + kUbStepPages;
        if (next_p0 < end_page) {
            issue_bounds(buf ^ 1, next_p0, s1);
            cp_commit();
            if (next_p0 + kUbStepPages < end_page) { check_valid(s2, next_p0 + kUbStepPages); }
        }

        const int p_start = (cta_rows == 1) ? warp : ((cta_rows == 2) ? (warp & 1) : 0);
        const int p_step  = (cta_rows == 1) ? kWarps : ((cta_rows == 2) ? 2 : 1);
        for (int p = p_start; p < kUbStepPages; p += p_step) {
            const int p_idx = step_p0 + p;
            if (p_idx >= end_page) { break; }
            if (smem_valid[s0][p] == 0) {
                if (lane == 0) {
                    if (cta_rows == 1) {
                        ub[static_cast<std::int64_t>(r_begin) * ub_stride + p_idx] = CUDART_INF_F;
                    } else if (cta_rows == 2) {
                        const int r = r_begin + (warp >> 1);
                        if (p_idx < ((positions[r] + 1) / kBlock >> 4)) {
                            ub[static_cast<std::int64_t>(r) * ub_stride + p_idx] = CUDART_INF_F;
                        }
                    } else {
                        for (int lr = warp; lr < cta_rows; lr += kWarps) {
                            const int r        = r_begin + lr;
                            const int scored_r = (positions[r] + 1) / kBlock;
                            if (qsa_row_prunable(scored_r, budget_blocks) && p_idx < (scored_r >> 4)) {
                                ub[static_cast<std::int64_t>(r) * ub_stride + p_idx] =
                                    CUDART_INF_F;
                            }
                        }
                    }
                }
                continue;
            }
            const uint2 lo_pk =
                *reinterpret_cast<const uint2*>(&smem_bounds[buf][p][d0]);
            const uint2 hi_pk =
                *reinterpret_cast<const uint2*>(&smem_bounds[buf][p][kHeadDim + d0]);
            const auto* lo_p2 = reinterpret_cast<const __nv_bfloat162*>(&lo_pk);
            const auto* hi_p2 = reinterpret_cast<const __nv_bfloat162*>(&hi_pk);
            const float2 l0   = __bfloat1622float2(lo_p2[0]);
            const float2 l1   = __bfloat1622float2(lo_p2[1]);
            const float2 h0   = __bfloat1622float2(hi_p2[0]);
            const float2 h1   = __bfloat1622float2(hi_p2[1]);
            const float lo[4] = {l0.x, l0.y, l1.x, l1.y};
            const float hi[4] = {h0.x, h0.y, h1.x, h1.y};

            for (int slot = 0; slot < my_rows; ++slot) {
                const int r =
                    (cta_rows == 1)
                        ? r_begin
                        : ((cta_rows == 2) ? (r_begin + (warp >> 1)) : (r_begin + warp + slot * kWarps));
                float total = 0.0F;
#pragma unroll
                for (int h = 0; h < Heads; ++h) {
                    float dot = 0.0F;
#pragma unroll
                    for (int i = 0; i < kPerLane; ++i) {
                        const float q_val = qv[slot][h][i];
                        dot += fmaxf(q_val * lo[i], q_val * hi[i]);
                    }
                    dot = warp_reduce_sum(dot);
                    total += fmaxf(dot, 0.0F);
                }
                if (lane == 0) {
                    const int scored_r = (positions[r] + 1) / kBlock;
                    if (qsa_row_prunable(scored_r, budget_blocks) && p_idx < (scored_r >> 4)) {
                        ub[static_cast<std::int64_t>(r) * ub_stride + p_idx] =
                            isfinite(total) ? total : CUDART_INF_F;
                    }
                }
            }
        }

        if (next_p0 < end_page) {
            cp_wait<0>();
            __syncthreads();
        }
    }
}

// Stage 2 of two-stage page-bound pruning (>64K context): finds the top seed_pages_count
// pages by UB, scores them exactly into `scores` (marking `ub = -1.0f`), and sets `thresh[row]`
// to the budget_blocks-th largest exact score among those seed blocks.
template <int Heads>
__global__ void __launch_bounds__(kCutThreads)
    qsa_page_threshold_kernel(const __nv_bfloat16* __restrict__ q,
                              const std::int32_t* __restrict__ positions,
                              const std::int32_t* __restrict__ table_rows,
                              std::int32_t columns_per_row, std::int32_t row_offset,
                              const std::int32_t* __restrict__ block_tables,
                              std::int32_t table_stride, const std::uint8_t* __restrict__ plane,
                              int budget_blocks, float* __restrict__ ub, int ub_stride,
                              float* __restrict__ thresh, float* __restrict__ scores,
                              int score_stride) {
    const int row    = static_cast<int>(blockIdx.x);
    const int scored = (positions[row] + 1) / kBlock;
    const int tid    = static_cast<int>(threadIdx.x);
    if (!qsa_row_prunable(scored, budget_blocks)) {
        if (tid == 0) { thresh[row] = 0.0F; }
        return;
    }

    const int pages_scored     = scored >> 4;
    const int div_budget_pages = (budget_blocks + kBlocksPerPage - 1) / kBlocksPerPage;
    const int seed_pages_count = min(pages_scored, min(kMaxSeedPages, max(64, div_budget_pages * 2)));
    float* row_ub              = ub + static_cast<std::int64_t>(row) * ub_stride;
    const auto* ub_bits        = reinterpret_cast<const unsigned*>(row_ub);
    const int lane             = tid % kWarp;
    const int warp             = tid / kWarp;

    __shared__ unsigned histogram[kCutWarps][kRadixBins];
    __shared__ float seed_scores[kMaxSeedPages * kBlocksPerPage];
    __shared__ int seed_pages[kMaxSeedPages];
    __shared__ int seed_count;
    __shared__ unsigned cut_prefix;
    __shared__ unsigned cut_rank;

    const auto radix_select = [&](const unsigned* arr, int count_items, int target_rank) {
        unsigned prefix = 0U, decided = 0U, rank = static_cast<unsigned>(target_rank);
        for (int shift = 32 - kRadixBits; shift >= 0; shift -= kRadixBits) {
            for (int i = tid; i < kCutWarps * kRadixBins; i += kCutThreads) {
                histogram[i / kRadixBins][i % kRadixBins] = 0U;
            }
            __syncthreads();
            for (int base = 0; base < count_items; base += kCutThreads * kCutUnroll) {
                unsigned value[kCutUnroll];
#pragma unroll
                for (int u = 0; u < kCutUnroll; ++u) {
                    const int b = base + u * kCutThreads + tid;
                    value[u]    = b < count_items ? arr[b] : 0U;
                }
#pragma unroll
                for (int u = 0; u < kCutUnroll; ++u) {
                    const int b          = base + u * kCutThreads + tid;
                    const bool counted   = b < count_items && (value[u] & decided) == prefix;
                    const unsigned digit =
                        counted ? (value[u] >> shift) & (kRadixBins - 1) : kRadixBins;
                    const unsigned peers = __match_any_sync(kFullWarpMask, digit);
                    if (counted && lane == __ffs(peers) - 1) {
                        atomicAdd(&histogram[warp][digit], static_cast<unsigned>(__popc(peers)));
                    }
                }
            }
            __syncthreads();
            for (int bin = tid; bin < kRadixBins; bin += kCutThreads) {
                unsigned total = 0U;
#pragma unroll
                for (int w = 0; w < kCutWarps; ++w) { total += histogram[w][bin]; }
                histogram[0][bin] = total;
            }
            __syncthreads();
            if (warp == 0) {
                unsigned count[kLaneBins];
                unsigned sum = 0U;
#pragma unroll
                for (int i = 0; i < kLaneBins; ++i) {
                    count[i] = histogram[0][kRadixBins - 1 - lane * kLaneBins - i];
                    sum += count[i];
                }
                unsigned running = sum;
#pragma unroll
                for (int offset = 1; offset < kWarp; offset <<= 1) {
                    const unsigned other = __shfl_up_sync(kFullWarpMask, running, offset);
                    if (lane >= offset) { running += other; }
                }
                const unsigned crossing = __ballot_sync(kFullWarpMask, running >= rank);
                if (lane == __ffs(crossing) - 1) {
                    unsigned above = running - sum;
#pragma unroll
                    for (int i = 0; i < kLaneBins; ++i) {
                        if (above + count[i] >= rank) {
                            const unsigned bin = kRadixBins - 1 - lane * kLaneBins - i;
                            cut_prefix         = prefix | (bin << shift);
                            cut_rank           = rank - above;
                            break;
                        }
                        above += count[i];
                    }
                }
            }
            __syncthreads();
            prefix = cut_prefix;
            rank   = cut_rank;
            decided |= static_cast<unsigned>(kRadixBins - 1) << shift;
        }
        return prefix;
    };

    bool local_finite_pos = false;
    for (int p = tid; p < pages_scored; p += kCutThreads) {
        const unsigned b = ub_bits[p];
        if (b > 0U && b < 0x7f800000U) { local_finite_pos = true; }
    }
    const bool any_finite_pos = __syncthreads_or(local_finite_pos);
    if (!any_finite_pos) {
        if (tid == 0) { thresh[row] = 0.0F; }
        return;
    }

    const unsigned ub_cut_bits = radix_select(ub_bits, pages_scored, seed_pages_count);
    if (ub_cut_bits >= 0x7f800000U) {
        if (tid == 0) { thresh[row] = 0.0F; }
        return;
    }

    if (tid == 0) { seed_count = 0; }
    __syncthreads();
    for (int p = tid; p < pages_scored; p += kCutThreads) {
        if (ub_bits[p] > ub_cut_bits) {
            const int idx = atomicAdd(&seed_count, 1);
            if (idx < seed_pages_count) { seed_pages[idx] = p; }
        }
    }
    __syncthreads();
    for (int p = tid; p < pages_scored; p += kCutThreads) {
        if (ub_bits[p] == ub_cut_bits) {
            const int idx = atomicAdd(&seed_count, 1);
            if (idx < seed_pages_count) { seed_pages[idx] = p; }
        }
    }
    __syncthreads();
    const int n_seeds = min(seed_count, seed_pages_count);
    if (n_seeds * kBlocksPerPage < budget_blocks) {
        if (tid == 0) { thresh[row] = 0.0F; }
        return;
    }

    const int member   = lane & 7;
    const int blk_slot = lane >> 3;
    const int d0       = member * 16;
    const int group    = member >> 1;

    float qv[Heads <= 4 ? Heads : 1][16];
    uint4 q_raw[Heads > 4 ? Heads : 1][2];
#pragma unroll
    for (int h = 0; h < Heads; ++h) {
        const __nv_bfloat16* src =
            q + (static_cast<std::int64_t>(row) * Heads + h) * kHeadDim + d0;
        const uint4 p0 = load_ldg<uint4>(src);
        const uint4 p1 = load_ldg<uint4>(src + 8);
        if constexpr (Heads <= 4) {
            const auto* b0 = reinterpret_cast<const __nv_bfloat162*>(&p0);
            const auto* b1 = reinterpret_cast<const __nv_bfloat162*>(&p1);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f0          = __bfloat1622float2(b0[j]);
                const float2 f1          = __bfloat1622float2(b1[j]);
                qv[h][2 * j]             = f0.x;
                qv[h][2 * j + 1]         = f0.y;
                qv[h][8 + 2 * j]         = f1.x;
                qv[h][8 + 2 * j + 1]     = f1.y;
            }
        } else {
            q_raw[h][0] = p0;
            q_raw[h][1] = p1;
        }
    }

    const std::int32_t* block_table =
        block_tables +
        static_cast<std::int64_t>(table_rows[(row_offset + row) / columns_per_row]) * table_stride;
    float* row_scores = scores + static_cast<std::int64_t>(row) * score_stride;

    const auto load_seed_step = [&](int step, uint4& out_k, float& out_sc) {
        const int idx           = warp + (step >> 2) * kCutWarps;
        const int s             = ((step & 3) << 2) + blk_slot;
        const int p             = seed_pages[idx];
        const std::int32_t phys = block_table[p];
        const std::uint8_t* p_ptr =
            plane + static_cast<std::int64_t>(phys) * kPagedKVPageSize * kQsaIndexerStorageHeadDim;
        out_k = load_ldg<uint4>(p_ptr + kPooledBytesOffset + s * kHeadDim + d0);
        const auto* sptr = reinterpret_cast<const __nv_bfloat16*>(
            p_ptr + kPooledScaleBytesOffset +
            s * kGroupsPerKey * static_cast<int>(sizeof(__nv_bfloat16)));
        out_sc = __bfloat162float(__ldg(&sptr[group]));
    };

    const int my_pages    = warp < n_seeds ? (n_seeds - 1 - warp) / kCutWarps + 1 : 0;
    const int total_steps = my_pages * 4;
    uint4 cur_k{};
    float cur_sc = 0.0F;
    if (total_steps > 0) { load_seed_step(0, cur_k, cur_sc); }
    for (int step = 0; step < total_steps; ++step) {
        uint4 next_k{};
        float next_sc = 0.0F;
        if (step + 1 < total_steps) { load_seed_step(step + 1, next_k, next_sc); }

        const auto* k_u16 = reinterpret_cast<const std::uint16_t*>(&cur_k);
        float kv[16];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const __half2_raw h2 =
                __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(k_u16[j]), __NV_E4M3);
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
            kv[2 * j]       = f2.x * cur_sc;
            kv[2 * j + 1]   = f2.y * cur_sc;
        }

        float total = 0.0F;
#pragma unroll
        for (int h = 0; h < Heads; ++h) {
            float dot = 0.0F;
            if constexpr (Heads <= 4) {
#pragma unroll
                for (int i = 0; i < 16; ++i) { dot += qv[h][i] * kv[i]; }
            } else {
                const auto* b0 = reinterpret_cast<const __nv_bfloat162*>(&q_raw[h][0]);
                const auto* b1 = reinterpret_cast<const __nv_bfloat162*>(&q_raw[h][1]);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f0 = __bfloat1622float2(b0[j]);
                    const float2 f1 = __bfloat1622float2(b1[j]);
                    dot += f0.x * kv[2 * j] + f0.y * kv[2 * j + 1];
                    dot += f1.x * kv[8 + 2 * j] + f1.y * kv[8 + 2 * j + 1];
                }
            }
            dot = warp_sum<8>(dot);
            total += fmaxf(dot, 0.0F);
        }

        const int idx = warp + (step >> 2) * kCutWarps;
        const int s   = ((step & 3) << 2) + blk_slot;
        const int p   = seed_pages[idx];
        if (member == 0) {
            const int b                           = p * kBlocksPerPage + s;
            row_scores[b]                         = total;
            seed_scores[idx * kBlocksPerPage + s] = total;
        }
        if ((step & 3) == 3 && lane == 0) { row_ub[p] = -1.0F; }
        cur_k  = next_k;
        cur_sc = next_sc;
    }
    __syncthreads();

    const unsigned* seed_bits = reinterpret_cast<const unsigned*>(seed_scores);
    const unsigned lb_bits    = radix_select(seed_bits, n_seeds * kBlocksPerPage, budget_blocks);
    if (tid == 0) { thresh[row] = __uint_as_float(lb_bits); }
}

// Scores spans of a same-sequence tile of query rows into `scores`.
// Uses double-buffered cp.async into swizzled shared memory + SM120 FP8 Tensor Cores
// (m16n8k32.f32.e4m3.e4m3.f32) with exact 2-term power-of-2 BF16 query decomposition and
// per-group-32 scale accumulation, plus optional two-stage page-bound pruning (>64K context).
template <int Heads>
__global__ void __launch_bounds__(kScoreThreads)
    qsa_score_kernel(const __nv_bfloat16* __restrict__ q,
                     const std::int32_t* __restrict__ positions,
                     const std::int32_t* __restrict__ table_rows, std::int32_t columns_per_row,
                     std::int32_t row_offset, int first_seq, int seq_stride_groups,
                     const std::int32_t* __restrict__ block_tables, std::int32_t table_stride,
                     const std::uint8_t* __restrict__ plane, int row_count, int budget_blocks,
                     int span, float* __restrict__ scores, int score_stride,
                     const float* __restrict__ ub = nullptr, int ub_stride = 0,
                     const float* __restrict__ thresh = nullptr) {
    constexpr int kMaxQTile = 64 / Heads;
    int r_begin = 0, r_end = 0;
    qsa_cta_row_range(static_cast<int>(blockIdx.y), row_count, columns_per_row, row_offset,
                      first_seq, seq_stride_groups, kMaxQTile, r_begin, r_end);
    if (r_begin >= r_end) { return; }

    int max_scored = 0;
    for (int r = r_begin; r < r_end; ++r) {
        const int scored_r = (positions[r] + 1) / kBlock;
        if (scored_r > budget_blocks) { max_scored = max(max_scored, scored_r); }
    }
    const int begin = static_cast<int>(blockIdx.x) * span;
    if (max_scored <= budget_blocks || begin >= max_scored) { return; }
    const int end = min(begin + span, max_scored);

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid / kWarp;
    const int lane     = tid % kWarp;
    const int cta_rows = r_end - r_begin;
    const std::int32_t* block_table =
        block_tables +
        static_cast<std::int64_t>(table_rows[(row_offset + r_begin) / columns_per_row]) *
            table_stride;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
    // Pre-Ada scalar fallback for compilation compatibility.
    const int group  = lane / kScoreLanes;
    const int member = lane % kScoreLanes;
    for (int r = r_begin; r < r_end; ++r) {
        const int scored_r = (positions[r] + 1) / kBlock;
        if (scored_r <= budget_blocks || begin >= scored_r) { continue; }
        const int r_end_blk = min(end, scored_r);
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
        for (int first = begin + warp * kWarpBlocks; first < r_end_blk; first += kScoreStep) {
            const int p_idx = first >> 4;
            if (ub != nullptr && qsa_row_prunable(scored_r, budget_blocks) &&
                p_idx < (scored_r >> 4)) {
                const float page_ub = ub[static_cast<std::int64_t>(r) * ub_stride + p_idx];
                if (page_ub < 0.0F || qsa_page_pruned(page_ub, thresh[r])) { continue; }
            }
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
                if (member == 0) { row_scores[blk] = total; }
            }
        }
    }
#else
    const int cta_m        = cta_rows * Heads;
    const int m_tiles_pow2 = cta_m <= 16 ? 1 : (cta_m <= 32 ? 2 : 4);
    const int warps_per_mt = kWarps / m_tiles_pow2;
    const int my_mt        = warp / warps_per_mt;
    const int my_page_sub  = warp % warps_per_mt;
    const int gid          = lane >> 2;
    const int lid          = lane & 3;

    unsigned a_hi[kGroupsPerKey][4];
    unsigned a_lo[kGroupsPerKey][4];
    float sq_hi0[kGroupsPerKey], sq_hi1[kGroupsPerKey];
    float sq_lo0[kGroupsPerKey], sq_lo1[kGroupsPerKey];

    const auto pack_q_half = [&](int g, int m_row, unsigned& reg_hi_0, unsigned& reg_hi_1,
                                 unsigned& reg_lo_0, unsigned& reg_lo_1, float& out_sq_hi,
                                 float& out_sq_lo) {
        const int lr   = m_row / Heads;
        const int head = m_row - lr * Heads;
        float v[8]     = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
        if (lr < cta_rows) {
            const __nv_bfloat16* row_q =
                q + (static_cast<std::int64_t>(r_begin + lr) * Heads + head) * kHeadDim + g * 32;
            const uint2 p0    = *reinterpret_cast<const uint2*>(row_q + 4 * lid);
            const uint2 p1    = *reinterpret_cast<const uint2*>(row_q + 16 + 4 * lid);
            const auto* b0    = reinterpret_cast<const __nv_bfloat162*>(&p0);
            const auto* b1    = reinterpret_cast<const __nv_bfloat162*>(&p1);
            const float2 f00  = __bfloat1622float2(b0[0]);
            const float2 f01  = __bfloat1622float2(b0[1]);
            const float2 f10  = __bfloat1622float2(b1[0]);
            const float2 f11  = __bfloat1622float2(b1[1]);
            v[0] = f00.x; v[1] = f00.y; v[2] = f01.x; v[3] = f01.y;
            v[4] = f10.x; v[5] = f10.y; v[6] = f11.x; v[7] = f11.y;
        }
        float amax = 0.0F;
#pragma unroll
        for (int i = 0; i < 8; ++i) { amax = fmaxf(amax, fabsf(v[i])); }
        amax = fmaxf(amax, __shfl_xor_sync(kFullWarpMask, amax, 1, 4));
        amax = fmaxf(amax, __shfl_xor_sync(kFullWarpMask, amax, 2, 4));
        float sq_h = 0.0F;
        if (amax > 0.0F) {
            int exp = 0;
            frexpf(amax, &exp);
            sq_h = ldexpf(1.0F, max(exp - 8, -110));
        }
        const float inv_sq_h = sq_h > 0.0F ? 1.0F / sq_h : 0.0F;
        std::uint8_t c_hi[8];
        float res[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __nv_fp8x2_storage_t q2 = __nv_cvt_float2_to_fp8x2(
                make_float2(v[2 * i] * inv_sq_h, v[2 * i + 1] * inv_sq_h), __NV_SATFINITE,
                __NV_E4M3);
            c_hi[2 * i]     = static_cast<std::uint8_t>(q2 & 0xffU);
            c_hi[2 * i + 1] = static_cast<std::uint8_t>(q2 >> 8);
            const __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(q2, __NV_E4M3);
            const float2 f2      = __half22float2(*reinterpret_cast<const __half2*>(&h2));
            res[2 * i]           = v[2 * i] - f2.x * sq_h;
            res[2 * i + 1]       = v[2 * i + 1] - f2.y * sq_h;
        }
        memcpy(&reg_hi_0, &c_hi[0], 4);
        memcpy(&reg_hi_1, &c_hi[4], 4);
        out_sq_hi = sq_h;

        float amax_r = 0.0F;
#pragma unroll
        for (int i = 0; i < 8; ++i) { amax_r = fmaxf(amax_r, fabsf(res[i])); }
        amax_r = fmaxf(amax_r, __shfl_xor_sync(kFullWarpMask, amax_r, 1, 4));
        amax_r = fmaxf(amax_r, __shfl_xor_sync(kFullWarpMask, amax_r, 2, 4));
        float sq_l = 0.0F;
        if (amax_r > 0.0F) {
            int exp = 0;
            frexpf(amax_r, &exp);
            sq_l = ldexpf(1.0F, max(exp - 8, -110));
        }
        const float inv_sq_l = sq_l > 0.0F ? 1.0F / sq_l : 0.0F;
        std::uint8_t c_lo[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __nv_fp8x2_storage_t q2 = __nv_cvt_float2_to_fp8x2(
                make_float2(res[2 * i] * inv_sq_l, res[2 * i + 1] * inv_sq_l), __NV_SATFINITE,
                __NV_E4M3);
            c_lo[2 * i]     = static_cast<std::uint8_t>(q2 & 0xffU);
            c_lo[2 * i + 1] = static_cast<std::uint8_t>(q2 >> 8);
        }
        memcpy(&reg_lo_0, &c_lo[0], 4);
        memcpy(&reg_lo_1, &c_lo[4], 4);
        out_sq_lo = sq_l;
    };

#pragma unroll
    for (int g = 0; g < kGroupsPerKey; ++g) {
        const int m_row0 = my_mt * 16 + gid;
        const int m_row1 = m_row0 + 8;
        pack_q_half(g, m_row0, a_hi[g][0], a_hi[g][2], a_lo[g][0], a_lo[g][2], sq_hi0[g],
                    sq_lo0[g]);
        pack_q_half(g, m_row1, a_hi[g][1], a_hi[g][3], a_lo[g][1], a_lo[g][3], sq_hi1[g],
                    sq_lo1[g]);
    }

    __shared__ __align__(16) std::uint8_t smem_k[2][kScoreStepPages * kBlocksPerPage * kHeadDim];
    __shared__ __align__(16) __nv_bfloat16 smem_s[2][kScoreStepPages * kBlocksPerPage * kGroupsPerKey];
    __shared__ std::uint8_t page_state[3][kScoreStepPages];

    const auto compute_page_state = [&](int slot, int s_base) {
        if (tid < kScoreStepPages * 16) {
            const int p          = tid >> 4;
            const int lr         = tid & 15;
            const int page_blk0  = s_base + p * kBlocksPerPage;
            bool need_load      = false;
            if (page_blk0 < end && lr < cta_rows) {
                const int r_abs    = r_begin + lr;
                const int scored_r = (positions[r_abs] + 1) / kBlock;
                if (page_blk0 < scored_r && scored_r > budget_blocks) {
                    const int p_idx = page_blk0 >> 4;
                    if (ub != nullptr && qsa_row_prunable(scored_r, budget_blocks) &&
                        p_idx < (scored_r >> 4)) {
                        const float page_ub =
                            ub[static_cast<std::int64_t>(r_abs) * ub_stride + p_idx];
                        if (page_ub >= 0.0F && !qsa_page_pruned(page_ub, thresh[r_abs])) {
                            need_load = true;
                        }
                    } else {
                        need_load = true;
                    }
                }
            }
            const unsigned ld_mask   = __ballot_sync(kFullWarpMask, need_load);
            const unsigned half_mask = (p & 1) == 0 ? 0x0000ffffU : 0xffff0000U;
            if (lr == 0) {
                page_state[slot][p] = ((ld_mask & half_mask) != 0U) ? 1 : 0;
            }
        }
    };

    const auto issue_cp_async = [&](int buf, int s_base, int slot) {
        const int key_l = tid >> 3;
        const int c16   = tid & 7;
#pragma unroll
        for (int p = 0; p < kScoreStepPages; ++p) {
            if (page_state[slot][p] == 1) {
                const int page_blk0     = s_base + p * kBlocksPerPage;
                const std::int32_t phys = block_table[page_blk0 >> 4];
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
        if (tid < kScoreStepPages * 8) {
            const int p_sc = tid >> 3;
            const int c_sc = tid & 7;
            if (page_state[slot][p_sc] == 1) {
                const int page_blk0     = s_base + p_sc * kBlocksPerPage;
                const std::int32_t phys = block_table[page_blk0 >> 4];
                const std::uint8_t* page_ptr =
                    plane +
                    static_cast<std::int64_t>(phys) * kPagedKVPageSize * kQsaIndexerStorageHeadDim;
                const int blk_sc = page_blk0 + 2 * c_sc;
                __nv_bfloat16* dst_s =
                    &smem_s[buf][p_sc * kBlocksPerPage * kGroupsPerKey + c_sc * 8];
                const std::uint8_t* src_s = page_ptr + kPooledScaleBytesOffset + c_sc * 16;
                cp_async_zfill<16, Cache::cg>(
                    dst_s, blk_sc < end ? src_s : page_ptr + kPooledScaleBytesOffset,
                    blk_sc < end ? 16 : 0);
            }
        }
    };

    compute_page_state(0, begin);
    __syncthreads();
    issue_cp_async(0, begin, 0);
    cp_commit();
    if (begin + kScoreStep < end) { compute_page_state(1, begin + kScoreStep); }
    cp_wait<0>();
    __syncthreads();

    const auto write_score_pair = [&](int lr, int b0, int p_idx, float v0, float v1) {
        if (lr >= cta_rows) { return; }
        const int r_abs    = r_begin + lr;
        const int scored_r = (positions[r_abs] + 1) / kBlock;
        if (scored_r <= budget_blocks || b0 >= scored_r) { return; }
        if (ub != nullptr && qsa_row_prunable(scored_r, budget_blocks) &&
            p_idx < (scored_r >> 4)) {
            const float page_ub = ub[static_cast<std::int64_t>(r_abs) * ub_stride + p_idx];
            if (page_ub < 0.0F || qsa_page_pruned(page_ub, thresh[r_abs])) { return; }
        }
        float* r_scores = scores + static_cast<std::int64_t>(r_abs) * score_stride;
        r_scores[b0]    = v0;
        if (b0 + 1 < scored_r) { r_scores[b0 + 1] = v1; }
    };

    int iter = 0;
    for (int step_base = begin; step_base < end; step_base += kScoreStep, ++iter) {
        const int buf       = iter & 1;
        const int s0        = iter % 3;
        const int s1        = (iter + 1) % 3;
        const int s2        = (iter + 2) % 3;
        const int next_base = step_base + kScoreStep;
        if (next_base < end) {
            issue_cp_async(buf ^ 1, next_base, s1);
            cp_commit();
            if (next_base + kScoreStep < end) {
                compute_page_state(s2, next_base + kScoreStep);
            }
        }

        for (int p = my_page_sub; p < kScoreStepPages; p += warps_per_mt) {
            if (page_state[s0][p] == 0) { continue; }
            const int page_blk0 = step_base + p * kBlocksPerPage;
            const int p_idx     = page_blk0 >> 4;

            const std::uint8_t* k_tile = &smem_k[buf][p * kBlocksPerPage * kHeadDim];
            const __nv_bfloat16* s_tile =
                &smem_s[buf][p * kBlocksPerPage * kGroupsPerKey];

            const uint2 sc0_a = *reinterpret_cast<const uint2*>(&s_tile[(2 * lid) * 4]);
            const uint2 sc0_b = *reinterpret_cast<const uint2*>(&s_tile[(2 * lid + 1) * 4]);
            const uint2 sc1_a = *reinterpret_cast<const uint2*>(&s_tile[(8 + 2 * lid) * 4]);
            const uint2 sc1_b = *reinterpret_cast<const uint2*>(&s_tile[(8 + 2 * lid + 1) * 4]);
            const auto* s0a_p = reinterpret_cast<const __nv_bfloat162*>(&sc0_a);
            const auto* s0b_p = reinterpret_cast<const __nv_bfloat162*>(&sc0_b);
            const auto* s1a_p = reinterpret_cast<const __nv_bfloat162*>(&sc1_a);
            const auto* s1b_p = reinterpret_cast<const __nv_bfloat162*>(&sc1_b);
            const float2 f0a_lo = __bfloat1622float2(s0a_p[0]), f0a_hi = __bfloat1622float2(s0a_p[1]);
            const float2 f0b_lo = __bfloat1622float2(s0b_p[0]), f0b_hi = __bfloat1622float2(s0b_p[1]);
            const float2 f1a_lo = __bfloat1622float2(s1a_p[0]), f1a_hi = __bfloat1622float2(s1a_p[1]);
            const float2 f1b_lo = __bfloat1622float2(s1b_p[0]), f1b_hi = __bfloat1622float2(s1b_p[1]);
            const float sk0_a[4] = {f0a_lo.x, f0a_lo.y, f0a_hi.x, f0a_hi.y};
            const float sk0_b[4] = {f0b_lo.x, f0b_lo.y, f0b_hi.x, f0b_hi.y};
            const float sk1_a[4] = {f1a_lo.x, f1a_lo.y, f1a_hi.x, f1a_hi.y};
            const float sk1_b[4] = {f1b_lo.x, f1b_lo.y, f1b_hi.x, f1b_hi.y};

            float dot0[4] = {0.0F, 0.0F, 0.0F, 0.0F};
            float dot1[4] = {0.0F, 0.0F, 0.0F, 0.0F};
            const int k_idx = (lane & 7) + ((lane >> 4) << 3);
            const int c_off = (lane >> 3) & 1;

#pragma unroll
            for (int g = 0; g < kGroupsPerKey; ++g) {
                const int c_chunk = 2 * g + c_off;
                unsigned b[4];
                ldmatrix_x4(b[0], b[1], b[2], b[3],
                            smem_addr(&k_tile[k_idx * kHeadDim + ((c_chunk ^ (k_idx & 7)) << 4)]));
                float d0_hi[4] = {0.0F, 0.0F, 0.0F, 0.0F};
                float d1_hi[4] = {0.0F, 0.0F, 0.0F, 0.0F};
                float d0_lo[4] = {0.0F, 0.0F, 0.0F, 0.0F};
                float d1_lo[4] = {0.0F, 0.0F, 0.0F, 0.0F};
                mma_fp8_e4m3(d0_hi[0], d0_hi[1], d0_hi[2], d0_hi[3], a_hi[g][0], a_hi[g][1],
                             a_hi[g][2], a_hi[g][3], b[0], b[1]);
                mma_fp8_e4m3(d1_hi[0], d1_hi[1], d1_hi[2], d1_hi[3], a_hi[g][0], a_hi[g][1],
                             a_hi[g][2], a_hi[g][3], b[2], b[3]);
                mma_fp8_e4m3(d0_lo[0], d0_lo[1], d0_lo[2], d0_lo[3], a_lo[g][0], a_lo[g][1],
                             a_lo[g][2], a_lo[g][3], b[0], b[1]);
                mma_fp8_e4m3(d1_lo[0], d1_lo[1], d1_lo[2], d1_lo[3], a_lo[g][0], a_lo[g][1],
                             a_lo[g][2], a_lo[g][3], b[2], b[3]);

                dot0[0] += sk0_a[g] * (sq_hi0[g] * d0_hi[0] + sq_lo0[g] * d0_lo[0]);
                dot0[1] += sk0_b[g] * (sq_hi0[g] * d0_hi[1] + sq_lo0[g] * d0_lo[1]);
                dot0[2] += sk0_a[g] * (sq_hi1[g] * d0_hi[2] + sq_lo1[g] * d0_lo[2]);
                dot0[3] += sk0_b[g] * (sq_hi1[g] * d0_hi[3] + sq_lo1[g] * d0_lo[3]);
                dot1[0] += sk1_a[g] * (sq_hi0[g] * d1_hi[0] + sq_lo0[g] * d1_lo[0]);
                dot1[1] += sk1_b[g] * (sq_hi0[g] * d1_hi[1] + sq_lo0[g] * d1_lo[1]);
                dot1[2] += sk1_a[g] * (sq_hi1[g] * d1_hi[2] + sq_lo1[g] * d1_lo[2]);
                dot1[3] += sk1_b[g] * (sq_hi1[g] * d1_hi[3] + sq_lo1[g] * d1_lo[3]);
            }

            float s0_a = fmaxf(dot0[0], 0.0F), s0_b = fmaxf(dot0[1], 0.0F);
            float s0_c = fmaxf(dot0[2], 0.0F), s0_d = fmaxf(dot0[3], 0.0F);
            float s1_a = fmaxf(dot1[0], 0.0F), s1_b = fmaxf(dot1[1], 0.0F);
            float s1_c = fmaxf(dot1[2], 0.0F), s1_d = fmaxf(dot1[3], 0.0F);

            const auto reduce_heads = [&](float& x) {
                x += __shfl_xor_sync(kFullWarpMask, x, 4);
                x += __shfl_xor_sync(kFullWarpMask, x, 8);
                if constexpr (Heads == 8) { x += __shfl_xor_sync(kFullWarpMask, x, 16); }
            };
            reduce_heads(s0_a); reduce_heads(s0_b); reduce_heads(s0_c); reduce_heads(s0_d);
            reduce_heads(s1_a); reduce_heads(s1_b); reduce_heads(s1_c); reduce_heads(s1_d);

            if (gid == 0 || (Heads == 4 && gid == 4)) {
                const int tok_even =
                    Heads == 4 ? (my_mt * 4 + (gid == 0 ? 0 : 1)) : (my_mt * 2);
                const int tok_odd = tok_even + (Heads == 4 ? 2 : 1);
                write_score_pair(tok_even, page_blk0 + 2 * lid, p_idx, s0_a, s0_b);
                write_score_pair(tok_even, page_blk0 + 8 + 2 * lid, p_idx, s1_a, s1_b);
                write_score_pair(tok_odd, page_blk0 + 2 * lid, p_idx, s0_c, s0_d);
                write_score_pair(tok_odd, page_blk0 + 8 + 2 * lid, p_idx, s1_c, s1_d);
            }
        }

        if (next_base < end) {
            cp_wait<0>();
            __syncthreads();
        }
    }
#endif
}

// One CTA per query row. The scores are non-negative, so their bit patterns order like the
// floats, and four 8-bit radix passes find the budget-th largest exactly. Blocks above it are
// in; blocks equal to it fill the rest of the budget in block order, the reference's tie order.
__global__ void __launch_bounds__(kCutThreads)
    qsa_cut_kernel(const std::int32_t* __restrict__ positions, std::uint32_t* __restrict__ mask,
                   int words, int budget_blocks, const float* __restrict__ scores,
                   int score_stride, const float* __restrict__ ub = nullptr, int ub_stride = 0,
                   const float* __restrict__ thresh = nullptr) {
    const int row          = static_cast<int>(blockIdx.x);
    const int visible      = positions[row] + 1;
    const int scored       = visible / kBlock;
    const int touched      = (visible + kBlock - 1) / kBlock;
    const int pages_scored = scored >> 4;
    const int tid          = static_cast<int>(threadIdx.x);
    const int lane         = tid % kWarp;
    const int warp         = tid / kWarp;
    const bool covered     = scored <= budget_blocks; // the selection is the identity
    std::uint32_t* row_mask = mask + static_cast<std::int64_t>(row) * words;
    const auto* bits =
        reinterpret_cast<const unsigned*>(scores + static_cast<std::int64_t>(row) * score_stride);

    __shared__ unsigned histogram[kCutWarps][kRadixBins];
    __shared__ unsigned active_page_bits[kCutPageMaskWords];
    __shared__ unsigned cut_prefix;
    __shared__ unsigned cut_rank;
    __shared__ int warp_ties[kCutWarps];

    const float* row_ub   = ub != nullptr ? ub + static_cast<std::int64_t>(row) * ub_stride : nullptr;
    float row_thresh      = 0.0F;
    bool prune_active     = false;
    if (!covered && row_ub != nullptr && thresh != nullptr && qsa_row_prunable(scored, budget_blocks)) {
        row_thresh = thresh[row];
        if (row_thresh > 0.0F) {
            prune_active          = true;
            const int mask_pages  = min(pages_scored, kCutPageMaskPages);
            const int mask_words  = (mask_pages + 31) / 32;
            for (int pw = warp; pw < mask_words; pw += kCutWarps) {
                const int p         = pw * kWarp + lane;
                bool active         = false;
                if (p < mask_pages) {
                    active = !qsa_page_pruned(row_ub[p], row_thresh);
                }
                const unsigned mask32 = __ballot_sync(kFullWarpMask, active);
                if (lane == 0) { active_page_bits[pw] = mask32; }
            }
        }
    }

    unsigned threshold = 0U;
    unsigned ties_in   = 0U; // blocks equal to the threshold that the budget admits
    if (!covered) {
        const int mask_pages = min(pages_scored, kCutPageMaskPages);
        const int mask_words = (mask_pages + 31) / 32;
        unsigned prefix = 0U, decided = 0U, rank = static_cast<unsigned>(budget_blocks);
        for (int shift = 32 - kRadixBits; shift >= 0; shift -= kRadixBits) {
            for (int i = tid; i < kCutWarps * kRadixBins; i += kCutThreads) {
                histogram[i / kRadixBins][i % kRadixBins] = 0U;
            }
            __syncthreads();
            const auto count_warp_value = [&](bool live, unsigned val) {
                const bool counted = live && (val & decided) == prefix;
                const unsigned digit =
                    counted ? (val >> shift) & (kRadixBins - 1) : kRadixBins;
                // One shared atomic per distinct digit in the warp: the high digits of
                // similar scores collide.
                const unsigned peers = __match_any_sync(kFullWarpMask, digit);
                if (counted && lane == __ffs(peers) - 1) {
                    atomicAdd(&histogram[warp][digit], static_cast<unsigned>(__popc(peers)));
                }
            };
            if (!prune_active) {
                for (int base = 0; base < scored; base += kCutThreads * kCutUnroll) {
                    unsigned value[kCutUnroll];
#pragma unroll
                    for (int u = 0; u < kCutUnroll; ++u) {
                        const int b = base + u * kCutThreads + tid;
                        value[u]    = b < scored ? bits[b] : 0U;
                    }
#pragma unroll
                    for (int u = 0; u < kCutUnroll; ++u) {
                        const int b = base + u * kCutThreads + tid;
                        count_warp_value(b < scored, value[u]);
                    }
                }
            } else {
                for (int pw = warp; pw < mask_words; pw += kCutWarps) {
                    unsigned w_act = active_page_bits[pw];
                    while (w_act != 0U) {
                        unsigned vals[4];
                        bool lives[4];
#pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            lives[u] = false;
                            vals[u]  = 0U;
                            if (w_act != 0U) {
                                const int b0 = __ffs(w_act) - 1;
                                w_act &= w_act - 1U;
                                const int p0 = pw * 32 + b0;
                                int p1       = -1;
                                if (w_act != 0U) {
                                    const int b1 = __ffs(w_act) - 1;
                                    w_act &= w_act - 1U;
                                    p1 = pw * 32 + b1;
                                }
                                const int blk =
                                    (lane < 16) ? (p0 * kBlocksPerPage + lane)
                                                : (p1 >= 0 ? p1 * kBlocksPerPage + (lane - 16) : -1);
                                if (blk >= 0) {
                                    lives[u] = true;
                                    vals[u]  = bits[blk];
                                }
                            }
                        }
#pragma unroll
                        for (int u = 0; u < 4; ++u) { count_warp_value(lives[u], vals[u]); }
                    }
                }
                for (int p = kCutPageMaskPages + warp; p < pages_scored; p += kCutWarps) {
                    if (qsa_page_pruned(row_ub[p], row_thresh)) { continue; }
                    const bool live   = lane < kBlocksPerPage;
                    const unsigned v  = live ? bits[p * kBlocksPerPage + lane] : 0U;
                    count_warp_value(live, v);
                }
                if (warp == 0) {
                    const int tail_blk = pages_scored * kBlocksPerPage + lane;
                    const bool live    = tail_blk < scored;
                    const unsigned v   = live ? bits[tail_blk] : 0U;
                    count_warp_value(live, v);
                }
            }
            __syncthreads();
            for (int bin = tid; bin < kRadixBins; bin += kCutThreads) {
                unsigned total = 0U;
#pragma unroll
                for (int w = 0; w < kCutWarps; ++w) { total += histogram[w][bin]; }
                histogram[0][bin] = total;
            }
            __syncthreads();
            if (warp == 0) {
                // Lane l holds bins 255-8l down to 248-8l; the scan runs from the largest bin.
                unsigned count[kLaneBins];
                unsigned sum = 0U;
#pragma unroll
                for (int i = 0; i < kLaneBins; ++i) {
                    count[i] = histogram[0][kRadixBins - 1 - lane * kLaneBins - i];
                    sum += count[i];
                }
                unsigned running = sum;
#pragma unroll
                for (int offset = 1; offset < kWarp; offset <<= 1) {
                    const unsigned other = __shfl_up_sync(kFullWarpMask, running, offset);
                    if (lane >= offset) { running += other; }
                }
                const unsigned crossing = __ballot_sync(kFullWarpMask, running >= rank);
                if (lane == __ffs(crossing) - 1) {
                    unsigned above = running - sum;
#pragma unroll
                    for (int i = 0; i < kLaneBins; ++i) {
                        if (above + count[i] >= rank) {
                            const unsigned bin = kRadixBins - 1 - lane * kLaneBins - i;
                            cut_prefix         = prefix | (bin << shift);
                            cut_rank           = rank - above;
                            break;
                        }
                        above += count[i];
                    }
                }
            }
            __syncthreads();
            prefix = cut_prefix;
            rank   = cut_rank;
            decided |= static_cast<unsigned>(kRadixBins - 1) << shift;
        }
        threshold = prefix;
        ties_in   = rank;
    }

    // Each warp writes a contiguous run of words; lane l of word w reads block 32w + l.
    // Every word w covers two consecutive 16-block pages: 2w (lanes 0..15) and 2w + 1 (16..31).
    const int per_warp = (words + kCutWarps - 1) / kCutWarps;
    const int w_begin  = min(words, warp * per_warp);
    const int w_end    = min(words, w_begin + per_warp);
    const auto word_two_bits = [&](int w) -> unsigned {
        if (w >= w_end) { return 0U; }
        if (!prune_active) { return 3U; }
        const int p0 = 2 * w;
        if (p0 + 1 >= pages_scored) {
            unsigned b0 = 1U;
            if (p0 < pages_scored) {
                b0 = p0 < kCutPageMaskPages
                         ? ((active_page_bits[p0 >> 5] >> (p0 & 31)) & 1U)
                         : (!qsa_page_pruned(row_ub[p0], row_thresh) ? 1U : 0U);
            }
            return b0 | 2U;
        }
        if (p0 + 1 < kCutPageMaskPages) {
            return (active_page_bits[w >> 4] >> ((w & 15) * 2)) & 3U;
        }
        return (!qsa_page_pruned(row_ub[p0], row_thresh) ? 1U : 0U) |
               (!qsa_page_pruned(row_ub[p0 + 1], row_thresh) ? 2U : 0U);
    };
    unsigned tie_rank = 0U; // ties in the words before this one
    if (!covered) {
        unsigned ties = 0U;
        for (int w0 = w_begin; w0 < w_end; w0 += kCutUnroll) {
            unsigned two_bits[kCutUnroll];
            unsigned value[kCutUnroll];
#pragma unroll
            for (int u = 0; u < kCutUnroll; ++u) {
                const int w            = w0 + u;
                two_bits[u]            = word_two_bits(w);
                const bool lane_active = ((two_bits[u] >> (lane >> 4)) & 1U) != 0U;
                const int b            = w * kWarp + lane;
                value[u]               = (lane_active && b < scored) ? bits[b] : 0U;
            }
#pragma unroll
            for (int u = 0; u < kCutUnroll; ++u) {
                if (two_bits[u] == 0U) { continue; }
                const bool lane_active = ((two_bits[u] >> (lane >> 4)) & 1U) != 0U;
                const int b            = (w0 + u) * kWarp + lane;
                ties += __popc(__ballot_sync(
                    kFullWarpMask, lane_active && b < scored && value[u] == threshold));
            }
        }
        if (lane == 0) { warp_ties[warp] = static_cast<int>(ties); }
        __syncthreads();
        for (int w = 0; w < warp; ++w) { tie_rank += static_cast<unsigned>(warp_ties[w]); }
    }
    for (int w0 = w_begin; w0 < w_end; w0 += kCutUnroll) {
        unsigned two_bits[kCutUnroll];
        unsigned value[kCutUnroll];
#pragma unroll
        for (int u = 0; u < kCutUnroll; ++u) {
            const int w            = w0 + u;
            two_bits[u]            = word_two_bits(w);
            const bool lane_active = ((two_bits[u] >> (lane >> 4)) & 1U) != 0U;
            const int b            = w * kWarp + lane;
            value[u]               = (!covered && lane_active && b < scored) ? bits[b] : 0U;
        }
#pragma unroll
        for (int u = 0; u < kCutUnroll; ++u) {
            const int w = w0 + u;
            if (w >= w_end) { break; } // uniform across the warp
            if (two_bits[u] == 0U) {
                if (lane == 0) { row_mask[w] = 0U; }
                continue;
            }
            const bool lane_active = ((two_bits[u] >> (lane >> 4)) & 1U) != 0U;
            const int b            = w * kWarp + lane;
            const bool complete    = b < scored;
            unsigned word =
                __ballot_sync(kFullWarpMask,
                              complete && lane_active && (covered || value[u] > threshold)) |
                __ballot_sync(kFullWarpMask, !complete && b < touched); // the open tail
            unsigned tied = __ballot_sync(
                kFullWarpMask, complete && !covered && lane_active && value[u] == threshold);
            const unsigned count = static_cast<unsigned>(__popc(tied));
            const unsigned quota = ties_in > tie_rank ? ties_in - tie_rank : 0U;
            if (quota >= count) {
                word |= tied;
            } else {
                for (unsigned i = 0; i < quota; ++i) { // the lowest `quota` tied blocks
                    word |= tied & (0U - tied);
                    tied &= tied - 1U;
                }
            }
            tie_rank += count;
            if (lane == 0) { row_mask[w] = word; }
        }
    }
}

int multiprocessors() {
    int device = 0, sms = 0;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) {
        return 1;
    }
    return std::max(sms, 1);
}

// Blocks per scoring CTA: enough CTAs to cover the GPU twice, each scoring at least four steps.
int score_span(int rows, std::int64_t blocks) {
    const std::int64_t wanted = std::max<std::int64_t>(1, (2 * multiprocessors() + rows - 1) / rows);
    const std::int64_t most   = std::max<std::int64_t>(1, (blocks + kMinScoreSpan - 1) / kMinScoreSpan);
    const std::int64_t splits = std::min(wanted, most);
    const std::int64_t span   = (blocks + splits - 1) / splits;
    return static_cast<int>((span + kScoreStep - 1) / kScoreStep * kScoreStep);
}

// One CTA per tile of query rows: the tile's mask words are OR-ed in shared memory, then each
// thread lists the set bits of a contiguous run of words from its place in the CTA's prefix
// sum, so the list ascends.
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

std::int32_t qsa_select_row_tile(std::int32_t rows, std::int32_t keys,
                                 const QsaIndexerGeometry& geometry) noexcept {
    // The block scores are per query row, so the scratch would grow as rows x blocks: 512 MB for
    // a 2,048-column chunk over a 262k context. The rows are independent, so the selection runs
    // in tiles and the plan reserves one tile.
    const std::int64_t blocks = (keys + geometry.block - 1) / geometry.block;
    if (blocks <= 0) { return rows > 0 ? rows : 1; }
    const std::int64_t tile = kSelectScratchBytes / (blocks * static_cast<std::int64_t>(sizeof(float)));
    const std::int64_t clamped = std::max<std::int64_t>(1, std::min<std::int64_t>(tile, rows));
    return static_cast<std::int32_t>(clamped);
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

int ub_span(int y_groups, int pages) {
    const std::int64_t wanted =
        std::max<std::int64_t>(1, (2 * multiprocessors() + y_groups - 1) / y_groups);
    const std::int64_t most   = std::max<std::int64_t>(1, (pages + kUbStepPages - 1) / kUbStepPages);
    const std::int64_t splits = std::min(wanted, most);
    const std::int64_t span   = (pages + splits - 1) / splits;
    return static_cast<int>((span + kUbStepPages - 1) / kUbStepPages * kUbStepPages);
}

std::size_t qsa_indexer_select_workspace_capacity_bytes(std::int32_t rows, std::int32_t keys,
                                                        const QsaIndexerGeometry& geometry) {
    require(rows >= 0 && keys >= 0 && geometry.block > 0, "workspace geometry must be positive");
    const auto round_up = [](std::size_t bytes) { return (bytes + 255U) / 256U * 256U; };
    const std::size_t blocks =
        static_cast<std::size_t>((keys + geometry.block - 1) / geometry.block);
    const auto max_rows   = static_cast<std::size_t>(std::max(rows, 1));
    const auto scratch    = static_cast<std::size_t>(kSelectScratchBytes);
    const auto tile       = static_cast<std::size_t>(qsa_select_row_tile(rows, keys, geometry));
    const auto max_scores = std::max(round_up(tile * blocks * sizeof(float)),
                                     round_up(std::min(scratch, max_rows * blocks * sizeof(float))));
    std::size_t total     = max_scores + 256U;
    const int budget      = geometry.top_k / geometry.block;
    if (blocks > static_cast<std::size_t>(kPruneMinBlocks) && budget > 0 &&
        blocks > static_cast<std::size_t>(budget) && budget <= kMaxSeedPages * kBlocksPerPage) {
        const std::size_t pages = blocks / kBlocksPerPage;
        const auto max_ub       = std::max(
            round_up(tile * pages * sizeof(float)),
            round_up(std::min(scratch / kBlocksPerPage, max_rows * pages * sizeof(float))));
        const auto max_prune_tile = std::min(
            max_rows, std::max<std::size_t>(
                          1, scratch / (static_cast<std::size_t>(kPruneMinBlocks + 1) * sizeof(float))));
        total += max_ub + round_up(max_prune_tile * sizeof(float));
    }
    return total;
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
            "indexer pages must hold FP8 separate raw and pooled keys");
    require(cache.block_tables.data != nullptr, "the cache view has no block tables");
    const int tokens = static_cast<int>(keys.ne[1]);
    if (tokens == 0) { return; }
    require(positions.ne[0] == tokens, "positions must match the columns");
    const Tensor& rope = rope_positions.data ? rope_positions : positions;
    require(rope.dtype == DType::I32 && rope.ne[0] == tokens &&
                (rope.ne[1] == 1 || rope.ne[1] == 3) && rope.ne[2] == 1 && rope.ne[3] == 1 &&
                rope.nb[0] == sizeof(std::int32_t), "rope positions must be I32 [T] or [T,3]");
    require(geometry.mrope_height >= 0 && geometry.mrope_width >= 0 &&
                geometry.mrope_height <= (geometry.rotary_dim / 2 + 1) / 3 &&
                geometry.mrope_width <= geometry.rotary_dim / 6, "invalid mRoPE sections");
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
    qsa_append_raw_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(keys.data),
        static_cast<const std::int32_t*>(positions.data),
        static_cast<const std::int32_t*>(table_rows.data), columns_per_row, valid_ptr,
        static_cast<const std::int32_t*>(cache.block_tables.data), cache.block_tables.ne[0],
        static_cast<std::uint8_t*>(cache.indexer_pages.data), tokens,
        static_cast<const std::int32_t*>(rope.data), rope.nb[1] / sizeof(std::int32_t), rope.ne[1]);
    qsa_append_fold_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<const std::int32_t*>(positions.data),
        static_cast<const std::int32_t*>(table_rows.data), columns_per_row, valid_ptr,
        static_cast<const std::int32_t*>(cache.block_tables.data), cache.block_tables.ne[0],
        static_cast<const __nv_bfloat16*>(key_norm.data),
        static_cast<std::uint8_t*>(cache.indexer_pages.data), tokens, geometry.rotary_dim,
        geometry.rope_theta, geometry.rms_eps, geometry.mrope_height, geometry.mrope_width,
        geometry.yarn != nullptr ? *geometry.yarn : RopeYarn{}, geometry.yarn != nullptr);
    qsa_append_bounds_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<const std::int32_t*>(positions.data),
        static_cast<const std::int32_t*>(table_rows.data), columns_per_row, valid_ptr,
        static_cast<const std::int32_t*>(cache.block_tables.data), cache.block_tables.ne[0],
        static_cast<std::uint8_t*>(cache.indexer_pages.data), tokens);
}

void qsa_indexer_select(const Tensor& q, const Tensor& positions, const Tensor& table_rows,
                        std::int32_t columns_per_row, const QsaIndexerGeometry& geometry,
                        PagedKVBatchLayerView cache, std::int32_t keys, WorkspaceArena& workspace,
                        Tensor& mask, cudaStream_t stream) {
    require(geometry.head_dim == kHeadDim && geometry.block == kBlock,
            "only the 128-wide, 4-cell indexer is registered");
    require(q.dtype == DType::BF16 && positions.dtype == DType::I32 &&
                table_rows.dtype == DType::I32 && mask.dtype == DType::I32,
            "select tensor dtypes are wrong");
    require(cache.indexer_pages.data != nullptr, "the cache carries no indexer plane");
    require(cache.indexer_pages.dtype == DType::FP8_E4M3FN &&
                cache.indexer_pages.ne[0] == kQsaIndexerStorageHeadDim &&
                cache.indexer_pages.ne[1] == kPagedKVPageSize,
            "indexer pages must hold FP8 separate raw and pooled keys");
    require(q.ne[0] == kHeadDim && q.ne[1] == geometry.heads, "q must be [head_dim, heads, rows]");
    require(geometry.heads == 4 || geometry.heads == 8, "qsa_indexer: unregistered indexer head count");
    const int rows = static_cast<int>(q.ne[2]);
    if (rows == 0) { return; }
    const int words = qsa_block_mask_words(keys, geometry.block);
    require(mask.ne[0] == words && mask.ne[1] == rows, "mask must be [words, rows]");
    require(positions.ne[0] == rows, "positions must match the query rows");
    require(table_rows.data != nullptr && columns_per_row > 0 &&
                (rows + columns_per_row - 1) / columns_per_row <=
                    static_cast<std::int32_t>(table_rows.ne[0]),
            "table rows must cover every query row's sequence");
    const int blocks  = (keys + geometry.block - 1) / geometry.block;
    const int tile    = qsa_select_row_tile(rows, keys, geometry);
    Tensor scores     = workspace.alloc(DType::FP32, {blocks, tile});
    const auto stride = static_cast<int>(blocks);
    const int budget  = geometry.top_k / geometry.block;
    // LUMENFOLD_QSA_SELECT=bisect runs the one-CTA-per-row control.
    static const bool bisect = [] {
        const char* value = std::getenv("LUMENFOLD_QSA_SELECT");
        return value != nullptr && std::string(value) == "bisect";
    }();
    const bool use_prune = !bisect && blocks > kPruneMinBlocks && budget > 0 && blocks > budget &&
                           budget <= kMaxSeedPages * kBlocksPerPage;
    const int pages = use_prune ? (blocks / kBlocksPerPage) : 0;
    Tensor ub       = use_prune ? workspace.alloc(DType::FP32, {pages, tile}) : Tensor{};
    Tensor thresh   = use_prune ? workspace.alloc(DType::FP32, {tile}) : Tensor{};
    // Wait on sequence boundaries when a sequence exceeds one warp-MMA Q tile (16 for 4H, 8 for 8H),
    // ensuring every scoring CTA only touches rows from a single sequence.
    const int max_q_tile    = 64 / geometry.heads;
    const bool clamp_to_seq = columns_per_row > max_q_tile;

    const auto launch = [&](auto heads, int first, int count) {
        constexpr int kHeads = decltype(heads)::value;
        const auto* q_rows = static_cast<const __nv_bfloat16*>(q.data) +
                             static_cast<std::int64_t>(first) * kHeadDim * geometry.heads;
        const auto* row_positions   = static_cast<const std::int32_t*>(positions.data) + first;
        const auto* table_rows_ptr  = static_cast<const std::int32_t*>(table_rows.data);
        const auto* tables          = static_cast<const std::int32_t*>(cache.block_tables.data);
        const auto table_stride     = static_cast<std::int32_t>(cache.block_tables.ne[0]);
        const auto* plane           = static_cast<const std::uint8_t*>(cache.indexer_pages.data);
        auto* row_mask = static_cast<std::uint32_t*>(mask.data) + static_cast<std::int64_t>(first) * words;
        auto* row_scores = static_cast<float*>(scores.data);
        if (bisect) {
            qsa_select_kernel<kHeads><<<count, kThreads, 0, stream>>>(
                q_rows, row_positions, table_rows_ptr, columns_per_row, first, tables,
                table_stride, plane, row_mask, words, budget, row_scores, stride);
            return;
        }
        const int first_seq         = first / columns_per_row;
        const int last_seq          = (first + count - 1) / columns_per_row;
        const int seq_stride_groups = (first_seq == last_seq) ? 0 : 1;
        const int y_groups =
            seq_stride_groups == 0 ? ((count + max_q_tile - 1) / max_q_tile)
                                   : (last_seq - first_seq + 1);
        float* ub_ptr     = use_prune ? static_cast<float*>(ub.data) : nullptr;
        float* thresh_ptr = use_prune ? static_cast<float*>(thresh.data) : nullptr;
        if (use_prune) {
            const int ub_span_p = ub_span(y_groups, pages);
            const dim3 ub_grid((pages + ub_span_p - 1) / ub_span_p, y_groups);
            qsa_page_bounds_ub_kernel<kHeads><<<ub_grid, kScoreThreads, 0, stream>>>(
                q_rows, row_positions, table_rows_ptr, columns_per_row, first, first_seq,
                seq_stride_groups, tables, table_stride, plane, count, budget, ub_span_p, ub_ptr,
                pages);
            qsa_page_threshold_kernel<kHeads><<<count, kCutThreads, 0, stream>>>(
                q_rows, row_positions, table_rows_ptr, columns_per_row, first, tables,
                table_stride, plane, budget, ub_ptr, pages, thresh_ptr, row_scores, stride);
        }
        const int span = score_span(y_groups, blocks);
        const dim3 grid((blocks + span - 1) / span, y_groups);
        qsa_score_kernel<kHeads><<<grid, kScoreThreads, 0, stream>>>(
            q_rows, row_positions, table_rows_ptr, columns_per_row, first, first_seq,
            seq_stride_groups, tables, table_stride, plane, count, budget, span, row_scores,
            stride, ub_ptr, pages, thresh_ptr);
        qsa_cut_kernel<<<count, kCutThreads, 0, stream>>>(
            row_positions, row_mask, words, budget, row_scores, stride, ub_ptr, pages, thresh_ptr);
    };
    for (int first = 0; first < rows;) {
        int count = std::min(tile, rows - first);
        if (clamp_to_seq) {
            const int seq_end = (first / columns_per_row + 1) * columns_per_row;
            count             = std::min(count, seq_end - first);
        }
        switch (geometry.heads) {
        case 4: launch(std::integral_constant<int, 4>{}, first, count); break;
        case 8: launch(std::integral_constant<int, 8>{}, first, count); break;
        default: throw std::invalid_argument("qsa_indexer: unregistered indexer head count");
        }
        first += count;
    }
}

} // namespace sinfer::ops
