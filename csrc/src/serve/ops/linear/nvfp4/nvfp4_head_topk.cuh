#pragma once

// Persistent fused NVFP4 W4A16 MMA lm_head + top-K candidate selection for DFlash-2.
// Uses static shared memory (W4S2R2: 4 warps, 2 stages, 32 rows/tile, 28 KiB total SMEM,
// 3 CTAs/SM = 510 CTAs exact on 170-SM Blackwell), L2::evict_first streaming on weight codes
// so the 756 MB head never thrashing L2, and register-threshold top-K filtering (>99.9% skip).

#include "core/pdl.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/linear/nvfp4/nvfp4_codec.cuh"
#include "ops/linear/nvfp4/nvfp4_config.h"
#include "ops/linear/nvfp4/nvfp4_sliced_k_mma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <cstdint>

namespace sinfer::ops::detail {

__device__ __forceinline__ std::uint64_t nvfp4_evict_first_l2_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    std::uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(policy));
    return policy;
#else
    return 0ULL;
#endif
}

template <bool EvictFirst>
__device__ __forceinline__ void nvfp4_cp_async16_codes(void* smem_dst, const void* gmem_src,
                                                       std::uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (EvictFirst) {
        asm volatile("cp.async.cg.shared.global.L2::256B.L2::cache_hint [%0], [%1], 16, %2;\n"
                     :
                     : "r"(smem_addr(smem_dst)), "l"(gmem_src), "l"(policy));
        return;
    }
#endif
    (void)policy;
    cp_async<16, Cache::cg>(smem_dst, gmem_src);
}

__device__ __forceinline__ std::uint32_t nvfp4_topk_ordered_bits(float v) {
    if (isnan(v)) { v = -CUDART_INF_F; }
    if (v == 0.0F) { v = 0.0F; }
    const std::uint32_t b = __float_as_uint(v);
    return (b & 0x80000000U) != 0U ? ~b : (b ^ 0x80000000U);
}

__device__ __forceinline__ std::uint64_t nvfp4_topk_order_key(float v, std::int32_t id) {
    return (static_cast<std::uint64_t>(nvfp4_topk_ordered_bits(v)) << 32) |
           static_cast<std::uint32_t>(0xffffffffU - static_cast<std::uint32_t>(id));
}

template <int StaticK, int TileTokens, int KWarps, int Stages, int RowTiles, int MinBlocksPerSm,
          int MaxK, bool EvictFirst>
struct Nvfp4HeadTopKSchedule {
    static_assert(StaticK > 0);
    static_assert(TileTokens == 16 || TileTokens == 32);
    static_assert(KWarps == 2 || KWarps == 4 || KWarps == 8);
    static_assert((KWarps & 1) == 0);
    static_assert(Stages == 1 || Stages == 2 || Stages == 3);
    static_assert(RowTiles == 1 || RowTiles == 2 || RowTiles == 4);
    static_assert(MinBlocksPerSm > 0);
    static_assert(MaxK == 16 || MaxK == 32);

    static constexpr int kStaticK           = StaticK;
    static constexpr int kTileTokens        = TileTokens;
    static constexpr int kKWarps            = KWarps;
    static constexpr int kStages            = Stages;
    static constexpr int kRowTiles          = RowTiles;
    static constexpr int kMinBlocksPerSm    = MinBlocksPerSm;
    static constexpr int kMaxK              = MaxK;
    static constexpr bool kEvictFirst       = EvictFirst;
    static constexpr int kThreads           = KWarps * 32;
    static constexpr int kTileKPerWarp      = 64;
    static constexpr int kBlockK            = KWarps * kTileKPerWarp;
    static constexpr int kBlockRows         = 16 * RowTiles;
    static constexpr int kRowsPerLoaderWarp = kBlockRows / KWarps;
    static constexpr int kTokenMmas         = TileTokens / 8;

    static_assert((StaticK % kBlockK) == 0);
    static_assert(kRowsPerLoaderWarp >= 1 && kRowsPerLoaderWarp * KWarps == kBlockRows);
};

template <class Schedule>
union alignas(16) Nvfp4HeadTopKShared {
    struct {
        alignas(16) std::uint8_t codes[Schedule::kStages][Schedule::kBlockRows]
                                      [Schedule::kBlockK / 2];
        alignas(16) std::uint8_t scales[Schedule::kStages][Schedule::kBlockRows]
                                       [Schedule::kBlockK / 16];
        alignas(16) __nv_bfloat16 activations[Schedule::kStages][Schedule::kKWarps]
                                             [Schedule::kTileTokens * Schedule::kTileKPerWarp];
    } staging;
    alignas(16) float partial[Schedule::kKWarps * Schedule::kRowTiles * Schedule::kTokenMmas * 32 * 4];
};

template <class Schedule, bool HasRowIds = false>
__global__ __launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void
nvfp4_head_topk_kernel(const __nv_bfloat16* __restrict__ x,
                       const std::uint8_t* __restrict__ weight_codes,
                       const std::uint8_t* __restrict__ weight_scales,
                       const std::int32_t* __restrict__ row_ids, std::int32_t rows,
                       std::int32_t domain, std::int32_t cols, std::int32_t req_k, float alpha,
                       std::uint64_t* __restrict__ partial_keys) {
    constexpr int kHidden      = Schedule::kStaticK;
    constexpr int kGroups      = kHidden / Schedule::kBlockK;
    constexpr int kTileK       = Schedule::kTileKPerWarp;
    constexpr int kWarps       = Schedule::kKWarps;
    constexpr int kBlockRows   = Schedule::kBlockRows;
    constexpr int kBlockK      = Schedule::kBlockK;
    constexpr int kBlockTokens = Schedule::kTileTokens;
    constexpr int kTokenMmas   = Schedule::kTokenMmas;
    constexpr int kRowTiles    = Schedule::kRowTiles;
    constexpr int kMaxK        = Schedule::kMaxK;
    constexpr int kScaleTilesK = kHidden / 64;
    constexpr int kCodeChunks   = kBlockK / 32;
    constexpr int kCodeSwizzle  = kCodeChunks < 8 ? kCodeChunks - 1 : 7;
    constexpr int kOwnerWarps   = kTokenMmas < kWarps ? kTokenMmas : kWarps;
    constexpr int kMmasPerOwner = (kTokenMmas + kOwnerWarps - 1) / kOwnerWarps;

    // Static shared memory keeps SMEM base addresses compile-time constants in the MMA inner loop.
    __shared__ Nvfp4HeadTopKShared<Schedule> shared;
    // Per-column binary min-heap (root cta_topk[col][0] is always the current minimum).
    __shared__ std::uint64_t cta_topk[kBlockTokens][kMaxK];
    __shared__ std::uint64_t stage_keys[kOwnerWarps][4][8];
    __shared__ std::int32_t tile_parent[HasRowIds ? kBlockRows : 1];
    static_assert(!HasRowIds || kBlockRows <= Schedule::kThreads);

    auto& code_shared  = shared.staging.codes;
    auto& scale_shared = shared.staging.scales;
    auto& x_shared     = shared.staging.activations;

    const int tid          = static_cast<int>(threadIdx.x);
    const int warp         = tid >> 5;
    const int lane         = tid & 31;
    const int gid          = lane >> 2;
    const int lid          = lane & 3;
    const int live_columns = cols < kBlockTokens ? cols : kBlockTokens;
    const int num_tiles    = (domain + kBlockRows - 1) / kBlockRows;
    const std::uint64_t code_policy =
        Schedule::kEvictFirst ? nvfp4_evict_first_l2_policy() : 0ULL;

    for (int i = tid; i < kBlockTokens * kMaxK; i += Schedule::kThreads) {
        cta_topk[i / kMaxK][i % kMaxK] = 0ULL;
    }
    pdl::wait_for_dependencies();
    __syncthreads();

    const int b_row      = lane & 7;
    const int b_k_offset = ((lane >> 3) & 1) << 3;
    const int warp_k0    = warp * kTileK;

    std::uint64_t my_min_key[kMmasPerOwner * 2] = {};
    (void)req_k;

    const auto stage_activation = [&](int stage, int group_k0) {
        constexpr int kItems = kBlockTokens * (kTileK / 8);
        for (int item = lane; item < kItems; item += 32) {
            const int tok = item / (kTileK / 8);
            const int k8  = item - tok * (kTileK / 8);
            auto* dst =
                &x_shared[stage][warp][tok * kTileK + nvfp4_sliced_shared_col_64(tok, k8 * 8)];
            const int src_tok = tok < live_columns ? tok : 0;
            cp_async_zfill<16, Cache::ca>(
                dst,
                x + static_cast<std::int64_t>(src_tok) * kHidden + group_k0 + warp * kTileK +
                    k8 * 8,
                tok < live_columns ? 16 : 0);
        }
    };

    for (int tile_idx = static_cast<int>(blockIdx.x); tile_idx < num_tiles;
         tile_idx += static_cast<int>(gridDim.x)) {
        const int row0 = tile_idx * kBlockRows;
        if constexpr (HasRowIds) {
            bool thread_valid = false;
            if (tid < kBlockRows) {
                const int r = row0 + tid;
                int p       = -1;
                if (r < domain) {
                    const int raw = __ldg(row_ids + r);
                    if (raw >= 0 && raw < rows) { p = raw; }
                }
                tile_parent[tid] = p;
                thread_valid     = (p >= 0);
            }
            if (__syncthreads_or(thread_valid) == 0) { continue; }
        }

        const auto stage_codes = [&](int stage, int group_k0) {
            constexpr int kItems      = Schedule::kRowsPerLoaderWarp * kCodeChunks;
            constexpr int kScaleItems = Schedule::kRowsPerLoaderWarp * (kBlockK / 64);
            for (int item = lane; item < kItems; item += 32) {
                const int ri    = item / kCodeChunks;
                const int chunk = item - ri * kCodeChunks;
                const int row   = warp * Schedule::kRowsPerLoaderWarp + ri;
                auto* dst       = &code_shared[stage][row][(chunk ^ (row & kCodeSwizzle)) * 16];
                if constexpr (HasRowIds) {
                    const int parent = tile_parent[row];
                    if (parent >= 0) {
                        nvfp4_cp_async16_codes<Schedule::kEvictFirst>(
                            dst,
                            weight_codes + static_cast<std::int64_t>(parent) * (kHidden / 2) +
                                group_k0 / 2 + chunk * 16,
                            code_policy);
                    } else {
                        cp_async_zfill<16, Cache::cg>(dst, weight_codes, 0);
                    }
                } else {
                    const int parent      = row0 + row;
                    const int safe_parent = parent < rows ? parent : 0;
                    nvfp4_cp_async16_codes<Schedule::kEvictFirst>(
                        dst,
                        weight_codes + static_cast<std::int64_t>(safe_parent) * (kHidden / 2) +
                            group_k0 / 2 + chunk * 16,
                        code_policy);
                }
            }
            for (int item = lane; item < kScaleItems; item += 32) {
                const int ri   = item / (kBlockK / 64);
                const int tile = item - ri * (kBlockK / 64);
                const int row  = warp * Schedule::kRowsPerLoaderWarp + ri;
                auto* dst      = &scale_shared[stage][row][tile * 4];
                if constexpr (HasRowIds) {
                    const int parent = tile_parent[row];
                    if (parent >= 0) {
                        cp_async<4>(dst,
                                    weight_scales + nvfp4_tiled_scale_offset(
                                                        parent, group_k0 / 16 + tile * 4,
                                                        kScaleTilesK));
                    } else {
                        cp_async_zfill<4, Cache::ca>(dst, weight_scales, 0);
                    }
                } else {
                    const int parent      = row0 + row;
                    const int safe_parent = parent < rows ? parent : 0;
                    cp_async<4>(dst,
                                weight_scales + nvfp4_tiled_scale_offset(
                                                    safe_parent, group_k0 / 16 + tile * 4,
                                                    kScaleTilesK));
                }
            }
        };

        float accumulators[kRowTiles][kTokenMmas][4] = {};

#pragma unroll
        for (int stage = 0; stage < Schedule::kStages; ++stage) {
            if (stage < kGroups) {
                stage_codes(stage, stage * kBlockK);
                stage_activation(stage, stage * kBlockK);
                cp_commit();
            }
        }

#pragma unroll 8
        for (int group_index = 0; group_index < kGroups; ++group_index) {
            const int stage = group_index % Schedule::kStages;
            if (group_index + Schedule::kStages - 1 < kGroups) {
                cp_wait<Schedule::kStages - 1>();
            } else {
                cp_wait<0>();
            }
            __syncthreads();
#pragma unroll
            for (int k_step = 0; k_step < kTileK / 16; ++k_step) {
                const int code_col  = k_step * 16 + lid * 2;
                const int scale_col = (warp_k0 + code_col) / 16;
                const auto load_pair = [&](int row, int col, __half2 sh2, float sf32) {
                    const int byte   = (warp_k0 + col) / 2;
                    const int offset = ((byte / 16) ^ (row & kCodeSwizzle)) * 16 + (byte & 15);
                    return nvfp4_scaled_pair_bf16_with_scale(code_shared[stage][row][offset], sh2,
                                                             sf32);
                };
                unsigned b0[kTokenMmas];
                unsigned b1[kTokenMmas];
#pragma unroll
                for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                    const int tok_row = token_mma * 8 + b_row;
                    ldmatrix_x2(
                        b0[token_mma], b1[token_mma],
                        smem_addr(&x_shared[stage][warp]
                                           [tok_row * kTileK +
                                            nvfp4_sliced_shared_col_64(
                                                tok_row, k_step * 16 + b_k_offset)]));
                }
#pragma unroll
                for (int rt = 0; rt < kRowTiles; ++rt) {
                    const int r_lo    = rt * 16 + gid;
                    const auto raw_lo = scale_shared[stage][r_lo][scale_col];
                    const auto raw_hi = scale_shared[stage][r_lo + 8][scale_col];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                    const __half2 sh_lo = nvfp4_e4m3_scale_half2(raw_lo);
                    const __half2 sh_hi = nvfp4_e4m3_scale_half2(raw_hi);
                    const float sf_lo   = 0.0F;
                    const float sf_hi   = 0.0F;
#else
                    const __half2 sh_lo{};
                    const __half2 sh_hi{};
                    const float sf_lo = decode_nvfp4_e4m3(raw_lo);
                    const float sf_hi = decode_nvfp4_e4m3(raw_hi);
#endif
                    const unsigned a0 = load_pair(r_lo, code_col, sh_lo, sf_lo);
                    const unsigned a1 = load_pair(r_lo + 8, code_col, sh_hi, sf_hi);
                    const unsigned a2 = load_pair(r_lo, code_col + 8, sh_lo, sf_lo);
                    const unsigned a3 = load_pair(r_lo + 8, code_col + 8, sh_hi, sf_hi);
#pragma unroll
                    for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                        mma_bf16(accumulators[rt][token_mma][0], accumulators[rt][token_mma][1],
                                 accumulators[rt][token_mma][2], accumulators[rt][token_mma][3],
                                 a0, a1, a2, a3, b0[token_mma], b1[token_mma]);
                    }
                }
            }
            __syncthreads();
            const int next = group_index + Schedule::kStages;
            if (next < kGroups) {
                stage_codes(stage, next * kBlockK);
                stage_activation(stage, next * kBlockK);
                cp_commit();
            }
        }

        // Single-barrier parallel warp reduction & top-K:
        // The K-loop already ends with __syncthreads() (kGroups >= 1), so shared.partial is safe
        // to write immediately. All indices into accumulators[] stay compile-time constants to keep
        // accumulators in registers (0 local stack spill), and owner warps [0..kOwnerWarps-1] each
        // reduce and maintain the binary min-heap for disjoint 8-token slices in parallel.
        auto* partial = shared.partial;
        const auto slot = [&](int w, int rt, int token_mma) {
            return partial + (((w * kRowTiles + rt) * kTokenMmas + token_mma) * 32 + lane) * 4;
        };
#pragma unroll
        for (int rt = 0; rt < kRowTiles; ++rt) {
#pragma unroll
            for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                store_vec(slot(warp, rt, token_mma),
                          make_float4(accumulators[rt][token_mma][0],
                                      accumulators[rt][token_mma][1],
                                      accumulators[rt][token_mma][2],
                                      accumulators[rt][token_mma][3]));
            }
        }
        __syncthreads();

        if (warp < kOwnerWarps) {
            bool any_hit = false;
            std::int32_t row_gid_a[kRowTiles];
            std::int32_t row_gid_b[kRowTiles];
#pragma unroll
            for (int rt = 0; rt < kRowTiles; ++rt) {
                if constexpr (HasRowIds) {
                    row_gid_a[rt] = tile_parent[rt * 16 + gid];
                    row_gid_b[rt] = tile_parent[rt * 16 + gid + 8];
                } else {
                    const int ra  = row0 + rt * 16 + gid;
                    const int rb  = ra + 8;
                    row_gid_a[rt] = (ra < domain) ? ra : -1;
                    row_gid_b[rt] = (rb < domain) ? rb : -1;
                }
            }
            float owned[kRowTiles][kMmasPerOwner][4];
#pragma unroll
            for (int m = 0; m < kMmasPerOwner; ++m) {
                const int token_mma = warp + m * kOwnerWarps;
                if (token_mma < kTokenMmas) {
                    const int col0          = token_mma * 8 + 2 * lid;
                    const int col1          = col0 + 1;
                    const std::uint64_t mk0 = my_min_key[m * 2];
                    const std::uint64_t mk1 = my_min_key[m * 2 + 1];
#pragma unroll
                    for (int rt = 0; rt < kRowTiles; ++rt) {
                        const float4 v0 = load_vec<float4>(slot(0, rt, token_mma));
                        float s0 = v0.x;
                        float s1 = v0.y;
                        float s2 = v0.z;
                        float s3 = v0.w;
#pragma unroll
                        for (int w = 1; w < kWarps; ++w) {
                            const float4 val = load_vec<float4>(slot(w, rt, token_mma));
                            s0 += val.x;
                            s1 += val.y;
                            s2 += val.z;
                            s3 += val.w;
                        }
                        s0 *= alpha;
                        s1 *= alpha;
                        s2 *= alpha;
                        s3 *= alpha;
                        owned[rt][m][0] = s0;
                        owned[rt][m][1] = s1;
                        owned[rt][m][2] = s2;
                        owned[rt][m][3] = s3;
                        const int ga    = row_gid_a[rt];
                        const int gb    = row_gid_b[rt];
                        if (col0 < live_columns) {
                            if ((ga >= 0 && nvfp4_topk_order_key(s0, ga) > mk0) ||
                                (gb >= 0 && nvfp4_topk_order_key(s2, gb) > mk0)) {
                                any_hit = true;
                            }
                        }
                        if (col1 < live_columns) {
                            if ((ga >= 0 && nvfp4_topk_order_key(s1, ga) > mk1) ||
                                (gb >= 0 && nvfp4_topk_order_key(s3, gb) > mk1)) {
                                any_hit = true;
                            }
                        }
                    }
                }
            }
            if (__any_sync(0xffffffffU, any_hit)) {
#pragma unroll
                for (int m = 0; m < kMmasPerOwner; ++m) {
                    const int token_mma = warp + m * kOwnerWarps;
                    if (token_mma < kTokenMmas) {
#pragma unroll
                        for (int tok_off = 0; tok_off < 2; ++tok_off) {
                            const int s         = m * 2 + tok_off;
                            const int col       = token_mma * 8 + 2 * lid + tok_off;
                            const bool col_live = (col < live_columns);
#pragma unroll
                            for (int rt = 0; rt < kRowTiles; ++rt) {
#pragma unroll
                                for (int half = 0; half < 2; ++half) {
                                    const int gid_tok = (half == 0) ? row_gid_a[rt] : row_gid_b[rt];
                                    const float val   = owned[rt][m][half * 2 + tok_off];
                                    const std::uint64_t key =
                                        (col_live && gid_tok >= 0) ? nvfp4_topk_order_key(val, gid_tok)
                                                                   : 0ULL;
                                    const bool h = col_live && (gid_tok >= 0) && (key > my_min_key[s]);
                                    if (__any_sync(0xffffffffU, h)) {
                                        stage_keys[warp][lid][gid] = h ? key : 0ULL;
                                        __syncwarp();
                                        if (gid == 0 && col_live) {
                                            std::uint64_t* heap = cta_topk[col];
                                            std::uint64_t mk    = heap[0];
                                            for (int g = 0; g < 8; ++g) {
                                                const std::uint64_t kc = stage_keys[warp][lid][g];
                                                if (kc > mk) {
                                                    int idx = 0;
                                                    while (true) {
                                                        const int left = idx * 2 + 1;
                                                        if (left >= kMaxK) { break; }
                                                        const int right = left + 1;
                                                        int best        = left;
                                                        std::uint64_t bv = heap[left];
                                                        if (right < kMaxK) {
                                                            const std::uint64_t rv = heap[right];
                                                            if (rv < bv) {
                                                                best = right;
                                                                bv   = rv;
                                                            }
                                                        }
                                                        if (kc <= bv) { break; }
                                                        heap[idx] = bv;
                                                        idx       = best;
                                                    }
                                                    heap[idx] = kc;
                                                    mk        = heap[0];
                                                }
                                            }
                                        }
                                        __syncwarp();
                                        if (col_live) { my_min_key[s] = cta_topk[col][0]; }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if (tile_idx + static_cast<int>(gridDim.x) < num_tiles) { __syncthreads(); }
    }

    __syncthreads();
    const int total_out = live_columns * kMaxK;
    for (int idx = tid; idx < total_out; idx += Schedule::kThreads) {
        const int col = idx / kMaxK;
        const int r   = idx - col * kMaxK;
        partial_keys[(static_cast<std::int64_t>(col) * gridDim.x + blockIdx.x) * kMaxK + r] =
            cta_topk[col][r];
    }
    __threadfence();
    __syncthreads();
    pdl::trigger_dependents();
}

} // namespace sinfer::ops::detail
