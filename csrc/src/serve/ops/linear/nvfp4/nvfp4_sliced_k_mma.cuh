#pragma once

// Sliced-K W4A16 MMA kernel for runtime-N, static-K NVFP4 projections (e.g. K=6656, 19968)
// at small verify/decode token counts (T=2..8, and A16Only T=9..16).
//
// Adapted from iamwavecut/ninfer-all (Apache-2.0):
//   src/ops/linear/nvfp4/nvfp4_a16_sliced_k_mma.cuh
// Uses Lumenfold's BlockScaleK16M128x4 scale tiling and CUDA 13.0 sm_120a compatible
// `cvt.rn.f16x2.e2m1x2` + `__nv_cvt_fp8x2_to_halfraw2` + `__hmul2` exact widening
// (every E2M1 x finite E4M3 product has <= 6 significand bits and is exact in both FP16 and BF16).

#include "core/pdl.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/linear/nvfp4/nvfp4_codec.cuh"
#include "ops/linear/nvfp4/nvfp4_config.h"
#include "ops/linear/nvfp4/nvfp4_output.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace sinfer::ops::detail {

__device__ __forceinline__ __half2 nvfp4_e4m3_scale_half2(std::uint8_t scale) {
    const std::uint16_t raw2 =
        static_cast<std::uint16_t>(scale) | (static_cast<std::uint16_t>(scale) << 8);
    const __half2_raw hr =
        __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw2), __NV_E4M3);
    return *reinterpret_cast<const __half2*>(&hr);
}

__device__ __forceinline__ unsigned nvfp4_scaled_pair_bf16_with_scale(std::uint8_t code,
                                                                        __half2 scale_h2,
                                                                        float scale_f32) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    (void)scale_f32;
    unsigned vals_h2;
    asm("{ .reg .b8 p; mov.b32 {p, _, _, _}, %1; cvt.rn.f16x2.e2m1x2 %0, p; }"
        : "=r"(vals_h2)
        : "r"(static_cast<unsigned>(code)));
    const __half2 prod = __hmul2(*reinterpret_cast<const __half2*>(&vals_h2), scale_h2);
    const __nv_bfloat162 out = __float22bfloat162_rn(__half22float2(prod));
    return *reinterpret_cast<const unsigned*>(&out);
#else
    (void)scale_h2;
    const float2 vals = decode_nvfp4_e2m1x2(code);
    const __nv_bfloat162 out =
        __floats2bfloat162_rn(vals.x * scale_f32, vals.y * scale_f32);
    return *reinterpret_cast<const unsigned*>(&out);
#endif
}

__device__ __forceinline__ int nvfp4_sliced_shared_col_64(int row, int col) {
    return col ^ ((row & 7) << 3);
}

template <int StaticK, int TileTokens, int KWarps, int Stages, int RowTiles, int MinBlocksPerSm>
struct Nvfp4SlicedKMmaSchedule {
    static_assert(StaticK > 0);
    static_assert(TileTokens > 0 && (TileTokens % 8) == 0);
    static_assert(KWarps == 2 || KWarps == 4 || KWarps == 8);
    static_assert((KWarps & 1) == 0);
    static_assert(Stages == 1 || Stages == 2);
    static_assert(RowTiles == 1 || RowTiles == 2);
    static_assert(MinBlocksPerSm > 0);

    static constexpr int kStaticK           = StaticK;
    static constexpr int kTileTokens        = TileTokens;
    static constexpr int kKWarps            = KWarps;
    static constexpr int kStages            = Stages;
    static constexpr int kRowTiles          = RowTiles;
    static constexpr int kMinBlocksPerSm    = MinBlocksPerSm;
    static constexpr int kThreads           = KWarps * 32;
    static constexpr int kTileKPerWarp      = 64;
    static constexpr int kBlockK            = KWarps * kTileKPerWarp;
    static constexpr int kBlockRows         = 16 * RowTiles;
    static constexpr int kRowsPerLoaderWarp = kBlockRows / KWarps;
    static constexpr int kTokenMmas         = TileTokens / 8;

    static_assert((StaticK % kBlockK) == 0);
    static_assert(kRowsPerLoaderWarp >= 1 && kRowsPerLoaderWarp * KWarps == kBlockRows);
};

template <class Schedule, bool HasSoftcap = false>
__global__ __launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void
nvfp4_sliced_k_mma_kernel(const __nv_bfloat16* __restrict__ x,
                          const std::uint8_t* __restrict__ weight_codes,
                          const std::uint8_t* __restrict__ weight_scales,
                          std::int32_t rows, std::int32_t tokens, float alpha,
                          __nv_bfloat16* __restrict__ out,
                          float softcap = 0.0F, float inv_softcap = 0.0F) {
    constexpr int kHidden       = Schedule::kStaticK;
    constexpr int kGroups       = kHidden / Schedule::kBlockK;
    constexpr int kTileK        = Schedule::kTileKPerWarp;
    constexpr int kWarps        = Schedule::kKWarps;
    constexpr int kBlockRows    = Schedule::kBlockRows;
    constexpr int kBlockK       = Schedule::kBlockK;
    constexpr int kBlockTokens  = Schedule::kTileTokens;
    constexpr int kTokenMmas    = Schedule::kTokenMmas;
    constexpr int kRowTiles     = Schedule::kRowTiles;
    constexpr int kScaleTilesK  = kHidden / 64;
    constexpr int kCodeChunks   = kBlockK / 32;
    constexpr int kCodeSwizzle  = kCodeChunks < 8 ? kCodeChunks - 1 : 7;

    union SharedStorage {
        struct {
            alignas(16) std::uint8_t codes[Schedule::kStages][kBlockRows][kBlockK / 2];
            alignas(16) std::uint8_t scales[Schedule::kStages][kBlockRows][kBlockK / 16];
            alignas(16) __nv_bfloat16 activations[Schedule::kStages][kWarps][kBlockTokens * kTileK];
        } staging;
        alignas(16) float partial[kWarps * kRowTiles * kTokenMmas * 32 * 4];
    };
    static_assert(sizeof(SharedStorage) <= 48 * 1024);
    __shared__ SharedStorage shared;

    auto& code_shared  = shared.staging.codes;
    auto& scale_shared = shared.staging.scales;
    auto& x_shared     = shared.staging.activations;

    const int tid          = static_cast<int>(threadIdx.x);
    const int warp         = tid >> 5;
    const int lane         = tid & 31;
    const int gid          = lane >> 2;
    const int lid          = lane & 3;
    const int row0         = static_cast<int>(blockIdx.x) * kBlockRows;
    const int token_begin  = static_cast<int>(blockIdx.y) * kBlockTokens;
    const int live_columns = min(kBlockTokens, tokens - token_begin);

    const auto stage_activation = [&](int stage, int group_k0) {
        constexpr int kItems = kBlockTokens * (kTileK / 8);
        for (int item = lane; item < kItems; item += 32) {
            const int tok = item / (kTileK / 8);
            const int k8  = item - tok * (kTileK / 8);
            auto* dst = &x_shared[stage][warp][tok * kTileK + nvfp4_sliced_shared_col_64(tok, k8 * 8)];
            const int src_tok = tok < live_columns ? tok : 0;
            cp_async_zfill<16, Cache::ca>(
                dst,
                x + static_cast<std::int64_t>(token_begin + src_tok) * kHidden + group_k0 +
                    warp * kTileK + k8 * 8,
                tok < live_columns ? 16 : 0);
        }
    };

    const auto stage_codes = [&](int stage, int group_k0) {
        constexpr int kItems      = Schedule::kRowsPerLoaderWarp * kCodeChunks;
        constexpr int kScaleItems = Schedule::kRowsPerLoaderWarp * (kBlockK / 64);
        for (int item = lane; item < kItems; item += 32) {
            const int ri     = item / kCodeChunks;
            const int chunk  = item - ri * kCodeChunks;
            const int row    = warp * Schedule::kRowsPerLoaderWarp + ri;
            const int parent = row0 + row;
            cp_async<16, Cache::cg>(
                &code_shared[stage][row][(chunk ^ (row & kCodeSwizzle)) * 16],
                weight_codes + static_cast<std::int64_t>(parent) * (kHidden / 2) + group_k0 / 2 +
                    chunk * 16);
        }
        for (int item = lane; item < kScaleItems; item += 32) {
            const int ri     = item / (kBlockK / 64);
            const int tile   = item - ri * (kBlockK / 64);
            const int row    = warp * Schedule::kRowsPerLoaderWarp + ri;
            const int parent = row0 + row;
            cp_async<4>(&scale_shared[stage][row][tile * 4],
                        weight_scales +
                            nvfp4_tiled_scale_offset(parent, group_k0 / 16 + tile * 4, kScaleTilesK));
        }
    };

    const int b_row      = lane & 7;
    const int b_k_offset = ((lane >> 3) & 1) << 3;
    const int warp_k0    = warp * kTileK;
    float accumulators[kRowTiles][kTokenMmas][4] = {};

#pragma unroll
    for (int stage = 0; stage < Schedule::kStages; ++stage) {
        if (stage < kGroups) {
            stage_codes(stage, stage * kBlockK);
        }
    }
    sinfer::pdl::wait_for_dependencies();
    sinfer::pdl::trigger_dependents();
#pragma unroll
    for (int stage = 0; stage < Schedule::kStages; ++stage) {
        if (stage < kGroups) {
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
                return nvfp4_scaled_pair_bf16_with_scale(code_shared[stage][row][offset], sh2, sf32);
            };
            unsigned b0[kTokenMmas];
            unsigned b1[kTokenMmas];
#pragma unroll
            for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                const int tok_row = token_mma * 8 + b_row;
                ldmatrix_x2(b0[token_mma], b1[token_mma],
                            smem_addr(&x_shared[stage][warp]
                                               [tok_row * kTileK +
                                                nvfp4_sliced_shared_col_64(
                                                    tok_row, k_step * 16 + b_k_offset)]));
            }
#pragma unroll
            for (int rt = 0; rt < kRowTiles; ++rt) {
                const int r_lo      = rt * 16 + gid;
                const auto raw_lo   = scale_shared[stage][r_lo][scale_col];
                const auto raw_hi   = scale_shared[stage][r_lo + 8][scale_col];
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

    __syncthreads();
    auto* partial = shared.partial;
    const auto slot = [&](int w, int rt, int token_mma) {
        return partial + (((w * kRowTiles + rt) * kTokenMmas + token_mma) * 32 + lane) * 4;
    };
    if ((warp & 1) != 0) {
#pragma unroll
        for (int rt = 0; rt < kRowTiles; ++rt) {
#pragma unroll
            for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                store_vec(slot(warp, rt, token_mma),
                          make_float4(accumulators[rt][token_mma][0], accumulators[rt][token_mma][1],
                                      accumulators[rt][token_mma][2],
                                      accumulators[rt][token_mma][3]));
            }
        }
    }
    __syncthreads();

    if ((warp & 1) == 0) {
#pragma unroll
        for (int rt = 0; rt < kRowTiles; ++rt) {
#pragma unroll
            for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                const float4 partner = load_vec<float4>(slot(warp + 1, rt, token_mma));
                accumulators[rt][token_mma][0] += partner.x;
                accumulators[rt][token_mma][1] += partner.y;
                accumulators[rt][token_mma][2] += partner.z;
                accumulators[rt][token_mma][3] += partner.w;
                if (warp != 0) {
                    store_vec(slot(warp, rt, token_mma),
                              make_float4(accumulators[rt][token_mma][0],
                                          accumulators[rt][token_mma][1],
                                          accumulators[rt][token_mma][2],
                                          accumulators[rt][token_mma][3]));
                }
            }
        }
    }
    __syncthreads();

    if (warp == 0) {
        const Nvfp4ContiguousOutput dst{out, rows};
#pragma unroll
        for (int rt = 0; rt < kRowTiles; ++rt) {
            const int row_a = row0 + rt * 16 + gid;
            const int row_b = row_a + 8;
#pragma unroll
            for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                float4 sum = make_float4(accumulators[rt][token_mma][0],
                                         accumulators[rt][token_mma][1],
                                         accumulators[rt][token_mma][2],
                                         accumulators[rt][token_mma][3]);
#pragma unroll
                for (int split = 2; split < kWarps; split += 2) {
                    const float4 val = load_vec<float4>(slot(split, rt, token_mma));
                    sum.x += val.x;
                    sum.y += val.y;
                    sum.z += val.z;
                    sum.w += val.w;
                }
                const auto apply_epilogue = [&](float raw) -> float {
                    const float scaled = raw * alpha;
                    if constexpr (HasSoftcap) {
                        return tanhf(scaled * inv_softcap) * softcap;
                    }
                    return scaled;
                };
                const int local_tok = token_mma * 8 + 2 * lid;
                const int tok0      = token_begin + local_tok;
                if (local_tok < live_columns) {
                    dst.store(row_a, tok0, apply_epilogue(sum.x));
                    dst.store(row_b, tok0, apply_epilogue(sum.z));
                }
                if (local_tok + 1 < live_columns) {
                    dst.store(row_a, tok0 + 1, apply_epilogue(sum.y));
                    dst.store(row_b, tok0 + 1, apply_epilogue(sum.w));
                }
            }
        }
    }
}

} // namespace sinfer::ops::detail
