#pragma once

#include "ops/linear/nvfp4/nvfp4_config.h"
#include "ops/linear/nvfp4/nvfp4_codec.cuh"
#include "ops/linear/nvfp4/nvfp4_output.cuh"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/warp.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace sinfer::ops::detail {

template <int Values>
struct alignas(Values / 2) Nvfp4CodePack {
    static_assert(Values == 8 || Values == 16 || Values == 32);
    std::uint32_t words[Values / 8];
};

static_assert(sizeof(Nvfp4CodePack<8>) == 4);
static_assert(sizeof(Nvfp4CodePack<16>) == 8);
static_assert(sizeof(Nvfp4CodePack<32>) == 16);

template <Nvfp4CodeCache Cache, int Values>
__device__ __forceinline__ Nvfp4CodePack<Values> load_nvfp4_codes(const std::uint8_t* pointer) {
    if constexpr (Cache == Nvfp4CodeCache::Default) {
        return load_vec<Nvfp4CodePack<Values>>(pointer);
    } else if constexpr (Cache == Nvfp4CodeCache::EvictFirst) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        Nvfp4CodePack<Values> result;
        if constexpr (Values == 8) {
            asm volatile("ld.global.nc.L1::evict_first.u32 %0, [%1];\n"
                         : "=r"(result.words[0]) : "l"(pointer));
        } else if constexpr (Values == 16) {
            asm volatile("ld.global.nc.L1::evict_first.v2.u32 {%0, %1}, [%2];\n"
                         : "=r"(result.words[0]), "=r"(result.words[1]) : "l"(pointer));
        } else {
            asm volatile("ld.global.nc.L1::evict_first.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(result.words[0]), "=r"(result.words[1]), "=r"(result.words[2]),
                           "=r"(result.words[3]) : "l"(pointer));
        }
        return result;
#else
        return load_vec<Nvfp4CodePack<Values>>(pointer);
#endif
    } else if constexpr (Cache == Nvfp4CodeCache::NoAlloc256B) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        Nvfp4CodePack<Values> result;
        if constexpr (Values == 8) {
            asm volatile("ld.global.nc.L1::no_allocate.L2::256B.u32 %0, [%1];\n"
                         : "=r"(result.words[0]) : "l"(pointer));
        } else if constexpr (Values == 16) {
            asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v2.u32 {%0, %1}, [%2];\n"
                         : "=r"(result.words[0]), "=r"(result.words[1]) : "l"(pointer));
        } else {
            asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(result.words[0]), "=r"(result.words[1]), "=r"(result.words[2]),
                           "=r"(result.words[3]) : "l"(pointer));
        }
        return result;
#else
        return load_vec<Nvfp4CodePack<Values>>(pointer);
#endif
    } else if constexpr (Cache == Nvfp4CodeCache::EvictFirst256B) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        Nvfp4CodePack<Values> result;
        if constexpr (Values == 8) {
            asm volatile("ld.global.nc.L1::evict_first.L2::256B.u32 %0, [%1];\n"
                         : "=r"(result.words[0]) : "l"(pointer));
        } else if constexpr (Values == 16) {
            asm volatile("ld.global.nc.L1::evict_first.L2::256B.v2.u32 {%0, %1}, [%2];\n"
                         : "=r"(result.words[0]), "=r"(result.words[1]) : "l"(pointer));
        } else {
            asm volatile("ld.global.nc.L1::evict_first.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(result.words[0]), "=r"(result.words[1]), "=r"(result.words[2]),
                           "=r"(result.words[3]) : "l"(pointer));
        }
        return result;
#else
        return load_vec<Nvfp4CodePack<Values>>(pointer);
#endif
    } else if constexpr (Cache == Nvfp4CodeCache::CacheStream) {
        Nvfp4CodePack<Values> result;
        if constexpr (Values == 8) {
            asm volatile("ld.global.cs.u32 %0, [%1];\n" : "=r"(result.words[0]) : "l"(pointer));
        } else if constexpr (Values == 16) {
            asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];\n"
                         : "=r"(result.words[0]), "=r"(result.words[1]) : "l"(pointer));
        } else {
            asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(result.words[0]), "=r"(result.words[1]), "=r"(result.words[2]),
                           "=r"(result.words[3]) : "l"(pointer));
        }
        return result;
    } else if constexpr (Values == 8) {
        Nvfp4CodePack<Values> result;
        asm volatile("ld.global.cg.u32 %0, [%1];\n" : "=r"(result.words[0]) : "l"(pointer));
        return result;
    } else if constexpr (Values == 16) {
        Nvfp4CodePack<Values> result;
        asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];\n"
                     : "=r"(result.words[0]), "=r"(result.words[1])
                     : "l"(pointer));
        return result;
    } else {
        Nvfp4CodePack<Values> result;
        asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(result.words[0]), "=r"(result.words[1]), "=r"(result.words[2]),
                       "=r"(result.words[3])
                     : "l"(pointer));
        return result;
    }
}

template <class Geometry, class Schedule>
struct Nvfp4GemvSharedStorage {
    static constexpr int kRawScaleBytes = Schedule::kScaleAccess == Nvfp4ScaleAccess::StagedRaw
                                              ? Schedule::kRowsPerCta * Geometry::kGroupsPerRow
                                              : 16;
    alignas(16) std::uint8_t raw_scales[kRawScaleBytes];
};

template <class Geometry, class Schedule>
__device__ __forceinline__ void
stage_nvfp4_scales(const std::uint8_t* __restrict__ scales,
                   Nvfp4GemvSharedStorage<Geometry, Schedule>& shared, int m_tile, int rmod_base) {
    if constexpr (Schedule::kScaleAccess == Nvfp4ScaleAccess::StagedRaw) {
        constexpr int kQuartetsPerCta = Schedule::kRowsPerCta / 4;
        constexpr int kTasks          = Geometry::kScaleTilesPerRow * kQuartetsPerCta;
        for (int task = static_cast<int>(threadIdx.x); task < kTasks; task += Schedule::kThreads) {
            const int scale_tile = task / kQuartetsPerCta;
            const int quartet    = task - scale_tile * kQuartetsPerCta;
            const std::int64_t source_offset =
                static_cast<std::int64_t>(m_tile * Geometry::kScaleTilesPerRow + scale_tile) * 512 +
                static_cast<std::int64_t>(rmod_base + quartet) * 16;
            const uint4 packed           = load_vec<uint4>(scales + source_offset);
            const std::uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
            for (int quartile = 0; quartile < 4; ++quartile) {
                const int local_row = quartet * 4 + quartile;
                auto* destination   = reinterpret_cast<std::uint32_t*>(
                    shared.raw_scales + local_row * Geometry::kGroupsPerRow + scale_tile * 4);
                *destination = words[quartile];
            }
        }
        __syncthreads();
    }
}

template <class Geometry>
__device__ __forceinline__ std::int64_t nvfp4_scale_offset(int parent_row, int group) {
    const int m_tile       = parent_row / 128;
    const int row_inner    = parent_row - m_tile * 128;
    const int scale_tile   = group / 4;
    const int scale_lane   = group & 3;
    const int row_mod32    = row_inner & 31;
    const int row_quartile = row_inner >> 5;
    return static_cast<std::int64_t>(m_tile * Geometry::kScaleTilesPerRow + scale_tile) * 512 +
           row_mod32 * 16 + row_quartile * 4 + scale_lane;
}

template <class Geometry, class Schedule>
__device__ __forceinline__ std::uint32_t
load_staged_scale_word(const Nvfp4GemvSharedStorage<Geometry, Schedule>& shared, int local_row,
                       int phase, int lane) {
    constexpr int kSubgroupWidth  = 64 / Schedule::kValuesPerLane;
    constexpr int kGroupsPerPhase = (32 * Schedule::kValuesPerLane) / 16;
    const int subgroup_lane       = lane & (kSubgroupWidth - 1);
    const int group_base          = phase * kGroupsPerPhase + (lane / kSubgroupWidth) * 4;
    std::uint32_t word            = 0;
    if (subgroup_lane == 0) {
        word = *reinterpret_cast<const std::uint32_t*>(
            shared.raw_scales + local_row * Geometry::kGroupsPerRow + group_base);
    }
    return __shfl_sync(0xffffffffU, word, 0, kSubgroupWidth);
}

template <class Geometry, class Schedule>
__device__ __forceinline__ void load_nvfp4_coefficients(
    const std::uint8_t* __restrict__ scales,
    const Nvfp4GemvSharedStorage<Geometry, Schedule>& shared, int parent_row, int local_row,
    int phase, int lane, float inverse_weight_divisor,
    float (&coefficients)[Schedule::kValuesPerLane < 16 ? 1 : Schedule::kValuesPerLane / 16]) {
    constexpr int kGroupsPerLane =
        Schedule::kValuesPerLane < 16 ? 1 : Schedule::kValuesPerLane / 16;
    constexpr int kLanesPerGroup =
        Schedule::kValuesPerLane < 16 ? 16 / Schedule::kValuesPerLane : 1;
    const int value_begin = phase * 32 * Schedule::kValuesPerLane + lane * Schedule::kValuesPerLane;
    const int group_begin = value_begin / 16;

    if constexpr (Schedule::kScaleAccess == Nvfp4ScaleAccess::StagedRaw) {
        constexpr int kSubgroupWidth = 64 / Schedule::kValuesPerLane;
        const int subgroup_lane      = lane & (kSubgroupWidth - 1);
        const int first_byte         = (subgroup_lane / kLanesPerGroup) * kGroupsPerLane;
        const std::uint32_t word =
            load_staged_scale_word<Geometry, Schedule>(shared, local_row, phase, lane);
#pragma unroll
        for (int group = 0; group < kGroupsPerLane; ++group) {
            const auto scale    = static_cast<std::uint8_t>(word >> (8 * (first_byte + group)));
            coefficients[group] = decode_nvfp4_e4m3(scale) * inverse_weight_divisor;
        }
    } else {
#pragma unroll
        for (int group = 0; group < kGroupsPerLane; ++group) {
            const std::uint8_t scale =
                scales[nvfp4_scale_offset<Geometry>(parent_row, group_begin + group)];
            coefficients[group] = decode_nvfp4_e4m3(scale) * inverse_weight_divisor;
        }
    }
}

template <class Geometry, class Schedule>
__device__ __forceinline__ void
compute_nvfp4_rows(const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
                   const std::uint8_t* __restrict__ scales,
                   const Nvfp4GemvSharedStorage<Geometry, Schedule>& shared,
                   float inverse_weight_divisor, const int (&parent_rows)[Schedule::kRowsPerWarp],
                   int flat_row0, int warp_in_group, int lane,
                   float (&accumulators)[Schedule::kRowsPerWarp][Schedule::kAccumulatorChains]) {
    constexpr int kValuesPerWarpPhase = 32 * Schedule::kValuesPerLane;
    constexpr int kValuesPerPhase     = Schedule::kWarpsPerGroup * kValuesPerWarpPhase;
    constexpr int kPhases             = Geometry::kInputRows / kValuesPerPhase;
    constexpr int kGroupsPerLane =
        Schedule::kValuesPerLane < 16 ? 1 : Schedule::kValuesPerLane / 16;
    static_assert((Geometry::kInputRows % kValuesPerPhase) == 0);

#pragma unroll
    for (int phase = 0; phase < kPhases; ++phase) {
        const int warp_phase = phase * Schedule::kWarpsPerGroup + warp_in_group;
        float coefficients[Schedule::kRowsPerWarp][kGroupsPerLane];
        Nvfp4CodePack<Schedule::kValuesPerLane> row_codes[Schedule::kRowsPerWarp];
#pragma unroll
        for (int local_row = 0; local_row < Schedule::kRowsPerWarp; ++local_row) {
            load_nvfp4_coefficients<Geometry, Schedule>(
                scales, shared, parent_rows[local_row], flat_row0 + local_row, warp_phase, lane,
                inverse_weight_divisor, coefficients[local_row]);
            const std::int64_t code_offset =
                static_cast<std::int64_t>(parent_rows[local_row]) * Geometry::kCodeBytesPerRow +
                warp_phase * (kValuesPerWarpPhase / 2) + lane * (Schedule::kValuesPerLane / 2);
            row_codes[local_row] = load_nvfp4_codes<Schedule::kCodeCache, Schedule::kValuesPerLane>(
                codes + code_offset);
        }

        if constexpr (Schedule::kValuesPerLane == 16) {
            // One 16-element UE4M3 group per lane: load activations with 128-bit LDGs and apply
            // the block coefficient once per 16 elements rather than per element.
            const int act_k        = warp_phase * kValuesPerWarpPhase + lane * 16;
            const uint4 act0       = load_vec<uint4>(x + act_k);
            const uint4 act1       = load_vec<uint4>(x + act_k + 8);
            const std::uint32_t act_pairs[8] = {
                act0.x, act0.y, act0.z, act0.w, act1.x, act1.y, act1.z, act1.w,
            };
            float group_acc[Schedule::kRowsPerWarp][2] = {};
#pragma unroll
            for (int pair = 0; pair < 8; ++pair) {
                const float2 activation = bf16x2_bits_to_float2(act_pairs[pair]);
#pragma unroll
                for (int local_row = 0; local_row < Schedule::kRowsPerWarp; ++local_row) {
                    const std::uint32_t word  = row_codes[local_row].words[pair / 4];
                    const std::uint8_t packed = static_cast<std::uint8_t>(word >> (8 * (pair & 3)));
                    const float2 code         = decode_nvfp4_e2m1x2(packed);
                    group_acc[local_row][0] = fmaf(code.x, activation.x, group_acc[local_row][0]);
                    group_acc[local_row][1] = fmaf(code.y, activation.y, group_acc[local_row][1]);
                }
            }
#pragma unroll
            for (int local_row = 0; local_row < Schedule::kRowsPerWarp; ++local_row) {
                const float group_sum = group_acc[local_row][0] + group_acc[local_row][1];
                accumulators[local_row][0] = fmaf(group_sum, coefficients[local_row][0],
                                                  accumulators[local_row][0]);
            }
        } else {
            const auto* activation_pairs = reinterpret_cast<const std::uint32_t*>(x);
#pragma unroll
            for (int pair = 0; pair < Schedule::kPairsPerLane; ++pair) {
                const int activation_index =
                    warp_phase * (kValuesPerWarpPhase / 2) + lane * Schedule::kPairsPerLane + pair;
                const float2 activation = bf16x2_bits_to_float2(activation_pairs[activation_index]);
                const int group         = ((lane * Schedule::kValuesPerLane & 15) + pair * 2) / 16;
#pragma unroll
                for (int local_row = 0; local_row < Schedule::kRowsPerWarp; ++local_row) {
                    const std::uint32_t word  = row_codes[local_row].words[pair / 4];
                    const std::uint8_t packed = static_cast<std::uint8_t>(word >> (8 * (pair & 3)));
                    const float2 code         = decode_nvfp4_e2m1x2(packed);
                    const float coefficient   = coefficients[local_row][group];
                    constexpr int kChainMask  = Schedule::kAccumulatorChains - 1;
                    accumulators[local_row][(2 * pair) & kChainMask] =
                        fmaf(code.x * coefficient, activation.x,
                             accumulators[local_row][(2 * pair) & kChainMask]);
                    accumulators[local_row][(2 * pair + 1) & kChainMask] =
                        fmaf(code.y * coefficient, activation.y,
                             accumulators[local_row][(2 * pair + 1) & kChainMask]);
                }
            }
        }
    }
}

template <class Geometry, class Schedule>
__device__ __forceinline__ void
compute_nvfp4_rows(const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
                   const std::uint8_t* __restrict__ scales,
                   const Nvfp4GemvSharedStorage<Geometry, Schedule>& shared,
                   float inverse_weight_divisor, const int (&parent_rows)[Schedule::kRowsPerWarp],
                   int flat_row0, int lane,
                   float (&accumulators)[Schedule::kRowsPerWarp][Schedule::kAccumulatorChains]) {
    compute_nvfp4_rows<Geometry, Schedule>(x, codes, scales, shared, inverse_weight_divisor,
                                           parent_rows, flat_row0, 0, lane, accumulators);
}

template <class Geometry, class Schedule, class Epilogue, class Output>
__global__ __launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void nvfp4_gemv_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, float inverse_weight_divisor, Epilogue epilogue,
    Output output) {
    static_assert((Geometry::kOutputRows % 128) == 0);
    static_assert((Schedule::kRowsPerCta % 4) == 0);
    static_assert((128 % Schedule::kRowsPerCta) == 0);

    __shared__ Nvfp4GemvSharedStorage<Geometry, Schedule> shared;
    constexpr int kPartialGroups = Schedule::kWarpsPerGroup > 1 ? Schedule::kGroupsPerCta : 1;
    constexpr int kPartialRows   = Schedule::kWarpsPerGroup > 1 ? Schedule::kRowsPerWarp : 1;
    constexpr int kPartialWarps  = Schedule::kWarpsPerGroup > 1 ? Schedule::kWarpsPerGroup : 1;
    __shared__ float partials[kPartialGroups][kPartialRows][kPartialWarps];
    constexpr int kCtasPerM128   = 128 / Schedule::kRowsPerCta;
    const int m_tile           = static_cast<int>(blockIdx.x) / kCtasPerM128;
    const int cta_in_tile      = static_cast<int>(blockIdx.x) - m_tile * kCtasPerM128;
    const int rmod_base        = cta_in_tile * (Schedule::kRowsPerCta / 4);
    stage_nvfp4_scales<Geometry, Schedule>(scales, shared, m_tile, rmod_base);

    const int tid           = static_cast<int>(threadIdx.x);
    const int lane          = tid & 31;
    const int warp          = tid >> 5;
    const int group_id      = warp / Schedule::kWarpsPerGroup;
    const int warp_in_group = warp - group_id * Schedule::kWarpsPerGroup;
    const int flat_row0     = group_id * Schedule::kRowsPerWarp;
    int parent_rows[Schedule::kRowsPerWarp];
#pragma unroll
    for (int local_row = 0; local_row < Schedule::kRowsPerWarp; ++local_row) {
        const int flat_row     = flat_row0 + local_row;
        const int rmod         = rmod_base + flat_row / 4;
        const int quartile     = flat_row & 3;
        parent_rows[local_row] = m_tile * 128 + rmod + quartile * 32;
    }

    float accumulators[Schedule::kRowsPerWarp][Schedule::kAccumulatorChains] = {};
    compute_nvfp4_rows<Geometry, Schedule>(x, codes, scales, shared, inverse_weight_divisor,
                                           parent_rows, flat_row0, warp_in_group, lane,
                                           accumulators);

#pragma unroll
    for (int local_row = 0; local_row < Schedule::kRowsPerWarp; ++local_row) {
        float total = 0.0F;
#pragma unroll
        for (int chain = 0; chain < Schedule::kAccumulatorChains; ++chain) {
            total += accumulators[local_row][chain];
        }
        total = warp_reduce_sum(total);
        if constexpr (Schedule::kWarpsPerGroup == 1) {
            if (lane == 0) {
                const int parent_row = parent_rows[local_row];
                output.store(parent_row, 0, epilogue.apply(parent_row, 0, total));
            }
        } else {
            if (lane == 0) {
                partials[group_id][local_row][warp_in_group] = total;
            }
        }
    }

    if constexpr (Schedule::kWarpsPerGroup > 1) {
        __syncthreads();
        if (tid < Schedule::kRowsPerCta) {
            const int grp       = tid / Schedule::kRowsPerWarp;
            const int local_row = tid - grp * Schedule::kRowsPerWarp;
            const int flat_row  = grp * Schedule::kRowsPerWarp + local_row;
            const int rmod      = rmod_base + flat_row / 4;
            const int quartile  = flat_row & 3;
            const int parent_row = m_tile * 128 + rmod + quartile * 32;
            float total         = 0.0F;
#pragma unroll
            for (int w = 0; w < Schedule::kWarpsPerGroup; ++w) {
                total += partials[grp][local_row][w];
            }
            output.store(parent_row, 0, epilogue.apply(parent_row, 0, total));
        }
    }
}

// Fused multi-matrix M=1 GEMV sharing one activation vector x in L1/L2 (RTX 5090 cold-L2:
// gate+up [19968,6656]x2 0.0975 ms @ 1,533.5 GB/s; qkvg [4096,4096,256,256]x6656 0.0238 ms
// vs 0.038 ms separate, cutting 52 or 156 kernel launches per decode token).
template <class Geometry, class Schedule>
__global__ __launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm)
void nvfp4_gemv_grid2_kernel(const __nv_bfloat16* __restrict__ x,
                             const std::uint8_t* __restrict__ codes0,
                             const std::uint8_t* __restrict__ scales0, float inv_div0,
                             __nv_bfloat16* __restrict__ out0,
                             const std::uint8_t* __restrict__ codes1,
                             const std::uint8_t* __restrict__ scales1, float inv_div1,
                             __nv_bfloat16* __restrict__ out1) {
    static_assert(Schedule::kScaleAccess == Nvfp4ScaleAccess::Direct);
    static_assert(Schedule::kWarpsPerGroup == 1);
    static_assert((128 % Schedule::kRowsPerCta) == 0);

    const bool second          = blockIdx.y != 0;
    const std::uint8_t* codes  = second ? codes1 : codes0;
    const std::uint8_t* scales = second ? scales1 : scales0;
    const float inv_div        = second ? inv_div1 : inv_div0;
    __nv_bfloat16* out         = second ? out1 : out0;

    constexpr int kCtasPerM128 = 128 / Schedule::kRowsPerCta;
    const int m_tile           = static_cast<int>(blockIdx.x) / kCtasPerM128;
    const int cta_in_tile      = static_cast<int>(blockIdx.x) - m_tile * kCtasPerM128;
    const int rmod_base        = cta_in_tile * (Schedule::kRowsPerCta / 4);
    const int tid              = static_cast<int>(threadIdx.x);
    const int lane             = tid & 31;
    const int warp             = tid >> 5;
    const int flat_row0        = warp * Schedule::kRowsPerWarp;
    int parent_rows[Schedule::kRowsPerWarp];
#pragma unroll
    for (int local_row = 0; local_row < Schedule::kRowsPerWarp; ++local_row) {
        const int flat_row     = flat_row0 + local_row;
        parent_rows[local_row] = m_tile * 128 + rmod_base + (flat_row / 4) + (flat_row & 3) * 32;
    }
    Nvfp4GemvSharedStorage<Geometry, Schedule> unused_shared;
    float accumulators[Schedule::kRowsPerWarp][Schedule::kAccumulatorChains] = {};
    compute_nvfp4_rows<Geometry, Schedule>(x, codes, scales, unused_shared, inv_div, parent_rows,
                                           flat_row0, 0, lane, accumulators);
#pragma unroll
    for (int local_row = 0; local_row < Schedule::kRowsPerWarp; ++local_row) {
        float total = 0.0F;
#pragma unroll
        for (int chain = 0; chain < Schedule::kAccumulatorChains; ++chain) {
            total += accumulators[local_row][chain];
        }
        total = warp_reduce_sum(total);
        if (lane == 0) { out[parent_rows[local_row]] = __float2bfloat16_rn(total); }
    }
}

template <class Geometry, class Schedule>
__global__ __launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm)
void nvfp4_gemv_multi4_kernel(const __nv_bfloat16* __restrict__ x,
                              const std::uint8_t* __restrict__ c0, const std::uint8_t* __restrict__ s0, float d0, __nv_bfloat16* __restrict__ o0, int b0,
                              const std::uint8_t* __restrict__ c1, const std::uint8_t* __restrict__ s1, float d1, __nv_bfloat16* __restrict__ o1, int b1,
                              const std::uint8_t* __restrict__ c2, const std::uint8_t* __restrict__ s2, float d2, __nv_bfloat16* __restrict__ o2, int b2,
                              const std::uint8_t* __restrict__ c3, const std::uint8_t* __restrict__ s3, float d3, __nv_bfloat16* __restrict__ o3) {
    static_assert(Schedule::kScaleAccess == Nvfp4ScaleAccess::Direct);
    static_assert(Schedule::kWarpsPerGroup == 1);
    static_assert((128 % Schedule::kRowsPerCta) == 0);

    int b = static_cast<int>(blockIdx.x);
    const std::uint8_t* codes;
    const std::uint8_t* scales;
    float inv_div;
    __nv_bfloat16* out;
    if (b < b0) { codes = c0; scales = s0; inv_div = d0; out = o0; }
    else if (b < b0 + b1) { b -= b0; codes = c1; scales = s1; inv_div = d1; out = o1; }
    else if (b < b0 + b1 + b2) { b -= b0 + b1; codes = c2; scales = s2; inv_div = d2; out = o2; }
    else { b -= b0 + b1 + b2; codes = c3; scales = s3; inv_div = d3; out = o3; }

    constexpr int kCtasPerM128 = 128 / Schedule::kRowsPerCta;
    const int m_tile           = b / kCtasPerM128;
    const int cta_in_tile      = b - m_tile * kCtasPerM128;
    const int rmod_base        = cta_in_tile * (Schedule::kRowsPerCta / 4);
    const int tid              = static_cast<int>(threadIdx.x);
    const int lane             = tid & 31;
    const int warp             = tid >> 5;
    const int flat_row0        = warp * Schedule::kRowsPerWarp;
    int parent_rows[Schedule::kRowsPerWarp];
#pragma unroll
    for (int local_row = 0; local_row < Schedule::kRowsPerWarp; ++local_row) {
        const int flat_row     = flat_row0 + local_row;
        parent_rows[local_row] = m_tile * 128 + rmod_base + (flat_row / 4) + (flat_row & 3) * 32;
    }
    Nvfp4GemvSharedStorage<Geometry, Schedule> unused_shared;
    float accumulators[Schedule::kRowsPerWarp][Schedule::kAccumulatorChains] = {};
    compute_nvfp4_rows<Geometry, Schedule>(x, codes, scales, unused_shared, inv_div, parent_rows,
                                           flat_row0, 0, lane, accumulators);
#pragma unroll
    for (int local_row = 0; local_row < Schedule::kRowsPerWarp; ++local_row) {
        float total = 0.0F;
#pragma unroll
        for (int chain = 0; chain < Schedule::kAccumulatorChains; ++chain) {
            total += accumulators[local_row][chain];
        }
        total = warp_reduce_sum(total);
        if (lane == 0) { out[parent_rows[local_row]] = __float2bfloat16_rn(total); }
    }
}

} // namespace sinfer::ops::detail
