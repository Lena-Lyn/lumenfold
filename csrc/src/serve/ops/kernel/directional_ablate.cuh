#pragma once

#include "ops/common/warp.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace sinfer::ops::detail {

// Reduces `x` across the entire block and broadcasts the total to every thread.
// Callers supply dedicated (`sums`, `bcast`) scratch per reduction site so consecutive
// reductions in one kernel need no extra barrier between them.
template <int Block>
__device__ __forceinline__ float da_block_sum(float x, float* sums, float* bcast) {
    static_assert(Block >= kWarpSize && Block <= 1024 && (Block & (Block - 1)) == 0);
    constexpr int kWarps = Block / kWarpSize;
    const int lane       = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    const int warp       = static_cast<int>(threadIdx.x) / kWarpSize;
    x = warp_reduce_sum(x);
    if constexpr (kWarps == 1) {
        return __shfl_sync(kFullWarpMask, x, 0);
    }
    if (lane == 0) { sums[warp] = x; }
    __syncthreads();
    if (warp == 0) {
        const float partial = lane < kWarps ? sums[lane] : 0.0F;
        const float total   = warp_reduce_sum<kWarps>(partial);
        if (lane == 0) { *bcast = total; }
    }
    __syncthreads();
    return *bcast;
}

template <typename T>
__device__ __forceinline__ float da_load_elem(const T* ptr) {
    if constexpr (sizeof(T) == 2) {
        return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(ptr));
    } else {
        return *reinterpret_cast<const float*>(ptr);
    }
}

template <typename T>
__device__ __forceinline__ void da_store_elem(T* ptr, float val) {
    if constexpr (sizeof(T) == 2) {
        *reinterpret_cast<__nv_bfloat16*>(ptr) = __float2bfloat16_rn(val);
    } else {
        *reinterpret_cast<float*>(ptr) = val;
    }
}

// Fast 1-pass CTA-per-row fused ablation + RMSNorm + residual add for even aligned D <= 8192.
// With Block=512 and MaxPairs=8, D=6656 takes 7 pairs/thread in registers with a single pass over
// global memory and exact FP32 intermediates between ablation and post-norm.
template <typename XT, typename ResT, bool UnitOffset, bool HasDir, int Block, int MaxPairs>
__launch_bounds__(Block) __global__
    void directional_ablate_rmsnorm_add_fast_kernel(const XT* __restrict__ x,
                                                    const __nv_bfloat16* __restrict__ norm_weight,
                                                    const float* __restrict__ direction,
                                                    float strength, float eps,
                                                    ResT* __restrict__ residual,
                                                    std::int32_t d, std::int64_t rows) {
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x);
    if (row >= rows) { return; }
    const int pairs             = d >> 1;
    const std::int64_t row_base = row * static_cast<std::int64_t>(d);
    const auto* w2              = reinterpret_cast<const __nv_bfloat162*>(norm_weight);
    const auto* v2              = HasDir ? reinterpret_cast<const float2*>(direction) : nullptr;

    float2 y_reg[MaxPairs];
    float2 v_reg[HasDir ? MaxPairs : 1];
    float dot = 0.0F;

#pragma unroll
    for (int k = 0; k < MaxPairs; ++k) {
        const int pair = static_cast<int>(threadIdx.x) + k * Block;
        if (pair < pairs) {
            const std::int64_t idx = row_base + static_cast<std::int64_t>(pair) * 2;
            if constexpr (sizeof(XT) == 2) {
                y_reg[k] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(x + idx));
            } else {
                y_reg[k] = *reinterpret_cast<const float2*>(x + idx);
            }
            if constexpr (HasDir) {
                v_reg[k] = v2[pair];
                dot += v_reg[k].x * y_reg[k].x + v_reg[k].y * y_reg[k].y;
            }
        }
    }

    __shared__ float sums_dot[Block / kWarpSize];
    __shared__ float sums_sq[Block / kWarpSize];
    __shared__ float bcast_dot;
    __shared__ float bcast_sq;
    if constexpr (HasDir) {
        const float total_dot = da_block_sum<Block>(dot, sums_dot, &bcast_dot);
        const float coeff     = strength * total_dot;
        float sq              = 0.0F;
#pragma unroll
        for (int k = 0; k < MaxPairs; ++k) {
            const int pair = static_cast<int>(threadIdx.x) + k * Block;
            if (pair < pairs) {
                y_reg[k].x = __fmaf_rn(-coeff, v_reg[k].x, y_reg[k].x);
                y_reg[k].y = __fmaf_rn(-coeff, v_reg[k].y, y_reg[k].y);
                sq += y_reg[k].x * y_reg[k].x + y_reg[k].y * y_reg[k].y;
            }
        }
        const float total_sq = da_block_sum<Block>(sq, sums_sq, &bcast_sq);
        const float inv      = rsqrtf(total_sq / static_cast<float>(d) + eps);
#pragma unroll
        for (int k = 0; k < MaxPairs; ++k) {
            const int pair = static_cast<int>(threadIdx.x) + k * Block;
            if (pair < pairs) {
                const float2 wf = __bfloat1622float2(w2[pair]);
                const float gx  = UnitOffset ? (wf.x + 1.0F) : wf.x;
                const float gy  = UnitOffset ? (wf.y + 1.0F) : wf.y;
                const float nx  = y_reg[k].x * inv * gx;
                const float ny  = y_reg[k].y * inv * gy;
                const std::int64_t idx = row_base + static_cast<std::int64_t>(pair) * 2;
                if constexpr (sizeof(ResT) == 2) {
                    const float2 r =
                        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(residual + idx));
                    const float rx = __bfloat162float(__float2bfloat16_rn(nx)) + r.x;
                    const float ry = __bfloat162float(__float2bfloat16_rn(ny)) + r.y;
                    *reinterpret_cast<__nv_bfloat162*>(residual + idx) =
                        __floats2bfloat162_rn(rx, ry);
                } else {
                    const float2 r = *reinterpret_cast<const float2*>(residual + idx);
                    *reinterpret_cast<float2*>(residual + idx) = make_float2(r.x + nx, r.y + ny);
                }
            }
        }
    } else {
        float sq = 0.0F;
#pragma unroll
        for (int k = 0; k < MaxPairs; ++k) {
            const int pair = static_cast<int>(threadIdx.x) + k * Block;
            if (pair < pairs) { sq += y_reg[k].x * y_reg[k].x + y_reg[k].y * y_reg[k].y; }
        }
        const float total_sq = da_block_sum<Block>(sq, sums_sq, &bcast_sq);
        const float inv      = rsqrtf(total_sq / static_cast<float>(d) + eps);
#pragma unroll
        for (int k = 0; k < MaxPairs; ++k) {
            const int pair = static_cast<int>(threadIdx.x) + k * Block;
            if (pair < pairs) {
                const float2 wf = __bfloat1622float2(w2[pair]);
                const float gx  = UnitOffset ? (wf.x + 1.0F) : wf.x;
                const float gy  = UnitOffset ? (wf.y + 1.0F) : wf.y;
                const float nx  = y_reg[k].x * inv * gx;
                const float ny  = y_reg[k].y * inv * gy;
                const std::int64_t idx = row_base + static_cast<std::int64_t>(pair) * 2;
                if constexpr (sizeof(ResT) == 2) {
                    const float2 r =
                        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(residual + idx));
                    *reinterpret_cast<__nv_bfloat162*>(residual + idx) =
                        __floats2bfloat162_rn(__bfloat162float(__float2bfloat16_rn(nx)) + r.x,
                                              __bfloat162float(__float2bfloat16_rn(ny)) + r.y);
                } else {
                    const float2 r = *reinterpret_cast<const float2*>(residual + idx);
                    *reinterpret_cast<float2*>(residual + idx) = make_float2(r.x + nx, r.y + ny);
                }
            }
        }
    }
}

template <typename XT, typename ResT, bool UnitOffset, bool HasDir, int Block>
__launch_bounds__(Block) __global__
    void directional_ablate_rmsnorm_add_generic_kernel(const XT* __restrict__ x,
                                                       const __nv_bfloat16* __restrict__ norm_weight,
                                                       const float* __restrict__ direction,
                                                       float strength, float eps,
                                                       ResT* __restrict__ residual,
                                                       std::int32_t d, std::int64_t rows) {
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x);
    if (row >= rows) { return; }
    const std::int64_t row_base = row * static_cast<std::int64_t>(d);
    __shared__ float sums_dot[Block / kWarpSize];
    __shared__ float sums_sq[Block / kWarpSize];
    __shared__ float bcast_dot;
    __shared__ float bcast_sq;

    float coeff = 0.0F;
    if constexpr (HasDir) {
        float dot = 0.0F;
        for (std::int32_t i = static_cast<std::int32_t>(threadIdx.x); i < d; i += Block) {
            dot += direction[i] * da_load_elem(x + row_base + i);
        }
        coeff = strength * da_block_sum<Block>(dot, sums_dot, &bcast_dot);
    }
    float sq = 0.0F;
    for (std::int32_t i = static_cast<std::int32_t>(threadIdx.x); i < d; i += Block) {
        float y = da_load_elem(x + row_base + i);
        if constexpr (HasDir) { y = __fmaf_rn(-coeff, direction[i], y); }
        sq += y * y;
    }
    const float inv = rsqrtf(da_block_sum<Block>(sq, sums_sq, &bcast_sq) / static_cast<float>(d) + eps);
    for (std::int32_t i = static_cast<std::int32_t>(threadIdx.x); i < d; i += Block) {
        float y = da_load_elem(x + row_base + i);
        if constexpr (HasDir) { y = __fmaf_rn(-coeff, direction[i], y); }
        const float w    = __bfloat162float(norm_weight[i]);
        const float gain = UnitOffset ? (w + 1.0F) : w;
        const float n    = y * inv * gain;
        const float r    = da_load_elem(residual + row_base + i);
        if constexpr (sizeof(ResT) == 2) {
            da_store_elem(residual + row_base + i, __bfloat162float(__float2bfloat16_rn(n)) + r);
        } else {
            da_store_elem(residual + row_base + i, r + n);
        }
    }
}

template <typename XT, int Block, int MaxPairs>
__launch_bounds__(Block) __global__
    void directional_ablate_inplace_fast_kernel(XT* __restrict__ x,
                                                const float* __restrict__ direction,
                                                float strength, std::int32_t d,
                                                std::int64_t rows) {
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x);
    if (row >= rows) { return; }
    const int pairs             = d >> 1;
    const std::int64_t row_base = row * static_cast<std::int64_t>(d);
    const auto* v2              = reinterpret_cast<const float2*>(direction);

    float2 y_reg[MaxPairs];
    float2 v_reg[MaxPairs];
    float dot = 0.0F;
#pragma unroll
    for (int k = 0; k < MaxPairs; ++k) {
        const int pair = static_cast<int>(threadIdx.x) + k * Block;
        if (pair < pairs) {
            const std::int64_t idx = row_base + static_cast<std::int64_t>(pair) * 2;
            if constexpr (sizeof(XT) == 2) {
                y_reg[k] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(x + idx));
            } else {
                y_reg[k] = *reinterpret_cast<const float2*>(x + idx);
            }
            v_reg[k] = v2[pair];
            dot += v_reg[k].x * y_reg[k].x + v_reg[k].y * y_reg[k].y;
        }
    }
    __shared__ float sums_dot[Block / kWarpSize];
    __shared__ float bcast_dot;
    const float coeff = strength * da_block_sum<Block>(dot, sums_dot, &bcast_dot);
#pragma unroll
    for (int k = 0; k < MaxPairs; ++k) {
        const int pair = static_cast<int>(threadIdx.x) + k * Block;
        if (pair < pairs) {
            const float ox = __fmaf_rn(-coeff, v_reg[k].x, y_reg[k].x);
            const float oy = __fmaf_rn(-coeff, v_reg[k].y, y_reg[k].y);
            const std::int64_t idx = row_base + static_cast<std::int64_t>(pair) * 2;
            if constexpr (sizeof(XT) == 2) {
                *reinterpret_cast<__nv_bfloat162*>(x + idx) = __floats2bfloat162_rn(ox, oy);
            } else {
                *reinterpret_cast<float2*>(x + idx) = make_float2(ox, oy);
            }
        }
    }
}

template <typename XT, int Block>
__launch_bounds__(Block) __global__
    void directional_ablate_inplace_generic_kernel(XT* __restrict__ x,
                                                   const float* __restrict__ direction,
                                                   float strength, std::int32_t d,
                                                   std::int64_t rows) {
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x);
    if (row >= rows) { return; }
    const std::int64_t row_base = row * static_cast<std::int64_t>(d);
    float dot                   = 0.0F;
    for (std::int32_t i = static_cast<std::int32_t>(threadIdx.x); i < d; i += Block) {
        dot += direction[i] * da_load_elem(x + row_base + i);
    }
    __shared__ float sums_dot[Block / kWarpSize];
    __shared__ float bcast_dot;
    const float coeff = strength * da_block_sum<Block>(dot, sums_dot, &bcast_dot);
    for (std::int32_t i = static_cast<std::int32_t>(threadIdx.x); i < d; i += Block) {
        const float y = da_load_elem(x + row_base + i);
        da_store_elem(x + row_base + i, __fmaf_rn(-coeff, direction[i], y));
    }
}

} // namespace sinfer::ops::detail
