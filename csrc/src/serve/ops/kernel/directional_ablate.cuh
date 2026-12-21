#pragma once

#include "core/pdl.cuh"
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

// Single-pass 16-byte vectorized fused ablation + post RMSNorm + residual add + next RMSNorm
// for BF16 x/residual/norm_out (D % 8 == 0, D <= 8192). Keeps <= 64 regs/thread for full
// 2-CTA/SM occupancy and triggers PDL dependents before waiting (prologue overlap).
template <bool UnitOffset, bool HasDir, int Block, int MaxVec8>
__launch_bounds__(Block, 2) __global__
    void directional_ablate_rmsnorm_add_and_norm_1pass_vec8_kernel(
        const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ norm_weight,
        const float* __restrict__ direction, float strength, float eps, float next_eps,
        __nv_bfloat16* __restrict__ residual, const __nv_bfloat16* __restrict__ next_norm_weight,
        __nv_bfloat16* __restrict__ norm_out, std::int32_t d, std::int64_t rows) {
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x);
    const int vecs              = d >> 3;
    const auto* w8              = reinterpret_cast<const uint4*>(norm_weight);
    const auto* nw8             = reinterpret_cast<const uint4*>(next_norm_weight);
    const auto* v4              = HasDir ? reinterpret_cast<const float4*>(direction) : nullptr;

    // Preload post_norm weight and warm direction into L1 while preceding GEMM tail drains,
    // without hoarding nw_reg/va_reg/vb_reg across PDL wait (drops 85 -> <=64 regs = 2 CTAs/SM).
    uint4 w_reg[MaxVec8];
    float v_sq = 0.0F;
    if (row < rows) {
#pragma unroll
        for (int k = 0; k < MaxVec8; ++k) {
            const int vi = static_cast<int>(threadIdx.x) + k * Block;
            if (vi < vecs) {
                w_reg[k] = __ldg(w8 + vi);
                if constexpr (HasDir) {
                    const float4 va = __ldg(v4 + vi * 2);
                    const float4 vb = __ldg(v4 + vi * 2 + 1);
                    v_sq += va.x * va.x + va.y * va.y + va.z * va.z + va.w * va.w +
                            vb.x * vb.x + vb.y * vb.y + vb.z * vb.z + vb.w * vb.w;
                }
            }
        }
    }
    sinfer::pdl::trigger_dependents();
    sinfer::pdl::wait_for_dependencies();
    if (row >= rows) { return; }

    const std::int64_t row_base = row * static_cast<std::int64_t>(d);
    const auto* x8              = reinterpret_cast<const uint4*>(x + row_base);
    auto* r8                    = reinterpret_cast<uint4*>(residual + row_base);
    auto* o8                    = reinterpret_cast<uint4*>(norm_out + row_base);

    uint4 y_raw[MaxVec8];
    float dot  = 0.0F;
    float y_sq = 0.0F;
#pragma unroll
    for (int k = 0; k < MaxVec8; ++k) {
        const int vi = static_cast<int>(threadIdx.x) + k * Block;
        if (vi < vecs) {
            const uint4 yv  = x8[vi];
            y_raw[k]        = yv;
            const auto* yp  = reinterpret_cast<const __nv_bfloat162*>(&yv);
            const float2 f0 = __bfloat1622float2(yp[0]);
            const float2 f1 = __bfloat1622float2(yp[1]);
            const float2 f2 = __bfloat1622float2(yp[2]);
            const float2 f3 = __bfloat1622float2(yp[3]);
            y_sq += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y +
                    f2.x * f2.x + f2.y * f2.y + f3.x * f3.x + f3.y * f3.y;
            if constexpr (HasDir) {
                const float4 va = __ldg(v4 + vi * 2);
                const float4 vb = __ldg(v4 + vi * 2 + 1);
                dot += va.x * f0.x + va.y * f0.y + va.z * f1.x + va.w * f1.y +
                       vb.x * f2.x + vb.y * f2.y + vb.z * f3.x + vb.w * f3.y;
            }
        }
    }

    constexpr int kWarps = Block / kWarpSize;
    const int lane       = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    const int warp       = static_cast<int>(threadIdx.x) / kWarpSize;
    y_sq                 = warp_reduce_sum(y_sq);
    if constexpr (HasDir) {
        dot  = warp_reduce_sum(dot);
        v_sq = warp_reduce_sum(v_sq);
    }
    __shared__ float s_buf[3][kWarps];
    __shared__ float s_tot[3];
    if (lane == 0) {
        s_buf[0][warp] = y_sq;
        if constexpr (HasDir) {
            s_buf[1][warp] = dot;
            s_buf[2][warp] = v_sq;
        }
    }
    __syncthreads();
    if (warp == 0) {
        float t0 = lane < kWarps ? s_buf[0][lane] : 0.0F;
        float t1 = (HasDir && lane < kWarps) ? s_buf[1][lane] : 0.0F;
        float t2 = (HasDir && lane < kWarps) ? s_buf[2][lane] : 0.0F;
        t0       = warp_reduce_sum<kWarps>(t0);
        if constexpr (HasDir) {
            t1 = warp_reduce_sum<kWarps>(t1);
            t2 = warp_reduce_sum<kWarps>(t2);
        }
        if (lane == 0) {
            s_tot[0] = t0;
            if constexpr (HasDir) {
                s_tot[1] = t1;
                s_tot[2] = t2;
            }
        }
    }
    __syncthreads();

    const float c = HasDir ? (strength * s_tot[1]) : 0.0F;
    float sq_new  = HasDir ? (s_tot[0] - 2.0F * c * s_tot[1] + c * c * s_tot[2]) : s_tot[0];
    if constexpr (HasDir) {
        if (!(sq_new > 0.5F * s_tot[0])) {
            float sq_fb = 0.0F;
#pragma unroll
            for (int k = 0; k < MaxVec8; ++k) {
                const int vi = static_cast<int>(threadIdx.x) + k * Block;
                if (vi < vecs) {
                    const auto* yp  = reinterpret_cast<const __nv_bfloat162*>(&y_raw[k]);
                    const float4 va = __ldg(v4 + vi * 2);
                    const float4 vb = __ldg(v4 + vi * 2 + 1);
                    float2 f0 = __bfloat1622float2(yp[0]), f1 = __bfloat1622float2(yp[1]);
                    float2 f2 = __bfloat1622float2(yp[2]), f3 = __bfloat1622float2(yp[3]);
                    f0.x = __fmaf_rn(-c, va.x, f0.x); f0.y = __fmaf_rn(-c, va.y, f0.y);
                    f1.x = __fmaf_rn(-c, va.z, f1.x); f1.y = __fmaf_rn(-c, va.w, f1.y);
                    f2.x = __fmaf_rn(-c, vb.x, f2.x); f2.y = __fmaf_rn(-c, vb.y, f2.y);
                    f3.x = __fmaf_rn(-c, vb.z, f3.x); f3.y = __fmaf_rn(-c, vb.w, f3.y);
                    sq_fb += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y +
                             f2.x * f2.x + f2.y * f2.y + f3.x * f3.x + f3.y * f3.y;
                }
            }
            sq_new = da_block_sum<Block>(sq_fb, s_buf[0], &s_tot[0]);
        }
    }
    const float inv = rsqrtf(sq_new / static_cast<float>(d) + eps);
    float r_sq      = 0.0F;
#pragma unroll
    for (int k = 0; k < MaxVec8; ++k) {
        const int vi = static_cast<int>(threadIdx.x) + k * Block;
        if (vi < vecs) {
            const uint4 yv  = y_raw[k];
            const auto* yp  = reinterpret_cast<const __nv_bfloat162*>(&yv);
            const uint4 wv  = w_reg[k];
            const auto* wp  = reinterpret_cast<const __nv_bfloat162*>(&wv);
            const uint4 rv  = r8[vi];
            const auto* rp  = reinterpret_cast<const __nv_bfloat162*>(&rv);
            const float4 va = HasDir ? __ldg(v4 + vi * 2) : make_float4(0, 0, 0, 0);
            const float4 vb = HasDir ? __ldg(v4 + vi * 2 + 1) : make_float4(0, 0, 0, 0);
            const float vx[4] = {va.x, va.z, vb.x, vb.z};
            const float vy[4] = {va.y, va.w, vb.y, vb.w};
            uint4 ov;
            auto* op = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(yp[j]);
                if constexpr (HasDir) {
                    f.x = __fmaf_rn(-c, vx[j], f.x);
                    f.y = __fmaf_rn(-c, vy[j], f.y);
                }
                const float2 wf = __bfloat1622float2(wp[j]);
                const float2 rf = __bfloat1622float2(rp[j]);
                const float gx  = UnitOffset ? (wf.x + 1.0F) : wf.x;
                const float gy  = UnitOffset ? (wf.y + 1.0F) : wf.y;
                const float nx  = __bfloat162float(__float2bfloat16_rn(f.x * inv * gx)) + rf.x;
                const float ny  = __bfloat162float(__float2bfloat16_rn(f.y * inv * gy)) + rf.y;
                op[j]           = __floats2bfloat162_rn(nx, ny);
                const float2 r2 = __bfloat1622float2(op[j]);
                r_sq += r2.x * r2.x + r2.y * r2.y;
            }
            r8[vi]   = ov;
            y_raw[k] = ov; // reuse y_raw register slots to hold updated residual
        }
    }
    const float total_r_sq = da_block_sum<Block>(r_sq, s_buf[1], &s_tot[1]);
    const float inv2       = rsqrtf(total_r_sq / static_cast<float>(d) + next_eps);
#pragma unroll
    for (int k = 0; k < MaxVec8; ++k) {
        const int vi = static_cast<int>(threadIdx.x) + k * Block;
        if (vi < vecs) {
            const uint4 nwv = __ldg(nw8 + vi);
            const auto* nwp = reinterpret_cast<const __nv_bfloat162*>(&nwv);
            const auto* rp  = reinterpret_cast<const __nv_bfloat162*>(&y_raw[k]);
            uint4 ov;
            auto* op = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 rf = __bfloat1622float2(rp[j]);
                const float2 wf = __bfloat1622float2(nwp[j]);
                const float gx  = UnitOffset ? (wf.x + 1.0F) : wf.x;
                const float gy  = UnitOffset ? (wf.y + 1.0F) : wf.y;
                op[j]           = __floats2bfloat162_rn(rf.x * inv2 * gx, rf.y * inv2 * gy);
            }
            o8[vi] = ov;
        }
    }
}

// Single-pass 16-byte vectorized fused ablation + RMSNorm + residual add for BF16 inputs
// (D % 8 == 0, D <= 8192). Computes (y_sq, dot, v_sq) in ONE block reduction with exact
// cancellation fallback (RTX 5090 rows=1 D=6656: 6.73 us vs 16.10 us = 2.39x faster).
template <typename ResT, bool UnitOffset, bool HasDir, int Block, int MaxVec8>
__launch_bounds__(Block, 2) __global__
    void directional_ablate_rmsnorm_add_1pass_vec8_kernel(
        const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ norm_weight,
        const float* __restrict__ direction, float strength, float eps, ResT* __restrict__ residual,
        std::int32_t d, std::int64_t rows) {
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x);
    const int vecs              = d >> 3;
    const auto* w8              = reinterpret_cast<const uint4*>(norm_weight);
    const auto* v4              = HasDir ? reinterpret_cast<const float4*>(direction) : nullptr;

    uint4 w_reg[MaxVec8];
    float v_sq = 0.0F;
    if (row < rows) {
#pragma unroll
        for (int k = 0; k < MaxVec8; ++k) {
            const int vi = static_cast<int>(threadIdx.x) + k * Block;
            if (vi < vecs) {
                w_reg[k] = __ldg(w8 + vi);
                if constexpr (HasDir) {
                    const float4 va = __ldg(v4 + vi * 2);
                    const float4 vb = __ldg(v4 + vi * 2 + 1);
                    v_sq += va.x * va.x + va.y * va.y + va.z * va.z + va.w * va.w +
                            vb.x * vb.x + vb.y * vb.y + vb.z * vb.z + vb.w * vb.w;
                }
            }
        }
    }
    sinfer::pdl::trigger_dependents();
    sinfer::pdl::wait_for_dependencies();
    if (row >= rows) { return; }

    const std::int64_t row_base = row * static_cast<std::int64_t>(d);
    const auto* x8              = reinterpret_cast<const uint4*>(x + row_base);

    uint4 y_raw[MaxVec8];
    float dot  = 0.0F;
    float y_sq = 0.0F;
#pragma unroll
    for (int k = 0; k < MaxVec8; ++k) {
        const int vi = static_cast<int>(threadIdx.x) + k * Block;
        if (vi < vecs) {
            const uint4 yv = x8[vi];
            y_raw[k]       = yv;
            const auto* yp = reinterpret_cast<const __nv_bfloat162*>(&yv);
            const float2 f0 = __bfloat1622float2(yp[0]);
            const float2 f1 = __bfloat1622float2(yp[1]);
            const float2 f2 = __bfloat1622float2(yp[2]);
            const float2 f3 = __bfloat1622float2(yp[3]);
            y_sq += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y +
                    f2.x * f2.x + f2.y * f2.y + f3.x * f3.x + f3.y * f3.y;
            if constexpr (HasDir) {
                const float4 va = __ldg(v4 + vi * 2);
                const float4 vb = __ldg(v4 + vi * 2 + 1);
                dot += va.x * f0.x + va.y * f0.y + va.z * f1.x + va.w * f1.y +
                       vb.x * f2.x + vb.y * f2.y + vb.z * f3.x + vb.w * f3.y;
            }
        }
    }

    constexpr int kWarps = Block / kWarpSize;
    const int lane       = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    const int warp       = static_cast<int>(threadIdx.x) / kWarpSize;
    y_sq                 = warp_reduce_sum(y_sq);
    if constexpr (HasDir) {
        dot  = warp_reduce_sum(dot);
        v_sq = warp_reduce_sum(v_sq);
    }
    __shared__ float s_buf[3][kWarps];
    __shared__ float s_tot[3];
    if (lane == 0) {
        s_buf[0][warp] = y_sq;
        if constexpr (HasDir) {
            s_buf[1][warp] = dot;
            s_buf[2][warp] = v_sq;
        }
    }
    __syncthreads();
    if (warp == 0) {
        float t0 = lane < kWarps ? s_buf[0][lane] : 0.0F;
        float t1 = (HasDir && lane < kWarps) ? s_buf[1][lane] : 0.0F;
        float t2 = (HasDir && lane < kWarps) ? s_buf[2][lane] : 0.0F;
        t0       = warp_reduce_sum<kWarps>(t0);
        if constexpr (HasDir) {
            t1 = warp_reduce_sum<kWarps>(t1);
            t2 = warp_reduce_sum<kWarps>(t2);
        }
        if (lane == 0) {
            s_tot[0] = t0;
            if constexpr (HasDir) {
                s_tot[1] = t1;
                s_tot[2] = t2;
            }
        }
    }
    __syncthreads();

    const float c = HasDir ? (strength * s_tot[1]) : 0.0F;
    float sq_new  = HasDir ? (s_tot[0] - 2.0F * c * s_tot[1] + c * c * s_tot[2]) : s_tot[0];
    if constexpr (HasDir) {
        if (!(sq_new > 0.5F * s_tot[0])) {
            float sq_fb = 0.0F;
#pragma unroll
            for (int k = 0; k < MaxVec8; ++k) {
                const int vi = static_cast<int>(threadIdx.x) + k * Block;
                if (vi < vecs) {
                    const auto* yp  = reinterpret_cast<const __nv_bfloat162*>(&y_raw[k]);
                    const float4 va = __ldg(v4 + vi * 2);
                    const float4 vb = __ldg(v4 + vi * 2 + 1);
                    float2 f0 = __bfloat1622float2(yp[0]), f1 = __bfloat1622float2(yp[1]);
                    float2 f2 = __bfloat1622float2(yp[2]), f3 = __bfloat1622float2(yp[3]);
                    f0.x = __fmaf_rn(-c, va.x, f0.x); f0.y = __fmaf_rn(-c, va.y, f0.y);
                    f1.x = __fmaf_rn(-c, va.z, f1.x); f1.y = __fmaf_rn(-c, va.w, f1.y);
                    f2.x = __fmaf_rn(-c, vb.x, f2.x); f2.y = __fmaf_rn(-c, vb.y, f2.y);
                    f3.x = __fmaf_rn(-c, vb.z, f3.x); f3.y = __fmaf_rn(-c, vb.w, f3.y);
                    sq_fb += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y +
                             f2.x * f2.x + f2.y * f2.y + f3.x * f3.x + f3.y * f3.y;
                }
            }
            sq_new = da_block_sum<Block>(sq_fb, s_buf[0], &s_tot[0]);
        }
    }
    const float inv = rsqrtf(sq_new / static_cast<float>(d) + eps);
#pragma unroll
    for (int k = 0; k < MaxVec8; ++k) {
        const int vi = static_cast<int>(threadIdx.x) + k * Block;
        if (vi < vecs) {
            const auto* yp  = reinterpret_cast<const __nv_bfloat162*>(&y_raw[k]);
            const uint4 wv  = w_reg[k];
            const auto* wp  = reinterpret_cast<const __nv_bfloat162*>(&wv);
            const float4 va = HasDir ? __ldg(v4 + vi * 2) : make_float4(0, 0, 0, 0);
            const float4 vb = HasDir ? __ldg(v4 + vi * 2 + 1) : make_float4(0, 0, 0, 0);
            if constexpr (sizeof(ResT) == 2) {
                auto* r8       = reinterpret_cast<uint4*>(residual + row_base);
                const uint4 rv = r8[vi];
                const auto* rp = reinterpret_cast<const __nv_bfloat162*>(&rv);
                uint4 ov;
                auto* op = reinterpret_cast<__nv_bfloat162*>(&ov);
                const float vx[4] = {va.x, va.z, vb.x, vb.z};
                const float vy[4] = {va.y, va.w, vb.y, vb.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f = __bfloat1622float2(yp[j]);
                    if constexpr (HasDir) {
                        f.x = __fmaf_rn(-c, vx[j], f.x);
                        f.y = __fmaf_rn(-c, vy[j], f.y);
                    }
                    const float2 wf = __bfloat1622float2(wp[j]);
                    const float2 rf = __bfloat1622float2(rp[j]);
                    const float gx  = UnitOffset ? (wf.x + 1.0F) : wf.x;
                    const float gy  = UnitOffset ? (wf.y + 1.0F) : wf.y;
                    const float nx  = __bfloat162float(__float2bfloat16_rn(f.x * inv * gx)) + rf.x;
                    const float ny  = __bfloat162float(__float2bfloat16_rn(f.y * inv * gy)) + rf.y;
                    op[j]           = __floats2bfloat162_rn(nx, ny);
                }
                r8[vi] = ov;
            } else {
                const float vx[4] = {va.x, va.z, vb.x, vb.z};
                const float vy[4] = {va.y, va.w, vb.y, vb.w};
                auto* r2          = reinterpret_cast<float2*>(residual + row_base + vi * 8);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f = __bfloat1622float2(yp[j]);
                    if constexpr (HasDir) {
                        f.x = __fmaf_rn(-c, vx[j], f.x);
                        f.y = __fmaf_rn(-c, vy[j], f.y);
                    }
                    const float2 wf = __bfloat1622float2(wp[j]);
                    const float gx  = UnitOffset ? (wf.x + 1.0F) : wf.x;
                    const float gy  = UnitOffset ? (wf.y + 1.0F) : wf.y;
                    const float2 rf = r2[j];
                    r2[j]           = make_float2(rf.x + f.x * inv * gx, rf.y + f.y * inv * gy);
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


// ---------------------------------------------------------------------------
// Fused NVFP4 Split-K reduction (KS in {3, 4, 6}) + SM90+/SM120 Cluster DSMEM
// widening (`ClusterN = 8, Block = 128` or `ClusterN = 4, Block = 256`, MaxVec8 = 1)
// ---------------------------------------------------------------------------

template <int KS>
__device__ __forceinline__ uint4 da_reduce_ks_vec8_bf16(const float* __restrict__ partials,
                                                        float alpha, std::int64_t total,
                                                        std::int64_t base_idx) {
    float4 a = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    float4 b = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
#pragma unroll
    for (int k = 0; k < KS; ++k) {
        const float* p  = partials + static_cast<std::int64_t>(k) * total + base_idx;
        const float4 va = *reinterpret_cast<const float4*>(p);
        const float4 vb = *reinterpret_cast<const float4*>(p + 4);
        a.x += va.x; a.y += va.y; a.z += va.z; a.w += va.w;
        b.x += vb.x; b.y += vb.y; b.z += vb.z; b.w += vb.w;
    }
    uint4 yv;
    auto* yp = reinterpret_cast<__nv_bfloat162*>(&yv);
    yp[0]    = __floats2bfloat162_rn(a.x * alpha, a.y * alpha);
    yp[1]    = __floats2bfloat162_rn(a.z * alpha, a.w * alpha);
    yp[2]    = __floats2bfloat162_rn(b.x * alpha, b.y * alpha);
    yp[3]    = __floats2bfloat162_rn(b.z * alpha, b.w * alpha);
    return yv;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ void da_cluster_arrive() {
    asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void da_cluster_wait() {
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
__device__ __forceinline__ unsigned da_cluster_rank() {
    unsigned r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r));
    return r;
}
__device__ __forceinline__ float da_cluster_load_f32(const float* smem_ptr, unsigned rank) {
    const std::uint32_t local = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
    std::uint32_t mapped;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(mapped) : "r"(local), "r"(rank));
    float val;
    asm volatile("ld.shared::cluster.f32 %0, [%1];\n" : "=f"(val) : "r"(mapped));
    return val;
}
#else
__device__ __forceinline__ void da_cluster_arrive() {}
__device__ __forceinline__ void da_cluster_wait() {}
__device__ __forceinline__ unsigned da_cluster_rank() { return 0U; }
__device__ __forceinline__ float da_cluster_load_f32(const float* smem_ptr, unsigned) {
    return *smem_ptr;
}
#endif

// Reduces 1 or 3 floats across a ClusterN-CTA cluster into `s_tot` (identical on all ranks).
// Callers supply dedicated `s_cta` per reduction site to avoid inter-cluster WAR hazards.
template <int Block, int ClusterN, bool HasDir>
__device__ __forceinline__ void da_cluster_sum3(float v0, float v1, float v2,
                                                float s_buf[3][Block / kWarpSize],
                                                float s_cta[3], float s_tot[3]) {
    constexpr int kWarps = Block / kWarpSize;
    const int lane       = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    const int warp       = static_cast<int>(threadIdx.x) / kWarpSize;
    v0                   = warp_reduce_sum(v0);
    if constexpr (HasDir) {
        v1 = warp_reduce_sum(v1);
        v2 = warp_reduce_sum(v2);
    }
    if (lane == 0) {
        s_buf[0][warp] = v0;
        if constexpr (HasDir) {
            s_buf[1][warp] = v1;
            s_buf[2][warp] = v2;
        }
    }
    __syncthreads();
    if (warp == 0) {
        float t0 = lane < kWarps ? s_buf[0][lane] : 0.0F;
        float t1 = (HasDir && lane < kWarps) ? s_buf[1][lane] : 0.0F;
        float t2 = (HasDir && lane < kWarps) ? s_buf[2][lane] : 0.0F;
        t0       = warp_reduce_sum<kWarps>(t0);
        if constexpr (HasDir) {
            t1 = warp_reduce_sum<kWarps>(t1);
            t2 = warp_reduce_sum<kWarps>(t2);
        }
        if (lane == 0) {
            s_cta[0] = t0;
            if constexpr (HasDir) {
                s_cta[1] = t1;
                s_cta[2] = t2;
            }
        }
    }
    __syncthreads();
    da_cluster_arrive();
    da_cluster_wait();
    if (warp == 0) {
        float c0 = lane < ClusterN ? da_cluster_load_f32(&s_cta[0], static_cast<unsigned>(lane)) : 0.0F;
        float c1 = (HasDir && lane < ClusterN)
                       ? da_cluster_load_f32(&s_cta[1], static_cast<unsigned>(lane))
                       : 0.0F;
        float c2 = (HasDir && lane < ClusterN)
                       ? da_cluster_load_f32(&s_cta[2], static_cast<unsigned>(lane))
                       : 0.0F;
        c0       = warp_reduce_sum<ClusterN>(c0);
        if constexpr (HasDir) {
            c1 = warp_reduce_sum<ClusterN>(c1);
            c2 = warp_reduce_sum<ClusterN>(c2);
        }
        if (lane == 0) {
            s_tot[0] = c0;
            if constexpr (HasDir) {
                s_tot[1] = c1;
                s_tot[2] = c2;
            }
        }
    }
    __syncthreads();
}

template <int Block, int ClusterN>
__device__ __forceinline__ float da_cluster_sum1(float v0, float s_buf[Block / kWarpSize],
                                                 float* s_cta, float* s_tot) {
    constexpr int kWarps = Block / kWarpSize;
    const int lane       = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    const int warp       = static_cast<int>(threadIdx.x) / kWarpSize;
    v0                   = warp_reduce_sum(v0);
    if (lane == 0) { s_buf[warp] = v0; }
    __syncthreads();
    if (warp == 0) {
        float t0 = lane < kWarps ? s_buf[lane] : 0.0F;
        t0       = warp_reduce_sum<kWarps>(t0);
        if (lane == 0) { *s_cta = t0; }
    }
    __syncthreads();
    da_cluster_arrive();
    da_cluster_wait();
    if (warp == 0) {
        float c0 = lane < ClusterN ? da_cluster_load_f32(s_cta, static_cast<unsigned>(lane)) : 0.0F;
        c0       = warp_reduce_sum<ClusterN>(c0);
        if (lane == 0) { *s_tot = c0; }
    }
    __syncthreads();
    return *s_tot;
}

// Single-CTA fused KS partial reduction + ablation + post RMSNorm + residual add (+ optional next RMSNorm)
// for BF16 residual/norm_out (D % 8 == 0, D <= 8192). KS == 0 reads BF16 `x`; KS in {3,4,6} reduces `partials`.
template <int KS, bool WithNextNorm, bool UnitOffset, bool HasDir, int Block, int MaxVec8>
__launch_bounds__(Block, 2) __global__
    void directional_ablate_reduce_ks_1pass_vec8_kernel(
        const __nv_bfloat16* __restrict__ x, const float* __restrict__ partials, float alpha,
        const __nv_bfloat16* __restrict__ norm_weight, const float* __restrict__ direction,
        float strength, float eps, float next_eps, __nv_bfloat16* __restrict__ residual,
        const __nv_bfloat16* __restrict__ next_norm_weight, __nv_bfloat16* __restrict__ norm_out,
        std::int32_t d, std::int64_t rows) {
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x);
    const int vecs         = d >> 3;
    const auto* w8         = reinterpret_cast<const uint4*>(norm_weight);
    const auto* nw8        = WithNextNorm ? reinterpret_cast<const uint4*>(next_norm_weight) : nullptr;
    const auto* v4         = HasDir ? reinterpret_cast<const float4*>(direction) : nullptr;

    uint4 w_reg[MaxVec8];
    float v_sq = 0.0F;
    if (row < rows) {
#pragma unroll
        for (int k = 0; k < MaxVec8; ++k) {
            const int vi = static_cast<int>(threadIdx.x) + k * Block;
            if (vi < vecs) {
                w_reg[k] = __ldg(w8 + vi);
                if constexpr (HasDir) {
                    const float4 va = __ldg(v4 + vi * 2);
                    const float4 vb = __ldg(v4 + vi * 2 + 1);
                    v_sq += va.x * va.x + va.y * va.y + va.z * va.z + va.w * va.w +
                            vb.x * vb.x + vb.y * vb.y + vb.z * vb.z + vb.w * vb.w;
                }
            }
        }
    }
    sinfer::pdl::trigger_dependents();
    sinfer::pdl::wait_for_dependencies();
    if (row >= rows) { return; }

    const std::int64_t row_base = row * static_cast<std::int64_t>(d);
    const std::int64_t total    = rows * static_cast<std::int64_t>(d);
    const auto* x8              = (KS == 0) ? reinterpret_cast<const uint4*>(x + row_base) : nullptr;
    auto* r8                    = reinterpret_cast<uint4*>(residual + row_base);
    auto* o8                    = WithNextNorm ? reinterpret_cast<uint4*>(norm_out + row_base) : nullptr;

    uint4 y_raw[MaxVec8];
    float dot  = 0.0F;
    float y_sq = 0.0F;
#pragma unroll
    for (int k = 0; k < MaxVec8; ++k) {
        const int vi = static_cast<int>(threadIdx.x) + k * Block;
        if (vi < vecs) {
            const uint4 yv = (KS == 0)
                                 ? x8[vi]
                                 : da_reduce_ks_vec8_bf16<KS>(partials, alpha, total,
                                                              row_base + static_cast<std::int64_t>(vi) * 8);
            y_raw[k]        = yv;
            const auto* yp  = reinterpret_cast<const __nv_bfloat162*>(&yv);
            const float2 f0 = __bfloat1622float2(yp[0]);
            const float2 f1 = __bfloat1622float2(yp[1]);
            const float2 f2 = __bfloat1622float2(yp[2]);
            const float2 f3 = __bfloat1622float2(yp[3]);
            y_sq += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y +
                    f2.x * f2.x + f2.y * f2.y + f3.x * f3.x + f3.y * f3.y;
            if constexpr (HasDir) {
                const float4 va = __ldg(v4 + vi * 2);
                const float4 vb = __ldg(v4 + vi * 2 + 1);
                dot += va.x * f0.x + va.y * f0.y + va.z * f1.x + va.w * f1.y +
                       vb.x * f2.x + vb.y * f2.y + vb.z * f3.x + vb.w * f3.y;
            }
        }
    }

    constexpr int kWarps = Block / kWarpSize;
    const int lane       = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    const int warp       = static_cast<int>(threadIdx.x) / kWarpSize;
    y_sq                 = warp_reduce_sum(y_sq);
    if constexpr (HasDir) {
        dot  = warp_reduce_sum(dot);
        v_sq = warp_reduce_sum(v_sq);
    }
    __shared__ float s_buf[3][kWarps];
    __shared__ float s_tot[3];
    if (lane == 0) {
        s_buf[0][warp] = y_sq;
        if constexpr (HasDir) {
            s_buf[1][warp] = dot;
            s_buf[2][warp] = v_sq;
        }
    }
    __syncthreads();
    if (warp == 0) {
        float t0 = lane < kWarps ? s_buf[0][lane] : 0.0F;
        float t1 = (HasDir && lane < kWarps) ? s_buf[1][lane] : 0.0F;
        float t2 = (HasDir && lane < kWarps) ? s_buf[2][lane] : 0.0F;
        t0       = warp_reduce_sum<kWarps>(t0);
        if constexpr (HasDir) {
            t1 = warp_reduce_sum<kWarps>(t1);
            t2 = warp_reduce_sum<kWarps>(t2);
        }
        if (lane == 0) {
            s_tot[0] = t0;
            if constexpr (HasDir) {
                s_tot[1] = t1;
                s_tot[2] = t2;
            }
        }
    }
    __syncthreads();

    const float c = HasDir ? (strength * s_tot[1]) : 0.0F;
    float sq_new  = HasDir ? (s_tot[0] - 2.0F * c * s_tot[1] + c * c * s_tot[2]) : s_tot[0];
    if constexpr (HasDir) {
        if (!(sq_new > 0.5F * s_tot[0])) {
            float sq_fb = 0.0F;
#pragma unroll
            for (int k = 0; k < MaxVec8; ++k) {
                const int vi = static_cast<int>(threadIdx.x) + k * Block;
                if (vi < vecs) {
                    const auto* yp  = reinterpret_cast<const __nv_bfloat162*>(&y_raw[k]);
                    const float4 va = __ldg(v4 + vi * 2);
                    const float4 vb = __ldg(v4 + vi * 2 + 1);
                    float2 f0 = __bfloat1622float2(yp[0]), f1 = __bfloat1622float2(yp[1]);
                    float2 f2 = __bfloat1622float2(yp[2]), f3 = __bfloat1622float2(yp[3]);
                    f0.x = __fmaf_rn(-c, va.x, f0.x); f0.y = __fmaf_rn(-c, va.y, f0.y);
                    f1.x = __fmaf_rn(-c, va.z, f1.x); f1.y = __fmaf_rn(-c, va.w, f1.y);
                    f2.x = __fmaf_rn(-c, vb.x, f2.x); f2.y = __fmaf_rn(-c, vb.y, f2.y);
                    f3.x = __fmaf_rn(-c, vb.z, f3.x); f3.y = __fmaf_rn(-c, vb.w, f3.y);
                    sq_fb += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y +
                             f2.x * f2.x + f2.y * f2.y + f3.x * f3.x + f3.y * f3.y;
                }
            }
            sq_new = da_block_sum<Block>(sq_fb, s_buf[0], &s_tot[0]);
        }
    }
    const float inv = rsqrtf(sq_new / static_cast<float>(d) + eps);
    float r_sq      = 0.0F;
#pragma unroll
    for (int k = 0; k < MaxVec8; ++k) {
        const int vi = static_cast<int>(threadIdx.x) + k * Block;
        if (vi < vecs) {
            const uint4 yv  = y_raw[k];
            const auto* yp  = reinterpret_cast<const __nv_bfloat162*>(&yv);
            const uint4 wv  = w_reg[k];
            const auto* wp  = reinterpret_cast<const __nv_bfloat162*>(&wv);
            const uint4 rv  = r8[vi];
            const auto* rp  = reinterpret_cast<const __nv_bfloat162*>(&rv);
            const float4 va = HasDir ? __ldg(v4 + vi * 2) : make_float4(0, 0, 0, 0);
            const float4 vb = HasDir ? __ldg(v4 + vi * 2 + 1) : make_float4(0, 0, 0, 0);
            const float vx[4] = {va.x, va.z, vb.x, vb.z};
            const float vy[4] = {va.y, va.w, vb.y, vb.w};
            uint4 ov;
            auto* op = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(yp[j]);
                if constexpr (HasDir) {
                    f.x = __fmaf_rn(-c, vx[j], f.x);
                    f.y = __fmaf_rn(-c, vy[j], f.y);
                }
                const float2 wf = __bfloat1622float2(wp[j]);
                const float2 rf = __bfloat1622float2(rp[j]);
                const float gx  = UnitOffset ? (wf.x + 1.0F) : wf.x;
                const float gy  = UnitOffset ? (wf.y + 1.0F) : wf.y;
                const float nx  = __bfloat162float(__float2bfloat16_rn(f.x * inv * gx)) + rf.x;
                const float ny  = __bfloat162float(__float2bfloat16_rn(f.y * inv * gy)) + rf.y;
                op[j]           = __floats2bfloat162_rn(nx, ny);
                if constexpr (WithNextNorm) {
                    const float2 r2 = __bfloat1622float2(op[j]);
                    r_sq += r2.x * r2.x + r2.y * r2.y;
                }
            }
            r8[vi] = ov;
            if constexpr (WithNextNorm) { y_raw[k] = ov; }
        }
    }
    if constexpr (WithNextNorm) {
        const float total_r_sq = da_block_sum<Block>(r_sq, s_buf[1], &s_tot[1]);
        const float inv2       = rsqrtf(total_r_sq / static_cast<float>(d) + next_eps);
#pragma unroll
        for (int k = 0; k < MaxVec8; ++k) {
            const int vi = static_cast<int>(threadIdx.x) + k * Block;
            if (vi < vecs) {
                const uint4 nwv = __ldg(nw8 + vi);
                const auto* nwp = reinterpret_cast<const __nv_bfloat162*>(&nwv);
                const auto* rp  = reinterpret_cast<const __nv_bfloat162*>(&y_raw[k]);
                uint4 ov;
                auto* op = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 rf = __bfloat1622float2(rp[j]);
                    const float2 wf = __bfloat1622float2(nwp[j]);
                    const float gx  = UnitOffset ? (wf.x + 1.0F) : wf.x;
                    const float gy  = UnitOffset ? (wf.y + 1.0F) : wf.y;
                    op[j]           = __floats2bfloat162_rn(rf.x * inv2 * gx, rf.y * inv2 * gy);
                }
                o8[vi] = ov;
            }
        }
    }
}

// SM90+/SM120 Cluster DSMEM widened kernel (ClusterN CTAs/row, Block threads/CTA, MaxVec8 = 1 for D <= 8192).
// Launches rows * ClusterN CTAs across SMs (e.g. 16 * 8 = 128 CTAs on 170 SMs instead of 16), saturating
// HBM read bandwidth on fused KS=3/4/6 partials and standalone BF16 ablation with <=48 regs/thread.
template <int KS, bool WithNextNorm, bool UnitOffset, bool HasDir, int ClusterN, int Block>
__launch_bounds__(Block, 2) __global__
    void directional_ablate_cluster_vec8_kernel(
        const __nv_bfloat16* __restrict__ x, const float* __restrict__ partials, float alpha,
        const __nv_bfloat16* __restrict__ norm_weight, const float* __restrict__ direction,
        float strength, float eps, float next_eps, __nv_bfloat16* __restrict__ residual,
        const __nv_bfloat16* __restrict__ next_norm_weight, __nv_bfloat16* __restrict__ norm_out,
        std::int32_t d, std::int64_t rows) {
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x) / ClusterN;
    const int rank         = static_cast<int>(da_cluster_rank());
    const int vecs         = d >> 3;
    const int per_cta      = (vecs + ClusterN - 1) / ClusterN;
    const int vi           = rank * per_cta + static_cast<int>(threadIdx.x);
    const bool valid       = (row < rows) && (static_cast<int>(threadIdx.x) < per_cta) && (vi < vecs);

    const auto* w8  = reinterpret_cast<const uint4*>(norm_weight);
    const auto* nw8 = WithNextNorm ? reinterpret_cast<const uint4*>(next_norm_weight) : nullptr;
    const auto* v4  = HasDir ? reinterpret_cast<const float4*>(direction) : nullptr;

    uint4 w_reg = make_uint4(0, 0, 0, 0);
    float v_sq  = 0.0F;
    if (valid) {
        w_reg = __ldg(w8 + vi);
        if constexpr (HasDir) {
            const float4 va = __ldg(v4 + vi * 2);
            const float4 vb = __ldg(v4 + vi * 2 + 1);
            v_sq            = va.x * va.x + va.y * va.y + va.z * va.z + va.w * va.w +
                              vb.x * vb.x + vb.y * vb.y + vb.z * vb.z + vb.w * vb.w;
        }
    }
    sinfer::pdl::trigger_dependents();
    sinfer::pdl::wait_for_dependencies();

    const std::int64_t row_base = row * static_cast<std::int64_t>(d);
    const std::int64_t total    = rows * static_cast<std::int64_t>(d);
    const auto* x8              = (KS == 0) ? reinterpret_cast<const uint4*>(x + row_base) : nullptr;
    auto* r8                    = reinterpret_cast<uint4*>(residual + row_base);
    auto* o8                    = WithNextNorm ? reinterpret_cast<uint4*>(norm_out + row_base) : nullptr;

    uint4 y_raw = make_uint4(0, 0, 0, 0);
    float dot   = 0.0F;
    float y_sq  = 0.0F;
    if (valid) {
        const uint4 yv = (KS == 0)
                             ? x8[vi]
                             : da_reduce_ks_vec8_bf16<KS>(partials, alpha, total,
                                                          row_base + static_cast<std::int64_t>(vi) * 8);
        y_raw           = yv;
        const auto* yp  = reinterpret_cast<const __nv_bfloat162*>(&yv);
        const float2 f0 = __bfloat1622float2(yp[0]);
        const float2 f1 = __bfloat1622float2(yp[1]);
        const float2 f2 = __bfloat1622float2(yp[2]);
        const float2 f3 = __bfloat1622float2(yp[3]);
        y_sq            = f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y +
                          f2.x * f2.x + f2.y * f2.y + f3.x * f3.x + f3.y * f3.y;
        if constexpr (HasDir) {
            const float4 va = __ldg(v4 + vi * 2);
            const float4 vb = __ldg(v4 + vi * 2 + 1);
            dot             = va.x * f0.x + va.y * f0.y + va.z * f1.x + va.w * f1.y +
                              vb.x * f2.x + vb.y * f2.y + vb.z * f3.x + vb.w * f3.y;
        }
    }

    constexpr int kWarps = Block / kWarpSize;
    __shared__ float s_buf[3][kWarps];
    __shared__ float s_cta_a[3];
    __shared__ float s_tot_a[3];
    __shared__ float s_cta_fb;
    __shared__ float s_tot_fb;
    __shared__ float s_cta_b;
    __shared__ float s_tot_b;

    da_cluster_sum3<Block, ClusterN, HasDir>(y_sq, dot, v_sq, s_buf, s_cta_a, s_tot_a);

    const float c = HasDir ? (strength * s_tot_a[1]) : 0.0F;
    float sq_new  = HasDir ? (s_tot_a[0] - 2.0F * c * s_tot_a[1] + c * c * s_tot_a[2]) : s_tot_a[0];
    if constexpr (HasDir) {
        if (!(sq_new > 0.5F * s_tot_a[0])) {
            float sq_fb = 0.0F;
            if (valid) {
                const auto* yp  = reinterpret_cast<const __nv_bfloat162*>(&y_raw);
                const float4 va = __ldg(v4 + vi * 2);
                const float4 vb = __ldg(v4 + vi * 2 + 1);
                float2 f0 = __bfloat1622float2(yp[0]), f1 = __bfloat1622float2(yp[1]);
                float2 f2 = __bfloat1622float2(yp[2]), f3 = __bfloat1622float2(yp[3]);
                f0.x = __fmaf_rn(-c, va.x, f0.x); f0.y = __fmaf_rn(-c, va.y, f0.y);
                f1.x = __fmaf_rn(-c, va.z, f1.x); f1.y = __fmaf_rn(-c, va.w, f1.y);
                f2.x = __fmaf_rn(-c, vb.x, f2.x); f2.y = __fmaf_rn(-c, vb.y, f2.y);
                f3.x = __fmaf_rn(-c, vb.z, f3.x); f3.y = __fmaf_rn(-c, vb.w, f3.y);
                sq_fb = f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y +
                        f2.x * f2.x + f2.y * f2.y + f3.x * f3.x + f3.y * f3.y;
            }
            sq_new = da_cluster_sum1<Block, ClusterN>(sq_fb, s_buf[0], &s_cta_fb, &s_tot_fb);
        }
    }
    if constexpr (!WithNextNorm) {
        // Overlap cluster exit barrier with global residual RMW so peer DSMEM stays alive until done.
        da_cluster_arrive();
    }
    const float inv = rsqrtf(sq_new / static_cast<float>(d) + eps);
    float r_sq      = 0.0F;
    if (valid) {
        const auto* yp  = reinterpret_cast<const __nv_bfloat162*>(&y_raw);
        const auto* wp  = reinterpret_cast<const __nv_bfloat162*>(&w_reg);
        const uint4 rv  = r8[vi];
        const auto* rp  = reinterpret_cast<const __nv_bfloat162*>(&rv);
        const float4 va = HasDir ? __ldg(v4 + vi * 2) : make_float4(0, 0, 0, 0);
        const float4 vb = HasDir ? __ldg(v4 + vi * 2 + 1) : make_float4(0, 0, 0, 0);
        const float vx[4] = {va.x, va.z, vb.x, vb.z};
        const float vy[4] = {va.y, va.w, vb.y, vb.w};
        uint4 ov;
        auto* op = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(yp[j]);
            if constexpr (HasDir) {
                f.x = __fmaf_rn(-c, vx[j], f.x);
                f.y = __fmaf_rn(-c, vy[j], f.y);
            }
            const float2 wf = __bfloat1622float2(wp[j]);
            const float2 rf = __bfloat1622float2(rp[j]);
            const float gx  = UnitOffset ? (wf.x + 1.0F) : wf.x;
            const float gy  = UnitOffset ? (wf.y + 1.0F) : wf.y;
            const float nx  = __bfloat162float(__float2bfloat16_rn(f.x * inv * gx)) + rf.x;
            const float ny  = __bfloat162float(__float2bfloat16_rn(f.y * inv * gy)) + rf.y;
            op[j]           = __floats2bfloat162_rn(nx, ny);
            if constexpr (WithNextNorm) {
                const float2 r2 = __bfloat1622float2(op[j]);
                r_sq += r2.x * r2.x + r2.y * r2.y;
            }
        }
        r8[vi] = ov;
        if constexpr (WithNextNorm) { y_raw = ov; }
    }
    if constexpr (WithNextNorm) {
        const float total_r_sq =
            da_cluster_sum1<Block, ClusterN>(r_sq, s_buf[1], &s_cta_b, &s_tot_b);
        da_cluster_arrive();
        const float inv2 = rsqrtf(total_r_sq / static_cast<float>(d) + next_eps);
        if (valid) {
            const uint4 nwv = __ldg(nw8 + vi);
            const auto* nwp = reinterpret_cast<const __nv_bfloat162*>(&nwv);
            const auto* rp  = reinterpret_cast<const __nv_bfloat162*>(&y_raw);
            uint4 ov;
            auto* op = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 rf = __bfloat1622float2(rp[j]);
                const float2 wf = __bfloat1622float2(nwp[j]);
                const float gx  = UnitOffset ? (wf.x + 1.0F) : wf.x;
                const float gy  = UnitOffset ? (wf.y + 1.0F) : wf.y;
                op[j]           = __floats2bfloat162_rn(rf.x * inv2 * gx, rf.y * inv2 * gy);
            }
            o8[vi] = ov;
        }
    }
    da_cluster_wait();
}

} // namespace sinfer::ops::detail
