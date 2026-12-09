// sinfer::ops - RMSNorm launcher: finite semantic dispatch over general row geometries.
#include "ops/launcher/rmsnorm.h"

#include "ops/kernel/rmsnorm.cuh"
#include "core/device.h"
#include "core/pdl.cuh"

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace sinfer::ops::detail {

using sinfer::ops::GatedRmsGate;
namespace {

// Here rather than in rmsnorm.cuh, which other kernels include, so it has one definition.
__global__ void rmsnorm_fp32_kernel(const float* x, const __nv_bfloat16* weight,
                                    __nv_bfloat16* out, int d, float eps, bool unit_offset) {
    __shared__ float sums[8];
    const auto base = static_cast<std::int64_t>(blockIdx.x) * d;
    pdl::wait_for_dependencies();
    float sum = 0.0F;
    for (int i = threadIdx.x; i < d; i += blockDim.x) { sum += x[base + i] * x[base + i]; }
    const float total = block_reduce_sum<256>(sum, sums);
    __shared__ float inv;
    if (threadIdx.x == 0) { inv = rsqrtf(total / d + eps); }
    __syncthreads();
    pdl::trigger_dependents();
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        const float gain = __bfloat162float(weight[i]) + (unit_offset ? 1.0F : 0.0F);
        out[base + i] = __float2bfloat16_rn((x[base + i] * inv) * gain);
    }
}

template <RmsEpilogue Epilogue, int Block>
__launch_bounds__(Block) __global__
    void rmsnorm_warp_bf16x2_pdl_kernel(const __nv_bfloat162* x, const __nv_bfloat162* weight,
                                        const __nv_bfloat162* z, __nv_bfloat162* out, std::int32_t d,
                                        std::int64_t rows, float eps) {
    static_assert(Block % kWarpSize == 0);
    constexpr int kWarpsPerBlock   = Block / kWarpSize;
    constexpr int kMaxPairsPerLane = 4;
    const int lane                 = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    const int warp                 = static_cast<int>(threadIdx.x) / kWarpSize;
    const std::int64_t row         = static_cast<std::int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
    pdl::wait_for_dependencies();
    if (row >= rows) {
        pdl::trigger_dependents();
        return;
    }

    const int pairs             = d / 2;
    const std::int64_t row_base = row * static_cast<std::int64_t>(pairs);
    __nv_bfloat162 values[kMaxPairsPerLane];
    float2 gains[kMaxPairsPerLane], operands[kMaxPairsPerLane];
    float sum = 0.0f;

#pragma unroll
    for (int k = 0; k < kMaxPairsPerLane; ++k) {
        const int pair = lane + k * kWarpSize;
        if (pair < pairs) {
            values[k]   = x[row_base + pair];
            gains[k]    = rmsnorm_gain2<Epilogue>(weight, pair);
            operands[k] = float2{0.0f, 0.0f};
            if constexpr (kRmsEpilogueReadsOperand<Epilogue>) {
                operands[k] = __bfloat1622float2(z[row_base + pair]);
            }
            const float2 xf = __bfloat1622float2(values[k]);
            sum += xf.x * xf.x + xf.y * xf.y;
        }
    }

    sum       = warp_reduce_sum(sum);
    float inv = lane == 0 ? rsqrtf(sum / static_cast<float>(d) + eps) : 0.0f;
    inv       = __shfl_sync(kFullWarpMask, inv, 0);
    pdl::trigger_dependents();

#pragma unroll
    for (int k = 0; k < kMaxPairsPerLane; ++k) {
        const int pair = lane + k * kWarpSize;
        if (pair < pairs) {
            const float2 xf = __bfloat1622float2(values[k]);
            const float2 wf = gains[k];
            const float2 zf = operands[k];
            out[row_base + pair] =
                __floats2bfloat162_rn(rmsnorm_epilogue<Epilogue>(xf.x, inv, wf.x, zf.x),
                                      rmsnorm_epilogue<Epilogue>(xf.y, inv, wf.y, zf.y));
        }
    }
}

template <RmsEpilogue Epilogue, int Block>
__launch_bounds__(Block) __global__
    void rmsnorm_d128_bf16x2_pdl_kernel(const __nv_bfloat162* x, const __nv_bfloat162* weight,
                                        const __nv_bfloat162* z, __nv_bfloat162* out,
                                        std::int64_t rows, float eps) {
    static_assert(Block % kWarpSize == 0);
    constexpr int kWarpsPerBlock = Block / kWarpSize;
    constexpr int kPairsPerRow   = 64;
    const int lane               = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    const int warp               = static_cast<int>(threadIdx.x) / kWarpSize;
    const std::int64_t row       = static_cast<std::int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
    pdl::wait_for_dependencies();
    if (row >= rows) {
        pdl::trigger_dependents();
        return;
    }

    const std::int64_t row_base = row * kPairsPerRow;
    const int pair0             = lane;
    const int pair1             = lane + kWarpSize;
    const __nv_bfloat162 value0 = x[row_base + pair0];
    const __nv_bfloat162 value1 = x[row_base + pair1];
    const float2 w0             = rmsnorm_gain2<Epilogue>(weight, pair0);
    const float2 w1             = rmsnorm_gain2<Epilogue>(weight, pair1);
    float2 z0{0.0f, 0.0f};
    float2 z1{0.0f, 0.0f};
    if constexpr (kRmsEpilogueReadsOperand<Epilogue>) {
        z0 = __bfloat1622float2(z[row_base + pair0]);
        z1 = __bfloat1622float2(z[row_base + pair1]);
    }
    const float2 x0 = __bfloat1622float2(value0);
    const float2 x1 = __bfloat1622float2(value1);
    float sum       = x0.x * x0.x + x0.y * x0.y + x1.x * x1.x + x1.y * x1.y;
    sum             = warp_reduce_sum(sum);
    float inv       = lane == 0 ? rsqrtf(sum * (1.0f / 128.0f) + eps) : 0.0f;
    inv             = __shfl_sync(kFullWarpMask, inv, 0);
    pdl::trigger_dependents();

    out[row_base + pair0] =
        __floats2bfloat162_rn(rmsnorm_epilogue<Epilogue>(x0.x, inv, w0.x, z0.x),
                              rmsnorm_epilogue<Epilogue>(x0.y, inv, w0.y, z0.y));
    out[row_base + pair1] =
        __floats2bfloat162_rn(rmsnorm_epilogue<Epilogue>(x1.x, inv, w1.x, z1.x),
                              rmsnorm_epilogue<Epilogue>(x1.y, inv, w1.y, z1.y));
}

template <RmsEpilogue Epilogue, int Block, int MaxPairsPerThread>
__launch_bounds__(Block) __global__
    void rmsnorm_cta_bf16x2_pdl_kernel(const __nv_bfloat162* x, const __nv_bfloat162* weight,
                                       const __nv_bfloat162* z, __nv_bfloat162* out, std::int32_t d,
                                       std::int64_t rows, float eps) {
    static_assert(Block % kWarpSize == 0);
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x);
    pdl::wait_for_dependencies();
    if (row >= rows) {
        pdl::trigger_dependents();
        return;
    }

    const int pairs             = d / 2;
    const std::int64_t row_base = row * static_cast<std::int64_t>(pairs);
    __nv_bfloat162 values[MaxPairsPerThread];
    float2 gains[MaxPairsPerThread], operands[MaxPairsPerThread];
    float sum = 0.0f;

#pragma unroll
    for (int k = 0; k < MaxPairsPerThread; ++k) {
        const int pair = static_cast<int>(threadIdx.x) + k * Block;
        if (pair < pairs) {
            values[k]   = x[row_base + pair];
            gains[k]    = rmsnorm_gain2<Epilogue>(weight, pair);
            operands[k] = float2{0.0f, 0.0f};
            if constexpr (kRmsEpilogueReadsOperand<Epilogue>) {
                operands[k] = __bfloat1622float2(z[row_base + pair]);
            }
            const float2 xf = __bfloat1622float2(values[k]);
            sum += xf.x * xf.x + xf.y * xf.y;
        }
    }

    __shared__ float warp_sums[Block / kWarpSize];
    __shared__ float inv_shared;
    const float block_sum = block_reduce_sum<Block>(sum, warp_sums);
    if (threadIdx.x == 0) { inv_shared = rsqrtf(block_sum / static_cast<float>(d) + eps); }
    __syncthreads();
    pdl::trigger_dependents();
    const float inv = inv_shared;

#pragma unroll
    for (int k = 0; k < MaxPairsPerThread; ++k) {
        const int pair = static_cast<int>(threadIdx.x) + k * Block;
        if (pair < pairs) {
            const float2 xf = __bfloat1622float2(values[k]);
            const float2 wf = gains[k];
            const float2 zf = operands[k];
            out[row_base + pair] =
                __floats2bfloat162_rn(rmsnorm_epilogue<Epilogue>(xf.x, inv, wf.x, zf.x),
                                      rmsnorm_epilogue<Epilogue>(xf.y, inv, wf.y, zf.y));
        }
    }
}

template <bool UnitOffset, int Block, int MaxPairsPerThread>
__launch_bounds__(Block) __global__
    void rmsnorm_add_rmsnorm_cta_bf16x2_pdl_kernel(const __nv_bfloat162* x,
                                                   const __nv_bfloat162* weight,
                                                   const __nv_bfloat162* next_weight,
                                                   __nv_bfloat162* residual, __nv_bfloat162* out,
                                                   std::int32_t d, std::int64_t rows, float eps) {
    constexpr RmsEpilogue kAdd  = UnitOffset ? RmsEpilogue::OffsetAdd : RmsEpilogue::PlainAdd;
    constexpr RmsEpilogue kNorm = UnitOffset ? RmsEpilogue::Offset : RmsEpilogue::Plain;
    static_assert(Block % kWarpSize == 0);
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x);
    pdl::wait_for_dependencies();
    if (row >= rows) {
        pdl::trigger_dependents();
        return;
    }

    const int pairs             = d / 2;
    const std::int64_t row_base = row * static_cast<std::int64_t>(pairs);
    __nv_bfloat162 values[MaxPairsPerThread];
    float2 gains[MaxPairsPerThread], next_gains[MaxPairsPerThread], operands[MaxPairsPerThread];
    float sum = 0.0f;

#pragma unroll
    for (int k = 0; k < MaxPairsPerThread; ++k) {
        const int pair = static_cast<int>(threadIdx.x) + k * Block;
        if (pair < pairs) {
            values[k]       = x[row_base + pair];
            gains[k]        = rmsnorm_gain2<kAdd>(weight, pair);
            next_gains[k]   = rmsnorm_gain2<kNorm>(next_weight, pair);
            operands[k]     = __bfloat1622float2(residual[row_base + pair]);
            const float2 xf = __bfloat1622float2(values[k]);
            sum += xf.x * xf.x + xf.y * xf.y;
        }
    }

    __shared__ float warp_sums[Block / kWarpSize];
    __shared__ float next_warp_sums[Block / kWarpSize];
    __shared__ float inv_shared;
    __shared__ float next_inv_shared;
    const float block_sum = block_reduce_sum<Block>(sum, warp_sums);
    if (threadIdx.x == 0) { inv_shared = rsqrtf(block_sum / static_cast<float>(d) + eps); }
    __syncthreads();
    const float inv = inv_shared;

    float next_sum = 0.0f;
#pragma unroll
    for (int k = 0; k < MaxPairsPerThread; ++k) {
        const int pair = static_cast<int>(threadIdx.x) + k * Block;
        if (pair < pairs) {
            const float2 xf = __bfloat1622float2(values[k]);
            values[k]       = __floats2bfloat162_rn(
                rmsnorm_epilogue<kAdd>(xf.x, inv, gains[k].x, operands[k].x),
                rmsnorm_epilogue<kAdd>(xf.y, inv, gains[k].y, operands[k].y));
            residual[row_base + pair] = values[k];
            const float2 rf           = __bfloat1622float2(values[k]);
            next_sum += rf.x * rf.x + rf.y * rf.y;
        }
    }

    const float next_block_sum = block_reduce_sum<Block>(next_sum, next_warp_sums);
    if (threadIdx.x == 0) {
        next_inv_shared = rsqrtf(next_block_sum / static_cast<float>(d) + eps);
    }
    __syncthreads();
    pdl::trigger_dependents();
    const float next_inv = next_inv_shared;

#pragma unroll
    for (int k = 0; k < MaxPairsPerThread; ++k) {
        const int pair = static_cast<int>(threadIdx.x) + k * Block;
        if (pair < pairs) {
            const float2 rf = __bfloat1622float2(values[k]);
            const float2 wf = next_gains[k];
            out[row_base + pair] =
                __floats2bfloat162_rn(rmsnorm_epilogue<kNorm>(rf.x, next_inv, wf.x, 0.0f),
                                      rmsnorm_epilogue<kNorm>(rf.y, next_inv, wf.y, 0.0f));
        }
    }
}

template <RmsEpilogue Epilogue>
__launch_bounds__(512) __global__
    void rmsnorm_d2048_bf16x2_pdl_kernel(const __nv_bfloat162* x, const __nv_bfloat162* weight,
                                         const __nv_bfloat162* z, __nv_bfloat162* out,
                                         std::int64_t rows, float eps) {
    constexpr int kBlock       = 512;
    constexpr int kPairsPerRow = 1024;
    const std::int64_t row     = static_cast<std::int64_t>(blockIdx.x);
    pdl::wait_for_dependencies();
    if (row >= rows) {
        pdl::trigger_dependents();
        return;
    }

    const std::int64_t row_base = row * kPairsPerRow;
    const int pair0             = static_cast<int>(threadIdx.x);
    const int pair1             = pair0 + kBlock;
    const __nv_bfloat162 value0 = x[row_base + pair0];
    const __nv_bfloat162 value1 = x[row_base + pair1];
    const float2 w0             = rmsnorm_gain2<Epilogue>(weight, pair0);
    const float2 w1             = rmsnorm_gain2<Epilogue>(weight, pair1);
    float2 z0{0.0f, 0.0f};
    float2 z1{0.0f, 0.0f};
    if constexpr (kRmsEpilogueReadsOperand<Epilogue>) {
        z0 = __bfloat1622float2(z[row_base + pair0]);
        z1 = __bfloat1622float2(z[row_base + pair1]);
    }
    const float2 x0       = __bfloat1622float2(value0);
    const float2 x1       = __bfloat1622float2(value1);
    const float local_sum = x0.x * x0.x + x0.y * x0.y + x1.x * x1.x + x1.y * x1.y;

    __shared__ float warp_sums[kBlock / kWarpSize];
    __shared__ float inv_shared;
    const float sum = block_reduce_sum<kBlock>(local_sum, warp_sums);
    if (threadIdx.x == 0) { inv_shared = rsqrtf(sum * (1.0f / 2048.0f) + eps); }
    __syncthreads();
    pdl::trigger_dependents();
    const float inv = inv_shared;

    out[row_base + pair0] =
        __floats2bfloat162_rn(rmsnorm_epilogue<Epilogue>(x0.x, inv, w0.x, z0.x),
                              rmsnorm_epilogue<Epilogue>(x0.y, inv, w0.y, z0.y));
    out[row_base + pair1] =
        __floats2bfloat162_rn(rmsnorm_epilogue<Epilogue>(x1.x, inv, w1.x, z1.x),
                              rmsnorm_epilogue<Epilogue>(x1.y, inv, w1.y, z1.y));
}

template <RmsEpilogue Epilogue>
__launch_bounds__(256) __global__
    void rmsnorm_generic_pdl_kernel(const __nv_bfloat16* x, const __nv_bfloat16* weight,
                                    const __nv_bfloat16* z, __nv_bfloat16* out, std::int32_t d,
                                    std::int64_t rows, float eps) {
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x);
    pdl::wait_for_dependencies();
    if (row >= rows) {
        pdl::trigger_dependents();
        return;
    }

    const std::int64_t base = row * static_cast<std::int64_t>(d);
    float sum               = 0.0f;
    for (std::int64_t i = threadIdx.x; i < static_cast<std::int64_t>(d); i += blockDim.x) {
        const float xv = __bfloat162float(x[base + i]);
        sum += xv * xv;
    }

    __shared__ float scratch[256];
    scratch[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) { scratch[threadIdx.x] += scratch[threadIdx.x + stride]; }
        __syncthreads();
    }
    pdl::trigger_dependents();

    const float inv = rsqrtf(scratch[0] / static_cast<float>(d) + eps);
    for (std::int64_t i = threadIdx.x; i < static_cast<std::int64_t>(d); i += blockDim.x) {
        const std::int64_t index = base + i;
        const float xv           = __bfloat162float(x[index]);
        const float wv           = rmsnorm_gain<Epilogue>(weight, i);
        float zv                 = 0.0f;
        if constexpr (kRmsEpilogueReadsOperand<Epilogue>) { zv = __bfloat162float(z[index]); }
        out[index] = __float2bfloat16_rn(rmsnorm_epilogue<Epilogue>(xv, inv, wv, zv));
    }
}

// The block size of the CTA kernel launch_rmsnorm runs an aligned row of width `d` on, or 0 for
// another kernel. Only for widths the d128, warp and d2048 kernels have not taken first.
constexpr int rmsnorm_cta_block(std::int32_t d) {
    if (d >= 512 && d <= 3072 && d % 512 == 0) { return 256; }
    if (d > 3072 && d <= 8192 && d % 1024 == 0) { return 512; }
    // The widths between those -- 640, 768 and 1152 (Gemma 3 270M, EmbeddingGemma, Gemma 3 1B),
    // 3840 and 5376 (Gemma 3 12B, 27B) -- on the same kernel, its last pass partly idle. The
    // generic kernel reads each element twice, one BF16 at a time: 53.5 us a call at
    // [768, 7040] on a DGX Spark.
    if (d % 64 == 0 && d <= 8192) { return d <= 1536 ? 128 : (d <= 3072 ? 256 : 512); }
    return 0;
}

// The CTA kernel's register budget at each block size it is launched with.
template <int Block>
inline constexpr int kRmsCtaMaxPairs = Block == 512 ? 8 : 6;

template <RmsEpilogue Epilogue, int Block>
void launch_rmsnorm_cta(const __nv_bfloat16* x, const __nv_bfloat16* weight,
                        const __nv_bfloat16* z, __nv_bfloat16* out, std::int32_t d,
                        std::int64_t rows, float eps, cudaStream_t stream) {
    CUDA_CHECK(pdl::launch_dependent(
        {dim3(static_cast<unsigned int>(rows)), dim3(Block), 0, stream},
        rmsnorm_cta_bf16x2_pdl_kernel<Epilogue, Block, kRmsCtaMaxPairs<Block>>,
        reinterpret_cast<const __nv_bfloat162*>(x), reinterpret_cast<const __nv_bfloat162*>(weight),
        reinterpret_cast<const __nv_bfloat162*>(z), reinterpret_cast<__nv_bfloat162*>(out), d, rows,
        eps));
}

template <bool UnitOffset, int Block>
void launch_rmsnorm_add_rmsnorm_cta(const Tensor& x, const Tensor& weight,
                                    const Tensor& next_weight, Tensor& residual, Tensor& out,
                                    std::int32_t d, std::int64_t rows, float eps,
                                    cudaStream_t stream) {
    CUDA_CHECK(pdl::launch_dependent(
        {dim3(static_cast<unsigned int>(rows)), dim3(Block), 0, stream},
        rmsnorm_add_rmsnorm_cta_bf16x2_pdl_kernel<UnitOffset, Block, kRmsCtaMaxPairs<Block>>,
        static_cast<const __nv_bfloat162*>(x.data),
        static_cast<const __nv_bfloat162*>(weight.data),
        static_cast<const __nv_bfloat162*>(next_weight.data),
        static_cast<__nv_bfloat162*>(residual.data), static_cast<__nv_bfloat162*>(out.data), d,
        rows, eps));
}

template <bool UnitOffset>
void launch_rmsnorm_add_rmsnorm(int block, const Tensor& x, const Tensor& weight,
                                const Tensor& next_weight, Tensor& residual, Tensor& out,
                                std::int32_t d, std::int64_t rows, float eps, cudaStream_t stream) {
    if (block == 128) {
        launch_rmsnorm_add_rmsnorm_cta<UnitOffset, 128>(x, weight, next_weight, residual, out, d,
                                                        rows, eps, stream);
    } else if (block == 256) {
        launch_rmsnorm_add_rmsnorm_cta<UnitOffset, 256>(x, weight, next_weight, residual, out, d,
                                                        rows, eps, stream);
    } else {
        launch_rmsnorm_add_rmsnorm_cta<UnitOffset, 512>(x, weight, next_weight, residual, out, d,
                                                        rows, eps, stream);
    }
}

template <RmsEpilogue Epilogue>
void launch_rmsnorm(const Tensor& x, const Tensor& weight, const Tensor* z, Tensor& out,
                    std::int32_t d, std::int64_t rows, float eps, bool aligned2,
                    cudaStream_t stream) {
    const auto* x_bf16 = static_cast<const __nv_bfloat16*>(x.data);
    const auto* w_bf16 = static_cast<const __nv_bfloat16*>(weight.data);
    const auto* z_bf16 = z != nullptr ? static_cast<const __nv_bfloat16*>(z->data) : nullptr;
    auto* out_bf16     = static_cast<__nv_bfloat16*>(out.data);

    if (aligned2 && d == 128 &&
        (Epilogue == RmsEpilogue::Plain || Epilogue == RmsEpilogue::PlainAdd)) {
        // Plain per-head D128 is latency-bound for Q32/KV8 rows. Four rows per CTA follows the
        // measured lower envelope from T=1 through the 1024-token prefill point.
        constexpr int kBlock         = 128;
        constexpr int kWarpsPerBlock = kBlock / kWarpSize;
        const auto blocks = static_cast<unsigned int>((rows + kWarpsPerBlock - 1) / kWarpsPerBlock);
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(blocks), dim3(kBlock), 0, stream}, rmsnorm_d128_bf16x2_pdl_kernel<Epilogue, kBlock>,
            reinterpret_cast<const __nv_bfloat162*>(x_bf16),
            reinterpret_cast<const __nv_bfloat162*>(w_bf16),
            reinterpret_cast<const __nv_bfloat162*>(z_bf16),
            reinterpret_cast<__nv_bfloat162*>(out_bf16), rows, eps));
    } else if (aligned2 && d >= 64 && d <= 256 && d % 64 == 0) {
        constexpr int kBlock         = 512;
        constexpr int kWarpsPerBlock = kBlock / kWarpSize;
        const auto blocks = static_cast<unsigned int>((rows + kWarpsPerBlock - 1) / kWarpsPerBlock);
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(blocks), dim3(kBlock), 0, stream}, rmsnorm_warp_bf16x2_pdl_kernel<Epilogue, kBlock>,
            reinterpret_cast<const __nv_bfloat162*>(x_bf16),
            reinterpret_cast<const __nv_bfloat162*>(w_bf16),
            reinterpret_cast<const __nv_bfloat162*>(z_bf16),
            reinterpret_cast<__nv_bfloat162*>(out_bf16), d, rows, eps));
    } else if (aligned2 && d == 2048 &&
               (Epilogue == RmsEpilogue::Plain || Epilogue == RmsEpilogue::PlainAdd)) {
        // The 512-thread CTA is faster than 128/256-thread alternatives at every measured DFlash
        // extent and reaches the same-topology payload floor at the prefill endpoint.
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(static_cast<unsigned int>(rows)), dim3(512), 0, stream},
            rmsnorm_d2048_bf16x2_pdl_kernel<Epilogue>,
            reinterpret_cast<const __nv_bfloat162*>(x_bf16),
            reinterpret_cast<const __nv_bfloat162*>(w_bf16),
            reinterpret_cast<const __nv_bfloat162*>(z_bf16),
            reinterpret_cast<__nv_bfloat162*>(out_bf16), rows, eps));
    } else if (const int block = aligned2 ? rmsnorm_cta_block(d) : 0; block == 128) {
        launch_rmsnorm_cta<Epilogue, 128>(x_bf16, w_bf16, z_bf16, out_bf16, d, rows, eps, stream);
    } else if (block == 256) {
        launch_rmsnorm_cta<Epilogue, 256>(x_bf16, w_bf16, z_bf16, out_bf16, d, rows, eps, stream);
    } else if (block == 512) {
        launch_rmsnorm_cta<Epilogue, 512>(x_bf16, w_bf16, z_bf16, out_bf16, d, rows, eps, stream);
    } else {
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(static_cast<unsigned int>(rows)), dim3(256), 0, stream},
            rmsnorm_generic_pdl_kernel<Epilogue>, x_bf16, w_bf16, z_bf16, out_bf16, d, rows, eps));
    }
}

} // namespace

bool rmsnorm_add_rmsnorm_launch(const Tensor& x, const Tensor& weight, const Tensor& next_weight,
                                float eps, bool unit_offset, Tensor& residual, Tensor& out,
                                cudaStream_t stream) {
    const std::int32_t d    = x.ne[0];
    const std::int64_t rows = x.numel() / d;
    const auto addresses    = reinterpret_cast<std::uintptr_t>(x.data) |
                           reinterpret_cast<std::uintptr_t>(weight.data) |
                           reinterpret_cast<std::uintptr_t>(next_weight.data) |
                           reinterpret_cast<std::uintptr_t>(residual.data) |
                           reinterpret_cast<std::uintptr_t>(out.data);
    const bool aligned2 = (addresses & (alignof(__nv_bfloat162) - 1)) == 0;
    // Only where both separate launches would take the CTA kernel, with the same block: widths
    // up to 256 take the warp kernels, and a plain gain at 2048 the d2048 kernel.
    const int block = aligned2 && d > 256 && !(d == 2048 && !unit_offset) ? rmsnorm_cta_block(d) : 0;
    if (block == 0) { return false; }
    if (unit_offset) {
        launch_rmsnorm_add_rmsnorm<true>(block, x, weight, next_weight, residual, out, d, rows, eps,
                                         stream);
    } else {
        launch_rmsnorm_add_rmsnorm<false>(block, x, weight, next_weight, residual, out, d, rows,
                                          eps, stream);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

void rmsnorm_add_launch(const Tensor& x, const Tensor& weight, float eps, bool unit_offset,
                        Tensor& out, cudaStream_t stream) {
    const std::int32_t d = x.ne[0];
    if (d <= 0) { throw std::invalid_argument("rmsnorm_add: ne[0] must be positive"); }
    const std::int64_t rows = out.numel() / d;
    if (rows > std::numeric_limits<int>::max()) {
        throw std::overflow_error("rmsnorm_add: row count exceeds CUDA grid limit");
    }
    const auto x_addr = reinterpret_cast<std::uintptr_t>(x.data);
    const auto w_addr = reinterpret_cast<std::uintptr_t>(weight.data);
    const auto o_addr = reinterpret_cast<std::uintptr_t>(out.data);
    const bool aligned2 =
        ((x_addr | w_addr | o_addr) & (alignof(__nv_bfloat162) - 1)) == 0;
    // The destination is also the operand read: every kernel reads z[i] and
    // writes out[i] from the one thread, so aliasing them is well defined.
    if (unit_offset) {
        launch_rmsnorm<RmsEpilogue::OffsetAdd>(x, weight, &out, out, d, rows, eps, aligned2,
                                               stream);
    } else {
        launch_rmsnorm<RmsEpilogue::PlainAdd>(x, weight, &out, out, d, rows, eps, aligned2, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_launch(const Tensor& x, const Tensor& weight, float eps, bool unit_offset,
                    const Tensor* z, Tensor& out, cudaStream_t stream) {
    rmsnorm_launch(x, weight, eps, unit_offset, z, GatedRmsGate::Silu, out, stream);
}

void rmsnorm_unweighted_launch(const Tensor& x, float eps, Tensor& out, cudaStream_t stream) {
    const std::int32_t d = x.ne[0];
    if (d <= 0) { throw std::invalid_argument("rmsnorm: ne[0] must be positive"); }
    const std::int64_t rows = out.numel() / d;
    if (rows > std::numeric_limits<int>::max()) {
        throw std::overflow_error("rmsnorm: row count exceeds CUDA grid limit");
    }
    const auto x_addr = reinterpret_cast<std::uintptr_t>(x.data);
    const auto o_addr = reinterpret_cast<std::uintptr_t>(out.data);
    // No weight in the alignment test, because there is no weight to read.
    const bool aligned2 = ((x_addr | o_addr) & (alignof(__nv_bfloat162) - 1)) == 0;
    launch_rmsnorm<RmsEpilogue::Unweighted>(x, Tensor{}, nullptr, out, d, rows, eps, aligned2,
                                            stream);
    CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_launch(const Tensor& x, const Tensor& weight, float eps, bool unit_offset,
                    const Tensor* z, GatedRmsGate gate, Tensor& out, cudaStream_t stream) {
    const std::int32_t d = x.ne[0];
    if (d <= 0) { throw std::invalid_argument("rmsnorm: ne[0] must be positive"); }
    const std::int64_t rows = out.numel() / d;
    if (rows > std::numeric_limits<int>::max()) {
        throw std::overflow_error("rmsnorm: row count exceeds CUDA grid limit");
    }

    const auto x_addr = reinterpret_cast<std::uintptr_t>(x.data);
    const auto w_addr = reinterpret_cast<std::uintptr_t>(weight.data);
    const auto z_addr = z != nullptr ? reinterpret_cast<std::uintptr_t>(z->data) : 0;
    const auto o_addr = reinterpret_cast<std::uintptr_t>(out.data);
    const bool aligned2 =
        ((x_addr | w_addr | z_addr | o_addr) & (alignof(__nv_bfloat162) - 1)) == 0;

    if (z != nullptr && gate == GatedRmsGate::Sigmoid) {
        launch_rmsnorm<RmsEpilogue::GatedSigmoid>(x, weight, z, out, d, rows, eps, aligned2,
                                                  stream);
    } else if (z != nullptr) {
        launch_rmsnorm<RmsEpilogue::Gated>(x, weight, z, out, d, rows, eps, aligned2, stream);
    } else if (unit_offset) {
        launch_rmsnorm<RmsEpilogue::Offset>(x, weight, nullptr, out, d, rows, eps, aligned2,
                                            stream);
    } else {
        launch_rmsnorm<RmsEpilogue::Plain>(x, weight, nullptr, out, d, rows, eps, aligned2, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_fp32_launch(const Tensor& x, const Tensor& weight, float eps, bool unit_offset,
                         Tensor& out, cudaStream_t stream) {
    CUDA_CHECK(pdl::launch_dependent(
        {dim3(static_cast<unsigned>(x.numel() / x.ne[0])), dim3(256), 0, stream},
        rmsnorm_fp32_kernel, static_cast<const float*>(x.data),
        static_cast<const __nv_bfloat16*>(weight.data), static_cast<__nv_bfloat16*>(out.data),
        x.ne[0], eps, unit_offset));
}

} // namespace sinfer::ops::detail
