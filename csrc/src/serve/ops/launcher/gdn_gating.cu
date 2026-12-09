// sinfer::ops - gdn_gating launcher: grid/block/stream configuration + kernel launch.
#include "ops/launcher/gdn_gating.h"

#include "ops/common/math.h"
#include "ops/common/math.cuh"
#include "core/device.h" // CUDA_CHECK
#include "core/pdl.cuh"

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace sinfer::ops::detail {
namespace {

__global__ void gdn_gating_pdl_kernel(const __nv_bfloat16* a, const __nv_bfloat16* b,
                                      const float* A_log, const float* dt_bias, float* g,
                                      float* beta, std::int64_t n, int heads) {
    pdl::wait_for_dependencies();
    pdl::trigger_dependents();
    const std::int64_t start  = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = start; i < n; i += stride) {
        const int h    = static_cast<int>(i % heads);
        const float av = __bfloat162float(a[i]);
        const float bv = __bfloat162float(b[i]);
        const float sp = softplus(av + dt_bias[h]);
        g[i]           = -expf(A_log[h]) * sp;
        beta[i]        = sigmoid(bv);
    }
}

__global__ void kda_gating_pdl_kernel(const __nv_bfloat16* a, const __nv_bfloat16* b,
                                      const float* A_log, const float* dt_bias, float lower_bound,
                                      float* g, float* beta, int head_dim, int heads,
                                      std::int64_t decay_count, std::int64_t beta_count) {
    pdl::wait_for_dependencies();
    pdl::trigger_dependents();
    const std::int64_t start  = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    const std::int64_t width  = static_cast<std::int64_t>(head_dim) * heads;
    for (std::int64_t i = start; i < decay_count; i += stride) {
        const std::int64_t within = i % width;
        const int head            = static_cast<int>(within / head_dim);
        const float value         = __bfloat162float(a[i]) + dt_bias[within];
        g[i]                      = lower_bound * sigmoid(expf(A_log[head]) * value);
    }
    for (std::int64_t i = start; i < beta_count; i += stride) {
        beta[i] = sigmoid(__bfloat162float(b[i]));
    }
}

} // namespace

void gdn_gating_launch(const Tensor& a, const Tensor& b, const Tensor& A_log, const Tensor& dt_bias,
                       Tensor& g, Tensor& beta, cudaStream_t stream) {
    const std::int64_t n = g.numel();
    constexpr int kBlock = 256;
    const int grid =
        static_cast<int>(std::max<std::int64_t>(1, div_up(n, static_cast<std::int64_t>(kBlock))));

    CUDA_CHECK(pdl::launch_dependent(
        {dim3(static_cast<unsigned>(grid)), dim3(kBlock), 0, stream}, gdn_gating_pdl_kernel,
        static_cast<const __nv_bfloat16*>(a.data), static_cast<const __nv_bfloat16*>(b.data),
        static_cast<const float*>(A_log.data), static_cast<const float*>(dt_bias.data),
        static_cast<float*>(g.data), static_cast<float*>(beta.data), n, a.ne[0]));
}

void kda_gating_launch(const Tensor& a, const Tensor& b, const Tensor& A_log,
                       const Tensor& dt_bias, float lower_bound, Tensor& g, Tensor& beta,
                       cudaStream_t stream) {
    const std::int64_t decay = g.numel();
    const std::int64_t betas = beta.numel();
    const int head_dim       = static_cast<int>(dt_bias.ne[0] / A_log.ne[0]);
    const int heads          = static_cast<int>(A_log.ne[0]);
    constexpr int kBlock     = 256;
    const int grid           = static_cast<int>(
        std::max<std::int64_t>(1, div_up(std::max(decay, betas), static_cast<std::int64_t>(kBlock))));

    CUDA_CHECK(pdl::launch_dependent(
        {dim3(static_cast<unsigned>(grid)), dim3(kBlock), 0, stream}, kda_gating_pdl_kernel,
        static_cast<const __nv_bfloat16*>(a.data), static_cast<const __nv_bfloat16*>(b.data),
        static_cast<const float*>(A_log.data), static_cast<const float*>(dt_bias.data),
        lower_bound, static_cast<float*>(g.data), static_cast<float*>(beta.data), head_dim, heads,
        decay, betas));
}

} // namespace sinfer::ops::detail
