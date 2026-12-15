#include "ops/gdn_input_proj/fp8/fp8_gdn_input_plan.h"

#include "core/device.h"
#include "ops/gdn_input_proj/fp8/fp8_gdn_input_output.cuh"
#include "ops/linear/fp8/fp8_config.h"
#include "ops/linear/fp8/fp8_gemv.cuh"

#include <cuda_bf16.h>

#include <stdexcept>

namespace sinfer::ops::detail {
namespace {

template <class Geometry, class Output>
void launch_exact(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                  cudaStream_t stream) {
    using Schedule        = typename Fp8LinearDecodeProductionSchedule<Geometry>::Type;
    constexpr int kBlocks = Geometry::kOutputRows / Schedule::kRowsPerCta;
    const Output output{static_cast<__nv_bfloat16*>(qkv.data),
                        static_cast<__nv_bfloat16*>(z.data)};
    fp8_gemv_kernel<Geometry, Schedule><<<kBlocks, Schedule::kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const std::uint8_t*>(weight.qdata),
        static_cast<const __nv_bfloat16*>(weight.scales), output);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void fp8_gdn_input_decode_launch(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                                 cudaStream_t stream) {
    if (weight.n == Fp8Qwen4GdnInputGeometry::kOutputRows &&
        weight.k == Fp8Qwen4GdnInputGeometry::kInputRows) {
        launch_exact<Fp8Qwen4GdnInputGeometry, Fp8Qwen4GdnInputOutput>(x, weight, qkv, z, stream);
        return;
    }
    if (weight.n == Fp8GdnInputGeometry::kOutputRows &&
        weight.k == Fp8GdnInputGeometry::kInputRows) {
        launch_exact<Fp8GdnInputGeometry, Fp8GdnInputOutput>(x, weight, qkv, z, stream);
        return;
    }
    throw std::invalid_argument("fp8 gdn_input_proj decode: unsupported weight shape");
}

} // namespace sinfer::ops::detail
