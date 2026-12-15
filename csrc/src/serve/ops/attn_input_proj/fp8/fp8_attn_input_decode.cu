#include "ops/attn_input_proj/fp8/fp8_attn_input_plan.h"

#include "core/device.h"
#include "ops/attn_input_proj/fp8/fp8_attn_input_output.cuh"
#include "ops/linear/fp8/fp8_config.h"
#include "ops/linear/fp8/fp8_gemv.cuh"

#include <cuda_bf16.h>

#include <stdexcept>

namespace sinfer::ops::detail {
namespace {

template <class Geometry, class Output>
void launch_exact(const Tensor& x, const Weight& weight, Tensor& q, Tensor& gate, Tensor& k,
                  Tensor& v, cudaStream_t stream) {
    using Schedule        = typename Fp8LinearDecodeProductionSchedule<Geometry>::Type;
    constexpr int kBlocks = Geometry::kOutputRows / Schedule::kRowsPerCta;
    const Output output{
        static_cast<__nv_bfloat16*>(q.data),
        static_cast<__nv_bfloat16*>(k.data),
        static_cast<__nv_bfloat16*>(gate.data),
        static_cast<__nv_bfloat16*>(v.data),
    };
    fp8_gemv_kernel<Geometry, Schedule><<<kBlocks, Schedule::kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const std::uint8_t*>(weight.qdata),
        static_cast<const __nv_bfloat16*>(weight.scales), output);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void fp8_attn_input_decode_launch(const Tensor& x, const Weight& weight, Tensor& q, Tensor& gate,
                                  Tensor& k, Tensor& v, cudaStream_t stream) {
    if (weight.n == Fp8Qwen4AttnInputGeometry::kOutputRows &&
        weight.k == Fp8Qwen4AttnInputGeometry::kInputRows) {
        launch_exact<Fp8Qwen4AttnInputGeometry, Fp8Qwen4AttentionInputOutput>(x, weight, q, gate, k,
                                                                              v, stream);
        return;
    }
    if (weight.n == Fp8AttnInputGeometry::kOutputRows &&
        weight.k == Fp8AttnInputGeometry::kInputRows) {
        launch_exact<Fp8AttnInputGeometry, Fp8AttentionInputOutput>(x, weight, q, gate, k, v,
                                                                    stream);
        return;
    }
    throw std::invalid_argument("fp8 attn_input_proj decode: unsupported weight shape");
}

} // namespace sinfer::ops::detail
