#include "ops/gdn_input_proj/fp8/fp8_gdn_input_plan.h"
#include "ops/kernel/func_attribute.cuh"
#include "ops/linear/fp8/fp8_cublaslt.h"

#include "core/device.h"
#include "ops/gdn_input_proj/fp8/fp8_gdn_input_output.cuh"
#include "ops/linear/fp8/fp8_a8_schedule.cuh"
#include "ops/linear/fp8/fp8_config.h"
#include "ops/linear/fp8/fp8_output.cuh"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>

namespace sinfer::ops::detail {
namespace {

static_assert((Fp8GdnInputOutput::kQkvRows % 128) == 0);
static_assert((Fp8GdnInputOutput::kZRows % 128) == 0);
static_assert((Fp8Qwen4GdnInputOutput::kQkvRows % 128) == 0);
static_assert((Fp8Qwen4GdnInputOutput::kZRows % 128) == 0);

template <class Geometry, class Output, class Sched, bool FullTokens>
void launch_mma(const Weight& weight, Tensor& qkv, Tensor& z, Fp8A8Workspace workspace,
                std::int32_t tokens, cudaStream_t stream) {
    static_assert((Geometry::kOutputRows % Sched::kBlockRows) == 0);
    static_assert((Output::kQkvRows % Sched::kBlockRows) == 0);
    static_assert((Output::kZRows % Sched::kBlockRows) == 0);
    constexpr int kRowTiles = Geometry::kOutputRows / Sched::kBlockRows;
    const int token_tiles   = (tokens + Sched::kBlockTokens - 1) / Sched::kBlockTokens;
    const int blocks        = kRowTiles * token_tiles;
    const Output output{static_cast<__nv_bfloat16*>(qkv.data),
                        static_cast<__nv_bfloat16*>(z.data)};

    if constexpr (Sched::kSharedBytes > 48 * 1024) {
        CUDA_CHECK(::sinfer::ops::set_func_attribute_per_device(
            fp8_mma_kernel<Geometry, Sched, FullTokens, Fp8IdentityEpilogue, Output>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, Sched::kSharedBytes));
    }
    fp8_mma_kernel<Geometry, Sched, FullTokens>
        <<<blocks, Sched::kThreads, Sched::kSharedBytes, stream>>>(
            workspace.codes, workspace.scales, static_cast<const std::uint8_t*>(weight.qdata),
            static_cast<const __nv_bfloat16*>(weight.scales), tokens, Fp8IdentityEpilogue{},
            output);
    CUDA_CHECK(cudaGetLastError());
}

template <class Geometry, class Output>
void launch_shape_a8(const Weight& weight, Tensor& qkv, Tensor& z, Fp8A8Workspace workspace,
                     std::int32_t tokens, cudaStream_t stream) {
    if (workspace.staging != nullptr && fp8_cublaslt_route(tokens)) {
        const auto* row_scales = static_cast<const __nv_bfloat16*>(weight.scales);
        fp8_cublaslt_gemm(weight, 0, Output::kQkvRows, workspace.codes, workspace.staging, tokens,
                          stream);
        fp8_cublaslt_finish(workspace.staging, row_scales, 0, Output::kQkvRows, workspace.scales,
                            tokens, static_cast<__nv_bfloat16*>(qkv.data), Output::kQkvRows, false,
                            stream);
        fp8_cublaslt_gemm(weight, Output::kQkvRows, Output::kZRows, workspace.codes,
                          workspace.staging, tokens, stream);
        fp8_cublaslt_finish(workspace.staging, row_scales, Output::kQkvRows, Output::kZRows,
                            workspace.scales, tokens, static_cast<__nv_bfloat16*>(z.data),
                            Output::kZRows, false, stream);
        return;
    }
    if (tokens <= 32) {
        using Batch = typename Fp8LinearA8BatchScheduleFor<Geometry>::Type;
        if ((tokens % Batch::kBlockTokens) == 0) {
            launch_mma<Geometry, Output, Batch, true>(weight, qkv, z, workspace, tokens, stream);
        } else {
            launch_mma<Geometry, Output, Batch, false>(weight, qkv, z, workspace, tokens, stream);
        }
        return;
    }
    using Prod = typename Fp8LinearA8ProductionSchedule<Geometry>::Type;
    if ((tokens % Prod::kBlockTokens) == 0) {
        launch_mma<Geometry, Output, Prod, true>(weight, qkv, z, workspace, tokens, stream);
    } else {
        launch_mma<Geometry, Output, Prod, false>(weight, qkv, z, workspace, tokens, stream);
    }
}

} // namespace

void fp8_gdn_input_a8_launch(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                             Fp8A8Workspace workspace, cudaStream_t stream) {
    launch_fp8_a8_quantize(x, weight, workspace, stream);
    const std::int32_t tokens = x.ne[1];
    if (weight.n == Fp8Qwen4GdnInputGeometry::kOutputRows &&
        weight.k == Fp8Qwen4GdnInputGeometry::kInputRows) {
        launch_shape_a8<Fp8Qwen4GdnInputGeometry, Fp8Qwen4GdnInputOutput>(weight, qkv, z, workspace,
                                                                          tokens, stream);
        return;
    }
    if (weight.n == Fp8GdnInputGeometry::kOutputRows &&
        weight.k == Fp8GdnInputGeometry::kInputRows) {
        launch_shape_a8<Fp8GdnInputGeometry, Fp8GdnInputOutput>(weight, qkv, z, workspace, tokens,
                                                                stream);
        return;
    }
    throw std::invalid_argument("fp8 A8 gdn_input_proj: unsupported weight shape");
}

} // namespace sinfer::ops::detail
