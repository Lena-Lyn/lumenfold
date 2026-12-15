#include "ops/attn_input_proj/fp8/fp8_attn_input_plan.h"
#include "ops/kernel/func_attribute.cuh"
#include "ops/linear/fp8/fp8_cublaslt.h"

#include "core/device.h"
#include "ops/attn_input_proj/fp8/fp8_attn_input_output.cuh"
#include "ops/linear/fp8/fp8_a8_schedule.cuh"
#include "ops/linear/fp8/fp8_config.h"
#include "ops/linear/fp8/fp8_output.cuh"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>

namespace sinfer::ops::detail {
namespace {

static_assert((kFp8AttnInputQueryRows % 128) == 0);
static_assert((kFp8AttnInputKeyRows % 128) == 0);
static_assert((kFp8AttnInputGateRows % 128) == 0);
static_assert((kFp8Qwen4AttnInputQueryRows % 128) == 0);
static_assert((kFp8Qwen4AttnInputKeyRows % 128) == 0);
static_assert((kFp8Qwen4AttnInputGateRows % 128) == 0);
static_assert(kFp8AttnInputCublasLtStagingRows >= kFp8AttnInputQueryRows &&
              kFp8AttnInputCublasLtStagingRows >= kFp8Qwen4AttnInputQueryRows);

template <class Geometry, class Output, class Sched, bool FullTokens>
void launch_mma(const Weight& weight, Tensor& q, Tensor& gate, Tensor& k, Tensor& v,
                Fp8A8Workspace workspace, std::int32_t tokens, cudaStream_t stream) {
    static_assert((Geometry::kOutputRows % Sched::kBlockRows) == 0);
    static_assert((Output::kQueryRows % Sched::kBlockRows) == 0);
    static_assert((Output::kKeyRows % Sched::kBlockRows) == 0);
    static_assert((Output::kGateRows % Sched::kBlockRows) == 0);
    constexpr int kRowTiles = Geometry::kOutputRows / Sched::kBlockRows;
    const int token_tiles   = (tokens + Sched::kBlockTokens - 1) / Sched::kBlockTokens;
    const int blocks        = kRowTiles * token_tiles;
    const Output output{
        static_cast<__nv_bfloat16*>(q.data),
        static_cast<__nv_bfloat16*>(k.data),
        static_cast<__nv_bfloat16*>(gate.data),
        static_cast<__nv_bfloat16*>(v.data),
    };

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
void launch_shape_a8(const Weight& weight, Tensor& q, Tensor& gate, Tensor& k, Tensor& v,
                     Fp8A8Workspace workspace, std::int32_t tokens, cudaStream_t stream) {
    if (workspace.staging != nullptr && fp8_cublaslt_route(tokens)) {
        const auto* row_scales = static_cast<const __nv_bfloat16*>(weight.scales);
        const struct { std::int32_t begin, rows; Tensor* out; } segments[] = {
            {0, Output::kQueryRows, &q},
            {Output::kKeyBegin, Output::kKeyRows, &k},
            {Output::kGateBegin, Output::kGateRows, &gate},
            {Output::kValueBegin, Output::kKeyRows, &v},
        };
        for (const auto& segment : segments) {
            fp8_cublaslt_gemm(weight, segment.begin, segment.rows, workspace.codes,
                              workspace.staging, tokens, stream);
            fp8_cublaslt_finish(workspace.staging, row_scales, segment.begin, segment.rows,
                                workspace.scales, tokens,
                                static_cast<__nv_bfloat16*>(segment.out->data), segment.rows,
                                false, stream);
        }
        return;
    }
    if (tokens <= 32) {
        using Batch = typename Fp8LinearA8BatchScheduleFor<Geometry>::Type;
        if ((tokens % Batch::kBlockTokens) == 0) {
            launch_mma<Geometry, Output, Batch, true>(weight, q, gate, k, v, workspace, tokens,
                                                      stream);
        } else {
            launch_mma<Geometry, Output, Batch, false>(weight, q, gate, k, v, workspace, tokens,
                                                       stream);
        }
        return;
    }
    using Prod = typename Fp8LinearA8ProductionSchedule<Geometry>::Type;
    if ((tokens % Prod::kBlockTokens) == 0) {
        launch_mma<Geometry, Output, Prod, true>(weight, q, gate, k, v, workspace, tokens, stream);
    } else {
        launch_mma<Geometry, Output, Prod, false>(weight, q, gate, k, v, workspace, tokens, stream);
    }
}

} // namespace

void fp8_attn_input_a8_launch(const Tensor& x, const Weight& weight, Tensor& q, Tensor& gate,
                              Tensor& k, Tensor& v, Fp8A8Workspace workspace, cudaStream_t stream) {
    launch_fp8_a8_quantize(x, weight, workspace, stream);
    const std::int32_t tokens = x.ne[1];
    if (weight.n == Fp8Qwen4AttnInputGeometry::kOutputRows &&
        weight.k == Fp8Qwen4AttnInputGeometry::kInputRows) {
        launch_shape_a8<Fp8Qwen4AttnInputGeometry, Fp8Qwen4AttentionInputOutput>(
            weight, q, gate, k, v, workspace, tokens, stream);
        return;
    }
    if (weight.n == Fp8AttnInputGeometry::kOutputRows &&
        weight.k == Fp8AttnInputGeometry::kInputRows) {
        launch_shape_a8<Fp8AttnInputGeometry, Fp8AttentionInputOutput>(weight, q, gate, k, v,
                                                                       workspace, tokens, stream);
        return;
    }
    throw std::invalid_argument("fp8 A8 attn_input_proj: unsupported weight shape");
}

} // namespace sinfer::ops::detail
