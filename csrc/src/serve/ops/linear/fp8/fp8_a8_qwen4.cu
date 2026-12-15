#include "ops/linear/fp8/fp8_launch.h"

#include "core/device.h"
#include "ops/kernel/func_attribute.cuh"
#include "ops/linear/fp8/fp8_a8_schedule.cuh"
#include "ops/linear/fp8/fp8_config.h"
#include "ops/linear/fp8/fp8_output.cuh"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>

namespace sinfer::ops::detail {
namespace {

template <class Geometry, class Schedule, bool FullTokens>
void launch_mma(const Weight& weight, Tensor& out, Fp8A8Workspace workspace, std::int32_t tokens,
                cudaStream_t stream) {
    static_assert((Geometry::kOutputRows % Schedule::kBlockRows) == 0);
    static_assert((Geometry::kInputRows % Schedule::kBlockK) == 0);
    const int row_tiles   = Geometry::kOutputRows / Schedule::kBlockRows;
    const int token_tiles = (tokens + Schedule::kBlockTokens - 1) / Schedule::kBlockTokens;
    const int blocks      = row_tiles * token_tiles;
    const Fp8ContiguousOutput output{static_cast<__nv_bfloat16*>(out.data), Geometry::kOutputRows};

    if constexpr (Schedule::kSharedBytes > 48 * 1024) {
        CUDA_CHECK(::sinfer::ops::set_func_attribute_per_device(
            fp8_mma_kernel<Geometry, Schedule, FullTokens, Fp8IdentityEpilogue,
                           Fp8ContiguousOutput>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, Schedule::kSharedBytes));
    }
    fp8_mma_kernel<Geometry, Schedule, FullTokens>
        <<<blocks, Schedule::kThreads, Schedule::kSharedBytes, stream>>>(
            workspace.codes, workspace.scales, static_cast<const std::uint8_t*>(weight.qdata),
            static_cast<const __nv_bfloat16*>(weight.scales), tokens, Fp8IdentityEpilogue{},
            output);
    CUDA_CHECK(cudaGetLastError());
}

template <class Geometry>
void launch_problem(const Weight& weight, Tensor& out, Fp8A8Workspace workspace,
                    std::int32_t tokens, cudaStream_t stream) {
    if (tokens <= 32) {
        using Batch = typename Fp8LinearA8BatchScheduleFor<Geometry>::Type;
        if ((tokens % Batch::kBlockTokens) == 0) {
            launch_mma<Geometry, Batch, true>(weight, out, workspace, tokens, stream);
        } else {
            launch_mma<Geometry, Batch, false>(weight, out, workspace, tokens, stream);
        }
        return;
    }
    using Schedule = typename Fp8LinearA8ProductionSchedule<Geometry>::Type;
    if ((tokens % Schedule::kBlockTokens) == 0) {
        launch_mma<Geometry, Schedule, true>(weight, out, workspace, tokens, stream);
    } else {
        launch_mma<Geometry, Schedule, false>(weight, out, workspace, tokens, stream);
    }
}

} // namespace

void launch_fp8_qwen4_a8(const Weight& weight, Tensor& out, Fp8A8Workspace workspace,
                         std::int32_t tokens, cudaStream_t stream) {
    switch (resolve_fp8_qwen4_problem(weight.n, weight.k)) {
    case Fp8Qwen4Problem::AttnInput:
        launch_problem<Fp8Qwen4AttnInputGeometry>(weight, out, workspace, tokens, stream);
        return;
    case Fp8Qwen4Problem::GdnInput:
        launch_problem<Fp8Qwen4GdnInputGeometry>(weight, out, workspace, tokens, stream);
        return;
    case Fp8Qwen4Problem::Residual4096:
        launch_problem<Fp8Qwen4Residual4096Geometry>(weight, out, workspace, tokens, stream);
        return;
    case Fp8Qwen4Problem::Vocabulary:
        break;
    case Fp8Qwen4Problem::SharedGateUp:
        launch_problem<Fp8Qwen4SharedGateUpGeometry>(weight, out, workspace, tokens, stream);
        return;
    case Fp8Qwen4Problem::SharedDown:
        launch_problem<Fp8Qwen4SharedDownGeometry>(weight, out, workspace, tokens, stream);
        return;
    case Fp8Qwen4Problem::DFlash2048x2048:
        launch_problem<Fp8DFlash2048x2048Geometry>(weight, out, workspace, tokens, stream);
        return;
    case Fp8Qwen4Problem::DFlash6144x2048:
        launch_problem<Fp8DFlash6144x2048Geometry>(weight, out, workspace, tokens, stream);
        return;
    case Fp8Qwen4Problem::DFlash2048x6144:
        launch_problem<Fp8DFlash2048x6144Geometry>(weight, out, workspace, tokens, stream);
        return;
    case Fp8Qwen4Problem::DFlash2048x10240:
        launch_problem<Fp8DFlash2048x10240Geometry>(weight, out, workspace, tokens, stream);
        return;
    }
    throw std::logic_error("FP8 qwen4 vocabulary has no A8 route");
}

} // namespace sinfer::ops::detail
