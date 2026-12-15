#include "ops/linear/fp8/fp8_launch.h"

#include "core/device.h"
#include "ops/linear/fp8/fp8_config.h"
#include "ops/linear/fp8/fp8_gemv.cuh"
#include "ops/linear/fp8/fp8_output.cuh"

#include <cuda_bf16.h>

#include <stdexcept>

namespace sinfer::ops::detail {
namespace {

template <class Geometry>
void launch_exact(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    using Schedule = typename Fp8LinearDecodeProductionSchedule<Geometry>::Type;
    if (x.ne[0] != Geometry::kInputRows || x.ne[1] != 1 || out.ne[0] != Geometry::kOutputRows ||
        out.ne[1] != 1 || weight.n != Geometry::kOutputRows || weight.k != Geometry::kInputRows) {
        throw std::invalid_argument("fp8 linear decode: invalid exact problem");
    }

    constexpr int kBlocks = Geometry::kOutputRows / Schedule::kRowsPerCta;
    const Fp8ContiguousOutput output{static_cast<__nv_bfloat16*>(out.data), Geometry::kOutputRows};
    fp8_gemv_kernel<Geometry, Schedule><<<kBlocks, Schedule::kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const std::uint8_t*>(weight.qdata),
        static_cast<const __nv_bfloat16*>(weight.scales), output);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void launch_fp8_decode(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    if (is_fp8_qwen4_problem(weight.n, weight.k)) {
        switch (resolve_fp8_qwen4_problem(weight.n, weight.k)) {
        case Fp8Qwen4Problem::AttnInput:
            launch_exact<Fp8Qwen4AttnInputGeometry>(x, weight, out, stream);
            return;
        case Fp8Qwen4Problem::GdnInput:
            launch_exact<Fp8Qwen4GdnInputGeometry>(x, weight, out, stream);
            return;
        case Fp8Qwen4Problem::Residual4096:
            launch_exact<Fp8Qwen4Residual4096Geometry>(x, weight, out, stream);
            return;
        case Fp8Qwen4Problem::Vocabulary:
            break;
        case Fp8Qwen4Problem::SharedGateUp:
            launch_exact<Fp8Qwen4SharedGateUpGeometry>(x, weight, out, stream);
            return;
        case Fp8Qwen4Problem::SharedDown:
            launch_exact<Fp8Qwen4SharedDownGeometry>(x, weight, out, stream);
            return;
        case Fp8Qwen4Problem::DFlash2048x2048:
            launch_exact<Fp8DFlash2048x2048Geometry>(x, weight, out, stream);
            return;
        case Fp8Qwen4Problem::DFlash6144x2048:
            launch_exact<Fp8DFlash6144x2048Geometry>(x, weight, out, stream);
            return;
        case Fp8Qwen4Problem::DFlash2048x6144:
            launch_exact<Fp8DFlash2048x6144Geometry>(x, weight, out, stream);
            return;
        case Fp8Qwen4Problem::DFlash2048x10240:
            launch_exact<Fp8DFlash2048x10240Geometry>(x, weight, out, stream);
            return;
        }
        throw std::logic_error("FP8 qwen4 vocabulary decode uses its A16 MMA route");
    }
    switch (resolve_fp8_problem(weight.n, weight.k)) {
    case Fp8Problem::AttnInput:
        launch_exact<Fp8AttnInputGeometry>(x, weight, out, stream);
        return;
    case Fp8Problem::GdnInput:
        launch_exact<Fp8GdnInputGeometry>(x, weight, out, stream);
        return;
    case Fp8Problem::MlpGateUp:
        launch_exact<Fp8MlpGateUpGeometry>(x, weight, out, stream);
        return;
    case Fp8Problem::Vocabulary:
        break;
    case Fp8Problem::Residual6144:
        launch_exact<Fp8Residual6144Geometry>(x, weight, out, stream);
        return;
    case Fp8Problem::Residual17408:
        launch_exact<Fp8Residual17408Geometry>(x, weight, out, stream);
        return;
    }
    throw std::logic_error("FP8 vocabulary decode uses its A16 MMA route");
}

} // namespace sinfer::ops::detail
