#include "ops/linear/fp8/fp8_launch.h"

#include "core/device.h"
#include "ops/linear/fp8/fp8_a16_mma.cuh"
#include "ops/linear/fp8/fp8_config.h"
#include "ops/linear/fp8/fp8_output.cuh"

#include <array>
#include <cstddef>
#include <stdexcept>
#include <utility>

namespace sinfer::ops::detail {
namespace {

using Launch = void (*)(const Tensor&, const Weight&, Tensor&, cudaStream_t);

template <class Geometry, int ActiveTokens>
void launch_exact(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    using Schedule = typename Fp8Qwen4A16MmaProductionSchedule<Geometry, ActiveTokens>::Type;
    static_assert((Geometry::kInputRows % Schedule::kGroupK) == 0);
    constexpr int kBlocks = Geometry::kOutputRows / Schedule::kRowsPerCta;
    const Fp8ContiguousOutput output{static_cast<__nv_bfloat16*>(out.data), Geometry::kOutputRows};
    fp8_a16_mma_kernel<Geometry, ActiveTokens, Schedule>
        <<<kBlocks, Schedule::kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const std::uint8_t*>(weight.qdata),
            static_cast<const __nv_bfloat16*>(weight.scales), output);
    CUDA_CHECK(cudaGetLastError());
}

template <class Geometry, std::size_t... Offsets>
constexpr auto make_launchers(std::index_sequence<Offsets...>) {
    return std::array<Launch, sizeof...(Offsets)>{
        &launch_exact<Geometry, kFp8Qwen4FirstA16MmaT + static_cast<int>(Offsets)>...};
}

template <class Geometry>
const auto& launchers() {
    static constexpr auto kLaunchers = make_launchers<Geometry>(
        std::make_index_sequence<kFp8Qwen4LastA16MmaT - kFp8Qwen4FirstA16MmaT + 1>{});
    return kLaunchers;
}

} // namespace

void launch_fp8_qwen4_a16_mma(const Tensor& x, const Weight& weight, Tensor& out,
                              cudaStream_t stream) {
    if (x.ne[1] < kFp8Qwen4FirstA16MmaT || x.ne[1] > kFp8Qwen4LastA16MmaT) {
        throw std::invalid_argument("fp8 qwen4 A16 MMA: invalid token count");
    }
    const std::size_t index = static_cast<std::size_t>(x.ne[1] - kFp8Qwen4FirstA16MmaT);
    switch (resolve_fp8_qwen4_problem(weight.n, weight.k)) {
    case Fp8Qwen4Problem::AttnInput:
        launchers<Fp8Qwen4AttnInputGeometry>()[index](x, weight, out, stream);
        return;
    case Fp8Qwen4Problem::GdnInput:
        launchers<Fp8Qwen4GdnInputGeometry>()[index](x, weight, out, stream);
        return;
    case Fp8Qwen4Problem::Residual4096:
        launchers<Fp8Qwen4Residual4096Geometry>()[index](x, weight, out, stream);
        return;
    case Fp8Qwen4Problem::Vocabulary:
        launch_fp8_vocabulary_a16_mma(x, weight, out, stream);
        return;
    case Fp8Qwen4Problem::SharedGateUp:
        launchers<Fp8Qwen4SharedGateUpGeometry>()[index](x, weight, out, stream);
        return;
    case Fp8Qwen4Problem::SharedDown:
        launchers<Fp8Qwen4SharedDownGeometry>()[index](x, weight, out, stream);
        return;
    case Fp8Qwen4Problem::DFlash2048x2048:
        launchers<Fp8DFlash2048x2048Geometry>()[index](x, weight, out, stream);
        return;
    case Fp8Qwen4Problem::DFlash6144x2048:
        launchers<Fp8DFlash6144x2048Geometry>()[index](x, weight, out, stream);
        return;
    case Fp8Qwen4Problem::DFlash2048x6144:
        launchers<Fp8DFlash2048x6144Geometry>()[index](x, weight, out, stream);
        return;
    case Fp8Qwen4Problem::DFlash2048x10240:
        launchers<Fp8DFlash2048x10240Geometry>()[index](x, weight, out, stream);
        return;
    }
    throw std::invalid_argument("fp8 qwen4 A16 MMA: unsupported problem");
}

} // namespace sinfer::ops::detail
