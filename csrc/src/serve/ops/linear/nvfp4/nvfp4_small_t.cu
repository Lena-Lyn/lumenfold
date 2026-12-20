#include "ops/linear/nvfp4/nvfp4_launch.h"

#include "core/device.h"
#include "ops/linear/nvfp4/nvfp4_config.h"
#include "ops/linear/nvfp4/nvfp4_small_t.cuh"
#include "ops/linear/nvfp4/nvfp4_sliced_k_mma.cuh"
#include <stdexcept>

#include <array>
#include <cstddef>
#include <utility>

namespace sinfer::ops::detail {
namespace {

using Launch = void (*)(const Tensor&, const Weight&, Tensor&, cudaStream_t);

template <class Geometry, int ActiveTokens>
void launch_exact(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    using Schedule = typename Nvfp4LinearSmallTProductionSchedule<Geometry, ActiveTokens>::Type;
    constexpr int kTokenTiles = (ActiveTokens + Schedule::kTokenTile - 1) / Schedule::kTokenTile;
    constexpr int kBlocks     = (Geometry::kOutputRows / Schedule::kRowsPerCta) * kTokenTiles;

    const Nvfp4ContiguousOutput output{static_cast<__nv_bfloat16*>(out.data),
                                       Geometry::kOutputRows};
    const float inverse_weight_divisor = 1.0F / weight.weight_scale_divisor;
    nvfp4_small_t_kernel<Geometry, ActiveTokens, Schedule>
        <<<kBlocks, Schedule::kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const std::uint8_t*>(weight.qdata),
            static_cast<const std::uint8_t*>(weight.scales), inverse_weight_divisor,
            Nvfp4IdentityEpilogue{}, output);
    CUDA_CHECK(cudaGetLastError());
}

template <class Geometry, std::size_t... Offsets>
constexpr auto make_launchers(std::index_sequence<Offsets...>) {
    return std::array<Launch, sizeof...(Offsets)>{
        &launch_exact<Geometry, kNvfp4FirstSmallT + static_cast<int>(Offsets)>...};
}

template <class Geometry>
const auto& launchers() {
    static constexpr auto kLaunchers = make_launchers<Geometry>(
        std::make_index_sequence<kNvfp4LastSmallT - kNvfp4FirstSmallT + 1>{});
    return kLaunchers;
}

} // namespace

void launch_nvfp4_small_t(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    const std::size_t index = static_cast<std::size_t>(x.ne[1] - kNvfp4FirstSmallT);
    switch (resolve_nvfp4_problem(weight.n, weight.k)) {
    case Nvfp4Problem::AttnInput:
        launchers<Nvfp4AttnInputGeometry>()[index](x, weight, out, stream);
        return;
    case Nvfp4Problem::GdnInput:
        launchers<Nvfp4GdnInputGeometry>()[index](x, weight, out, stream);
        return;
    case Nvfp4Problem::MlpGateUp:
        launchers<Nvfp4MlpGateUpGeometry>()[index](x, weight, out, stream);
        return;
    case Nvfp4Problem::Residual6144:
        launchers<Nvfp4Residual6144Geometry>()[index](x, weight, out, stream);
        return;
    case Nvfp4Problem::Residual17408:
        launchers<Nvfp4Residual17408Geometry>()[index](x, weight, out, stream);
        return;
    }
}


namespace {
template <int K>
void launch_generic_sliced_k(const Tensor& x, const Weight& weight, Tensor& out,
                             cudaStream_t stream) {
    using Sliced8  = Nvfp4SlicedKMmaSchedule<K, 8, 8, 2, 2, 2>;
    using Sliced16 = Nvfp4SlicedKMmaSchedule<K, 16, 4, 2, 2, 2>;
    const std::int32_t tokens = x.ne[1];
    const float alpha         = 1.0F / weight.weight_scale_divisor;
    if (tokens <= 8) {
        const dim3 grid(weight.n / Sliced8::kBlockRows,
                        (tokens + Sliced8::kTileTokens - 1) / Sliced8::kTileTokens);
        nvfp4_sliced_k_mma_kernel<Sliced8><<<grid, Sliced8::kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const std::uint8_t*>(weight.qdata),
            static_cast<const std::uint8_t*>(weight.scales), weight.n, tokens, alpha,
            static_cast<__nv_bfloat16*>(out.data));
    } else {
        const dim3 grid(weight.n / Sliced16::kBlockRows,
                        (tokens + Sliced16::kTileTokens - 1) / Sliced16::kTileTokens);
        nvfp4_sliced_k_mma_kernel<Sliced16><<<grid, Sliced16::kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const std::uint8_t*>(weight.qdata),
            static_cast<const std::uint8_t*>(weight.scales), weight.n, tokens, alpha,
            static_cast<__nv_bfloat16*>(out.data));
    }
    CUDA_CHECK(cudaGetLastError());
}
} // namespace

void launch_nvfp4_generic_small_t(const Tensor& x, const Weight& weight, Tensor& out,
                                  cudaStream_t stream) {
    if (weight.n <= 0 || (weight.n % 128) != 0 || x.ne[1] <= 0 || x.ne[1] > 16) {
        throw std::invalid_argument("nvfp4 generic small-T: invalid shape or token count");
    }
    switch (weight.k) {
    case 6656:
        launch_generic_sliced_k<6656>(x, weight, out, stream);
        return;
    case 19968:
        launch_generic_sliced_k<19968>(x, weight, out, stream);
        return;
    default:
        throw std::invalid_argument("nvfp4 generic small-T: unsupported K");
    }
}

} // namespace sinfer::ops::detail
