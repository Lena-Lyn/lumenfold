#include "ops/linear/nvfp4/nvfp4_launch.h"

#include "core/device.h"
#include "ops/linear/nvfp4/nvfp4_config.h"
#include "ops/linear/nvfp4/nvfp4_gemv.cuh"

#include <cuda_bf16.h>

#include <cstdlib>
#include <stdexcept>

namespace sinfer::ops::detail {
namespace {

bool generic_multiwarp_gemv_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("LUMENFOLD_NVFP4_MULTIWARP_GEMV");
        return value == nullptr || value[0] != '0';
    }();
    return enabled;
}

template <class Geometry>
void launch_exact(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    using Schedule = typename Nvfp4LinearDecodeProductionSchedule<Geometry>::Type;
    if (x.ne[0] != Geometry::kInputRows || x.ne[1] != 1 || out.ne[0] != Geometry::kOutputRows ||
        out.ne[1] != 1 || weight.n != Geometry::kOutputRows || weight.k != Geometry::kInputRows) {
        throw std::invalid_argument("nvfp4 linear decode: invalid exact problem");
    }

    const Nvfp4ContiguousOutput output{static_cast<__nv_bfloat16*>(out.data),
                                       Geometry::kOutputRows};
    constexpr int kBlocks              = Geometry::kOutputRows / Schedule::kRowsPerCta;
    const float inverse_weight_divisor = 1.0F / weight.weight_scale_divisor;
    nvfp4_gemv_kernel<Geometry, Schedule><<<kBlocks, Schedule::kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const std::uint8_t*>(weight.qdata),
        static_cast<const std::uint8_t*>(weight.scales), inverse_weight_divisor,
        Nvfp4IdentityEpilogue{}, output);
    CUDA_CHECK(cudaGetLastError());
}

/// A generic shape at one token: N comes from the weight, K from the instantiation.
template <std::int32_t K>
void launch_generic(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    using Geometry = Nvfp4GemvKGeometry<K>;
    using Schedule = typename Nvfp4GenericDecodeSchedule<K>::Type;
    static_assert((K % (32 * Schedule::kValuesPerLane)) == 0);
    if (x.ne[0] != K || x.ne[1] != 1 || out.ne[0] != weight.n || out.ne[1] != 1 || weight.k != K ||
        weight.n <= 0 || (weight.n % 128) != 0) {
        throw std::invalid_argument("nvfp4 linear decode: invalid generic problem");
    }
    const Nvfp4ContiguousOutput output{static_cast<__nv_bfloat16*>(out.data), weight.n};
    const float inverse_weight_divisor = 1.0F / weight.weight_scale_divisor;
    if constexpr ((K % 2048) == 0) {
        if (weight.n <= 2560 && generic_multiwarp_gemv_enabled()) {
            using MultiSchedule = typename Nvfp4MultiWarpDecodeSchedule<K>::Type;
            const int blocks    = weight.n / MultiSchedule::kRowsPerCta;
            nvfp4_gemv_kernel<Geometry, MultiSchedule>
                <<<blocks, MultiSchedule::kThreads, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(x.data),
                    static_cast<const std::uint8_t*>(weight.qdata),
                    static_cast<const std::uint8_t*>(weight.scales), inverse_weight_divisor,
                    Nvfp4IdentityEpilogue{}, output);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    const int blocks = weight.n / Schedule::kRowsPerCta;
    nvfp4_gemv_kernel<Geometry, Schedule><<<blocks, Schedule::kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const std::uint8_t*>(weight.qdata),
        static_cast<const std::uint8_t*>(weight.scales), inverse_weight_divisor,
        Nvfp4IdentityEpilogue{}, output);
    CUDA_CHECK(cudaGetLastError());
}

void launch_generic_by_k(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    switch (weight.k) {
#define SINFER_NVFP4_K_CASE(K)                                                                    \
    case K:                                                                                       \
        if constexpr (((K) % 256) == 0) {                                                         \
            launch_generic<K>(x, weight, out, stream);                                            \
            return;                                                                               \
        }                                                                                         \
        break;
        SINFER_NVFP4_FOR_EACH_ACTIVATION_K(SINFER_NVFP4_K_CASE)
#undef SINFER_NVFP4_K_CASE
    default:
        break;
    }
    throw std::invalid_argument("nvfp4 linear decode: no GEMV for this K");
}

} // namespace

void launch_nvfp4_decode(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    switch (resolve_nvfp4_gemv_only_problem(weight.n, weight.k)) {
    case Nvfp4GemvOnlyProblem::AttnInput2560:
        launch_exact<Nvfp4AttnInput2560Geometry>(x, weight, out, stream);
        return;
    case Nvfp4GemvOnlyProblem::GdnInput2560:
        launch_exact<Nvfp4GdnInput2560Geometry>(x, weight, out, stream);
        return;
    case Nvfp4GemvOnlyProblem::MlpGateUp2560:
        launch_exact<Nvfp4MlpGateUp2560Geometry>(x, weight, out, stream);
        return;
    case Nvfp4GemvOnlyProblem::Residual4096:
        launch_exact<Nvfp4Residual4096Geometry>(x, weight, out, stream);
        return;
    case Nvfp4GemvOnlyProblem::Residual9216:
        launch_exact<Nvfp4Residual9216Geometry>(x, weight, out, stream);
        return;
    case Nvfp4GemvOnlyProblem::None:
        break;
    }
    if (is_nvfp4_generic_problem(weight.n, weight.k)) {
        launch_generic_by_k(x, weight, out, stream);
        return;
    }
    switch (resolve_nvfp4_problem(weight.n, weight.k)) {
    case Nvfp4Problem::AttnInput:
        launch_exact<Nvfp4AttnInputGeometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::GdnInput:
        launch_exact<Nvfp4GdnInputGeometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::MlpGateUp:
        launch_exact<Nvfp4MlpGateUpGeometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::Residual6144:
        launch_exact<Nvfp4Residual6144Geometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::Residual17408:
        launch_exact<Nvfp4Residual17408Geometry>(x, weight, out, stream);
        return;
    }
}

void launch_nvfp4_generic_pair(const Tensor& x, const Weight& w0, Tensor& o0,
                               const Weight& w1, Tensor& o1, cudaStream_t stream) {
    using Geometry = Nvfp4GemvKGeometry<6656>;
    using Schedule = Nvfp4GemvSchedule<4, 1, 16, 4, Nvfp4ScaleAccess::Direct,
                                        Nvfp4CodeCache::EvictFirst256B, 8>;
    const dim3 grid(static_cast<unsigned>(w0.n / Schedule::kRowsPerCta), 2u);
    nvfp4_gemv_grid2_kernel<Geometry, Schedule><<<grid, Schedule::kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data),
        static_cast<const std::uint8_t*>(w0.qdata), static_cast<const std::uint8_t*>(w0.scales),
        1.0F / w0.weight_scale_divisor, static_cast<__nv_bfloat16*>(o0.data),
        static_cast<const std::uint8_t*>(w1.qdata), static_cast<const std::uint8_t*>(w1.scales),
        1.0F / w1.weight_scale_divisor, static_cast<__nv_bfloat16*>(o1.data));
    CUDA_CHECK(cudaGetLastError());
}

void launch_nvfp4_generic_multi4(const Tensor& x,
                                 const Weight& w0, Tensor& o0, const Weight& w1, Tensor& o1,
                                 const Weight& w2, Tensor& o2, const Weight& w3, Tensor& o3,
                                 cudaStream_t stream) {
    using Geometry = Nvfp4GemvKGeometry<6656>;
    using Schedule = Nvfp4GemvSchedule<8, 2, 16, 4, Nvfp4ScaleAccess::Direct,
                                        Nvfp4CodeCache::NoAlloc256B, 4>;
    const int b0 = w0.n / Schedule::kRowsPerCta;
    const int b1 = w1.n / Schedule::kRowsPerCta;
    const int b2 = w2.n / Schedule::kRowsPerCta;
    const int b3 = w3.n / Schedule::kRowsPerCta;
    nvfp4_gemv_multi4_kernel<Geometry, Schedule>
        <<<static_cast<unsigned>(b0 + b1 + b2 + b3), Schedule::kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const std::uint8_t*>(w0.qdata), static_cast<const std::uint8_t*>(w0.scales),
            1.0F / w0.weight_scale_divisor, static_cast<__nv_bfloat16*>(o0.data), b0,
            static_cast<const std::uint8_t*>(w1.qdata), static_cast<const std::uint8_t*>(w1.scales),
            1.0F / w1.weight_scale_divisor, static_cast<__nv_bfloat16*>(o1.data), b1,
            static_cast<const std::uint8_t*>(w2.qdata), static_cast<const std::uint8_t*>(w2.scales),
            1.0F / w2.weight_scale_divisor, static_cast<__nv_bfloat16*>(o2.data), b2,
            static_cast<const std::uint8_t*>(w3.qdata), static_cast<const std::uint8_t*>(w3.scales),
            1.0F / w3.weight_scale_divisor, static_cast<__nv_bfloat16*>(o3.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace sinfer::ops::detail
