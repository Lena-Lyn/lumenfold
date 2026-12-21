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
template <int K, bool HasSoftcap>
void launch_generic_sliced_k(const Tensor& x, const Weight& weight, Tensor& out,
                             float out_mult, float softcap, cudaStream_t stream) {
    using Sliced8      = Nvfp4SlicedKMmaSchedule<K, 8, 8, 2, 2, 2>;
    using Sliced16     = Nvfp4SlicedKMmaSchedule<K, 16, 4, 2, 2, 2>;
    using Sliced16R1   = Nvfp4SlicedKMmaSchedule<K, 16, 4, 2, 1, 2>;
    using Sliced16W8S1 = Nvfp4SlicedKMmaSchedule<K, 16, 8, 1, 2, 2>;
    const std::int32_t tokens = x.ne[1];
    const float alpha         = (1.0F / weight.weight_scale_divisor) * out_mult;
    const float inv_softcap   = HasSoftcap ? (1.0F / softcap) : 0.0F;
    if (tokens <= 8) {
        const dim3 grid(weight.n / Sliced8::kBlockRows,
                        (tokens + Sliced8::kTileTokens - 1) / Sliced8::kTileTokens);
        CUDA_CHECK(sinfer::pdl::launch_dependent(
            {grid, dim3(Sliced8::kThreads), 0, stream},
            nvfp4_sliced_k_mma_kernel<Sliced8, HasSoftcap>,
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const std::uint8_t*>(weight.qdata),
            static_cast<const std::uint8_t*>(weight.scales), weight.n, tokens, alpha,
            static_cast<__nv_bfloat16*>(out.data), softcap, inv_softcap));
    } else if constexpr (K == 6656) {
        // RTX 5090 cold-L2: W8S1R2 wins N>=16384 (gate/up 58.4 vs 66.9 us, lm_head 494.3 vs 498.6);
        // W4S2R2 wins qkvg/q/gate (30.6 us vs 49.7 us W4A4 cutlass tile=4).
        if (weight.n >= 16384) {
            const dim3 grid(weight.n / Sliced16W8S1::kBlockRows,
                            (tokens + Sliced16W8S1::kTileTokens - 1) / Sliced16W8S1::kTileTokens);
            CUDA_CHECK(sinfer::pdl::launch_dependent(
                {grid, dim3(Sliced16W8S1::kThreads), 0, stream},
                nvfp4_sliced_k_mma_kernel<Sliced16W8S1, HasSoftcap>,
                static_cast<const __nv_bfloat16*>(x.data),
                static_cast<const std::uint8_t*>(weight.qdata),
                static_cast<const std::uint8_t*>(weight.scales), weight.n, tokens, alpha,
                static_cast<__nv_bfloat16*>(out.data), softcap, inv_softcap));
        } else {
            const dim3 grid(weight.n / Sliced16::kBlockRows,
                            (tokens + Sliced16::kTileTokens - 1) / Sliced16::kTileTokens);
            CUDA_CHECK(sinfer::pdl::launch_dependent(
                {grid, dim3(Sliced16::kThreads), 0, stream},
                nvfp4_sliced_k_mma_kernel<Sliced16, HasSoftcap>,
                static_cast<const __nv_bfloat16*>(x.data),
                static_cast<const std::uint8_t*>(weight.qdata),
                static_cast<const std::uint8_t*>(weight.scales), weight.n, tokens, alpha,
                static_cast<__nv_bfloat16*>(out.data), softcap, inv_softcap));
        }
    } else if constexpr (K == 4096) {
        const dim3 grid(weight.n / Sliced16R1::kBlockRows,
                        (tokens + Sliced16R1::kTileTokens - 1) / Sliced16R1::kTileTokens);
        CUDA_CHECK(sinfer::pdl::launch_dependent(
            {grid, dim3(Sliced16R1::kThreads), 0, stream},
            nvfp4_sliced_k_mma_kernel<Sliced16R1, HasSoftcap>,
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const std::uint8_t*>(weight.qdata),
            static_cast<const std::uint8_t*>(weight.scales), weight.n, tokens, alpha,
            static_cast<__nv_bfloat16*>(out.data), softcap, inv_softcap));
    } else {
        const dim3 grid(weight.n / Sliced16::kBlockRows,
                        (tokens + Sliced16::kTileTokens - 1) / Sliced16::kTileTokens);
        CUDA_CHECK(sinfer::pdl::launch_dependent(
            {grid, dim3(Sliced16::kThreads), 0, stream},
            nvfp4_sliced_k_mma_kernel<Sliced16, HasSoftcap>,
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const std::uint8_t*>(weight.qdata),
            static_cast<const std::uint8_t*>(weight.scales), weight.n, tokens, alpha,
            static_cast<__nv_bfloat16*>(out.data), softcap, inv_softcap));
    }
    CUDA_CHECK(cudaGetLastError());
}
} // namespace

void launch_nvfp4_generic_small_t_epilogue(const Tensor& x, const Weight& weight, Tensor& out,
                                           float out_mult, float softcap, cudaStream_t stream) {
    if (weight.n <= 0 || (weight.n % 128) != 0 || x.ne[1] <= 0 || x.ne[1] > 16) {
        throw std::invalid_argument("nvfp4 generic small-T: invalid shape or token count");
    }
    const bool has_softcap = softcap > 0.0F;
    switch (weight.k) {
    case 4096:
        if (has_softcap) {
            launch_generic_sliced_k<4096, true>(x, weight, out, out_mult, softcap, stream);
        } else {
            launch_generic_sliced_k<4096, false>(x, weight, out, out_mult, 0.0F, stream);
        }
        return;
    case 6656:
        if (has_softcap) {
            launch_generic_sliced_k<6656, true>(x, weight, out, out_mult, softcap, stream);
        } else {
            launch_generic_sliced_k<6656, false>(x, weight, out, out_mult, 0.0F, stream);
        }
        return;
    case 19968:
        if (has_softcap) {
            launch_generic_sliced_k<19968, true>(x, weight, out, out_mult, softcap, stream);
        } else {
            launch_generic_sliced_k<19968, false>(x, weight, out, out_mult, 0.0F, stream);
        }
        return;
    case 33280:
        if (has_softcap) {
            launch_generic_sliced_k<33280, true>(x, weight, out, out_mult, softcap, stream);
        } else {
            launch_generic_sliced_k<33280, false>(x, weight, out, out_mult, 0.0F, stream);
        }
        return;
    default:
        throw std::invalid_argument("nvfp4 generic small-T: unsupported K");
    }
}

void launch_nvfp4_generic_small_t(const Tensor& x, const Weight& weight, Tensor& out,
                                  cudaStream_t stream) {
    launch_nvfp4_generic_small_t_epilogue(x, weight, out, 1.0F, 0.0F, stream);
}


namespace {
struct SplitDest4 {
    __nv_bfloat16* ptr[4];
    std::int32_t offset[4];
    std::int32_t rows[4];
    std::int32_t count;
};

__global__ void nvfp4_split_rows_bf16_kernel(const __nv_bfloat16* __restrict__ src,
                                             std::int32_t total_rows, std::int32_t tokens,
                                             SplitDest4 dst) {
    const std::int32_t row8   = static_cast<std::int32_t>(blockIdx.x) * static_cast<std::int32_t>(blockDim.x) +
                                static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t total8 = total_rows >> 3;
    const std::int32_t tok    = static_cast<std::int32_t>(blockIdx.y);
    if (row8 >= total8 || tok >= tokens) { return; }
    const std::int32_t row = row8 << 3;
    const auto* s_row = reinterpret_cast<const uint4*>(
        src + static_cast<std::int64_t>(tok) * total_rows + row);
    const uint4 v = s_row[0];
    for (int i = 0; i < dst.count; ++i) {
        const std::int32_t off = dst.offset[i];
        const std::int32_t n   = dst.rows[i];
        if (row >= off && row < off + n) {
            auto* d_row = reinterpret_cast<uint4*>(
                dst.ptr[i] + static_cast<std::int64_t>(tok) * n + (row - off));
            d_row[0] = v;
            return;
        }
    }
}
} // namespace

void launch_nvfp4_split_rows_bf16(const __nv_bfloat16* src, std::int32_t total_rows,
                                  std::int32_t tokens, __nv_bfloat16* const* ptrs,
                                  const std::int32_t* offsets, const std::int32_t* rows,
                                  std::int32_t count, cudaStream_t stream) {
    SplitDest4 dst{};
    dst.count = count;
    for (int i = 0; i < count; ++i) {
        dst.ptr[i]    = ptrs[i];
        dst.offset[i] = offsets[i];
        dst.rows[i]   = rows[i];
    }
    const std::int32_t total8 = total_rows >> 3;
    constexpr int kThreads    = 256;
    const dim3 grid((total8 + kThreads - 1) / kThreads, static_cast<unsigned>(tokens), 1u);
    nvfp4_split_rows_bf16_kernel<<<grid, kThreads, 0, stream>>>(src, total_rows, tokens, dst);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace sinfer::ops::detail
