#include "ops/attn_input_proj/fp8/fp8_attn_input_plan.h"

#include "core/device.h"
#include "ops/attn_input_proj/fp8/fp8_attn_input_output.cuh"
#include "ops/linear/fp8/fp8_a16_mma.cuh"
#include "ops/linear/fp8/fp8_config.h"
#include "ops/linear/fp8/fp8_small_t.cuh"

#include <array>
#include <cstddef>
#include <stdexcept>
#include <utility>

namespace sinfer::ops::detail {
namespace {

using Launch = void (*)(const Tensor&, const Weight&, Tensor&, Tensor&, Tensor&, Tensor&,
                        cudaStream_t);

template <int ActiveTokens>
void launch_27b_exact(const Tensor& x, const Weight& weight, Tensor& q, Tensor& gate, Tensor& k,
                      Tensor& v, cudaStream_t stream) {
    using Geometry            = Fp8AttnInputGeometry;
    using Schedule            = typename Fp8LinearSmallTProductionSchedule<Geometry, ActiveTokens>::Type;
    constexpr int kTokenTiles = (ActiveTokens + Schedule::kTokenTile - 1) / Schedule::kTokenTile;
    constexpr int kBlocks     = (Geometry::kOutputRows / Schedule::kRowsPerCta) * kTokenTiles;
    const Fp8AttentionInputOutput output{
        static_cast<__nv_bfloat16*>(q.data),
        static_cast<__nv_bfloat16*>(k.data),
        static_cast<__nv_bfloat16*>(gate.data),
        static_cast<__nv_bfloat16*>(v.data),
    };
    fp8_small_t_kernel<Geometry, ActiveTokens, Schedule>
        <<<kBlocks, Schedule::kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const std::uint8_t*>(weight.qdata),
            static_cast<const __nv_bfloat16*>(weight.scales), output);
    CUDA_CHECK(cudaGetLastError());
}

template <int ActiveTokens>
void launch_qwen4_exact(const Tensor& x, const Weight& weight, Tensor& q, Tensor& gate, Tensor& k,
                        Tensor& v, cudaStream_t stream) {
    using Geometry = Fp8Qwen4AttnInputGeometry;
    using Schedule = typename Fp8Qwen4A16MmaProductionSchedule<Geometry, ActiveTokens>::Type;
    static_assert((Geometry::kInputRows % Schedule::kGroupK) == 0);
    constexpr int kBlocks = Geometry::kOutputRows / Schedule::kRowsPerCta;
    const Fp8Qwen4AttentionInputOutput output{
        static_cast<__nv_bfloat16*>(q.data),
        static_cast<__nv_bfloat16*>(k.data),
        static_cast<__nv_bfloat16*>(gate.data),
        static_cast<__nv_bfloat16*>(v.data),
    };
    fp8_a16_mma_kernel<Geometry, ActiveTokens, Schedule, Fp8Qwen4AttentionInputOutput>
        <<<kBlocks, Schedule::kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const std::uint8_t*>(weight.qdata),
            static_cast<const __nv_bfloat16*>(weight.scales), output);
    CUDA_CHECK(cudaGetLastError());
}

template <std::size_t... Offsets>
constexpr auto make_27b_launchers(std::index_sequence<Offsets...>) {
    return std::array<Launch, sizeof...(Offsets)>{
        &launch_27b_exact<kFp8FirstSmallT + static_cast<int>(Offsets)>...};
}

template <std::size_t... Offsets>
constexpr auto make_qwen4_launchers(std::index_sequence<Offsets...>) {
    return std::array<Launch, sizeof...(Offsets)>{
        &launch_qwen4_exact<kFp8Qwen4FirstA16MmaT + static_cast<int>(Offsets)>...};
}

constexpr auto k27bLaunchers = make_27b_launchers(
    std::make_index_sequence<kFp8LinearSmallTMax<Fp8AttnInputGeometry> - kFp8FirstSmallT + 1>{});
constexpr auto kQwen4Launchers = make_qwen4_launchers(
    std::make_index_sequence<kFp8Qwen4LastA16MmaT - kFp8Qwen4FirstA16MmaT + 1>{});

} // namespace

void fp8_attn_input_small_t_launch(const Tensor& x, const Weight& weight, Tensor& q, Tensor& gate,
                                   Tensor& k, Tensor& v, cudaStream_t stream) {
    if (weight.n == Fp8Qwen4AttnInputGeometry::kOutputRows &&
        weight.k == Fp8Qwen4AttnInputGeometry::kInputRows) {
        if (x.ne[1] < kFp8Qwen4FirstA16MmaT || x.ne[1] > kFp8Qwen4LastA16MmaT) {
            throw std::invalid_argument("fp8 qwen4 attn_input_proj small-T: unsupported T");
        }
        kQwen4Launchers[static_cast<std::size_t>(x.ne[1] - kFp8Qwen4FirstA16MmaT)](x, weight, q,
                                                                                  gate, k, v,
                                                                                  stream);
        return;
    }
    if (weight.n != Fp8AttnInputGeometry::kOutputRows ||
        weight.k != Fp8AttnInputGeometry::kInputRows) {
        throw std::invalid_argument("fp8 attn_input_proj small-T: unsupported weight shape");
    }
    if (x.ne[1] < kFp8FirstSmallT || x.ne[1] > kFp8LinearSmallTMax<Fp8AttnInputGeometry>) {
        throw std::invalid_argument("fp8 attn_input_proj small-T: unsupported T");
    }
    k27bLaunchers[static_cast<std::size_t>(x.ne[1] - kFp8FirstSmallT)](x, weight, q, gate, k, v,
                                                                         stream);
}

} // namespace sinfer::ops::detail
