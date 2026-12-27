#include "ops/sparse_moe/tma_w4a16/tma_w4a16_moe.h"

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"
#include "ops/kernel/func_attribute.cuh"
#include "ops/sparse_moe/sparse_moe_route.cuh"
#include "ops/sparse_moe/tma_w4a16/tma_w4a16_moe.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace sinfer::ops::detail {

void SparseMoeSharedJoin::wait_on(cudaStream_t stream) const {
    if (event != nullptr && (waited == nullptr || !*waited)) {
        CUDA_CHECK(cudaStreamWaitEvent(stream, event, 0));
        if (waited != nullptr) { *waited = true; }
    }
}

bool sparse_moe_tma_w4a16_supported(const SparseMoeGeometry& geometry, QType routed_gate_up,
                                    QType routed_down) noexcept {
    if (routed_gate_up != QType::NVFP4 || routed_down != QType::NVFP4) { return false; }
    for (const auto& registered : kSparseMoeGeometries) {
        if (geometry == registered) { return true; }
    }
    return false;
}

std::size_t sparse_moe_tma_w4a16_workspace_bytes(const SparseMoeGeometry& geometry,
                                                 std::int32_t max_tokens) {
    if (max_tokens <= 0) {
        throw std::invalid_argument("sparse_moe tma_w4a16: max_tokens must be positive");
    }
    const auto align256 = [](std::size_t bytes) noexcept {
        return ((bytes + 255) / 256) * 256;
    };
    const std::size_t slice =
        static_cast<std::size_t>(std::min(max_tokens, kSparseMoeTmaW4A16SliceMax));
    const std::size_t paths     = slice * static_cast<std::size_t>(geometry.experts_per_token);
    const std::size_t max_tiles = static_cast<std::size_t>(geometry.experts) + paths / 8;

    std::size_t bytes = 256; // initial alignment margin
    bytes += align256(slice * static_cast<std::size_t>(geometry.router_rows()) * sizeof(float));
    bytes += align256(paths * sizeof(std::int32_t));
    bytes += align256(paths * sizeof(float));
    if (geometry.has_shared()) { bytes += align256(slice * sizeof(float)); }
    bytes += align256(paths * static_cast<std::size_t>(geometry.intermediate) * sizeof(__half));
    if (slice >= 2) {
        const std::size_t plan_count =
            2 + static_cast<std::size_t>(geometry.experts) +
            (static_cast<std::size_t>(geometry.experts) + 1) + 2 * paths + 2 * max_tiles +
            static_cast<std::size_t>(geometry.hidden / 32);
        bytes += align256(plan_count * sizeof(std::int32_t));
        bytes += align256(slice * static_cast<std::size_t>(geometry.hidden) * sizeof(__half));
        bytes += align256(paths * static_cast<std::size_t>(geometry.hidden) * sizeof(float));
    }
    return bytes;
}

#define SINFER_TMA_W4A16_GEOMETRY_CONSTANTS(Registered)                                            \
    constexpr SparseMoeGeometry kGeometry  = (Registered);                                         \
    constexpr int kHidden                  = kGeometry.hidden;                                     \
    constexpr int kExperts                 = kGeometry.experts;                                    \
    constexpr int kRouterRows              = kGeometry.router_rows();                              \
    constexpr int kTopK                    = kGeometry.experts_per_token;                          \
    constexpr int kIntermediate            = kGeometry.intermediate;                               \
    constexpr bool kHasShared              = kGeometry.has_shared();                               \
    constexpr int kSharedIntermediate      = kGeometry.shared_intermediate;                        \
    constexpr SparseMoeGating kGating      = kGeometry.gating;                                     \
    constexpr float kRoutedScale           = kGeometry.routed_scale;                               \
    constexpr bool kSharedGated            = kGeometry.shared_gated;                               \
    constexpr float kSwigluLimit           = kGeometry.swiglu_limit;                               \
    constexpr GatedActivation kActivation  = kGeometry.activation;                                 \
    constexpr bool kPerExpertScaled        = kGeometry.per_expert_scaled;

namespace geometry_qwen36 {
SINFER_TMA_W4A16_GEOMETRY_CONSTANTS(kSparseMoeQwen36Geometry)
#include "ops/sparse_moe/tma_w4a16/tma_w4a16_moe_body.inc"
} // namespace geometry_qwen36

namespace geometry_qwen35_122b {
SINFER_TMA_W4A16_GEOMETRY_CONSTANTS(kSparseMoeQwen35_122BGeometry)
#include "ops/sparse_moe/tma_w4a16/tma_w4a16_moe_body.inc"
} // namespace geometry_qwen35_122b

namespace geometry_flash_next {
SINFER_TMA_W4A16_GEOMETRY_CONSTANTS(kSparseMoeFlashNextGeometry)
#include "ops/sparse_moe/tma_w4a16/tma_w4a16_moe_body.inc"
} // namespace geometry_flash_next

namespace geometry_qwen3_moe {
SINFER_TMA_W4A16_GEOMETRY_CONSTANTS(kSparseMoeQwen3MoeGeometry)
#include "ops/sparse_moe/tma_w4a16/tma_w4a16_moe_body.inc"
} // namespace geometry_qwen3_moe

namespace geometry_qwen3_moe_235b {
SINFER_TMA_W4A16_GEOMETRY_CONSTANTS(kSparseMoeQwen3Moe235BGeometry)
#include "ops/sparse_moe/tma_w4a16/tma_w4a16_moe_body.inc"
} // namespace geometry_qwen3_moe_235b

namespace geometry_glm53 {
SINFER_TMA_W4A16_GEOMETRY_CONSTANTS(kSparseMoeGlm53Geometry)
#include "ops/sparse_moe/tma_w4a16/tma_w4a16_moe_body.inc"
} // namespace geometry_glm53

namespace geometry_gemma4 {
SINFER_TMA_W4A16_GEOMETRY_CONSTANTS(kSparseMoeGemma4Geometry)
#include "ops/sparse_moe/tma_w4a16/tma_w4a16_moe_body.inc"
} // namespace geometry_gemma4

namespace geometry_lfm2_moe32 {
SINFER_TMA_W4A16_GEOMETRY_CONSTANTS(kSparseMoeLfm2Moe32Geometry)
#include "ops/sparse_moe/tma_w4a16/tma_w4a16_moe_body.inc"
} // namespace geometry_lfm2_moe32

namespace geometry_lfm2_moe64 {
SINFER_TMA_W4A16_GEOMETRY_CONSTANTS(kSparseMoeLfm2Moe64Geometry)
#include "ops/sparse_moe/tma_w4a16/tma_w4a16_moe_body.inc"
} // namespace geometry_lfm2_moe64

#undef SINFER_TMA_W4A16_GEOMETRY_CONSTANTS

void sparse_moe_tma_w4a16_launch(const SparseMoeGeometry& geometry, const Tensor& x,
                                 const Tensor& router_x, const PreparedSparseMoeWeights& weights,
                                 Tensor& destination, WorkspaceArena& workspace,
                                 cudaStream_t stream, const SparseMoeRoundHook* hook,
                                 SparseMoeEpilogue epilogue,
                                 const SparseMoeSharedJoin* shared_join) {
#define SINFER_DISPATCH_TMA_W4A16(Ns, Geom)                                                        \
    if (geometry == (Geom)) {                                                                      \
        Ns::tma_w4a16_launch(x, router_x, weights, destination, workspace, stream, hook, epilogue, \
                             shared_join);                                                         \
        return;                                                                                    \
    }
    SINFER_DISPATCH_TMA_W4A16(geometry_qwen36, kSparseMoeQwen36Geometry)
    SINFER_DISPATCH_TMA_W4A16(geometry_qwen35_122b, kSparseMoeQwen35_122BGeometry)
    SINFER_DISPATCH_TMA_W4A16(geometry_flash_next, kSparseMoeFlashNextGeometry)
    SINFER_DISPATCH_TMA_W4A16(geometry_qwen3_moe, kSparseMoeQwen3MoeGeometry)
    SINFER_DISPATCH_TMA_W4A16(geometry_qwen3_moe_235b, kSparseMoeQwen3Moe235BGeometry)
    SINFER_DISPATCH_TMA_W4A16(geometry_glm53, kSparseMoeGlm53Geometry)
    SINFER_DISPATCH_TMA_W4A16(geometry_gemma4, kSparseMoeGemma4Geometry)
    SINFER_DISPATCH_TMA_W4A16(geometry_lfm2_moe32, kSparseMoeLfm2Moe32Geometry)
    SINFER_DISPATCH_TMA_W4A16(geometry_lfm2_moe64, kSparseMoeLfm2Moe64Geometry)
#undef SINFER_DISPATCH_TMA_W4A16
    throw std::invalid_argument("sparse_moe tma_w4a16: geometry has no compiled kernels");
}

bool sparse_moe_launch_w8_shared_expert(const SparseMoeGeometry& geometry, const Tensor& x,
                                        const Weight& shared_gate_up, const Weight& shared_down,
                                        Tensor& shared_activation, Tensor& shared_output,
                                        cudaStream_t stream) {
    if (!geometry.has_shared() || shared_gate_up.qtype != QType::W8G32_F16S ||
        shared_down.qtype != QType::W8G32_F16S || shared_gate_up.qdata == nullptr ||
        shared_gate_up.scales == nullptr || shared_down.qdata == nullptr ||
        shared_down.scales == nullptr) {
        return false;
    }
#define SINFER_DISPATCH_W8_SHARED(Ns, Geom)                                                        \
    if (geometry == (Geom)) {                                                                      \
        Ns::launch_w8_shared_expert(x, shared_gate_up, shared_down, shared_activation,             \
                                    shared_output, stream);                                        \
        return true;                                                                               \
    }
    SINFER_DISPATCH_W8_SHARED(geometry_qwen36, kSparseMoeQwen36Geometry)
    SINFER_DISPATCH_W8_SHARED(geometry_qwen35_122b, kSparseMoeQwen35_122BGeometry)
    SINFER_DISPATCH_W8_SHARED(geometry_flash_next, kSparseMoeFlashNextGeometry)
    SINFER_DISPATCH_W8_SHARED(geometry_glm53, kSparseMoeGlm53Geometry)
#undef SINFER_DISPATCH_W8_SHARED
    return false;
}

namespace {

__global__ void __launch_bounds__(256) l2_preload_kernel(const uint4* __restrict__ base,
                                                         std::uint64_t vectors,
                                                         std::uint32_t* sink) {
    const std::uint64_t worker  = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::uint64_t workers = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
    std::uint32_t folded        = 0U;
    for (std::uint64_t v = worker; v < vectors; v += workers * 8ULL) {
        uint4 loaded[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const std::uint64_t i = v + static_cast<std::uint64_t>(u) * workers;
            loaded[u]             = i < vectors ? __ldcg(base + i) : make_uint4(0U, 0U, 0U, 0U);
        }
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            folded ^= loaded[u].x ^ loaded[u].y ^ loaded[u].z ^ loaded[u].w;
        }
    }
    if (sink != nullptr) { sink[worker] = folded; }
}

} // namespace

void l2_preload_launch(const void* data, std::size_t bytes, int blocks, cudaStream_t stream) {
    if (data == nullptr || bytes < 64U || blocks <= 0) { return; }
    const auto begin           = reinterpret_cast<std::uintptr_t>(data);
    const std::uintptr_t first = (begin + 15U) & ~std::uintptr_t{15U};
    const std::uintptr_t last  = (begin + bytes) & ~std::uintptr_t{15U};
    if (last <= first) { return; }
    const std::uint64_t vectors = static_cast<std::uint64_t>((last - first) / 16U);
    l2_preload_kernel<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(first), vectors, nullptr);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace sinfer::ops::detail
