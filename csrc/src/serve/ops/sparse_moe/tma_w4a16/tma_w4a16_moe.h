#pragma once

// SM120 persistent warp-specialized W4A16 Tensor Core NVFP4 Sparse MoE (T=1..256 and W4A16 slices)
// plus concurrent W8G32 shared-expert execution helpers.
//
// Attribution:
//   - Persistent warp-specialized cp.async + mbarrier pipeline schedule adapted from NInfer
//     (tma.cuh, Apache-2.0) and Basalt (jesdga95/basalt, src/kernels/cuda/expert_tma.cuh, MIT).
//   - Warp-ballot/match expert grouping (`moe_plan`) and PTX cvt.rn.f16x2.{e2m1x2,e4m3x2} +
//     SwiGLU-paired m16n8k16 fragment layout adapted from Basalt (MIT) for Lumenfold's native
//     unpermuted `.sinfer` NVFP4 (`BlockScaleK16M128x4`, `[up; gate]`) layout.

#include "api/ops/sparse_moe.h"
#include "core/arena.h"
#include "core/tensor.h"
#include "ops/sparse_moe/shared.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace sinfer::ops::detail {

/// Maximum token slice processed per W4A16 invocation (larger W4A16 rounds run in slices).
inline constexpr std::int32_t kSparseMoeTmaW4A16SliceMax = 256;

/// Non-owning handle for joining an in-flight side-stream shared-expert completion event onto the
/// main execution stream immediately before the final combine/down consumer reads `shared_output`.
struct SparseMoeSharedJoin {
    cudaEvent_t event = nullptr;
    bool* waited      = nullptr;

    void wait_on(cudaStream_t stream) const;
};

/// Returns true when the SM120 W4A16 Tensor Core MoE supports the given geometry and routed pair.
[[nodiscard]] bool sparse_moe_tma_w4a16_supported(const SparseMoeGeometry& geometry,
                                                  QType routed_gate_up,
                                                  QType routed_down) noexcept;

/// Workspace bytes required by `sparse_moe_tma_w4a16_launch` for up to `max_tokens`.
/// Guaranteed monotonically non-decreasing in `max_tokens`.
[[nodiscard]] std::size_t sparse_moe_tma_w4a16_workspace_bytes(const SparseMoeGeometry& geometry,
                                                                 std::int32_t max_tokens);

/// Launches the SM120 persistent warp-specialized W4A16 NVFP4 MoE for `T >= 1` (`x.ne[1]`).
void sparse_moe_tma_w4a16_launch(const SparseMoeGeometry& geometry, const Tensor& x,
                                 const Tensor& router_x, const PreparedSparseMoeWeights& weights,
                                 Tensor& destination, WorkspaceArena& workspace,
                                 cudaStream_t stream, const SparseMoeRoundHook* hook = nullptr,
                                 SparseMoeEpilogue epilogue = SparseMoeEpilogue::AddResidual,
                                 const SparseMoeSharedJoin* shared_join = nullptr);

/// Launches optimized W8G32_F16S shared-expert GateUp (`[gate; up]`, supporting `swiglu_limit`
/// and `GeluTanh`) and Down projection directly into `shared_output` on `stream` (typically the
/// concurrent side stream), covering every geometry with a shared expert without touching
/// single-stream scratch buffers.
[[nodiscard]] bool sparse_moe_launch_w8_shared_expert(const SparseMoeGeometry& geometry,
                                                       const Tensor& x,
                                                       const Weight& shared_gate_up,
                                                       const Weight& shared_down,
                                                       Tensor& shared_activation,
                                                       Tensor& shared_output, cudaStream_t stream);

} // namespace sinfer::ops::detail
