#pragma once

// SM120 persistent 2D-TMA W4A4 NVFP4 prefill MoE for H=2048, I=512, E=256, K=8.
//
// Attribution:
//   - Persistent TMA gather4/coalesced grouped schedule adapted from NInfer
//     (ops/moe/kernels/cuda/block_scaled/nvfp4/tma.cuh & rtx5090/h2048_tma.cu, Apache-2.0)
//     for Lumenfold's native [up; gate] BlockScaleK16M128x4 NVFP4 weights and dynamic 1x input
//     quantization.

#include "api/ops/sparse_moe.h"
#include "core/arena.h"
#include "core/tensor.h"
#include "ops/sparse_moe/shared.h"
#include "ops/sparse_moe/tma_w4a16/tma_w4a16_moe.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace sinfer::ops::detail::nvfp4_tma_prefill_moe {

/// Maximum tokens per internal prefill MoE slice.
inline constexpr std::int32_t kMaxSliceTokens = 4096;

/// Returns true when the SM120 TMA-W4A4 prefill MoE runner is enabled (`LUMENFOLD_SM120_TMA_PREFILL_MOE!=0`)
/// and the active device has Blackwell FP4 tensor cores.
[[nodiscard]] bool available() noexcept;

/// Returns true when SM120 TMA-W4A4 prefill MoE supports the given geometry, routed formats, and routing mode.
[[nodiscard]] bool supports(const SparseMoeGeometry& geometry, QType routed_gate_up,
                            QType routed_down, bool width_invariant) noexcept;

/// Workspace capacity in bytes required for `launch` up to `max_tokens`.
[[nodiscard]] std::size_t workspace_bytes(const SparseMoeGeometry& geometry,
                                          std::int32_t max_tokens);

/// Executes router MMA, 1x activation quantization, FC1 (TMA gather4 + SwiGLU + NVFP4 re-quant),
/// FC2 (TMA + coalesced lock-free BF16 per-assignment writes), and deterministic top-k ordered
/// FP32 combine into `destination`.
void launch(const SparseMoeGeometry& geometry, const Tensor& x, const Tensor& router_x,
            const PreparedSparseMoeWeights& weights, Tensor& destination, WorkspaceArena& workspace,
            cudaStream_t stream, const SparseMoeRoundHook* hook = nullptr,
            SparseMoeEpilogue epilogue = SparseMoeEpilogue::AddResidual,
            const SparseMoeSharedJoin* shared_join = nullptr);

} // namespace sinfer::ops::detail::nvfp4_tma_prefill_moe
