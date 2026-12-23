#pragma once

#include "api/ops/hyper_connection.h"
#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace sinfer::ops::detail {

/// Master toggle for FP8 HyperConnection fused stream mix & A8 Tensor Core prefill
/// (`LUMENFOLD_HC_FP8=1` default ON; `=0` disables fast path).
[[nodiscard]] bool hc_fp8_enabled() noexcept;

/// Pre-warms persistent sync state and opt-in shared memory attributes outside graph capture.
void prewarm_hc_fp8_device();

/// Returns minimum workspace capacity in bytes required for FP8 HyperConnection mixing across
/// `[min_tokens, max_tokens]` (covers both T<=16 fused decode and T>16 A8 prefill).
[[nodiscard]] std::size_t hc_fp8_mix_workspace_capacity_bytes(std::int32_t streams,
                                                              std::int32_t hidden,
                                                              std::int32_t low_rank,
                                                              std::int32_t min_tokens,
                                                              std::int32_t max_tokens);

/// Launches the FP8 HyperConnection mixer (`T=1..16` single fused kernel, `T>16` FP8 A8 Tensor
/// Core down+up pipeline). Returns false when weights/alignment/toggle do not admit the fast path.
bool try_launch_hc_fp8_mix(
    const __nv_bfloat16* combine_block_output, const float* combine_extra,
    const float* combine_inject, const Tensor& residual, __nv_bfloat16* residual_out,
    const HyperConnectionWeights& weights, std::int32_t streams, std::int32_t hidden,
    std::int32_t low_rank, std::int32_t tokens, float eps, Tensor& mixed, Tensor* inject,
    WorkspaceArena& workspace, cudaStream_t stream);

} // namespace sinfer::ops::detail
