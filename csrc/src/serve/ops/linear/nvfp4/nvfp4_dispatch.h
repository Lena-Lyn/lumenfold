#pragma once

#include "core/tensor.h"
#include "api/ops/linear.h"
#include "ops/linear/nvfp4/nvfp4_window_gemm.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace sinfer::ops::detail {

[[nodiscard]] std::size_t nvfp4_linear_workspace_capacity_bytes(std::int32_t output_rows,
                                                                std::int32_t input_rows,
                                                                LinearPolicy policy,
                                                                std::int32_t min_tokens,
                                                                std::int32_t max_tokens);

[[nodiscard]] int nvfp4_current_stream_slot() noexcept;

class ScopedNvfp4StreamSlot {
public:
    explicit ScopedNvfp4StreamSlot(int slot) noexcept;
    ~ScopedNvfp4StreamSlot() noexcept;
    ScopedNvfp4StreamSlot(const ScopedNvfp4StreamSlot&)            = delete;
    ScopedNvfp4StreamSlot& operator=(const ScopedNvfp4StreamSlot&) = delete;

private:
    int prev_ = 0;
};

void nvfp4_a16_direct_prewarm();
void nvfp4_a16_direct_prewarm_slot(int slot, cudaStream_t stream = nullptr);

void nvfp4_prewarm_fused_projections(std::span<const Weight> weights, cudaStream_t stream);

/// Looks up (or materializes when not capturing) the cached row-concatenated fused projection
/// weight in FusedProjPlane for 2..4 weights sharing K and input_scale_divisor; returns nullptr
/// if unavailable.
[[nodiscard]] const Weight* nvfp4_fused_projection_weight(std::span<const Weight> weights,
                                                          cudaStream_t stream);

void nvfp4_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                    WorkspaceArena* workspace, cudaStream_t stream);

void nvfp4_direct_a16_dispatch(const Tensor& x, const Weight& weight, Tensor& out,
                               WorkspaceArena* workspace, cudaStream_t stream);

void nvfp4_linear_projections(const Tensor& x, std::span<const LinearProjection> projections,
                              WorkspaceArena* workspace, cudaStream_t stream);

[[nodiscard]] bool nvfp4_swiglu_down_admits(const Weight& down, std::int32_t tokens);

[[nodiscard]] bool nvfp4_head_uses_stateless_a16(const Weight& head, std::int32_t tokens) noexcept;

[[nodiscard]] bool nvfp4_head_supports_side_overlap(const Weight& head,
                                                    std::int32_t cols) noexcept;

void nvfp4_swiglu_down(const Tensor& gate, const Tensor& up, const Weight& down, Tensor& out,
                       WorkspaceArena* workspace, cudaStream_t stream);

/// Launches only the TMA Split-K stage for a fused multi-projection weight (skipping
/// `nvfp4_window_reduce_ks_kernel`), returning deterministic FP32 partials `[ks, T, fused_weight.n]`
/// on the current stream slot (symmetric with `launch_nvfp4_window_gemm_partials`).
[[nodiscard]] Nvfp4WindowPartials
launch_nvfp4_window_fused_split_partials(const Tensor& x, const Weight& fused_weight,
                                         cudaStream_t stream);

/// Runtime toggle & admission for stateless single-pass A16 LM-head kernels (N <= 262144,
/// T in [2, 32], zero partials, optional fused logit_scale + softcap epilogue).
/// Default ON (disable with LUMENFOLD_NVFP4_WINDOW_HEAD=0).
[[nodiscard]] bool nvfp4_window_head_enabled() noexcept;
[[nodiscard]] std::int32_t nvfp4_window_head_max_t() noexcept;
[[nodiscard]] bool nvfp4_window_head_admits(const Weight& weight, std::int32_t tokens) noexcept;
void launch_nvfp4_window_head_logits(const Tensor& x, const Weight& weight, Tensor& out,
                                     float logit_scale, float logit_softcap, cudaStream_t stream);

} // namespace sinfer::ops::detail
