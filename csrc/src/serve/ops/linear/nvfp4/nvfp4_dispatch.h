#pragma once

#include "core/tensor.h"
#include "api/ops/linear.h"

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

void nvfp4_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                    WorkspaceArena* workspace, cudaStream_t stream);

void nvfp4_direct_a16_dispatch(const Tensor& x, const Weight& weight, Tensor& out,
                               WorkspaceArena* workspace, cudaStream_t stream);

void nvfp4_linear_projections(const Tensor& x, std::span<const LinearProjection> projections,
                              WorkspaceArena* workspace, cudaStream_t stream);

[[nodiscard]] bool nvfp4_swiglu_down_admits(const Weight& down, std::int32_t tokens);

[[nodiscard]] bool nvfp4_head_uses_stateless_a16(const Weight& head, std::int32_t tokens) noexcept;

void nvfp4_swiglu_down(const Tensor& gate, const Tensor& up, const Weight& down, Tensor& out,
                       WorkspaceArena* workspace, cudaStream_t stream);

} // namespace sinfer::ops::detail
