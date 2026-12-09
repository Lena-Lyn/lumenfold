#pragma once

// lumenfold vendor patch (PATCHES.md #17): W8A8-int IMMA dispatchers
// (split2/split4/residual direct-write forms; workspace = act-quant only).

#include "core/arena.h"
#include "core/tensor.h"
#include "ops/linear/w8a8/w8a8_act_quant.h"

#include <cstddef>
#include <cstdint>

namespace sinfer::ops::detail {

// Token threshold where direct W8A8/W8FP8 store takes over standalone W8 linear
// under AllowA8 when caller workspace is available.
inline constexpr std::int32_t kW8A8LinearMinTokens = 32;

[[nodiscard]] constexpr bool w8a8_gemm_store_admits(std::int32_t n, std::int32_t k,
                                                    std::int32_t tokens) noexcept {
    return tokens >= kW8A8LinearMinTokens && n > 0 && k > 0 && (n % 64) == 0 && (k % 64) == 0;
}

[[nodiscard]] std::size_t w8a8_gemm_store_workspace_capacity_bytes(
    std::int32_t output_rows, std::int32_t input_rows, std::int32_t max_tokens) noexcept;

// Direct column-major [n, T] store into `out`. Returns false when layout,
// alignment, or derived plane preconditions are not met (caller falls back).
bool w8a8_gemm_store(const Tensor& x, const Weight& weight, Tensor& out,
                     WorkspaceArena& workspace, cudaStream_t stream);

void w8a8_gemm_split2(const Tensor& x, const Weight& weight, Tensor& first, Tensor& second,
                      WorkspaceArena& workspace, cudaStream_t stream);

void w8a8_gemm_split4(const Tensor& x, const Weight& weight, Tensor& query, Tensor& key,
                      Tensor& gate, Tensor& value, WorkspaceArena& workspace, cudaStream_t stream);

void w8a8_gemm_residual(const Tensor& x, const Weight& weight, Tensor& residual_out,
                        WorkspaceArena& workspace, cudaStream_t stream);

} // namespace sinfer::ops::detail
