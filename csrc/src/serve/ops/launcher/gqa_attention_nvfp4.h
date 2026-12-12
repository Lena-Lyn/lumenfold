#pragma once

// Launchers for an NVFP4 KV cache. Append always quantizes BF16 K and V into group-16
// E2M1 + E4M3 here. Decode of head dim 256, 16 query heads and 2 KV heads reads those
// pages from the tuned split-KV schedule; every other shape still dequantizes here.
// The indexer plane is not read or written.

#include "api/ops/gqa_attention.h"
#include "core/arena.h"
#include "core/paged_kv_cache.h"
#include "core/tensor.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace sinfer::ops::detail {

void gqa_nvfp4_append(const Tensor& k, const Tensor& v, const Tensor& positions,
                      const Tensor& valid_columns, const Tensor& kv_table_rows,
                      const PagedKVBatchLayerView& cache, cudaStream_t stream);

void gqa_nvfp4_attend(const Tensor& q, const Tensor& positions, const Tensor& valid_columns,
                      const Tensor& kv_table_rows, float scale, const PagedKVBatchLayerView& cache,
                      GqaExecutionEnvelope envelope, GqaBlockMask selection, Tensor& out,
                      cudaStream_t stream);

[[nodiscard]] bool gqa_nvfp4_compact_small_t_supported(std::int32_t head_dim,
                                                       std::int32_t q_heads,
                                                       std::int32_t kv_heads,
                                                       std::int32_t width,
                                                       const GqaBlockMask& selection);

[[nodiscard]] std::size_t gqa_nvfp4_compact_small_t_workspace_bytes(
    std::int32_t head_dim, std::int32_t q_heads, std::int32_t kv_heads,
    std::int32_t batch_size, std::int32_t min_width, std::int32_t max_width,
    GqaExecutionEnvelope envelope);

void gqa_nvfp4_compact_small_t(const Tensor& q, const Tensor& positions,
                               const Tensor& valid_columns, const Tensor& kv_table_rows,
                               float scale, const PagedKVBatchLayerView& cache,
                               GqaExecutionEnvelope envelope, const GqaBlockMask& selection,
                               WorkspaceArena& workspace, Tensor& out, cudaStream_t stream);

} // namespace sinfer::ops::detail
