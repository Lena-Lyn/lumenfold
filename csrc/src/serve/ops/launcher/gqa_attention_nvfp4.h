#pragma once

// Launchers for an NVFP4 KV cache. Append always quantizes BF16 K and V into group-16
// E2M1 + E4M3 here. Decode of head dim 256, 16 query heads and 2 KV heads reads those
// pages from the tuned split-KV schedule; every other shape still dequantizes here.
// The indexer plane is not read or written.

#include "api/ops/gqa_attention.h"
#include "core/paged_kv_cache.h"
#include "core/tensor.h"

#include <cuda_runtime_api.h>

namespace sinfer::ops::detail {

void gqa_nvfp4_append(const Tensor& k, const Tensor& v, const Tensor& positions,
                      const Tensor& valid_columns, const Tensor& kv_table_rows,
                      const PagedKVBatchLayerView& cache, cudaStream_t stream);

void gqa_nvfp4_attend(const Tensor& q, const Tensor& positions, const Tensor& valid_columns,
                      const Tensor& kv_table_rows, float scale, const PagedKVBatchLayerView& cache,
                      GqaExecutionEnvelope envelope, GqaBlockMask selection, Tensor& out,
                      cudaStream_t stream);

} // namespace sinfer::ops::detail
