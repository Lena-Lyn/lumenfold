#pragma once

#include "api/ops/gqa_attention.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <span>

namespace sinfer::ops::detail {

struct GqaPackedSegmentDevice {
    std::int32_t column    = 0;
    std::int32_t width     = 0;
    std::int32_t table_row = 0;
};

[[nodiscard]] bool gqa_attention_prompt_packed_fp8_launch(
    const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& positions,
    std::span<const GqaPackedSegmentDevice> segments, std::int32_t max_width, float scale,
    PagedKVBatchLayerView cache, std::int32_t sliding_window, WorkspaceArena& workspace,
    Tensor& out, cudaStream_t stream);

[[nodiscard]] bool try_gqa_wph_d128_g16_launch(
    const Tensor& q, const Tensor* k_new, const Tensor* v_new, const Tensor& pos,
    const Tensor& table_rows, float scale, PagedKVBatchLayerView cache,
    GqaExecutionEnvelope envelope, Tensor& partial_acc, Tensor& partial_m, Tensor& partial_l,
    Tensor& out, cudaStream_t stream);

} // namespace sinfer::ops::detail
