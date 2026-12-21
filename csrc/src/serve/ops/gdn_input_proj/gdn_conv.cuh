#pragma once

#include "ops/common/math.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace sinfer::ops::detail {

struct SnapshotHistoryPublish {
    __nv_bfloat16* state_write;
    const std::int32_t* snapshot_base_slots;
    std::int32_t channels;
    std::int64_t slot_stride = 0;

    __device__ __forceinline__ void publish(std::int32_t token, std::int32_t batch,
                                            std::int32_t row, float s1, float s2, float p) const {
        const std::int64_t stride =
            slot_stride > 0 ? slot_stride : static_cast<std::int64_t>(channels) * 3;
        const std::int64_t base =
            static_cast<std::int64_t>(snapshot_base_slots[batch] + token) * stride;
        state_write[base + row]                  = __float2bfloat16_rn(s1);
        state_write[base + channels + row]       = __float2bfloat16_rn(s2);
        state_write[base + 2LL * channels + row] = __float2bfloat16_rn(p);
    }
};

struct RecordColumnPublish {
    __nv_bfloat16* record;
    std::int32_t channels;
    std::int32_t width;
    std::int64_t batch_stride_elems = 0;

    __device__ __forceinline__ void publish(std::int32_t token, std::int32_t batch,
                                            std::int32_t row, float, float, float p) const {
        const std::int64_t base =
            batch_stride_elems > 0
                ? static_cast<std::int64_t>(batch) * batch_stride_elems +
                      static_cast<std::int64_t>(token) * channels
                : (static_cast<std::int64_t>(batch) * width + token) * channels;
        record[base + row] = __float2bfloat16_rn(p);
    }
};

struct NoHistoryPublish {
    __device__ __forceinline__ void publish(std::int32_t, std::int32_t, std::int32_t, float, float,
                                            float) const {}
};

// Match the BF16 projections used by prefill and retained across rounds. Without this
// rounding boundary, live rounds convolve different values than later rounds restore
// from their saved history.
template <class Publish>
struct GdnConvEpilogue {
    const __nv_bfloat16* conv_weight;
    const __nv_bfloat16* state_read;
    const std::int32_t* initial_slots;
    const std::int32_t* valid_columns;
    __nv_bfloat16* query;
    __nv_bfloat16* key;
    __nv_bfloat16* value;
    std::int32_t channels;
    std::int32_t query_rows;
    std::int32_t key_rows;
    std::int32_t value_rows;
    std::int32_t global_row_offset;
    std::int32_t width;
    std::int32_t batch_row;
    Publish publish;
    std::int64_t slot_stride = 0;
    std::int32_t batch_count = 1;

    template <int Tokens>
    __device__ __forceinline__ void store(std::int32_t local_row,
                                          const float (&projected)[Tokens]) const {
        static_assert(Tokens >= 1);
        const std::int32_t row  = global_row_offset + local_row;
        const std::int64_t stride =
            slot_stride > 0 ? slot_stride : static_cast<std::int64_t>(channels) * 3;
        const float w0 = __bfloat162float(conv_weight[row]);
        const float w1 = __bfloat162float(conv_weight[channels + row]);
        const float w2 = __bfloat162float(conv_weight[2LL * channels + row]);
        const float w3 = __bfloat162float(conv_weight[3LL * channels + row]);

        const auto store_split = [&](std::int64_t column, __nv_bfloat16 val) {
            if (row < query_rows) {
                query[column * query_rows + row] = val;
            } else if (row < query_rows + key_rows) {
                key[column * key_rows + row - query_rows] = val;
            } else {
                value[column * value_rows + row - query_rows - key_rows] = val;
            }
        };

        if (batch_count <= 1) {
            const std::int64_t initial_base =
                static_cast<std::int64_t>(initial_slots[batch_row]) * stride;
            std::int32_t valid = valid_columns == nullptr ? Tokens : valid_columns[batch_row];
            valid              = valid < 0 ? 0 : (valid > Tokens ? Tokens : valid);

            float s0 = __bfloat162float(state_read[initial_base + row]);
            float s1 = __bfloat162float(state_read[initial_base + channels + row]);
            float s2 = __bfloat162float(state_read[initial_base + 2LL * channels + row]);

#pragma unroll
            for (int token = 0; token < Tokens; ++token) {
                const std::int64_t column = static_cast<std::int64_t>(batch_row) * width + token;
                if (token >= valid) {
                    store_split(column, __float2bfloat16_rn(0.0F));
                    continue;
                }

                const float p = __bfloat162float(__float2bfloat16_rn(projected[token]));
                float conv                 = fmaf(w0, s0, 0.0F);
                conv                       = fmaf(w1, s1, conv);
                conv                       = fmaf(w2, s2, conv);
                conv                       = fmaf(w3, p, conv);
                const __nv_bfloat16 output = __float2bfloat16_rn(silu(conv));
                store_split(column, output);

                publish.publish(token, batch_row, row, s1, s2, p);
                s0 = s1;
                s1 = s2;
                s2 = p;
            }
            return;
        }

        // Packed multi-batch single-pass epilogue (`batch_count * width == Tokens`):
        // compile-time unrolled `flat` keeps `projected[flat]` 100% in registers (zero spills).
        std::int32_t cur_b = 0;
        std::int32_t tok   = 0;
        std::int32_t valid = 0;
        float s0 = 0.0F, s1 = 0.0F, s2 = 0.0F;
#pragma unroll
        for (int flat = 0; flat < Tokens; ++flat) {
            const std::int32_t cur_batch = batch_row + cur_b;
            if (tok == 0) {
                const std::int64_t initial_base =
                    static_cast<std::int64_t>(initial_slots[cur_batch]) * stride;
                valid = valid_columns == nullptr ? width : valid_columns[cur_batch];
                valid = valid < 0 ? 0 : (valid > width ? width : valid);
                s0    = __bfloat162float(state_read[initial_base + row]);
                s1    = __bfloat162float(state_read[initial_base + channels + row]);
                s2    = __bfloat162float(state_read[initial_base + 2LL * channels + row]);
            }
            const std::int64_t column = static_cast<std::int64_t>(cur_batch) * width + tok;
            if (tok >= valid) {
                store_split(column, __float2bfloat16_rn(0.0F));
            } else {
                const float p = __bfloat162float(__float2bfloat16_rn(projected[flat]));
                float conv                 = fmaf(w0, s0, 0.0F);
                conv                       = fmaf(w1, s1, conv);
                conv                       = fmaf(w2, s2, conv);
                conv                       = fmaf(w3, p, conv);
                const __nv_bfloat16 output = __float2bfloat16_rn(silu(conv));
                store_split(column, output);

                publish.publish(tok, cur_batch, row, s1, s2, p);
                s0 = s1;
                s1 = s2;
                s2 = p;
            }
            ++tok;
            if (tok == width) {
                tok = 0;
                ++cur_b;
            }
        }
    }
};

} // namespace sinfer::ops::detail
