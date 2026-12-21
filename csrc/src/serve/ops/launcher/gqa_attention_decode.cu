// sinfer::ops - split-KV GQA small-T launcher and unified route dispatcher.
//
// The launcher template itself lives in gqa_attention_decode_launch.cuh and is
// instantiated one geometry per translation unit (gqa_attention_decode_*.cu).
// The `extern template` declarations below keep this file from instantiating them
// a second time, which is what made it the build's critical path. They are
// generated from the geometry registry, so a shape registered without its
// translation unit fails at link rather than silently landing on another shape.
#include "ops/launcher/gqa_attention_decode_launch.cuh"
#include "ops/launcher/gqa_attention_packed.h"

#include <atomic>

namespace sinfer::ops::detail {

#define SINFER_GQA_EXTERN_DECODE(Name)                                                             \
    extern template void gqa_attention_small_t_launch_for<Name, GqaAppendInput>(                   \
        const Tensor&, GqaAppendInput, const Tensor&, float, PagedKVBatchLayerView,                \
        const GqaSmallTInvocation&, GqaExecutionEnvelope, Tensor&, Tensor&, Tensor&, Tensor&,      \
        cudaStream_t);                                                                             \
    extern template void gqa_attention_small_t_launch_for<Name, GqaCachedInput>(                   \
        const Tensor&, GqaCachedInput, const Tensor&, float, PagedKVBatchLayerView,                \
        const GqaSmallTInvocation&, GqaExecutionEnvelope, Tensor&, Tensor&, Tensor&, Tensor&,      \
        cudaStream_t);
SINFER_GQA_FOR_EACH_GEOMETRY(SINFER_GQA_EXTERN_DECODE)
#undef SINFER_GQA_EXTERN_DECODE

bool gqa_attention_uses_small_t(std::int32_t tokens) { return tokens >= 1 && tokens <= 6; }

namespace {
// Bit 0: 256-wide heads, bit 1: 512-wide; -1 until the environment is read.
std::atomic<int> g_resident_query{-1};
} // namespace

bool gqa_resident_query_enabled(std::int32_t head_dim) {
    int widths = g_resident_query.load(std::memory_order_relaxed);
    if (widths < 0) {
        const char* raw         = std::getenv("LUMENFOLD_GQA_RESIDENT_Q");
        const std::string value = raw == nullptr ? "1" : raw;
        widths = value == "0" ? 0 : value == "256" ? 1 : value == "512" ? 2 : value == "128" ? 4 : 7;
        g_resident_query.store(widths, std::memory_order_relaxed);
    }
    return (head_dim == 256 && (widths & 1) != 0) || (head_dim == 512 && (widths & 2) != 0) ||
           (head_dim == 128 && (widths & 4) != 0);
}

void set_gqa_resident_query_enabled(bool enabled) {
    g_resident_query.store(enabled ? 7 : 0, std::memory_order_relaxed);
}

std::int32_t gqa_attention_small_t_max_width(std::int32_t q_heads, std::int32_t kv_heads) {
    if (q_heads <= 0 || kv_heads <= 0 || q_heads % kv_heads != 0) {
        throw std::invalid_argument("gqa_attention small-T width: unsupported head geometry");
    }
    const std::int32_t group = q_heads / kv_heads;
    const std::int32_t rows  = 64 / group;
    return rows < 6 ? rows : 6;
}

std::int32_t gqa_attention_split_capacity(std::int32_t head_dim, std::int32_t q_heads,
                                          std::int32_t kv_heads, std::int32_t tokens,
                                          DType cache_dtype, GqaExecutionEnvelope envelope) {
    if (tokens < 1 || (tokens > 6 && (cache_dtype == DType::I8 ||
        (tokens > 16 && tokens != 32))) ||
        (cache_dtype != DType::BF16 && cache_dtype != DType::I8 &&
         cache_dtype != DType::FP8_E4M3FN && cache_dtype != DType::NVFP4) ||
        envelope.min_visible_keys == 0 || envelope.min_visible_keys > envelope.max_visible_keys) {
        throw std::invalid_argument("gqa_attention split capacity: invalid profile");
    }
    // Sizes the split buffers the launcher writes, so it has to resolve the same
    // geometry the launcher will: the split count follows DecodeSplitScale, and
    // two shapes sharing a query count need not share it.
    std::int32_t cap = gqa_dispatch_geometry(head_dim, q_heads, kv_heads, [&]<typename Geometry>() {
        return gqa_small_t_launch_capacity<Geometry>(envelope, tokens, cache_dtype);
    });
    if (tokens == 1 && head_dim == 128 && q_heads == 32 && kv_heads == 2 &&
        (cache_dtype == DType::FP8_E4M3FN || cache_dtype == DType::NVFP4)) {
        const std::uint32_t span = envelope.sliding_window > 0
            ? std::min(envelope.max_visible_keys, static_cast<std::uint32_t>(envelope.sliding_window))
            : envelope.max_visible_keys;
        const std::int32_t wph_cap = std::min<std::int32_t>(
            32, std::max<std::int32_t>(1, div_up(static_cast<std::int32_t>(span), 32)));
        cap = std::max(cap, wph_cap);
    }
    return cap;
}

void gqa_attention_small_t_launch(const Tensor& q, const Tensor& k, const Tensor& v,
                                  const Tensor& pos, const Tensor& valid_columns,
                                  const Tensor& table_rows, float scale,
                                  PagedKVBatchLayerView cache, GqaExecutionEnvelope envelope,
                                  std::int32_t column_begin, std::int32_t width,
                                  Tensor& partial_acc, Tensor& partial_m, Tensor& partial_l,
                                  Tensor& out, cudaStream_t stream, GqaBlockMask selection,
                                  const Tensor* gate, bool* gate_fused) {
    if (width == 1 && column_begin == 0 && valid_columns.data == nullptr &&
        selection.words == nullptr && try_gqa_wph_d128_g16_launch(
            q, &k, &v, pos, table_rows, scale, cache, envelope, partial_acc, partial_m,
            partial_l, out, stream)) {
        return;
    }
    if (width >= 9 && width <= 16 && q.ne[0] == 128 && q.ne[1] == 32 && cache.num_kv_heads == 2 &&
        selection.words == nullptr &&
        try_gqa_d128_g16_w16_launch(
            q, &k, &v, pos, valid_columns.data == nullptr ? nullptr : &valid_columns, &table_rows,
            nullptr, scale, cache, envelope, q.ne[2], column_begin, width, q.ne[3], partial_acc,
            partial_m, partial_l, out, stream, selection, gate, gate_fused)) {
        return;
    }
    if (width >= 5 && width <= 8 && q.ne[0] == 128 && q.ne[1] == 32 && cache.num_kv_heads == 2 &&
        selection.words == nullptr &&
        try_gqa_d128_g16_w8_launch(
            q, &k, &v, pos, valid_columns.data == nullptr ? nullptr : &valid_columns, &table_rows,
            nullptr, scale, cache, envelope, q.ne[2], column_begin, width, q.ne[3], partial_acc,
            partial_m, partial_l, out, stream, selection, gate, gate_fused)) {
        return;
    }
    const GqaAppendInput input{static_cast<const __nv_bfloat16*>(k.data),
                               static_cast<const __nv_bfloat16*>(v.data)};
    const GqaSmallTInvocation invocation{
        .valid_columns = valid_columns.data == nullptr ? nullptr : &valid_columns,
        .table_rows    = &table_rows,
        .selection     = selection,
        .full_width    = q.ne[2],
        .column_begin  = column_begin,
        .width         = width,
        .batch_size    = q.ne[3],
        .sliding_window = envelope.sliding_window,
        .gate          = gate,
    };
    gqa_dispatch_geometry(q.ne[0], q.ne[1], cache.num_kv_heads, [&]<typename Geometry>() {
        gqa_attention_small_t_launch_for<Geometry>(q, input, pos, scale, cache, invocation,
                                                   envelope, partial_acc, partial_m, partial_l,
                                                   out, stream);
    });
    if (gate_fused != nullptr && gate != nullptr) { *gate_fused = true; }
}

/// The small-T route over a populated cache, across a batch of sequences.
///
/// `gqa_attention_cached_small_t_launch` below serves one sequence by wrapping its view in a
/// single-row batch; this is the form a decode round of several sequences needs, and it is the
/// append launcher with the cached input mode in place of the key/value pointers.
void gqa_attention_cached_batch_small_t_launch(const Tensor& q, const Tensor& pos,
                                               const Tensor& valid_columns,
                                               const Tensor& table_rows, float scale,
                                               PagedKVBatchLayerView cache,
                                               GqaExecutionEnvelope envelope,
                                               std::int32_t column_begin, std::int32_t width,
                                               Tensor& partial_acc, Tensor& partial_m,
                                               Tensor& partial_l, Tensor& out,
                                               cudaStream_t stream, GqaBlockMask selection,
                                               const Tensor* gate, bool* gate_fused) {
    if (width == 1 && column_begin == 0 && valid_columns.data == nullptr &&
        selection.words == nullptr && try_gqa_wph_d128_g16_launch(
            q, nullptr, nullptr, pos, table_rows, scale, cache, envelope, partial_acc, partial_m,
            partial_l, out, stream)) {
        return;
    }
    if (width >= 9 && width <= 16 && q.ne[0] == 128 && q.ne[1] == 32 && cache.num_kv_heads == 2 &&
        selection.words == nullptr &&
        try_gqa_d128_g16_w16_launch(
            q, nullptr, nullptr, pos, valid_columns.data == nullptr ? nullptr : &valid_columns,
            &table_rows, nullptr, scale, cache, envelope, q.ne[2], column_begin, width, q.ne[3],
            partial_acc, partial_m, partial_l, out, stream, selection, gate, gate_fused)) {
        return;
    }
    if (width >= 5 && width <= 8 && q.ne[0] == 128 && q.ne[1] == 32 && cache.num_kv_heads == 2 &&
        selection.words == nullptr &&
        try_gqa_d128_g16_w8_launch(
            q, nullptr, nullptr, pos, valid_columns.data == nullptr ? nullptr : &valid_columns,
            &table_rows, nullptr, scale, cache, envelope, q.ne[2], column_begin, width, q.ne[3],
            partial_acc, partial_m, partial_l, out, stream, selection, gate, gate_fused)) {
        return;
    }
    const GqaCachedInput input{};
    const GqaSmallTInvocation invocation{
        .valid_columns = valid_columns.data == nullptr ? nullptr : &valid_columns,
        .table_rows    = &table_rows,
        .selection     = selection,
        .full_width    = q.ne[2],
        .column_begin  = column_begin,
        .width         = width,
        .batch_size    = q.ne[3],
        .sliding_window = envelope.sliding_window,
        .gate          = gate,
    };
    gqa_dispatch_geometry(q.ne[0], q.ne[1], cache.num_kv_heads, [&]<typename Geometry>() {
        gqa_attention_small_t_launch_for<Geometry>(q, input, pos, scale, cache, invocation,
                                                   envelope, partial_acc, partial_m, partial_l,
                                                   out, stream);
    });
    if (gate_fused != nullptr && gate != nullptr) { *gate_fused = true; }
}

/// Prompt tiles of several sequences in one launch over a populated cache (#14's packed rounds):
/// lane i covers `width` query columns of q, pos and out from lane_columns[i], reads table row
/// table_rows[i], and valid_columns[i] of its columns are real.
void gqa_attention_cached_lanes_small_t_launch(const Tensor& q, const Tensor& pos,
                                               const Tensor& valid_columns,
                                               const Tensor& table_rows,
                                               const Tensor& lane_columns, float scale,
                                               PagedKVBatchLayerView cache,
                                               GqaExecutionEnvelope envelope, std::int32_t width,
                                               Tensor& partial_acc, Tensor& partial_m,
                                               Tensor& partial_l, Tensor& out,
                                               cudaStream_t stream) {
    if (width >= 9 && width <= 16 && q.ne[0] == 128 && q.ne[1] == 32 && cache.num_kv_heads == 2 &&
        try_gqa_d128_g16_w16_launch(
            q, nullptr, nullptr, pos, &valid_columns, &table_rows, &lane_columns, scale, cache,
            envelope, width, 0, width, lane_columns.ne[0], partial_acc, partial_m, partial_l, out,
            stream, {}, nullptr, nullptr)) {
        return;
    }
    if (width >= 5 && width <= 8 && q.ne[0] == 128 && q.ne[1] == 32 && cache.num_kv_heads == 2 &&
        try_gqa_d128_g16_w8_launch(
            q, nullptr, nullptr, pos, &valid_columns, &table_rows, &lane_columns, scale, cache,
            envelope, width, 0, width, lane_columns.ne[0], partial_acc, partial_m, partial_l, out,
            stream, {}, nullptr, nullptr)) {
        return;
    }
    const GqaCachedInput input{};
    const GqaSmallTInvocation invocation{
        .valid_columns  = &valid_columns,
        .table_rows     = &table_rows,
        .selection      = {},
        .full_width     = width,
        .column_begin   = 0,
        .width          = width,
        .batch_size     = lane_columns.ne[0],
        .sliding_window = envelope.sliding_window,
        .lane_columns   = &lane_columns,
    };
    gqa_dispatch_geometry(q.ne[0], q.ne[1], cache.num_kv_heads, [&]<typename Geometry>() {
        gqa_attention_small_t_launch_for<Geometry>(q, input, pos, scale, cache, invocation,
                                                   envelope, partial_acc, partial_m, partial_l,
                                                   out, stream);
    });
}

void gqa_attention_cached_small_t_launch(const Tensor& q, const Tensor& pos, float scale,
                                         const PagedKVLayerView& cache,
                                         GqaExecutionEnvelope envelope, Tensor& partial_acc,
                                         Tensor& partial_m, Tensor& partial_l, Tensor& out,
                                         cudaStream_t stream, GqaBlockMask selection,
                                         const Tensor* gate, bool* gate_fused) {
    const GqaCachedInput input{};
    const GqaSmallTInvocation invocation{
        .valid_columns = nullptr,
        .table_rows    = nullptr,
        .selection     = selection,
        .full_width    = q.ne[2],
        .column_begin  = 0,
        .width         = q.ne[2],
        .batch_size    = 1,
        .sliding_window = envelope.sliding_window,
        .gate          = gate,
    };
    const PagedKVBatchLayerView batch_cache = single_row_batch_view(cache);
    if (q.ne[2] >= 9 && q.ne[2] <= 16 && q.ne[0] == 128 && q.ne[1] == 32 &&
        batch_cache.num_kv_heads == 2 && selection.words == nullptr &&
        try_gqa_d128_g16_w16_launch(
            q, nullptr, nullptr, pos, nullptr, nullptr, nullptr, scale, batch_cache, envelope,
            q.ne[2], 0, q.ne[2], 1, partial_acc, partial_m, partial_l, out, stream, selection, gate,
            gate_fused)) {
        return;
    }
    if (q.ne[2] >= 5 && q.ne[2] <= 8 && q.ne[0] == 128 && q.ne[1] == 32 &&
        batch_cache.num_kv_heads == 2 && selection.words == nullptr &&
        try_gqa_d128_g16_w8_launch(
            q, nullptr, nullptr, pos, nullptr, nullptr, nullptr, scale, batch_cache, envelope,
            q.ne[2], 0, q.ne[2], 1, partial_acc, partial_m, partial_l, out, stream, selection, gate,
            gate_fused)) {
        return;
    }
    gqa_dispatch_geometry(q.ne[0], q.ne[1], batch_cache.num_kv_heads, [&]<typename Geometry>() {
        gqa_attention_small_t_launch_for<Geometry>(q, input, pos, scale, batch_cache, invocation,
                                                   envelope, partial_acc, partial_m, partial_l,
                                                   out, stream);
    });
    if (gate_fused != nullptr && gate != nullptr) { *gate_fused = true; }
}

} // namespace sinfer::ops::detail
