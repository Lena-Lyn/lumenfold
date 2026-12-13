#include "core/limits.h"
#include "api/ops/swa.h"

#include "core/layout.h"
#include "ops/launcher/swa.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace sinfer::ops {
namespace {

constexpr std::int32_t kHeadDim   = 128;
constexpr std::int32_t kMaxQHeads = 32;
constexpr std::int32_t kWindow    = 4096;
constexpr float kExpectedScale    = 0.08838834764831844055f;

bool is_supported_head_geometry(std::int32_t q_heads, std::int32_t kv_heads) {
    return (q_heads == 32 && kv_heads == 8) || (q_heads == 16 && kv_heads == 2);
}

void require_shape(const Tensor& tensor, std::int32_t n0, std::int32_t n1, std::int32_t n2,
                   std::int32_t n3, const char* op, const char* name) {
    if (tensor.ne[0] != n0 || tensor.ne[1] != n1 || tensor.ne[2] != n2 || tensor.ne[3] != n3) {
        throw std::invalid_argument(std::string(op) + ": invalid shape for " + name);
    }
}

void require_contiguous_nonnull(const Tensor& tensor, const char* op, const char* name) {
    if (!tensor.is_contiguous()) {
        throw std::invalid_argument(std::string(op) + ": " + name + " must be contiguous");
    }
    if (tensor.data == nullptr) {
        throw std::invalid_argument(std::string(op) + ": " + name + " data must be non-null");
    }
}

void require_slot_major_nonnull(const Tensor& tensor, int outer_dim, const char* op,
                                  const char* name) {
    if (tensor.data == nullptr) {
        throw std::invalid_argument(std::string(op) + ": " + name + " data must be non-null");
    }
    std::int64_t expected = static_cast<std::int64_t>(dtype_size(tensor.dtype));
    for (int d = 0; d < outer_dim; ++d) {
        if (tensor.ne[d] <= 0 || (tensor.ne[d] != 1 && tensor.nb[d] != expected)) {
            throw std::invalid_argument(std::string(op) + ": " + name +
                                        " must be contiguous within each lane");
        }
        expected *= tensor.ne[d];
    }
    if (tensor.nb[outer_dim] < expected ||
        (tensor.nb[outer_dim] % static_cast<std::int64_t>(dtype_size(tensor.dtype))) != 0) {
        throw std::invalid_argument(std::string(op) + ": " + name + " slot stride is invalid");
    }
}

void validate_context(const CyclicKVCacheLayerView& context, std::int32_t kv_heads, const char* op) {
    if (context.num_kv_heads != kv_heads || context.head_dim != kHeadDim ||
        (context.capacity != 2048 && context.capacity != kWindow) ||
        context.padded_capacity < context.capacity || context.lane_capacity <= 0) {
        throw std::invalid_argument(std::string(op) + ": invalid cyclic context");
    }
    if (context.padded_capacity >
        static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error(std::string(op) + ": padded capacity exceeds int32");
    }
    const auto padded = static_cast<std::int32_t>(context.padded_capacity);
    if ((context.k.dtype != DType::BF16 && context.k.dtype != DType::FP8_E4M3FN) ||
        context.v.dtype != context.k.dtype) {
        throw std::invalid_argument(std::string(op) +
                                    ": context K/V must both be BF16 or FP8 E4M3");
    }
    require_shape(context.k, kHeadDim, padded, kv_heads, context.lane_capacity, op, "context k");
    require_shape(context.v, kHeadDim, padded, kv_heads, context.lane_capacity, op, "context v");
    require_slot_major_nonnull(context.k, 3, op, "context k");
    require_slot_major_nonnull(context.v, 3, op, "context v");
    if (context.k.nb[3] != context.v.nb[3]) {
        throw std::invalid_argument(std::string(op) +
                                    ": context K/V must share one slot stride");
    }
}

struct PartialWorkspace {
    Tensor acc;
    Tensor m;
    Tensor l;
};

template <class Allocator>
PartialWorkspace allocate_workspace(Allocator& workspace, std::int32_t q_heads,
                                    std::int32_t tokens, std::int32_t splits,
                                    std::int32_t batch_size) {
    return {
        workspace.alloc(DType::BF16, {kHeadDim, q_heads, tokens, splits * batch_size}),
        workspace.alloc(DType::FP32, {q_heads, tokens, splits * batch_size}),
        workspace.alloc(DType::FP32, {q_heads, tokens, splits * batch_size}),
    };
}

} // namespace

std::size_t swa_workspace_capacity_bytes(SwaContextExecutionEnvelope envelope,
                                         std::int32_t min_tokens, std::int32_t max_tokens,
                                         std::int32_t batch_size) {
    if (min_tokens < 1 || max_tokens < min_tokens || max_tokens > 16 || batch_size < 1 ||
        batch_size > kMaximumBatchColumns || envelope.min_context > envelope.max_context ||
        envelope.max_context >
            static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("swa workspace: invalid envelope or token interval");
    }
    const auto plan = detail::swa_resolve_plan(max_tokens, envelope);
    WorkspaceLayoutBuilder layout;
    (void)allocate_workspace(layout, kMaxQHeads, max_tokens, plan.split_capacity, batch_size);
    return layout.peak_bytes(1);
}

void swa(const Tensor& q, const Tensor& query_k, const Tensor& query_v, const Tensor& positions,
         const Tensor& valid_columns, const Tensor& lanes, float scale,
         const CyclicKVCacheLayerView& context, SwaContextExecutionEnvelope envelope,
         WorkspaceArena& workspace, Tensor& out, cudaStream_t stream, bool causal_block) {
    constexpr const char* op = "swa";
    if (q.dtype != DType::BF16 || query_k.dtype != DType::BF16 || query_v.dtype != DType::BF16 ||
        out.dtype != DType::BF16) {
        throw std::invalid_argument("swa: q/k/v/out must be BF16");
    }
    if (positions.dtype != DType::I32 || valid_columns.dtype != DType::I32 ||
        lanes.dtype != DType::I32) {
        throw std::invalid_argument("swa: positions/valid_columns/lanes must be I32");
    }
    const std::int32_t q_heads  = q.ne[1];
    const std::int32_t kv_heads = context.num_kv_heads;
    const std::int32_t tokens   = q.ne[2];
    const std::int32_t batch    = q.ne[3];
    if (!is_supported_head_geometry(q_heads, kv_heads)) {
        throw std::invalid_argument("swa: unsupported head geometry");
    }
    if (tokens < 1 || tokens > 16) {
        throw std::invalid_argument("swa: optimized domain is T=1..16");
    }
    if (batch < 1 || batch > kMaximumBatchColumns) { throw std::invalid_argument("swa: B is out of range"); }
    require_shape(q, kHeadDim, q_heads, tokens, batch, op, "q");
    require_shape(query_k, kHeadDim, kv_heads, tokens, batch, op, "query k");
    require_shape(query_v, kHeadDim, kv_heads, tokens, batch, op, "query v");
    require_shape(positions, tokens, batch, 1, 1, op, "positions");
    require_shape(valid_columns, batch, 1, 1, 1, op, "valid columns");
    require_shape(lanes, batch, 1, 1, 1, op, "lanes");
    require_shape(out, kHeadDim, q_heads, tokens, batch, op, "out");
    require_contiguous_nonnull(q, op, "q");
    require_contiguous_nonnull(query_k, op, "query k");
    require_contiguous_nonnull(query_v, op, "query v");
    require_contiguous_nonnull(positions, op, "positions");
    require_contiguous_nonnull(valid_columns, op, "valid columns");
    require_contiguous_nonnull(lanes, op, "lanes");
    require_contiguous_nonnull(out, op, "out");
    validate_context(context, kv_heads, op);
    if (envelope.min_context > envelope.max_context ||
        envelope.max_context >
            static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("swa: invalid execution envelope");
    }
    if (!std::isfinite(scale) || std::abs(scale - kExpectedScale) > 1e-7f) {
        throw std::invalid_argument("swa: scale must be 1/sqrt(128)");
    }

    auto scope               = workspace.scope();
    const auto plan          = detail::swa_resolve_plan(tokens, envelope);
    PartialWorkspace partial =
        allocate_workspace(workspace, q_heads, tokens, plan.split_capacity, batch);
    detail::swa_launch(q, query_k, query_v, positions, valid_columns, lanes, scale, context, plan,
                       partial.acc, partial.m, partial.l, out, stream, causal_block);
}

} // namespace sinfer::ops
