#include "core/limits.h"
#include "api/ops/gated_delta_net.h"

#include "api/ops/l2norm.h"

#include "core/device.h"
#include "core/layout.h"
#include "ops/common/math.h"
#include "ops/linear_attention/gated_delta_net/common.h"
#include "ops/linear_attention/gated_delta_net/launch.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace sinfer::ops {
namespace {

struct Geometry {
    std::int32_t qk_heads;
    std::int32_t value_heads;
    std::int32_t tokens;
};

void require_dtype(const Tensor& t, DType dtype, const char* name) {
    if (t.dtype != dtype) { throw std::invalid_argument(std::string("gated_delta_net: ") + name); }
}

void require_shape(const Tensor& t, std::int32_t n0, std::int32_t n1, std::int32_t n2,
                   std::int32_t n3, const char* name) {
    if (t.ne[0] != n0 || t.ne[1] != n1 || t.ne[2] != n2 || t.ne[3] != n3) {
        throw std::invalid_argument(std::string("gated_delta_net: invalid shape for ") + name);
    }
}

void require_contiguous_nonnull(const Tensor& t, const char* name) {
    if (!t.is_contiguous()) {
        throw std::invalid_argument(std::string("gated_delta_net: ") + name +
                                    " must be contiguous");
    }
    if (t.data == nullptr) {
        throw std::invalid_argument(std::string("gated_delta_net: ") + name +
                                    " data must be non-null");
    }
}

void require_slot_major_nonnull(const Tensor& t, int outer_dim, std::size_t stride_align,
                                  const char* name) {
    if (t.data == nullptr) {
        throw std::invalid_argument(std::string("gated_delta_net: ") + name +
                                    " data must be non-null");
    }
    std::int64_t expected = static_cast<std::int64_t>(dtype_size(t.dtype));
    for (int d = 0; d < outer_dim; ++d) {
        if (t.ne[d] <= 0 || (t.ne[d] != 1 && t.nb[d] != expected)) {
            throw std::invalid_argument(std::string("gated_delta_net: ") + name +
                                        " must be contiguous within each slot");
        }
        expected *= t.ne[d];
    }
    if (t.nb[outer_dim] < expected ||
        (t.nb[outer_dim] % static_cast<std::int64_t>(stride_align)) != 0) {
        throw std::invalid_argument(std::string("gated_delta_net: ") + name +
                                    " slot stride is invalid");
    }
}

Geometry require_geometry(const Tensor& q, const Tensor& v) {
    const Geometry geometry{q.ne[1], v.ne[1], q.ne[2]};
    if (q.ne[0] != detail::gated_delta_net::kStateDim) {
        throw std::invalid_argument("gated_delta_net: state/head dimension must be 128");
    }
    if (!detail::gated_delta_net::are_head_counts_valid(geometry.qk_heads, geometry.value_heads)) {
        throw std::invalid_argument(
            "gated_delta_net: value heads must be at least q/k heads and divisible by them");
    }
    if (geometry.tokens <= 0) {
        throw std::invalid_argument("gated_delta_net: T must be positive");
    }
    return geometry;
}

void require_scale(float scale) {
    const float expected_scale =
        1.0f / std::sqrt(static_cast<float>(detail::gated_delta_net::kStateDim));
    if (!std::isfinite(scale) || scale <= 0.0f || std::abs(scale - expected_scale) > 1.0e-6f) {
        throw std::invalid_argument("gated_delta_net: scale must be 1/sqrt(128)");
    }
}

Geometry validate_recurrent(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                            const Tensor& beta, float scale, const Tensor& ssm_state,
                            const Tensor& out) {
    require_dtype(q, DType::BF16, "q must be BF16");
    require_dtype(k, DType::BF16, "k must be BF16");
    require_dtype(v, DType::BF16, "v must be BF16");
    require_dtype(out, DType::BF16, "out must be BF16");
    require_dtype(g, DType::FP32, "g must be BF16");
    require_dtype(beta, DType::FP32, "beta must be BF16");
    require_dtype(ssm_state, DType::BF16, "ssm_state must be BF16");

    const Geometry geometry = require_geometry(q, v);
    require_shape(q, detail::gated_delta_net::kStateDim, geometry.qk_heads, geometry.tokens, 1,
                  "q");
    require_shape(k, detail::gated_delta_net::kStateDim, geometry.qk_heads, geometry.tokens, 1,
                  "k");
    require_shape(v, detail::gated_delta_net::kStateDim, geometry.value_heads, geometry.tokens, 1,
                  "v");
    require_shape(out, detail::gated_delta_net::kStateDim, geometry.value_heads, geometry.tokens, 1,
                  "out");
    require_shape(g, geometry.value_heads, geometry.tokens, 1, 1, "g");
    require_shape(beta, geometry.value_heads, geometry.tokens, 1, 1, "beta");
    require_shape(ssm_state, detail::gated_delta_net::kStateDim, detail::gated_delta_net::kStateDim,
                  geometry.value_heads, 1, "ssm_state");

    require_contiguous_nonnull(q, "q");
    require_contiguous_nonnull(k, "k");
    require_contiguous_nonnull(v, "v");
    require_contiguous_nonnull(g, "g");
    require_contiguous_nonnull(beta, "beta");
    require_contiguous_nonnull(ssm_state, "ssm_state");
    require_contiguous_nonnull(out, "out");

    require_scale(scale);
    return geometry;
}

Geometry validate_recurrent_snapshot(const Tensor& q, const Tensor& k, const Tensor& v,
                                     const Tensor& g, const Tensor& beta, float scale,
                                     const Tensor& ssm_states, const Tensor& valid_columns,
                                     const Tensor& initial_state_slots,
                                     const Tensor& snapshot_base_slots, const Tensor& out) {
    constexpr std::int32_t kMaximumBatch = kMaximumBatchColumns;
    constexpr std::int32_t kMaximumWidth = 16;
    const bool masked                    = valid_columns.data != nullptr;
    require_dtype(q, DType::BF16, "q must be BF16");
    require_dtype(k, DType::BF16, "k must be BF16");
    require_dtype(v, DType::BF16, "v must be BF16");
    require_dtype(out, DType::BF16, "out must be BF16");
    require_dtype(g, DType::FP32, "g must be BF16");
    require_dtype(beta, DType::FP32, "beta must be BF16");
    require_dtype(ssm_states, DType::BF16, "ssm_states must be BF16");
    if (masked) { require_dtype(valid_columns, DType::I32, "valid_columns must be I32"); }
    require_dtype(initial_state_slots, DType::I32, "initial_state_slots must be I32");
    require_dtype(snapshot_base_slots, DType::I32, "snapshot_base_slots must be I32");

    const Geometry geometry  = require_geometry(q, v);
    const std::int32_t batch = q.ne[3];
    if (batch <= 0 || batch > kMaximumBatch || (batch > 1 && geometry.tokens > kMaximumWidth)) {
        throw std::invalid_argument("gated_delta_net: unsupported snapshot B/W domain");
    }
    require_shape(q, detail::gated_delta_net::kStateDim, geometry.qk_heads, geometry.tokens, batch,
                  "q");
    require_shape(k, detail::gated_delta_net::kStateDim, geometry.qk_heads, geometry.tokens, batch,
                  "k");
    require_shape(v, detail::gated_delta_net::kStateDim, geometry.value_heads, geometry.tokens,
                  batch, "v");
    require_shape(out, detail::gated_delta_net::kStateDim, geometry.value_heads, geometry.tokens,
                  batch, "out");
    require_shape(g, geometry.value_heads, geometry.tokens, batch, 1, "g");
    require_shape(beta, geometry.value_heads, geometry.tokens, batch, 1, "beta");
    if (ssm_states.ne[0] != detail::gated_delta_net::kStateDim ||
        ssm_states.ne[1] != detail::gated_delta_net::kStateDim ||
        ssm_states.ne[2] != geometry.value_heads || ssm_states.ne[3] < geometry.tokens * batch) {
        throw std::invalid_argument("gated_delta_net: invalid shape for ssm_states snapshot");
    }
    if (masked) { require_shape(valid_columns, batch, 1, 1, 1, "valid_columns"); }
    require_shape(initial_state_slots, batch, 1, 1, 1, "initial_state_slots");
    require_shape(snapshot_base_slots, batch, 1, 1, 1, "snapshot_base_slots");

    require_contiguous_nonnull(q, "q");
    require_contiguous_nonnull(k, "k");
    require_contiguous_nonnull(v, "v");
    require_contiguous_nonnull(g, "g");
    require_contiguous_nonnull(beta, "beta");
    require_slot_major_nonnull(ssm_states, 3, sizeof(std::uint16_t), "ssm_states");
    if (masked) { require_contiguous_nonnull(valid_columns, "valid_columns"); }
    require_contiguous_nonnull(initial_state_slots, "initial_state_slots");
    require_contiguous_nonnull(snapshot_base_slots, "snapshot_base_slots");
    require_contiguous_nonnull(out, "out");

    require_scale(scale);
    return geometry;
}

void validate_chunked(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                      const Tensor& beta, float scale, const Tensor& ssm_state_in,
                      const Tensor& ssm_state_out, const Tensor& out) {
    // ssm_state_out carries the running-state contract validated by validate_recurrent;
    // ssm_state_in is an equally-shaped read view (may alias ssm_state_out for in-place).
    const Geometry geometry = validate_recurrent(q, k, v, g, beta, scale, ssm_state_out, out);
    require_dtype(ssm_state_in, DType::BF16, "ssm_state_in must be BF16");
    require_shape(ssm_state_in, detail::gated_delta_net::kStateDim,
                  detail::gated_delta_net::kStateDim, geometry.value_heads, 1, "ssm_state_in");
    require_contiguous_nonnull(ssm_state_in, "ssm_state_in");
}

struct ChunkedWorkspace {
    Tensor normalized_q;
    Tensor normalized_k;
    DeviceSpan stage;
};

template <class Allocator>
ChunkedWorkspace allocate_chunked_workspace(Allocator& allocator, std::int32_t qk_heads,
                                            std::int32_t value_heads, std::int32_t tokens,
                                            bool normalize_qk) {
    ChunkedWorkspace out;
    constexpr auto chunk = detail::gated_delta_net::kChunkSize;
    if (tokens < chunk) { return out; }
    const auto padded64 = ((std::int64_t(tokens) - 1) / chunk + 1) * chunk;
    if (padded64 > std::numeric_limits<std::int32_t>::max()) {
        throw std::overflow_error("gated_delta_net: padded token count exceeds int32");
    }
    const auto padded = static_cast<std::int32_t>(padded64);
    const bool fused  = detail::gated_delta_net::chunked_fused_enabled(value_heads, padded);
    if (!fused && (normalize_qk || padded != tokens)) {
        out.normalized_q =
            allocator.alloc(DType::BF16, {detail::gated_delta_net::kStateDim, qk_heads, padded});
        out.normalized_k =
            allocator.alloc(DType::BF16, {detail::gated_delta_net::kStateDim, qk_heads, padded});
    }
    out.stage =
        allocator.alloc_bytes(detail::gated_delta_net::chunked_workspace_bytes(value_heads, padded));
    return out;
}

} // namespace

std::size_t gated_delta_net_workspace_capacity_bytes(std::int32_t qk_heads,
                                                     std::int32_t value_heads, bool normalize_qk,
                                                     std::int32_t min_tokens,
                                                     std::int32_t max_tokens) {
    if (!detail::gated_delta_net::are_head_counts_valid(qk_heads, value_heads) || min_tokens <= 0 ||
        max_tokens < min_tokens) {
        throw std::invalid_argument("gated_delta_net workspace: invalid profile or interval");
    }
    const auto bytes_for = [&](std::int32_t tokens) {
        WorkspaceLayoutBuilder layout;
        (void)allocate_chunked_workspace(layout, qk_heads, value_heads, tokens, normalize_qk);
        return layout.peak_bytes(1);
    };
    auto bytes = bytes_for(max_tokens);
    // Raw Q/K need padded copies only for partial chunks. Their preceding tail
    // can require more storage than an aligned maximum with borrowed Q/K.
    if (!normalize_qk && max_tokens > min_tokens &&
        max_tokens % detail::gated_delta_net::kChunkSize == 0) {
        bytes = std::max(bytes, bytes_for(max_tokens - 1));
    }
    return bytes;
}

void gated_delta_net(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                     const Tensor& beta, float scale, bool normalize_qk, WorkspaceArena& ws,
                     Tensor& ssm_state, Tensor& out, cudaStream_t stream) {
    if (q.ne[2] != 1) {
        gated_delta_net(q, k, v, g, beta, scale, normalize_qk, ws, ssm_state, ssm_state, out,
                        stream);
        return;
    }
    validate_recurrent(q, k, v, g, beta, scale, ssm_state, out);

    (void)ws;
    detail::gated_delta_net::launch_recurrent(q, k, v, g, beta, scale, normalize_qk, ssm_state, out,
                                              stream);
}

void gated_delta_net_snapshot(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                              const Tensor& beta, float scale, bool normalize_qk,
                              Tensor& ssm_states, const Tensor& valid_columns,
                              const Tensor& initial_state_slots, const Tensor& snapshot_base_slots,
                              Tensor& out, cudaStream_t stream) {
    validate_recurrent_snapshot(q, k, v, g, beta, scale, ssm_states, valid_columns,
                                initial_state_slots, snapshot_base_slots, out);

    detail::gated_delta_net::launch_recurrent_snapshot(
        q, k, v, g, beta, scale, normalize_qk, ssm_states, valid_columns, initial_state_slots,
        snapshot_base_slots, out, stream);
}

void gated_delta_net(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                     const Tensor& beta, float scale, bool normalize_qk, WorkspaceArena& ws,
                     const Tensor& ssm_state_in, Tensor& ssm_state_out, Tensor& out,
                     cudaStream_t stream) {
    validate_chunked(q, k, v, g, beta, scale, ssm_state_in, ssm_state_out, out);

    auto scratch_scope   = ws.scope();
    const std::int32_t T = q.ne[2];
    if (T < detail::gated_delta_net::kChunkSize) {
        detail::gated_delta_net::launch_recurrent_inout(q, k, v, g, beta, scale, normalize_qk,
                                                        ssm_state_in, ssm_state_out, out, stream);
        return;
    }
    const std::int32_t T_padded =
        ((T - 1) / detail::gated_delta_net::kChunkSize + 1) * detail::gated_delta_net::kChunkSize;
    ChunkedWorkspace scratch = allocate_chunked_workspace(ws, q.ne[1], v.ne[1], T, normalize_qk);
    if (detail::gated_delta_net::chunked_fused_enabled(v.ne[1], T_padded)) {
        // Striped fused prefill handles optional L2 normalization and valid_tokens tail masking
        // in SRAM/registers with zero HBM normalization/padding buffers.
        detail::gated_delta_net::launch_chunked(q, k, v, g, beta, scale, ssm_state_in,
                                                ssm_state_out, out, scratch.stage.data,
                                                scratch.stage.bytes, stream, normalize_qk);
        return;
    }
    Tensor q_compute = q, k_compute = k;
    const bool padded = T % detail::gated_delta_net::kChunkSize != 0;
    const auto copy_padded = [&](const Tensor& source, Tensor& destination) {
        CUDA_CHECK(cudaMemcpyAsync(destination.data, source.data, source.bytes(), cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemsetAsync(static_cast<std::byte*>(destination.data) + source.bytes(), 0,
                                   destination.bytes() - source.bytes(), stream));
    };
    if (normalize_qk) {
        Tensor nq = scratch.normalized_q.slice(2, 0, T);
        Tensor nk = scratch.normalized_k.slice(2, 0, T);
        l2norm(q, 1.0e-6f, nq, stream);
        l2norm(k, 1.0e-6f, nk, stream);
        if (padded) {
            CUDA_CHECK(cudaMemsetAsync(static_cast<std::byte*>(scratch.normalized_q.data) + q.bytes(), 0,
                                       scratch.normalized_q.bytes() - q.bytes(), stream));
            CUDA_CHECK(cudaMemsetAsync(static_cast<std::byte*>(scratch.normalized_k.data) + k.bytes(), 0,
                                       scratch.normalized_k.bytes() - k.bytes(), stream));
        }
        q_compute = scratch.normalized_q;
        k_compute = scratch.normalized_k;
    } else if (padded) {
        copy_padded(q, scratch.normalized_q);
        copy_padded(k, scratch.normalized_k);
        q_compute = scratch.normalized_q;
        k_compute = scratch.normalized_k;
    }
    // Tail lanes read zero V/decay/update gates in the chunk kernel and suppress
    // output stores. The recurrence and its final state retain the padded arithmetic.
    detail::gated_delta_net::launch_chunked(q_compute, k_compute, v, g, beta, scale,
                                            ssm_state_in, ssm_state_out, out,
                                            scratch.stage.data, scratch.stage.bytes, stream);
}

namespace {

constexpr std::int32_t kMidChainMaxWidth = 16;

void require_mid_chain_common(const Tensor& qkv, const Tensor& conv_weight, const Tensor& g,
                              const Tensor& beta, float scale, const Tensor& norm_weight,
                              const Tensor& z, float rms_eps, const Tensor& out,
                              std::int32_t& out_qk_heads, std::int32_t& out_value_heads,
                              std::int32_t& out_channels, std::int32_t width,
                              std::int32_t batch) {
    require_dtype(qkv, DType::BF16, "gdn_mid_chain: qkv must be BF16");
    require_dtype(conv_weight, DType::BF16, "gdn_mid_chain: conv_weight must be BF16");
    require_dtype(g, DType::FP32, "gdn_mid_chain: g must be FP32");
    require_dtype(beta, DType::FP32, "gdn_mid_chain: beta must be FP32");
    require_dtype(norm_weight, DType::BF16, "gdn_mid_chain: norm_weight must be BF16");
    require_dtype(z, DType::BF16, "gdn_mid_chain: z must be BF16");
    require_dtype(out, DType::BF16, "gdn_mid_chain: out must be BF16");

    const std::int32_t value_heads = z.ne[1];
    if (z.ne[0] != detail::gated_delta_net::kStateDim || value_heads <= 0) {
        throw std::invalid_argument("gdn_mid_chain: invalid z geometry");
    }
    if (qkv.ne[0] % detail::gated_delta_net::kStateDim != 0) {
        throw std::invalid_argument("gdn_mid_chain: qkv channel count must be a multiple of 128");
    }
    const std::int32_t qk2 = qkv.ne[0] / detail::gated_delta_net::kStateDim - value_heads;
    if (qk2 <= 0 || (qk2 % 2) != 0) {
        throw std::invalid_argument("gdn_mid_chain: qkv channel count disagrees with value heads");
    }
    const std::int32_t qk_heads = qk2 / 2;
    if (!detail::gated_delta_net::are_head_counts_valid(qk_heads, value_heads)) {
        throw std::invalid_argument(
            "gdn_mid_chain: value heads must be at least q/k heads and divisible by them");
    }
    if (width <= 0 || width > kMidChainMaxWidth || batch <= 0 ||
        batch > kMaximumBatchColumns) {
        throw std::invalid_argument("gdn_mid_chain: width must be in [1, 16] and batch in [1, 128]");
    }
    const std::int32_t channels = qkv.ne[0];

    require_contiguous_nonnull(qkv, "qkv");
    require_contiguous_nonnull(g, "g");
    require_contiguous_nonnull(beta, "beta");
    require_contiguous_nonnull(norm_weight, "norm_weight");
    require_contiguous_nonnull(z, "z");
    require_contiguous_nonnull(out, "out");

    const bool standard_conv_w = conv_weight.is_contiguous();
    const bool trainer_conv_w  = conv_weight.nb[0] == 8 && conv_weight.nb[1] == 2;
    if (conv_weight.data == nullptr || conv_weight.ne[0] != channels || conv_weight.ne[1] != 4 ||
        conv_weight.ne[2] != 1 || conv_weight.ne[3] != 1 ||
        (!standard_conv_w && !trainer_conv_w)) {
        throw std::invalid_argument("gdn_mid_chain: invalid conv_weight");
    }

    require_shape(norm_weight, detail::gated_delta_net::kStateDim, 1, 1, 1, "norm_weight");
    if (batch == 1 && qkv.ne[2] == 1) {
        require_shape(qkv, channels, width, 1, 1, "qkv");
        require_shape(g, value_heads, width, 1, 1, "g");
        require_shape(beta, value_heads, width, 1, 1, "beta");
        require_shape(z, detail::gated_delta_net::kStateDim, value_heads, width, 1, "z");
        require_shape(out, detail::gated_delta_net::kStateDim, value_heads, width, 1, "out");
    } else {
        require_shape(qkv, channels, width, batch, 1, "qkv");
        require_shape(g, value_heads, width, batch, 1, "g");
        require_shape(beta, value_heads, width, batch, 1, "beta");
        require_shape(z, detail::gated_delta_net::kStateDim, value_heads, width, batch, "z");
        require_shape(out, detail::gated_delta_net::kStateDim, value_heads, width, batch, "out");
    }

    require_scale(scale);
    if (!std::isfinite(rms_eps) || rms_eps <= 0.0f) {
        throw std::invalid_argument("gdn_mid_chain: rms_eps must be positive and finite");
    }
    out_qk_heads    = qk_heads;
    out_value_heads = value_heads;
    out_channels    = channels;
}

bool mid_aligned(const void* p, std::uintptr_t align) {
    return p != nullptr && (reinterpret_cast<std::uintptr_t>(p) & (align - 1)) == 0;
}

bool mid_overlaps(const Tensor& a, const Tensor& b) {
    if (a.data == nullptr || b.data == nullptr) { return false; }
    const auto a0 = reinterpret_cast<std::uintptr_t>(a.data);
    const auto b0 = reinterpret_cast<std::uintptr_t>(b.data);
    return a0 < b0 + b.bytes() && b0 < a0 + a.bytes();
}

void validate_mid_chain_tree_inputs(const Tensor& tree_parents, const Tensor& winning_leaf,
                                    std::int32_t width, std::int32_t batch, const char* op) {
    if (tree_parents.data != nullptr) {
        require_dtype(tree_parents, DType::I8, "tree_parents must be I8");
        require_contiguous_nonnull(tree_parents, "tree_parents");
        if (width < 1 || width > 16) {
            throw std::invalid_argument(std::string(op) + ": tree width must be in [1, 16]");
        }
        const bool ok_shape =
            (tree_parents.ne[0] == width && tree_parents.ne[1] == 1 && tree_parents.ne[2] == 1 &&
             tree_parents.ne[3] == 1) ||
            (tree_parents.ne[0] == width && tree_parents.ne[1] == batch &&
             tree_parents.ne[2] == 1 && tree_parents.ne[3] == 1);
        if (!ok_shape) {
            throw std::invalid_argument(std::string(op) + ": invalid tree_parents shape");
        }
    }
    if (winning_leaf.data != nullptr) {
        require_dtype(winning_leaf, DType::I32, "winning_leaf must be I32");
        require_contiguous_nonnull(winning_leaf, "winning_leaf");
        require_shape(winning_leaf, 1, 1, 1, 1, "winning_leaf");
    }
}

} // namespace

namespace detail::gated_delta_net {

void launch_mid_chain_inplace_tree(const Tensor& qkv, const Tensor& conv_weight,
                                   const Tensor& conv_state_in, Tensor& conv_state_out,
                                   const Tensor& g, const Tensor& beta, float scale,
                                   bool normalize_qk, const Tensor& ssm_state_in,
                                   Tensor& ssm_state_out, const Tensor& norm_weight,
                                   const Tensor& z, float rms_eps, GatedRmsGate gate,
                                   const Tensor& valid_columns, Tensor& out,
                                   const Tensor& tree_parents, const Tensor& winning_leaf,
                                   cudaStream_t stream);

void launch_mid_chain_snapshot_tree(const Tensor& qkv, const Tensor& conv_weight,
                                    Tensor& conv_states, const Tensor& g, const Tensor& beta,
                                    float scale, bool normalize_qk, Tensor& ssm_states,
                                    const Tensor& norm_weight, const Tensor& z, float rms_eps,
                                    GatedRmsGate gate, const Tensor& valid_columns,
                                    const Tensor& initial_state_slots,
                                    const Tensor& snapshot_base_slots, Tensor& out,
                                    const Tensor& tree_parents, cudaStream_t stream);

void launch_mid_chain_record_tree(const Tensor& qkv, const Tensor& conv_weight,
                                  const Tensor& conv_states, const Tensor& g, const Tensor& beta,
                                  float scale, bool normalize_qk, const Tensor& ssm_states,
                                  const Tensor& norm_weight, const Tensor& z, float rms_eps,
                                  GatedRmsGate gate, const Tensor& valid_columns,
                                  const Tensor& initial_state_slots, Tensor& key_record,
                                  Tensor& value_record, Tensor& gate_record,
                                  const GdnPendingFoldLayer& pending, Tensor& out,
                                  const Tensor& tree_parents, cudaStream_t stream);

} // namespace detail::gated_delta_net

void gdn_mid_chain_inplace(const Tensor& qkv, const Tensor& conv_weight,
                           const Tensor& conv_state_in, Tensor& conv_state_out, const Tensor& g,
                           const Tensor& beta, float scale, bool normalize_qk,
                           const Tensor& ssm_state_in, Tensor& ssm_state_out,
                           const Tensor& norm_weight, const Tensor& z, float rms_eps,
                           GatedRmsGate gate, const Tensor& valid_columns, Tensor& out,
                           cudaStream_t stream, const Tensor& tree_parents,
                           const Tensor& winning_leaf) {
    std::int32_t qk_heads = 0, value_heads = 0, channels = 0;
    require_mid_chain_common(qkv, conv_weight, g, beta, scale, norm_weight, z, rms_eps, out,
                             qk_heads, value_heads, channels, qkv.ne[1], 1);
    (void)qk_heads;

    require_dtype(conv_state_in, DType::BF16, "conv_state_in must be BF16");
    require_dtype(conv_state_out, DType::BF16, "conv_state_out must be BF16");
    require_dtype(ssm_state_in, DType::BF16, "ssm_state_in must be BF16");
    require_dtype(ssm_state_out, DType::BF16, "ssm_state_out must be BF16");
    require_shape(conv_state_in, channels, 3, 1, 1, "conv_state_in");
    require_shape(conv_state_out, channels, 3, 1, 1, "conv_state_out");
    require_shape(ssm_state_in, detail::gated_delta_net::kStateDim,
                  detail::gated_delta_net::kStateDim, value_heads, 1, "ssm_state_in");
    require_shape(ssm_state_out, detail::gated_delta_net::kStateDim,
                  detail::gated_delta_net::kStateDim, value_heads, 1, "ssm_state_out");
    require_contiguous_nonnull(conv_state_in, "conv_state_in");
    require_contiguous_nonnull(conv_state_out, "conv_state_out");
    require_contiguous_nonnull(ssm_state_in, "ssm_state_in");
    require_contiguous_nonnull(ssm_state_out, "ssm_state_out");
    if (!mid_aligned(ssm_state_in.data, 8) || !mid_aligned(ssm_state_out.data, 8)) {
        throw std::invalid_argument("gdn_mid_chain_inplace: ssm_state must be 8-byte aligned");
    }
    if (conv_state_in.data != conv_state_out.data && mid_overlaps(conv_state_in, conv_state_out)) {
        throw std::invalid_argument(
            "gdn_mid_chain_inplace: conv_state_in and conv_state_out partial overlap");
    }
    if (ssm_state_in.data != ssm_state_out.data && mid_overlaps(ssm_state_in, ssm_state_out)) {
        throw std::invalid_argument(
            "gdn_mid_chain_inplace: ssm_state_in and ssm_state_out partial overlap");
    }
    if (valid_columns.data != nullptr) {
        require_dtype(valid_columns, DType::I32, "valid_columns must be I32");
        require_shape(valid_columns, 1, 1, 1, 1, "valid_columns");
        require_contiguous_nonnull(valid_columns, "valid_columns");
    }
    validate_mid_chain_tree_inputs(tree_parents, winning_leaf, qkv.ne[1], 1, "gdn_mid_chain_inplace");

    if (tree_parents.data != nullptr && qkv.ne[1] > 1) {
        detail::gated_delta_net::launch_mid_chain_inplace_tree(
            qkv, conv_weight, conv_state_in, conv_state_out, g, beta, scale, normalize_qk,
            ssm_state_in, ssm_state_out, norm_weight, z, rms_eps, gate, valid_columns, out,
            tree_parents, winning_leaf, stream);
        return;
    }

    detail::gated_delta_net::launch_mid_chain_inplace(
        qkv, conv_weight, conv_state_in, conv_state_out, g, beta, scale, normalize_qk,
        ssm_state_in, ssm_state_out, norm_weight, z, rms_eps, gate, valid_columns, out, stream);
}

void gdn_mid_chain_snapshot(const Tensor& qkv, const Tensor& conv_weight, Tensor& conv_states,
                            const Tensor& g, const Tensor& beta, float scale, bool normalize_qk,
                            Tensor& ssm_states, const Tensor& norm_weight, const Tensor& z,
                            float rms_eps, GatedRmsGate gate, const Tensor& valid_columns,
                            const Tensor& initial_state_slots, const Tensor& snapshot_base_slots,
                            Tensor& out, cudaStream_t stream, const Tensor& tree_parents) {
    const std::int32_t width = qkv.ne[1];
    const std::int32_t batch = qkv.ne[2];
    std::int32_t qk_heads = 0, value_heads = 0, channels = 0;
    require_mid_chain_common(qkv, conv_weight, g, beta, scale, norm_weight, z, rms_eps, out,
                             qk_heads, value_heads, channels, width, batch);
    (void)qk_heads;

    require_dtype(conv_states, DType::BF16, "conv_states must be BF16");
    require_dtype(ssm_states, DType::BF16, "ssm_states must be BF16");
    require_dtype(initial_state_slots, DType::I32, "initial_state_slots must be I32");
    require_dtype(snapshot_base_slots, DType::I32, "snapshot_base_slots must be I32");
    require_slot_major_nonnull(conv_states, 2, sizeof(std::uint16_t), "conv_states");
    require_slot_major_nonnull(ssm_states, 3, sizeof(std::uint16_t), "ssm_states");
    require_contiguous_nonnull(initial_state_slots, "initial_state_slots");
    require_contiguous_nonnull(snapshot_base_slots, "snapshot_base_slots");
    if (conv_states.ne[0] != channels || conv_states.ne[1] != 3 ||
        conv_states.ne[2] < width * batch || conv_states.ne[3] != 1) {
        throw std::invalid_argument("gdn_mid_chain_snapshot: invalid conv_states shape");
    }
    if (ssm_states.ne[0] != detail::gated_delta_net::kStateDim ||
        ssm_states.ne[1] != detail::gated_delta_net::kStateDim ||
        ssm_states.ne[2] != value_heads || ssm_states.ne[3] < width * batch) {
        throw std::invalid_argument("gdn_mid_chain_snapshot: invalid ssm_states shape");
    }
    if (!mid_aligned(ssm_states.data, 8)) {
        throw std::invalid_argument("gdn_mid_chain_snapshot: ssm_states must be 8-byte aligned");
    }
    require_shape(initial_state_slots, batch, 1, 1, 1, "initial_state_slots");
    require_shape(snapshot_base_slots, batch, 1, 1, 1, "snapshot_base_slots");
    if (valid_columns.data != nullptr) {
        require_dtype(valid_columns, DType::I32, "valid_columns must be I32");
        require_shape(valid_columns, batch, 1, 1, 1, "valid_columns");
        require_contiguous_nonnull(valid_columns, "valid_columns");
    }
    validate_mid_chain_tree_inputs(tree_parents, Tensor{}, width, batch, "gdn_mid_chain_snapshot");

    if (tree_parents.data != nullptr && width > 1) {
        detail::gated_delta_net::launch_mid_chain_snapshot_tree(
            qkv, conv_weight, conv_states, g, beta, scale, normalize_qk, ssm_states, norm_weight,
            z, rms_eps, gate, valid_columns, initial_state_slots, snapshot_base_slots, out,
            tree_parents, stream);
        return;
    }

    detail::gated_delta_net::launch_mid_chain_snapshot(
        qkv, conv_weight, conv_states, g, beta, scale, normalize_qk, ssm_states, norm_weight, z,
        rms_eps, gate, valid_columns, initial_state_slots, snapshot_base_slots, out, stream);
}

void gdn_mid_chain_record(const Tensor& qkv, const Tensor& conv_weight, const Tensor& conv_states,
                          const Tensor& g, const Tensor& beta, float scale, bool normalize_qk,
                          const Tensor& ssm_states, const Tensor& norm_weight, const Tensor& z,
                          float rms_eps, GatedRmsGate gate, const Tensor& valid_columns,
                          const Tensor& initial_state_slots, Tensor& key_record,
                          Tensor& value_record, Tensor& gate_record,
                          const GdnPendingFoldLayer& pending, Tensor& out, cudaStream_t stream,
                          const Tensor& tree_parents) {
    const std::int32_t width = qkv.ne[1];
    const std::int32_t batch = qkv.ne[2];
    std::int32_t qk_heads = 0, value_heads = 0, channels = 0;
    require_mid_chain_common(qkv, conv_weight, g, beta, scale, norm_weight, z, rms_eps, out,
                             qk_heads, value_heads, channels, width, batch);

    require_dtype(conv_states, DType::BF16, "conv_states must be BF16");
    require_dtype(ssm_states, DType::BF16, "ssm_states must be BF16");
    require_dtype(initial_state_slots, DType::I32, "initial_state_slots must be I32");
    require_dtype(key_record, DType::BF16, "key_record must be BF16");
    require_dtype(value_record, DType::BF16, "value_record must be BF16");
    require_dtype(gate_record, DType::FP32, "gate_record must be FP32");
    require_slot_major_nonnull(conv_states, 2, sizeof(std::uint16_t), "conv_states");
    require_slot_major_nonnull(ssm_states, 3, sizeof(std::uint16_t), "ssm_states");
    require_contiguous_nonnull(initial_state_slots, "initial_state_slots");
    require_slot_major_nonnull(key_record, 3, 8, "key_record");
    require_slot_major_nonnull(value_record, 3, sizeof(std::uint16_t), "value_record");
    require_slot_major_nonnull(gate_record, 3, 8, "gate_record");
    if (conv_states.ne[0] != channels || conv_states.ne[1] != 3 || conv_states.ne[2] <= 0 ||
        conv_states.ne[3] != 1) {
        throw std::invalid_argument("gdn_mid_chain_record: invalid conv_states shape");
    }
    if (ssm_states.ne[0] != detail::gated_delta_net::kStateDim ||
        ssm_states.ne[1] != detail::gated_delta_net::kStateDim ||
        ssm_states.ne[2] != value_heads || ssm_states.ne[3] <= 0) {
        throw std::invalid_argument("gdn_mid_chain_record: invalid ssm_states shape");
    }
    if (!mid_aligned(ssm_states.data, 8) || !mid_aligned(key_record.data, 8) ||
        !mid_aligned(gate_record.data, 8)) {
        throw std::invalid_argument(
            "gdn_mid_chain_record: ssm_states, key_record, and gate_record must be 8-byte aligned");
    }
    require_shape(initial_state_slots, batch, 1, 1, 1, "initial_state_slots");
    require_shape(key_record, detail::gated_delta_net::kStateDim, qk_heads, width, batch,
                  "key_record");
    require_shape(value_record, detail::gated_delta_net::kStateDim, value_heads, width, batch,
                  "value_record");
    require_shape(gate_record, 2, value_heads, width, batch, "gate_record");
    if (valid_columns.data != nullptr) {
        require_dtype(valid_columns, DType::I32, "valid_columns must be I32");
        require_shape(valid_columns, batch, 1, 1, 1, "valid_columns");
        require_contiguous_nonnull(valid_columns, "valid_columns");
    }
    if (pending.present()) {
        const std::int32_t pending_slots = pending.columns.ne[0];
        const std::int32_t pending_width = pending.key.ne[2];
        if (pending_slots <= 0 || pending_slots > ssm_states.ne[3] ||
            (tree_parents.data != nullptr ? pending_width <= 0 : pending_width < width)) {
            throw std::invalid_argument("gdn_mid_chain_record: invalid deferred fold geometry");
        }
        require_dtype(pending.columns, DType::I32, "pending.columns must be I32");
        require_dtype(pending.key, DType::BF16, "pending.key must be BF16");
        require_dtype(pending.value, DType::BF16, "pending.value must be BF16");
        require_dtype(pending.gate, DType::FP32, "pending.gate must be FP32");
        require_contiguous_nonnull(pending.columns, "pending.columns");
        require_slot_major_nonnull(pending.key, 3, 8, "pending.key");
        require_slot_major_nonnull(pending.value, 3, sizeof(std::uint16_t), "pending.value");
        require_slot_major_nonnull(pending.gate, 3, 8, "pending.gate");
        require_shape(pending.columns, pending_slots, 1, 1, 1, "pending.columns");
        require_shape(pending.key, detail::gated_delta_net::kStateDim, qk_heads, pending_width,
                      pending_slots, "pending.key");
        require_shape(pending.value, detail::gated_delta_net::kStateDim, value_heads, pending_width,
                      pending_slots, "pending.value");
        require_shape(pending.gate, 2, value_heads, pending_width, pending_slots, "pending.gate");
        if (!mid_aligned(pending.key.data, 8) || !mid_aligned(pending.gate.data, 8)) {
            throw std::invalid_argument(
                "gdn_mid_chain_record: pending key/gate must be 8-byte aligned");
        }
    }

    validate_mid_chain_tree_inputs(tree_parents, Tensor{}, width, batch, "gdn_mid_chain_record");

    if (tree_parents.data != nullptr && width > 1) {
        detail::gated_delta_net::launch_mid_chain_record_tree(
            qkv, conv_weight, conv_states, g, beta, scale, normalize_qk, ssm_states, norm_weight,
            z, rms_eps, gate, valid_columns, initial_state_slots, key_record, value_record,
            gate_record, pending, out, tree_parents, stream);
        return;
    }

    detail::gated_delta_net::launch_mid_chain_record(
        qkv, conv_weight, conv_states, g, beta, scale, normalize_qk, ssm_states, norm_weight, z,
        rms_eps, gate, valid_columns, initial_state_slots, key_record, value_record, gate_record,
        pending, out, stream);
}

} // namespace sinfer::ops
