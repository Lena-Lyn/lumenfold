#include "api/ops/gated_delta_net.h"
#include "api/ops/gdn_replay.h"

#include "ops/linear_attention/gated_delta_net/common.h"
#include "ops/linear_attention/gated_delta_net/launch.h"
#include "ops/linear_attention/kimi_delta_net/launch.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace sinfer::ops {
namespace {

constexpr std::int32_t kStateDim    = detail::gated_delta_net::kStateDim;
// Speculation runs at serving concurrency, not just at a handful of lanes (#85).
constexpr std::int32_t kMaximumRows = kMaximumBatchColumns;

bool aligned_to(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

void require_tensor(const Tensor& tensor, DType dtype, std::initializer_list<std::int32_t> shape,
                    std::uintptr_t alignment, const char* op, const char* label) {
    const Tensor expected(nullptr, dtype, shape);
    if (tensor.data == nullptr || tensor.dtype != dtype || !tensor.is_contiguous() ||
        tensor.bytes() != expected.bytes() || !aligned_to(tensor.data, alignment)) {
        throw std::invalid_argument(std::string(op) + ": invalid " + label);
    }
    for (int dim = 0; dim < 4; ++dim) {
        if (tensor.ne[dim] != expected.ne[dim]) {
            throw std::invalid_argument(std::string(op) + ": invalid " + label);
        }
    }
}

void require_state_tensor(const Tensor& tensor, DType dtype,
                          std::initializer_list<std::int32_t> shape, int outer_dim,
                          std::uintptr_t alignment, const char* op, const char* label) {
    const Tensor expected(nullptr, dtype, shape);
    if (tensor.data == nullptr || tensor.dtype != dtype || !aligned_to(tensor.data, alignment)) {
        throw std::invalid_argument(std::string(op) + ": invalid " + label);
    }
    for (int dim = 0; dim < 4; ++dim) {
        if (tensor.ne[dim] != expected.ne[dim]) {
            throw std::invalid_argument(std::string(op) + ": invalid " + label);
        }
        if (dim < outer_dim && tensor.ne[dim] != 1 && tensor.nb[dim] != expected.nb[dim]) {
            throw std::invalid_argument(std::string(op) + ": invalid " + label);
        }
    }
    if (tensor.nb[outer_dim] < expected.nb[outer_dim] ||
        (tensor.nb[outer_dim] % static_cast<std::int64_t>(dtype_size(dtype))) != 0 ||
        (static_cast<std::uintptr_t>(tensor.nb[outer_dim]) & (alignment - 1)) != 0) {
        throw std::invalid_argument(std::string(op) + ": invalid " + label);
    }
}

struct MemoryRange {
    std::uintptr_t begin;
    std::uintptr_t end;
};

MemoryRange make_range(const void* pointer, std::size_t bytes, const char* label) {
    if (pointer == nullptr || bytes == 0) {
        throw std::invalid_argument(std::string(label) + " has an empty memory range");
    }
    const auto begin = reinterpret_cast<std::uintptr_t>(pointer);
    if (bytes > std::numeric_limits<std::uintptr_t>::max() - begin) {
        throw std::overflow_error(std::string(label) + " address range overflows");
    }
    return {begin, begin + bytes};
}

MemoryRange tensor_range(const Tensor& tensor, const char* label) {
    return make_range(tensor.data, tensor.bytes(), label);
}

MemoryRange state_pool_range(const Tensor& tensor, int outer_dim, const char* label) {
    const std::size_t one_slot = tensor.slice(outer_dim, 0, 1).bytes();
    const auto slots           = static_cast<std::size_t>(tensor.ne[outer_dim]);
    const auto slot_stride     = static_cast<std::size_t>(tensor.nb[outer_dim]);
    if (slots > 1 && slot_stride > std::numeric_limits<std::size_t>::max() / (slots - 1)) {
        throw std::overflow_error(std::string(label) + " slot span overflows");
    }
    return make_range(tensor.data, (slots - 1) * slot_stride + one_slot, label);
}

MemoryRange layer_range(const Tensor& layer0, std::int64_t stride_bytes, std::int32_t layer,
                        int outer_dim, const char* label) {
    const auto base    = reinterpret_cast<std::uintptr_t>(layer0.data);
    const auto stride  = static_cast<std::uint64_t>(stride_bytes);
    const auto layer_u = static_cast<std::uint64_t>(layer);
    if (layer_u != 0 && stride > std::numeric_limits<std::uintptr_t>::max() / layer_u) {
        throw std::overflow_error(std::string(label) + " layer offset overflows");
    }
    const auto offset = static_cast<std::uintptr_t>(stride * layer_u);
    if (offset > std::numeric_limits<std::uintptr_t>::max() - base) {
        throw std::overflow_error(std::string(label) + " layer address overflows");
    }
    Tensor span_tensor        = Tensor(reinterpret_cast<void*>(base + offset), layer0.dtype,
                                       {layer0.ne[0], layer0.ne[1], layer0.ne[2], layer0.ne[3]});
    span_tensor.nb[outer_dim] = layer0.nb[outer_dim];
    return state_pool_range(span_tensor, outer_dim, label);
}

bool overlaps(MemoryRange lhs, MemoryRange rhs) {
    return lhs.begin < rhs.end && rhs.begin < lhs.end;
}

template <class Ranges>
void require_pairwise_disjoint(const Ranges& ranges, const char* message) {
    for (std::size_t lhs = 0; lhs < ranges.size(); ++lhs) {
        for (std::size_t rhs = lhs + 1; rhs < ranges.size(); ++rhs) {
            if (overlaps(ranges[lhs], ranges[rhs])) { throw std::invalid_argument(message); }
        }
    }
}

void require_scale(float scale, const char* op) {
    const float expected = 1.0f / std::sqrt(static_cast<float>(kStateDim));
    if (!std::isfinite(scale) || scale <= 0.0f || std::abs(scale - expected) > 1.0e-6f) {
        throw std::invalid_argument(std::string(op) + ": scale must be 1/sqrt(128)");
    }
}

std::vector<MemoryRange> validate_replay_record(const Tensor& q, const Tensor& k, const Tensor& v,
                                                const Tensor& g, const Tensor& beta, float scale,
                                                const Tensor& states, const Tensor& valid_columns,
                                                const Tensor& initial_slots,
                                                const Tensor& key_record,
                                                const Tensor& value_record,
                                                const Tensor& gate_record, const Tensor& out) {
    constexpr const char* kOp      = "gated_delta_net_replay_record";
    const std::int32_t qk_heads    = q.ne[1];
    const std::int32_t value_heads = v.ne[1];
    const std::int32_t width       = q.ne[2];
    const std::int32_t rows        = q.ne[3];
    const bool registered_heads =
        qk_heads > 0 && value_heads > 0 && value_heads % qk_heads == 0;
    if (!registered_heads || width < 2 || width > 16 || rows <= 0 || rows > kMaximumRows) {
        throw std::invalid_argument(std::string(kOp) + ": unsupported geometry");
    }
    if (states.ne[3] <= 0) {
        throw std::invalid_argument(std::string(kOp) + ": state slot count must be positive");
    }

    require_tensor(q, DType::BF16, {kStateDim, qk_heads, width, rows}, 8, kOp, "q");
    require_tensor(k, DType::BF16, {kStateDim, qk_heads, width, rows}, 8, kOp, "k");
    require_tensor(v, DType::BF16, {kStateDim, value_heads, width, rows}, 2, kOp, "v");
    require_tensor(g, DType::FP32, {value_heads, width, rows}, 4, kOp, "g");
    require_tensor(beta, DType::FP32, {value_heads, width, rows}, 4, kOp, "beta");
    require_state_tensor(states, DType::BF16, {kStateDim, kStateDim, value_heads, states.ne[3]}, 3,
                         16, kOp, "states");
    require_tensor(initial_slots, DType::I32, {rows}, 4, kOp, "initial state slots");
    if (valid_columns.data != nullptr) {
        require_tensor(valid_columns, DType::I32, {rows}, 4, kOp, "valid columns");
    }
    require_state_tensor(key_record, DType::BF16, {kStateDim, qk_heads, width, rows}, 3, 8, kOp,
                         "key record");
    require_state_tensor(value_record, DType::BF16, {kStateDim, value_heads, width, rows}, 3, 2,
                         kOp, "value record");
    require_state_tensor(gate_record, DType::FP32, {2, value_heads, width, rows}, 3, 8, kOp,
                         "gate record");
    require_tensor(out, DType::BF16, {kStateDim, value_heads, width, rows}, 2, kOp, "out");
    require_scale(scale, kOp);

    const std::array<const Tensor*, 8> tensors{&q,
                                               &k,
                                               &v,
                                               &g,
                                               &beta,
                                               &valid_columns,
                                               &initial_slots,
                                               &out};
    std::vector<MemoryRange> ranges;
    ranges.reserve(tensors.size() + 4);
    for (const Tensor* tensor : tensors) {
        if (tensor->data != nullptr) { ranges.push_back(tensor_range(*tensor, kOp)); }
    }
    ranges.push_back(state_pool_range(states, 3, kOp));
    require_pairwise_disjoint(ranges, "gated_delta_net_replay_record: tensors must not overlap");

    const std::array<const Tensor*, 3> record_planes{&key_record, &value_record, &gate_record};
    const bool row_strided = rows > 1 && (!key_record.is_contiguous() ||
                                          !value_record.is_contiguous() ||
                                          !gate_record.is_contiguous());
    if (!row_strided) {
        for (const Tensor* rec : record_planes) { ranges.push_back(tensor_range(*rec, kOp)); }
        require_pairwise_disjoint(ranges,
                                  "gated_delta_net_replay_record: tensors must not overlap");
    } else {
        const bool same_row_stride =
            key_record.nb[3] == value_record.nb[3] && key_record.nb[3] == gate_record.nb[3];
        if (same_row_stride) {
            std::vector<MemoryRange> row0;
            row0.reserve(3);
            std::uintptr_t min_begin = std::numeric_limits<std::uintptr_t>::max();
            std::uintptr_t max_end   = 0;
            for (const Tensor* rec : record_planes) {
                const MemoryRange r = tensor_range(rec->slice(3, 0, 1), kOp);
                min_begin           = std::min(min_begin, r.begin);
                max_end             = std::max(max_end, r.end);
                row0.push_back(r);
            }
            require_pairwise_disjoint(row0,
                                      "gated_delta_net_replay_record: tensors must not overlap");
            const auto stride = static_cast<std::size_t>(key_record.nb[3]);
            if (max_end - min_begin <= stride) {
                ranges.reserve(ranges.size() + static_cast<std::size_t>(rows));
                const std::size_t non_rec_count = ranges.size();
                for (std::int32_t r = 0; r < rows; ++r) {
                    const MemoryRange block{min_begin + static_cast<std::size_t>(r) * stride,
                                            max_end + static_cast<std::size_t>(r) * stride};
                    for (std::size_t i = 0; i < non_rec_count; ++i) {
                        if (overlaps(block, ranges[i])) {
                            throw std::invalid_argument(
                                "gated_delta_net_replay_record: tensors must not overlap");
                        }
                    }
                    ranges.push_back(block);
                }
                return ranges;
            }
        }
        const std::size_t non_rec_count = ranges.size();
        for (std::int32_t r = 0; r < rows; ++r) {
            for (const Tensor* rec : record_planes) {
                const MemoryRange mr = tensor_range(rec->slice(3, r, 1), kOp);
                for (std::size_t i = 0; i < non_rec_count; ++i) {
                    if (overlaps(mr, ranges[i])) {
                        throw std::invalid_argument(
                            "gated_delta_net_replay_record: tensors must not overlap");
                    }
                }
                ranges.push_back(mr);
            }
        }
        std::vector<MemoryRange> only_rec(ranges.begin() + static_cast<std::ptrdiff_t>(non_rec_count),
                                          ranges.end());
        require_pairwise_disjoint(only_rec,
                                  "gated_delta_net_replay_record: tensors must not overlap");
    }
    return ranges;
}

void validate_pending_layer(const GdnPendingFoldLayer& pending, const Tensor& v,
                            const Tensor& q, const Tensor& states,
                            const std::vector<MemoryRange>& others) {
    constexpr const char* kOp = "gated_delta_net_replay_record";
    if (!pending.present()) { return; }
    const std::int32_t qk_heads    = q.ne[1];
    const std::int32_t value_heads = v.ne[1];
    const std::int32_t slots       = pending.columns.ne[0];
    const std::int32_t width       = pending.key.ne[2];
    if (slots <= 0 || slots > states.ne[3] || width < q.ne[2]) {
        throw std::invalid_argument(std::string(kOp) + ": invalid deferred fold geometry");
    }
    require_tensor(pending.columns, DType::I32, {slots}, 4, kOp, "pending columns");
    require_state_tensor(pending.key, DType::BF16, {kStateDim, qk_heads, width, slots}, 3, 8, kOp,
                         "pending keys");
    require_state_tensor(pending.value, DType::BF16, {kStateDim, value_heads, width, slots}, 3, 2,
                         kOp, "pending values");
    require_state_tensor(pending.gate, DType::FP32, {2, value_heads, width, slots}, 3, 8, kOp,
                         "pending gates");
    const std::array<MemoryRange, 4> planes{
        state_pool_range(pending.key, 3, kOp), state_pool_range(pending.value, 3, kOp),
        state_pool_range(pending.gate, 3, kOp), tensor_range(pending.columns, kOp)};
    for (const MemoryRange plane : planes) {
        for (const MemoryRange other : others) {
            if (overlaps(plane, other)) {
                throw std::invalid_argument(std::string(kOp) +
                                            ": deferred folds overlap another tensor");
            }
        }
    }
    const std::array<const Tensor*, 3> slot_planes{&pending.key, &pending.value, &pending.gate};
    const auto slice_disjoint = [&](const MemoryRange& cols, const std::vector<MemoryRange>& ranges) {
        for (const MemoryRange& r : ranges) {
            if (overlaps(r, cols)) {
                throw std::invalid_argument(
                    "gated_delta_net_replay_record: deferred fold planes overlap");
            }
        }
        require_pairwise_disjoint(
            ranges, "gated_delta_net_replay_record: deferred fold planes overlap");
    };
    const bool same_slot_stride = slots > 1 && pending.key.nb[3] == pending.value.nb[3] &&
                                  pending.key.nb[3] == pending.gate.nb[3];
    if (same_slot_stride) {
        std::vector<MemoryRange> slot0;
        slot0.reserve(3);
        std::uintptr_t min_begin = std::numeric_limits<std::uintptr_t>::max();
        std::uintptr_t max_end   = 0;
        for (const Tensor* plane : slot_planes) {
            const MemoryRange r = tensor_range(plane->slice(3, 0, 1), kOp);
            min_begin           = std::min(min_begin, r.begin);
            max_end             = std::max(max_end, r.end);
            slot0.push_back(r);
        }
        if (max_end - min_begin <= static_cast<std::size_t>(pending.key.nb[3])) {
            slice_disjoint(planes[3], slot0);
        } else {
            std::vector<MemoryRange> all_slots;
            all_slots.reserve(static_cast<std::size_t>(slots) * 3U);
            for (std::int32_t s = 0; s < slots; ++s) {
                for (const Tensor* plane : slot_planes) {
                    all_slots.push_back(tensor_range(plane->slice(3, s, 1), kOp));
                }
            }
            slice_disjoint(planes[3], all_slots);
        }
    } else if (slots > 1 && (static_cast<std::size_t>(pending.key.nb[3]) >
                                 pending.key.slice(3, 0, 1).bytes() ||
                             static_cast<std::size_t>(pending.value.nb[3]) >
                                 pending.value.slice(3, 0, 1).bytes() ||
                             static_cast<std::size_t>(pending.gate.nb[3]) >
                                 pending.gate.slice(3, 0, 1).bytes())) {
        std::vector<MemoryRange> all_slots;
        all_slots.reserve(static_cast<std::size_t>(slots) * 3U);
        for (std::int32_t s = 0; s < slots; ++s) {
            for (const Tensor* plane : slot_planes) {
                all_slots.push_back(tensor_range(plane->slice(3, s, 1), kOp));
            }
        }
        slice_disjoint(planes[3], all_slots);
    } else {
        require_pairwise_disjoint(
            planes, "gated_delta_net_replay_record: deferred fold planes overlap");
    }
}

bool is_supported_fold_geometry(const GdnReplayRecordSpec& spec) {
    if (spec.layers <= 0 || spec.layers > 256 || spec.qk_heads <= 0 ||
        spec.value_heads <= 0 || spec.value_heads % spec.qk_heads != 0) { return false; }
    const std::int64_t channels =
        (2LL * spec.qk_heads + spec.value_heads) * kStateDim;
    return channels == spec.conv_channels &&
           (!spec.diagonal_gate || spec.qk_heads == spec.value_heads);
}

void validate_fold_spec_base(const GdnReplayRecordSpec& spec, std::int32_t min_width,
                             const char* op) {
    if (!is_supported_fold_geometry(spec) || spec.record_capacity <= 0 ||
        spec.record_capacity > kMaximumRows || spec.width < min_width || spec.width > 16 ||
        spec.key_dim != kStateDim || spec.value_dim != kStateDim) {
        throw std::invalid_argument(std::string(op) + ": unsupported record geometry");
    }
    if (spec.layers > std::numeric_limits<std::int32_t>::max() / spec.record_capacity) {
        throw std::overflow_error(std::string(op) + ": record outer extent overflows");
    }
}

void validate_fold_records(const GdnReplayRecords& records) {
    constexpr const char* kOp       = "gdn_replay_fold";
    const GdnReplayRecordSpec& spec = records.spec;
    validate_fold_spec_base(spec, 2, kOp);
    if (spec.layers > std::numeric_limits<std::int32_t>::max() / spec.record_capacity) {
        throw std::overflow_error(std::string(kOp) + ": record outer extent overflows");
    }
    if (records.row_is_slot_major()) {
        require_state_tensor(records.conv, DType::BF16,
                             {spec.conv_channels, spec.width, spec.record_capacity}, 2, 256, kOp,
                             "conv records");
        require_state_tensor(records.key, DType::BF16,
                             {kStateDim, spec.qk_heads, spec.width, spec.record_capacity}, 3, 256,
                             kOp, "key records");
        require_state_tensor(records.value, DType::BF16,
                             {kStateDim, spec.value_heads, spec.width, spec.record_capacity}, 3,
                             256, kOp, "value records");
        require_state_tensor(records.gate, DType::FP32,
                             {spec.gate_rows(), spec.value_heads, spec.width, spec.record_capacity},
                             3, 256, kOp, "gate records");
        if (spec.diagonal_gate) {
            require_state_tensor(records.beta, DType::FP32,
                                 {spec.value_heads, spec.width, spec.record_capacity}, 2, 256, kOp,
                                 "beta records");
        } else if (records.beta.data != nullptr) {
            throw std::invalid_argument(std::string(kOp) + ": a scalar gate carries no beta plane");
        }
        const auto check_row_layer = [&](const Tensor& t, int outer_dim, std::size_t layer_stride,
                                         std::size_t elem_align) {
            if (layer_stride == 0 || (layer_stride % elem_align) != 0) {
                throw std::invalid_argument(std::string(kOp) + ": invalid record layer stride");
            }
            const std::size_t one_layer = t.slice(outer_dim, 0, 1).bytes();
            if (layer_stride < one_layer) {
                throw std::invalid_argument(std::string(kOp) + ": record layer stride too small");
            }
            if (spec.layers > 1 &&
                static_cast<std::size_t>(spec.layers - 1) * layer_stride + one_layer >
                    static_cast<std::size_t>(t.nb[outer_dim])) {
                throw std::invalid_argument(std::string(kOp) +
                                            ": record layers exceed row stride");
            }
        };
        check_row_layer(records.conv, 2, records.conv_layer_stride_bytes, sizeof(std::uint16_t));
        check_row_layer(records.key, 3, records.key_layer_stride_bytes, sizeof(std::uint16_t));
        check_row_layer(records.value, 3, records.value_layer_stride_bytes, sizeof(std::uint16_t));
        check_row_layer(records.gate, 3, records.gate_layer_stride_bytes,
                        spec.diagonal_gate ? sizeof(float) : 8U);
        if (spec.diagonal_gate) {
            check_row_layer(records.beta, 2, records.beta_layer_stride_bytes, sizeof(float));
        }
        const auto row0_plane = [&](const Tensor& t, int outer_dim, std::size_t layer_stride) {
            const std::size_t span =
                static_cast<std::size_t>(spec.layers - 1) * layer_stride +
                t.slice(outer_dim, 0, 1).bytes();
            return make_range(t.data, span, kOp);
        };
        std::vector<MemoryRange> row0_ranges{
            row0_plane(records.conv, 2, records.conv_layer_stride_bytes),
            row0_plane(records.key, 3, records.key_layer_stride_bytes),
            row0_plane(records.value, 3, records.value_layer_stride_bytes),
            row0_plane(records.gate, 3, records.gate_layer_stride_bytes),
        };
        if (spec.diagonal_gate) {
            row0_ranges.push_back(row0_plane(records.beta, 2, records.beta_layer_stride_bytes));
        }
        require_pairwise_disjoint(row0_ranges, "gdn_replay_fold: record planes overlap");
        return;
    }
    const std::int32_t outer = spec.layers * spec.record_capacity;
    require_tensor(records.conv, DType::BF16, {spec.conv_channels, spec.width, outer}, 256, kOp,
                   "conv records");
    require_tensor(records.key, DType::BF16, {kStateDim, spec.qk_heads, spec.width, outer}, 256,
                   kOp, "key records");
    require_tensor(records.value, DType::BF16, {kStateDim, spec.value_heads, spec.width, outer},
                   256, kOp, "value records");
    require_tensor(records.gate, DType::FP32,
                   {spec.gate_rows(), spec.value_heads, spec.width, outer}, 256, kOp,
                   "gate records");
    if (spec.diagonal_gate) {
        require_tensor(records.beta, DType::FP32, {spec.value_heads, spec.width, outer}, 256, kOp,
                       "beta records");
    } else if (records.beta.data != nullptr) {
        throw std::invalid_argument(std::string(kOp) + ": a scalar gate carries no beta plane");
    }

    std::vector<MemoryRange> record_ranges{
        tensor_range(records.conv, kOp), tensor_range(records.key, kOp),
        tensor_range(records.value, kOp), tensor_range(records.gate, kOp)};
    if (spec.diagonal_gate) { record_ranges.push_back(tensor_range(records.beta, kOp)); }
    require_pairwise_disjoint(record_ranges, "gdn_replay_fold: record planes overlap");
}

void validate_fold_states(const GdnReplayRecords& records,
                          LinearAttentionStateAllLayersView states) {
    constexpr const char* kOp = "gdn_replay_fold";
    const auto& record        = records.spec;
    const auto& state         = states.spec;
    if (state.layers != static_cast<std::uint32_t>(record.layers) ||
        state.conv_channels != record.conv_channels || state.conv_width != 3 ||
        state.value_heads != record.value_heads || state.value_head_dim != kStateDim ||
        state.key_head_dim != kStateDim || state.slot_count <= 0 ||
        state.conv_dtype != DType::BF16) {
        throw std::invalid_argument(std::string(kOp) + ": state geometry does not match records");
    }
    require_state_tensor(states.conv_layer0, DType::BF16, {record.conv_channels, 3, state.slot_count},
                         2, 256, kOp, "conv state layer 0");
    require_state_tensor(states.recurrent_layer0, DType::BF16,
                         {kStateDim, kStateDim, record.value_heads, state.slot_count}, 3, 256, kOp,
                         "recurrent state layer 0");
    const std::size_t conv_one_slot = states.conv_layer0.slice(2, 0, 1).bytes();
    const std::size_t rec_one_slot  = states.recurrent_layer0.slice(3, 0, 1).bytes();
    const bool conv_slot_major =
        state.slot_count > 1 && static_cast<std::size_t>(states.conv_layer0.nb[2]) > conv_one_slot;
    const bool rec_slot_major =
        state.slot_count > 1 && static_cast<std::size_t>(states.recurrent_layer0.nb[3]) > rec_one_slot;
    if (record.layers > 1) {
        if (states.conv_layer_stride_bytes <= 0 || states.recurrent_layer_stride_bytes <= 0 ||
            states.conv_layer_stride_bytes % static_cast<std::int64_t>(sizeof(std::uint16_t)) != 0 ||
            states.recurrent_layer_stride_bytes % static_cast<std::int64_t>(sizeof(float)) != 0) {
            throw std::invalid_argument(std::string(kOp) + ": invalid state layer stride");
        }
        const bool conv_stride_ok =
            conv_slot_major
                ? (static_cast<std::size_t>(states.conv_layer_stride_bytes) >= conv_one_slot &&
                   static_cast<std::size_t>(record.layers - 1) *
                               static_cast<std::size_t>(states.conv_layer_stride_bytes) +
                           conv_one_slot <=
                       static_cast<std::size_t>(states.conv_layer0.nb[2]))
                : static_cast<std::uint64_t>(states.conv_layer_stride_bytes) >=
                      states.conv_layer0.bytes();
        const bool rec_stride_ok =
            rec_slot_major
                ? (static_cast<std::size_t>(states.recurrent_layer_stride_bytes) >= rec_one_slot &&
                   static_cast<std::size_t>(record.layers - 1) *
                               static_cast<std::size_t>(states.recurrent_layer_stride_bytes) +
                           rec_one_slot <=
                       static_cast<std::size_t>(states.recurrent_layer0.nb[3]))
                : static_cast<std::uint64_t>(states.recurrent_layer_stride_bytes) >=
                      states.recurrent_layer0.bytes();
        if (!conv_stride_ok || !rec_stride_ok) {
            throw std::invalid_argument(std::string(kOp) + ": invalid state layer stride");
        }
    }

    const auto collect_state_ranges = [&](const Tensor& layer0, std::int64_t layer_stride_bytes,
                                          int outer_dim, bool slot_major, const char* label) {
        std::vector<MemoryRange> ranges;
        if (slot_major) {
            const std::size_t one_slot = layer0.slice(outer_dim, 0, 1).bytes();
            const std::size_t span =
                static_cast<std::size_t>(record.layers - 1) *
                    static_cast<std::size_t>(layer_stride_bytes) +
                one_slot;
            const auto base   = reinterpret_cast<std::uintptr_t>(layer0.data);
            const auto stride = static_cast<std::size_t>(layer0.nb[outer_dim]);
            ranges.reserve(static_cast<std::size_t>(state.slot_count));
            for (std::int32_t s = 0; s < state.slot_count; ++s) {
                ranges.push_back(make_range(
                    reinterpret_cast<const void*>(base + static_cast<std::size_t>(s) * stride),
                    span, label));
            }
        } else {
            ranges.reserve(static_cast<std::size_t>(record.layers));
            for (std::int32_t layer = 0; layer < record.layers; ++layer) {
                ranges.push_back(layer_range(layer0, layer_stride_bytes, layer, outer_dim, label));
            }
        }
        return ranges;
    };

    const std::vector<MemoryRange> conv_ranges = collect_state_ranges(
        states.conv_layer0, states.conv_layer_stride_bytes, 2, conv_slot_major,
        "gdn_replay_fold conv state");
    const std::vector<MemoryRange> rec_ranges = collect_state_ranges(
        states.recurrent_layer0, states.recurrent_layer_stride_bytes, 3, rec_slot_major,
        "gdn_replay_fold recurrent state");
    for (const MemoryRange conv : conv_ranges) {
        for (const MemoryRange rec : rec_ranges) {
            if (overlaps(conv, rec)) {
                throw std::invalid_argument("gdn_replay_fold: state layer regions overlap");
            }
        }
    }
}

void require_records_disjoint_from_states(const GdnReplayRecords& records,
                                          LinearAttentionStateAllLayersView states) {
    std::vector<MemoryRange> record_ranges;
    if (records.row_is_slot_major()) {
        const auto add_plane_rows = [&](const Tensor& t, int outer_dim, std::size_t layer_stride,
                                        const char* label) {
            const std::size_t span =
                static_cast<std::size_t>(records.spec.layers - 1) * layer_stride +
                t.slice(outer_dim, 0, 1).bytes();
            const auto base   = reinterpret_cast<std::uintptr_t>(t.data);
            const auto stride = static_cast<std::size_t>(t.nb[outer_dim]);
            for (std::int32_t r = 0; r < records.spec.record_capacity; ++r) {
                record_ranges.push_back(make_range(
                    reinterpret_cast<const void*>(base + static_cast<std::size_t>(r) * stride), span,
                    label));
            }
        };
        record_ranges.reserve(static_cast<std::size_t>(records.spec.record_capacity) * 5U);
        add_plane_rows(records.conv, 2, records.conv_layer_stride_bytes,
                       "gdn_replay_fold conv records");
        add_plane_rows(records.key, 3, records.key_layer_stride_bytes,
                       "gdn_replay_fold key records");
        add_plane_rows(records.value, 3, records.value_layer_stride_bytes,
                       "gdn_replay_fold value records");
        add_plane_rows(records.gate, 3, records.gate_layer_stride_bytes,
                       "gdn_replay_fold gate records");
        if (records.spec.diagonal_gate) {
            add_plane_rows(records.beta, 2, records.beta_layer_stride_bytes,
                           "gdn_replay_fold beta records");
        }
    } else {
        record_ranges = {tensor_range(records.conv, "gdn_replay_fold conv records"),
                         tensor_range(records.key, "gdn_replay_fold key records"),
                         tensor_range(records.value, "gdn_replay_fold value records"),
                         tensor_range(records.gate, "gdn_replay_fold gate records")};
        if (records.spec.diagonal_gate) {
            record_ranges.push_back(tensor_range(records.beta, "gdn_replay_fold beta records"));
        }
    }
    const std::size_t conv_one_slot = states.conv_layer0.slice(2, 0, 1).bytes();
    const std::size_t rec_one_slot  = states.recurrent_layer0.slice(3, 0, 1).bytes();
    const bool conv_slot_major =
        states.spec.slot_count > 1 &&
        static_cast<std::size_t>(states.conv_layer0.nb[2]) > conv_one_slot;
    const bool rec_slot_major =
        states.spec.slot_count > 1 &&
        static_cast<std::size_t>(states.recurrent_layer0.nb[3]) > rec_one_slot;
    const auto collect_state_ranges = [&](const Tensor& layer0, std::int64_t layer_stride_bytes,
                                          int outer_dim, bool slot_major, const char* label) {
        std::vector<MemoryRange> ranges;
        if (slot_major) {
            const std::size_t one_slot = layer0.slice(outer_dim, 0, 1).bytes();
            const std::size_t span =
                static_cast<std::size_t>(records.spec.layers - 1) *
                    static_cast<std::size_t>(layer_stride_bytes) +
                one_slot;
            const auto base   = reinterpret_cast<std::uintptr_t>(layer0.data);
            const auto stride = static_cast<std::size_t>(layer0.nb[outer_dim]);
            ranges.reserve(static_cast<std::size_t>(states.spec.slot_count));
            for (std::int32_t s = 0; s < states.spec.slot_count; ++s) {
                ranges.push_back(make_range(
                    reinterpret_cast<const void*>(base + static_cast<std::size_t>(s) * stride),
                    span, label));
            }
        } else {
            ranges.reserve(static_cast<std::size_t>(records.spec.layers));
            for (std::int32_t layer = 0; layer < records.spec.layers; ++layer) {
                ranges.push_back(layer_range(layer0, layer_stride_bytes, layer, outer_dim, label));
            }
        }
        return ranges;
    };
    const std::vector<MemoryRange> conv_ranges = collect_state_ranges(
        states.conv_layer0, states.conv_layer_stride_bytes, 2, conv_slot_major,
        "gdn_replay_fold conv state");
    const std::vector<MemoryRange> rec_ranges = collect_state_ranges(
        states.recurrent_layer0, states.recurrent_layer_stride_bytes, 3, rec_slot_major,
        "gdn_replay_fold recurrent state");
    for (const MemoryRange record : record_ranges) {
        for (const MemoryRange conv : conv_ranges) {
            if (overlaps(record, conv)) {
                throw std::invalid_argument("gdn_replay_fold: records overlap state storage");
            }
        }
        for (const MemoryRange recurrent : rec_ranges) {
            if (overlaps(record, recurrent)) {
                throw std::invalid_argument("gdn_replay_fold: records overlap state storage");
            }
        }
    }
}

detail::gated_delta_net::GdnReplayFoldKernelRows
validate_fold_rows(const GdnReplayRecords& records, LinearAttentionStateAllLayersView states,
                   std::span<const GdnReplayFoldRow> rows) {
    if (rows.empty() || rows.size() > static_cast<std::size_t>(records.spec.record_capacity)) {
        throw std::invalid_argument("gdn_replay_fold: active row count is out of range");
    }
    detail::gated_delta_net::GdnReplayFoldKernelRows packed{};
    for (std::size_t row = 0; row < rows.size(); ++row) {
        if (rows[row].linear_state_slot < 0 ||
            rows[row].linear_state_slot >= states.spec.slot_count) {
            throw std::invalid_argument("gdn_replay_fold: linear state slot is out of range");
        }
        if (rows[row].commit_columns < 0 || rows[row].commit_columns > records.spec.width) {
            throw std::invalid_argument("gdn_replay_fold: commit extent is out of range");
        }
        for (std::size_t previous = 0; previous < row; ++previous) {
            if (rows[previous].linear_state_slot == rows[row].linear_state_slot) {
                throw std::invalid_argument("gdn_replay_fold: active state slots must be distinct");
            }
        }
        packed.row[row] = {rows[row].linear_state_slot, rows[row].commit_columns};
    }
    return packed;
}

void require_pending_records(const GdnReplayRecords& records, const char* op) {
    const GdnReplayRecordSpec& spec = records.spec;
    if (!records.defers_fold() || spec.diagonal_gate || spec.pending_slots <= 0) {
        throw std::invalid_argument(std::string(op) + ": records plan no deferred folds");
    }
    const std::int32_t width = records.pending_key.ne[2];
    if (width < spec.width) {
        throw std::invalid_argument(std::string(op) + ": deferred fold planes are too narrow");
    }
    require_tensor(records.pending_columns, DType::I32, {spec.pending_slots}, 256, op,
                   "pending columns");
    if (records.pending_is_slot_major()) {
        require_state_tensor(records.pending_key, DType::BF16,
                             {kStateDim, spec.qk_heads, width, spec.pending_slots}, 3, 256, op,
                             "pending keys");
        require_state_tensor(records.pending_value, DType::BF16,
                             {kStateDim, spec.value_heads, width, spec.pending_slots}, 3, 256, op,
                             "pending values");
        require_state_tensor(records.pending_gate, DType::FP32,
                             {2, spec.value_heads, width, spec.pending_slots}, 3, 256, op,
                             "pending gates");
        const auto check_slot_layer = [&](const Tensor& t, std::size_t layer_stride,
                                          std::size_t elem_align) {
            if (layer_stride == 0 || (layer_stride % elem_align) != 0) {
                throw std::invalid_argument(std::string(op) + ": invalid pending layer stride");
            }
            const std::size_t one_layer = t.slice(3, 0, 1).bytes();
            if (layer_stride < one_layer) {
                throw std::invalid_argument(std::string(op) + ": pending layer stride too small");
            }
            if (spec.layers > 1 &&
                static_cast<std::size_t>(spec.layers - 1) * layer_stride + one_layer >
                    static_cast<std::size_t>(t.nb[3])) {
                throw std::invalid_argument(std::string(op) +
                                            ": pending layers exceed slot stride");
            }
        };
        check_slot_layer(records.pending_key, records.pending_key_layer_stride_bytes,
                         sizeof(std::uint16_t));
        check_slot_layer(records.pending_value, records.pending_value_layer_stride_bytes,
                         sizeof(std::uint16_t));
        check_slot_layer(records.pending_gate, records.pending_gate_layer_stride_bytes, 8U);
        return;
    }
    const std::int32_t outer = spec.layers * spec.pending_slots;
    require_tensor(records.pending_key, DType::BF16, {kStateDim, spec.qk_heads, width, outer}, 256,
                   op, "pending keys");
    require_tensor(records.pending_value, DType::BF16, {kStateDim, spec.value_heads, width, outer},
                   256, op, "pending values");
    require_tensor(records.pending_gate, DType::FP32, {2, spec.value_heads, width, outer}, 256, op,
                   "pending gates");
}

void require_pending_slots(std::span<const GdnReplayFoldRow> rows,
                           const GdnReplayRecordSpec& spec, const char* op) {
    for (const GdnReplayFoldRow& row : rows) {
        if (row.commit_columns > 0 &&
            (row.linear_state_slot < 0 || row.linear_state_slot >= spec.pending_slots)) {
            throw std::invalid_argument(std::string(op) + ": slot has no deferred fold planes");
        }
    }
}

} // namespace

void gated_delta_net_replay_record(const Tensor& q, const Tensor& k, const Tensor& v,
                                   const Tensor& g, const Tensor& beta, float scale,
                                   const Tensor& ssm_states, const Tensor& valid_columns,
                                   const Tensor& initial_state_slots, Tensor& key_record,
                                   Tensor& value_record, Tensor& gate_record, Tensor& out,
                                   cudaStream_t stream) {
    gated_delta_net_replay_record(q, k, v, g, beta, scale, ssm_states, valid_columns,
                                  initial_state_slots, key_record, value_record, gate_record,
                                  GdnPendingFoldLayer{}, out, stream);
}

void gated_delta_net_replay_record(const Tensor& q, const Tensor& k, const Tensor& v,
                                   const Tensor& g, const Tensor& beta, float scale,
                                   const Tensor& ssm_states, const Tensor& valid_columns,
                                   const Tensor& initial_state_slots, Tensor& key_record,
                                   Tensor& value_record, Tensor& gate_record,
                                   const GdnPendingFoldLayer& pending, Tensor& out,
                                   cudaStream_t stream) {
    const std::vector<MemoryRange> ranges =
        validate_replay_record(q, k, v, g, beta, scale, ssm_states, valid_columns,
                               initial_state_slots, key_record, value_record, gate_record, out);
    validate_pending_layer(pending, v, q, ssm_states, ranges);
    detail::gated_delta_net::launch_recurrent_record(q, k, v, g, beta, scale, ssm_states,
                                                     valid_columns, initial_state_slots, key_record,
                                                     value_record, gate_record, pending, out,
                                                     stream);
}

void gdn_replay_fold(const GdnReplayRecords& records, LinearAttentionStateAllLayersView states,
                     std::span<const GdnReplayFoldRow> rows, cudaStream_t stream) {
    validate_fold_records(records);
    validate_fold_states(records, states);
    require_records_disjoint_from_states(records, states);
    const detail::gated_delta_net::GdnReplayFoldKernelRows packed =
        validate_fold_rows(records, states, rows);
    // The records say which recurrence produced them. Both folds are the one kernel, and the
    // gate's shape is the whole difference between them, so the dispatch is here rather than
    // in every caller.
    if (records.spec.diagonal_gate) {
        detail::kimi_delta_net::launch_replay_fold(records, states, packed,
                                                   static_cast<std::int32_t>(rows.size()), stream);
        return;
    }
    detail::gated_delta_net::launch_replay_fold(records, states, packed,
                                                static_cast<std::int32_t>(rows.size()), stream);
}

void gdn_replay_stash(const GdnReplayRecords& records, LinearAttentionStateAllLayersView states,
                      std::span<const GdnReplayFoldRow> rows, cudaStream_t stream) {
    validate_fold_records(records);
    validate_fold_states(records, states);
    require_records_disjoint_from_states(records, states);
    require_pending_records(records, "gdn_replay_stash");
    const detail::gated_delta_net::GdnReplayFoldKernelRows packed =
        validate_fold_rows(records, states, rows);
    require_pending_slots(rows, records.spec, "gdn_replay_stash");
    detail::gated_delta_net::launch_replay_stash(records, states, packed,
                                                 static_cast<std::int32_t>(rows.size()), stream);
}

void gdn_replay_fold_pending(const GdnReplayRecords& records,
                             LinearAttentionStateAllLayersView states,
                             std::span<const GdnReplayFoldRow> rows, cudaStream_t stream) {
    // Pending folds only read pending_{key,value,gate,columns} (never active width-sliced records),
    // so adaptive k == 0 rounds (width == 1) may settle prior deferred folds cleanly.
    validate_fold_spec_base(records.spec, 1, "gdn_replay_fold_pending");
    validate_fold_states(records, states);
    require_pending_records(records, "gdn_replay_fold_pending");
    if (rows.empty() || rows.size() > static_cast<std::size_t>(kMaximumRows)) {
        throw std::invalid_argument("gdn_replay_fold_pending: row count is out of range");
    }
    // The fold's row checks, against the pending planes' own width.
    detail::gated_delta_net::GdnReplayFoldKernelRows packed{};
    for (std::size_t row = 0; row < rows.size(); ++row) {
        if (rows[row].linear_state_slot < 0 ||
            rows[row].linear_state_slot >= records.spec.pending_slots ||
            rows[row].linear_state_slot >= states.spec.slot_count) {
            throw std::invalid_argument("gdn_replay_fold_pending: slot is out of range");
        }
        if (rows[row].commit_columns < 0 || rows[row].commit_columns > records.pending_key.ne[2]) {
            throw std::invalid_argument("gdn_replay_fold_pending: pending extent is out of range");
        }
        for (std::size_t previous = 0; previous < row; ++previous) {
            if (rows[previous].linear_state_slot == rows[row].linear_state_slot) {
                throw std::invalid_argument("gdn_replay_fold_pending: slots must be distinct");
            }
        }
        packed.row[row] = {rows[row].linear_state_slot, rows[row].commit_columns};
    }
    detail::gated_delta_net::launch_replay_fold_pending(
        records, states, packed, static_cast<std::int32_t>(rows.size()), stream);
}

} // namespace sinfer::ops
