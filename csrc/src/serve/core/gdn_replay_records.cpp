#include "core/gdn_replay_records.h"

#include "core/limits.h"

#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace sinfer {
namespace {

constexpr std::size_t kRecordAlignment        = 256;
// One record row per lane: the replay fold indexes rows with blockIdx.y (#85).
constexpr std::int32_t kMaximumRecordCapacity = kMaximumBatchColumns;

void require_positive(std::int32_t value, const char* label) {
    if (value <= 0) {
        throw std::invalid_argument(std::string("GDN replay ") + label + " must be positive");
    }
}

std::int32_t checked_outer_extent(const GdnReplayRecordSpec& spec) {
    const auto layers   = static_cast<std::int64_t>(spec.layers);
    const auto capacity = static_cast<std::int64_t>(spec.record_capacity);
    if (layers > std::numeric_limits<std::int32_t>::max() / capacity) {
        throw std::overflow_error("GDN replay layer/row extent exceeds int32");
    }
    return static_cast<std::int32_t>(layers * capacity);
}

void validate_spec(const GdnReplayRecordSpec& spec) {
    require_positive(spec.layers, "layer count");
    require_positive(spec.record_capacity, "record capacity");
    require_positive(spec.width, "width");
    require_positive(spec.conv_channels, "convolution channel count");
    require_positive(spec.qk_heads, "Q/K head count");
    require_positive(spec.value_heads, "value head count");
    require_positive(spec.key_dim, "key dimension");
    require_positive(spec.value_dim, "value dimension");
    if (spec.record_capacity > kMaximumRecordCapacity) {
        throw std::invalid_argument("GDN replay record capacity exceeds the concurrency cap");
    }
    if (spec.value_heads % spec.qk_heads != 0) {
        throw std::invalid_argument("GDN replay value heads must be grouped by Q/K heads");
    }
    if (spec.pending_slots < 0 || (spec.pending_slots > 0 && spec.diagonal_gate)) {
        throw std::invalid_argument("GDN replay deferred folds need a scalar gate and a lane count");
    }
    (void)checked_outer_extent(spec);
    if (spec.pending_slots > 0 &&
        static_cast<std::int64_t>(spec.layers) * spec.pending_slots >
            std::numeric_limits<std::int32_t>::max()) {
        throw std::overflow_error("GDN replay layer/lane extent exceeds int32");
    }
}

void require_region(const TensorRegion& region, DType dtype,
                    const std::array<std::int32_t, 4>& shape, const char* label) {
    if (region.dtype != dtype || region.shape != shape ||
        region.region.alignment != kRecordAlignment) {
        throw std::logic_error(std::string("GDN replay ") + label +
                               " layout does not match its spec");
    }
    const Tensor expected(nullptr, dtype, {shape[0], shape[1], shape[2], shape[3]});
    if (region.region.bytes != expected.bytes()) {
        throw std::logic_error(std::string("GDN replay ") + label +
                               " layout has an inconsistent byte size");
    }
}

void require_disjoint(const TensorRegion& a, const TensorRegion& b) {
    const std::size_t a_begin = a.region.offset;
    const std::size_t b_begin = b.region.offset;
    if (a.region.bytes > std::numeric_limits<std::size_t>::max() - a_begin ||
        b.region.bytes > std::numeric_limits<std::size_t>::max() - b_begin) {
        throw std::overflow_error("GDN replay region end overflows size_t");
    }
    const std::size_t a_end = a_begin + a.region.bytes;
    const std::size_t b_end = b_begin + b.region.bytes;
    if (a_begin < b_end && b_begin < a_end) {
        throw std::logic_error("GDN replay record planes overlap");
    }
}

void validate_layout(const GdnReplayRecordLayout& layout) {
    validate_spec(layout.spec);
    const bool row_slot_major = layout.row_slot_stride_bytes != 0;
    const std::int32_t outer =
        row_slot_major ? layout.spec.layers : checked_outer_extent(layout.spec);
    require_region(layout.conv, DType::BF16,
                   {layout.spec.conv_channels, layout.spec.width, outer, 1}, "conv");
    require_region(layout.key, DType::BF16,
                   {layout.spec.key_dim, layout.spec.qk_heads, layout.spec.width, outer}, "key");
    require_region(layout.value, DType::BF16,
                   {layout.spec.value_dim, layout.spec.value_heads, layout.spec.width, outer},
                   "value");
    require_region(layout.gate, DType::FP32,
                   {layout.spec.gate_rows(), layout.spec.value_heads, layout.spec.width, outer},
                   "gate");
    if (layout.spec.diagonal_gate) {
        require_region(layout.beta, DType::FP32, {layout.spec.value_heads, layout.spec.width, outer, 1},
                       "beta");
    } else if (layout.beta.region.bytes != 0) {
        throw std::logic_error("GDN replay beta plane is planned for a scalar gate");
    }
    if (row_slot_major) {
        const std::size_t row_min = layout.conv.region.bytes + layout.key.region.bytes +
                                    layout.value.region.bytes + layout.gate.region.bytes +
                                    layout.beta.region.bytes;
        if (layout.row_slot_stride_bytes < row_min ||
            (layout.row_slot_stride_bytes % kRecordAlignment) != 0 ||
            layout.row_slot_stride_bytes >
                static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())) {
            throw std::logic_error("GDN replay row_slot_stride_bytes is invalid");
        }
        const std::size_t expected_conv_layer =
            Tensor(nullptr, DType::BF16, {layout.spec.conv_channels, layout.spec.width, 1}).bytes();
        const std::size_t expected_key_layer =
            Tensor(nullptr, DType::BF16,
                   {layout.spec.key_dim, layout.spec.qk_heads, layout.spec.width, 1})
                .bytes();
        const std::size_t expected_value_layer =
            Tensor(nullptr, DType::BF16,
                   {layout.spec.value_dim, layout.spec.value_heads, layout.spec.width, 1})
                .bytes();
        const std::size_t expected_gate_layer =
            Tensor(nullptr, DType::FP32,
                   {layout.spec.gate_rows(), layout.spec.value_heads, layout.spec.width, 1})
                .bytes();
        const std::size_t expected_beta_layer =
            layout.spec.diagonal_gate
                ? Tensor(nullptr, DType::FP32, {layout.spec.value_heads, layout.spec.width, 1})
                      .bytes()
                : 0;
        if (layout.conv_layer_stride_bytes != expected_conv_layer ||
            layout.key_layer_stride_bytes != expected_key_layer ||
            layout.value_layer_stride_bytes != expected_value_layer ||
            layout.gate_layer_stride_bytes != expected_gate_layer ||
            layout.beta_layer_stride_bytes != expected_beta_layer) {
            throw std::logic_error("GDN replay row layer strides do not match spec");
        }
    }
    const bool pending_slot_major = layout.pending_slot_stride_bytes != 0;
    const std::int32_t pending_outer =
        pending_slot_major ? layout.spec.layers : (layout.spec.layers * layout.spec.pending_slots);
    if (layout.spec.pending_slots > 0) {
        require_region(layout.pending_key, DType::BF16,
                       {layout.spec.key_dim, layout.spec.qk_heads, layout.spec.width, pending_outer},
                       "pending key");
        require_region(layout.pending_value, DType::BF16,
                       {layout.spec.value_dim, layout.spec.value_heads, layout.spec.width,
                        pending_outer},
                       "pending value");
        require_region(layout.pending_gate, DType::FP32,
                       {2, layout.spec.value_heads, layout.spec.width, pending_outer},
                       "pending gate");
        require_region(layout.pending_columns, DType::I32, {layout.spec.pending_slots, 1, 1, 1},
                       "pending columns");
        if (pending_slot_major) {
            const std::size_t slot_min =
                layout.pending_key.region.bytes + layout.pending_value.region.bytes +
                layout.pending_gate.region.bytes;
            if (layout.pending_slot_stride_bytes < slot_min ||
                (layout.pending_slot_stride_bytes % kRecordAlignment) != 0 ||
                layout.pending_slot_stride_bytes >
                    static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())) {
                throw std::logic_error("GDN replay pending_slot_stride_bytes is invalid");
            }
        }
    } else if (layout.pending_key.region.bytes != 0 || layout.pending_value.region.bytes != 0 ||
               layout.pending_gate.region.bytes != 0 || layout.pending_columns.region.bytes != 0 ||
               pending_slot_major) {
        throw std::logic_error("GDN replay pending planes are planned without pending lanes");
    }

    std::vector<const TensorRegion*> row_regions{&layout.conv, &layout.key, &layout.value,
                                                 &layout.gate};
    if (layout.spec.diagonal_gate) { row_regions.push_back(&layout.beta); }
    std::vector<const TensorRegion*> regions;
    if (row_slot_major) {
        for (std::size_t i = 0; i < row_regions.size(); ++i) {
            for (std::size_t j = 0; j < i; ++j) {
                require_disjoint(*row_regions[i], *row_regions[j]);
            }
        }
    } else {
        regions = std::move(row_regions);
    }
    if (layout.spec.pending_slots > 0) {
        if (pending_slot_major) {
            regions.push_back(&layout.pending_columns);
            std::vector<const TensorRegion*> slot_regions{
                &layout.pending_key, &layout.pending_value, &layout.pending_gate};
            for (std::size_t i = 0; i < slot_regions.size(); ++i) {
                for (std::size_t j = 0; j < i; ++j) {
                    require_disjoint(*slot_regions[i], *slot_regions[j]);
                }
            }
        } else {
            regions.insert(regions.end(), {&layout.pending_key, &layout.pending_value,
                                           &layout.pending_gate, &layout.pending_columns});
        }
    }
    for (std::size_t i = 0; i < regions.size(); ++i) {
        for (std::size_t j = 0; j < i; ++j) { require_disjoint(*regions[i], *regions[j]); }
    }
}

} // namespace

GdnReplayRecordLayout plan_gdn_replay_records(LayoutBuilder& builder,
                                              const GdnReplayRecordSpec& spec) {
    validate_spec(spec);
    const std::int32_t outer = checked_outer_extent(spec);

    GdnReplayRecordLayout layout;
    layout.spec = spec;
    layout.conv = builder.add_tensor(DType::BF16, {spec.conv_channels, spec.width, outer},
                                     kRecordAlignment, "GDN replay conv records");
    layout.key  = builder.add_tensor(DType::BF16, {spec.key_dim, spec.qk_heads, spec.width, outer},
                                     kRecordAlignment, "GDN replay key records");
    layout.value =
        builder.add_tensor(DType::BF16, {spec.value_dim, spec.value_heads, spec.width, outer},
                           kRecordAlignment, "GDN replay value records");
    layout.gate = builder.add_tensor(DType::FP32,
                                     {spec.gate_rows(), spec.value_heads, spec.width, outer},
                                     kRecordAlignment, "GDN replay gate records");
    if (spec.diagonal_gate) {
        layout.beta = builder.add_tensor(DType::FP32, {spec.value_heads, spec.width, outer},
                                         kRecordAlignment, "GDN replay beta records");
    }
    if (spec.pending_slots > 0) {
        const std::int32_t pending_outer = spec.layers * spec.pending_slots;
        layout.pending_key =
            builder.add_tensor(DType::BF16, {spec.key_dim, spec.qk_heads, spec.width, pending_outer},
                               kRecordAlignment, "GDN deferred fold keys");
        layout.pending_value = builder.add_tensor(
            DType::BF16, {spec.value_dim, spec.value_heads, spec.width, pending_outer},
            kRecordAlignment, "GDN deferred fold values");
        layout.pending_gate =
            builder.add_tensor(DType::FP32, {2, spec.value_heads, spec.width, pending_outer},
                               kRecordAlignment, "GDN deferred fold gates");
        layout.pending_columns = builder.add_tensor(DType::I32, {spec.pending_slots},
                                                    kRecordAlignment, "GDN deferred fold columns");
    }
    return layout;
}

GdnReplayRecordLayout plan_slot_major_gdn_replay_records(LayoutBuilder& builder,
                                                         LayoutBuilder& pending_slot_builder,
                                                         const GdnReplayRecordSpec& spec,
                                                         std::uint32_t pending_floor_slots,
                                                         std::size_t pending_slot_alignment,
                                                         bool pending_zero_floor) {
    if (spec.pending_slots <= 0 || (!pending_zero_floor && pending_floor_slots == 0) ||
        pending_floor_slots >= static_cast<std::uint32_t>(spec.pending_slots)) {
        return plan_gdn_replay_records(builder, spec);
    }
    GdnReplayRecordSpec active_spec = spec;
    active_spec.pending_slots       = 0;
    GdnReplayRecordLayout layout    = plan_gdn_replay_records(builder, active_spec);
    layout.spec                     = spec;
    layout.pending_columns =
        builder.add_tensor(DType::I32, {spec.pending_slots}, kRecordAlignment,
                           "GDN deferred fold columns");
    layout.pending_key = pending_slot_builder.add_tensor(
        DType::BF16, {spec.key_dim, spec.qk_heads, spec.width, spec.layers}, kRecordAlignment,
        "GDN deferred fold slot keys");
    layout.pending_value = pending_slot_builder.add_tensor(
        DType::BF16, {spec.value_dim, spec.value_heads, spec.width, spec.layers}, kRecordAlignment,
        "GDN deferred fold slot values");
    layout.pending_gate = pending_slot_builder.add_tensor(
        DType::FP32, {2, spec.value_heads, spec.width, spec.layers}, kRecordAlignment,
        "GDN deferred fold slot gates");
    const std::size_t align = std::max(pending_slot_alignment, kRecordAlignment);
    layout.pending_slot_stride_bytes =
        pending_slot_builder.finish(align, "GDN deferred fold slot");
    layout.pending_floor_slots = pending_floor_slots;
    layout.pending_zero_floor  = pending_zero_floor && pending_floor_slots == 0;
    layout.pending_key_layer_stride_bytes =
        Tensor(nullptr, DType::BF16, {spec.key_dim, spec.qk_heads, spec.width, 1}).bytes();
    layout.pending_value_layer_stride_bytes =
        Tensor(nullptr, DType::BF16, {spec.value_dim, spec.value_heads, spec.width, 1}).bytes();
    layout.pending_gate_layer_stride_bytes =
        Tensor(nullptr, DType::FP32, {2, spec.value_heads, spec.width, 1}).bytes();
    return layout;
}

GdnReplayRecordLayout plan_row_major_gdn_replay_records(
    LayoutBuilder& builder, LayoutBuilder& row_slot_builder, LayoutBuilder* pending_slot_builder,
    const GdnReplayRecordSpec& spec, std::uint32_t row_floor_slots, std::size_t row_slot_alignment,
    bool row_zero_floor, std::uint32_t pending_floor_slots, std::size_t pending_slot_alignment,
    bool pending_zero_floor) {
    validate_spec(spec);
    GdnReplayRecordLayout layout;
    layout.spec                  = spec;
    const std::int32_t row_outer = spec.layers;
    layout.conv = row_slot_builder.add_tensor(DType::BF16, {spec.conv_channels, spec.width, row_outer},
                                              kRecordAlignment, "GDN replay row conv");
    layout.key  = row_slot_builder.add_tensor(
        DType::BF16, {spec.key_dim, spec.qk_heads, spec.width, row_outer}, kRecordAlignment,
        "GDN replay row keys");
    layout.value = row_slot_builder.add_tensor(
        DType::BF16, {spec.value_dim, spec.value_heads, spec.width, row_outer}, kRecordAlignment,
        "GDN replay row values");
    layout.gate = row_slot_builder.add_tensor(
        DType::FP32, {spec.gate_rows(), spec.value_heads, spec.width, row_outer}, kRecordAlignment,
        "GDN replay row gates");
    if (spec.diagonal_gate) {
        layout.beta = row_slot_builder.add_tensor(
            DType::FP32, {spec.value_heads, spec.width, row_outer}, kRecordAlignment,
            "GDN replay row beta");
    }
    const std::size_t row_align = std::max(row_slot_alignment, kRecordAlignment);
    layout.row_slot_stride_bytes = row_slot_builder.finish(row_align, "GDN replay record row");
    layout.row_floor_slots       = row_floor_slots;
    layout.row_zero_floor        = row_zero_floor && row_floor_slots == 0;
    layout.conv_layer_stride_bytes =
        Tensor(nullptr, DType::BF16, {spec.conv_channels, spec.width, 1}).bytes();
    layout.key_layer_stride_bytes =
        Tensor(nullptr, DType::BF16, {spec.key_dim, spec.qk_heads, spec.width, 1}).bytes();
    layout.value_layer_stride_bytes =
        Tensor(nullptr, DType::BF16, {spec.value_dim, spec.value_heads, spec.width, 1}).bytes();
    layout.gate_layer_stride_bytes =
        Tensor(nullptr, DType::FP32, {spec.gate_rows(), spec.value_heads, spec.width, 1}).bytes();
    layout.beta_layer_stride_bytes =
        spec.diagonal_gate
            ? Tensor(nullptr, DType::FP32, {spec.value_heads, spec.width, 1}).bytes()
            : 0;

    if (spec.pending_slots > 0) {
        layout.pending_columns = builder.add_tensor(DType::I32, {spec.pending_slots},
                                                    kRecordAlignment, "GDN deferred fold columns");
        if (pending_slot_builder != nullptr &&
            (pending_zero_floor ||
             (pending_floor_slots > 0 &&
              pending_floor_slots < static_cast<std::uint32_t>(spec.pending_slots)))) {
            layout.pending_key = pending_slot_builder->add_tensor(
                DType::BF16, {spec.key_dim, spec.qk_heads, spec.width, spec.layers},
                kRecordAlignment, "GDN deferred fold slot keys");
            layout.pending_value = pending_slot_builder->add_tensor(
                DType::BF16, {spec.value_dim, spec.value_heads, spec.width, spec.layers},
                kRecordAlignment, "GDN deferred fold slot values");
            layout.pending_gate = pending_slot_builder->add_tensor(
                DType::FP32, {2, spec.value_heads, spec.width, spec.layers}, kRecordAlignment,
                "GDN deferred fold slot gates");
            const std::size_t pending_align = std::max(pending_slot_alignment, kRecordAlignment);
            layout.pending_slot_stride_bytes =
                pending_slot_builder->finish(pending_align, "GDN deferred fold slot");
            layout.pending_floor_slots             = pending_floor_slots;
            layout.pending_zero_floor              = pending_zero_floor && pending_floor_slots == 0;
            layout.pending_key_layer_stride_bytes  = layout.key_layer_stride_bytes;
            layout.pending_value_layer_stride_bytes = layout.value_layer_stride_bytes;
            layout.pending_gate_layer_stride_bytes = layout.gate_layer_stride_bytes;
        } else {
            const std::int32_t pending_outer = spec.layers * spec.pending_slots;
            layout.pending_key = builder.add_tensor(
                DType::BF16, {spec.key_dim, spec.qk_heads, spec.width, pending_outer},
                kRecordAlignment, "GDN deferred fold keys");
            layout.pending_value = builder.add_tensor(
                DType::BF16, {spec.value_dim, spec.value_heads, spec.width, pending_outer},
                kRecordAlignment, "GDN deferred fold values");
            layout.pending_gate = builder.add_tensor(
                DType::FP32, {2, spec.value_heads, spec.width, pending_outer}, kRecordAlignment,
                "GDN deferred fold gates");
        }
    }
    return layout;
}

std::size_t GdnReplayRecordLayout::payload_bytes() const noexcept {
    return conv.region.bytes + key.region.bytes + value.region.bytes + gate.region.bytes +
           beta.region.bytes + pending_key.region.bytes + pending_value.region.bytes +
           pending_gate.region.bytes + pending_columns.region.bytes;
}

GdnReplayRecords::GdnReplayRecords(DeviceSpan backing, const GdnReplayRecordLayout& layout)
    : GdnReplayRecords(backing, backing, backing, layout) {}

GdnReplayRecords::GdnReplayRecords(DeviceSpan backing, DeviceSpan pending_backing,
                                   const GdnReplayRecordLayout& layout)
    : GdnReplayRecords(backing, backing, pending_backing, layout) {}

GdnReplayRecords::GdnReplayRecords(DeviceSpan backing, DeviceSpan row_backing,
                                   DeviceSpan pending_backing, const GdnReplayRecordLayout& layout)
    : conv(layout.conv.bind(layout.row_slot_stride_bytes != 0 ? row_backing : backing)),
      key(layout.key.bind(layout.row_slot_stride_bytes != 0 ? row_backing : backing)),
      value(layout.value.bind(layout.row_slot_stride_bytes != 0 ? row_backing : backing)),
      gate(layout.gate.bind(layout.row_slot_stride_bytes != 0 ? row_backing : backing)),
      beta(layout.spec.diagonal_gate
               ? layout.beta.bind(layout.row_slot_stride_bytes != 0 ? row_backing : backing)
               : Tensor{}),
      pending_key(layout.spec.pending_slots > 0 ? layout.pending_key.bind(pending_backing)
                                                : Tensor{}),
      pending_value(layout.spec.pending_slots > 0 ? layout.pending_value.bind(pending_backing)
                                                  : Tensor{}),
      pending_gate(layout.spec.pending_slots > 0 ? layout.pending_gate.bind(pending_backing)
                                                 : Tensor{}),
      pending_columns(layout.spec.pending_slots > 0 ? layout.pending_columns.bind(backing)
                                                    : Tensor{}),
      conv_layer_stride_bytes(layout.conv_layer_stride_bytes),
      key_layer_stride_bytes(layout.key_layer_stride_bytes),
      value_layer_stride_bytes(layout.value_layer_stride_bytes),
      gate_layer_stride_bytes(layout.gate_layer_stride_bytes),
      beta_layer_stride_bytes(layout.beta_layer_stride_bytes),
      pending_key_layer_stride_bytes(layout.pending_key_layer_stride_bytes),
      pending_value_layer_stride_bytes(layout.pending_value_layer_stride_bytes),
      pending_gate_layer_stride_bytes(layout.pending_gate_layer_stride_bytes),
      spec(layout.spec) {
    validate_layout(layout);
    if (layout.row_slot_stride_bytes != 0) {
        const auto rewrite_row_3d = [&](Tensor& t) {
            t = Tensor(t.data, t.dtype, {t.ne[0], t.ne[1], spec.record_capacity});
            t.nb[2] = static_cast<std::int64_t>(layout.row_slot_stride_bytes);
        };
        const auto rewrite_row_4d = [&](Tensor& t) {
            t = Tensor(t.data, t.dtype, {t.ne[0], t.ne[1], t.ne[2], spec.record_capacity});
            t.nb[3] = static_cast<std::int64_t>(layout.row_slot_stride_bytes);
        };
        rewrite_row_3d(conv);
        rewrite_row_4d(key);
        rewrite_row_4d(value);
        rewrite_row_4d(gate);
        if (spec.diagonal_gate) { rewrite_row_3d(beta); }
    }
    if (layout.pending_slot_stride_bytes != 0 && layout.spec.pending_slots > 0) {
        const auto rewrite_pending = [&](Tensor& t) {
            t = Tensor(t.data, t.dtype, {t.ne[0], t.ne[1], t.ne[2], spec.pending_slots});
            t.nb[3] = static_cast<std::int64_t>(layout.pending_slot_stride_bytes);
        };
        rewrite_pending(pending_key);
        rewrite_pending(pending_value);
        rewrite_pending(pending_gate);
    }
}

GdnReplayRecords GdnReplayRecords::with_width(std::int32_t width) const {
    if (width <= 0 || width > spec.width) {
        throw std::invalid_argument("GDN replay width exceeds storage");
    }
    auto out         = *this;
    out.spec.width   = width;
    if (row_is_slot_major()) {
        const auto shrink_3d = [&](Tensor& t) {
            const std::int64_t row_stride = t.nb[2];
            t = Tensor(t.data, t.dtype, {t.ne[0], width, spec.record_capacity});
            t.nb[2] = row_stride;
        };
        const auto shrink_4d = [&](Tensor& t) {
            const std::int64_t row_stride = t.nb[3];
            t = Tensor(t.data, t.dtype, {t.ne[0], t.ne[1], width, spec.record_capacity});
            t.nb[3] = row_stride;
        };
        shrink_3d(out.conv);
        shrink_4d(out.key);
        shrink_4d(out.value);
        shrink_4d(out.gate);
        if (spec.diagonal_gate) { shrink_3d(out.beta); }
        return out;
    }
    const auto outer = spec.layers * spec.record_capacity;
    out.conv         = Tensor(conv.data, conv.dtype, {spec.conv_channels, width, outer});
    out.key          = Tensor(key.data, key.dtype, {spec.key_dim, spec.qk_heads, width, outer});
    out.value = Tensor(value.data, value.dtype, {spec.value_dim, spec.value_heads, width, outer});
    out.gate  = Tensor(gate.data, gate.dtype, {spec.gate_rows(), spec.value_heads, width, outer});
    if (spec.diagonal_gate) {
        out.beta = Tensor(beta.data, beta.dtype, {spec.value_heads, width, outer});
    }
    return out;
}

GdnReplayRecordLayer GdnReplayRecords::layer(std::int32_t layer_index, std::int32_t rows) const {
    validate_spec(spec);
    if (layer_index < 0 || layer_index >= spec.layers) {
        throw std::out_of_range("GDN replay layer index out of range");
    }
    if (rows <= 0 || rows > spec.record_capacity) {
        throw std::out_of_range("GDN replay active row count out of range");
    }
    GdnPendingFoldLayer pending;
    if (defers_fold()) {
        if (pending_is_slot_major()) {
            const auto layer_pending = [&](const Tensor& t, std::size_t layer_stride) {
                void* ptr = static_cast<unsigned char*>(t.data) +
                            static_cast<std::size_t>(layer_index) * layer_stride;
                Tensor slice(ptr, t.dtype, {t.ne[0], t.ne[1], t.ne[2], spec.pending_slots});
                slice.nb[3] = t.nb[3];
                return slice;
            };
            pending = GdnPendingFoldLayer{
                .key     = layer_pending(pending_key, pending_key_layer_stride_bytes),
                .value   = layer_pending(pending_value, pending_value_layer_stride_bytes),
                .gate    = layer_pending(pending_gate, pending_gate_layer_stride_bytes),
                .columns = pending_columns,
            };
        } else {
            const std::int32_t pending_begin = layer_index * spec.pending_slots;
            pending = GdnPendingFoldLayer{
                .key     = pending_key.slice(3, pending_begin, spec.pending_slots),
                .value   = pending_value.slice(3, pending_begin, spec.pending_slots),
                .gate    = pending_gate.slice(3, pending_begin, spec.pending_slots),
                .columns = pending_columns,
            };
        }
    }
    if (row_is_slot_major()) {
        const auto layer_row_3d = [&](const Tensor& t, std::size_t layer_stride) {
            void* ptr = static_cast<unsigned char*>(t.data) +
                        static_cast<std::size_t>(layer_index) * layer_stride;
            Tensor slice(ptr, t.dtype, {t.ne[0], t.ne[1], rows});
            slice.nb[2] = t.nb[2];
            return slice;
        };
        const auto layer_row_4d = [&](const Tensor& t, std::size_t layer_stride) {
            void* ptr = static_cast<unsigned char*>(t.data) +
                        static_cast<std::size_t>(layer_index) * layer_stride;
            Tensor slice(ptr, t.dtype, {t.ne[0], t.ne[1], t.ne[2], rows});
            slice.nb[3] = t.nb[3];
            return slice;
        };
        return GdnReplayRecordLayer{
            .conv    = layer_row_3d(conv, conv_layer_stride_bytes),
            .key     = layer_row_4d(key, key_layer_stride_bytes),
            .value   = layer_row_4d(value, value_layer_stride_bytes),
            .gate    = layer_row_4d(gate, gate_layer_stride_bytes),
            .beta    = spec.diagonal_gate ? layer_row_3d(beta, beta_layer_stride_bytes) : Tensor{},
            .pending = pending,
        };
    }
    const std::int32_t outer_begin = layer_index * spec.record_capacity;
    return GdnReplayRecordLayer{
        .conv    = conv.slice(2, outer_begin, rows).view({spec.conv_channels, spec.width, rows}),
        .key     = key.slice(3, outer_begin, rows),
        .value   = value.slice(3, outer_begin, rows),
        .gate    = gate.slice(3, outer_begin, rows),
        .beta    = spec.diagonal_gate ? beta.slice(2, outer_begin, rows) : Tensor{},
        .pending = pending,
    };
}

} // namespace sinfer
