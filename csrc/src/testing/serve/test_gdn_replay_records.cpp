#include "core/limits.h"
#include "core/gdn_replay_records.h"
#include "core/linear_attention_state.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <utility>

namespace {

using AlignedBacking = std::unique_ptr<void, decltype(&std::free)>;

AlignedBacking make_backing(std::size_t bytes) {
    void* data = std::aligned_alloc(256, bytes);
    if (data == nullptr) { throw std::bad_alloc(); }
    return AlignedBacking(data, &std::free);
}

int fail(const char* label) {
    std::cerr << label << '\n';
    return 1;
}

int expect(bool condition, const char* label) {
    if (condition) { return 0; }
    std::cerr << label << '\n';
    return 1;
}

int expect_size(std::size_t actual, std::size_t expected, const char* label) {
    if (actual == expected) { return 0; }
    std::cerr << label << " expected " << expected << ", got " << actual << '\n';
    return 1;
}

int expect_shape(const sinfer::Tensor& tensor, std::int32_t d0, std::int32_t d1, std::int32_t d2,
                 std::int32_t d3, const char* label) {
    if (tensor.ne[0] == d0 && tensor.ne[1] == d1 && tensor.ne[2] == d2 && tensor.ne[3] == d3) {
        return 0;
    }
    std::cerr << label << " shape differs\n";
    return 1;
}

template <class Fn>
int expect_throw(Fn&& fn, const char* label) {
    try {
        fn();
    } catch (const std::exception&) { return 0; }
    std::cerr << label << " did not throw\n";
    return 1;
}

std::size_t record_bytes(const sinfer::GdnReplayRecordSpec& spec) {
    sinfer::LayoutBuilder builder;
    (void)sinfer::plan_gdn_replay_records(builder, spec);
    return builder.finish(256);
}

} // namespace

int main() {
    int failures = 0;

    const sinfer::GdnReplayRecordSpec spec{
        .layers          = 3,
        .record_capacity = 5,
        .width           = 4,
        .conv_channels   = 256,
        .qk_heads        = 2,
        .value_heads     = 6,
        .key_dim         = 128,
        .value_dim       = 128,
    };
    sinfer::LayoutBuilder builder;
    const auto layout       = sinfer::plan_gdn_replay_records(builder, spec);
    const std::size_t bytes = builder.finish(256);
    auto backing            = make_backing(bytes);
    const sinfer::GdnReplayRecords records({backing.get(), bytes}, layout);

    for (const auto width : {1, 2, 4}) {
        const auto compact = records.with_width(width);
        const auto last = compact.layer(2, 5);
        failures += expect_shape(last.conv, 256, width, 5, 1, "compact last layer");
        failures += expect(last.key.is_contiguous() && last.value.is_contiguous() && last.gate.is_contiguous(),
                           "compact replay planes must remain contiguous");
        failures += expect(compact.conv.data == records.conv.data && compact.key.data == records.key.data,
                           "compact replay changed allocation addresses");
        failures += expect(static_cast<std::byte*>(last.conv.data) + last.conv.bytes() <=
                               static_cast<std::byte*>(records.conv.data) + records.conv.bytes(),
                           "compact replay exceeded storage");
    }
    failures += expect_throw([&] { (void)records.with_width(0); }, "zero replay width");
    failures += expect_throw([&] { (void)records.with_width(5); }, "excess replay width");
    failures += expect_shape(records.conv, 256, 4, 15, 1, "conv plane");
    failures += expect_shape(records.key, 128, 2, 4, 15, "key plane");
    failures += expect_shape(records.value, 128, 6, 4, 15, "value plane");
    failures += expect_shape(records.gate, 2, 6, 4, 15, "gate plane");
    failures += expect(records.conv.dtype == sinfer::DType::BF16, "conv dtype differs");
    failures += expect(records.key.dtype == sinfer::DType::BF16, "key dtype differs");
    failures += expect(records.value.dtype == sinfer::DType::BF16, "value dtype differs");
    failures += expect(records.gate.dtype == sinfer::DType::FP32, "gate dtype differs");
    failures += expect(reinterpret_cast<std::uintptr_t>(records.conv.data) % 256 == 0,
                       "conv plane is not aligned");
    failures += expect(reinterpret_cast<std::uintptr_t>(records.key.data) % 256 == 0,
                       "key plane is not aligned");
    failures += expect(reinterpret_cast<std::uintptr_t>(records.value.data) % 256 == 0,
                       "value plane is not aligned");
    failures += expect(reinterpret_cast<std::uintptr_t>(records.gate.data) % 256 == 0,
                       "gate plane is not aligned");
    failures += expect_size(layout.payload_bytes(),
                            records.conv.bytes() + records.key.bytes() + records.value.bytes() +
                                records.gate.bytes(),
                            "record payload bytes");

    const auto layer2 = records.layer(2, 3);
    failures += expect_shape(layer2.conv, 256, 4, 3, 1, "layer conv slice");
    failures += expect_shape(layer2.key, 128, 2, 4, 3, "layer key slice");
    failures += expect_shape(layer2.value, 128, 6, 4, 3, "layer value slice");
    failures += expect_shape(layer2.gate, 2, 6, 4, 3, "layer gate slice");
    failures += expect(
        static_cast<std::byte*>(layer2.conv.data) - static_cast<std::byte*>(records.conv.data) ==
            static_cast<std::ptrdiff_t>(2 * spec.record_capacity * records.conv.nb[2]),
        "layer conv slice offset differs");
    failures += expect(
        static_cast<std::byte*>(layer2.key.data) - static_cast<std::byte*>(records.key.data) ==
            static_cast<std::ptrdiff_t>(2 * spec.record_capacity * records.key.nb[3]),
        "layer key slice offset differs");
    failures += expect_throw([&] { (void)records.layer(-1, 1); }, "negative layer");
    failures += expect_throw([&] { (void)records.layer(3, 1); }, "past-end layer");
    failures += expect_throw([&] { (void)records.layer(0, 0); }, "zero active rows");
    failures += expect_throw([&] { (void)records.layer(0, 6); }, "excess active rows");

    failures += expect_size(record_bytes({.layers          = 48,
                                          .record_capacity = 8,
                                          .width           = 6,
                                          .conv_channels   = 10240,
                                          .qk_heads        = 16,
                                          .value_heads     = 48,
                                          .key_dim         = 128,
                                          .value_dim       = 128}),
                            85819392, "48-layer T6 capacity");
    failures += expect_size(record_bytes({.layers          = 30,
                                          .record_capacity = 8,
                                          .width           = 6,
                                          .conv_channels   = 8192,
                                          .qk_heads        = 16,
                                          .value_heads     = 32,
                                          .key_dim         = 128,
                                          .value_dim       = 128}),
                            41656320, "30-layer T6 capacity");
    failures += expect_size(record_bytes({.layers          = 30,
                                          .record_capacity = 8,
                                          .width           = 16,
                                          .conv_channels   = 8192,
                                          .qk_heads        = 16,
                                          .value_heads     = 32,
                                          .key_dim         = 128,
                                          .value_dim       = 128}),
                            111083520, "30-layer T16 capacity");

    // One record row per lane, so the bound is the batch ceiling (#85), not eight.
    failures += expect_throw(
        [&] {
            sinfer::LayoutBuilder invalid;
            (void)sinfer::plan_gdn_replay_records(
                invalid, {.layers          = 1,
                          .record_capacity = sinfer::kMaximumBatchColumns + 1,
                          .width           = 2,
                          .conv_channels   = 1,
                          .qk_heads        = 1,
                          .value_heads     = 1,
                          .key_dim         = 1,
                          .value_dim       = 1});
        },
        "record capacity above the batch ceiling");

    {
        // ...and the ceiling itself plans: speculation runs at serving concurrency.
        sinfer::LayoutBuilder ceiling;
        const auto planned = sinfer::plan_gdn_replay_records(
            ceiling, {.layers          = 1,
                      .record_capacity = sinfer::kMaximumBatchColumns,
                      .width           = 2,
                      .conv_channels   = 64,
                      .qk_heads        = 1,
                      .value_heads     = 1,
                      .key_dim         = 64,
                      .value_dim       = 64});
        failures += expect_size(static_cast<std::size_t>(planned.spec.record_capacity),
                                static_cast<std::size_t>(sinfer::kMaximumBatchColumns),
                                "batch-ceiling record capacity");
    }

    sinfer::LayoutBuilder state_builder;
    const auto state_layout = sinfer::plan_linear_attention_state_pool(
        state_builder, {.layers         = 3,
                        .conv_channels  = 256,
                        .conv_width     = 3,
                        .value_heads    = 6,
                        .value_head_dim = 128,
                        .key_head_dim   = 128,
                        .slot_count     = 7,
                        .conv_dtype     = sinfer::DType::BF16});
    const std::size_t state_bytes = state_builder.finish(256);
    auto state_backing            = make_backing(state_bytes);
    sinfer::LinearAttentionStatePool state({state_backing.get(), state_bytes}, state_layout);
    const auto all = state.all_layers_view();
    failures += expect(all.conv_layer0.data == state.conv[0].data, "conv layer-0 base differs");
    failures += expect(all.recurrent_layer0.data == state.recurrent[0].data,
                       "recurrent layer-0 base differs");
    failures += expect_size(static_cast<std::size_t>(all.conv_layer_stride_bytes),
                            static_cast<std::byte*>(state.conv[1].data) -
                                static_cast<std::byte*>(state.conv[0].data),
                            "conv layer stride");
    failures += expect_size(static_cast<std::size_t>(all.recurrent_layer_stride_bytes),
                            static_cast<std::byte*>(state.recurrent[1].data) -
                                static_cast<std::byte*>(state.recurrent[0].data),
                            "recurrent layer stride");
    failures +=
        expect_size(static_cast<std::size_t>(all.spec.slot_count), 7, "all-layer slot count");
    failures += expect_size(static_cast<std::size_t>(records.spec.record_capacity), 5,
                            "independent record capacity");

    const sinfer::Tensor saved = state.conv[1];
    state.conv[1].data         = state.conv[0].data;
    failures += expect_throw([&] { (void)state.all_layers_view(); }, "invalid layer stride");
    state.conv[1] = saved;

    // Row-major VMM layout: non-pending replay planes live per record_slot in row_backing with
    // zero floor reservation, preserving per-layer and per-slot strides across with_width/layer.
    {
        sinfer::LayoutBuilder arena_builder;
        sinfer::LayoutBuilder row_builder;
        sinfer::LayoutBuilder pending_builder;
        auto rm_spec          = spec;
        rm_spec.pending_slots = 4;
        const auto rm_layout = sinfer::plan_row_major_gdn_replay_records(
            arena_builder, row_builder, &pending_builder, rm_spec,
            0U, 256, true, 0U, 256, true);
        failures += expect(rm_layout.row_slot_stride_bytes != 0, "row-major layout must be slot-major");
        failures += expect_size(rm_layout.row_reservation_bytes(), 0,
                                "zero-floor row-major reservation");
        failures += expect_size(rm_layout.pending_reservation_bytes(), 0,
                                "zero-floor pending reservation");
        const std::size_t arena_bytes = arena_builder.finish(256);
        const std::size_t row_bytes =
            rm_layout.row_slot_stride_bytes * static_cast<std::size_t>(rm_spec.record_capacity);
        const std::size_t pend_bytes =
            rm_layout.pending_slot_stride_bytes * static_cast<std::size_t>(rm_spec.pending_slots);
        auto rm_arena = make_backing(arena_bytes);
        auto rm_rows  = make_backing(row_bytes);
        auto rm_pend  = make_backing(pend_bytes);
        const sinfer::GdnReplayRecords rm_records(
            {rm_arena.get(), arena_bytes}, {rm_rows.get(), row_bytes},
            {rm_pend.get(), pend_bytes}, rm_layout);
        const auto compact = rm_records.with_width(2);
        const auto l1      = compact.layer(1, 3);
        failures += expect_shape(l1.conv, 256, 2, 3, 1, "row-major compact layer 1 shape");
        failures += expect(!l1.conv.is_contiguous(),
                           "row-major compact multi-row view must keep strided nb[2]");
        failures += expect_size(static_cast<std::size_t>(l1.conv.nb[2]),
                                rm_layout.row_slot_stride_bytes,
                                "row-major conv slot stride matches row_slot_stride_bytes");
        failures += expect_size(static_cast<std::size_t>(l1.key.nb[3]),
                                rm_layout.row_slot_stride_bytes,
                                "row-major key slot stride matches row_slot_stride_bytes");
        failures += expect_size(static_cast<std::size_t>(l1.value.nb[3]),
                                rm_layout.row_slot_stride_bytes,
                                "row-major value slot stride matches row_slot_stride_bytes");
        failures += expect_size(static_cast<std::size_t>(l1.gate.nb[3]),
                                rm_layout.row_slot_stride_bytes,
                                "row-major gate slot stride matches row_slot_stride_bytes");
        const auto l1_single = compact.layer(1, 1);
        failures += expect(l1_single.conv.is_contiguous() && l1_single.key.is_contiguous(),
                           "row-major single-row view stays contiguous");

        // Diagonal-gate row-major layout carries beta with nb[2] == row_slot_stride_bytes.
        sinfer::LayoutBuilder diag_arena_builder;
        sinfer::LayoutBuilder diag_row_builder;
        auto diag_spec          = spec;
        diag_spec.diagonal_gate = true;
        diag_spec.pending_slots = 0;
        const auto diag_layout  = sinfer::plan_row_major_gdn_replay_records(
            diag_arena_builder, diag_row_builder, nullptr, diag_spec, 0U, 256, true, 0U, 256,
            false);
        const std::size_t diag_arena_bytes = diag_arena_builder.finish(256);
        const std::size_t diag_row_bytes =
            diag_layout.row_slot_stride_bytes * static_cast<std::size_t>(diag_spec.record_capacity);
        auto diag_arena = make_backing(diag_arena_bytes);
        auto diag_rows  = make_backing(diag_row_bytes);
        const sinfer::GdnReplayRecords diag_records(
            {diag_arena.get(), diag_arena_bytes}, {diag_rows.get(), diag_row_bytes},
            {diag_arena.get(), diag_arena_bytes}, diag_layout);
        const auto diag_l1 = diag_records.with_width(2).layer(1, 3);
        failures += expect_size(static_cast<std::size_t>(diag_l1.beta.nb[2]),
                                diag_layout.row_slot_stride_bytes,
                                "row-major diagonal beta slot stride matches row_slot_stride_bytes");
    }

    return failures == 0 ? 0 : fail("GDN replay record storage test failed");
}
