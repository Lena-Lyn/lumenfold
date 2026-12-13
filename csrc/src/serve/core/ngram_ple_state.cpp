#include "core/ngram_ple_state.h"

#include "core/device.h"

#include <cuda.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace sinfer {
namespace {

constexpr std::size_t kArenaAlign = 256;

void validate_slot(const NgramPleStatePool& pool, std::int32_t slot, const char* label) {
    if (pool.empty()) { throw std::logic_error(std::string(label) + " on an empty PLE pool"); }
    if (slot < 0 || slot >= pool.slot_count()) {
        throw std::out_of_range(std::string(label) + " slot out of range");
    }
}

void validate_spec(const NgramPleStatePoolSpec& spec) {
    if (spec.history_tokens <= 0 || spec.conv_history <= 0 || spec.channels <= 0 ||
        spec.slot_count <= 0 || spec.snapshot_width < 0) {
        throw std::invalid_argument("NgramPleStatePool spec must be positive");
    }
}

NgramPleStatePoolLayout plan_pool_impl(LayoutBuilder& builder, const NgramPleStatePoolSpec& spec,
                                       std::int32_t layout_slots, const char* label_prefix) {
    validate_spec(spec);
    const Tensor history_shape(nullptr, DType::I32, {spec.history_tokens, layout_slots});
    const Tensor conv_shape(nullptr, DType::BF16,
                            {spec.conv_history, spec.channels, layout_slots});
    NgramPleStatePoolLayout layout;
    layout.spec    = spec;
    layout.history = builder.add(history_shape.bytes(), kArenaAlign,
                                 std::string(label_prefix) + " token history");
    layout.conv    = builder.add(conv_shape.bytes(), kArenaAlign,
                                 std::string(label_prefix) + " conv history");
    if (spec.snapshot_width > 0) {
        const auto columns = static_cast<std::size_t>(spec.snapshot_width);
        layout.history_snapshots = builder.add(
            history_shape.bytes() * columns, kArenaAlign,
            std::string(label_prefix) + " token history per speculative column");
        layout.conv_snapshots = builder.add(
            conv_shape.bytes() * columns, kArenaAlign,
            std::string(label_prefix) + " conv history per speculative column");
    }
    return layout;
}

} // namespace

NgramPleStatePoolLayout plan_ngram_ple_state_pool(LayoutBuilder& builder,
                                                  const NgramPleStatePoolSpec& spec) {
    return plan_pool_impl(builder, spec, spec.slot_count, "PLE");
}

NgramPleStatePoolLayout plan_slot_major_ngram_ple_state_pool(LayoutBuilder& slot_builder,
                                                             const NgramPleStatePoolSpec& spec) {
    return plan_pool_impl(slot_builder, spec, 1, "PLE slot");
}

NgramPleStatePool::NgramPleStatePool(DeviceSpan backing, const NgramPleStatePoolLayout& layout)
    : spec(layout.spec) {
    validate_spec(spec);
    const bool slot_major = layout.is_slot_major();
    if (slot_major) {
        const Tensor one_history(nullptr, DType::I32, {spec.history_tokens, 1});
        const Tensor one_conv(nullptr, DType::BF16, {spec.conv_history, spec.channels, 1});
        std::size_t slot_end = std::max(layout.history.offset + one_history.bytes(),
                                        layout.conv.offset + one_conv.bytes());
        if (spec.snapshot_width > 0) {
            const Tensor one_hsnap(nullptr, DType::I32,
                                   {spec.history_tokens, spec.snapshot_width, 1});
            const Tensor one_csnap(nullptr, DType::BF16,
                                   {spec.conv_history, spec.channels, spec.snapshot_width, 1});
            slot_end = std::max(slot_end, layout.history_snapshots.offset + one_hsnap.bytes());
            slot_end = std::max(slot_end, layout.conv_snapshots.offset + one_csnap.bytes());
        }
        if (layout.slot_stride_bytes < slot_end || (layout.slot_stride_bytes % kArenaAlign) != 0 ||
            layout.slot_stride_bytes >
                static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()) /
                    static_cast<std::size_t>(spec.slot_count)) {
            throw std::logic_error("NgramPleStatePool slot_stride_bytes is invalid");
        }
        const std::size_t required_backing =
            static_cast<std::size_t>(spec.slot_count - 1) * layout.slot_stride_bytes + slot_end;
        if (backing.bytes < required_backing) {
            throw std::out_of_range("NgramPleStatePool slot-major backing is too small");
        }
    }

    history = Tensor(layout.history.bind(backing).data, DType::I32,
                     {spec.history_tokens, spec.slot_count});
    conv_state = Tensor(layout.conv.bind(backing).data, DType::BF16,
                        {spec.conv_history, spec.channels, spec.slot_count});
    if (spec.snapshot_width > 0) {
        history_snapshots = Tensor(layout.history_snapshots.bind(backing).data, DType::I32,
                                   {spec.history_tokens, spec.snapshot_width, spec.slot_count});
        conv_snapshots    = Tensor(layout.conv_snapshots.bind(backing).data, DType::BF16,
                                   {spec.conv_history, spec.channels, spec.snapshot_width,
                                    spec.slot_count});
    }
    if (slot_major) {
        const auto slot_stride  = static_cast<std::int64_t>(layout.slot_stride_bytes);
        const auto total_stride = slot_stride * spec.slot_count;
        history.nb[1]           = slot_stride;
        history.nb[2]           = total_stride;
        history.nb[3]           = total_stride;
        conv_state.nb[2]        = slot_stride;
        conv_state.nb[3]        = total_stride;
        if (spec.snapshot_width > 0) {
            history_snapshots.nb[2] = slot_stride;
            history_snapshots.nb[3] = total_stride;
            conv_snapshots.nb[3]    = slot_stride;
        }
    }
}

Tensor NgramPleStatePool::history_slot(std::int32_t slot) const {
    validate_slot(*this, slot, "NgramPleStatePool history_slot");
    if (slot >= spec.slot_count) {
        const auto* checkpoint = checkpoint_slots.at(slot - spec.slot_count);
        if (!checkpoint) { throw std::logic_error("PLE checkpoint is not allocated"); }
        return checkpoint->history_slot(0);
    }
    return history.slice(1, slot, 1);
}

Tensor NgramPleStatePool::conv_slot(std::int32_t slot) const {
    validate_slot(*this, slot, "NgramPleStatePool conv_slot");
    if (slot >= spec.slot_count) {
        const auto* checkpoint = checkpoint_slots.at(slot - spec.slot_count);
        if (!checkpoint) { throw std::logic_error("PLE checkpoint is not allocated"); }
        return checkpoint->conv_slot(0);
    }
    return conv_state.slice(2, slot, 1);
}

void NgramPleStatePool::copy_slot(std::int32_t src, std::int32_t dst, cudaStream_t stream) {
    validate_slot(*this, src, "NgramPleStatePool copy_slot source");
    validate_slot(*this, dst, "NgramPleStatePool copy_slot destination");
    if (src == dst) { return; }
    const Tensor history_src = history_slot(src);
    const Tensor history_dst = history_slot(dst);
    CUDA_CHECK(cudaMemcpyAsync(history_dst.data, history_src.data, history_src.bytes(),
                               cudaMemcpyDeviceToDevice, stream));
    const Tensor conv_src = conv_slot(src);
    const Tensor conv_dst = conv_slot(dst);
    CUDA_CHECK(cudaMemcpyAsync(conv_dst.data, conv_src.data, conv_src.bytes(),
                               cudaMemcpyDeviceToDevice, stream));
}

void NgramPleStatePool::commit_snapshot(std::int32_t slot, std::int32_t column,
                                        cudaStream_t stream) {
    if (empty() || spec.snapshot_width <= 0) {
        throw std::logic_error("NgramPleStatePool commit_snapshot: the pool keeps no snapshots");
    }
    if (slot < 0 || slot >= spec.slot_count || column < 0 || column >= spec.snapshot_width) {
        throw std::out_of_range("NgramPleStatePool commit_snapshot: slot or column out of range");
    }
    const Tensor history_dst = history_slot(slot);
    const Tensor conv_dst    = conv_slot(slot);
    const auto* history_ptr =
        static_cast<const std::uint8_t*>(history_snapshots.data) +
        static_cast<std::int64_t>(slot) * history_snapshots.nb[2] +
        static_cast<std::int64_t>(column) * history_snapshots.nb[1];
    CUDA_CHECK(cudaMemcpyAsync(history_dst.data, history_ptr, history_dst.bytes(),
                               cudaMemcpyDeviceToDevice, stream));
    const auto* conv_ptr =
        static_cast<const std::uint8_t*>(conv_snapshots.data) +
        static_cast<std::int64_t>(slot) * conv_snapshots.nb[3] +
        static_cast<std::int64_t>(column) * conv_snapshots.nb[2];
    CUDA_CHECK(cudaMemcpyAsync(conv_dst.data, conv_ptr, conv_dst.bytes(),
                               cudaMemcpyDeviceToDevice, stream));
}

void NgramPleStatePool::reset_slot(std::int32_t slot, cudaStream_t stream) {
    validate_slot(*this, slot, "NgramPleStatePool reset_slot");
    // A 32-bit fill (the driver API has one) keeps the reset capturable: no host memory is
    // read at execution time.
    const Tensor history_slot = this->history_slot(slot);
    const CUresult status =
        cuMemsetD32Async(reinterpret_cast<CUdeviceptr>(history_slot.data),
                         static_cast<unsigned int>(spec.eos_token),
                         static_cast<std::size_t>(spec.history_tokens), stream);
    if (status != CUDA_SUCCESS) {
        throw std::runtime_error("NgramPleStatePool reset_slot: cuMemsetD32Async failed");
    }
    const Tensor conv_slot = this->conv_slot(slot);
    CUDA_CHECK(cudaMemsetAsync(conv_slot.data, 0, conv_slot.bytes(), stream));
}

} // namespace sinfer
