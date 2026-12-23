#include "ops/gdn_input_proj/fp8/fp8_gdn_conv_plan.h"

#include "core/device.h"
#include "ops/gdn_input_proj/fp8/fp8_gdn_input_output.cuh"
#include "ops/linear/fp8/fp8_config.h"
#include "ops/linear/fp8/fp8_gemv.cuh"
#include "ops/linear/fp8/fp8_small_t.cuh"

#include <array>
#include <cstddef>
#include <stdexcept>
#include <utility>

namespace sinfer::ops::detail {
namespace {

using Geometry = Fp8GdnInputGeometry;

using SnapshotLaunch = void (*)(const Tensor&, const Weight&, const Tensor&, Tensor&, const Tensor&,
                                const Tensor&, const Tensor&, Tensor&, Tensor&, Tensor&, Tensor&,
                                cudaStream_t);
using RecordLaunch   = void (*)(const Tensor&, const Weight&, const Tensor&, const Tensor&,
                              const Tensor&, const Tensor&, Tensor&, Tensor&, Tensor&, Tensor&,
                              Tensor&, cudaStream_t);

template <int ActiveTokens, class Publish>
void launch_small_t(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                    const Tensor& conv_states, const Tensor& valid_columns,
                    const Tensor& initial_slot, Tensor& query, Tensor& key, Tensor& value,
                    Tensor& z, Publish publish, cudaStream_t stream) {
    using Schedule = typename Fp8LinearSmallTProductionSchedule<Geometry, ActiveTokens>::Type;
    static_assert(Schedule::kTokenTile == ActiveTokens);
    constexpr int kBlocks = Geometry::kOutputRows / Schedule::kRowsPerCta;
    using Output          = Fp8GdnConvOutput<ActiveTokens, Publish, 2048, 2048, 6144, 6144>;
    fp8_small_t_kernel<Geometry, ActiveTokens, Schedule, Output, Fp8IdentityEpilogue,
                       Fp8GemvIdentityRows, false, Fp8SmallTFinalization::RowVector>
        <<<kBlocks, Schedule::kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const std::uint8_t*>(weight.qdata),
            static_cast<const __nv_bfloat16*>(weight.scales),
            make_fp8_gdn_conv_output<ActiveTokens, 2048, 2048, 6144, 6144>(
                conv_weight, conv_states, valid_columns, initial_slot, query, key, value, z,
                publish));
    CUDA_CHECK(cudaGetLastError());
}

template <int ActiveTokens>
void launch_snapshot_small_t(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                             Tensor& conv_states, const Tensor& valid_columns,
                             const Tensor& initial_slot, const Tensor& snapshot_base_slot,
                             Tensor& query, Tensor& key, Tensor& value, Tensor& z,
                             cudaStream_t stream) {
    launch_small_t<ActiveTokens>(
        x, weight, conv_weight, conv_states, valid_columns, initial_slot, query, key, value, z,
        SnapshotHistoryPublish{static_cast<__nv_bfloat16*>(conv_states.data),
                               static_cast<const std::int32_t*>(snapshot_base_slot.data),
                               10240,
                               conv_states.nb[2] / static_cast<std::int64_t>(sizeof(__nv_bfloat16))},
        stream);
}

template <int ActiveTokens>
void launch_record_small_t(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                           const Tensor& conv_states, const Tensor& valid_columns,
                           const Tensor& initial_slot, Tensor& conv_record, Tensor& query,
                           Tensor& key, Tensor& value, Tensor& z, cudaStream_t stream) {
    launch_small_t<ActiveTokens>(x, weight, conv_weight, conv_states, valid_columns, initial_slot,
                                 query, key, value, z,
                                 RecordColumnPublish{static_cast<__nv_bfloat16*>(conv_record.data),
                                                     10240, ActiveTokens},
                                 stream);
}

template <class Geo, std::int32_t ValueRows, std::int32_t ZRows>
void launch_snapshot_decode_shape(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                                  Tensor& conv_states, const Tensor& valid_columns,
                                  const Tensor& initial_slot, const Tensor& snapshot_base_slot,
                                  Tensor& query, Tensor& key, Tensor& value, Tensor& z,
                                  cudaStream_t stream) {
    using Schedule        = typename Fp8LinearDecodeProductionSchedule<Geo>::Type;
    constexpr int kBlocks = Geo::kOutputRows / Schedule::kRowsPerCta;
    constexpr std::int32_t kChannels = 2048 + 2048 + ValueRows;
    fp8_gemv_kernel<Geo, Schedule><<<kBlocks, Schedule::kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const std::uint8_t*>(weight.qdata),
        static_cast<const __nv_bfloat16*>(weight.scales),
        make_fp8_gdn_conv_output<1, 2048, 2048, ValueRows, ZRows>(
            conv_weight, conv_states, valid_columns, initial_slot, query, key, value, z,
            SnapshotHistoryPublish{static_cast<__nv_bfloat16*>(conv_states.data),
                                   static_cast<const std::int32_t*>(snapshot_base_slot.data),
                                   kChannels,
                                   conv_states.nb[2] /
                                       static_cast<std::int64_t>(sizeof(__nv_bfloat16))}));
    CUDA_CHECK(cudaGetLastError());
}

template <std::size_t... Offsets>
constexpr auto make_snapshot_launchers(std::index_sequence<Offsets...>) {
    return std::array<SnapshotLaunch, sizeof...(Offsets)>{
        &launch_snapshot_small_t<kFp8FirstSmallT + static_cast<int>(Offsets)>...};
}

template <std::size_t... Offsets>
constexpr auto make_record_launchers(std::index_sequence<Offsets...>) {
    return std::array<RecordLaunch, sizeof...(Offsets)>{
        &launch_record_small_t<kFp8FirstSmallT + static_cast<int>(Offsets)>...};
}

constexpr auto kSnapshotLaunchers = make_snapshot_launchers(
    std::make_index_sequence<kFp8LinearSmallTMax<Geometry> - kFp8FirstSmallT + 1>{});
constexpr auto kRecordLaunchers = make_record_launchers(
    std::make_index_sequence<kFp8LinearSmallTMax<Geometry> - kFp8FirstSmallT + 1>{});

} // namespace

void fp8_gdn_snapshot_fused_launch(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                                   Tensor& conv_states, const Tensor& valid_columns,
                                   const Tensor& initial_slot, const Tensor& snapshot_base_slot,
                                   Tensor& query, Tensor& key, Tensor& value, Tensor& z,
                                   cudaStream_t stream) {
    if (weight.n == Fp8Qwen4GdnInputGeometry::kOutputRows &&
        weight.k == Fp8Qwen4GdnInputGeometry::kInputRows) {
        if (x.ne[2] != 1 || x.ne[1] != 1) {
            throw std::invalid_argument("fp8 qwen4 GDN snapshot fused: supports B=1, W=1 only");
        }
        launch_snapshot_decode_shape<Fp8Qwen4GdnInputGeometry, 4096, 4096>(
            x, weight, conv_weight, conv_states, valid_columns, initial_slot, snapshot_base_slot,
            query, key, value, z, stream);
        return;
    }
    if (x.ne[2] != 1 || x.ne[1] <= 0 || x.ne[1] > kFp8LinearSmallTMax<Geometry>) {
        throw std::invalid_argument("fp8 GDN snapshot fused: unsupported B/W");
    }
    if (x.ne[1] == 1) {
        launch_snapshot_decode_shape<Geometry, 6144, 6144>(
            x, weight, conv_weight, conv_states, valid_columns, initial_slot, snapshot_base_slot,
            query, key, value, z, stream);
        return;
    }
    kSnapshotLaunchers[static_cast<std::size_t>(x.ne[1] - kFp8FirstSmallT)](
        x, weight, conv_weight, conv_states, valid_columns, initial_slot, snapshot_base_slot, query,
        key, value, z, stream);
}

void fp8_gdn_record_fused_launch(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                                 const Tensor& conv_states, const Tensor& valid_columns,
                                 const Tensor& initial_slot, Tensor& conv_record, Tensor& query,
                                 Tensor& key, Tensor& value, Tensor& z, cudaStream_t stream) {
    if (weight.n != Geometry::kOutputRows || weight.k != Geometry::kInputRows ||
        x.ne[2] != 1 || x.ne[1] < kFp8FirstSmallT || x.ne[1] > kFp8LinearSmallTMax<Geometry>) {
        throw std::invalid_argument("fp8 GDN record fused: unsupported shape or B/W");
    }
    kRecordLaunchers[static_cast<std::size_t>(x.ne[1] - kFp8FirstSmallT)](
        x, weight, conv_weight, conv_states, valid_columns, initial_slot, conv_record, query, key,
        value, z, stream);
}

} // namespace sinfer::ops::detail
