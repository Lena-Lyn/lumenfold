#include "ops/linear/w8/w8_launch.h"

#include "core/device.h"
#include "ops/linear/w8/w8_config.h"
#include "ops/linear/w8/w8_small_t_mma.cuh"

#include <array>
#include <cstddef>
#include <stdexcept>
#include <utility>

namespace sinfer::ops::detail {
namespace {

template <class Geometry, int ActiveTokens>
void launch_exact(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    using Schedule = typename W8LinearSmallTProductionSchedule<Geometry, ActiveTokens>::Type;
    static_assert((Geometry::kOutputRows % Schedule::kRowsPerCta) == 0);
    static_assert((Geometry::kInputRows % Schedule::kGroupK) == 0);

    const W8ContiguousOutput output{static_cast<__nv_bfloat16*>(out.data), Geometry::kOutputRows};
    constexpr int kBlocks = Geometry::kOutputRows / Schedule::kRowsPerCta;
    w8_small_t_mma_kernel<Geometry, ActiveTokens, Schedule>
        <<<kBlocks, Schedule::kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const std::uint8_t*>(weight.qdata),
            static_cast<const std::uint8_t*>(weight.scales), output);
    CUDA_CHECK(cudaGetLastError());
}

template <class Geometry, class Schedule>
void launch_tile_grid(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    static_assert((Geometry::kOutputRows % Schedule::kRowsPerCta) == 0);
    static_assert((Geometry::kInputRows % Schedule::kGroupK) == 0);

    const std::int32_t t = x.ne[1];
    const W8ContiguousOutput output{static_cast<__nv_bfloat16*>(out.data), Geometry::kOutputRows};
    const dim3 grid(static_cast<unsigned>(Geometry::kOutputRows / Schedule::kRowsPerCta),
                    static_cast<unsigned>((t + Schedule::kTileTokens - 1) / Schedule::kTileTokens),
                    1u);
    w8_small_t_mma_kernel<Geometry, Schedule::kTileTokens, Schedule, W8ContiguousOutput,
                          W8SmallTMmaStoreEpilogue, W8SmallTMmaIdentityRows, false, true>
        <<<grid, Schedule::kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const std::uint8_t*>(weight.qdata),
            static_cast<const std::uint8_t*>(weight.scales), output, {}, {}, t);
    CUDA_CHECK(cudaGetLastError());
}

template <class Geometry, int First, std::size_t... Offsets>
constexpr auto make_launchers(std::index_sequence<Offsets...>) {
    return std::array<W8Launch, sizeof...(Offsets)>{
        &launch_exact<Geometry, First + static_cast<int>(Offsets)>...};
}

constexpr auto kVocabularyLaunchers =
    make_launchers<W8VocabularyProjectionGeometry, kW8VocabularyFirstSmallT>(
        std::make_index_sequence<kW8VocabularyLastSmallT - kW8VocabularyFirstSmallT + 1>{});
constexpr auto kMtpInputLaunchers =
    make_launchers<W8MtpInputProjectionGeometry, kW8MtpInputFirstSmallT>(
        std::make_index_sequence<kW8MtpInputLastSmallT - kW8MtpInputFirstSmallT + 1>{});
constexpr auto kMtpAttentionLaunchers =
    make_launchers<W8MtpAttentionProjectionGeometry, kW8MtpAttentionFirstSmallT>(
        std::make_index_sequence<kW8MtpAttentionLastSmallT - kW8MtpAttentionFirstSmallT + 1>{});
constexpr auto kMtpAttentionOutputLaunchers =
    make_launchers<W8MtpAttentionOutputGeometry, kW8MtpAttentionOutputFirstSmallT>(
        std::make_index_sequence<kW8MtpAttentionOutputLastSmallT -
                                 kW8MtpAttentionOutputFirstSmallT + 1>{});
constexpr auto kMtpGateUpLaunchers =
    make_launchers<W8MtpGateUpProjectionGeometry, kW8MtpGateUpFirstSmallT>(
        std::make_index_sequence<kW8MtpGateUpLastSmallT - kW8MtpGateUpFirstSmallT + 1>{});
constexpr auto kMtpDownLaunchers =
    make_launchers<W8MtpDownProjectionGeometry, kW8MtpDownFirstSmallT>(
        std::make_index_sequence<kW8MtpDownLastSmallT - kW8MtpDownFirstSmallT + 1>{});
constexpr auto k35bMtpProjectionLaunchers = make_launchers<W835bMtpProjectionGeometry,
                                                           kW835bMtpProjectionFirstSmallT>(
    std::make_index_sequence<kW835bMtpProjectionLastSmallT - kW835bMtpProjectionFirstSmallT + 1>{});

// lumenfold vendor patch (PATCHES.md #29): small-target vocabulary heads,
// T=17..32 only (see w8_config.h).
using SmallVocabSeq =
    std::make_index_sequence<kW8SmallVocabLastSmallT - kW8SmallVocabFirstSmallT + 1>;
using Q2bDecodeSeq =
    std::make_index_sequence<kW8Q2bDecodeLastSmallT - kW8Q2bDecodeFirstSmallT + 1>;
using Q2bTile8Seq =
    std::make_index_sequence<kW8Q2bTile8LastSmallT - kW8Q2bTile8FirstSmallT + 1>;
using Q2bFullSeq =
    std::make_index_sequence<kW8Q2bFullLastSmallT - kW8Q2bFullFirstSmallT + 1>;
constexpr auto kQ4bVocabularyLaunchers =
    make_launchers<W8Q4bVocabularyGeometry, kW8SmallVocabFirstSmallT>(SmallVocabSeq{});
constexpr auto kQ2bVocabularyLaunchers =
    make_launchers<W8Q2bVocabularyGeometry, kW8Q2bFullFirstSmallT>(Q2bFullSeq{});
constexpr auto kQ08VocabularyLaunchers =
    make_launchers<W8Q08VocabularyGeometry, kW8SmallVocabFirstSmallT>(SmallVocabSeq{});
constexpr auto kQ2bDraftLaunchers =
    make_launchers<W8Q2bDraftGeometry, kW8Q2bFullFirstSmallT>(Q2bFullSeq{});
constexpr auto kQ2bAttnQkgvLaunchers =
    make_launchers<W8Q2bAttnQkgvGeometry, kW8Q2bFullFirstSmallT>(Q2bFullSeq{});
constexpr auto kQ2bGdnQkvzLaunchers =
    make_launchers<W8Q2bGdnQkvzGeometry, kW8Q2bFullFirstSmallT>(Q2bFullSeq{});
constexpr auto kQ2bSharedDownLaunchers =
    make_launchers<W8Q2bSharedDownGeometry, kW8Q2bTile8FirstSmallT>(Q2bTile8Seq{});
constexpr auto kQ2bDflashDownLaunchers =
    make_launchers<W8Q2bDflashDownGeometry, kW8Q2bDecodeFirstSmallT>(Q2bDecodeSeq{});
constexpr auto kQ2bDflashFeatLaunchers =
    make_launchers<W8Q2bDflashFeatGeometry, kW8Q2bDecodeFirstSmallT>(Q2bDecodeSeq{});
constexpr auto kQ2bDflashQkvLaunchers =
    make_launchers<W8Q2bDflashQkvGeometry, kW8Q2bTile8FirstSmallT>(Q2bTile8Seq{});
constexpr auto kQ2bDflashQkv3kLaunchers =
    make_launchers<W8Q2bDflashQkv3kGeometry, kW8Q2bTile8FirstSmallT>(Q2bTile8Seq{});
constexpr auto kQ2bSquareLaunchers =
    make_launchers<W8Q2bSquareGeometry, kW8Q2bTile8FirstSmallT>(Q2bTile8Seq{});
constexpr auto kQ2bHalfLaunchers =
    make_launchers<W8Q2bHalfGeometry, kW8Q2bTile8FirstSmallT>(Q2bTile8Seq{});
constexpr auto kQ2bQuarterLaunchers =
    make_launchers<W8Q2bQuarterGeometry, kW8Q2bTile8FirstSmallT>(Q2bTile8Seq{});
constexpr auto kQ2bSelectorLaunchers =
    make_launchers<W8Q2bSelectorGeometry, kW8Q2bTile8FirstSmallT>(Q2bTile8Seq{});

template <class Geometry, std::size_t SmallN>
bool try_launch_tile8_or_grid(const Tensor& x, const Weight& weight, Tensor& out,
                              const std::array<W8Launch, SmallN>& small_launchers,
                              cudaStream_t stream) {
    if (weight.n != Geometry::kOutputRows || weight.k != Geometry::kInputRows) { return false; }
    if (x.ne[1] <= kW8Q2bTile8LastSmallT) {
        small_launchers[static_cast<std::size_t>(x.ne[1] - kW8Q2bTile8FirstSmallT)](x, weight, out,
                                                                                    stream);
        return true;
    }
    launch_tile_grid<Geometry, W8Grid8Schedule>(x, weight, out, stream);
    return true;
}

template <class Geometry, std::size_t SmallN>
bool try_launch_decode16_or_grid(const Tensor& x, const Weight& weight, Tensor& out,
                                 const std::array<W8Launch, SmallN>& small_launchers,
                                 cudaStream_t stream) {
    if (weight.n != Geometry::kOutputRows || weight.k != Geometry::kInputRows) { return false; }
    if (x.ne[1] <= kW8Q2bDecodeLastSmallT) {
        small_launchers[static_cast<std::size_t>(x.ne[1] - kW8Q2bDecodeFirstSmallT)](x, weight,
                                                                                      out, stream);
        return true;
    }
    launch_tile_grid<Geometry, W8Grid16Schedule>(x, weight, out, stream);
    return true;
}

} // namespace

void launch_w8_small_t(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    // Qwen4 / 2048-hidden decode & speculative verify routes (T=2..64).
    if (weight.padded_shape[1] == weight.k && x.ne[1] >= kW8Q2bFullFirstSmallT &&
        x.ne[1] <= kW8Q2bGridLastSmallT) {
        if (weight.k == 2048) {
            if (try_launch_tile8_or_grid<W8Q2bSquareGeometry>(x, weight, out, kQ2bSquareLaunchers,
                                                              stream)) {
                return;
            }
            if (try_launch_tile8_or_grid<W8Q2bQuarterGeometry>(x, weight, out,
                                                               kQ2bQuarterLaunchers, stream)) {
                return;
            }
            if (try_launch_tile8_or_grid<W8Q2bHalfGeometry>(x, weight, out, kQ2bHalfLaunchers,
                                                            stream)) {
                return;
            }
            if (try_launch_tile8_or_grid<W8Q2bSelectorGeometry>(x, weight, out,
                                                               kQ2bSelectorLaunchers, stream)) {
                return;
            }
            if (try_launch_tile8_or_grid<W8Q2bDflashQkvGeometry>(x, weight, out,
                                                                 kQ2bDflashQkvLaunchers, stream)) {
                return;
            }
            if (try_launch_tile8_or_grid<W8Q2bDflashQkv3kGeometry>(
                    x, weight, out, kQ2bDflashQkv3kLaunchers, stream)) {
                return;
            }
        }
        if (try_launch_tile8_or_grid<W8Q2bSharedDownGeometry>(x, weight, out,
                                                             kQ2bSharedDownLaunchers, stream)) {
            return;
        }
        if (try_launch_decode16_or_grid<W8Q2bDflashDownGeometry>(x, weight, out,
                                                                 kQ2bDflashDownLaunchers, stream)) {
            return;
        }
        if (try_launch_decode16_or_grid<W8Q2bDflashFeatGeometry>(x, weight, out,
                                                                 kQ2bDflashFeatLaunchers, stream)) {
            return;
        }
        if (x.ne[1] <= kW8Q2bFullLastSmallT && weight.k == 2048) {
            const std::size_t index = static_cast<std::size_t>(x.ne[1] - kW8Q2bFullFirstSmallT);
            if (weight.n == W8Q2bVocabularyGeometry::kOutputRows) {
                kQ2bVocabularyLaunchers[index](x, weight, out, stream);
                return;
            }
            if (weight.n == W8Q2bDraftGeometry::kOutputRows) {
                kQ2bDraftLaunchers[index](x, weight, out, stream);
                return;
            }
            if (weight.n == W8Q2bAttnQkgvGeometry::kOutputRows) {
                kQ2bAttnQkgvLaunchers[index](x, weight, out, stream);
                return;
            }
            if (weight.n == W8Q2bGdnQkvzGeometry::kOutputRows) {
                kQ2bGdnQkvzLaunchers[index](x, weight, out, stream);
                return;
            }
        }
    }
    // Qwen4 / Qwen3.5-35B o_proj / out_proj [2048, 4096]: T=1..16 exact single-tile, T=17..64 2D Tile=16 grid.
    if (weight.n == W835bMtpProjectionGeometry::kOutputRows &&
        weight.k == W835bMtpProjectionGeometry::kInputRows &&
        weight.padded_shape[1] == W835bMtpProjectionGeometry::kInputRows &&
        x.ne[1] >= 17 && x.ne[1] <= kW8Q2bGridLastSmallT) {
        launch_tile_grid<W835bMtpProjectionGeometry, W8Grid16Schedule>(x, weight, out, stream);
        return;
    }
    // lumenfold vendor patch (PATCHES.md #29): small-target vocab heads.
    if (weight.n == 248320 && (weight.k == 2560 || weight.k == 1024) &&
        weight.padded_shape[1] == weight.k && x.ne[1] >= kW8SmallVocabFirstSmallT &&
        x.ne[1] <= kW8SmallVocabLastSmallT) {
        const std::size_t index = static_cast<std::size_t>(x.ne[1] - kW8SmallVocabFirstSmallT);
        const auto& launchers = weight.k == 2560 ? kQ4bVocabularyLaunchers : kQ08VocabularyLaunchers;
        launchers[index](x, weight, out, stream);
        return;
    }
    if (weight.n == W8VocabularyProjectionGeometry::kOutputRows &&
        weight.k == W8VocabularyProjectionGeometry::kInputRows &&
        weight.padded_shape[1] == W8VocabularyProjectionGeometry::kInputRows &&
        x.ne[1] >= kW8VocabularyFirstSmallT && x.ne[1] <= kW8VocabularyLastSmallT) {
        const std::size_t index = static_cast<std::size_t>(x.ne[1] - kW8VocabularyFirstSmallT);
        kVocabularyLaunchers[index](x, weight, out, stream);
        return;
    }
    if (weight.n == W8MtpInputProjectionGeometry::kOutputRows &&
        weight.k == W8MtpInputProjectionGeometry::kInputRows &&
        weight.padded_shape[1] == W8MtpInputProjectionGeometry::kInputRows &&
        x.ne[1] >= kW8MtpInputFirstSmallT && x.ne[1] <= kW8MtpInputLastSmallT) {
        const std::size_t index = static_cast<std::size_t>(x.ne[1] - kW8MtpInputFirstSmallT);
        kMtpInputLaunchers[index](x, weight, out, stream);
        return;
    }
    if (weight.n == W8MtpAttentionProjectionGeometry::kOutputRows &&
        weight.k == W8MtpAttentionProjectionGeometry::kInputRows &&
        weight.padded_shape[1] == W8MtpAttentionProjectionGeometry::kInputRows &&
        x.ne[1] >= kW8MtpAttentionFirstSmallT && x.ne[1] <= kW8MtpAttentionLastSmallT) {
        const std::size_t index = static_cast<std::size_t>(x.ne[1] - kW8MtpAttentionFirstSmallT);
        kMtpAttentionLaunchers[index](x, weight, out, stream);
        return;
    }
    if (weight.n == W8MtpAttentionOutputGeometry::kOutputRows &&
        weight.k == W8MtpAttentionOutputGeometry::kInputRows &&
        weight.padded_shape[1] == W8MtpAttentionOutputGeometry::kInputRows &&
        x.ne[1] >= kW8MtpAttentionOutputFirstSmallT && x.ne[1] <= kW8MtpAttentionOutputLastSmallT) {
        const std::size_t index =
            static_cast<std::size_t>(x.ne[1] - kW8MtpAttentionOutputFirstSmallT);
        kMtpAttentionOutputLaunchers[index](x, weight, out, stream);
        return;
    }
    if (weight.n == W8MtpGateUpProjectionGeometry::kOutputRows &&
        weight.k == W8MtpGateUpProjectionGeometry::kInputRows &&
        weight.padded_shape[1] == W8MtpGateUpProjectionGeometry::kInputRows &&
        x.ne[1] >= kW8MtpGateUpFirstSmallT && x.ne[1] <= kW8MtpGateUpLastSmallT) {
        const std::size_t index = static_cast<std::size_t>(x.ne[1] - kW8MtpGateUpFirstSmallT);
        kMtpGateUpLaunchers[index](x, weight, out, stream);
        return;
    }
    if (weight.n == W8MtpDownProjectionGeometry::kOutputRows &&
        weight.k == W8MtpDownProjectionGeometry::kInputRows &&
        weight.padded_shape[1] == W8MtpDownProjectionGeometry::kInputRows &&
        x.ne[1] >= kW8MtpDownFirstSmallT && x.ne[1] <= kW8MtpDownLastSmallT) {
        const std::size_t index = static_cast<std::size_t>(x.ne[1] - kW8MtpDownFirstSmallT);
        kMtpDownLaunchers[index](x, weight, out, stream);
        return;
    }
    if (weight.n == W835bMtpProjectionGeometry::kOutputRows &&
        weight.k == W835bMtpProjectionGeometry::kInputRows &&
        weight.padded_shape[1] == W835bMtpProjectionGeometry::kInputRows &&
        x.ne[1] >= kW835bMtpProjectionFirstSmallT && x.ne[1] <= kW835bMtpProjectionLastSmallT) {
        const std::size_t index =
            static_cast<std::size_t>(x.ne[1] - kW835bMtpProjectionFirstSmallT);
        k35bMtpProjectionLaunchers[index](x, weight, out, stream);
        return;
    }
    throw std::invalid_argument("W8 Linear small-T: unsupported exact problem");
}

} // namespace sinfer::ops::detail
