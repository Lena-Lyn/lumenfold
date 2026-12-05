#pragma once

#include "ops/common/memory.cuh"

#include <cstdint>

namespace sinfer::ops::detail {

enum class W8SmallTMmaScaleAccess : std::uint8_t {
    Direct,
    Shared,
};

enum class W8SmallTMmaActivationStage : std::uint8_t {
    ActiveOnly,
    PaddedZero,
};

template <std::int32_t OutputRows, std::int32_t InputRows>
struct W8LinearGeometry {
    static_assert(OutputRows > 0 && InputRows > 0);
    static_assert((OutputRows % 16) == 0);
    static_assert((InputRows % 32) == 0);

    static constexpr std::int32_t kOutputRows    = OutputRows;
    static constexpr std::int32_t kInputRows     = InputRows;
    static constexpr std::int32_t kGroupsPerRow  = InputRows / 32;
    static constexpr std::int32_t kCodeRowBytes  = InputRows;
    static constexpr std::int32_t kScaleRowBytes = kGroupsPerRow * sizeof(std::uint16_t);
};

template <int KWarps, int TileTokens, int MinBlocksPerSm, W8SmallTMmaScaleAccess ScaleAccess,
          Cache ActivationCache = Cache::ca, Cache WeightCache = Cache::cg,
          W8SmallTMmaActivationStage ActivationStage = W8SmallTMmaActivationStage::ActiveOnly>
struct W8SmallTMmaSchedule {
    static_assert(KWarps == 4 || KWarps == 8 || KWarps == 16);
    static_assert(TileTokens == 8 || TileTokens == 16 || TileTokens == 24 || TileTokens == 32 ||
                  TileTokens == 40 || TileTokens == 48);
    static_assert(MinBlocksPerSm > 0);

    static constexpr int kKWarps            = KWarps;
    static constexpr int kTileTokens        = TileTokens;
    static constexpr int kMinBlocksPerSm    = MinBlocksPerSm;
    static constexpr auto kScaleAccess      = ScaleAccess;
    static constexpr auto kActivationCache  = ActivationCache;
    static constexpr auto kWeightCache      = WeightCache;
    static constexpr auto kActivationStage  = ActivationStage;
    static constexpr int kThreads           = KWarps * 32;
    static constexpr int kTileKPerWarp      = 64;
    static constexpr int kGroupK            = KWarps * kTileKPerWarp;
    static constexpr int kRowsPerCta        = 16;
    static constexpr int kRowsPerLoaderWarp = kRowsPerCta / KWarps;
    static constexpr int kScaleBytesPerRow  = kGroupK / 16;
};

template <int TileTokens, int ActiveTokens>
using W8SmallTMmaDefaultSchedule = W8SmallTMmaSchedule<
    8, TileTokens, TileTokens == 8 ? 5 : (TileTokens == 16 ? 4 : (TileTokens == 24 ? 3 : 2)),
    (ActiveTokens > 4 ? W8SmallTMmaScaleAccess::Shared : W8SmallTMmaScaleAccess::Direct)>;

using W8VocabularyProjectionGeometry   = W8LinearGeometry<248320, 5120>;
using W8MtpInputProjectionGeometry     = W8LinearGeometry<5120, 10240>;
using W8MtpAttentionProjectionGeometry = W8LinearGeometry<14336, 5120>;
using W8MtpAttentionOutputGeometry     = W8LinearGeometry<5120, 6144>;
using W8MtpGateUpProjectionGeometry    = W8LinearGeometry<34816, 5120>;
using W8MtpDownProjectionGeometry      = W8LinearGeometry<5120, 17408>;
using W835bMtpProjectionGeometry       = W8LinearGeometry<2048, 4096>;

// lumenfold vendor patch (PATCHES.md #29): small-target vocabulary heads at
// the C=32 batch band (T=2..16 rides the batched W4 decode at fp4; these
// exact-T tables serve T=17..32 where the W4 32-accumulator bucket spilled).
using W8Q4bVocabularyGeometry = W8LinearGeometry<248320, 2560>;
using W8Q2bVocabularyGeometry = W8LinearGeometry<248320, 2048>;
using W8Q08VocabularyGeometry = W8LinearGeometry<248320, 1024>;
inline constexpr std::int32_t kW8SmallVocabFirstSmallT = 17;
inline constexpr std::int32_t kW8SmallVocabLastSmallT  = 32;

// Qwen4 / 2048-hidden decode & speculative verify shapes (T=2..32 / 2D T=9..64).
using W8Q2bDraftGeometry       = W8LinearGeometry<131072, 2048>;
using W8Q2bAttnQkgvGeometry    = W8LinearGeometry<9216, 2048>;
using W8Q2bGdnQkvzGeometry     = W8LinearGeometry<12288, 2048>;
using W8Q2bSharedDownGeometry  = W8LinearGeometry<2048, 512>;
using W8Q2bDflashDownGeometry  = W8LinearGeometry<2048, 6144>;
using W8Q2bDflashFeatGeometry  = W8LinearGeometry<2048, 10240>;
using W8Q2bDflashQkvGeometry   = W8LinearGeometry<2560, 2048>;
using W8Q2bDflashQkv3kGeometry = W8LinearGeometry<3072, 2048>;
using W8Q2bSquareGeometry      = W8LinearGeometry<2048, 2048>;
using W8Q2bHalfGeometry        = W8LinearGeometry<1024, 2048>;
using W8Q2bQuarterGeometry     = W8LinearGeometry<512, 2048>;
using W8Q2bSelectorGeometry    = W8LinearGeometry<256, 2048>;
using W8Grid8Schedule          = W8SmallTMmaSchedule<8, 8, 5, W8SmallTMmaScaleAccess::Shared>;
using W8Grid16Schedule         = W8SmallTMmaSchedule<8, 16, 3, W8SmallTMmaScaleAccess::Shared>;
inline constexpr std::int32_t kW8Q2bDecodeFirstSmallT = 2;
inline constexpr std::int32_t kW8Q2bDecodeLastSmallT  = 16;
inline constexpr std::int32_t kW8Q2bTile8FirstSmallT  = 2;
inline constexpr std::int32_t kW8Q2bTile8LastSmallT   = 8;
inline constexpr std::int32_t kW8Q2bFullFirstSmallT   = 2;
inline constexpr std::int32_t kW8Q2bFullLastSmallT    = 32;
inline constexpr std::int32_t kW8Q2bGridLastSmallT    = 64;

inline constexpr std::int32_t kW8VocabularyFirstSmallT         = 1;
inline constexpr std::int32_t kW8VocabularyLastSmallT          = 33;
inline constexpr std::int32_t kW8MtpInputFirstSmallT           = 1;
inline constexpr std::int32_t kW8MtpInputLastSmallT            = 48;
inline constexpr std::int32_t kW8MtpAttentionFirstSmallT       = 1;
inline constexpr std::int32_t kW8MtpAttentionLastSmallT        = 48;
inline constexpr std::int32_t kW8MtpAttentionOutputFirstSmallT = 1;
inline constexpr std::int32_t kW8MtpAttentionOutputLastSmallT  = 48;
inline constexpr std::int32_t kW8MtpGateUpFirstSmallT          = 1;
inline constexpr std::int32_t kW8MtpGateUpLastSmallT           = 40;
inline constexpr std::int32_t kW8MtpDownFirstSmallT            = 1;
inline constexpr std::int32_t kW8MtpDownLastSmallT             = 48;
inline constexpr std::int32_t kW835bMtpProjectionFirstSmallT   = 1;
inline constexpr std::int32_t kW835bMtpProjectionLastSmallT    = 48;

template <class Geometry, int ActiveTokens>
struct W8LinearSmallTProductionSchedule;

// lumenfold vendor patch (PATCHES.md #29): the small-target vocab heads use
// the default schedule at their 17..32 band (measured tuning pending; any
// exact-T single-pass read beats the runtime tile they replace).
template <class Geometry, int ActiveTokens>
struct W8SmallVocabDefaultProduction {
    static_assert(ActiveTokens >= kW8SmallVocabFirstSmallT);
    static_assert(ActiveTokens <= kW8SmallVocabLastSmallT);
    static constexpr int kTileTokens = ActiveTokens <= 24 ? 24 : 32;
    // PATCHES.md #29: KWarps 4 / MinBlocks 3 measured as a no-op here
    // (1,742 vs 1,736 tok/s aggregate) — the default stays; the wide-band
    // limiter is inside the kernel, not this occupancy knob.
    using Type = W8SmallTMmaDefaultSchedule<kTileTokens, ActiveTokens>;
};

template <int ActiveTokens>
struct W8LinearSmallTProductionSchedule<W8Q4bVocabularyGeometry, ActiveTokens>
    : W8SmallVocabDefaultProduction<W8Q4bVocabularyGeometry, ActiveTokens> {};
template <class Geometry, int ActiveTokens>
struct W8Q2bSmallTDefaultProduction {
    static_assert(ActiveTokens >= kW8Q2bFullFirstSmallT);
    static_assert(ActiveTokens <= kW8Q2bFullLastSmallT);
    static constexpr int kTileTokens = ActiveTokens <= 8    ? 8
                                       : ActiveTokens <= 16 ? 16
                                       : ActiveTokens <= 24 ? 24
                                                            : 32;
    static constexpr int kMinBlocks =
        kTileTokens == 8 ? 5 : (kTileTokens == 16 ? 3 : (kTileTokens == 24 ? 3 : 2));
    static constexpr auto kScaleAccess =
        ActiveTokens > 4 ? W8SmallTMmaScaleAccess::Shared : W8SmallTMmaScaleAccess::Direct;
    using Type = W8SmallTMmaSchedule<8, kTileTokens, kMinBlocks, kScaleAccess>;
};

template <int ActiveTokens>
struct W8LinearSmallTProductionSchedule<W8Q2bVocabularyGeometry, ActiveTokens> {
    static_assert(ActiveTokens >= kW8Q2bFullFirstSmallT);
    static_assert(ActiveTokens <= kW8Q2bFullLastSmallT);
    using Type = typename std::conditional_t<
        (ActiveTokens >= kW8SmallVocabFirstSmallT),
        W8SmallVocabDefaultProduction<W8Q2bVocabularyGeometry,
                                      (ActiveTokens >= kW8SmallVocabFirstSmallT
                                           ? ActiveTokens
                                           : kW8SmallVocabFirstSmallT)>,
        W8Q2bSmallTDefaultProduction<W8Q2bVocabularyGeometry, ActiveTokens>>::Type;
};

template <int ActiveTokens>
struct W8LinearSmallTProductionSchedule<W8Q2bDraftGeometry, ActiveTokens>
    : W8Q2bSmallTDefaultProduction<W8Q2bDraftGeometry, ActiveTokens> {};

template <int ActiveTokens>
struct W8LinearSmallTProductionSchedule<W8Q2bAttnQkgvGeometry, ActiveTokens>
    : W8Q2bSmallTDefaultProduction<W8Q2bAttnQkgvGeometry, ActiveTokens> {};

template <int ActiveTokens>
struct W8LinearSmallTProductionSchedule<W8Q2bGdnQkvzGeometry, ActiveTokens>
    : W8Q2bSmallTDefaultProduction<W8Q2bGdnQkvzGeometry, ActiveTokens> {};

template <int ActiveTokens>
struct W8LinearSmallTProductionSchedule<W8Q2bSharedDownGeometry, ActiveTokens>
    : W8Q2bSmallTDefaultProduction<W8Q2bSharedDownGeometry, ActiveTokens> {};

template <int ActiveTokens>
struct W8LinearSmallTProductionSchedule<W8Q2bDflashDownGeometry, ActiveTokens> {
    static_assert(ActiveTokens >= kW8Q2bFullFirstSmallT);
    static_assert(ActiveTokens <= kW8Q2bFullLastSmallT);
    static constexpr int kTileTokens = ActiveTokens <= 8    ? 8
                                       : ActiveTokens <= 16 ? 16
                                       : ActiveTokens <= 24 ? 24
                                                            : 32;
    // Keep SharedStorage <= 48 KiB (kKWarps=16 fits TileTokens=8 at 33 KiB; 9..32 use 8 warps).
    static constexpr int kKWarps    = ActiveTokens <= 8 ? 16 : 8;
    static constexpr int kMinBlocks = kKWarps == 16 ? 1 : (kTileTokens == 16 ? 3 : 2);
    static constexpr auto kScaleAccess =
        ActiveTokens > 4 ? W8SmallTMmaScaleAccess::Shared : W8SmallTMmaScaleAccess::Direct;
    using Type = W8SmallTMmaSchedule<kKWarps, kTileTokens, kMinBlocks, kScaleAccess>;
};

template <int ActiveTokens>
struct W8LinearSmallTProductionSchedule<W8Q2bDflashFeatGeometry, ActiveTokens> {
    static_assert(ActiveTokens >= kW8Q2bDecodeFirstSmallT);
    static_assert(ActiveTokens <= kW8Q2bDecodeLastSmallT);
    static constexpr int kTileTokens = ActiveTokens <= 8 ? 8 : 16;
    static constexpr int kKWarps     = ActiveTokens <= 8 ? 16 : 8;
    static constexpr int kMinBlocks  = kKWarps == 16 ? 1 : 3;
    static constexpr auto kScaleAccess =
        ActiveTokens > 4 ? W8SmallTMmaScaleAccess::Shared : W8SmallTMmaScaleAccess::Direct;
    using Type = W8SmallTMmaSchedule<kKWarps, kTileTokens, kMinBlocks, kScaleAccess>;
};

template <class Geometry, int ActiveTokens>
struct W8Q2bTile8Production {
    static_assert(ActiveTokens >= kW8Q2bTile8FirstSmallT);
    static_assert(ActiveTokens <= kW8Q2bTile8LastSmallT);
    static constexpr auto kScaleAccess =
        ActiveTokens > 4 ? W8SmallTMmaScaleAccess::Shared : W8SmallTMmaScaleAccess::Direct;
    using Type = W8SmallTMmaSchedule<8, 8, 5, kScaleAccess>;
};

template <int ActiveTokens>
struct W8LinearSmallTProductionSchedule<W8Q2bDflashQkvGeometry, ActiveTokens>
    : W8Q2bTile8Production<W8Q2bDflashQkvGeometry, ActiveTokens> {};
template <int ActiveTokens>
struct W8LinearSmallTProductionSchedule<W8Q2bDflashQkv3kGeometry, ActiveTokens>
    : W8Q2bTile8Production<W8Q2bDflashQkv3kGeometry, ActiveTokens> {};
template <int ActiveTokens>
struct W8LinearSmallTProductionSchedule<W8Q2bSquareGeometry, ActiveTokens>
    : W8Q2bTile8Production<W8Q2bSquareGeometry, ActiveTokens> {};
template <int ActiveTokens>
struct W8LinearSmallTProductionSchedule<W8Q2bHalfGeometry, ActiveTokens>
    : W8Q2bTile8Production<W8Q2bHalfGeometry, ActiveTokens> {};
template <int ActiveTokens>
struct W8LinearSmallTProductionSchedule<W8Q2bQuarterGeometry, ActiveTokens>
    : W8Q2bTile8Production<W8Q2bQuarterGeometry, ActiveTokens> {};
template <int ActiveTokens>
struct W8LinearSmallTProductionSchedule<W8Q2bSelectorGeometry, ActiveTokens>
    : W8Q2bTile8Production<W8Q2bSelectorGeometry, ActiveTokens> {};
template <int ActiveTokens>
struct W8LinearSmallTProductionSchedule<W8Q08VocabularyGeometry, ActiveTokens>
    : W8SmallVocabDefaultProduction<W8Q08VocabularyGeometry, ActiveTokens> {};

template <int ActiveTokens>
struct W8LinearSmallTProductionSchedule<W8VocabularyProjectionGeometry, ActiveTokens> {
    static_assert(ActiveTokens >= kW8VocabularyFirstSmallT);
    static_assert(ActiveTokens <= kW8VocabularyLastSmallT);

    static constexpr int kTileTokens = ActiveTokens <= 8    ? 8
                                       : ActiveTokens <= 16 ? 16
                                       : ActiveTokens <= 24 ? 24
                                       : ActiveTokens <= 32 ? 32
                                                            : 40;
    static constexpr int kKWarps     = ActiveTokens <= 32 ? 8 : 4;
    static constexpr auto kScaleAccess =
        ActiveTokens > 4 ? W8SmallTMmaScaleAccess::Shared : W8SmallTMmaScaleAccess::Direct;
    using Type = W8SmallTMmaSchedule<kKWarps, kTileTokens, 2, kScaleAccess>;
};

template <int ActiveTokens>
struct W8LinearSmallTProductionSchedule<W8MtpInputProjectionGeometry, ActiveTokens> {
    static_assert(ActiveTokens >= kW8MtpInputFirstSmallT);
    static_assert(ActiveTokens <= kW8MtpInputLastSmallT);

    static constexpr int kTileTokens = ActiveTokens <= 8    ? 8
                                       : ActiveTokens <= 16 ? 16
                                       : ActiveTokens <= 24 ? 24
                                       : ActiveTokens <= 32 ? 32
                                       : ActiveTokens <= 40 ? 40
                                                            : 48;
    static constexpr int kKWarps     = ActiveTokens <= 24 ? 8 : 4;
    static constexpr auto kScaleAccess =
        ActiveTokens > 4 ? W8SmallTMmaScaleAccess::Shared : W8SmallTMmaScaleAccess::Direct;
    using Type = W8SmallTMmaSchedule<kKWarps, kTileTokens, 2, kScaleAccess>;
};

template <int ActiveTokens>
struct W8LinearSmallTProductionSchedule<W8MtpAttentionProjectionGeometry, ActiveTokens> {
    static_assert(ActiveTokens >= kW8MtpAttentionFirstSmallT);
    static_assert(ActiveTokens <= kW8MtpAttentionLastSmallT);

    static constexpr int kTileTokens = ActiveTokens <= 8    ? 8
                                       : ActiveTokens <= 16 ? 16
                                       : ActiveTokens <= 24 ? 24
                                       : ActiveTokens <= 32 ? 32
                                       : ActiveTokens <= 40 ? 40
                                                            : 48;
    static constexpr int kKWarps =
        ActiveTokens <= 4 || (ActiveTokens >= 17 && ActiveTokens <= 22) ? 8 : 4;
    static constexpr auto kScaleAccess =
        ActiveTokens > 4 ? W8SmallTMmaScaleAccess::Shared : W8SmallTMmaScaleAccess::Direct;
    using Type = W8SmallTMmaSchedule<kKWarps, kTileTokens, 3, kScaleAccess>;
};

template <int ActiveTokens>
struct W8LinearSmallTProductionSchedule<W8MtpAttentionOutputGeometry, ActiveTokens> {
    static_assert(ActiveTokens >= kW8MtpAttentionOutputFirstSmallT);
    static_assert(ActiveTokens <= kW8MtpAttentionOutputLastSmallT);

    static constexpr int kTileTokens = ActiveTokens <= 8    ? 8
                                       : ActiveTokens <= 16 ? 16
                                       : ActiveTokens <= 24 ? 24
                                       : ActiveTokens <= 32 ? 32
                                       : ActiveTokens <= 40 ? 40
                                                            : 48;
    static constexpr int kKWarps     = ActiveTokens <= 31 ? 8 : 4;
    static constexpr auto kScaleAccess =
        ActiveTokens > 4 ? W8SmallTMmaScaleAccess::Shared : W8SmallTMmaScaleAccess::Direct;
    using Type = W8SmallTMmaSchedule<kKWarps, kTileTokens, 2, kScaleAccess, Cache::ca, Cache::cg,
                                     W8SmallTMmaActivationStage::PaddedZero>;
};

template <int ActiveTokens>
struct W8LinearSmallTProductionSchedule<W8MtpGateUpProjectionGeometry, ActiveTokens> {
    static_assert(ActiveTokens >= kW8MtpGateUpFirstSmallT);
    static_assert(ActiveTokens <= kW8MtpGateUpLastSmallT);

    static constexpr int kTileTokens = ActiveTokens <= 8    ? 8
                                       : ActiveTokens <= 16 ? 16
                                       : ActiveTokens <= 24 ? 24
                                       : ActiveTokens <= 32 ? 32
                                                            : 40;
    static constexpr int kKWarps     = ActiveTokens >= 22 && ActiveTokens <= 24 ? 8 : 4;
    static constexpr auto kScaleAccess =
        ActiveTokens > 4 ? W8SmallTMmaScaleAccess::Shared : W8SmallTMmaScaleAccess::Direct;
    static constexpr auto kActivationStage =
        ActiveTokens <= 4 || (ActiveTokens >= 9 && ActiveTokens <= 15)
            ? W8SmallTMmaActivationStage::PaddedZero
            : W8SmallTMmaActivationStage::ActiveOnly;
    using Type = W8SmallTMmaSchedule<kKWarps, kTileTokens, 2, kScaleAccess, Cache::ca, Cache::cg,
                                     kActivationStage>;
};

template <int ActiveTokens>
struct W8LinearSmallTProductionSchedule<W8MtpDownProjectionGeometry, ActiveTokens> {
    static_assert(ActiveTokens >= kW8MtpDownFirstSmallT);
    static_assert(ActiveTokens <= kW8MtpDownLastSmallT);

    static constexpr int kTileTokens = ActiveTokens <= 8    ? 8
                                       : ActiveTokens <= 16 ? 16
                                       : ActiveTokens <= 24 ? 24
                                       : ActiveTokens <= 32 ? 32
                                       : ActiveTokens <= 40 ? 40
                                                            : 48;
    static constexpr int kKWarps     = ActiveTokens <= 30 ? 8 : 4;
    static constexpr int kMinBlocks  = kKWarps == 8 ? 2 : 3;
    static constexpr auto kScaleAccess =
        ActiveTokens > 4 ? W8SmallTMmaScaleAccess::Shared : W8SmallTMmaScaleAccess::Direct;
    using Type = W8SmallTMmaSchedule<kKWarps, kTileTokens, kMinBlocks, kScaleAccess>;
};

template <int ActiveTokens>
struct W8LinearSmallTProductionSchedule<W835bMtpProjectionGeometry, ActiveTokens> {
    static_assert(ActiveTokens >= kW835bMtpProjectionFirstSmallT);
    static_assert(ActiveTokens <= kW835bMtpProjectionLastSmallT);

    static constexpr int kTileTokens = ActiveTokens <= 8    ? 8
                                       : ActiveTokens <= 16 ? 16
                                       : ActiveTokens <= 24 ? 24
                                       : ActiveTokens <= 32 ? 32
                                       : ActiveTokens <= 40 ? 40
                                                            : 48;
    static constexpr int kKWarps     = ActiveTokens <= 12 ? 16 : 8;
    static constexpr int kMinBlocks  = kKWarps == 16 ? 1 : 2;
    static constexpr auto kScaleAccess =
        ActiveTokens > 4 ? W8SmallTMmaScaleAccess::Shared : W8SmallTMmaScaleAccess::Direct;
    static constexpr auto kActivationCache =
        ActiveTokens == 4 || (ActiveTokens >= 27 && ActiveTokens <= 40) ? Cache::cg : Cache::ca;
    using Type =
        W8SmallTMmaSchedule<kKWarps, kTileTokens, kMinBlocks, kScaleAccess, kActivationCache>;
};

} // namespace sinfer::ops::detail
