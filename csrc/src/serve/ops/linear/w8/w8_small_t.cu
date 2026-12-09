#include "ops/linear/w8/w8_launch.h"

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/linear/w8/w8_config.h"
#include "ops/linear/w8/w8_small_t_mma.cuh"

#include <array>
#include <cstddef>
#include <cstdlib>
#include <map>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace sinfer::ops::detail {
namespace {

// Pipelined RowSplit MMA for wide vocabulary / draft heads (n in {248320, 131072}, k = 2048,
// t = 2..32): 32 rows/CTA (two 16-row K-split groups sharing staged activations), 2-3 cp.async
// stages, in-place BF16 stores, and PDL ordering (trigger strictly AFTER the epilogue stores).
template <int TileCols, int Stages, int RowGroups>
struct W8VocabPipelinedLayout {
    static constexpr int kKSplits            = 4;
    static constexpr int kTileK              = 64;
    static constexpr int kGroupK             = kKSplits * kTileK; // 256
    static constexpr int kWarpRows           = 16;
    static constexpr int kRowsPerCta         = kWarpRows * RowGroups;
    static constexpr int kThreads            = kKSplits * RowGroups * 32;
    static constexpr int kScaleBytes         = (kGroupK / 32) * 2; // 16
    static constexpr std::size_t kCodeBytes  = std::size_t{kRowsPerCta} * kGroupK;
    static constexpr std::size_t kActBytes   = std::size_t{kKSplits} * TileCols * kTileK * 2;
    static constexpr std::size_t kScaleStage = std::size_t{kRowsPerCta} * kScaleBytes;
    static constexpr std::size_t kCodesAt    = 0;
    static constexpr std::size_t kActAt      = kCodesAt + Stages * kCodeBytes;
    static constexpr std::size_t kScalesAt   = kActAt + Stages * kActBytes;
    static constexpr std::size_t kBytes      = kScalesAt + Stages * kScaleStage;
    static_assert(std::size_t{kKSplits} * RowGroups * (TileCols / 8) * 32 * 16 <= kBytes);
};

template <int TileCols, int Stages, int RowGroups>
__global__ __launch_bounds__(W8VocabPipelinedLayout<TileCols, Stages, RowGroups>::kThreads)
void w8_vocab_pipelined_kernel(const __nv_bfloat16* __restrict__ x,
                               const std::uint8_t* __restrict__ codes,
                               const std::uint8_t* __restrict__ scales,
                               W8ContiguousOutput output, int active_cols, int hidden) {
    using Layout               = W8VocabPipelinedLayout<TileCols, Stages, RowGroups>;
    constexpr int KSplits      = Layout::kKSplits;
    constexpr int kTileK       = Layout::kTileK;
    constexpr int kGroupK      = Layout::kGroupK;
    constexpr int kRowsPerCta  = Layout::kRowsPerCta;
    constexpr int kThreads     = Layout::kThreads;
    constexpr int kNt          = TileCols / 8;
    constexpr unsigned kMask   = 0xffffffffu;

    extern __shared__ __align__(16) unsigned char smem[];
    using CodeTile = std::uint8_t[kRowsPerCta][kGroupK];
    using ActTile  = __nv_bfloat16[KSplits][TileCols * kTileK];
    auto* code_stages  = reinterpret_cast<CodeTile*>(smem + Layout::kCodesAt);
    auto* act_stages   = reinterpret_cast<ActTile*>(smem + Layout::kActAt);
    auto* scale_stages = smem + Layout::kScalesAt;

    const int kGroups    = hidden / kGroupK;
    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int k_split    = warp % KSplits;
    const int warp_row0  = (warp / KSplits) * Layout::kWarpRows;
    const int gid        = lane >> 2;
    const int lid        = lane & 3;
    const int cta_row0   = static_cast<int>(blockIdx.x) * kRowsPerCta;
    const int warp_koff  = k_split * kTileK;

    const auto stage_weights = [&](int group_index, int buf) {
        if (group_index < kGroups) {
            const int group_k0    = group_index * kGroupK;
            constexpr int kChunks = kGroupK / 16;
            auto& code_shared     = code_stages[buf];
            for (int item = tid; item < kRowsPerCta * kChunks; item += kThreads) {
                const int row            = item / kChunks;
                const int chunk          = item - row * kChunks;
                const int swizzled_chunk = chunk ^ (row & 7);
                cp_async<16, Cache::cg>(&code_shared[row][swizzled_chunk * 16],
                                        codes + static_cast<std::int64_t>(cta_row0 + row) * hidden +
                                            group_k0 + chunk * 16);
            }
            if (tid < kRowsPerCta) {
                cp_async<16, Cache::cg>(
                    scale_stages + buf * Layout::kScaleStage + tid * Layout::kScaleBytes,
                    scales + (static_cast<std::int64_t>(cta_row0 + tid) * (hidden / 32) +
                              group_k0 / 32) *
                                 2);
            }
        }
    };
    const auto stage_acts = [&](int group_index, int buf) {
        if (group_index < kGroups) {
            const int group_k0       = group_index * kGroupK;
            constexpr int kActChunks = kGroupK / 8;
            for (int item = tid; item < active_cols * kActChunks; item += kThreads) {
                const int col   = item / kActChunks;
                const int chunk = item - col * kActChunks;
                const int split = chunk / (kTileK / 8);
                const int k8    = chunk - split * (kTileK / 8);
                auto* dst =
                    &act_stages[buf][split][col * kTileK + w8_small_t_swizzle_64(col, k8 * 8)];
                cp_async<16, Cache::ca>(dst, &x[static_cast<std::int64_t>(col) * hidden + group_k0 +
                                                chunk * 8]);
            }
        }
    };
    const auto stage = [&](int group_index, int buf) {
        stage_weights(group_index, buf);
        stage_acts(group_index, buf);
        cp_commit();
    };

    const int b_rin  = lane & 7;
    const int b_koff = ((lane >> 3) & 1) << 3;
    float acc[kNt][4];
#pragma unroll
    for (int ni = 0; ni < kNt; ++ni) {
        acc[ni][0] = 0.0f;
        acc[ni][1] = 0.0f;
        acc[ni][2] = 0.0f;
        acc[ni][3] = 0.0f;
    }

    stage_weights(0, 0);
    pdl::wait_for_dependencies();
    stage_acts(0, 0);
    cp_commit();
#pragma unroll
    for (int s = 1; s < Stages - 1; ++s) { stage(s, s); }

    for (int group_index = 0; group_index < kGroups; ++group_index) {
        const int buf = group_index % Stages;
        stage(group_index + Stages - 1, (group_index + Stages - 1) % Stages);
        cp_wait<Stages - 1>();
        __syncthreads();

        const auto& code_shared          = code_stages[buf];
        const auto& b_shared             = act_stages[buf];
        const unsigned char* scale_stage = scale_stages + buf * Layout::kScaleStage;
        unsigned lane_scale_pair         = 0;
        if (lid < 2) {
            const int scale_row = warp_row0 + gid + lid * 8;
            lane_scale_pair     = *reinterpret_cast<const unsigned*>(
                scale_stage + scale_row * Layout::kScaleBytes + k_split * 4);
        }
        const unsigned top_scale_pair = __shfl_sync(kMask, lane_scale_pair, lane & ~3);
        const unsigned bot_scale_pair = __shfl_sync(kMask, lane_scale_pair, (lane & ~3) + 1);
        const auto load_code_pair     = [&](int code_row, int col) {
            const int chunk  = (warp_koff + col) >> 4;
            const int offset = (chunk ^ (code_row & 7)) * 16 + (col & 15);
            return static_cast<unsigned>(
                *reinterpret_cast<const unsigned short*>(&code_shared[code_row][offset]));
        };

#pragma unroll
        for (int group = 0; group < 2; ++group) {
            const unsigned top_bits = group == 0 ? top_scale_pair & 0xffffu : top_scale_pair >> 16;
            const unsigned bot_bits = group == 0 ? bot_scale_pair & 0xffffu : bot_scale_pair >> 16;
            const float top_scale   = __half2float(__ushort_as_half(top_bits));
            const float bot_scale   = __half2float(__ushort_as_half(bot_bits));
#pragma unroll
            for (int ki = 0; ki < 2; ++ki) {
                const int ks       = group * 2 + ki;
                const int code_col = ks * 16 + lid * 2;
                const int top_row  = warp_row0 + gid;
                const unsigned af0 =
                    w8_small_t_bf16_pair_from_s8(load_code_pair(top_row, code_col), top_scale);
                const unsigned af1 =
                    w8_small_t_bf16_pair_from_s8(load_code_pair(top_row + 8, code_col), bot_scale);
                const unsigned af2 =
                    w8_small_t_bf16_pair_from_s8(load_code_pair(top_row, code_col + 8), top_scale);
                const unsigned af3 =
                    w8_small_t_bf16_pair_from_s8(load_code_pair(top_row + 8, code_col + 8), bot_scale);
#pragma unroll
                for (int ni = 0; ni < kNt; ++ni) {
                    unsigned bf0, bf1;
                    const int br = ni * 8 + b_rin;
                    ldmatrix_x2(
                        bf0, bf1,
                        smem_addr(&b_shared[k_split][br * kTileK +
                                                     w8_small_t_swizzle_64(br, ks * 16 + b_koff)]));
                    mma_bf16(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3],
                             af0, af1, af2, af3, bf0, bf1);
                }
            }
        }
        __syncthreads();
    }

    cp_wait<0>();
    __syncthreads();
    auto* partial = reinterpret_cast<float*>(smem);
    if ((k_split & 1) != 0) {
#pragma unroll
        for (int ni = 0; ni < kNt; ++ni) {
            store_vec(partial + ((warp * kNt + ni) * 32 + lane) * 4,
                      make_float4(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3]));
        }
    }
    __syncthreads();

    if ((k_split & 1) == 0) {
#pragma unroll
        for (int ni = 0; ni < kNt; ++ni) {
            const float4 partner =
                load_vec<float4>(partial + (((warp + 1) * kNt + ni) * 32 + lane) * 4);
            acc[ni][0] += partner.x;
            acc[ni][1] += partner.y;
            acc[ni][2] += partner.z;
            acc[ni][3] += partner.w;
            if (k_split != 0) {
                store_vec(partial + ((warp * kNt + ni) * 32 + lane) * 4,
                          make_float4(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3]));
            }
        }
    }
    __syncthreads();

    if (k_split == 0) {
        const W8OutputTile output_tile = output.tile(cta_row0);
        const auto store               = [&](int row, int col, float value) {
            *output_tile.at(row, col) = __float2bfloat16_rn(value);
        };
#pragma unroll
        for (int ni = 0; ni < kNt; ++ni) {
            float4 sum = make_float4(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3]);
#pragma unroll
            for (int split = 2; split < KSplits; split += 2) {
                const float4 partner =
                    load_vec<float4>(partial + (((warp + split) * kNt + ni) * 32 + lane) * 4);
                sum.x += partner.x;
                sum.y += partner.y;
                sum.z += partner.z;
                sum.w += partner.w;
            }
            const int col0 = ni * 8 + 2 * lid;
            const int row0 = cta_row0 + warp_row0 + gid;
            if (col0 < active_cols) {
                store(row0, col0, sum.x);
                store(row0 + 8, col0, sum.z);
            }
            if (col0 + 1 < active_cols) {
                store(row0, col0 + 1, sum.y);
                store(row0 + 8, col0 + 1, sum.w);
            }
        }
    }
    __syncthreads();
    pdl::trigger_dependents();
}

int vocab_max_dynamic_smem_bytes() {
    static std::mutex mutex;
    static std::map<int, int> limits;
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    std::lock_guard<std::mutex> lock(mutex);
    if (const auto found = limits.find(device); found != limits.end()) { return found->second; }
    int optin = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    return limits[device] = optin;
}

template <int TileCols, int Stages, int RowGroups>
bool try_launch_vocab_pipelined(const Tensor& x, const Weight& weight, Tensor& out,
                                cudaStream_t stream) {
    using Layout = W8VocabPipelinedLayout<TileCols, Stages, RowGroups>;
    if constexpr (Layout::kBytes > 48u * 1024u) {
        if (static_cast<std::size_t>(vocab_max_dynamic_smem_bytes()) < Layout::kBytes) {
            return false;
        }
        static std::mutex mutex;
        static std::map<int, bool> configured;
        int device = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        std::lock_guard<std::mutex> lock(mutex);
        if (!configured[device]) {
            CUDA_CHECK(cudaFuncSetAttribute(w8_vocab_pipelined_kernel<TileCols, Stages, RowGroups>,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            static_cast<int>(Layout::kBytes)));
            configured[device] = true;
        }
    }
    const W8ContiguousOutput output{static_cast<__nv_bfloat16*>(out.data), weight.n};
    const dim3 grid(static_cast<unsigned>(weight.n / Layout::kRowsPerCta));
    CUDA_CHECK(pdl::launch_dependent(
        {grid, dim3(Layout::kThreads), Layout::kBytes, stream},
        w8_vocab_pipelined_kernel<TileCols, Stages, RowGroups>,
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const std::uint8_t*>(weight.qdata),
        static_cast<const std::uint8_t*>(weight.scales), output, x.ne[1], weight.k));
    return true;
}

void launch_vocab_2048_pipelined(const Tensor& x, const Weight& weight, Tensor& out,
                                 cudaStream_t stream) {
    const std::int32_t t = x.ne[1];
    if (t <= 8) {
        (void)try_launch_vocab_pipelined<8, 3, 2>(x, weight, out, stream);
        return;
    }
    if (t <= 16) {
        (void)try_launch_vocab_pipelined<16, 2, 2>(x, weight, out, stream);
        return;
    }
    if (t <= 24) {
        (void)try_launch_vocab_pipelined<24, 2, 2>(x, weight, out, stream);
        return;
    }
    if (!try_launch_vocab_pipelined<32, 2, 2>(x, weight, out, stream)) {
        (void)try_launch_vocab_pipelined<32, 2, 1>(x, weight, out, stream);
    }
}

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
            static const bool use_vocab_pipelined = [] {
                const char* raw = std::getenv("LUMENFOLD_W8_VOCAB_PIPE");
                return raw == nullptr || std::atoi(raw) != 0;
            }();
            if (weight.n == W8Q2bVocabularyGeometry::kOutputRows) {
                if (use_vocab_pipelined) {
                    launch_vocab_2048_pipelined(x, weight, out, stream);
                } else {
                    kQ2bVocabularyLaunchers[index](x, weight, out, stream);
                }
                return;
            }
            if (weight.n == W8Q2bDraftGeometry::kOutputRows) {
                if (use_vocab_pipelined) {
                    launch_vocab_2048_pipelined(x, weight, out, stream);
                } else {
                    kQ2bDraftLaunchers[index](x, weight, out, stream);
                }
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
