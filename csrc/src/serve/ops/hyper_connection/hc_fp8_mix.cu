#include "ops/hyper_connection/hc_fp8_mix.h"

#include "core/device.h"
#include "ops/hyper_connection/hc_fp8_mix.cuh"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace sinfer::ops::detail {
namespace {

using namespace sinfer::ops::detail::hc_fp8;

std::size_t round_256(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

struct HcFp8DevState {
    std::atomic<bool> ready{false};
    bool ok = false;
    int sms = 0;
    int max_smem = 0;
    bool shape_ok[2][3] = {}; // [0=(2048,256), 1=(2560,320)] x [0=T4, 1=T8, 2=T16]
    HcFp8Sync* sync = nullptr;
    std::atomic<std::uint32_t> slot{0};
};

HcFp8DevState g_hc_fp8_dev[16];
std::mutex g_hc_fp8_mu;

bool ensure_hc_fp8_device(cudaStream_t stream, int shape_idx = -1, int t_idx = -1,
                          int* sms_out = nullptr, HcFp8Sync** sync_out = nullptr,
                          bool allow_init = true) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        (void)cudaGetLastError();
        return false;
    }
    HcFp8DevState& d = g_hc_fp8_dev[dev];
    if (!d.ready.load(std::memory_order_acquire)) {
        if (!allow_init) { return false; }
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        if (stream != nullptr && cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
            cap_status != cudaStreamCaptureStatusNone) {
            return false;
        }
        std::lock_guard<std::mutex> lock(g_hc_fp8_mu);
        if (!d.ready.load(std::memory_order_relaxed)) {
            int sms = 0, optin = 0;
            bool ok = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
                      cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) ==
                          cudaSuccess &&
                      sms > 0;
            HcFp8Sync* sync_ptr = nullptr;
            if (ok) {
                const std::size_t sync_bytes = static_cast<std::size_t>(kFusedSlots) * sizeof(HcFp8Sync);
                ok = cudaMalloc(reinterpret_cast<void**>(&sync_ptr), sync_bytes) == cudaSuccess &&
                     cudaMemset(sync_ptr, 0, sync_bytes) == cudaSuccess;
            }
            const auto set_attr = [&](auto* fn, std::size_t smem) {
                return static_cast<std::size_t>(optin) >= smem &&
                       cudaFuncSetAttribute(reinterpret_cast<const void*>(fn),
                                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            static_cast<int>(smem)) == cudaSuccess;
            };
            const auto cfg_group = [&]<int kHcN, int kHcLR, int kMaxT>() {
                constexpr std::size_t kSmem = sizeof(HcFp8FusedSmem<kHcN, kHcLR, kMaxT>);
                return set_attr(fp8_hc_fused_kernel<kHcN, kHcLR, kMaxT, false, false>, kSmem) &&
                       set_attr(fp8_hc_fused_kernel<kHcN, kHcLR, kMaxT, false, true>, kSmem) &&
                       set_attr(fp8_hc_fused_kernel<kHcN, kHcLR, kMaxT, true, false>, kSmem) &&
                       set_attr(fp8_hc_fused_kernel<kHcN, kHcLR, kMaxT, true, true>, kSmem);
            };
            if (ok) {
                d.shape_ok[0][0] = cfg_group.template operator()<2048, 256, 4>();
                d.shape_ok[0][1] = cfg_group.template operator()<2048, 256, 8>();
                d.shape_ok[0][2] = cfg_group.template operator()<2048, 256, 16>();
                d.shape_ok[1][0] = cfg_group.template operator()<2560, 320, 4>();
                d.shape_ok[1][1] = cfg_group.template operator()<2560, 320, 8>();
                d.shape_ok[1][2] = cfg_group.template operator()<2560, 320, 16>();
                (void)cudaGetLastError();
                const bool any_shape = d.shape_ok[0][0] || d.shape_ok[0][1] || d.shape_ok[0][2] ||
                                       d.shape_ok[1][0] || d.shape_ok[1][1] || d.shape_ok[1][2];
                if (!any_shape) { ok = false; }
            }
            if (!ok && sync_ptr != nullptr) {
                (void)cudaFree(sync_ptr);
                sync_ptr = nullptr;
            }
            (void)cudaGetLastError();
            d.sms      = sms;
            d.max_smem = optin;
            d.sync     = sync_ptr;
            d.ok       = ok;
            d.ready.store(true, std::memory_order_release);
        }
    }
    if (!d.ok) { return false; }
    if (shape_idx >= 0 && t_idx >= 0 && !d.shape_ok[shape_idx][t_idx]) { return false; }
    if (sms_out != nullptr) { *sms_out = d.sms; }
    if (sync_out != nullptr) {
        const std::uint32_t slot = d.slot.fetch_add(1u, std::memory_order_relaxed) % kFusedSlots;
        *sync_out = d.sync + slot;
    }
    return true;
}

bool try_launch_fused_t1_16(
    const __nv_bfloat16* combine_block_output, const float* combine_extra,
    const float* combine_inject, const Tensor& residual, __nv_bfloat16* residual_out,
    const HyperConnectionWeights& weights, std::int32_t hidden, std::int32_t low_rank,
    std::int32_t tokens, float eps, Tensor& mixed, Tensor* inject, WorkspaceArena& workspace,
    cudaStream_t stream) {
    const bool is_2048 = (hidden == 2048 && low_rank == 256);
    const bool is_2560 = (hidden == 2560 && low_rank == 320);
    if (!is_2048 && !is_2560) { return false; }

    const bool has_combine = combine_block_output != nullptr;
    const bool has_inject  = inject != nullptr;
    if ((reinterpret_cast<std::uintptr_t>(residual.data) & 15u) != 0 ||
        (reinterpret_cast<std::uintptr_t>(weights.norm.data) & 15u) != 0 ||
        (reinterpret_cast<std::uintptr_t>(mixed.data) & 15u) != 0 ||
        (reinterpret_cast<std::uintptr_t>(weights.down.qdata) & 15u) != 0 ||
        (reinterpret_cast<std::uintptr_t>(weights.up.qdata) & 15u) != 0) {
        return false;
    }
    if (has_combine) {
        if ((reinterpret_cast<std::uintptr_t>(combine_block_output) & 15u) != 0 ||
            (reinterpret_cast<std::uintptr_t>(residual_out) & 15u) != 0 ||
            (combine_extra != nullptr && (reinterpret_cast<std::uintptr_t>(combine_extra) & 15u) != 0) ||
            combine_inject == nullptr ||
            (has_inject && combine_inject == static_cast<const float*>(inject->data))) {
            return false;
        }
    }
    if (has_inject && ((reinterpret_cast<std::uintptr_t>(weights.inject.qdata) & 15u) != 0)) {
        return false;
    }

    const int shape_idx = is_2048 ? 0 : 1;
    const int t_idx     = (tokens <= 4) ? 0 : (tokens <= 8 ? 1 : 2);
    const std::size_t cnp_bytes =
        round_256(static_cast<std::size_t>(tokens) * (2 * kFusedHC) * low_rank * sizeof(float));
    const std::size_t inj_bytes =
        has_inject
            ? round_256(static_cast<std::size_t>(tokens) * (2 * kFusedHC) * kFusedHC * sizeof(float))
            : 0;
    const std::size_t inv_bytes =
        round_256(static_cast<std::size_t>(tokens) * kFusedHC * sizeof(float));
    const std::size_t need_bytes = cnp_bytes + inj_bytes + inv_bytes + 3 * 256;
    if (workspace.used() + need_bytes > workspace.capacity()) { return false; }

    int nb          = 0;
    HcFp8Sync* sync = nullptr;
    if (!ensure_hc_fp8_device(stream, shape_idx, t_idx, &nb, &sync, true)) { return false; }

    auto scope       = workspace.scope();
    DeviceSpan cnp_s = workspace.alloc_bytes(cnp_bytes);
    DeviceSpan inj_s = has_inject ? workspace.alloc_bytes(inj_bytes) : DeviceSpan{};
    DeviceSpan inv_s = workspace.alloc_bytes(inv_bytes);

    const int norm_items = tokens * kFusedHC;
    const int cn_down    = (low_rank / 32) * (2 * kFusedHC);
    const int cn_nd      = has_inject ? (cn_down + (2 * kFusedHC)) : cn_down;
    const int min_nu     = hidden / 32;
    const int max_nu     = hidden / 16;
    const int nu         = std::max(min_nu, std::min(max_nu, nb - norm_items - cn_nd));

    HcFp8FusedParams p{};
    p.residual             = static_cast<const __nv_bfloat16*>(residual.data);
    p.residual_out         = has_combine ? residual_out : nullptr;
    p.combine_block_output = combine_block_output;
    p.combine_extra        = combine_extra;
    p.combine_inject       = combine_inject;
    p.gamma                = static_cast<const float*>(weights.norm.data);
    p.down_codes           = static_cast<const std::uint8_t*>(weights.down.qdata);
    p.down_scales          = static_cast<const std::uint16_t*>(weights.down.scales);
    p.up_codes             = static_cast<const std::uint8_t*>(weights.up.qdata);
    p.up_scales            = static_cast<const std::uint16_t*>(weights.up.scales);
    p.inject_weight =
        has_inject ? static_cast<const __nv_bfloat16*>(weights.inject.qdata) : nullptr;
    p.cnp        = static_cast<float*>(cnp_s.data);
    p.cnp_inj    = has_inject ? static_cast<float*>(inj_s.data) : nullptr;
    p.inv        = static_cast<float*>(inv_s.data);
    p.mixed      = static_cast<__nv_bfloat16*>(mixed.data);
    p.inject_out = has_inject ? static_cast<float*>(inject->data) : nullptr;
    p.sync       = sync;
    p.eps        = eps;
    p.tokens     = tokens;
    p.nb         = nb;
    p.norm_items = norm_items;
    p.nu         = nu;

    const auto launch = [&]<int kHcN, int kHcLR, int kMaxT>() {
        const pdl::LaunchConfig cfg{dim3(static_cast<unsigned>(nb)), dim3(kThreads),
                                    sizeof(HcFp8FusedSmem<kHcN, kHcLR, kMaxT>), stream};
        if (has_combine) {
            if (has_inject) {
                CUDA_CHECK(pdl::launch_dependent(
                    cfg, fp8_hc_fused_kernel<kHcN, kHcLR, kMaxT, true, true>, p));
            } else {
                CUDA_CHECK(pdl::launch_dependent(
                    cfg, fp8_hc_fused_kernel<kHcN, kHcLR, kMaxT, true, false>, p));
            }
        } else {
            if (has_inject) {
                CUDA_CHECK(pdl::launch_dependent(
                    cfg, fp8_hc_fused_kernel<kHcN, kHcLR, kMaxT, false, true>, p));
            } else {
                CUDA_CHECK(pdl::launch_dependent(
                    cfg, fp8_hc_fused_kernel<kHcN, kHcLR, kMaxT, false, false>, p));
            }
        }
    };
    if (is_2048) {
        if (tokens <= 4) { launch.template operator()<2048, 256, 4>(); }
        else if (tokens <= 8) { launch.template operator()<2048, 256, 8>(); }
        else { launch.template operator()<2048, 256, 16>(); }
    } else {
        if (tokens <= 4) { launch.template operator()<2560, 320, 4>(); }
        else if (tokens <= 8) { launch.template operator()<2560, 320, 8>(); }
        else { launch.template operator()<2560, 320, 16>(); }
    }
    return true;
}

bool try_launch_a8_t_gt16(
    const __nv_bfloat16* combine_block_output, const float* combine_extra,
    const float* combine_inject, const Tensor& residual, __nv_bfloat16* residual_out,
    const HyperConnectionWeights& weights, std::int32_t hidden, std::int32_t low_rank,
    std::int32_t tokens, float eps, Tensor& mixed, Tensor* inject, WorkspaceArena& workspace,
    cudaStream_t stream) {
    if (hidden != kA8Width || low_rank != kA8Rank) { return false; }

    const bool has_combine = combine_block_output != nullptr;
    const bool has_inject  = inject != nullptr;
    if ((reinterpret_cast<std::uintptr_t>(residual.data) & 15u) != 0 ||
        (reinterpret_cast<std::uintptr_t>(weights.norm.data) & 15u) != 0 ||
        (reinterpret_cast<std::uintptr_t>(mixed.data) & 15u) != 0 ||
        (reinterpret_cast<std::uintptr_t>(weights.down.qdata) & 15u) != 0 ||
        (reinterpret_cast<std::uintptr_t>(weights.up.qdata) & 15u) != 0) {
        return false;
    }
    if (has_combine) {
        if ((reinterpret_cast<std::uintptr_t>(combine_block_output) & 15u) != 0 ||
            (reinterpret_cast<std::uintptr_t>(residual_out) & 15u) != 0 ||
            (combine_extra != nullptr && (reinterpret_cast<std::uintptr_t>(combine_extra) & 15u) != 0) ||
            combine_inject == nullptr ||
            (has_inject && combine_inject == static_cast<const float*>(inject->data))) {
            return false;
        }
    }
    if (has_inject && ((reinterpret_cast<std::uintptr_t>(weights.inject.qdata) & 15u) != 0)) {
        return false;
    }

    const std::size_t norm_bytes =
        round_256(static_cast<std::size_t>(tokens) * kA8Total * sizeof(__nv_bfloat16));
    const std::size_t codes_bytes = round_256(static_cast<std::size_t>(tokens) * kA8Total);
    const std::size_t partials_bytes =
        round_256(static_cast<std::size_t>(tokens) * kA8Parts * kA8Rank * sizeof(float));
    const std::size_t seg_scales_bytes =
        round_256(static_cast<std::size_t>(tokens) * kA8Parts * sizeof(float));
    const std::size_t inj_bytes =
        has_inject
            ? round_256(static_cast<std::size_t>(tokens) * kA8Parts * kA8Streams * sizeof(float))
            : 0;
    const std::size_t up_scales_bytes =
        round_256(static_cast<std::size_t>(tokens) * sizeof(float));
    const std::size_t need_bytes = norm_bytes + codes_bytes + partials_bytes + seg_scales_bytes +
                                   inj_bytes + up_scales_bytes + 6 * 256;
    if (workspace.used() + need_bytes > workspace.capacity()) { return false; }

    auto scope            = workspace.scope();
    DeviceSpan norm_span  = workspace.alloc_bytes(norm_bytes);
    DeviceSpan codes_span = workspace.alloc_bytes(codes_bytes);
    DeviceSpan part_span  = workspace.alloc_bytes(partials_bytes);
    DeviceSpan seg_span   = workspace.alloc_bytes(seg_scales_bytes);
    DeviceSpan inj_span   = has_inject ? workspace.alloc_bytes(inj_bytes) : DeviceSpan{};
    DeviceSpan up_sc_span = workspace.alloc_bytes(up_scales_bytes);

    auto* normalized      = static_cast<__nv_bfloat16*>(norm_span.data);
    auto* codes           = static_cast<std::uint8_t*>(codes_span.data);
    auto* partials        = static_cast<float*>(part_span.data);
    auto* seg_scales      = static_cast<float*>(seg_span.data);
    auto* inj_partials    = has_inject ? static_cast<float*>(inj_span.data) : nullptr;
    auto* up_scales       = static_cast<float*>(up_sc_span.data);
    const auto* res_ptr   = static_cast<const __nv_bfloat16*>(residual.data);
    const auto* gamma     = static_cast<const float*>(weights.norm.data);
    const auto* inj_w     = has_inject ? static_cast<const __nv_bfloat16*>(weights.inject.qdata) : nullptr;
    const auto* down_w    = static_cast<const std::uint8_t*>(weights.down.qdata);
    const auto* down_sc   = static_cast<const std::uint16_t*>(weights.down.scales);
    const auto* up_w      = static_cast<const std::uint8_t*>(weights.up.qdata);
    const auto* up_sc     = static_cast<const std::uint16_t*>(weights.up.scales);
    auto* mixed_ptr       = static_cast<__nv_bfloat16*>(mixed.data);
    float* inject_out_ptr = has_inject ? static_cast<float*>(inject->data) : nullptr;

    const auto launch_enc = [&]<bool kComb, bool kInj>() {
        const pdl::LaunchConfig cfg{dim3(static_cast<unsigned>(tokens * kA8Streams)), dim3(256), 0,
                                    stream};
        CUDA_CHECK(pdl::launch_dependent(
            cfg, hc_fp8_combine_encode_kernel<kComb, kInj>, res_ptr,
            kComb ? residual_out : nullptr, combine_block_output, combine_extra, combine_inject,
            gamma, inj_w, eps, tokens, normalized, codes, seg_scales, inj_partials));
    };
    if (has_combine) {
        if (has_inject) { launch_enc.template operator()<true, true>(); }
        else { launch_enc.template operator()<true, false>(); }
    } else {
        if (has_inject) { launch_enc.template operator()<false, true>(); }
        else { launch_enc.template operator()<false, false>(); }
    }

    const dim3 down_grid(static_cast<unsigned>(kA8Parts * (kA8Rank / 16)),
                         static_cast<unsigned>((tokens + 31) / 32));
    CUDA_CHECK(pdl::launch_dependent({down_grid, dim3(128), 0, stream}, hc_fp8_down_a8_kernel,
                                     codes, down_w, partials, tokens));

    const pdl::LaunchConfig fin_cfg{dim3(static_cast<unsigned>(tokens)), dim3(256), 0, stream};
    if (has_inject) {
        CUDA_CHECK(pdl::launch_dependent(fin_cfg, hc_fp8_finish_down_kernel<true>, partials,
                                         seg_scales, down_sc, inj_partials, codes, up_scales,
                                         inject_out_ptr));
    } else {
        CUDA_CHECK(pdl::launch_dependent(fin_cfg, hc_fp8_finish_down_kernel<false>, partials,
                                         seg_scales, down_sc, inj_partials, codes, up_scales,
                                         inject_out_ptr));
    }

    const dim3 up_grid(static_cast<unsigned>(kA8Width / 8),
                       static_cast<unsigned>((tokens + 31) / 32));
    CUDA_CHECK(pdl::launch_dependent({up_grid, dim3(256), 0, stream}, hc_fp8_up_a8_kernel, codes,
                                     up_scales, up_w, up_sc, normalized, mixed_ptr, tokens));
    return true;
}

} // namespace

bool hc_fp8_enabled() noexcept {
    static const bool enabled = [] {
        const char* raw = std::getenv("LUMENFOLD_HC_FP8");
        return raw == nullptr || *raw == '\0' || std::strcmp(raw, "0") != 0;
    }();
    return enabled;
}

void prewarm_hc_fp8_device() { (void)ensure_hc_fp8_device(nullptr, -1, -1, nullptr, nullptr, true); }

std::size_t hc_fp8_mix_workspace_capacity_bytes(std::int32_t streams, std::int32_t hidden,
                                                std::int32_t low_rank, std::int32_t min_tokens,
                                                std::int32_t max_tokens) {
    if (streams != kFusedHC) { return 0; }
    std::size_t peak = 0;
    if ((hidden == 2048 && low_rank == 256) || (hidden == 2560 && low_rank == 320)) {
        if (min_tokens <= 16) {
            prewarm_hc_fp8_device();
            const std::int32_t fused_t = std::min<std::int32_t>(max_tokens, 16);
            peak = std::max(
                peak,
                round_256(static_cast<std::size_t>(fused_t) * (2 * kFusedHC) * low_rank * sizeof(float)) +
                    round_256(static_cast<std::size_t>(fused_t) * (2 * kFusedHC) * kFusedHC *
                              sizeof(float)) +
                    round_256(static_cast<std::size_t>(fused_t) * kFusedHC * sizeof(float)) +
                    3 * 256);
        }
    }
    if (hidden == kA8Width && low_rank == kA8Rank && max_tokens > 16) {
        const std::size_t t = static_cast<std::size_t>(max_tokens);
        peak                = std::max(
            peak,
            round_256(t * kA8Total * sizeof(__nv_bfloat16)) + round_256(t * kA8Total) +
                round_256(t * kA8Parts * kA8Rank * sizeof(float)) +
                round_256(t * kA8Parts * sizeof(float)) +
                round_256(t * kA8Parts * kA8Streams * sizeof(float)) +
                round_256(t * sizeof(float)) + 6 * 256);
    }
    return peak;
}

bool try_launch_hc_fp8_mix(
    const __nv_bfloat16* combine_block_output, const float* combine_extra,
    const float* combine_inject, const Tensor& residual, __nv_bfloat16* residual_out,
    const HyperConnectionWeights& weights, std::int32_t streams, std::int32_t hidden,
    std::int32_t low_rank, std::int32_t tokens, float eps, Tensor& mixed, Tensor* inject,
    WorkspaceArena& workspace, cudaStream_t stream) {
    if (!hc_fp8_enabled() || streams != kFusedHC ||
        weights.down.qtype != QType::FP8_E4M3FN_ROW_BF16S ||
        weights.up.qtype != QType::FP8_E4M3FN_ROW_BF16S || tokens <= 0) {
        return false;
    }
    if (tokens <= 16) {
        return try_launch_fused_t1_16(combine_block_output, combine_extra, combine_inject, residual,
                                      residual_out, weights, hidden, low_rank, tokens, eps, mixed,
                                      inject, workspace, stream);
    }
    return try_launch_a8_t_gt16(combine_block_output, combine_extra, combine_inject, residual,
                                residual_out, weights, hidden, low_rank, tokens, eps, mixed, inject,
                                workspace, stream);
}

} // namespace sinfer::ops::detail
