#include "ops/linear/w8/w8_rowsplit_gemm_simt.cuh"

#include "ops/common/math.h"
#include "core/device.h"
#include "ops/common/token_slices.h"
#include "ops/linear/w8/w8_dispatch.h"
#include "ops/linear/w8/w8_launch.h"
#include "ops/linear/w8a8/w4fp4_decode.cuh"
#include "ops/linear/w8a8/w4fp4_plane.h"

#include <cstdint>
#include <type_traits>

namespace sinfer::ops::detail {
namespace {

constexpr int kRowsPerBlockDefault = 8;
constexpr int kStages              = 2;

template <int ColsPerTile, bool Full, bool StageTail>
void launch_tt(const __nv_bfloat16* xp, const std::uint8_t* codes, const std::uint8_t* scales,
               __nv_bfloat16* outp, std::int32_t n, std::int32_t k, std::int32_t t,
               std::int32_t padded_k, std::int32_t full_slabs, cudaStream_t stream) {
    constexpr int kBlockThreads = kRowsPerBlockDefault * 32;
    const dim3 grid(static_cast<unsigned>(div_up(n, kRowsPerBlockDefault)),
                    static_cast<unsigned>(div_up(t, ColsPerTile)), 1u);
    const W8ContiguousOutput output{outp, n};
    w8_rowsplit_gemm_simt_kernel<W8RowSplitSimtSchedule, ColsPerTile, kRowsPerBlockDefault, kStages,
                                 Full, W8Epilogue::Store, W8ContiguousOutput, StageTail>
        <<<grid, kBlockThreads, 0, stream>>>(
        xp, codes, scales, output, n, k, t, padded_k, full_slabs);
}

template <int ColsPerTile, bool Full>
void launch_slice(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    const auto* xp       = static_cast<const __nv_bfloat16*>(x.data);
    const bool aligned_x = (x.ne[0] % 8) == 0 && (reinterpret_cast<std::uintptr_t>(xp) & 0xfu) == 0;
    const std::int32_t full_slabs = aligned_x ? x.ne[0] / 1024 : 0;

    const auto launch = [&](auto stage_tail) {
        launch_tt<ColsPerTile, Full, decltype(stage_tail)::value>(
            xp, static_cast<const std::uint8_t*>(w.qdata),
            static_cast<const std::uint8_t*>(w.scales),
            static_cast<__nv_bfloat16*>(out.data), out.ne[0], x.ne[0], x.ne[1],
            w.padded_shape[1], full_slabs, stream);
    };
    if (full_slabs > 0 && x.ne[0] % 1024 != 0) { launch(std::true_type{}); }
    else { launch(std::false_type{}); }
    CUDA_CHECK(cudaGetLastError());
}

template <int ColsPerTile>
void launch_route(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    const bool full = (out.ne[0] % kRowsPerBlockDefault) == 0 && (x.ne[1] % ColsPerTile) == 0;
    for_each_token_slice(x.ne[1], ColsPerTile, [&](std::int32_t offset, std::int32_t count) {
        const Tensor x_slice = x.slice(1, offset, count);
        Tensor out_slice     = out.slice(1, offset, count);
        if (full) {
            launch_slice<ColsPerTile, true>(x_slice, w, out_slice, stream);
        } else {
            launch_slice<ColsPerTile, false>(x_slice, w, out_slice, stream);
        }
    });
}

} // namespace

void launch_w8_simt_r8_c4_impl(const Tensor& x, const Weight& w, Tensor& out, bool allow_w4,
                                cudaStream_t stream) {
    // lumenfold vendor patch (PATCHES.md #22): fp4 profile T=1..16 decode for
    // AllowA8 SIMT-routed projections; LinearPolicy::A16Only callers (e.g.
    // lm_head) enter via launch_w8_simt_r8_c4_a16 with allow_w4=false.
    if (allow_w4 && x.ne[1] >= 1 && x.ne[1] <= 16 && w4fp4_dense_decode_enabled() &&
        w8_prefill_quant_mode() == PrefillQuantMode::Fp4) {
        const W4Fp4Plane plane = w4fp4_plane_for(w, stream);
        if (plane.codes != nullptr) {
            const auto* xp = static_cast<const __nv_bfloat16*>(x.data);
            const W8ContiguousOutput output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]};
            const std::int32_t tokens = x.ne[1];
            const auto launch = [&](auto rows_c, auto k_c, auto cta_rows_c, auto warps_per_row_c,
                                    auto t1_min_blocks_c) {
                constexpr std::int32_t kRows       = decltype(rows_c)::value;
                constexpr std::int32_t kKd         = decltype(k_c)::value;
                constexpr std::int32_t kRowsPerCta = decltype(cta_rows_c)::value;
                constexpr std::int32_t kWarpsPerRow = decltype(warps_per_row_c)::value;
                constexpr std::int32_t kT1MinBlocks = decltype(t1_min_blocks_c)::value;
                if (tokens == 1) {
                    if (w4fp4_u4_enabled()) {
                        const dim3 grid(static_cast<unsigned>(kRows / kRowsPerCta));
                        const dim3 block(static_cast<unsigned>(kRowsPerCta * kWarpsPerRow * 32));
                        launch_w4fp4_kernel(
                            grid, block, stream,
                            w4fp4_decode_u4_kernel<kRows, kRowsPerCta, kWarpsPerRow,
                                                   W8ContiguousOutput, W8DecodeStoreEpilogue, kKd,
                                                   kT1MinBlocks>,
                            xp, plane.codes, plane.sf, plane.row_scales, output,
                            W8DecodeStoreEpilogue{});
                    } else {
                        constexpr std::int32_t kLegRows = (kRows >= 131072 ? 8 : 4);
                        w4fp4_decode_kernel<kRows, kLegRows, W8ContiguousOutput,
                                            W8DecodeStoreEpilogue, kKd>
                            <<<kRows / kLegRows, kLegRows * 32, 0, stream>>>(
                                xp, plane.codes, plane.sf, plane.row_scales, output,
                                W8DecodeStoreEpilogue{});
                        CUDA_CHECK(cudaGetLastError());
                    }
                } else {
                    constexpr std::int32_t kBatchCtaRows = (kRows <= 512 ? 2 : 4);
                    const bool use_u4                    = w4fp4_u4_enabled();
                    const auto launch_batch              = [&](auto max_tok_c, auto exact_c) {
                        constexpr std::int32_t kMaxTok = decltype(max_tok_c)::value;
                        constexpr bool kExact          = decltype(exact_c)::value;
                        constexpr std::int32_t kBatchMinBlocks =
                            (kBatchCtaRows <= 2 ? 16 : (kMaxTok <= 8 ? 8 : 6));
                        if (use_u4) {
                            const dim3 grid(static_cast<unsigned>(kRows / kBatchCtaRows));
                            const dim3 block(static_cast<unsigned>(kBatchCtaRows * 32));
                            launch_w4fp4_kernel(
                                grid, block, stream,
                                w4fp4_decode_u4_batch_kernel<kRows, kBatchCtaRows,
                                                             W8ContiguousOutput, kMaxTok, kKd,
                                                             W4Fp4BatchStoreEpilogue, kExact,
                                                             kBatchMinBlocks>,
                                xp, plane.codes, plane.sf, plane.row_scales, output, tokens,
                                W4Fp4BatchStoreEpilogue{});
                        } else {
                            constexpr std::int32_t kLegRows = (kRows >= 131072 ? 8 : 4);
                            w4fp4_decode_batch_kernel<kRows, kLegRows, W8ContiguousOutput, kMaxTok,
                                                      kKd, W4Fp4BatchStoreEpilogue, kExact>
                                <<<kRows / kLegRows, kLegRows * 32, 0, stream>>>(
                                    xp, plane.codes, plane.sf, plane.row_scales, output, tokens,
                                    W4Fp4BatchStoreEpilogue{});
                            CUDA_CHECK(cudaGetLastError());
                        }
                    };
                    if (tokens == 2) {
                        launch_batch(std::integral_constant<std::int32_t, 2>{}, std::true_type{});
                    } else if (tokens == 4) {
                        launch_batch(std::integral_constant<std::int32_t, 4>{}, std::true_type{});
                    } else if (tokens < 4) {
                        launch_batch(std::integral_constant<std::int32_t, 4>{}, std::false_type{});
                    } else if (tokens == 8) {
                        launch_batch(std::integral_constant<std::int32_t, 8>{}, std::true_type{});
                    } else if (tokens < 8) {
                        launch_batch(std::integral_constant<std::int32_t, 8>{}, std::false_type{});
                    } else if (tokens == 16) {
                        launch_batch(std::integral_constant<std::int32_t, 16>{}, std::true_type{});
                    } else {
                        launch_batch(std::integral_constant<std::int32_t, 16>{}, std::false_type{});
                    }
                }
            };
            const auto try_shape = [&](auto rows_c, auto k_c, auto cta_rows_c, auto warps_c,
                                       auto min_blocks_c) -> bool {
                if (out.ne[0] == decltype(rows_c)::value && x.ne[0] == decltype(k_c)::value) {
                    launch(rows_c, k_c, cta_rows_c, warps_c, min_blocks_c);
                    return true;
                }
                return false;
            };
            using I1    = std::integral_constant<std::int32_t, 1>;
            using I2    = std::integral_constant<std::int32_t, 2>;
            using I4    = std::integral_constant<std::int32_t, 4>;
            using I5    = std::integral_constant<std::int32_t, 5>;
            using I8    = std::integral_constant<std::int32_t, 8>;
            using I16   = std::integral_constant<std::int32_t, 16>;
            using I512  = std::integral_constant<std::int32_t, 512>;
            using I2048 = std::integral_constant<std::int32_t, 2048>;
            using I2560 = std::integral_constant<std::int32_t, 2560>;
            using I6144 = std::integral_constant<std::int32_t, 6144>;
            if (try_shape(I2560{}, I6144{}, I2{}, I1{}, I16{}) ||
                try_shape(I2560{}, std::integral_constant<std::int32_t, 4096>{}, I2{}, I1{}, I16{}) ||
                try_shape(I2560{}, std::integral_constant<std::int32_t, 9216>{}, I2{}, I1{}, I16{}) ||
                try_shape(std::integral_constant<std::int32_t, 16384>{}, I2560{}, I4{}, I1{}, I8{}) ||
                try_shape(std::integral_constant<std::int32_t, 13312>{}, I2560{}, I4{}, I1{}, I8{}) ||
                try_shape(I6144{}, I2560{}, I4{}, I1{}, I8{}) ||
                try_shape(I512{}, I2560{}, I1{}, I5{}, I8{}) ||
                try_shape(std::integral_constant<std::int32_t, 248320>{}, I2560{}, I8{}, I1{}, I2{}) ||
                // Qwen4-35B (H=2048) projections and vocab heads.
                try_shape(I2048{}, std::integral_constant<std::int32_t, 4096>{}, I2{}, I1{}, I16{}) ||
                try_shape(I2048{}, I512{}, I4{}, I1{}, I8{}) ||
                try_shape(std::integral_constant<std::int32_t, 9216>{}, I2048{}, I4{}, I1{}, I8{}) ||
                try_shape(std::integral_constant<std::int32_t, 12288>{}, I2048{}, I4{}, I1{}, I8{}) ||
                try_shape(std::integral_constant<std::int32_t, 248320>{}, I2048{}, I8{}, I1{}, I4{}) ||
                try_shape(std::integral_constant<std::int32_t, 131072>{}, I2048{}, I8{}, I1{}, I4{})) {
                return;
            }
        }
    }
    if (x.ne[1] == 1) { launch_route<1>(x, w, out, stream); }
    else { launch_route<4>(x, w, out, stream); }
}

} // namespace

void launch_w8_simt_r8_c4(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    launch_w8_simt_r8_c4_impl(x, w, out, /*allow_w4=*/true, stream);
}

void launch_w8_simt_r8_c4_a16(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    launch_w8_simt_r8_c4_impl(x, w, out, /*allow_w4=*/false, stream);
}

void launch_w8_simt_r8_c8(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    if (x.ne[1] == 1) { launch_route<1>(x, w, out, stream); }
    else { launch_route<8>(x, w, out, stream); }
}

} // namespace sinfer::ops::detail
