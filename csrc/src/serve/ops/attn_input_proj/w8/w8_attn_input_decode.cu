#include "ops/attn_input_proj/w8/w8_attn_input_kernels.h"

#include "core/device.h"

#include <stdexcept>
#include <string>
#include "ops/linear/w8/w8_k2048_decode.cuh"
#include "ops/linear/w8a8/w4fp4_decode.cuh"
#include "ops/linear/w8a8/w4fp4_plane.h"

namespace sinfer::ops::detail {

namespace {

/// These decode kernels bake their row split and their k into the instantiation,
/// so a shape that merely reaches one of them is not thereby served by it: it is
/// served by whichever model's constants that arm was written for. Name the shape
/// and refuse instead of computing a neighbour's projection.
void refuse_shape(const Weight& weight, const char* which) {
    throw std::invalid_argument(std::string("w8 attn_input decode: unregistered ") + which +
                                " geometry (n=" + std::to_string(weight.n) +
                                ", k=" + std::to_string(weight.k) + ")");
}

template <int RowsPerCta>
void launch_companion_decode(const Tensor& x, const Weight& weight, Tensor& q, Tensor& k, Tensor& v,
                             cudaStream_t stream) {
    constexpr int kRows = 6144;
    // k is not a template argument here, so the kernel's default (2048) is the
    // only k this instantiation computes correctly.
    if (weight.n != kRows || weight.k != 2048) { refuse_shape(weight, "companion"); }
    static_assert((4096 % RowsPerCta) == 0 && (1024 % RowsPerCta) == 0);
    using Output = W8SplitOutput3<4096, 1024, 1024>;
    const Output output{static_cast<__nv_bfloat16*>(q.data), static_cast<__nv_bfloat16*>(k.data),
                        static_cast<__nv_bfloat16*>(v.data)};
    w8_k2048_decode_kernel<kRows, RowsPerCta><<<kRows / RowsPerCta, RowsPerCta * 32, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const std::uint8_t*>(weight.qdata),
        static_cast<const std::uint8_t*>(weight.scales), output);
    CUDA_CHECK(cudaGetLastError());
}

template <int Rows, int QRows, int KvRows, int Hidden>
void launch_gated(const Tensor& x, const Weight& weight, Tensor& q, Tensor& gate, Tensor& k,
                  Tensor& v, cudaStream_t stream) {
    if (weight.k != Hidden) { refuse_shape(weight, "gated"); }
    constexpr int kRowsPerCta = 8;
    static_assert((QRows % kRowsPerCta) == 0 && (KvRows % kRowsPerCta) == 0);
    using Output4 = W8SplitOutput4<QRows, KvRows, QRows, KvRows>;
    const Output4 output{static_cast<__nv_bfloat16*>(q.data),
                         static_cast<__nv_bfloat16*>(k.data),
                         static_cast<__nv_bfloat16*>(gate.data),
                         static_cast<__nv_bfloat16*>(v.data)};
    // lumenfold vendor patch (PATCHES.md #22): fp4 profile decode reads
    // the derived NVFP4 plane (half the weight traffic).
    if (w4fp4_dense_decode_enabled() &&
        w8_prefill_quant_mode() == PrefillQuantMode::Fp4) {
        const W4Fp4Plane plane = w4fp4_plane_for(weight, stream);
        if (plane.codes != nullptr) {
            constexpr int kFastRows = 4;
            launch_w4fp4_kernel(
                dim3(Rows / kFastRows), dim3(kFastRows * 32), stream,
                w4fp4_decode_u4_kernel<Rows, kFastRows, 1, Output4, W8DecodeStoreEpilogue, Hidden,
                                       8>,
                static_cast<const __nv_bfloat16*>(x.data), plane.codes, plane.sf, plane.row_scales,
                output, W8DecodeStoreEpilogue{});
            return;
        }
    }
    w8_k2048_decode_kernel<Rows, kRowsPerCta, Output4, W8DecodeStoreEpilogue, Hidden>
        <<<Rows / kRowsPerCta, kRowsPerCta * 32, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const std::uint8_t*>(weight.qdata),
            static_cast<const std::uint8_t*>(weight.scales), output);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void w8_attn_input_decode_launch(const Tensor& x, const Weight& weight, Tensor& q, Tensor& gate,
                                 Tensor& k, Tensor& v, cudaStream_t stream) {
    // lumenfold vendor patch (PATCHES.md #13/#16): qwen3.5-0.8b/-2b fused qkgv
    // (5120 rows = q2048|k512|gate2048|v512; hidden 1024 or 2048).
    // lumenfold vendor patch (PATCHES.md #18): qwen3.5-4b & qwen4exp fused qkgv.
    if (weight.n == 13312) {
        launch_gated<13312, 6144, 512, 2560>(x, weight, q, gate, k, v, stream);
        return;
    }
    if (weight.n == 10240) {
        launch_gated<10240, 4096, 1024, 2560>(x, weight, q, gate, k, v, stream);
        return;
    }
    if (weight.n == 5120) {
        if (weight.k != 1024 && weight.k != 2048) { refuse_shape(weight, "gated 5120-row"); }
        constexpr int kRows08       = 5120;
        constexpr int kRowsPerCta08 = 8;
        using Output08              = W8SplitOutput4<2048, 512, 2048, 512>;
        const Output08 output{static_cast<__nv_bfloat16*>(q.data),
                              static_cast<__nv_bfloat16*>(k.data),
                              static_cast<__nv_bfloat16*>(gate.data),
                              static_cast<__nv_bfloat16*>(v.data)};
        const auto* xin    = static_cast<const __nv_bfloat16*>(x.data);
        const auto* codes  = static_cast<const std::uint8_t*>(weight.qdata);
        const auto* scales = static_cast<const std::uint8_t*>(weight.scales);
        const dim3 grid(kRows08 / kRowsPerCta08);
        if (weight.k == 1024) {
            w8_k2048_decode_kernel<kRows08, kRowsPerCta08, Output08, W8DecodeStoreEpilogue, 1024>
                <<<grid, kRowsPerCta08 * 32, 0, stream>>>(xin, codes, scales, output);
        } else {
            w8_k2048_decode_kernel<kRows08, kRowsPerCta08, Output08>
                <<<grid, kRowsPerCta08 * 32, 0, stream>>>(xin, codes, scales, output);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (weight.n != 9216 || weight.k != 2048) { refuse_shape(weight, "gated"); }
    launch_gated<9216, 4096, 512, 2048>(x, weight, q, gate, k, v, stream);
}

void w8_attn_input_decode_launch(const Tensor& x, const Weight& weight, Tensor& q, Tensor& k,
                                 Tensor& v, cudaStream_t stream) {
    // Qwen3's ungated fused qkv: 4096 rows = q2048 | k1024 | v1024, at k 1024 (0.6B) or
    // k 2048 (1.7B).
    if (weight.n == 4096) {
        if (weight.k != 1024 && weight.k != 2048) { refuse_shape(weight, "ungated 4096-row"); }
        constexpr int kRowsQwen3       = 4096;
        constexpr int kRowsPerCtaQwen3 = 8;
        static_assert((2048 % kRowsPerCtaQwen3) == 0 && (1024 % kRowsPerCtaQwen3) == 0);
        using OutputQwen3 = W8SplitOutput3<2048, 1024, 1024>;
        const OutputQwen3 output{static_cast<__nv_bfloat16*>(q.data),
                                 static_cast<__nv_bfloat16*>(k.data),
                                 static_cast<__nv_bfloat16*>(v.data)};
        if (weight.k == 2048) {
            w8_k2048_decode_kernel<kRowsQwen3, kRowsPerCtaQwen3, OutputQwen3,
                                   W8DecodeStoreEpilogue, 2048>
                <<<kRowsQwen3 / kRowsPerCtaQwen3, kRowsPerCtaQwen3 * 32, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(x.data),
                    static_cast<const std::uint8_t*>(weight.qdata),
                    static_cast<const std::uint8_t*>(weight.scales), output);
        } else {
            w8_k2048_decode_kernel<kRowsQwen3, kRowsPerCtaQwen3, OutputQwen3,
                                   W8DecodeStoreEpilogue, 1024>
                <<<kRowsQwen3 / kRowsPerCtaQwen3, kRowsPerCtaQwen3 * 32, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(x.data),
                    static_cast<const std::uint8_t*>(weight.qdata),
                    static_cast<const std::uint8_t*>(weight.scales), output);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    // tinyllama-1.1b's ungated fused qkv: 2560 rows = q2048 | k256 | v256 at
    // k 2048. 32 query heads and 4 KV heads at head dim 64.
    if (weight.n == 2560) {
        if (weight.k != 2048) { refuse_shape(weight, "ungated 2560-row"); }
        constexpr int kRowsTiny       = 2560;
        constexpr int kRowsPerCtaTiny = 8;
        static_assert((2048 % kRowsPerCtaTiny) == 0 && (256 % kRowsPerCtaTiny) == 0);
        using OutputTiny = W8SplitOutput3<2048, 256, 256>;
        const OutputTiny output{static_cast<__nv_bfloat16*>(q.data),
                                static_cast<__nv_bfloat16*>(k.data),
                                static_cast<__nv_bfloat16*>(v.data)};
        w8_k2048_decode_kernel<kRowsTiny, kRowsPerCtaTiny, OutputTiny, W8DecodeStoreEpilogue, 2048>
            <<<kRowsTiny / kRowsPerCtaTiny, kRowsPerCtaTiny * 32, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(x.data),
                static_cast<const std::uint8_t*>(weight.qdata),
                static_cast<const std::uint8_t*>(weight.scales), output);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    // lfm2-1.2b's ungated fused qkv: 3072 rows = q2048 | k512 | v512 at k 2048. 32 query heads
    // and 8 KV heads at head dim 64.
    if (weight.n == 3072) {
        if (weight.k != 2048) { refuse_shape(weight, "ungated 3072-row"); }
        constexpr int kRowsLfm2       = 3072;
        constexpr int kRowsPerCtaLfm2 = 8;
        static_assert((2048 % kRowsPerCtaLfm2) == 0 && (512 % kRowsPerCtaLfm2) == 0);
        using OutputLfm2 = W8SplitOutput3<2048, 512, 512>;
        const OutputLfm2 output{static_cast<__nv_bfloat16*>(q.data),
                                static_cast<__nv_bfloat16*>(k.data),
                                static_cast<__nv_bfloat16*>(v.data)};
        w8_k2048_decode_kernel<kRowsLfm2, kRowsPerCtaLfm2, OutputLfm2, W8DecodeStoreEpilogue, 2048>
            <<<kRowsLfm2 / kRowsPerCtaLfm2, kRowsPerCtaLfm2 * 32, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(x.data),
                static_cast<const std::uint8_t*>(weight.qdata),
                static_cast<const std::uint8_t*>(weight.scales), output);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    launch_companion_decode<8>(x, weight, q, k, v, stream);
}

void w8_companion_attn_input_decode_r4_launch(const Tensor& x, const Weight& weight, Tensor& q,
                                              Tensor& k, Tensor& v, cudaStream_t stream) {
    launch_companion_decode<4>(x, weight, q, k, v, stream);
}

void w8_companion_attn_input_decode_r16_launch(const Tensor& x, const Weight& weight, Tensor& q,
                                               Tensor& k, Tensor& v, cudaStream_t stream) {
    launch_companion_decode<16>(x, weight, q, k, v, stream);
}

} // namespace sinfer::ops::detail
