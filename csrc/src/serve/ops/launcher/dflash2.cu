#include "ops/launcher/dflash2.h"

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/kernel/dflash2.cuh"

namespace sinfer::ops::detail {

void dflash_conv_launch(const Tensor& input, const Tensor& dynamic, const Tensor& base,
                        std::int32_t stage, std::int32_t width, const Tensor* residual, Tensor& out,
                        std::int32_t groups, cudaStream_t stream) {
    const std::int32_t hidden  = input.ne[0];
    const std::int32_t columns = input.ne[1];
    const long long threads    = static_cast<long long>(hidden / 8) * columns;
    constexpr int kBlock       = 256;
    dflash_conv_kernel<<<static_cast<unsigned>((threads + kBlock - 1) / kBlock), kBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(input.data), static_cast<const __nv_bfloat16*>(dynamic.data),
        static_cast<const __nv_bfloat16*>(base.data),
        residual != nullptr ? static_cast<const __nv_bfloat16*>(residual->data) : nullptr,
        static_cast<__nv_bfloat16*>(out.data), hidden, columns, groups, stage, width);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_select_top_k_launch(const Tensor& logits, std::int32_t domain, Tensor& ids,
                                Tensor& values, cudaStream_t stream) {
    const std::int32_t k       = ids.ne[0];
    const std::int32_t columns = ids.ne[1];
    const auto* source         = static_cast<const __nv_bfloat16*>(logits.data);
    auto* id_out               = static_cast<int*>(ids.data);
    auto* value_out            = static_cast<float*>(values.data);
    const bool use_split = domain >= 32768 && columns <= dflash2::kTopKMaxColumns;
    if (use_split) {
        const int chunks = columns <= 8 ? 64 : (columns <= 20 ? 32 : (columns <= 44 ? 16 : 8));
        const dim3 grid(static_cast<unsigned>(chunks), static_cast<unsigned>(columns));
        const auto run_split = [&]<int MaxK>() {
            CUDA_CHECK(pdl::launch_dependent({grid, dim3(256), 0, stream},
                                             dflash_top_k_split_kernel<MaxK>, source, logits.ne[0],
                                             domain, k, chunks, id_out, value_out));
        };
        if (k <= 8) {
            run_split.template operator()<8>();
        } else if (k <= 16) {
            run_split.template operator()<16>();
        } else {
            run_split.template operator()<32>();
        }
    } else {
        const auto run_single = [&]<int MaxK>() {
            CUDA_CHECK(pdl::launch_dependent({dim3(static_cast<unsigned>(columns)), dim3(256), 0,
                                              stream},
                                             dflash_top_k_kernel<MaxK>, source, logits.ne[0],
                                             domain, k, id_out, value_out));
        };
        if (k <= 8) {
            run_single.template operator()<8>();
        } else if (k <= 16) {
            run_single.template operator()<16>();
        } else {
            run_single.template operator()<32>();
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

void dflash_select_walk_launch(const Tensor& anchors, const Tensor& ids, const Tensor& values,
                               const Tensor& hidden, const Tensor& predecessor,
                               const Tensor& successor, std::int32_t positions, Tensor& drafts,
                               cudaStream_t stream, const Tensor* frontiers,
                               const SamplingConfig* sampling, Tensor* draft_dist_ids,
                               Tensor* draft_dist_probs, Tensor* draft_chosen_prob) {
    const std::int32_t k     = ids.ne[0];
    const std::int32_t lanes = ids.ne[1] / positions;
    dflash_walk_kernel<<<lanes, 32 * k, 0, stream>>>(
        static_cast<const std::int32_t*>(anchors.data), static_cast<const std::int32_t*>(ids.data),
        static_cast<const float*>(values.data), static_cast<const __nv_bfloat16*>(hidden.data),
        static_cast<const __nv_bfloat16*>(predecessor.data),
        static_cast<const __nv_bfloat16*>(successor.data), k, positions, hidden.ne[0],
        predecessor.ne[1], static_cast<std::int32_t*>(drafts.data),
        frontiers != nullptr ? static_cast<const std::int32_t*>(frontiers->data) : nullptr,
        sampling,
        draft_dist_ids != nullptr ? static_cast<std::int32_t*>(draft_dist_ids->data) : nullptr,
        draft_dist_probs != nullptr ? static_cast<float*>(draft_dist_probs->data) : nullptr,
        draft_chosen_prob != nullptr ? static_cast<float*>(draft_chosen_prob->data) : nullptr);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_apply_suffix_overrides_launch(std::int32_t* drafts, float* draft_chosen_prob,
                                          const std::int32_t* override_tokens,
                                          const std::uint8_t* override_valid,
                                          std::int32_t draft_stride, std::int32_t k,
                                          std::int32_t batch_size, cudaStream_t stream) {
    if (drafts == nullptr || override_tokens == nullptr || override_valid == nullptr || k <= 0 ||
        batch_size <= 0) {
        return;
    }
    const std::int32_t total  = k * batch_size;
    const unsigned int blocks = static_cast<unsigned int>((total + 127) / 128);
    dflash_apply_suffix_overrides_kernel<<<blocks, 128, 0, stream>>>(
        drafts, draft_chosen_prob, override_tokens, override_valid, draft_stride, k, batch_size);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_hc_mean_streams_launch(const Tensor& residual, std::int32_t streams,
                                   Tensor& hidden, cudaStream_t stream) {
    const std::int32_t hidden_width = hidden.ne[0];
    const std::int32_t columns      = hidden.ne[1];
    const long long threads         = static_cast<long long>(hidden_width / 8) * columns;
    constexpr int kBlock            = 256;
    const unsigned grid             = static_cast<unsigned>((threads + kBlock - 1) / kBlock);
    if (streams == 4) {
        dflash_hc_mean_streams_kernel<4><<<grid, kBlock, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(residual.data),
            static_cast<__nv_bfloat16*>(hidden.data), hidden_width, streams, columns);
    } else {
        dflash_hc_mean_streams_kernel<0><<<grid, kBlock, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(residual.data),
            static_cast<__nv_bfloat16*>(hidden.data), hidden_width, streams, columns);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace sinfer::ops::detail
