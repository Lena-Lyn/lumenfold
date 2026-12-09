#include "ops/launcher/bidirectional_gqa_attention.h"

#include "core/device.h"
#include "ops/kernel/bidirectional_gqa_attention.cuh"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace sinfer::ops::detail {
namespace {

template <int Tokens, int Group, class Launch>
void dispatch_token_case(Launch&& launch) {
    constexpr int Warps = (Tokens * Group + 15) / 16;
    launch.template operator()<Tokens, Warps>();
}

template <int Group, class Launch>
void dispatch_tokens(std::int32_t tokens, Launch&& launch) {
    switch (tokens) {
#define SINFER_BIDIRECTIONAL_GQA_TOKEN_CASE(TOKENS)                                                \
    case TOKENS:                                                                                   \
        dispatch_token_case<TOKENS, Group>(launch);                                                       \
        return
        SINFER_BIDIRECTIONAL_GQA_TOKEN_CASE(1);
        SINFER_BIDIRECTIONAL_GQA_TOKEN_CASE(2);
        SINFER_BIDIRECTIONAL_GQA_TOKEN_CASE(3);
        SINFER_BIDIRECTIONAL_GQA_TOKEN_CASE(4);
        SINFER_BIDIRECTIONAL_GQA_TOKEN_CASE(5);
        SINFER_BIDIRECTIONAL_GQA_TOKEN_CASE(6);
        SINFER_BIDIRECTIONAL_GQA_TOKEN_CASE(7);
        SINFER_BIDIRECTIONAL_GQA_TOKEN_CASE(8);
        SINFER_BIDIRECTIONAL_GQA_TOKEN_CASE(9);
        SINFER_BIDIRECTIONAL_GQA_TOKEN_CASE(10);
        SINFER_BIDIRECTIONAL_GQA_TOKEN_CASE(11);
        SINFER_BIDIRECTIONAL_GQA_TOKEN_CASE(12);
        SINFER_BIDIRECTIONAL_GQA_TOKEN_CASE(13);
        SINFER_BIDIRECTIONAL_GQA_TOKEN_CASE(14);
        SINFER_BIDIRECTIONAL_GQA_TOKEN_CASE(15);
        SINFER_BIDIRECTIONAL_GQA_TOKEN_CASE(16);
#undef SINFER_BIDIRECTIONAL_GQA_TOKEN_CASE
    default:
        throw std::invalid_argument("bidirectional_gqa_attention: unsupported T");
    }
}

} // namespace

BidirectionalGqaPlan bidirectional_gqa_resolve_plan(std::int32_t tokens,
                                                    GqaContextExecutionEnvelope envelope) {
    if (tokens < 1 || tokens > 16) {
        throw std::invalid_argument("bidirectional_gqa_attention plan: T must be 1..16");
    }
    if (envelope.min_context > envelope.max_context) {
        throw std::invalid_argument("bidirectional_gqa_attention plan: invalid envelope");
    }
    const std::int32_t warps = (tokens + 3) / 4;
    const bool direct        = envelope.max_context == 0;
    const std::int32_t key_block =
        direct || tokens <= 8 || envelope.max_context <= 65536u ? 32 : 64;
    std::int32_t split_limit = 32;
    if (tokens <= 8) {
        split_limit = envelope.max_context <= 4096u
                          ? 32
                          : (envelope.max_context <= 12288u ? 64 : kBidirectionalGqaMaxSplit);
    } else if (key_block == 64) {
        split_limit =
            envelope.max_context <= 131072u ? 32 : (envelope.max_context <= 196608u ? 38 : 40);
    }
    const std::uint32_t envelope_tiles =
        (envelope.max_context + static_cast<std::uint32_t>(key_block) - 1u) /
        static_cast<std::uint32_t>(key_block);
    const std::int32_t splits =
        direct ? 1 : std::min(split_limit, std::max(1, static_cast<std::int32_t>(envelope_tiles)));
    return {
        .route          = direct ? BidirectionalGqaRoute::Direct : BidirectionalGqaRoute::SplitKv,
        .tokens         = tokens,
        .warps          = warps,
        .key_block      = key_block,
        .split_capacity = splits,
    };
}

const char* bidirectional_gqa_route_name(BidirectionalGqaRoute route) {
    switch (route) {
    case BidirectionalGqaRoute::Direct:
        return "direct";
    case BidirectionalGqaRoute::SplitKv:
        return "split_kv";
    }
    return "unknown";
}

template <typename CacheT, int QHeads, int KVHeads>
void bidirectional_gqa_attention_launch_typed(const Tensor& q, const Tensor& query_k,
                                              const Tensor& query_v, const Tensor& context_lengths,
                                              const Tensor& valid_columns, const Tensor& table_rows,
                                              float scale, const PagedKVBatchLayerView& context,
                                              const BidirectionalGqaPlan& plan, Tensor& partial_acc,
                                              Tensor& partial_m, Tensor& partial_l, Tensor& out,
                                              cudaStream_t stream) {
    constexpr int Group = QHeads / KVHeads;
    dispatch_tokens<Group>(q.ne[2], [&]<int Tokens, int Warps>() {
        const bool direct = plan.route == BidirectionalGqaRoute::Direct;
        if (plan.warps != (Tokens + 3) / 4 || plan.split_capacity < 1 ||
            plan.split_capacity > kBidirectionalGqaMaxSplit) {
            throw std::invalid_argument("bidirectional_gqa_attention: inconsistent plan");
        }
        if (direct) {
            if (plan.key_block != 32 || plan.split_capacity != 1) {
                throw std::invalid_argument("bidirectional_gqa_attention: inconsistent plan");
            }
            constexpr int KeyBlock = 32;
            constexpr int SmemRows = (2 * KeyBlock > Warps * 16) ? (2 * KeyBlock) : (Warps * 16);
            constexpr std::size_t SmemBytes = static_cast<std::size_t>(SmemRows) *
                                              kBidirectionalGqaHeadDim * sizeof(__nv_bfloat16);
            const dim3 direct_grid(KVHeads, 1, q.ne[3]);
            bidirectional_gqa_split_partial_kernel<Tokens, Warps, KeyBlock, true, CacheT, QHeads,
                                                   KVHeads>
                <<<direct_grid, Warps * 32, SmemBytes, stream>>>(
                    static_cast<const __nv_bfloat16*>(q.data),
                    static_cast<const __nv_bfloat16*>(query_k.data),
                    static_cast<const __nv_bfloat16*>(query_v.data),
                    static_cast<const std::int32_t*>(context_lengths.data),
                    static_cast<const std::int32_t*>(valid_columns.data),
                    static_cast<const std::int32_t*>(table_rows.data),
                    static_cast<const CacheT*>(context.k_pages.data),
                    static_cast<const CacheT*>(context.v_pages.data),
                    static_cast<const std::int32_t*>(context.block_tables.data),
                    context.k_pages.ne[2], context.block_tables.ne[0],
                    context.block_tables.ne[0] * kPagedKVPageSize, 1, scale,
                    static_cast<__nv_bfloat16*>(partial_acc.data),
                    static_cast<float*>(partial_m.data), static_cast<float*>(partial_l.data),
                    static_cast<__nv_bfloat16*>(out.data));
            CUDA_CHECK(cudaGetLastError());
            return;
        }

        if (plan.route != BidirectionalGqaRoute::SplitKv) {
            throw std::invalid_argument("bidirectional_gqa_attention: inconsistent plan");
        }

        const auto launch_split = [&]<int KeyBlock>() {
            constexpr int SmemRows = (2 * KeyBlock > Warps * 16) ? (2 * KeyBlock) : (Warps * 16);
            constexpr std::size_t SmemBytes = static_cast<std::size_t>(SmemRows) *
                                              kBidirectionalGqaHeadDim * sizeof(__nv_bfloat16);
            const dim3 partial_grid(KVHeads, plan.split_capacity, q.ne[3]);
            bidirectional_gqa_split_partial_kernel<Tokens, Warps, KeyBlock, false, CacheT, QHeads,
                                                   KVHeads>
                <<<partial_grid, Warps * 32, SmemBytes, stream>>>(
                    static_cast<const __nv_bfloat16*>(q.data),
                    static_cast<const __nv_bfloat16*>(query_k.data),
                    static_cast<const __nv_bfloat16*>(query_v.data),
                    static_cast<const std::int32_t*>(context_lengths.data),
                    static_cast<const std::int32_t*>(valid_columns.data),
                    static_cast<const std::int32_t*>(table_rows.data),
                    static_cast<const CacheT*>(context.k_pages.data),
                    static_cast<const CacheT*>(context.v_pages.data),
                    static_cast<const std::int32_t*>(context.block_tables.data),
                    context.k_pages.ne[2], context.block_tables.ne[0],
                    context.block_tables.ne[0] * kPagedKVPageSize, plan.split_capacity, scale,
                    static_cast<__nv_bfloat16*>(partial_acc.data),
                    static_cast<float*>(partial_m.data), static_cast<float*>(partial_l.data),
                    static_cast<__nv_bfloat16*>(out.data));
            CUDA_CHECK(cudaGetLastError());
            const dim3 reduce_grid(QHeads, Tokens, q.ne[3]);
            bidirectional_gqa_reduce_kernel<Tokens, KeyBlock, QHeads>
                <<<reduce_grid, 128, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(partial_acc.data),
                    static_cast<const float*>(partial_m.data),
                    static_cast<const float*>(partial_l.data),
                    static_cast<const std::int32_t*>(context_lengths.data),
                    static_cast<const std::int32_t*>(valid_columns.data),
                    context.block_tables.ne[0] * kPagedKVPageSize, plan.split_capacity,
                    static_cast<__nv_bfloat16*>(out.data));
            CUDA_CHECK(cudaGetLastError());
        };
        if (plan.key_block == 32) {
            launch_split.template operator()<32>();
            return;
        }
        if constexpr (Tokens > 8) {
            if (plan.key_block == 64) {
                launch_split.template operator()<64>();
                return;
            }
        }
        throw std::invalid_argument("bidirectional_gqa_attention: inconsistent plan");
    });
}

void bidirectional_gqa_attention_launch(const Tensor& q, const Tensor& query_k,
                                        const Tensor& query_v, const Tensor& context_lengths,
                                        const Tensor& valid_columns, const Tensor& table_rows,
                                        float scale, const PagedKVBatchLayerView& context,
                                        const BidirectionalGqaPlan& plan, Tensor& partial_acc,
                                        Tensor& partial_m, Tensor& partial_l, Tensor& out,
                                        cudaStream_t stream) {
    const auto launch_geometry = [&]<int QHeads, int KVHeads>() {
        if (context.dtype == DType::FP8_E4M3FN) {
            bidirectional_gqa_attention_launch_typed<std::uint8_t, QHeads, KVHeads>(
                q, query_k, query_v, context_lengths, valid_columns, table_rows, scale, context,
                plan, partial_acc, partial_m, partial_l, out, stream);
        } else {
            bidirectional_gqa_attention_launch_typed<__nv_bfloat16, QHeads, KVHeads>(
                q, query_k, query_v, context_lengths, valid_columns, table_rows, scale, context,
                plan, partial_acc, partial_m, partial_l, out, stream);
        }
    };
    if (q.ne[1] == 32 && context.num_kv_heads == 8) {
        launch_geometry.template operator()<32, 8>();
    } else if (q.ne[1] == 16 && context.num_kv_heads == 2) {
        launch_geometry.template operator()<16, 2>();
    } else {
        throw std::invalid_argument("bidirectional_gqa_attention: unsupported head geometry");
    }
}

} // namespace sinfer::ops::detail
