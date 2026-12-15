#pragma once

#include "core/tensor.h"
#include "ops/common/memory.cuh"
#include "ops/gdn_input_proj/gdn_conv.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace sinfer::ops::detail {

template <std::int32_t QueryRows, std::int32_t KeyRows, std::int32_t ValueRows, std::int32_t ZRows>
struct Fp8GdnInputOutputT {
    static constexpr std::int32_t kQueryRows = QueryRows;
    static constexpr std::int32_t kKeyRows   = KeyRows;
    static constexpr std::int32_t kValueRows = ValueRows;
    static constexpr std::int32_t kQkvRows   = kQueryRows + kKeyRows + kValueRows;
    static constexpr std::int32_t kZRows     = ZRows;
    static constexpr std::int32_t kRows      = kQkvRows + kZRows;

    static_assert((kQkvRows % 128) == 0);
    static_assert((kZRows % 128) == 0);

    __nv_bfloat16* qkv;
    __nv_bfloat16* z;

    __device__ __forceinline__ __nv_bfloat16* destination(std::int32_t parent_row,
                                                          std::int32_t token) const {
        if (parent_row < kQkvRows) {
            return qkv + static_cast<std::int64_t>(token) * kQkvRows + parent_row;
        }
        return z + static_cast<std::int64_t>(token) * kZRows + parent_row - kQkvRows;
    }

    __device__ __forceinline__ void store(std::int32_t parent_row, std::int32_t token,
                                          float value) const {
        *destination(parent_row, token) = __float2bfloat16_rn(value);
    }

    __device__ __forceinline__ void store_vector(std::int32_t parent_row, std::int32_t token,
                                                 uint4 values) const {
        store_vec(destination(parent_row, token), values);
    }
};

using Fp8GdnInputOutput      = Fp8GdnInputOutputT<2048, 2048, 6144, 6144>;
using Fp8Qwen4GdnInputOutput = Fp8GdnInputOutputT<2048, 2048, 4096, 4096>;

template <int Tokens, class Publish, std::int32_t QueryRows, std::int32_t KeyRows,
          std::int32_t ValueRows, std::int32_t ZRows>
struct Fp8GdnConvOutput {
    static constexpr std::int32_t kChannels = QueryRows + KeyRows + ValueRows;
    static constexpr std::int32_t kZRows    = ZRows;

    GdnConvEpilogue<Publish> conv;
    __nv_bfloat16* z;

    __device__ __forceinline__ void store_row(std::int32_t parent_row,
                                              const float (&projected)[Tokens]) const {
        if (parent_row < kChannels) {
            conv.store(parent_row, projected);
            return;
        }
#pragma unroll
        for (int token = 0; token < Tokens; ++token) {
            z[static_cast<std::int64_t>(token) * kZRows + parent_row - kChannels] =
                __float2bfloat16_rn(projected[token]);
        }
    }

    __device__ __forceinline__ void store(std::int32_t parent_row, std::int32_t token,
                                          float projected) const {
        static_assert(Tokens == 1);
        (void)token;
        const float row[1]{projected};
        store_row(parent_row, row);
    }
};

template <int Tokens, std::int32_t QueryRows, std::int32_t KeyRows, std::int32_t ValueRows,
          std::int32_t ZRows, class Publish>
Fp8GdnConvOutput<Tokens, Publish, QueryRows, KeyRows, ValueRows, ZRows>
make_fp8_gdn_conv_output(const Tensor& conv_weight, const Tensor& conv_states,
                         const Tensor& valid_columns, const Tensor& initial_slot, Tensor& query,
                         Tensor& key, Tensor& value, Tensor& z, Publish publish) {
    constexpr std::int32_t kChannels = QueryRows + KeyRows + ValueRows;
    return {
        {
            static_cast<const __nv_bfloat16*>(conv_weight.data),
            static_cast<const __nv_bfloat16*>(conv_states.data),
            static_cast<const std::int32_t*>(initial_slot.data),
            valid_columns.data == nullptr ? nullptr
                                          : static_cast<const std::int32_t*>(valid_columns.data),
            static_cast<__nv_bfloat16*>(query.data),
            static_cast<__nv_bfloat16*>(key.data),
            static_cast<__nv_bfloat16*>(value.data),
            kChannels,
            QueryRows,
            KeyRows,
            ValueRows,
            0,
            Tokens,
            0,
            publish,
            conv_states.nb[2] / static_cast<std::int64_t>(sizeof(__nv_bfloat16)),
        },
        static_cast<__nv_bfloat16*>(z.data),
    };
}

} // namespace sinfer::ops::detail
