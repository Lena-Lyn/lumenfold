#pragma once

#include "ops/common/memory.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace sinfer::ops::detail {

inline constexpr std::int32_t kFp8AttnInputQueryRows = 6144;
inline constexpr std::int32_t kFp8AttnInputKeyRows   = 1024;
inline constexpr std::int32_t kFp8AttnInputGateRows  = 6144;
inline constexpr std::int32_t kFp8AttnInputKeyBegin  = kFp8AttnInputQueryRows;
inline constexpr std::int32_t kFp8AttnInputGateBegin = kFp8AttnInputKeyBegin + kFp8AttnInputKeyRows;
inline constexpr std::int32_t kFp8AttnInputValueBegin =
    kFp8AttnInputGateBegin + kFp8AttnInputGateRows;

inline constexpr std::int32_t kFp8Qwen4AttnInputQueryRows = 4096;
inline constexpr std::int32_t kFp8Qwen4AttnInputKeyRows   = 512;
inline constexpr std::int32_t kFp8Qwen4AttnInputGateRows  = 4096;

template <std::int32_t QueryRows, std::int32_t KeyRows, std::int32_t GateRows>
struct Fp8AttentionInputOutputT {
    static constexpr std::int32_t kQueryRows  = QueryRows;
    static constexpr std::int32_t kKeyRows    = KeyRows;
    static constexpr std::int32_t kGateRows   = GateRows;
    static constexpr std::int32_t kKeyBegin   = kQueryRows;
    static constexpr std::int32_t kGateBegin  = kKeyBegin + kKeyRows;
    static constexpr std::int32_t kValueBegin = kGateBegin + kGateRows;
    static constexpr std::int32_t kTotalRows  = kValueBegin + kKeyRows;

    static_assert((kQueryRows % 8) == 0);
    static_assert((kKeyRows % 8) == 0);
    static_assert((kGateRows % 8) == 0);

    __nv_bfloat16* query;
    __nv_bfloat16* key;
    __nv_bfloat16* gate;
    __nv_bfloat16* value;

    __device__ __forceinline__ __nv_bfloat16* destination(std::int32_t parent_row,
                                                          std::int32_t token) const {
        if (parent_row < kKeyBegin) {
            return query + static_cast<std::int64_t>(token) * kQueryRows + parent_row;
        }
        if (parent_row < kGateBegin) {
            return key + static_cast<std::int64_t>(token) * kKeyRows + parent_row - kKeyBegin;
        }
        if (parent_row < kValueBegin) {
            return gate + static_cast<std::int64_t>(token) * kGateRows + parent_row - kGateBegin;
        }
        return value + static_cast<std::int64_t>(token) * kKeyRows + parent_row - kValueBegin;
    }

    __device__ __forceinline__ void store(std::int32_t parent_row, std::int32_t token,
                                          float result) const {
        *destination(parent_row, token) = __float2bfloat16_rn(result);
    }

    __device__ __forceinline__ void store_vector(std::int32_t parent_row, std::int32_t token,
                                                 uint4 values) const {
        store_vec(destination(parent_row, token), values);
    }
};

using Fp8AttentionInputOutput =
    Fp8AttentionInputOutputT<kFp8AttnInputQueryRows, kFp8AttnInputKeyRows, kFp8AttnInputGateRows>;
using Fp8Qwen4AttentionInputOutput =
    Fp8AttentionInputOutputT<kFp8Qwen4AttnInputQueryRows, kFp8Qwen4AttnInputKeyRows,
                             kFp8Qwen4AttnInputGateRows>;

} // namespace sinfer::ops::detail
