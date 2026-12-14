#pragma once

#include "ops/linear_attention/gated_delta_net/common.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace sinfer::ops::detail::gated_delta_net::chunked {

inline constexpr int BT    = kChunkSize;
inline constexpr int BC    = 16;
inline constexpr int MMA_M = 16;
inline constexpr int MMA_N = 8;
inline constexpr int MMA_K = 8;

static_assert(BT % BC == 0, "BT must be a multiple of BC");
static_assert(BT % MMA_M == 0, "BT must be a multiple of MMA_M");

__device__ __forceinline__ unsigned pack_bf16x2_bits(float lo, float hi) {
    const __nv_bfloat162 pair = __floats2bfloat162_rn(lo, hi);
    unsigned bits             = 0;
    __builtin_memcpy(&bits, &pair, sizeof(bits));
    return bits;
}

__device__ __forceinline__ unsigned pack_bf16_u32(__nv_bfloat16 lo, __nv_bfloat16 hi) {
    return static_cast<unsigned>(__bfloat16_as_ushort(lo)) |
           (static_cast<unsigned>(__bfloat16_as_ushort(hi)) << 16);
}

} // namespace sinfer::ops::detail::gated_delta_net::chunked
