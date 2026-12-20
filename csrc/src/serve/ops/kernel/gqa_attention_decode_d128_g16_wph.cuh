#pragma once

// Warp-per-query-head split-KV attention for single-token, single-sequence decode at
// HeadDim == 128, GroupSize == 16 (e.g. Gqa128_32q2). Adapted from iamwavecut/ninfer-all
// (Apache-2.0) decode_attention_kernel / decode_combine_kernel pattern and extended to
// paged KV caches, FP8 E4M3FN inline append/dequant, and NVFP4 group-16 dequant.
//
// 16 warps (512 threads): warp w owns query head kv_head * 16 + w; each thread holds 4
// head dimensions (4 * lane .. 4 * lane + 3). One-tile-ahead register prefetch overlaps
// KV cache reads with QK/PV math in 63-64 registers, 0 spills, 9 KiB shared memory.

#include "ops/kernel/gqa_attention_decode_bf16.cuh"
#include "ops/kernel/gqa_attention_geometry.cuh"

#include <cuda_bf16.h>
#include <math_constants.h>

#include <cstdint>

namespace sinfer::ops {

template <typename Geom, int kTile, bool Nvfp4, bool WritesCache>
__launch_bounds__(512, 2)
__global__ void gqa_wph_d128_g16_partial_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_new,
    const __nv_bfloat16* __restrict__ v_new,
    std::uint8_t* __restrict__ cache_k,
    std::uint8_t* __restrict__ cache_v,
    const std::uint8_t* __restrict__ k_scales,
    const std::uint8_t* __restrict__ v_scales,
    const std::int32_t* __restrict__ block_tables,
    const std::int32_t* __restrict__ table_rows,
    const std::int32_t* __restrict__ pos,
    int table_stride, int logical_capacity, int sliding_window, float scale,
    float* __restrict__ partial_acc, float* __restrict__ partial_m, float* __restrict__ partial_l) {
    constexpr int D = 128;
    constexpr int G = 16;
    static_assert(Geom::HeadDim == D && Geom::GroupSize == G);
    static_assert(kTile == 16);
    static_assert(!(WritesCache && Nvfp4), "NVFP4 decode appends with its own kernel");

    const int kv_head = static_cast<int>(blockIdx.x);
    const int split   = static_cast<int>(blockIdx.y);
    const int nsplits = static_cast<int>(gridDim.y);
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;

    const int last_pos = pos[0];
    const int qh       = kv_head * G + warp;
    const auto stat_i  = static_cast<std::int64_t>(split) * Geom::QHeads + qh;
    const auto acc_b   = stat_i * D;
    if (last_pos < 0 || last_pos >= logical_capacity) {
        if (lane == 0) {
            partial_m[stat_i] = -CUDART_INF_F;
            partial_l[stat_i] = 0.0f;
        }
        *reinterpret_cast<float4*>(partial_acc + acc_b + 4 * lane) = make_float4(0, 0, 0, 0);
        return;
    }

    const int table_row = table_rows != nullptr ? table_rows[0] : 0;
    const int* bt       = block_tables + static_cast<std::int64_t>(table_row) * table_stride;

    // Inline FP8 cache append by split 0 (16 threads * 8 elems = 128). Every split reads
    // `key == last_pos` directly from k_new/v_new below so no cross-CTA ordering is needed.
    if constexpr (WritesCache) {
        if (split == 0 && tid < 16) {
            const int d_app   = tid * 8;
            const int page    = bt[last_pos >> kPagedKVPageShift];
            const auto c_off  = gqa_cache_index<Geom>(page, kv_head, d_app, last_pos & kPagedKVPageMask);
            const auto n_off  = gqa_kv_new_index<Geom>(kv_head, d_app, 0);
            gqa_kv_store_fp8x8(&cache_k[c_off], &k_new[n_off]);
            gqa_kv_store_fp8x8(&cache_v[c_off], &v_new[n_off]);
        }
    }

    const int lo_all    = sliding_window > 0 ? max(0, last_pos + 1 - sliding_window) : 0;
    const int key_hi    = last_pos + 1;
    const int n_all     = key_hi - lo_all;
    const int per_split = ((n_all + nsplits - 1) / nsplits + kTile - 1) / kTile * kTile;
    const int lo        = lo_all + split * per_split;
    const int hi        = min(key_hi, lo + per_split);
    if (n_all <= 0 || lo >= hi) {
        if (lane == 0) {
            partial_m[stat_i] = -CUDART_INF_F;
            partial_l[stat_i] = 0.0f;
        }
        *reinterpret_cast<float4*>(partial_acc + acc_b + 4 * lane) = make_float4(0, 0, 0, 0);
        return;
    }

    __shared__ __align__(16) __nv_bfloat16 k_s[kTile][D];
    __shared__ __align__(16) __nv_bfloat16 v_s[kTile][D];

    const uint2 qw     = *reinterpret_cast<const uint2*>(q + static_cast<std::int64_t>(qh) * D + 4 * lane);
    const float2 q0    = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qw.x));
    const float2 q1    = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qw.y));
    const float s_log2 = scale * 1.4426950408889634074f;
    const float qr0 = q0.x * s_log2, qr1 = q0.y * s_log2, qr2 = q1.x * s_log2, qr3 = q1.y * s_log2;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float m = -CUDART_INF_F, l = 0.0f;

    const bool is_v = tid >= 256;
    const int w     = tid & 255;
    const int r     = w >> 4;
    const int c     = w & 15;
    const int d0    = c * 8;

    const auto load_chunk = [&](int tile, int count, int2& fp8_v, unsigned& nv_v,
                                std::uint8_t& nv_s, int4& new_v) {
        if (r < count) {
            const int key = tile + r;
            if constexpr (WritesCache) {
                if (key == last_pos) {
                    const auto n_off = gqa_kv_new_index<Geom>(kv_head, d0, 0);
                    new_v = gqa_kv_round_fp8x8(&(is_v ? v_new : k_new)[n_off]);
                    return;
                }
            }
            const int page  = bt[key >> kPagedKVPageShift];
            const int off_p = key & kPagedKVPageMask;
            if constexpr (!Nvfp4) {
                const auto idx = gqa_cache_index<Geom>(page, kv_head, d0, off_p);
                fp8_v = __ldg(reinterpret_cast<const int2*>((is_v ? cache_v : cache_k) + idx));
            } else {
                const auto code = paged_kv_element_offset<D / 2, Geom::KVHeads>(page, kv_head, off_p, d0 / 2);
                const auto grp  = paged_kv_element_offset<D / 16, Geom::KVHeads>(page, kv_head, off_p, d0 / 16);
                nv_v = gqa_nvfp4_load_u32((is_v ? cache_v : cache_k) + code);
                nv_s = __ldg((is_v ? v_scales : k_scales) + grp);
            }
        }
    };
    const auto store_chunk = [&](int tile, int count, int2 fp8_v, unsigned nv_v,
                                 std::uint8_t nv_s, int4 new_v) {
        int4 wide = make_int4(0, 0, 0, 0);
        if (r < count) {
            if (WritesCache && (tile + r == last_pos)) {
                wide = new_v;
            } else if constexpr (!Nvfp4) {
                wide = gqa_kv_dequant_fp8x8_raw(fp8_v);
            } else {
                wide = gqa_kv_dequant_nvfp4x8(nv_v, nv_s);
            }
        }
        *reinterpret_cast<int4*>(is_v ? &v_s[r][d0] : &k_s[r][d0]) = wide;
    };

    int2 fp8_reg = make_int2(0, 0);
    unsigned nv_reg = 0U;
    std::uint8_t ns_reg = 0U;
    int4 new_reg = make_int4(0, 0, 0, 0);
    load_chunk(lo, min(kTile, hi - lo), fp8_reg, nv_reg, ns_reg, new_reg);

    auto ex = [](float a, float b, int mask, int ln) {
        const float o = __shfl_xor_sync(0xffffffffu, (ln & mask) ? a : b, mask);
        return (ln & mask) ? (o + b) : (a + o);
    };
    const int lane_key = ((lane & 16) ? 8 : 0) + ((lane & 8) ? 4 : 0) +
                         ((lane & 4) ? 2 : 0) + ((lane & 2) ? 1 : 0);

    for (int tile = lo; tile < hi; tile += kTile) {
        const int cnt = min(kTile, hi - tile);
        store_chunk(tile, cnt, fp8_reg, nv_reg, ns_reg, new_reg);
        __syncthreads();
        if (tile + kTile < hi) {
            load_chunk(tile + kTile, min(kTile, hi - tile - kTile), fp8_reg, nv_reg, ns_reg, new_reg);
        }
        float p[kTile];
#pragma unroll
        for (int kk = 0; kk < kTile; ++kk) {
            const uint2 kw  = *reinterpret_cast<const uint2*>(&k_s[kk][4 * lane]);
            const float2 k0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kw.x));
            const float2 k1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kw.y));
            p[kk] = qr0 * k0.x + qr1 * k0.y + qr2 * k1.x + qr3 * k1.y;
        }
        float a0 = ex(p[0], p[8], 16, lane), a1 = ex(p[1], p[9], 16, lane);
        float a2 = ex(p[2], p[10], 16, lane), a3 = ex(p[3], p[11], 16, lane);
        float a4 = ex(p[4], p[12], 16, lane), a5 = ex(p[5], p[13], 16, lane);
        float a6 = ex(p[6], p[14], 16, lane), a7 = ex(p[7], p[15], 16, lane);
        float b0 = ex(a0, a4, 8, lane), b1 = ex(a1, a5, 8, lane);
        float b2 = ex(a2, a6, 8, lane), b3 = ex(a3, a7, 8, lane);
        float c0 = ex(b0, b2, 4, lane), c1 = ex(b1, b3, 4, lane);
        float d0s = ex(c0, c1, 2, lane);
        // Full-warp shuffle must stay outside the lane_key < cnt predicate (sm_70+ ITS).
        const float sc_even = d0s + __shfl_xor_sync(0xffffffffu, d0s, 1);
        const float sc      = lane_key < cnt ? sc_even : -CUDART_INF_F;
        float mt            = sc;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) { mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, o)); }
        const float mn    = fmaxf(m, mt);
        const float alpha = m == -CUDART_INF_F ? 0.0f : exp2f(m - mn);
        const float pv    = lane_key < cnt ? exp2f(sc - mn) : 0.0f;
        float lsum        = pv;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) { lsum += __shfl_xor_sync(0xffffffffu, lsum, o); }
        l = l * alpha + 0.5f * lsum;
        m = mn;
        acc0 *= alpha; acc1 *= alpha; acc2 *= alpha; acc3 *= alpha;
#pragma unroll
        for (int kk = 0; kk < kTile; ++kk) {
            const int src = ((kk & 8) ? 16 : 0) | ((kk & 4) ? 8 : 0) |
                            ((kk & 2) ? 4 : 0) | ((kk & 1) ? 2 : 0);
            const float pk  = __shfl_sync(0xffffffffu, pv, src);
            const uint2 vw  = *reinterpret_cast<const uint2*>(&v_s[kk][4 * lane]);
            const float2 v0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vw.x));
            const float2 v1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vw.y));
            acc0 += pk * v0.x; acc1 += pk * v0.y; acc2 += pk * v1.x; acc3 += pk * v1.y;
        }
        __syncthreads();
    }
    *reinterpret_cast<float4*>(partial_acc + acc_b + 4 * lane) = make_float4(acc0, acc1, acc2, acc3);
    if (lane == 0) {
        partial_m[stat_i] = m;
        partial_l[stat_i] = l;
    }
}

template <typename Geom>
__launch_bounds__(32) __global__ void gqa_wph_d128_g16_reduce_kernel(
    const float* __restrict__ partial_acc, const float* __restrict__ partial_m,
    const float* __restrict__ partial_l, int nsplits, __nv_bfloat16* __restrict__ out) {
    constexpr int D = 128;
    const int qh    = static_cast<int>(blockIdx.x);
    const int lane  = static_cast<int>(threadIdx.x);
    float m_s = -CUDART_INF_F, l_s = 0.0f;
    if (lane < nsplits) {
        const auto idx = static_cast<std::int64_t>(lane) * Geom::QHeads + qh;
        m_s = partial_m[idx];
        l_s = partial_l[idx];
    }
    float hm = m_s;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { hm = fmaxf(hm, __shfl_xor_sync(0xffffffffu, hm, o)); }
    auto* out_p = out + static_cast<std::int64_t>(qh) * D + 4 * lane;
    if (hm == -CUDART_INF_F) {
        *reinterpret_cast<uint2*>(out_p) = make_uint2(0u, 0u);
        return;
    }
    const float ws = l_s > 0.0f ? exp2f(m_s - hm) : 0.0f;
    const float lw = l_s * ws;
    float hl = 0.0f, n0 = 0.0f, n1 = 0.0f, n2 = 0.0f, n3 = 0.0f;
    for (int s = 0; s < nsplits; ++s) {
        const float ls = __shfl_sync(0xffffffffu, l_s, s);
        if (ls <= 0.0f) { continue; }
        hl += __shfl_sync(0xffffffffu, lw, s);
        const float w = __shfl_sync(0xffffffffu, ws, s);
        const float4 a = load_vec<float4>(
            partial_acc + (static_cast<std::int64_t>(s) * Geom::QHeads + qh) * D + 4 * lane);
        n0 += a.x * w; n1 += a.y * w; n2 += a.z * w; n3 += a.w * w;
    }
    const float inv         = hl > 0.0f ? (1.0f / hl) : 0.0f;
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(n0 * inv, n1 * inv);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(n2 * inv, n3 * inv);
    *reinterpret_cast<uint2*>(out_p) = make_uint2(*reinterpret_cast<const unsigned*>(&b0),
                                                  *reinterpret_cast<const unsigned*>(&b1));
}

} // namespace sinfer::ops
