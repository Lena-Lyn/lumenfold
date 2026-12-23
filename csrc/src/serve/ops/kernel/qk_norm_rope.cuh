#pragma once

// Implements: api/ops/qk_norm_rope.h
// The per-head query/key RMSNorm and the RoPE after it in one kernel, as vLLM fuses them: a warp
// per head and a block per (token, eight heads), the rope kernel's grid. A warp holds its head the
// way the rmsnorm warp kernels do (BF16x2 pairs lane + 32k), reduces it the way the rmsnorm kernel
// the separate op would dispatch does, rounds the normalised head to BF16 as that op writes it,
// and rotates it with the coefficients the rope kernel the separate op would dispatch computes.
// A rotated pair's partner channel is `rotary_dim / 2` away, i.e. `rotary_dim / 4` BF16x2 slots:
// a multiple of 32 puts it in the same lane (another register), and a power of two below 32 in
// lane `lane ^ (rotary_dim / 4)` of the first register. The output is bit for bit the two ops'.

#include "core/pdl.cuh"
#include "ops/common/warp.cuh"
#include "ops/kernel/rmsnorm.cuh"
#include "ops/kernel/rope.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace sinfer::ops {

/// Which rmsnorm kernel's reduction the norm reproduces: rmsnorm_d128_bf16x2_kernel's (head dim
/// 128, plain gain) or rmsnorm_warp_bf16x2_kernel's (head dims 64 to 256).
enum class QkNormForm { D128, Warp };

/// Which rope kernel's coefficients the rotation reproduces: rope_generic_kernel's,
/// rope_fixed_kernel's Text1D / TextMrope tables, or rope_table_apply_kernel's (read from a
/// rope_table, position-major).
/// The Yarn forms are rope_fixed_kernel's YaRN coefficients for the same two tables, and
/// rope_generic_kernel's for every other geometry (GenericYarn: Flash-Next's 24 query / 2 key heads).
enum class QkRopeAngles { Generic, Text1D, TextMrope, Table, Text1DYarn, TextMropeYarn, GenericYarn };

inline constexpr int kQkNormRopeWarps = 8;

template <RmsEpilogue Epilogue, QkNormForm Form, QkRopeAngles Angles,
          int Warps = kQkNormRopeWarps>
static __global__ __launch_bounds__(Warps * 32) void qk_norm_rope_kernel(
        const __nv_bfloat162* q, const __nv_bfloat162* k, const __nv_bfloat162* q_weight,
        const __nv_bfloat162* k_weight, __nv_bfloat162* q_out, __nv_bfloat162* k_out,
        const std::int32_t* positions, std::int32_t axes, std::int32_t head_dim,
        std::int32_t rotary_dim, std::int32_t active_pairs, float theta, std::int32_t height_pairs,
        std::int32_t width_pairs, std::int32_t q_heads, std::int32_t k_heads, std::int32_t tokens,
        float eps, const float2* table, RopeYarn yarn) {
    constexpr int kMaxSlots = 4; // BF16x2 slots a lane holds: head dims up to 256
    const int token         = static_cast<int>(blockIdx.x);
    const int lane          = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    const int combined_head = static_cast<int>(blockIdx.y) * Warps + (static_cast<int>(threadIdx.x) >> 5);
    const bool active       = (token < tokens) && (combined_head < q_heads + k_heads);
    const int slots         = head_dim / 2;
    const int half          = rotary_dim / 2;

    // Preload immutable Q/K RMSNorm gains before waiting on qkvg GEMM.
    __nv_bfloat162 values[kMaxSlots];
    float2 gains[kMaxSlots];
    __nv_bfloat162* row = nullptr;
    const __nv_bfloat162* in = nullptr;
    if (active) {
        const bool is_q            = combined_head < q_heads;
        const int head             = is_q ? combined_head : combined_head - q_heads;
        const std::int64_t offset  = (static_cast<std::int64_t>(token) * (is_q ? q_heads : k_heads) + head) * slots;
        in                         = (is_q ? q : k) + offset;
        const __nv_bfloat162* gain = is_q ? q_weight : k_weight;
        row                        = (is_q ? q_out : k_out) + offset;
#pragma unroll
        for (int s = 0; s < kMaxSlots; ++s) {
            const int slot = lane + s * kWarpSize;
            if (slot < slots) {
                gains[s] = rmsnorm_gain2<Epilogue>(gain, slot);
            }
        }
    }
    sinfer::pdl::wait_for_dependencies();
    sinfer::pdl::trigger_dependents();
    if (token >= tokens) { return; }
    if (active) {
#pragma unroll
        for (int s = 0; s < kMaxSlots; ++s) {
            const int slot = lane + s * kWarpSize;
            if (slot < slots) {
                values[s] = in[slot];
            }
        }
    }

    __shared__ float cos_cache[kRopeMaxHalf];
    __shared__ float sin_cache[kRopeMaxHalf];
    for (int pair = static_cast<int>(threadIdx.x); pair < half; pair += static_cast<int>(blockDim.x)) {
        if constexpr (Angles == QkRopeAngles::Generic) {
            generic_pair_sincos(positions, axes, tokens, token, pair, head_dim, rotary_dim,
                                active_pairs, theta, height_pairs, width_pairs, 1.0F,
                                &sin_cache[pair], &cos_cache[pair]);
        } else if constexpr (Angles == QkRopeAngles::GenericYarn) {
            generic_pair_sincos(positions, axes, tokens, token, pair, head_dim, rotary_dim,
                                active_pairs, theta, yarn.height_pairs, yarn.width_pairs, 1.0F,
                                &sin_cache[pair], &cos_cache[pair], &yarn);
        } else if constexpr (Angles == QkRopeAngles::Table) {
            const float2 cs = table[static_cast<std::int64_t>(positions[token]) * half + pair];
            cos_cache[pair] = cs.x;
            sin_cache[pair] = cs.y;
        } else if constexpr (Angles == QkRopeAngles::Text1DYarn || Angles == QkRopeAngles::TextMropeYarn) {
            fixed_sincos<Angles == QkRopeAngles::Text1DYarn ? RopeKernelMode::Text1D : RopeKernelMode::TextMrope,
                         true>(positions, tokens, token, pair, &sin_cache[pair], &cos_cache[pair], &yarn);
        } else {
            fixed_sincos<Angles == QkRopeAngles::Text1D ? RopeKernelMode::Text1D : RopeKernelMode::TextMrope>(
                positions, tokens, token, pair, &sin_cache[pair], &cos_cache[pair]);
        }
    }

    // The norm, written as the kernel the separate op dispatches writes it, so the sum rounds alike.
    float2 normed[kMaxSlots];
    if (active) {
        float inv = 0.0f;
        if constexpr (Form == QkNormForm::D128) {
            const float2 x0 = __bfloat1622float2(values[0]);
            const float2 x1 = __bfloat1622float2(values[1]);
            float sum       = x0.x * x0.x + x0.y * x0.y + x1.x * x1.x + x1.y * x1.y;
            sum             = warp_reduce_sum(sum);
            inv             = lane == 0 ? rsqrtf(sum * (1.0f / 128.0f) + eps) : 0.0f;
        } else {
            float sum = 0.0f;
#pragma unroll
            for (int s = 0; s < kMaxSlots; ++s) {
                if (lane + s * kWarpSize < slots) {
                    const float2 xf = __bfloat1622float2(values[s]);
                    sum += xf.x * xf.x + xf.y * xf.y;
                }
            }
            sum = warp_reduce_sum(sum);
            inv = lane == 0 ? rsqrtf(sum / static_cast<float>(head_dim) + eps) : 0.0f;
        }
        inv = __shfl_sync(kFullWarpMask, inv, 0);
#pragma unroll
        for (int s = 0; s < kMaxSlots; ++s) {
            if (lane + s * kWarpSize < slots) {
                const float2 xf = __bfloat1622float2(values[s]);
                // Rounded to BF16, as the norm's plane holds it when the rope reads it.
                normed[s] = __bfloat1622float2(
                    __floats2bfloat162_rn(rmsnorm_epilogue<Epilogue>(xf.x, inv, gains[s].x, 0.0f),
                                          rmsnorm_epilogue<Epilogue>(xf.y, inv, gains[s].y, 0.0f)));
            }
        }
    }
    __syncthreads();
    if (!active) { return; }

    // Slot u (< 2 * quarter) is rotated: the first half's slots pair with u + quarter.
    const int quarter = rotary_dim / 4;
    if (quarter % kWarpSize == 0) {
        const int apart = quarter / kWarpSize; // registers between a slot and its partner
#pragma unroll
        for (int s = 0; s < kMaxSlots; ++s) {
            const int slot = lane + s * kWarpSize;
            if (slot >= slots) { continue; }
            if (slot >= 2 * quarter) {
                row[slot] = __floats2bfloat162_rn(normed[s].x, normed[s].y);
                continue;
            }
            const bool lower    = slot < quarter;
            const int pair      = 2 * (lower ? slot : slot - quarter);
            float2 partner      = normed[0];
#pragma unroll
            for (int t = 0; t < kMaxSlots; ++t) {
                if (t == (lower ? s + apart : s - apart)) { partner = normed[t]; }
            }
            const float2 first  = lower ? normed[s] : partner;
            const float2 second = lower ? partner : normed[s];
            const float c0 = cos_cache[pair], c1 = cos_cache[pair + 1];
            const float s0 = sin_cache[pair], s1 = sin_cache[pair + 1];
            row[slot] = lower ? __floats2bfloat162_rn(rope_rotated_first(first.x, second.x, c0, s0),
                                                      rope_rotated_first(first.y, second.y, c1, s1))
                              : __floats2bfloat162_rn(rope_rotated_second(first.x, second.x, c0, s0),
                                                      rope_rotated_second(first.y, second.y, c1, s1));
        }
    } else {
        // quarter is a power of two below 32: every rotated slot is in the first register.
        float2 partner;
        partner.x = __shfl_xor_sync(kFullWarpMask, normed[0].x, quarter);
        partner.y = __shfl_xor_sync(kFullWarpMask, normed[0].y, quarter);
#pragma unroll
        for (int s = 0; s < kMaxSlots; ++s) {
            const int slot = lane + s * kWarpSize;
            if (slot >= slots) { continue; }
            if (slot >= 2 * quarter) {
                row[slot] = __floats2bfloat162_rn(normed[s].x, normed[s].y);
                continue;
            }
            const bool lower    = slot < quarter;
            const int pair      = 2 * (lower ? slot : slot - quarter);
            const float2 first  = lower ? normed[0] : partner;
            const float2 second = lower ? partner : normed[0];
            const float c0 = cos_cache[pair], c1 = cos_cache[pair + 1];
            const float s0 = sin_cache[pair], s1 = sin_cache[pair + 1];
            row[slot] = lower ? __floats2bfloat162_rn(rope_rotated_first(first.x, second.x, c0, s0),
                                                      rope_rotated_first(first.y, second.y, c1, s1))
                              : __floats2bfloat162_rn(rope_rotated_second(first.x, second.x, c0, s0),
                                                      rope_rotated_second(first.y, second.y, c1, s1));
        }
    }
}



// Fused Split-K partial reduction (`[KS, T, total_rows]` FP32 * `alpha`) + per-head Q/K RMSNorm
// (+ optional RoPE when `HasRope`) + direct V/Gate BF16 split in a single launch.
// Contiguous warp assignment per token: [0, q_heads) = Q, [q_heads, qk_heads) = K,
// [qk_heads, qk_heads + v_chunks) = V (128 elems/warp via float4), [.., total_warps) = Gate.
// Pure V/Gate CTAs (`blockIdx.y * Warps >= qk_heads`) skip sin/cos and block barriers completely.
// For Q/K CTAs with RoPE, sin/cos and gain preloads run BEFORE `pdl::wait_for_dependencies()` so
// transcendental math hides behind the preceding TMA Split-K GEMM tail with zero post-wait barrier.
template <int KS, RmsEpilogue Epilogue, QkNormForm Form, QkRopeAngles Angles, bool HasRope,
          int Warps = kQkNormRopeWarps>
static __global__ __launch_bounds__(Warps * 32) void qk_norm_rope_from_partials_kernel(
        const float* __restrict__ partials, float alpha, std::int32_t total_rows,
        std::int32_t q_offset, std::int32_t k_offset, std::int32_t v_offset,
        std::int32_t gate_offset, const __nv_bfloat162* __restrict__ q_weight,
        const __nv_bfloat162* __restrict__ k_weight, __nv_bfloat162* __restrict__ q_out,
        __nv_bfloat162* __restrict__ k_out, __nv_bfloat16* __restrict__ v_out,
        __nv_bfloat16* __restrict__ gate_out, const std::int32_t* __restrict__ positions,
        std::int32_t axes, std::int32_t head_dim, std::int32_t rotary_dim,
        std::int32_t active_pairs, float theta, std::int32_t height_pairs,
        std::int32_t width_pairs, std::int32_t q_heads, std::int32_t k_heads,
        std::int32_t v_rows, std::int32_t gate_rows, std::int32_t tokens, float eps,
        const float2* __restrict__ table, RopeYarn yarn) {
    constexpr int kMaxSlots  = 4; // BF16x2 slots per lane: head_dim up to 256
    const int token          = static_cast<int>(blockIdx.x);
    const int lane           = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    const int warp           = static_cast<int>(threadIdx.x) >> 5;
    const int block_warp0    = static_cast<int>(blockIdx.y) * Warps;
    const int wid            = block_warp0 + warp;
    const int qk_heads       = q_heads + k_heads;
    const int v_chunks       = (v_rows + 127) >> 7;
    const int gate_chunks    = (gate_rows + 127) >> 7;
    const int total_warps    = qk_heads + v_chunks + gate_chunks;
    const int slots          = head_dim / 2;
    const bool token_valid   = token < tokens;
    const bool is_qk         = token_valid && (wid < qk_heads);

    // Preload immutable Q/K RMSNorm gains before waiting on qkvg Split-K GEMM.
    float2 gains[kMaxSlots];
    __nv_bfloat162* row = nullptr;
    int head_row_offset = 0;
    if (is_qk) {
        const bool is_q            = wid < q_heads;
        const int head             = is_q ? wid : wid - q_heads;
        head_row_offset            = (is_q ? q_offset : k_offset) + head * head_dim;
        const std::int64_t out_off = (static_cast<std::int64_t>(token) * (is_q ? q_heads : k_heads) + head) * slots;
        const __nv_bfloat162* gain = is_q ? q_weight : k_weight;
        row                        = (is_q ? q_out : k_out) + out_off;
#pragma unroll
        for (int s = 0; s < kMaxSlots; ++s) {
            const int slot = lane + s * kWarpSize;
            if (slot < slots) {
                gains[s] = rmsnorm_gain2<Epilogue>(gain, slot);
            }
        }
    }

    // Compute RoPE sin/cos before PDL wait (positions are read-only and ready before qkvg GEMM),
    // eliminating any block barrier on the post-GEMM critical path. Pure V/Gate CTAs skip it.
    __shared__ float cos_cache[HasRope ? kRopeMaxHalf : 1];
    __shared__ float sin_cache[HasRope ? kRopeMaxHalf : 1];
    if constexpr (HasRope) {
        if (token_valid && block_warp0 < qk_heads) {
            const int half = rotary_dim / 2;
            for (int pair = static_cast<int>(threadIdx.x); pair < half;
                 pair += static_cast<int>(blockDim.x)) {
                if constexpr (Angles == QkRopeAngles::Generic) {
                    generic_pair_sincos(positions, axes, tokens, token, pair, head_dim, rotary_dim,
                                        active_pairs, theta, height_pairs, width_pairs, 1.0F,
                                        &sin_cache[pair], &cos_cache[pair]);
                } else if constexpr (Angles == QkRopeAngles::GenericYarn) {
                    generic_pair_sincos(positions, axes, tokens, token, pair, head_dim, rotary_dim,
                                        active_pairs, theta, yarn.height_pairs, yarn.width_pairs,
                                        1.0F, &sin_cache[pair], &cos_cache[pair], &yarn);
                } else if constexpr (Angles == QkRopeAngles::Table) {
                    const float2 cs =
                        table[static_cast<std::int64_t>(positions[token]) * half + pair];
                    cos_cache[pair] = cs.x;
                    sin_cache[pair] = cs.y;
                } else if constexpr (Angles == QkRopeAngles::Text1DYarn ||
                                     Angles == QkRopeAngles::TextMropeYarn) {
                    fixed_sincos<Angles == QkRopeAngles::Text1DYarn ? RopeKernelMode::Text1D
                                                                    : RopeKernelMode::TextMrope,
                                 true>(positions, tokens, token, pair, &sin_cache[pair],
                                       &cos_cache[pair], &yarn);
                } else {
                    fixed_sincos<Angles == QkRopeAngles::Text1D ? RopeKernelMode::Text1D
                                                                : RopeKernelMode::TextMrope>(
                        positions, tokens, token, pair, &sin_cache[pair], &cos_cache[pair]);
                }
            }
            __syncthreads();
        }
    }

    sinfer::pdl::wait_for_dependencies();
    sinfer::pdl::trigger_dependents();

    if (!token_valid || wid >= total_warps) { return; }

    const std::int64_t total    = static_cast<std::int64_t>(total_rows) * tokens;
    const std::int64_t tok_base = static_cast<std::int64_t>(token) * total_rows;

    // Fast path for V and Gate segments: coalesced 128-bit float4 Split-K reduction -> BF16 store.
    if (wid >= qk_heads) {
        const int vg_id    = wid - qk_heads;
        const bool is_v    = vg_id < v_chunks;
        const int chunk    = is_v ? vg_id : vg_id - v_chunks;
        const int dst_rows = is_v ? v_rows : gate_rows;
        const int local    = chunk * 128 + lane * 4;
        if (local >= dst_rows) { return; }
        const std::int64_t p_idx = tok_base + (is_v ? v_offset : gate_offset) + local;
        float4 acc               = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
#pragma unroll
        for (int k = 0; k < KS; ++k) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(
                partials + static_cast<std::int64_t>(k) * total + p_idx));
            acc.x += v.x;
            acc.y += v.y;
            acc.z += v.z;
            acc.w += v.w;
        }
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(acc.x * alpha, acc.y * alpha);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(acc.z * alpha, acc.w * alpha);
        __nv_bfloat16* dst =
            (is_v ? v_out : gate_out) + static_cast<std::int64_t>(token) * dst_rows + local;
        if ((reinterpret_cast<std::uintptr_t>(dst) & 7U) == 0U) {
            *reinterpret_cast<uint2*>(dst) = make_uint2(*reinterpret_cast<const unsigned*>(&b0),
                                                        *reinterpret_cast<const unsigned*>(&b1));
        } else {
            auto* dst2 = reinterpret_cast<__nv_bfloat162*>(dst);
            dst2[0]    = b0;
            dst2[1]    = b1;
        }
        return;
    }

    // Q/K warps: reduce KS slices in FP32, round to BF16 to match reduce_ks_kernel bit-for-bit,
    // then apply RMSNorm (+ optional RoPE) entirely in registers.
    const std::int64_t head_p_base = tok_base + head_row_offset;
    __nv_bfloat162 values[kMaxSlots];
#pragma unroll
    for (int s = 0; s < kMaxSlots; ++s) {
        const int slot = lane + s * kWarpSize;
        if (slot < slots) {
            float2 acc = make_float2(0.0F, 0.0F);
#pragma unroll
            for (int k = 0; k < KS; ++k) {
                const float2 v = __ldg(reinterpret_cast<const float2*>(
                    partials + static_cast<std::int64_t>(k) * total + head_p_base + 2 * slot));
                acc.x += v.x;
                acc.y += v.y;
            }
            values[s] = __floats2bfloat162_rn(acc.x * alpha, acc.y * alpha);
        }
    }

    float inv = 0.0f;
    if constexpr (Form == QkNormForm::D128) {
        const float2 x0 = __bfloat1622float2(values[0]);
        const float2 x1 = __bfloat1622float2(values[1]);
        float sum       = x0.x * x0.x + x0.y * x0.y + x1.x * x1.x + x1.y * x1.y;
        sum             = warp_reduce_sum(sum);
        inv             = lane == 0 ? rsqrtf(sum * (1.0f / 128.0f) + eps) : 0.0f;
    } else {
        float sum = 0.0f;
#pragma unroll
        for (int s = 0; s < kMaxSlots; ++s) {
            if (lane + s * kWarpSize < slots) {
                const float2 xf = __bfloat1622float2(values[s]);
                sum += xf.x * xf.x + xf.y * xf.y;
            }
        }
        sum = warp_reduce_sum(sum);
        inv = lane == 0 ? rsqrtf(sum / static_cast<float>(head_dim) + eps) : 0.0f;
    }
    inv = __shfl_sync(kFullWarpMask, inv, 0);

    if constexpr (!HasRope) {
#pragma unroll
        for (int s = 0; s < kMaxSlots; ++s) {
            const int slot = lane + s * kWarpSize;
            if (slot < slots) {
                const float2 xf = __bfloat1622float2(values[s]);
                row[slot]       = __floats2bfloat162_rn(
                    rmsnorm_epilogue<Epilogue>(xf.x, inv, gains[s].x, 0.0f),
                    rmsnorm_epilogue<Epilogue>(xf.y, inv, gains[s].y, 0.0f));
            }
        }
    } else {
    float2 normed[kMaxSlots];
#pragma unroll
    for (int s = 0; s < kMaxSlots; ++s) {
        if (lane + s * kWarpSize < slots) {
            const float2 xf = __bfloat1622float2(values[s]);
            normed[s]       = __bfloat1622float2(
                __floats2bfloat162_rn(rmsnorm_epilogue<Epilogue>(xf.x, inv, gains[s].x, 0.0f),
                                      rmsnorm_epilogue<Epilogue>(xf.y, inv, gains[s].y, 0.0f)));
        }
    }

    const int quarter = rotary_dim / 4;
    if (quarter % kWarpSize == 0) {
        const int apart = quarter / kWarpSize;
#pragma unroll
        for (int s = 0; s < kMaxSlots; ++s) {
            const int slot = lane + s * kWarpSize;
            if (slot >= slots) { continue; }
            if (slot >= 2 * quarter) {
                row[slot] = __floats2bfloat162_rn(normed[s].x, normed[s].y);
                continue;
            }
            const bool lower = slot < quarter;
            const int pair   = 2 * (lower ? slot : slot - quarter);
            float2 partner   = normed[0];
#pragma unroll
            for (int t = 0; t < kMaxSlots; ++t) {
                if (t == (lower ? s + apart : s - apart)) { partner = normed[t]; }
            }
            const float2 first  = lower ? normed[s] : partner;
            const float2 second = lower ? partner : normed[s];
            const float c0 = cos_cache[pair], c1 = cos_cache[pair + 1];
            const float s0 = sin_cache[pair], s1 = sin_cache[pair + 1];
            row[slot] = lower ? __floats2bfloat162_rn(rope_rotated_first(first.x, second.x, c0, s0),
                                                      rope_rotated_first(first.y, second.y, c1, s1))
                              : __floats2bfloat162_rn(rope_rotated_second(first.x, second.x, c0, s0),
                                                      rope_rotated_second(first.y, second.y, c1, s1));
        }
    } else {
        float2 partner;
        partner.x = __shfl_xor_sync(kFullWarpMask, normed[0].x, quarter);
        partner.y = __shfl_xor_sync(kFullWarpMask, normed[0].y, quarter);
#pragma unroll
        for (int s = 0; s < kMaxSlots; ++s) {
            const int slot = lane + s * kWarpSize;
            if (slot >= slots) { continue; }
            if (slot >= 2 * quarter) {
                row[slot] = __floats2bfloat162_rn(normed[s].x, normed[s].y);
                continue;
            }
            const bool lower    = slot < quarter;
            const int pair      = 2 * (lower ? slot : slot - quarter);
            const float2 first  = lower ? normed[0] : partner;
            const float2 second = lower ? partner : normed[0];
            const float c0 = cos_cache[pair], c1 = cos_cache[pair + 1];
            const float s0 = sin_cache[pair], s1 = sin_cache[pair + 1];
            row[slot] = lower ? __floats2bfloat162_rn(rope_rotated_first(first.x, second.x, c0, s0),
                                                      rope_rotated_first(first.y, second.y, c1, s1))
                              : __floats2bfloat162_rn(rope_rotated_second(first.x, second.x, c0, s0),
                                                      rope_rotated_second(first.y, second.y, c1, s1));
        }
    }
    }
}

} // namespace sinfer::ops
