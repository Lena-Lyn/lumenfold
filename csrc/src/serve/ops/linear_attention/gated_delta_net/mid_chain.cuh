#pragma once

// Fused short-window (W in [1, 16]) Gated DeltaNet mid-chain kernel:
//   depthwise causal conv1d + SiLU -> [L2 norm on q/k] -> [pending fold]
//   -> GDN BF16-state recurrence -> GatedRMSNorm (Sigmoid or Silu).
//
// Preserves BF16 GDN recurrent state storage (`GdnStateStorage = __nv_bfloat16`)
// with FP32 state accumulation and matching rounding boundaries across conv, L2
// normalization, GDN readout, and RMSNorm.

#include "api/ops/gated_rmsnorm.h"
#include "core/pdl.cuh"
#include "ops/common/bf16_vector.cuh"
#include "ops/common/math.cuh"
#include "ops/linear_attention/gated_delta_net/common.cuh"
#include "ops/linear_attention/gated_delta_net/launch.h"

#include <cooperative_groups.h>
#include <cuda_bf16.h>

#include <cstdint>

namespace sinfer::ops::detail::gated_delta_net {

inline constexpr int kMidWarpSize        = 32;
inline constexpr int kMidNumWarps        = 16;
inline constexpr int kMidThreads         = kMidWarpSize * kMidNumWarps; // 512
inline constexpr int kMidDvPerWarp       = kStateDim / kMidNumWarps;    // 8
inline constexpr int kMidQkPerLane       = kStateDim / kMidWarpSize;    // 4
inline constexpr int kMidClusterStripes  = 4;
inline constexpr int kMidClusterWarps    = kMidNumWarps / kMidClusterStripes; // 4
inline constexpr int kMidClusterThreads  = kMidWarpSize * kMidClusterWarps;   // 128
inline constexpr int kMidClusterDvPerCta = kStateDim / kMidClusterStripes;    // 32
inline constexpr float kMidQkL2Eps       = 1.0e-6f;

static_assert(kStateDim == 128);
static_assert(kMidDvPerWarp == 8);
static_assert(kMidQkPerLane == 4);
static_assert(kMidClusterWarps * kMidDvPerWarp == kMidClusterDvPerCta);

__device__ __forceinline__ void mid_cluster_arrive() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void mid_cluster_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
#endif
}

__device__ __forceinline__ std::uint32_t mid_cluster_map_smem(const void* ptr, unsigned rank) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const std::uint32_t local = static_cast<std::uint32_t>(__cvta_generic_to_shared(ptr));
    std::uint32_t mapped;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(mapped) : "r"(local), "r"(rank));
    return mapped;
#else
    (void)ptr;
    (void)rank;
    return 0u;
#endif
}

__device__ __forceinline__ float mid_cluster_load_f32(std::uint32_t mapped_addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    float val;
    asm volatile("ld.shared::cluster.f32 %0, [%1];\n" : "=f"(val) : "r"(mapped_addr));
    return val;
#else
    (void)mapped_addr;
    return 0.0f;
#endif
}

using GdnStateStorage = __nv_bfloat16;

enum class MidChainMode {
    InPlace,
    Snapshot,
    Record,
};

template <MidChainMode Mode>
struct MidChainAccess {
    const __nv_bfloat16* qkv;
    const __nv_bfloat16* conv_weight;
    std::int64_t conv_weight_ch_stride;
    std::int64_t conv_weight_tap_stride;
    const __nv_bfloat16* conv_state_in;
    __nv_bfloat16* conv_state_out;
    const float* g;
    const float* beta;
    const GdnStateStorage* ssm_state_in;
    GdnStateStorage* ssm_state_out;
    const __nv_bfloat16* norm_weight;
    const __nv_bfloat16* z;
    const std::int32_t* valid_columns;
    const std::int32_t* initial_slots;
    const std::int32_t* snapshot_slots;
    __nv_bfloat16* key_record;
    __nv_bfloat16* value_record;
    uint2* gate_record;
    const __nv_bfloat16* pending_key;
    const __nv_bfloat16* pending_value;
    const uint2* pending_gate;
    const std::int32_t* pending_columns;
    std::int32_t pending_slots;
    std::int32_t pending_width;
    __nv_bfloat16* out;
    head_map heads;
    std::int32_t width;
    std::int32_t batch;
    std::int64_t conv_slot_stride;
    std::int64_t ssm_slot_stride;
    float scale;
    float rms_eps;
    bool is_sigmoid;
    std::int64_t pending_key_slot_stride   = 0;
    std::int64_t pending_value_slot_stride = 0;
    std::int64_t pending_gate_slot_stride  = 0;
    std::int64_t key_record_row_stride     = 0;
    std::int64_t value_record_row_stride   = 0;
    std::int64_t gate_record_row_stride    = 0;
    const std::int8_t* tree_parents        = nullptr;
    std::int64_t tree_parents_row_stride   = 0;
    const std::int32_t* winning_leaf       = nullptr;
};

__device__ __forceinline__ Bf16x4Pack load_bf16x4(const __nv_bfloat16* ptr) {
    return load_vec<Bf16x4Pack>(ptr);
}

__device__ __forceinline__ Bf16x4Pack load_bf16x4_safe(const __nv_bfloat16* ptr) {
    if ((reinterpret_cast<std::uintptr_t>(ptr) & 7u) == 0u) {
        return load_vec<Bf16x4Pack>(ptr);
    }
    Bf16x4Pack pack{};
    auto* halfs = reinterpret_cast<__nv_bfloat16*>(&pack);
#pragma unroll
    for (int i = 0; i < 4; ++i) { halfs[i] = ptr[i]; }
    return pack;
}

__device__ __forceinline__ void store_bf16x4_safe(__nv_bfloat16* ptr, const Bf16x4Pack& pack) {
    if ((reinterpret_cast<std::uintptr_t>(ptr) & 7u) == 0u) {
        store_vec(ptr, pack);
        return;
    }
    const auto* halfs = reinterpret_cast<const __nv_bfloat16*>(&pack);
#pragma unroll
    for (int i = 0; i < 4; ++i) { ptr[i] = halfs[i]; }
}

__device__ __forceinline__ void bf16x4_to_floats(const Bf16x4Pack& pack, float (&out)[4]) {
    const float2 lo = bf16x2_to_float2(pack.pair[0]);
    const float2 hi = bf16x2_to_float2(pack.pair[1]);
    out[0]          = lo.x;
    out[1]          = lo.y;
    out[2]          = hi.x;
    out[3]          = hi.y;
}

__device__ __forceinline__ Bf16x4Pack floats_to_bf16x4_rn(const float (&vals)[4]) {
    Bf16x4Pack out;
    out.pair[0] = __floats2bfloat162_rn(vals[0], vals[1]);
    out.pair[1] = __floats2bfloat162_rn(vals[2], vals[3]);
    return out;
}

__device__ __forceinline__ void load_ssm_tile(const GdnStateStorage* base,
                                              float (&state)[kMidDvPerWarp][kMidQkPerLane],
                                              int dv_base, int dqk_base) {
#pragma unroll
    for (int r = 0; r < kMidDvPerWarp; ++r) {
        const Bf16x4Pack pack =
            load_bf16x4(base + static_cast<std::int64_t>(dv_base + r) * kStateDim + dqk_base);
        bf16x4_to_floats(pack, state[r]);
    }
}

__device__ __forceinline__ void store_ssm_tile(GdnStateStorage* base,
                                               const float (&state)[kMidDvPerWarp][kMidQkPerLane],
                                               int dv_base, int dqk_base) {
#pragma unroll
    for (int r = 0; r < kMidDvPerWarp; ++r) {
        store_vec(
            base + static_cast<std::int64_t>(dv_base + r) * kStateDim + dqk_base,
            floats_to_bf16x4_rn(state[r]));
    }
}

template <bool Normalize>
__device__ __forceinline__ void normalize_qk_4(float (&val)[4], int lane) {
    if constexpr (Normalize) {
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) { sum += val[i] * val[i]; }
        sum       = warp_reduce_sum(sum);
        float inv = lane == 0 ? rsqrtf(sum + kMidQkL2Eps) : 0.0f;
        inv       = __shfl_sync(kFullWarpMask, inv, 0);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            val[i] = __bfloat162float(__float2bfloat16_rn(val[i] * inv));
        }
    }
}

__device__ __forceinline__ void apply_gdn_step(float (&state)[kMidDvPerWarp][kMidQkPerLane],
                                               const float (&key)[kMidQkPerLane], float v_local,
                                               float g, float beta) {
    const float alpha = expf(g);
#pragma unroll
    for (int r = 0; r < kMidDvPerWarp; ++r) {
        float partial = 0.0f;
#pragma unroll
        for (int c = 0; c < kMidQkPerLane; ++c) { partial += state[r][c] * key[c]; }
        partial = warp_sum<kMidWarpSize>(partial);

        const float v_r   = __shfl_sync(kFullWarpMask, v_local, r, kMidWarpSize);
        const float delta = beta * (v_r - alpha * partial);
#pragma unroll
        for (int c = 0; c < kMidQkPerLane; ++c) {
            state[r][c] = alpha * state[r][c] + delta * key[c];
        }
    }
}

__device__ __forceinline__ void load_conv_weights_4(const __nv_bfloat16* conv_weight,
                                                    std::int64_t ch0, int dqk_base,
                                                    std::int64_t ch_stride,
                                                    std::int64_t tap_stride, Bf16x4Pack (&w)[4]) {
    if (ch_stride == 1) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            w[j] = load_bf16x4_safe(conv_weight + static_cast<std::int64_t>(j) * tap_stride + ch0 +
                                    dqk_base);
        }
        return;
    }
    if (tap_stride == 1 && ch_stride == 4) {
        float wf[4][4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const Bf16x4Pack row_w =
                load_bf16x4_safe(conv_weight + static_cast<std::int64_t>(ch0 + dqk_base + c) * 4);
            float tmp[4];
            bf16x4_to_floats(row_w, tmp);
#pragma unroll
            for (int j = 0; j < 4; ++j) { wf[j][c] = tmp[j]; }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) { w[j] = floats_to_bf16x4_rn(wf[j]); }
        return;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float tmp[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const std::int64_t idx = static_cast<std::int64_t>(ch0 + dqk_base + c) * ch_stride +
                                     static_cast<std::int64_t>(j) * tap_stride;
            tmp[c] = __bfloat162float(conv_weight[idx]);
        }
        w[j] = floats_to_bf16x4_rn(tmp);
    }
}

__device__ __forceinline__ void load_conv_history_4(const __nv_bfloat16* state_slot_base,
                                                    std::int64_t row_off, std::int64_t channels,
                                                    Bf16x4Pack (&s)[3]) {
    s[0] = load_bf16x4_safe(state_slot_base + row_off);
    s[1] = load_bf16x4_safe(state_slot_base + channels + row_off);
    s[2] = load_bf16x4_safe(state_slot_base + 2LL * channels + row_off);
}

__device__ __forceinline__ void store_conv_history_4(__nv_bfloat16* state_slot_base,
                                                     std::int64_t row_off, std::int64_t channels,
                                                     const Bf16x4Pack& s0, const Bf16x4Pack& s1,
                                                     const Bf16x4Pack& s2) {
    store_bf16x4_safe(state_slot_base + row_off, s0);
    store_bf16x4_safe(state_slot_base + channels + row_off, s1);
    store_bf16x4_safe(state_slot_base + 2LL * channels + row_off, s2);
}

// One warp computes conv1d + SiLU (+ optional L2 norm) across Width tokens for 128 channels
// mapped 4-per-lane (`d_base = lane * 4`).
template <bool Normalize, bool WriteRecord, bool WriteStatePerToken, bool StoreFinalState,
          int WidthMax>
__device__ __forceinline__ void
conv_silu_128_warp(const __nv_bfloat16* __restrict__ qkv,
                   const __nv_bfloat16* __restrict__ conv_weight, std::int64_t ch_stride,
                   std::int64_t tap_stride, const __nv_bfloat16* __restrict__ conv_state_in_slot,
                   __nv_bfloat16* __restrict__ conv_state_out_base, std::int64_t conv_slot_stride,
                   std::int32_t snap_slot, std::int64_t ch0, std::int64_t channels,
                   std::int32_t batch, std::int32_t width, std::int32_t active, int lane,
                   __nv_bfloat16 (&smem_out)[WidthMax][kStateDim],
                   __nv_bfloat16* __restrict__ rec_base, std::int64_t rec_col_stride,
                   Bf16x4Pack (&s_hist)[3], bool write_state, std::int64_t rec_row_stride = 0) {
    const int d_base          = lane * 4;
    const std::int64_t row_off = ch0 + d_base;

    Bf16x4Pack w_pack[4];
    load_conv_weights_4(conv_weight, ch0, d_base, ch_stride, tap_stride, w_pack);
    s_hist[0] = load_bf16x4_safe(conv_state_in_slot + row_off);
    s_hist[1] = load_bf16x4_safe(conv_state_in_slot + channels + row_off);
    s_hist[2] = load_bf16x4_safe(conv_state_in_slot + 2LL * channels + row_off);

    float w0[4], w1[4], w2[4], w3[4];
    bf16x4_to_floats(w_pack[0], w0);
    bf16x4_to_floats(w_pack[1], w1);
    bf16x4_to_floats(w_pack[2], w2);
    bf16x4_to_floats(w_pack[3], w3);

    Bf16x4Pack s0_pack = s_hist[0];
    Bf16x4Pack s1_pack = s_hist[1];
    Bf16x4Pack s2_pack = s_hist[2];

    for (std::int32_t t = 0; t < width; ++t) {
        const std::int64_t col = static_cast<std::int64_t>(batch) * width + t;
        if (t < active) {
            float f0[4], f1[4], f2[4], fp[4];
            bf16x4_to_floats(s0_pack, f0);
            bf16x4_to_floats(s1_pack, f1);
            bf16x4_to_floats(s2_pack, f2);
            const Bf16x4Pack p_pack = load_bf16x4_safe(qkv + col * channels + row_off);
            bf16x4_to_floats(p_pack, fp);

            float out_f[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                float acc = fmaf(w0[c], f0[c], 0.0f);
                acc       = fmaf(w1[c], f1[c], acc);
                acc       = fmaf(w2[c], f2[c], acc);
                acc       = fmaf(w3[c], fp[c], acc);
                out_f[c]  = silu(acc);
            }
            const Bf16x4Pack silu_pack = floats_to_bf16x4_rn(out_f);
            const std::int64_t rec_off =
                (rec_row_stride > 0 ? static_cast<std::int64_t>(batch) * rec_row_stride +
                                          static_cast<std::int64_t>(t) * rec_col_stride
                                    : col * rec_col_stride) +
                d_base;
            if constexpr (WriteRecord) {
                if (rec_base != nullptr) {
                    store_bf16x4_safe(rec_base + rec_off, silu_pack);
                }
            }
            if constexpr (Normalize) {
                bf16x4_to_floats(silu_pack, out_f);
                normalize_qk_4<true>(out_f, lane);
                store_vec(reinterpret_cast<__nv_bfloat16*>(&smem_out[t][d_base]),
                          floats_to_bf16x4_rn(out_f));
            } else {
                store_vec(reinterpret_cast<__nv_bfloat16*>(&smem_out[t][d_base]), silu_pack);
            }

            s0_pack = s1_pack;
            s1_pack = s2_pack;
            s2_pack = p_pack;
            if constexpr (WriteStatePerToken) {
                if (write_state) {
                    __nv_bfloat16* dst =
                        conv_state_out_base +
                        static_cast<std::int64_t>(snap_slot + t) * conv_slot_stride;
                    store_conv_history_4(dst, row_off, channels, s0_pack, s1_pack, s2_pack);
                }
            }
        } else {
            if constexpr (WriteRecord) {
                if (rec_base != nullptr) {
                    const Bf16x4Pack zero_pack{};
                    const std::int64_t rec_off =
                        (rec_row_stride > 0 ? static_cast<std::int64_t>(batch) * rec_row_stride +
                                                  static_cast<std::int64_t>(t) * rec_col_stride
                                            : col * rec_col_stride) +
                        d_base;
                    store_bf16x4_safe(rec_base + rec_off, zero_pack);
                }
            }
        }
    }

    if constexpr (StoreFinalState) {
        if (write_state) {
            store_conv_history_4(conv_state_out_base, row_off, channels, s0_pack, s1_pack,
                                 s2_pack);
        }
    } else {
        s_hist[0] = s0_pack;
        s_hist[1] = s1_pack;
        s_hist[2] = s2_pack;
    }
}

template <int WidthMax>
__device__ __forceinline__ void publish_deferred_conv_snapshot(
    const __nv_bfloat16* __restrict__ qkv, __nv_bfloat16* __restrict__ conv_states_out,
    std::int64_t conv_slot_stride, std::int32_t snap_slot, std::int64_t ch0, std::int64_t channels,
    std::int32_t batch, std::int32_t width, std::int32_t active, int lane,
    const Bf16x4Pack (&init_s)[3]) {
    const int d_base           = lane * 4;
    const std::int64_t row_off = ch0 + d_base;
    Bf16x4Pack s0              = init_s[0];
    Bf16x4Pack s1              = init_s[1];
    Bf16x4Pack s2              = init_s[2];
    for (std::int32_t t = 0; t < active; ++t) {
        const std::int64_t col  = static_cast<std::int64_t>(batch) * width + t;
        const Bf16x4Pack p_pack = load_bf16x4_safe(qkv + col * channels + row_off);
        s0                      = s1;
        s1                      = s2;
        s2                      = p_pack;
        __nv_bfloat16* dst =
            conv_states_out + static_cast<std::int64_t>(snap_slot + t) * conv_slot_stride;
        store_conv_history_4(dst, row_off, channels, s0, s1, s2);
    }
}

template <bool NormalizeQK>
__device__ __forceinline__ void
fold_pending_16warps(const MidChainAccess<MidChainMode::Record>& access, std::int32_t init_slot,
                     int h_qk, int h_v, int warp_id, int lane, int dv_base, int dqk_base,
                     float (&state)[kMidDvPerWarp][kMidQkPerLane]) {
    if (access.pending_columns == nullptr) { return; }
    if (init_slot < 0 || init_slot >= access.pending_slots) { return; }
    const std::int32_t pending = access.pending_columns[init_slot];
    if (pending <= 0) { return; }

    const std::int64_t k_slot_base =
        access.pending_key_slot_stride != 0
            ? static_cast<std::int64_t>(init_slot) * access.pending_key_slot_stride
            : static_cast<std::int64_t>(init_slot) * access.pending_width * access.heads.H_qk *
                  kStateDim;
    const std::int64_t v_slot_base =
        access.pending_value_slot_stride != 0
            ? static_cast<std::int64_t>(init_slot) * access.pending_value_slot_stride
            : static_cast<std::int64_t>(init_slot) * access.pending_width * access.heads.H_v *
                  kStateDim;
    const std::int64_t g_slot_base =
        access.pending_gate_slot_stride != 0
            ? static_cast<std::int64_t>(init_slot) * access.pending_gate_slot_stride
            : static_cast<std::int64_t>(init_slot) * access.pending_width * access.heads.H_v;

    for (std::int32_t p = 0; p < pending; ++p) {
        const std::int64_t token = static_cast<std::int64_t>(p);
        const Bf16x4Pack k_pack = load_bf16x4(
            access.pending_key + k_slot_base +
            (token * access.heads.H_qk + h_qk) * kStateDim + dqk_base);
        float key_val[kMidQkPerLane];
        bf16x4_to_floats(k_pack, key_val);
        normalize_qk_4<NormalizeQK>(key_val, lane);

        float v_local = 0.0f;
        if (lane < kMidDvPerWarp) {
            v_local = __bfloat162float(
                access.pending_value[v_slot_base + (token * access.heads.H_v + h_v) * kStateDim +
                                     dv_base + lane]);
        }
        const uint2 gb_bits = load_vec<uint2>(
            access.pending_gate + g_slot_base + token * access.heads.H_v + h_v);
        apply_gdn_step(state, key_val, v_local, __uint_as_float(gb_bits.x),
                       __uint_as_float(gb_bits.y));
    }

    auto* dst = const_cast<GdnStateStorage*>(access.ssm_state_in) +
                static_cast<std::int64_t>(init_slot) * access.ssm_slot_stride +
                static_cast<std::int64_t>(h_v) * kStateDim * kStateDim;
    store_ssm_tile(dst, state, dv_base, dqk_base);
#pragma unroll
    for (int r = 0; r < kMidDvPerWarp; ++r) {
#pragma unroll
        for (int c = 0; c < kMidQkPerLane; ++c) {
            state[r][c] = __bfloat162float(__float2bfloat16_rn(state[r][c]));
        }
    }
    (void)warp_id;
}

template <MidChainMode Mode, int WidthMax, int OutCols = kStateDim>
__device__ __forceinline__ void gdn_recurrence_smem(
    const __nv_bfloat16 (&q_smem)[WidthMax][kStateDim],
    const __nv_bfloat16 (&k_smem)[WidthMax][kStateDim],
    const __nv_bfloat16 (&v_smem)[WidthMax][kStateDim], const float (&g_smem)[WidthMax],
    const float (&beta_smem)[WidthMax], __nv_bfloat16 (&o_smem)[WidthMax][OutCols],
    float (&state)[kMidDvPerWarp][kMidQkPerLane], GdnStateStorage* ssm_write_base,
    std::int64_t ssm_slot_stride, std::int32_t snap_slot, int h_v, std::int32_t width,
    std::int32_t active, float scale, int lane, int dv_base, int out_dv_base, int dqk_base) {
    for (std::int32_t t = 0; t < width; ++t) {
        if (t < active) {
            float k_val[kMidQkPerLane];
            bf16x4_to_floats(load_bf16x4(&k_smem[t][dqk_base]), k_val);
            float q_val[kMidQkPerLane];
            bf16x4_to_floats(load_bf16x4(&q_smem[t][dqk_base]), q_val);

            float v_local = 0.0f;
            if (lane < kMidDvPerWarp) { v_local = __bfloat162float(v_smem[t][dv_base + lane]); }

            apply_gdn_step(state, k_val, v_local, g_smem[t], beta_smem[t]);

            float attn_val = 0.0f;
#pragma unroll
            for (int r = 0; r < kMidDvPerWarp; ++r) {
                float partial = 0.0f;
#pragma unroll
                for (int c = 0; c < kMidQkPerLane; ++c) { partial += state[r][c] * q_val[c]; }
                partial = warp_sum<kMidWarpSize>(partial);
                if (lane == r) { attn_val = partial; }
            }
            if (lane < kMidDvPerWarp) {
                o_smem[t][out_dv_base + lane] = __float2bfloat16_rn(attn_val * scale);
            }

            if constexpr (Mode == MidChainMode::Snapshot) {
                GdnStateStorage* dst =
                    ssm_write_base +
                    static_cast<std::int64_t>(snap_slot + t) * ssm_slot_stride +
                    static_cast<std::int64_t>(h_v) * kStateDim * kStateDim;
                store_ssm_tile(dst, state, dv_base, dqk_base);
            }
        }
    }

    if constexpr (Mode == MidChainMode::InPlace) {
        store_ssm_tile(ssm_write_base, state, dv_base, dqk_base);
    }
}

__device__ __forceinline__ float mid_apply_gate(float z, bool is_sigmoid) {
    const float sig = sigmoid(z);
    return is_sigmoid ? sig : (z * sig);
}

template <int WidthMax>
__device__ __forceinline__ void
gated_rmsnorm_warps(const __nv_bfloat16 (&o_smem)[WidthMax][kStateDim],
                    const __nv_bfloat16* __restrict__ norm_weight,
                    const __nv_bfloat16* __restrict__ z_ptr, __nv_bfloat16* __restrict__ out_ptr,
                    int h_v, int H_v, std::int32_t batch, std::int32_t width, std::int32_t active,
                    float rms_eps, bool is_sigmoid, int warp_id, int lane) {
    if (warp_id >= width) { return; }

    const std::int32_t t        = warp_id;
    const std::int64_t col      = static_cast<std::int64_t>(batch) * width + t;
    const std::int64_t row_base = (col * H_v + h_v) * kStateDim;

    if (t >= active) {
        __nv_bfloat16* dst = out_ptr + row_base;
        if ((reinterpret_cast<std::uintptr_t>(dst) & 3u) == 0u) {
            auto* dst2              = reinterpret_cast<__nv_bfloat162*>(dst);
            const __nv_bfloat162 z2 = __floats2bfloat162_rn(0.0f, 0.0f);
            dst2[lane]              = z2;
            dst2[lane + kMidWarpSize] = z2;
        } else {
            const __nv_bfloat16 zero_bf16 = __float2bfloat16_rn(0.0f);
            dst[lane * 2]                 = zero_bf16;
            dst[lane * 2 + 1]             = zero_bf16;
            dst[(lane + kMidWarpSize) * 2]     = zero_bf16;
            dst[(lane + kMidWarpSize) * 2 + 1] = zero_bf16;
        }
        return;
    }

    const int pair0 = lane;
    const int pair1 = lane + kMidWarpSize;

    const auto* o2 = reinterpret_cast<const __nv_bfloat162*>(o_smem[t]);
    const float2 x0 = __bfloat1622float2(o2[pair0]);
    const float2 x1 = __bfloat1622float2(o2[pair1]);

    float2 w0, w1, z0, z1;
    if ((reinterpret_cast<std::uintptr_t>(norm_weight) & 3u) == 0u) {
        const auto* nw2 = reinterpret_cast<const __nv_bfloat162*>(norm_weight);
        w0              = __bfloat1622float2(nw2[pair0]);
        w1              = __bfloat1622float2(nw2[pair1]);
    } else {
        w0 = make_float2(__bfloat162float(norm_weight[pair0 * 2]),
                         __bfloat162float(norm_weight[pair0 * 2 + 1]));
        w1 = make_float2(__bfloat162float(norm_weight[pair1 * 2]),
                         __bfloat162float(norm_weight[pair1 * 2 + 1]));
    }

    const __nv_bfloat16* z_row = z_ptr + row_base;
    if ((reinterpret_cast<std::uintptr_t>(z_row) & 3u) == 0u) {
        const auto* z2 = reinterpret_cast<const __nv_bfloat162*>(z_row);
        z0             = __bfloat1622float2(z2[pair0]);
        z1             = __bfloat1622float2(z2[pair1]);
    } else {
        z0 = make_float2(__bfloat162float(z_row[pair0 * 2]),
                         __bfloat162float(z_row[pair0 * 2 + 1]));
        z1 = make_float2(__bfloat162float(z_row[pair1 * 2]),
                         __bfloat162float(z_row[pair1 * 2 + 1]));
    }

    float sum = x0.x * x0.x + x0.y * x0.y + x1.x * x1.x + x1.y * x1.y;
    sum       = warp_reduce_sum(sum);
    float inv = lane == 0 ? rsqrtf(sum / static_cast<float>(kStateDim) + rms_eps) : 0.0f;
    inv       = __shfl_sync(kFullWarpMask, inv, 0);

    const float o0x = x0.x * inv * w0.x * mid_apply_gate(z0.x, is_sigmoid);
    const float o0y = x0.y * inv * w0.y * mid_apply_gate(z0.y, is_sigmoid);
    const float o1x = x1.x * inv * w1.x * mid_apply_gate(z1.x, is_sigmoid);
    const float o1y = x1.y * inv * w1.y * mid_apply_gate(z1.y, is_sigmoid);

    __nv_bfloat16* out_row = out_ptr + row_base;
    if ((reinterpret_cast<std::uintptr_t>(out_row) & 3u) == 0u) {
        auto* out2  = reinterpret_cast<__nv_bfloat162*>(out_row);
        out2[pair0] = __floats2bfloat162_rn(o0x, o0y);
        out2[pair1] = __floats2bfloat162_rn(o1x, o1y);
    } else {
        out_row[pair0 * 2]     = __float2bfloat16_rn(o0x);
        out_row[pair0 * 2 + 1] = __float2bfloat16_rn(o0y);
        out_row[pair1 * 2]     = __float2bfloat16_rn(o1x);
        out_row[pair1 * 2 + 1] = __float2bfloat16_rn(o1y);
    }
}

template <int WidthMax>
struct alignas(16) MidChainClusterSmem {
    __nv_bfloat16 q[WidthMax][kStateDim];
    __nv_bfloat16 k[WidthMax][kStateDim];
    __nv_bfloat16 v[WidthMax][kStateDim];
    __nv_bfloat16 o_local[WidthMax][kMidClusterDvPerCta];
    float g[WidthMax];
    float beta[WidthMax];
    float cta_sq[WidthMax];
};

template <int WidthMax>
struct alignas(16) MidChainSmem {
    __nv_bfloat16 q[WidthMax][kStateDim];
    __nv_bfloat16 k[WidthMax][kStateDim];
    __nv_bfloat16 v[WidthMax][kStateDim];
    __nv_bfloat16 o[WidthMax][kStateDim];
    float g[WidthMax];
    float beta[WidthMax];
};

// One CTA per `(h_v, batch)` pair (`grid = dim3(H_v, batch)`).
// Used directly for Record (`conv_states` read-only) and disjoint InPlace, and
// with `NeedsGridSync = true` (cooperative grid barrier overlapping S_in load)
// for aliased InPlace and small-B Snapshot where `H_v` CTAs share `q/k conv_states`.
template <MidChainMode Mode, bool NormalizeQK, int WidthMax, bool NeedsGridSync>
__global__ void __launch_bounds__(kMidThreads, 2)
    mid_chain_head_kernel(MidChainAccess<Mode> access) {
    if constexpr (!NeedsGridSync) { pdl::wait_for_dependencies(); }

    __shared__ MidChainSmem<WidthMax> smem;

    const int lane                = threadIdx.x;
    const int warp_id             = threadIdx.y;
    const int h_v                 = static_cast<int>(blockIdx.x);
    const std::int32_t b          = static_cast<std::int32_t>(blockIdx.y);
    const int h_qk                = access.heads.qk_head(h_v);
    const int group_sz            = access.heads.group_size();
    const bool is_qk_leader       = (h_v == h_qk * group_sz);
    const int dv_base             = warp_id * kMidDvPerWarp;
    const int dqk_base            = lane * kMidQkPerLane;
    const std::int64_t key_dim    = static_cast<std::int64_t>(access.heads.H_qk) * kStateDim;
    const std::int64_t channels   = 2LL * key_dim + static_cast<std::int64_t>(access.heads.H_v) * kStateDim;
    const std::int32_t width      = access.width;
    const std::int32_t init_slot  = Mode == MidChainMode::InPlace ? 0 : access.initial_slots[b];
    const std::int32_t snap_slot  = Mode == MidChainMode::Snapshot ? access.snapshot_slots[b] : 0;

    std::int32_t active = access.valid_columns == nullptr ? width : access.valid_columns[b];
    active              = active < 0 ? 0 : (active > width ? width : active);

    const __nv_bfloat16* conv_in_slot =
        access.conv_state_in + static_cast<std::int64_t>(init_slot) * access.conv_slot_stride;
    __nv_bfloat16* conv_out_base =
        Mode == MidChainMode::InPlace ? access.conv_state_out : access.conv_state_out;

    float s_tile[kMidDvPerWarp][kMidQkPerLane];
    if constexpr (NeedsGridSync) {
        const GdnStateStorage* ssm_in_base =
            access.ssm_state_in +
            static_cast<std::int64_t>(init_slot) * access.ssm_slot_stride +
            static_cast<std::int64_t>(h_v) * kStateDim * kStateDim;
        load_ssm_tile(ssm_in_base, s_tile, dv_base, dqk_base);
    }

    Bf16x4Pack conv_hist[3];
    constexpr bool kStoreStateInLoop = (Mode == MidChainMode::InPlace && !NeedsGridSync);
    constexpr bool kStoreSnapPerTok  = (Mode == MidChainMode::Snapshot && !NeedsGridSync);
    constexpr bool kWriteRec         = (Mode == MidChainMode::Record);

    if (warp_id == 0) {
        const std::int64_t q_ch0 = static_cast<std::int64_t>(h_qk) * kStateDim;
        conv_silu_128_warp<NormalizeQK, false, kStoreSnapPerTok, kStoreStateInLoop, WidthMax>(
            access.qkv, access.conv_weight, access.conv_weight_ch_stride,
            access.conv_weight_tap_stride, conv_in_slot, conv_out_base, access.conv_slot_stride,
            snap_slot, q_ch0, channels, b, width, active, lane, smem.q, nullptr, 0, conv_hist,
            is_qk_leader);
    } else if (warp_id == 1) {
        const std::int64_t k_ch0 = key_dim + static_cast<std::int64_t>(h_qk) * kStateDim;
        __nv_bfloat16* k_rec =
            (kWriteRec && is_qk_leader)
                ? access.key_record + static_cast<std::int64_t>(h_qk) * kStateDim
                : nullptr;
        conv_silu_128_warp<NormalizeQK, kWriteRec, kStoreSnapPerTok, kStoreStateInLoop, WidthMax>(
            access.qkv, access.conv_weight, access.conv_weight_ch_stride,
            access.conv_weight_tap_stride, conv_in_slot, conv_out_base, access.conv_slot_stride,
            snap_slot, k_ch0, channels, b, width, active, lane, smem.k, k_rec, key_dim, conv_hist,
            is_qk_leader, access.key_record_row_stride);
    } else if (warp_id == 2) {
        const std::int64_t v_ch0 = 2LL * key_dim + static_cast<std::int64_t>(h_v) * kStateDim;
        const std::int64_t val_stride = static_cast<std::int64_t>(access.heads.H_v) * kStateDim;
        __nv_bfloat16* v_rec =
            kWriteRec ? access.value_record + static_cast<std::int64_t>(h_v) * kStateDim : nullptr;
        conv_silu_128_warp<false, kWriteRec, kStoreSnapPerTok, kStoreStateInLoop, WidthMax>(
            access.qkv, access.conv_weight, access.conv_weight_ch_stride,
            access.conv_weight_tap_stride, conv_in_slot, conv_out_base, access.conv_slot_stride,
            snap_slot, v_ch0, channels, b, width, active, lane, smem.v, v_rec, val_stride,
            conv_hist, true, access.value_record_row_stride);
    } else if (warp_id == 3) {
        if (lane < width) {
            const std::int64_t gb_off =
                (static_cast<std::int64_t>(b) * width + lane) * access.heads.H_v + h_v;
            const std::int64_t rec_gb_off =
                access.gate_record_row_stride > 0
                    ? static_cast<std::int64_t>(b) * access.gate_record_row_stride +
                          static_cast<std::int64_t>(lane) * access.heads.H_v + h_v
                    : gb_off;
            if (lane < active) {
                const float gv     = access.g[gb_off];
                const float bv     = access.beta[gb_off];
                smem.g[lane]       = gv;
                smem.beta[lane]    = bv;
                if constexpr (kWriteRec) {
                    access.gate_record[rec_gb_off] =
                        make_uint2(__float_as_uint(gv), __float_as_uint(bv));
                }
            } else {
                smem.g[lane]    = 0.0f;
                smem.beta[lane] = 0.0f;
                if constexpr (kWriteRec) { access.gate_record[rec_gb_off] = make_uint2(0u, 0u); }
            }
        }
    }

    if constexpr (NeedsGridSync) {
        // Reload initial conv history for Snapshot before grid barrier because
        // conv_silu_128_warp overwrote `conv_hist` during its loop.
        if constexpr (Mode == MidChainMode::Snapshot) {
            if (warp_id == 0 && is_qk_leader) {
                load_conv_history_4(conv_in_slot, static_cast<std::int64_t>(h_qk) * kStateDim + lane * 4,
                                    channels, conv_hist);
            } else if (warp_id == 1 && is_qk_leader) {
                load_conv_history_4(
                    conv_in_slot, key_dim + static_cast<std::int64_t>(h_qk) * kStateDim + lane * 4,
                    channels, conv_hist);
            } else if (warp_id == 2) {
                load_conv_history_4(
                    conv_in_slot,
                    2LL * key_dim + static_cast<std::int64_t>(h_v) * kStateDim + lane * 4,
                    channels, conv_hist);
            }
        }
        cooperative_groups::this_grid().sync();

        if constexpr (Mode == MidChainMode::InPlace) {
            if (warp_id == 0 && is_qk_leader) {
                store_conv_history_4(conv_out_base,
                                     static_cast<std::int64_t>(h_qk) * kStateDim + lane * 4,
                                     channels, conv_hist[0], conv_hist[1], conv_hist[2]);
            } else if (warp_id == 1 && is_qk_leader) {
                store_conv_history_4(
                    conv_out_base, key_dim + static_cast<std::int64_t>(h_qk) * kStateDim + lane * 4,
                    channels, conv_hist[0], conv_hist[1], conv_hist[2]);
            } else if (warp_id == 2) {
                store_conv_history_4(
                    conv_out_base,
                    2LL * key_dim + static_cast<std::int64_t>(h_v) * kStateDim + lane * 4,
                    channels, conv_hist[0], conv_hist[1], conv_hist[2]);
            }
        } else if constexpr (Mode == MidChainMode::Snapshot) {
            if (warp_id == 0 && is_qk_leader) {
                publish_deferred_conv_snapshot<WidthMax>(
                    access.qkv, conv_out_base, access.conv_slot_stride, snap_slot,
                    static_cast<std::int64_t>(h_qk) * kStateDim, channels, b, width, active, lane,
                    conv_hist);
            } else if (warp_id == 1 && is_qk_leader) {
                publish_deferred_conv_snapshot<WidthMax>(
                    access.qkv, conv_out_base, access.conv_slot_stride, snap_slot,
                    key_dim + static_cast<std::int64_t>(h_qk) * kStateDim, channels, b, width,
                    active, lane, conv_hist);
            } else if (warp_id == 2) {
                publish_deferred_conv_snapshot<WidthMax>(
                    access.qkv, conv_out_base, access.conv_slot_stride, snap_slot,
                    2LL * key_dim + static_cast<std::int64_t>(h_v) * kStateDim, channels, b, width,
                    active, lane, conv_hist);
            }
        }
    }

    __syncthreads();

    if constexpr (!NeedsGridSync) {
        const GdnStateStorage* ssm_in_base =
            access.ssm_state_in +
            static_cast<std::int64_t>(init_slot) * access.ssm_slot_stride +
            static_cast<std::int64_t>(h_v) * kStateDim * kStateDim;
        load_ssm_tile(ssm_in_base, s_tile, dv_base, dqk_base);
    }

    if constexpr (Mode == MidChainMode::Record) {
        fold_pending_16warps<NormalizeQK>(access, init_slot, h_qk, h_v, warp_id, lane, dv_base,
                                          dqk_base, s_tile);
    }

    GdnStateStorage* ssm_write_base = nullptr;
    if constexpr (Mode == MidChainMode::InPlace) {
        ssm_write_base =
            access.ssm_state_out + static_cast<std::int64_t>(h_v) * kStateDim * kStateDim;
    } else if constexpr (Mode == MidChainMode::Snapshot) {
        ssm_write_base = access.ssm_state_out;
    }

    gdn_recurrence_smem<Mode, WidthMax>(
        smem.q, smem.k, smem.v, smem.g, smem.beta, smem.o, s_tile, ssm_write_base,
        access.ssm_slot_stride, snap_slot, h_v, width, active, access.scale, lane, dv_base,
        dv_base, dqk_base);

    __syncthreads();

    gated_rmsnorm_warps<WidthMax>(smem.o, access.norm_weight, access.z, access.out, h_v,
                                  access.heads.H_v, b, width, active, access.rms_eps,
                                  access.is_sigmoid, warp_id, lane);

    if constexpr (!NeedsGridSync) { pdl::trigger_dependents(); }
}

// Grouped non-cooperative kernel: one CTA per `(h_qk, batch)` loops over the
// `G = H_v / H_qk` value heads sharing `h_qk`. Because `conv_states` for `q[h_qk]`
// and `k[h_qk]` belong exclusively to this CTA, aliased `InPlace` and large-`B`
// `Snapshot` (including `initial == snapshot`) run with zero grid barriers.
template <MidChainMode Mode, bool NormalizeQK, int WidthMax>
__global__ void __launch_bounds__(kMidThreads, 2)
    mid_chain_grouped_kernel(MidChainAccess<Mode> access) {
    static_assert(Mode == MidChainMode::InPlace || Mode == MidChainMode::Snapshot);
    pdl::wait_for_dependencies();

    __shared__ MidChainSmem<WidthMax> smem;

    const int lane                = threadIdx.x;
    const int warp_id             = threadIdx.y;
    const int h_qk                = static_cast<int>(blockIdx.x);
    const std::int32_t b          = static_cast<std::int32_t>(blockIdx.y);
    const int group_sz            = access.heads.group_size();
    const int dv_base             = warp_id * kMidDvPerWarp;
    const int dqk_base            = lane * kMidQkPerLane;
    const std::int64_t key_dim    = static_cast<std::int64_t>(access.heads.H_qk) * kStateDim;
    const std::int64_t channels   = 2LL * key_dim + static_cast<std::int64_t>(access.heads.H_v) * kStateDim;
    const std::int32_t width      = access.width;
    const std::int32_t init_slot  = Mode == MidChainMode::InPlace ? 0 : access.initial_slots[b];
    const std::int32_t snap_slot  = Mode == MidChainMode::Snapshot ? access.snapshot_slots[b] : 0;

    std::int32_t active = access.valid_columns == nullptr ? width : access.valid_columns[b];
    active              = active < 0 ? 0 : (active > width ? width : active);

    const __nv_bfloat16* conv_in_slot =
        access.conv_state_in + static_cast<std::int64_t>(init_slot) * access.conv_slot_stride;
    __nv_bfloat16* conv_out_base = access.conv_state_out;

    Bf16x4Pack qk_hist[3];
    if (warp_id == 0) {
        const std::int64_t q_ch0 = static_cast<std::int64_t>(h_qk) * kStateDim;
        conv_silu_128_warp<NormalizeQK, false, Mode == MidChainMode::Snapshot,
                           Mode == MidChainMode::InPlace, WidthMax>(
            access.qkv, access.conv_weight, access.conv_weight_ch_stride,
            access.conv_weight_tap_stride, conv_in_slot, conv_out_base, access.conv_slot_stride,
            snap_slot, q_ch0, channels, b, width, active, lane, smem.q, nullptr, 0, qk_hist, true);
    } else if (warp_id == 1) {
        const std::int64_t k_ch0 = key_dim + static_cast<std::int64_t>(h_qk) * kStateDim;
        conv_silu_128_warp<NormalizeQK, false, Mode == MidChainMode::Snapshot,
                           Mode == MidChainMode::InPlace, WidthMax>(
            access.qkv, access.conv_weight, access.conv_weight_ch_stride,
            access.conv_weight_tap_stride, conv_in_slot, conv_out_base, access.conv_slot_stride,
            snap_slot, k_ch0, channels, b, width, active, lane, smem.k, nullptr, 0, qk_hist, true);
    }

    __syncthreads();

    for (int g = 0; g < group_sz; ++g) {
        const int h_v = h_qk * group_sz + g;

        Bf16x4Pack v_hist[3];
        if (warp_id == 2) {
            const std::int64_t v_ch0 =
                2LL * key_dim + static_cast<std::int64_t>(h_v) * kStateDim;
            conv_silu_128_warp<false, false, Mode == MidChainMode::Snapshot,
                               Mode == MidChainMode::InPlace, WidthMax>(
                access.qkv, access.conv_weight, access.conv_weight_ch_stride,
                access.conv_weight_tap_stride, conv_in_slot, conv_out_base,
                access.conv_slot_stride, snap_slot, v_ch0, channels, b, width, active, lane,
                smem.v, nullptr, 0, v_hist, true);
        } else if (warp_id == 3) {
            if (lane < width) {
                const std::int64_t gb_off =
                    (static_cast<std::int64_t>(b) * width + lane) * access.heads.H_v + h_v;
                if (lane < active) {
                    smem.g[lane]    = access.g[gb_off];
                    smem.beta[lane] = access.beta[gb_off];
                } else {
                    smem.g[lane]    = 0.0f;
                    smem.beta[lane] = 0.0f;
                }
            }
        }

        float s_tile[kMidDvPerWarp][kMidQkPerLane];
        const GdnStateStorage* ssm_in_base =
            access.ssm_state_in +
            static_cast<std::int64_t>(init_slot) * access.ssm_slot_stride +
            static_cast<std::int64_t>(h_v) * kStateDim * kStateDim;
        load_ssm_tile(ssm_in_base, s_tile, dv_base, dqk_base);

        __syncthreads();

        GdnStateStorage* ssm_write_base =
            Mode == MidChainMode::InPlace
                ? (access.ssm_state_out + static_cast<std::int64_t>(h_v) * kStateDim * kStateDim)
                : access.ssm_state_out;

        gdn_recurrence_smem<Mode, WidthMax>(
            smem.q, smem.k, smem.v, smem.g, smem.beta, smem.o, s_tile, ssm_write_base,
            access.ssm_slot_stride, snap_slot, h_v, width, active, access.scale, lane, dv_base,
            dv_base, dqk_base);

        __syncthreads();

        gated_rmsnorm_warps<WidthMax>(smem.o, access.norm_weight, access.z, access.out, h_v,
                                      access.heads.H_v, b, width, active, access.rms_eps,
                                      access.is_sigmoid, warp_id, lane);

        if (g + 1 < group_sz) { __syncthreads(); }
    }

    pdl::trigger_dependents();
}

// SM90+/SM120 4-CTA cluster kernel: 4 CTAs of 128 threads (4 warps) stripe each value head
// across DV=32 rows (`4 * H_v` CTAs saturate all 170 SMs even at batch=1), summing RMSNorm
// squares over DSMEM via `mapa.shared::cluster` + `ld.shared::cluster`.
template <MidChainMode Mode, bool NormalizeQK, int WidthMax, bool NeedsGridSync>
__global__ void __launch_bounds__(kMidClusterThreads, 4)
    mid_chain_cluster_kernel(MidChainAccess<Mode> access) {
    if constexpr (!NeedsGridSync) { pdl::wait_for_dependencies(); }

    __shared__ MidChainClusterSmem<WidthMax> smem;

    const int lane                = threadIdx.x;
    const int warp_id             = threadIdx.y;
    const int rank                = static_cast<int>(blockIdx.x) & (kMidClusterStripes - 1);
    const int h_v                 = static_cast<int>(blockIdx.x) >> 2;
    const std::int32_t b          = static_cast<std::int32_t>(blockIdx.y);
    const int h_qk                = access.heads.qk_head(h_v);
    const int group_sz            = access.heads.group_size();
    const bool is_qk_leader       = (h_v == h_qk * group_sz);
    const bool is_rank0           = (rank == 0);
    const int out_dv_base         = warp_id * kMidDvPerWarp;
    const int dv_base             = rank * kMidClusterDvPerCta + out_dv_base;
    const int dqk_base            = lane * kMidQkPerLane;
    const std::int64_t key_dim    = static_cast<std::int64_t>(access.heads.H_qk) * kStateDim;
    const std::int64_t channels   = 2LL * key_dim + static_cast<std::int64_t>(access.heads.H_v) * kStateDim;
    const std::int32_t width      = access.width;
    const std::int32_t init_slot  = Mode == MidChainMode::InPlace ? 0 : access.initial_slots[b];
    const std::int32_t snap_slot  = Mode == MidChainMode::Snapshot ? access.snapshot_slots[b] : 0;

    std::int32_t active = access.valid_columns == nullptr ? width : access.valid_columns[b];
    active              = active < 0 ? 0 : (active > width ? width : active);

    const __nv_bfloat16* conv_in_slot =
        access.conv_state_in + static_cast<std::int64_t>(init_slot) * access.conv_slot_stride;
    __nv_bfloat16* conv_out_base = access.conv_state_out;

    float s_tile[kMidDvPerWarp][kMidQkPerLane];
    if constexpr (NeedsGridSync) {
        const GdnStateStorage* ssm_in_base =
            access.ssm_state_in +
            static_cast<std::int64_t>(init_slot) * access.ssm_slot_stride +
            static_cast<std::int64_t>(h_v) * kStateDim * kStateDim;
        load_ssm_tile(ssm_in_base, s_tile, dv_base, dqk_base);
    }

    Bf16x4Pack conv_hist[3];
    constexpr bool kStoreStateInLoop = (Mode == MidChainMode::InPlace && !NeedsGridSync);
    constexpr bool kStoreSnapPerTok  = (Mode == MidChainMode::Snapshot && !NeedsGridSync);
    constexpr bool kWriteRec         = (Mode == MidChainMode::Record);

    if (warp_id == 0) {
        const std::int64_t q_ch0 = static_cast<std::int64_t>(h_qk) * kStateDim;
        conv_silu_128_warp<NormalizeQK, false, kStoreSnapPerTok, kStoreStateInLoop, WidthMax>(
            access.qkv, access.conv_weight, access.conv_weight_ch_stride,
            access.conv_weight_tap_stride, conv_in_slot, conv_out_base, access.conv_slot_stride,
            snap_slot, q_ch0, channels, b, width, active, lane, smem.q, nullptr, 0, conv_hist,
            is_qk_leader && is_rank0);
    } else if (warp_id == 1) {
        const std::int64_t k_ch0 = key_dim + static_cast<std::int64_t>(h_qk) * kStateDim;
        __nv_bfloat16* k_rec =
            (kWriteRec && is_qk_leader && is_rank0)
                ? access.key_record + static_cast<std::int64_t>(h_qk) * kStateDim
                : nullptr;
        conv_silu_128_warp<NormalizeQK, kWriteRec, kStoreSnapPerTok, kStoreStateInLoop, WidthMax>(
            access.qkv, access.conv_weight, access.conv_weight_ch_stride,
            access.conv_weight_tap_stride, conv_in_slot, conv_out_base, access.conv_slot_stride,
            snap_slot, k_ch0, channels, b, width, active, lane, smem.k, k_rec, key_dim, conv_hist,
            is_qk_leader && is_rank0, access.key_record_row_stride);
    } else if (warp_id == 2) {
        const std::int64_t v_ch0 = 2LL * key_dim + static_cast<std::int64_t>(h_v) * kStateDim;
        const std::int64_t val_stride = static_cast<std::int64_t>(access.heads.H_v) * kStateDim;
        __nv_bfloat16* v_rec =
            (kWriteRec && is_rank0)
                ? access.value_record + static_cast<std::int64_t>(h_v) * kStateDim
                : nullptr;
        conv_silu_128_warp<false, kWriteRec, kStoreSnapPerTok, kStoreStateInLoop, WidthMax>(
            access.qkv, access.conv_weight, access.conv_weight_ch_stride,
            access.conv_weight_tap_stride, conv_in_slot, conv_out_base, access.conv_slot_stride,
            snap_slot, v_ch0, channels, b, width, active, lane, smem.v, v_rec, val_stride,
            conv_hist, is_rank0, access.value_record_row_stride);
    } else if (warp_id == 3) {
        if (lane < width) {
            const std::int64_t gb_off =
                (static_cast<std::int64_t>(b) * width + lane) * access.heads.H_v + h_v;
            const std::int64_t rec_gb_off =
                access.gate_record_row_stride > 0
                    ? static_cast<std::int64_t>(b) * access.gate_record_row_stride +
                          static_cast<std::int64_t>(lane) * access.heads.H_v + h_v
                    : gb_off;
            if (lane < active) {
                const float gv  = access.g[gb_off];
                const float bv  = access.beta[gb_off];
                smem.g[lane]    = gv;
                smem.beta[lane] = bv;
                if constexpr (kWriteRec) {
                    if (is_rank0) {
                        access.gate_record[rec_gb_off] =
                            make_uint2(__float_as_uint(gv), __float_as_uint(bv));
                    }
                }
            } else {
                smem.g[lane]    = 0.0f;
                smem.beta[lane] = 0.0f;
                if constexpr (kWriteRec) {
                    if (is_rank0) { access.gate_record[rec_gb_off] = make_uint2(0u, 0u); }
                }
            }
        }
    }

    if constexpr (NeedsGridSync) {
        if constexpr (Mode == MidChainMode::Snapshot) {
            if (is_rank0) {
                if (warp_id == 0 && is_qk_leader) {
                    load_conv_history_4(
                        conv_in_slot, static_cast<std::int64_t>(h_qk) * kStateDim + lane * 4,
                        channels, conv_hist);
                } else if (warp_id == 1 && is_qk_leader) {
                    load_conv_history_4(
                        conv_in_slot,
                        key_dim + static_cast<std::int64_t>(h_qk) * kStateDim + lane * 4, channels,
                        conv_hist);
                } else if (warp_id == 2) {
                    load_conv_history_4(
                        conv_in_slot,
                        2LL * key_dim + static_cast<std::int64_t>(h_v) * kStateDim + lane * 4,
                        channels, conv_hist);
                }
            }
        }
        cooperative_groups::this_grid().sync();

        if (is_rank0) {
            if constexpr (Mode == MidChainMode::InPlace) {
                if (warp_id == 0 && is_qk_leader) {
                    store_conv_history_4(conv_out_base,
                                         static_cast<std::int64_t>(h_qk) * kStateDim + lane * 4,
                                         channels, conv_hist[0], conv_hist[1], conv_hist[2]);
                } else if (warp_id == 1 && is_qk_leader) {
                    store_conv_history_4(
                        conv_out_base,
                        key_dim + static_cast<std::int64_t>(h_qk) * kStateDim + lane * 4, channels,
                        conv_hist[0], conv_hist[1], conv_hist[2]);
                } else if (warp_id == 2) {
                    store_conv_history_4(
                        conv_out_base,
                        2LL * key_dim + static_cast<std::int64_t>(h_v) * kStateDim + lane * 4,
                        channels, conv_hist[0], conv_hist[1], conv_hist[2]);
                }
            } else if constexpr (Mode == MidChainMode::Snapshot) {
                if (warp_id == 0 && is_qk_leader) {
                    publish_deferred_conv_snapshot<WidthMax>(
                        access.qkv, conv_out_base, access.conv_slot_stride, snap_slot,
                        static_cast<std::int64_t>(h_qk) * kStateDim, channels, b, width, active,
                        lane, conv_hist);
                } else if (warp_id == 1 && is_qk_leader) {
                    publish_deferred_conv_snapshot<WidthMax>(
                        access.qkv, conv_out_base, access.conv_slot_stride, snap_slot,
                        key_dim + static_cast<std::int64_t>(h_qk) * kStateDim, channels, b, width,
                        active, lane, conv_hist);
                } else if (warp_id == 2) {
                    publish_deferred_conv_snapshot<WidthMax>(
                        access.qkv, conv_out_base, access.conv_slot_stride, snap_slot,
                        2LL * key_dim + static_cast<std::int64_t>(h_v) * kStateDim, channels, b,
                        width, active, lane, conv_hist);
                }
            }
        }
    }

    __syncthreads();

    if constexpr (!NeedsGridSync) {
        const GdnStateStorage* ssm_in_base =
            access.ssm_state_in +
            static_cast<std::int64_t>(init_slot) * access.ssm_slot_stride +
            static_cast<std::int64_t>(h_v) * kStateDim * kStateDim;
        load_ssm_tile(ssm_in_base, s_tile, dv_base, dqk_base);
    }

    if constexpr (Mode == MidChainMode::Record) {
        fold_pending_16warps<NormalizeQK>(access, init_slot, h_qk, h_v, warp_id, lane, dv_base,
                                          dqk_base, s_tile);
    }

    GdnStateStorage* ssm_write_base = nullptr;
    if constexpr (Mode == MidChainMode::InPlace) {
        ssm_write_base =
            access.ssm_state_out + static_cast<std::int64_t>(h_v) * kStateDim * kStateDim;
    } else if constexpr (Mode == MidChainMode::Snapshot) {
        ssm_write_base = access.ssm_state_out;
    }

    gdn_recurrence_smem<Mode, WidthMax, kMidClusterDvPerCta>(
        smem.q, smem.k, smem.v, smem.g, smem.beta, smem.o_local, s_tile, ssm_write_base,
        access.ssm_slot_stride, snap_slot, h_v, width, active, access.scale, lane, dv_base,
        out_dv_base, dqk_base);

    __syncthreads();

    for (int t = warp_id; t < active; t += kMidClusterWarps) {
        const float ov = __bfloat162float(smem.o_local[t][lane]);
        const float sq = warp_reduce_sum(ov * ov);
        if (lane == 0) { smem.cta_sq[t] = sq; }
    }
    __syncthreads();
    mid_cluster_arrive();
    mid_cluster_wait();

    for (int t = warp_id; t < width; t += kMidClusterWarps) {
        const std::int64_t col      = static_cast<std::int64_t>(b) * width + t;
        const std::int64_t row_base = (col * access.heads.H_v + h_v) * kStateDim;
        const int d                 = rank * kMidClusterDvPerCta + lane;
        if (t >= active) {
            access.out[row_base + d] = __float2bfloat16_rn(0.0f);
        } else {
            float inv = 0.0f;
            if (lane == 0) {
                float sum_sq = 0.0f;
#pragma unroll
                for (unsigned r = 0; r < kMidClusterStripes; ++r) {
                    sum_sq += mid_cluster_load_f32(mid_cluster_map_smem(&smem.cta_sq[t], r));
                }
                inv = rsqrtf(sum_sq / static_cast<float>(kStateDim) + access.rms_eps);
            }
            inv            = __shfl_sync(kFullWarpMask, inv, 0);
            const float ov = __bfloat162float(smem.o_local[t][lane]);
            const float nw = __bfloat162float(access.norm_weight[d]);
            const float zv = __bfloat162float(access.z[row_base + d]);
            access.out[row_base + d] =
                __float2bfloat16_rn(ov * inv * nw * mid_apply_gate(zv, access.is_sigmoid));
        }
    }
    mid_cluster_arrive();
    mid_cluster_wait();

    if constexpr (!NeedsGridSync) { pdl::trigger_dependents(); }
}

// ============================================================================
// Tree-aware GDN mid-chain kernels (`W <= 16`, `tree_parents != nullptr`).
// All branch-root recurrent state snapshots reside purely in dynamic SMEM (zero HBM spill).
// ============================================================================

inline constexpr int kMidTreeMaxWidth  = 16;
inline constexpr int kMidTreePoolSlices = 8; // 8 * 16 * 128 floats = 64 KiB

struct alignas(16) MidChainTreeSchedule {
    std::int8_t parents[kMidTreeMaxWidth];
    std::int8_t save_slot[kMidTreeMaxWidth];
    std::int8_t load_slot[kMidTreeMaxWidth];
    std::int8_t final_leaf;
    std::int8_t peak_slots;
    std::int8_t num_passes;
};

template <int WidthMax>
constexpr int mid_chain_head_tree_smem_bytes() {
    constexpr std::size_t kHead =
        ((sizeof(MidChainSmem<WidthMax>) + sizeof(MidChainTreeSchedule) + 15U) / 16U) * 16U;
    return static_cast<int>(kHead + static_cast<std::size_t>(kMidTreePoolSlices) * 16U *
                                        kStateDim * sizeof(float));
}

template <int WidthMax>
constexpr int mid_chain_cluster_tree_smem_bytes() {
    constexpr std::size_t kHead =
        ((sizeof(MidChainClusterSmem<WidthMax>) + sizeof(MidChainTreeSchedule) + 15U) / 16U) *
        16U;
    return static_cast<int>(kHead + static_cast<std::size_t>(kMidTreePoolSlices) * 16U *
                                        kStateDim * sizeof(float));
}

__device__ __forceinline__ void compute_mid_tree_schedule(
    const std::int8_t* __restrict__ tree_parents, std::int64_t row_stride, std::int32_t b,
    std::int32_t active, std::int32_t leaf_override, bool is_inplace, bool is_cluster,
    MidChainTreeSchedule& sched) {
    const std::int8_t* src = tree_parents + static_cast<std::int64_t>(b) * row_stride;
    std::int8_t last_child[kMidTreeMaxWidth];
    bool needs_save[kMidTreeMaxWidth];
    for (int t = 0; t < kMidTreeMaxWidth; ++t) {
        sched.parents[t]   = -1;
        sched.save_slot[t] = -1;
        sched.load_slot[t] = -1;
        last_child[t]      = -1;
        needs_save[t]      = false;
    }
    const int eff_active = active < 0 ? 0 : (active > kMidTreeMaxWidth ? kMidTreeMaxWidth : active);
    for (int t = 0; t < eff_active; ++t) {
        int p = static_cast<int>(src[t]);
        if (t == 0 || p < 0 || p >= t) { p = t == 0 ? -1 : t - 1; }
        sched.parents[t] = static_cast<std::int8_t>(p);
        if (p >= 0) {
            last_child[p] = static_cast<std::int8_t>(t);
            if (p != t - 1) { needs_save[p] = true; }
        }
    }
    int leaf = eff_active > 0 ? eff_active - 1 : 0;
    if (is_inplace && leaf_override >= 0 && leaf_override < eff_active) {
        leaf = leaf_override;
        if (leaf < eff_active - 1) { needs_save[leaf] = true; }
    }
    sched.final_leaf = static_cast<std::int8_t>(leaf);

    unsigned int free_mask = 0xFFFFFFFFu;
    int peak               = 0;
    for (int t = 0; t < eff_active; ++t) {
        const int p = static_cast<int>(sched.parents[t]);
        if (t > 0 && p != t - 1) {
            const int lslot    = static_cast<int>(sched.save_slot[p]);
            sched.load_slot[t] = static_cast<std::int8_t>(lslot);
            if (t == static_cast<int>(last_child[p]) && !(is_inplace && p == leaf && leaf < eff_active - 1)) {
                free_mask |= (1u << lslot);
            }
        }
        if (needs_save[t]) {
            const int bit = __ffs(static_cast<int>(free_mask)) - 1;
            free_mask &= ~(1u << bit);
            sched.save_slot[t] = static_cast<std::int8_t>(bit);
            if (bit + 1 > peak) { peak = bit + 1; }
        }
    }
    sched.peak_slots = static_cast<std::int8_t>(peak);
    if (is_cluster) {
        sched.num_passes = (peak <= 4) ? 1 : 2;
    } else {
        if (peak <= 1) {
            sched.num_passes = 1;
        } else if (peak <= 2) {
            sched.num_passes = 2;
        } else if (peak <= 4) {
            sched.num_passes = 4;
        } else {
            sched.num_passes = 8;
        }
    }
}

__device__ __forceinline__ void resolve_conv_taps_3hop(
    const __nv_bfloat16* __restrict__ qkv, std::int64_t row_off, std::int64_t channels,
    std::int32_t b, std::int32_t width, const Bf16x4Pack (&init_s)[3],
    const std::int8_t (&parents)[kMidTreeMaxWidth], int t, Bf16x4Pack& out_p0, Bf16x4Pack& out_p1,
    Bf16x4Pack& out_p2, Bf16x4Pack& out_p3) {
    const int tap3 = t;
    const int tap2 = tap3 >= 0 ? static_cast<int>(parents[tap3]) : -1;
    const int tap1 = tap2 >= 0 ? static_cast<int>(parents[tap2]) : -1;
    const int tap0 = tap1 >= 0 ? static_cast<int>(parents[tap1]) : -1;
    const auto load_qkv_col = [&](int col_t) {
        const std::int64_t col = static_cast<std::int64_t>(b) * width + col_t;
        return load_bf16x4_safe(qkv + col * channels + row_off);
    };
    out_p3 = load_qkv_col(tap3);
    out_p2 = (tap2 >= 0) ? load_qkv_col(tap2) : init_s[2];
    out_p1 = (tap1 >= 0) ? load_qkv_col(tap1) : ((tap2 >= 0) ? init_s[2] : init_s[1]);
    out_p0 = (tap0 >= 0) ? load_qkv_col(tap0)
                         : ((tap1 >= 0) ? init_s[2] : ((tap2 >= 0) ? init_s[1] : init_s[0]));
}

template <bool Normalize, bool WriteRecord, bool WriteStatePerToken, bool StoreFinalState,
          int WidthMax>
__device__ __forceinline__ void
conv_silu_tree_128_warp(const __nv_bfloat16* __restrict__ qkv,
                        const __nv_bfloat16* __restrict__ conv_weight, std::int64_t ch_stride,
                        std::int64_t tap_stride,
                        const __nv_bfloat16* __restrict__ conv_state_in_slot,
                        __nv_bfloat16* __restrict__ conv_state_out_base,
                        std::int64_t conv_slot_stride, std::int32_t snap_slot, std::int64_t ch0,
                        std::int64_t channels, std::int32_t batch, std::int32_t width,
                        std::int32_t active, int lane,
                        __nv_bfloat16 (&smem_out)[WidthMax][kStateDim],
                        __nv_bfloat16* __restrict__ rec_base, std::int64_t rec_col_stride,
                        Bf16x4Pack (&s_hist)[3], bool write_state,
                        const MidChainTreeSchedule& sched, std::int64_t rec_row_stride = 0) {
    const int d_base           = lane * 4;
    const std::int64_t row_off = ch0 + d_base;

    Bf16x4Pack w_pack[4];
    load_conv_weights_4(conv_weight, ch0, d_base, ch_stride, tap_stride, w_pack);
    s_hist[0] = load_bf16x4_safe(conv_state_in_slot + row_off);
    s_hist[1] = load_bf16x4_safe(conv_state_in_slot + channels + row_off);
    s_hist[2] = load_bf16x4_safe(conv_state_in_slot + 2LL * channels + row_off);

    float w0[4], w1[4], w2[4], w3[4];
    bf16x4_to_floats(w_pack[0], w0);
    bf16x4_to_floats(w_pack[1], w1);
    bf16x4_to_floats(w_pack[2], w2);
    bf16x4_to_floats(w_pack[3], w3);

    for (std::int32_t t = 0; t < width; ++t) {
        const std::int64_t col = static_cast<std::int64_t>(batch) * width + t;
        if (t < active) {
            Bf16x4Pack p0_pack, p1_pack, p2_pack, p3_pack;
            resolve_conv_taps_3hop(qkv, row_off, channels, batch, width, s_hist, sched.parents, t,
                                   p0_pack, p1_pack, p2_pack, p3_pack);
            float f0[4], f1[4], f2[4], fp[4];
            bf16x4_to_floats(p0_pack, f0);
            bf16x4_to_floats(p1_pack, f1);
            bf16x4_to_floats(p2_pack, f2);
            bf16x4_to_floats(p3_pack, fp);

            float out_f[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                float acc = fmaf(w0[c], f0[c], 0.0f);
                acc       = fmaf(w1[c], f1[c], acc);
                acc       = fmaf(w2[c], f2[c], acc);
                acc       = fmaf(w3[c], fp[c], acc);
                out_f[c]  = silu(acc);
            }
            const Bf16x4Pack silu_pack = floats_to_bf16x4_rn(out_f);
            const std::int64_t rec_off =
                (rec_row_stride > 0 ? static_cast<std::int64_t>(batch) * rec_row_stride +
                                          static_cast<std::int64_t>(t) * rec_col_stride
                                    : col * rec_col_stride) +
                d_base;
            if constexpr (WriteRecord) {
                if (rec_base != nullptr) { store_bf16x4_safe(rec_base + rec_off, silu_pack); }
            }
            if constexpr (Normalize) {
                bf16x4_to_floats(silu_pack, out_f);
                normalize_qk_4<true>(out_f, lane);
                store_vec(reinterpret_cast<__nv_bfloat16*>(&smem_out[t][d_base]),
                          floats_to_bf16x4_rn(out_f));
            } else {
                store_vec(reinterpret_cast<__nv_bfloat16*>(&smem_out[t][d_base]), silu_pack);
            }

            if constexpr (WriteStatePerToken) {
                if (write_state) {
                    __nv_bfloat16* dst =
                        conv_state_out_base +
                        static_cast<std::int64_t>(snap_slot + t) * conv_slot_stride;
                    store_conv_history_4(dst, row_off, channels, p1_pack, p2_pack, p3_pack);
                }
            }
        } else {
            if constexpr (WriteRecord) {
                if (rec_base != nullptr) {
                    const Bf16x4Pack zero_pack{};
                    const std::int64_t rec_off =
                        (rec_row_stride > 0 ? static_cast<std::int64_t>(batch) * rec_row_stride +
                                                  static_cast<std::int64_t>(t) * rec_col_stride
                                            : col * rec_col_stride) +
                        d_base;
                    store_bf16x4_safe(rec_base + rec_off, zero_pack);
                }
            }
        }
    }

    if constexpr (StoreFinalState) {
        if (active > 0) {
            Bf16x4Pack p0_pack, h0_pack, h1_pack, h2_pack;
            resolve_conv_taps_3hop(qkv, row_off, channels, batch, width, s_hist, sched.parents,
                                   static_cast<int>(sched.final_leaf), p0_pack, h0_pack, h1_pack,
                                   h2_pack);
            if (write_state) {
                store_conv_history_4(conv_state_out_base, row_off, channels, h0_pack, h1_pack,
                                     h2_pack);
            } else {
                s_hist[0] = h0_pack;
                s_hist[1] = h1_pack;
                s_hist[2] = h2_pack;
            }
        } else if (write_state) {
            store_conv_history_4(conv_state_out_base, row_off, channels, s_hist[0], s_hist[1],
                                 s_hist[2]);
        }
    }
}

__device__ __forceinline__ void publish_deferred_tree_conv_snapshot(
    const __nv_bfloat16* __restrict__ qkv, __nv_bfloat16* __restrict__ conv_states_out,
    std::int64_t conv_slot_stride, std::int32_t snap_slot, std::int64_t ch0, std::int64_t channels,
    std::int32_t batch, std::int32_t width, std::int32_t active, int lane,
    const Bf16x4Pack (&init_s)[3], const MidChainTreeSchedule& sched) {
    const int d_base           = lane * 4;
    const std::int64_t row_off = ch0 + d_base;
    for (std::int32_t t = 0; t < active; ++t) {
        Bf16x4Pack p0, p1, p2, p3;
        resolve_conv_taps_3hop(qkv, row_off, channels, batch, width, init_s, sched.parents, t, p0,
                               p1, p2, p3);
        __nv_bfloat16* dst =
            conv_states_out + static_cast<std::int64_t>(snap_slot + t) * conv_slot_stride;
        store_conv_history_4(dst, row_off, channels, p1, p2, p3);
    }
}

template <MidChainMode Mode, int WidthMax, int OutCols, bool IsCluster>
__device__ __forceinline__ void gdn_recurrence_tree_passes(
    const __nv_bfloat16 (&q_smem)[WidthMax][kStateDim],
    const __nv_bfloat16 (&k_smem)[WidthMax][kStateDim],
    const __nv_bfloat16 (&v_smem)[WidthMax][kStateDim], const float (&g_smem)[WidthMax],
    const float (&beta_smem)[WidthMax], __nv_bfloat16 (&o_smem)[WidthMax][OutCols],
    float (&state)[kMidDvPerWarp][kMidQkPerLane], float (*snap_pool)[16][kStateDim],
    GdnStateStorage* ssm_write_base, std::int64_t ssm_slot_stride, std::int32_t snap_slot, int h_v,
    std::int32_t width, std::int32_t active, float scale, int local_warp_id, int lane, int dv_base,
    int out_dv_base, int dqk_base, const MidChainTreeSchedule& sched) {
    float s_init[kMidDvPerWarp][kMidQkPerLane];
    if (sched.num_passes > 1) {
#pragma unroll
        for (int r = 0; r < kMidDvPerWarp; ++r) {
#pragma unroll
            for (int c = 0; c < kMidQkPerLane; ++c) { s_init[r][c] = state[r][c]; }
        }
    }

    const int n_passes        = static_cast<int>(sched.num_passes);
    const int rows_per_pass   = kMidDvPerWarp / n_passes;
    const int slices_per_slot = IsCluster ? ((n_passes == 1) ? 2 : 1)
                                          : (kMidTreePoolSlices / n_passes);

    for (int pass = 0; pass < n_passes; ++pass) {
        if (pass > 0) {
#pragma unroll
            for (int r = 0; r < kMidDvPerWarp; ++r) {
#pragma unroll
                for (int c = 0; c < kMidQkPerLane; ++c) { state[r][c] = s_init[r][c]; }
            }
        }
        const int r_beg = pass * rows_per_pass;
        const int r_end = r_beg + rows_per_pass;

        const auto store_pass_snap = [&](int slot) {
            for (int rl = 0; rl < rows_per_pass; ++rl) {
                const int flat_row = local_warp_id * rows_per_pass + rl;
                const int slice    = slot * slices_per_slot + (flat_row >> 4);
                const int srow     = flat_row & 15;
#pragma unroll
                for (int c = 0; c < kMidQkPerLane; ++c) {
                    snap_pool[slice][srow][dqk_base + c] = state[r_beg + rl][c];
                }
            }
        };
        const auto load_pass_snap = [&](int slot) {
            for (int rl = 0; rl < rows_per_pass; ++rl) {
                const int flat_row = local_warp_id * rows_per_pass + rl;
                const int slice    = slot * slices_per_slot + (flat_row >> 4);
                const int srow     = flat_row & 15;
#pragma unroll
                for (int c = 0; c < kMidQkPerLane; ++c) {
                    state[r_beg + rl][c] = snap_pool[slice][srow][dqk_base + c];
                }
            }
        };

        float saved_leaf[kMidDvPerWarp][kMidQkPerLane];
        if constexpr (Mode == MidChainMode::InPlace) {
            for (int r = r_beg; r < r_end; ++r) {
#pragma unroll
                for (int c = 0; c < kMidQkPerLane; ++c) { saved_leaf[r][c] = state[r][c]; }
            }
        }

        for (std::int32_t t = 0; t < width; ++t) {
            if (t < active) {
                const int lslot = static_cast<int>(sched.load_slot[t]);
                if (lslot >= 0) { load_pass_snap(lslot); }

                float k_val[kMidQkPerLane];
                bf16x4_to_floats(load_bf16x4(&k_smem[t][dqk_base]), k_val);
                float q_val[kMidQkPerLane];
                bf16x4_to_floats(load_bf16x4(&q_smem[t][dqk_base]), q_val);

                float v_local = 0.0f;
                if (lane >= r_beg && lane < r_end) {
                    v_local = __bfloat162float(v_smem[t][dv_base + lane]);
                }

                const float alpha = expf(g_smem[t]);
                const float bt    = beta_smem[t];
                for (int r = r_beg; r < r_end; ++r) {
                    float partial = 0.0f;
#pragma unroll
                    for (int c = 0; c < kMidQkPerLane; ++c) { partial += state[r][c] * k_val[c]; }
                    partial           = warp_sum<kMidWarpSize>(partial);
                    const float v_r   = __shfl_sync(kFullWarpMask, v_local, r, kMidWarpSize);
                    const float delta = bt * (v_r - alpha * partial);
#pragma unroll
                    for (int c = 0; c < kMidQkPerLane; ++c) {
                        state[r][c] = alpha * state[r][c] + delta * k_val[c];
                    }
                }

                float attn_val = 0.0f;
                for (int r = r_beg; r < r_end; ++r) {
                    float partial = 0.0f;
#pragma unroll
                    for (int c = 0; c < kMidQkPerLane; ++c) { partial += state[r][c] * q_val[c]; }
                    partial = warp_sum<kMidWarpSize>(partial);
                    if (lane == r) { attn_val = partial; }
                }
                if (lane >= r_beg && lane < r_end) {
                    o_smem[t][out_dv_base + lane] = __float2bfloat16_rn(attn_val * scale);
                }

                const int sslot = static_cast<int>(sched.save_slot[t]);
                if (sslot >= 0) { store_pass_snap(sslot); }

                if constexpr (Mode == MidChainMode::InPlace) {
                    if (t == static_cast<int>(sched.final_leaf)) {
                        for (int r = r_beg; r < r_end; ++r) {
#pragma unroll
                            for (int c = 0; c < kMidQkPerLane; ++c) {
                                saved_leaf[r][c] = state[r][c];
                            }
                        }
                    }
                }

                if constexpr (Mode == MidChainMode::Snapshot) {
                    GdnStateStorage* dst =
                        ssm_write_base +
                        static_cast<std::int64_t>(snap_slot + t) * ssm_slot_stride +
                        static_cast<std::int64_t>(h_v) * kStateDim * kStateDim;
                    for (int r = r_beg; r < r_end; ++r) {
                        store_vec(
                            dst + static_cast<std::int64_t>(dv_base + r) * kStateDim + dqk_base,
                            floats_to_bf16x4_rn(state[r]));
                    }
                }
            }
        }

        if constexpr (Mode == MidChainMode::InPlace) {
            for (int r = r_beg; r < r_end; ++r) {
                store_vec(ssm_write_base + static_cast<std::int64_t>(dv_base + r) * kStateDim +
                              dqk_base,
                          floats_to_bf16x4_rn(saved_leaf[r]));
            }
        }
    }
}

template <MidChainMode Mode, bool NormalizeQK, int WidthMax, bool NeedsGridSync>
__global__ void __launch_bounds__(kMidThreads, 1)
    mid_chain_head_tree_kernel(MidChainAccess<Mode> access) {
    if constexpr (!NeedsGridSync) { pdl::wait_for_dependencies(); }

    extern __shared__ __align__(16) unsigned char dyn_smem[];
    auto& smem  = *reinterpret_cast<MidChainSmem<WidthMax>*>(dyn_smem);
    constexpr std::size_t kMetaOff =
        ((sizeof(MidChainSmem<WidthMax>) + 15U) / 16U) * 16U;
    auto& sched = *reinterpret_cast<MidChainTreeSchedule*>(dyn_smem + kMetaOff);
    constexpr std::size_t kPoolOff =
        ((kMetaOff + sizeof(MidChainTreeSchedule) + 15U) / 16U) * 16U;
    auto* snap_pool = reinterpret_cast<float (*)[16][kStateDim]>(dyn_smem + kPoolOff);

    const int lane                = threadIdx.x;
    const int warp_id             = threadIdx.y;
    const int h_v                 = static_cast<int>(blockIdx.x);
    const std::int32_t b          = static_cast<std::int32_t>(blockIdx.y);
    const int h_qk                = access.heads.qk_head(h_v);
    const int group_sz            = access.heads.group_size();
    const bool is_qk_leader       = (h_v == h_qk * group_sz);
    const int dv_base             = warp_id * kMidDvPerWarp;
    const int dqk_base            = lane * kMidQkPerLane;
    const std::int64_t key_dim    = static_cast<std::int64_t>(access.heads.H_qk) * kStateDim;
    const std::int64_t channels   = 2LL * key_dim + static_cast<std::int64_t>(access.heads.H_v) * kStateDim;
    const std::int32_t width      = access.width;
    const std::int32_t init_slot  = Mode == MidChainMode::InPlace ? 0 : access.initial_slots[b];
    const std::int32_t snap_slot  = Mode == MidChainMode::Snapshot ? access.snapshot_slots[b] : 0;

    std::int32_t active = access.valid_columns == nullptr ? width : access.valid_columns[b];
    active              = active < 0 ? 0 : (active > width ? width : active);

    if (warp_id == 0 && lane == 0) {
        const std::int32_t leaf_ovr = access.winning_leaf != nullptr ? access.winning_leaf[b] : -1;
        compute_mid_tree_schedule(access.tree_parents, access.tree_parents_row_stride, b, active,
                                  leaf_ovr, Mode == MidChainMode::InPlace, false, sched);
    }
    __syncthreads();

    const __nv_bfloat16* conv_in_slot =
        access.conv_state_in + static_cast<std::int64_t>(init_slot) * access.conv_slot_stride;
    __nv_bfloat16* conv_out_base = access.conv_state_out;

    float s_tile[kMidDvPerWarp][kMidQkPerLane];
    if constexpr (NeedsGridSync) {
        const GdnStateStorage* ssm_in_base =
            access.ssm_state_in +
            static_cast<std::int64_t>(init_slot) * access.ssm_slot_stride +
            static_cast<std::int64_t>(h_v) * kStateDim * kStateDim;
        load_ssm_tile(ssm_in_base, s_tile, dv_base, dqk_base);
    }

    Bf16x4Pack conv_hist[3];
    constexpr bool kComputeFinalState = (Mode == MidChainMode::InPlace);
    constexpr bool kWriteConvNow      = !NeedsGridSync;
    constexpr bool kStoreSnapPerTok   = (Mode == MidChainMode::Snapshot && !NeedsGridSync);
    constexpr bool kWriteRec          = (Mode == MidChainMode::Record);

    if (warp_id == 0) {
        const std::int64_t q_ch0 = static_cast<std::int64_t>(h_qk) * kStateDim;
        conv_silu_tree_128_warp<NormalizeQK, false, kStoreSnapPerTok, kComputeFinalState, WidthMax>(
            access.qkv, access.conv_weight, access.conv_weight_ch_stride,
            access.conv_weight_tap_stride, conv_in_slot, conv_out_base, access.conv_slot_stride,
            snap_slot, q_ch0, channels, b, width, active, lane, smem.q, nullptr, 0, conv_hist,
            kWriteConvNow && is_qk_leader, sched);
    } else if (warp_id == 1) {
        const std::int64_t k_ch0 = key_dim + static_cast<std::int64_t>(h_qk) * kStateDim;
        __nv_bfloat16* k_rec =
            (kWriteRec && is_qk_leader) ? access.key_record + static_cast<std::int64_t>(h_qk) * kStateDim
                                        : nullptr;
        conv_silu_tree_128_warp<NormalizeQK, kWriteRec, kStoreSnapPerTok, kComputeFinalState, WidthMax>(
            access.qkv, access.conv_weight, access.conv_weight_ch_stride,
            access.conv_weight_tap_stride, conv_in_slot, conv_out_base, access.conv_slot_stride,
            snap_slot, k_ch0, channels, b, width, active, lane, smem.k, k_rec, key_dim, conv_hist,
            kWriteConvNow && is_qk_leader, sched, access.key_record_row_stride);
    } else if (warp_id == 2) {
        const std::int64_t v_ch0      = 2LL * key_dim + static_cast<std::int64_t>(h_v) * kStateDim;
        const std::int64_t val_stride = static_cast<std::int64_t>(access.heads.H_v) * kStateDim;
        __nv_bfloat16* v_rec =
            kWriteRec ? access.value_record + static_cast<std::int64_t>(h_v) * kStateDim : nullptr;
        conv_silu_tree_128_warp<false, kWriteRec, kStoreSnapPerTok, kComputeFinalState, WidthMax>(
            access.qkv, access.conv_weight, access.conv_weight_ch_stride,
            access.conv_weight_tap_stride, conv_in_slot, conv_out_base, access.conv_slot_stride,
            snap_slot, v_ch0, channels, b, width, active, lane, smem.v, v_rec, val_stride,
            conv_hist, kWriteConvNow, sched, access.value_record_row_stride);
    } else if (warp_id == 3) {
        if (lane < width) {
            const std::int64_t gb_off =
                (static_cast<std::int64_t>(b) * width + lane) * access.heads.H_v + h_v;
            const std::int64_t rec_gb_off =
                access.gate_record_row_stride > 0
                    ? static_cast<std::int64_t>(b) * access.gate_record_row_stride +
                          static_cast<std::int64_t>(lane) * access.heads.H_v + h_v
                    : gb_off;
            if (lane < active) {
                const float gv  = access.g[gb_off];
                const float bv  = access.beta[gb_off];
                smem.g[lane]    = gv;
                smem.beta[lane] = bv;
                if constexpr (kWriteRec) {
                    access.gate_record[rec_gb_off] =
                        make_uint2(__float_as_uint(gv), __float_as_uint(bv));
                }
            } else {
                smem.g[lane]    = 0.0f;
                smem.beta[lane] = 0.0f;
                if constexpr (kWriteRec) { access.gate_record[rec_gb_off] = make_uint2(0u, 0u); }
            }
        }
    }

    if constexpr (NeedsGridSync) {
        if constexpr (Mode == MidChainMode::Snapshot) {
            if (warp_id == 0 && is_qk_leader) {
                load_conv_history_4(
                    conv_in_slot, static_cast<std::int64_t>(h_qk) * kStateDim + lane * 4, channels,
                    conv_hist);
            } else if (warp_id == 1 && is_qk_leader) {
                load_conv_history_4(
                    conv_in_slot, key_dim + static_cast<std::int64_t>(h_qk) * kStateDim + lane * 4,
                    channels, conv_hist);
            } else if (warp_id == 2) {
                load_conv_history_4(
                    conv_in_slot,
                    2LL * key_dim + static_cast<std::int64_t>(h_v) * kStateDim + lane * 4,
                    channels, conv_hist);
            }
        }
        cooperative_groups::this_grid().sync();

        if constexpr (Mode == MidChainMode::InPlace) {
            if (warp_id == 0 && is_qk_leader) {
                store_conv_history_4(conv_out_base,
                                     static_cast<std::int64_t>(h_qk) * kStateDim + lane * 4,
                                     channels, conv_hist[0], conv_hist[1], conv_hist[2]);
            } else if (warp_id == 1 && is_qk_leader) {
                store_conv_history_4(
                    conv_out_base, key_dim + static_cast<std::int64_t>(h_qk) * kStateDim + lane * 4,
                    channels, conv_hist[0], conv_hist[1], conv_hist[2]);
            } else if (warp_id == 2) {
                store_conv_history_4(
                    conv_out_base,
                    2LL * key_dim + static_cast<std::int64_t>(h_v) * kStateDim + lane * 4,
                    channels, conv_hist[0], conv_hist[1], conv_hist[2]);
            }
        } else if constexpr (Mode == MidChainMode::Snapshot) {
            if (warp_id == 0 && is_qk_leader) {
                publish_deferred_tree_conv_snapshot(
                    access.qkv, conv_out_base, access.conv_slot_stride, snap_slot,
                    static_cast<std::int64_t>(h_qk) * kStateDim, channels, b, width, active, lane,
                    conv_hist, sched);
            } else if (warp_id == 1 && is_qk_leader) {
                publish_deferred_tree_conv_snapshot(
                    access.qkv, conv_out_base, access.conv_slot_stride, snap_slot,
                    key_dim + static_cast<std::int64_t>(h_qk) * kStateDim, channels, b, width,
                    active, lane, conv_hist, sched);
            } else if (warp_id == 2) {
                publish_deferred_tree_conv_snapshot(
                    access.qkv, conv_out_base, access.conv_slot_stride, snap_slot,
                    2LL * key_dim + static_cast<std::int64_t>(h_v) * kStateDim, channels, b, width,
                    active, lane, conv_hist, sched);
            }
        }
    }

    __syncthreads();

    if constexpr (!NeedsGridSync) {
        const GdnStateStorage* ssm_in_base =
            access.ssm_state_in +
            static_cast<std::int64_t>(init_slot) * access.ssm_slot_stride +
            static_cast<std::int64_t>(h_v) * kStateDim * kStateDim;
        load_ssm_tile(ssm_in_base, s_tile, dv_base, dqk_base);
    }

    if constexpr (Mode == MidChainMode::Record) {
        fold_pending_16warps<NormalizeQK>(access, init_slot, h_qk, h_v, warp_id, lane, dv_base,
                                          dqk_base, s_tile);
    }

    GdnStateStorage* ssm_write_base = nullptr;
    if constexpr (Mode == MidChainMode::InPlace) {
        ssm_write_base =
            access.ssm_state_out + static_cast<std::int64_t>(h_v) * kStateDim * kStateDim;
    } else if constexpr (Mode == MidChainMode::Snapshot) {
        ssm_write_base = access.ssm_state_out;
    }

    gdn_recurrence_tree_passes<Mode, WidthMax, kStateDim, false>(
        smem.q, smem.k, smem.v, smem.g, smem.beta, smem.o, s_tile, snap_pool, ssm_write_base,
        access.ssm_slot_stride, snap_slot, h_v, width, active, access.scale, warp_id, lane,
        dv_base, dv_base, dqk_base, sched);

    __syncthreads();

    gated_rmsnorm_warps<WidthMax>(smem.o, access.norm_weight, access.z, access.out, h_v,
                                  access.heads.H_v, b, width, active, access.rms_eps,
                                  access.is_sigmoid, warp_id, lane);

    if constexpr (!NeedsGridSync) { pdl::trigger_dependents(); }
}

template <MidChainMode Mode, bool NormalizeQK, int WidthMax, bool NeedsGridSync>
__global__ void __launch_bounds__(kMidClusterThreads, 1)
    mid_chain_cluster_tree_kernel(MidChainAccess<Mode> access) {
    if constexpr (!NeedsGridSync) { pdl::wait_for_dependencies(); }

    extern __shared__ __align__(16) unsigned char dyn_smem[];
    auto& smem = *reinterpret_cast<MidChainClusterSmem<WidthMax>*>(dyn_smem);
    constexpr std::size_t kMetaOff =
        ((sizeof(MidChainClusterSmem<WidthMax>) + 15U) / 16U) * 16U;
    auto& sched = *reinterpret_cast<MidChainTreeSchedule*>(dyn_smem + kMetaOff);
    constexpr std::size_t kPoolOff =
        ((kMetaOff + sizeof(MidChainTreeSchedule) + 15U) / 16U) * 16U;
    auto* snap_pool = reinterpret_cast<float (*)[16][kStateDim]>(dyn_smem + kPoolOff);

    const int lane                = threadIdx.x;
    const int warp_id             = threadIdx.y;
    const int rank                = static_cast<int>(blockIdx.x) & (kMidClusterStripes - 1);
    const int h_v                 = static_cast<int>(blockIdx.x) >> 2;
    const std::int32_t b          = static_cast<std::int32_t>(blockIdx.y);
    const int h_qk                = access.heads.qk_head(h_v);
    const int group_sz            = access.heads.group_size();
    const bool is_qk_leader       = (h_v == h_qk * group_sz);
    const bool is_rank0           = (rank == 0);
    const int out_dv_base         = warp_id * kMidDvPerWarp;
    const int dv_base             = rank * kMidClusterDvPerCta + out_dv_base;
    const int dqk_base            = lane * kMidQkPerLane;
    const std::int64_t key_dim    = static_cast<std::int64_t>(access.heads.H_qk) * kStateDim;
    const std::int64_t channels   = 2LL * key_dim + static_cast<std::int64_t>(access.heads.H_v) * kStateDim;
    const std::int32_t width      = access.width;
    const std::int32_t init_slot  = Mode == MidChainMode::InPlace ? 0 : access.initial_slots[b];
    const std::int32_t snap_slot  = Mode == MidChainMode::Snapshot ? access.snapshot_slots[b] : 0;

    std::int32_t active = access.valid_columns == nullptr ? width : access.valid_columns[b];
    active              = active < 0 ? 0 : (active > width ? width : active);

    if (warp_id == 0 && lane == 0) {
        const std::int32_t leaf_ovr = access.winning_leaf != nullptr ? access.winning_leaf[b] : -1;
        compute_mid_tree_schedule(access.tree_parents, access.tree_parents_row_stride, b, active,
                                  leaf_ovr, Mode == MidChainMode::InPlace, true, sched);
    }
    __syncthreads();

    const __nv_bfloat16* conv_in_slot =
        access.conv_state_in + static_cast<std::int64_t>(init_slot) * access.conv_slot_stride;
    __nv_bfloat16* conv_out_base = access.conv_state_out;

    float s_tile[kMidDvPerWarp][kMidQkPerLane];
    if constexpr (NeedsGridSync) {
        const GdnStateStorage* ssm_in_base =
            access.ssm_state_in +
            static_cast<std::int64_t>(init_slot) * access.ssm_slot_stride +
            static_cast<std::int64_t>(h_v) * kStateDim * kStateDim;
        load_ssm_tile(ssm_in_base, s_tile, dv_base, dqk_base);
    }

    Bf16x4Pack conv_hist[3];
    constexpr bool kComputeFinalState = (Mode == MidChainMode::InPlace);
    constexpr bool kWriteConvNow      = !NeedsGridSync;
    constexpr bool kStoreSnapPerTok   = (Mode == MidChainMode::Snapshot && !NeedsGridSync);
    constexpr bool kWriteRec          = (Mode == MidChainMode::Record);

    if (warp_id == 0) {
        const std::int64_t q_ch0 = static_cast<std::int64_t>(h_qk) * kStateDim;
        conv_silu_tree_128_warp<NormalizeQK, false, kStoreSnapPerTok, kComputeFinalState, WidthMax>(
            access.qkv, access.conv_weight, access.conv_weight_ch_stride,
            access.conv_weight_tap_stride, conv_in_slot, conv_out_base, access.conv_slot_stride,
            snap_slot, q_ch0, channels, b, width, active, lane, smem.q, nullptr, 0, conv_hist,
            kWriteConvNow && is_qk_leader && is_rank0, sched);
    } else if (warp_id == 1) {
        const std::int64_t k_ch0 = key_dim + static_cast<std::int64_t>(h_qk) * kStateDim;
        __nv_bfloat16* k_rec =
            (kWriteRec && is_qk_leader && is_rank0)
                ? access.key_record + static_cast<std::int64_t>(h_qk) * kStateDim
                : nullptr;
        conv_silu_tree_128_warp<NormalizeQK, kWriteRec, kStoreSnapPerTok, kComputeFinalState, WidthMax>(
            access.qkv, access.conv_weight, access.conv_weight_ch_stride,
            access.conv_weight_tap_stride, conv_in_slot, conv_out_base, access.conv_slot_stride,
            snap_slot, k_ch0, channels, b, width, active, lane, smem.k, k_rec, key_dim, conv_hist,
            kWriteConvNow && is_qk_leader && is_rank0, sched, access.key_record_row_stride);
    } else if (warp_id == 2) {
        const std::int64_t v_ch0      = 2LL * key_dim + static_cast<std::int64_t>(h_v) * kStateDim;
        const std::int64_t val_stride = static_cast<std::int64_t>(access.heads.H_v) * kStateDim;
        __nv_bfloat16* v_rec =
            (kWriteRec && is_rank0) ? access.value_record + static_cast<std::int64_t>(h_v) * kStateDim
                                    : nullptr;
        conv_silu_tree_128_warp<false, kWriteRec, kStoreSnapPerTok, kComputeFinalState, WidthMax>(
            access.qkv, access.conv_weight, access.conv_weight_ch_stride,
            access.conv_weight_tap_stride, conv_in_slot, conv_out_base, access.conv_slot_stride,
            snap_slot, v_ch0, channels, b, width, active, lane, smem.v, v_rec, val_stride,
            conv_hist, kWriteConvNow && is_rank0, sched, access.value_record_row_stride);
    } else if (warp_id == 3) {
        if (lane < width) {
            const std::int64_t gb_off =
                (static_cast<std::int64_t>(b) * width + lane) * access.heads.H_v + h_v;
            const std::int64_t rec_gb_off =
                access.gate_record_row_stride > 0
                    ? static_cast<std::int64_t>(b) * access.gate_record_row_stride +
                          static_cast<std::int64_t>(lane) * access.heads.H_v + h_v
                    : gb_off;
            if (lane < active) {
                const float gv  = access.g[gb_off];
                const float bv  = access.beta[gb_off];
                smem.g[lane]    = gv;
                smem.beta[lane] = bv;
                if constexpr (kWriteRec) {
                    if (is_rank0) {
                        access.gate_record[rec_gb_off] =
                            make_uint2(__float_as_uint(gv), __float_as_uint(bv));
                    }
                }
            } else {
                smem.g[lane]    = 0.0f;
                smem.beta[lane] = 0.0f;
                if constexpr (kWriteRec) {
                    if (is_rank0) { access.gate_record[rec_gb_off] = make_uint2(0u, 0u); }
                }
            }
        }
    }

    if constexpr (NeedsGridSync) {
        if constexpr (Mode == MidChainMode::Snapshot) {
            if (is_rank0) {
                if (warp_id == 0 && is_qk_leader) {
                    load_conv_history_4(
                        conv_in_slot, static_cast<std::int64_t>(h_qk) * kStateDim + lane * 4,
                        channels, conv_hist);
                } else if (warp_id == 1 && is_qk_leader) {
                    load_conv_history_4(
                        conv_in_slot,
                        key_dim + static_cast<std::int64_t>(h_qk) * kStateDim + lane * 4, channels,
                        conv_hist);
                } else if (warp_id == 2) {
                    load_conv_history_4(
                        conv_in_slot,
                        2LL * key_dim + static_cast<std::int64_t>(h_v) * kStateDim + lane * 4,
                        channels, conv_hist);
                }
            }
        }
        cooperative_groups::this_grid().sync();

        if (is_rank0) {
            if constexpr (Mode == MidChainMode::InPlace) {
                if (warp_id == 0 && is_qk_leader) {
                    store_conv_history_4(conv_out_base,
                                         static_cast<std::int64_t>(h_qk) * kStateDim + lane * 4,
                                         channels, conv_hist[0], conv_hist[1], conv_hist[2]);
                } else if (warp_id == 1 && is_qk_leader) {
                    store_conv_history_4(
                        conv_out_base,
                        key_dim + static_cast<std::int64_t>(h_qk) * kStateDim + lane * 4, channels,
                        conv_hist[0], conv_hist[1], conv_hist[2]);
                } else if (warp_id == 2) {
                    store_conv_history_4(
                        conv_out_base,
                        2LL * key_dim + static_cast<std::int64_t>(h_v) * kStateDim + lane * 4,
                        channels, conv_hist[0], conv_hist[1], conv_hist[2]);
                }
            } else if constexpr (Mode == MidChainMode::Snapshot) {
                if (warp_id == 0 && is_qk_leader) {
                    publish_deferred_tree_conv_snapshot(
                        access.qkv, conv_out_base, access.conv_slot_stride, snap_slot,
                        static_cast<std::int64_t>(h_qk) * kStateDim, channels, b, width, active,
                        lane, conv_hist, sched);
                } else if (warp_id == 1 && is_qk_leader) {
                    publish_deferred_tree_conv_snapshot(
                        access.qkv, conv_out_base, access.conv_slot_stride, snap_slot,
                        key_dim + static_cast<std::int64_t>(h_qk) * kStateDim, channels, b, width,
                        active, lane, conv_hist, sched);
                } else if (warp_id == 2) {
                    publish_deferred_tree_conv_snapshot(
                        access.qkv, conv_out_base, access.conv_slot_stride, snap_slot,
                        2LL * key_dim + static_cast<std::int64_t>(h_v) * kStateDim, channels, b,
                        width, active, lane, conv_hist, sched);
                }
            }
        }
    }

    __syncthreads();

    if constexpr (!NeedsGridSync) {
        const GdnStateStorage* ssm_in_base =
            access.ssm_state_in +
            static_cast<std::int64_t>(init_slot) * access.ssm_slot_stride +
            static_cast<std::int64_t>(h_v) * kStateDim * kStateDim;
        load_ssm_tile(ssm_in_base, s_tile, dv_base, dqk_base);
    }

    if constexpr (Mode == MidChainMode::Record) {
        fold_pending_16warps<NormalizeQK>(access, init_slot, h_qk, h_v, warp_id, lane, dv_base,
                                          dqk_base, s_tile);
    }

    GdnStateStorage* ssm_write_base = nullptr;
    if constexpr (Mode == MidChainMode::InPlace) {
        ssm_write_base =
            access.ssm_state_out + static_cast<std::int64_t>(h_v) * kStateDim * kStateDim;
    } else if constexpr (Mode == MidChainMode::Snapshot) {
        ssm_write_base = access.ssm_state_out;
    }

    gdn_recurrence_tree_passes<Mode, WidthMax, kMidClusterDvPerCta, true>(
        smem.q, smem.k, smem.v, smem.g, smem.beta, smem.o_local, s_tile, snap_pool,
        ssm_write_base, access.ssm_slot_stride, snap_slot, h_v, width, active, access.scale,
        warp_id, lane, dv_base, out_dv_base, dqk_base, sched);

    __syncthreads();

    for (int t = warp_id; t < active; t += kMidClusterWarps) {
        const float ov = __bfloat162float(smem.o_local[t][lane]);
        const float sq = warp_reduce_sum(ov * ov);
        if (lane == 0) { smem.cta_sq[t] = sq; }
    }
    __syncthreads();
    mid_cluster_arrive();
    mid_cluster_wait();

    for (int t = warp_id; t < width; t += kMidClusterWarps) {
        const std::int64_t col      = static_cast<std::int64_t>(b) * width + t;
        const std::int64_t row_base = (col * access.heads.H_v + h_v) * kStateDim;
        const int d                 = rank * kMidClusterDvPerCta + lane;
        if (t >= active) {
            access.out[row_base + d] = __float2bfloat16_rn(0.0f);
        } else {
            float inv = 0.0f;
            if (lane == 0) {
                float sum_sq = 0.0f;
#pragma unroll
                for (unsigned r = 0; r < kMidClusterStripes; ++r) {
                    sum_sq += mid_cluster_load_f32(mid_cluster_map_smem(&smem.cta_sq[t], r));
                }
                inv = rsqrtf(sum_sq / static_cast<float>(kStateDim) + access.rms_eps);
            }
            inv            = __shfl_sync(kFullWarpMask, inv, 0);
            const float ov = __bfloat162float(smem.o_local[t][lane]);
            const float nw = __bfloat162float(access.norm_weight[d]);
            const float zv = __bfloat162float(access.z[row_base + d]);
            access.out[row_base + d] =
                __float2bfloat16_rn(ov * inv * nw * mid_apply_gate(zv, access.is_sigmoid));
        }
    }
    mid_cluster_arrive();
    mid_cluster_wait();

    if constexpr (!NeedsGridSync) { pdl::trigger_dependents(); }
}

template <MidChainMode Mode, bool NormalizeQK, int WidthMax>
__global__ void __launch_bounds__(kMidThreads, 1)
    mid_chain_grouped_tree_kernel(MidChainAccess<Mode> access) {
    static_assert(Mode == MidChainMode::InPlace || Mode == MidChainMode::Snapshot);
    pdl::wait_for_dependencies();

    extern __shared__ __align__(16) unsigned char dyn_smem[];
    auto& smem  = *reinterpret_cast<MidChainSmem<WidthMax>*>(dyn_smem);
    constexpr std::size_t kMetaOff =
        ((sizeof(MidChainSmem<WidthMax>) + 15U) / 16U) * 16U;
    auto& sched = *reinterpret_cast<MidChainTreeSchedule*>(dyn_smem + kMetaOff);
    constexpr std::size_t kPoolOff =
        ((kMetaOff + sizeof(MidChainTreeSchedule) + 15U) / 16U) * 16U;
    auto* snap_pool = reinterpret_cast<float (*)[16][kStateDim]>(dyn_smem + kPoolOff);

    const int lane                = threadIdx.x;
    const int warp_id             = threadIdx.y;
    const int h_qk                = static_cast<int>(blockIdx.x);
    const std::int32_t b          = static_cast<std::int32_t>(blockIdx.y);
    const int group_sz            = access.heads.group_size();
    const int dv_base             = warp_id * kMidDvPerWarp;
    const int dqk_base            = lane * kMidQkPerLane;
    const std::int64_t key_dim    = static_cast<std::int64_t>(access.heads.H_qk) * kStateDim;
    const std::int64_t channels   = 2LL * key_dim + static_cast<std::int64_t>(access.heads.H_v) * kStateDim;
    const std::int32_t width      = access.width;
    const std::int32_t init_slot  = Mode == MidChainMode::InPlace ? 0 : access.initial_slots[b];
    const std::int32_t snap_slot  = Mode == MidChainMode::Snapshot ? access.snapshot_slots[b] : 0;

    std::int32_t active = access.valid_columns == nullptr ? width : access.valid_columns[b];
    active              = active < 0 ? 0 : (active > width ? width : active);

    if (warp_id == 0 && lane == 0) {
        const std::int32_t leaf_ovr = access.winning_leaf != nullptr ? access.winning_leaf[b] : -1;
        compute_mid_tree_schedule(access.tree_parents, access.tree_parents_row_stride, b, active,
                                  leaf_ovr, Mode == MidChainMode::InPlace, false, sched);
    }
    __syncthreads();

    const __nv_bfloat16* conv_in_slot =
        access.conv_state_in + static_cast<std::int64_t>(init_slot) * access.conv_slot_stride;
    __nv_bfloat16* conv_out_base = access.conv_state_out;

    Bf16x4Pack qk_hist[3];
    constexpr bool kStoreStateInLoop = (Mode == MidChainMode::InPlace);
    constexpr bool kStoreSnapPerTok  = (Mode == MidChainMode::Snapshot);
    if (warp_id == 0) {
        conv_silu_tree_128_warp<NormalizeQK, false, kStoreSnapPerTok, kStoreStateInLoop, WidthMax>(
            access.qkv, access.conv_weight, access.conv_weight_ch_stride,
            access.conv_weight_tap_stride, conv_in_slot, conv_out_base, access.conv_slot_stride,
            snap_slot, static_cast<std::int64_t>(h_qk) * kStateDim, channels, b, width, active,
            lane, smem.q, nullptr, 0, qk_hist, true, sched);
    } else if (warp_id == 1) {
        conv_silu_tree_128_warp<NormalizeQK, false, kStoreSnapPerTok, kStoreStateInLoop, WidthMax>(
            access.qkv, access.conv_weight, access.conv_weight_ch_stride,
            access.conv_weight_tap_stride, conv_in_slot, conv_out_base, access.conv_slot_stride,
            snap_slot, key_dim + static_cast<std::int64_t>(h_qk) * kStateDim, channels, b, width,
            active, lane, smem.k, nullptr, key_dim, qk_hist, true, sched);
    }
    __syncthreads();

    GdnStateStorage* ssm_write_base = nullptr;
    if constexpr (Mode == MidChainMode::InPlace) {
        ssm_write_base = access.ssm_state_out;
    } else if constexpr (Mode == MidChainMode::Snapshot) {
        ssm_write_base = access.ssm_state_out;
    }

    for (int g = 0; g < group_sz; ++g) {
        const int h_v = h_qk * group_sz + g;
        Bf16x4Pack v_hist[3];
        if (warp_id == 2) {
            conv_silu_tree_128_warp<false, false, kStoreSnapPerTok, kStoreStateInLoop, WidthMax>(
                access.qkv, access.conv_weight, access.conv_weight_ch_stride,
                access.conv_weight_tap_stride, conv_in_slot, conv_out_base, access.conv_slot_stride,
                snap_slot, 2LL * key_dim + static_cast<std::int64_t>(h_v) * kStateDim, channels, b,
                width, active, lane, smem.v, nullptr, 0, v_hist, true, sched);
        } else if (warp_id == 3 && lane < width) {
            const std::int64_t gb_off =
                (static_cast<std::int64_t>(b) * width + lane) * access.heads.H_v + h_v;
            smem.g[lane]    = (lane < active) ? access.g[gb_off] : 0.0f;
            smem.beta[lane] = (lane < active) ? access.beta[gb_off] : 0.0f;
        }
        __syncthreads();

        float s_tile[kMidDvPerWarp][kMidQkPerLane];
        const GdnStateStorage* ssm_in_base =
            access.ssm_state_in +
            static_cast<std::int64_t>(init_slot) * access.ssm_slot_stride +
            static_cast<std::int64_t>(h_v) * kStateDim * kStateDim;
        load_ssm_tile(ssm_in_base, s_tile, dv_base, dqk_base);

        GdnStateStorage* ssm_dst =
            (Mode == MidChainMode::InPlace)
                ? (ssm_write_base + static_cast<std::int64_t>(h_v) * kStateDim * kStateDim)
                : ssm_write_base;

        gdn_recurrence_tree_passes<Mode, WidthMax, kStateDim, false>(
            smem.q, smem.k, smem.v, smem.g, smem.beta, smem.o, s_tile, snap_pool, ssm_dst,
            access.ssm_slot_stride, snap_slot, h_v, width, active, access.scale, warp_id, lane,
            dv_base, dv_base, dqk_base, sched);

        __syncthreads();

        gated_rmsnorm_warps<WidthMax>(smem.o, access.norm_weight, access.z, access.out, h_v,
                                      access.heads.H_v, b, width, active, access.rms_eps,
                                      access.is_sigmoid, warp_id, lane);
        __syncthreads();
    }

    pdl::trigger_dependents();
}

} // namespace sinfer::ops::detail::gated_delta_net
