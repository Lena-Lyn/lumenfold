#pragma once

#include "api/ops/rope.h"
#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

#include <array>
#include <cstdint>

namespace sinfer::ops {

/// One layer's per-head query/key RMSNorm and the RoPE after it (qk_norm_rope).
struct QkNormRope {
    /// BF16 [head_dim, heads, T], contiguous, and the planes the result goes to (the same shape;
    /// not overlapping the inputs). The gains are BF16 [head_dim].
    const Tensor* q      = nullptr;
    const Tensor* q_norm = nullptr;
    Tensor* q_out        = nullptr;
    /// Null for a layer that reuses an earlier layer's keys: only the queries are normalised and
    /// rotated. `k_heads` is the key head count either way, the one the separate rope is given.
    const Tensor* k      = nullptr;
    const Tensor* k_norm = nullptr;
    Tensor* k_out        = nullptr;
    std::int32_t k_heads = 0;
    float eps            = 0.0F;
    bool unit_offset     = false;
    /// I32 [T] or [T,3], as ops::rope takes them.
    const Tensor* positions = nullptr;
    int rotary_dim          = 0;
    int active_pairs        = 0;
    float theta             = 0.0F;
    /// Nonzero: the rotation is rope_interleaved's with these temporal/height/width sections.
    std::array<int, 3> sections{};
    /// Optional FP32 [2, rotary_dim / 2, positions] rope_table built for this rotation: the
    /// coefficients are read from it rather than derived per token, and the result is the bits
    /// ops::rope_from_table leaves after the two norms. [T] positions within the table, no
    /// sections; `theta` and `active_pairs` are still validated, and are the table's.
    const Tensor* table = nullptr;
    /// Optional YaRN coefficients (ops::rope_yarn): the rotation is ops::rope's YaRN form (its fixed
    /// kernels' or its generic kernel's, as it would pick); a whole 64-wide rotation, no table, no
    /// interleaved sections. Anything else returns false and the caller runs the two ops.
    const RopeYarn* yarn = nullptr;
    /// Optional NVFP4 W=1 HeadDim=256 decode hoist: compute normalized, rotated Q's
    /// 256-point orthonormal FWHT directly in-register on query warps (keys remain un-rotated).
    bool q_fwht256 = false;
};

/**
 * `q_out = rope(rmsnorm(q, q_norm))` and the same for the keys, in one launch: the bits
 * ops::rmsnorm(q, q_norm, eps, unit_offset, q_out) and ops::rmsnorm(k, ...) followed by
 * ops::rope(positions, rotary_dim, active_pairs, theta, q_out, k_out) -- or ops::rope_interleaved
 * with `sections`, or ops::rope_from_table with `table` -- leave in the output planes, exactly.
 * Two norm launches and a rope launch per attention layer become one (vLLM fuses the same pair).
 *
 * Returns false, launching nothing, outside its domain, and the caller runs the separate ops:
 * head dims 64, 128, 192 and 256 on the rmsnorm kernels' aligned paths, a rotation whose partner
 * channels (rotary_dim / 2 apart) sit in the same lane or within the first 64 channels (rotary_dim
 * a multiple of 128, or a power of two from 4 to 64), [T] or [T,3] positions.
 * LUMENFOLD_QK_NORM_ROPE=0 declines every call.
 */
[[nodiscard]] bool qk_norm_rope(const QkNormRope& args, cudaStream_t stream);

/// Runtime toggle for fused qkvg Split-K partial reduction + Q/K RMSNorm/RoPE + V/Gate split
/// (`LUMENFOLD_FUSED_QKVG_ROPE`, default ON; set to "0" to fall back to separate ops).
[[nodiscard]] bool fused_qkvg_rope_enabled() noexcept;

/// One layer's fused NVFP4 Split-K partial reduction (`[ks, T, total_rows]` FP32 * `alpha`)
/// + per-head Q/K RMSNorm (+ optional RoPE when `rotary_dim > 0`) + direct V/Gate BF16 split.
/// Eliminates `nvfp4_window_reduce_ks_kernel` and intermediate Q/K/V/Gate BF16 round-trips
/// across all target attention layers (including NoPE layers where `rotary_dim == 0`).
struct QkNormRopeFromPartials {
    /// Contiguous FP32 Split-K partials `[ks, T, total_rows]`, 16-byte aligned.
    const float* partials    = nullptr;
    float alpha              = 1.0F;
    std::int32_t ks          = 0;
    std::int32_t total_rows  = 0;

    /// Row offsets of Q, K, V, Gate inside `[0, total_rows)` (multiples of 4; 0 if unused).
    std::int32_t q_offset    = 0;
    std::int32_t k_offset    = 0;
    std::int32_t v_offset    = 0;
    std::int32_t gate_offset = 0;

    /// Required Q output BF16 `[head_dim, q_heads, T]` and gain BF16 `[head_dim]`.
    const Tensor* q_norm     = nullptr;
    Tensor* q_out            = nullptr;

    /// Optional K output BF16 `[head_dim, k_heads, T]` and gain BF16 `[head_dim]` (null if shared KV).
    const Tensor* k_norm     = nullptr;
    Tensor* k_out            = nullptr;
    std::int32_t k_heads     = 0;

    /// Optional V output BF16 `[v_rows, T]` (or `[head_dim, kv_heads, T]`) written directly from partials.
    Tensor* v_out            = nullptr;
    /// Optional Gate output BF16 `[gate_rows, T]` (or `[head_dim, q_heads, T]`) written directly from partials.
    Tensor* gate_out         = nullptr;

    float eps                = 0.0F;
    bool unit_offset         = false;

    /// RoPE parameters. Set `rotary_dim == 0` for NoPE layers (Q/K RMSNorm + V/Gate split only;
    /// `positions` may be null when `rotary_dim == 0`).
    const Tensor* positions  = nullptr;
    int rotary_dim           = 0;
    int active_pairs         = 0;
    float theta              = 0.0F;
    std::array<int, 3> sections{};
    const Tensor* table      = nullptr;
    const RopeYarn* yarn     = nullptr;
};

/**
 * Fused Split-K partial reduction + per-head Q/K RMSNorm (+ RoPE when `rotary_dim > 0`) +
 * direct V/Gate BF16 split in a single launch. Matches `nvfp4_window_reduce_ks_kernel<KS, true>`
 * followed by `ops::qk_norm_rope` (or `ops::rmsnorm` on NoPE layers) bit-for-bit.
 *
 * Returns false, launching nothing, when disabled (`LUMENFOLD_FUSED_QKVG_ROPE=0` or
 * `LUMENFOLD_QK_NORM_ROPE=0`) or outside the supported geometry (`ks` in {2, 3, 4, 6},
 * `head_dim` in {64, 128, 192, 256}, 16-byte aligned partials, 4-aligned offsets/outputs).
 */
[[nodiscard]] bool qk_norm_rope_from_partials(const QkNormRopeFromPartials& args,
                                              cudaStream_t stream);

namespace detail {
[[nodiscard]] bool qk_norm_rope_from_partials_launch(const QkNormRopeFromPartials& args,
                                                     cudaStream_t stream);
} // namespace detail

} // namespace sinfer::ops
