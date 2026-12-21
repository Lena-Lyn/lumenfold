#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace sinfer::ops {

/**
 * In-place FP32 directional projection (ablation):
 *
 *   y[d, r] -= strength * v[d] * (v . y[:, r])
 *
 * where `x` is contiguous BF16 or FP32 with row width D = x.ne[0], `unit_vec_fp32` is a
 * contiguous FP32 [D] direction vector, and `strength` is a finite scalar.
 * No-op (zero kernel launch) when `strength == 0.0F` or `x.numel() == 0`.
 * Adapted from iamwavecut/ninfer-all (Apache-2.0) `tail_kernel` pattern.
 */
void directional_ablate_inplace(Tensor& x, const Tensor& unit_vec_fp32, float strength,
                                cudaStream_t stream);

/**
 * Fused FP32 directional ablation + post RMSNorm + residual add:
 *
 *   y[d, r]        = float(x[d, r]) - strength * v[d] * (v . float(x[:, r]))
 *   inv_r          = 1 / sqrt((1/D) * sum_d y[d, r]^2 + eps)
 *   gain[d]        = unit_offset ? 1 + norm_weight[d] : norm_weight[d]
 *   residual[d, r] += (residual is BF16 ? bf16(y * inv_r * gain) : y * inv_r * gain)
 *
 * Keeps `y` in FP32 between ablation and post-norm (zero intermediate BF16 rounding error).
 * When `unit_vec_fp32 == nullptr || unit_vec_fp32->data == nullptr || strength == 0.0F`,
 * delegates straight to `ops::rmsnorm_add` for BF16 x/residual (zero cost when disabled).
 * Also accepts FP32 x and/or FP32 residual.
 */
void directional_ablate_rmsnorm_add(const Tensor& x, const Tensor& norm_weight,
                                    const Tensor* unit_vec_fp32, float strength, float eps,
                                    bool unit_offset, Tensor& residual, cudaStream_t stream);

/**
 * Fused directional ablation + post RMSNorm + residual add + next RMSNorm in one launch:
 * updates `residual` identically to `directional_ablate_rmsnorm_add` and writes
 * `norm_out = rmsnorm(residual, next_norm_weight, eps, unit_offset)` from registers (no
 * residual re-read, eliminates 103 rmsnorm launches/round on 52-layer models).
 */
void directional_ablate_rmsnorm_add_and_norm(const Tensor& x, const Tensor& norm_weight,
                                             const Tensor* unit_vec_fp32, float strength,
                                             float eps, bool unit_offset, Tensor& residual,
                                             const Tensor& next_norm_weight, Tensor& norm_out,
                                             cudaStream_t stream,
                                             float next_rms_epsilon = -1.0F);

/**
 * Fused NVFP4 Split-K partial reduction + directional ablation + post RMSNorm + residual add:
 * reduces `partials[ks, rows, D]` with scale `alpha` identically to `nvfp4_window_reduce_ks_kernel`
 * (rounding each reduced element to BF16 before ablation for bit-for-bit parity) and skips
 * writing/re-reading an intermediate BF16 matrix.
 */
void directional_ablate_reduce_ks_rmsnorm_add(const float* partials, std::int32_t ks, float alpha,
                                              const Tensor& norm_weight,
                                              const Tensor* unit_vec_fp32, float strength,
                                              float eps, bool unit_offset, Tensor& residual,
                                              cudaStream_t stream);

/**
 * Fused NVFP4 Split-K partial reduction + directional ablation + post RMSNorm + residual add +
 * next RMSNorm in one launch (eliminates 104 `nvfp4_window_reduce_ks` launches & BF16 round-trips).
 */
void directional_ablate_reduce_ks_rmsnorm_add_and_norm(
    const float* partials, std::int32_t ks, float alpha, const Tensor& norm_weight,
    const Tensor* unit_vec_fp32, float strength, float eps, bool unit_offset, Tensor& residual,
    const Tensor& next_norm_weight, Tensor& norm_out, cudaStream_t stream,
    float next_rms_epsilon = -1.0F);

} // namespace sinfer::ops
