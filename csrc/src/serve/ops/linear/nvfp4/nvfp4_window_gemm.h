#pragma once

#include "core/tensor.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace sinfer::ops::detail {

/// Runtime toggle for the Blackwell TMA-staged NVFP4 window GEMM path (T in [2, 16]).
/// Default ON (disable with LUMENFOLD_NVFP4_WINDOW_GEMM=0).
bool nvfp4_window_gemm_enabled() noexcept;

/// Prewarms the per-device, per-stream-slot Split-K partial buffer so CUDA Graph capture
/// never allocates.
void nvfp4_window_gemm_prewarm_slot(int slot);

/// Max token width admitted by plain single-matrix window GEMM (default 16).
std::int32_t nvfp4_window_gemm_max_t() noexcept;

/// Max token width admitted by fused multi-projection split window GEMM (default 32).
std::int32_t nvfp4_window_fused_split_max_t() noexcept;

/// Max token width admitted by fused gate+up+SwiGLU window GEMM (default 32).
std::int32_t nvfp4_window_swiglu_max_t() noexcept;

/// True when `weight` can run on the TMA-staged NVFP4 window GEMM at `tokens` (no Stream-K,
/// no dynamic workspace, exact BlockScaleK16M128x4 layout, K % 256 == 0, N % 128 == 0, T in [2, max_t]).
bool nvfp4_window_gemm_admits(const Weight& weight, std::int32_t tokens) noexcept;

/// True when `fused_weight` can run on fused multi-projection split window GEMM (up to T=32).
bool nvfp4_window_fused_split_admits(const Weight& fused_weight, std::int32_t tokens) noexcept;

/// True when `(gate, up)` can run fused gate+up+SwiGLU on the TMA-staged NVFP4 window GEMM
/// (T in [2, swiglu_max_t], matching K % 256 == 0 and N % 128 == 0).
bool nvfp4_window_swiglu_admits(const Weight& gate, const Weight& up,
                                std::int32_t tokens) noexcept;

/// Split-K partials descriptor returned by `launch_nvfp4_window_gemm_partials` so a downstream
/// epilogue (e.g. `directional_ablate_reduce_ks_rmsnorm_add_and_norm`) can fuse the KS reduction
/// directly without writing/reading an intermediate BF16 matrix.
struct Nvfp4WindowPartials {
    const float* data = nullptr;
    float alpha       = 1.0F;
    std::int32_t ks   = 0;
};

/// True when `weight` at `tokens` can emit raw Split-K partials for direct epilogue fusion
/// (`LUMENFOLD_FUSED_ABLATE_REDUCE_KS`, default ON).
bool nvfp4_window_gemm_partials_admits(const Weight& weight, std::int32_t tokens) noexcept;

/// Launches single-matrix NVFP4 W4A16 TMA window GEMM (BF16 x [K, T] -> BF16 out [N, T]).
void launch_nvfp4_window_gemm(const Tensor& x, const Weight& weight, Tensor& out,
                              cudaStream_t stream);

/// Launches only the TMA Split-K stage (skipping `nvfp4_window_reduce_ks_kernel`), returning
/// deterministic FP32 partials `[ks, T, weight.n]` on the current stream slot.
Nvfp4WindowPartials launch_nvfp4_window_gemm_partials(const Tensor& x, const Weight& weight,
                                                      cudaStream_t stream);

/// Launches fused multi-projection NVFP4 W4A16 TMA window GEMM (2..4 matrices sharing K & x),
/// writing each output tensor directly from the epilogue (zero tmp buffer, zero split kernel).
void launch_nvfp4_window_fused_split(const Tensor& x, const Weight& fused_weight,
                                     __nv_bfloat16* const* ptrs, const std::int32_t* offsets,
                                     const std::int32_t* rows, std::int32_t count,
                                     cudaStream_t stream);

/// Launches fused gate+up+SiLU*mul NVFP4 W4A16 TMA window GEMM:
/// reads BF16 x [K, T] once and writes BF16 silu(gate(x)) * up(x) [N, T] directly.
void launch_nvfp4_window_swiglu(const Tensor& x, const Weight& gate, const Weight& up,
                                Tensor& out, cudaStream_t stream);

} // namespace sinfer::ops::detail
