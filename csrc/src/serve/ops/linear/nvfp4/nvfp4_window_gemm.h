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

/// True when `weight` can run on the TMA-staged NVFP4 window GEMM at `tokens` (no Stream-K,
/// no dynamic workspace, exact BlockScaleK16M128x4 layout, K % 256 == 0, N % 128 == 0, T in [2, 16]).
bool nvfp4_window_gemm_admits(const Weight& weight, std::int32_t tokens) noexcept;

/// True when `(gate, up)` can run fused gate+up+SwiGLU on the TMA-staged NVFP4 window GEMM
/// (T in [2, 16], matching K % 256 == 0 and N % 128 == 0).
bool nvfp4_window_swiglu_admits(const Weight& gate, const Weight& up,
                                std::int32_t tokens) noexcept;

/// Launches single-matrix NVFP4 W4A16 TMA window GEMM (BF16 x [K, T] -> BF16 out [N, T]).
void launch_nvfp4_window_gemm(const Tensor& x, const Weight& weight, Tensor& out,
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
