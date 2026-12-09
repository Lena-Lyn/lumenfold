#pragma once
// Adapted from invergent-ai/surogate (Apache-2.0):
// 4-bit copy of a W8G32_F16S row-split weight for decode / verify widths (T <= 8), used for the
// DFlash2 drafter's W8 linears (LUMENFOLD_DFLASH_Q4). The target
// verifies every draft, so drafter quantization only trades tiny acceptance delta for ~2x
// weight bandwidth reduction without changing model output.

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>

namespace sinfer::ops {

[[nodiscard]] bool w8_q4_enabled() noexcept;

bool w8_q4_prepare(const Weight& w, cudaStream_t stream);

[[nodiscard]] bool w8_q4_has(const Weight& w) noexcept;

[[nodiscard]] std::size_t w8_q4_bytes() noexcept;

namespace detail {
bool w8_q4_launch(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream);
bool w8_q4_add_launch(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream);
bool w8_q4_qkv_launch(const Tensor& x, const Weight& qkv_w, Tensor& q_out, Tensor& k_out,
                      Tensor& v_out, cudaStream_t stream);
bool w8_q4_pair_launch(const Tensor& x, const Weight& w0, const Weight& w1, Tensor& out0,
                       Tensor& out1, cudaStream_t stream);
bool w8_q4_swiglu_launch(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream);
} // namespace detail

} // namespace sinfer::ops
