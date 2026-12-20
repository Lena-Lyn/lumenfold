#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace sinfer::ops::detail {

void launch_nvfp4_decode(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream);
void launch_nvfp4_small_t(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream);
void launch_nvfp4_generic_small_t(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream);
void launch_nvfp4_generic_pair(const Tensor& x, const Weight& w0, Tensor& o0,
                               const Weight& w1, Tensor& o1, cudaStream_t stream);
void launch_nvfp4_generic_multi4(const Tensor& x,
                                 const Weight& w0, Tensor& o0, const Weight& w1, Tensor& o1,
                                 const Weight& w2, Tensor& o2, const Weight& w3, Tensor& o3,
                                 cudaStream_t stream);

} // namespace sinfer::ops::detail
