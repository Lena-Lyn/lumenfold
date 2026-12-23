#include "ops/linear/bf16/bf16_sliced_k_mma.cuh"
#include "ops/kernel/func_attribute.cuh"
#include "core/device.h"
#include "core/tensor.h"

#include <cstdlib>

namespace sinfer::ops::detail {

bool bf16_sliced_k_enabled() noexcept {
    static const bool enabled = [] {
        const char* raw = std::getenv("LUMENFOLD_BF16_SLICED_K");
        return !(raw != nullptr && raw[0] == '0' && raw[1] == '\0');
    }();
    return enabled;
}

bool bf16_sliced_k_admits(std::int32_t n, std::int32_t k, std::int32_t t) noexcept {
    return bf16_sliced_k_enabled() && t >= 2 && t <= 16 &&
           n > 0 && n <= 4096 && (n % 16) == 0 && k >= 1024 && (k % 256) == 0;
}

void launch_bf16_sliced_k(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    const int n = weight.n;
    const int k = weight.k;
    const int t = x.ne[1];
    if (n <= 1024) {
        constexpr int kRows = 16;
        const dim3 grid(static_cast<unsigned>((n + kRows - 1) / kRows));
        if (t <= 8) {
            constexpr int kSmem = 2 * 4 * (kRows * 64 + 8 * 64) * 2;
            const auto kern = bf16_sliced_k_mma_kernel<8, 1, 2>;
            CUDA_CHECK(sinfer::pdl::launch_dependent(
                {grid, dim3(128), static_cast<std::size_t>(kSmem), stream}, kern,
                static_cast<const __nv_bfloat16*>(x.data),
                static_cast<const __nv_bfloat16*>(weight.qdata),
                n, k, t, static_cast<__nv_bfloat16*>(out.data)));
        } else {
            constexpr int kSmem = 2 * 4 * (kRows * 64 + 16 * 64) * 2;
            const auto kern = bf16_sliced_k_mma_kernel<16, 1, 2>;
            CUDA_CHECK(sinfer::pdl::launch_dependent(
                {grid, dim3(128), static_cast<std::size_t>(kSmem), stream}, kern,
                static_cast<const __nv_bfloat16*>(x.data),
                static_cast<const __nv_bfloat16*>(weight.qdata),
                n, k, t, static_cast<__nv_bfloat16*>(out.data)));
        }
    } else {
        constexpr int kRows = 32;
        const dim3 grid(static_cast<unsigned>((n + kRows - 1) / kRows));
        if (t <= 8) {
            constexpr int kSmem = 2 * 4 * (kRows * 64 + 8 * 64) * 2;
            const auto kern = bf16_sliced_k_mma_kernel<8, 2, 2>;
            CUDA_CHECK(sinfer::pdl::launch_dependent(
                {grid, dim3(128), static_cast<std::size_t>(kSmem), stream}, kern,
                static_cast<const __nv_bfloat16*>(x.data),
                static_cast<const __nv_bfloat16*>(weight.qdata),
                n, k, t, static_cast<__nv_bfloat16*>(out.data)));
        } else {
            constexpr int kSmem = 2 * 4 * (kRows * 64 + 16 * 64) * 2;
            const auto kern = bf16_sliced_k_mma_kernel<16, 2, 2>;
            CUDA_CHECK(::sinfer::ops::set_func_attribute_per_device(
                kern, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
            CUDA_CHECK(sinfer::pdl::launch_dependent(
                {grid, dim3(128), static_cast<std::size_t>(kSmem), stream}, kern,
                static_cast<const __nv_bfloat16*>(x.data),
                static_cast<const __nv_bfloat16*>(weight.qdata),
                n, k, t, static_cast<__nv_bfloat16*>(out.data)));
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace sinfer::ops::detail
