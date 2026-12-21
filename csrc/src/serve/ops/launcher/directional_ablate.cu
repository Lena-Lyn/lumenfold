#include "core/device.h"
#include "core/tensor.h"
#include "ops/kernel/directional_ablate.cuh"
#include "ops/launcher/rmsnorm.h"

#include <cstdint>

namespace sinfer::ops::detail {
namespace {

bool aligned_ptr(const void* ptr, std::uintptr_t align) {
    return (reinterpret_cast<std::uintptr_t>(ptr) & (align - 1U)) == 0U;
}

template <typename XT>
void launch_inplace_typed(Tensor& x, const Tensor& dir, float strength, std::int32_t d,
                          std::int64_t rows, cudaStream_t stream) {
    auto* x_ptr       = static_cast<XT*>(x.data);
    const auto* v_ptr = static_cast<const float*>(dir.data);
    const bool aligned = (d % 2) == 0 && aligned_ptr(x_ptr, alignof(XT) * 2) &&
                         aligned_ptr(v_ptr, alignof(float2));
    if (aligned && d <= 8192) {
        directional_ablate_inplace_fast_kernel<XT, 512, 8>
            <<<static_cast<unsigned>(rows), 512, 0, stream>>>(x_ptr, v_ptr, strength, d, rows);
    } else {
        directional_ablate_inplace_generic_kernel<XT, 256>
            <<<static_cast<unsigned>(rows), 256, 0, stream>>>(x_ptr, v_ptr, strength, d, rows);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <typename XT, typename ResT, bool UnitOffset, bool HasDir>
void launch_fused_typed(const Tensor& x, const Tensor& w, const Tensor* dir, float strength,
                        float eps, Tensor& res, std::int32_t d, std::int64_t rows,
                        cudaStream_t stream) {
    const auto* x_ptr = static_cast<const XT*>(x.data);
    const auto* w_ptr = static_cast<const __nv_bfloat16*>(w.data);
    const auto* v_ptr = HasDir ? static_cast<const float*>(dir->data) : nullptr;
    auto* r_ptr       = static_cast<ResT*>(res.data);
    const bool aligned = (d % 2) == 0 && aligned_ptr(x_ptr, alignof(XT) * 2) &&
                         aligned_ptr(r_ptr, alignof(ResT) * 2) &&
                         aligned_ptr(w_ptr, alignof(__nv_bfloat162)) &&
                         (!HasDir || aligned_ptr(v_ptr, alignof(float2)));
    if constexpr (sizeof(XT) == 2) {
        const bool aligned16 = (d % 8) == 0 && aligned_ptr(x_ptr, 16) && aligned_ptr(w_ptr, 16) &&
                               aligned_ptr(r_ptr, sizeof(ResT) == 2 ? 16 : 8) &&
                               (!HasDir || aligned_ptr(v_ptr, 16));
        if (aligned16 && d <= 8192) {
            CUDA_CHECK(sinfer::pdl::launch_dependent(
                {dim3(static_cast<unsigned>(rows)), dim3(512), 0, stream},
                directional_ablate_rmsnorm_add_1pass_vec8_kernel<ResT, UnitOffset, HasDir, 512, 2>,
                x_ptr, w_ptr, v_ptr, strength, eps, r_ptr, d, rows));
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    if (aligned && d <= 8192) {
        directional_ablate_rmsnorm_add_fast_kernel<XT, ResT, UnitOffset, HasDir, 512, 8>
            <<<static_cast<unsigned>(rows), 512, 0, stream>>>(x_ptr, w_ptr, v_ptr, strength, eps,
                                                              r_ptr, d, rows);
    } else {
        directional_ablate_rmsnorm_add_generic_kernel<XT, ResT, UnitOffset, HasDir, 256>
            <<<static_cast<unsigned>(rows), 256, 0, stream>>>(x_ptr, w_ptr, v_ptr, strength, eps,
                                                              r_ptr, d, rows);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void directional_ablate_inplace_launch(Tensor& x, const Tensor& dir, float strength,
                                       cudaStream_t stream) {
    const std::int32_t d    = x.ne[0];
    const std::int64_t rows = x.numel() / d;
    if (x.dtype == DType::BF16) {
        launch_inplace_typed<__nv_bfloat16>(x, dir, strength, d, rows, stream);
    } else {
        launch_inplace_typed<float>(x, dir, strength, d, rows, stream);
    }
}

void directional_ablate_rmsnorm_add_launch(const Tensor& x, const Tensor& w, const Tensor* dir,
                                           float strength, float eps, bool unit_offset,
                                           Tensor& res, cudaStream_t stream) {
    const std::int32_t d    = x.ne[0];
    const std::int64_t rows = x.numel() / d;
    const bool has_dir      = dir != nullptr && dir->data != nullptr && strength != 0.0F;
    const auto dispatch     = [&]<typename XT, typename ResT>() {
        if (unit_offset) {
            if (has_dir) {
                launch_fused_typed<XT, ResT, true, true>(x, w, dir, strength, eps, res, d, rows,
                                                         stream);
            } else {
                launch_fused_typed<XT, ResT, true, false>(x, w, dir, strength, eps, res, d, rows,
                                                          stream);
            }
        } else if (has_dir) {
            launch_fused_typed<XT, ResT, false, true>(x, w, dir, strength, eps, res, d, rows,
                                                      stream);
        } else {
            launch_fused_typed<XT, ResT, false, false>(x, w, dir, strength, eps, res, d, rows,
                                                       stream);
        }
    };
    if (x.dtype == DType::BF16 && res.dtype == DType::BF16) {
        dispatch.template operator()<__nv_bfloat16, __nv_bfloat16>();
    } else if (x.dtype == DType::BF16 && res.dtype == DType::FP32) {
        dispatch.template operator()<__nv_bfloat16, float>();
    } else if (x.dtype == DType::FP32 && res.dtype == DType::BF16) {
        dispatch.template operator()<float, __nv_bfloat16>();
    } else {
        dispatch.template operator()<float, float>();
    }
}

void directional_ablate_rmsnorm_add_and_norm_launch(const Tensor& x, const Tensor& w,
                                                    const Tensor* dir, float strength, float eps,
                                                    float next_eps, bool unit_offset, Tensor& res,
                                                    const Tensor& next_w, Tensor& norm_out,
                                                    cudaStream_t stream) {
    const std::int32_t d    = x.ne[0];
    const std::int64_t rows = x.numel() / d;
    const bool has_dir      = dir != nullptr && dir->data != nullptr && strength != 0.0F;
    const auto* x_ptr       = static_cast<const __nv_bfloat16*>(x.data);
    const auto* w_ptr       = static_cast<const __nv_bfloat16*>(w.data);
    const auto* nw_ptr      = static_cast<const __nv_bfloat16*>(next_w.data);
    const auto* v_ptr       = has_dir ? static_cast<const float*>(dir->data) : nullptr;
    auto* r_ptr             = static_cast<__nv_bfloat16*>(res.data);
    auto* o_ptr             = static_cast<__nv_bfloat16*>(norm_out.data);
    const bool fast_ok =
        x.dtype == DType::BF16 && res.dtype == DType::BF16 && norm_out.dtype == DType::BF16 &&
        (d % 8) == 0 && d <= 8192 &&
        aligned_ptr(x_ptr, 16) && aligned_ptr(w_ptr, 16) && aligned_ptr(nw_ptr, 16) &&
        aligned_ptr(r_ptr, 16) && aligned_ptr(o_ptr, 16) && (!has_dir || aligned_ptr(v_ptr, 16));
    if (fast_ok) {
        if (unit_offset) {
            if (has_dir) {
                CUDA_CHECK(sinfer::pdl::launch_dependent(
                    {dim3(static_cast<unsigned>(rows)), dim3(512), 0, stream},
                    directional_ablate_rmsnorm_add_and_norm_1pass_vec8_kernel<true, true, 512, 2>,
                    x_ptr, w_ptr, v_ptr, strength, eps, next_eps, r_ptr, nw_ptr, o_ptr, d, rows));
            } else {
                CUDA_CHECK(sinfer::pdl::launch_dependent(
                    {dim3(static_cast<unsigned>(rows)), dim3(512), 0, stream},
                    directional_ablate_rmsnorm_add_and_norm_1pass_vec8_kernel<true, false, 512, 2>,
                    x_ptr, w_ptr, static_cast<const float*>(nullptr), strength, eps, next_eps,
                    r_ptr, nw_ptr, o_ptr, d, rows));
            }
        } else if (has_dir) {
            CUDA_CHECK(sinfer::pdl::launch_dependent(
                    {dim3(static_cast<unsigned>(rows)), dim3(512), 0, stream},
                    directional_ablate_rmsnorm_add_and_norm_1pass_vec8_kernel<false, true, 512, 2>,
                    x_ptr, w_ptr, v_ptr, strength, eps, next_eps, r_ptr, nw_ptr, o_ptr, d, rows));
        } else {
            CUDA_CHECK(sinfer::pdl::launch_dependent(
                    {dim3(static_cast<unsigned>(rows)), dim3(512), 0, stream},
                    directional_ablate_rmsnorm_add_and_norm_1pass_vec8_kernel<false, false, 512, 2>,
                    x_ptr, w_ptr, static_cast<const float*>(nullptr), strength, eps, next_eps,
                    r_ptr, nw_ptr, o_ptr, d, rows));
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    directional_ablate_rmsnorm_add_launch(x, w, dir, strength, eps, unit_offset, res, stream);
    rmsnorm_launch(res, next_w, next_eps, unit_offset, nullptr, norm_out, stream);
}

} // namespace sinfer::ops::detail
