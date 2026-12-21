#include "api/ops/directional_ablate.h"
#include "api/ops/rmsnorm.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace sinfer::ops {
namespace detail {
void directional_ablate_inplace_launch(Tensor& x, const Tensor& dir, float strength,
                                       cudaStream_t stream);
void directional_ablate_rmsnorm_add_launch(const Tensor& x, const Tensor& w, const Tensor* dir,
                                           float strength, float eps, bool unit_offset,
                                           Tensor& res, cudaStream_t stream);
void directional_ablate_rmsnorm_add_and_norm_launch(const Tensor& x, const Tensor& w,
                                                    const Tensor* dir, float strength, float eps,
                                                    float next_eps, bool unit_offset, Tensor& res,
                                                    const Tensor& next_w, Tensor& norm_out,
                                                    cudaStream_t stream);
void directional_ablate_reduce_ks_rmsnorm_add_launch(const float* partials, std::int32_t ks,
                                                     float alpha, const Tensor& w,
                                                     const Tensor* dir, float strength, float eps,
                                                     bool unit_offset, Tensor& res,
                                                     cudaStream_t stream);
void directional_ablate_reduce_ks_rmsnorm_add_and_norm_launch(
    const float* partials, std::int32_t ks, float alpha, const Tensor& w, const Tensor* dir,
    float strength, float eps, float next_eps, bool unit_offset, Tensor& res, const Tensor& next_w,
    Tensor& norm_out, cudaStream_t stream);
} // namespace detail

namespace {

bool aligned16(const void* ptr) noexcept {
    return (reinterpret_cast<std::uintptr_t>(ptr) & 15U) == 0U;
}

void require_direction(const Tensor& unit_vec_fp32, std::int32_t d, const char* op) {
    if (unit_vec_fp32.dtype != DType::FP32 || !unit_vec_fp32.is_contiguous() ||
        unit_vec_fp32.data == nullptr || unit_vec_fp32.ne[0] != d ||
        unit_vec_fp32.ne[1] != 1 || unit_vec_fp32.ne[2] != 1 || unit_vec_fp32.ne[3] != 1) {
        throw std::invalid_argument(std::string(op) +
                                    ": direction must be contiguous FP32 [D]");
    }
}

} // namespace

void directional_ablate_inplace(Tensor& x, const Tensor& unit_vec_fp32, float strength,
                                cudaStream_t stream) {
    if (!std::isfinite(strength)) {
        throw std::invalid_argument("directional_ablate_inplace: strength must be finite");
    }
    if (x.dtype != DType::BF16 && x.dtype != DType::FP32) {
        throw std::invalid_argument("directional_ablate_inplace: x must be BF16 or FP32");
    }
    if (!x.is_contiguous()) {
        throw std::invalid_argument("directional_ablate_inplace: x must be contiguous");
    }
    const std::int64_t total = x.numel();
    if (total == 0) { return; }
    if (x.data == nullptr || x.ne[0] <= 0) {
        throw std::invalid_argument("directional_ablate_inplace: invalid x tensor");
    }
    const std::int64_t rows = total / x.ne[0];
    if (rows > std::numeric_limits<int>::max()) {
        throw std::overflow_error("directional_ablate_inplace: row count exceeds CUDA grid limit");
    }
    require_direction(unit_vec_fp32, x.ne[0], "directional_ablate_inplace");
    if (strength == 0.0F) { return; }
    detail::directional_ablate_inplace_launch(x, unit_vec_fp32, strength, stream);
}

void directional_ablate_rmsnorm_add(const Tensor& x, const Tensor& norm_weight,
                                    const Tensor* unit_vec_fp32, float strength, float eps,
                                    bool unit_offset, Tensor& residual, cudaStream_t stream) {
    const bool has_dir =
        unit_vec_fp32 != nullptr && unit_vec_fp32->data != nullptr && strength != 0.0F;
    if (!std::isfinite(strength)) {
        throw std::invalid_argument("directional_ablate_rmsnorm_add: strength must be finite");
    }
    if (!has_dir && x.dtype == DType::BF16 && residual.dtype == DType::BF16) {
        rmsnorm_add(x, norm_weight, eps, unit_offset, residual, stream);
        return;
    }
    if ((x.dtype != DType::BF16 && x.dtype != DType::FP32) ||
        (residual.dtype != DType::BF16 && residual.dtype != DType::FP32) ||
        norm_weight.dtype != DType::BF16) {
        throw std::invalid_argument(
            "directional_ablate_rmsnorm_add: x/residual must be BF16/FP32 and norm_weight BF16");
    }
    if (!(eps > 0.0F) || !std::isfinite(eps)) {
        throw std::invalid_argument(
            "directional_ablate_rmsnorm_add: eps must be positive and finite");
    }
    for (int d = 0; d < 4; ++d) {
        if (x.ne[d] != residual.ne[d]) {
            throw std::invalid_argument(
                "directional_ablate_rmsnorm_add: x/residual shapes must match");
        }
    }
    const std::int64_t total = x.numel();
    if (total == 0) { return; }
    if (!x.is_contiguous() || !residual.is_contiguous() || !norm_weight.is_contiguous() ||
        x.data == nullptr || residual.data == nullptr || norm_weight.data == nullptr ||
        x.data == residual.data || x.ne[0] <= 0 || norm_weight.ne[0] != x.ne[0] ||
        norm_weight.ne[1] != 1 || norm_weight.ne[2] != 1 || norm_weight.ne[3] != 1) {
        throw std::invalid_argument(
            "directional_ablate_rmsnorm_add: invalid tensor shapes, contiguity, or aliasing");
    }
    const std::int64_t rows = total / x.ne[0];
    if (rows > std::numeric_limits<int>::max()) {
        throw std::overflow_error(
            "directional_ablate_rmsnorm_add: row count exceeds CUDA grid limit");
    }
    if (has_dir) {
        require_direction(*unit_vec_fp32, x.ne[0], "directional_ablate_rmsnorm_add");
    }
    detail::directional_ablate_rmsnorm_add_launch(x, norm_weight, has_dir ? unit_vec_fp32 : nullptr,
                                                strength, eps, unit_offset, residual, stream);
}

void directional_ablate_rmsnorm_add_and_norm(const Tensor& x, const Tensor& norm_weight,
                                             const Tensor* unit_vec_fp32, float strength,
                                             float eps, bool unit_offset, Tensor& residual,
                                             const Tensor& next_norm_weight, Tensor& norm_out,
                                             cudaStream_t stream, float next_rms_epsilon) {
    if (!std::isfinite(strength)) {
        throw std::invalid_argument("directional_ablate_rmsnorm_add_and_norm: strength must be finite");
    }
    const float next_eps = (next_rms_epsilon < 0.0F) ? eps : next_rms_epsilon;
    if (!(next_eps > 0.0F) || !std::isfinite(next_eps)) {
        throw std::invalid_argument(
            "directional_ablate_rmsnorm_add_and_norm: next_rms_epsilon must be positive and finite");
    }
    const bool has_dir =
        unit_vec_fp32 != nullptr && unit_vec_fp32->data != nullptr && strength != 0.0F;
    if (x.numel() == 0) { return; }
    const std::int32_t d    = x.ne[0];
    const std::int64_t rows = x.numel() / d;
    if (has_dir) {
        require_direction(*unit_vec_fp32, d, "directional_ablate_rmsnorm_add_and_norm");
    }
    if (rows > std::numeric_limits<int>::max()) {
        throw std::overflow_error("directional_ablate_rmsnorm_add_and_norm: row count overflow");
    }
    if (x.dtype == DType::BF16 && residual.dtype == DType::BF16 &&
        norm_out.dtype == DType::BF16 && norm_weight.dtype == DType::BF16 &&
        next_norm_weight.dtype == DType::BF16 && x.is_contiguous() && residual.is_contiguous() &&
        norm_out.is_contiguous() && norm_weight.is_contiguous() &&
        next_norm_weight.is_contiguous()) {
        detail::directional_ablate_rmsnorm_add_and_norm_launch(
            x, norm_weight, has_dir ? unit_vec_fp32 : nullptr, strength, eps, next_eps, unit_offset,
            residual, next_norm_weight, norm_out, stream);
        return;
    }
    directional_ablate_rmsnorm_add(x, norm_weight, unit_vec_fp32, strength, eps, unit_offset,
                                   residual, stream);
    rmsnorm(residual, next_norm_weight, next_eps, unit_offset, norm_out, stream);
}

void directional_ablate_reduce_ks_rmsnorm_add(const float* partials, std::int32_t ks, float alpha,
                                              const Tensor& norm_weight,
                                              const Tensor* unit_vec_fp32, float strength,
                                              float eps, bool unit_offset, Tensor& residual,
                                              cudaStream_t stream) {
    if (!std::isfinite(strength) || !std::isfinite(alpha)) {
        throw std::invalid_argument("directional_ablate_reduce_ks_rmsnorm_add: non-finite scalar");
    }
    if (!(eps > 0.0F) || !std::isfinite(eps)) {
        throw std::invalid_argument(
            "directional_ablate_reduce_ks_rmsnorm_add: eps must be positive and finite");
    }
    if (residual.numel() == 0) { return; }
    const std::int32_t d = residual.ne[0];
    if (partials == nullptr || (ks != 3 && ks != 4 && ks != 6) ||
        residual.dtype != DType::BF16 || norm_weight.dtype != DType::BF16 ||
        !residual.is_contiguous() || !norm_weight.is_contiguous() ||
        residual.data == nullptr || norm_weight.data == nullptr ||
        !aligned16(partials) || !aligned16(residual.data) || !aligned16(norm_weight.data) ||
        d <= 0 || (d % 8) != 0 || d > 8192 || norm_weight.ne[0] != d) {
        throw std::invalid_argument("directional_ablate_reduce_ks_rmsnorm_add: invalid arguments");
    }
    const bool has_dir =
        unit_vec_fp32 != nullptr && unit_vec_fp32->data != nullptr && strength != 0.0F;
    if (has_dir) {
        require_direction(*unit_vec_fp32, d, "directional_ablate_reduce_ks_rmsnorm_add");
        if (!aligned16(unit_vec_fp32->data)) {
            throw std::invalid_argument(
                "directional_ablate_reduce_ks_rmsnorm_add: direction must be 16-byte aligned");
        }
    }
    detail::directional_ablate_reduce_ks_rmsnorm_add_launch(
        partials, ks, alpha, norm_weight, has_dir ? unit_vec_fp32 : nullptr, strength, eps,
        unit_offset, residual, stream);
}

void directional_ablate_reduce_ks_rmsnorm_add_and_norm(
    const float* partials, std::int32_t ks, float alpha, const Tensor& norm_weight,
    const Tensor* unit_vec_fp32, float strength, float eps, bool unit_offset, Tensor& residual,
    const Tensor& next_norm_weight, Tensor& norm_out, cudaStream_t stream, float next_rms_epsilon) {
    if (!std::isfinite(strength) || !std::isfinite(alpha)) {
        throw std::invalid_argument(
            "directional_ablate_reduce_ks_rmsnorm_add_and_norm: non-finite scalar");
    }
    const float next_eps = (next_rms_epsilon < 0.0F) ? eps : next_rms_epsilon;
    if (!(eps > 0.0F) || !std::isfinite(eps) || !(next_eps > 0.0F) || !std::isfinite(next_eps)) {
        throw std::invalid_argument(
            "directional_ablate_reduce_ks_rmsnorm_add_and_norm: eps must be positive and finite");
    }
    if (residual.numel() == 0) { return; }
    const std::int32_t d = residual.ne[0];
    if (partials == nullptr || (ks != 3 && ks != 4 && ks != 6) ||
        residual.dtype != DType::BF16 || norm_weight.dtype != DType::BF16 ||
        next_norm_weight.dtype != DType::BF16 || norm_out.dtype != DType::BF16 ||
        !residual.is_contiguous() || !norm_weight.is_contiguous() ||
        !next_norm_weight.is_contiguous() || !norm_out.is_contiguous() ||
        residual.data == nullptr || norm_weight.data == nullptr ||
        next_norm_weight.data == nullptr || norm_out.data == nullptr ||
        !aligned16(partials) || !aligned16(residual.data) || !aligned16(norm_weight.data) ||
        !aligned16(next_norm_weight.data) || !aligned16(norm_out.data) ||
        d <= 0 || (d % 8) != 0 || d > 8192 || norm_weight.ne[0] != d ||
        next_norm_weight.ne[0] != d || norm_out.numel() != residual.numel() ||
        norm_out.ne[0] != d) {
        throw std::invalid_argument(
            "directional_ablate_reduce_ks_rmsnorm_add_and_norm: invalid arguments");
    }
    const bool has_dir =
        unit_vec_fp32 != nullptr && unit_vec_fp32->data != nullptr && strength != 0.0F;
    if (has_dir) {
        require_direction(*unit_vec_fp32, d, "directional_ablate_reduce_ks_rmsnorm_add_and_norm");
        if (!aligned16(unit_vec_fp32->data)) {
            throw std::invalid_argument(
                "directional_ablate_reduce_ks_rmsnorm_add_and_norm: direction must be 16-byte aligned");
        }
    }
    detail::directional_ablate_reduce_ks_rmsnorm_add_and_norm_launch(
        partials, ks, alpha, norm_weight, has_dir ? unit_vec_fp32 : nullptr, strength, eps,
        next_eps, unit_offset, residual, next_norm_weight, norm_out, stream);
}

} // namespace sinfer::ops
