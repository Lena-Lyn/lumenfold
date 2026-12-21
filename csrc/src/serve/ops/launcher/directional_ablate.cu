#include "core/device.h"
#include "core/tensor.h"
#include "ops/kernel/directional_ablate.cuh"
#include "ops/launcher/rmsnorm.h"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>

namespace sinfer::ops::detail {
namespace {

bool aligned_ptr(const void* ptr, std::uintptr_t align) {
    return (reinterpret_cast<std::uintptr_t>(ptr) & (align - 1U)) == 0U;
}

bool ablate_cluster_enabled() noexcept {
    static const bool enabled = [] {
        const char* raw = std::getenv("LUMENFOLD_ABLATE_CLUSTER");
        return !(raw != nullptr && raw[0] == '0' && raw[1] == '\0');
    }();
    return enabled;
}

bool ablate_sm90_supported() noexcept {
    static std::atomic<int> cached_major[32]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { return false; }
    if (dev >= 0 && dev < 32) {
        int m = cached_major[dev].load(std::memory_order_relaxed);
        if (m == 0) {
            int major = 0;
            if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) !=
                cudaSuccess) {
                return false;
            }
            cached_major[dev].store(major, std::memory_order_relaxed);
            m = major;
        }
        return m >= 9;
    }
    int major = 0;
    return cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
           major >= 9;
}

template <class... KernelArgs, class... CallArgs>
cudaError_t launch_cluster_pdl(std::int64_t rows, int cluster_n, int block_threads,
                               cudaStream_t stream, void (*kernel)(KernelArgs...),
                               CallArgs&&... args) {
    cudaLaunchAttribute attrs[2]{};
    int num_attrs                   = 0;
    attrs[num_attrs].id             = cudaLaunchAttributeClusterDimension;
    attrs[num_attrs].val.clusterDim = {static_cast<unsigned>(cluster_n), 1U, 1U};
    ++num_attrs;
    if (sinfer::pdl::pdl_supported()) {
        attrs[num_attrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[num_attrs].val.programmaticStreamSerializationAllowed = 1;
        ++num_attrs;
    }
    cudaLaunchConfig_t config{};
    config.gridDim          = dim3(static_cast<unsigned>(rows * cluster_n));
    config.blockDim         = dim3(static_cast<unsigned>(block_threads));
    config.dynamicSmemBytes = 0;
    config.stream           = stream;
    config.attrs            = attrs;
    config.numAttrs         = static_cast<unsigned>(num_attrs);
    return cudaLaunchKernelEx(&config, kernel, std::forward<CallArgs>(args)...);
}

template <int KS, bool WithNextNorm, bool UnitOffset, bool HasDir, int ClusterN, int Block>
bool ablate_cluster_kernel_ready(cudaStream_t stream) noexcept {
    static std::atomic<int> cached_ok[32]{}; // 0 = unknown, 1 = no, 2 = yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (dev >= 0 && dev < 32) {
        const int state = cached_ok[dev].load(std::memory_order_acquire);
        if (state == 2) { return true; }
        if (state == 1) { return false; }
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamGetCaptureInfo(stream, &cap, nullptr) != cudaSuccess) {
        (void)cudaGetLastError();
        cap = cudaStreamCaptureStatusNone;
    }
    const auto kernel =
        directional_ablate_cluster_vec8_kernel<KS, WithNextNorm, UnitOffset, HasDir, ClusterN, Block>;
    cudaFuncAttributes fa{};
    const cudaError_t attr_err = cudaFuncGetAttributes(&fa, kernel);
    if (attr_err != cudaSuccess) {
        (void)cudaGetLastError();
        if (cap == cudaStreamCaptureStatusNone && dev >= 0 && dev < 32) {
            cached_ok[dev].store(1, std::memory_order_release);
        }
        return false;
    }
    if (fa.ptxVersion < 90 || fa.binaryVersion < 90) {
        if (dev >= 0 && dev < 32) { cached_ok[dev].store(1, std::memory_order_release); }
        return false;
    }
    if (cap == cudaStreamCaptureStatusNone) {
        if (cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) !=
            cudaSuccess) {
            (void)cudaGetLastError();
        }
    }
    cudaLaunchConfig_t occ_cfg{};
    occ_cfg.gridDim  = dim3(static_cast<unsigned>(ClusterN), 1U, 1U);
    occ_cfg.blockDim = dim3(static_cast<unsigned>(Block), 1U, 1U);
    int max_cluster  = 0;
    const cudaError_t occ_err =
        cudaOccupancyMaxPotentialClusterSize(&max_cluster, kernel, &occ_cfg);
    if (occ_err != cudaSuccess) {
        (void)cudaGetLastError();
        if (cap == cudaStreamCaptureStatusNone && dev >= 0 && dev < 32) {
            cached_ok[dev].store(1, std::memory_order_release);
        }
        return false;
    }
    const bool ok = max_cluster >= ClusterN;
    if (dev >= 0 && dev < 32) {
        cached_ok[dev].store(ok ? 2 : 1, std::memory_order_release);
    }
    return ok;
}

template <int KS, bool WithNextNorm, bool UnitOffset, bool HasDir>
void launch_bf16_vec8_or_cluster(const __nv_bfloat16* x_ptr, const float* partials, float alpha,
                                 const __nv_bfloat16* w_ptr, const float* v_ptr, float strength,
                                 float eps, float next_eps, __nv_bfloat16* r_ptr,
                                 const __nv_bfloat16* nw_ptr, __nv_bfloat16* o_ptr, std::int32_t d,
                                 std::int64_t rows, cudaStream_t stream) {
    if (ablate_cluster_enabled() && ablate_sm90_supported() && rows <= 40 && d <= 8192) {
        if (rows <= 20 &&
            ablate_cluster_kernel_ready<KS, WithNextNorm, UnitOffset, HasDir, 8, 128>(stream)) {
            CUDA_CHECK(launch_cluster_pdl(
                rows, 8, 128, stream,
                directional_ablate_cluster_vec8_kernel<KS, WithNextNorm, UnitOffset, HasDir, 8, 128>,
                x_ptr, partials, alpha, w_ptr, v_ptr, strength, eps, next_eps, r_ptr, nw_ptr, o_ptr,
                d, rows));
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        if (ablate_cluster_kernel_ready<KS, WithNextNorm, UnitOffset, HasDir, 4, 256>(stream)) {
            CUDA_CHECK(launch_cluster_pdl(
                rows, 4, 256, stream,
                directional_ablate_cluster_vec8_kernel<KS, WithNextNorm, UnitOffset, HasDir, 4, 256>,
                x_ptr, partials, alpha, w_ptr, v_ptr, strength, eps, next_eps, r_ptr, nw_ptr, o_ptr,
                d, rows));
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    if constexpr (KS == 0) {
        if constexpr (WithNextNorm) {
            CUDA_CHECK(sinfer::pdl::launch_dependent(
                {dim3(static_cast<unsigned>(rows)), dim3(512), 0, stream},
                directional_ablate_rmsnorm_add_and_norm_1pass_vec8_kernel<UnitOffset, HasDir, 512, 2>,
                x_ptr, w_ptr, v_ptr, strength, eps, next_eps, r_ptr, nw_ptr, o_ptr, d, rows));
        } else {
            CUDA_CHECK(sinfer::pdl::launch_dependent(
                {dim3(static_cast<unsigned>(rows)), dim3(512), 0, stream},
                directional_ablate_rmsnorm_add_1pass_vec8_kernel<__nv_bfloat16, UnitOffset, HasDir, 512, 2>,
                x_ptr, w_ptr, v_ptr, strength, eps, r_ptr, d, rows));
        }
    } else {
        CUDA_CHECK(sinfer::pdl::launch_dependent(
            {dim3(static_cast<unsigned>(rows)), dim3(512), 0, stream},
            directional_ablate_reduce_ks_1pass_vec8_kernel<KS, WithNextNorm, UnitOffset, HasDir, 512, 2>,
            x_ptr, partials, alpha, w_ptr, v_ptr, strength, eps, next_eps, r_ptr, nw_ptr, o_ptr, d,
            rows));
    }
    CUDA_CHECK(cudaGetLastError());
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
            if constexpr (sizeof(ResT) == 2) {
                launch_bf16_vec8_or_cluster<0, false, UnitOffset, HasDir>(
                    x_ptr, nullptr, 1.0F, w_ptr, v_ptr, strength, eps, eps, r_ptr, nullptr, nullptr,
                    d, rows, stream);
            } else {
                CUDA_CHECK(sinfer::pdl::launch_dependent(
                    {dim3(static_cast<unsigned>(rows)), dim3(512), 0, stream},
                    directional_ablate_rmsnorm_add_1pass_vec8_kernel<ResT, UnitOffset, HasDir, 512, 2>,
                    x_ptr, w_ptr, v_ptr, strength, eps, r_ptr, d, rows));
                CUDA_CHECK(cudaGetLastError());
            }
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

template <bool WithNextNorm>
void dispatch_reduce_ks_impl(const float* partials, std::int32_t ks, float alpha, const Tensor& w,
                             const Tensor* dir, float strength, float eps, float next_eps,
                             bool unit_offset, Tensor& res, const Tensor* next_w, Tensor* norm_out,
                             cudaStream_t stream) {
    const std::int32_t d    = res.ne[0];
    const std::int64_t rows = res.numel() / d;
    const bool has_dir      = dir != nullptr && dir->data != nullptr && strength != 0.0F;
    const auto* w_ptr       = static_cast<const __nv_bfloat16*>(w.data);
    const auto* nw_ptr      = WithNextNorm ? static_cast<const __nv_bfloat16*>(next_w->data) : nullptr;
    const auto* v_ptr       = has_dir ? static_cast<const float*>(dir->data) : nullptr;
    auto* r_ptr             = static_cast<__nv_bfloat16*>(res.data);
    auto* o_ptr             = WithNextNorm ? static_cast<__nv_bfloat16*>(norm_out->data) : nullptr;
    const auto run_ks = [&]<int KS>() {
        if (unit_offset) {
            if (has_dir) {
                launch_bf16_vec8_or_cluster<KS, WithNextNorm, true, true>(
                    nullptr, partials, alpha, w_ptr, v_ptr, strength, eps, next_eps, r_ptr, nw_ptr,
                    o_ptr, d, rows, stream);
            } else {
                launch_bf16_vec8_or_cluster<KS, WithNextNorm, true, false>(
                    nullptr, partials, alpha, w_ptr, nullptr, strength, eps, next_eps, r_ptr,
                    nw_ptr, o_ptr, d, rows, stream);
            }
        } else if (has_dir) {
            launch_bf16_vec8_or_cluster<KS, WithNextNorm, false, true>(
                nullptr, partials, alpha, w_ptr, v_ptr, strength, eps, next_eps, r_ptr, nw_ptr,
                o_ptr, d, rows, stream);
        } else {
            launch_bf16_vec8_or_cluster<KS, WithNextNorm, false, false>(
                nullptr, partials, alpha, w_ptr, nullptr, strength, eps, next_eps, r_ptr, nw_ptr,
                o_ptr, d, rows, stream);
        }
    };
    switch (ks) {
    case 3: run_ks.template operator()<3>(); break;
    case 4: run_ks.template operator()<4>(); break;
    case 6: run_ks.template operator()<6>(); break;
    default:
        throw std::invalid_argument("directional_ablate_reduce_ks: unsupported ks (expected 3, 4, or 6)");
    }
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
                launch_bf16_vec8_or_cluster<0, true, true, true>(
                    x_ptr, nullptr, 1.0F, w_ptr, v_ptr, strength, eps, next_eps, r_ptr, nw_ptr,
                    o_ptr, d, rows, stream);
            } else {
                launch_bf16_vec8_or_cluster<0, true, true, false>(
                    x_ptr, nullptr, 1.0F, w_ptr, nullptr, strength, eps, next_eps, r_ptr, nw_ptr,
                    o_ptr, d, rows, stream);
            }
        } else if (has_dir) {
            launch_bf16_vec8_or_cluster<0, true, false, true>(
                x_ptr, nullptr, 1.0F, w_ptr, v_ptr, strength, eps, next_eps, r_ptr, nw_ptr, o_ptr,
                d, rows, stream);
        } else {
            launch_bf16_vec8_or_cluster<0, true, false, false>(
                x_ptr, nullptr, 1.0F, w_ptr, nullptr, strength, eps, next_eps, r_ptr, nw_ptr, o_ptr,
                d, rows, stream);
        }
        return;
    }
    directional_ablate_rmsnorm_add_launch(x, w, dir, strength, eps, unit_offset, res, stream);
    rmsnorm_launch(res, next_w, next_eps, unit_offset, nullptr, norm_out, stream);
}

void directional_ablate_reduce_ks_rmsnorm_add_launch(const float* partials, std::int32_t ks,
                                                     float alpha, const Tensor& w,
                                                     const Tensor* dir, float strength, float eps,
                                                     bool unit_offset, Tensor& res,
                                                     cudaStream_t stream) {
    dispatch_reduce_ks_impl<false>(partials, ks, alpha, w, dir, strength, eps, eps, unit_offset,
                                   res, nullptr, nullptr, stream);
}

void directional_ablate_reduce_ks_rmsnorm_add_and_norm_launch(
    const float* partials, std::int32_t ks, float alpha, const Tensor& w, const Tensor* dir,
    float strength, float eps, float next_eps, bool unit_offset, Tensor& res, const Tensor& next_w,
    Tensor& norm_out, cudaStream_t stream) {
    dispatch_reduce_ks_impl<true>(partials, ks, alpha, w, dir, strength, eps, next_eps, unit_offset,
                                  res, &next_w, &norm_out, stream);
}

} // namespace sinfer::ops::detail
