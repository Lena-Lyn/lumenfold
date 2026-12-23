#include "ops/launcher/dflash_io.h"

#include "core/device.h"

#include <stdexcept>

namespace sinfer::ops::detail {
namespace {

__device__ __forceinline__ std::uint32_t load_sys_u32(const std::uint32_t* p) {
    std::uint32_t v;
#if __CUDA_ARCH__ >= 700
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
#else
    asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
#endif
    return v;
}

__device__ __forceinline__ void store_sys_relaxed_u32(std::uint32_t* p, std::uint32_t v) {
#if __CUDA_ARCH__ >= 700
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
    *reinterpret_cast<volatile std::uint32_t*>(p) = v;
#endif
}

__device__ __forceinline__ void store_sys_release_u64(std::uint64_t* p, std::uint64_t v) {
#if __CUDA_ARCH__ >= 700
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
#else
    __threadfence_system();
    *reinterpret_cast<volatile std::uint64_t*>(p) = v;
#endif
}

__device__ __forceinline__ std::uint64_t load_sys_acquire_u64(const std::uint64_t* p) {
#if __CUDA_ARCH__ >= 700
    std::uint64_t v;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
#else
    __threadfence_system();
    return *reinterpret_cast<const volatile std::uint64_t*>(p);
#endif
}

__global__ void __launch_bounds__(32)
    dflash_doorbell_set_cond_kernel(std::uint64_t* __restrict__ cmd_mapped,
                                    std::uint64_t* __restrict__ ack_mapped,
                                    std::uint64_t* __restrict__ exited_mapped,
                                    std::uint64_t* __restrict__ dev_expected_seq,
                                    unsigned long long cond_handle_raw,
                                    std::uint64_t timeout_cycles) {
    if (threadIdx.x != 0) { return; }
    const std::uint64_t expected = *dev_expected_seq;
    const std::uint64_t t0       = static_cast<std::uint64_t>(clock64());
    while (true) {
        const std::uint64_t cmd = load_sys_acquire_u64(cmd_mapped);
        if (cmd == 0ULL) {
            __threadfence_system();
            store_sys_release_u64(exited_mapped, 1ULL);
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
            cudaGraphSetConditional(static_cast<cudaGraphConditionalHandle>(cond_handle_raw), 0U);
#endif
            return;
        }
        if (cmd >= expected) {
            *dev_expected_seq = cmd + 1ULL;
            __threadfence_system();
            store_sys_release_u64(ack_mapped, cmd);
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
            cudaGraphSetConditional(static_cast<cudaGraphConditionalHandle>(cond_handle_raw), 1U);
#endif
            return;
        }
        if ((static_cast<std::uint64_t>(clock64()) - t0) >= timeout_cycles) {
            __threadfence_system();
            store_sys_release_u64(exited_mapped, 2ULL);
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
            cudaGraphSetConditional(static_cast<cudaGraphConditionalHandle>(cond_handle_raw), 0U);
#endif
            return;
        }
#if __CUDA_ARCH__ >= 700
        __nanosleep(128U);
#endif
    }
}

__global__ void __launch_bounds__(128)
    dflash_copy_ingress_mapped_kernel(std::uint8_t* __restrict__ dst_base,
                                      const std::uint8_t* __restrict__ src_base,
                                      DFlashIngressCopyLayout layout, std::int32_t batch_size,
                                      std::int32_t width) {
    const std::uint32_t b          = static_cast<std::uint32_t>(batch_size);
    const std::uint32_t bw         = b * static_cast<std::uint32_t>(width);
    const std::uint32_t samp_words = b * (layout.sampling_bytes >> 2);
    // Flat index over the 9 [B] int32 arrays + [B*W] rope + [B] SamplingConfig keeps B=1 in 1 TLP wave.
    const std::uint32_t total = 9U * b + bw + samp_words;
    for (std::uint32_t idx = threadIdx.x; idx < total; idx += blockDim.x) {
        if (idx < 9U * b) {
            const std::uint32_t arr = idx / b;
            const std::uint32_t row = idx - arr * b;
            std::uint32_t off       = 0;
            switch (arr) {
            case 0: off = layout.anchors_off; break;
            case 1: off = layout.exec_frontiers_off; break;
            case 2: off = layout.ctx_frontiers_off; break;
            case 3: off = layout.proposal_extents_off; break;
            case 4: off = layout.target_valid_cols_off; break;
            case 5: off = layout.text_kv_rows_off; break;
            case 6: off = layout.dflash_kv_rows_off; break;
            case 7: off = layout.lanes_off; break;
            default: off = layout.lora_slots_off; break;
            }
            const auto* src = reinterpret_cast<const std::uint32_t*>(src_base + off) + row;
            auto* dst       = reinterpret_cast<std::uint32_t*>(dst_base + off) + row;
            *dst            = load_sys_u32(src);
        } else if (idx < 9U * b + bw) {
            const std::uint32_t j = idx - 9U * b;
            const auto* src =
                reinterpret_cast<const std::uint32_t*>(src_base + layout.target_rope_off) + j;
            auto* dst = reinterpret_cast<std::uint32_t*>(dst_base + layout.target_rope_off) + j;
            *dst      = load_sys_u32(src);
        } else {
            const std::uint32_t j = idx - (9U * b + bw);
            const auto* src =
                reinterpret_cast<const std::uint32_t*>(src_base + layout.sampling_off) + j;
            auto* dst = reinterpret_cast<std::uint32_t*>(dst_base + layout.sampling_off) + j;
            *dst      = load_sys_u32(src);
        }
    }
}

__global__ void __launch_bounds__(128)
    dflash_copy_bytes_mapped_kernel(std::uint32_t* __restrict__ dst,
                                    const std::uint32_t* __restrict__ src, std::uint32_t words) {
    for (std::uint32_t i = threadIdx.x; i < words; i += blockDim.x) { dst[i] = load_sys_u32(src + i); }
}

__global__ void __launch_bounds__(128)
    dflash_store_mapped_bytes_kernel(std::uint32_t* __restrict__ dst,
                                     const std::uint32_t* __restrict__ src, std::uint32_t words) {
    for (std::uint32_t i = threadIdx.x; i < words; i += blockDim.x) {
        store_sys_relaxed_u32(dst + i, src[i]);
    }
    __threadfence_system();
}

__global__ void __launch_bounds__(128)
    dflash_store_egress_mapped_kernel(std::uint8_t* __restrict__ dst_base,
                                      const std::uint8_t* __restrict__ src_base,
                                      DFlashEgressCopyLayout layout, std::int32_t batch_size,
                                      std::int32_t width, bool include_logprobs,
                                      const float* __restrict__ solo_d_conf,
                                      float* __restrict__ solo_h_conf_mapped,
                                      std::int32_t solo_k_eff, std::uint64_t* __restrict__ dev_epoch,
                                      std::uint64_t* __restrict__ host_epoch_mapped) {
    const std::uint32_t b          = static_cast<std::uint32_t>(batch_size);
    const std::uint32_t bw         = b * static_cast<std::uint32_t>(width);
    const std::uint32_t tok_off    = layout.licensed_tokens_off;
    const std::uint32_t cnt_off    = layout.licensed_counts_off;
    const std::uint32_t acc_off    = layout.accepted_drafts_off;
    const std::uint32_t score_off  = layout.scores_off;
    const std::uint32_t score_w    = include_logprobs ? bw * (layout.score_bytes >> 2) : 0U;
    const std::uint32_t conf_w     = (solo_d_conf != nullptr && solo_h_conf_mapped != nullptr &&
                                      solo_k_eff > 0)
                                         ? static_cast<std::uint32_t>(solo_k_eff)
                                         : 0U;
    const std::uint32_t total = bw + b + b + score_w + conf_w;
    for (std::uint32_t idx = threadIdx.x; idx < total; idx += blockDim.x) {
        if (idx < bw) {
            store_sys_relaxed_u32(
                reinterpret_cast<std::uint32_t*>(dst_base + tok_off) + idx,
                reinterpret_cast<const std::uint32_t*>(src_base + tok_off)[idx]);
        } else if (idx < bw + b) {
            const std::uint32_t r = idx - bw;
            store_sys_relaxed_u32(
                reinterpret_cast<std::uint32_t*>(dst_base + cnt_off) + r,
                reinterpret_cast<const std::uint32_t*>(src_base + cnt_off)[r]);
        } else if (idx < bw + 2U * b) {
            const std::uint32_t r = idx - (bw + b);
            store_sys_relaxed_u32(
                reinterpret_cast<std::uint32_t*>(dst_base + acc_off) + r,
                reinterpret_cast<const std::uint32_t*>(src_base + acc_off)[r]);
        } else if (idx < bw + 2U * b + score_w) {
            const std::uint32_t j = idx - (bw + 2U * b);
            store_sys_relaxed_u32(
                reinterpret_cast<std::uint32_t*>(dst_base + score_off) + j,
                reinterpret_cast<const std::uint32_t*>(src_base + score_off)[j]);
        } else {
            const std::uint32_t j = idx - (bw + 2U * b + score_w);
            store_sys_relaxed_u32(
                reinterpret_cast<std::uint32_t*>(solo_h_conf_mapped + j),
                __float_as_uint(solo_d_conf[j]));
        }
    }
    __threadfence_system();
    if (dev_epoch != nullptr && host_epoch_mapped != nullptr) {
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence_system();
            const std::uint64_t next = (*dev_epoch) + 1ULL;
            *dev_epoch               = next;
            store_sys_release_u64(host_epoch_mapped, next);
        }
    }
}

__device__ __forceinline__ void copy_row_bytes(std::uint8_t* __restrict__ dst,
                                               const std::uint8_t* __restrict__ src,
                                               std::size_t bytes) {
    const bool vec16 =
        ((reinterpret_cast<std::uintptr_t>(dst) | reinterpret_cast<std::uintptr_t>(src) | bytes) &
         15U) == 0U;
    if (vec16) {
        const std::size_t n = bytes >> 4;
        auto* d             = reinterpret_cast<uint4*>(dst);
        const auto* s       = reinterpret_cast<const uint4*>(src);
        for (std::size_t i = threadIdx.x; i < n; i += blockDim.x) { d[i] = s[i]; }
    } else {
        const std::size_t n = bytes >> 1;
        auto* d             = reinterpret_cast<std::uint16_t*>(dst);
        const auto* s       = reinterpret_cast<const std::uint16_t*>(src);
        for (std::size_t i = threadIdx.x; i < n; i += blockDim.x) { d[i] = s[i]; }
    }
}

__global__ void __launch_bounds__(256)
    dflash_pack_proposal_cols_kernel(std::uint8_t* __restrict__ dst,
                                     const std::uint8_t* __restrict__ src,
                                     std::size_t hidden_bytes, std::int32_t k) {
    const std::size_t b     = static_cast<std::size_t>(blockIdx.x);
    const std::size_t c     = static_cast<std::size_t>(blockIdx.y);
    const std::size_t ku    = static_cast<std::size_t>(k);
    const std::size_t width = ku + 1U;
    const std::uint8_t* s   = src + (b * width + (c + 1U)) * hidden_bytes;
    std::uint8_t* d         = dst + (b * ku + c) * hidden_bytes;
    copy_row_bytes(d, s, hidden_bytes);
}

__global__ void __launch_bounds__(256)
    dflash_split_qkv_rows_kernel(const std::uint8_t* __restrict__ src_packed,
                                 std::uint8_t* __restrict__ q_dst, std::uint8_t* __restrict__ k_dst,
                                 std::uint8_t* __restrict__ v_dst, std::size_t q_bytes,
                                 std::size_t k_bytes, std::size_t v_bytes) {
    const std::size_t col    = static_cast<std::size_t>(blockIdx.x);
    const std::size_t spitch = q_bytes + k_bytes + v_bytes;
    const std::uint8_t* s    = src_packed + col * spitch;
    copy_row_bytes(q_dst + col * q_bytes, s, q_bytes);
    copy_row_bytes(k_dst + col * k_bytes, s + q_bytes, k_bytes);
    copy_row_bytes(v_dst + col * v_bytes, s + q_bytes + k_bytes, v_bytes);
}

} // namespace

void dflash_pack_proposal_cols_launch(void* dst_bf16, const void* src_bf16, std::int32_t hidden,
                                      std::int32_t k, std::int32_t batch_size,
                                      cudaStream_t stream) {
    if (dst_bf16 == nullptr || src_bf16 == nullptr || hidden <= 0 || k <= 0 || batch_size <= 0) {
        throw std::invalid_argument("dflash_pack_proposal_cols_launch: invalid arguments");
    }
    const dim3 grid(static_cast<unsigned>(batch_size), static_cast<unsigned>(k));
    dflash_pack_proposal_cols_kernel<<<grid, 256, 0, stream>>>(
        static_cast<std::uint8_t*>(dst_bf16), static_cast<const std::uint8_t*>(src_bf16),
        static_cast<std::size_t>(hidden) * sizeof(std::uint16_t), k);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_split_qkv_rows_launch(const void* src_packed_bf16, void* q_bf16, void* k_bf16,
                                  void* v_bf16, std::int32_t q_rows, std::int32_t k_rows,
                                  std::int32_t v_rows, std::int32_t cols, cudaStream_t stream) {
    if (src_packed_bf16 == nullptr || q_bf16 == nullptr || k_bf16 == nullptr || v_bf16 == nullptr ||
        q_rows <= 0 || k_rows <= 0 || v_rows <= 0 || cols <= 0) {
        throw std::invalid_argument("dflash_split_qkv_rows_launch: invalid arguments");
    }
    dflash_split_qkv_rows_kernel<<<static_cast<unsigned>(cols), 256, 0, stream>>>(
        static_cast<const std::uint8_t*>(src_packed_bf16), static_cast<std::uint8_t*>(q_bf16),
        static_cast<std::uint8_t*>(k_bf16), static_cast<std::uint8_t*>(v_bf16),
        static_cast<std::size_t>(q_rows) * sizeof(std::uint16_t),
        static_cast<std::size_t>(k_rows) * sizeof(std::uint16_t),
        static_cast<std::size_t>(v_rows) * sizeof(std::uint16_t));
    CUDA_CHECK(cudaGetLastError());
}

void dflash_copy_ingress_mapped_launch(void* dst_dev, const void* src_mapped_dev,
                                       DFlashIngressCopyLayout layout, std::int32_t batch_size,
                                       std::int32_t width, cudaStream_t stream) {
    if (dst_dev == nullptr || src_mapped_dev == nullptr || batch_size <= 0 || width <= 0 ||
        (layout.sampling_bytes & 3U) != 0U) {
        throw std::invalid_argument("dflash_copy_ingress_mapped_launch: invalid arguments");
    }
    const int threads = (batch_size == 1) ? 64 : 128;
    dflash_copy_ingress_mapped_kernel<<<1, threads, 0, stream>>>(
        static_cast<std::uint8_t*>(dst_dev), static_cast<const std::uint8_t*>(src_mapped_dev),
        layout, batch_size, width);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_copy_bytes_mapped_launch(void* dst_dev, const void* src_mapped_dev, std::size_t bytes,
                                     cudaStream_t stream) {
    if (bytes == 0) { return; }
    if (dst_dev == nullptr || src_mapped_dev == nullptr || (bytes & 3U) != 0U) {
        throw std::invalid_argument("dflash_copy_bytes_mapped_launch: invalid arguments");
    }
    const std::uint32_t words = static_cast<std::uint32_t>(bytes >> 2);
    const int threads         = (words <= 32U) ? 32 : ((words <= 64U) ? 64 : 128);
    dflash_copy_bytes_mapped_kernel<<<1, threads, 0, stream>>>(
        static_cast<std::uint32_t*>(dst_dev), static_cast<const std::uint32_t*>(src_mapped_dev),
        words);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_store_mapped_bytes_launch(void* dst_mapped_dev, const void* src_dev, std::size_t bytes,
                                      cudaStream_t stream) {
    if (bytes == 0) { return; }
    if (dst_mapped_dev == nullptr || src_dev == nullptr || (bytes & 3U) != 0U) {
        throw std::invalid_argument("dflash_store_mapped_bytes_launch: invalid arguments");
    }
    const std::uint32_t words = static_cast<std::uint32_t>(bytes >> 2);
    const int threads         = (words <= 32U) ? 32 : ((words <= 64U) ? 64 : 128);
    dflash_store_mapped_bytes_kernel<<<1, threads, 0, stream>>>(
        static_cast<std::uint32_t*>(dst_mapped_dev), static_cast<const std::uint32_t*>(src_dev),
        words);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_store_egress_mapped_launch(void* dst_mapped_dev, const void* src_dev,
                                       DFlashEgressCopyLayout layout, std::int32_t batch_size,
                                       std::int32_t width, bool include_logprobs,
                                       const float* solo_d_conf, float* solo_h_conf_mapped_dev,
                                       std::int32_t solo_k_eff, std::uint64_t* dev_epoch,
                                       std::uint64_t* host_epoch_mapped_dev, cudaStream_t stream) {
    if (dst_mapped_dev == nullptr || src_dev == nullptr || batch_size <= 0 || width <= 0 ||
        (include_logprobs && (layout.score_bytes & 3U) != 0U)) {
        throw std::invalid_argument("dflash_store_egress_mapped_launch: invalid arguments");
    }
    const int threads = (include_logprobs || batch_size > 4) ? 128 : 64;
    dflash_store_egress_mapped_kernel<<<1, threads, 0, stream>>>(
        static_cast<std::uint8_t*>(dst_mapped_dev), static_cast<const std::uint8_t*>(src_dev),
        layout, batch_size, width, include_logprobs, solo_d_conf, solo_h_conf_mapped_dev,
        solo_k_eff, dev_epoch, host_epoch_mapped_dev);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_doorbell_set_cond_launch(std::uint64_t* cmd_mapped_dev,
                                     std::uint64_t* ack_mapped_dev,
                                     std::uint64_t* exited_mapped_dev,
                                     std::uint64_t* dev_expected_seq,
                                     unsigned long long cond_handle,
                                     cudaStream_t stream) {
    if (cmd_mapped_dev == nullptr || ack_mapped_dev == nullptr || exited_mapped_dev == nullptr ||
        dev_expected_seq == nullptr) {
        throw std::invalid_argument("dflash_doorbell_set_cond_launch: invalid arguments");
    }
    static const std::uint64_t timeout_cycles = []() noexcept -> std::uint64_t {
        int dev = 0;
        int khz = 0;
        if (cudaGetDevice(&dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, dev) != cudaSuccess ||
            khz <= 100000) {
            (void)cudaGetLastError();
            return 2500000ULL * 700ULL;
        }
        return static_cast<std::uint64_t>(khz) * 700ULL;
    }();
    dflash_doorbell_set_cond_kernel<<<1, 32, 0, stream>>>(
        cmd_mapped_dev, ack_mapped_dev, exited_mapped_dev, dev_expected_seq, cond_handle,
        timeout_cycles);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace sinfer::ops::detail
