// sinfer::ops - gdn_gating & fused gdn_control_gating launchers and kernels.
#include "api/ops/gdn_gating.h"
#include "ops/launcher/gdn_gating.h"

#include "ops/common/math.h"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"
#include "ops/linear/w8/w8_rowsplit_storage.cuh"
#include "ops/linear/w8/w8_small_t_mma.cuh"
#include "core/device.h" // CUDA_CHECK
#include "core/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace sinfer::ops::detail {
namespace {

__global__ void gdn_gating_kernel(const __nv_bfloat16* a, const __nv_bfloat16* b,
                                  const float* A_log, const float* dt_bias, float* g, float* beta,
                                  std::int64_t n, int heads) {
    const std::int64_t start  = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = start; i < n; i += stride) {
        const int h    = static_cast<int>(i % heads);
        const float av = __bfloat162float(a[i]);
        const float bv = __bfloat162float(b[i]);
        const float sp = softplus(av + dt_bias[h]);
        g[i]           = -expf(A_log[h]) * sp;
        beta[i]        = sigmoid(bv);
    }
}

__global__ void kda_gating_kernel(const __nv_bfloat16* a, const __nv_bfloat16* b,
                                  const float* A_log, const float* dt_bias, float lower_bound,
                                  float* g, float* beta, int head_dim, int heads,
                                  std::int64_t decay_count, std::int64_t beta_count) {
    const std::int64_t start  = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    const std::int64_t width  = static_cast<std::int64_t>(head_dim) * heads;
    for (std::int64_t i = start; i < decay_count; i += stride) {
        const std::int64_t within = i % width;
        const int head            = static_cast<int>(within / head_dim);
        const float value         = __bfloat162float(a[i]) + dt_bias[within];
        g[i]                      = lower_bound * sigmoid(expf(A_log[head]) * value);
    }
    for (std::int64_t i = start; i < beta_count; i += stride) {
        beta[i] = sigmoid(__bfloat162float(b[i]));
    }
}

__device__ __forceinline__ float dot8_bf16_bits(uint4 wv, uint4 xv) {
    const float2 wf0 = bf16x2_bits_to_float2(wv.x);
    const float2 wf1 = bf16x2_bits_to_float2(wv.y);
    const float2 wf2 = bf16x2_bits_to_float2(wv.z);
    const float2 wf3 = bf16x2_bits_to_float2(wv.w);
    const float2 xf0 = bf16x2_bits_to_float2(xv.x);
    const float2 xf1 = bf16x2_bits_to_float2(xv.y);
    const float2 xf2 = bf16x2_bits_to_float2(xv.z);
    const float2 xf3 = bf16x2_bits_to_float2(xv.w);
    float sum        = 0.0f;
    sum              = fmaf(wf0.x, xf0.x, sum);
    sum              = fmaf(wf0.y, xf0.y, sum);
    sum              = fmaf(wf1.x, xf1.x, sum);
    sum              = fmaf(wf1.y, xf1.y, sum);
    sum              = fmaf(wf2.x, xf2.x, sum);
    sum              = fmaf(wf2.y, xf2.y, sum);
    sum              = fmaf(wf3.x, xf3.x, sum);
    sum              = fmaf(wf3.y, xf3.y, sum);
    return sum;
}

__device__ __forceinline__ uint4 decode_w8_eight_bf16x2_bits(uint2 packed,
                                                             std::uint16_t scale_bits) {
    const float scale = __half2float(__ushort_as_half(scale_bits));
    uint4 out;
    out.x = w8_small_t_bf16_pair_from_s8(packed.x & 0xffffu, scale);
    out.y = w8_small_t_bf16_pair_from_s8(packed.x >> 16, scale);
    out.z = w8_small_t_bf16_pair_from_s8(packed.y & 0xffffu, scale);
    out.w = w8_small_t_bf16_pair_from_s8(packed.y >> 16, scale);
    return out;
}

// Single-launch fused control projection + GDN gating for T = 1..127 (`BF16_CTRL` & `W8G32_F16S`).
// Each CTA owns 1 logical row (`a` or `b`) x up to `Chunk` tokens, prefetching weights and gate
// metadata before `pdl::wait_for_dependencies()` so the preceding hyper-connection mix epilogue
// overlaps weight reads cleanly while keeping `A_log`/`dt_bias`/`g`/`beta` inside one kernel.
template <bool IsW8, int Chunk, bool UsePdl>
__global__ __launch_bounds__(256) void gdn_control_gating_decode_kernel(
    const __nv_bfloat16* __restrict__ x, const void* __restrict__ w_data,
    const std::uint8_t* __restrict__ w_scales, const float* __restrict__ A_log,
    const float* __restrict__ dt_bias, float* __restrict__ g, float* __restrict__ beta, int heads,
    int k, int padded_k, int tokens) {
    static_assert(Chunk >= 1 && Chunk <= 16);
    constexpr int kThreads = 256;
    constexpr int kWarps   = kThreads / 32;
    constexpr int kStepK   = kThreads * 8; // 2048 elements per pass

    const int tid         = static_cast<int>(threadIdx.x);
    const int lane        = tid & 31;
    const int warp        = tid >> 5;
    const int logical_row = static_cast<int>(blockIdx.x);
    const bool is_b       = logical_row >= heads;
    const int head        = is_b ? (logical_row - heads) : logical_row;
    const int t0          = static_cast<int>(blockIdx.y) * Chunk;
    if (t0 >= tokens) { return; }
    const int active = tokens - t0 < Chunk ? tokens - t0 : Chunk;

    const float a_log_val = (!is_b && tid < active) ? __ldg(A_log + head) : 0.0f;
    const float bias_val  = (!is_b && tid < active) ? __ldg(dt_bias + head) : 0.0f;

    const int first_kk = tid * 8;
    uint4 first_bf16{};
    uint2 first_w8{};
    std::uint16_t first_scale = 0;

    const auto* bf16_row =
        !IsW8 ? static_cast<const __nv_bfloat16*>(w_data) + static_cast<std::int64_t>(logical_row) * k
              : nullptr;
    const auto* w8_code_row =
        IsW8 ? static_cast<const std::uint8_t*>(w_data) +
                   static_cast<std::int64_t>(logical_row) * padded_k
             : nullptr;
    const auto* w8_scale_row =
        IsW8 ? w_scales + static_cast<std::int64_t>(logical_row) * (padded_k / 32) * 2 : nullptr;

    if (first_kk < k) {
        if constexpr (IsW8) {
            first_w8    = __ldg(reinterpret_cast<const uint2*>(w8_code_row + first_kk));
            first_scale = __ldg(reinterpret_cast<const std::uint16_t*>(
                w8_scale_row + (first_kk >> 5) * 2));
        } else {
            first_bf16 = __ldg(reinterpret_cast<const uint4*>(bf16_row + first_kk));
        }
    }

    if constexpr (UsePdl) { pdl::wait_for_dependencies(); }

    __shared__ float smem[kWarps][Chunk];
    float acc[Chunk] = {};

    if (first_kk < k) {
        const uint4 wv = IsW8 ? decode_w8_eight_bf16x2_bits(first_w8, first_scale) : first_bf16;
#pragma unroll
        for (int ti = 0; ti < Chunk; ++ti) {
            if (ti >= active) { break; }
            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                x + static_cast<std::int64_t>(t0 + ti) * k + first_kk));
            acc[ti] += dot8_bf16_bits(wv, xv);
        }
    }

    for (int kk = kStepK + first_kk; kk < k; kk += kStepK) {
        uint4 wv;
        if constexpr (IsW8) {
            const uint2 packed = __ldg(reinterpret_cast<const uint2*>(w8_code_row + kk));
            const std::uint16_t sb =
                __ldg(reinterpret_cast<const std::uint16_t*>(w8_scale_row + (kk >> 5) * 2));
            wv = decode_w8_eight_bf16x2_bits(packed, sb);
        } else {
            wv = __ldg(reinterpret_cast<const uint4*>(bf16_row + kk));
        }
#pragma unroll
        for (int ti = 0; ti < Chunk; ++ti) {
            if (ti >= active) { break; }
            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                x + static_cast<std::int64_t>(t0 + ti) * k + kk));
            acc[ti] += dot8_bf16_bits(wv, xv);
        }
    }

#pragma unroll
    for (int ti = 0; ti < Chunk; ++ti) {
        if (ti >= active) { break; }
        acc[ti] = warp_reduce_sum(acc[ti]);
        if (lane == 0) { smem[warp][ti] = acc[ti]; }
    }
    __syncthreads();

    if (warp == 0 && lane < active) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) { total += smem[w][lane]; }
        const std::int64_t out_idx = static_cast<std::int64_t>(t0 + lane) * heads + head;
        if (is_b) {
            beta[out_idx] = sigmoid(total);
        } else {
            g[out_idx] = -expf(a_log_val) * softplus(total + bias_val);
        }
    }
}

// Prefill Tensor Core MMA kernel (`m16n8k16`, double-buffered cp.async) for `[2*H, K] x [K, T]`
// with fused GDN gating output. Requires `H % 16 == 0`, `K % 32 == 0`, 16-byte aligned operands.
template <bool IsW8>
__global__ __launch_bounds__(128) void gdn_control_gating_mma_kernel(
    const __nv_bfloat16* __restrict__ x, const void* __restrict__ w_data,
    const std::uint8_t* __restrict__ w_scales, const float* __restrict__ A_log,
    const float* __restrict__ dt_bias, float* __restrict__ g, float* __restrict__ beta, int heads,
    int k, int padded_k, int tokens) {
    constexpr int kM            = 16;
    constexpr int kN            = 64;
    constexpr int kK            = 32;
    constexpr int kStride       = kK + 8;  // 40 BF16s (80B): conflict-free ldmatrix
    constexpr int kW8CodeStride = kK + 16; // 48 bytes: 16B cp.async + conflict-free reads

    __shared__ __align__(16) __nv_bfloat16 Bs[2][kN * kStride];
    __shared__ __align__(16) __nv_bfloat16 As_bf16[2][IsW8 ? 1 : (kM * kStride)];
    __shared__ __align__(16) std::uint8_t Cs_w8[2][IsW8 ? (kM * kW8CodeStride) : 1];
    __shared__ float Ss_w8[2][IsW8 ? kM : 1];

    const int tid          = static_cast<int>(threadIdx.x);
    const int lane         = tid & 31;
    const int warp         = tid >> 5;
    const int gid          = lane >> 2;
    const int lid          = lane & 3;
    const int logical_row0 = static_cast<int>(blockIdx.x) * kM;
    const bool is_b        = logical_row0 >= heads;
    const int head0        = is_b ? (logical_row0 - heads) : logical_row0;
    const int t0           = static_cast<int>(blockIdx.y) * kN;

    const auto* w_bf16     = !IsW8 ? static_cast<const __nv_bfloat16*>(w_data) : nullptr;
    const auto* w_codes    = IsW8 ? static_cast<const std::uint8_t*>(w_data) : nullptr;
    const auto* scales_u16 = IsW8 ? reinterpret_cast<const std::uint16_t*>(w_scales) : nullptr;
    const int scale_stride = padded_k / kK;

    auto stage_weights = [&](int buf, int step_idx) {
        const int k0 = step_idx * kK;
        if constexpr (IsW8) {
            if (tid < 32) {
                const int row   = tid >> 1;
                const int piece = tid & 1;
                cp_async<16, Cache::cg>(
                    &Cs_w8[buf][row * kW8CodeStride + piece * 16],
                    w_codes + static_cast<std::int64_t>(logical_row0 + row) * padded_k + k0 +
                        piece * 16);
            }
            if (tid < kM) {
                Ss_w8[buf][tid] = __half2float(__ushort_as_half(
                    __ldg(scales_u16 + static_cast<std::int64_t>(logical_row0 + tid) * scale_stride +
                          step_idx)));
            }
        } else {
            if (tid < 64) {
                const int row   = tid >> 2;
                const int piece = tid & 3;
                cp_async<16, Cache::cg>(
                    &As_bf16[buf][row * kStride + 8 * piece],
                    w_bf16 + static_cast<std::int64_t>(logical_row0 + row) * k + k0 + 8 * piece);
            }
        }
    };

    auto stage_acts = [&](int buf, int step_idx) {
        const int k0 = step_idx * kK;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int item   = tid + c * 128;
            const int t      = item >> 2;
            const int piece  = item & 3;
            const bool valid = t0 + t < tokens;
            cp_async_zfill<16, Cache::cg>(
                &Bs[buf][t * kStride + 8 * piece],
                x + (valid ? static_cast<std::int64_t>(t0 + t) * k + k0 + 8 * piece : 0),
                valid ? 16 : 0);
        }
    };

    float acc[2][4] = {};
    const int steps = k / kK;
    stage_weights(0, 0);
    stage_acts(0, 0);
    cp_commit();

    const int col2 = 2 * lid;
    for (int step = 0; step < steps; ++step) {
        const int buf = step & 1;
        cp_wait<0>();
        __syncthreads();
        if (step + 1 < steps) {
            stage_weights(buf ^ 1, step + 1);
            stage_acts(buf ^ 1, step + 1);
        }
        cp_commit();

#pragma unroll
        for (int kk = 0; kk < kK; kk += 16) {
            unsigned b[4];
            {
                const int m = lane >> 3;
                const int t = 16 * warp + (m >> 1) * 8 + (lane & 7);
                ldmatrix_x4(b[0], b[1], b[2], b[3],
                            smem_addr(&Bs[buf][t * kStride + kk + (m & 1) * 8]));
            }
            unsigned a0, a1, a2, a3;
            if constexpr (IsW8) {
                const int r0    = gid;
                const int r1    = r0 + 8;
                const float sc0 = Ss_w8[buf][r0];
                const float sc1 = Ss_w8[buf][r1];
                a0              = w8_small_t_bf16_pair_from_s8(
                    *reinterpret_cast<const std::uint16_t*>(&Cs_w8[buf][r0 * kW8CodeStride + kk + col2]),
                    sc0);
                a1 = w8_small_t_bf16_pair_from_s8(
                    *reinterpret_cast<const std::uint16_t*>(&Cs_w8[buf][r1 * kW8CodeStride + kk + col2]),
                    sc1);
                a2 = w8_small_t_bf16_pair_from_s8(
                    *reinterpret_cast<const std::uint16_t*>(
                        &Cs_w8[buf][r0 * kW8CodeStride + kk + 8 + col2]),
                    sc0);
                a3 = w8_small_t_bf16_pair_from_s8(
                    *reinterpret_cast<const std::uint16_t*>(
                        &Cs_w8[buf][r1 * kW8CodeStride + kk + 8 + col2]),
                    sc1);
            } else {
                const int m   = lane >> 3;
                const int row = (m & 1) * 8 + (lane & 7);
                ldmatrix_x4(a0, a1, a2, a3,
                            smem_addr(&As_bf16[buf][row * kStride + kk + (m >> 1) * 8]));
            }
            mma_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b[0], b[1]);
            mma_bf16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b[2], b[3]);
        }
    }

#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int local_row = gid + 8 * (e >> 1);
            const int t         = t0 + 16 * warp + 8 * nt + 2 * lid + (e & 1);
            if (t >= tokens) { continue; }
            const int head             = head0 + local_row;
            const std::int64_t out_idx = static_cast<std::int64_t>(t) * heads + head;
            if (is_b) {
                beta[out_idx] = sigmoid(acc[nt][e]);
            } else {
                g[out_idx] = -expf(A_log[head]) * softplus(acc[nt][e] + dt_bias[head]);
            }
        }
    }
}

template <bool IsW8>
__global__ void gdn_control_gating_generic_kernel(
    const __nv_bfloat16* __restrict__ x, const void* __restrict__ w_data,
    const std::uint8_t* __restrict__ w_scales, const float* __restrict__ A_log,
    const float* __restrict__ dt_bias, float* __restrict__ g, float* __restrict__ beta, int heads,
    int k, int padded_k, std::int64_t outputs) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const std::int64_t first =
        (static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x / 32;
    const auto* w_bf16        = !IsW8 ? static_cast<const __nv_bfloat16*>(w_data) : nullptr;
    const auto* w_codes       = IsW8 ? static_cast<const std::uint8_t*>(w_data) : nullptr;
    const int scale_stride    = (padded_k / 32) * 2;

    for (std::int64_t index = first; index < outputs; index += stride) {
        const int head           = static_cast<int>(index % heads);
        const std::int64_t token = index / heads;
        const auto* column       = x + token * k;
        float a = 0.0f, b = 0.0f;
        if constexpr (IsW8) {
            const auto* code_a   = w_codes + static_cast<std::int64_t>(head) * padded_k;
            const auto* scale_a  = w_scales + static_cast<std::int64_t>(head) * scale_stride;
            const auto* code_b   = w_codes + static_cast<std::int64_t>(head + heads) * padded_k;
            const auto* scale_b  = w_scales + static_cast<std::int64_t>(head + heads) * scale_stride;
            const auto* scale_au = reinterpret_cast<const std::uint16_t*>(scale_a);
            const auto* scale_bu = reinterpret_cast<const std::uint16_t*>(scale_b);
            for (int kk = lane; kk < k; kk += 32) {
                const float xv = __bfloat162float(column[kk]);
                const float sa = __half2float(__ushort_as_half(scale_au[kk >> 5]));
                const float sb = __half2float(__ushort_as_half(scale_bu[kk >> 5]));
                const float wa = w8_a16_weight(static_cast<std::int8_t>(code_a[kk]), sa);
                const float wb = w8_a16_weight(static_cast<std::int8_t>(code_b[kk]), sb);
                a              = fmaf(wa, xv, a);
                b              = fmaf(wb, xv, b);
            }
        } else {
            const auto* wa = w_bf16 + static_cast<std::int64_t>(head) * k;
            const auto* wb = w_bf16 + static_cast<std::int64_t>(head + heads) * k;
            for (int kk = lane; kk < k; kk += 32) {
                const float xv = __bfloat162float(column[kk]);
                a              = fmaf(__bfloat162float(wa[kk]), xv, a);
                b              = fmaf(__bfloat162float(wb[kk]), xv, b);
            }
        }
        a = warp_reduce_sum(a);
        b = warp_reduce_sum(b);
        if (lane == 0) {
            g[index]    = -expf(A_log[head]) * softplus(a + dt_bias[head]);
            beta[index] = sigmoid(b);
        }
    }
}

bool aligned_to(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

template <bool IsW8>
void launch_gdn_control_gating_typed(const Tensor& x, const Weight& ab_weight, const Tensor& A_log,
                                     const Tensor& dt_bias, Tensor& g, Tensor& beta,
                                     cudaStream_t stream) {
    const std::int32_t heads    = ab_weight.n / 2;
    const std::int32_t k        = ab_weight.k;
    const std::int32_t padded_k = IsW8 ? ab_weight.padded_shape[1] : k;
    const std::int32_t tokens   = x.ne[1];
    const bool aligned16 =
        aligned_to(x.data, 16) && aligned_to(ab_weight.qdata, IsW8 ? 8 : 16);

    const auto* x_ptr      = static_cast<const __nv_bfloat16*>(x.data);
    const void* w_data     = ab_weight.qdata;
    const auto* w_scales   = static_cast<const std::uint8_t*>(ab_weight.scales);
    const auto* a_log_ptr  = static_cast<const float*>(A_log.data);
    const auto* bias_ptr   = static_cast<const float*>(dt_bias.data);
    auto* g_ptr            = static_cast<float*>(g.data);
    auto* beta_ptr         = static_cast<float*>(beta.data);

    if (aligned16 && tokens <= 127 && (k % 8) == 0) {
        const auto launch_decode = [&]<int Chunk>() {
            const dim3 grid(static_cast<unsigned>(2 * heads),
                            static_cast<unsigned>(div_up(tokens, Chunk)));
            const dim3 block(256);
            if (tokens >= 1 && tokens <= 64) {
                CUDA_CHECK(pdl::launch_dependent(
                    {grid, block, 0, stream}, gdn_control_gating_decode_kernel<IsW8, Chunk, true>,
                    x_ptr, w_data, w_scales, a_log_ptr, bias_ptr, g_ptr, beta_ptr, heads, k,
                    padded_k, tokens));
            } else {
                gdn_control_gating_decode_kernel<IsW8, Chunk, false><<<grid, block, 0, stream>>>(
                    x_ptr, w_data, w_scales, a_log_ptr, bias_ptr, g_ptr, beta_ptr, heads, k,
                    padded_k, tokens);
                CUDA_CHECK(cudaGetLastError());
            }
        };
        if (tokens == 1) { launch_decode.template operator()<1>(); }
        else if (tokens <= 4) { launch_decode.template operator()<4>(); }
        else if (tokens <= 8) { launch_decode.template operator()<8>(); }
        else { launch_decode.template operator()<16>(); }
        return;
    }

    if (aligned16 && tokens > 127 && (heads % 16) == 0 && (k % 32) == 0) {
        const dim3 grid(static_cast<unsigned>((2 * heads) / 16),
                        static_cast<unsigned>(div_up(tokens, 64)));
        gdn_control_gating_mma_kernel<IsW8><<<grid, dim3(128), 0, stream>>>(
            x_ptr, w_data, w_scales, a_log_ptr, bias_ptr, g_ptr, beta_ptr, heads, k, padded_k,
            tokens);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const std::int64_t outputs = static_cast<std::int64_t>(heads) * tokens;
    const int blocks = static_cast<int>(
        std::min<std::int64_t>(div_up(outputs, std::int64_t{8}), std::int64_t{65535}));
    gdn_control_gating_generic_kernel<IsW8><<<blocks, 256, 0, stream>>>(
        x_ptr, w_data, w_scales, a_log_ptr, bias_ptr, g_ptr, beta_ptr, heads, k, padded_k,
        outputs);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void gdn_gating_launch(const Tensor& a, const Tensor& b, const Tensor& A_log, const Tensor& dt_bias,
                       Tensor& g, Tensor& beta, cudaStream_t stream) {
    const std::int64_t n = g.numel();
    if (n == 0) { return; }
    constexpr int kBlock = 256;
    const int grid =
        static_cast<int>(std::max<std::int64_t>(1, div_up(n, static_cast<std::int64_t>(kBlock))));

    gdn_gating_kernel<<<static_cast<unsigned>(grid), kBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(a.data), static_cast<const __nv_bfloat16*>(b.data),
        static_cast<const float*>(A_log.data), static_cast<const float*>(dt_bias.data),
        static_cast<float*>(g.data), static_cast<float*>(beta.data), n, a.ne[0]);
    CUDA_CHECK(cudaGetLastError());
}

void kda_gating_launch(const Tensor& a, const Tensor& b, const Tensor& A_log,
                       const Tensor& dt_bias, float lower_bound, Tensor& g, Tensor& beta,
                       cudaStream_t stream) {
    const std::int64_t decay = g.numel();
    const std::int64_t betas = beta.numel();
    if (decay == 0 && betas == 0) { return; }
    const int head_dim   = static_cast<int>(dt_bias.ne[0] / A_log.ne[0]);
    const int heads      = static_cast<int>(A_log.ne[0]);
    constexpr int kBlock = 256;
    const int grid       = static_cast<int>(
        std::max<std::int64_t>(1, div_up(std::max(decay, betas), static_cast<std::int64_t>(kBlock))));

    kda_gating_kernel<<<static_cast<unsigned>(grid), kBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(a.data), static_cast<const __nv_bfloat16*>(b.data),
        static_cast<const float*>(A_log.data), static_cast<const float*>(dt_bias.data), lower_bound,
        static_cast<float*>(g.data), static_cast<float*>(beta.data), head_dim, heads, decay,
        betas);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace sinfer::ops::detail

namespace sinfer::ops {

void gdn_control_gating(const Tensor& x, const Weight& ab_weight, const Tensor& A_log,
                        const Tensor& dt_bias, Tensor& g, Tensor& beta, cudaStream_t stream) {
    if (ab_weight.ndim != 2 || ab_weight.n <= 0 || (ab_weight.n % 2) != 0 || ab_weight.k <= 0 ||
        ab_weight.shape[0] != ab_weight.n || ab_weight.shape[1] != ab_weight.k) {
        throw std::invalid_argument("gdn_control_gating: ab_weight must have shape [2*H,K]");
    }
    const std::int32_t heads  = ab_weight.n / 2;
    const std::int32_t k      = ab_weight.k;
    const std::int32_t tokens = x.ne[1];
    if (tokens <= 0 || x.dtype != DType::BF16 || x.ne[0] != k || x.ne[2] != 1 || x.ne[3] != 1 ||
        !x.is_contiguous() || !detail::aligned_to(x.data, 2)) {
        throw std::invalid_argument("gdn_control_gating: invalid x");
    }
    const auto check_vec = [&](const Tensor& t, const char* name) {
        if (t.dtype != DType::FP32 || t.ne[0] != heads || t.ne[1] != 1 || t.ne[2] != 1 ||
            t.ne[3] != 1 || !t.is_contiguous() || !detail::aligned_to(t.data, 4)) {
            throw std::invalid_argument(std::string("gdn_control_gating: invalid ") + name);
        }
    };
    const auto check_out = [&](const Tensor& t, const char* name) {
        if (t.dtype != DType::FP32 || t.ne[0] != heads || t.ne[1] != tokens || t.ne[2] != 1 ||
            t.ne[3] != 1 || !t.is_contiguous() || !detail::aligned_to(t.data, 4)) {
            throw std::invalid_argument(std::string("gdn_control_gating: invalid ") + name);
        }
    };
    check_vec(A_log, "A_log");
    check_vec(dt_bias, "dt_bias");
    check_out(g, "g");
    check_out(beta, "beta");
    if (g.data == beta.data) {
        throw std::invalid_argument("gdn_control_gating: g and beta must not alias");
    }

    if (ab_weight.qtype == QType::BF16_CTRL) {
        const std::uint64_t expected_bytes =
            static_cast<std::uint64_t>(ab_weight.n) * k * sizeof(std::uint16_t);
        if (ab_weight.layout != QuantLayout::Contiguous || ab_weight.payload_bytes < expected_bytes ||
            ab_weight.padded_shape[0] != ab_weight.n || ab_weight.padded_shape[1] != k ||
            ab_weight.qhigh != nullptr || ab_weight.scales != nullptr || ab_weight.group != 0 ||
            ab_weight.group_size != 0 || !detail::aligned_to(ab_weight.qdata, 2)) {
            throw std::invalid_argument("gdn_control_gating: invalid BF16_CTRL ab_weight");
        }
        detail::launch_gdn_control_gating_typed<false>(x, ab_weight, A_log, dt_bias, g, beta,
                                                       stream);
        return;
    }

    if (ab_weight.qtype == QType::W8G32_F16S) {
        const std::int32_t padded_k = ab_weight.padded_shape[1];
        if (ab_weight.layout != QuantLayout::RowSplit || ab_weight.qdata == nullptr ||
            ab_weight.scales == nullptr || padded_k < k || (padded_k % 32) != 0 ||
            !detail::aligned_to(ab_weight.qdata, 8) || !detail::aligned_to(ab_weight.scales, 2)) {
            throw std::invalid_argument("gdn_control_gating: invalid W8G32_F16S ab_weight");
        }
        detail::launch_gdn_control_gating_typed<true>(x, ab_weight, A_log, dt_bias, g, beta, stream);
        return;
    }

    throw std::invalid_argument("gdn_control_gating: unsupported ab_weight qtype");
}

} // namespace sinfer::ops
