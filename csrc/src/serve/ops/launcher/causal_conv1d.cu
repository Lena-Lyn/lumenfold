// sinfer::ops - causal_conv1d launcher: grid/block/stream configuration + kernel launch.
#include "ops/launcher/causal_conv1d.h"

#include "ops/common/math.h"
#include "ops/kernel/causal_conv1d.cuh"
#include "core/device.h" // CUDA_CHECK
#include "core/pdl.cuh"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace sinfer::ops::detail {
namespace {

int grid_for(std::int64_t n, int block, const char* label) {
    const std::int64_t grid = div_up(n, static_cast<std::int64_t>(block));
    if (grid > std::numeric_limits<int>::max()) {
        throw std::overflow_error(std::string("causal_conv1d: ") + label +
                                  " grid exceeds CUDA limit");
    }
    return static_cast<int>(std::max<std::int64_t>(1, grid));
}

int prefill_output_grid_for(std::int32_t C, std::int32_t T, int block) {
    const std::int64_t c_blocks =
        div_up(static_cast<std::int64_t>(C), static_cast<std::int64_t>(block));
    const std::int64_t grid = c_blocks * static_cast<std::int64_t>(T);
    if (grid > std::numeric_limits<int>::max()) {
        throw std::overflow_error("causal_conv1d: prefill output grid exceeds CUDA limit");
    }
    return static_cast<int>(std::max<std::int64_t>(1, grid));
}

// A trainer keeps the four taps together for each channel. Read that storage
// directly; the serving history and activations retain their usual layout.
__global__ void native_taps_kernel(const __nv_bfloat16* x, const __nv_bfloat16* weight,
    const __nv_bfloat16* state_in, __nv_bfloat16* state_out, __nv_bfloat16* out,
    int channels, int width, std::int64_t slot_stride, const std::int32_t* valid,
    const std::int32_t* initial, const std::int32_t* snapshots) {
    pdl::wait_for_dependencies();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < channels) {
    const int batch = blockIdx.y;
    const int count = valid ? max(0, min(width, valid[batch])) : width;
    const std::int64_t stride = slot_stride > 0 ? slot_stride : 3LL * channels;
    const std::int64_t start = initial ? initial[batch] * stride : 0;
    float s0 = __bfloat162float(state_in[start + c]);
    float s1 = __bfloat162float(state_in[start + channels + c]);
    float s2 = __bfloat162float(state_in[start + 2LL * channels + c]);
    const float w0 = __bfloat162float(weight[4LL * c]);
    const float w1 = __bfloat162float(weight[4LL * c + 1]);
    const float w2 = __bfloat162float(weight[4LL * c + 2]);
    const float w3 = __bfloat162float(weight[4LL * c + 3]);
    for (int t = 0; t < width; ++t) {
        const std::int64_t i = (static_cast<std::int64_t>(batch) * width + t) * channels + c;
        if (t >= count) { out[i] = __float2bfloat16_rn(0.F); continue; }
        const float value = __bfloat162float(x[i]);
        float sum = fmaf(w0, s0, 0.F);
        sum = fmaf(w1, s1, sum);
        sum = fmaf(w2, s2, sum);
        sum = fmaf(w3, value, sum);
        out[i] = __float2bfloat16_rn(silu(sum));
        s0 = s1; s1 = s2; s2 = value;
        if (snapshots) {
            const std::int64_t dst = (snapshots[batch] + t) * stride;
            state_out[dst + c] = __float2bfloat16_rn(s0);
            state_out[dst + channels + c] = __float2bfloat16_rn(s1);
            state_out[dst + 2LL * channels + c] = __float2bfloat16_rn(s2);
        }
    }
    if (!snapshots) {
        state_out[c] = __float2bfloat16_rn(s0);
        state_out[channels + c] = __float2bfloat16_rn(s1);
        state_out[2LL * channels + c] = __float2bfloat16_rn(s2);
    }
    }
    __syncthreads();
    pdl::trigger_dependents();
}

void native_taps_launch(const Tensor& x, const Tensor& weight, const Tensor& state_in,
    Tensor& state_out, Tensor& out, cudaStream_t stream, const std::int32_t* valid = nullptr,
    const std::int32_t* initial = nullptr, const std::int32_t* snapshots = nullptr) {
    const std::int64_t slot_stride =
        state_in.nb[2] / static_cast<std::int64_t>(sizeof(__nv_bfloat16));
    const dim3 grid(static_cast<unsigned>((x.ne[0] + 255) / 256), static_cast<unsigned>(x.ne[2]));
    CUDA_CHECK(pdl::launch_dependent(
        {grid, dim3(256), 0, stream}, native_taps_kernel,
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const __nv_bfloat16*>(weight.data),
        static_cast<const __nv_bfloat16*>(state_in.data), static_cast<__nv_bfloat16*>(state_out.data),
        static_cast<__nv_bfloat16*>(out.data), x.ne[0], x.ne[1], slot_stride, valid, initial, snapshots));
}

template <class Output>
__global__ void causal_conv1d_prefill_pdl_kernel(const __nv_bfloat16* x,
                                                 const __nv_bfloat16* weight,
                                                 const __nv_bfloat16* conv_state, Output out,
                                                 std::int32_t C, std::int32_t T) {
    pdl::wait_for_dependencies();
    const std::uint32_t uc       = static_cast<std::uint32_t>(C);
    const std::uint32_t ublk_dim = static_cast<std::uint32_t>(blockDim.x);
    const std::uint32_t c_blocks = (uc + ublk_dim - 1u) / ublk_dim;
    const std::uint32_t block    = static_cast<std::uint32_t>(blockIdx.x);
    const std::uint32_t ut       = block / c_blocks;
    const std::uint32_t uc_elem  = (block - ut * c_blocks) * ublk_dim + static_cast<std::uint32_t>(threadIdx.x);
    if (ut < static_cast<std::uint32_t>(T) && uc_elem < uc) {

    const std::int64_t C64     = static_cast<std::int64_t>(C);
    const std::int64_t c64     = static_cast<std::int64_t>(uc_elem);
    const std::int32_t t       = static_cast<std::int32_t>(ut);
    const std::int32_t c       = static_cast<std::int32_t>(uc_elem);
    const std::int64_t out_idx = static_cast<std::int64_t>(t) * C64 + c64;
    const __nv_bfloat16 x0     = (t >= 3) ? x[static_cast<std::int64_t>(t - 3) * C64 + c64]
                                          : conv_state[static_cast<std::int64_t>(t) * C64 + c64];
    const __nv_bfloat16 x1     = (t >= 2) ? x[static_cast<std::int64_t>(t - 2) * C64 + c64]
                                          : conv_state[static_cast<std::int64_t>(t + 1) * C64 + c64];
    const __nv_bfloat16 x2     = (t >= 1) ? x[static_cast<std::int64_t>(t - 1) * C64 + c64]
                                          : conv_state[static_cast<std::int64_t>(t + 2) * C64 + c64];
    const __nv_bfloat16 x3     = x[out_idx];

    float acc = 0.0f;
    acc += __bfloat162float(weight[c]) * __bfloat162float(x0);
    acc += __bfloat162float(weight[C64 + c]) * __bfloat162float(x1);
    acc += __bfloat162float(weight[2 * C64 + c]) * __bfloat162float(x2);
    acc += __bfloat162float(weight[3 * C64 + c]) * __bfloat162float(x3);
    out[out_idx] = __float2bfloat16_rn(silu(acc));
    }
    __syncthreads();
    pdl::trigger_dependents();
}

template <class Output>
__global__ void causal_conv1d_prefill_pairs_pdl_kernel(const __nv_bfloat16* x,
                                                       const __nv_bfloat16* weight,
                                                       const __nv_bfloat16* conv_state,
                                                       Output out, std::int32_t C,
                                                       std::int32_t T) {
    pdl::wait_for_dependencies();
    const std::uint32_t half_c   = static_cast<std::uint32_t>(C / 2);
    const std::uint32_t ublk_dim = static_cast<std::uint32_t>(blockDim.x);
    const std::uint32_t c_blocks = (half_c + ublk_dim - 1u) / ublk_dim;
    const std::uint32_t block    = static_cast<std::uint32_t>(blockIdx.x);
    const std::uint32_t ut       = block / c_blocks;
    const std::uint32_t up       = (block - ut * c_blocks) * ublk_dim + static_cast<std::uint32_t>(threadIdx.x);
    if (ut < static_cast<std::uint32_t>(T) && up < half_c) {

    const std::int64_t C2 = static_cast<std::int64_t>(half_c);
    const std::int32_t t  = static_cast<std::int32_t>(ut);
    const std::int64_t p  = static_cast<std::int64_t>(up);

    const auto* x2      = reinterpret_cast<const __nv_bfloat162*>(x);
    const auto* weight2 = reinterpret_cast<const __nv_bfloat162*>(weight);
    const auto* state2  = reinterpret_cast<const __nv_bfloat162*>(conv_state);

    const std::int64_t out_idx = static_cast<std::int64_t>(t) * C2 + p;
    const __nv_bfloat162 x0    = (t >= 3) ? x2[static_cast<std::int64_t>(t - 3) * C2 + p]
                                          : state2[static_cast<std::int64_t>(t) * C2 + p];
    const __nv_bfloat162 x1    = (t >= 2) ? x2[static_cast<std::int64_t>(t - 2) * C2 + p]
                                          : state2[static_cast<std::int64_t>(t + 1) * C2 + p];
    const __nv_bfloat162 x2v   = (t >= 1) ? x2[static_cast<std::int64_t>(t - 1) * C2 + p]
                                          : state2[static_cast<std::int64_t>(t + 2) * C2 + p];
    const __nv_bfloat162 x3    = x2[out_idx];

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    causal_conv1d_acc_pair(weight2[p], x0, acc0, acc1);
    causal_conv1d_acc_pair(weight2[C2 + p], x1, acc0, acc1);
    causal_conv1d_acc_pair(weight2[2 * C2 + p], x2v, acc0, acc1);
    causal_conv1d_acc_pair(weight2[3 * C2 + p], x3, acc0, acc1);
    causal_conv_store_pair(out, out_idx, __floats2bfloat162_rn(silu(acc0), silu(acc1)));
    }
    __syncthreads();
    pdl::trigger_dependents();
}

template <bool NativeTaps>
__global__ void causal_conv1d_split_sequence_pdl_kernel(
    const __nv_bfloat16* x, const __nv_bfloat16* weight, const __nv_bfloat16* state_in,
    __nv_bfloat16* state_out, CausalConvSplitOutput out, int channels, int width,
    std::int64_t slot_stride, const std::int32_t* valid, const std::int32_t* initial,
    const std::int32_t* snapshots) {
    pdl::wait_for_dependencies();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < channels) {
    const int batch           = blockIdx.y;
    const int count           = valid ? max(0, min(width, valid[batch])) : width;
    const std::int64_t stride = slot_stride > 0 ? slot_stride : 3LL * channels;
    const std::int64_t start  = initial ? initial[batch] * stride : 0;
    float s0                  = __bfloat162float(state_in[start + c]);
    float s1                  = __bfloat162float(state_in[start + channels + c]);
    float s2                  = __bfloat162float(state_in[start + 2LL * channels + c]);
    const int wc = NativeTaps ? 4 : 1, wt = NativeTaps ? 1 : channels;
    const float w0 = __bfloat162float(weight[wc * c]);
    const float w1 = __bfloat162float(weight[wc * c + wt]);
    const float w2 = __bfloat162float(weight[wc * c + 2LL * wt]);
    const float w3 = __bfloat162float(weight[wc * c + 3LL * wt]);
    for (int t = 0; t < width; ++t) {
        const std::int64_t i = (static_cast<std::int64_t>(batch) * width + t) * channels + c;
        if (t >= count) {
            out[i] = __float2bfloat16_rn(0.F);
            continue;
        }
        const float value = __bfloat162float(x[i]);
        float sum         = 0.F;
        if constexpr (NativeTaps) {
            sum = fmaf(w0, s0, sum);
            sum = fmaf(w1, s1, sum);
            sum = fmaf(w2, s2, sum);
            sum = fmaf(w3, value, sum);
        } else {
            sum += w0 * s0;
            sum += w1 * s1;
            sum += w2 * s2;
            sum += w3 * value;
        }
        out[i] = __float2bfloat16_rn(silu(sum));
        s0     = s1;
        s1     = s2;
        s2     = value;
        if (snapshots) {
            const std::int64_t dst              = (snapshots[batch] + t) * stride;
            state_out[dst + c]                  = __float2bfloat16_rn(s0);
            state_out[dst + channels + c]       = __float2bfloat16_rn(s1);
            state_out[dst + 2LL * channels + c] = __float2bfloat16_rn(s2);
        }
    }
    if (!snapshots) {
        state_out[c]                  = __float2bfloat16_rn(s0);
        state_out[channels + c]       = __float2bfloat16_rn(s1);
        state_out[2LL * channels + c] = __float2bfloat16_rn(s2);
    }
    }
    __syncthreads();
    pdl::trigger_dependents();
}

__global__ void causal_conv1d_prefill_state_pdl_kernel(const __nv_bfloat16* x,
                                                       const __nv_bfloat16* conv_state_in,
                                                       __nv_bfloat16* conv_state_out,
                                                       std::int32_t C, std::int32_t T,
                                                       const std::int32_t* valid_len) {
    pdl::wait_for_dependencies();
    if (valid_len != nullptr) {
        const std::int32_t effective = *valid_len;
        if (effective >= 0 && effective < T) { T = effective; }
    }
    const std::int64_t start  = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    const std::int64_t C64    = static_cast<std::int64_t>(C);

    for (std::int64_t c64 = start; c64 < C64; c64 += stride) {
        const std::int32_t c     = static_cast<std::int32_t>(c64);
        const __nv_bfloat16 old0 = conv_state_in[c];
        const __nv_bfloat16 old1 = conv_state_in[C64 + c];
        const __nv_bfloat16 old2 = conv_state_in[2 * C64 + c];

        for (std::int32_t s = 0; s < 3; ++s) {
            const std::int32_t seq_pos = T + s;
            __nv_bfloat16 v;
            if (seq_pos == 0) {
                v = old0;
            } else if (seq_pos == 1) {
                v = old1;
            } else if (seq_pos == 2) {
                v = old2;
            } else {
                v = x[static_cast<std::int64_t>(seq_pos - 3) * C64 + c];
            }
            conv_state_out[static_cast<std::int64_t>(s) * C64 + c] = v;
        }
    }
    __syncthreads();
    pdl::trigger_dependents();
}

__global__ void causal_conv1d_sequence_pdl_kernel(const __nv_bfloat16* x,
                                                  const __nv_bfloat16* weight,
                                                  const __nv_bfloat16* conv_state_in,
                                                  __nv_bfloat16* conv_state_out, __nv_bfloat16* out,
                                                  std::int32_t C, std::int32_t T) {
    pdl::wait_for_dependencies();
    const std::int64_t c64 = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t C64 = static_cast<std::int64_t>(C);
    if (c64 < C64) {

    __nv_bfloat16 s0 = conv_state_in[c64];
    __nv_bfloat16 s1 = conv_state_in[C64 + c64];
    __nv_bfloat16 s2 = conv_state_in[2 * C64 + c64];
    const float w0   = __bfloat162float(weight[c64]);
    const float w1   = __bfloat162float(weight[C64 + c64]);
    const float w2   = __bfloat162float(weight[2 * C64 + c64]);
    const float w3   = __bfloat162float(weight[3 * C64 + c64]);

    for (std::int32_t t = 0; t < T; ++t) {
        const std::int64_t out_idx = static_cast<std::int64_t>(t) * C64 + c64;
        const __nv_bfloat16 x0     = x[out_idx];

        float acc = 0.0f;
        acc += w0 * __bfloat162float(s0);
        acc += w1 * __bfloat162float(s1);
        acc += w2 * __bfloat162float(s2);
        acc += w3 * __bfloat162float(x0);

        out[out_idx] = __float2bfloat16_rn(silu(acc));
        s0           = s1;
        s1           = s2;
        s2           = x0;
    }

    conv_state_out[c64]           = s0;
    conv_state_out[C64 + c64]     = s1;
    conv_state_out[2 * C64 + c64] = s2;
    }
    __syncthreads();
    pdl::trigger_dependents();
}

__global__ void causal_conv1d_smallt_pdl_kernel(const __nv_bfloat16* x,
                                                const __nv_bfloat16* weight,
                                                const __nv_bfloat16* conv_state_in,
                                                __nv_bfloat16* conv_state_out, __nv_bfloat16* out,
                                                std::int32_t C, std::int32_t T) {
    pdl::wait_for_dependencies();
    __shared__ __nv_bfloat16 history[3][kCausalConvChannelTile];
    __shared__ __nv_bfloat16 weights[4][kCausalConvChannelTile];

    const std::int32_t lane = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t t    = static_cast<std::int32_t>(threadIdx.y);
    const std::int64_t c64  = static_cast<std::int64_t>(blockIdx.x) * kCausalConvChannelTile + lane;
    const std::int64_t C64  = static_cast<std::int64_t>(C);
    const bool valid        = c64 < C64;

    if (t == 0) {
        for (std::int32_t s = 0; s < 3; ++s) {
            history[s][lane] = valid ? conv_state_in[static_cast<std::int64_t>(s) * C64 + c64]
                                     : __float2bfloat16(0.0f);
        }
        for (std::int32_t r = 0; r < 4; ++r) {
            weights[r][lane] =
                valid ? weight[static_cast<std::int64_t>(r) * C64 + c64] : __float2bfloat16(0.0f);
        }
    }
    __syncthreads();
    if (valid) {

    const std::int32_t p0 = t - 3;
    const std::int32_t p1 = t - 2;
    const std::int32_t p2 = t - 1;
    const __nv_bfloat16 x0 =
        p0 < 0 ? history[p0 + 3][lane] : x[static_cast<std::int64_t>(p0) * C64 + c64];
    const __nv_bfloat16 x1 =
        p1 < 0 ? history[p1 + 3][lane] : x[static_cast<std::int64_t>(p1) * C64 + c64];
    const __nv_bfloat16 x2 =
        p2 < 0 ? history[p2 + 3][lane] : x[static_cast<std::int64_t>(p2) * C64 + c64];
    const std::int64_t out_idx = static_cast<std::int64_t>(t) * C64 + c64;
    const __nv_bfloat16 x3     = x[out_idx];

    float acc = 0.0f;
    acc += __bfloat162float(weights[0][lane]) * __bfloat162float(x0);
    acc += __bfloat162float(weights[1][lane]) * __bfloat162float(x1);
    acc += __bfloat162float(weights[2][lane]) * __bfloat162float(x2);
    acc += __bfloat162float(weights[3][lane]) * __bfloat162float(x3);
    out[out_idx] = __float2bfloat16_rn(silu(acc));

    if (t == 0) {
        for (std::int32_t s = 0; s < 3; ++s) {
            const std::int32_t pos = T - 3 + s;
            conv_state_out[static_cast<std::int64_t>(s) * C64 + c64] =
                pos < 0 ? history[pos + 3][lane] : x[static_cast<std::int64_t>(pos) * C64 + c64];
        }
    }
    }
    __syncthreads();
    pdl::trigger_dependents();
}

__global__ void causal_conv1d_decode_pdl_kernel(const __nv_bfloat16* x, const __nv_bfloat16* weight,
                                                __nv_bfloat16* conv_state, __nv_bfloat16* out,
                                                std::int32_t C) {
    pdl::wait_for_dependencies();
    const std::int64_t start  = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    const std::int64_t C64    = static_cast<std::int64_t>(C);

    for (std::int64_t c64 = start; c64 < C64; c64 += stride) {
        const std::int32_t c   = static_cast<std::int32_t>(c64);
        const __nv_bfloat16 s0 = conv_state[c];
        const __nv_bfloat16 s1 = conv_state[C64 + c];
        const __nv_bfloat16 s2 = conv_state[2 * C64 + c];
        const __nv_bfloat16 x0 = x[c];

        float acc = 0.0f;
        acc += __bfloat162float(weight[c]) * __bfloat162float(s0);
        acc += __bfloat162float(weight[C64 + c]) * __bfloat162float(s1);
        acc += __bfloat162float(weight[2 * C64 + c]) * __bfloat162float(s2);
        acc += __bfloat162float(weight[3 * C64 + c]) * __bfloat162float(x0);

        out[c]                  = __float2bfloat16_rn(silu(acc));
        conv_state[c]           = s1;
        conv_state[C64 + c]     = s2;
        conv_state[2 * C64 + c] = x0;
    }
    __syncthreads();
    pdl::trigger_dependents();
}

__global__ void causal_conv1d_decode_distinct_pdl_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ conv_state_in, __nv_bfloat16* __restrict__ conv_state_out,
    __nv_bfloat16* __restrict__ out, std::int32_t C) {
    pdl::wait_for_dependencies();
    const std::int64_t start  = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    const std::int64_t C64    = static_cast<std::int64_t>(C);

    for (std::int64_t c64 = start; c64 < C64; c64 += stride) {
        const std::int32_t c   = static_cast<std::int32_t>(c64);
        const __nv_bfloat16 s0 = conv_state_in[c];
        const __nv_bfloat16 s1 = conv_state_in[C64 + c];
        const __nv_bfloat16 s2 = conv_state_in[2 * C64 + c];
        const __nv_bfloat16 x0 = x[c];

        float acc = 0.0f;
        acc += __bfloat162float(weight[c]) * __bfloat162float(s0);
        acc += __bfloat162float(weight[C64 + c]) * __bfloat162float(s1);
        acc += __bfloat162float(weight[2 * C64 + c]) * __bfloat162float(s2);
        acc += __bfloat162float(weight[3 * C64 + c]) * __bfloat162float(x0);

        out[c]                      = __float2bfloat16_rn(silu(acc));
        conv_state_out[c]           = s1;
        conv_state_out[C64 + c]     = s2;
        conv_state_out[2 * C64 + c] = x0;
    }
    __syncthreads();
    pdl::trigger_dependents();
}

__global__ void causal_conv1d_snapshot_decode_pdl_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ conv_states, const std::int32_t* __restrict__ initial_slot,
    const std::int32_t* __restrict__ snapshot_base_slot, __nv_bfloat16* __restrict__ out,
    std::int32_t C, std::int64_t slot_stride) {
    pdl::wait_for_dependencies();
    const std::int64_t start  = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    const std::int64_t C64    = static_cast<std::int64_t>(C);
    const __nv_bfloat16* init =
        conv_states + static_cast<std::int64_t>(*initial_slot) * slot_stride;

    for (std::int64_t c64 = start; c64 < C64; c64 += stride) {
        const std::int32_t c   = static_cast<std::int32_t>(c64);
        const __nv_bfloat16 s0 = init[c];
        const __nv_bfloat16 s1 = init[C64 + c];
        const __nv_bfloat16 s2 = init[2 * C64 + c];
        const __nv_bfloat16 x0 = x[c];

        float acc = 0.0f;
        acc += __bfloat162float(weight[c]) * __bfloat162float(s0);
        acc += __bfloat162float(weight[C64 + c]) * __bfloat162float(s1);
        acc += __bfloat162float(weight[2 * C64 + c]) * __bfloat162float(s2);
        acc += __bfloat162float(weight[3 * C64 + c]) * __bfloat162float(x0);

        out[c] = __float2bfloat16_rn(silu(acc));
        __nv_bfloat16* snapshot =
            conv_states + static_cast<std::int64_t>(*snapshot_base_slot) * slot_stride;
        snapshot[c]           = s1;
        snapshot[C64 + c]     = s2;
        snapshot[2 * C64 + c] = x0;
    }
    __syncthreads();
    pdl::trigger_dependents();
}

__global__ void causal_conv1d_sequence_snapshot_pdl_kernel(
    const __nv_bfloat16* x, const __nv_bfloat16* weight, __nv_bfloat16* conv_states,
    const std::int32_t* initial_slot, const std::int32_t* snapshot_base_slot, __nv_bfloat16* out,
    std::int32_t C, std::int32_t T, std::int64_t slot_stride) {
    pdl::wait_for_dependencies();
    const std::int64_t c64 = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t C64 = static_cast<std::int64_t>(C);
    if (c64 < C64) {

    const std::int32_t slot   = *initial_slot;
    const __nv_bfloat16* init = conv_states + static_cast<std::int64_t>(slot) * slot_stride;
    __nv_bfloat16 s0          = init[c64];
    __nv_bfloat16 s1          = init[C64 + c64];
    __nv_bfloat16 s2          = init[2 * C64 + c64];
    const float w0            = __bfloat162float(weight[c64]);
    const float w1            = __bfloat162float(weight[C64 + c64]);
    const float w2            = __bfloat162float(weight[2 * C64 + c64]);
    const float w3            = __bfloat162float(weight[3 * C64 + c64]);

    for (std::int32_t t = 0; t < T; ++t) {
        const std::int64_t out_idx = static_cast<std::int64_t>(t) * C64 + c64;
        const __nv_bfloat16 x0     = x[out_idx];

        float acc = 0.0f;
        acc += w0 * __bfloat162float(s0);
        acc += w1 * __bfloat162float(s1);
        acc += w2 * __bfloat162float(s2);
        acc += w3 * __bfloat162float(x0);

        out[out_idx] = __float2bfloat16_rn(silu(acc));
        s0           = s1;
        s1           = s2;
        s2           = x0;

        __nv_bfloat16* snapshot =
            conv_states + static_cast<std::int64_t>(*snapshot_base_slot + t) * slot_stride;
        snapshot[c64]           = s0;
        snapshot[C64 + c64]     = s1;
        snapshot[2 * C64 + c64] = s2;
    }
    }
    __syncthreads();
    pdl::trigger_dependents();
}

template <bool Masked>
__global__ void causal_conv1d_batched_sequence_snapshot_pdl_kernel(
    const __nv_bfloat16* x, const __nv_bfloat16* weight, __nv_bfloat16* conv_states,
    const std::int32_t* valid_columns, const std::int32_t* initial_state_slots,
    const std::int32_t* snapshot_base_slots, __nv_bfloat16* out, std::int32_t C, std::int32_t width,
    std::int64_t slot_stride) {
    pdl::wait_for_dependencies();
    const std::int32_t batch = static_cast<std::int32_t>(blockIdx.y);
    const std::int64_t c64   = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t C64   = static_cast<std::int64_t>(C);
    if (c64 < C64) {

    const std::int32_t valid = Masked ? valid_columns[batch] : width;
    const __nv_bfloat16* init =
        conv_states + static_cast<std::int64_t>(initial_state_slots[batch]) * slot_stride;
    __nv_bfloat16 s0            = init[c64];
    __nv_bfloat16 s1            = init[C64 + c64];
    __nv_bfloat16 s2            = init[2 * C64 + c64];
    const float w0              = __bfloat162float(weight[c64]);
    const float w1              = __bfloat162float(weight[C64 + c64]);
    const float w2              = __bfloat162float(weight[2 * C64 + c64]);
    const float w3              = __bfloat162float(weight[3 * C64 + c64]);
    const std::int64_t row_base = static_cast<std::int64_t>(batch) * width * C64;

    for (std::int32_t column = 0; column < width; ++column) {
        const std::int64_t out_idx = row_base + static_cast<std::int64_t>(column) * C64 + c64;
        if (column >= valid) {
            out[out_idx] = __float2bfloat16(0.0f);
            continue;
        }

        const __nv_bfloat16 x0 = x[out_idx];
        float acc              = 0.0f;
        acc += w0 * __bfloat162float(s0);
        acc += w1 * __bfloat162float(s1);
        acc += w2 * __bfloat162float(s2);
        acc += w3 * __bfloat162float(x0);
        out[out_idx] = __float2bfloat16_rn(silu(acc));
        s0           = s1;
        s1           = s2;
        s2           = x0;

        __nv_bfloat16* snapshot =
            conv_states +
            static_cast<std::int64_t>(snapshot_base_slots[batch] + column) * slot_stride;
        snapshot[c64]           = s0;
        snapshot[C64 + c64]     = s1;
        snapshot[2 * C64 + c64] = s2;
    }
    }
    __syncthreads();
    pdl::trigger_dependents();
}

__global__ void causal_conv1d_snapshot_smallt_pdl_kernel(
    const __nv_bfloat16* x, const __nv_bfloat16* weight, __nv_bfloat16* conv_states,
    const std::int32_t* initial_slot, const std::int32_t* snapshot_base_slot, __nv_bfloat16* out,
    std::int32_t C, std::int32_t T, std::int64_t slot_stride) {
    pdl::wait_for_dependencies();
    __shared__ __nv_bfloat16 history[3][kCausalConvChannelTile];
    __shared__ __nv_bfloat16 weights[4][kCausalConvChannelTile];

    const std::int32_t lane = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t t    = static_cast<std::int32_t>(threadIdx.y);
    const std::int64_t c64  = static_cast<std::int64_t>(blockIdx.x) * kCausalConvChannelTile + lane;
    const std::int64_t C64  = static_cast<std::int64_t>(C);
    const bool valid        = c64 < C64;

    if (t == 0) {
        const std::int32_t slot   = *initial_slot;
        const __nv_bfloat16* init = conv_states + static_cast<std::int64_t>(slot) * slot_stride;
        for (std::int32_t s = 0; s < 3; ++s) {
            history[s][lane] =
                valid ? init[static_cast<std::int64_t>(s) * C64 + c64] : __float2bfloat16(0.0f);
        }
        for (std::int32_t r = 0; r < 4; ++r) {
            weights[r][lane] =
                valid ? weight[static_cast<std::int64_t>(r) * C64 + c64] : __float2bfloat16(0.0f);
        }
    }
    __syncthreads();
    if (valid) {

    const std::int32_t p0 = t - 3;
    const std::int32_t p1 = t - 2;
    const std::int32_t p2 = t - 1;
    const __nv_bfloat16 x0 =
        p0 < 0 ? history[p0 + 3][lane] : x[static_cast<std::int64_t>(p0) * C64 + c64];
    const __nv_bfloat16 x1 =
        p1 < 0 ? history[p1 + 3][lane] : x[static_cast<std::int64_t>(p1) * C64 + c64];
    const __nv_bfloat16 x2 =
        p2 < 0 ? history[p2 + 3][lane] : x[static_cast<std::int64_t>(p2) * C64 + c64];
    const std::int64_t out_idx = static_cast<std::int64_t>(t) * C64 + c64;
    const __nv_bfloat16 x3     = x[out_idx];

    float acc = 0.0f;
    acc += __bfloat162float(weights[0][lane]) * __bfloat162float(x0);
    acc += __bfloat162float(weights[1][lane]) * __bfloat162float(x1);
    acc += __bfloat162float(weights[2][lane]) * __bfloat162float(x2);
    acc += __bfloat162float(weights[3][lane]) * __bfloat162float(x3);
    out[out_idx] = __float2bfloat16_rn(silu(acc));

    __nv_bfloat16* snapshot =
        conv_states + static_cast<std::int64_t>(*snapshot_base_slot + t) * slot_stride;
    for (std::int32_t s = 0; s < 3; ++s) {
        const std::int32_t pos = t - 2 + s;
        snapshot[static_cast<std::int64_t>(s) * C64 + c64] =
            pos < 0 ? history[pos + 3][lane] : x[static_cast<std::int64_t>(pos) * C64 + c64];
    }
    }
    __syncthreads();
    pdl::trigger_dependents();
}

template <bool Masked>
__global__ void causal_conv1d_batched_snapshot_smallt_pdl_kernel(
    const __nv_bfloat16* x, const __nv_bfloat16* weight, __nv_bfloat16* conv_states,
    const std::int32_t* valid_columns, const std::int32_t* initial_state_slots,
    const std::int32_t* snapshot_base_slots, __nv_bfloat16* out, std::int32_t C, std::int32_t width,
    std::int64_t slot_stride) {
    pdl::wait_for_dependencies();
    __shared__ __nv_bfloat16 history[3][kCausalConvChannelTile];
    __shared__ __nv_bfloat16 weights[4][kCausalConvChannelTile];

    const std::int32_t batch  = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t lane   = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t column = static_cast<std::int32_t>(threadIdx.y);
    const std::int64_t c64 = static_cast<std::int64_t>(blockIdx.x) * kCausalConvChannelTile + lane;
    const std::int64_t C64 = static_cast<std::int64_t>(C);
    const bool channel_valid = c64 < C64;

    if (column == 0) {
        const __nv_bfloat16* init =
            conv_states + static_cast<std::int64_t>(initial_state_slots[batch]) * slot_stride;
        for (std::int32_t s = 0; s < 3; ++s) {
            history[s][lane] = channel_valid ? init[static_cast<std::int64_t>(s) * C64 + c64]
                                             : __float2bfloat16(0.0f);
        }
        for (std::int32_t r = 0; r < 4; ++r) {
            weights[r][lane] = channel_valid ? weight[static_cast<std::int64_t>(r) * C64 + c64]
                                             : __float2bfloat16(0.0f);
        }
    }
    __syncthreads();
    if (channel_valid) {

    const std::int32_t valid    = Masked ? valid_columns[batch] : width;
    const std::int64_t row_base = static_cast<std::int64_t>(batch) * width * C64;
    const std::int64_t out_idx  = row_base + static_cast<std::int64_t>(column) * C64 + c64;
    if (column >= valid) {
        out[out_idx] = __float2bfloat16(0.0f);
    } else {

    const std::int32_t p0 = column - 3;
    const std::int32_t p1 = column - 2;
    const std::int32_t p2 = column - 1;
    const __nv_bfloat16 x0 =
        p0 < 0 ? history[p0 + 3][lane] : x[row_base + static_cast<std::int64_t>(p0) * C64 + c64];
    const __nv_bfloat16 x1 =
        p1 < 0 ? history[p1 + 3][lane] : x[row_base + static_cast<std::int64_t>(p1) * C64 + c64];
    const __nv_bfloat16 x2 =
        p2 < 0 ? history[p2 + 3][lane] : x[row_base + static_cast<std::int64_t>(p2) * C64 + c64];
    const __nv_bfloat16 x3 = x[out_idx];

    float acc = 0.0f;
    acc += __bfloat162float(weights[0][lane]) * __bfloat162float(x0);
    acc += __bfloat162float(weights[1][lane]) * __bfloat162float(x1);
    acc += __bfloat162float(weights[2][lane]) * __bfloat162float(x2);
    acc += __bfloat162float(weights[3][lane]) * __bfloat162float(x3);
    out[out_idx] = __float2bfloat16_rn(silu(acc));

    __nv_bfloat16* snapshot =
        conv_states + static_cast<std::int64_t>(snapshot_base_slots[batch] + column) * slot_stride;
    for (std::int32_t s = 0; s < 3; ++s) {
        const std::int32_t pos = column - 2 + s;
        snapshot[static_cast<std::int64_t>(s) * C64 + c64] =
            pos < 0 ? history[pos + 3][lane]
                    : x[row_base + static_cast<std::int64_t>(pos) * C64 + c64];
    }
    }
    }
    __syncthreads();
    pdl::trigger_dependents();
}

} // namespace

void causal_conv1d_split_launch(const Tensor& x, const Tensor& weight, const Tensor& state_in,
                                Tensor& state_out, Tensor& query, Tensor& key, Tensor& value,
                                const Tensor& valid, const Tensor& initial,
                                const Tensor& snapshots, cudaStream_t stream) {
    const CausalConvSplitOutput out{static_cast<__nv_bfloat16*>(query.data),
        static_cast<__nv_bfloat16*>(key.data), static_cast<__nv_bfloat16*>(value.data),
        query.ne[0], key.ne[0], value.ne[0]};
    const auto* in = static_cast<const __nv_bfloat16*>(x.data);
    const auto* w = static_cast<const __nv_bfloat16*>(weight.data);
    const auto* si = static_cast<const __nv_bfloat16*>(state_in.data);
    auto* so = static_cast<__nv_bfloat16*>(state_out.data);
    const auto* count = static_cast<const std::int32_t*>(valid.data);
    const int C = x.ne[0], T = x.ne[1];
    if (T > kCausalConvSequenceMaxTokens && weight.is_contiguous() && !snapshots.data) {
        const auto address = reinterpret_cast<std::uintptr_t>(in) |
            reinterpret_cast<std::uintptr_t>(w) | reinterpret_cast<std::uintptr_t>(si) |
            reinterpret_cast<std::uintptr_t>(query.data) | reinterpret_cast<std::uintptr_t>(key.data) |
            reinterpret_cast<std::uintptr_t>(value.data);
        const bool pairs = !((query.ne[0] | key.ne[0] | value.ne[0]) & 1) && !(address & 3);
        if (pairs) {
            CUDA_CHECK(pdl::launch_dependent(
                {dim3(static_cast<unsigned>(prefill_output_grid_for(C / 2, T, 256))), dim3(256), 0,
                 stream},
                causal_conv1d_prefill_pairs_pdl_kernel<CausalConvSplitOutput>, in, w, si, out, C,
                T));
        } else {
            CUDA_CHECK(pdl::launch_dependent(
                {dim3(static_cast<unsigned>(prefill_output_grid_for(C, T, 256))), dim3(256), 0,
                 stream},
                causal_conv1d_prefill_pdl_kernel<CausalConvSplitOutput>, in, w, si, out, C, T));
        }
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(static_cast<unsigned>(grid_for(C, 256, "split state"))), dim3(256), 0, stream},
            causal_conv1d_prefill_state_pdl_kernel, in, si, so, C, T, count));
    } else {
        const std::int64_t slot_stride =
            state_in.nb[2] / static_cast<std::int64_t>(sizeof(__nv_bfloat16));
        const int block = T == 1 || !weight.is_contiguous() ? 256 : 32;
        const dim3 grid(static_cast<unsigned>(grid_for(C, block, "split sequence")),
                        static_cast<unsigned>(x.ne[2]));
        const auto launch = [&]<bool Native>() {
            CUDA_CHECK(pdl::launch_dependent(
                {grid, dim3(block), 0, stream}, causal_conv1d_split_sequence_pdl_kernel<Native>, in,
                w, si, so, out, C, T, slot_stride, count,
                static_cast<const std::int32_t*>(initial.data),
                static_cast<const std::int32_t*>(snapshots.data)));
        };
        if (weight.is_contiguous()) { launch.template operator()<false>(); }
        else { launch.template operator()<true>(); }
    }
}

void causal_conv1d_prefill_launch(const Tensor& x, const Tensor& weight,
                                  const Tensor& conv_state_in, Tensor& conv_state_out, Tensor& out,
                                  cudaStream_t stream, const std::int32_t* valid_len) {
    if (!weight.is_contiguous()) {
        native_taps_launch(x, weight, conv_state_in, conv_state_out, out, stream, valid_len);
        return;
    }
    constexpr int kOutputBlock  = 256;
    constexpr int kChannelBlock = 256;
    constexpr int kPairBlock    = 256;
    const std::int32_t C        = x.ne[0];
    const std::int32_t T        = x.ne[1];
    const auto x_addr           = reinterpret_cast<std::uintptr_t>(x.data);
    const auto w_addr           = reinterpret_cast<std::uintptr_t>(weight.data);
    const auto in_addr          = reinterpret_cast<std::uintptr_t>(conv_state_in.data);
    const auto out_state_addr   = reinterpret_cast<std::uintptr_t>(conv_state_out.data);
    const auto out_addr         = reinterpret_cast<std::uintptr_t>(out.data);

    if (((x_addr | w_addr | in_addr | out_state_addr | out_addr) & (alignof(__nv_bfloat162) - 1)) ==
            0 &&
        (C & 1) == 0) {
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(static_cast<unsigned>(prefill_output_grid_for(C / 2, T, kPairBlock))),
             dim3(kPairBlock), 0, stream},
            causal_conv1d_prefill_pairs_pdl_kernel<__nv_bfloat16*>,
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const __nv_bfloat16*>(weight.data),
            static_cast<const __nv_bfloat16*>(conv_state_in.data),
            static_cast<__nv_bfloat16*>(out.data), C, T));
    } else {
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(static_cast<unsigned>(prefill_output_grid_for(C, T, kOutputBlock))),
             dim3(kOutputBlock), 0, stream},
            causal_conv1d_prefill_pdl_kernel<__nv_bfloat16*>,
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const __nv_bfloat16*>(weight.data),
            static_cast<const __nv_bfloat16*>(conv_state_in.data),
            static_cast<__nv_bfloat16*>(out.data), C, T));
    }

    CUDA_CHECK(pdl::launch_dependent(
        {dim3(static_cast<unsigned>(grid_for(C, kChannelBlock, "prefill state"))),
         dim3(kChannelBlock), 0, stream},
        causal_conv1d_prefill_state_pdl_kernel, static_cast<const __nv_bfloat16*>(x.data),
        static_cast<const __nv_bfloat16*>(conv_state_in.data),
        static_cast<__nv_bfloat16*>(conv_state_out.data), C, T, valid_len));
}

void causal_conv1d_smallt_launch(const Tensor& x, const Tensor& weight, const Tensor& conv_state_in,
                                 Tensor& conv_state_out, Tensor& out, cudaStream_t stream) {
    if (!weight.is_contiguous()) {
        native_taps_launch(x, weight, conv_state_in, conv_state_out, out, stream);
        return;
    }
    const std::int32_t C = x.ne[0];
    const std::int32_t T = x.ne[1];
    const dim3 block(kCausalConvChannelTile, static_cast<unsigned int>(T));
    const int grid = grid_for(C, kCausalConvChannelTile, "small-T");

    CUDA_CHECK(pdl::launch_dependent(
        {dim3(static_cast<unsigned>(grid)), block, 0, stream}, causal_conv1d_smallt_pdl_kernel,
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const __nv_bfloat16*>(weight.data),
        static_cast<const __nv_bfloat16*>(conv_state_in.data),
        static_cast<__nv_bfloat16*>(conv_state_out.data), static_cast<__nv_bfloat16*>(out.data), C,
        T));
}

void causal_conv1d_sequence_launch(const Tensor& x, const Tensor& weight,
                                   const Tensor& conv_state_in, Tensor& conv_state_out, Tensor& out,
                                   cudaStream_t stream) {
    if (!weight.is_contiguous()) {
        native_taps_launch(x, weight, conv_state_in, conv_state_out, out, stream);
        return;
    }
    const std::int32_t C = x.ne[0];
    const std::int32_t T = x.ne[1];
    const int block      = T == 1 ? 256 : 32;

    CUDA_CHECK(pdl::launch_dependent(
        {dim3(static_cast<unsigned>(grid_for(C, block, "sequence"))), dim3(block), 0, stream},
        causal_conv1d_sequence_pdl_kernel, static_cast<const __nv_bfloat16*>(x.data),
        static_cast<const __nv_bfloat16*>(weight.data),
        static_cast<const __nv_bfloat16*>(conv_state_in.data),
        static_cast<__nv_bfloat16*>(conv_state_out.data), static_cast<__nv_bfloat16*>(out.data), C,
        T));
}

void causal_conv1d_decode_launch(const Tensor& x, const Tensor& weight, const Tensor& conv_state_in,
                                 Tensor& conv_state_out, Tensor& out, cudaStream_t stream) {
    if (!weight.is_contiguous()) {
        native_taps_launch(x, weight, conv_state_in, conv_state_out, out, stream);
        return;
    }
    constexpr int kBlock = 256;
    const std::int32_t C = x.ne[0];

    if (conv_state_in.data == conv_state_out.data) {
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(static_cast<unsigned>(grid_for(C, kBlock, "decode"))), dim3(kBlock), 0, stream},
            causal_conv1d_decode_pdl_kernel, static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const __nv_bfloat16*>(weight.data),
            static_cast<__nv_bfloat16*>(conv_state_out.data), static_cast<__nv_bfloat16*>(out.data),
            C));
    } else {
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(static_cast<unsigned>(grid_for(C, kBlock, "distinct decode"))), dim3(kBlock), 0,
             stream},
            causal_conv1d_decode_distinct_pdl_kernel, static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const __nv_bfloat16*>(weight.data),
            static_cast<const __nv_bfloat16*>(conv_state_in.data),
            static_cast<__nv_bfloat16*>(conv_state_out.data), static_cast<__nv_bfloat16*>(out.data),
            C));
    }
}

template <bool Masked>
void launch_batched_sequence_snapshot(const Tensor& x, const Tensor& weight, Tensor& conv_states,
                                      const Tensor& valid_columns,
                                      const Tensor& initial_state_slots,
                                      const Tensor& snapshot_base_slots, Tensor& out,
                                      std::int64_t slot_stride, cudaStream_t stream) {
    const std::int32_t C     = x.ne[0];
    const std::int32_t width = x.ne[1];
    const std::int32_t batch = x.ne[2];
    const int block          = width == 1 ? 256 : 32;
    const dim3 grid(static_cast<unsigned>(grid_for(C, block, "batched sequence snapshot")),
                    static_cast<unsigned int>(batch));
    CUDA_CHECK(pdl::launch_dependent(
        {grid, dim3(block), 0, stream}, causal_conv1d_batched_sequence_snapshot_pdl_kernel<Masked>,
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const __nv_bfloat16*>(weight.data),
        static_cast<__nv_bfloat16*>(conv_states.data),
        Masked ? static_cast<const std::int32_t*>(valid_columns.data) : nullptr,
        static_cast<const std::int32_t*>(initial_state_slots.data),
        static_cast<const std::int32_t*>(snapshot_base_slots.data),
        static_cast<__nv_bfloat16*>(out.data), C, width, slot_stride));
}

template <bool Masked>
void launch_batched_smallt_snapshot(const Tensor& x, const Tensor& weight, Tensor& conv_states,
                                    const Tensor& valid_columns, const Tensor& initial_state_slots,
                                    const Tensor& snapshot_base_slots, Tensor& out,
                                    std::int64_t slot_stride, cudaStream_t stream) {
    const std::int32_t C     = x.ne[0];
    const std::int32_t width = x.ne[1];
    const std::int32_t batch = x.ne[2];
    const dim3 block(kCausalConvChannelTile, static_cast<unsigned int>(width));
    const dim3 grid(static_cast<unsigned>(grid_for(C, kCausalConvChannelTile, "batched small-T snapshot")),
                    static_cast<unsigned int>(batch));
    CUDA_CHECK(pdl::launch_dependent(
        {grid, block, 0, stream}, causal_conv1d_batched_snapshot_smallt_pdl_kernel<Masked>,
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const __nv_bfloat16*>(weight.data),
        static_cast<__nv_bfloat16*>(conv_states.data),
        Masked ? static_cast<const std::int32_t*>(valid_columns.data) : nullptr,
        static_cast<const std::int32_t*>(initial_state_slots.data),
        static_cast<const std::int32_t*>(snapshot_base_slots.data),
        static_cast<__nv_bfloat16*>(out.data), C, width, slot_stride));
}

void causal_conv1d_snapshot_launch(const Tensor& x, const Tensor& weight, Tensor& conv_states,
                                   const Tensor& valid_columns, const Tensor& initial_state_slots,
                                   const Tensor& snapshot_base_slots, Tensor& out,
                                   cudaStream_t stream) {
    if (!weight.is_contiguous()) {
        native_taps_launch(x, weight, conv_states, conv_states, out, stream,
            static_cast<const std::int32_t*>(valid_columns.data),
            static_cast<const std::int32_t*>(initial_state_slots.data),
            static_cast<const std::int32_t*>(snapshot_base_slots.data));
        return;
    }
    const std::int32_t C = x.ne[0];
    const std::int32_t T = x.ne[1];
    const std::int32_t B = x.ne[2];
    const std::int64_t slot_stride =
        conv_states.nb[2] / static_cast<std::int64_t>(sizeof(__nv_bfloat16));

    if (B == 1 && valid_columns.data == nullptr && T == 1) {
        constexpr int kBlock = 256;
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(static_cast<unsigned>(grid_for(C, kBlock, "snapshot decode"))), dim3(kBlock), 0,
             stream},
            causal_conv1d_snapshot_decode_pdl_kernel, static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const __nv_bfloat16*>(weight.data),
            static_cast<__nv_bfloat16*>(conv_states.data),
            static_cast<const std::int32_t*>(initial_state_slots.data),
            static_cast<const std::int32_t*>(snapshot_base_slots.data),
            static_cast<__nv_bfloat16*>(out.data), C, slot_stride));
    } else if (B == 1 && valid_columns.data == nullptr && T <= kCausalConvParallelMaxTokens) {
        const dim3 block(kCausalConvChannelTile, static_cast<unsigned int>(T));
        const int grid = grid_for(C, kCausalConvChannelTile, "small-T snapshot");
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(static_cast<unsigned>(grid)), block, 0, stream},
            causal_conv1d_snapshot_smallt_pdl_kernel, static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const __nv_bfloat16*>(weight.data),
            static_cast<__nv_bfloat16*>(conv_states.data),
            static_cast<const std::int32_t*>(initial_state_slots.data),
            static_cast<const std::int32_t*>(snapshot_base_slots.data),
            static_cast<__nv_bfloat16*>(out.data), C, T, slot_stride));
    } else if (B == 1 && valid_columns.data == nullptr) {
        constexpr int kBlock = 32;
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(static_cast<unsigned>(grid_for(C, kBlock, "sequence snapshot"))), dim3(kBlock),
             0, stream},
            causal_conv1d_sequence_snapshot_pdl_kernel, static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const __nv_bfloat16*>(weight.data),
            static_cast<__nv_bfloat16*>(conv_states.data),
            static_cast<const std::int32_t*>(initial_state_slots.data),
            static_cast<const std::int32_t*>(snapshot_base_slots.data),
            static_cast<__nv_bfloat16*>(out.data), C, T, slot_stride));
    } else if (T == 1) {
        if (valid_columns.data == nullptr) {
            launch_batched_sequence_snapshot<false>(x, weight, conv_states, valid_columns,
                                                    initial_state_slots, snapshot_base_slots, out,
                                                    slot_stride, stream);
        } else {
            launch_batched_sequence_snapshot<true>(x, weight, conv_states, valid_columns,
                                                   initial_state_slots, snapshot_base_slots, out,
                                                   slot_stride, stream);
        }
    } else if (T <= kCausalConvParallelMaxTokens) {
        if (valid_columns.data == nullptr) {
            launch_batched_smallt_snapshot<false>(x, weight, conv_states, valid_columns,
                                                  initial_state_slots, snapshot_base_slots, out,
                                                  slot_stride, stream);
        } else {
            launch_batched_smallt_snapshot<true>(x, weight, conv_states, valid_columns,
                                                 initial_state_slots, snapshot_base_slots, out,
                                                 slot_stride, stream);
        }
    } else if (valid_columns.data == nullptr) {
        launch_batched_sequence_snapshot<false>(x, weight, conv_states, valid_columns,
                                                initial_state_slots, snapshot_base_slots, out,
                                                slot_stride, stream);
    } else {
        launch_batched_sequence_snapshot<true>(x, weight, conv_states, valid_columns,
                                               initial_state_slots, snapshot_base_slots, out,
                                               slot_stride, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace sinfer::ops::detail
