#include "api/ops/ngram_ple.h"

#include "core/device.h"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/warp.cuh"
#include "ops/linear/bf16/bf16_cublaslt.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace sinfer::ops {
namespace {

constexpr int kThreads    = 256;
constexpr int kMaxStreams = 8;

__constant__ std::int8_t kIq4nlValues[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                             1,    13,   25,  38,  53,  69,  89,  113};

// E4M3FN, the same mapping torch.float8_e4m3fn uses: bias 7, no infinity, 0x7F is NaN,
// subnormals are fraction * 2^-9.
__device__ __forceinline__ float e4m3fn_to_float(unsigned word) {
    const float sign      = (word & 0x80u) ? -1.0f : 1.0f;
    const unsigned exponent = (word >> 3) & 0xFu;
    const unsigned fraction = word & 0x7u;
    if (exponent == 0) {
        if (fraction == 0) { return copysignf(0.0f, sign); }
        return copysignf(ldexpf(static_cast<float>(fraction), -9), sign);
    }
    if (exponent == 0xFu && fraction == 0x7u) { return copysignf(nanf(""), sign); }
    // Float32 bias 127 minus E4M3FN bias 7. Add, do not subtract from a small exponent.
    const unsigned bits = ((word & 0x80u) << 24) | ((exponent + 120u) << 23) | (fraction << 20);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float block_sum(float value, float* scratch) {
    value          = warp_reduce_sum(value);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    __syncthreads();
    if (lane == 0) { scratch[warp] = value; }
    __syncthreads();
    float total = 0.0F;
    for (int w = 0; w < static_cast<int>(blockDim.x >> 5); ++w) { total += scratch[w]; }
    return total;
}

// The k-th predecessor of column t: inside the segment it is a column of this call, before
// the segment start it comes from the slot history (oldest first), and -1 marks "none".
__device__ __forceinline__ int predecessor(const int* ids, const int* history, int t, int k,
                                           int begin, int slot, int history_len,
                                           std::int64_t history_slot_stride) {
    const int source = t - k;
    if (source >= begin) { return ids[source]; }
    const int back = begin - source; // 1 = the column just before the segment
    if (back > history_len) { return -1; }
    return history[static_cast<std::int64_t>(slot) * history_slot_stride + (history_len - back)];
}

__global__ void rows_kernel(const int* __restrict__ ids, const int* __restrict__ segment_begin,
                            const int* __restrict__ slots, const int* __restrict__ history,
                            NgramPleHash hash, int history_len, std::int64_t history_slot_stride,
                            int* __restrict__ rows) {
    const int t = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(threadIdx.x);
    if (h >= hash.heads) { return; }
    const int begin = segment_begin[t];
    const int slot  = slots[t];
    std::int64_t ctx[kNgramPleMaxNgram];
    ctx[0]   = ids[t];
    bool cut = false;
    for (int k = 1; k < hash.ngram; ++k) {
        const int token = cut ? -1
                              : predecessor(ids, history, t, k, begin, slot, history_len,
                                            history_slot_stride);
        cut             = cut || token < 0 || token == hash.eos_token;
        ctx[k]          = cut ? hash.eos_token : token;
    }
    const int per_gram = hash.heads / (hash.ngram - 1);
    const int order    = 2 + h / per_gram; // 2 for the bigram heads, 3 for the trigram heads
    std::uint64_t mixed = static_cast<std::uint64_t>(ctx[0]) * hash.multipliers[0];
    for (int j = 1; j < order; ++j) {
        mixed ^= static_cast<std::uint64_t>(ctx[j]) * hash.multipliers[j];
    }
    rows[static_cast<std::int64_t>(t) * hash.heads + h] = static_cast<int>(
        mixed % static_cast<std::uint64_t>(hash.head_vocab_sizes[h]) + hash.head_offsets[h]);
}

// The last column of a segment rewrites its slot's history with the segment's last tokens
// (older entries come from the previous history when the segment is shorter than it). The
// snapshot form instead writes the history after each of a segment's first `snapshot_width`
// columns to that column's snapshot, and runs first: it reads the history the in-place form
// then replaces.
template <bool kSnapshot>
__global__ void history_update_kernel(const int* __restrict__ ids,
                                      const int* __restrict__ segment_begin,
                                      const int* __restrict__ slots,
                                      const int* __restrict__ segment_last, int history_len,
                                      std::int64_t history_slot_stride, int* __restrict__ history,
                                      int snapshot_width, std::int64_t snapshot_slot_stride,
                                      int* __restrict__ snapshots) {
    const int t = static_cast<int>(blockIdx.x);
    if (threadIdx.x != 0) { return; }
    const int begin = segment_begin[t];
    const int slot  = slots[t];
    if constexpr (kSnapshot) {
        if (t - begin >= snapshot_width) { return; }
    } else {
        if (segment_last[t] == 0) { return; }
    }
    int fresh[kNgramPleMaxNgram];
    for (int j = 0; j < history_len; ++j) {
        // entry j (oldest first) is the token history_len-j columns before the next column
        const int back = history_len - j;
        const int source = t + 1 - back;
        if (source >= begin) {
            fresh[j] = ids[source];
        } else {
            const int older = begin - source; // 1 = the column just before the segment
            fresh[j] =
                older > history_len
                    ? -1
                    : history[static_cast<std::int64_t>(slot) * history_slot_stride +
                              (history_len - older)];
        }
    }
    int* destination =
        kSnapshot ? snapshots + static_cast<std::int64_t>(slot) * snapshot_slot_stride +
                        static_cast<std::int64_t>(t - begin) * history_len
                  : history + static_cast<std::int64_t>(slot) * history_slot_stride;
    for (int j = 0; j < history_len; ++j) { destination[j] = fresh[j]; }
}

constexpr int kGatherThreads = 32;

// Decodes one head row per CTA (`grid = (tokens, heads)`) into the [heads*head_dim, T] embedding (BF16).
// Launching per-(token, head) warps exposes `heads` concurrent PCIe/UVA fetches even at T=1 decode,
// and 16-byte coalesced FP8 loads saturate PCIe read transactions.
// IQ4_NL: blocks of 32 values in 18 bytes, value = block_scale * kvalues[nibble].
// FP8_E4M3: one code byte per value at stride row_bytes, value = code * the table's one scale.
template <NgramPleTableFormat kFormat>
__global__ void gather_kernel(const int* __restrict__ rows, const std::uint8_t* __restrict__ table,
                              std::int64_t row_count, int row_bytes, int head_dim, int heads,
                              float table_scale, __nv_bfloat16* __restrict__ embedding) {
    const int t            = static_cast<int>(blockIdx.x);
    const int head         = static_cast<int>(blockIdx.y);
    const int tid          = static_cast<int>(threadIdx.x);
    const std::int64_t row = rows[static_cast<std::int64_t>(t) * heads + head];
    const std::uint8_t* src = table + row * static_cast<std::int64_t>(row_bytes);
    __nv_bfloat16* dst =
        embedding + (static_cast<std::int64_t>(t) * heads + head) * static_cast<std::int64_t>(head_dim);
    (void)row_count;
    if constexpr (kFormat == NgramPleTableFormat::FP8_E4M3) {
        const bool vec16 = ((head_dim & 15) == 0) &&
                           (((reinterpret_cast<std::uintptr_t>(src) |
                              reinterpret_cast<std::uintptr_t>(dst)) &
                             15u) == 0);
        if (vec16) {
            const int chunks = head_dim >> 4;
            for (int chunk = tid; chunk < chunks; chunk += kGatherThreads) {
                const uint4 packed = load_vec<uint4>(src + (chunk << 4));
                const std::uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
                __nv_bfloat162 pairs[8];
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const std::uint32_t v = words[w];
                    const float f0        = e4m3fn_to_float(v & 0xffu) * table_scale;
                    const float f1        = e4m3fn_to_float((v >> 8) & 0xffu) * table_scale;
                    const float f2        = e4m3fn_to_float((v >> 16) & 0xffu) * table_scale;
                    const float f3        = e4m3fn_to_float((v >> 24) & 0xffu) * table_scale;
                    pairs[2 * w]          = __floats2bfloat162_rn(f0, f1);
                    pairs[2 * w + 1]      = __floats2bfloat162_rn(f2, f3);
                }
                uint4 out0, out1;
                std::memcpy(&out0, &pairs[0], sizeof(uint4));
                std::memcpy(&out1, &pairs[4], sizeof(uint4));
                __nv_bfloat16* chunk_dst = dst + (chunk << 4);
                store_vec(chunk_dst, out0);
                store_vec(chunk_dst + 8, out1);
            }
            return;
        }
        for (int within = tid; within < head_dim; within += kGatherThreads) {
            const std::uint8_t code = src[within];
            dst[within]             = __float2bfloat16_rn(e4m3fn_to_float(code) * table_scale);
        }
    } else {
        (void)table_scale;
        const int blocks = head_dim >> 5;
        for (int b = 0; b < blocks; ++b) {
            const std::uint8_t* data = src + static_cast<std::int64_t>(b) * 18;
            const float scale        = __half2float(__ushort_as_half(
                static_cast<unsigned short>(data[0] | (static_cast<unsigned>(data[1]) << 8))));
            const std::uint8_t packed = data[2 + (tid & 15)];
            const int nibble          = tid < 16 ? (packed & 0x0F) : (packed >> 4);
            dst[(b << 5) + tid] =
                __float2bfloat16_rn(scale * static_cast<float>(kIq4nlValues[nibble]));
        }
    }
}

// One block per token: per-stream gates from the normalised key and residual streams, then
// gv = sigmoid(gate) * value and its per-stream normalisation for the convolution.
__global__ void gate_kernel(const __nv_bfloat16* __restrict__ residual,
                            const __nv_bfloat16* __restrict__ key,
                            const __nv_bfloat16* __restrict__ value,
                            const float* __restrict__ norm_key,
                            const float* __restrict__ norm_query,
                            const float* __restrict__ norm_conv, int hidden, int streams,
                            float eps, __nv_bfloat16* __restrict__ gated,
                            __nv_bfloat16* __restrict__ gated_normalized) {
    __shared__ float scratch[kThreads / 32];
    __shared__ float inv_key[kMaxStreams];
    __shared__ float inv_query[kMaxStreams];
    __shared__ float gate[kMaxStreams];
    const int t             = static_cast<int>(blockIdx.x);
    const int width         = hidden * streams;
    const std::int64_t base = static_cast<std::int64_t>(t) * width;
    const __nv_bfloat16* x  = residual + base;
    const __nv_bfloat16* k  = key + base;
    const __nv_bfloat16* v  = value + static_cast<std::int64_t>(t) * hidden;

    for (int s = 0; s < streams; ++s) {
        float sum_k = 0.0F;
        float sum_x = 0.0F;
        for (int d = static_cast<int>(threadIdx.x); d < hidden; d += kThreads) {
            const float kv = __bfloat162float(k[s * hidden + d]);
            const float xv = __bfloat162float(x[s * hidden + d]);
            sum_k          = fmaf(kv, kv, sum_k);
            sum_x          = fmaf(xv, xv, sum_x);
        }
        const float total_k = block_sum(sum_k, scratch);
        const float total_x = block_sum(sum_x, scratch);
        if (threadIdx.x == 0) {
            inv_key[s]   = rsqrtf(total_k / static_cast<float>(hidden) + eps);
            inv_query[s] = rsqrtf(total_x / static_cast<float>(hidden) + eps);
        }
    }
    __syncthreads();
    for (int s = 0; s < streams; ++s) {
        float dot = 0.0F;
        for (int d = static_cast<int>(threadIdx.x); d < hidden; d += kThreads) {
            const int i    = s * hidden + d;
            const float kn = __bfloat162float(k[i]) * inv_key[s] * norm_key[i];
            const float qn = __bfloat162float(x[i]) * inv_query[s] * norm_query[i];
            dot            = fmaf(kn, qn, dot);
        }
        const float total = block_sum(dot, scratch);
        if (threadIdx.x == 0) {
            const float scaled    = total * rsqrtf(static_cast<float>(hidden));
            const float magnitude = sqrtf(fmaxf(fabsf(scaled), 1e-6F));
            gate[s]               = sigmoid(copysignf(magnitude, scaled));
        }
    }
    __syncthreads();
    // gv_s = gate_s * value; its RMS is |gate_s| times the RMS of value.
    float sum_v = 0.0F;
    for (int d = static_cast<int>(threadIdx.x); d < hidden; d += kThreads) {
        const float vv = __bfloat162float(v[d]);
        sum_v          = fmaf(vv, vv, sum_v);
    }
    const float mean_v2 = block_sum(sum_v, scratch) / static_cast<float>(hidden);
    for (int s = 0; s < streams; ++s) {
        const float g   = gate[s];
        const float inv = rsqrtf(mean_v2 * g * g + eps);
        for (int d = static_cast<int>(threadIdx.x); d < hidden; d += kThreads) {
            const int i      = s * hidden + d;
            const float gv   = g * __bfloat162float(v[d]);
            gated[base + i]  = __float2bfloat16_rn(gv);
            gated_normalized[base + i] = __float2bfloat16_rn(gv * inv * norm_conv[i]);
        }
    }
}

// Column t of channel c, `back` positions before it: inside the segment a column of this
// call, before it the slot's convolution state (oldest first), zero beyond the state.
__device__ __forceinline__ float conv_input(const __nv_bfloat16* normalized,
                                            const __nv_bfloat16* conv_state, int width, int c,
                                            int t, int back, int begin, int slot, int history,
                                            std::int64_t conv_slot_stride) {
    const int source = t - back;
    if (source >= begin) {
        return __bfloat162float(normalized[static_cast<std::int64_t>(source) * width + c]);
    }
    const int older = begin - source; // 1 = the column just before the segment
    if (older > history) { return 0.0F; }
    const int column = history - older;
    return __bfloat162float(
        conv_state[static_cast<std::int64_t>(slot) * conv_slot_stride +
                   static_cast<std::int64_t>(c) * history + column]);
}

// residual += gv + silu(sum_k w[c,k] * input(t - (kernel-1-k)*dilation)).
__global__ void ple_conv_kernel(const __nv_bfloat16* __restrict__ gated,
                            const __nv_bfloat16* __restrict__ normalized,
                            const __nv_bfloat16* __restrict__ weight,
                            const __nv_bfloat16* __restrict__ conv_state,
                            const int* __restrict__ segment_begin, const int* __restrict__ slots,
                            int width, int kernel, int dilation, int history,
                            std::int64_t conv_slot_stride,
                            __nv_bfloat16* __restrict__ residual) {
    const int t = static_cast<int>(blockIdx.y);
    const int c = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
    if (c >= width) { return; }
    const int begin = segment_begin[t];
    const int slot  = slots[t];
    float acc       = 0.0F;
    for (int k = 0; k < kernel; ++k) {
        const int back = (kernel - 1 - k) * dilation;
        const float w  = __bfloat162float(weight[static_cast<std::int64_t>(k) * width + c]);
        acc = fmaf(w, conv_input(normalized, conv_state, width, c, t, back, begin, slot, history,
                                 conv_slot_stride),
                   acc);
    }
    const std::int64_t i = static_cast<std::int64_t>(t) * width + c;
    const float value = __bfloat162float(residual[i]) + __bfloat162float(gated[i]) + silu(acc);
    residual[i]       = __float2bfloat16_rn(value);
}

// The last column of a segment rewrites its slot's convolution state with the last `history`
// normalised columns (older ones from the previous state when the segment is shorter). The
// snapshot form writes the state after each of a segment's first `snapshot_width` columns to
// that column's snapshot instead, and runs before the in-place form, as the history's does.
template <bool kSnapshot>
__global__ void ple_conv_state_update_kernel(const __nv_bfloat16* __restrict__ normalized,
                                         const int* __restrict__ segment_begin,
                                         const int* __restrict__ slots,
                                         const int* __restrict__ segment_last, int width,
                                         int history, std::int64_t conv_slot_stride,
                                         __nv_bfloat16* __restrict__ conv_state,
                                         int snapshot_width, std::int64_t snapshot_slot_stride,
                                         __nv_bfloat16* __restrict__ snapshots) {
    const int t = static_cast<int>(blockIdx.y);
    const int c = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
    if (c >= width) { return; }
    const int begin = segment_begin[t];
    const int slot  = slots[t];
    if constexpr (kSnapshot) {
        if (t - begin >= snapshot_width) { return; }
    } else {
        if (segment_last[t] == 0) { return; }
    }
    float fresh[16];
    for (int j = 0; j < history; ++j) {
        // entry j (oldest first) is history-j columns before the next column
        fresh[j] = conv_input(normalized, conv_state, width, c, t + 1, history - j, begin, slot,
                              history, conv_slot_stride);
    }
    __nv_bfloat16* destination =
        kSnapshot ? snapshots + static_cast<std::int64_t>(slot) * snapshot_slot_stride +
                        (static_cast<std::int64_t>(t - begin) * width + c) * history
                  : conv_state + static_cast<std::int64_t>(slot) * conv_slot_stride +
                        static_cast<std::int64_t>(c) * history;
    for (int j = 0; j < history; ++j) { destination[j] = __float2bfloat16_rn(fresh[j]); }
}

// Single-token (T=1) fused gate + ple_conv + state_update kernel (-2/-3 Layer-1 launches):
// keeps gated and normalized values in registers without GMEM intermediate allocations/traffic.
template <bool kSnapshot>
__global__ __launch_bounds__(kThreads) void ple_gate_conv_state_t1_kernel(
    __nv_bfloat16* __restrict__ residual, const __nv_bfloat16* __restrict__ key,
    const __nv_bfloat16* __restrict__ value, const float* __restrict__ norm_key,
    const float* __restrict__ norm_query, const float* __restrict__ norm_conv,
    const __nv_bfloat16* __restrict__ conv_weight, const int* __restrict__ segment_begin,
    const int* __restrict__ slots, const int* __restrict__ segment_last, int hidden, int streams,
    int conv_kernel, int dilation, int history, float eps, std::int64_t conv_slot_stride,
    __nv_bfloat16* __restrict__ conv_state, int snapshot_width,
    std::int64_t snapshot_slot_stride, __nv_bfloat16* __restrict__ snapshots) {
    __shared__ float scratch[kThreads / 32];
    __shared__ float inv_key[kMaxStreams];
    __shared__ float inv_query[kMaxStreams];
    __shared__ float gate[kMaxStreams];

    const int width = hidden * streams;
    for (int s = 0; s < streams; ++s) {
        float sum_k = 0.0F;
        float sum_x = 0.0F;
        for (int d = static_cast<int>(threadIdx.x); d < hidden; d += kThreads) {
            const int i    = s * hidden + d;
            const float kv = __bfloat162float(key[i]);
            const float xv = __bfloat162float(residual[i]);
            sum_k          = fmaf(kv, kv, sum_k);
            sum_x          = fmaf(xv, xv, sum_x);
        }
        const float total_k = block_sum(sum_k, scratch);
        const float total_x = block_sum(sum_x, scratch);
        if (threadIdx.x == 0) {
            inv_key[s]   = rsqrtf(total_k / static_cast<float>(hidden) + eps);
            inv_query[s] = rsqrtf(total_x / static_cast<float>(hidden) + eps);
        }
    }
    __syncthreads();
    for (int s = 0; s < streams; ++s) {
        float dot = 0.0F;
        for (int d = static_cast<int>(threadIdx.x); d < hidden; d += kThreads) {
            const int i    = s * hidden + d;
            const float kn = __bfloat162float(key[i]) * inv_key[s] * norm_key[i];
            const float qn = __bfloat162float(residual[i]) * inv_query[s] * norm_query[i];
            dot            = fmaf(kn, qn, dot);
        }
        const float total = block_sum(dot, scratch);
        if (threadIdx.x == 0) {
            const float scaled    = total * rsqrtf(static_cast<float>(hidden));
            const float magnitude = sqrtf(fmaxf(fabsf(scaled), 1e-6F));
            gate[s]               = sigmoid(copysignf(magnitude, scaled));
        }
    }
    __syncthreads();

    float sum_v = 0.0F;
    for (int d = static_cast<int>(threadIdx.x); d < hidden; d += kThreads) {
        const float vv = __bfloat162float(value[d]);
        sum_v          = fmaf(vv, vv, sum_v);
    }
    const float mean_v2 = block_sum(sum_v, scratch) / static_cast<float>(hidden);

    const int begin        = segment_begin[0];
    const int slot         = slots[0];
    const bool do_snap_t0  = kSnapshot && (0 - begin < snapshot_width);
    const bool do_last_t0  = (segment_last[0] != 0);
    const auto state_entry = [&](int c, int source) -> float {
        const int older = begin - source;
        if (older <= 0 || older > history) { return 0.0F; }
        const int col = history - older;
        return __bfloat162float(
            conv_state[static_cast<std::int64_t>(slot) * conv_slot_stride +
                       static_cast<std::int64_t>(c) * history + col]);
    };

    for (int s = 0; s < streams; ++s) {
        const float g   = gate[s];
        const float inv = rsqrtf(mean_v2 * g * g + eps);
        for (int d = static_cast<int>(threadIdx.x); d < hidden; d += kThreads) {
            const int c          = s * hidden + d;
            const float gv       = g * __bfloat162float(value[d]);
            const float gv_bf    = __bfloat162float(__float2bfloat16_rn(gv));
            const float norm_bf  = __bfloat162float(__float2bfloat16_rn(gv * inv * norm_conv[c]));

            float acc = 0.0F;
            for (int k = 0; k < conv_kernel; ++k) {
                const int back   = (conv_kernel - 1 - k) * dilation;
                const int source = -back;
                const float w    = __bfloat162float(conv_weight[static_cast<std::int64_t>(k) * width + c]);
                const float in_v =
                    (source == 0 && 0 >= begin) ? norm_bf : state_entry(c, source);
                acc = fmaf(w, in_v, acc);
            }
            residual[c] = __float2bfloat16_rn(__bfloat162float(residual[c]) + gv_bf + silu(acc));

            if (do_snap_t0 || do_last_t0) {
                float fresh[16];
                for (int j = 0; j < history; ++j) {
                    const int source = 1 - (history - j);
                    fresh[j] =
                        (source == 0 && 0 >= begin) ? norm_bf : state_entry(c, source);
                }
                if (do_snap_t0) {
                    __nv_bfloat16* snap_dst =
                        snapshots + static_cast<std::int64_t>(slot) * snapshot_slot_stride +
                        (static_cast<std::int64_t>(0 - begin) * width + c) * history;
                    for (int j = 0; j < history; ++j) {
                        snap_dst[j] = __float2bfloat16_rn(fresh[j]);
                    }
                }
                if (do_last_t0) {
                    __nv_bfloat16* state_dst =
                        conv_state + static_cast<std::int64_t>(slot) * conv_slot_stride +
                        static_cast<std::int64_t>(c) * history;
                    for (int j = 0; j < history; ++j) {
                        state_dst[j] = __float2bfloat16_rn(fresh[j]);
                    }
                }
            }
        }
    }
}

// Multi-token (1 < tokens <= 32) fused conv + snapshot + state_update kernel:
// one thread per channel walks t = 0..tokens-1 sequentially, eliminating inter-CTA conv_state
// write hazards while merging 2-3 launches cleanly into 1.
template <bool kSnapshot>
__global__ __launch_bounds__(kThreads) void ple_conv_state_fused_kernel(
    const __nv_bfloat16* __restrict__ gated, const __nv_bfloat16* __restrict__ normalized,
    const __nv_bfloat16* __restrict__ weight, const int* __restrict__ segment_begin,
    const int* __restrict__ slots, const int* __restrict__ segment_last, int tokens, int width,
    int kernel, int dilation, int history, std::int64_t conv_slot_stride,
    __nv_bfloat16* __restrict__ conv_state, int snapshot_width, std::int64_t snapshot_slot_stride,
    __nv_bfloat16* __restrict__ snapshots, __nv_bfloat16* __restrict__ residual) {
    const int c = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
    if (c >= width) { return; }

    for (int t = 0; t < tokens; ++t) {
        const int begin = segment_begin[t];
        const int slot  = slots[t];
        float acc       = 0.0F;
        for (int k = 0; k < kernel; ++k) {
            const int back = (kernel - 1 - k) * dilation;
            const float w  = __bfloat162float(weight[static_cast<std::int64_t>(k) * width + c]);
            acc = fmaf(w, conv_input(normalized, conv_state, width, c, t, back, begin, slot, history,
                                     conv_slot_stride),
                       acc);
        }
        const std::int64_t i = static_cast<std::int64_t>(t) * width + c;
        const float value    = __bfloat162float(residual[i]) + __bfloat162float(gated[i]) + silu(acc);
        residual[i]          = __float2bfloat16_rn(value);

        const bool do_snap = kSnapshot && (t - begin < snapshot_width);
        const bool do_last = (segment_last[t] != 0);
        if (do_snap || do_last) {
            float fresh[16];
            for (int j = 0; j < history; ++j) {
                fresh[j] = conv_input(normalized, conv_state, width, c, t + 1, history - j, begin,
                                      slot, history, conv_slot_stride);
            }
            if (do_snap) {
                __nv_bfloat16* snap_dst =
                    snapshots + static_cast<std::int64_t>(slot) * snapshot_slot_stride +
                    (static_cast<std::int64_t>(t - begin) * width + c) * history;
                for (int j = 0; j < history; ++j) { snap_dst[j] = __float2bfloat16_rn(fresh[j]); }
            }
            if (do_last) {
                __nv_bfloat16* state_dst =
                    conv_state + static_cast<std::int64_t>(slot) * conv_slot_stride +
                    static_cast<std::int64_t>(c) * history;
                for (int j = 0; j < history; ++j) { state_dst[j] = __float2bfloat16_rn(fresh[j]); }
            }
        }
    }
}

__global__ void mark_last_kernel(int* __restrict__ flags, const int* __restrict__ count, int base,
                                 int columns) {
    int index = base + *count - 1;
    if (index < 0) { index = 0; }
    if (index >= columns) { index = columns - 1; }
    flags[index] = 1;
}

void require_shape(const Tensor& tensor, DType dtype, std::int32_t rows, std::int32_t tokens,
                   const char* name) {
    if (tensor.dtype != dtype || tensor.ne[0] != rows || tensor.ne[1] != tokens ||
        tensor.ne[2] != 1 || tensor.ne[3] != 1 || !tensor.is_contiguous() ||
        tensor.data == nullptr) {
        throw std::invalid_argument(std::string("ngram_ple: invalid ") + name);
    }
}

void require_vector(const Tensor& tensor, DType dtype, std::int32_t n, const char* name) {
    if (tensor.dtype != dtype || tensor.ne[0] != n || tensor.numel() != n || tensor.data == nullptr) {
        throw std::invalid_argument(std::string("ngram_ple: invalid ") + name);
    }
}

void require_bf16_weight(const Weight& weight, std::int32_t n, std::int32_t k, const char* name) {
    if (weight.qtype != QType::BF16_CTRL || weight.layout != QuantLayout::Contiguous ||
        weight.qdata == nullptr || weight.ndim != 2 || weight.n != n || weight.k != k) {
        throw std::invalid_argument(std::string("ngram_ple: ") + name + " must be BF16 [" +
                                    std::to_string(n) + "," + std::to_string(k) + "]");
    }
}

unsigned grid_for(std::int64_t count) {
    return static_cast<unsigned>((count + kThreads - 1) / kThreads);
}

} // namespace

__global__ void expand_columns_kernel(const int* __restrict__ slots_in, int width, int columns,
                                      int* __restrict__ slots_out, int* __restrict__ begin,
                                      int* __restrict__ last) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= columns) { return; }
    const int lane   = i / width;
    const int offset = i - lane * width;
    slots_out[i]     = slots_in[lane];
    begin[i]         = lane * width;
    last[i]          = offset == width - 1 ? 1 : 0;
}

void ngram_ple_expand_columns(const Tensor& slots_in, std::int32_t width, Tensor& slots_out,
                              Tensor& segment_begin, Tensor& segment_last, cudaStream_t stream) {
    const std::int32_t columns = static_cast<std::int32_t>(slots_out.numel());
    if (width <= 0 || columns <= 0 || slots_in.dtype != DType::I32 ||
        slots_out.dtype != DType::I32 || segment_begin.dtype != DType::I32 ||
        segment_last.dtype != DType::I32 || columns != slots_in.numel() * width ||
        segment_begin.numel() != columns || segment_last.numel() != columns) {
        throw std::invalid_argument("ngram_ple_expand_columns: invalid operands");
    }
    constexpr int kBlock = 128;
    expand_columns_kernel<<<(columns + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
        static_cast<const int*>(slots_in.data), width, columns,
        static_cast<int*>(slots_out.data), static_cast<int*>(segment_begin.data),
        static_cast<int*>(segment_last.data));
    CUDA_CHECK(cudaGetLastError());
}

void ngram_ple_mark_segment_last(Tensor& flags, const Tensor& count_scalar, std::int32_t base,
                                 cudaStream_t stream) {
    if (flags.dtype != DType::I32 || flags.numel() <= 0 || flags.data == nullptr ||
        count_scalar.dtype != DType::I32 || count_scalar.data == nullptr) {
        throw std::invalid_argument("ngram_ple_mark_segment_last: invalid operands");
    }
    mark_last_kernel<<<1, 1, 0, stream>>>(static_cast<int*>(flags.data),
                                          static_cast<const int*>(count_scalar.data), base,
                                          static_cast<int>(flags.numel()));
    CUDA_CHECK(cudaGetLastError());
}

std::size_t ngram_ple_workspace_capacity_bytes(std::int32_t streams, std::int32_t hidden,
                                               std::int32_t embed_dim, std::int32_t heads,
                                               std::int32_t min_tokens, std::int32_t max_tokens) {
    if (streams < 1 || streams > kMaxStreams || hidden <= 0 || embed_dim <= 0 || heads <= 0 ||
        heads > kNgramPleMaxHeads || min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("ngram_ple: invalid workspace query");
    }
    const auto round   = [](std::size_t bytes) { return (bytes + 255) / 256 * 256; };
    const auto tokens  = static_cast<std::size_t>(max_tokens);
    const auto width   = static_cast<std::size_t>(streams) * hidden;
    // rows I32 [heads,T], embedding BF16 [embed,T], key BF16 [width,T], value BF16 [hidden,T],
    // gated BF16 [width,T], normalised BF16 [width,T]
    return round(static_cast<std::size_t>(heads) * tokens * 4) +
           round(static_cast<std::size_t>(embed_dim) * tokens * 2) + round(width * tokens * 2) +
           round(static_cast<std::size_t>(hidden) * tokens * 2) + 2 * round(width * tokens * 2) +
           6 * 256;
}

namespace {

bool is_slot_strided_contiguous(const Tensor& tensor, DType dtype,
                                std::initializer_list<std::int32_t> shape, int slot_dim) {
    const Tensor expected(nullptr, dtype, shape);
    if (tensor.data == nullptr || tensor.dtype != dtype) { return false; }
    const auto elem_size = static_cast<std::int64_t>(dtype_size(dtype));
    if (tensor.nb[0] != elem_size) { return false; }
    for (int dim = 0; dim < 4; ++dim) {
        if (tensor.ne[dim] != expected.ne[dim]) { return false; }
        if (dim < slot_dim && tensor.ne[dim] != 1 && tensor.nb[dim] != expected.nb[dim]) {
            return false;
        }
    }
    return tensor.nb[slot_dim] >= expected.nb[slot_dim] &&
           (elem_size <= 0 || (tensor.nb[slot_dim] % elem_size) == 0);
}

void validate_ple_lookup(const NgramPleColumns& columns, const NgramPleHash& hash,
                         const NgramPleTable& table, const NgramPleState& state,
                         std::int32_t tokens, bool& snapshots, std::int32_t& snapshot_width) {
    if (hash.ngram < 2 || hash.ngram > kNgramPleMaxNgram || hash.heads <= 0 ||
        hash.heads > kNgramPleMaxHeads || (hash.heads % (hash.ngram - 1)) != 0) {
        throw std::invalid_argument("ngram_ple: invalid hash geometry");
    }
    if (table.rows == nullptr || table.row_count <= 0 || table.head_dim <= 0) {
        throw std::invalid_argument("ngram_ple: invalid table");
    }
    if (table.format == NgramPleTableFormat::IQ4_NL) {
        if ((table.head_dim % 32) != 0 || table.row_bytes != table.head_dim / 32 * 18) {
            throw std::invalid_argument("ngram_ple: invalid IQ4_NL table");
        }
    } else if (table.format == NgramPleTableFormat::FP8_E4M3) {
        if (table.row_bytes != table.head_dim || !(table.scale > 0.0f) || !std::isfinite(table.scale)) {
            throw std::invalid_argument("ngram_ple: invalid FP8 table");
        }
    } else {
        throw std::invalid_argument("ngram_ple: unknown table format");
    }
    for (int h = 0; h < hash.heads; ++h) {
        if (hash.head_vocab_sizes[h] <= 0 || hash.head_offsets[h] < 0 ||
            static_cast<std::int64_t>(hash.head_offsets[h]) + hash.head_vocab_sizes[h] >
                table.row_count) {
            throw std::invalid_argument("ngram_ple: head range exceeds the table");
        }
    }
    require_vector(columns.ids, DType::I32, tokens, "ids");
    require_vector(columns.segment_begin, DType::I32, tokens, "segment_begin");
    require_vector(columns.slots, DType::I32, tokens, "slots");
    require_vector(columns.segment_last, DType::I32, tokens, "segment_last");
    const std::int32_t slot_count = state.history.ne[1];
    if (slot_count <= 0 ||
        !is_slot_strided_contiguous(state.history, DType::I32, {hash.ngram - 1, slot_count}, 1)) {
        throw std::invalid_argument("ngram_ple: history must be I32 [ngram-1, slots]");
    }
    snapshots      = state.history_snapshots.data != nullptr;
    snapshot_width = snapshots ? state.history_snapshots.ne[1] : 0;
    if (snapshots &&
        (snapshot_width <= 0 ||
         !is_slot_strided_contiguous(state.history_snapshots, DType::I32,
                                     {hash.ngram - 1, snapshot_width, slot_count}, 2))) {
        throw std::invalid_argument("ngram_ple: history_snapshots must be I32 [ngram-1, columns, slots]");
    }
}

void launch_ple_hash_and_gather(const NgramPleColumns& columns, const NgramPleHash& hash,
                                const NgramPleTable& table, NgramPleState& state,
                                std::int32_t tokens, bool snapshots, std::int32_t snapshot_width,
                                Tensor& rows, Tensor& embedding, cudaStream_t stream) {
    const std::int64_t i32_bytes = static_cast<std::int64_t>(dtype_size(DType::I32));
    const std::int64_t history_slot_stride = state.history.nb[1] / i32_bytes;
    const std::int64_t snapshot_slot_stride =
        snapshots ? state.history_snapshots.nb[2] / i32_bytes : 0;
    const auto* ids               = static_cast<const int*>(columns.ids.data);
    const auto* begin             = static_cast<const int*>(columns.segment_begin.data);
    const auto* slots             = static_cast<const int*>(columns.slots.data);
    const auto* last              = static_cast<const int*>(columns.segment_last.data);
    auto* history_ptr             = static_cast<int*>(state.history.data);

    rows_kernel<<<static_cast<unsigned>(tokens), 32, 0, stream>>>(
        ids, begin, slots, history_ptr, hash, hash.ngram - 1, history_slot_stride,
        static_cast<int*>(rows.data));
    CUDA_CHECK(cudaGetLastError());
    if (snapshots) {
        history_update_kernel<true><<<static_cast<unsigned>(tokens), 32, 0, stream>>>(
            ids, begin, slots, last, hash.ngram - 1, history_slot_stride, history_ptr,
            snapshot_width, snapshot_slot_stride,
            static_cast<int*>(state.history_snapshots.data));
        CUDA_CHECK(cudaGetLastError());
    }
    history_update_kernel<false><<<static_cast<unsigned>(tokens), 32, 0, stream>>>(
        ids, begin, slots, last, hash.ngram - 1, history_slot_stride, history_ptr, 0, 0, nullptr);
    CUDA_CHECK(cudaGetLastError());
    const auto* row_ids = static_cast<const int*>(rows.data);
    auto* embedded      = static_cast<__nv_bfloat16*>(embedding.data);
    const auto* codes   = static_cast<const std::uint8_t*>(table.rows);
    const dim3 gather_grid(static_cast<unsigned>(tokens), static_cast<unsigned>(hash.heads));
    if (table.format == NgramPleTableFormat::FP8_E4M3) {
        gather_kernel<NgramPleTableFormat::FP8_E4M3><<<gather_grid, kGatherThreads, 0, stream>>>(
            row_ids, codes, table.row_count, table.row_bytes, table.head_dim, hash.heads,
            table.scale, embedded);
    } else {
        gather_kernel<NgramPleTableFormat::IQ4_NL><<<gather_grid, kGatherThreads, 0, stream>>>(
            row_ids, codes, table.row_count, table.row_bytes, table.head_dim, hash.heads,
            table.scale, embedded);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ngram_ple_forward_impl(Tensor& residual, const NgramPleColumns& columns,
                            const NgramPleHash& hash, const NgramPleTable& table,
                            const NgramPleWeights& weights, NgramPleState& state,
                            const Tensor* prefetched_embedding, std::int32_t streams,
                            std::int32_t conv_kernel, std::int32_t conv_dilation, float eps,
                            WorkspaceArena& workspace, cudaStream_t stream) {
    const std::int32_t width  = residual.ne[0];
    const std::int32_t tokens = residual.ne[1];
    if (streams < 1 || streams > kMaxStreams || (width % streams) != 0) {
        throw std::invalid_argument("ngram_ple: residual width is not a stream multiple");
    }
    const std::int32_t hidden = width / streams;
    bool snapshots            = false;
    std::int32_t snapshot_width = 0;
    validate_ple_lookup(columns, hash, table, state, tokens, snapshots, snapshot_width);

    const std::int32_t embed_dim = hash.heads * table.head_dim;
    const std::int32_t history   = (conv_kernel - 1) * conv_dilation;
    if (conv_kernel < 1 || conv_dilation < 1 || history > 16 || !(eps > 0.0F)) {
        throw std::invalid_argument("ngram_ple: invalid convolution geometry or eps");
    }
    require_shape(residual, DType::BF16, width, tokens, "residual");
    require_bf16_weight(weights.key, width, embed_dim, "key");
    require_bf16_weight(weights.value, hidden, embed_dim, "value");
    require_vector(weights.norm_key, DType::FP32, width, "norm_key");
    require_vector(weights.norm_query, DType::FP32, width, "norm_query");
    require_vector(weights.norm_conv, DType::FP32, width, "norm_conv");
    if (weights.convolution.dtype != DType::BF16 || weights.convolution.ne[0] != width ||
        weights.convolution.ne[1] != conv_kernel ||
        weights.convolution.numel() != static_cast<std::int64_t>(conv_kernel) * width ||
        !weights.convolution.is_contiguous() || weights.convolution.data == nullptr) {
        throw std::invalid_argument("ngram_ple: convolution must be BF16 [streams*hidden, kernel]");
    }
    const std::int32_t slot_count = state.history.ne[1];
    if (!is_slot_strided_contiguous(state.conv_state, DType::BF16, {history, width, slot_count},
                                    2)) {
        throw std::invalid_argument(
            "ngram_ple: conv_state must be BF16 [history, streams*hidden, slots]");
    }
    if (snapshots != (state.conv_snapshots.data != nullptr)) {
        throw std::invalid_argument("ngram_ple: snapshots come as a history and conv pair");
    }
    if (snapshots &&
        !is_slot_strided_contiguous(state.conv_snapshots, DType::BF16,
                                    {history, width, snapshot_width, slot_count}, 3)) {
        throw std::invalid_argument(
            "ngram_ple: snapshots must be I32 [ngram-1, columns, slots] and BF16 "
            "[history, streams*hidden, columns, slots]");
    }
    if (prefetched_embedding != nullptr) {
        require_shape(*prefetched_embedding, DType::BF16, embed_dim, tokens, "prefetched_embedding");
    }

    auto scope = workspace.scope();
    const Tensor* embedding_ptr = prefetched_embedding;
    Tensor owned_embedding;
    if (embedding_ptr == nullptr) {
        Tensor rows     = workspace.alloc(DType::I32, {hash.heads, tokens});
        owned_embedding = workspace.alloc(DType::BF16, {embed_dim, tokens});
        launch_ple_hash_and_gather(columns, hash, table, state, tokens, snapshots, snapshot_width,
                                   rows, owned_embedding, stream);
        embedding_ptr = &owned_embedding;
    }

    Tensor key   = workspace.alloc(DType::BF16, {width, tokens});
    Tensor value = workspace.alloc(DType::BF16, {hidden, tokens});

    const auto* begin                  = static_cast<const int*>(columns.segment_begin.data);
    const auto* slots                  = static_cast<const int*>(columns.slots.data);
    const auto* last                   = static_cast<const int*>(columns.segment_last.data);
    auto* conv_state                   = static_cast<__nv_bfloat16*>(state.conv_state.data);
    const std::int64_t bf16_bytes      = static_cast<std::int64_t>(dtype_size(DType::BF16));
    const std::int64_t conv_slot_stride = state.conv_state.nb[2] / bf16_bytes;
    const std::int64_t conv_snapshot_slot_stride =
        snapshots ? state.conv_snapshots.nb[3] / bf16_bytes : 0;

    detail::bf16_cublaslt_gemm(weights.key, *embedding_ptr, key, stream);
    detail::bf16_cublaslt_gemm(weights.value, *embedding_ptr, value, stream);

    static const bool ple_fused_enabled = [] {
        const char* raw = std::getenv("LUMENFOLD_PLE_FUSED");
        return raw == nullptr || std::strcmp(raw, "0") != 0;
    }();
    if (ple_fused_enabled && tokens == 1) {
        if (snapshots) {
            ple_gate_conv_state_t1_kernel<true><<<1, kThreads, 0, stream>>>(
                static_cast<__nv_bfloat16*>(residual.data),
                static_cast<const __nv_bfloat16*>(key.data),
                static_cast<const __nv_bfloat16*>(value.data),
                static_cast<const float*>(weights.norm_key.data),
                static_cast<const float*>(weights.norm_query.data),
                static_cast<const float*>(weights.norm_conv.data),
                static_cast<const __nv_bfloat16*>(weights.convolution.data), begin, slots, last,
                hidden, streams, conv_kernel, conv_dilation, history, eps, conv_slot_stride,
                conv_state, snapshot_width, conv_snapshot_slot_stride,
                static_cast<__nv_bfloat16*>(state.conv_snapshots.data));
        } else {
            ple_gate_conv_state_t1_kernel<false><<<1, kThreads, 0, stream>>>(
                static_cast<__nv_bfloat16*>(residual.data),
                static_cast<const __nv_bfloat16*>(key.data),
                static_cast<const __nv_bfloat16*>(value.data),
                static_cast<const float*>(weights.norm_key.data),
                static_cast<const float*>(weights.norm_query.data),
                static_cast<const float*>(weights.norm_conv.data),
                static_cast<const __nv_bfloat16*>(weights.convolution.data), begin, slots, last,
                hidden, streams, conv_kernel, conv_dilation, history, eps, conv_slot_stride,
                conv_state, 0, 0, nullptr);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    Tensor gated      = workspace.alloc(DType::BF16, {width, tokens});
    Tensor normalized = workspace.alloc(DType::BF16, {width, tokens});
    gate_kernel<<<static_cast<unsigned>(tokens), kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(residual.data),
        static_cast<const __nv_bfloat16*>(key.data),
        static_cast<const __nv_bfloat16*>(value.data),
        static_cast<const float*>(weights.norm_key.data),
        static_cast<const float*>(weights.norm_query.data),
        static_cast<const float*>(weights.norm_conv.data), hidden, streams, eps,
        static_cast<__nv_bfloat16*>(gated.data), static_cast<__nv_bfloat16*>(normalized.data));
    CUDA_CHECK(cudaGetLastError());

    if (ple_fused_enabled && tokens <= 32) {
        if (snapshots) {
            ple_conv_state_fused_kernel<true><<<grid_for(width), kThreads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(gated.data),
                static_cast<const __nv_bfloat16*>(normalized.data),
                static_cast<const __nv_bfloat16*>(weights.convolution.data), begin, slots, last,
                tokens, width, conv_kernel, conv_dilation, history, conv_slot_stride, conv_state,
                snapshot_width, conv_snapshot_slot_stride,
                static_cast<__nv_bfloat16*>(state.conv_snapshots.data),
                static_cast<__nv_bfloat16*>(residual.data));
        } else {
            ple_conv_state_fused_kernel<false><<<grid_for(width), kThreads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(gated.data),
                static_cast<const __nv_bfloat16*>(normalized.data),
                static_cast<const __nv_bfloat16*>(weights.convolution.data), begin, slots, last,
                tokens, width, conv_kernel, conv_dilation, history, conv_slot_stride, conv_state,
                0, 0, nullptr, static_cast<__nv_bfloat16*>(residual.data));
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const dim3 conv_grid(grid_for(width), static_cast<unsigned>(tokens));
    ple_conv_kernel<<<conv_grid, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(gated.data),
        static_cast<const __nv_bfloat16*>(normalized.data),
        static_cast<const __nv_bfloat16*>(weights.convolution.data), conv_state, begin, slots,
        width, conv_kernel, conv_dilation, history, conv_slot_stride,
        static_cast<__nv_bfloat16*>(residual.data));
    CUDA_CHECK(cudaGetLastError());
    if (snapshots) {
        ple_conv_state_update_kernel<true><<<conv_grid, kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(normalized.data), begin, slots, last, width, history,
            conv_slot_stride, conv_state, snapshot_width, conv_snapshot_slot_stride,
            static_cast<__nv_bfloat16*>(state.conv_snapshots.data));
        CUDA_CHECK(cudaGetLastError());
    }
    ple_conv_state_update_kernel<false><<<conv_grid, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(normalized.data), begin, slots, last, width, history,
        conv_slot_stride, conv_state, 0, 0, nullptr);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void ngram_ple_prefetch(const NgramPleColumns& columns, const NgramPleHash& hash,
                        const NgramPleTable& table, NgramPleState& state, Tensor& rows,
                        Tensor& embedding, cudaStream_t stream) {
    const std::int32_t tokens = columns.ids.ne[0];
    if (tokens <= 0) { throw std::invalid_argument("ngram_ple_prefetch: tokens must be positive"); }
    bool snapshots              = false;
    std::int32_t snapshot_width = 0;
    validate_ple_lookup(columns, hash, table, state, tokens, snapshots, snapshot_width);
    require_shape(rows, DType::I32, hash.heads, tokens, "rows");
    require_shape(embedding, DType::BF16, hash.heads * table.head_dim, tokens, "embedding");
    launch_ple_hash_and_gather(columns, hash, table, state, tokens, snapshots, snapshot_width, rows,
                               embedding, stream);
}

void ngram_ple_forward(Tensor& residual, const NgramPleColumns& columns, const NgramPleHash& hash,
                       const NgramPleTable& table, const NgramPleWeights& weights,
                       NgramPleState& state, std::int32_t streams, std::int32_t conv_kernel,
                       std::int32_t conv_dilation, float eps, WorkspaceArena& workspace,
                       cudaStream_t stream) {
    ngram_ple_forward_impl(residual, columns, hash, table, weights, state, nullptr, streams,
                           conv_kernel, conv_dilation, eps, workspace, stream);
}

void ngram_ple_forward_prefetched(Tensor& residual, const NgramPleColumns& columns,
                                  const NgramPleHash& hash, const NgramPleTable& table,
                                  const NgramPleWeights& weights, NgramPleState& state,
                                  const Tensor& prefetched_embedding, std::int32_t streams,
                                  std::int32_t conv_kernel, std::int32_t conv_dilation, float eps,
                                  WorkspaceArena& workspace, cudaStream_t stream) {
    ngram_ple_forward_impl(residual, columns, hash, table, weights, state, &prefetched_embedding,
                           streams, conv_kernel, conv_dilation, eps, workspace, stream);
}

} // namespace sinfer::ops
