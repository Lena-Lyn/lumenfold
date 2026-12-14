// Adapted from invergent-ai/surogate's HeadCertificate design (Apache-2.0):
// Certified two-stage exact W8G32_F16S LM head for decode and DFlash verify (T <= 256).
// Lossless for greedy (temperature <= 0) and small top_k <= 32 (including token_bitmask) without penalties/bias.

#include "ops/linear/w8/cert_w8_head.h"

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/mma.cuh"
#include "ops/linear/q4_tile.cuh"
#include "ops/linear/w8/w8_rowsplit_storage.cuh"
#include "ops/linear/w8/w8_small_t_mma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>

namespace sinfer::ops {
namespace {

thread_local const CertW8Certificate* g_cert_w8 = nullptr;

struct CertW8State {
    std::uint32_t eligible;
    std::uint32_t fallback;
    std::int32_t req_k;
    std::uint32_t has_bitmask;
    float norms[kCertW8MaxTokens];
    float cutoff[kCertW8MaxTokens];
    unsigned long long seed[kCertW8MaxTokens];
};

__device__ __forceinline__ bool cert_token_allowed(const SamplingConfig* configs, int lanes,
                                                   int width, int token, int row, int domain) {
    if (row >= domain) { return false; }
    if (configs == nullptr || lanes <= 0) { return true; }
    const int batch = token / width;
    if (batch >= lanes) { return true; }
    const SamplingConfig& c = configs[batch];
    if (c.token_bitmask == nullptr) { return true; }
    const int col          = token - batch * width;
    const std::int64_t idx = static_cast<std::int64_t>(col) * c.token_bitmask_stride + (row >> 5);
    return (static_cast<unsigned int>(c.token_bitmask[idx]) & (1U << (row & 31))) != 0U;
}

struct Proxy {
    const void* qdata     = nullptr;
    std::int32_t rows = 0, k = 0, ebias = 0;
    std::uint8_t* tiles   = nullptr;
    float* bounds         = nullptr; // [rows]
    float* upper          = nullptr; // [kCertW8MaxTokens][rows]
    float* lower          = nullptr; // [kCertW8MaxTokens][rows]
    CertW8State* state    = nullptr;
    std::uint8_t* need    = nullptr; // [rows / 16]
    void* storage         = nullptr;
    std::size_t bytes     = 0;
};

std::mutex& proxy_mutex() {
    static std::mutex m;
    return m;
}
Proxy& proxy() {
    static Proxy p;
    return p;
}

constexpr std::size_t align_up(std::size_t v) {
    return (v + 255) / 256 * 256;
}

__device__ __forceinline__ float w8_elem(const std::int8_t* codes, const __half* scales, int row,
                                         int col, int padded_k) {
    return detail::w8_a16_weight(
        codes[static_cast<std::int64_t>(row) * padded_k + col],
        __half2float(scales[static_cast<std::int64_t>(row) * (padded_k / 32) + col / 32]));
}

__global__ void cert_w8_exponent_kernel(const std::int8_t* codes, const __half* scales,
                                        std::int32_t n, std::int32_t k, std::int32_t padded_k,
                                        int* emax) {
    const std::int64_t groups = static_cast<std::int64_t>(n) * (k / 16);
    int best                  = INT_MIN;
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < groups; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const int row = static_cast<int>(i / (k / 16));
        const int g   = static_cast<int>(i - static_cast<std::int64_t>(row) * (k / 16));
        float amax    = 0.0F;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            amax = fmaxf(amax, fabsf(w8_elem(codes, scales, row, g * 16 + j, padded_k)));
        }
        if (amax > 0.0F) { best = max(best, q4::group_exponent(amax)); }
    }
    for (int o = 16; o > 0; o >>= 1) { best = max(best, __shfl_xor_sync(0xffffffffU, best, o)); }
    if ((threadIdx.x & 31) == 0 && best != INT_MIN) { atomicMax(emax, best); }
}

__global__ void cert_w8_quant_kernel(const std::int8_t* codes, const __half* scales,
                                     std::int32_t rows, std::int32_t k, std::int32_t padded_k,
                                     int ebias, std::uint8_t* tiles, double* sums) {
    const int groups         = k / 16;
    const std::int64_t i     = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t total = static_cast<std::int64_t>(rows / 16) * groups * 8;
    if (i >= total) { return; }
    const int ri            = static_cast<int>(i % 8);
    const std::int64_t rest = i / 8;
    const int g             = static_cast<int>(rest % groups);
    const int rb            = static_cast<int>(rest / groups);
    const int t = g >> 2, s = g & 3;
    std::uint8_t* tile = tiles + (static_cast<std::int64_t>(rb) * (k / 64) + t) * q4::kTile;
    unsigned words[4]  = {0U, 0U, 0U, 0U};
    for (int h = 0; h < 2; ++h) {
        const int row = rb * 16 + ri + 8 * h;
        float v[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            v[j] = w8_elem(codes, scales, row, g * 16 + j, padded_k);
        }
        double sums_row[3] = {0.0, 0.0, 0.0};
        q4::quantize_group(v, ebias, tile, ri + 8 * h, s, words, sums_row);
        atomicAdd(&sums[row * 3 + 0], sums_row[0]);
        atomicAdd(&sums[row * 3 + 1], sums_row[1]);
        atomicAdd(&sums[row * 3 + 2], sums_row[2]);
    }
    q4::store_words(tile, ri, s, words);
}

__global__ void cert_w8_bounds_kernel(const double* sums, std::int32_t rows, float* bounds) {
    const int row = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows) { return; }
    // Worst-case BF16 mantissa rounding half-ULP is 2^-8 (0x1p-8), not 2^-10.
    const double b =
        sqrt(sums[row * 3]) + 0x1p-8 * (sqrt(sums[row * 3 + 1]) + sqrt(sums[row * 3 + 2]));
    bounds[row] = __double2float_ru(b * (1.0 + 0x1p-20));
}

__global__ void __launch_bounds__(256)
    cert_w8_prepare_kernel(const SamplingConfig* configs, int lanes, bool greedy_only,
                           const __nv_bfloat16* x, int tokens, int k, int blocks, CertW8State* st,
                           std::uint8_t* need) {
    pdl::wait_for_dependencies();
    __shared__ int bad;
    if (threadIdx.x == 0) {
        int b_bad       = 0;
        int req_k       = 1;
        int any_bitmask = 0;
        if (configs != nullptr || !greedy_only) {
            if (configs == nullptr || lanes <= 0 || tokens % lanes != 0) {
                b_bad = 1;
            } else {
                for (int b = 0; b < lanes; ++b) {
                    const SamplingConfig& c = configs[b];
                    if (c.top_logprobs >= 0 || c.logit_bias != nullptr || c.suppressed_count > 0 ||
                        c.presence_penalty != 0.0F || c.frequency_penalty != 0.0F ||
                        c.repetition_penalty != 1.0F ||
                        (c.token_bitmask != nullptr && c.token_bitmask_stride < 0)) {
                        b_bad = 1;
                        break;
                    }
                    if (c.token_bitmask != nullptr) { any_bitmask = 1; }
                    if (!greedy_only && c.temperature > 0.0F) {
                        if (c.top_k <= 0 || c.top_k > kCertW8MaxTopK) {
                            b_bad = 1;
                            break;
                        }
                        if (c.top_k > req_k) { req_k = c.top_k; }
                    }
                }
            }
        }
        bad             = b_bad;
        st->fallback    = 0U;
        st->req_k       = req_k;
        st->has_bitmask = static_cast<std::uint32_t>(any_bitmask);
    }
    for (int i = static_cast<int>(threadIdx.x); i < blocks; i += blockDim.x) { need[i] = 0; }
    __syncthreads();

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    for (int t = warp; t < kCertW8MaxTokens; t += 8) {
        float sum = 0.0F;
        if (t < tokens) {
            for (int i = lane; i < k; i += 32) {
                const float v = __bfloat162float(x[static_cast<std::int64_t>(t) * k + i]);
                sum           = __fmaf_ru(v, v, sum);
            }
        }
        for (int o = 16; o > 0; o >>= 1) { sum = __fadd_ru(sum, __shfl_xor_sync(0xffffffffU, sum, o)); }
        if (lane == 0) {
            const float n = __fsqrt_ru(sum);
            st->norms[t]  = n;
            st->seed[t]   = 0ULL;
            st->cutoff[t] = CUDART_INF_F;
            if (t < tokens && !isfinite(n)) { atomicOr(&bad, 1); }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) { st->eligible = bad ? 0U : 1U; }
    __threadfence();
    __syncthreads();
    pdl::trigger_dependents();
}

struct CertProxyArgs {
    const std::uint8_t* tiles;
    const float* bounds;
    const __nv_bfloat16* x;
    float* upper;
    float* lower;
    CertW8State* state;
    const SamplingConfig* configs;
    std::int32_t rows, k, tokens, domain, ebias, lanes, width;
};

template <int Groups, int P>
__global__ void __launch_bounds__(128) cert_w8_proxy_kernel(const __grid_constant__ CertProxyArgs a) {
    pdl::wait_for_dependencies();
    if (!a.state->eligible) { return; }
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int gid    = lane >> 2, lid = lane & 3;
    const int rb     = static_cast<int>(blockIdx.x) * 4 + warp;
    const int t_base = static_cast<int>(blockIdx.y) * (Groups * 8);
    if (static_cast<int>(blockIdx.x) * 64 >= a.rows || t_base >= a.tokens) { return; }
    if (rb * 16 < a.rows) {
    const int k_tiles         = a.k / 64;
    const std::uint8_t* tiles = a.tiles + static_cast<std::int64_t>(rb) * k_tiles * q4::kTile;

    float c[Groups][4];
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
        c[g][0] = 0.0F;
        c[g][1] = 0.0F;
        c[g][2] = 0.0F;
        c[g][3] = 0.0F;
    }

    if constexpr (Groups == 1) {
        const int tok     = t_base + gid;
        const bool x_valid = tok < a.tokens;
        const auto* x_row =
            reinterpret_cast<const unsigned*>(a.x + static_cast<std::int64_t>(x_valid ? tok : 0) * a.k);
        uint4 codes[P];
        unsigned slo[P], shi[P];
        const auto load = [&](int t, int slot) {
            const std::uint8_t* tile = tiles + static_cast<std::int64_t>(t) * q4::kTile;
            codes[slot]              = __ldg(reinterpret_cast<const uint4*>(tile + lane * 16));
            slo[slot] = __ldg(reinterpret_cast<const unsigned*>(tile + q4::kCodeBytes + gid * 4));
            shi[slot] =
                __ldg(reinterpret_cast<const unsigned*>(tile + q4::kCodeBytes + (gid + 8) * 4));
        };
        unsigned xb[2][8];
        const auto load_x = [&](int t, unsigned (&dst)[8]) {
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int k0   = t * 64 + s * 16 + 2 * lid;
                dst[2 * s]     = x_valid ? x_row[k0 / 2] : 0U;
                dst[2 * s + 1] = x_valid ? x_row[(k0 + 8) / 2] : 0U;
            }
        };
#pragma unroll
        for (int j = 0; j < P; ++j) {
            if (j < k_tiles) { load(j, j); }
        }
        load_x(0, xb[0]);
#pragma unroll 1
        for (int t0 = 0; t0 < k_tiles; t0 += P) {
#pragma unroll
            for (int j = 0; j < P; ++j) {
                const int t = t0 + j;
                if (t >= k_tiles) { break; }
                const int xs = j & 1;
                if (t + 1 < k_tiles) { load_x(t + 1, xb[xs ^ 1]); }
                unsigned frag[4][4];
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const unsigned word = q4::word_of(codes[j], s);
                    const unsigned lo   = q4::scale_pair((slo[j] >> (8 * s)) & 0xffU, a.ebias);
                    const unsigned hi   = q4::scale_pair((shi[j] >> (8 * s)) & 0xffU, a.ebias);
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        frag[s][r] = q4::decode_pair(word, r, (r & 1) ? hi : lo);
                    }
                }
                if (t + P < k_tiles) { load(t + P, j); }
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    mma_bf16(c[0][0], c[0][1], c[0][2], c[0][3], frag[s][0], frag[s][1], frag[s][2],
                             frag[s][3], xb[xs][2 * s], xb[xs][2 * s + 1]);
                }
            }
        }
    } else {
        const unsigned* x_rows[Groups];
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
            const int tok = t_base + g * 8 + gid;
            x_rows[g] =
                (tok < a.tokens)
                    ? reinterpret_cast<const unsigned*>(a.x + static_cast<std::int64_t>(tok) * a.k)
                    : nullptr;
        }
        uint4 codes[P];
        unsigned slo[P], shi[P];
        const auto load = [&](int t, int slot) {
            const std::uint8_t* tile = tiles + static_cast<std::int64_t>(t) * q4::kTile;
            codes[slot]              = __ldg(reinterpret_cast<const uint4*>(tile + lane * 16));
            slo[slot] = __ldg(reinterpret_cast<const unsigned*>(tile + q4::kCodeBytes + gid * 4));
            shi[slot] =
                __ldg(reinterpret_cast<const unsigned*>(tile + q4::kCodeBytes + (gid + 8) * 4));
        };
#pragma unroll
        for (int j = 0; j < P; ++j) {
            if (j < k_tiles) { load(j, j); }
        }
#pragma unroll 1
        for (int t0 = 0; t0 < k_tiles; t0 += P) {
#pragma unroll
            for (int j = 0; j < P; ++j) {
                const int t = t0 + j;
                if (t >= k_tiles) { break; }
                const uint4 c_cur  = codes[j];
                const unsigned s_l = slo[j];
                const unsigned s_h = shi[j];
                if (t + P < k_tiles) { load(t + P, j); }
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const unsigned word = q4::word_of(c_cur, s);
                    const unsigned lo   = q4::scale_pair((s_l >> (8 * s)) & 0xffU, a.ebias);
                    const unsigned hi   = q4::scale_pair((s_h >> (8 * s)) & 0xffU, a.ebias);
                    const unsigned a0   = q4::decode_pair(word, 0, lo);
                    const unsigned a1   = q4::decode_pair(word, 1, hi);
                    const unsigned a2   = q4::decode_pair(word, 2, lo);
                    const unsigned a3   = q4::decode_pair(word, 3, hi);
                    const int k0        = t * 64 + s * 16 + 2 * lid;
                    const int i0        = k0 / 2;
                    const int i1        = (k0 + 8) / 2;
#pragma unroll
                    for (int g = 0; g < Groups; ++g) {
                        const unsigned* xr = x_rows[g];
                        const unsigned b0  = xr != nullptr ? __ldg(&xr[i0]) : 0U;
                        const unsigned b1  = xr != nullptr ? __ldg(&xr[i1]) : 0U;
                        mma_bf16(c[g][0], c[g][1], c[g][2], c[g][3], a0, a1, a2, a3, b0, b1);
                    }
                }
            }
        }
    }

    const int row0        = rb * 16 + gid;
    const int row1        = row0 + 8;
    const bool need_lower = a.state->req_k > 1;
    const bool use_mask   = a.state->has_bitmask != 0U;
    const auto allowed_at = [&](int row, int token) -> bool {
        if (!use_mask) { return row < a.domain; }
        return cert_token_allowed(a.configs, a.lanes, a.width, token, row, a.domain);
    };
    const auto store_bounds = [&](int row, int token, float value) {
        if (row >= a.rows || token >= a.tokens) { return; }
        const std::int64_t idx = static_cast<std::int64_t>(token) * a.rows + row;
        if (!allowed_at(row, token)) {
            a.upper[idx] = -CUDART_INF_F;
            if (need_lower) { a.lower[idx] = -CUDART_INF_F; }
            return;
        }
        const float err = __fmul_ru(a.state->norms[token], a.bounds[row]);
        a.upper[idx]    = __fadd_ru(value, err);
        if (need_lower) { a.lower[idx] = __fsub_rd(value, err); }
    };
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
        const int t0 = t_base + g * 8 + 2 * lid, t1 = t0 + 1;
        store_bounds(row0, t0, c[g][0]);
        store_bounds(row0, t1, c[g][1]);
        store_bounds(row1, t0, c[g][2]);
        store_bounds(row1, t1, c[g][3]);
    }

    if (!need_lower) {
        const auto key = [&](int row, int token, float value) -> unsigned long long {
            if (row >= a.domain || token >= a.tokens || isnan(value) || !allowed_at(row, token)) {
                return 0ULL;
            }
            const unsigned bits    = __float_as_uint(value);
            const unsigned ordered = (bits & 0x80000000U) ? ~bits : (bits | 0x80000000U);
            return (static_cast<unsigned long long>(ordered) << 32) | static_cast<unsigned>(~row);
        };
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
            const int t0          = t_base + g * 8 + 2 * lid;
            const int t1          = t0 + 1;
            unsigned long long k0 = max(key(row0, t0, c[g][0]), key(row1, t0, c[g][2]));
            unsigned long long k1 = max(key(row0, t1, c[g][1]), key(row1, t1, c[g][3]));
            for (int o = 4; o < 32; o <<= 1) {
                k0 = max(k0, __shfl_xor_sync(0xffffffffU, k0, o));
                k1 = max(k1, __shfl_xor_sync(0xffffffffU, k1, o));
            }
            if (gid == 0) {
                if (t0 < a.tokens && k0 != 0ULL &&
                    k0 > *reinterpret_cast<volatile unsigned long long*>(&a.state->seed[t0])) {
                    atomicMax(&a.state->seed[t0], k0);
                }
                if (t1 < a.tokens && k1 != 0ULL &&
                    k1 > *reinterpret_cast<volatile unsigned long long*>(&a.state->seed[t1])) {
                    atomicMax(&a.state->seed[t1], k1);
                }
            }
        }
    }
    }
    __threadfence();
    __syncthreads();
    pdl::trigger_dependents();
}

// One CTA, 1 warp per token: computes exact W8 dot for proxy seed row and establishes greedy cutoff.
__global__ void __launch_bounds__(256)
    cert_w8_cutoff_greedy_kernel(const std::int8_t* __restrict__ codes,
                                 const __half* __restrict__ scales, std::int32_t k,
                                 std::int32_t padded_k, const __nv_bfloat16* __restrict__ x,
                                 std::int32_t tokens, std::int32_t domain, CertW8State* st) {
    pdl::wait_for_dependencies();
    if (!st->eligible || st->req_k > 1) { return; }
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    for (int t = warp; t < tokens; t += 8) {
        const unsigned long long key = st->seed[t];
        const int row                = key == 0ULL ? 0 : static_cast<int>(~static_cast<unsigned>(key));
        if (key == 0ULL || row >= domain) {
            if (lane == 0) { atomicExch(&st->fallback, 1U); }
        } else {
            const std::int8_t* row_c = codes + static_cast<std::int64_t>(row) * padded_k;
            const __half* row_s      = scales + static_cast<std::int64_t>(row) * (padded_k / 32);
            const __nv_bfloat16* x_t = x + static_cast<std::int64_t>(t) * k;
            float acc                = 0.0F;
            for (int col = lane; col < k; col += 32) {
                // Match cert_w8_rescore_kernel's BF16-rounded weight precision so the greedy cutoff
                // matches exact MMA rescore scores without FP32-vs-BF16 weight drift.
                const float wv = __bfloat162float(
                    __float2bfloat16_rn(detail::w8_a16_weight(row_c[col], __half2float(row_s[col >> 5]))));
                acc            = fmaf(wv, __bfloat162float(x_t[col]), acc);
            }
            for (int o = 16; o > 0; o >>= 1) { acc += __shfl_xor_sync(0xffffffffU, acc, o); }
            if (lane == 0) {
                const float bf = __bfloat162float(__float2bfloat16_rn(acc));
                if (!isfinite(bf)) {
                    atomicExch(&st->fallback, 1U);
                } else {
                    st->cutoff[t] = bf - 1e-3F * (1.0F + fabsf(bf));
                }
            }
        }
    }
    __threadfence();
    __syncthreads();
    pdl::trigger_dependents();
}

namespace cert_topk {
constexpr int kChunks = 32;
__device__ float g_vals[kCertW8MaxTokens * kChunks * kCertW8MaxTopK];
__device__ unsigned g_arrivals[kCertW8MaxTokens];

__device__ __forceinline__ void insert_desc(float (&vals)[kCertW8MaxTopK], float v) {
    if (!(v > vals[kCertW8MaxTopK - 1])) { return; }
    bool placed = false;
#pragma unroll
    for (int i = kCertW8MaxTopK - 1; i > 0; --i) {
        const bool shift = !placed && (v > vals[i - 1]);
        if (!placed) {
            vals[i] = shift ? vals[i - 1] : v;
            placed  = !shift;
        }
    }
    if (!placed) { vals[0] = v; }
}

template <class Store>
__device__ __forceinline__ void warp_merge_vals(float (&vals)[kCertW8MaxTopK], int req_k,
                                                Store&& store) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    int head       = 0;
    for (int r = 0; r < req_k; ++r) {
        const float mine = vals[head];
        float best_val   = mine;
        int best_lane    = lane;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffU, best_val, o);
            const int ol   = __shfl_xor_sync(0xffffffffU, best_lane, o);
            if (ov > best_val || (ov == best_val && ol < best_lane)) {
                best_val  = ov;
                best_lane = ol;
            }
        }
        if (lane == 0) { store(r, best_val); }
        if (lane == best_lane && head < kCertW8MaxTopK - 1) { ++head; }
        else if (lane == best_lane) { vals[head] = -CUDART_INF_F; }
    }
}
} // namespace cert_topk

// Runs only when req_k in [2, 32] (sampled top-k): finds k-th largest lower bound per token.
__global__ void __launch_bounds__(256)
    cert_w8_cutoff_topk_kernel(const float* __restrict__ lower, std::int32_t rows,
                               std::int32_t domain, CertW8State* st) {
    pdl::wait_for_dependencies();
    if (!st->eligible || st->req_k <= 1) { return; }
    const int req_k  = st->req_k;
    const int chunk  = static_cast<int>(blockIdx.x);
    const int column = static_cast<int>(blockIdx.y);
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int span   = ((domain + cert_topk::kChunks - 1) / cert_topk::kChunks + 3) / 4 * 4;
    const int begin  = min(domain, chunk * span);
    const int end    = min(domain, begin + span);
    const float* src = lower + static_cast<std::int64_t>(column) * rows;

    float vals[kCertW8MaxTopK];
#pragma unroll
    for (int i = 0; i < kCertW8MaxTopK; ++i) { vals[i] = -CUDART_INF_F; }
    for (int r = begin + static_cast<int>(threadIdx.x); r < end; r += 256) {
        const float v = src[r];
        cert_topk::insert_desc(vals, isnan(v) ? -CUDART_INF_F : v);
    }

    __shared__ float warp_vals[8][kCertW8MaxTopK];
    __shared__ int is_last;
    cert_topk::warp_merge_vals(vals, req_k, [&](int r, float v) { warp_vals[warp][r] = v; });
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int i = 0; i < kCertW8MaxTopK; ++i) {
            vals[i] = (lane < 8 && i < req_k) ? warp_vals[lane < 8 ? lane : 0][i] : -CUDART_INF_F;
        }
        const long long list =
            (static_cast<long long>(column) * cert_topk::kChunks + chunk) * kCertW8MaxTopK;
        cert_topk::warp_merge_vals(vals, req_k,
                                   [&](int r, float v) { cert_topk::g_vals[list + r] = v; });
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        const unsigned arr = atomicAdd(&cert_topk::g_arrivals[column], 1U);
        is_last            = ((arr % static_cast<unsigned>(cert_topk::kChunks)) ==
                   static_cast<unsigned>(cert_topk::kChunks - 1))
                                 ? 1
                                 : 0;
    }
    __syncthreads();
    if (!is_last) { return; }

#pragma unroll
    for (int i = 0; i < kCertW8MaxTopK; ++i) { vals[i] = -CUDART_INF_F; }
    const long long col_base =
        static_cast<long long>(column) * cert_topk::kChunks * kCertW8MaxTopK;
    for (int idx = static_cast<int>(threadIdx.x); idx < cert_topk::kChunks * req_k; idx += 256) {
        const int c = idx / req_k;
        const int r = idx - c * req_k;
        cert_topk::insert_desc(vals,
                               __ldcg(&cert_topk::g_vals[col_base + c * kCertW8MaxTopK + r]));
    }
    cert_topk::warp_merge_vals(vals, req_k, [&](int r, float v) { warp_vals[warp][r] = v; });
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int i = 0; i < kCertW8MaxTopK; ++i) {
            vals[i] = (lane < 8 && i < req_k) ? warp_vals[lane < 8 ? lane : 0][i] : -CUDART_INF_F;
        }
        cert_topk::warp_merge_vals(vals, req_k, [&](int r, float v) {
            if (r == req_k - 1) {
                if (!isfinite(v)) {
                    atomicExch(&st->fallback, 1U);
                } else {
                    st->cutoff[column] = v - 1e-3F * (1.0F + fabsf(v));
                }
            }
        });
    }
    __threadfence();
    __syncthreads();
    pdl::trigger_dependents();
}

__global__ void __launch_bounds__(256)
    cert_w8_mark_kernel(const float* __restrict__ upper, std::int32_t rows, std::int32_t tokens,
                        std::int32_t domain, const CertW8State* st, std::uint8_t* need) {
    pdl::wait_for_dependencies();
    if (!st->eligible || st->fallback) { return; }
    __shared__ float sh_cutoff[kCertW8MaxTokens];
    for (int t = static_cast<int>(threadIdx.x); t < tokens; t += blockDim.x) {
        sh_cutoff[t] = st->cutoff[t];
    }
    __syncthreads();
    const int row = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row < domain) {
        for (int t = 0; t < tokens; ++t) {
            const float u = upper[static_cast<std::int64_t>(t) * rows + row];
            if (!(u < sh_cutoff[t])) {
                need[row >> 4] = 1;
                break;
            }
        }
    }
    __threadfence();
    __syncthreads();
    pdl::trigger_dependents();
}

// Rescores marked 16-row blocks with exact W8G32 MMA; sets pruned blocks to -inf.
// If !eligible or fallback, runs exact W8G32 MMA on 100% of blocks transparently inside the graph.
template <int Groups>
__global__ void __launch_bounds__(128)
    cert_w8_rescore_kernel(const std::int8_t* __restrict__ codes,
                           const __half* __restrict__ scales, std::int32_t rows, std::int32_t k,
                           std::int32_t padded_k, const __nv_bfloat16* __restrict__ x,
                           std::int32_t tokens, std::int32_t domain, const CertW8State* st,
                           const SamplingConfig* configs, std::int32_t lanes, std::int32_t width,
                           const std::uint8_t* __restrict__ need, __nv_bfloat16* __restrict__ logits,
                           std::int32_t ldc) {
    pdl::wait_for_dependencies();
    const int rb     = static_cast<int>(blockIdx.x);
    const int t_base = static_cast<int>(blockIdx.y) * (Groups * 8);
    if (rb * 16 >= rows || t_base >= tokens) { return; }
    const int t_end     = min(tokens, t_base + Groups * 8);
    const bool keep_all = !st->eligible || st->fallback;
    if (!keep_all && !need[rb]) {
        const int tid = static_cast<int>(threadIdx.x);
        const int lr  = tid >> 3; // 0..15
        const int row = rb * 16 + lr;
        if (row < rows) {
            for (int tok = t_base + (tid & 7); tok < t_end; tok += 8) {
                logits[static_cast<std::int64_t>(tok) * ldc + row] =
                    __float2bfloat16_rn(-CUDART_INF_F);
            }
        }
        __threadfence();
        __syncthreads();
        pdl::trigger_dependents();
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, lid = lane & 3;
    const int row0        = rb * 16 + gid;
    const int row1        = row0 + 8;
    const int scale_row_s = padded_k / 32;
    const std::int8_t* c0_ptr = codes + static_cast<std::int64_t>(row0) * padded_k;
    const std::int8_t* c1_ptr = codes + static_cast<std::int64_t>(row1) * padded_k;
    const __half* s0_ptr      = scales + static_cast<std::int64_t>(row0) * scale_row_s;
    const __half* s1_ptr      = scales + static_cast<std::int64_t>(row1) * scale_row_s;

    const unsigned* x_rows[Groups];
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
        const int tok = t_base + g * 8 + gid;
        x_rows[g] =
            (tok < tokens)
                ? reinterpret_cast<const unsigned*>(x + static_cast<std::int64_t>(tok) * k)
                : nullptr;
    }
    const int k_tiles = k / 64;

    float acc[Groups][4];
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
        acc[g][0] = 0.0F;
        acc[g][1] = 0.0F;
        acc[g][2] = 0.0F;
        acc[g][3] = 0.0F;
    }

    for (int t = warp; t < k_tiles; t += 4) {
        const int g0 = t * 2;
        const int g1 = g0 + 1;
        const float sc0_g0 = __half2float(__ldg(&s0_ptr[g0]));
        const float sc1_g0 = __half2float(__ldg(&s1_ptr[g0]));
        const float sc0_g1 = __half2float(__ldg(&s0_ptr[g1]));
        const float sc1_g1 = __half2float(__ldg(&s1_ptr[g1]));
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float sc0   = (s < 2) ? sc0_g0 : sc0_g1;
            const float sc1   = (s < 2) ? sc1_g0 : sc1_g1;
            const int k0      = t * 64 + s * 16 + 2 * lid;
            const unsigned u0 = *reinterpret_cast<const std::uint16_t*>(c0_ptr + k0);
            const unsigned u1 = *reinterpret_cast<const std::uint16_t*>(c1_ptr + k0);
            const unsigned u2 = *reinterpret_cast<const std::uint16_t*>(c0_ptr + k0 + 8);
            const unsigned u3 = *reinterpret_cast<const std::uint16_t*>(c1_ptr + k0 + 8);
            const unsigned a0 = detail::w8_small_t_bf16_pair_from_s8(u0, sc0);
            const unsigned a1 = detail::w8_small_t_bf16_pair_from_s8(u1, sc1);
            const unsigned a2 = detail::w8_small_t_bf16_pair_from_s8(u2, sc0);
            const unsigned a3 = detail::w8_small_t_bf16_pair_from_s8(u3, sc1);
#pragma unroll
            for (int g = 0; g < Groups; ++g) {
                const unsigned* xr = x_rows[g];
                const unsigned b0  = xr != nullptr ? __ldg(&xr[k0 / 2]) : 0U;
                const unsigned b1  = xr != nullptr ? __ldg(&xr[(k0 + 8) / 2]) : 0U;
                mma_bf16(acc[g][0], acc[g][1], acc[g][2], acc[g][3], a0, a1, a2, a3, b0, b1);
            }
        }
    }

    __shared__ float ws[3][16][Groups * 8];
    if (warp > 0) {
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
            const int cb                            = g * 8;
            ws[warp - 1][gid][cb + 2 * lid]         = acc[g][0];
            ws[warp - 1][gid][cb + 2 * lid + 1]     = acc[g][1];
            ws[warp - 1][gid + 8][cb + 2 * lid]     = acc[g][2];
            ws[warp - 1][gid + 8][cb + 2 * lid + 1] = acc[g][3];
        }
    }
    __syncthreads();
    if (warp == 0 && row0 < rows) {
        const bool mask_rows = !keep_all && st->has_bitmask != 0U;
        const auto store_logit = [&](int tok, int r, float v) {
            if (mask_rows && !cert_token_allowed(configs, lanes, width, tok, r, domain)) {
                logits[static_cast<std::int64_t>(tok) * ldc + r] =
                    __float2bfloat16_rn(-CUDART_INF_F);
                return;
            }
            logits[static_cast<std::int64_t>(tok) * ldc + r] = __float2bfloat16_rn(v);
        };
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
            const int cb = g * 8;
            float s0 = acc[g][0], s1 = acc[g][1], s2 = acc[g][2], s3 = acc[g][3];
#pragma unroll
            for (int w = 0; w < 3; ++w) {
                s0 += ws[w][gid][cb + 2 * lid];
                s1 += ws[w][gid][cb + 2 * lid + 1];
                s2 += ws[w][gid + 8][cb + 2 * lid];
                s3 += ws[w][gid + 8][cb + 2 * lid + 1];
            }
            const int t0 = t_base + g * 8 + 2 * lid, t1 = t0 + 1;
            if (t0 < tokens) {
                store_logit(t0, row0, s0);
                store_logit(t0, row1, s2);
            }
            if (t1 < tokens) {
                store_logit(t1, row0, s1);
                store_logit(t1, row1, s3);
            }
        }
    }
    __threadfence();
    __syncthreads();
    pdl::trigger_dependents();
}

} // namespace

const CertW8Certificate* cert_w8_active() noexcept {
    return g_cert_w8;
}

ScopedCertW8Head::ScopedCertW8Head(const SamplingConfig* configs, std::int32_t domain,
                                   std::int32_t lanes, std::int32_t width,
                                   bool greedy_only) noexcept
    : current_{configs, domain, lanes, width, greedy_only}, previous_(g_cert_w8) {
    g_cert_w8 = &current_;
}

ScopedCertW8Head::~ScopedCertW8Head() {
    g_cert_w8 = previous_;
}

bool cert_w8_head_enabled() noexcept {
    // Strictly opt-in (LUMENFOLD_CERT_HEAD=1): on RTX 5090 (1,792 GB/s GDDR7), single-pass W8
    // LM-head GEMM (~0.36 ms at 248320x2560) matches or beats the 6-kernel PDL screening pipeline
    // (357.6 MiB Q4 proxy read + upper/lower bounds write + cutoff reduction + mark + W8 rescore),
    // and avoids the ~403 MiB (up to 416 MiB reserve) VRAM footprint at T<=32 that narrows 1M KV
    // headroom. Useful on lower-bandwidth GPUs when greedy or small top_k <= 32 dominates.
    static const bool on = [] {
        const char* e = std::getenv("LUMENFOLD_CERT_HEAD");
        return e != nullptr && std::strcmp(e, "1") == 0;
    }();
    return on;
}

bool cert_w8_head_prepare(const Weight& w, cudaStream_t stream) {
    if (!cert_w8_head_enabled() || w.qdata == nullptr || w.scales == nullptr ||
        w.qtype != QType::W8G32_F16S || w.layout != QuantLayout::RowSplit ||
        w.padded_shape[1] != w.k || w.n <= 0 || w.k <= 0 || (w.n % 16) != 0 || (w.k % 64) != 0) {
        return false;
    }
    const std::lock_guard<std::mutex> lock(proxy_mutex());
    Proxy& p = proxy();
    if (p.qdata != nullptr) { return p.qdata == w.qdata && p.rows == w.n && p.k == w.k; }

    std::size_t free_bytes = 0, total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    const std::int32_t blocks = w.n / 16;
    const std::size_t tile_b  = align_up(static_cast<std::size_t>(blocks) * (w.k / 64) * q4::kTile);
    const std::size_t bound_b = align_up(static_cast<std::size_t>(w.n) * sizeof(float));
    const std::size_t upper_b =
        align_up(static_cast<std::size_t>(kCertW8MaxTokens) * w.n * sizeof(float));
    const std::size_t lower_b = upper_b;
    const std::size_t state_b = align_up(sizeof(CertW8State));
    const std::size_t need_b  = align_up(static_cast<std::size_t>(blocks));
    const std::size_t need_bytes = tile_b + bound_b + upper_b + lower_b + state_b + need_b;
    if (free_bytes < need_bytes + (std::size_t{2} << 30)) {
        return false; // preserve generous KV headroom on smaller VRAM cards
    }

    Proxy built;
    built.bytes = need_bytes;
    if (cudaMalloc(&built.storage, built.bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    auto* cursor = static_cast<std::uint8_t*>(built.storage);
    built.tiles  = cursor;                                 cursor += tile_b;
    built.bounds = reinterpret_cast<float*>(cursor);       cursor += bound_b;
    built.upper  = reinterpret_cast<float*>(cursor);       cursor += upper_b;
    built.lower  = reinterpret_cast<float*>(cursor);       cursor += lower_b;
    built.state  = reinterpret_cast<CertW8State*>(cursor); cursor += state_b;
    built.need   = cursor;
    CUDA_CHECK(cudaMemsetAsync(built.storage, 0, built.bytes, stream));

    double* sums = nullptr;
    int* emax    = nullptr;
    CUDA_CHECK(cudaMalloc(&sums, static_cast<std::size_t>(w.n) * 3 * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&emax, sizeof(int)));
    CUDA_CHECK(cudaMemsetAsync(sums, 0, static_cast<std::size_t>(w.n) * 3 * sizeof(double), stream));
    const int lowest = INT_MIN;
    CUDA_CHECK(cudaMemcpyAsync(emax, &lowest, sizeof(int), cudaMemcpyHostToDevice, stream));

    const auto* codes  = static_cast<const std::int8_t*>(w.qdata);
    const auto* scales = static_cast<const __half*>(w.scales);
    cert_w8_exponent_kernel<<<1024, 256, 0, stream>>>(codes, scales, w.n, w.k, w.padded_shape[1],
                                                      emax);
    CUDA_CHECK(cudaGetLastError());
    int top = INT_MIN;
    CUDA_CHECK(cudaMemcpyAsync(&top, emax, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    built.ebias = (top == INT_MIN ? 0 : top) - 30;
    const std::int64_t threads = static_cast<std::int64_t>(blocks) * (w.k / 16) * 8;
    cert_w8_quant_kernel<<<static_cast<unsigned>((threads + 255) / 256), 256, 0, stream>>>(
        codes, scales, w.n, w.k, w.padded_shape[1], built.ebias, built.tiles, sums);
    CUDA_CHECK(cudaGetLastError());
    cert_w8_bounds_kernel<<<static_cast<unsigned>((w.n + 255) / 256), 256, 0, stream>>>(
        sums, w.n, built.bounds);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(sums));
    CUDA_CHECK(cudaFree(emax));

    built.qdata = w.qdata;
    built.rows  = w.n;
    built.k     = w.k;
    p           = built;
    return true;
}

std::size_t cert_w8_head_bytes() noexcept {
    const std::lock_guard<std::mutex> lock(proxy_mutex());
    return proxy().bytes;
}

namespace detail {

bool cert_w8_head_launch(const Tensor& x, const Weight& w, Tensor& logits, cudaStream_t stream) {
    const CertW8Certificate* cert = cert_w8_active();
    if (cert == nullptr || !cert_w8_head_enabled()) { return false; }
    if (x.dtype != DType::BF16 || logits.dtype != DType::BF16 || x.ne[1] <= 0 ||
        x.ne[1] > kCertW8MaxTokens || !x.is_contiguous() || !logits.is_contiguous()) {
        return false;
    }
    Proxy p;
    {
        const std::lock_guard<std::mutex> lock(proxy_mutex());
        p = proxy();
    }
    if (p.qdata == nullptr || p.qdata != w.qdata || p.rows != w.n || p.k != w.k ||
        w.padded_shape[1] != w.k || x.ne[0] != p.k || logits.ne[0] < p.rows ||
        logits.ne[1] != x.ne[1]) {
        return false;
    }
    const std::int32_t domain = cert->domain > 0 ? std::min(cert->domain, p.rows) : p.rows;
    const std::int32_t tokens = x.ne[1];
    const std::int32_t width  = cert->width > 0 ? cert->width : 1;
    const std::int32_t ldc    = logits.ne[0];
    const int blocks          = p.rows / 16;
    const auto* xs            = static_cast<const __nv_bfloat16*>(x.data);
    auto* ys                  = static_cast<__nv_bfloat16*>(logits.data);

    CUDA_CHECK(pdl::launch_dependent({dim3(1), dim3(256), 0, stream}, cert_w8_prepare_kernel,
                                     cert->configs, cert->lanes, cert->greedy_only, xs, tokens, p.k,
                                     blocks, p.state, p.need));
    const CertProxyArgs pa{p.tiles,  p.bounds, xs,    p.upper, p.lower,      p.state,
                           cert->configs, p.rows, p.k, tokens, domain, p.ebias, cert->lanes, width};
    const auto* codes  = static_cast<const std::int8_t*>(w.qdata);
    const auto* scales = static_cast<const __half*>(w.scales);
    const auto launch_groups = [&](auto proxy_groups, auto rescore_groups, unsigned y_blocks) {
        constexpr int Groups = decltype(rescore_groups)::value;
        constexpr int P      = decltype(proxy_groups)::value;
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(static_cast<unsigned>((blocks + 3) / 4), y_blocks), dim3(128), 0, stream},
            cert_w8_proxy_kernel<Groups, P>, pa));
        CUDA_CHECK(pdl::launch_dependent({dim3(1), dim3(256), 0, stream},
                                         cert_w8_cutoff_greedy_kernel, codes, scales, p.k,
                                         w.padded_shape[1], xs, tokens, domain, p.state));
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(static_cast<unsigned>(cert_topk::kChunks), static_cast<unsigned>(tokens)),
             dim3(256), 0, stream},
            cert_w8_cutoff_topk_kernel, static_cast<const float*>(p.lower), p.rows, domain,
            p.state));
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(static_cast<unsigned>((domain + 255) / 256)), dim3(256), 0, stream},
            cert_w8_mark_kernel, static_cast<const float*>(p.upper), p.rows, tokens, domain,
            static_cast<const CertW8State*>(p.state), p.need));
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(static_cast<unsigned>(blocks), y_blocks), dim3(128), 0, stream},
            cert_w8_rescore_kernel<Groups>, codes, scales, p.rows, p.k, w.padded_shape[1], xs,
            tokens, domain, static_cast<const CertW8State*>(p.state), cert->configs, cert->lanes,
            width, static_cast<const std::uint8_t*>(p.need), ys, ldc));
    };
    if (tokens <= 8) {
        launch_groups(std::integral_constant<int, 8>{}, std::integral_constant<int, 1>{}, 1U);
    } else if (tokens <= 16) {
        launch_groups(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}, 1U);
    } else if (tokens <= 24) {
        launch_groups(std::integral_constant<int, 4>{}, std::integral_constant<int, 3>{}, 1U);
    } else {
        const unsigned y_blocks = static_cast<unsigned>((tokens + 31) / 32);
        launch_groups(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{}, y_blocks);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

} // namespace detail

} // namespace sinfer::ops
