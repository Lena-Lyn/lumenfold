// Adapted from invergent-ai/surogate (Apache-2.0):
// 4-bit q4_tile copies of W8G32_F16S row-split weights for DFlash2 drafter widths (T <= 256,
// enabled by default; LUMENFOLD_DFLASH_Q4=0 disables).

#include "ops/linear/w8/w8_q4.h"

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/mma.cuh"
#include "ops/linear/q4_tile.cuh"
#include "ops/linear/w8/w8_rowsplit_storage.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <atomic>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <type_traits>

namespace sinfer::ops {
namespace {

struct Copy {
    const std::uint8_t* w8_base = nullptr;
    std::uint8_t* tiles         = nullptr;
    std::int32_t n = 0, k = 0, ebias = 0;
    std::size_t bytes = 0;
};

std::mutex& registry_mutex() {
    static std::mutex m;
    return m;
}
std::atomic<bool>& any_q4_flag() noexcept {
    static std::atomic<bool> f{false};
    return f;
}
std::map<const void*, Copy>& registry() {
    static std::map<const void*, Copy> r;
    return r;
}

__device__ __forceinline__ float w8_value(const std::int8_t* codes, const __half* scales, int row,
                                          int col, int padded_k) {
    return detail::w8_a16_weight(
        codes[static_cast<std::int64_t>(row) * padded_k + col],
        __half2float(scales[static_cast<std::int64_t>(row) * (padded_k / 32) + col / 32]));
}

__global__ void q4_exponent_kernel(const std::int8_t* codes, const __half* scales, std::int32_t n,
                                   std::int32_t k, std::int32_t padded_k, int* emax) {
    const std::int64_t groups = static_cast<std::int64_t>(n) * (k / 16);
    int best                  = INT_MIN;
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < groups; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const int row = static_cast<int>(i / (k / 16));
        const int g   = static_cast<int>(i - static_cast<std::int64_t>(row) * (k / 16));
        float amax    = 0.0F;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            amax = fmaxf(amax, fabsf(w8_value(codes, scales, row, g * 16 + j, padded_k)));
        }
        if (amax > 0.0F) { best = max(best, q4::group_exponent(amax)); }
    }
    for (int o = 16; o > 0; o >>= 1) { best = max(best, __shfl_xor_sync(0xffffffffU, best, o)); }
    if ((threadIdx.x & 31) == 0 && best != INT_MIN) { atomicMax(emax, best); }
}

__global__ void q4_quant_kernel(const std::int8_t* codes, const __half* scales, std::int32_t n,
                                std::int32_t k, std::int32_t padded_k, int ebias,
                                std::uint8_t* tiles) {
    const int groups         = k / 16;
    const std::int64_t i     = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t total = static_cast<std::int64_t>(n / 16) * groups * 8;
    if (i >= total) { return; }
    const int ri             = static_cast<int>(i % 8);
    const std::int64_t rest  = i / 8;
    const int g              = static_cast<int>(rest % groups);
    const int rb             = static_cast<int>(rest / groups);
    const int t = g >> 2, s = g & 3;
    std::uint8_t* tile = tiles + (static_cast<std::int64_t>(rb) * (k / 64) + t) * q4::kTile;
    unsigned words[4]  = {0U, 0U, 0U, 0U};
    double dummy[3]    = {0.0, 0.0, 0.0};
    for (int h = 0; h < 2; ++h) {
        const int row = rb * 16 + ri + 8 * h;
        float v[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            v[j] = w8_value(codes, scales, row, g * 16 + j, padded_k);
        }
        q4::quantize_group(v, ebias, tile, ri + 8 * h, s, words, dummy);
    }
    q4::store_words(tile, ri, s, words);
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0F + expf(-x));
}

constexpr std::int32_t kW8Q4MaxTokens = 256;

template <int Groups>
__global__ void __launch_bounds__(128)
    w8_q4_gemm_kernel(const std::uint8_t* __restrict__ tiles, std::int32_t n, std::int32_t k,
                      std::int32_t ebias, const __nv_bfloat16* __restrict__ x,
                      std::int32_t tokens, __nv_bfloat16* __restrict__ out0,
                      __nv_bfloat16* __restrict__ out1, __nv_bfloat16* __restrict__ out2,
                      std::int32_t split1, std::int32_t split2, bool accumulate,
                      const std::uint8_t* __restrict__ tiles1 = nullptr,
                      std::int32_t ebias1                      = 0) {
    pdl::wait_for_dependencies();
    const int rb     = static_cast<int>(blockIdx.x);
    const int t_base = static_cast<int>(blockIdx.y) * (Groups * 8);
    if (rb * 16 >= n || t_base >= tokens) {
        pdl::trigger_dependents();
        return;
    }
    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int gid       = lane >> 2;
    const int lid       = lane & 3;
    const int k_tiles   = k / 64;
    const bool use_alt  = (tiles1 != nullptr) && (rb * 16 >= split1);
    const int alt_rb    = use_alt ? (rb - split1 / 16) : rb;
    const int ebias_cur = use_alt ? ebias1 : ebias;
    const std::uint8_t* rb_tiles =
        (use_alt ? tiles1 : tiles) + static_cast<std::int64_t>(alt_rb) * k_tiles * q4::kTile;

    const unsigned* x_rows[Groups];
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
        const int tok = t_base + g * 8 + gid;
        x_rows[g]     = (tok < tokens)
                            ? reinterpret_cast<const unsigned*>(x + static_cast<std::int64_t>(tok) * k)
                            : nullptr;
    }

    float c[Groups][4];
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
        c[g][0] = 0.0F;
        c[g][1] = 0.0F;
        c[g][2] = 0.0F;
        c[g][3] = 0.0F;
    }

    for (int t = warp; t < k_tiles; t += 4) {
        const std::uint8_t* tile = rb_tiles + static_cast<std::int64_t>(t) * q4::kTile;
        const uint4 codes        = __ldg(reinterpret_cast<const uint4*>(tile + lane * 16));
        const unsigned slo =
            __ldg(reinterpret_cast<const unsigned*>(tile + q4::kCodeBytes + gid * 4));
        const unsigned shi =
            __ldg(reinterpret_cast<const unsigned*>(tile + q4::kCodeBytes + (gid + 8) * 4));
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const unsigned word = q4::word_of(codes, s);
            const unsigned lo   = q4::scale_pair((slo >> (8 * s)) & 0xffU, ebias_cur);
            const unsigned hi   = q4::scale_pair((shi >> (8 * s)) & 0xffU, ebias_cur);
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

    __shared__ float ws[3][16][Groups * 8];
    if (warp > 0) {
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
            const int cb                            = g * 8;
            ws[warp - 1][gid][cb + 2 * lid]         = c[g][0];
            ws[warp - 1][gid][cb + 2 * lid + 1]     = c[g][1];
            ws[warp - 1][gid + 8][cb + 2 * lid]     = c[g][2];
            ws[warp - 1][gid + 8][cb + 2 * lid + 1] = c[g][3];
        }
    }
    __syncthreads();
    if (warp == 0) {
        const int row_base     = rb * 16;
        __nv_bfloat16* dst     = out0;
        std::int32_t dst_rows  = split1;
        std::int32_t local_off = 0;
        if (row_base >= split2) {
            dst       = out2;
            dst_rows  = n - split2;
            local_off = split2;
        } else if (row_base >= split1) {
            dst       = out1;
            dst_rows  = split2 - split1;
            local_off = split1;
        }
        const int row0 = (row_base - local_off) + gid;
        const int row1 = row0 + 8;
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
            const int cb = g * 8;
            float s0 = c[g][0], s1 = c[g][1], s2 = c[g][2], s3 = c[g][3];
#pragma unroll
            for (int w = 0; w < 3; ++w) {
                s0 += ws[w][gid][cb + 2 * lid];
                s1 += ws[w][gid][cb + 2 * lid + 1];
                s2 += ws[w][gid + 8][cb + 2 * lid];
                s3 += ws[w][gid + 8][cb + 2 * lid + 1];
            }
            const auto store_elem = [&](std::int32_t t_idx, std::int32_t r_idx, float v) {
                const std::int64_t idx = static_cast<std::int64_t>(t_idx) * dst_rows + r_idx;
                if (accumulate) { v += __bfloat162float(dst[idx]); }
                dst[idx] = __float2bfloat16_rn(v);
            };
            const int t0 = t_base + g * 8 + 2 * lid, t1 = t0 + 1;
            if (t0 < tokens) {
                store_elem(t0, row0, s0);
                store_elem(t0, row1, s2);
            }
            if (t1 < tokens) {
                store_elem(t1, row0, s1);
                store_elem(t1, row1, s3);
            }
        }
    }
    __threadfence();
    __syncthreads();
    pdl::trigger_dependents();
}

// Fused gate_up SwiGLU kernel: 4 warps compute gate block rb, 4 warps compute up block rb + half/16.
template <int Groups>
__global__ void __launch_bounds__(256)
    w8_q4_swiglu_kernel(const std::uint8_t* __restrict__ tiles, std::int32_t half_rows,
                        std::int32_t k, std::int32_t ebias, const __nv_bfloat16* __restrict__ x,
                        std::int32_t tokens, __nv_bfloat16* __restrict__ out) {
    pdl::wait_for_dependencies();
    const int rb     = static_cast<int>(blockIdx.x);
    const int t_base = static_cast<int>(blockIdx.y) * (Groups * 8);
    if (rb * 16 >= half_rows || t_base >= tokens) {
        pdl::trigger_dependents();
        return;
    }
    const int tid       = static_cast<int>(threadIdx.x);
    const int role      = tid >> 7;       // 0 = gate, 1 = up
    const int warp      = (tid >> 5) & 3; // 0..3 K-split
    const int lane      = tid & 31;
    const int gid       = lane >> 2;
    const int lid       = lane & 3;
    const int k_tiles   = k / 64;
    const int row_block = role == 0 ? rb : (rb + half_rows / 16);
    const std::uint8_t* rb_tiles =
        tiles + static_cast<std::int64_t>(row_block) * k_tiles * q4::kTile;

    const unsigned* x_rows[Groups];
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
        const int tok = t_base + g * 8 + gid;
        x_rows[g]     = (tok < tokens)
                            ? reinterpret_cast<const unsigned*>(x + static_cast<std::int64_t>(tok) * k)
                            : nullptr;
    }

    float c[Groups][4];
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
        c[g][0] = 0.0F;
        c[g][1] = 0.0F;
        c[g][2] = 0.0F;
        c[g][3] = 0.0F;
    }

    for (int t = warp; t < k_tiles; t += 4) {
        const std::uint8_t* tile = rb_tiles + static_cast<std::int64_t>(t) * q4::kTile;
        const uint4 codes        = __ldg(reinterpret_cast<const uint4*>(tile + lane * 16));
        const unsigned slo =
            __ldg(reinterpret_cast<const unsigned*>(tile + q4::kCodeBytes + gid * 4));
        const unsigned shi =
            __ldg(reinterpret_cast<const unsigned*>(tile + q4::kCodeBytes + (gid + 8) * 4));
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const unsigned word = q4::word_of(codes, s);
            const unsigned lo   = q4::scale_pair((slo >> (8 * s)) & 0xffU, ebias_cur);
            const unsigned hi   = q4::scale_pair((shi >> (8 * s)) & 0xffU, ebias_cur);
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

    constexpr int kChunk = Groups <= 4 ? Groups : 4;
    __shared__ float ws[2][4][16][kChunk * 8];
    for (int g_base = 0; g_base < Groups; g_base += kChunk) {
        if (g_base > 0) { __syncthreads(); }
        const int g_count = (Groups - g_base < kChunk) ? (Groups - g_base) : kChunk;
        for (int dg = 0; dg < g_count; ++dg) {
            const int g  = g_base + dg;
            const int cb = dg * 8;
            ws[role][warp][gid][cb + 2 * lid]         = c[g][0];
            ws[role][warp][gid][cb + 2 * lid + 1]     = c[g][1];
            ws[role][warp][gid + 8][cb + 2 * lid]     = c[g][2];
            ws[role][warp][gid + 8][cb + 2 * lid + 1] = c[g][3];
        }
        __syncthreads();
        if (role == 0 && warp == 0) {
            const auto finish_acc = [&](int r, int col, float& gv, float& uv) {
                gv = ws[0][0][r][col] + ws[0][1][r][col] + ws[0][2][r][col] + ws[0][3][r][col];
                uv = ws[1][0][r][col] + ws[1][1][r][col] + ws[1][2][r][col] + ws[1][3][r][col];
            };
            const int row0 = rb * 16 + gid, row1 = row0 + 8;
            for (int dg = 0; dg < g_count; ++dg) {
                const int g      = g_base + dg;
                const int t0     = t_base + g * 8 + 2 * lid;
                const int t1     = t0 + 1;
                const int c0_col = dg * 8 + 2 * lid;
                const int c1_col = c0_col + 1;
                if (t0 < tokens) {
                    float g0, u0, g1, u1;
                    finish_acc(gid, c0_col, g0, u0);
                    finish_acc(gid + 8, c0_col, g1, u1);
                    out[static_cast<std::int64_t>(t0) * half_rows + row0] =
                        __float2bfloat16_rn(silu_f32(g0) * u0);
                    out[static_cast<std::int64_t>(t0) * half_rows + row1] =
                        __float2bfloat16_rn(silu_f32(g1) * u1);
                }
                if (t1 < tokens) {
                    float g0, u0, g1, u1;
                    finish_acc(gid, c1_col, g0, u0);
                    finish_acc(gid + 8, c1_col, g1, u1);
                    out[static_cast<std::int64_t>(t1) * half_rows + row0] =
                        __float2bfloat16_rn(silu_f32(g0) * u0);
                    out[static_cast<std::int64_t>(t1) * half_rows + row1] =
                        __float2bfloat16_rn(silu_f32(g1) * u1);
                }
            }
        }
    }
    __threadfence();
    __syncthreads();
    pdl::trigger_dependents();
}

bool find_copy_locked(const Weight& w, Copy& out) {
    if (w.qdata == nullptr || (w.n % 16) != 0) { return false; }
    const auto* ptr = static_cast<const std::uint8_t*>(w.qdata);
    const auto exact = registry().find(ptr);
    if (exact != registry().end()) {
        out = exact->second;
        return out.n == w.n && out.k == w.k;
    }
    if (w.layout != QuantLayout::RowSplit || w.padded_shape[1] != w.k) { return false; }
    for (const auto& [_, base] : registry()) {
        if (base.k != w.k || ptr < base.w8_base) { continue; }
        const std::ptrdiff_t byte_off = ptr - base.w8_base;
        const std::size_t row_bytes   = static_cast<std::size_t>(base.k);
        const std::size_t total_bytes = static_cast<std::size_t>(base.n) * row_bytes;
        if (static_cast<std::size_t>(byte_off) >= total_bytes || (byte_off % (16 * row_bytes)) != 0) {
            continue;
        }
        const std::size_t row_off = static_cast<std::size_t>(byte_off) / row_bytes;
        if (row_off + static_cast<std::size_t>(w.n) > static_cast<std::size_t>(base.n)) {
            continue;
        }
        out       = base;
        out.n     = w.n;
        out.tiles = base.tiles + (row_off / 16) * static_cast<std::size_t>(base.k / 64) * q4::kTile;
        return true;
    }
    return false;
}

bool find_copy(const Weight& w, Copy& out) {
    if (w.qdata == nullptr || (w.n % 16) != 0) { return false; }
    const std::lock_guard<std::mutex> lock(registry_mutex());
    return find_copy_locked(w, out);
}

std::int32_t tensor_tokens(const Tensor& t, std::int32_t expected_rows) noexcept {
    if (t.dtype != DType::BF16 || !t.is_contiguous() || t.ne[0] != expected_rows || t.ne[1] <= 0 ||
        t.ne[2] <= 0 || t.ne[3] != 1) {
        return 0;
    }
    const std::int64_t cols = static_cast<std::int64_t>(t.ne[1]) * t.ne[2];
    return cols > 0 && cols <= kW8Q4MaxTokens ? static_cast<std::int32_t>(cols) : 0;
}

template <class Fn>
void dispatch_q4_groups(std::int32_t tokens, Fn&& fn) {
    if (tokens <= 8) {
        fn.template operator()<1>(1U);
    } else if (tokens <= 16) {
        fn.template operator()<2>(1U);
    } else if (tokens <= 24) {
        fn.template operator()<3>(1U);
    } else {
        const unsigned y_blocks = static_cast<unsigned>((tokens + 31) / 32);
        fn.template operator()<4>(y_blocks);
    }
}

bool launch_gemm_groups(const Copy& c, const __nv_bfloat16* x, std::int32_t tokens,
                        __nv_bfloat16* out0, __nv_bfloat16* out1, __nv_bfloat16* out2,
                        std::int32_t split1, std::int32_t split2, bool accumulate,
                        cudaStream_t stream, const std::uint8_t* tiles1 = nullptr,
                        std::int32_t ebias1 = 0) {
    if (tokens <= 0 || tokens > kW8Q4MaxTokens) { return false; }
    const unsigned blocks = static_cast<unsigned>(c.n / 16);
    dispatch_q4_groups(tokens, [&]<int Groups>(unsigned y_blocks) {
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(blocks, y_blocks), dim3(128), 0, stream}, w8_q4_gemm_kernel<Groups>, c.tiles, c.n,
            c.k, c.ebias, x, tokens, out0, out1, out2, split1, split2, accumulate, tiles1,
            ebias1));
    });
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool launch_swiglu_groups(const Copy& c, const __nv_bfloat16* x, std::int32_t tokens,
                          __nv_bfloat16* out, cudaStream_t stream) {
    if (tokens <= 0 || tokens > kW8Q4MaxTokens) { return false; }
    const std::int32_t half_rows = c.n / 2;
    const unsigned blocks        = static_cast<unsigned>(half_rows / 16);
    dispatch_q4_groups(tokens, [&]<int Groups>(unsigned y_blocks) {
        CUDA_CHECK(pdl::launch_dependent({dim3(blocks, y_blocks), dim3(256), 0, stream},
                                         w8_q4_swiglu_kernel<Groups>, c.tiles, half_rows, c.k,
                                         c.ebias, x, tokens, out));
    });
    CUDA_CHECK(cudaGetLastError());
    return true;
}

} // namespace

bool w8_q4_enabled() noexcept {
    static const bool on = [] {
        const char* e = std::getenv("LUMENFOLD_DFLASH_Q4");
        return e == nullptr || *e == '\0' || std::strcmp(e, "0") != 0;
    }();
    return on;
}

bool w8_q4_prepare(const Weight& w, cudaStream_t stream) {
    if (!w8_q4_enabled() || w.qdata == nullptr || w.scales == nullptr ||
        w.qtype != QType::W8G32_F16S || w.layout != QuantLayout::RowSplit ||
        w.padded_shape[1] != w.k || w.n <= 0 || w.k <= 0 || (w.n % 16) != 0 || (w.k % 64) != 0) {
        return false;
    }
    {
        Copy existing;
        if (find_copy(w, existing)) { return true; }
    }
    const std::int32_t blocks = w.n / 16;
    const std::int32_t ktiles = w.k / 64;
    const std::size_t bytes   = static_cast<std::size_t>(blocks) * ktiles * q4::kTile;
    std::uint8_t* tiles       = nullptr;
    if (cudaMalloc(&tiles, bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    int* emax = nullptr;
    if (cudaMalloc(&emax, sizeof(int)) != cudaSuccess) {
        (void)cudaGetLastError();
        cudaFree(tiles);
        return false;
    }
    CUDA_CHECK(cudaMemsetAsync(tiles, 0, bytes, stream));
    const int lowest = INT_MIN;
    CUDA_CHECK(cudaMemcpyAsync(emax, &lowest, sizeof(int), cudaMemcpyHostToDevice, stream));
    const auto* codes  = static_cast<const std::int8_t*>(w.qdata);
    const auto* scales = static_cast<const __half*>(w.scales);
    q4_exponent_kernel<<<1024, 256, 0, stream>>>(codes, scales, w.n, w.k, w.padded_shape[1], emax);
    CUDA_CHECK(cudaGetLastError());
    int top = INT_MIN;
    CUDA_CHECK(cudaMemcpyAsync(&top, emax, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaFree(emax);
    const int ebias            = (top == INT_MIN ? 0 : top) - 30;
    const std::int64_t threads = static_cast<std::int64_t>(blocks) * (w.k / 16) * 8;
    q4_quant_kernel<<<static_cast<unsigned>((threads + 255) / 256), 256, 0, stream>>>(
        codes, scales, w.n, w.k, w.padded_shape[1], ebias, tiles);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const std::lock_guard<std::mutex> lock(registry_mutex());
    auto [it, inserted] = registry().emplace(
        w.qdata, Copy{static_cast<const std::uint8_t*>(w.qdata), tiles, w.n, w.k, ebias, bytes});
    if (!inserted) { cudaFree(tiles); }
    else { any_q4_flag().store(true, std::memory_order_release); }
    return true;
}

bool w8_q4_has(const Weight& w) noexcept {
    Copy c;
    return find_copy(w, c);
}

std::size_t w8_q4_bytes() noexcept {
    const std::lock_guard<std::mutex> lock(registry_mutex());
    std::size_t sum = 0;
    for (const auto& [_, c] : registry()) { sum += c.bytes; }
    return sum;
}

namespace detail {

bool w8_q4_launch(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    if (!any_q4_flag().load(std::memory_order_acquire)) { return false; }
    Copy c;
    if (!find_copy(w, c)) { return false; }
    const std::int32_t tokens = tensor_tokens(x, c.k);
    if (tokens <= 0 || tensor_tokens(out, c.n) != tokens) { return false; }
    return launch_gemm_groups(c, static_cast<const __nv_bfloat16*>(x.data), tokens,
                              static_cast<__nv_bfloat16*>(out.data), nullptr, nullptr, c.n, c.n,
                              false, stream);
}

bool w8_q4_add_launch(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    if (!any_q4_flag().load(std::memory_order_acquire)) { return false; }
    Copy c;
    if (!find_copy(w, c)) { return false; }
    const std::int32_t tokens = tensor_tokens(x, c.k);
    if (tokens <= 0 || tensor_tokens(out, c.n) != tokens) { return false; }
    return launch_gemm_groups(c, static_cast<const __nv_bfloat16*>(x.data), tokens,
                              static_cast<__nv_bfloat16*>(out.data), nullptr, nullptr, c.n, c.n,
                              true, stream);
}

bool w8_q4_qkv_launch(const Tensor& x, const Weight& qkv_w, Tensor& q_out, Tensor& k_out,
                      Tensor& v_out, cudaStream_t stream) {
    if (!any_q4_flag().load(std::memory_order_acquire)) { return false; }
    Copy c;
    if (!find_copy(qkv_w, c)) { return false; }
    const std::int32_t tokens = tensor_tokens(x, c.k);
    const std::int32_t q_rows = q_out.ne[0];
    const std::int32_t k_rows = k_out.ne[0];
    const std::int32_t v_rows = v_out.ne[0];
    if (tokens <= 0 || q_rows <= 0 || k_rows <= 0 || v_rows != k_rows || (q_rows % 16) != 0 ||
        (k_rows % 16) != 0 || q_rows + k_rows + v_rows != c.n ||
        tensor_tokens(q_out, q_rows) != tokens || tensor_tokens(k_out, k_rows) != tokens ||
        tensor_tokens(v_out, v_rows) != tokens) {
        return false;
    }
    return launch_gemm_groups(c, static_cast<const __nv_bfloat16*>(x.data), tokens,
                              static_cast<__nv_bfloat16*>(q_out.data),
                              static_cast<__nv_bfloat16*>(k_out.data),
                              static_cast<__nv_bfloat16*>(v_out.data), q_rows, q_rows + k_rows,
                              false, stream);
}

bool w8_q4_pair_launch(const Tensor& x, const Weight& w0, const Weight& w1, Tensor& out0,
                       Tensor& out1, cudaStream_t stream) {
    if (!any_q4_flag().load(std::memory_order_acquire)) { return false; }
    Copy c0, c1;
    if (!find_copy(w0, c0) || !find_copy(w1, c1) || c0.k != c1.k) { return false; }
    const std::int32_t tokens = tensor_tokens(x, c0.k);
    if (tokens <= 0 || tensor_tokens(out0, c0.n) != tokens || tensor_tokens(out1, c1.n) != tokens) {
        return false;
    }
    const std::size_t c0_bytes =
        static_cast<std::size_t>(c0.n / 16) * static_cast<std::size_t>(c0.k / 64) * q4::kTile;
    if (c0.ebias == c1.ebias && c1.tiles == c0.tiles + c0_bytes) {
        Copy combined = c0;
        combined.n    = c0.n + c1.n;
        return launch_gemm_groups(combined, static_cast<const __nv_bfloat16*>(x.data), tokens,
                                  static_cast<__nv_bfloat16*>(out0.data),
                                  static_cast<__nv_bfloat16*>(out1.data), nullptr, c0.n,
                                  combined.n, false, stream);
    }
    Copy combined = c0;
    combined.n    = c0.n + c1.n;
    return launch_gemm_groups(combined, static_cast<const __nv_bfloat16*>(x.data), tokens,
                              static_cast<__nv_bfloat16*>(out0.data),
                              static_cast<__nv_bfloat16*>(out1.data), nullptr, c0.n, combined.n,
                              false, stream, c1.tiles, c1.ebias);
}

bool w8_q4_swiglu_launch(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    if (!any_q4_flag().load(std::memory_order_acquire)) { return false; }
    Copy c;
    if (!find_copy(w, c) || (c.n % 32) != 0) { return false; }
    const std::int32_t tokens = tensor_tokens(x, c.k);
    if (tokens <= 0 || tensor_tokens(out, c.n / 2) != tokens) { return false; }
    return launch_swiglu_groups(c, static_cast<const __nv_bfloat16*>(x.data), tokens,
                                static_cast<__nv_bfloat16*>(out.data), stream);
}

} // namespace detail

} // namespace sinfer::ops
