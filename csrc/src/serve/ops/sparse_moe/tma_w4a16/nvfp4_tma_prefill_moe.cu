#include "ops/sparse_moe/tma_w4a16/nvfp4_tma_prefill_moe.h"
#include "ops/sparse_moe/tma_w4a16/tma_w4a16_moe.cuh"

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"
#include "ops/kernel/func_attribute.cuh"
#include "ops/sparse_moe/sparse_moe_route.cuh"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace sinfer::ops::detail::nvfp4_tma_prefill_moe {
namespace {

constexpr int kH            = 2048;
constexpr int kI            = 512;
constexpr int kE            = 256;
constexpr int kK            = 8;
constexpr int kRouterRows   = 257;
constexpr int kScoreStride  = 260;
constexpr int kHistChunk    = 1024;
constexpr int kProductScaleStride = ((kI + 255) / 256) * 16; // 32 bytes/row (>=16B TMA aligned)

__device__ __forceinline__ int swz64_bf16(int row, int col) {
    return (((col >> 3) ^ (row & 7)) << 3) | (col & 7);
}

__device__ __forceinline__ std::uint32_t sanitize_ue4m3x4(std::uint32_t v) {
    const std::uint32_t m = v & 0x7f7f7f7fu;
    return m & ~__vcmpeq4(m, 0x7f7f7f7fu);
}

__device__ __forceinline__ float decode_e4m3(std::uint8_t b) {
    __nv_fp8x2_e4m3 raw;
    raw.__x = static_cast<std::uint16_t>(b) | (static_cast<std::uint16_t>(b) << 8);
    return static_cast<float2>(raw).x;
}

__device__ __forceinline__ std::uint32_t encode_e2m1x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    std::uint32_t b = 0;
    asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
        : "=r"(b)
        : "f"(lo), "f"(hi));
    return b;
#else
    auto cvt1 = [](float x) -> std::uint32_t {
        const float a      = fabsf(x);
        const std::uint32_t c = a <= 0.25f  ? 0u
                                : a < 0.75f ? 1u
                                : a <= 1.25f ? 2u
                                : a < 1.75f ? 3u
                                : a <= 2.5f ? 4u
                                : a < 3.5f  ? 5u
                                : a <= 5.0f ? 6u
                                            : 7u;
        return c | ((__float_as_uint(x) >> 31) << 3);
    };
    return cvt1(lo) | (cvt1(hi) << 4);
#endif
}

__device__ __forceinline__ void pack_e2m1x16(const float2 (&v)[8], float fac, std::uint32_t& lo,
                                               std::uint32_t& hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile("{\n"
                 ".reg .b8 b0, b1, b2, b3, b4, b5, b6, b7;\n"
                 "cvt.rn.satfinite.e2m1x2.f32 b0, %3, %2;\n"
                 "cvt.rn.satfinite.e2m1x2.f32 b1, %5, %4;\n"
                 "cvt.rn.satfinite.e2m1x2.f32 b2, %7, %6;\n"
                 "cvt.rn.satfinite.e2m1x2.f32 b3, %9, %8;\n"
                 "cvt.rn.satfinite.e2m1x2.f32 b4, %11, %10;\n"
                 "cvt.rn.satfinite.e2m1x2.f32 b5, %13, %12;\n"
                 "cvt.rn.satfinite.e2m1x2.f32 b6, %15, %14;\n"
                 "cvt.rn.satfinite.e2m1x2.f32 b7, %17, %16;\n"
                 "mov.b32 %0, {b0, b1, b2, b3};\n"
                 "mov.b32 %1, {b4, b5, b6, b7};\n"
                 "}\n"
                 : "=r"(lo), "=r"(hi)
                 : "f"(v[0].x * fac), "f"(v[0].y * fac), "f"(v[1].x * fac), "f"(v[1].y * fac),
                   "f"(v[2].x * fac), "f"(v[2].y * fac), "f"(v[3].x * fac), "f"(v[3].y * fac),
                   "f"(v[4].x * fac), "f"(v[4].y * fac), "f"(v[5].x * fac), "f"(v[5].y * fac),
                   "f"(v[6].x * fac), "f"(v[6].y * fac), "f"(v[7].x * fac), "f"(v[7].y * fac));
#else
    std::uint32_t plo = 0u, phi = 0u;
    for (int i = 0; i < 8; ++i) {
        const std::uint32_t b = encode_e2m1x2(v[i].x * fac, v[i].y * fac);
        if (i < 4) {
            plo |= (b << (8 * i));
        } else {
            phi |= (b << (8 * (i - 4)));
        }
    }
    lo = plo;
    hi = phi;
#endif
}

__device__ __forceinline__ void mbar_init(std::uint64_t* b, std::uint32_t n) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
                 :
                 : "r"(smem_addr(b)), "r"(n)
                 : "memory");
#else
    (void)b;
    (void)n;
#endif
}

__device__ __forceinline__ void fence_mbar_init() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#else
    __threadfence_block();
#endif
}

__device__ __forceinline__ void fence_async_reads() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#else
    __threadfence_block();
#endif
}

__device__ __forceinline__ void mbar_wait(std::uint64_t* b, std::uint32_t phase) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
    asm volatile("{\n.reg .pred done;\nwait_%=:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1, %2;\n"
                 "@done bra end_%=;\nbra wait_%=;\nend_%=:\n}\n"
                 :
                 : "r"(smem_addr(b)), "r"(phase), "r"(0x989680u)
                 : "memory");
#else
    (void)b;
    (void)phase;
#endif
}

__device__ __forceinline__ void mbar_arrive(std::uint64_t* b) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" : : "r"(smem_addr(b)) : "memory");
#else
    (void)b;
#endif
}

__device__ __forceinline__ void mbar_expect_tx(std::uint64_t* b, std::uint32_t bytes) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :
                 : "r"(smem_addr(b)), "r"(bytes)
                 : "memory");
#else
    (void)b;
    (void)bytes;
#endif
}

__device__ __forceinline__ void tma_load_2d(void* dst, const CUtensorMap* desc, std::int32_t c0,
                                            std::int32_t c1, std::uint64_t* bar) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3}], [%4];"
                 :
                 : "r"(smem_addr(dst)), "l"(desc), "r"(c0), "r"(c1), "r"(smem_addr(bar))
                 : "memory");
#else
    (void)dst;
    (void)desc;
    (void)c0;
    (void)c1;
    (void)bar;
#endif
}

__device__ __forceinline__ void tma_load_2d_gather4(void* dst, const CUtensorMap* desc,
                                                    std::int32_t c0, std::int32_t r0,
                                                    std::int32_t r1, std::int32_t r2,
                                                    std::int32_t r3, std::uint64_t* bar) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 1000
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4."
                 "mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4, %5, %6}], [%7];"
                 :
                 : "r"(smem_addr(dst)), "l"(desc), "r"(c0), "r"(r0), "r"(r1), "r"(r2), "r"(r3),
                   "r"(smem_addr(bar))
                 : "memory");
#else
    (void)dst;
    (void)desc;
    (void)c0;
    (void)r0;
    (void)r1;
    (void)r2;
    (void)r3;
    (void)bar;
#endif
}

__device__ __forceinline__ void red_global_add_v4_f32(float* dst, float x, float y, float z,
                                                      float w) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
    asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(dst), "f"(x), "f"(y), "f"(z), "f"(w)
                 : "memory");
#else
    atomicAdd(dst + 0, x);
    atomicAdd(dst + 1, y);
    atomicAdd(dst + 2, z);
    atomicAdd(dst + 3, w);
#endif
}

__device__ __forceinline__ void bar_sync(int id, int threads) {
    asm volatile("bar.sync %0, %1;" : : "r"(id), "r"(threads) : "memory");
}

// --- Stage 1: BF16 Router GEMM -----------------------------------------------------------------

__global__ __launch_bounds__(256, 2) void prefill_router_mma_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ weight,
    float* __restrict__ scores, int tokens) {
    constexpr int kBM     = 16;
    constexpr int kBN     = 64;
    constexpr int kBK     = 64;
    constexpr int kStages = 2;

    __shared__ __align__(16) __nv_bfloat16 Ws[kStages][kBM * kBK];
    __shared__ __align__(16) __nv_bfloat16 Xs[kStages][kBN * kBK];

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int row0   = static_cast<int>(blockIdx.x) * kBM;
    const int token0 = static_cast<int>(blockIdx.y) * kBN;

    pdl::wait_for_dependencies();

    float acc[4]      = {};
    auto stage_inputs = [&](int stage, int kt) {
        const int k0 = kt * kBK;
        for (int item = tid; item < kBM * (kBK / 8); item += 256) {
            const int row   = item / (kBK / 8);
            const int k8    = item - row * (kBK / 8);
            const int rr    = row0 + row;
            auto* dst       = &Ws[stage][row * kBK + swz64_bf16(row, k8 * 8)];
            const auto* src = weight +
                              static_cast<std::int64_t>(rr < kRouterRows ? rr : 0) * kH + k0 +
                              k8 * 8;
            cp_async_zfill<16, Cache::cg>(dst, src, rr < kRouterRows ? 16 : 0);
        }
        for (int item = tid; item < kBN * (kBK / 8); item += 256) {
            const int col   = item / (kBK / 8);
            const int k8    = item - col * (kBK / 8);
            const int tt    = token0 + col;
            auto* dst       = &Xs[stage][col * kBK + swz64_bf16(col, k8 * 8)];
            const auto* src = x + static_cast<std::int64_t>(tt < tokens ? tt : 0) * kH + k0 +
                              k8 * 8;
            cp_async_zfill<16, Cache::cg>(dst, src, tt < tokens ? 16 : 0);
        }
    };

#pragma unroll
    for (int stage = 0; stage < kStages; ++stage) {
        stage_inputs(stage, stage);
        cp_commit();
    }

    const int a_mat    = lane >> 3;
    const int a_rin    = lane & 7;
    const int a_rowoff = a_rin + ((a_mat & 1) << 3);
    const int a_coloff = (a_mat >> 1) << 3;
    const int b_rin    = lane & 7;
    const int b_koff   = ((lane >> 3) & 1) << 3;

#pragma unroll 1
    for (int kt = 0; kt < kH / kBK; ++kt) {
        const int stage = kt & 1;
        cp_wait<kStages - 1>();
        __syncthreads();

#pragma unroll
        for (int ki = 0; ki < kBK / 16; ++ki) {
            unsigned af[4], bf[2];
            const int arow = a_rowoff;
            const int acol = ki * 16 + a_coloff;
            const int brow = warp * 8 + b_rin;
            const int bcol = ki * 16 + b_koff;
            ldmatrix_x4(af[0], af[1], af[2], af[3],
                        smem_addr(&Ws[stage][arow * kBK + swz64_bf16(arow, acol)]));
            ldmatrix_x2(bf[0], bf[1],
                        smem_addr(&Xs[stage][brow * kBK + swz64_bf16(brow, bcol)]));
            mma_bf16(acc[0], acc[1], acc[2], acc[3], af[0], af[1], af[2], af[3], bf[0], bf[1]);
        }

        __syncthreads();
        const int next = kt + kStages;
        if (next < kH / kBK) { stage_inputs(stage, next); }
        cp_commit();
    }
    cp_wait<0>();

    const int gid = lane >> 2;
    const int lid = lane & 3;
    const int r0  = row0 + gid;
    const int r1  = r0 + 8;
    const int c0  = token0 + warp * 8 + 2 * lid;
    const int c1  = c0 + 1;
    if (r0 < kRouterRows && c0 < tokens) {
        scores[static_cast<std::int64_t>(c0) * kScoreStride + r0] = acc[0];
    }
    if (r0 < kRouterRows && c1 < tokens) {
        scores[static_cast<std::int64_t>(c1) * kScoreStride + r0] = acc[1];
    }
    if (r1 < kRouterRows && c0 < tokens) {
        scores[static_cast<std::int64_t>(c0) * kScoreStride + r1] = acc[2];
    }
    if (r1 < kRouterRows && c1 < tokens) {
        scores[static_cast<std::int64_t>(c1) * kScoreStride + r1] = acc[3];
    }
    pdl::trigger_dependents();
}

// --- Stage 2: Route Selection & Expert Grouping ------------------------------------------------

struct Groups {
    int* counts;
    int* offsets;
    int* cursors;
    int* assignments;
    int* packed_index;
    int* job_experts;
    int* job_columns;
    int* job_count;
};

__device__ __forceinline__ int inclusive_scan_e256(int value, int* totals) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
#pragma unroll
    for (int delta = 1; delta < 32; delta <<= 1) {
        const int carry = __shfl_up_sync(kFullWarpMask, value, delta);
        if (lane >= delta) { value += carry; }
    }
    if (lane == 31) { totals[warp] = value; }
    __syncthreads();
#pragma unroll
    for (int w = 0; w < 7; ++w) {
        if (w < warp) { value += totals[w]; }
    }
    __syncthreads();
    return value;
}

__device__ __forceinline__ void publish_groups(Groups g, int count, int columns) {
    __shared__ int scan[kE / 32];
    const int expert = static_cast<int>(threadIdx.x);
    g.counts[expert] = count;
    const int end     = inclusive_scan_e256(count, scan);
    g.offsets[expert] = end - count;
    g.cursors[expert] = end - count;
    if (expert == kE - 1) { g.offsets[kE] = end; }

    const int jobs    = (count + columns - 1) / columns;
    const int end_job = inclusive_scan_e256(jobs, scan);
    for (int j = 0; j < jobs; ++j) {
        g.job_experts[end_job - jobs + j] = expert;
        g.job_columns[end_job - jobs + j] = j * columns;
    }
    if (expert == kE - 1) { *g.job_count = end_job; }
}

template <bool InlineSelect>
__global__ void select_and_group_small_kernel(const float* __restrict__ scores,
                                              int* __restrict__ ids, float* __restrict__ alpha,
                                              float* __restrict__ shared_scale, Groups g, int tokens,
                                              int columns) {
    __shared__ int counts[kE];
    __shared__ int ranks[32 * kK];
    __shared__ float selected_logits[8][kK];

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;                      // 0..7

    counts[tid] = 0;
    pdl::wait_for_dependencies();

    if constexpr (InlineSelect) {
        for (int tok = warp; tok < tokens; tok += 8) {
            sparse_moe_select_top_k_warp<kE, kK, true, SparseMoeGating::SoftmaxTopK, true, false>(
                scores + static_cast<std::int64_t>(tok) * kScoreStride, ids + tok * kK,
                alpha + tok * kK, shared_scale + tok, selected_logits[warp], nullptr, 1.0f, nullptr);
        }
    }
    __syncthreads();

    const int assignments = tokens * kK;
    for (int a = tid; a < assignments; a += kE) {
        const int e = ids[a];
        ranks[a]    = (e >= 0 && e < kE) ? atomicAdd(&counts[e], 1) : -1;
    }
    __syncthreads();

    publish_groups(g, counts[tid], columns);
    __syncthreads();

    for (int a = tid; a < assignments; a += kE) {
        int packed = -1;
        if (ranks[a] >= 0) {
            const int e           = ids[a];
            const int rank        = (counts[e] == tokens) ? (a / kK) : ranks[a];
            packed                = g.offsets[e] + rank;
            g.assignments[packed] = a;
        }
        g.packed_index[a] = packed;
    }
    pdl::trigger_dependents();
}

__global__ void select_multi_kernel(const float* __restrict__ scores, int* __restrict__ ids,
                                    float* __restrict__ alpha, float* __restrict__ shared_scale,
                                    int tokens) {
    __shared__ float selected_logits[8][kK];
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int token = static_cast<int>(blockIdx.x) * 8 + warp;
    pdl::wait_for_dependencies();
    if (token < tokens) {
        sparse_moe_select_top_k_warp<kE, kK, true, SparseMoeGating::SoftmaxTopK, true, false>(
            scores + static_cast<std::int64_t>(token) * kScoreStride, ids + token * kK,
            alpha + token * kK, shared_scale + token, selected_logits[warp], nullptr, 1.0f,
            nullptr);
    }
    pdl::trigger_dependents();
}

__global__ void count_tiles_kernel(const int* __restrict__ ids, int* __restrict__ histograms,
                                   int assignments) {
    __shared__ int local[kE];
    const int tid   = static_cast<int>(threadIdx.x);
    const int begin = static_cast<int>(blockIdx.x) * kHistChunk;
    local[tid]      = 0;
    pdl::wait_for_dependencies();
    __syncthreads();
    const int end = (begin + kHistChunk < assignments) ? (begin + kHistChunk) : assignments;
    for (int a = begin + tid; a < end; a += kE) {
        const int e = ids[a];
        if (e >= 0 && e < kE) { atomicAdd(&local[e], 1); }
    }
    __syncthreads();
    histograms[static_cast<int>(blockIdx.x) * kE + tid] = local[tid];
    pdl::trigger_dependents();
}

__global__ void scan_routes_kernel(Groups g, const int* __restrict__ histograms, int tiles,
                                   int columns) {
    pdl::wait_for_dependencies();
    int count = 0;
    for (int i = 0; i < tiles; ++i) { count += histograms[i * kE + static_cast<int>(threadIdx.x)]; }
    publish_groups(g, count, columns);
    pdl::trigger_dependents();
}

__global__ void pack_routes_kernel(const int* __restrict__ ids, Groups g, int tokens) {
    pdl::wait_for_dependencies();
    const int a = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                  static_cast<int>(threadIdx.x);
    const int assignments = tokens * kK;
    if (a < assignments) {
        const int e = ids[a];
        int packed  = -1;
        if (e >= 0 && e < kE) {
            packed = (g.counts[e] == tokens) ? (g.offsets[e] + a / kK) : atomicAdd(&g.cursors[e], 1);
            g.assignments[packed] = a;
        }
        g.packed_index[a] = packed;
    }
    pdl::trigger_dependents();
}

// --- Stage 3: Dynamic 1x Per-Token BF16 -> NVFP4 Activation Quantization + Zero Routed Sum -----

__global__ __launch_bounds__(kH / 16) void prepare_a4_input_kernel(
    const __nv_bfloat16* __restrict__ x, std::uint8_t* __restrict__ token_codes,
    std::uint8_t* __restrict__ token_scales, float* __restrict__ token_inv_scales,
    float* __restrict__ routed_sum, int tokens) {
    __shared__ float smem_warp_max[4];
    const int tok  = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x); // 0..127 (each owns 16 elems)
    const int warp = tid >> 5;
    const int lane = tid & 31;

    pdl::wait_for_dependencies();

    // Clear `routed_sum[tok, 0..kH-1]` (`512` uint4 stores across `128` threads = `4` ops/thread)
    auto* rsum_u4 = reinterpret_cast<uint4*>(routed_sum + static_cast<std::int64_t>(tok) * kH);
#pragma unroll
    for (int v = 0; v < (kH / 4) / (kH / 16); ++v) {
        rsum_u4[v * (kH / 16) + tid] = make_uint4(0u, 0u, 0u, 0u);
    }

    const auto* src = x + static_cast<std::int64_t>(tok) * kH + tid * 16;
    const uint4 lo  = load_ldg<uint4>(src);
    const uint4 hi  = load_ldg<uint4>(src + 8);
    const std::uint32_t words[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    float2 vals[8];
    float block_max = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        vals[i]   = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&words[i]));
        block_max = fmaxf(block_max, fmaxf(fabsf(vals[i].x), fabsf(vals[i].y)));
    }

    float wmax = warp_max(block_max);
    if (lane == 0) { smem_warp_max[warp] = wmax; }
    __syncthreads();

    float tok_max = smem_warp_max[0];
#pragma unroll
    for (int w = 1; w < 4; ++w) { tok_max = fmaxf(tok_max, smem_warp_max[w]); }

    const bool nonzero    = isfinite(tok_max) && (tok_max > 1.0e-20f);
    const float ratio     = nonzero ? (448.0f / tok_max) : 0.0f;
    const float act_scale = nonzero ? (2688.0f / tok_max) : 0.0f;
    const float inv_scale = nonzero ? (tok_max * (1.0f / 2688.0f)) : 0.0f;
    if (tid == 0) { token_inv_scales[tok] = inv_scale; }

    std::uint8_t s_byte = 0u;
    std::uint32_t c_lo = 0u, c_hi = 0u;
    if (nonzero) {
        std::uint8_t sb = static_cast<std::uint8_t>(
            __nv_cvt_float_to_fp8(block_max * ratio, __NV_SATFINITE, __NV_E4M3));
        sb &= 0x7fu;
        if (sb == 0x7fu) { sb = 0x7eu; }
        if (sb != 0u) {
            s_byte          = sb;
            const float sf  = decode_e4m3(sb);
            const float fac = act_scale * __frcp_rn(sf);
            pack_e2m1x16(vals, fac, c_lo, c_hi);
        }
    }

    *reinterpret_cast<uint2*>(token_codes + static_cast<std::int64_t>(tok) * (kH / 2) + tid * 8) =
        make_uint2(c_lo, c_hi);
    token_scales[static_cast<std::int64_t>(tok) * (kH / 16) + tid] = s_byte;

    pdl::trigger_dependents();
    (void)tokens;
}

// --- Stage 4 & 5: Persistent 2D-TMA NVFP4 Grouped GEMM (FC1 GateUp+Requant / FC2 Down) -------

struct alignas(128) Maps {
    CUtensorMap codes;
    CUtensorMap weights;
    CUtensorMap input_scales;
    CUtensorMap weight_scales;
};

template <bool Gate, int Columns, int Features, int Stages, int RowWarps, int TokenWarps,
          bool Persistent = false, int Step = 128, bool Coalesced = false,
          int EpilogueCols = 16>
struct Shape {
    static constexpr bool gate            = Gate;
    static constexpr bool gather_input    = Gate;
    static constexpr bool persistent      = Persistent;
    static constexpr bool coalesced       = Coalesced;
    static constexpr int columns          = Columns;
    static constexpr int features         = Features;
    static constexpr int stages           = Stages;
    static constexpr int row_warps        = RowWarps;
    static constexpr int token_warps      = TokenWarps;
    static constexpr int warps            = RowWarps * TokenWarps;
    static constexpr int producer_warps   = 1;
    static constexpr int consumer_threads = warps * 32;
    static constexpr int threads          = (warps + producer_warps) * 32;
    static constexpr int k                = Gate ? kH : kI;
    static constexpr int rows             = Gate ? kI : kH;
    static constexpr int branches         = Gate ? 2 : 1;
    static constexpr int step_k           = Step;
    static constexpr int code_bytes       = Step / 2;
    static constexpr int steps            = k / Step;
    static constexpr int scale_step       = Step / 64;
    static constexpr int scale_box_rows   = scale_step * 32;
    static constexpr int scale_box_bytes  = 16 * scale_box_rows;
    static constexpr int scale_pack_steps = 256 / Step;
    static constexpr int warp_columns     = Columns / TokenWarps;
    static constexpr int warp_features    = Features / RowWarps;
    static constexpr int mmas_tokens      = warp_columns / 16;
    static constexpr int mmas_rows        = warp_features / 8;
    static constexpr int epilogue_columns = EpilogueCols;
    static constexpr int epilogue_stride  = warp_features + 4;
    static constexpr int epilogue_entries = epilogue_columns * epilogue_stride;

    static_assert(Step == 128 || Step == 256);
    static_assert(!Persistent || steps % 2 == 0);
    static_assert(rows % Features == 0 && warp_columns % 16 == 0);
    static_assert(warp_features % (Gate ? 16 : 8) == 0);
    static_assert(Features <= 128);
};

template <class S>
struct Tile {
    alignas(1024) std::uint8_t input[S::stages][S::columns * S::code_bytes];
    alignas(1024) std::uint8_t weights[S::stages][S::branches][S::features * S::code_bytes];
    alignas(128) unsigned input_scales[S::gather_input ? 1 : S::stages]
                                      [S::gather_input ? 1 : S::columns][4];
    alignas(128) unsigned weight_scales[S::stages][S::branches][S::scale_box_bytes / 4];
    alignas(16) std::uint64_t full[S::stages];
    alignas(16) std::uint64_t empty[S::stages];
    int gather_tokens[S::gather_input ? S::columns : 1];
    int dest_tokens[!S::gate ? S::columns : 1];
    float dest_coeffs[!S::gate ? S::columns : 1];
};

template <class S>
__device__ __forceinline__ int smem_swizzle_offset(int row, int col_byte) {
    if constexpr (S::step_k == 128) {
        return row * 64 + (((col_byte >> 4) ^ ((row >> 1) & 3)) << 4);
    } else {
        return row * 128 + (((col_byte >> 4) ^ (row & 7)) << 4);
    }
}

struct Job {
    int expert;
    int packed;
    int columns;
    int row_begin;
    unsigned physical;
};

template <class S>
__device__ __forceinline__ Job get_job(Groups g, const int* __restrict__ slot_of_expert, int task) {
    constexpr int kRowTiles = S::rows / S::features;
    const int j             = task / kRowTiles;
    const int e             = g.job_experts[j];
    const int count         = g.counts[e];
    int relative            = g.job_columns[j];
    int row                 = task % kRowTiles;
    if constexpr (S::persistent) {
        const int grouped_tiles = (count + S::columns - 1) / S::columns;
        const int index         = (relative / S::columns) * kRowTiles + row;
        row                     = index / grouped_tiles;
        relative                = (index % grouped_tiles) * S::columns;
    }
    const int slot = (slot_of_expert != nullptr) ? __ldg(slot_of_expert + e) : e;
    const int col_rem = count - relative;
    return {e, g.offsets[e] + relative, col_rem < S::columns ? col_rem : S::columns,
            row * S::features, slot >= 0 ? static_cast<unsigned>(slot) : UINT32_MAX};
}

template <class S>
__device__ __forceinline__ void produce_job(Tile<S>& tile, const Maps& maps, Groups g, const Job& job,
                                            int epoch) {
    constexpr std::uint32_t kBaseBytes =
        (S::columns + S::branches * S::features) * S::code_bytes + S::branches * S::scale_box_bytes;
    if constexpr (S::gather_input) {
        for (int c = 0; c < S::columns; ++c) {
            tile.gather_tokens[c] = (c < job.columns) ? (g.assignments[job.packed + c] / kK) : -1;
        }
    }
    const int code_row_base  = static_cast<int>(job.physical) * (S::branches * S::rows);
    const int scale_tile_row = static_cast<int>(job.physical) * (S::branches * (S::rows / 128));
#pragma unroll 1
    for (int kt = 0; kt < S::steps; ++kt) {
        const int step       = (S::persistent ? epoch * S::steps : 0) + kt;
        const int stage      = step % S::stages;
        const int scale_slot = (step / S::scale_pack_steps) % S::stages;
        const int phase      = 1 ^ ((step / S::stages) & 1);
        mbar_wait(&tile.empty[stage], phase);
        const bool read_scales = !S::gather_input && (kt % S::scale_pack_steps == 0);
        auto* full             = &tile.full[stage];
        mbar_expect_tx(full, kBaseBytes + (read_scales ? (S::columns * 16u) : 0u));
        if constexpr (S::gather_input) {
#pragma unroll 4
            for (int c = 0; c < S::columns; c += 4) {
                tma_load_2d_gather4(tile.input[stage] + c * S::code_bytes, &maps.codes,
                                    kt * S::code_bytes, tile.gather_tokens[c],
                                    tile.gather_tokens[c + 1], tile.gather_tokens[c + 2],
                                    tile.gather_tokens[c + 3], full);
            }
        } else {
            tma_load_2d(tile.input[stage], &maps.codes, kt * S::code_bytes, job.packed, full);
        }
#pragma unroll
        for (int b = 0; b < S::branches; ++b) {
            const int local_row = job.row_begin + b * S::rows;
            tma_load_2d(tile.weights[stage][b], &maps.weights, kt * S::code_bytes,
                        code_row_base + local_row, full);
            const int sc_row =
                ((scale_tile_row + (local_row >> 7)) * (S::k / 64) + kt * S::scale_step) * 32;
            tma_load_2d(tile.weight_scales[stage][b], &maps.weight_scales, 0, sc_row, full);
        }
        if (read_scales) {
            tma_load_2d(tile.input_scales[scale_slot], &maps.input_scales,
                        (kt / S::scale_pack_steps) * 16, job.packed, full);
        }
    }
}

template <class S>
__device__ __forceinline__ void consume_job(
    Tile<S>& tile, Groups g, const Job& job, const std::uint8_t* __restrict__ token_scales,
    int lane, int warp, float (&acc)[S::mmas_tokens][S::branches][S::mmas_rows][4], int epoch) {
    const int warp_m       = warp / S::row_warps;
    const int warp_n       = warp % S::row_warps;
    const int a_row        = (lane & 7) + (((lane >> 3) & 1) * 8);
    const int a_byte       = (lane >> 4) * 16;
    const int b_row        = lane & 7;
    const int b_byte       = ((lane >> 3) & 1) * 16;
    const int a_scale_row  = ((lane & 1) * 8) + (lane >> 2);
    const int b_scale_row  = lane >> 2;
    const int column_begin = warp_m * S::warp_columns;
    const int columns      = job.columns;
    const int row_begin    = job.row_begin;

    int my_tok[S::gather_input ? S::mmas_tokens : 1];
    if constexpr (S::gather_input) {
        if (column_begin < columns) {
#pragma unroll
            for (int m = 0; m < S::mmas_tokens; ++m) {
                const int col = column_begin + m * 16 + a_scale_row;
                my_tok[m]     = (col < columns) ? (g.assignments[job.packed + col] / kK) : -1;
            }
        }
    }
    uint4 ax_pack[S::gather_input ? S::mmas_tokens : 1]{};

#pragma unroll 1
    for (int kt = 0; kt < S::steps; ++kt) {
        const int step       = (S::persistent ? epoch * S::steps : 0) + kt;
        const int stage      = step % S::stages;
        const int scale_slot = (step / S::scale_pack_steps) % S::stages;
        if constexpr (S::gather_input) {
            if (column_begin < columns && (kt % S::scale_pack_steps == 0)) {
#pragma unroll
                for (int m = 0; m < S::mmas_tokens; ++m) {
                    const int tok = my_tok[m];
                    ax_pack[m]    = (tok >= 0)
                                        ? load_ldg<uint4>(token_scales +
                                                          static_cast<std::int64_t>(tok) * (kH / 16) +
                                                          (kt / S::scale_pack_steps) * 16)
                                        : make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }

        mbar_wait(&tile.full[stage], (step / S::stages) & 1);
        if (column_begin >= columns) {
            if (lane == 0) { mbar_arrive(&tile.empty[stage]); }
            continue;
        }

#pragma unroll
        for (int half = 0; half < S::scale_step; ++half) {
            unsigned a[S::mmas_tokens][4], ax[S::mmas_tokens];
#pragma unroll
            for (int m = 0; m < S::mmas_tokens; ++m) {
                const int base = column_begin + m * 16;
                if (base >= columns) { continue; }
                const auto* ptr =
                    tile.input[stage] + smem_swizzle_offset<S>(base + a_row, half * 32 + a_byte);
                ldmatrix_x4(a[m][0], a[m][1], a[m][2], a[m][3], smem_addr(ptr));
                if constexpr (S::gather_input) {
                    const int slot = (kt % S::scale_pack_steps) * S::scale_step + half;
                    const unsigned raw = (slot == 0)   ? ax_pack[m].x
                                         : (slot == 1) ? ax_pack[m].y
                                         : (slot == 2) ? ax_pack[m].z
                                                       : ax_pack[m].w;
                    ax[m] = sanitize_ue4m3x4(raw);
                } else {
                    const unsigned raw = tile.input_scales[scale_slot][base + a_scale_row]
                                                          [(kt % S::scale_pack_steps) * S::scale_step +
                                                           half];
                    ax[m] = sanitize_ue4m3x4(raw);
                }
            }
#pragma unroll
            for (int b = 0; b < S::branches; ++b) {
                auto load_weight = [&](int n) {
                    uint3 frag;
                    const int base = warp_n * S::warp_features + n * 8;
                    const auto* ptr =
                        tile.weights[stage][b] +
                        smem_swizzle_offset<S>(base + b_row, half * 32 + b_byte);
                    ldmatrix_x2(frag.x, frag.y, smem_addr(ptr));
                    const int row   = (row_begin & 127) + base + b_scale_row;
                    const int index = (half * 32 + (row & 31)) * 4 + ((row & 127) >> 5);
                    frag.z          = sanitize_ue4m3x4(tile.weight_scales[stage][b][index]);
                    return frag;
                };
                auto weight = load_weight(0);
#pragma unroll
                for (int n = 0; n < S::mmas_rows; ++n) {
                    const auto cur = weight;
                    if (n + 1 < S::mmas_rows) { weight = load_weight(n + 1); }
#pragma unroll
                    for (int m = 0; m < S::mmas_tokens; ++m) {
                        if (column_begin + m * 16 >= columns) { continue; }
                        auto& d = acc[m][b][n];
                        mma_nvfp4_e4m3(d[0], d[1], d[2], d[3], a[m][0], a[m][1], a[m][2], a[m][3],
                                       cur.x, cur.y, ax[m], cur.z);
                    }
                }
            }
        }
        __syncwarp();
        fence_async_reads();
        if (lane == 0) { mbar_arrive(&tile.empty[stage]); }
    }
}

struct QuantResult {
    uint2 codes;
    std::uint8_t scale;
};

__device__ __forceinline__ QuantResult encode_product_k16(float2 a, float2 b, float act_scale,
                                                          int lane) {
    float largest = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y)));
    largest       = fmaxf(largest, __shfl_xor_sync(kFullWarpMask, largest, 1));
    largest       = fmaxf(largest, __shfl_xor_sync(kFullWarpMask, largest, 2));

    std::uint8_t s_byte = 0u;
    float fac           = 0.0f;
    if (isfinite(largest) && largest > 0.0f && isfinite(act_scale) && act_scale > 0.0f) {
        std::uint8_t sb = static_cast<std::uint8_t>(
            __nv_cvt_float_to_fp8(largest * act_scale * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3));
        sb &= 0x7fu;
        if (sb == 0x7fu) { sb = 0x7eu; }
        if (sb != 0u) {
            s_byte = sb;
            fac    = act_scale * __frcp_rn(decode_e4m3(sb));
        }
    }

    const unsigned ac = encode_e2m1x2(a.x * fac, a.y * fac);
    const unsigned bc = encode_e2m1x2(b.x * fac, b.y * fac);
    unsigned pair     = (ac | (bc << 16)) << ((lane & 1) * 8);
    pair |= __shfl_xor_sync(kFullWarpMask, pair, 1);
    const unsigned other = __shfl_xor_sync(kFullWarpMask, pair, 2);
    const std::uint32_t lo = (pair & 0xffffu) | (other << 16);
    const std::uint32_t hi = (pair >> 16) | (other & 0xffff0000u);
    return {make_uint2(lo, hi), s_byte};
}

template <class S>
__device__ __forceinline__ void emit_fc1_products(
    const Job& job, Groups g, const float* __restrict__ routed_gate_up_scale,
    const float* __restrict__ routed_down_act_scale,
    const float* __restrict__ token_inv_scales, std::uint8_t* __restrict__ product_codes,
    std::uint8_t* __restrict__ product_scales, int lane, int warp,
    const float (&acc)[S::mmas_tokens][S::branches][S::mmas_rows][4]) {
    const int warp_m      = warp / S::row_warps;
    const int warp_n      = warp % S::row_warps;
    const int warp_col    = warp_m * S::warp_columns;
    const int warp_row    = job.row_begin + warp_n * S::warp_features;
    const int block       = static_cast<int>(job.physical);
    // Lumenfold stores [up; gate] weight rows (`b=0` is UP, `b=1` is GATE) and
    // `routed_gate_up_scale[2 * block + 0]` = gate, `routed_gate_up_scale[2 * block + 1]` = up.
    const float gate_w_scale  = __ldg(routed_gate_up_scale + block * 2);
    const float up_w_scale    = __ldg(routed_gate_up_scale + block * 2 + 1);
    const float down_act_sc   = __ldg(routed_down_act_scale + block);

#pragma unroll
    for (int m = 0; m < S::mmas_tokens; ++m) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int col    = warp_col + m * 16 + p * 8 + (lane >> 2);
            const bool live  = (col < job.columns);
            const int tok    = live ? (g.assignments[job.packed + col] / kK) : 0;
            const float inv  = live ? __ldg(token_inv_scales + tok) : 0.0f;
            const float g_sc = gate_w_scale * inv;
            const float u_sc = up_w_scale * inv;
            static_assert(S::mmas_rows % 4 == 0);
#pragma unroll
            for (int n = 0; n < S::mmas_rows; n += 4) {
                auto act_pair = [&](int r) {
                    const float g0 = acc[m][1][r][2 * p] * g_sc;
                    const float u0 = acc[m][0][r][2 * p] * u_sc;
                    const float g1 = acc[m][1][r][2 * p + 1] * g_sc;
                    const float u1 = acc[m][0][r][2 * p + 1] * u_sc;
                    return make_float2(silu(g0) * u0, silu(g1) * u1);
                };
                const QuantResult qa = encode_product_k16(act_pair(n), act_pair(n + 1), down_act_sc, lane);
                const QuantResult qb =
                    encode_product_k16(act_pair(n + 2), act_pair(n + 3), down_act_sc, lane);
                if (((lane & 3) == 0) && live) {
                    const int out = job.packed + col;
                    const int row = warp_row + n * 8;
                    *reinterpret_cast<uint4*>(product_codes +
                                              static_cast<std::int64_t>(out) * (kI / 2) +
                                              row / 2) =
                        make_uint4(qa.codes.x, qa.codes.y, qb.codes.x, qb.codes.y);
                    *reinterpret_cast<std::uint16_t*>(
                        product_scales + static_cast<std::int64_t>(out) * kProductScaleStride +
                        row / 16) =
                        static_cast<std::uint16_t>(qa.scale | (static_cast<unsigned>(qb.scale) << 8));
                }
            }
        }
    }
}

template <class S>
__device__ __forceinline__ void emit_fc2_tile(
    const Job& job, const Tile<S>& tile, const float* __restrict__ routed_down_alpha,
    float* __restrict__ routed_sum, int lane, int warp,
    const float (&acc)[S::mmas_tokens][S::branches][S::mmas_rows][4]) {
    const int warp_m   = warp / S::row_warps;
    const int warp_n   = warp % S::row_warps;
    const int warp_col = warp_m * S::warp_columns;
    const int warp_row = job.row_begin + warp_n * S::warp_features;
    const float factor = __ldg(routed_down_alpha + static_cast<int>(job.physical));

#pragma unroll
    for (int m = 0; m < S::mmas_tokens; ++m) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int col    = warp_col + m * 16 + p * 8 + (lane >> 2);
            const bool live  = (col < job.columns);
            const int tok    = live ? tile.dest_tokens[col] : 0;
            const float w    = live ? (tile.dest_coeffs[col] * factor) : 0.0f;
#pragma unroll
            for (int n = 0; n < S::mmas_rows; ++n) {
                const float x = acc[m][0][n][2 * p] * w;
                const float y = acc[m][0][n][2 * p + 1] * w;
                const float z = __shfl_xor_sync(kFullWarpMask, x, 1);
                const float v = __shfl_xor_sync(kFullWarpMask, y, 1);
                const int row = warp_row + n * 8 + (lane & 3) * 2;
                if (live && ((lane & 1) == 0)) {
                    red_global_add_v4_f32(routed_sum + static_cast<std::int64_t>(tok) * kH + row,
                                          x, y, z, v);
                }
            }
        }
    }
}

template <class S>
__device__ __forceinline__ void emit_fc2_coalesced(
    const Job& job, const Tile<S>& tile, const float* __restrict__ routed_down_alpha,
    float* __restrict__ routed_sum, float* __restrict__ scratch, int lane, int warp,
    const float (&acc)[S::mmas_tokens][S::branches][S::mmas_rows][4]) {
    constexpr int kRows   = S::warp_features;
    constexpr int kStride = S::epilogue_stride;
    const int first_col   = (warp / S::row_warps) * S::warp_columns;
    const int first_row   = job.row_begin + (warp % S::row_warps) * kRows;
    if (first_col >= job.columns) { return; }
    const float factor = __ldg(routed_down_alpha + static_cast<int>(job.physical));
    float* ws          = scratch + warp * S::epilogue_entries;

#pragma unroll
    for (int m = 0; m < S::mmas_tokens; ++m) {
        const int base = first_col + m * 16;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int frag_col = (lane >> 2) + p * 8;
            const int col      = base + frag_col;
            const bool live    = (col < job.columns);
            const float w      = live ? (tile.dest_coeffs[col] * factor) : 0.0f;
#pragma unroll
            for (int n = 0; n < S::mmas_rows; ++n) {
                const float x = acc[m][0][n][p * 2] * w;
                const float y = acc[m][0][n][p * 2 + 1] * w;
                *reinterpret_cast<float2*>(ws + frag_col * kStride + n * 8 + (lane & 3) * 2) =
                    make_float2(x, y);
            }
        }
        __syncwarp();
#pragma unroll
        for (int idx = lane; idx < 16 * (kRows / 4); idx += 32) {
            const int lcol = idx / (kRows / 4);
            const int row  = (idx % (kRows / 4)) * 4;
            const int col  = base + lcol;
            if (col < job.columns) {
                const auto val = load_vec<float4>(ws + lcol * kStride + row);
                const int tok  = tile.dest_tokens[col];
                red_global_add_v4_f32(
                    routed_sum + static_cast<std::int64_t>(tok) * kH + first_row + row, val.x,
                    val.y, val.z, val.w);
            }
        }
        __syncwarp();
    }
}

template <class S>
__global__ __launch_bounds__(S::threads, 1) void nvfp4_tma_grouped_kernel(
    const __grid_constant__ Maps maps, Groups groups, const int* __restrict__ slot_of_expert,
    const float* __restrict__ routed_gate_up_scale, const float* __restrict__ routed_down_act_scale,
    const float* __restrict__ routed_down_alpha, const float* __restrict__ routed_alpha,
    const std::uint8_t* __restrict__ token_scales, const float* __restrict__ token_inv_scales,
    std::uint8_t* __restrict__ product_codes, std::uint8_t* __restrict__ product_scales,
    float* __restrict__ routed_sum, int jobs_upper) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1200
    (void)maps;
    (void)groups;
    (void)slot_of_expert;
    (void)routed_gate_up_scale;
    (void)routed_down_act_scale;
    (void)routed_down_alpha;
    (void)routed_alpha;
    (void)token_scales;
    (void)token_inv_scales;
    (void)product_codes;
    (void)product_scales;
    (void)routed_sum;
    (void)jobs_upper;
    __trap();
    return;
#else
    extern __shared__ __align__(1024) unsigned char shared_bytes[];
    auto& tile = *reinterpret_cast<Tile<S>*>(shared_bytes);

    constexpr int kRowTiles = S::rows / S::features;
    const int tasks         = *groups.job_count * kRowTiles;
    const int stride        = static_cast<int>(gridDim.x);
    auto task_at            = [&](int i) {
        return S::persistent ? (static_cast<int>(blockIdx.x) + i * stride)
                             : static_cast<int>(blockIdx.x);
    };

    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < S::stages; ++s) {
            mbar_init(&tile.full[s], 1);
            mbar_init(&tile.empty[s], S::warps);
        }
        fence_mbar_init();
    }
    __syncthreads();

    pdl::wait_for_dependencies();

    if (threadIdx.x < S::producer_warps * 32) {
        if (threadIdx.x == 0) {
            int epoch = 0;
            for (int i = 0, task; (task = task_at(i)) < tasks; ++i) {
                const Job job = get_job<S>(groups, slot_of_expert, task);
                if (job.physical != UINT32_MAX) { produce_job<S>(tile, maps, groups, job, epoch++); }
                if constexpr (!S::persistent) { break; }
            }
        }
        return;
    }

    const int cid  = static_cast<int>(threadIdx.x) - S::producer_warps * 32;
    const int lane = cid & 31;
    const int warp = cid >> 5;
    int epoch      = 0;

    for (int i = 0, task; (task = task_at(i)) < tasks; ++i) {
        const Job job = get_job<S>(groups, slot_of_expert, task);
        if (job.physical != UINT32_MAX) {
            float acc[S::mmas_tokens][S::branches][S::mmas_rows][4]{};
            if constexpr (!S::gate) {
                for (int col = cid; col < job.columns; col += S::consumer_threads) {
                    const int a            = groups.assignments[job.packed + col];
                    tile.dest_tokens[col]  = a / kK;
                    tile.dest_coeffs[col]  = routed_alpha[a];
                }
                bar_sync(1, S::consumer_threads);
            }

            consume_job<S>(tile, groups, job, token_scales, lane, warp, acc, epoch++);

            if constexpr (S::gate) {
                emit_fc1_products<S>(job, groups, routed_gate_up_scale, routed_down_act_scale,
                                     token_inv_scales, product_codes, product_scales, lane, warp,
                                     acc);
            } else if constexpr (S::coalesced) {
                auto* ep = reinterpret_cast<float*>(
                    shared_bytes + ((sizeof(Tile<S>) + 15) & ~static_cast<std::size_t>(15)));
                emit_fc2_coalesced<S>(job, tile, routed_down_alpha, routed_sum, ep, lane, warp, acc);
            } else {
                emit_fc2_tile<S>(job, tile, routed_down_alpha, routed_sum, lane, warp, acc);
            }

            if constexpr (!S::gate && S::persistent) { bar_sync(1, S::consumer_threads); }
        } else if constexpr (S::gate) {
            for (int v = cid; v < job.columns * (S::features / 16); v += S::consumer_threads) {
                const int c = job.packed + v / (S::features / 16);
                const int r = job.row_begin / 16 + v % (S::features / 16);
                *reinterpret_cast<uint2*>(product_codes + static_cast<std::int64_t>(c) * (kI / 2) +
                                          r * 8)                                         = {};
                product_scales[static_cast<std::int64_t>(c) * kProductScaleStride + r] = 0u;
            }
        }
        if constexpr (!S::persistent) { break; }
    }

    bar_sync(1, S::consumer_threads);
    pdl::trigger_dependents();
    (void)jobs_upper;
#endif
}

template <class S>
CUtensorMap encode_tma_2d(const void* addr, std::uint64_t cols, std::uint64_t rows,
                          std::uint32_t box_cols, std::uint32_t box_rows,
                          CUtensorMapSwizzle swizzle, CUtensorMapL2promotion promotion) {
    CUtensorMap map{};
    const std::uint64_t dims[2]   = {cols, rows};
    const std::uint64_t stride[1] = {cols};
    const std::uint32_t box[2]    = {box_cols, box_rows};
    const std::uint32_t step[2]   = {1, 1};
    const CUresult st             = cuTensorMapEncodeTiled(
        &map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(addr), dims, stride, box, step,
        CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, promotion, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (st != CUDA_SUCCESS) {
        const char* name = nullptr;
        (void)cuGetErrorName(st, &name);
        throw std::runtime_error(std::string("nvfp4_tma_prefill_moe TMA encode failed: ") +
                                 (name != nullptr ? name : "CUDA error"));
    }
    return map;
}

template <class S>
void launch_grouped_shape(const Maps& maps, const Groups& groups, const PreparedSparseMoeWeights& weights,
                          const std::uint8_t* token_scales, const float* token_inv_scales,
                          std::uint8_t* product_codes, std::uint8_t* product_scales,
                          const float* routed_alpha, float* routed_sum, int jobs, cudaStream_t stream) {
    constexpr int kTileAlign = (sizeof(Tile<S>) + 15) & ~15;
    constexpr int kEpBytes =
        (S::persistent && S::coalesced) ? (S::warps * S::epilogue_entries * sizeof(float)) : 0;
    constexpr int kSmemBytes = static_cast<int>(kTileAlign + kEpBytes);
    static_assert(kSmemBytes <= 99 * 1024, "prefill TMA grouped SMEM exceeds 99 KB limit");

    auto* kernel = nvfp4_tma_grouped_kernel<S>;
    CUDA_CHECK(
        set_func_attribute_per_device(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));

    const int tasks = jobs * (S::rows / S::features);
    int blocks      = tasks;
    if constexpr (S::persistent) {
        int cap = cooperative_capacity_per_device(kernel, S::threads, kSmemBytes);
        if (cap <= 0) { cap = current_device_sm_count(170); }
        blocks = std::max(1, std::min((tasks + 1) / 2, cap));
    }

    CUDA_CHECK(pdl::launch_dependent(
        {dim3(blocks), dim3(S::threads), kSmemBytes, stream}, kernel, maps, groups,
        weights.slot_of_expert, weights.routed_gate_up_scale, weights.routed_down_act_scale,
        weights.routed_down_alpha, routed_alpha, token_scales, token_inv_scales, product_codes,
        product_scales, routed_sum, jobs));
}

template <bool Overwrite, bool HasShared>
__global__ void finish_combine_kernel(const float* __restrict__ routed_sum,
                                      const float* __restrict__ shared_scale,
                                      const __nv_bfloat16* __restrict__ shared_output,
                                      __nv_bfloat16* __restrict__ destination, int total_vec8) {
    pdl::wait_for_dependencies();
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx < total_vec8) {
        const std::int64_t base = static_cast<std::int64_t>(idx) * 8;
        const int tok           = static_cast<int>(base / kH);
        const float4 r0         = __ldcg(reinterpret_cast<const float4*>(routed_sum + base));
        const float4 r1         = __ldcg(reinterpret_cast<const float4*>(routed_sum + base + 4));
        float s0 = r0.x, s1 = r0.y, s2 = r0.z, s3 = r0.w;
        float s4 = r1.x, s5 = r1.y, s6 = r1.z, s7 = r1.w;

        if constexpr (!Overwrite) {
            const uint4 dv  = load_vec<uint4>(destination + base);
            const auto* dp  = reinterpret_cast<const __nv_bfloat162*>(&dv);
            const float2 f0 = __bfloat1622float2(dp[0]);
            const float2 f1 = __bfloat1622float2(dp[1]);
            const float2 f2 = __bfloat1622float2(dp[2]);
            const float2 f3 = __bfloat1622float2(dp[3]);
            s0 += f0.x;
            s1 += f0.y;
            s2 += f1.x;
            s3 += f1.y;
            s4 += f2.x;
            s5 += f2.y;
            s6 += f3.x;
            s7 += f3.y;
        }
        if constexpr (HasShared) {
            if (shared_output != nullptr) {
                const float sh_sc = __ldg(shared_scale + tok);
                const uint4 sv    = load_ldg<uint4>(shared_output + base);
                const auto* sp    = reinterpret_cast<const __nv_bfloat162*>(&sv);
                const float2 f0   = __bfloat1622float2(sp[0]);
                const float2 f1   = __bfloat1622float2(sp[1]);
                const float2 f2   = __bfloat1622float2(sp[2]);
                const float2 f3   = __bfloat1622float2(sp[3]);
                s0                = fmaf(sh_sc, f0.x, s0);
                s1                = fmaf(sh_sc, f0.y, s1);
                s2                = fmaf(sh_sc, f1.x, s2);
                s3                = fmaf(sh_sc, f1.y, s3);
                s4                = fmaf(sh_sc, f2.x, s4);
                s5                = fmaf(sh_sc, f2.y, s5);
                s6                = fmaf(sh_sc, f3.x, s6);
                s7                = fmaf(sh_sc, f3.y, s7);
            }
        }

        uint4 out;
        auto* op = reinterpret_cast<__nv_bfloat162*>(&out);
        op[0]    = __floats2bfloat162_rn(s0, s1);
        op[1]    = __floats2bfloat162_rn(s2, s3);
        op[2]    = __floats2bfloat162_rn(s4, s5);
        op[3]    = __floats2bfloat162_rn(s6, s7);
        store_vec(destination + base, out);
    }
    pdl::trigger_dependents();
}

int select_columns(std::int32_t tokens) noexcept {
    if (tokens >= 3840) { return 160; }
    if (tokens >= 512) { return 128; }
    if (tokens >= 128) { return 64; }
    return 32;
}

std::size_t align256(std::size_t bytes) noexcept { return (bytes + 255u) & ~std::size_t{255}; }

} // namespace

bool available() noexcept {
    static const bool enabled = [] {
        const char* raw = std::getenv("LUMENFOLD_SM120_TMA_PREFILL_MOE");
        return raw == nullptr || std::strcmp(raw, "0") != 0;
    }();
    return enabled && tma_w4a16::current_device_fp4_supported();
}

bool supports(const SparseMoeGeometry& geometry, QType routed_gate_up, QType routed_down,
              bool width_invariant) noexcept {
    if (width_invariant || !available()) { return false; }
    return (geometry == kSparseMoeQwen36Geometry) && (routed_gate_up == QType::NVFP4) &&
           (routed_down == QType::NVFP4);
}

std::size_t workspace_bytes(const SparseMoeGeometry& geometry, std::int32_t max_tokens) {
    if (max_tokens <= 0 || !(geometry == kSparseMoeQwen36Geometry)) { return 0; }
    const std::size_t slice       = static_cast<std::size_t>(std::min(max_tokens, kMaxSliceTokens));
    const std::size_t assignments = slice * kK;
    const std::size_t max_jobs    = static_cast<std::size_t>(kE) + (assignments + 31u) / 32u;
    const std::size_t tiles       = (assignments + kHistChunk - 1u) / kHistChunk;

    std::size_t total = 0;
    total += align256(static_cast<std::size_t>(kScoreStride) * slice * sizeof(float)); // scores
    total += align256(assignments * sizeof(std::int32_t));                           // ids
    total += align256(assignments * sizeof(float));                                  // alpha
    total += align256(slice * sizeof(float));                                        // shared_scale
    total += align256(static_cast<std::size_t>(kE) * sizeof(std::int32_t));         // counts
    total += align256(static_cast<std::size_t>(kE + 1) * sizeof(std::int32_t));     // offsets
    total += align256(static_cast<std::size_t>(kE) * sizeof(std::int32_t));         // cursors
    total += align256(assignments * sizeof(std::int32_t));                           // assignments
    total += align256(assignments * sizeof(std::int32_t));                           // packed_index
    total += align256(max_jobs * sizeof(std::int32_t));                              // job_experts
    total += align256(max_jobs * sizeof(std::int32_t));                              // job_columns
    total += align256(sizeof(std::int32_t));                                         // job_count
    total += align256(tiles * kE * sizeof(std::int32_t));                            // histograms
    total += align256(slice * (kH / 2));                                             // token_codes
    total += align256(slice * (kH / 16));                                            // token_scales
    total += align256(slice * sizeof(float));                                        // token_inv_scales
    total += align256(assignments * (kI / 2));                                       // product_codes
    total += align256(assignments * kProductScaleStride);                            // product_scales
    total += align256(slice * kH * sizeof(float));                                   // routed_sum
    return total;
}

void launch(const SparseMoeGeometry& geometry, const Tensor& x, const Tensor& router_x,
            const PreparedSparseMoeWeights& weights, Tensor& destination, WorkspaceArena& workspace,
            cudaStream_t stream, const SparseMoeRoundHook* hook, SparseMoeEpilogue epilogue,
            const SparseMoeSharedJoin* shared_join) {
    if (!(geometry == kSparseMoeQwen36Geometry)) {
        throw std::invalid_argument("nvfp4_tma_prefill_moe: unsupported geometry");
    }
    const std::int32_t total_tokens = x.ne[1];
    if (total_tokens <= 0) { return; }
    if (weights.shared_output.data == nullptr) {
        throw std::logic_error("nvfp4_tma_prefill_moe: shared_output is required");
    }

    const auto* router       = static_cast<const __nv_bfloat16*>(weights.router_shared_gate.qdata);
    const bool hook_resolves = hook != nullptr && hook->resolve != nullptr;

    for (std::int32_t token0 = 0; token0 < total_tokens; token0 += kMaxSliceTokens) {
        const std::int32_t tokens      = std::min(kMaxSliceTokens, total_tokens - token0);
        const std::int32_t assignments = tokens * kK;
        const int columns              = select_columns(tokens);
        const int max_jobs             = kE + (assignments + 31) / 32;
        const int tiles                = (assignments + kHistChunk - 1) / kHistChunk;
        auto slice_scope               = workspace.scope();

        const Tensor x_slice  = x.slice(1, token0, tokens);
        const Tensor rx_slice = router_x.slice(1, token0, tokens);
        Tensor dst_slice      = destination.slice(1, token0, tokens);
        const auto* shared_out_slice =
            static_cast<const __nv_bfloat16*>(weights.shared_output.data) +
            static_cast<std::int64_t>(token0) * kH;

        Tensor scores_t       = workspace.alloc(DType::FP32, {kScoreStride, tokens});
        Tensor ids_t          = workspace.alloc(DType::I32, {kK, tokens});
        Tensor alpha_t        = workspace.alloc(DType::FP32, {kK, tokens});
        Tensor sscale_t       = workspace.alloc(DType::FP32, {tokens});
        Tensor counts_t       = workspace.alloc(DType::I32, {kE});
        Tensor offsets_t      = workspace.alloc(DType::I32, {kE + 1});
        Tensor cursors_t      = workspace.alloc(DType::I32, {kE});
        Tensor assign_t       = workspace.alloc(DType::I32, {assignments});
        Tensor packed_idx_t   = workspace.alloc(DType::I32, {assignments});
        Tensor job_experts_t  = workspace.alloc(DType::I32, {max_jobs});
        Tensor job_columns_t  = workspace.alloc(DType::I32, {max_jobs});
        Tensor job_count_t    = workspace.alloc(DType::I32, {1});
        Tensor hist_t         = workspace.alloc(DType::I32, {tiles * kE});
        DeviceSpan tok_codes_t  = workspace.alloc_bytes(static_cast<std::size_t>(tokens) * (kH / 2));
        DeviceSpan tok_scales_t = workspace.alloc_bytes(static_cast<std::size_t>(tokens) * (kH / 16));
        Tensor tok_inv_sc_t     = workspace.alloc(DType::FP32, {tokens});
        DeviceSpan prod_codes_t =
            workspace.alloc_bytes(static_cast<std::size_t>(assignments) * (kI / 2));
        DeviceSpan prod_scales_t =
            workspace.alloc_bytes(static_cast<std::size_t>(assignments) * kProductScaleStride);
        Tensor routed_sum_t   = workspace.alloc(DType::FP32, {kH, tokens});

        auto* scores       = static_cast<float*>(scores_t.data);
        auto* ids          = static_cast<int*>(ids_t.data);
        auto* alpha        = static_cast<float*>(alpha_t.data);
        auto* shared_scale = static_cast<float*>(sscale_t.data);
        auto* tok_codes    = static_cast<std::uint8_t*>(tok_codes_t.data);
        auto* tok_scales   = static_cast<std::uint8_t*>(tok_scales_t.data);
        auto* tok_inv_sc   = static_cast<float*>(tok_inv_sc_t.data);
        auto* prod_codes   = static_cast<std::uint8_t*>(prod_codes_t.data);
        auto* prod_scales  = static_cast<std::uint8_t*>(prod_scales_t.data);
        auto* routed_sum   = static_cast<float*>(routed_sum_t.data);
        const auto* x_ptr  = static_cast<const __nv_bfloat16*>(x_slice.data);
        const auto* rx_ptr = static_cast<const __nv_bfloat16*>(rx_slice.data);
        auto* out_ptr      = static_cast<__nv_bfloat16*>(dst_slice.data);

        Groups groups{
            static_cast<int*>(counts_t.data),      static_cast<int*>(offsets_t.data),
            static_cast<int*>(cursors_t.data),     static_cast<int*>(assign_t.data),
            static_cast<int*>(packed_idx_t.data),  static_cast<int*>(job_experts_t.data),
            static_cast<int*>(job_columns_t.data), static_cast<int*>(job_count_t.data),
        };

        // 1. Router MMA
        const dim3 router_grid((kRouterRows + 15) / 16, (tokens + 63) / 64);
        CUDA_CHECK(pdl::launch_dependent({router_grid, dim3(256), 0, stream},
                                         prefill_router_mma_kernel, rx_ptr, router, scores,
                                         tokens));

        // 2. Top-K Select (+ hook) + Grouping
        if (tokens <= 32 && !hook_resolves) {
            CUDA_CHECK(pdl::launch_dependent({dim3(1), dim3(kE), 0, stream},
                                             select_and_group_small_kernel<true>, scores, ids, alpha,
                                             shared_scale, groups, tokens, columns));
            if (hook != nullptr && hook->capture != nullptr) {
                hook->capture(hook->capture_context, ids_t, hook->capture_base + token0, tokens,
                              stream);
            }
        } else {
            CUDA_CHECK(pdl::launch_dependent({dim3((tokens + 7) / 8), dim3(256), 0, stream},
                                             select_multi_kernel, scores, ids, alpha, shared_scale,
                                             tokens));
            if (hook_resolves) {
                hook->resolve(hook->context, ids_t, alpha_t, x_slice, dst_slice, stream);
            }
            if (hook != nullptr && hook->capture != nullptr) {
                hook->capture(hook->capture_context, ids_t, hook->capture_base + token0, tokens,
                              stream);
            }
            if (tokens <= 32) {
                CUDA_CHECK(pdl::launch_dependent({dim3(1), dim3(kE), 0, stream},
                                                 select_and_group_small_kernel<false>, scores, ids,
                                                 alpha, shared_scale, groups, tokens, columns));
            } else {
                auto* histograms = static_cast<int*>(hist_t.data);
                CUDA_CHECK(pdl::launch_dependent({dim3(tiles), dim3(kE), 0, stream},
                                                 count_tiles_kernel, ids, histograms, assignments));
                CUDA_CHECK(pdl::launch_dependent({dim3(1), dim3(kE), 0, stream},
                                                 scan_routes_kernel, groups, histograms, tiles,
                                                 columns));
                CUDA_CHECK(pdl::launch_dependent({dim3((assignments + kE - 1) / kE), dim3(kE), 0,
                                                  stream},
                                                 pack_routes_kernel, ids, groups, tokens));
            }
        }

        // 3. 1x Dynamic BF16 -> NVFP4 Activation Quantization + Zero routed_sum
        CUDA_CHECK(pdl::launch_dependent({dim3(tokens), dim3(kH / 16), 0, stream},
                                         prepare_a4_input_kernel, x_ptr, tok_codes, tok_scales,
                                         tok_inv_sc, routed_sum, tokens));

        // 4. FC1 (TMA gather4 + SwiGLU + NVFP4 re-quant) & FC2 (TMA + coalesced scatter-add)
        const int jobs_upper = assignments / columns + std::min(kE, assignments);
        auto launch_pair     = [&]<class GateS, class DownS>() {
            constexpr auto gate_swz =
                GateS::step_k == 128 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_128B;
            constexpr auto down_swz =
                DownS::step_k == 128 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_128B;

            const std::uint64_t gu_weight_scale_rows =
                static_cast<std::uint64_t>(weights.routed_gate_up.n) * (kH / 16) / 16;
            const Maps gate_maps{
                encode_tma_2d<GateS>(tok_codes, kH / 2, static_cast<std::uint64_t>(tokens),
                                     GateS::code_bytes, 1u, gate_swz, CU_TENSOR_MAP_L2_PROMOTION_NONE),
                encode_tma_2d<GateS>(weights.routed_gate_up.qdata, kH / 2,
                                     static_cast<std::uint64_t>(weights.routed_gate_up.n),
                                     GateS::code_bytes, GateS::features, gate_swz,
                                     CU_TENSOR_MAP_L2_PROMOTION_L2_128B),
                CUtensorMap{},
                encode_tma_2d<GateS>(weights.routed_gate_up.scales, 16u, gu_weight_scale_rows, 16u,
                                     GateS::scale_box_rows, CU_TENSOR_MAP_SWIZZLE_NONE,
                                     CU_TENSOR_MAP_L2_PROMOTION_L2_128B),
            };
            launch_grouped_shape<GateS>(gate_maps, groups, weights, tok_scales, tok_inv_sc,
                                        prod_codes, prod_scales, alpha, routed_sum, jobs_upper,
                                        stream);

            const std::uint64_t dn_weight_scale_rows =
                static_cast<std::uint64_t>(weights.routed_down.n) * (kI / 16) / 16;
            constexpr auto dn_promo = DownS::persistent ? CU_TENSOR_MAP_L2_PROMOTION_NONE
                                                        : CU_TENSOR_MAP_L2_PROMOTION_L2_128B;
            const Maps down_maps{
                encode_tma_2d<DownS>(prod_codes, kI / 2, static_cast<std::uint64_t>(assignments),
                                     DownS::code_bytes, DownS::columns, down_swz,
                                     CU_TENSOR_MAP_L2_PROMOTION_NONE),
                encode_tma_2d<DownS>(weights.routed_down.qdata, kI / 2,
                                     static_cast<std::uint64_t>(weights.routed_down.n),
                                     DownS::code_bytes, DownS::features, down_swz, dn_promo),
                encode_tma_2d<DownS>(prod_scales, kProductScaleStride,
                                     static_cast<std::uint64_t>(assignments), 16u, DownS::columns,
                                     CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE),
                encode_tma_2d<DownS>(weights.routed_down.scales, 16u, dn_weight_scale_rows, 16u,
                                     DownS::scale_box_rows, CU_TENSOR_MAP_SWIZZLE_NONE, dn_promo),
            };
            launch_grouped_shape<DownS>(down_maps, groups, weights, tok_scales, tok_inv_sc,
                                        prod_codes, prod_scales, alpha, routed_sum, jobs_upper,
                                        stream);
        };

        if (columns == 160) {
            launch_pair.template operator()<Shape<true, 160, 64, 2, 2, 5, true, 256, false>,
                                          Shape<false, 160, 128, 2, 4, 2, true, 128, true, 16>>();
        } else if (columns == 128) {
            launch_pair.template operator()<Shape<true, 128, 64, 2, 2, 4, true, 256, false>,
                                          Shape<false, 128, 128, 2, 4, 2, true, 256, true, 16>>();
        } else if (columns == 64) {
            launch_pair.template operator()<Shape<true, 64, 64, 3, 2, 2, true, 128, false>,
                                          Shape<false, 64, 128, 2, 4, 2, true, 128, false>>();
        } else {
            launch_pair.template operator()<Shape<true, 32, 64, 2, 2, 1, false, 128, false>,
                                          Shape<false, 32, 128, 2, 4, 1, false, 128, false>>();
        }

        // 5. Join concurrent shared-expert stream & Combine FP32 routed sum + shared -> destination
        if (token0 == 0 && shared_join != nullptr) { shared_join->wait_on(stream); }
        const int total_vec8 = tokens * (kH / 8);
        const int comb_grid  = (total_vec8 + 255) / 256;
        if (epilogue == SparseMoeEpilogue::Overwrite) {
            CUDA_CHECK(pdl::launch_dependent(
                {dim3(comb_grid), dim3(256), 0, stream}, finish_combine_kernel<true, true>,
                routed_sum, shared_scale, shared_out_slice, out_ptr, total_vec8));
        } else {
            CUDA_CHECK(pdl::launch_dependent(
                {dim3(comb_grid), dim3(256), 0, stream}, finish_combine_kernel<false, true>,
                routed_sum, shared_scale, shared_out_slice, out_ptr, total_vec8));
        }
    }
}

} // namespace sinfer::ops::detail::nvfp4_tma_prefill_moe
