#pragma once

#include "core/pdl.cuh"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

namespace sinfer::ops::detail::hc_fp8 {

constexpr int kThreads     = 256;
constexpr int kFusedHC     = 4;
constexpr int kFusedSlots  = 64;

__device__ __forceinline__ float bf16_bits_to_f32(std::uint16_t bits) {
    return __bfloat162float(__ushort_as_bfloat16(bits));
}

__device__ __forceinline__ std::uint16_t f32_to_bf16_bits(float v) {
    const __nv_bfloat16 bf = __float2bfloat16_rn(v);
    return static_cast<std::uint16_t>(__bfloat16_as_ushort(bf));
}

__device__ __forceinline__ unsigned fp8_e4m3x2_to_bf16x2_bits(unsigned packed) {
    __nv_fp8x2_e4m3 fp8;
    fp8.__x                 = static_cast<std::uint16_t>(packed);
    const __half2 half_pair = static_cast<__half2>(fp8);
    const __nv_bfloat162 bf_pair =
        __halves2bfloat162(__nv_bfloat16(__low2half(half_pair)), __nv_bfloat16(__high2half(half_pair)));
    unsigned bits = 0;
    bits = static_cast<unsigned>(__bfloat16_as_ushort(bf_pair.x)) |
           (static_cast<unsigned>(__bfloat16_as_ushort(bf_pair.y)) << 16);
    return bits;
}

__device__ __forceinline__ unsigned ld_acquire_u32(const unsigned* p) {
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void cta_signal_u32(unsigned* ctr, int tid) {
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        asm volatile("red.release.gpu.global.add.u32 [%0], 1;" : : "l"(ctr) : "memory");
    }
}

__device__ __forceinline__ void cta_wait_u32(const unsigned* ctr, unsigned target, int tid) {
    if (tid == 0) {
        while (ld_acquire_u32(ctr) < target) {}
    }
    __syncthreads();
}

__device__ __forceinline__ uint2 hc_load_rp4(const __nv_bfloat16* res_ptr,
                                             const __nv_bfloat16* bo_ptr, const float* extra_ptr,
                                             float combine_w, bool do_combine) {
    const uint2 rv = *reinterpret_cast<const uint2*>(res_ptr);
    if (!do_combine) { return rv; }
    const uint2 bv = *reinterpret_cast<const uint2*>(bo_ptr);
    float4 ex{};
    if (extra_ptr != nullptr) { ex = *reinterpret_cast<const float4*>(extra_ptr); }
    const auto* rp  = reinterpret_cast<const __nv_bfloat162*>(&rv);
    const auto* bp  = reinterpret_cast<const __nv_bfloat162*>(&bv);
    const float2 r0 = __bfloat1622float2(rp[0]);
    const float2 r1 = __bfloat1622float2(rp[1]);
    const float2 b0 = __bfloat1622float2(bp[0]);
    const float2 b1 = __bfloat1622float2(bp[1]);
    const float e0  = extra_ptr != nullptr ? b0.x + ex.x : b0.x;
    const float e1  = extra_ptr != nullptr ? b0.y + ex.y : b0.y;
    const float e2  = extra_ptr != nullptr ? b1.x + ex.z : b1.x;
    const float e3  = extra_ptr != nullptr ? b1.y + ex.w : b1.y;
    uint2 out;
    auto* op = reinterpret_cast<__nv_bfloat162*>(&out);
    op[0]    = __floats2bfloat162_rn(r0.x + combine_w * e0, r0.y + combine_w * e1);
    op[1]    = __floats2bfloat162_rn(r1.x + combine_w * e2, r1.y + combine_w * e3);
    return out;
}

template <int kHcN, int kHcLR>
struct HcFp8Geo {
    static constexpr int N      = kHcN;
    static constexpr int HC     = 4;
    static constexpr int D      = kHcN * HC;
    static constexpr int LR     = kHcLR;
    static constexpr int CnHS   = 2 * HC;
    static constexpr int CnW    = kHcN / 2;
    static constexpr int CnRG   = 32;
    static constexpr int CnG    = kHcLR / CnRG;
    static constexpr int CnDown = CnG * CnHS;
    static constexpr int CnInj  = CnHS;
    static constexpr int MinNu  = kHcN / 32;
    static constexpr int MaxNu  = kHcN / 16;
};

struct alignas(256) HcFp8Ctr {
    unsigned v;
    unsigned pad[63];
};
struct HcFp8Sync {
    HcFp8Ctr q;
    HcFp8Ctr norm;
    HcFp8Ctr down;
    HcFp8Ctr exit;
};
static_assert(sizeof(HcFp8Sync) == 1024);

struct HcFp8FusedParams {
    const __nv_bfloat16* residual;
    __nv_bfloat16* residual_out;
    const __nv_bfloat16* __restrict__ combine_block_output;
    const float* __restrict__ combine_extra;
    const float* __restrict__ combine_inject;
    const float* __restrict__ gamma;
    const std::uint8_t* __restrict__ down_codes;
    const std::uint16_t* __restrict__ down_scales;
    const std::uint8_t* __restrict__ up_codes;
    const std::uint16_t* __restrict__ up_scales;
    const __nv_bfloat16* __restrict__ inject_weight;
    float* __restrict__ cnp;
    float* __restrict__ cnp_inj;
    float* __restrict__ inv;
    __nv_bfloat16* __restrict__ mixed;
    float* __restrict__ inject_out;
    HcFp8Sync* __restrict__ sync;
    float eps;
    int tokens;
    int nb;
    int norm_items;
    int nu;
};

template <int kHcN, int kHcLR, int kMaxT>
union HcFp8FusedSmem {
    using G                        = HcFp8Geo<kHcN, kHcLR>;
    static_assert(kMaxT == 4 || kMaxT == 8 || kMaxT == 16);
    static constexpr int kXStride  = G::CnW + 8;
    static constexpr int kLoStride = G::LR + 8;
    struct {
        float ssp[8];
    } norm;
    struct {
        alignas(16) std::uint8_t codes[G::CnRG * G::CnW];
        alignas(16) std::uint16_t scales[G::CnRG];
        alignas(16) __nv_bfloat16 x_bf16[kMaxT * kXStride];
    } down;
    struct {
        alignas(16) __nv_bfloat16 w[G::HC * G::CnW];
        alignas(16) float x_f32[kMaxT * G::CnW];
        float inj_half[G::HC][2][kMaxT];
    } inj;
    struct {
        float red[2][4][16][kMaxT + 1];
    } red;
    struct {
        alignas(16) std::uint8_t codes[G::HC * 32 * G::LR];
        alignas(16) std::uint16_t scales[G::HC * 32];
        alignas(16) float gamma[G::HC][32];
        alignas(16) __nv_bfloat16 rp[kMaxT * G::HC * 32];
        alignas(16) float px[kMaxT * G::HC * 32];
        float rs[kMaxT][G::HC];
        alignas(16) __nv_bfloat16 lo[kMaxT * kLoStride];
        alignas(16) __nv_bfloat16 logits[G::HC][kMaxT][32];
        alignas(16) __nv_bfloat16 mixed[kMaxT * 32];
    } up;
};

template <int kHcN>
__device__ __forceinline__ void hc_up_slice(int u, int nu, int& c0, int& nc) {
    constexpr int kChunks8 = kHcN / 8;
    c0                     = (u * kChunks8 / nu) * 8;
    const int c1           = ((u + 1) * kChunks8 / nu) * 8;
    nc                     = c1 - c0;
}

template <int kHcN, int kHcLR, int kMaxT>
__device__ __forceinline__ void hc_issue_down_weights(const HcFp8FusedParams& p, int d, int tid,
                                                      HcFp8FusedSmem<kHcN, kHcLR, kMaxT>& sh) {
    using G                   = HcFp8Geo<kHcN, kHcLR>;
    const int g               = d >> 3;
    const int hs              = d & 7;
    const int row0            = g * G::CnRG;
    const int col0            = hs * G::CnW;
    constexpr int kDownChunks = G::CnW / 16;
    constexpr int kTotal      = G::CnRG * kDownChunks;
    static_assert((kDownChunks % 8) == 0);
    for (int item = tid; item < kTotal; item += kThreads) {
        const int r     = item / kDownChunks;
        const int chunk = item - r * kDownChunks;
        const int dst_c = chunk ^ (r & 7);
        cp_async<16, Cache::cg>(&sh.down.codes[r * G::CnW + dst_c * 16],
                                p.down_codes + static_cast<std::int64_t>(row0 + r) * G::D + col0 +
                                    chunk * 16);
    }
    if (tid < G::CnRG) { sh.down.scales[tid] = __ldg(p.down_scales + row0 + tid); }
}

template <int kHcN, int kHcLR, int kMaxT>
__device__ __forceinline__ void hc_issue_inj_weights(const HcFp8FusedParams& p, int hs, int tid,
                                                     HcFp8FusedSmem<kHcN, kHcLR, kMaxT>& sh) {
    using G                    = HcFp8Geo<kHcN, kHcLR>;
    const int col0             = hs * G::CnW;
    constexpr int kInjChunks   = G::CnW / 8;
    constexpr int kTotalChunks = G::HC * kInjChunks;
    for (int item = tid; item < kTotalChunks; item += kThreads) {
        const int row   = item / kInjChunks;
        const int chunk = item - row * kInjChunks;
        cp_async<16, Cache::cg>(&sh.inj.w[row * G::CnW + chunk * 8],
                                p.inject_weight + static_cast<std::int64_t>(row) * G::D + col0 +
                                    chunk * 8);
    }
}

template <int kHcN, int kHcLR, int kMaxT>
__device__ __forceinline__ void hc_issue_up_weights(const HcFp8FusedParams& p, int u, int nu, int tid,
                                                    HcFp8FusedSmem<kHcN, kHcLR, kMaxT>& sh) {
    using G = HcFp8Geo<kHcN, kHcLR>;
    int c0 = 0, nc = 0;
    hc_up_slice<kHcN>(u, nu, c0, nc);
    constexpr int kUpChunks = G::LR / 16;
    constexpr int kXorMask  = (kUpChunks % 8 == 0) ? 7 : 3;
    const int total_chunks  = G::HC * nc * kUpChunks;
    for (int item = tid; item < total_chunks; item += kThreads) {
        const int r     = item / kUpChunks;
        const int chunk = item - r * kUpChunks;
        const int s     = r / nc;
        const int dd    = r - s * nc;
        const int dst_c = chunk ^ (dd & kXorMask);
        cp_async<16, Cache::cg>(&sh.up.codes[r * G::LR + dst_c * 16],
                                p.up_codes + static_cast<std::int64_t>(s * G::N + c0 + dd) * G::LR +
                                    chunk * 16);
    }
    if (tid < G::HC * nc) {
        const int s       = tid / nc;
        const int dd      = tid - s * nc;
        sh.up.scales[tid] = __ldg(p.up_scales + static_cast<std::int64_t>(s) * G::N + c0 + dd);
        sh.up.gamma[s][dd] = __ldg(p.gamma + static_cast<std::int64_t>(s) * G::N + c0 + dd);
    }
}

template <int kHcN, bool kCombine>
__device__ __forceinline__ void hc_run_norm_item(const HcFp8FusedParams& p, int item, int tid,
                                                 int warp, int lane, float* ssp) {
    constexpr int kD  = kHcN * kFusedHC;
    constexpr int kV4 = kHcN / 4;
    const int t       = item >> 2;
    const int c       = item & 3;
    const float cw    = kCombine ? p.combine_inject[t * kFusedHC + c] : 0.0F;
    float sum_sq      = 0.0F;
    for (int idx = tid; idx < kV4; idx += kThreads) {
        const int d_in_stream = idx * 4;
        const int col_in_res  = c * kHcN + d_in_stream;
        const __nv_bfloat16* res_t = p.residual + static_cast<std::int64_t>(t) * kD + col_in_res;
        const __nv_bfloat16* bo_t =
            kCombine ? (p.combine_block_output + static_cast<std::int64_t>(t) * kHcN + d_in_stream)
                     : nullptr;
        const float* ex_t = (kCombine && p.combine_extra != nullptr)
                                ? (p.combine_extra + static_cast<std::int64_t>(t) * kHcN + d_in_stream)
                                : nullptr;
        const uint2 rp    = hc_load_rp4(res_t, bo_t, ex_t, cw, kCombine);
        const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&rp);
        const float2 f0   = __bfloat1622float2(pairs[0]);
        const float2 f1   = __bfloat1622float2(pairs[1]);
        sum_sq            = fmaf(f0.x, f0.x, sum_sq);
        sum_sq            = fmaf(f0.y, f0.y, sum_sq);
        sum_sq            = fmaf(f1.x, f1.x, sum_sq);
        sum_sq            = fmaf(f1.y, f1.y, sum_sq);
    }
    sum_sq = warp_sum(sum_sq);
    if (lane == 0) { ssp[warp] = sum_sq; }
    __syncthreads();
    if (tid == 0) {
        float total = 0.0F;
#pragma unroll
        for (int w = 0; w < 8; ++w) { total += ssp[w]; }
        p.inv[t * kFusedHC + c] = rsqrtf(total / static_cast<float>(kHcN) + p.eps);
    }
}

template <int kHcN, int kHcLR, int kMaxT, bool kCombine, bool kAsFloat>
__device__ __forceinline__ void hc_compute_cn_x(
    const HcFp8FusedParams& p, int hs, int tid,
    typename std::conditional_t<kAsFloat, float, __nv_bfloat16>* x_dst) {
    using G                = HcFp8Geo<kHcN, kHcLR>;
    constexpr int kXStride = kAsFloat ? G::CnW : HcFp8FusedSmem<kHcN, kHcLR, kMaxT>::kXStride;
    constexpr int kCnVec4  = G::CnW / 4;
    const int c            = hs >> 1;
    for (int idx = tid; idx < kCnVec4; idx += kThreads) {
        const int d_in_stream = (hs & 1) * G::CnW + idx * 4;
        const int col_in_res  = c * G::N + d_in_stream;
        const float4 g4 = *reinterpret_cast<const float4*>(p.gamma + col_in_res);
        for (int t = 0; t < p.tokens; ++t) {
            const float inv = p.inv[t * G::HC + c];
            const float cw  = kCombine ? p.combine_inject[t * G::HC + c] : 0.0F;
            const __nv_bfloat16* res_t = p.residual + static_cast<std::int64_t>(t) * G::D + col_in_res;
            const __nv_bfloat16* bo_t =
                kCombine ? (p.combine_block_output + static_cast<std::int64_t>(t) * G::N + d_in_stream)
                         : nullptr;
            const float* ex_t = (kCombine && p.combine_extra != nullptr)
                                    ? (p.combine_extra + static_cast<std::int64_t>(t) * G::N + d_in_stream)
                                    : nullptr;
            const uint2 rp    = hc_load_rp4(res_t, bo_t, ex_t, cw, kCombine);
            const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&rp);
            const float2 f0   = __bfloat1622float2(pairs[0]);
            const float2 f1   = __bfloat1622float2(pairs[1]);
            const float x0    = f0.x * inv * g4.x;
            const float x1    = f0.y * inv * g4.y;
            const float x2    = f1.x * inv * g4.z;
            const float x3    = f1.y * inv * g4.w;
            if constexpr (kAsFloat) {
                *reinterpret_cast<float4*>(x_dst + t * kXStride + idx * 4) =
                    make_float4(x0, x1, x2, x3);
            } else {
                uint2 x_out;
                auto* op = reinterpret_cast<__nv_bfloat162*>(&x_out);
                op[0]    = __floats2bfloat162_rn(x0, x1);
                op[1]    = __floats2bfloat162_rn(x2, x3);
                *reinterpret_cast<uint2*>(x_dst + t * kXStride + idx * 4) = x_out;
            }
        }
    }
}

template <int kHcN, int kHcLR, int kMaxT, bool kCombine>
__device__ __forceinline__ void hc_run_down_item(const HcFp8FusedParams& p, int d, int tid, int warp,
                                                 int lane, HcFp8Sync* sy,
                                                 HcFp8FusedSmem<kHcN, kHcLR, kMaxT>& sh) {
    using G              = HcFp8Geo<kHcN, kHcLR>;
    constexpr int kTB    = (kMaxT + 7) / 8;
    constexpr int kSteps = G::CnW / 4; // 4 K-warps across CnW
    const int g          = d >> 3;
    const int hs         = d & 7;
    const int row0       = g * G::CnRG;
    cta_wait_u32(&sy->norm.v, static_cast<unsigned>(p.norm_items), tid);
    hc_compute_cn_x<kHcN, kHcLR, kMaxT, kCombine, false>(p, hs, tid, sh.down.x_bf16);
    cp_wait<0>();
    __syncthreads();

    const int gid    = lane >> 2;
    const int lid    = lane & 3;
    const int warp_m = warp >> 2;
    const int warp_k = warp & 3;
    const int r0     = warp_m * 16 + gid;
    const int r1     = r0 + 8;
    const int col2   = lid * 2;
    const int k_base = warp_k * kSteps;
    float acc[kTB][4] = {};
#pragma unroll
    for (int kk = 0; kk < kSteps; kk += 16) {
        const int chunk   = (k_base + kk) >> 4;
        const int off0    = (chunk ^ (r0 & 7)) * 16 + col2;
        const int off1    = (chunk ^ (r1 & 7)) * 16 + col2;
        const unsigned a0 = fp8_e4m3x2_to_bf16x2_bits(
            *reinterpret_cast<const std::uint16_t*>(&sh.down.codes[r0 * G::CnW + off0]));
        const unsigned a1 = fp8_e4m3x2_to_bf16x2_bits(
            *reinterpret_cast<const std::uint16_t*>(&sh.down.codes[r1 * G::CnW + off1]));
        const unsigned a2 = fp8_e4m3x2_to_bf16x2_bits(
            *reinterpret_cast<const std::uint16_t*>(&sh.down.codes[r0 * G::CnW + off0 + 8]));
        const unsigned a3 = fp8_e4m3x2_to_bf16x2_bits(
            *reinterpret_cast<const std::uint16_t*>(&sh.down.codes[r1 * G::CnW + off1 + 8]));
#pragma unroll
        for (int tb = 0; tb < kTB; ++tb) {
            const int raw_t = tb * 8 + (lane & 7);
            const int t_b   = raw_t < p.tokens ? raw_t : 0;
            unsigned b0, b1;
            ldmatrix_x2(
                b0, b1,
                smem_addr(&sh.down.x_bf16[t_b * HcFp8FusedSmem<kHcN, kHcLR, kMaxT>::kXStride +
                                          k_base + kk + ((lane >> 3) & 1) * 8]));
            mma_bf16(acc[tb][0], acc[tb][1], acc[tb][2], acc[tb][3], a0, a1, a2, a3, b0, b1);
        }
    }
    __syncthreads();
#pragma unroll
    for (int tb = 0; tb < kTB; ++tb) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int tl = tb * 8 + 2 * lid + (e & 1);
            if (tl < p.tokens) {
                sh.red.red[warp_m][warp_k][gid + 8 * (e >> 1)][tl] = acc[tb][e];
            }
        }
    }
    __syncthreads();
    const int total_out = p.tokens * G::CnRG;
    for (int idx = tid; idx < total_out; idx += kThreads) {
        const int t   = idx >> 5;
        const int r   = idx & 31;
        const int wm  = r >> 4;
        const int rl  = r & 15;
        const float s = sh.red.red[wm][0][rl][t] + sh.red.red[wm][1][rl][t] +
                        sh.red.red[wm][2][rl][t] + sh.red.red[wm][3][rl][t];
        p.cnp[(t * G::CnHS + hs) * G::LR + row0 + r] = s * bf16_bits_to_f32(sh.down.scales[r]);
    }
}

template <int kHcN, int kHcLR, int kMaxT, bool kCombine>
__device__ __forceinline__ void hc_run_inj_item(const HcFp8FusedParams& p, int hs, int tid, int warp,
                                                int lane, HcFp8Sync* sy,
                                                HcFp8FusedSmem<kHcN, kHcLR, kMaxT>& sh) {
    using G = HcFp8Geo<kHcN, kHcLR>;
    cta_wait_u32(&sy->norm.v, static_cast<unsigned>(p.norm_items), tid);
    hc_compute_cn_x<kHcN, kHcLR, kMaxT, kCombine, true>(p, hs, tid, sh.inj.x_f32);
    cp_wait<0>();
    __syncthreads();
    const int row        = warp >> 1;
    const int khalf      = warp & 1;
    constexpr int kHalfW = G::CnW / 2;
    constexpr int kIters = kHalfW / 128;
    const int k_off      = khalf * kHalfW;
    float acc[kMaxT]     = {};
#pragma unroll
    for (int iter = 0; iter < kIters; ++iter) {
        const int d     = k_off + iter * 128 + lane * 4;
        const uint2 wv  = *reinterpret_cast<const uint2*>(&sh.inj.w[row * G::CnW + d]);
        const auto* wp  = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const float2 w0 = __bfloat1622float2(wp[0]);
        const float2 w1 = __bfloat1622float2(wp[1]);
#pragma unroll
        for (int t = 0; t < kMaxT; ++t) {
            if (t < p.tokens) {
                const float4 xv = *reinterpret_cast<const float4*>(&sh.inj.x_f32[t * G::CnW + d]);
                acc[t]          = fmaf(w0.x, xv.x, acc[t]);
                acc[t]          = fmaf(w0.y, xv.y, acc[t]);
                acc[t]          = fmaf(w1.x, xv.z, acc[t]);
                acc[t]          = fmaf(w1.y, xv.w, acc[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < kMaxT; ++t) {
        if (t < p.tokens) {
            acc[t] = warp_sum(acc[t]);
            if (lane == 0) { sh.inj.inj_half[row][khalf][t] = acc[t]; }
        }
    }
    __syncthreads();
    const int inj_cnt = p.tokens * G::HC;
    for (int idx = tid; idx < inj_cnt; idx += kThreads) {
        const int t = idx >> 2;
        const int r = idx & 3;
        p.cnp_inj[(t * G::CnHS + hs) * G::HC + r] =
            sh.inj.inj_half[r][0][t] + sh.inj.inj_half[r][1][t];
    }
}

template <int kHcN, int kHcLR, int kMaxT, bool kCombine, bool kInject>
__device__ __forceinline__ void hc_run_up_item(const HcFp8FusedParams& p, int u, int nu, int tid,
                                               int warp, int lane, HcFp8Sync* sy,
                                               HcFp8FusedSmem<kHcN, kHcLR, kMaxT>& sh) {
    using G = HcFp8Geo<kHcN, kHcLR>;
    int c0 = 0, nc = 0;
    hc_up_slice<kHcN>(u, nu, c0, nc);
    __syncthreads();

    const int n4      = nc >> 2;
    const int pre_cnt = p.tokens * G::HC * n4;
    for (int idx = tid; idx < pre_cnt; idx += kThreads) {
        const int t    = idx / (G::HC * n4);
        const int rem  = idx - t * G::HC * n4;
        const int s    = rem / n4;
        const int d4   = rem - s * n4;
        const int dd   = d4 * 4;
        const float cw = kCombine ? p.combine_inject[t * G::HC + s] : 0.0F;
        const __nv_bfloat16* res_t =
            p.residual + static_cast<std::int64_t>(t) * G::D + static_cast<std::int64_t>(s) * G::N +
            c0 + dd;
        const __nv_bfloat16* bo_t =
            kCombine ? (p.combine_block_output + static_cast<std::int64_t>(t) * G::N + c0 + dd)
                     : nullptr;
        const float* ex_t =
            (kCombine && p.combine_extra != nullptr)
                ? (p.combine_extra + static_cast<std::int64_t>(t) * G::N + c0 + dd)
                : nullptr;
        const uint2 rp = hc_load_rp4(res_t, bo_t, ex_t, cw, kCombine);
        if constexpr (kCombine) {
            *reinterpret_cast<uint2*>(&sh.up.rp[(t * G::HC + s) * 32 + dd]) = rp;
        }
        const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&rp);
        const float2 f0   = __bfloat1622float2(pairs[0]);
        const float2 f1   = __bfloat1622float2(pairs[1]);
        const float4 g4   = *reinterpret_cast<const float4*>(&sh.up.gamma[s][dd]);
        *reinterpret_cast<float4*>(&sh.up.px[(t * G::HC + s) * 32 + dd]) =
            make_float4(f0.x * g4.x, f0.y * g4.y, f1.x * g4.z, f1.y * g4.w);
    }

    constexpr unsigned kTargetDown = kInject ? (G::CnDown + G::CnInj) : G::CnDown;
    cta_wait_u32(&sy->down.v, kTargetDown, tid);

    if constexpr (kCombine) {
        const int n8    = nc >> 3;
        const int r_cnt = p.tokens * G::HC * n8;
        for (int idx = tid; idx < r_cnt; idx += kThreads) {
            const int t   = idx / (G::HC * n8);
            const int rem = idx - t * G::HC * n8;
            const int s   = rem / n8;
            const int d8  = rem - s * n8;
            const int dd  = d8 * 8;
            *reinterpret_cast<uint4*>(p.residual_out + static_cast<std::int64_t>(t) * G::D +
                                      static_cast<std::int64_t>(s) * G::N + c0 + dd) =
                *reinterpret_cast<const uint4*>(&sh.up.rp[(t * G::HC + s) * 32 + dd]);
        }
    }

    if (tid < p.tokens * G::HC) {
        const int t    = tid >> 2;
        const int s    = tid & 3;
        sh.up.rs[t][s] = __ldcg(&p.inv[t * G::HC + s]);
    }
    for (int r = tid; r < G::LR; r += kThreads) {
        float dot_acc[kMaxT];
#pragma unroll
        for (int t = 0; t < kMaxT; ++t) {
            if (t < p.tokens) {
                const float* base = p.cnp + (t * G::CnHS) * G::LR + r;
                float sum         = 0.0F;
#pragma unroll
                for (int s = 0; s < G::HC; ++s) {
                    sum += __ldcg(base + (2 * s) * G::LR) + __ldcg(base + (2 * s + 1) * G::LR);
                }
                dot_acc[t] = sum;
            }
        }
#pragma unroll
        for (int t = 0; t < kMaxT; ++t) {
            if (t < p.tokens) {
                const float rounded = __bfloat162float(__float2bfloat16_rn(dot_acc[t]));
                sh.up.lo[t * HcFp8FusedSmem<kHcN, kHcLR, kMaxT>::kLoStride + r] =
                    __float2bfloat16_rn(silu(rounded * 0.25F));
            }
        }
    }
    if constexpr (kInject) {
        if (u == 0 && tid < p.tokens * G::HC) {
            const int t        = tid >> 2;
            const int row      = tid & 3;
            float dot          = 0.0F;
            const float* ibase = p.cnp_inj + (t * G::CnHS) * G::HC + row;
#pragma unroll
            for (int s = 0; s < G::HC; ++s) {
                dot += __ldcg(ibase + (2 * s) * G::HC) + __ldcg(ibase + (2 * s + 1) * G::HC);
            }
            p.inject_out[t * G::HC + row] = 2.0F * sigmoid(dot * 0.25F);
        }
    }
    cp_wait<0>();
    __syncthreads();

    constexpr int kUpChunks = G::LR / 16;
    constexpr int kXorMask  = (kUpChunks % 8 == 0) ? 7 : 3;
    constexpr int kTB       = (kMaxT + 7) / 8;
    const int gid           = lane >> 2;
    const int lid           = lane & 3;
    const int s             = warp >> 1;
    const int m             = warp & 1;
    const int dd_base       = 16 * m;
    if (dd_base < nc) {
        const int r0     = dd_base + gid;
        const int r1     = r0 + 8;
        const int d0_loc = r0 < nc ? r0 : 0;
        const int d1_loc = r1 < nc ? r1 : 0;
        const int row0_i = s * nc + d0_loc;
        const int row1_i = s * nc + d1_loc;
        const int col2   = lid * 2;
        const float sc0  = bf16_bits_to_f32(sh.up.scales[row0_i]);
        const float sc1  = bf16_bits_to_f32(sh.up.scales[row1_i]);
        float acc[kTB][4] = {};
#pragma unroll
        for (int k32 = 0; k32 < G::LR; k32 += 32) {
#pragma unroll
            for (int kk = 0; kk < 32; kk += 16) {
                const int chunk   = (k32 + kk) >> 4;
                const int off0    = (chunk ^ (d0_loc & kXorMask)) * 16 + col2;
                const int off1    = (chunk ^ (d1_loc & kXorMask)) * 16 + col2;
                const unsigned a0 = fp8_e4m3x2_to_bf16x2_bits(
                    *reinterpret_cast<const std::uint16_t*>(&sh.up.codes[row0_i * G::LR + off0]));
                const unsigned a1 = fp8_e4m3x2_to_bf16x2_bits(
                    *reinterpret_cast<const std::uint16_t*>(&sh.up.codes[row1_i * G::LR + off1]));
                const unsigned a2 = fp8_e4m3x2_to_bf16x2_bits(*reinterpret_cast<const std::uint16_t*>(
                    &sh.up.codes[row0_i * G::LR + off0 + 8]));
                const unsigned a3 = fp8_e4m3x2_to_bf16x2_bits(*reinterpret_cast<const std::uint16_t*>(
                    &sh.up.codes[row1_i * G::LR + off1 + 8]));
#pragma unroll
                for (int tb = 0; tb < kTB; ++tb) {
                    const int raw_t = tb * 8 + (lane & 7);
                    const int t_b   = raw_t < p.tokens ? raw_t : 0;
                    unsigned b0, b1;
                    ldmatrix_x2(
                        b0, b1,
                        smem_addr(&sh.up.lo[t_b * HcFp8FusedSmem<kHcN, kHcLR, kMaxT>::kLoStride +
                                            k32 + kk + ((lane >> 3) & 1) * 8]));
                    mma_bf16(acc[tb][0], acc[tb][1], acc[tb][2], acc[tb][3], a0, a1, a2, a3, b0,
                             b1);
                }
            }
        }
#pragma unroll
        for (int tb = 0; tb < kTB; ++tb) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int dd    = dd_base + gid + 8 * (e >> 1);
                const int t     = tb * 8 + 2 * lid + (e & 1);
                const float sc  = e < 2 ? sc0 : sc1;
                if (dd < nc && t < p.tokens) {
                    sh.up.logits[s][t][dd] = __float2bfloat16_rn(acc[tb][e] * sc);
                }
            }
        }
    }
    __syncthreads();
    const int ep_cnt = p.tokens * nc;
    for (int idx = tid; idx < ep_cnt; idx += kThreads) {
        const int t  = idx / nc;
        const int dd = idx - t * nc;
        float sum    = 0.0F;
#pragma unroll
        for (int st = 0; st < G::HC; ++st) {
            const float logit = __bfloat162float(sh.up.logits[st][t][dd]);
            const float n_val = sh.up.px[(t * G::HC + st) * 32 + dd] * sh.up.rs[t][st];
            sum               = fmaf(sigmoid(logit), n_val, sum);
        }
        sh.up.mixed[t * 32 + dd] = __float2bfloat16_rn(sum * 0.25F);
    }
    __syncthreads();
    const int n8    = nc >> 3;
    const int w_cnt = p.tokens * n8;
    for (int idx = tid; idx < w_cnt; idx += kThreads) {
        const int t  = idx / n8;
        const int d8 = idx - t * n8;
        *reinterpret_cast<uint4*>(p.mixed + static_cast<std::int64_t>(t) * G::N + c0 + d8 * 8) =
            *reinterpret_cast<const uint4*>(&sh.up.mixed[t * 32 + d8 * 8]);
    }
}

template <int kHcN, int kHcLR, int kMaxT, bool kCombine, bool kInject>
__global__ void __launch_bounds__(kThreads, 1) fp8_hc_fused_kernel(
    const __grid_constant__ HcFp8FusedParams p) {
    using G = HcFp8Geo<kHcN, kHcLR>;
    extern __shared__ __align__(16) unsigned char raw_smem[];
    __shared__ int s_item;
    auto& sh              = *reinterpret_cast<HcFp8FusedSmem<kHcN, kHcLR, kMaxT>*>(raw_smem);
    const int tid         = static_cast<int>(threadIdx.x);
    const int lane        = tid & 31;
    const int warp        = tid >> 5;
    const int nb          = p.nb;
    HcFp8Sync* const sy   = p.sync;
    constexpr int kCnND   = kInject ? (G::CnDown + G::CnInj) : G::CnDown;
    const int norm_items  = p.norm_items;
    const int down_end    = norm_items + G::CnDown;
    const int cnd_end     = norm_items + kCnND;
    const int end_item    = cnd_end + p.nu;

    if (tid == 0) { s_item = static_cast<int>(atomicAdd(&sy->q.v, 1u)); }
    __syncthreads();
    int item    = s_item;
    bool staged = false;
    if (item >= norm_items && item < end_item) {
        if (item < down_end) {
            hc_issue_down_weights<kHcN, kHcLR, kMaxT>(p, item - norm_items, tid, sh);
        } else if (kInject && item < cnd_end) {
            hc_issue_inj_weights<kHcN, kHcLR, kMaxT>(p, item - down_end, tid, sh);
        } else {
            hc_issue_up_weights<kHcN, kHcLR, kMaxT>(p, item - cnd_end, p.nu, tid, sh);
        }
        cp_commit();
        staged = true;
    }
    pdl::wait_for_dependencies();

    while (item < end_item) {
        if (item < norm_items) {
            hc_run_norm_item<kHcN, kCombine>(p, item, tid, warp, lane, sh.norm.ssp);
            cta_signal_u32(&sy->norm.v, tid);
        } else if (item < down_end) {
            if (!staged) {
                hc_issue_down_weights<kHcN, kHcLR, kMaxT>(p, item - norm_items, tid, sh);
                cp_commit();
            }
            hc_run_down_item<kHcN, kHcLR, kMaxT, kCombine>(p, item - norm_items, tid, warp, lane, sy,
                                                           sh);
            cta_signal_u32(&sy->down.v, tid);
        } else if (kInject && item < cnd_end) {
            if (!staged) {
                hc_issue_inj_weights<kHcN, kHcLR, kMaxT>(p, item - down_end, tid, sh);
                cp_commit();
            }
            hc_run_inj_item<kHcN, kHcLR, kMaxT, kCombine>(p, item - down_end, tid, warp, lane, sy,
                                                          sh);
            cta_signal_u32(&sy->down.v, tid);
        } else {
            if (!staged) {
                hc_issue_up_weights<kHcN, kHcLR, kMaxT>(p, item - cnd_end, p.nu, tid, sh);
                cp_commit();
            }
            hc_run_up_item<kHcN, kHcLR, kMaxT, kCombine, kInject>(p, item - cnd_end, p.nu, tid,
                                                                  warp, lane, sy, sh);
        }
        staged = false;
        __syncthreads();
        if (tid == 0) {
            const unsigned q_cur = *reinterpret_cast<const volatile unsigned*>(&sy->q.v);
            s_item = (q_cur >= static_cast<unsigned>(end_item))
                         ? end_item
                         : static_cast<int>(atomicAdd(&sy->q.v, 1u));
        }
        __syncthreads();
        item = s_item;
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        if (atomicAdd(&sy->exit.v, 1u) == static_cast<unsigned>(nb - 1)) {
            sy->q.v    = 0u;
            sy->norm.v = 0u;
            sy->down.v = 0u;
            sy->exit.v = 0u;
            __threadfence();
        }
    }
    __syncthreads();
    pdl::trigger_dependents();
}

// --- T > 16 A8 FP8 Tensor Core pipeline (streams=4, hidden=2048, low_rank=256) ------------------

constexpr int kA8Width       = 2048;
constexpr int kA8Streams     = 4;
constexpr int kA8Total       = kA8Width * kA8Streams; // 8192
constexpr int kA8Rank        = 256;
constexpr int kA8Parts       = 16; // 4 parts per stream -> 512 elements per part
constexpr int kA8LocalParts  = 4;
constexpr int kA8WarpsPerPart = 2;

__device__ __forceinline__ int a8_swizzle_128(int row, int logical_byte) {
    const int logical_seg  = logical_byte >> 4;
    const int phys_seg     = logical_seg ^ (row & 7);
    return phys_seg * 16 + (logical_byte & 15);
}

template <bool kCombine, bool kInject>
__global__ __launch_bounds__(256) void hc_fp8_combine_encode_kernel(
    const __nv_bfloat16* residual, __nv_bfloat16* residual_out,
    const __nv_bfloat16* __restrict__ combine_bo, const float* __restrict__ combine_extra,
    const float* __restrict__ combine_inject, const float* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ inject_weight, float eps, std::int32_t tokens,
    __nv_bfloat16* __restrict__ normalized, std::uint8_t* __restrict__ down_codes,
    float* __restrict__ seg_scales, float* __restrict__ inj_partials) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int t    = static_cast<int>(blockIdx.x) >> 2;
    const int s    = static_cast<int>(blockIdx.x) & 3;
    const int row  = t * kA8Streams + s;
    const int d    = tid * 8;

    const float4 g0 = __ldg(reinterpret_cast<const float4*>(gamma + s * kA8Width + d));
    const float4 g1 = __ldg(reinterpret_cast<const float4*>(gamma + s * kA8Width + d + 4));

    if (tid == 0) { pdl::trigger_dependents(); }
    pdl::wait_for_dependencies();

    const uint4 rv   = *reinterpret_cast<const uint4*>(residual + static_cast<std::int64_t>(row) * kA8Width + d);
    const auto* rp   = reinterpret_cast<const __nv_bfloat162*>(&rv);
    float v[8];
    if constexpr (kCombine) {
        const float cw  = combine_inject[row];
        const uint4 bv  = *reinterpret_cast<const uint4*>(combine_bo + static_cast<std::int64_t>(t) * kA8Width + d);
        const auto* bp  = reinterpret_cast<const __nv_bfloat162*>(&bv);
        float4 ex0{}, ex1{};
        if (combine_extra != nullptr) {
            ex0 = *reinterpret_cast<const float4*>(combine_extra + static_cast<std::int64_t>(t) * kA8Width + d);
            ex1 = *reinterpret_cast<const float4*>(combine_extra + static_cast<std::int64_t>(t) * kA8Width + d + 4);
        }
        const float ex[8] = {ex0.x, ex0.y, ex0.z, ex0.w, ex1.x, ex1.y, ex1.z, ex1.w};
        uint4 out_r;
        auto* op = reinterpret_cast<__nv_bfloat162*>(&out_r);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 r_f = __bfloat1622float2(rp[p]);
            const float2 b_f = __bfloat1622float2(bp[p]);
            const float b0   = combine_extra != nullptr ? b_f.x + ex[2 * p] : b_f.x;
            const float b1   = combine_extra != nullptr ? b_f.y + ex[2 * p + 1] : b_f.y;
            op[p]            = __floats2bfloat162_rn(fmaf(cw, b0, r_f.x), fmaf(cw, b1, r_f.y));
            const float2 rf  = __bfloat1622float2(op[p]);
            v[2 * p]         = rf.x;
            v[2 * p + 1]     = rf.y;
        }
        *reinterpret_cast<uint4*>(residual_out + static_cast<std::int64_t>(row) * kA8Width + d) = out_r;
    } else {
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 r_f = __bfloat1622float2(rp[p]);
            v[2 * p]         = r_f.x;
            v[2 * p + 1]     = r_f.y;
        }
    }

    float sum_sq = 0.0F;
#pragma unroll
    for (int i = 0; i < 8; ++i) { sum_sq = fmaf(v[i], v[i], sum_sq); }

    __shared__ float warp_sums[8];
    __shared__ float s_inv;
    __shared__ float warp_maxima[8];
    __shared__ float seg_sc[kA8LocalParts];
    __shared__ float warp_dots[kA8Streams][8];

    sum_sq = warp_sum(sum_sq);
    if (lane == 0) { warp_sums[warp] = sum_sq; }
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0F;
#pragma unroll
        for (int w = 0; w < 8; ++w) { tot += warp_sums[w]; }
        s_inv = rsqrtf(tot * (1.0F / static_cast<float>(kA8Width)) + eps);
    }
    __syncthreads();

    const float inv      = s_inv;
    const float g[8]     = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
    float n_fp32[8];
    uint4 xn_vec;
    auto* xn_p = reinterpret_cast<__nv_bfloat162*>(&xn_vec);
    float2 x_bf[4];
    float local_max = 0.0F;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        n_fp32[2 * p]     = v[2 * p] * inv * g[2 * p];
        n_fp32[2 * p + 1] = v[2 * p + 1] * inv * g[2 * p + 1];
        xn_p[p]           = __floats2bfloat162_rn(n_fp32[2 * p], n_fp32[2 * p + 1]);
        x_bf[p]           = __bfloat1622float2(xn_p[p]);
        local_max = fmaxf(local_max, fmaxf(fabsf(x_bf[p].x), fabsf(x_bf[p].y)));
    }
    *reinterpret_cast<uint4*>(normalized + static_cast<std::int64_t>(row) * kA8Width + d) = xn_vec;

    if constexpr (kInject) {
#pragma unroll
        for (int j = 0; j < kA8Streams; ++j) {
            const uint4 wv = __ldg(reinterpret_cast<const uint4*>(
                inject_weight + static_cast<std::int64_t>(j * kA8Streams + s) * kA8Width + d));
            const auto* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
            float dot      = 0.0F;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 wf = __bfloat1622float2(wp[p]);
                dot             = fmaf(n_fp32[2 * p], wf.x, dot);
                dot             = fmaf(n_fp32[2 * p + 1], wf.y, dot);
            }
            dot = warp_sum(dot);
            if (lane == 0) { warp_dots[j][warp] = dot; }
        }
    }

    local_max = warp_max(local_max);
    if (lane == 0) { warp_maxima[warp] = local_max; }
    __syncthreads();

    const int part = warp / kA8WarpsPerPart;
    const int idx  = t * kA8Parts + s * kA8LocalParts + part;
    if ((warp % kA8WarpsPerPart) == 0) {
        if (lane == 0) {
            const float m  = fmaxf(warp_maxima[warp], warp_maxima[warp + 1]);
            const float sc = m > 0.0F ? m / 448.0F : 0.0F;
            seg_sc[part]   = sc;
            seg_scales[idx] = sc;
        }
        if constexpr (kInject) {
            if (lane < kA8Streams) {
                inj_partials[idx * kA8Streams + lane] =
                    warp_dots[lane][warp] + warp_dots[lane][warp + 1];
            }
        }
    }
    __syncthreads();

    const float inv_sc = seg_sc[part] > 0.0F ? 1.0F / seg_sc[part] : 0.0F;
    alignas(8) std::uint16_t fp8_pairs[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        fp8_pairs[p] = __nv_cvt_float2_to_fp8x2(
            make_float2(x_bf[p].x * inv_sc, x_bf[p].y * inv_sc), __NV_SATFINITE, __NV_E4M3);
    }
    *reinterpret_cast<uint2*>(down_codes + static_cast<std::int64_t>(row) * kA8Width + d) =
        *reinterpret_cast<const uint2*>(fp8_pairs);
}

__global__ __launch_bounds__(128, 2) void hc_fp8_down_a8_kernel(
    const std::uint8_t* __restrict__ down_codes, const std::uint8_t* __restrict__ down_weights,
    float* __restrict__ partials, std::int32_t tokens) {
    constexpr int kBM      = 32;
    constexpr int kBN      = 16;
    constexpr int kBK      = 128;
    constexpr int kStages  = 2;
    constexpr int kPartK   = 512;
    constexpr int kTilesK  = kPartK / kBK; // 4
    constexpr int kRowTiles = kA8Rank / kBN; // 16

    __shared__ __align__(128) std::uint8_t x_smem[kStages][kBM][kBK];
    __shared__ __align__(128) std::uint8_t w_smem[kStages][kBN][kBK];

    const int part        = static_cast<int>(blockIdx.x) / kRowTiles;
    const int row_tile    = static_cast<int>(blockIdx.x) - part * kRowTiles;
    const int row_begin   = row_tile * kBN;
    const int token_begin = static_cast<int>(blockIdx.y) * kBM;
    const int k_start     = part * kPartK;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const auto stage_weight = [&](int stage, int kt) {
        const int r   = tid >> 3;
        const int seg = tid & 7;
        const int col = k_start + kt * kBK + seg * 16;
        cp_async<16, Cache::cg>(&w_smem[stage][r][a8_swizzle_128(r, seg * 16)],
                                down_weights + static_cast<std::int64_t>(row_begin + r) * kA8Total +
                                    col);
    };
    const auto stage_act = [&](int stage, int kt) {
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int item  = tid + it * 128;
            const int r     = item >> 3;
            const int seg   = item & 7;
            const int tok   = token_begin + r;
            const int col   = k_start + kt * kBK + seg * 16;
            const bool valid = tok < tokens;
            cp_async_zfill<16, Cache::ca>(
                &x_smem[stage][r][a8_swizzle_128(r, seg * 16)],
                down_codes + static_cast<std::int64_t>(valid ? tok : 0) * kA8Total + col,
                valid ? 16 : 0);
        }
    };

    if (tid == 0) { pdl::trigger_dependents(); }
    stage_weight(0, 0);
    cp_commit();
    pdl::wait_for_dependencies();

    stage_act(0, 0);
    cp_commit();
    stage_weight(1, 1);
    stage_act(1, 1);
    cp_commit();

    float acc[4]        = {};
    const int wt        = warp >> 1;
    const int wr        = warp & 1;
    const int a_matrix  = lane >> 3;
    const int a_row     = wt * 16 + (lane & 7) + ((a_matrix & 1) << 3);
    const int a_col_b   = (a_matrix >> 1) * 16;
    const int b_row     = wr * 8 + (lane & 7);
    const int b_col_b   = ((lane >> 3) & 1) * 16;

#pragma unroll
    for (int kt = 0; kt < kTilesK; ++kt) {
        const int stage = kt & 1;
        if (kt + 1 < kTilesK) { cp_wait<1>(); }
        else { cp_wait<0>(); }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            unsigned a0, a1, a2, a3, b0, b1;
            const int ca = ks * 32 + a_col_b;
            const int cb = ks * 32 + b_col_b;
            ldmatrix_x4(a0, a1, a2, a3, smem_addr(&x_smem[stage][a_row][a8_swizzle_128(a_row, ca)]));
            ldmatrix_x2(b0, b1, smem_addr(&w_smem[stage][b_row][a8_swizzle_128(b_row, cb)]));
            mma_fp8_e4m3(acc[0], acc[1], acc[2], acc[3], a0, a1, a2, a3, b0, b1);
        }
        __syncthreads();
        if (kt + 2 < kTilesK) {
            stage_weight(stage, kt + 2);
            stage_act(stage, kt + 2);
            cp_commit();
        }
    }

    const int t0 = token_begin + wt * 16 + (lane >> 2);
    const int t1 = t0 + 8;
    const int r  = row_begin + wr * 8 + 2 * (lane & 3);
    if (t0 < tokens) {
        *reinterpret_cast<float2*>(partials +
                                   static_cast<std::int64_t>(t0 * kA8Parts + part) * kA8Rank + r) =
            make_float2(acc[0], acc[1]);
    }
    if (t1 < tokens) {
        *reinterpret_cast<float2*>(partials +
                                   static_cast<std::int64_t>(t1 * kA8Parts + part) * kA8Rank + r) =
            make_float2(acc[2], acc[3]);
    }
}

template <bool kInject>
__global__ __launch_bounds__(256) void hc_fp8_finish_down_kernel(
    const float* __restrict__ partials, const float* __restrict__ seg_scales,
    const std::uint16_t* __restrict__ down_scales, const float* __restrict__ inj_partials,
    std::uint8_t* __restrict__ up_codes, float* __restrict__ up_scales,
    float* __restrict__ inject_out) {
    const int t    = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    if (tid == 0) { pdl::trigger_dependents(); }
    pdl::wait_for_dependencies();

    float dot = 0.0F;
#pragma unroll
    for (int part = 0; part < kA8Parts; ++part) {
        const float p  = partials[static_cast<std::int64_t>(t * kA8Parts + part) * kA8Rank + tid];
        const float sc = seg_scales[static_cast<std::int64_t>(t) * kA8Parts + part];
        dot            = fmaf(p, sc, dot);
    }
    const float scaled  = dot * bf16_bits_to_f32(__ldg(down_scales + tid));
    const float rounded = __bfloat162float(__float2bfloat16_rn(scaled));
    const float lo_val  = __bfloat162float(__float2bfloat16_rn(silu(rounded * 0.25F)));

    __shared__ float warp_maxima[8];
    __shared__ float s_block_max;
    float m = warp_max(fabsf(lo_val));
    if (lane == 0) { warp_maxima[warp] = m; }
    __syncthreads();
    if (tid == 0) {
        float bm = 0.0F;
#pragma unroll
        for (int w = 0; w < 8; ++w) { bm = fmaxf(bm, warp_maxima[w]); }
        s_block_max = bm;
    }
    __syncthreads();

    const float scale   = s_block_max > 0.0F ? s_block_max / 448.0F : 0.0F;
    const float inverse = scale > 0.0F ? 1.0F / scale : 0.0F;
    up_codes[static_cast<std::int64_t>(t) * kA8Rank + tid] = static_cast<std::uint8_t>(
        __nv_cvt_float_to_fp8(lo_val * inverse, __NV_SATFINITE, __NV_E4M3));
    if (tid == 0) { up_scales[t] = scale; }

    if constexpr (kInject) {
        if (tid < kA8Streams) {
            float inj_sum = 0.0F;
#pragma unroll
            for (int part = 0; part < kA8Parts; ++part) {
                inj_sum += inj_partials[(static_cast<std::int64_t>(t) * kA8Parts + part) * kA8Streams +
                                        tid];
            }
            inject_out[static_cast<std::int64_t>(t) * kA8Streams + tid] =
                2.0F * sigmoid(inj_sum * 0.25F);
        }
    }
}

__global__ __launch_bounds__(256, 2) void hc_fp8_up_a8_kernel(
    const std::uint8_t* __restrict__ up_codes, const float* __restrict__ up_scales,
    const std::uint8_t* __restrict__ up_weights, const std::uint16_t* __restrict__ up_weight_scales,
    const __nv_bfloat16* __restrict__ normalized, __nv_bfloat16* __restrict__ mixed,
    std::int32_t tokens) {
    constexpr int kBM     = 32;
    constexpr int kBN     = 32;
    constexpr int kBK     = 128;
    constexpr int kStages = 2; // 2 * 128 = 256 (all of kA8Rank)
    constexpr int kFeat   = kBN / kA8Streams; // 8

    __shared__ __align__(128) std::uint8_t x_smem[kStages][kBM][kBK];
    __shared__ __align__(128) std::uint8_t w_smem[kStages][kBN][kBK];
    __shared__ __align__(16) __nv_bfloat16 s_norm[kBM][kA8Streams][kFeat];
    __shared__ __align__(16) float s_gates[kBM][kA8Streams][kFeat];
    __shared__ std::uint16_t s_w_scale[kBN];
    __shared__ float s_act_scale[kBM];

    const int feature0    = static_cast<int>(blockIdx.x) * kFeat;
    const int token_begin = static_cast<int>(blockIdx.y) * kBM;
    const int tid         = static_cast<int>(threadIdx.x);
    const int warp        = tid >> 5;
    const int lane        = tid & 31;

    // Preload weights and BF16 row scales before dependency wait.
#pragma unroll
    for (int stage = 0; stage < kStages; ++stage) {
        const int r   = tid >> 3;
        const int seg = tid & 7;
        const int s   = r >> 3;
        const int f   = r & 7;
        cp_async<16, Cache::cg>(&w_smem[stage][r][a8_swizzle_128(r, seg * 16)],
                                up_weights +
                                    static_cast<std::int64_t>(s * kA8Width + feature0 + f) * kA8Rank +
                                    stage * kBK + seg * 16);
    }
    if (tid < kBN) {
        const int s    = tid >> 3;
        const int f    = tid & 7;
        s_w_scale[tid] = __ldg(up_weight_scales + s * kA8Width + feature0 + f);
    }
    cp_commit();

    pdl::wait_for_dependencies();

    if (tid < kBM) {
        const int tok    = token_begin + tid;
        s_act_scale[tid] = tok < tokens ? __ldg(up_scales + tok) : 0.0F;
    }
    if (tid < kBM * kA8Streams) {
        const int tl  = tid >> 2;
        const int s   = tid & 3;
        const int tok = token_begin + tl;
        cp_async_zfill<16, Cache::ca>(
            &s_norm[tl][s][0],
            normalized +
                static_cast<std::int64_t>((tok < tokens ? tok : 0) * kA8Streams + s) * kA8Width +
                feature0,
            tok < tokens ? 16 : 0);
    }
#pragma unroll
    for (int stage = 0; stage < kStages; ++stage) {
        const int r      = tid >> 3;
        const int seg    = tid & 7;
        const int tok    = token_begin + r;
        const bool valid = tok < tokens;
        cp_async_zfill<16, Cache::ca>(
            &x_smem[stage][r][a8_swizzle_128(r, seg * 16)],
            up_codes + static_cast<std::int64_t>(valid ? tok : 0) * kA8Rank + stage * kBK + seg * 16,
            valid ? 16 : 0);
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();

    float acc[4]       = {};
    const int wt       = warp >> 2; // 0..1
    const int wr       = warp & 3;  // 0..3
    const int a_matrix = lane >> 3;
    const int a_row    = wt * 16 + (lane & 7) + ((a_matrix & 1) << 3);
    const int a_col_b  = (a_matrix >> 1) * 16;
    const int b_row    = wr * 8 + (lane & 7);
    const int b_col_b  = ((lane >> 3) & 1) * 16;

#pragma unroll
    for (int stage = 0; stage < kStages; ++stage) {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            unsigned a0, a1, a2, a3, b0, b1;
            const int ca = ks * 32 + a_col_b;
            const int cb = ks * 32 + b_col_b;
            ldmatrix_x4(a0, a1, a2, a3, smem_addr(&x_smem[stage][a_row][a8_swizzle_128(a_row, ca)]));
            ldmatrix_x2(b0, b1, smem_addr(&w_smem[stage][b_row][a8_swizzle_128(b_row, cb)]));
            mma_fp8_e4m3(acc[0], acc[1], acc[2], acc[3], a0, a1, a2, a3, b0, b1);
        }
    }

    const int t0         = wt * 16 + (lane >> 2);
    const int t1         = t0 + 8;
    const int lr0        = wr * 8 + 2 * (lane & 3);
    const int s0         = lr0 >> 3;
    const int f0         = lr0 & 7;
    const float as0      = s_act_scale[t0];
    const float as1      = s_act_scale[t1];
    const float ws0      = bf16_bits_to_f32(s_w_scale[lr0]);
    const float ws1      = bf16_bits_to_f32(s_w_scale[lr0 + 1]);
    s_gates[t0][s0][f0]     = sigmoid(__bfloat162float(__float2bfloat16_rn(acc[0] * as0 * ws0)));
    s_gates[t0][s0][f0 + 1] = sigmoid(__bfloat162float(__float2bfloat16_rn(acc[1] * as0 * ws1)));
    s_gates[t1][s0][f0]     = sigmoid(__bfloat162float(__float2bfloat16_rn(acc[2] * as1 * ws0)));
    s_gates[t1][s0][f0 + 1] = sigmoid(__bfloat162float(__float2bfloat16_rn(acc[3] * as1 * ws1)));
    __syncthreads();

    const int tl   = tid >> 3;
    const int feat = tid & 7;
    const int tok  = token_begin + tl;
    if (tok < tokens) {
        float sum = 0.0F;
#pragma unroll
        for (int s = 0; s < kA8Streams; ++s) {
            sum = fmaf(s_gates[tl][s][feat], __bfloat162float(s_norm[tl][s][feat]), sum);
        }
        mixed[static_cast<std::int64_t>(tok) * kA8Width + feature0 + feat] =
            __float2bfloat16_rn(sum * 0.25F);
    }
}

} // namespace sinfer::ops::detail::hc_fp8
