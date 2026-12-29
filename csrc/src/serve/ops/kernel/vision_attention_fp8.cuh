#pragma once

// FP8 vision attention (--vision-fp8 on sm_12x): S = Q K^T and O += P V on the e4m3 tensor cores
// (m16n8k32, twice the BF16 MMA rate), the rest -- tiles, online softmax, segments -- as the BF16
// kernel in vision_attention.cuh.
//
// Operands, prepared once per call by the kernels at the end of this file:
//   * Q and K: e4m3 codes with one float scale per (token, head), amax / 448. A score is
//     sq_i * sk_j * (q8_i . k8_j), so the scales leave the MMA untouched.
//   * V: e4m3 codes with one float scale per (head, channel), amax over the item's tokens / 448,
//     applied to the output column: O[:, d] = sv_d * sum_j P_ij v8_jd.
//   * P: rounded to e4m3 from the score registers after scaling by 448, so a block's largest
//     probability lands on e4m3's largest finite value; l is summed from the unscaled ones and the
//     448 divided out at the end. The text prompt kernel's FP8 P V does the same
//     (gqa_attention_prefill_bf16.cuh, kGqaPrefillPv8Scale).
// Each operand row is the head's codes zero-padded to a multiple of 16 bytes (80 at D = 72): the
// QK product reads them in 32-byte k steps (96 at D = 72, the tail chunk zero-filled when staged),
// the PV product 16 columns per ldmatrix (80).
//
// P is the m16n8k32 A operand straight from the score registers, which wants keys 4l..4l+3 of each
// 16 in thread l of a quad while a score fragment gives it columns 2l, 2l+1 of each 8-wide n-tile;
// K's rows are therefore staged in a fixed key order per 32 keys (SageAttention2's trick, the sum
// over keys being order-free) -- the text kernel's gqa_prefill_pv8_row / _column_key -- and V's
// stay in key order for ldmatrix .trans .b8 to transpose.

#include "ops/common/math.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"
#include "ops/kernel/rope.cuh"
#include "ops/kernel/vision_attention.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math_constants.h>

#include <cstdint>
#include <cstring>

// ldmatrix .m16n16 .trans .b8 is an sm_12x family instruction; the launcher gates the route on
// the device's compute capability (as gqa_attention_prefill_bf16.cuh does).
#if defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200 && \
    __CUDA_ARCH_FAMILY_SPECIFIC__ < 1300
#define SINFER_VISION_FP8_LDMATRIX_B8 1
#endif

namespace sinfer::ops {

inline constexpr int kVisionFp8Br      = 64;
inline constexpr int kVisionFp8Bc      = 64;
inline constexpr int kVisionFp8Threads = 128;
inline constexpr int kVisionFp8SmemRow = 128; // bytes per staged row: 8 XOR-swizzled 16-byte chunks
inline constexpr float kVisionFp8PScale = 448.0F;
inline constexpr float kVisionFp8Log2PScale = 8.80735492706298828f; // float32(log2(448.0))

/// Bytes per prepared operand row in global memory: the head's codes, zero-padded to 16.
template <int D> inline constexpr int kVisionFp8RowBytes = (D + 15) / 16 * 16;
/// 16-byte chunks of a row the QK product's 32-byte k steps read (the last may be padding).
template <int D> inline constexpr int kVisionFp8QkChunks = (D + 31) / 32 * 2;
/// Output columns the PV product computes (whole 16-column ldmatrix loads).
template <int D> inline constexpr int kVisionFp8VColumns = (D + 15) / 16 * 16;

__device__ __forceinline__ int vision_fp8_k_row(int key) {
    return (key & 16) | ((key & 2) << 2) | ((key >> 1) & 6) | (key & 1);
}
__device__ __forceinline__ int vision_fp8_column_key(int column) {
    return (column & 16) | ((column & 6) << 1) | ((column >> 2) & 2) | (column & 1);
}

__device__ __forceinline__ float vision_fp8_exp2_ftz(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ void vision_fp8_red_max_s32(int* addr, int val) {
    asm volatile("red.relaxed.gpu.global.max.s32 [%0], %1;\n"
                 :
                 : "l"(addr), "r"(val)
                 : "memory");
}

__device__ __forceinline__ int4 vision_fp8_ldcg_int4(const int* addr) {
    int4 v;
    asm volatile("ld.global.cg.v4.s32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(addr));
    return v;
}

__device__ __forceinline__ __nv_bfloat162 vision_fp8_zero_bf16x2() {
    const std::uint32_t z = 0u;
    __nv_bfloat162 r;
    std::memcpy(&r, &z, sizeof(r));
    return r;
}

__device__ __forceinline__ __nv_bfloat162 vision_fp8_abs_bf16x2(std::uint32_t bits) {
    const std::uint32_t mag = bits & 0x7fff7fffu;
    __nv_bfloat162 r;
    std::memcpy(&r, &mag, sizeof(r));
    return r;
}

__device__ __forceinline__ __nv_bfloat162 vision_fp8_hmax2(__nv_bfloat162 a, __nv_bfloat162 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __hmax2(a, b);
#else
    const float2 fa = __bfloat1622float2(a);
    const float2 fb = __bfloat1622float2(b);
    return __floats2bfloat162_rn(fmaxf(fa.x, fb.x), fmaxf(fa.y, fb.y));
#endif
}

__device__ __forceinline__ uint2 vision_fp8_quant8_qk(uint4 v, float inverse) {
    const float2 f0 = bf16x2_bits_to_float2(v.x);
    const float2 f1 = bf16x2_bits_to_float2(v.y);
    const float2 f2 = bf16x2_bits_to_float2(v.z);
    const float2 f3 = bf16x2_bits_to_float2(v.w);
    const unsigned c0 = __nv_cvt_float2_to_fp8x2(
        make_float2(f0.x * inverse, f0.y * inverse), __NV_SATFINITE, __NV_E4M3);
    const unsigned c1 = __nv_cvt_float2_to_fp8x2(
        make_float2(f1.x * inverse, f1.y * inverse), __NV_SATFINITE, __NV_E4M3);
    const unsigned c2 = __nv_cvt_float2_to_fp8x2(
        make_float2(f2.x * inverse, f2.y * inverse), __NV_SATFINITE, __NV_E4M3);
    const unsigned c3 = __nv_cvt_float2_to_fp8x2(
        make_float2(f3.x * inverse, f3.y * inverse), __NV_SATFINITE, __NV_E4M3);
    return make_uint2(__byte_perm(c0, c1, 0x5410U), __byte_perm(c2, c3, 0x5410U));
}

__device__ __forceinline__ uint2 vision_fp8_quant8_v(uint4 v, const float (&inv)[8]) {
    const float2 f0 = bf16x2_bits_to_float2(v.x);
    const float2 f1 = bf16x2_bits_to_float2(v.y);
    const float2 f2 = bf16x2_bits_to_float2(v.z);
    const float2 f3 = bf16x2_bits_to_float2(v.w);
    const unsigned c0 = __nv_cvt_float2_to_fp8x2(
        make_float2(f0.x * inv[0], f0.y * inv[1]), __NV_SATFINITE, __NV_E4M3);
    const unsigned c1 = __nv_cvt_float2_to_fp8x2(
        make_float2(f1.x * inv[2], f1.y * inv[3]), __NV_SATFINITE, __NV_E4M3);
    const unsigned c2 = __nv_cvt_float2_to_fp8x2(
        make_float2(f2.x * inv[4], f2.y * inv[5]), __NV_SATFINITE, __NV_E4M3);
    const unsigned c3 = __nv_cvt_float2_to_fp8x2(
        make_float2(f3.x * inv[6], f3.y * inv[7]), __NV_SATFINITE, __NV_E4M3);
    return make_uint2(__byte_perm(c0, c1, 0x5410U), __byte_perm(c2, c3, 0x5410U));
}

__device__ __forceinline__ void vision_fp8_ldmatrix_x2_trans_b8(unsigned& b0, unsigned& b1,
                                                                unsigned& b2, unsigned& b3,
                                                                unsigned addr) {
#if !defined(__CUDA_ARCH__) || defined(SINFER_VISION_FP8_LDMATRIX_B8)
    asm volatile("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
                 : "r"(addr));
#else
    (void)addr;
    b0 = b1 = b2 = b3 = 0U;
    __trap();
#endif
}

/// Stage `rows` operand rows from `src` (one head's plane) starting at token `row0` into `dst`,
/// `Chunks` 16-byte chunks each, chunk c of staged row r at r * 128 + ((c ^ (r & 7)) << 4).
/// Rows past `end`, and chunks past the global row, land as zeros. `PermuteK` stages key r at
/// row (r & 32) | vision_fp8_k_row(r & 31).
template <int D, int Chunks, bool PermuteK>
__device__ __forceinline__ void vision_fp8_stage(std::uint8_t* dst, const std::uint8_t* src,
                                                 int row0, int end, int rows, int tid) {
    constexpr int RowBytes = kVisionFp8RowBytes<D>;
    constexpr int GlobalChunks = RowBytes / 16;
    for (int item = tid; item < rows * Chunks; item += kVisionFp8Threads) {
        const int r     = item / Chunks;
        const int chunk = item - r * Chunks;
        const int token = row0 + r;
        const bool live = token < end && chunk < GlobalChunks;
        const int srow  = PermuteK ? ((r & 32) | vision_fp8_k_row(r & 31)) : r;
        std::uint8_t* to = dst + srow * kVisionFp8SmemRow + ((chunk ^ (srow & 7)) << 4);
        const std::uint8_t* from =
            src + static_cast<std::int64_t>(live ? token : row0) * RowBytes + (live ? chunk * 16 : 0);
        cp_async_zfill<16, Cache::cg>(to, from, live ? 16 : 0);
    }
}

/// Swizzle-free 16-byte aligned staging for padded row strides whose chunk count is coprime to 8
/// (80 B = 5 chunks for D=64; 112 B = 7 chunks for D=72/96), eliminating XOR bank-swizzle ALU.
/// `src` must already point to token `row0` (`row0 < end`).
template <int D, int Chunks, bool PermuteK, int SRow, bool FullRows>
__device__ __forceinline__ void vision_fp8_stage_noswz(std::uint8_t* dst, const std::uint8_t* src,
                                                       int rem, int tid) {
    constexpr int RowBytes     = kVisionFp8RowBytes<D>;
    constexpr int GlobalChunks = RowBytes / 16;
    if constexpr (FullRows && Chunks == GlobalChunks &&
                  (kVisionFp8Bc * Chunks) % kVisionFp8Threads == 0) {
        constexpr int Iters = (kVisionFp8Bc * Chunks) / kVisionFp8Threads;
#pragma unroll
        for (int it = 0; it < Iters; ++it) {
            const int item           = tid + it * kVisionFp8Threads;
            const int r              = item / Chunks;
            const int chunk          = item - r * Chunks;
            const int srow           = PermuteK ? ((r & 32) | vision_fp8_k_row(r & 31)) : r;
            std::uint8_t* to         = dst + srow * SRow + chunk * 16;
            const std::uint8_t* from = src + r * RowBytes + chunk * 16;
            cp_async<16, Cache::cg>(to, from);
        }
    } else {
        for (int item = tid; item < kVisionFp8Bc * Chunks; item += kVisionFp8Threads) {
            const int r              = item / Chunks;
            const int chunk          = item - r * Chunks;
            const bool live          = (r < rem) && (chunk < GlobalChunks);
            const int srow           = PermuteK ? ((r & 32) | vision_fp8_k_row(r & 31)) : r;
            std::uint8_t* to         = dst + srow * SRow + chunk * 16;
            const std::uint8_t* from = live ? (src + r * RowBytes + chunk * 16) : src;
            cp_async_zfill<16, Cache::cg>(to, from, live ? 16 : 0);
        }
    }
}

/// Asynchronous staging of 64 key scales `sk[key0 .. key0+63]`. Uses 16-byte cp.async.cg when
/// aligned and full, and falls back to 4-byte cp.async.ca zero-fill for odd `patches` / unaligned
/// segment starts / tail tiles.
__device__ __forceinline__ void vision_fp8_stage_sk(float* dst, const float* src_base,
                                                    int key0, int end, int tid) {
    const float* src = src_base + key0;
    const int rem    = end - key0;
    if (rem >= kVisionFp8Bc && ((reinterpret_cast<std::uintptr_t>(src) & 15u) == 0u)) {
        if (tid < (kVisionFp8Bc / 4)) {
            cp_async<16, Cache::cg>(dst + tid * 4, src + tid * 4);
        }
    } else if (tid < kVisionFp8Bc) {
        const bool live = tid < rem;
        cp_async_zfill<4, Cache::ca>(dst + tid, live ? (src + tid) : src, live ? 4 : 0);
    }
}

template <int D>
__launch_bounds__(kVisionFp8Threads, D == 64 ? 4 : 3) __global__ void vision_attention_fp8_kernel(
    const std::uint8_t* __restrict__ q8, const std::uint8_t* __restrict__ k8,
    const std::uint8_t* __restrict__ v8, const float* __restrict__ sq, const float* __restrict__ sk,
    const float* __restrict__ vamax, const VisionAttentionTile* __restrict__ tiles,
    std::int32_t patches, __nv_bfloat16* __restrict__ out, float scale) {
    constexpr int Br       = kVisionFp8Br;
    constexpr int Bc       = kVisionFp8Bc;
    constexpr int SRow     = (D == 64) ? 80 : 112; // coprime-to-8 chunk stride: 0 bank conflicts, no XOR
    constexpr int RowBytes = kVisionFp8RowBytes<D>;
    constexpr int QkChunks = kVisionFp8QkChunks<D>;
    constexpr int VChunks  = kVisionFp8VColumns<D> / 16;
    constexpr int Ks8      = QkChunks / 2;
    constexpr int QKNt     = Bc / 8;
    constexpr int QKPairs  = QKNt / 2;
    constexpr int QKSteps  = Ks8 * QKPairs;
    constexpr int PVNt     = kVisionFp8VColumns<D> / 8;
    constexpr int PVPairs  = PVNt / 2;
    constexpr int PVSteps  = 2 * PVPairs;
    constexpr int VColumns = kVisionFp8VColumns<D>;
    constexpr unsigned FullMask = 0xffffffffu;
    static_assert(kVisionAttentionInvSqrtD<D> > 0.0f, "vision_attention_fp8: head dim 64, 72 or 96");
    static_assert(QkChunks * 16 <= SRow && VChunks * 16 <= SRow, "staged row must hold all chunks");
    static_assert((SRow / 16) % 2 == 1, "SRow chunk count must be odd for conflict-free ldmatrix");
    const float ScaleLog2E = (scale > 0 ? scale : kVisionAttentionInvSqrtD<D>) * 1.4426950408889634074f;

    VisionAttentionTile tile;
    if (tiles != nullptr) {
        tile = tiles[blockIdx.x];
    } else {
        tile = {static_cast<std::int32_t>(blockIdx.x) * Br, 0, patches, 0};
    }
    if (tile.q0 < 0 || tile.q0 >= tile.end || tile.end <= tile.begin) { return; }
    const int head           = static_cast<int>(blockIdx.y);
    const std::int64_t plane = static_cast<std::int64_t>(patches) * RowBytes;
    q8 += head * plane;
    k8 += head * plane;
    v8 += head * plane;
    sq += static_cast<std::int64_t>(head) * patches;
    sk += static_cast<std::int64_t>(head) * patches;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int lid  = lane & 3;

    // Double-buffered K, V, and sk (Q is staged once into v_s[1] and kept in q_reg[Ks8][4]).
    // D=96/72: 29,184 B (28.5 KiB) -> 3 CTAs/SM, 168 regs/thr budget, 1 barrier per k-block.
    // D=64:    20,992 B (20.5 KiB) -> 4 CTAs/SM, 128 regs/thr budget, 1 barrier per k-block.
    __shared__ __align__(128) std::uint8_t k_s[2][Bc * SRow];
    __shared__ __align__(128) std::uint8_t v_s[2][Bc * SRow];
    __shared__ __align__(16) float sk_s[2][Bc];

    const int warp_row0 = warp * 16;
    const int a_mat     = lane >> 3;
    const int q_row     = warp_row0 + (lane & 7) + ((a_mat & 1) << 3);
    const int q_hi      = a_mat >> 1;
    const int k_rowl    = (lane & 7) + ((lane >> 4) << 3);
    const int k_hi      = (lane >> 3) & 1;

    const int row0   = warp_row0 + gid;
    const int query0 = tile.q0 + row0;
    const int query1 = query0 + 8;

    // Prologue group 1 (oldest): stage Q into v_s[1] (free until kb=0 prefetches KV(1) after barrier).
    const int q_rem = tile.end - tile.q0;
    if (q_rem >= Br) {
        vision_fp8_stage_noswz<D, QkChunks, false, SRow, true>(
            v_s[1], q8 + static_cast<std::int64_t>(tile.q0) * RowBytes, q_rem, tid);
    } else {
        vision_fp8_stage_noswz<D, QkChunks, false, SRow, false>(
            v_s[1], q8 + static_cast<std::int64_t>(tile.q0) * RowBytes, q_rem, tid);
    }
    cp_commit();

    // Prologue group 0 (newest): stage K(0), V(0), sk(0) into buffer 0 in parallel with Q.
    const int key0_init = tile.begin;
    const int rem0      = tile.end - key0_init;
    if (rem0 >= Bc) {
        vision_fp8_stage_noswz<D, QkChunks, true, SRow, true>(
            k_s[0], k8 + static_cast<std::int64_t>(key0_init) * RowBytes, rem0, tid);
        vision_fp8_stage_noswz<D, VChunks, false, SRow, true>(
            v_s[0], v8 + static_cast<std::int64_t>(key0_init) * RowBytes, rem0, tid);
    } else {
        vision_fp8_stage_noswz<D, QkChunks, true, SRow, false>(
            k_s[0], k8 + static_cast<std::int64_t>(key0_init) * RowBytes, rem0, tid);
        vision_fp8_stage_noswz<D, VChunks, false, SRow, false>(
            v_s[0], v8 + static_cast<std::int64_t>(key0_init) * RowBytes, rem0, tid);
    }
    vision_fp8_stage_sk(sk_s[0], sk, key0_init, tile.end, tid);
    cp_commit();

    // Pre-fold ScaleLog2E into sq so block_max runs on raw s*sk and exp2 needs no extra *sq.
    const float sq0_l2 = (query0 < tile.end ? load_ldg<float>(&sq[query0]) : 0.0F) * ScaleLog2E;
    const float sq1_l2 = (query1 < tile.end ? load_ldg<float>(&sq[query1]) : 0.0F) * ScaleLog2E;

    // Wait for Q (group 1), keep KV(0) (group 0) in flight, and cache Q in registers for the loop.
    cp_wait<1>();
    __syncthreads();
    unsigned q_reg[Ks8][4];
    {
        const unsigned q_base = smem_addr(v_s[1]) + static_cast<unsigned>(q_row * SRow + q_hi * 16);
#pragma unroll
        for (int ks = 0; ks < Ks8; ++ks) {
            ldmatrix_x4(q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3],
                        q_base + static_cast<unsigned>(ks * 32));
        }
    }

    const unsigned k_base0 = smem_addr(k_s[0]) + static_cast<unsigned>(k_rowl * SRow + k_hi * 16);
    const unsigned v_base0 = smem_addr(v_s[0]) + static_cast<unsigned>(lane * SRow);

    float acc[PVNt][4];
#pragma unroll
    for (int n = 0; n < PVNt; ++n) { acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f; }
    float m0_l2 = -CUDART_INF_F, m1_l2 = -CUDART_INF_F, l0 = 0.0f, l1 = 0.0f;

    const int key_blocks = (tile.end - tile.begin + Bc - 1) / Bc;
    for (int kb = 0; kb < key_blocks; ++kb) {
        const int cur  = kb & 1;
        const int nxt  = cur ^ 1;
        const int key0 = tile.begin + kb * Bc;

        // Single barrier per k-block: ensures KV(kb) is visible in buf[cur] AND all warps
        // finished reading buf[nxt] (or Q from v_s[1] when kb == 0).
        cp_wait<0>();
        __syncthreads();

        const unsigned k_cur_base = k_base0 + static_cast<unsigned>(cur * (Bc * SRow));
        const unsigned v_cur_base = v_base0 + static_cast<unsigned>(cur * (Bc * SRow));

        unsigned b[2][4];
        // Pre-issue step 0 of QK B-load so KV(kb+1) cp.async issue hides behind its SMEM latency.
        ldmatrix_x4(b[0][0], b[0][1], b[0][2], b[0][3], k_cur_base);

        if (kb + 1 < key_blocks) {
            const int key_next = key0 + Bc;
            const int rem_next = tile.end - key_next;
            if (rem_next >= Bc) {
                vision_fp8_stage_noswz<D, QkChunks, true, SRow, true>(
                    k_s[nxt], k8 + static_cast<std::int64_t>(key_next) * RowBytes, rem_next, tid);
                vision_fp8_stage_noswz<D, VChunks, false, SRow, true>(
                    v_s[nxt], v8 + static_cast<std::int64_t>(key_next) * RowBytes, rem_next, tid);
            } else {
                vision_fp8_stage_noswz<D, QkChunks, true, SRow, false>(
                    k_s[nxt], k8 + static_cast<std::int64_t>(key_next) * RowBytes, rem_next, tid);
                vision_fp8_stage_noswz<D, VChunks, false, SRow, false>(
                    v_s[nxt], v8 + static_cast<std::int64_t>(key_next) * RowBytes, rem_next, tid);
            }
            vision_fp8_stage_sk(sk_s[nxt], sk, key_next, tile.end, tid);
            cp_commit();
        }

        // Flattened double-buffered QK: S = Q K^T over Ks8 32-byte steps with ks-outer accumulator distance.
        float s[QKNt][4];
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) { s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f; }

        float4 sk_v[D != 64 ? QKPairs : 1];
#pragma unroll
        for (int step = 0; step < QKSteps; ++step) {
            const int ks  = step / QKPairs;
            const int p   = step % QKPairs;
            const int nt2 = p * 2;
            const int c   = step & 1;
            const int nx  = c ^ 1;
            if (step + 1 < QKSteps) {
                const int nks  = (step + 1) / QKPairs;
                const int np   = (step + 1) % QKPairs;
                const int nnt2 = np * 2;
                ldmatrix_x4(b[nx][0], b[nx][1], b[nx][2], b[nx][3],
                            k_cur_base + static_cast<unsigned>(nnt2 * 8 * SRow + nks * 32));
            }
            if constexpr (D != 64) {
                if (step == QKSteps - QKPairs) {
                    const float* sk_cur = sk_s[cur] + 4 * lid;
#pragma unroll
                    for (int q = 0; q < QKPairs; ++q) {
                        sk_v[q] = *reinterpret_cast<const float4*>(sk_cur + 16 * q);
                    }
                }
            }
            mma_fp8_e4m3(s[nt2][0], s[nt2][1], s[nt2][2], s[nt2][3], q_reg[ks][0], q_reg[ks][1],
                         q_reg[ks][2], q_reg[ks][3], b[c][0], b[c][1]);
            mma_fp8_e4m3(s[nt2 + 1][0], s[nt2 + 1][1], s[nt2 + 1][2], s[nt2 + 1][3], q_reg[ks][0],
                         q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b[c][2], b[c][3]);
        }

        // Dequantize by sk (key pair n=2q,2q+1 maps to sk_s[16q + 4*lid + {0..3}]), mask tails,
        // and compute raw row maxima (valid because sq0_l2, sq1_l2 >= 0).
        float block_max0         = -CUDART_INF_F;
        float block_max1         = -CUDART_INF_F;
        const bool full_key_tile = (key0 + Bc <= tile.end);
        const float* sk_cur_ptr  = sk_s[cur] + 4 * lid;
        if (full_key_tile) {
#pragma unroll
            for (int q = 0; q < QKPairs; ++q) {
                float4 skq;
                if constexpr (D != 64) {
                    skq = sk_v[q];
                } else {
                    skq = *reinterpret_cast<const float4*>(sk_cur_ptr + 16 * q);
                }
                const int nt0 = q * 2;
                const int nt1 = nt0 + 1;
                s[nt0][0] *= skq.x;
                s[nt0][1] *= skq.y;
                s[nt0][2] *= skq.x;
                s[nt0][3] *= skq.y;
                s[nt1][0] *= skq.z;
                s[nt1][1] *= skq.w;
                s[nt1][2] *= skq.z;
                s[nt1][3] *= skq.w;
                block_max0 = fmaxf(block_max0, fmaxf(fmaxf(s[nt0][0], s[nt0][1]),
                                                     fmaxf(s[nt1][0], s[nt1][1])));
                block_max1 = fmaxf(block_max1, fmaxf(fmaxf(s[nt0][2], s[nt0][3]),
                                                     fmaxf(s[nt1][2], s[nt1][3])));
            }
        } else {
            const bool live_q0 = query0 < tile.end;
            const bool live_q1 = query1 < tile.end;
#pragma unroll
            for (int q = 0; q < QKPairs; ++q) {
                float4 skq;
                if constexpr (D != 64) {
                    skq = sk_v[q];
                } else {
                    skq = *reinterpret_cast<const float4*>(sk_cur_ptr + 16 * q);
                }
                const float sks[4]   = {skq.x, skq.y, skq.z, skq.w};
                const int base_local = 16 * q + 4 * lid;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int nt      = q * 2 + j;
                    const int local   = base_local + 2 * j;
                    const float ska   = sks[2 * j];
                    const float skb   = sks[2 * j + 1];
                    const bool live_a = key0 + local < tile.end;
                    const bool live_b = key0 + local + 1 < tile.end;
                    s[nt][0]   = (live_q0 && live_a) ? s[nt][0] * ska : -CUDART_INF_F;
                    s[nt][1]   = (live_q0 && live_b) ? s[nt][1] * skb : -CUDART_INF_F;
                    s[nt][2]   = (live_q1 && live_a) ? s[nt][2] * ska : -CUDART_INF_F;
                    s[nt][3]   = (live_q1 && live_b) ? s[nt][3] * skb : -CUDART_INF_F;
                    block_max0 = fmaxf(block_max0, fmaxf(s[nt][0], s[nt][1]));
                    block_max1 = fmaxf(block_max1, fmaxf(s[nt][2], s[nt][3]));
                }
            }
        }

        // Pre-issue step 0 of PV V-load now; its latency hides behind warp_max, exp2, and rescale.
        vision_fp8_ldmatrix_x2_trans_b8(b[0][0], b[0][1], b[0][2], b[0][3], v_cur_base);

        // Interleaved 4-lane warp_max so both shuffle chains overlap in flight.
        {
            float t0   = __shfl_xor_sync(FullMask, block_max0, 2, 4);
            float t1   = __shfl_xor_sync(FullMask, block_max1, 2, 4);
            block_max0 = fmaxf(block_max0, t0);
            block_max1 = fmaxf(block_max1, t1);
            t0         = __shfl_xor_sync(FullMask, block_max0, 1, 4);
            t1         = __shfl_xor_sync(FullMask, block_max1, 1, 4);
            block_max0 = fmaxf(block_max0, t0);
            block_max1 = fmaxf(block_max1, t1);
        }

        const float bm0_l2 =
            (full_key_tile || block_max0 > -CUDART_INF_F) ? (block_max0 * sq0_l2) : -CUDART_INF_F;
        const float bm1_l2 =
            (full_key_tile || block_max1 > -CUDART_INF_F) ? (block_max1 * sq1_l2) : -CUDART_INF_F;
        const float next_m0 = kb == 0 ? bm0_l2 : fmaxf(m0_l2, bm0_l2);
        const float next_m1 = kb == 0 ? bm1_l2 : fmaxf(m1_l2, bm1_l2);
        const float alpha0 =
            (kb > 0 && m0_l2 > -CUDART_INF_F) ? vision_fp8_exp2_ftz(m0_l2 - next_m0) : 0.0f;
        const float alpha1 =
            (kb > 0 && m1_l2 > -CUDART_INF_F) ? vision_fp8_exp2_ftz(m1_l2 - next_m1) : 0.0f;
        // Fold log2(448) into bias so exp2 emits P * 448 directly (eliminates 32 FMUL/thr/kb).
        const float bias0 =
            (full_key_tile || next_m0 > -CUDART_INF_F) ? (kVisionFp8Log2PScale - next_m0) : 0.0f;
        const float bias1 =
            (full_key_tile || next_m1 > -CUDART_INF_F) ? (kVisionFp8Log2PScale - next_m1) : 0.0f;

        float block_sum0 = 0.0f;
        float block_sum1 = 0.0f;
        unsigned p8[2][4];
        if (full_key_tile) {
#pragma unroll
            for (int g = 0; g < 2; ++g) {
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int nt_lo  = g * 4 + r * 2;
                    const int nt_hi  = nt_lo + 1;
                    const float p00  = vision_fp8_exp2_ftz(__fmaf_rn(s[nt_lo][0], sq0_l2, bias0));
                    const float p01  = vision_fp8_exp2_ftz(__fmaf_rn(s[nt_lo][1], sq0_l2, bias0));
                    const float p10  = vision_fp8_exp2_ftz(__fmaf_rn(s[nt_lo][2], sq1_l2, bias1));
                    const float p11  = vision_fp8_exp2_ftz(__fmaf_rn(s[nt_lo][3], sq1_l2, bias1));
                    const float q00  = vision_fp8_exp2_ftz(__fmaf_rn(s[nt_hi][0], sq0_l2, bias0));
                    const float q01  = vision_fp8_exp2_ftz(__fmaf_rn(s[nt_hi][1], sq0_l2, bias0));
                    const float q10  = vision_fp8_exp2_ftz(__fmaf_rn(s[nt_hi][2], sq1_l2, bias1));
                    const float q11  = vision_fp8_exp2_ftz(__fmaf_rn(s[nt_hi][3], sq1_l2, bias1));
                    block_sum0      += (p00 + p01) + (q00 + q01);
                    block_sum1      += (p10 + p11) + (q10 + q11);
                    const unsigned c0l = __nv_cvt_float2_to_fp8x2(make_float2(p00, p01),
                                                                  __NV_SATFINITE, __NV_E4M3);
                    const unsigned c1l = __nv_cvt_float2_to_fp8x2(make_float2(p10, p11),
                                                                  __NV_SATFINITE, __NV_E4M3);
                    const unsigned c0h = __nv_cvt_float2_to_fp8x2(make_float2(q00, q01),
                                                                  __NV_SATFINITE, __NV_E4M3);
                    const unsigned c1h = __nv_cvt_float2_to_fp8x2(make_float2(q10, q11),
                                                                  __NV_SATFINITE, __NV_E4M3);
                    p8[g][r * 2]     = __byte_perm(c0l, c0h, 0x5410U);
                    p8[g][r * 2 + 1] = __byte_perm(c1l, c1h, 0x5410U);
                }
            }
        } else {
#pragma unroll
            for (int g = 0; g < 2; ++g) {
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int nt_lo = g * 4 + r * 2;
                    const int nt_hi = nt_lo + 1;
                    const float p00 = s[nt_lo][0] > -CUDART_INF_F
                                          ? vision_fp8_exp2_ftz(__fmaf_rn(s[nt_lo][0], sq0_l2, bias0))
                                          : 0.0f;
                    const float p01 = s[nt_lo][1] > -CUDART_INF_F
                                          ? vision_fp8_exp2_ftz(__fmaf_rn(s[nt_lo][1], sq0_l2, bias0))
                                          : 0.0f;
                    const float p10 = s[nt_lo][2] > -CUDART_INF_F
                                          ? vision_fp8_exp2_ftz(__fmaf_rn(s[nt_lo][2], sq1_l2, bias1))
                                          : 0.0f;
                    const float p11 = s[nt_lo][3] > -CUDART_INF_F
                                          ? vision_fp8_exp2_ftz(__fmaf_rn(s[nt_lo][3], sq1_l2, bias1))
                                          : 0.0f;
                    const float q00 = s[nt_hi][0] > -CUDART_INF_F
                                          ? vision_fp8_exp2_ftz(__fmaf_rn(s[nt_hi][0], sq0_l2, bias0))
                                          : 0.0f;
                    const float q01 = s[nt_hi][1] > -CUDART_INF_F
                                          ? vision_fp8_exp2_ftz(__fmaf_rn(s[nt_hi][1], sq0_l2, bias0))
                                          : 0.0f;
                    const float q10 = s[nt_hi][2] > -CUDART_INF_F
                                          ? vision_fp8_exp2_ftz(__fmaf_rn(s[nt_hi][2], sq1_l2, bias1))
                                          : 0.0f;
                    const float q11 = s[nt_hi][3] > -CUDART_INF_F
                                          ? vision_fp8_exp2_ftz(__fmaf_rn(s[nt_hi][3], sq1_l2, bias1))
                                          : 0.0f;
                    block_sum0      += (p00 + p01) + (q00 + q01);
                    block_sum1      += (p10 + p11) + (q10 + q11);
                    const unsigned c0l = __nv_cvt_float2_to_fp8x2(make_float2(p00, p01),
                                                                  __NV_SATFINITE, __NV_E4M3);
                    const unsigned c1l = __nv_cvt_float2_to_fp8x2(make_float2(p10, p11),
                                                                  __NV_SATFINITE, __NV_E4M3);
                    const unsigned c0h = __nv_cvt_float2_to_fp8x2(make_float2(q00, q01),
                                                                  __NV_SATFINITE, __NV_E4M3);
                    const unsigned c1h = __nv_cvt_float2_to_fp8x2(make_float2(q10, q11),
                                                                  __NV_SATFINITE, __NV_E4M3);
                    p8[g][r * 2]     = __byte_perm(c0l, c0h, 0x5410U);
                    p8[g][r * 2 + 1] = __byte_perm(c1l, c1h, 0x5410U);
                }
            }
        }

        if (kb == 0) {
            l0 = block_sum0;
            l1 = block_sum1;
        } else {
            l0 = __fmaf_rn(l0, alpha0, block_sum0);
            l1 = __fmaf_rn(l1, alpha1, block_sum1);
            if (__any_sync(FullMask, alpha0 != 1.0f)) {
#pragma unroll
                for (int n = 0; n < PVNt; ++n) {
                    acc[n][0] *= alpha0;
                    acc[n][1] *= alpha0;
                }
            }
            if (__any_sync(FullMask, alpha1 != 1.0f)) {
#pragma unroll
                for (int n = 0; n < PVNt; ++n) {
                    acc[n][2] *= alpha1;
                    acc[n][3] *= alpha1;
                }
            }
        }
        m0_l2 = next_m0;
        m1_l2 = next_m1;

        // Flattened double-buffered PV: O += P V over both 32-key halves.
#pragma unroll
        for (int step = 0; step < PVSteps; ++step) {
            const int g  = step / PVPairs;
            const int n2 = (step % PVPairs) * 2;
            const int c  = step & 1;
            const int nx = c ^ 1;
            if (step + 1 < PVSteps) {
                const int ng  = (step + 1) / PVPairs;
                const int nn2 = ((step + 1) % PVPairs) * 2;
                vision_fp8_ldmatrix_x2_trans_b8(
                    b[nx][0], b[nx][1], b[nx][2], b[nx][3],
                    v_cur_base + static_cast<unsigned>(ng * 32 * SRow + (nn2 >> 1) * 16));
            }
            mma_fp8_e4m3(acc[n2][0], acc[n2][1], acc[n2][2], acc[n2][3], p8[g][0], p8[g][1],
                         p8[g][2], p8[g][3], b[c][0], b[c][2]);
            mma_fp8_e4m3(acc[n2 + 1][0], acc[n2 + 1][1], acc[n2 + 1][2], acc[n2 + 1][3],
                         p8[g][0], p8[g][1], p8[g][2], p8[g][3], b[c][1], b[c][3]);
        }
    }

    // Interleaved 4-lane warp_sum for l0, l1.
    {
        float t0 = __shfl_xor_sync(FullMask, l0, 2, 4);
        float t1 = __shfl_xor_sync(FullMask, l1, 2, 4);
        l0 += t0;
        l1 += t1;
        t0 = __shfl_xor_sync(FullMask, l0, 1, 4);
        t1 = __shfl_xor_sync(FullMask, l1, 1, 4);
        l0 += t0;
        l1 += t1;
    }
    // l is 448 * sum(P); acc is (448^2 / vamax) * sum(P * V), so (acc * vamax) / (l * 448) = O.
    const float inv_l0       = l0 > 0.0f ? __frcp_rn(l0 * kVisionFp8PScale) : 0.0f;
    const float inv_l1       = l1 > 0.0f ? __frcp_rn(l1 * kVisionFp8PScale) : 0.0f;
    const float* column_amax = vamax + static_cast<std::int64_t>(head) * VColumns;
    const bool live_q0       = query0 < tile.end;
    const bool live_q1       = query1 < tile.end;
    const std::int64_t out_row0 = (static_cast<std::int64_t>(query0) * gridDim.y + head) * D;
    const std::int64_t out_row1 = (static_cast<std::int64_t>(query1) * gridDim.y + head) * D;
    float2 amax_v[PVNt];
#pragma unroll
    for (int n = 0; n < PVNt; ++n) {
        const int d0 = n * 8 + 2 * lid;
        amax_v[n]    = (d0 < D) ? load_ldg<float2>(column_amax + d0) : make_float2(0.0f, 0.0f);
    }
#pragma unroll
    for (int n = 0; n < PVNt; ++n) {
        const int d0 = n * 8 + 2 * lid;
        if (d0 >= D) { continue; }
        if (live_q0) {
            store_vec(&out[out_row0 + d0],
                      pack_bf16x2(acc[n][0] * (amax_v[n].x * inv_l0),
                                  acc[n][1] * (amax_v[n].y * inv_l0)));
        }
        if (live_q1) {
            store_vec(&out[out_row1 + d0],
                      pack_bf16x2(acc[n][2] * (amax_v[n].x * inv_l1),
                                  acc[n][3] * (amax_v[n].y * inv_l1)));
        }
    }
}

// ---- operand preparation ------------------------------------------------------------------
//
// Inputs are BF16 rows, d contiguous, heads `stride_h` and tokens `stride_t` elements apart (the
// tower's packed QKV). Rows are written head-major ([head][token]) so the attention kernel reads
// one head's plane contiguously.

template <int D>
__device__ __forceinline__ void vision_fp8_load_row(const __nv_bfloat16* src, float (&v)[D]) {
#pragma unroll
    for (int c = 0; c < D / 8; ++c) {
        const uint4 packed = reinterpret_cast<const uint4*>(src)[c];
        const auto* pairs  = reinterpret_cast<const __nv_bfloat162*>(&packed);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f       = __bfloat1622float2(pairs[p]);
            v[c * 8 + 2 * p]     = f.x;
            v[c * 8 + 2 * p + 1] = f.y;
        }
    }
}

/// Q and K: for the packed D=96, heads=16, 256-thread fast path, 4 threads cooperate per
/// (token, head) row (64-byte coalesced reads, warp-shuffle amax, packed bf16x2 abs/max),
/// transposing through 13 KiB SMEM in two 8-token batches (up to 6 CTAs/SM) so global q8/k8
/// writes are 768 B contiguous per head and sq/sk writes are 32 B contiguous per head. Arbitrary
/// heads/D and boundary/tail blocks take the low-register streaming fallback.
template <int D>
__global__ void vision_fp8_prepare_qk_kernel(const __nv_bfloat16* __restrict__ q,
                                             const __nv_bfloat16* __restrict__ k,
                                             std::int64_t stride_h, std::int64_t stride_t,
                                             std::int32_t heads, std::int32_t patches,
                                             std::uint8_t* __restrict__ q8, std::uint8_t* __restrict__ k8,
                                             float* __restrict__ sq, float* __restrict__ sk) {
    constexpr int RowBytes  = kVisionFp8RowBytes<D>;
    const std::int64_t base = static_cast<std::int64_t>(blockIdx.x) * blockDim.x;
    const std::int64_t rows = static_cast<std::int64_t>(heads) * patches;

    if constexpr (D == 96) {
        const bool in_q = (base + 256 <= rows);
        const bool in_k = (base >= rows) && (base + 256 <= 2 * rows);
        if (blockDim.x == 256 && heads == 16 && (in_q || in_k)) {
            const std::int64_t rel = in_k ? (base - rows) : base;
            if ((rel & 15) == 0) {
                constexpr int HeadStride = 8 * 96 + 32; // 800 B: +8 banks per head
                __shared__ __align__(16) std::uint8_t qk_smem[16 * HeadStride];
                __shared__ float s_smem[16 * 8];
                const int tid                 = static_cast<int>(threadIdx.x);
                const int sub                 = tid & 3;
                const int row_in_iter         = tid >> 2;
                const int h_load              = row_in_iter & 15;
                const int tok_sub             = row_in_iter >> 4;
                const int tok0                = static_cast<int>(rel >> 4);
                const __nv_bfloat16* src_base = (in_k ? k : q) + static_cast<std::int64_t>(tok0) * stride_t;
                std::uint8_t* dst_base        = in_k ? k8 : q8;
                float* s_dst_base             = in_k ? sk : sq;

#pragma unroll
                for (int batch = 0; batch < 2; ++batch) {
                    const int tok_batch0 = tok0 + batch * 8;
#pragma unroll
                    for (int it = 0; it < 2; ++it) {
                        const int t_local       = it * 4 + tok_sub;
                        const __nv_bfloat16* rp = src_base +
                                                  static_cast<std::int64_t>(batch * 8 + t_local) * stride_t +
                                                  static_cast<std::int64_t>(h_load) * stride_h + sub * 8;
                        const uint4 v0 = load_ldg<uint4>(rp);
                        const uint4 v1 = load_ldg<uint4>(rp + 32);
                        const uint4 v2 = load_ldg<uint4>(rp + 64);
                        __nv_bfloat162 m2 = vision_fp8_hmax2(vision_fp8_abs_bf16x2(v0.x),
                                                             vision_fp8_abs_bf16x2(v0.y));
                        m2 = vision_fp8_hmax2(m2, vision_fp8_hmax2(vision_fp8_abs_bf16x2(v0.z),
                                                                   vision_fp8_abs_bf16x2(v0.w)));
                        m2 = vision_fp8_hmax2(m2, vision_fp8_hmax2(vision_fp8_abs_bf16x2(v1.x),
                                                                   vision_fp8_abs_bf16x2(v1.y)));
                        m2 = vision_fp8_hmax2(m2, vision_fp8_hmax2(vision_fp8_abs_bf16x2(v1.z),
                                                                   vision_fp8_abs_bf16x2(v1.w)));
                        m2 = vision_fp8_hmax2(m2, vision_fp8_hmax2(vision_fp8_abs_bf16x2(v2.x),
                                                                   vision_fp8_abs_bf16x2(v2.y)));
                        m2 = vision_fp8_hmax2(m2, vision_fp8_hmax2(vision_fp8_abs_bf16x2(v2.z),
                                                                   vision_fp8_abs_bf16x2(v2.w)));
                        const float2 mf = __bfloat1622float2(m2);
                        float amax      = fmaxf(mf.x, mf.y);
                        amax            = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, 4));
                        amax            = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 4));
                        const float scale   = amax > 0.0f ? amax * (1.0f / 448.0f) : 1.0f;
                        const float inverse = 1.0f / scale;
                        if (sub == 0) { s_smem[h_load * 8 + t_local] = scale; }
                        std::uint8_t* sp = qk_smem + h_load * HeadStride + t_local * 96 + sub * 8;
                        *reinterpret_cast<uint2*>(sp)      = vision_fp8_quant8_qk(v0, inverse);
                        *reinterpret_cast<uint2*>(sp + 32) = vision_fp8_quant8_qk(v1, inverse);
                        *reinterpret_cast<uint2*>(sp + 64) = vision_fp8_quant8_qk(v2, inverse);
                    }
                    __syncthreads();
#pragma unroll
                    for (int s = 0; s < 3; ++s) {
                        const int idx   = s * 256 + tid;
                        const int h     = idx / 48;
                        const int o     = idx - h * 48;
                        const uint4 val = *reinterpret_cast<const uint4*>(qk_smem + h * HeadStride + o * 16);
                        *reinterpret_cast<uint4*>(
                            dst_base + (static_cast<std::int64_t>(h) * patches + tok_batch0) * 96 + o * 16) = val;
                    }
                    if (tid < 128) {
                        const int h = tid >> 3;
                        const int t = tid & 7;
                        s_dst_base[static_cast<std::int64_t>(h) * patches + tok_batch0 + t] = s_smem[tid];
                    }
                    if (batch == 0) { __syncthreads(); }
                }
                return;
            }
        }
    }

    const std::int64_t item = base + threadIdx.x;
    if (item >= 2 * rows) { return; }
    const bool is_k              = item >= rows;
    const std::int64_t index     = is_k ? item - rows : item;
    const int token              = static_cast<int>(index / heads);
    const int head               = static_cast<int>(index - static_cast<std::int64_t>(token) * heads);
    const __nv_bfloat16* row_src = (is_k ? k : q) + static_cast<std::int64_t>(head) * stride_h +
                                   static_cast<std::int64_t>(token) * stride_t;
    __nv_bfloat162 m2 = vision_fp8_zero_bf16x2();
#pragma unroll
    for (int c = 0; c < D / 8; ++c) {
        const uint4 v = load_ldg<uint4>(row_src + c * 8);
        m2 = vision_fp8_hmax2(m2, vision_fp8_hmax2(vision_fp8_abs_bf16x2(v.x),
                                                   vision_fp8_abs_bf16x2(v.y)));
        m2 = vision_fp8_hmax2(m2, vision_fp8_hmax2(vision_fp8_abs_bf16x2(v.z),
                                                   vision_fp8_abs_bf16x2(v.w)));
    }
    const float2 mf        = __bfloat1622float2(m2);
    const float amax       = fmaxf(mf.x, mf.y);
    const float scale      = amax > 0.0f ? amax * (1.0f / 448.0f) : 1.0f;
    const float inverse    = 1.0f / scale;
    const std::int64_t row = static_cast<std::int64_t>(head) * patches + token;
    std::uint8_t* dst      = (is_k ? k8 : q8) + row * RowBytes;
#pragma unroll
    for (int c = 0; c < D / 8; ++c) {
        const uint4 v                          = load_ldg<uint4>(row_src + c * 8);
        *reinterpret_cast<uint2*>(dst + c * 8) = vision_fp8_quant8_qk(v, inverse);
    }
    if constexpr (RowBytes > D) {
#pragma unroll
        for (int off = D; off < RowBytes; off += 8) {
            *reinterpret_cast<uint2*>(dst + off) = make_uint2(0u, 0u);
        }
    }
    (is_k ? sk : sq)[row] = scale;
}

/// RoPE and Q's and K's e4m3 rounding in one pass, for a tower whose rotation is the fixed
/// Vision2D (D = 72) or Vision2D64 (D = 64) one: each row is rotated exactly as rope_fixed_kernel
/// rotates it -- the same coefficients (fixed_sincos), the same explicitly rounded pair rotation
/// (rope_rotated_first/_second), each value rounded to BF16 as that kernel's store rounds it --
/// and then quantized exactly as vision_fp8_prepare_qk_kernel quantizes, so the codes and scales
/// are bit for bit the two kernels'. The BF16 rotation is never written: only the e4m3 attention
/// reads Q and K. A block takes `tokens_per_block` tokens, their coefficients computed once in
/// shared memory (2 x D/2 floats per token) and shared by the token's 2 x `heads` rows.
template <int D>
__global__ void vision_fp8_rope_qk_kernel(const std::int32_t* __restrict__ positions,
                                          const __nv_bfloat16* __restrict__ q,
                                          const __nv_bfloat16* __restrict__ k,
                                          std::int64_t stride_h, std::int64_t stride_t,
                                          std::int32_t heads, std::int32_t patches,
                                          std::int32_t tokens_per_block,
                                          std::uint8_t* __restrict__ q8, std::uint8_t* __restrict__ k8,
                                          float* __restrict__ sq, float* __restrict__ sk) {
    static_assert(D == 72 || D == 64, "the fixed vision rotations are 72 and 64 wide");
    constexpr RopeKernelMode Mode = D == 72 ? RopeKernelMode::Vision2D : RopeKernelMode::Vision2D64;
    constexpr int Half     = D / 2;
    constexpr int RowBytes = kVisionFp8RowBytes<D>;
    extern __shared__ float rope_coefficients[]; // [token][pair] (cos, sin)
    const int token0 = static_cast<int>(blockIdx.x) * tokens_per_block;
    for (int i = static_cast<int>(threadIdx.x); i < tokens_per_block * Half; i += static_cast<int>(blockDim.x)) {
        const int t     = i / Half;
        const int pair  = i - t * Half;
        const int token = token0 + t;
        float sine = 0.0f, cosine = 1.0f;
        if (token < patches) { fixed_sincos<Mode>(positions, patches, token, pair, &sine, &cosine); }
        rope_coefficients[2 * i]     = cosine;
        rope_coefficients[2 * i + 1] = sine;
    }
    __syncthreads();
    const int per_token = 2 * heads;
    const int t         = static_cast<int>(threadIdx.x) / per_token;
    const int r         = static_cast<int>(threadIdx.x) - t * per_token;
    const int token     = token0 + t;
    if (t >= tokens_per_block || token >= patches) { return; }
    const bool is_k = r >= heads;
    const int head  = is_k ? r - heads : r;
    float x[D];
    vision_fp8_load_row<D>((is_k ? k : q) + head * stride_h + static_cast<std::int64_t>(token) * stride_t, x);
    const float* cs = rope_coefficients + 2 * t * Half;
#pragma unroll
    for (int e = 0; e < Half; ++e) {
        const float c      = cs[2 * e];
        const float sn     = cs[2 * e + 1];
        const float first  = x[e];
        const float second = x[e + Half];
        x[e]        = __bfloat162float(__float2bfloat16_rn(rope_rotated_first(first, second, c, sn)));
        x[e + Half] = __bfloat162float(__float2bfloat16_rn(rope_rotated_second(first, second, c, sn)));
    }
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < D; ++i) { amax = fmaxf(amax, fabsf(x[i])); }
    const float scale   = amax > 0.0f ? amax * (1.0f / 448.0f) : 1.0f;
    const float inverse = 1.0f / scale;
    uint4 codes[RowBytes / 16];
    auto* pairs = reinterpret_cast<__nv_fp8x2_storage_t*>(codes);
#pragma unroll
    for (int p = 0; p < RowBytes / 2; ++p) {
        pairs[p] = 2 * p < D ? __nv_cvt_float2_to_fp8x2(make_float2(x[2 * p] * inverse, x[2 * p + 1] * inverse),
                                                       __NV_SATFINITE, __NV_E4M3)
                             : static_cast<__nv_fp8x2_storage_t>(0);
    }
    const std::int64_t row = static_cast<std::int64_t>(head) * patches + token;
    auto* dst = reinterpret_cast<uint4*>((is_k ? k8 : q8) + row * RowBytes);
#pragma unroll
    for (int c = 0; c < RowBytes / 16; ++c) { dst[c] = codes[c]; }
    (is_k ? sk : sq)[row] = scale;
}

/// V's per-(head, channel) amax: a block per `tokens_per_block` tokens, thread t the t-th run of
/// eight channels of a token's V row (all heads), so each token's row is read contiguously. Uses
/// packed bf16x2 abs/max and ld.global.nc.v4.u32 with 4-way unroll, then reads the current L2
/// amax via ld.global.cg.v4.s32 and emits fire-and-forget red.relaxed.gpu.global.max.s32 only
/// for channels that exceed it (cutting atomic traffic sharply). `amax` holds non-negative floats
/// as their bits, from zero.
template <int D>
__global__ void vision_fp8_v_amax_kernel(const __nv_bfloat16* __restrict__ v, std::int64_t stride_h,
                                         std::int64_t stride_t, std::int32_t heads,
                                         std::int32_t patches, std::int32_t tokens_per_block,
                                         float* __restrict__ amax) {
    const int t = static_cast<int>(threadIdx.x);
    if (t >= heads * (D / 8)) { return; }
    const int head           = t / (D / 8);
    const int chunk          = t - head * (D / 8);
    const int begin          = static_cast<int>(blockIdx.x) * tokens_per_block;
    const int end            = min(patches, begin + tokens_per_block);
    const int n_tok          = end - begin;
    const __nv_bfloat16* p   = v + static_cast<std::int64_t>(head) * stride_h + chunk * 8 +
                               static_cast<std::int64_t>(begin) * stride_t;

    __nv_bfloat162 m0 = vision_fp8_zero_bf16x2();
    __nv_bfloat162 m1 = vision_fp8_zero_bf16x2();
    __nv_bfloat162 m2 = vision_fp8_zero_bf16x2();
    __nv_bfloat162 m3 = vision_fp8_zero_bf16x2();
    int token = 0;
    for (; token + 4 <= n_tok; token += 4, p += 4 * stride_t) {
        const uint4 v0 = load_ldg<uint4>(p);
        const uint4 v1 = load_ldg<uint4>(p + stride_t);
        const uint4 v2 = load_ldg<uint4>(p + 2 * stride_t);
        const uint4 v3 = load_ldg<uint4>(p + 3 * stride_t);
        m0 = vision_fp8_hmax2(m0, vision_fp8_hmax2(vision_fp8_abs_bf16x2(v0.x),
                                                   vision_fp8_abs_bf16x2(v1.x)));
        m1 = vision_fp8_hmax2(m1, vision_fp8_hmax2(vision_fp8_abs_bf16x2(v0.y),
                                                   vision_fp8_abs_bf16x2(v1.y)));
        m2 = vision_fp8_hmax2(m2, vision_fp8_hmax2(vision_fp8_abs_bf16x2(v0.z),
                                                   vision_fp8_abs_bf16x2(v1.z)));
        m3 = vision_fp8_hmax2(m3, vision_fp8_hmax2(vision_fp8_abs_bf16x2(v0.w),
                                                   vision_fp8_abs_bf16x2(v1.w)));
        m0 = vision_fp8_hmax2(m0, vision_fp8_hmax2(vision_fp8_abs_bf16x2(v2.x),
                                                   vision_fp8_abs_bf16x2(v3.x)));
        m1 = vision_fp8_hmax2(m1, vision_fp8_hmax2(vision_fp8_abs_bf16x2(v2.y),
                                                   vision_fp8_abs_bf16x2(v3.y)));
        m2 = vision_fp8_hmax2(m2, vision_fp8_hmax2(vision_fp8_abs_bf16x2(v2.z),
                                                   vision_fp8_abs_bf16x2(v3.z)));
        m3 = vision_fp8_hmax2(m3, vision_fp8_hmax2(vision_fp8_abs_bf16x2(v2.w),
                                                   vision_fp8_abs_bf16x2(v3.w)));
    }
    for (; token < n_tok; ++token, p += stride_t) {
        const uint4 v0 = load_ldg<uint4>(p);
        m0 = vision_fp8_hmax2(m0, vision_fp8_abs_bf16x2(v0.x));
        m1 = vision_fp8_hmax2(m1, vision_fp8_abs_bf16x2(v0.y));
        m2 = vision_fp8_hmax2(m2, vision_fp8_abs_bf16x2(v0.z));
        m3 = vision_fp8_hmax2(m3, vision_fp8_abs_bf16x2(v0.w));
    }

    const float2 f0 = __bfloat1622float2(m0);
    const float2 f1 = __bfloat1622float2(m1);
    const float2 f2 = __bfloat1622float2(m2);
    const float2 f3 = __bfloat1622float2(m3);
    const int mi0   = __float_as_int(f0.x);
    const int mi1   = __float_as_int(f0.y);
    const int mi2   = __float_as_int(f1.x);
    const int mi3   = __float_as_int(f1.y);
    const int mi4   = __float_as_int(f2.x);
    const int mi5   = __float_as_int(f2.y);
    const int mi6   = __float_as_int(f3.x);
    const int mi7   = __float_as_int(f3.y);

    int* out      = reinterpret_cast<int*>(amax) + head * kVisionFp8VColumns<D> + chunk * 8;
    const int4 c0 = vision_fp8_ldcg_int4(out);
    const int4 c1 = vision_fp8_ldcg_int4(out + 4);
    if (mi0 > c0.x) { vision_fp8_red_max_s32(out + 0, mi0); }
    if (mi1 > c0.y) { vision_fp8_red_max_s32(out + 1, mi1); }
    if (mi2 > c0.z) { vision_fp8_red_max_s32(out + 2, mi2); }
    if (mi3 > c0.w) { vision_fp8_red_max_s32(out + 3, mi3); }
    if (mi4 > c1.x) { vision_fp8_red_max_s32(out + 4, mi4); }
    if (mi5 > c1.y) { vision_fp8_red_max_s32(out + 5, mi5); }
    if (mi6 > c1.z) { vision_fp8_red_max_s32(out + 6, mi6); }
    if (mi7 > c1.w) { vision_fp8_red_max_s32(out + 7, mi7); }
}

/// V's codes: for the packed D=96, heads=16, 256-thread fast path, 4 threads cooperate per
/// (token, head) row across 16 tokens, computing the 24 reciprocal channel scales once per block
/// (16x fewer FP32 divisions), reading V in 64-byte coalesced chunks, transposing through
/// 24.5 KiB SMEM, and writing 1536 B contiguous per head to v8. Arbitrary heads/D and tail
/// blocks take the low-register streaming fallback.
template <int D>
__global__ void vision_fp8_prepare_v_kernel(const __nv_bfloat16* __restrict__ v, std::int64_t stride_h,
                                            std::int64_t stride_t, std::int32_t heads,
                                            std::int32_t patches, const float* __restrict__ amax,
                                            std::uint8_t* __restrict__ v8) {
    constexpr int RowBytes  = kVisionFp8RowBytes<D>;
    const std::int64_t base = static_cast<std::int64_t>(blockIdx.x) * blockDim.x;
    const std::int64_t rows = static_cast<std::int64_t>(heads) * patches;

    if constexpr (D == 96) {
        if (blockDim.x == 256 && heads == 16 && (base + 256 <= rows) && ((base & 15) == 0)) {
            constexpr int HeadStride = 16 * 96 + 32; // 1568 B: +8 banks per head
            __shared__ __align__(16) std::uint8_t v_smem[16 * HeadStride];
            const int tid         = static_cast<int>(threadIdx.x);
            const int sub         = tid & 3;
            const int row_in_iter = tid >> 2;
            const int h_load      = row_in_iter & 15;
            const int tok_sub     = row_in_iter >> 4;
            const int tok0        = static_cast<int>(base >> 4);

            const float* aptr = amax + static_cast<std::int64_t>(h_load) * kVisionFp8VColumns<96> + sub * 8;
            float inv[3][8];
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                const float4 a0 = load_ldg<float4>(aptr + c * 32);
                const float4 a1 = load_ldg<float4>(aptr + c * 32 + 4);
                inv[c][0]       = a0.x > 0.0f ? 448.0f / a0.x : 0.0f;
                inv[c][1]       = a0.y > 0.0f ? 448.0f / a0.y : 0.0f;
                inv[c][2]       = a0.z > 0.0f ? 448.0f / a0.z : 0.0f;
                inv[c][3]       = a0.w > 0.0f ? 448.0f / a0.w : 0.0f;
                inv[c][4]       = a1.x > 0.0f ? 448.0f / a1.x : 0.0f;
                inv[c][5]       = a1.y > 0.0f ? 448.0f / a1.y : 0.0f;
                inv[c][6]       = a1.z > 0.0f ? 448.0f / a1.z : 0.0f;
                inv[c][7]       = a1.w > 0.0f ? 448.0f / a1.w : 0.0f;
            }

            const __nv_bfloat16* src_base = v + static_cast<std::int64_t>(tok0) * stride_t +
                                            static_cast<std::int64_t>(h_load) * stride_h + sub * 8;
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int t_local       = it * 4 + tok_sub;
                const __nv_bfloat16* rp = src_base + static_cast<std::int64_t>(t_local) * stride_t;
                const uint4 v0          = load_ldg<uint4>(rp);
                const uint4 v1          = load_ldg<uint4>(rp + 32);
                const uint4 v2          = load_ldg<uint4>(rp + 64);
                std::uint8_t* sp        = v_smem + h_load * HeadStride + t_local * 96 + sub * 8;
                *reinterpret_cast<uint2*>(sp)      = vision_fp8_quant8_v(v0, inv[0]);
                *reinterpret_cast<uint2*>(sp + 32) = vision_fp8_quant8_v(v1, inv[1]);
                *reinterpret_cast<uint2*>(sp + 64) = vision_fp8_quant8_v(v2, inv[2]);
            }
            __syncthreads();
#pragma unroll
            for (int s = 0; s < 6; ++s) {
                const int idx   = s * 256 + tid;
                const int h     = idx / 96;
                const int o     = idx - h * 96;
                const uint4 val = *reinterpret_cast<const uint4*>(v_smem + h * HeadStride + o * 16);
                *reinterpret_cast<uint4*>(
                    v8 + (static_cast<std::int64_t>(h) * patches + tok0) * 96 + o * 16) = val;
            }
            return;
        }
    }

    const std::int64_t index = base + threadIdx.x;
    if (index >= rows) { return; }
    const int token              = static_cast<int>(index / heads);
    const int head               = static_cast<int>(index - static_cast<std::int64_t>(token) * heads);
    const __nv_bfloat16* row_src = v + static_cast<std::int64_t>(head) * stride_h +
                                   static_cast<std::int64_t>(token) * stride_t;
    const float* column = amax + static_cast<std::int64_t>(head) * kVisionFp8VColumns<D>;
    std::uint8_t* dst   = v8 + (static_cast<std::int64_t>(head) * patches + token) * RowBytes;
#pragma unroll
    for (int c = 0; c < D / 8; ++c) {
        const uint4 x   = load_ldg<uint4>(row_src + c * 8);
        const float4 a0 = load_ldg<float4>(column + c * 8);
        const float4 a1 = load_ldg<float4>(column + c * 8 + 4);
        const float inv[8] = {
            a0.x > 0.0f ? 448.0f / a0.x : 0.0f, a0.y > 0.0f ? 448.0f / a0.y : 0.0f,
            a0.z > 0.0f ? 448.0f / a0.z : 0.0f, a0.w > 0.0f ? 448.0f / a0.w : 0.0f,
            a1.x > 0.0f ? 448.0f / a1.x : 0.0f, a1.y > 0.0f ? 448.0f / a1.y : 0.0f,
            a1.z > 0.0f ? 448.0f / a1.z : 0.0f, a1.w > 0.0f ? 448.0f / a1.w : 0.0f,
        };
        *reinterpret_cast<uint2*>(dst + c * 8) = vision_fp8_quant8_v(x, inv);
    }
    if constexpr (RowBytes > D) {
#pragma unroll
        for (int off = D; off < RowBytes; off += 8) {
            *reinterpret_cast<uint2*>(dst + off) = make_uint2(0u, 0u);
        }
    }
}

} // namespace sinfer::ops
