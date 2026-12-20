#pragma once

// Warp-specialized NVFP4 dense prefill kernel for HeadDim=128, GroupSize=16 (Muse-Glimmer-1.5).
//
// Adapts the mbarrier producer-consumer structure and swizzled FP16 tile ring from
// jesdga95/basalt (MIT): src/models/museglimmer/kernels/attn_prompt.cu
// Key differences for Lumenfold SM120:
//   - Reads Lumenfold paged NVFP4 KV cache directly via cp.async (64-token pages, no TMA setup).
//   - Producer warp decodes E2M1 x E4M3 ONCE per tile using hardware `cvt.rn.f16x2.e2m1x2` +
//     `__hmul2` into a 128-byte XOR-swizzled FP16 ring; consumer warps execute zero dequant ops
//     and zero block barriers inside the K/V loop.
//   - Q lives strictly in registers (0 B Q SMEM); optional per-tile FP16 MMA accumulation
//     (`TileAccumF16=true`) doubles SM120 Tensor Core peak (209 -> 419 TFLOPs) while keeping the
//     online softmax running numerator `o`, max `m`, and denominator `l` in exact FP32.

#include "core/device.h"
#include "ops/kernel/func_attribute.cuh"
#include "ops/kernel/nvfp4_kv.h"
#include "ops/kernel/paged_kv_address.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <math_constants.h>

#include <cstdint>

namespace sinfer::ops::detail {

__device__ __forceinline__ unsigned ws_su32(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void ws_bar_init(std::uint64_t* b, unsigned count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(ws_su32(b)), "r"(count));
}

__device__ __forceinline__ void ws_bar_arrive(std::uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(ws_su32(b)) : "memory");
}

__device__ __forceinline__ void ws_bar_wait(std::uint64_t* b, unsigned parity) {
    asm volatile(
        "{\n .reg .pred p;\n WS_W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
        " @!p bra WS_W_%=;\n}\n" ::"r"(ws_su32(b)),
        "r"(parity)
        : "memory");
}

__device__ __forceinline__ void ws_ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3,
                                         const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(ws_su32(p)));
}

__device__ __forceinline__ void ws_ldsm4t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3,
                                          const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(ws_su32(p)));
}

__device__ __forceinline__ void ws_mma_f32(float (&c)[4], const unsigned (&a)[4], unsigned b0,
                                           unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ws_mma_f16(unsigned (&c)[2], const unsigned (&a)[4], unsigned b0,
                                           unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, "
        "{%0,%1};\n"
        : "+r"(c[0]), "+r"(c[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float ws_ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ws_qmax(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}

__device__ __forceinline__ float ws_qsum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}

template <int kKeys>
__device__ __forceinline__ int ws_sw(int r, int c) {
    return (c >> 6) * kKeys * 64 + r * 64 + ((((c & 63) >> 3) ^ (r & 7)) << 3) + (c & 7);
}

__device__ __forceinline__ uint4 ws_kv4_decode8_hw(std::uint32_t codes, std::uint8_t scale_byte) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    const std::uint16_t raw2 =
        static_cast<std::uint16_t>(scale_byte) | (static_cast<std::uint16_t>(scale_byte) << 8);
    const __half2_raw shr =
        __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw2), __NV_E4M3);
    const __half2 sc2 = *reinterpret_cast<const __half2*>(&shr);
    unsigned h0, h1, h2, h3;
    asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3; }"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
        : "r"(codes));
    const __half2 m0 = __hmul2(*reinterpret_cast<const __half2*>(&h0), sc2);
    const __half2 m1 = __hmul2(*reinterpret_cast<const __half2*>(&h1), sc2);
    const __half2 m2 = __hmul2(*reinterpret_cast<const __half2*>(&h2), sc2);
    const __half2 m3 = __hmul2(*reinterpret_cast<const __half2*>(&h3), sc2);
    return make_uint4(*reinterpret_cast<const unsigned*>(&m0),
                      *reinterpret_cast<const unsigned*>(&m1),
                      *reinterpret_cast<const unsigned*>(&m2),
                      *reinterpret_cast<const unsigned*>(&m3));
#else
    const float s = __half2float(__half(__nv_cvt_fp8_to_halfraw(scale_byte, __NV_E4M3)));
    __half2 h[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const std::uint8_t b = static_cast<std::uint8_t>((codes >> (8 * e)) & 0xFFu);
        const auto lut = [](unsigned c) {
            constexpr float kM[8] = {0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F};
            return (c & 8u) ? -kM[c & 7u] : kM[c & 7u];
        };
        h[e] = __floats2half2_rn(lut(b & 15u) * s, lut(b >> 4) * s);
    }
    return *reinterpret_cast<uint4*>(h);
#endif
}

template <int kConsumers, int kKeys, int kStages, int kRawStages>
struct Nvfp4D128WsCfg {
    static constexpr int kHD        = 128;
    static constexpr int kCodeBytes = 64; // HD / 2
    static constexpr int kScaleBytes = 8; // HD / 16
    static constexpr int kThreads   = (kConsumers + 1) * 32;
    static constexpr int kStage     = 2 * kKeys * kHD * 2; // K + V FP16 tiles
    static constexpr int kRawCodes  = 2 * kKeys * kCodeBytes;
    static constexpr int kRaw       = kRawCodes + 2 * kKeys * kScaleBytes;
    static constexpr int kRawAt     = kStages * kStage;
    static constexpr int kBarAt     = (kRawAt + kRawStages * kRaw + 15) & ~15;
    static constexpr std::size_t kSmemBytes =
        static_cast<std::size_t>(kBarAt) + (2 * kStages) * sizeof(std::uint64_t);
    static_assert(kKeys == 32); // fits exactly inside one 64-token KV page (no split!)
    static_assert(kSmemBytes <= 99 * 1024);
};

// Consumer warps hold 16 (head, token) rows each; for G=16, 1 consumer warp = 1 token across all
// 16 query heads of 1 KV head. With kConsumers=8, 1 CTA covers 8 tokens x 16 heads = 128 rows.
template <int kConsumers, int kKeys, int kStages, int kRawStages, bool TileAccumF16>
__global__ __launch_bounds__(Nvfp4D128WsCfg<kConsumers, kKeys, kStages, kRawStages>::kThreads, 1)
void nvfp4_d128_ws_attend_kernel(const __nv_bfloat16* __restrict__ q,
                                 const std::int32_t* __restrict__ positions,
                                 const std::int32_t* __restrict__ valid_columns,
                                 const std::int32_t* __restrict__ table_rows,
                                 const std::int32_t* __restrict__ block_tables,
                                 const std::uint8_t* __restrict__ k_codes,
                                 const std::uint8_t* __restrict__ v_codes,
                                 const std::uint8_t* __restrict__ k_scales,
                                 const std::uint8_t* __restrict__ v_scales,
                                 __nv_bfloat16* __restrict__ out,
                                 int q_heads, int kv_heads, int width, int batch,
                                 int table_stride, int sliding_window, float scale) {
    using C                     = Nvfp4D128WsCfg<kConsumers, kKeys, kStages, kRawStages>;
    constexpr int HD            = C::kHD;
    constexpr int KS            = HD / 16; // 8
    constexpr int NT            = HD / 8;  // 16
    constexpr int NK            = kKeys / 8; // 4
    constexpr int G             = 16;
    constexpr int kTokensPerCta = kConsumers;
    constexpr float kLog2E      = 1.4426950408889634F;

    extern __shared__ __align__(1024) std::uint8_t sm[];
    auto* full  = reinterpret_cast<std::uint64_t*>(sm + C::kBarAt);
    auto* empty = full + kStages;

    const int tid       = static_cast<int>(threadIdx.x);
    const int wp        = tid >> 5;
    const int lane      = tid & 31;
    const int g         = lane >> 2;
    const int t         = lane & 3;
    const int tok_block = static_cast<int>(blockIdx.x);
    const int kv_head   = static_cast<int>(blockIdx.y);
    const int batch_row = static_cast<int>(blockIdx.z);
    const int t_start   = tok_block * kTokensPerCta;
    const int valid_tok = valid_columns != nullptr ? valid_columns[batch_row] : width;

    if (tid == 0) {
        for (int i = 0; i < kStages; ++i) {
            ws_bar_init(full + i, 32);
            ws_bar_init(empty + i, kConsumers);
        }
    }
    __syncthreads();

    // Zero out-of-range tail columns early if past valid_tok.
    if (t_start >= valid_tok) {
        const int tok_end = min(t_start + kTokensPerCta, width);
        for (int row = wp; row < (tok_end - t_start) * G; row += (kConsumers + 1)) {
            const int lt = row / G, lh = row % G;
            const std::int64_t ob =
                (((static_cast<std::int64_t>(batch_row) * width + t_start + lt) * q_heads +
                  kv_head * G + lh) *
                 HD) +
                lane * 4;
            *reinterpret_cast<uint2*>(out + ob) = make_uint2(0, 0);
        }
        return;
    }

    const int active_tok = min(kTokensPerCta, valid_tok - t_start);
    int p_first = positions[batch_row * width + t_start];
    int p_last  = p_first;
    for (int it = 1; it < active_tok; ++it) {
        const int pv = positions[batch_row * width + t_start + it];
        p_first      = min(p_first, pv);
        p_last       = max(p_last, pv);
    }
    const int key_min    = sliding_window > 0 ? max(0, p_first + 1 - sliding_window) : 0;
    const int t0         = key_min / kKeys;
    const int t1         = p_last / kKeys;
    const int table_row  = table_rows != nullptr ? table_rows[batch_row] : 0;
    const std::int32_t* block_table =
        block_tables + static_cast<std::int64_t>(table_row) * table_stride;

    // Dedicated producer/converter warp: pipelines raw cp.async loads + hardware E2M1->FP16 decode.
    if (wp == kConsumers) {
        auto fetch_raw = [&](int tile_idx, int rslot) {
            const int k0   = tile_idx * kKeys;
            const int page = paged_kv_physical_page(block_table, k0);
            const std::int64_t kbase_c =
                (static_cast<std::int64_t>(page) * kv_heads + kv_head) * kPagedKVPageSize *
                    C::kCodeBytes +
                static_cast<std::int64_t>(k0 & kPagedKVPageMask) * C::kCodeBytes;
            const std::int64_t kbase_s =
                (static_cast<std::int64_t>(page) * kv_heads + kv_head) * kPagedKVPageSize *
                    C::kScaleBytes +
                static_cast<std::int64_t>(k0 & kPagedKVPageMask) * C::kScaleBytes;
            std::uint8_t* raw_k_c = sm + C::kRawAt + rslot * C::kRaw;
            std::uint8_t* raw_v_c = raw_k_c + kKeys * C::kCodeBytes;
            std::uint8_t* raw_k_s = raw_k_c + C::kRawCodes;
            std::uint8_t* raw_v_s = raw_k_s + kKeys * C::kScaleBytes;
            const unsigned kc_s   = ws_su32(raw_k_c);
            const unsigned vc_s   = ws_su32(raw_v_c);
            const unsigned ks_s   = ws_su32(raw_k_s);
            const unsigned vs_s   = ws_su32(raw_v_s);
            // 32 keys * 64 B = 2048 B = 128 x 16B chunks = 4 iterations across 32 lanes.
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int off = (it * 32 + lane) * 16;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(kc_s + off),
                             "l"(k_codes + kbase_c + off));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(vc_s + off),
                             "l"(v_codes + kbase_c + off));
            }
            // 32 keys * 8 B = 256 B = 32 x 8B chunks (1 per lane!).
            const int soff = lane * 8;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(ks_s + soff),
                         "l"(k_scales + kbase_s + soff));
            asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(vs_s + soff),
                         "l"(v_scales + kbase_s + soff));
            asm volatile("cp.async.commit_group;\n");
        };

        auto convert_tile = [&](int rslot, __half* dst_stage) {
            const std::uint8_t* raw = sm + C::kRawAt + rslot * C::kRaw;
            constexpr int per_row   = HD / 8; // 16 x uint4 (8 FP16 = 4 code bytes) per row
            constexpr int total     = 2 * kKeys * per_row;
#pragma unroll 4
            for (int x = lane; x < total; x += 32) {
                const int row = x / per_row;
                const int c   = x - row * per_row;
                const std::uint32_t codes =
                    *reinterpret_cast<const std::uint32_t*>(raw + row * C::kCodeBytes + 4 * c);
                const std::uint8_t sc = raw[C::kRawCodes + row * C::kScaleBytes + (c >> 1)];
                const uint4 out_vec   = ws_kv4_decode8_hw(codes, sc);
                const int part        = row >= kKeys;
                const int rr          = row - part * kKeys;
                *reinterpret_cast<uint4*>(dst_stage + part * kKeys * HD + ws_sw<kKeys>(rr, 8 * c)) =
                    out_vec;
            }
        };

        const int n_tiles = t1 - t0 + 1;
        int prefetched    = 0;
        for (; prefetched < kRawStages && prefetched < n_tiles; ++prefetched) {
            fetch_raw(t0 + prefetched, prefetched);
        }
        for (int i = 0; i < n_tiles; ++i) {
            const int pending = prefetched - i;
            if (pending == kRawStages) {
                asm volatile("cp.async.wait_group %0;\n" ::"n"(kRawStages - 1));
            } else if (pending == 2) {
                asm volatile("cp.async.wait_group 1;\n");
            } else {
                asm volatile("cp.async.wait_group 0;\n");
            }
            const int s = i % kStages;
            const int r = i % kRawStages;
            if (i >= kStages) { ws_bar_wait(empty + s, static_cast<unsigned>(((i / kStages) - 1) & 1)); }
            convert_tile(r, reinterpret_cast<__half*>(sm + s * C::kStage));
            ws_bar_arrive(full + s);
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            __syncwarp();
            if (prefetched < n_tiles) {
                fetch_raw(t0 + prefetched, r);
                ++prefetched;
            }
        }
        return;
    }

    // Consumer warps 0..kConsumers-1: each warp owns token (t_start + wp) across all G=16 heads.
    const bool warp_active = wp < active_tok;
    const int q_tok        = t_start + (warp_active ? wp : 0);
    const int q_pos        = positions[batch_row * width + q_tok];
    const int rhi          = q_pos;
    const int rlo          = sliding_window > 0 ? max(0, q_pos + 1 - sliding_window) : 0;

    // Load Q in FP32, apply power-of-2 per-row normalization when TileAccumF16 is enabled so
    // |q| <= 0.125 and Q*K^T stays strictly below FP16 max (65504) for any finite NVFP4 K.
    float q_tmp[KS][4][2];
    float q_max_pair[2] = {0.0F, 0.0F};
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int e  = r & 1;
            const int lh = g + 8 * e;
            const int d  = ks * 16 + 2 * t + (r >> 1) * 8;
            const std::int64_t qoff =
                ((static_cast<std::int64_t>(batch_row) * width + q_tok) * q_heads +
                 kv_head * G + lh) *
                    HD +
                d;
            const float2 v =
                __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(q + qoff));
            const float sx   = v.x * scale * kLog2E;
            const float sy   = v.y * scale * kLog2E;
            q_tmp[ks][r][0]  = sx;
            q_tmp[ks][r][1]  = sy;
            q_max_pair[e]    = fmaxf(q_max_pair[e], fmaxf(fabsf(sx), fabsf(sy)));
        }
    }
    float q_norm[2]     = {1.0F, 1.0F};
    float q_inv_norm[2] = {1.0F, 1.0F};
    if constexpr (TileAccumF16) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const float mx = ws_qmax(q_max_pair[e]);
            if (mx > 0.125F) {
                const float exp_shift = ceilf(log2f(mx * 8.0F));
                q_norm[e]             = exp2f(-exp_shift);
                q_inv_norm[e]         = exp2f(exp_shift);
            }
        }
    }
    unsigned qf[KS][4];
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int e      = r & 1;
            const __half2 hh = __floats2half2_rn(q_tmp[ks][r][0] * q_norm[e],
                                                 q_tmp[ks][r][1] * q_norm[e]);
            qf[ks][r]        = *reinterpret_cast<const unsigned*>(&hh);
        }
    }

    float o[NT][4];
#pragma unroll
    for (int i = 0; i < NT; ++i) { o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0F; }
    float m[2] = {-CUDART_INF_F, -CUDART_INF_F};
    float l[2] = {0.0F, 0.0F};

    auto keys_of = [&](int s) { return reinterpret_cast<const __half*>(sm + s * C::kStage); };

    auto compute_qk = [&](const __half* Kt, float (&score)[NK][4]) {
        if constexpr (TileAccumF16) {
            unsigned sh[NK][2] = {};
#pragma unroll
            for (int kb = 0; kb < kKeys / 16; ++kb) {
#pragma unroll
                for (int ks = 0; ks < KS; ++ks) {
                    unsigned b0, b1, b2, b3;
                    ws_ldsm4(b0, b1, b2, b3,
                             Kt + ws_sw<kKeys>(kb * 16 + (lane & 7) + ((lane >> 4) << 3),
                                               ks * 16 + ((lane >> 3) & 1) * 8));
                    ws_mma_f16(sh[2 * kb], qf[ks], b0, b1);
                    ws_mma_f16(sh[2 * kb + 1], qf[ks], b2, b3);
                }
            }
#pragma unroll
            for (int nt = 0; nt < NK; ++nt) {
                const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&sh[nt][0]));
                const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&sh[nt][1]));
                score[nt][0] = f01.x * q_inv_norm[0]; score[nt][1] = f01.y * q_inv_norm[0];
                score[nt][2] = f23.x * q_inv_norm[1]; score[nt][3] = f23.y * q_inv_norm[1];
            }
        } else {
#pragma unroll
            for (int kb = 0; kb < kKeys / 16; ++kb) {
#pragma unroll
                for (int ks = 0; ks < KS; ++ks) {
                    unsigned b0, b1, b2, b3;
                    ws_ldsm4(b0, b1, b2, b3,
                             Kt + ws_sw<kKeys>(kb * 16 + (lane & 7) + ((lane >> 4) << 3),
                                               ks * 16 + ((lane >> 3) & 1) * 8));
                    ws_mma_f32(score[2 * kb], qf[ks], b0, b1);
                    ws_mma_f32(score[2 * kb + 1], qf[ks], b2, b3);
                }
            }
        }
    };

    auto soft_pv = [&](int tile, const float (&score)[NK][4], const __half* Vt) {
        const int base = tile * kKeys;
        const bool full_tile = (base >= rlo) && (base + kKeys - 1 <= rhi);
        unsigned pa[kKeys / 16][4];
        float alpha[2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            float v[NK][2];
            float mx = -CUDART_INF_F;
            if (full_tile) {
#pragma unroll
                for (int nt = 0; nt < NK; ++nt) {
                    v[nt][0] = score[nt][2 * e];
                    v[nt][1] = score[nt][2 * e + 1];
                    mx       = fmaxf(mx, fmaxf(v[nt][0], v[nt][1]));
                }
            } else {
#pragma unroll
                for (int nt = 0; nt < NK; ++nt) {
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int key = base + nt * 8 + 2 * t + c;
                        const bool ok = warp_active && key >= rlo && key <= rhi;
                        v[nt][c]      = ok ? score[nt][2 * e + c] : -CUDART_INF_F;
                        mx            = fmaxf(mx, v[nt][c]);
                    }
                }
            }
            const float nm = fmaxf(m[e], ws_qmax(mx));
            alpha[e] = (m[e] == -CUDART_INF_F) ? 0.0F : (m[e] == nm ? 1.0F : ws_ex2(m[e] - nm));
            l[e] *= alpha[e];
            m[e] = nm;
            float bl = 0.0F;
#pragma unroll
            for (int nt = 0; nt < NK; ++nt) {
                const float p0 = (v[nt][0] > -CUDART_INF_F) ? ws_ex2(v[nt][0] - nm) : 0.0F;
                const float p1 = (v[nt][1] > -CUDART_INF_F) ? ws_ex2(v[nt][1] - nm) : 0.0F;
                bl += p0 + p1;
                const __half2 ph = __floats2half2_rn(p0, p1);
                pa[nt >> 1][e + ((nt & 1) << 1)] = *reinterpret_cast<const unsigned*>(&ph);
            }
            l[e] += bl;
        }
        if (__any_sync(0xffffffffu, alpha[0] != 1.0F || alpha[1] != 1.0F)) {
#pragma unroll
            for (int dt = 0; dt < NT; ++dt) {
                o[dt][0] *= alpha[0]; o[dt][1] *= alpha[0];
                o[dt][2] *= alpha[1]; o[dt][3] *= alpha[1];
            }
        }
        if constexpr (TileAccumF16) {
            unsigned th[NT][2] = {};
#pragma unroll
            for (int kb = 0; kb < kKeys / 16; ++kb) {
#pragma unroll
                for (int dt = 0; dt < NT; dt += 2) {
                    unsigned b0, b1, b2, b3;
                    ws_ldsm4t(b0, b1, b2, b3,
                              Vt + ws_sw<kKeys>(kb * 16 + (lane & 7) + ((lane >> 3) & 1) * 8,
                                                dt * 8 + (lane >> 4) * 8));
                    ws_mma_f16(th[dt], pa[kb], b0, b1);
                    ws_mma_f16(th[dt + 1], pa[kb], b2, b3);
                }
            }
#pragma unroll
            for (int dt = 0; dt < NT; ++dt) {
                const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&th[dt][0]));
                const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&th[dt][1]));
                o[dt][0] += f01.x; o[dt][1] += f01.y;
                o[dt][2] += f23.x; o[dt][3] += f23.y;
            }
        } else {
#pragma unroll
            for (int kb = 0; kb < kKeys / 16; ++kb) {
#pragma unroll
                for (int dt = 0; dt < NT; dt += 2) {
                    unsigned b0, b1, b2, b3;
                    ws_ldsm4t(b0, b1, b2, b3,
                              Vt + ws_sw<kKeys>(kb * 16 + (lane & 7) + ((lane >> 3) & 1) * 8,
                                                dt * 8 + (lane >> 4) * 8));
                    ws_mma_f32(o[dt], pa[kb], b0, b1);
                    ws_mma_f32(o[dt + 1], pa[kb], b2, b3);
                }
            }
        }
    };

    const int n_tiles = t1 - t0 + 1;
    float sc[NK][4]   = {};
    ws_bar_wait(full, 0);
    compute_qk(keys_of(0), sc);
    for (int i = 0; i < n_tiles; ++i) {
        const int s    = i % kStages;
        const int tile = t0 + i;
        float sn[NK][4] = {};
        if (i + 1 < n_tiles) {
            const int s1 = (i + 1) % kStages;
            ws_bar_wait(full + s1, static_cast<unsigned>(((i + 1) / kStages) & 1));
            compute_qk(keys_of(s1), sn);
        }
        soft_pv(tile, sc, keys_of(s) + kKeys * HD);
        __syncwarp();
        if (lane == 0) { ws_bar_arrive(empty + s); }
#pragma unroll
        for (int x = 0; x < NK; ++x) {
#pragma unroll
            for (int y = 0; y < 4; ++y) { sc[x][y] = sn[x][y]; }
        }
    }

    if (warp_active) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const float L   = ws_qsum(l[e]);
            const float inv = L > 0.0F ? (1.0F / L) : 0.0F;
            const int lh    = g + 8 * e;
            const std::int64_t out_base =
                ((static_cast<std::int64_t>(batch_row) * width + q_tok) * q_heads +
                 kv_head * G + lh) *
                    HD +
                2 * t;
#pragma unroll
            for (int dt = 0; dt < NT; ++dt) {
                const __nv_bfloat162 bh =
                    __floats2bfloat162_rn(o[dt][2 * e] * inv, o[dt][2 * e + 1] * inv);
                *reinterpret_cast<unsigned*>(out + out_base + dt * 8) =
                    *reinterpret_cast<const unsigned*>(&bh);
            }
        }
    }
    // Zero any tail columns beyond valid_tok owned by this CTA.
    if (!warp_active && t_start + wp < width) {
        const int tail_tok = t_start + wp;
        for (int lh = 0; lh < G; ++lh) {
            const std::int64_t ob =
                ((static_cast<std::int64_t>(batch_row) * width + tail_tok) * q_heads +
                 kv_head * G + lh) *
                    HD +
                lane * 4;
            *reinterpret_cast<uint2*>(out + ob) = make_uint2(0, 0);
        }
    }
}


inline void launch_nvfp4_d128_ws(const __nv_bfloat16* q, const std::int32_t* positions,
                                 const std::int32_t* valid_columns, const std::int32_t* table_rows,
                                 const std::int32_t* block_tables, const std::uint8_t* k_codes,
                                 const std::uint8_t* v_codes, const std::uint8_t* k_scales,
                                 const std::uint8_t* v_scales, __nv_bfloat16* out,
                                 int q_heads, int kv_heads, int width, int batch,
                                 int table_stride, int sliding_window, float scale,
                                 cudaStream_t stream) {
    using Cfg         = Nvfp4D128WsCfg<7, 32, 4, 3>;
    const auto kernel = nvfp4_d128_ws_attend_kernel<7, 32, 4, 3, true>;
    CUDA_CHECK(::sinfer::ops::set_func_attribute_per_device(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(Cfg::kSmemBytes)));
    CUDA_CHECK(::sinfer::ops::set_func_attribute_per_device(
        kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
    const dim3 grid(static_cast<unsigned>((width + 6) / 7), static_cast<unsigned>(kv_heads),
                    static_cast<unsigned>(batch));
    kernel<<<grid, Cfg::kThreads, Cfg::kSmemBytes, stream>>>(
        q, positions, valid_columns, table_rows, block_tables, k_codes, v_codes, k_scales, v_scales,
        out, q_heads, kv_heads, width, batch, table_stride, sliding_window, scale);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace sinfer::ops::detail
