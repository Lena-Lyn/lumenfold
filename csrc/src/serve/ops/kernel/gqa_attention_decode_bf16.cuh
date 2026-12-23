#pragma once

#include "api/ops/gqa_attention.h"

// sinfer::ops - split-KV GQA small-T attention, BF16 KV-cache partial kernel.
// Standalone from the int8 kernel (gqa_attention_decode_i8.cuh): shared scaffolding
// lives in gqa_attention_decode.cuh, but the body/append/load are not shared so the
// bf16 path can be tuned independently. Processes one KV head, one query-head
// subgroup, and one token tile; a reducer combines the split-local partials.

#include <cuda_bf16.h>
#include <math_constants.h>

#include "ops/kernel/fwht256.cuh"
#include "ops/kernel/gqa_attention_decode.cuh"
#include "ops/kernel/gqa_attention_kv_quant.cuh"
#include "ops/kernel/nvfp4_kv.h"
#include "ops/linear/nvfp4/nvfp4_codec.cuh"

#include <cstdint>


namespace sinfer::ops {

// CacheT selects the KV cache storage: __nv_bfloat16 for the full-precision
// cache, std::uint8_t for the e4m3 one. Only the append and the tile stage
// differ -- the codes are widened to bf16 on the way into shared memory, so the
// MMA path, the swizzle and the shared-memory budget are identical either way.
// Nvfp4=true (still byte codes, plus the scale-page arguments) widens group-16
// E2M1 in those same stage slots. The e4m3 and bf16 branches are not modified.
// That keeps this a bandwidth change rather than a second attention kernel,
// which is the distinction that matters: decode here runs at about half its
// KV-read roofline, so halving the bytes is the win, and the int8 cache needs
// its own kernel only because it feeds IMMA instead.
// QSA sparse selection (design/INFERENCE.md, phase 4): `block_mask` holds one bit per block of
// `SparseBlock` cells for every query column, and a key whose block bit is clear scores -inf.
// `Sparse == false` compiles to exactly the dense kernel.
// The resident e4m3 path's one-tile-ahead stage: chunk `tid + i * Threads` (8 codes of one key)
// of a Bc-key tile wholly inside one cache page, loaded into registers and widened later. A
// thread count that does not divide the tile (six warps) leaves its last chunks past the end:
// they load and widen nothing.
template <typename Geometry, int Bc, int Threads, int N, typename CacheT>
__device__ __forceinline__ void gqa_small_t_load_fp8_tile(int2 (&k_raw)[N], int2 (&v_raw)[N],
                                                          const CacheT* cache_k,
                                                          const CacheT* cache_v, int physical_page,
                                                          int kv_head, int k0, int tid) {
    constexpr int D       = Geometry::HeadDim;
    constexpr int kChunks = Bc * (D / 8);
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const int chunk = tid + i * Threads;
        if (kChunks % Threads != 0 && chunk >= kChunks) { continue; }
        const int key_l = chunk / (D / 8);
        const int d     = (chunk - key_l * (D / 8)) * 8;
        const std::int64_t off = gqa_cache_index<Geometry>(physical_page, kv_head, d,
                                                           (k0 + key_l) & kPagedKVPageMask);
        k_raw[i] = load_vec<int2>(&cache_k[off]);
        v_raw[i] = load_vec<int2>(&cache_v[off]);
    }
}

template <int D, int Bc, int Threads, int N>
__device__ __forceinline__ void gqa_small_t_widen_fp8_tile(__nv_bfloat16* k_s, __nv_bfloat16* v_s,
                                                           const int2 (&k_raw)[N],
                                                           const int2 (&v_raw)[N], int tid) {
    constexpr int kChunks = Bc * (D / 8);
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const int chunk = tid + i * Threads;
        if (kChunks % Threads != 0 && chunk >= kChunks) { continue; }
        const int key_l = chunk / (D / 8);
        const int d     = (chunk - key_l * (D / 8)) * 8;
        store_vec(&k_s[key_l * D + gqa_small_t_tc_swz(key_l, d)], gqa_kv_dequant_fp8x8_raw(k_raw[i]));
        store_vec(&v_s[key_l * D + gqa_small_t_tc_swz(key_l, d)], gqa_kv_dequant_fp8x8_raw(v_raw[i]));
    }
}


// Group-16 NVFP4: 8 head elements are 4 E2M1 bytes and one E4M3 scale (the scale
// covers 16 elements, so the d and d+8 chunks of a group share it). The widened
// bf16 tile is what the e4m3 stage stores, so the MMA that follows is the same.
__device__ __forceinline__ float gqa_nvfp4_scale_to_float(std::uint8_t scale) {
    // Finite E4M3 is exactly representable in fp16. This is the conversion the
    // e4m3 stage uses; NVFP4 scales are amax/6 and are never the E4M3 NaN code.
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(static_cast<std::uint16_t>(scale) |
                                          (static_cast<std::uint16_t>(scale) << 8)),
        __NV_E4M3);
    const __half2 hv = *reinterpret_cast<const __half2*>(&h);
    return __low2float(hv);
}

__device__ __forceinline__ unsigned gqa_nvfp4_load_u32(const std::uint8_t* ptr) {
    return __ldg(reinterpret_cast<const unsigned*>(ptr));
}

__device__ __forceinline__ int4 gqa_kv_dequant_nvfp4x8(unsigned packed_codes, std::uint8_t scale) {
    const float s = gqa_nvfp4_scale_to_float(scale);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    const __half2 sc2 = __half2half2(__float2half_rn(s));
    std::uint32_t d[4];
    asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3; }"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(packed_codes));
    const __nv_bfloat162 b0 = __float22bfloat162_rn(__half22float2(__hmul2(*reinterpret_cast<const __half2*>(&d[0]), sc2)));
    const __nv_bfloat162 b1 = __float22bfloat162_rn(__half22float2(__hmul2(*reinterpret_cast<const __half2*>(&d[1]), sc2)));
    const __nv_bfloat162 b2 = __float22bfloat162_rn(__half22float2(__hmul2(*reinterpret_cast<const __half2*>(&d[2]), sc2)));
    const __nv_bfloat162 b3 = __float22bfloat162_rn(__half22float2(__hmul2(*reinterpret_cast<const __half2*>(&d[3]), sc2)));
    return make_int4(*reinterpret_cast<const int*>(&b0), *reinterpret_cast<const int*>(&b1),
                     *reinterpret_cast<const int*>(&b2), *reinterpret_cast<const int*>(&b3));
#else
    const auto* byte = reinterpret_cast<const std::uint8_t*>(&packed_codes);
    unsigned packed[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const std::uint8_t code = byte[i];
        const float x0 = nvfp4_e2m1_to_float(static_cast<std::uint8_t>(code & 0x0fu)) * s;
        const float x1 = nvfp4_e2m1_to_float(static_cast<std::uint8_t>(code >> 4)) * s;
        packed[i]      = pack_bf16x2(x0, x1);
    }
    return make_int4(static_cast<int>(packed[0]), static_cast<int>(packed[1]),
                     static_cast<int>(packed[2]), static_cast<int>(packed[3]));
#endif
}

template <typename Geometry>
__device__ __forceinline__ void gqa_small_t_stage_nvfp4(
    __nv_bfloat16* k_dst, __nv_bfloat16* v_dst, const std::uint8_t* cache_k,
    const std::uint8_t* cache_v, const std::uint8_t* scale_k, const std::uint8_t* scale_v,
    int physical_page, int kv_head, int d, int page_offset) {
    constexpr int D = Geometry::HeadDim;
    const std::int64_t code = paged_kv_element_offset<D / 2, Geometry::KVHeads>(
        physical_page, kv_head, page_offset, d / 2);
    const std::int64_t group = paged_kv_element_offset<D / kNvfp4KvGroup, Geometry::KVHeads>(
        physical_page, kv_head, page_offset, d / kNvfp4KvGroup);
    store_vec(k_dst, gqa_kv_dequant_nvfp4x8(gqa_nvfp4_load_u32(cache_k + code), __ldg(scale_k + group)));
    store_vec(v_dst, gqa_kv_dequant_nvfp4x8(gqa_nvfp4_load_u32(cache_v + code), __ldg(scale_v + group)));
}

template <typename Geometry, int Bc, int Threads, int N>
__device__ __forceinline__ void gqa_small_t_load_nvfp4_tile(
    unsigned (&k_raw)[N], unsigned (&v_raw)[N], std::uint8_t (&k_scale)[N],
    std::uint8_t (&v_scale)[N], const std::uint8_t* cache_k, const std::uint8_t* cache_v,
    const std::uint8_t* scale_k, const std::uint8_t* scale_v, int physical_page, int kv_head,
    int k0, int tid) {
    constexpr int D       = Geometry::HeadDim;
    constexpr int kChunks = Bc * (D / 8);
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const int chunk = tid + i * Threads;
        if (kChunks % Threads != 0 && chunk >= kChunks) { continue; }
        const int key_l       = chunk / (D / 8);
        const int d           = (chunk - key_l * (D / 8)) * 8;
        const int page_offset = (k0 + key_l) & kPagedKVPageMask;
        const std::int64_t code = paged_kv_element_offset<D / 2, Geometry::KVHeads>(
            physical_page, kv_head, page_offset, d / 2);
        const std::int64_t group = paged_kv_element_offset<D / kNvfp4KvGroup, Geometry::KVHeads>(
            physical_page, kv_head, page_offset, d / kNvfp4KvGroup);
        k_raw[i]   = gqa_nvfp4_load_u32(cache_k + code);
        v_raw[i]   = gqa_nvfp4_load_u32(cache_v + code);
        k_scale[i] = __ldg(scale_k + group);
        v_scale[i] = __ldg(scale_v + group);
    }
}

template <int D, int Bc, int Threads, int N>
__device__ __forceinline__ void gqa_small_t_widen_nvfp4_tile(
    __nv_bfloat16* k_s, __nv_bfloat16* v_s, const unsigned (&k_raw)[N], const unsigned (&v_raw)[N],
    const std::uint8_t (&k_scale)[N], const std::uint8_t (&v_scale)[N], int tid) {
    constexpr int kChunks = Bc * (D / 8);
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const int chunk = tid + i * Threads;
        if (kChunks % Threads != 0 && chunk >= kChunks) { continue; }
        const int key_l = chunk / (D / 8);
        const int d     = (chunk - key_l * (D / 8)) * 8;
        store_vec(&k_s[key_l * D + gqa_small_t_tc_swz(key_l, d)],
                  gqa_kv_dequant_nvfp4x8(k_raw[i], k_scale[i]));
        store_vec(&v_s[key_l * D + gqa_small_t_tc_swz(key_l, d)],
                  gqa_kv_dequant_nvfp4x8(v_raw[i], v_scale[i]));
    }
}

template <typename Geometry, int Bc, int SparseBlock, int Threads, int N, int ScaleWords>
__device__ __forceinline__ void gqa_small_t_load_sparse_nvfp4_tile(
    unsigned (&k_raw)[N], unsigned (&v_raw)[N], unsigned (&k_scale_pk)[ScaleWords],
    unsigned (&v_scale_pk)[ScaleWords], unsigned& valid_mask,
    const std::uint16_t* block_ids_s, const std::int32_t* physical_pages_s,
    const std::uint8_t* cache_k, const std::uint8_t* cache_v, const std::uint8_t* scale_k,
    const std::uint8_t* scale_v, int split_start, int split_end, int first_page, int kv_head,
    int kb, int selected_blocks, int tid) {
    constexpr int D       = Geometry::HeadDim;
    constexpr int kChunks = Bc * (D / 8);
#pragma unroll
    for (int w = 0; w < ScaleWords; ++w) {
        k_scale_pk[w] = 0U;
        v_scale_pk[w] = 0U;
    }
    valid_mask = 0U;
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const int chunk = tid + i * Threads;
        if constexpr (kChunks % Threads != 0) {
            if (chunk >= kChunks) { continue; }
        }
        const int key_l = chunk / (D / 8);
        const int d     = (chunk - key_l * (D / 8)) * 8;
        const int slot  = kb * (Bc / SparseBlock) + key_l / SparseBlock;
        const int key   = slot < selected_blocks
                              ? split_start + static_cast<int>(block_ids_s[slot]) * SparseBlock +
                                    key_l % SparseBlock
                              : -1;
        if (key >= split_start && key < split_end) {
            const int physical_page = physical_pages_s[(key >> kPagedKVPageShift) - first_page];
            const int page_offset   = key & kPagedKVPageMask;
            const std::int64_t code = paged_kv_element_offset<D / 2, Geometry::KVHeads>(
                physical_page, kv_head, page_offset, d / 2);
            const std::int64_t group = paged_kv_element_offset<D / kNvfp4KvGroup, Geometry::KVHeads>(
                physical_page, kv_head, page_offset, d / kNvfp4KvGroup);
            k_raw[i] = gqa_nvfp4_load_u32(cache_k + code);
            v_raw[i] = gqa_nvfp4_load_u32(cache_v + code);
            k_scale_pk[i >> 2] |= static_cast<unsigned>(__ldg(scale_k + group)) << ((i & 3) * 8);
            v_scale_pk[i >> 2] |= static_cast<unsigned>(__ldg(scale_v + group)) << ((i & 3) * 8);
            valid_mask |= (1U << i);
        }
    }
}

template <int D, int Bc, int Threads, int N, int ScaleWords>
__device__ __forceinline__ void gqa_small_t_widen_nvfp4_tile_packed(
    __nv_bfloat16* k_s, __nv_bfloat16* v_s, const unsigned (&k_raw)[N], const unsigned (&v_raw)[N],
    const unsigned (&k_scale_pk)[ScaleWords], const unsigned (&v_scale_pk)[ScaleWords],
    unsigned valid_mask, int tid) {
    constexpr int kChunks = Bc * (D / 8);
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const int chunk = tid + i * Threads;
        if constexpr (kChunks % Threads != 0) {
            if (chunk >= kChunks) { continue; }
        }
        const int key_l      = chunk / (D / 8);
        const int d          = (chunk - key_l * (D / 8)) * 8;
        __nv_bfloat16* k_dst = &k_s[key_l * D + gqa_small_t_tc_swz(key_l, d)];
        __nv_bfloat16* v_dst = &v_s[key_l * D + gqa_small_t_tc_swz(key_l, d)];
        if ((valid_mask >> i) & 1U) {
            const auto ks =
                static_cast<std::uint8_t>((k_scale_pk[i >> 2] >> ((i & 3) * 8)) & 0xffU);
            const auto vs =
                static_cast<std::uint8_t>((v_scale_pk[i >> 2] >> ((i & 3) * 8)) & 0xffU);
            store_vec(k_dst, gqa_kv_dequant_nvfp4x8(k_raw[i], ks));
            store_vec(v_dst, gqa_kv_dequant_nvfp4x8(v_raw[i], vs));
        } else {
            store_vec(k_dst, make_int4(0, 0, 0, 0));
            store_vec(v_dst, make_int4(0, 0, 0, 0));
        }
    }
}

template <bool Sparse, int SparseBlock>
__device__ __forceinline__ bool gqa_block_visible(const std::uint32_t* row_words, int key) {
    if constexpr (!Sparse) {
        return true;
    } else {
        const int block = key / SparseBlock;
        return ((row_words[block >> 5] >> (block & 31)) & 1U) != 0U;
    }
}

/// The kernel's shared tiles, sized from the same constants the body derives.
///
/// They are *dynamic* shared memory, not static: a 512-wide head wants 68 KB and Ada caps a
/// block's static allocation at 48 KB, while its dynamic cap with `cudaFuncSetAttribute` is
/// 99 KB. The same kernel therefore compiles for sm_89 and sm_120 alike, and the launcher
/// raises the limit once per device before the first launch.
template <typename Geometry, int WarpsPerCta>
struct GqaSmallTTcSmem {
    static constexpr int kBc       = 32;
    static constexpr int kQkvRows  = 2 * kBc;
    static constexpr int kPageIds  = 64;
    static constexpr int kQkvBytes = kQkvRows * Geometry::HeadDim * static_cast<int>(sizeof(__nv_bfloat16));
    static constexpr int kPBytes   = WarpsPerCta * 16 * kBc * static_cast<int>(sizeof(__nv_bfloat16));
    static constexpr int kPageBytes = kPageIds * static_cast<int>(sizeof(std::int32_t));
    // A QSA selection's gathered blocks: one id per block of a key partition (2048 keys at
    // most, blocks of 4), relative to the partition's first key.
    static constexpr int kBlockIds   = 512;
    static constexpr int kBlockBytes = kBlockIds * static_cast<int>(sizeof(std::uint16_t));
    static constexpr int kBytes      = kQkvBytes + kPBytes + kPageBytes + kBlockBytes;
};

/// The resident-query layout (`QResident`): the query tile keeps its own shared region beside
/// the K/V tiles instead of being loaded once into registers and overwritten, and P stays in
/// registers. A 512-wide head held its query fragments (128 registers) and a 512-wide output
/// accumulator (256) at once and spilled about 1.4 KB a thread on every key tile; reading the
/// query fragments from shared memory per k-step leaves only the accumulator in registers.
/// It has no QSA block list (the resident kernel is never sparse). With one, a 256-wide head's
/// two-row-warp tile (a four-token MTP verify of a group of eight) took 50,432 bytes, and two
/// of those plus the 1 KB a block reserves overran a GB10 SM's 100 KB: one CTA an SM.
template <typename Geometry, int RowWarps>
struct GqaSmallTTcResidentSmem {
    static constexpr int kBc        = GqaSmallTTcSmem<Geometry, 1>::kBc;
    static constexpr int kQBytes    = RowWarps * 16 * Geometry::HeadDim * static_cast<int>(sizeof(__nv_bfloat16));
    static constexpr int kKvBytes   = 2 * kBc * Geometry::HeadDim * static_cast<int>(sizeof(__nv_bfloat16));
    static constexpr int kPageBytes = GqaSmallTTcSmem<Geometry, 1>::kPageBytes;
    static constexpr int kBytes     = kQBytes + kKvBytes + kPageBytes;
};

// LaneColumns: each lane's first column is lane_columns[lane] rather than column_begin + lane *
// full_width -- prompt tiles of several sequences in one launch (#14's packed rounds). A
// compile-time choice, so every other instantiation is the code it was.
// QResident: the GqaSmallTTcResidentSmem layout. A lane step's rows may then span several CTAs
// of Br rows each, gridDim.x / KVHeads of them per KV head; each scores, normalizes and
// accumulates its rows exactly as one CTA holding every row would, so the output bits match.
template <typename Geometry, int TokenTile, int WarpsPerCta, bool MultiBatch, bool Masked,
          typename CacheInput, typename CacheT = __nv_bfloat16, bool Sparse = false,
          int SparseBlock = 4, bool LaneColumns = false, int OutputChunk = Geometry::HeadDim,
          bool QResident = false, bool Nvfp4 = false, bool TreeMask = false,
          bool UniformPages = false>
__launch_bounds__(WarpsPerCta > 4 ? 256 : 128, WarpsPerCta > 4 ? 1 : 2)
__global__ void gqa_attention_small_t_tc_partial_bf16_kernel(
    const __nv_bfloat16* q, CacheInput input, const std::int32_t* pos, CacheT* cache_k,
    CacheT* cache_v, const std::int32_t* block_tables, const std::int32_t* valid_columns,
    const std::int32_t* table_rows, std::int32_t table_stride, std::int32_t tokens,
    std::int32_t full_width, std::int32_t column_begin, std::int32_t logical_capacity,
    std::int32_t sliding_window, float scale,
    float* partial_acc, float* partial_m, float* partial_l,
    GqaBlockMask block_mask = GqaBlockMask{}, const std::int32_t* lane_columns = nullptr,
    const std::uint8_t* k_scales = nullptr, const std::uint8_t* v_scales = nullptr) {
    static_assert(TokenTile >= 1 && TokenTile <= 32);
    static_assert(WarpsPerCta >= 1 && WarpsPerCta <= 8);
    static_assert(OutputChunk > 0 && Geometry::HeadDim % OutputChunk == 0);
    static_assert(OutputChunk % 8 == 0);
    static_assert(!QResident || !Sparse, "the resident-query layout has no QSA block list");
    static_assert(!LaneColumns || (MultiBatch && !CacheInput::writes_cache && !Sparse),
                  "lane columns are for batched launches over a populated cache");
    static_assert(!UniformPages || !Sparse,
                  "uniform page splits are for dense launches");

    constexpr bool kNvfp4Cache = Nvfp4;
    constexpr bool kFp8Cache   = GqaKvIsFp8<CacheT>::value && !kNvfp4Cache;
    static_assert(kFp8Cache || kNvfp4Cache || sizeof(CacheT) == sizeof(__nv_bfloat16),
                  "KV cache storage must be bf16, e4m3, or nvfp4 codes");
    static_assert(!kNvfp4Cache || (sizeof(CacheT) == 1 && Geometry::HeadDim % kNvfp4KvGroup == 0),
                  "nvfp4 KV is byte codes with groups of 16");

    // One 8-value K/V pair from the cache into the swizzled shared tile. The
    // bf16 cache moves the bytes asynchronously and untouched; the e4m3 cache
    // has to widen them, so it loads and converts inline. That costs the
    // async stage, but the surrounding loop commits and waits on every tile
    // rather than pipelining across them, so nothing was being overlapped.
    const auto stage_cache_pair = [](__nv_bfloat16* k_dst, __nv_bfloat16* v_dst,
                                     const CacheT* k_src, const CacheT* v_src) {
        if constexpr (kFp8Cache) {
            const int2 k_raw = load_vec<int2>(k_src);
            const int2 v_raw = load_vec<int2>(v_src);
            store_vec(k_dst, gqa_kv_dequant_fp8x8_raw(k_raw));
            store_vec(v_dst, gqa_kv_dequant_fp8x8_raw(v_raw));
        } else {
            sinfer::ops::cp_async<16>(k_dst, k_src);
            sinfer::ops::cp_async<16>(v_dst, v_src);
        }
    };

    constexpr int Wc      = WarpsPerCta;
    // Output groups share staged K/V but retain independent, identically ordered QK
    // and softmax work. Halving each warp's output accumulator reduces spilling on
    // 512-wide prompt tiles and lets eight warps use one shared-memory allocation.
    constexpr int OutputGroups = Geometry::HeadDim / OutputChunk;
    static_assert(Wc % OutputGroups == 0);
    constexpr int RowWarps = Wc / OutputGroups;
    constexpr int Br      = RowWarps * 16;
    constexpr int Bc      = 32;
    constexpr int D       = Geometry::HeadDim;
    constexpr int Threads = Wc * 32;
    constexpr int QKNt    = Bc / 8;
    constexpr int QKKs    = D / 16;
    constexpr int PVNt    = OutputChunk / 8;
    constexpr int PVKs    = Bc / 16;
    // Absolute key partitions span at most 2048 keys (32 aligned cache pages),
    // independently of the total context length.
    constexpr int PageIds       = 64;
    constexpr float Log2E       = 1.4426950408889634074f;
    constexpr unsigned FullMask = 0xffffffffu;
    constexpr int QkvRows       = 2 * Bc;

    static_assert(QkvRows >= Br);

    using Smem = GqaSmallTTcSmem<Geometry, WarpsPerCta>;
    static_assert(Smem::kQkvBytes == QkvRows * D * static_cast<int>(sizeof(__nv_bfloat16)));
    static_assert(Smem::kPBytes == Wc * 16 * Bc * static_cast<int>(sizeof(__nv_bfloat16)));
    static_assert(Smem::kPageIds == PageIds);
    using ResidentSmem = GqaSmallTTcResidentSmem<Geometry, RowWarps>;
    static_assert(ResidentSmem::kBc == Bc);
    extern __shared__ __align__(16) unsigned char gqa_small_t_smem[];
    // Shared layout: [Q/K | V | P | page ids | block ids], Q overwritten by K once its
    // fragments are in registers; resident: [Q | K | V | page ids], P in registers (no block
    // ids: the resident kernel is dense, and block_ids_s is never read).
    constexpr int kQBytes     = QResident ? ResidentSmem::kQBytes : 0;
    constexpr int kPagesAt    = QResident ? ResidentSmem::kQBytes + ResidentSmem::kKvBytes
                                          : Smem::kQkvBytes + Smem::kPBytes;
    auto* qkv_s = reinterpret_cast<__nv_bfloat16*>(gqa_small_t_smem);
    auto* p_s   = reinterpret_cast<__nv_bfloat16*>(gqa_small_t_smem + Smem::kQkvBytes);
    auto* physical_pages_s = reinterpret_cast<std::int32_t*>(gqa_small_t_smem + kPagesAt);
    auto* block_ids_s =
        reinterpret_cast<std::uint16_t*>(gqa_small_t_smem + kPagesAt + Smem::kPageBytes);
    __nv_bfloat16* k_s = reinterpret_cast<__nv_bfloat16*>(gqa_small_t_smem + kQBytes);
    __nv_bfloat16* v_s = k_s + Bc * D;

    // A resident-query launch gives each KV head gridDim.x / KVHeads CTAs, one per Br rows.
    const int row_parts   = QResident ? static_cast<int>(gridDim.x) / Geometry::KVHeads : 1;
    sinfer::pdl::wait_for_dependencies();
    sinfer::pdl::trigger_dependents();
    const int kv_head     = static_cast<int>(blockIdx.x) / row_parts;
    const int row_base    = (static_cast<int>(blockIdx.x) - kv_head * row_parts) * Br;
    int split             = static_cast<int>(blockIdx.y);
    const int batch       = MultiBatch ? static_cast<int>(blockIdx.z) : 0;
    const int split_count = static_cast<int>(gridDim.y);
    const int tid         = static_cast<int>(threadIdx.x);
    const int warp        = tid >> 5;
    const int lane        = tid & 31;
    int valid_tokens      = tokens;
    if constexpr (Masked) {
        const int remaining = valid_columns[batch] - column_begin;
        valid_tokens        = remaining <= 0 ? 0 : (remaining < tokens ? remaining : tokens);
    }
    const int row_count = tokens * Geometry::GroupSize;

    std::int64_t column_base = column_begin;
    if constexpr (LaneColumns) {
        column_base = lane_columns[batch];
    } else if constexpr (MultiBatch) {
        column_base += static_cast<std::int64_t>(batch) * full_width;
    }
    q += static_cast<std::int64_t>(Geometry::HeadDim) * Geometry::QHeads * column_base;
    pos += column_base;
    if constexpr (CacheInput::writes_cache) {
        input.k += static_cast<std::int64_t>(Geometry::HeadDim) * Geometry::KVHeads * column_base;
        input.v += static_cast<std::int64_t>(Geometry::HeadDim) * Geometry::KVHeads * column_base;
    }
    const int table_row = table_rows == nullptr ? 0 : table_rows[batch];
    const std::int32_t* block_table =
        block_tables + static_cast<std::int64_t>(table_row) * table_stride;
    if constexpr (MultiBatch) {
        partial_acc += static_cast<std::int64_t>(batch) * Geometry::HeadDim * Geometry::QHeads * tokens *
                       split_count;
        partial_m += static_cast<std::int64_t>(batch) * Geometry::QHeads * tokens * split_count;
        partial_l += static_cast<std::int64_t>(batch) * Geometry::QHeads * tokens * split_count;
    }

    // This CTA's rows: all of them unless a resident-query launch split them over row_parts.
    const int row_end = QResident ? min(row_count, row_base + Br) : row_count;
    auto write_neutral = [&]() {
        for (int row = row_base + tid; row < row_end; row += Threads) {
            int q_head = 0;
            int token  = 0;
            gqa_small_t_tc_row_to_qt<Geometry>(row, tokens, kv_head, q_head, token);
            if (gqa_valid_q_head<Geometry>(kv_head, q_head)) {
                partial_m[gqa_partial_stat_index<Geometry>(q_head, token, split, tokens)] =
                    -CUDART_INF_F;
                partial_l[gqa_partial_stat_index<Geometry>(q_head, token, split, tokens)] = 0.0f;
            }
        }
        for (int idx = row_base * D + tid; idx < row_end * D; idx += Threads) {
            const int row = idx / D;
            const int d   = idx - row * D;
            int q_head    = 0;
            int token     = 0;
            gqa_small_t_tc_row_to_qt<Geometry>(row, tokens, kv_head, q_head, token);
            if (gqa_valid_q_head<Geometry>(kv_head, q_head)) {
                partial_acc[gqa_partial_acc_index<Geometry>(q_head, d, token, split, tokens)] =
                    0.0f;
            }
        }
    };

    // A lane step is `tokens` of GroupSize query rows each, and every one has to land in this
    // CTA's Br-row tile: the launcher's warp count is what makes that so. When it does not, the
    // CTA used to return without writing anything, and a group of sixty-four over two warps
    // found that the silent way -- zeros for output and a cache row never appended. An
    // impossible state is reported as one instead of read as an answer.
    if (tokens > TokenTile || row_count > Br * row_parts) { __trap(); }
    if (kv_head < 0 || kv_head >= Geometry::KVHeads || tokens < 1 || split_count <= 0) {
        return;
    }
    // A row part past a narrower call's rows has nothing to write (the first part appends).
    if (QResident && row_base >= row_count) { return; }
    if (valid_tokens == 0) {
        write_neutral();
        return;
    }

    const std::int32_t first_pos = pos[0];
    const std::int32_t last_pos  = pos[tokens - 1];
    if (first_pos < 0 || last_pos < 0 || last_pos >= logical_capacity) {
        write_neutral();
        return;
    }

    // Partition the keys this tile can actually see, not every key ever written.
    // Below `key_lo` the window excludes every token in the tile, so those keys
    // were staged and scored only to be masked away.
    // Absolute partitions keep each query's arithmetic independent of its batch or tile.
    const int orig_split   = split;
    const std::int32_t root_pos =
        TreeMask ? (block_mask.tree_shared_root
                        ? pos[-column_base]
                        : (!LaneColumns ? pos[-column_begin] : first_pos))
                 : first_pos;
    const int key_lo       = gqa_small_t_key_lo(root_pos, sliding_window);
    const int key_hi       = last_pos + 1;
    int first_partition    = 0;
    int total_partitions   = 0;
    int active_split_count = 0;
    int part_loop_count    = 0;
    int u_p0               = 0;
    int u_p1               = 0;
    int u_range_start      = 0;
    int u_range_end        = 0;
    if constexpr (UniformPages) {
        const int u_first_page  = key_lo >> kPagedKVPageShift;
        const int u_end_page    = (last_pos >> kPagedKVPageShift) + 1;
        const int u_total_pages = u_end_page - u_first_page;
        active_split_count      = gqa_uniform_page_active_splits(key_lo, last_pos, split_count);
        if (orig_split >= active_split_count) { return; }
        split                = orig_split;
        const int base_pages = u_total_pages / active_split_count;
        const int rem_pages  = u_total_pages - base_pages * active_split_count;
        u_p0                 = u_first_page + orig_split * base_pages + min(orig_split, rem_pages);
        u_p1                 = u_p0 + base_pages + (orig_split < rem_pages ? 1 : 0);
        u_range_start        = max(key_lo, u_p0 << kPagedKVPageShift);
        u_range_end          = min(key_hi, u_p1 << kPagedKVPageShift);
        part_loop_count      = (u_p1 - u_p0 + PageIds - 1) / PageIds;
    } else {
        first_partition    = gqa_key_partition(key_lo);
        total_partitions   = gqa_key_partition(last_pos) + 1 - first_partition;
        active_split_count = min(split_count, total_partitions);
        if (orig_split >= active_split_count) { return; }
        // Widest partitions first. CTAs start roughly in block order, and past 16K keys the last
        // partitions are the 2048-key ones: started last, they ran on after everything else had
        // finished, a few CTAs streaming alone. Taken first, the short ones fill the end instead.
        // When split_count < total_partitions (capped NVFP4 launches at long context), each CTA
        // handles strided partitions and folds them into the same online-softmax accumulator.
        split           = active_split_count - 1 - orig_split;
        part_loop_count = (total_partitions - 1 - orig_split) / active_split_count + 1;
    }

    const int gid = lane >> 2;
    const int lid = lane & 3;

    const int a_mat    = lane >> 3;
    const int a_rin    = lane & 7;
    const int a_rowoff = a_rin + ((a_mat & 1) << 3);
    const int a_coloff = (a_mat >> 1) << 3;
    const int b_rin    = lane & 7;
    const int b_koff   = ((lane >> 3) & 1) << 3;

    // warp_row0 is this warp's first row of the lane step; local_row0 the same row in qkv_s.
    const int local_row0   = (warp % RowWarps) * 16;
    const int warp_row0    = row_base + local_row0;
    const int output_begin = (warp / RowWarps) * OutputChunk;
    __nv_bfloat16* p_sw    = &p_s[warp * 16 * Bc];

    // Resident: the fragments are read from qkv_s at each k-step instead (one ldmatrix per
    // k-step and key tile), so none of the QKKs x 4 registers are held across the key loop.
    unsigned af_q[QResident ? 1 : QKKs][4];
    bool q_loaded = false;

    float acc[PVNt][4];
#pragma unroll
    for (int n = 0; n < PVNt; ++n) {
#pragma unroll
        for (int i = 0; i < 4; ++i) { acc[n][i] = 0.0f; }
    }
    float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F, l0 = 0.0f, l1 = 0.0f;

    // Resident, e4m3 cache: a tile wholly inside the split and already in the cache (every tile
    // but the last of a decode call) is loaded one tile ahead. Its codes travel into registers
    // while the tile before it is scored and accumulated, and are widened into shared memory
    // when its turn comes.
    constexpr bool kPrefetch         = QResident && kFp8Cache;
    constexpr bool kPrefetchNv       = QResident && kNvfp4Cache;
    constexpr bool kSparsePrefetchNv = !QResident && Sparse && kNvfp4Cache && !CacheInput::writes_cache;
    constexpr int kPerThread         = (Bc * (D / 8) + Threads - 1) / Threads;
    constexpr int kSparseScaleWords  = (kPerThread + 3) / 4;
    static_assert(kPagedKVPageSize % Bc == 0, "a key tile must lie inside one cache page");
    static_assert(!kSparsePrefetchNv || kPerThread <= 32, "valid_mask must cover all per-thread chunks");
    int2 next_k[kPrefetch ? kPerThread : 1];
    int2 next_v[kPrefetch ? kPerThread : 1];
    unsigned nv_k[kPrefetchNv ? kPerThread : 1];
    unsigned nv_v[kPrefetchNv ? kPerThread : 1];
    std::uint8_t nv_ks[kPrefetchNv ? kPerThread : 1];
    std::uint8_t nv_vs[kPrefetchNv ? kPerThread : 1];
    unsigned sp_nv_k[kSparsePrefetchNv ? kPerThread : 1];
    unsigned sp_nv_v[kSparsePrefetchNv ? kPerThread : 1];
    unsigned sp_nv_ks[kSparsePrefetchNv ? kSparseScaleWords : 1];
    unsigned sp_nv_vs[kSparsePrefetchNv ? kSparseScaleWords : 1];
    unsigned sp_nv_valid_mask = 0U;

    for (int step_idx = 0; step_idx < part_loop_count; ++step_idx) {
    int split_start = 0;
    int split_end   = 0;
    if constexpr (UniformPages) {
        const int cp     = u_p0 + step_idx * PageIds;
        const int cp_end = min(cp + PageIds, u_p1);
        split_start      = max(u_range_start, cp << kPagedKVPageShift);
        split_end        = min(u_range_end, cp_end << kPagedKVPageShift);
    } else {
        const int part_idx = orig_split + step_idx * active_split_count;
        const int rel_part = total_partitions - 1 - part_idx;
        split_start        = gqa_key_partition_begin(first_partition + rel_part);
        split_end          = min(gqa_key_partition_begin(first_partition + rel_part + 1), key_hi);
    }
    if (split_start >= split_end) { continue; }

    if constexpr (CacheInput::writes_cache) {
        if (last_pos >= split_start && first_pos < split_end) {
            // The owning split writes each new row. Current attention reads those rows directly
            // from input below, so no split depends on another split's cache write. Of a head's
            // row parts the first writes.
            const int append_chunks = !QResident || row_base == 0 ? valid_tokens * (D / 8) : 0;
            for (int chunk = tid; chunk < append_chunks; chunk += Threads) {
                const int token = chunk / (D / 8);
                const int d     = (chunk - token * (D / 8)) * 8;
                const int p_tok = pos[token];
                if (p_tok >= split_start && p_tok < split_end && p_tok >= 0 &&
                    p_tok < logical_capacity) {
                    const std::int64_t new_off = gqa_kv_new_index<Geometry>(kv_head, d, token);
                    // Every lane looks its own page up. The lane0-plus-broadcast form
                    // this replaced was valid only while a warp was guaranteed to
                    // share one `p_tok`, which holds exactly when D / 8 == 32, i.e.
                    // head dim 256: at 128 a warp spans two tokens, so the broadcast
                    // both hangs (a full-mask shuffle under a predicate the warp no
                    // longer agrees on) and writes the upper half of the warp to the
                    // wrong page. The lookup is one L1-resident int load next to the
                    // int4 K/V traffic either side of it.
                    const int physical_page = paged_kv_physical_page(block_table, p_tok);
                    const std::int64_t cache_off = gqa_cache_index<Geometry>(
                        physical_page, kv_head, d, p_tok & kPagedKVPageMask);
                    if constexpr (kFp8Cache) {
                        gqa_kv_store_fp8x8(&cache_k[cache_off], &input.k[new_off]);
                        gqa_kv_store_fp8x8(&cache_v[cache_off], &input.v[new_off]);
                    } else {
                        store_vec(&cache_k[cache_off], load_vec<int4>(&input.k[new_off]));
                        store_vec(&cache_v[cache_off], load_vec<int4>(&input.v[new_off]));
                    }
                }
            }
            __syncthreads();
        }
    }

    // One-warp scan builds the partition's dense block list and its length before the tile
    // loop starts. Both share the barrier that exposes the page table.
    // The block_mask has one bit per SparseBlock cells. All valid query tokens share the gather
    // list (OR across tokens), and the score path below re-checks each query column's own bit.
    int selected_blocks = 0;
    if constexpr (Sparse) {
        // Partitions start on multiples of 128 keys and span at most 2048: a word boundary, and
        // a list that fits. A key pair (col0 even) never straddles a block.
        static_assert(SparseBlock == 4 && Bc % SparseBlock == 0 &&
                      Smem::kBlockIds * SparseBlock >= 2048);
        __shared__ int selected_s;
        if (warp == 0) {
            const int word0 = split_start / (32 * SparseBlock);
            const int span  = split_end - split_start;
            const int words = div_up(span, 32 * SparseBlock);
            std::uint32_t bits = 0U;
            if (lane < words) {
                for (int token = 0; token < valid_tokens; ++token) {
                    bits |= block_mask.words[(column_base + token) * block_mask.stride + word0 + lane];
                }
                const int blocks = div_up(span, SparseBlock) - lane * 32; // inside the partition
                if (blocks < 32) { bits &= (1U << max(blocks, 0)) - 1U; }
            }
            if (!__any_sync(FullMask, bits != 0U)) {
                if (lane == 0) { selected_s = 0; }
            } else {
                const int count = __popc(bits);
                int offset      = count;
#pragma unroll
                for (int step = 1; step < 32; step <<= 1) {
                    const int other = __shfl_up_sync(FullMask, offset, step);
                    if (lane >= step) { offset += other; }
                }
                if (lane == 31) { selected_s = offset; }
                offset -= count;
                while (bits != 0U) {
                    block_ids_s[offset++] = static_cast<std::uint16_t>(lane * 32 + __ffs(bits) - 1);
                    bits &= bits - 1U;
                }
            }
        }
        __syncthreads();
        selected_blocks = selected_s;
        if (selected_blocks == 0) {
            // Ensure every warp reads selected_s before warp 0 overwrites it in the next pass.
            __syncthreads();
            continue;
        }
    }

    const int first_tile = (split_start / Bc) * Bc;
    const int first_page = first_tile >> kPagedKVPageShift;
    const int page_count = ((split_end - 1) >> kPagedKVPageShift) - first_page + 1;
    for (int page = tid; page < page_count; page += Threads) {
        physical_pages_s[page] = block_table[first_page + page];
    }

    if (!q_loaded) {
        for (int idx = tid; idx < Br * D; idx += Threads) {
            const int local = idx / D;
            const int row   = row_base + local;
            const int d     = idx - local * D;
            int q_head      = 0;
            int token       = 0;
            gqa_small_t_tc_row_to_qt<Geometry>(row, tokens, kv_head, q_head, token);
            __nv_bfloat16 value = __float2bfloat16(0.0f);
            if (row < row_count && gqa_valid_q_head<Geometry>(kv_head, q_head)) {
                value = q[gqa_q_index<Geometry>(q_head, d, token)];
            }
            qkv_s[local * D + gqa_small_t_tc_swz(local, d)] = value;
        }
        __syncthreads();
        if constexpr (kNvfp4Cache && D == 256) {
            for (int r = warp; r < Br; r += Wc) {
                float reg[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int d_idx = lane + 32 * j;
                    reg[j] = __bfloat162float(qkv_s[r * D + gqa_small_t_tc_swz(r, d_idx)]);
                }
                fwht256_regs(reg, lane, kFwht256NormScale);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int d_idx = lane + 32 * j;
                    qkv_s[r * D + gqa_small_t_tc_swz(r, d_idx)] = __float2bfloat16(reg[j]);
                }
            }
            __syncthreads();
        }
        if constexpr (!QResident) {
#pragma unroll
            for (int k = 0; k < QKKs; ++k) {
                const int arow = local_row0 + a_rowoff;
                const int acol = k * 16 + a_coloff;
                ldmatrix_x4(af_q[k][0], af_q[k][1], af_q[k][2], af_q[k][3],
                            smem_addr(&qkv_s[arow * D + gqa_small_t_tc_swz(arow, acol)]));
            }
            __syncthreads();
        }
        q_loaded = true;
    } else {
        __syncthreads();
    }

    const int key_blocks =
        Sparse ? div_up(selected_blocks * SparseBlock, Bc) : div_up(split_end - first_tile, Bc);
    // The `column`-th key of gathered tile `kb`, or -1 past the selection.
    const auto gathered_key = [&](int kb, int column) {
        const int slot = kb * (Bc / SparseBlock) + column / SparseBlock;
        return slot < selected_blocks
                   ? split_start + static_cast<int>(block_ids_s[slot]) * SparseBlock +
                         column % SparseBlock
                   : -1;
    };

    int physical_page = physical_pages_s[0];
    const auto cached_tile = [&](int tile_k0) {
        bool cached = tile_k0 >= split_start && tile_k0 + Bc <= split_end;
        if constexpr (CacheInput::writes_cache) { cached = cached && tile_k0 + Bc <= first_pos; }
        return cached;
    };
    bool next_loaded = false;
    if constexpr (kPrefetch) {
        if (key_blocks > 0 && cached_tile(first_tile)) {
            gqa_small_t_load_fp8_tile<Geometry, Bc, Threads>(next_k, next_v, cache_k, cache_v,
                                                             physical_page, kv_head, first_tile, tid);
            next_loaded = true;
        }
    }
    bool nv_loaded = false;
    if constexpr (kPrefetchNv) {
        if (key_blocks > 0 && cached_tile(first_tile)) {
            gqa_small_t_load_nvfp4_tile<Geometry, Bc, Threads>(
                nv_k, nv_v, nv_ks, nv_vs, cache_k, cache_v, k_scales, v_scales, physical_page,
                kv_head, first_tile, tid);
            nv_loaded = true;
        }
    }
    bool sp_nv_loaded = false;
    sp_nv_valid_mask  = 0U;
    if constexpr (kSparsePrefetchNv) {
        if (key_blocks > 0) {
            gqa_small_t_load_sparse_nvfp4_tile<Geometry, Bc, SparseBlock, Threads>(
                sp_nv_k, sp_nv_v, sp_nv_ks, sp_nv_vs, sp_nv_valid_mask, block_ids_s,
                physical_pages_s, cache_k, cache_v, k_scales, v_scales, split_start, split_end,
                first_page, kv_head, 0, selected_blocks, tid);
            sp_nv_loaded = true;
        }
    }

    for (int kb = 0; kb < key_blocks; ++kb) {
        const int k0 = first_tile + kb * Bc;
        if (!Sparse && kb != 0 && (k0 & kPagedKVPageMask) == 0) {
            physical_page = physical_pages_s[(k0 >> kPagedKVPageShift) - first_page];
        }
        bool staged = false;
        if constexpr (kPrefetch) {
            if (next_loaded) {
                gqa_small_t_widen_fp8_tile<D, Bc, Threads>(k_s, v_s, next_k, next_v, tid);
                staged = true;
            }
            // A tile lies inside one page (Bc divides the page), so the next one opens a new
            // page exactly when its first key does.
            const int next_k0 = k0 + Bc;
            next_loaded = kb + 1 < key_blocks && cached_tile(next_k0);
            if (next_loaded) {
                const int next_page =
                    (next_k0 & kPagedKVPageMask) == 0
                        ? physical_pages_s[(next_k0 >> kPagedKVPageShift) - first_page]
                        : physical_page;
                gqa_small_t_load_fp8_tile<Geometry, Bc, Threads>(next_k, next_v, cache_k, cache_v,
                                                                 next_page, kv_head, next_k0, tid);
            }
        }
        if constexpr (kPrefetchNv) {
            if (nv_loaded) {
                gqa_small_t_widen_nvfp4_tile<D, Bc, Threads>(k_s, v_s, nv_k, nv_v, nv_ks, nv_vs, tid);
                staged = true;
            }
            const int next_nv = k0 + Bc;
            nv_loaded         = kb + 1 < key_blocks && cached_tile(next_nv);
            if (nv_loaded) {
                const int next_page =
                    (next_nv & kPagedKVPageMask) == 0
                        ? physical_pages_s[(next_nv >> kPagedKVPageShift) - first_page]
                        : physical_page;
                gqa_small_t_load_nvfp4_tile<Geometry, Bc, Threads>(
                    nv_k, nv_v, nv_ks, nv_vs, cache_k, cache_v, k_scales, v_scales, next_page,
                    kv_head, next_nv, tid);
            }
        }
        if constexpr (kSparsePrefetchNv) {
            if (sp_nv_loaded) {
                gqa_small_t_widen_nvfp4_tile_packed<D, Bc, Threads>(
                    k_s, v_s, sp_nv_k, sp_nv_v, sp_nv_ks, sp_nv_vs, sp_nv_valid_mask, tid);
                staged = true;
            }
            sp_nv_loaded = kb + 1 < key_blocks;
            if (sp_nv_loaded) {
                gqa_small_t_load_sparse_nvfp4_tile<Geometry, Bc, SparseBlock, Threads>(
                    sp_nv_k, sp_nv_v, sp_nv_ks, sp_nv_vs, sp_nv_valid_mask, block_ids_s,
                    physical_pages_s, cache_k, cache_v, k_scales, v_scales, split_start, split_end,
                    first_page, kv_head, kb + 1, selected_blocks, tid);
            }
        }
        // Stage the bf16 K/V key tile with one cp.async wave (16B/thread, high MLP).
        // Current-step tokens come from k_new/v_new; tail slots are zeroed.
#pragma unroll 1
        for (int chunk = staged ? Bc * (D / 8) : tid; chunk < Bc * (D / 8); chunk += Threads) {
            const int key_l      = chunk / (D / 8);
            const int d          = (chunk - key_l * (D / 8)) * 8;
            const int key        = Sparse ? gathered_key(kb, key_l) : k0 + key_l;
            if constexpr (Sparse) {
                if (key >= split_start) {
                    physical_page = physical_pages_s[(key >> kPagedKVPageShift) - first_page];
                }
            }
            __nv_bfloat16* k_dst = &k_s[key_l * D + gqa_small_t_tc_swz(key_l, d)];
            __nv_bfloat16* v_dst = &v_s[key_l * D + gqa_small_t_tc_swz(key_l, d)];
            if (key >= split_start && key < split_end) {
                if constexpr (CacheInput::writes_cache) {
                    const int new_token = key - first_pos;
                    const bool from_new =
                        new_token >= 0 && new_token < valid_tokens && key >= first_pos;
                    if (from_new) {
                        const std::int64_t off = gqa_kv_new_index<Geometry>(kv_head, d, new_token);
                        if constexpr (kFp8Cache) {
                            store_vec(k_dst, gqa_kv_round_fp8x8(&input.k[off]));
                            store_vec(v_dst, gqa_kv_round_fp8x8(&input.v[off]));
                        } else {
                            sinfer::ops::cp_async<16>(k_dst, &input.k[off]);
                            sinfer::ops::cp_async<16>(v_dst, &input.v[off]);
                        }
                    } else {
                        const std::int64_t off = gqa_cache_index<Geometry>(
                            physical_page, kv_head, d, key & kPagedKVPageMask);
                        stage_cache_pair(k_dst, v_dst, &cache_k[off], &cache_v[off]);
                    }
                } else if constexpr (kNvfp4Cache) {
                    gqa_small_t_stage_nvfp4<Geometry>(k_dst, v_dst, cache_k, cache_v, k_scales,
                                                     v_scales, physical_page, kv_head, d,
                                                     key & kPagedKVPageMask);
                } else {
                    const std::int64_t off = gqa_cache_index<Geometry>(physical_page, kv_head, d,
                                                                       key & kPagedKVPageMask);
                    stage_cache_pair(k_dst, v_dst, &cache_k[off], &cache_v[off]);
                }
            } else {
                store_vec(k_dst, make_int4(0, 0, 0, 0));
                store_vec(v_dst, make_int4(0, 0, 0, 0));
            }
        }
        if (!staged) {
            sinfer::ops::cp_commit();
            sinfer::ops::cp_wait<0>();
        }
        __syncthreads();

        float score[QKNt][4];
        if constexpr (QResident) {
            // k outer, so each query fragment is read once per tile. Every score[nt] still
            // accumulates k = 0, 1, ... in order: the same MMAs on the same values as below.
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0f;
            }
#pragma unroll
            for (int k = 0; k < QKKs; ++k) {
                unsigned aq[4];
                const int arow = local_row0 + a_rowoff;
                const int acol = k * 16 + a_coloff;
                ldmatrix_x4(aq[0], aq[1], aq[2], aq[3],
                            smem_addr(&qkv_s[arow * D + gqa_small_t_tc_swz(arow, acol)]));
#pragma unroll
                for (int nt = 0; nt < QKNt; ++nt) {
                    unsigned bf[2];
                    const int brow = nt * 8 + b_rin;
                    const int bcol = k * 16 + b_koff;
                    ldmatrix_x2(bf[0], bf[1],
                                smem_addr(&k_s[brow * D + gqa_small_t_tc_swz(brow, bcol)]));
                    mma_bf16(score[nt][0], score[nt][1], score[nt][2], score[nt][3], aq[0], aq[1],
                             aq[2], aq[3], bf[0], bf[1]);
                }
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0f;
#pragma unroll
                for (int k = 0; k < QKKs; ++k) {
                    unsigned bf[2];
                    const int brow = nt * 8 + b_rin;
                    const int bcol = k * 16 + b_koff;
                    ldmatrix_x2(bf[0], bf[1],
                                smem_addr(&k_s[brow * D + gqa_small_t_tc_swz(brow, bcol)]));
                    mma_bf16(score[nt][0], score[nt][1], score[nt][2], score[nt][3], af_q[k][0],
                             af_q[k][1], af_q[k][2], af_q[k][3], bf[0], bf[1]);
                }
            }
        }

        const int row0 = warp_row0 + gid;
        const int row1 = row0 + 8;
        int q_head0 = 0, token0 = 0, q_head1 = 0, token1 = 0;
        gqa_small_t_tc_row_to_qt<Geometry>(row0, tokens, kv_head, q_head0, token0);
        gqa_small_t_tc_row_to_qt<Geometry>(row1, tokens, kv_head, q_head1, token1);
        const int qabs0 = (row0 < row_count) ? pos[token0] : -1;
        const int qabs1 = (row1 < row_count) ? pos[token1] : -1;
        // A query column's own mask row; the heads of a column share one selection. The mask is
        // laid out like q — [words, full_width, batch] — so a batched round indexes its own
        // sequence's rows and a chunked launch adds its column offset.
        const std::int64_t mask_base = column_base;
        const std::uint32_t* mask0 =
            Sparse && row0 < row_count
                ? block_mask.words + (mask_base + token0) * block_mask.stride
                : nullptr;
        const std::uint32_t* mask1 =
            Sparse && row1 < row_count
                ? block_mask.words + (mask_base + token1) * block_mask.stride
                : nullptr;

        const bool row0_valid = row0 < row_count;
        const bool row1_valid = row1 < row_count;
        const bool same_mask  = (mask1 == mask0);
        constexpr bool kUseTree = TreeMask && !Sparse && !LaneColumns;
        const int tree_base = kUseTree
                                  ? (block_mask.tree_base_pos >= 0 ? block_mask.tree_base_pos : root_pos)
                                  : 0;
        const std::uint32_t tree_mask0 =
            (kUseTree && row0_valid) ? block_mask.tree_ancestor_mask[column_base + token0] : 0xFFFFFFFFU;
        const std::uint32_t tree_mask1 =
            (kUseTree && row1_valid) ? block_mask.tree_ancestor_mask[column_base + token1] : 0xFFFFFFFFU;
        const int qlog0 = (kUseTree && block_mask.tree_depths != nullptr && row0_valid)
                              ? (tree_base + static_cast<int>(block_mask.tree_depths[column_base + token0]))
                              : qabs0;
        const int qlog1 = (kUseTree && block_mask.tree_depths != nullptr && row1_valid)
                              ? (tree_base + static_cast<int>(block_mask.tree_depths[column_base + token1]))
                              : qabs1;
        const auto tree_vis = [&](int key, int qabs, int qlog, std::uint32_t tmask) -> bool {
            if constexpr (!kUseTree) {
                (void)qlog; (void)tmask;
                return key <= qabs && gqa_within_window(qabs, key, sliding_window);
            } else {
                if (!gqa_within_window(qlog, key, sliding_window)) { return false; }
                if (key < tree_base) { return true; }
                const int slot = key - tree_base;
                return slot < 32 && ((tmask >> slot) & 1U) != 0U;
            }
        };
        float bm0 = -CUDART_INF_F, bm1 = -CUDART_INF_F;
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            const int col0 = nt * 8 + 2 * lid;
            const int col1 = col0 + 1;
            // A gathered pair shares its block: col0 is even and a block is four keys.
            const int key0 = Sparse ? gathered_key(kb, col0) : k0 + col0;
            const int key1 = Sparse ? (key0 < 0 ? -1 : key0 + 1) : col1 + k0;
            const bool key0_in_split = (key0 >= split_start && key0 < split_end);
            const bool key1_in_split = (key1 >= split_start && key1 < split_end);
            const bool vis00 = !Sparse || (row0_valid && key0_in_split &&
                                           gqa_block_visible<Sparse, SparseBlock>(mask0, key0));
            const bool vis01 = !Sparse || ((SparseBlock % 2 == 0)
                                               ? vis00
                                               : (row0_valid && key1_in_split &&
                                                  gqa_block_visible<Sparse, SparseBlock>(mask0, key1)));
            const bool vis10 = !Sparse || (same_mask
                                               ? vis00
                                               : (row1_valid && key0_in_split &&
                                                  gqa_block_visible<Sparse, SparseBlock>(mask1, key0)));
            const bool vis11 = !Sparse || ((SparseBlock % 2 == 0)
                                               ? vis10
                                               : (same_mask
                                                      ? vis01
                                                      : (row1_valid && key1_in_split &&
                                                         gqa_block_visible<Sparse, SparseBlock>(mask1, key1))));
            score[nt][0] = (row0_valid && key0_in_split &&
                            tree_vis(key0, qabs0, qlog0, tree_mask0) && vis00)
                               ? score[nt][0] * scale
                               : -CUDART_INF_F;
            score[nt][1] = (row0_valid && key1_in_split &&
                            tree_vis(key1, qabs0, qlog0, tree_mask0) && vis01)
                               ? score[nt][1] * scale
                               : -CUDART_INF_F;
            score[nt][2] = (row1_valid && key0_in_split &&
                            tree_vis(key0, qabs1, qlog1, tree_mask1) && vis10)
                               ? score[nt][2] * scale
                               : -CUDART_INF_F;
            score[nt][3] = (row1_valid && key1_in_split &&
                            tree_vis(key1, qabs1, qlog1, tree_mask1) && vis11)
                               ? score[nt][3] * scale
                               : -CUDART_INF_F;
            bm0 = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
            bm1 = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
        }
        bm0 = warp_max<4>(bm0, FullMask);
        bm1 = warp_max<4>(bm1, FullMask);

        const float nm0    = fmaxf(m0, bm0);
        const float nm1    = fmaxf(m1, bm1);
        const float alpha0 = (m0 == -CUDART_INF_F) ? 0.0f : exp2_approx((m0 - nm0) * Log2E);
        const float alpha1 = (m1 == -CUDART_INF_F) ? 0.0f : exp2_approx((m1 - nm1) * Log2E);

        const float beta0 = (bm0 == -CUDART_INF_F) ? 0.0f : exp2_approx((bm0 - nm0) * Log2E);
        const float beta1 = (bm1 == -CUDART_INF_F) ? 0.0f : exp2_approx((bm1 - nm1) * Log2E);

        float bl0 = 0.0f, bl1 = 0.0f;
        // Resident: P goes straight into the PV MMA's A fragments. Score tile nt holds keys
        // nt * 8 + 2 * lid and + 1 of rows gid and gid + 8, which is the A operand's register
        // (nt % 2) * 2 (row gid) and + 1 (row gid + 8) of k-step nt / 2 -- the registers the
        // ldmatrix of p_sw below would load, rounded to bf16 the same way.
        unsigned pa[QResident ? PVKs : 1][4];
        const auto pack_p = [](float lo, float hi) {
            const __nv_bfloat162 pair = __floats2bfloat162_rn(lo, hi);
            return *reinterpret_cast<const unsigned*>(&pair);
        };
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            const int col0  = nt * 8 + 2 * lid;
            const int col1  = col0 + 1;
            const float p00 = (bm0 > -CUDART_INF_F && score[nt][0] > -CUDART_INF_F)
                                  ? exp2_approx((score[nt][0] - bm0) * Log2E)
                                  : 0.0f;
            const float p01 = (bm0 > -CUDART_INF_F && score[nt][1] > -CUDART_INF_F)
                                  ? exp2_approx((score[nt][1] - bm0) * Log2E)
                                  : 0.0f;
            const float p10 = (bm1 > -CUDART_INF_F && score[nt][2] > -CUDART_INF_F)
                                  ? exp2_approx((score[nt][2] - bm1) * Log2E)
                                  : 0.0f;
            const float p11 = (bm1 > -CUDART_INF_F && score[nt][3] > -CUDART_INF_F)
                                  ? exp2_approx((score[nt][3] - bm1) * Log2E)
                                  : 0.0f;
            bl0 += p00 + p01;
            bl1 += p10 + p11;
            if constexpr (QResident) {
                pa[nt / 2][(nt % 2) * 2]     = pack_p(p00, p01);
                pa[nt / 2][(nt % 2) * 2 + 1] = pack_p(p10, p11);
            } else {
                p_sw[gid * Bc + gqa_small_t_tc_swz32(gid, col0)]           = __float2bfloat16(p00);
                p_sw[gid * Bc + gqa_small_t_tc_swz32(gid, col1)]           = __float2bfloat16(p01);
                p_sw[(gid + 8) * Bc + gqa_small_t_tc_swz32(gid + 8, col0)] = __float2bfloat16(p10);
                p_sw[(gid + 8) * Bc + gqa_small_t_tc_swz32(gid + 8, col1)] = __float2bfloat16(p11);
            }
        }
        bl0 = warp_sum<4>(bl0, FullMask);
        bl1 = warp_sum<4>(bl1, FullMask);

        l0 = __fmaf_rn(l0, alpha0, bl0 * beta0);
        l1 = __fmaf_rn(l1, alpha1, bl1 * beta1);
        m0 = nm0;
        m1 = nm1;
        __syncwarp();

#pragma unroll
        for (int n = 0; n < PVNt; ++n) {
            float tile_acc[4] = {};
#pragma unroll
            for (int k = 0; k < PVKs; ++k) {
                unsigned pf[4];
                if constexpr (QResident) {
                    pf[0] = pa[k][0];
                    pf[1] = pa[k][1];
                    pf[2] = pa[k][2];
                    pf[3] = pa[k][3];
                } else {
                    const int pcol = k * 16 + a_coloff;
                    ldmatrix_x4(pf[0], pf[1], pf[2], pf[3],
                                smem_addr(&p_sw[a_rowoff * Bc + gqa_small_t_tc_swz32(a_rowoff, pcol)]));
                }
                unsigned vf[2];
                const int vrow = k * 16 + b_koff + b_rin;
                const int vcol = output_begin + n * 8;
                ldmatrix_x2_t(vf[0], vf[1],
                              smem_addr(&v_s[vrow * D + gqa_small_t_tc_swz(vrow, vcol)]));
                mma_bf16(tile_acc[0], tile_acc[1], tile_acc[2], tile_acc[3], pf[0], pf[1], pf[2], pf[3],
                         vf[0], vf[1]);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[n][i] = __fmaf_rn(acc[n][i], i < 2 ? alpha0 : alpha1,
                                      tile_acc[i] * (i < 2 ? beta0 : beta1));
            }
        }
        __syncthreads();
    }
    } // for (int part_idx = orig_split; ...)

    if (!q_loaded) {
        write_neutral();
        return;
    }

    if (lid == 0 && warp < RowWarps) {
        const int row0 = warp_row0 + gid;
        const int row1 = row0 + 8;
        if (row0 < row_count) {
            int q_head = 0;
            int token  = 0;
            gqa_small_t_tc_row_to_qt<Geometry>(row0, tokens, kv_head, q_head, token);
            partial_m[gqa_partial_stat_index<Geometry>(q_head, token, split, tokens)] = m0;
            partial_l[gqa_partial_stat_index<Geometry>(q_head, token, split, tokens)] = l0;
        }
        if (row1 < row_count) {
            int q_head = 0;
            int token  = 0;
            gqa_small_t_tc_row_to_qt<Geometry>(row1, tokens, kv_head, q_head, token);
            partial_m[gqa_partial_stat_index<Geometry>(q_head, token, split, tokens)] = m1;
            partial_l[gqa_partial_stat_index<Geometry>(q_head, token, split, tokens)] = l1;
        }
    }

    // Preserve split numerators until normalization. Rounding the unnormalized
    // sum to BF16 here adds a second rounding absent from prompt attention.
    if constexpr (kNvfp4Cache && D == 256) {
        static_assert((QResident ? ResidentSmem::kBytes : Smem::kQkvBytes) >=
                      16 * 256 * static_cast<int>(sizeof(float)));
        float* s_acc = reinterpret_cast<float*>(gqa_small_t_smem);
        const int my_rg = warp % RowWarps;
        for (int rg = 0; rg < RowWarps; ++rg) {
            __syncthreads();
            for (int idx = tid; idx < 16 * 256; idx += Threads) { s_acc[idx] = 0.0f; }
            __syncthreads();
            if (my_rg == rg) {
#pragma unroll
                for (int n = 0; n < PVNt; ++n) {
                    const int d = output_begin + n * 8 + 2 * lid;
                    s_acc[gid * 256 + d]           = acc[n][0];
                    s_acc[gid * 256 + d + 1]       = acc[n][1];
                    s_acc[(gid + 8) * 256 + d]     = acc[n][2];
                    s_acc[(gid + 8) * 256 + d + 1] = acc[n][3];
                }
            }
            __syncthreads();
            for (int r = warp; r < 16; r += Wc) {
                float reg[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) { reg[j] = s_acc[r * 256 + lane + 32 * j]; }
                fwht256_regs(reg, lane, kFwht256NormScale);
#pragma unroll
                for (int j = 0; j < 8; ++j) { s_acc[r * 256 + lane + 32 * j] = reg[j]; }
            }
            __syncthreads();
            if (my_rg == rg) {
                const int row0 = row_base + rg * 16 + gid;
                const int row1 = row0 + 8;
#pragma unroll
                for (int n = 0; n < PVNt; ++n) {
                    const int d = output_begin + n * 8 + 2 * lid;
                    if (row0 < row_count) {
                        int q_head = 0, token = 0;
                        gqa_small_t_tc_row_to_qt<Geometry>(row0, tokens, kv_head, q_head, token);
                        if (gqa_valid_q_head<Geometry>(kv_head, q_head)) {
                            const auto dst =
                                gqa_partial_acc_index<Geometry>(q_head, d, token, split, tokens);
                            store_vec(&partial_acc[dst],
                                      make_float2(s_acc[gid * 256 + d], s_acc[gid * 256 + d + 1]));
                        }
                    }
                    if (row1 < row_count) {
                        int q_head = 0, token = 0;
                        gqa_small_t_tc_row_to_qt<Geometry>(row1, tokens, kv_head, q_head, token);
                        if (gqa_valid_q_head<Geometry>(kv_head, q_head)) {
                            const auto dst =
                                gqa_partial_acc_index<Geometry>(q_head, d, token, split, tokens);
                            store_vec(&partial_acc[dst], make_float2(s_acc[(gid + 8) * 256 + d],
                                                                     s_acc[(gid + 8) * 256 + d + 1]));
                        }
                    }
                }
            }
        }
    } else {
#pragma unroll
        for (int n = 0; n < PVNt; ++n) {
            const int d    = output_begin + n * 8 + 2 * lid;
            const int row0 = warp_row0 + gid;
            const int row1 = row0 + 8;
            if (row0 < row_count) {
                int q_head = 0, token = 0;
                gqa_small_t_tc_row_to_qt<Geometry>(row0, tokens, kv_head, q_head, token);
                if (gqa_valid_q_head<Geometry>(kv_head, q_head)) {
                    const auto dst = gqa_partial_acc_index<Geometry>(q_head, d, token, split, tokens);
                    store_vec(&partial_acc[dst], make_float2(acc[n][0], acc[n][1]));
                }
            }
            if (row1 < row_count) {
                int q_head = 0, token = 0;
                gqa_small_t_tc_row_to_qt<Geometry>(row1, tokens, kv_head, q_head, token);
                if (gqa_valid_q_head<Geometry>(kv_head, q_head)) {
                    const auto dst = gqa_partial_acc_index<Geometry>(q_head, d, token, split, tokens);
                    store_vec(&partial_acc[dst], make_float2(acc[n][2], acc[n][3]));
                }
            }
        }
    }
}

} // namespace sinfer::ops
