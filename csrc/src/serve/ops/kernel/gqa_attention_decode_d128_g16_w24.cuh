#pragma once

// sinfer::ops - split-KV GQA small-T attention, dedicated width-17..24 resident-Q kernel
// for Gqa128_32q2 (HeadDim=128, QHeads=32, KVHeads=2, GroupSize=16; Muse-Glimmer-1.5).
//
// Partitioned into 2 concurrent 12-token row-CTAs per KV head (grid.x = KVHeads * 2 = 4):
//   - Each CTA owns 12 tokens (192 query rows) with 12 warps (384 threads, 1 token/warp),
//     keeping 100% of its Q rows resident in swizzled SMEM:
//       48 KiB Q + 16 KiB K/V + 256 B page table = 64.25 KiB <= 99 KiB (1 CTA/SM on RTX 5090).
//   - With 384 threads/CTA (1 CTA/SM), RTX 5090 supplies 168 regs/thread while each warp
//     holds 1 token (64 FP32 acc regs), keeping registers <= 168 with 0 stack / 0 spills.
//   - Both row-CTAs of each (kv_head, split) launch back-to-back in the same grid on the
//     exact same split range, sharing the K/V pages live in RTX 5090's 96 MiB L2 cache
//     (1 HBM scan, 1 partial kernel + 1 reduce kernel instead of ChunkedSmallT's W16 + W8
//     serial passes and 2x reduce kernels across all 52 layers).
//   - Uses exact gqa_attention_decode_bf16.cuh tile_acc*beta0 softmax order for bit-exact
//     parity with W16 / W8 / w4 across FP8 SWA, NVFP4 Global, TreeMask, DirectWrite & gate.

#include "ops/kernel/gqa_attention_decode_bf16.cuh"

#include <cuda_bf16.h>
#include <math_constants.h>

#include <cstdint>

namespace sinfer::ops {

template <typename CacheInput, bool Nvfp4, bool TreeMask, bool DirectWrite = false>
__launch_bounds__(384, 1)
__global__ void gqa_attention_d128_g16_w24_partial_kernel(
    const __nv_bfloat16* __restrict__ q, CacheInput input, const std::int32_t* __restrict__ pos,
    std::uint8_t* __restrict__ cache_k, std::uint8_t* __restrict__ cache_v,
    const std::int32_t* __restrict__ block_tables, const std::int32_t* __restrict__ valid_columns,
    const std::int32_t* __restrict__ table_rows, std::int32_t table_stride,
    std::int32_t tokens, std::int32_t full_width, std::int32_t column_begin,
    std::int32_t logical_capacity, std::int32_t sliding_window, float scale,
    float* __restrict__ partial_acc, float* __restrict__ partial_m, float* __restrict__ partial_l,
    GqaBlockMask block_mask = GqaBlockMask{},
    const std::int32_t* __restrict__ lane_columns = nullptr,
    const std::uint8_t* __restrict__ k_scales = nullptr,
    const std::uint8_t* __restrict__ v_scales = nullptr,
    __nv_bfloat16* __restrict__ direct_out = nullptr,
    const __nv_bfloat16* __restrict__ direct_gate = nullptr) {
    using Geometry = Gqa128_32q2;
    static_assert(!(Nvfp4 && CacheInput::writes_cache),
                  "NVFP4 appends via gqa_nvfp4_append before decode");

    constexpr int MaxTokens     = 24;
    constexpr int WarpsPerCta   = 12;
    constexpr int RowWarps      = 12;
    constexpr int Br            = RowWarps * 16;     // 192 rows = 12 tokens per CTA
    constexpr int Bc            = 32;
    constexpr int D             = Geometry::HeadDim; // 128
    constexpr int Threads       = WarpsPerCta * 32;  // 384
    constexpr int QKNt          = Bc / 8;            // 4
    constexpr int QKKs          = D / 16;            // 8
    constexpr int PVNt          = D / 8;             // 16
    constexpr int PVKs          = Bc / 16;           // 2
    constexpr int PageIds       = 64;
    constexpr float Log2E       = 1.4426950408889634074f;
    constexpr unsigned FullMask = 0xffffffffu;
    constexpr bool kNvfp4Cache  = Nvfp4;
    constexpr bool kFp8Cache    = !Nvfp4;

    using ResidentSmem = GqaSmallTTcResidentSmem<Geometry, RowWarps>;
    static_assert(ResidentSmem::kBc == Bc);
    static_assert(ResidentSmem::kBytes == 65792); // 48 KiB Q + 16 KiB KV + 256 B pages

    extern __shared__ __align__(16) unsigned char gqa_d128_g16_w24_smem[];
    const auto q_smem = [&]() -> __nv_bfloat16* {
        return reinterpret_cast<__nv_bfloat16*>(gqa_d128_g16_w24_smem);
    };
    const auto k_smem = [&]() -> __nv_bfloat16* {
        return reinterpret_cast<__nv_bfloat16*>(gqa_d128_g16_w24_smem + ResidentSmem::kQBytes);
    };
    const auto v_smem = [&]() -> __nv_bfloat16* {
        return reinterpret_cast<__nv_bfloat16*>(gqa_d128_g16_w24_smem + ResidentSmem::kQBytes) +
               Bc * D;
    };
    const auto pages_smem = [&]() -> std::int32_t* {
        return reinterpret_cast<std::int32_t*>(
            gqa_d128_g16_w24_smem + ResidentSmem::kQBytes + ResidentSmem::kKvBytes);
    };

    sinfer::pdl::wait_for_dependencies();
    sinfer::pdl::trigger_dependents();

    const int flat_x      = static_cast<int>(blockIdx.x);
    const int kv_head     = flat_x >> 1;
    const int row_part    = flat_x & 1;
    const int tok_base    = row_part * RowWarps; // 0 or 12
    const int split       = static_cast<int>(blockIdx.y);
    const int batch       = static_cast<int>(blockIdx.z);
    const int split_count = static_cast<int>(gridDim.y);
    const int tid         = static_cast<int>(threadIdx.x);
    const int warp        = tid >> 5;
    const int lane        = tid & 31;

    int valid_tokens = tokens;
    if (valid_columns != nullptr) {
        const int remaining = valid_columns[batch] - column_begin;
        valid_tokens        = remaining <= 0 ? 0 : (remaining < tokens ? remaining : tokens);
    }
    const int part_tokens = max(0, min(RowWarps, tokens - tok_base));
    const int part_rows   = part_tokens * Geometry::GroupSize;

    int column_base = column_begin;
    if (lane_columns != nullptr) {
        column_base = lane_columns[batch];
    } else if (batch != 0) {
        column_base += batch * full_width;
    }

    auto write_neutral = [&]() {
        if (part_tokens <= 0) { return; }
        if constexpr (DirectWrite) {
            constexpr int kZeroChunks = D / 8;
            for (int idx = tid; idx < part_rows * kZeroChunks; idx += Threads) {
                const int local_row = idx / kZeroChunks;
                const int d         = (idx - local_row * kZeroChunks) * 8;
                const int tok_off   = local_row / Geometry::GroupSize;
                const int q_head =
                    kv_head * Geometry::GroupSize + (local_row - tok_off * Geometry::GroupSize);
                const int token = tok_base + tok_off;
                if (gqa_valid_q_head<Geometry>(kv_head, q_head)) {
                    store_vec(&direct_out[gqa_q_index<Geometry>(q_head, d, column_base + token)],
                              make_int4(0, 0, 0, 0));
                }
            }
            return;
        }
        float* p_acc = partial_acc;
        float* p_m   = partial_m;
        float* p_l   = partial_l;
        if (batch != 0) {
            const std::int64_t stat_off =
                static_cast<std::int64_t>(batch) * Geometry::QHeads * tokens * split_count;
            p_acc += stat_off * D;
            p_m += stat_off;
            p_l += stat_off;
        }
        for (int local_row = tid; local_row < part_rows; local_row += Threads) {
            const int tok_off = local_row / Geometry::GroupSize;
            const int q_head =
                kv_head * Geometry::GroupSize + (local_row - tok_off * Geometry::GroupSize);
            const int token = tok_base + tok_off;
            if (gqa_valid_q_head<Geometry>(kv_head, q_head)) {
                p_m[gqa_partial_stat_index<Geometry>(q_head, token, split, tokens)] = -CUDART_INF_F;
                p_l[gqa_partial_stat_index<Geometry>(q_head, token, split, tokens)] = 0.0f;
            }
        }
        for (int idx = tid; idx < part_rows * D; idx += Threads) {
            const int local_row = idx / D;
            const int d         = idx - local_row * D;
            const int tok_off   = local_row / Geometry::GroupSize;
            const int q_head =
                kv_head * Geometry::GroupSize + (local_row - tok_off * Geometry::GroupSize);
            const int token = tok_base + tok_off;
            if (gqa_valid_q_head<Geometry>(kv_head, q_head)) {
                p_acc[gqa_partial_acc_index<Geometry>(q_head, d, token, split, tokens)] = 0.0f;
            }
        }
    };

    if (tokens > MaxTokens) { __trap(); }
    if (kv_head < 0 || kv_head >= Geometry::KVHeads || tokens < 1 || split_count <= 0) {
        return;
    }
    if (part_tokens <= 0) { return; }
    if (valid_tokens == 0) {
        write_neutral();
        return;
    }

    const std::int32_t first_pos = pos[column_base];
    const std::int32_t last_pos  = pos[column_base + tokens - 1];
    if (first_pos < 0 || last_pos < 0 || last_pos >= logical_capacity) {
        write_neutral();
        return;
    }

    const std::int32_t root_pos =
        TreeMask ? (block_mask.tree_shared_root
                        ? pos[0]
                        : (lane_columns == nullptr ? pos[column_base - column_begin] : first_pos))
                 : first_pos;
    const int key_lo             = gqa_small_t_key_lo(root_pos, sliding_window);
    const int key_hi             = last_pos + 1;
    const int u_first_page       = key_lo >> kPagedKVPageShift;
    const int u_end_page         = (last_pos >> kPagedKVPageShift) + 1;
    const int u_total_pages      = u_end_page - u_first_page;
    const int active_split_count = gqa_uniform_page_active_splits(key_lo, last_pos, split_count);
    if (split >= active_split_count) {
        if constexpr (DirectWrite) { write_neutral(); }
        return;
    }

    const int base_pages    = u_total_pages / active_split_count;
    const int rem_pages     = u_total_pages - base_pages * active_split_count;
    const int u_p0          = u_first_page + split * base_pages + min(split, rem_pages);
    const int u_p1          = u_p0 + base_pages + (split < rem_pages ? 1 : 0);
    const int u_range_start = max(key_lo, u_p0 << kPagedKVPageShift);
    const int u_range_end   = min(key_hi, u_p1 << kPagedKVPageShift);
    if (u_range_start >= u_range_end) {
        write_neutral();
        return;
    }

    // Load all 12 tokens (192 rows) for this row_part into swizzled SMEM once up-front
    // so `q` is dead before the KV loop begins.
    {
        const __nv_bfloat16* q_batch =
            q + static_cast<std::int64_t>(D) * Geometry::QHeads * (column_base + tok_base);
        __nv_bfloat16* q_s     = q_smem();
        constexpr int kQChunks = Br * (D / 8); // 192 * 16 = 3072 = 8 * 384 exact
        for (int chunk = tid; chunk < kQChunks; chunk += Threads) {
            const int local = chunk / (D / 8);
            const int d     = (chunk - local * (D / 8)) * 8;
            int q_head      = 0;
            int tok_off     = 0;
            gqa_small_t_tc_row_to_qt<Geometry>(local, part_tokens, kv_head, q_head, tok_off);
            int4 val = make_int4(0, 0, 0, 0);
            if (local < part_rows && gqa_valid_q_head<Geometry>(kv_head, q_head)) {
                val = load_vec<int4>(&q_batch[gqa_q_index<Geometry>(q_head, d, tok_off)]);
            }
            store_vec(&q_s[local * D + gqa_small_t_tc_swz(local, d)], val);
        }
    }

    // Per-warp token metadata: warp 0..11 serves token (tok_base + warp).
    const int my_token      = tok_base + warp;
    const bool tok_valid    = my_token < tokens;
    const int qabs          = tok_valid ? pos[column_base + my_token] : -1;
    constexpr bool kUseTree = TreeMask;
    const int tree_base =
        kUseTree ? (block_mask.tree_base_pos >= 0 ? block_mask.tree_base_pos : root_pos) : 0;
    const std::uint32_t tree_mask =
        (kUseTree && tok_valid) ? block_mask.tree_ancestor_mask[column_base + my_token]
                                : 0xFFFFFFFFU;
    const int qlog =
        (kUseTree && block_mask.tree_depths != nullptr && tok_valid)
            ? (tree_base + static_cast<int>(block_mask.tree_depths[column_base + my_token]))
            : qabs;
    const auto tree_vis = [&](int key) -> bool {
        if constexpr (!kUseTree) {
            return key <= qabs && gqa_within_window(qabs, key, sliding_window);
        } else {
            if (!gqa_within_window(qlog, key, sliding_window)) { return false; }
            if (key < tree_base) { return true; }
            const int slot = key - tree_base;
            return slot < 32 && ((tree_mask >> slot) & 1U) != 0U;
        }
    };

    float acc[PVNt][4];
#pragma unroll
    for (int n = 0; n < PVNt; ++n) {
#pragma unroll
        for (int i = 0; i < 4; ++i) { acc[n][i] = 0.0f; }
    }
    float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F, l0 = 0.0f, l1 = 0.0f;

    constexpr int kPerThread = (Bc * (D / 8) + Threads - 1) / Threads;
    static_assert(kPerThread == 2 && kPagedKVPageSize % Bc == 0);
    int2 next_k[kFp8Cache ? kPerThread : 1];
    int2 next_v[kFp8Cache ? kPerThread : 1];
    unsigned nv_k[kNvfp4Cache ? kPerThread : 1];
    unsigned nv_v[kNvfp4Cache ? kPerThread : 1];
    std::uint8_t nv_ks[kNvfp4Cache ? kPerThread : 1];
    std::uint8_t nv_vs[kNvfp4Cache ? kPerThread : 1];

    const auto stage_fp8_pair = [](__nv_bfloat16* k_dst, __nv_bfloat16* v_dst,
                                   const std::uint8_t* k_src, const std::uint8_t* v_src) {
        const int2 k_raw = load_vec<int2>(k_src);
        const int2 v_raw = load_vec<int2>(v_src);
        store_vec(k_dst, gqa_kv_dequant_fp8x8_raw(k_raw));
        store_vec(v_dst, gqa_kv_dequant_fp8x8_raw(v_raw));
    };

    for (int cp = u_p0; cp < u_p1; cp += PageIds) {
        const int cp_end      = min(cp + PageIds, u_p1);
        const int split_start = max(u_range_start, cp << kPagedKVPageShift);
        const int split_end   = min(u_range_end, cp_end << kPagedKVPageShift);
        if (split_start >= split_end) { continue; }

        const int first_tile = (split_start / Bc) * Bc;
        const int first_page = first_tile >> kPagedKVPageShift;
        {
            const int table_row = table_rows == nullptr ? 0 : table_rows[batch];
            const std::int32_t* block_table =
                block_tables + static_cast<std::int64_t>(table_row) * table_stride;
            // Only row_part == 0 appends to global KV cache to avoid duplicate global stores;
            // both row_parts read newly-appended keys directly from input.k/v via from_new.
            if constexpr (CacheInput::writes_cache) {
                if ((static_cast<int>(blockIdx.x) & 1) == 0 && last_pos >= split_start &&
                    first_pos < split_end) {
                    const __nv_bfloat16* k_in =
                        input.k + static_cast<std::int64_t>(D) * Geometry::KVHeads * column_base;
                    const __nv_bfloat16* v_in =
                        input.v + static_cast<std::int64_t>(D) * Geometry::KVHeads * column_base;
                    const int append_chunks = valid_tokens * (D / 8);
                    for (int chunk = tid; chunk < append_chunks; chunk += Threads) {
                        const int token = chunk / (D / 8);
                        const int d     = (chunk - token * (D / 8)) * 8;
                        const int p_tok = pos[column_base + token];
                        if (p_tok >= split_start && p_tok < split_end && p_tok >= 0 &&
                            p_tok < logical_capacity) {
                            const std::int64_t new_off =
                                gqa_kv_new_index<Geometry>(kv_head, d, token);
                            const int physical_page = paged_kv_physical_page(block_table, p_tok);
                            const std::int64_t cache_off = gqa_cache_index<Geometry>(
                                physical_page, kv_head, d, p_tok & kPagedKVPageMask);
                            gqa_kv_store_fp8x8(&cache_k[cache_off], &k_in[new_off]);
                            gqa_kv_store_fp8x8(&cache_v[cache_off], &v_in[new_off]);
                        }
                    }
                }
            }

            const int page_count = ((split_end - 1) >> kPagedKVPageShift) - first_page + 1;
            for (int page = tid; page < page_count; page += Threads) {
                pages_smem()[page] = block_table[first_page + page];
            }
        }
        __syncthreads();

        const int key_blocks = div_up(split_end - first_tile, Bc);
        int physical_page    = pages_smem()[0];
        const auto cached_tile = [&](int tile_k0) {
            bool cached = tile_k0 >= split_start && tile_k0 + Bc <= split_end;
            if constexpr (CacheInput::writes_cache) { cached = cached && tile_k0 + Bc <= first_pos; }
            return cached;
        };

        bool next_loaded = false;
        if constexpr (kFp8Cache) {
            if (key_blocks > 0 && cached_tile(first_tile)) {
                gqa_small_t_load_fp8_tile<Geometry, Bc, Threads>(
                    next_k, next_v, cache_k, cache_v, physical_page, kv_head, first_tile, tid);
                next_loaded = true;
            }
        }
        bool nv_loaded = false;
        if constexpr (kNvfp4Cache) {
            if (key_blocks > 0 && cached_tile(first_tile)) {
                gqa_small_t_load_nvfp4_tile<Geometry, Bc, Threads>(
                    nv_k, nv_v, nv_ks, nv_vs, cache_k, cache_v, k_scales, v_scales, physical_page,
                    kv_head, first_tile, tid);
                nv_loaded = true;
            }
        }

        for (int kb = 0; kb < key_blocks; ++kb) {
            const int k0 = first_tile + kb * Bc;
            if (kb != 0 && (k0 & kPagedKVPageMask) == 0) {
                physical_page = pages_smem()[(k0 >> kPagedKVPageShift) - first_page];
            }
            bool staged = false;
            if constexpr (kFp8Cache) {
                if (next_loaded) {
                    gqa_small_t_widen_fp8_tile<D, Bc, Threads>(
                        k_smem(), v_smem(), next_k, next_v, tid);
                    staged = true;
                }
                const int next_k0 = k0 + Bc;
                next_loaded       = kb + 1 < key_blocks && cached_tile(next_k0);
                if (next_loaded) {
                    const int next_page =
                        (next_k0 & kPagedKVPageMask) == 0
                            ? pages_smem()[(next_k0 >> kPagedKVPageShift) - first_page]
                            : physical_page;
                    gqa_small_t_load_fp8_tile<Geometry, Bc, Threads>(
                        next_k, next_v, cache_k, cache_v, next_page, kv_head, next_k0, tid);
                }
            }
            if constexpr (kNvfp4Cache) {
                if (nv_loaded) {
                    gqa_small_t_widen_nvfp4_tile<D, Bc, Threads>(
                        k_smem(), v_smem(), nv_k, nv_v, nv_ks, nv_vs, tid);
                    staged = true;
                }
                const int next_nv = k0 + Bc;
                nv_loaded         = kb + 1 < key_blocks && cached_tile(next_nv);
                if (nv_loaded) {
                    const int next_page =
                        (next_nv & kPagedKVPageMask) == 0
                            ? pages_smem()[(next_nv >> kPagedKVPageShift) - first_page]
                            : physical_page;
                    gqa_small_t_load_nvfp4_tile<Geometry, Bc, Threads>(
                        nv_k, nv_v, nv_ks, nv_vs, cache_k, cache_v, k_scales, v_scales, next_page,
                        kv_head, next_nv, tid);
                }
            }

            if (!staged) {
                __nv_bfloat16* k_s = k_smem();
                __nv_bfloat16* v_s = v_smem();
#pragma unroll 1
                for (int chunk = tid; chunk < Bc * (D / 8); chunk += Threads) {
                    const int key_l      = chunk / (D / 8);
                    const int d          = (chunk - key_l * (D / 8)) * 8;
                    const int key        = k0 + key_l;
                    __nv_bfloat16* k_dst = &k_s[key_l * D + gqa_small_t_tc_swz(key_l, d)];
                    __nv_bfloat16* v_dst = &v_s[key_l * D + gqa_small_t_tc_swz(key_l, d)];
                    if (key >= split_start && key < split_end) {
                        if constexpr (CacheInput::writes_cache) {
                            const int new_token = key - first_pos;
                            const bool from_new =
                                new_token >= 0 && new_token < valid_tokens && key >= first_pos;
                            if (from_new) {
                                const __nv_bfloat16* k_in =
                                    input.k +
                                    static_cast<std::int64_t>(D) * Geometry::KVHeads * column_base;
                                const __nv_bfloat16* v_in =
                                    input.v +
                                    static_cast<std::int64_t>(D) * Geometry::KVHeads * column_base;
                                const std::int64_t off =
                                    gqa_kv_new_index<Geometry>(kv_head, d, new_token);
                                store_vec(k_dst, gqa_kv_round_fp8x8(&k_in[off]));
                                store_vec(v_dst, gqa_kv_round_fp8x8(&v_in[off]));
                            } else {
                                const std::int64_t off = gqa_cache_index<Geometry>(
                                    physical_page, kv_head, d, key & kPagedKVPageMask);
                                stage_fp8_pair(k_dst, v_dst, &cache_k[off], &cache_v[off]);
                            }
                        } else if constexpr (kNvfp4Cache) {
                            gqa_small_t_stage_nvfp4<Geometry>(
                                k_dst, v_dst, cache_k, cache_v, k_scales, v_scales, physical_page,
                                kv_head, d, key & kPagedKVPageMask);
                        } else {
                            const std::int64_t off = gqa_cache_index<Geometry>(
                                physical_page, kv_head, d, key & kPagedKVPageMask);
                            stage_fp8_pair(k_dst, v_dst, &cache_k[off], &cache_v[off]);
                        }
                    } else {
                        store_vec(k_dst, make_int4(0, 0, 0, 0));
                        store_vec(v_dst, make_int4(0, 0, 0, 0));
                    }
                }
            }
            __syncthreads();

            const int warp_row0 = warp * 16;
            const int a_mat     = lane >> 3;
            const int a_rin     = lane & 7;
            const int a_rowoff  = a_rin + ((a_mat & 1) << 3);
            const int a_coloff  = (a_mat >> 1) << 3;
            const int b_rin     = lane & 7;
            const int b_koff    = ((lane >> 3) & 1) << 3;

            float score[QKNt][4];
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0f;
            }
#pragma unroll 1
            for (int k = 0; k < QKKs; ++k) {
                unsigned aq[4];
                const int arow = warp_row0 + a_rowoff;
                const int acol = k * 16 + a_coloff;
                ldmatrix_x4(aq[0], aq[1], aq[2], aq[3],
                            smem_addr(&q_smem()[arow * D + gqa_small_t_tc_swz(arow, acol)]));
#pragma unroll
                for (int nt = 0; nt < QKNt; ++nt) {
                    unsigned bf[2];
                    const int brow = nt * 8 + b_rin;
                    const int bcol = k * 16 + b_koff;
                    ldmatrix_x2(bf[0], bf[1],
                                smem_addr(&k_smem()[brow * D + gqa_small_t_tc_swz(brow, bcol)]));
                    mma_bf16(score[nt][0], score[nt][1], score[nt][2], score[nt][3], aq[0], aq[1],
                             aq[2], aq[3], bf[0], bf[1]);
                }
            }

            const int lid = lane & 3;
            float bm0 = -CUDART_INF_F, bm1 = -CUDART_INF_F;
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                const int col0  = nt * 8 + 2 * lid;
                const int key0  = k0 + col0;
                const int key1  = key0 + 1;
                const bool vis0 = tok_valid && (key0 >= split_start && key0 < split_end) &&
                                  tree_vis(key0);
                const bool vis1 = tok_valid && (key1 >= split_start && key1 < split_end) &&
                                  tree_vis(key1);
                score[nt][0] = vis0 ? score[nt][0] * scale : -CUDART_INF_F;
                score[nt][1] = vis1 ? score[nt][1] * scale : -CUDART_INF_F;
                score[nt][2] = vis0 ? score[nt][2] * scale : -CUDART_INF_F;
                score[nt][3] = vis1 ? score[nt][3] * scale : -CUDART_INF_F;
                bm0 = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
                bm1 = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
            }
            bm0 = warp_max<4>(bm0, FullMask);
            bm1 = warp_max<4>(bm1, FullMask);

            const float nm0    = fmaxf(m0, bm0);
            const float nm1    = fmaxf(m1, bm1);
            const float alpha0 = (m0 == -CUDART_INF_F) ? 0.0f : exp2_approx((m0 - nm0) * Log2E);
            const float alpha1 = (m1 == -CUDART_INF_F) ? 0.0f : exp2_approx((m1 - nm1) * Log2E);
            const float beta0  = (bm0 == -CUDART_INF_F) ? 0.0f : exp2_approx((bm0 - nm0) * Log2E);
            const float beta1  = (bm1 == -CUDART_INF_F) ? 0.0f : exp2_approx((bm1 - nm1) * Log2E);

            float bl0 = 0.0f, bl1 = 0.0f;
            unsigned pa[PVKs][4];
            const auto pack_p = [](float lo, float hi) {
                const __nv_bfloat162 pair = __floats2bfloat162_rn(lo, hi);
                return *reinterpret_cast<const unsigned*>(&pair);
            };
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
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
                pa[nt / 2][(nt % 2) * 2]     = pack_p(p00, p01);
                pa[nt / 2][(nt % 2) * 2 + 1] = pack_p(p10, p11);
            }
            bl0 = warp_sum<4>(bl0, FullMask);
            bl1 = warp_sum<4>(bl1, FullMask);

            l0 = __fmaf_rn(l0, alpha0, bl0 * beta0);
            l1 = __fmaf_rn(l1, alpha1, bl1 * beta1);
            m0 = nm0;
            m1 = nm1;
            __syncwarp();

            __nv_bfloat16* v_s = v_smem();
#pragma unroll
            for (int n = 0; n < PVNt; ++n) {
                float tile_acc[4] = {};
#pragma unroll
                for (int k = 0; k < PVKs; ++k) {
                    unsigned vf[2];
                    const int vrow = k * 16 + (((lane >> 3) & 1) << 3) + (lane & 7);
                    const int vcol = n * 8;
                    ldmatrix_x2_t(vf[0], vf[1],
                                  smem_addr(&v_s[vrow * D + gqa_small_t_tc_swz(vrow, vcol)]));
                    mma_bf16(tile_acc[0], tile_acc[1], tile_acc[2], tile_acc[3], pa[k][0],
                             pa[k][1], pa[k][2], pa[k][3], vf[0], vf[1]);
                }
                acc[n][0] = __fmaf_rn(acc[n][0], alpha0, tile_acc[0] * beta0);
                acc[n][1] = __fmaf_rn(acc[n][1], alpha0, tile_acc[1] * beta0);
                acc[n][2] = __fmaf_rn(acc[n][2], alpha1, tile_acc[2] * beta1);
                acc[n][3] = __fmaf_rn(acc[n][3], alpha1, tile_acc[3] * beta1);
                if ((n & 1) == 1 && n + 1 < PVNt) { __syncwarp(); }
            }
            __syncthreads();
        }
    }

    // Recompute coordinates from hardware registers in epilogue so loop register pressure
    // stays well below 168 regs/thread with 0 stack / 0 spills.
    {
        const int e_flat_x = static_cast<int>(blockIdx.x);
        const int e_kvh    = e_flat_x >> 1;
        const int e_part   = e_flat_x & 1;
        const int e_tid    = static_cast<int>(threadIdx.x);
        const int e_warp   = e_tid >> 5;
        const int e_lane   = e_tid & 31;
        const int e_tok    = e_part * RowWarps + e_warp;
        if (e_tok < tokens) {
            const int gid     = e_lane >> 2;
            const int lid     = e_lane & 3;
            const int q_head0 = e_kvh * Geometry::GroupSize + gid;
            const int q_head1 = q_head0 + 8;
            if constexpr (DirectWrite) {
                const int e_batch = static_cast<int>(blockIdx.z);
                int e_col_base    = column_begin;
                if (lane_columns != nullptr) {
                    e_col_base = lane_columns[e_batch];
                } else if (e_batch != 0) {
                    e_col_base += e_batch * full_width;
                }
                int e_valid = tokens;
                if (valid_columns != nullptr) {
                    const int rem = valid_columns[e_batch] - column_begin;
                    e_valid       = rem <= 0 ? 0 : (rem < tokens ? rem : tokens);
                }
                const int out_col = e_col_base + e_tok;
                const bool col_ok = (e_tok < e_valid);
                const bool ok0    = col_ok && (m0 > -CUDART_INF_F) && (l0 > 0.0f);
                const bool ok1    = col_ok && (m1 > -CUDART_INF_F) && (l1 > 0.0f);
                const float inv0  = ok0 ? (1.0f / l0) : 0.0f;
                const float inv1  = ok1 ? (1.0f / l1) : 0.0f;
#pragma unroll
                for (int n = 0; n < PVNt; ++n) {
                    const int d       = n * 8 + 2 * lid;
                    const auto idx0   = gqa_q_index<Geometry>(q_head0, d, out_col);
                    const auto idx1   = gqa_q_index<Geometry>(q_head1, d, out_col);
                    __nv_bfloat162 b0 = __floats2bfloat162_rn(ok0 ? acc[n][0] * inv0 : 0.0f,
                                                              ok0 ? acc[n][1] * inv0 : 0.0f);
                    __nv_bfloat162 b1 = __floats2bfloat162_rn(ok1 ? acc[n][2] * inv1 : 0.0f,
                                                              ok1 ? acc[n][3] * inv1 : 0.0f);
                    if (direct_gate != nullptr) {
                        const __nv_bfloat162 g0 =
                            *reinterpret_cast<const __nv_bfloat162*>(&direct_gate[idx0]);
                        const __nv_bfloat162 g1 =
                            *reinterpret_cast<const __nv_bfloat162*>(&direct_gate[idx1]);
                        b0 = gqa_sigmoid_gate_mul_pair(g0, b0);
                        b1 = gqa_sigmoid_gate_mul_pair(g1, b1);
                    }
                    *reinterpret_cast<__nv_bfloat162*>(&direct_out[idx0]) = b0;
                    *reinterpret_cast<__nv_bfloat162*>(&direct_out[idx1]) = b1;
                }
            } else {
                const int e_split = static_cast<int>(blockIdx.y);
                const int e_batch = static_cast<int>(blockIdx.z);
                const int e_sc    = static_cast<int>(gridDim.y);
                float* p_acc      = partial_acc;
                float* p_m        = partial_m;
                float* p_l        = partial_l;
                if (e_batch != 0) {
                    const std::int64_t stat_off =
                        static_cast<std::int64_t>(e_batch) * Geometry::QHeads * tokens * e_sc;
                    p_acc += stat_off * D;
                    p_m += stat_off;
                    p_l += stat_off;
                }
                if (lid == 0) {
                    p_m[gqa_partial_stat_index<Geometry>(q_head0, e_tok, e_split, tokens)] = m0;
                    p_l[gqa_partial_stat_index<Geometry>(q_head0, e_tok, e_split, tokens)] = l0;
                    p_m[gqa_partial_stat_index<Geometry>(q_head1, e_tok, e_split, tokens)] = m1;
                    p_l[gqa_partial_stat_index<Geometry>(q_head1, e_tok, e_split, tokens)] = l1;
                }
#pragma unroll
                for (int n = 0; n < PVNt; ++n) {
                    const int d = n * 8 + 2 * lid;
                    store_vec(
                        &p_acc[gqa_partial_acc_index<Geometry>(q_head0, d, e_tok, e_split, tokens)],
                        make_float2(acc[n][0], acc[n][1]));
                    store_vec(
                        &p_acc[gqa_partial_acc_index<Geometry>(q_head1, d, e_tok, e_split, tokens)],
                        make_float2(acc[n][2], acc[n][3]));
                }
            }
        }
    }
}

} // namespace sinfer::ops
