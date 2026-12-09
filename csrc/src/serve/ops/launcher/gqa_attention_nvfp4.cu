#include "ops/launcher/gqa_attention_nvfp4.h"

#include "core/device.h"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"
#include "ops/kernel/func_attribute.cuh"
#include "ops/kernel/gqa_attention_decode_bf16.cuh"
#include "ops/kernel/gqa_attention_prefill_common.cuh"
#include "ops/kernel/nvfp4_kv.h"
#include "ops/kernel/paged_kv_address.cuh"
#include "ops/linear/nvfp4/nvfp4_codec.cuh"

#include <cuda_bf16.h>
#include <math_constants.h>

#include <climits>
#include <cstdint>
#include <stdexcept>

namespace sinfer::ops::detail {
namespace {

struct Nvfp4AppendArgs {
    const __nv_bfloat16* k;
    const __nv_bfloat16* v;
    const std::int32_t* positions;
    const std::int32_t* valid_columns;
    const std::int32_t* table_rows;
    const std::int32_t* block_tables;
    std::uint8_t* k_codes;
    std::uint8_t* v_codes;
    std::uint8_t* k_scales;
    std::uint8_t* v_scales;
    int head_dim;
    int kv_heads;
    int width;
    int batch;
    int table_stride;
};

struct Nvfp4AttendArgs {
    const __nv_bfloat16* q;
    const std::int32_t* positions;
    const std::int32_t* valid_columns;
    const std::int32_t* table_rows;
    const std::int32_t* block_tables;
    const std::uint8_t* k_codes;
    const std::uint8_t* v_codes;
    const std::uint8_t* k_scales;
    const std::uint8_t* v_scales;
    __nv_bfloat16* out;
    int head_dim;
    int q_heads;
    int kv_heads;
    int width;
    int batch;
    int table_stride;
    int sliding_window;
    int sparse_shift;
    float scale;
    GqaBlockMask selection;
};

__device__ __forceinline__ const std::int32_t* nvfp4_table(const Nvfp4AttendArgs& args, int row) {
    const int table_row = args.table_rows != nullptr ? args.table_rows[row] : 0;
    return args.block_tables + static_cast<std::int64_t>(table_row) * args.table_stride;
}

__device__ __forceinline__ std::int64_t nvfp4_cell(const std::int32_t* table, int kv_heads,
                                                  int kv_head, int position) {
    const int page = paged_kv_physical_page(table, position);
    return (static_cast<std::int64_t>(page) * kv_heads + kv_head) * kPagedKVPageSize +
           (position & kPagedKVPageMask);
}

__device__ __forceinline__ float nvfp4_cached(const std::uint8_t* codes, const std::uint8_t* scales,
                                              std::int64_t cell, int head_dim, int element) {
    const std::uint8_t packed = codes[cell * (head_dim / 2) + (element >> 1)];
    const std::uint8_t scale  = scales[cell * (head_dim / kNvfp4KvGroup) + element / kNvfp4KvGroup];
    return dequantize_nvfp4_kv(packed, element & 1, scale);
}

__device__ __forceinline__ int nvfp4_sparse_block_id(int key, int block, int shift) {
    return shift >= 0 ? (key >> shift) : (key / block);
}

__device__ __forceinline__ bool nvfp4_block_visible(const std::uint32_t* row_words, int key,
                                                    int block, int shift) {
    const int block_id = nvfp4_sparse_block_id(key, block, shift);
    return ((row_words[block_id >> 5] >> (block_id & 31)) & 1u) != 0u;
}

__device__ __forceinline__ uint4 nvfp4_dequant_half_group(std::uint32_t codes4, float scale) {
    const float2 p0 = decode_nvfp4_e2m1x2(static_cast<std::uint8_t>(codes4 & 0xffu));
    const float2 p1 = decode_nvfp4_e2m1x2(static_cast<std::uint8_t>((codes4 >> 8) & 0xffu));
    const float2 p2 = decode_nvfp4_e2m1x2(static_cast<std::uint8_t>((codes4 >> 16) & 0xffu));
    const float2 p3 = decode_nvfp4_e2m1x2(static_cast<std::uint8_t>(codes4 >> 24));
    return make_uint4(pack_bf16x2(p0.x * scale, p0.y * scale),
                      pack_bf16x2(p1.x * scale, p1.y * scale),
                      pack_bf16x2(p2.x * scale, p2.y * scale),
                      pack_bf16x2(p3.x * scale, p3.y * scale));
}

__global__ void nvfp4_kv_append_kernel(Nvfp4AppendArgs args) {
    const std::int64_t groups_per_head = args.head_dim / kNvfp4KvGroup;
    const std::int64_t total =
        static_cast<std::int64_t>(args.batch) * args.width * args.kv_heads * groups_per_head;
    const std::int64_t index =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total) { return; }

    const int group   = static_cast<int>(index % groups_per_head);
    std::int64_t rest = index / groups_per_head;
    const int kv_head = static_cast<int>(rest % args.kv_heads);
    rest /= args.kv_heads;
    const int token = static_cast<int>(rest % args.width);
    const int row   = static_cast<int>(rest / args.width);
    if (args.valid_columns != nullptr && token >= args.valid_columns[row]) { return; }

    const int position = args.positions[token + args.width * row];
    const int table_row = args.table_rows != nullptr ? args.table_rows[row] : 0;
    const std::int32_t* table =
        args.block_tables + static_cast<std::int64_t>(table_row) * args.table_stride;
    const std::int64_t cell = nvfp4_cell(table, args.kv_heads, kv_head, position);
    const std::int64_t source =
        ((static_cast<std::int64_t>(row) * args.width + token) * args.kv_heads + kv_head) *
            args.head_dim +
        static_cast<std::int64_t>(group) * kNvfp4KvGroup;
    const __nv_bfloat16* inputs[2] = {args.k, args.v};
    std::uint8_t* codes[2]         = {args.k_codes, args.v_codes};
    std::uint8_t* scales[2]        = {args.k_scales, args.v_scales};
#pragma unroll
    for (int plane = 0; plane < 2; ++plane) {
        const Nvfp4QuantizedK16 packed = quantize_nvfp4_k16(inputs[plane] + source, 1.0f);
        store_vec(codes[plane] + cell * (args.head_dim / 2) + group * 8,
                  make_uint2(packed.codes_lo, packed.codes_hi));
        scales[plane][cell * groups_per_head + group] = packed.scale;
    }
}

template <int HeadDim, int GPack, bool Sparse, bool Gather>
constexpr int nvfp4_flash_smem_bytes() {
    constexpr int Br = kGqaPrefillBr;
    constexpr int Bc = kGqaPrefillBcFor<HeadDim>;
    static_assert(HeadDim == 64 || HeadDim == 128 || HeadDim == 256);
    static_assert(Bc == 32);
    static_assert(GPack == 1 || GPack == 2 || GPack == 4 || GPack == 8);
    constexpr int QBytes        = Br * HeadDim * static_cast<int>(sizeof(__nv_bfloat16));
    constexpr int KBytes        = Bc * HeadDim * static_cast<int>(sizeof(__nv_bfloat16));
    constexpr int VBytes        = Bc * HeadDim * static_cast<int>(sizeof(__nv_bfloat16));
    constexpr int RawCodeBytes  = 2 * 2 * Bc * (HeadDim / 2);
    constexpr int RawScaleBytes = 2 * 2 * Bc * (HeadDim / kNvfp4KvGroup);
    constexpr int MetaBytes     = (Gather && GPack > 1) ? 1536 : 1024;
    return QBytes + KBytes + VBytes + RawCodeBytes + RawScaleBytes + MetaBytes;
}

template <int HeadDim, int GPack, bool Sparse, bool Gather>
__global__ void __launch_bounds__(128) nvfp4_flash_attend_kernel(Nvfp4AttendArgs args) {
    constexpr int D            = HeadDim;
    constexpr int Br           = kGqaPrefillBr; // 64
    constexpr int BrTok        = Br / GPack;
    constexpr int Bc           = kGqaPrefillBcFor<D>; // 32
    constexpr int Threads      = kGqaPrefillThreads;  // 128
    constexpr int QKNt         = Bc / 8;              // 4
    constexpr int QKKs         = D / 16;              // 4, 8, 16
    constexpr int PVNt         = D / 8;               // 8, 16, 32
    constexpr int PVKs         = Bc / 16;             // 2
    constexpr int GroupsPerRow = D / kNvfp4KvGroup;   // 4, 8, 16
    constexpr int CodeRowBytes = D / 2;               // 32, 64, 128
    constexpr int ScaleRowBytes = GroupsPerRow;       // 4, 8, 16
    constexpr int WidenGroups  = Bc * GroupsPerRow;   // 128, 256, 512
    constexpr int GroupsPerThr = WidenGroups / Threads; // 1, 2, 4
    constexpr int Slots        = 2;
    constexpr float Log2E      = 1.4426950408889634074f;
    constexpr unsigned FullMask = 0xffffffffu;

    static_assert(D >= 64 && (D % 64) == 0);
    static_assert(WidenGroups == GroupsPerThr * Threads);
    static_assert(!Gather || Sparse);
    constexpr bool SubGather = Gather && (GPack > 1);

    constexpr unsigned RowBytes  = static_cast<unsigned>(D) * 2u;
    constexpr unsigned EightRows = RowBytes * 8u;
    constexpr unsigned SixteenRows = RowBytes * 16u;

    extern __shared__ __align__(16) __nv_bfloat16 nvfp4_smem[];
    __nv_bfloat16* q_s = nvfp4_smem;
    __nv_bfloat16* k_s = q_s + Br * D;
    __nv_bfloat16* v_s = k_s + Bc * D;
    std::uint8_t* raw_bytes   = reinterpret_cast<std::uint8_t*>(v_s + Bc * D);
    std::uint8_t* k_code_raw  = raw_bytes;
    std::uint8_t* v_code_raw  = k_code_raw + Slots * Bc * CodeRowBytes;
    std::uint8_t* k_scale_raw = v_code_raw + Slots * Bc * CodeRowBytes;
    std::uint8_t* v_scale_raw = k_scale_raw + Slots * Bc * ScaleRowBytes;
    std::int32_t* meta_i32    = reinterpret_cast<std::int32_t*>(v_scale_raw + Slots * Bc * ScaleRowBytes);
    std::int32_t* s_q_abs     = meta_i32;                  // [BrTok]
    std::int32_t* s_q_first   = s_q_abs + BrTok;           // [BrTok]
    std::int32_t* s_q_last    = s_q_first + BrTok;         // [BrTok]
    std::int32_t* s_warp_cnt  = s_q_last + BrTok;          // [4]
    std::int32_t* s_kb_blocks = s_warp_cnt + 4;            // [4 * 16]
    std::int32_t* s_filt      = s_kb_blocks + 64;          // [128]

    const int t_block   = static_cast<int>(blockIdx.x);
    const int head_pack = static_cast<int>(blockIdx.y);
    const int batch_row = static_cast<int>(blockIdx.z);
    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;

    const int q_heads      = args.q_heads;
    const int kv_heads     = args.kv_heads;
    const int packs_per_kv = (q_heads / kv_heads) / GPack;
    const int kv_head      = head_pack / packs_per_kv;
    const int head0        = head_pack * GPack;
    const int t0           = t_block * BrTok;
    const int width        = args.width;
    const int valid_tokens =
        args.valid_columns != nullptr ? min(width, max(0, args.valid_columns[batch_row])) : width;

    if (t0 >= width) { return; }

    const auto zero_tail_outputs = [&](int tok_begin, int tok_end) {
        if (tok_begin >= tok_end) { return; }
        const int rows_to_zero = (tok_end - tok_begin) * GPack;
        constexpr int VecPerRow = D / 8;
        const int total_vecs   = rows_to_zero * VecPerRow;
        const int4 zero_vec    = make_int4(0, 0, 0, 0);
        for (int chunk = tid; chunk < total_vecs; chunk += Threads) {
            const int r   = chunk / VecPerRow;
            const int d   = (chunk % VecPerRow) * 8;
            const int lt  = r / GPack;
            const int lh  = r % GPack;
            const int tok = tok_begin + lt;
            const std::int64_t out_off =
                (((static_cast<std::int64_t>(batch_row) * width + tok) * q_heads + (head0 + lh)) * D) +
                d;
            store_vec(args.out + out_off, zero_vec);
        }
    };

    if (t0 >= valid_tokens) {
        zero_tail_outputs(t0, min(t0 + BrTok, width));
        return;
    }

    const int tile_tok_count = min(BrTok, valid_tokens - t0);
    if (tid < BrTok) {
        if (tid < tile_tok_count) {
            const int q_abs = args.positions[t0 + tid + width * batch_row];
            s_q_abs[tid]    = q_abs;
            s_q_first[tid]  = args.sliding_window > 0 ? max(0, q_abs + 1 - args.sliding_window) : 0;
            s_q_last[tid]   = args.selection.last_key(q_abs);
        } else {
            s_q_abs[tid]   = -1;
            s_q_first[tid] = INT_MAX;
            s_q_last[tid]  = -1;
        }
    }
    __syncthreads();

    int key_min       = INT_MAX;
    int max_query_abs = -1;
    int min_q_last    = INT_MAX;
    int max_q_first   = 0;
#pragma unroll
    for (int lt = 0; lt < BrTok; ++lt) {
        if (lt < tile_tok_count) {
            const int qf = s_q_first[lt];
            const int ql = s_q_last[lt];
            key_min       = min(key_min, qf);
            max_query_abs = max(max_query_abs, ql);
            max_q_first   = max(max_q_first, qf);
            min_q_last    = min(min_q_last, ql);
        }
    }

    const std::int32_t* block_table = nvfp4_table(args, batch_row);
    const std::int32_t* tile_list   = nullptr;
    int tile_selected               = 0;
    if constexpr (Gather) {
        const int union_tile = SubGather ? (t_block / GPack) : t_block;
        tile_list            = args.selection.tile_blocks +
                               static_cast<std::int64_t>(union_tile) * args.selection.tile_stride;
        tile_selected        = args.selection.tile_counts[union_tile];
    }
    const int n_block_min = Gather ? 0 : (max(0, key_min) / Bc);
    const int n_block_max = Gather ? ((tile_selected * args.selection.block + Bc - 1) / Bc)
                                   : (max_query_abs >= 0 ? (max_query_abs / Bc) + 1 : 0);

    const std::uint32_t* my_word_row = nullptr;
    if constexpr (Sparse && !Gather) {
        if (tid < tile_tok_count) {
            my_word_row = args.selection.words +
                          (static_cast<std::int64_t>(batch_row) * width + (t0 + tid)) *
                              args.selection.stride;
        }
    }
    const std::uint32_t* tile_words =
        SubGather
            ? args.selection.words +
                  (static_cast<std::int64_t>(batch_row) * width + t0) * args.selection.stride
            : nullptr;
    int parent_cursor = 0;
    int filt_head     = 0;
    int filt_tail     = 0;

    const auto next_live_kb = [&](int start_kb) -> int {
        if constexpr (SubGather) {
            if (start_kb >= n_block_max) { return n_block_max; }
            const int sb            = args.selection.block;
            const int blocks_per_kb = Bc / sb;
            const std::int64_t w_stride = args.selection.stride;
            while (filt_tail - filt_head < blocks_per_kb && parent_cursor < tile_selected) {
                const int rem = filt_tail - filt_head;
                int kept      = 0;
                if (tid < rem) { kept = s_filt[filt_head + tid]; }
                __syncthreads();
                if (tid < rem) { s_filt[tid] = kept; }
                __syncthreads();
                const int cap     = 128 - rem;
                const int batch_n = min(cap, tile_selected - parent_cursor);
                int cand          = -1;
                bool live         = false;
                if (tid < batch_n) {
                    cand         = tile_list[parent_cursor + tid];
                    const int b0 = cand * sb;
                    if (b0 <= max_query_abs && b0 + sb - 1 >= key_min) {
                        const int w             = cand >> 5;
                        const std::uint32_t bit = 1u << (cand & 31);
                        for (int lt = 0; lt < tile_tok_count; ++lt) {
                            if ((tile_words[lt * w_stride + w] & bit) != 0u) {
                                live = true;
                                break;
                            }
                        }
                    }
                }
                const unsigned m = __ballot_sync(FullMask, live);
                const int loff   = __popc(m & ((1u << lane) - 1u));
                if (lane == 0) { s_warp_cnt[warp] = __popc(m); }
                __syncthreads();
                const int c0 = s_warp_cnt[0];
                const int c1 = s_warp_cnt[1];
                const int c2 = s_warp_cnt[2];
                const int c3 = s_warp_cnt[3];
                const int wbase =
                    warp == 0 ? 0 : (warp == 1 ? c0 : (warp == 2 ? c0 + c1 : c0 + c1 + c2));
                if (live) { s_filt[rem + wbase + loff] = cand; }
                __syncthreads();
                parent_cursor += batch_n;
                filt_head = 0;
                filt_tail = rem + c0 + c1 + c2 + c3;
            }
            const int take      = min(blocks_per_kb, filt_tail - filt_head);
            const int slot_ring = start_kb & 3;
            if (tid < blocks_per_kb) {
                s_kb_blocks[slot_ring * 16 + tid] = (tid < take) ? s_filt[filt_head + tid] : -1;
            }
            __syncthreads();
            filt_head += take;
            return take > 0 ? start_kb : n_block_max;
        } else if constexpr (!Sparse || Gather) {
            return start_kb < n_block_max ? start_kb : n_block_max;
        } else {
            const int my_first = (tid < tile_tok_count) ? s_q_first[tid] : INT_MAX;
            const int my_last  = (tid < tile_tok_count) ? s_q_last[tid] : -1;
            const int sb       = args.selection.block;
            const int sshift   = args.sparse_shift;
            int kb             = start_kb;
            while (kb < n_block_max) {
                if (sb == 4 && (kb & 3) == 0 && (kb + 3) < n_block_max) {
                    bool word_live = false;
                    if (tid < tile_tok_count) {
                        const int wk0 = kb * Bc;
                        if (wk0 <= my_last && (wk0 + 4 * Bc - 1) >= my_first) {
                            word_live = my_word_row[kb >> 2] != 0u;
                        }
                    }
                    if (!__syncthreads_or(word_live)) {
                        kb += 4;
                        continue;
                    }
                }
                bool kb_live = false;
                if (tid < tile_tok_count) {
                    const int k0 = kb * Bc;
                    const int k1 = k0 + Bc - 1;
                    if (k0 <= my_last && k1 >= my_first) {
                        const int v0 = max(k0, my_first);
                        const int v1 = min(k1, my_last);
                        const int b0 = nvfp4_sparse_block_id(v0, sb, sshift);
                        const int b1 = nvfp4_sparse_block_id(v1, sb, sshift);
                        for (int b = b0; b <= b1; ++b) {
                            if (((my_word_row[b >> 5] >> (b & 31)) & 1u) != 0u) {
                                kb_live = true;
                                break;
                            }
                        }
                    }
                }
                if (__syncthreads_or(kb_live)) { return kb; }
                ++kb;
            }
            return n_block_max;
        }
    };

    int cur_kb = (max_query_abs < 0 || key_min > max_query_abs || n_block_min >= n_block_max)
                     ? n_block_max
                     : next_live_kb(n_block_min);
    if (cur_kb >= n_block_max) {
        zero_tail_outputs(t0, min(t0 + BrTok, width));
        return;
    }

    // Stage Q into q_s once via cp.async while first K/V raw blocks load.
    {
        constexpr int VecPerRow = D / 8;
        const int4 zero_vec     = make_int4(0, 0, 0, 0);
        const std::int64_t q_batch_base =
            (static_cast<std::int64_t>(batch_row) * width + t0) * q_heads * D;
#pragma unroll
        for (int chunk = tid; chunk < Br * VecPerRow; chunk += Threads) {
            const int row    = chunk / VecPerRow;
            const int d      = (chunk % VecPerRow) * 8;
            const int lt     = row / GPack;
            const int lh     = row % GPack;
            __nv_bfloat16* p = &q_s[row * D + gqa_prefill_swz(row, d)];
            if (lt < tile_tok_count) {
                const std::int64_t q_off = q_batch_base + ((static_cast<std::int64_t>(lt) * q_heads + (head0 + lh)) * D) + d;
                cp_async<16, Cache::cg>(p, args.q + q_off);
            } else {
                store_vec(p, zero_vec);
            }
        }
    }

    const auto gathered_key = [&](int kb, int column) -> int {
        const int sb        = args.selection.block;
        const int local_blk = args.sparse_shift >= 0 ? (column >> args.sparse_shift) : (column / sb);
        const int rem       = args.sparse_shift >= 0 ? (column & (sb - 1)) : (column % sb);
        if constexpr (SubGather) {
            const int blk = s_kb_blocks[(kb & 3) * 16 + local_blk];
            return blk >= 0 ? (blk * sb + rem) : -1;
        } else {
            const int slot = kb * (Bc / sb) + local_blk;
            if (slot >= tile_selected) { return -1; }
            return tile_list[slot] * sb + rem;
        }
    };

    const auto stage_raw_plane = [&](std::uint8_t* dst_codes_base, std::uint8_t* dst_scales_base,
                                     const std::uint8_t* g_codes, const std::uint8_t* g_scales,
                                     int slot, int kb) {
        std::uint8_t* dst_codes  = dst_codes_base + slot * Bc * CodeRowBytes;
        std::uint8_t* dst_scales = dst_scales_base + slot * Bc * ScaleRowBytes;
        const int k0             = kb * Bc;
        const bool full_tile     = !Gather && (k0 + Bc - 1) <= max_query_abs;

        constexpr int CodeVecPerRow = CodeRowBytes / 16; // 2, 4, 8
        if (full_tile) {
            const int page = paged_kv_physical_page(block_table, k0);
            const std::int64_t code_page_base =
                (static_cast<std::int64_t>(page) * kv_heads + kv_head) * kPagedKVPageSize * CodeRowBytes +
                static_cast<std::int64_t>(k0 & kPagedKVPageMask) * CodeRowBytes;
            const std::int64_t scale_page_base =
                (static_cast<std::int64_t>(page) * kv_heads + kv_head) * kPagedKVPageSize * ScaleRowBytes +
                static_cast<std::int64_t>(k0 & kPagedKVPageMask) * ScaleRowBytes;
            const std::uint8_t* code_src  = g_codes + code_page_base;
            const std::uint8_t* scale_src = g_scales + scale_page_base;
#pragma unroll
            for (int chunk = tid; chunk < Bc * CodeVecPerRow; chunk += Threads) {
                cp_async<16, Cache::cg>(dst_codes + chunk * 16, code_src + chunk * 16);
            }
            constexpr int ScaleVecs = (Bc * ScaleRowBytes) / 16; // 8, 16, 32
            if (tid < ScaleVecs) {
                cp_async<16, Cache::cg>(dst_scales + tid * 16, scale_src + tid * 16);
            }
        } else if constexpr (!Gather) {
            const int page = paged_kv_physical_page(block_table, k0);
            const std::int64_t code_page_base =
                (static_cast<std::int64_t>(page) * kv_heads + kv_head) * kPagedKVPageSize * CodeRowBytes +
                static_cast<std::int64_t>(k0 & kPagedKVPageMask) * CodeRowBytes;
            const std::int64_t scale_page_base =
                (static_cast<std::int64_t>(page) * kv_heads + kv_head) * kPagedKVPageSize * ScaleRowBytes +
                static_cast<std::int64_t>(k0 & kPagedKVPageMask) * ScaleRowBytes;
            const int4 zero_vec = make_int4(0, 0, 0, 0);
#pragma unroll
            for (int chunk = tid; chunk < Bc * CodeVecPerRow; chunk += Threads) {
                const int key_l = chunk / CodeVecPerRow;
                if (k0 + key_l <= max_query_abs) {
                    cp_async<16, Cache::cg>(dst_codes + chunk * 16, g_codes + code_page_base + chunk * 16);
                } else {
                    store_vec(dst_codes + chunk * 16, zero_vec);
                }
            }
            if (tid < Bc) {
                if (k0 + tid <= max_query_abs) {
                    cp_async<ScaleRowBytes, Cache::ca>(dst_scales + tid * ScaleRowBytes,
                                                       g_scales + scale_page_base + tid * ScaleRowBytes);
                } else {
                    if constexpr (ScaleRowBytes == 16) {
                        store_vec(dst_scales + tid * 16, zero_vec);
                    } else if constexpr (ScaleRowBytes == 8) {
                        store_vec(dst_scales + tid * 8, std::uint64_t{0});
                    } else {
                        store_vec(dst_scales + tid * 4, std::uint32_t{0});
                    }
                }
            }
        } else {
            const int4 zero_vec = make_int4(0, 0, 0, 0);
#pragma unroll
            for (int chunk = tid; chunk < Bc * CodeVecPerRow; chunk += Threads) {
                const int key_l = chunk / CodeVecPerRow;
                const int cbyte = (chunk % CodeVecPerRow) * 16;
                const int key   = gathered_key(kb, key_l);
                std::uint8_t* p = dst_codes + chunk * 16;
                if (key >= 0 && key <= max_query_abs) {
                    const int page = paged_kv_physical_page(block_table, key);
                    const std::int64_t off =
                        (static_cast<std::int64_t>(page) * kv_heads + kv_head) * kPagedKVPageSize *
                            CodeRowBytes +
                        static_cast<std::int64_t>(key & kPagedKVPageMask) * CodeRowBytes + cbyte;
                    cp_async<16, Cache::cg>(p, g_codes + off);
                } else {
                    store_vec(p, zero_vec);
                }
            }
            if (tid < Bc) {
                const int key   = gathered_key(kb, tid);
                std::uint8_t* p = dst_scales + tid * ScaleRowBytes;
                if (key >= 0 && key <= max_query_abs) {
                    const int page = paged_kv_physical_page(block_table, key);
                    const std::int64_t off =
                        (static_cast<std::int64_t>(page) * kv_heads + kv_head) * kPagedKVPageSize *
                            ScaleRowBytes +
                        static_cast<std::int64_t>(key & kPagedKVPageMask) * ScaleRowBytes;
                    cp_async<ScaleRowBytes, Cache::ca>(p, g_scales + off);
                } else {
                    if constexpr (ScaleRowBytes == 16) {
                        store_vec(p, zero_vec);
                    } else if constexpr (ScaleRowBytes == 8) {
                        store_vec(p, std::uint64_t{0});
                    } else {
                        store_vec(p, std::uint32_t{0});
                    }
                }
            }
        }
    };

    const auto stage_k_raw = [&](int slot, int kb) {
        stage_raw_plane(k_code_raw, k_scale_raw, args.k_codes, args.k_scales, slot, kb);
    };
    const auto stage_v_raw = [&](int slot, int kb) {
        stage_raw_plane(v_code_raw, v_scale_raw, args.v_codes, args.v_scales, slot, kb);
    };

    const auto widen_slice = [&](__nv_bfloat16* dst_bf16, const std::uint8_t* src_codes_base,
                                 const std::uint8_t* src_scales_base, int slot, int g_begin, int g_end) {
        const std::uint8_t* slot_codes  = src_codes_base + slot * Bc * CodeRowBytes;
        const std::uint8_t* slot_scales = src_scales_base + slot * Bc * ScaleRowBytes;
        for (int pass = g_begin; pass < g_end; ++pass) {
            const int idx  = tid + pass * Threads;
            const int row  = idx / GroupsPerRow;
            const int g    = idx - row * GroupsPerRow;
            const int d    = g * kNvfp4KvGroup;
            const float s  = gqa_nvfp4_scale_to_float(slot_scales[idx]);
            const uint2 c8 = load_vec<uint2>(slot_codes + row * CodeRowBytes + g * 8);
            store_vec(&dst_bf16[row * D + gqa_prefill_swz(row, d)], nvfp4_dequant_half_group(c8.x, s));
            store_vec(&dst_bf16[row * D + gqa_prefill_swz(row, d + 8)], nvfp4_dequant_half_group(c8.y, s));
        }
    };

    // ldmatrix setup matching gqa_attention_prefill_bf16
    const int gid      = lane >> 2;
    const int lid      = lane & 3;
    const int a_mat    = lane >> 3;
    const int a_rin    = lane & 7;
    const int a_rowoff = a_rin + ((a_mat & 1) << 3);
    const int b_rin    = lane & 7;
    const int b_koff   = ((lane >> 3) & 1) << 3;
    const int warp_row0 = warp * 16;

    const unsigned q_sbase = smem_addr(q_s);
    const unsigned k_sbase = smem_addr(k_s);
    const unsigned v_sbase = smem_addr(v_s);

    const unsigned q_lane_base = q_sbase + static_cast<unsigned>(warp_row0 + a_rowoff) * RowBytes;
    const unsigned q_as        = static_cast<unsigned>((a_mat >> 1) << 4);
    const unsigned q_r         = static_cast<unsigned>(a_rin << 4);

    const unsigned k_lane_base =
        k_sbase + static_cast<unsigned>(b_rin) * RowBytes + static_cast<unsigned>(lane >> 4) * EightRows;
    const unsigned k_as = static_cast<unsigned>((b_koff >> 3) << 4);
    const unsigned k_r  = static_cast<unsigned>(b_rin << 4);

    const unsigned v_lane_base = v_sbase + static_cast<unsigned>((lane >> 3) & 1) * EightRows +
                                 static_cast<unsigned>(b_rin) * RowBytes;
    const unsigned v_as = static_cast<unsigned>((lane >> 4) << 4);
    const unsigned v_r  = static_cast<unsigned>(b_rin << 4);

    // Prologue: commit Q + K_raw(cur_kb -> slot 0), find nxt_kb, commit V_raw(cur_kb -> slot 0) + K_raw(nxt_kb -> slot 1)
    stage_k_raw(0, cur_kb);
    cp_commit();
    int nxt_kb = (cur_kb + 1 < n_block_max) ? next_live_kb(cur_kb + 1) : n_block_max;
    stage_v_raw(0, cur_kb);
    if (nxt_kb < n_block_max) { stage_k_raw(1, nxt_kb); }
    cp_commit();

    cp_wait<1>();
    __syncthreads();
    widen_slice(k_s, k_code_raw, k_scale_raw, 0, 0, GroupsPerThr);
    __syncthreads();

    float acc[PVNt][4];
#pragma unroll
    for (int nt = 0; nt < PVNt; ++nt) {
        acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
    }
    float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F, l0 = 0.0f, l1 = 0.0f;

    const int r0    = warp_row0 + gid;
    const int r1    = r0 + 8;
    const int lt0   = r0 / GPack;
    const int lh0   = r0 % GPack;
    const int lt1   = r1 / GPack;
    const int lh1   = r1 % GPack;
    const int qrow0 = t0 + lt0;
    const int qrow1 = t0 + lt1;
    const int qabs0 = lt0 < tile_tok_count ? s_q_abs[lt0] : -1;
    const int qabs1 = lt1 < tile_tok_count ? s_q_abs[lt1] : -1;
    const int qf0   = lt0 < tile_tok_count ? s_q_first[lt0] : INT_MAX;
    const int qf1   = lt1 < tile_tok_count ? s_q_first[lt1] : INT_MAX;
    const int ql0   = lt0 < tile_tok_count ? s_q_last[lt0] : -1;
    const int ql1   = lt1 < tile_tok_count ? s_q_last[lt1] : -1;
    const std::uint32_t* mask0 =
        (Sparse && lt0 < tile_tok_count)
            ? args.selection.words + (static_cast<std::int64_t>(batch_row) * width + qrow0) * args.selection.stride
            : nullptr;
    const std::uint32_t* mask1 =
        (Sparse && lt1 < tile_tok_count)
            ? args.selection.words + (static_cast<std::int64_t>(batch_row) * width + qrow1) * args.selection.stride
            : nullptr;
    (void)qabs0;
    (void)qabs1;

    int cur_slot = 0;
    while (cur_kb < n_block_max) {
        cp_wait<0>();
        __syncthreads();

        const int nxt_slot = cur_slot ^ 1;
        const int n2_kb    = (nxt_kb < n_block_max && nxt_kb + 1 < n_block_max) ? next_live_kb(nxt_kb + 1) : n_block_max;
        if (nxt_kb < n_block_max) { stage_v_raw(nxt_slot, nxt_kb); }
        if (n2_kb < n_block_max) { stage_k_raw(cur_slot, n2_kb); }
        cp_commit();

        // S = Q K^T in bf16 MMA, pipelining ldmatrix + mma while widening V(cur_kb) into v_s
        float score[QKNt][4];
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0f;
        }
        unsigned af[2][4];
        unsigned bf[2][QKNt][2];
        ldmatrix_x4(af[0][0], af[0][1], af[0][2], af[0][3],
                    gqa_prefill_swz_addr(q_lane_base, 0u, q_as, q_r));
#pragma unroll
        for (int nt2 = 0; nt2 < QKNt; nt2 += 2) {
            ldmatrix_x4(bf[0][nt2][0], bf[0][nt2][1], bf[0][nt2 + 1][0], bf[0][nt2 + 1][1],
                        gqa_prefill_swz_addr(k_lane_base + static_cast<unsigned>(nt2) * EightRows,
                                             0u, k_as, k_r));
        }
#pragma unroll
        for (int k = 0; k < QKKs; ++k) {
            const int cur = k & 1;
            const int nxt = cur ^ 1;
            if (k + 1 < QKKs) {
                const unsigned ck = static_cast<unsigned>((k + 1) << 5);
                ldmatrix_x4(af[nxt][0], af[nxt][1], af[nxt][2], af[nxt][3],
                            gqa_prefill_swz_addr(q_lane_base, ck, q_as, q_r));
#pragma unroll
                for (int nt2 = 0; nt2 < QKNt; nt2 += 2) {
                    ldmatrix_x4(bf[nxt][nt2][0], bf[nxt][nt2][1], bf[nxt][nt2 + 1][0], bf[nxt][nt2 + 1][1],
                                gqa_prefill_swz_addr(k_lane_base + static_cast<unsigned>(nt2) * EightRows,
                                                     ck, k_as, k_r));
                }
            }
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                mma_bf16(score[nt][0], score[nt][1], score[nt][2], score[nt][3],
                         af[cur][0], af[cur][1], af[cur][2], af[cur][3], bf[cur][nt][0], bf[cur][nt][1]);
            }
            widen_slice(v_s, v_code_raw, v_scale_raw, cur_slot, (k * GroupsPerThr) / QKKs,
                        ((k + 1) * GroupsPerThr) / QKKs);
        }

#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            score[nt][0] *= args.scale;
            score[nt][1] *= args.scale;
            score[nt][2] *= args.scale;
            score[nt][3] *= args.scale;
        }

        const int k0 = cur_kb * Bc;
        const bool full_score_tile = !Sparse && !Gather && (BrTok <= tile_tok_count) &&
                                     (k0 >= max_q_first) && ((k0 + Bc - 1) <= min_q_last);

        float bm0 = -CUDART_INF_F, bm1 = -CUDART_INF_F;
        if (full_score_tile) {
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                bm0 = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
                bm1 = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
            }
        } else {
            const int sb     = args.selection.block;
            const int sshift = args.sparse_shift;
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                const int col   = nt * 8 + 2 * lid;
                const int key0  = Gather ? gathered_key(cur_kb, col) : k0 + col;
                const int key1  = (Gather && key0 < 0) ? -1 : key0 + 1;
                const bool vis0 = (!Gather || key0 >= 0) && (lt0 < tile_tok_count) &&
                                  key0 >= qf0 && key0 <= ql0 &&
                                  (!Sparse || nvfp4_block_visible(mask0, key0, sb, sshift));
                const bool vis1 = (!Gather || key1 >= 0) && (lt0 < tile_tok_count) &&
                                  key1 >= qf0 && key1 <= ql0 &&
                                  (!Sparse || nvfp4_block_visible(mask0, key1, sb, sshift));
                const bool vis2 = (!Gather || key0 >= 0) && (lt1 < tile_tok_count) &&
                                  key0 >= qf1 && key0 <= ql1 &&
                                  (!Sparse || nvfp4_block_visible(mask1, key0, sb, sshift));
                const bool vis3 = (!Gather || key1 >= 0) && (lt1 < tile_tok_count) &&
                                  key1 >= qf1 && key1 <= ql1 &&
                                  (!Sparse || nvfp4_block_visible(mask1, key1, sb, sshift));
                score[nt][0] = vis0 ? score[nt][0] : -CUDART_INF_F;
                score[nt][1] = vis1 ? score[nt][1] : -CUDART_INF_F;
                score[nt][2] = vis2 ? score[nt][2] : -CUDART_INF_F;
                score[nt][3] = vis3 ? score[nt][3] : -CUDART_INF_F;
                bm0          = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
                bm1          = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
            }
        }
        bm0 = warp_max<4>(bm0, FullMask);
        bm1 = warp_max<4>(bm1, FullMask);

        const float nm0    = fmaxf(m0, bm0);
        const float nm1    = fmaxf(m1, bm1);
        const float base0  = (nm0 == -CUDART_INF_F) ? 0.0f : nm0 * Log2E;
        const float base1  = (nm1 == -CUDART_INF_F) ? 0.0f : nm1 * Log2E;
        const float alpha0 = (m0 == nm0) ? 1.0f : exp2_approx(fmaf(m0, Log2E, -base0));
        const float alpha1 = (m1 == nm1) ? 1.0f : exp2_approx(fmaf(m1, Log2E, -base1));
        m0                 = nm0;
        m1                 = nm1;

        float bl0 = 0.0f, bl1 = 0.0f;
        unsigned p_frag[PVKs][4];
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            const float p00 = exp2_approx(fmaf(score[nt][0], Log2E, -base0));
            const float p01 = exp2_approx(fmaf(score[nt][1], Log2E, -base0));
            const float p10 = exp2_approx(fmaf(score[nt][2], Log2E, -base1));
            const float p11 = exp2_approx(fmaf(score[nt][3], Log2E, -base1));
            bl0 += p00 + p01;
            bl1 += p10 + p11;
            const int pk = nt >> 1;
            if ((nt & 1) == 0) {
                p_frag[pk][0] = pack_bf16x2(p00, p01);
                p_frag[pk][1] = pack_bf16x2(p10, p11);
            } else {
                p_frag[pk][2] = pack_bf16x2(p00, p01);
                p_frag[pk][3] = pack_bf16x2(p10, p11);
            }
        }
        l0 = fmaf(l0, alpha0, bl0);
        l1 = fmaf(l1, alpha1, bl1);

        // Wait until v_s widening finishes and every warp is done reading k_s.
        __syncthreads();

        if (__any_sync(FullMask, alpha0 != 1.0f || alpha1 != 1.0f)) {
#pragma unroll
            for (int n = 0; n < PVNt; ++n) {
                acc[n][0] *= alpha0;
                acc[n][1] *= alpha0;
                acc[n][2] *= alpha1;
                acc[n][3] *= alpha1;
            }
        }

        constexpr int PvGroups = PVNt / 2;
#pragma unroll
        for (int n2 = 0; n2 < PVNt; n2 += 2) {
#pragma unroll
            for (int k = 0; k < PVKs; ++k) {
                unsigned vf[4];
                const unsigned col = static_cast<unsigned>(n2 << 4);
                ldmatrix_x4_t(vf[0], vf[1], vf[2], vf[3],
                              gqa_prefill_swz_addr(v_lane_base + static_cast<unsigned>(k) * SixteenRows,
                                                   col, v_as, v_r));
                mma_bf16(acc[n2][0], acc[n2][1], acc[n2][2], acc[n2][3], p_frag[k][0], p_frag[k][1],
                         p_frag[k][2], p_frag[k][3], vf[0], vf[1]);
                mma_bf16(acc[n2 + 1][0], acc[n2 + 1][1], acc[n2 + 1][2], acc[n2 + 1][3], p_frag[k][0],
                         p_frag[k][1], p_frag[k][2], p_frag[k][3], vf[2], vf[3]);
            }
            if (nxt_kb < n_block_max) {
                const int g = n2 >> 1;
                widen_slice(k_s, k_code_raw, k_scale_raw, nxt_slot, (g * GroupsPerThr) / PvGroups,
                            ((g + 1) * GroupsPerThr) / PvGroups);
            }
        }

        cur_kb   = nxt_kb;
        nxt_kb   = n2_kb;
        cur_slot = nxt_slot;
    }

    l0 = warp_sum<4>(l0, FullMask);
    l1 = warp_sum<4>(l1, FullMask);
    const float inv_l0 = l0 > 0.0f ? (1.0f / l0) : 0.0f;
    const float inv_l1 = l1 > 0.0f ? (1.0f / l1) : 0.0f;
#pragma unroll
    for (int n = 0; n < PVNt; ++n) {
        const int d0 = n * 8 + 2 * lid;
        if (lt0 < tile_tok_count) {
            const std::int64_t out_off =
                (((static_cast<std::int64_t>(batch_row) * width + qrow0) * q_heads + (head0 + lh0)) * D) +
                d0;
            *reinterpret_cast<unsigned*>(args.out + out_off) =
                pack_bf16x2(acc[n][0] * inv_l0, acc[n][1] * inv_l0);
        }
        if (lt1 < tile_tok_count) {
            const std::int64_t out_off =
                (((static_cast<std::int64_t>(batch_row) * width + qrow1) * q_heads + (head0 + lh1)) * D) +
                d0;
            *reinterpret_cast<unsigned*>(args.out + out_off) =
                pack_bf16x2(acc[n][2] * inv_l1, acc[n][3] * inv_l1);
        }
    }
    zero_tail_outputs(t0 + tile_tok_count, min(t0 + BrTok, width));
}

__global__ void nvfp4_kv_attend_kernel(Nvfp4AttendArgs args) {
    constexpr int kMaxPerLane = 8;
    constexpr int kMaxWarps   = 32;
    __shared__ float smem_max[kMaxWarps];
    __shared__ float smem_den[kMaxWarps];
    __shared__ float smem_acc[kMaxWarps][32][kMaxPerLane];
    const int nwarps  = blockDim.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int warp    = threadIdx.x >> 5;
    const int queries = args.q_heads * args.width * args.batch;
    const int query   = static_cast<int>(blockIdx.x);
    if (query >= queries || nwarps > kMaxWarps) { return; }
    const int q_head   = query % args.q_heads;
    const int tmp      = query / args.q_heads;
    const int token    = tmp % args.width;
    const int row      = tmp / args.width;
    const int per_lane = args.head_dim >> 5;
    const std::int64_t q_base =
        ((static_cast<std::int64_t>(row) * args.width + token) * args.q_heads + q_head) *
        args.head_dim;

    auto write_zeros = [&]() {
        if (warp != 0) { return; }
        for (int i = 0; i < per_lane; ++i) {
            args.out[q_base + lane + i * 32] = __float2bfloat16(0.0f);
        }
    };
    if (args.valid_columns != nullptr && token >= args.valid_columns[row]) {
        write_zeros();
        return;
    }

    const int group           = args.q_heads / args.kv_heads;
    const int kv_head         = q_head / group;
    const int query_pos       = args.positions[token + args.width * row];
    const int end             = args.selection.last_key(query_pos);
    const int first           = args.sliding_window > 0 ? max(0, query_pos + 1 - args.sliding_window) : 0;
    const std::int32_t* table = nvfp4_table(args, row);

    float acc[kMaxPerLane] = {};
    float maximum          = -CUDART_INF_F;
    float denominator      = 0.0f;
    const std::uint32_t* words = args.selection.words;
    const std::int64_t word_row =
        (static_cast<std::int64_t>(row) * args.width + token) * args.selection.stride;

    for (int key = first + warp; key <= end;) {
        if (words != nullptr) {
            const int block = nvfp4_sparse_block_id(key, args.selection.block, args.sparse_shift);
            const std::uint32_t word = words[word_row + (block >> 5)];
            if (((word >> (block & 31)) & 1u) == 0u) {
                const int next_key = (block + 1) * args.selection.block;
                const int gap      = next_key > key ? next_key - key : 1;
                const int steps    = (gap + nwarps - 1) / nwarps;
                key += steps * nwarps;
                continue;
            }
        }
        const std::int64_t cell = nvfp4_cell(table, args.kv_heads, kv_head, key);
        float partial           = 0.0f;
        for (int i = 0; i < per_lane; ++i) {
            const int element = lane + i * 32;
            partial = fmaf(__bfloat162float(args.q[q_base + element]),
                           nvfp4_cached(args.k_codes, args.k_scales, cell, args.head_dim, element),
                           partial);
        }
#pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) {
            partial += __shfl_xor_sync(0xffffffffu, partial, delta);
        }
        const float score    = partial * args.scale;
        const float next     = fmaxf(maximum, score);
        const float previous = maximum == -CUDART_INF_F ? 0.0f : __expf(maximum - next);
        const float weight   = __expf(score - next);
        denominator          = denominator * previous + weight;
        for (int i = 0; i < per_lane; ++i) {
            const int element = lane + i * 32;
            acc[i]            = acc[i] * previous +
                     weight * nvfp4_cached(args.v_codes, args.v_scales, cell, args.head_dim, element);
        }
        maximum = next;
        key += nwarps;
    }

    smem_max[warp] = maximum;
    smem_den[warp] = denominator;
    for (int i = 0; i < per_lane; ++i) { smem_acc[warp][lane][i] = acc[i]; }
    __syncthreads();

    float merged_max           = -CUDART_INF_F;
    float merged_den           = 0.0f;
    float merged[kMaxPerLane]  = {};
    for (int other = 0; other < nwarps; ++other) {
        const float part_den = smem_den[other];
        if (part_den == 0.0f) { continue; }
        const float part_max = smem_max[other];
        const float next     = fmaxf(merged_max, part_max);
        const float previous = merged_max == -CUDART_INF_F ? 0.0f : __expf(merged_max - next);
        const float bring    = __expf(part_max - next);
        merged_den           = merged_den * previous + part_den * bring;
        for (int i = 0; i < per_lane; ++i) {
            merged[i] = merged[i] * previous + smem_acc[other][lane][i] * bring;
        }
        merged_max = next;
    }
    if (warp == 0) {
        const float inv = merged_den == 0.0f ? 0.0f : 1.0f / merged_den;
        for (int i = 0; i < per_lane; ++i) {
            args.out[q_base + lane + i * 32] = __float2bfloat16(merged[i] * inv);
        }
    }
}

template <int HeadDim, int GPack, bool Sparse, bool Gather>
void launch_nvfp4_flash(const Nvfp4AttendArgs& args, cudaStream_t stream) {
    constexpr int BrTok      = kGqaPrefillBr / GPack;
    constexpr int smem_bytes = nvfp4_flash_smem_bytes<HeadDim, GPack, Sparse, Gather>();
    const auto kernel        = nvfp4_flash_attend_kernel<HeadDim, GPack, Sparse, Gather>;
    CUDA_CHECK(::sinfer::ops::set_func_attribute_per_device(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
    CUDA_CHECK(::sinfer::ops::set_func_attribute_per_device(
        kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
    const dim3 grid(static_cast<unsigned>(div_up(args.width, BrTok)),
                    static_cast<unsigned>(args.q_heads / GPack),
                    static_cast<unsigned>(args.batch));
    kernel<<<grid, kGqaPrefillThreads, smem_bytes, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

template <int HeadDim>
void dispatch_nvfp4_flash_dim(const Nvfp4AttendArgs& args, bool gather, cudaStream_t stream) {
    const bool sparse = args.selection.words != nullptr;
    const int group   = args.q_heads / args.kv_heads;
    int gpack         = 1;
    if (args.width >= 64) {
        if ((group % 8) == 0) {
            gpack = 8;
        } else if ((group % 4) == 0) {
            gpack = 4;
        } else if ((group % 2) == 0) {
            gpack = 2;
        }
    } else if (args.width >= 32) {
        if ((group % 4) == 0) {
            gpack = 4;
        } else if ((group % 2) == 0) {
            gpack = 2;
        }
    } else if (args.width >= 16) {
        if ((group % 2) == 0) { gpack = 2; }
    }
    if (gather) {
        switch (gpack) {
        case 8: launch_nvfp4_flash<HeadDim, 8, true, true>(args, stream); return;
        case 4: launch_nvfp4_flash<HeadDim, 4, true, true>(args, stream); return;
        case 2: launch_nvfp4_flash<HeadDim, 2, true, true>(args, stream); return;
        default: launch_nvfp4_flash<HeadDim, 1, true, true>(args, stream); return;
        }
    }
    const auto with_sparse = [&]<bool S>() {
        switch (gpack) {
        case 8: launch_nvfp4_flash<HeadDim, 8, S, false>(args, stream); break;
        case 4: launch_nvfp4_flash<HeadDim, 4, S, false>(args, stream); break;
        case 2: launch_nvfp4_flash<HeadDim, 2, S, false>(args, stream); break;
        default: launch_nvfp4_flash<HeadDim, 1, S, false>(args, stream); break;
        }
    };
    if (sparse) {
        with_sparse.template operator()<true>();
    } else {
        with_sparse.template operator()<false>();
    }
}

void require_nvfp4_cache(const PagedKVBatchLayerView& cache, int kv_heads) {
    if (cache.dtype != DType::NVFP4 || cache.quant_group != kNvfp4KvGroup ||
        cache.head_dim <= 0 || cache.head_dim > 256 || (cache.head_dim % 32) != 0 ||
        (cache.head_dim % kNvfp4KvGroup) != 0 || cache.num_kv_heads != kv_heads ||
        cache.k_pages.data == nullptr || cache.v_pages.data == nullptr ||
        cache.k_scale_pages.data == nullptr || cache.v_scale_pages.data == nullptr ||
        cache.block_tables.data == nullptr) {
        throw std::invalid_argument("nvfp4 KV attention: cache layout is not group-16 NVFP4");
    }
}

const std::int32_t* device_i32(const Tensor& tensor) {
    return tensor.data == nullptr ? nullptr : static_cast<const std::int32_t*>(tensor.data);
}

int pow2_shift(int value) {
    if (value <= 0 || (value & (value - 1)) != 0) { return -1; }
    int shift = 0;
    while ((1 << shift) < value) { ++shift; }
    return shift;
}

} // namespace

void gqa_nvfp4_append(const Tensor& k, const Tensor& v, const Tensor& positions,
                      const Tensor& valid_columns, const Tensor& kv_table_rows,
                      const PagedKVBatchLayerView& cache, cudaStream_t stream) {
    require_nvfp4_cache(cache, static_cast<int>(k.ne[1]));
    const int width = static_cast<int>(k.ne[2]);
    const int batch = static_cast<int>(k.ne[3]);
    const std::int64_t groups = static_cast<std::int64_t>(batch) * width * cache.num_kv_heads *
                                (cache.head_dim / kNvfp4KvGroup);
    if (width <= 0 || batch <= 0 || groups <= 0 || groups > 0x7fffffffLL * 256) {
        throw std::invalid_argument("nvfp4 KV append: empty or oversized K/V");
    }
    Nvfp4AppendArgs args{
        .k             = static_cast<const __nv_bfloat16*>(k.data),
        .v             = static_cast<const __nv_bfloat16*>(v.data),
        .positions     = static_cast<const std::int32_t*>(positions.data),
        .valid_columns = device_i32(valid_columns),
        .table_rows    = device_i32(kv_table_rows),
        .block_tables  = static_cast<const std::int32_t*>(cache.block_tables.data),
        .k_codes       = static_cast<std::uint8_t*>(cache.k_pages.data),
        .v_codes       = static_cast<std::uint8_t*>(cache.v_pages.data),
        .k_scales      = static_cast<std::uint8_t*>(cache.k_scale_pages.data),
        .v_scales      = static_cast<std::uint8_t*>(cache.v_scale_pages.data),
        .head_dim      = cache.head_dim,
        .kv_heads      = cache.num_kv_heads,
        .width         = width,
        .batch         = batch,
        .table_stride  = static_cast<int>(cache.block_tables.ne[0]),
    };
    const int threads = 256;
    const int blocks  = static_cast<int>((groups + threads - 1) / threads);
    nvfp4_kv_append_kernel<<<blocks, threads, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

void gqa_nvfp4_attend(const Tensor& q, const Tensor& positions, const Tensor& valid_columns,
                      const Tensor& kv_table_rows, float scale, const PagedKVBatchLayerView& cache,
                      GqaExecutionEnvelope envelope, GqaBlockMask selection, Tensor& out,
                      cudaStream_t stream) {
    require_nvfp4_cache(cache, cache.num_kv_heads);
    if (q.ne[1] <= 0 || q.ne[1] % cache.num_kv_heads != 0) {
        throw std::invalid_argument("nvfp4 KV attention: query heads do not cover the KV heads");
    }
    if (selection.words != nullptr && selection.block <= 0) {
        throw std::invalid_argument("nvfp4 KV attention: QSA block size must be positive");
    }
    const int width = static_cast<int>(q.ne[2]);
    const int batch = static_cast<int>(q.ne[3]);
    const std::int64_t queries = static_cast<std::int64_t>(q.ne[1]) * width * batch;
    if (queries <= 0 || queries > 0x7fffffffLL) {
        throw std::invalid_argument("nvfp4 KV attention: query grid does not fit");
    }
    const int sshift = selection.words != nullptr ? pow2_shift(selection.block) : -1;
    Nvfp4AttendArgs args{
        .q              = static_cast<const __nv_bfloat16*>(q.data),
        .positions      = static_cast<const std::int32_t*>(positions.data),
        .valid_columns  = device_i32(valid_columns),
        .table_rows     = device_i32(kv_table_rows),
        .block_tables   = static_cast<const std::int32_t*>(cache.block_tables.data),
        .k_codes        = static_cast<const std::uint8_t*>(cache.k_pages.data),
        .v_codes        = static_cast<const std::uint8_t*>(cache.v_pages.data),
        .k_scales       = static_cast<const std::uint8_t*>(cache.k_scale_pages.data),
        .v_scales       = static_cast<const std::uint8_t*>(cache.v_scale_pages.data),
        .out            = static_cast<__nv_bfloat16*>(out.data),
        .head_dim       = cache.head_dim,
        .q_heads        = static_cast<int>(q.ne[1]),
        .kv_heads       = cache.num_kv_heads,
        .width          = width,
        .batch          = batch,
        .table_stride   = static_cast<int>(cache.block_tables.ne[0]),
        .sliding_window = envelope.sliding_window,
        .sparse_shift   = sshift,
        .scale          = scale,
        .selection      = selection,
    };

    const bool gather = selection.words != nullptr && selection.tile_blocks != nullptr &&
                        selection.tile_counts != nullptr &&
                        selection.tile_rows == kGqaPrefillBr && selection.image_end == 0 &&
                        batch == 1 && (kGqaPrefillBc % selection.block) == 0 &&
                        (selection.block % 2) == 0;
    if (cache.head_dim == 256) {
        dispatch_nvfp4_flash_dim<256>(args, gather, stream);
        return;
    }
    if (cache.head_dim == 128) {
        dispatch_nvfp4_flash_dim<128>(args, gather, stream);
        return;
    }
    if (cache.head_dim == 64) {
        dispatch_nvfp4_flash_dim<64>(args, gather, stream);
        return;
    }

    nvfp4_kv_attend_kernel<<<static_cast<unsigned>(queries), 512, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace sinfer::ops::detail
