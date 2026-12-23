#include "ops/launcher/gqa_attention_nvfp4.h"

#include "core/device.h"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"
#include "ops/kernel/func_attribute.cuh"
#include "ops/kernel/fwht256.cuh"
#include "ops/kernel/gqa_attention_decode_bf16.cuh"
#include "ops/kernel/gqa_attention_kv_quant.cuh"
#include "ops/kernel/gqa_attention_prefill_common.cuh"
#include "ops/kernel/gqa_attention_nvfp4_fast.cuh"
#include "ops/launcher/gqa_attention_nvfp4_d128_ws.cuh"
#include "ops/kernel/nvfp4_kv.h"
#include "ops/kernel/paged_kv_address.cuh"
#include "ops/linear/nvfp4/nvfp4_codec.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <math_constants.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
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
    GqaExecutionEnvelope envelope;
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
        const Nvfp4QuantizedK16 packed = quantize_nvfp4_k16<true>(inputs[plane] + source, 1.0f);
        store_vec(codes[plane] + cell * (args.head_dim / 2) + group * 8,
                  make_uint2(packed.codes_lo, packed.codes_hi));
        scales[plane][cell * groups_per_head + group] = packed.scale;
    }
}

__global__ void nvfp4_kv_append_fwht256_kernel(Nvfp4AppendArgs args) {
    constexpr int kWarpsPerCta = 4;
    const int lane             = static_cast<int>(threadIdx.x) & 31;
    const std::int64_t warp_id =
        static_cast<std::int64_t>(blockIdx.x) * kWarpsPerCta +
        (static_cast<std::int64_t>(threadIdx.x) >> 5);
    const std::int64_t total_heads =
        static_cast<std::int64_t>(args.batch) * args.width * args.kv_heads;
    if (warp_id >= total_heads) { return; }

    const int kv_head       = static_cast<int>(warp_id % args.kv_heads);
    const std::int64_t rest = warp_id / args.kv_heads;
    const int token         = static_cast<int>(rest % args.width);
    const int row           = static_cast<int>(rest / args.width);
    if (args.valid_columns != nullptr && token >= args.valid_columns[row]) { return; }

    const int position        = args.positions[token + args.width * row];
    const int table_row       = args.table_rows != nullptr ? args.table_rows[row] : 0;
    const std::int32_t* table = args.block_tables +
                                static_cast<std::int64_t>(table_row) * args.table_stride;
    const std::int64_t cell   = nvfp4_cell(table, args.kv_heads, kv_head, position);
    const std::int64_t head_base =
        ((static_cast<std::int64_t>(row) * args.width + token) * args.kv_heads + kv_head) * 256;
    constexpr int kGroupsPerHead = 256 / kNvfp4KvGroup;

    const __nv_bfloat16* inputs[2] = {args.k, args.v};
    std::uint8_t* codes[2]         = {args.k_codes, args.v_codes};
    std::uint8_t* scales[2]        = {args.k_scales, args.v_scales};

#pragma unroll
    for (int plane = 0; plane < 2; ++plane) {
        const __nv_bfloat16* src = inputs[plane] + head_base + lane * 8;
        const uint4 raw          = load_vec<uint4>(src);
        const std::uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
        float vals[8];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f2 = bf16x2_bits_to_float2(words[p]);
            vals[2 * p]     = f2.x;
            vals[2 * p + 1] = f2.y;
        }

        fwht256_contig8(vals, lane, kFwht256NormScale);

        float m8 = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) { m8 = fmaxf(m8, fabsf(vals[j])); }
        const float group_max       = fmaxf(m8, __shfl_xor_sync(0xffffffffu, m8, 1));
        const float scale_unencoded = __fdiv_rn(group_max, 6.0f);
        std::uint8_t sf             = __nv_cvt_float_to_fp8(scale_unencoded, __NV_SATFINITE, __NV_E4M3);
        if ((sf & 0x7Fu) == 0x7Fu) { sf = 0x7Eu; }
        if (sf == 0u && group_max >= 0.25f * 0x1p-9f) { sf = 0x01u; }

        std::uint32_t word_code = 0u;
        if (sf != 0u) {
            const float decoded_scale = decode_nvfp4_e4m3(sf);
            float2 scaled[4];
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                scaled[p] = make_float2(__fdiv_rn(vals[2 * p], decoded_scale),
                                        __fdiv_rn(vals[2 * p + 1], decoded_scale));
            }
            word_code = pack_nvfp4_e2m1x8(scaled);
        }

        *reinterpret_cast<std::uint32_t*>(codes[plane] + cell * 128 + lane * 4) = word_code;
        if ((lane & 1) == 0) {
            scales[plane][cell * kGroupsPerHead + (lane >> 1)] = sf;
        }
    }
}

template <int HeadDim, int GPack, bool Sparse, bool Gather, int Br = kGqaPrefillBr>
constexpr int nvfp4_flash_smem_bytes() {
    using L               = Nvfp4RawRowLayout<HeadDim>;
    constexpr int Bc      = kGqaPrefillBcFor<HeadDim>;
    static_assert(HeadDim == 64 || HeadDim == 128 || HeadDim == 256);
    static_assert(Br == 64 || (Br == 128 && HeadDim == 128 && !Sparse && !Gather));
    static_assert(Bc == 32);
    static_assert(GPack == 1 || GPack == 2 || GPack == 4 || GPack == 8 || (Br == 128 && GPack == 16));
    constexpr int QBytes        = Br * HeadDim * static_cast<int>(sizeof(__half));
    constexpr int RawCodeBytes  = 2 * Bc * L::kCodeStride;
    constexpr int RawScaleBytes = 2 * Bc * L::kScaleStride;
    constexpr int kMetaI32s =
        4 * (Br / GPack) + 4 + 64 + ((Gather && GPack > 1) ? 128 : 0);
    constexpr int MetaBytes =
        Br * static_cast<int>(sizeof(float)) +
        ((kMetaI32s * static_cast<int>(sizeof(std::int32_t)) + 15) & ~15);
    return QBytes + RawCodeBytes + RawScaleBytes + MetaBytes;
}

template <int HeadDim, int GPack, bool Sparse, bool Gather, int Br = kGqaPrefillBr>
__global__ void __launch_bounds__(Br * 2) nvfp4_flash_attend_kernel(Nvfp4AttendArgs args) {
    using L                    = Nvfp4RawRowLayout<HeadDim>;
    constexpr int D            = HeadDim;
    constexpr int BrTok        = Br / GPack;
    constexpr int Bc           = kGqaPrefillBcFor<D>; // 32
    constexpr int Threads      = Br * 2;              // 128 (Br=64) or 256 (Br=128)
    constexpr int QKNt         = Bc / 8;              // 4
    constexpr int GroupsPerRow = L::kScaleBytes;      // 4, 8, 16
    constexpr int CodeRowBytes = L::kCodeBytes;       // 32, 64, 128
    constexpr int PVNt         = D / 8;               // 8, 16, 32
    constexpr int PVKs         = Bc / 16;             // 2
    constexpr unsigned FullMask = 0xffffffffu;

    static_assert(D >= 64 && (D % 64) == 0);
    static_assert(!Gather || Sparse);
    constexpr bool SubGather = Gather && (GPack > 1);

    extern __shared__ __align__(16) unsigned char nvfp4_smem[];
    __half* q_s                 = reinterpret_cast<__half*>(nvfp4_smem);
    std::uint8_t* k_code_raw    = nvfp4_smem + Br * D * sizeof(__half);
    std::uint8_t* v_code_raw    = k_code_raw + Bc * L::kCodeStride;
    std::uint8_t* k_scale_raw   = v_code_raw + Bc * L::kCodeStride;
    std::uint8_t* v_scale_raw   = k_scale_raw + Bc * L::kScaleStride;
    float* s_row_scale_log2     = reinterpret_cast<float*>(v_scale_raw + Bc * L::kScaleStride);
    std::int32_t* meta_i32      = reinterpret_cast<std::int32_t*>(s_row_scale_log2 + Br);
    std::int32_t* s_q_abs       = meta_i32;                  // [BrTok]
    std::int32_t* s_q_first     = s_q_abs + BrTok;           // [BrTok]
    std::int32_t* s_q_last      = s_q_first + BrTok;         // [BrTok]
    std::uint32_t* s_q_tree =
        reinterpret_cast<std::uint32_t*>(s_q_last + BrTok); // [BrTok]
    std::int32_t* s_warp_cnt =
        s_q_last + 2 * BrTok;                               // [4]
    std::int32_t* s_kb_blocks   = s_warp_cnt + 4;            // [4 * 16]
    std::int32_t* s_filt        = s_kb_blocks + 64;          // [128]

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

    const bool has_tree = args.selection.has_tree_mask();
    const int tree_base =
        has_tree
            ? (args.selection.tree_base_pos >= 0 ? args.selection.tree_base_pos
                                                 : args.positions[width * batch_row])
            : 0;
    const int tile_tok_count = min(BrTok, valid_tokens - t0);
    if (tid < BrTok) {
        if (tid < tile_tok_count) {
            const int q_abs = args.positions[t0 + tid + width * batch_row];
            const int q_log =
                (has_tree && args.selection.tree_depths != nullptr && tree_base >= 0)
                    ? (tree_base +
                       static_cast<int>(args.selection.tree_depths[width * batch_row + t0 + tid]))
                    : q_abs;
            s_q_abs[tid]    = q_abs;
            s_q_first[tid]  = args.sliding_window > 0 ? max(0, q_log + 1 - args.sliding_window) : 0;
            s_q_last[tid]   = args.selection.last_key(q_abs);
            s_q_tree[tid] =
                has_tree ? args.selection.tree_ancestor_mask[width * batch_row + t0 + tid] : 0xFFFFFFFFU;
        } else {
            s_q_abs[tid]   = -1;
            s_q_first[tid] = INT_MAX;
            s_q_last[tid]  = -1;
            s_q_tree[tid]  = 0U;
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

    // Stage Q into XOR-swizzled FP16 SMEM with per-row power-of-2 scaling (and FWHT-256 for D==256).
    nvfp4_stage_q_normalized_half<Br, HeadDim, Threads, (HeadDim == 256)>(
        args.q, width, q_heads, head0, GPack, valid_tokens, batch_row, t0, 0,
        tile_tok_count * GPack, args.scale, q_s, s_row_scale_log2, tid);
    __syncthreads();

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

    const auto stage_raw_plane = [&](std::uint8_t* dst_codes, std::uint8_t* dst_scales,
                                     const std::uint8_t* g_codes, const std::uint8_t* g_scales,
                                     int kb) {
        const int k0             = kb * Bc;
        const bool full_tile     = !Gather && (k0 + Bc - 1) <= max_query_abs;

        constexpr int CodeVecPerRow = CodeRowBytes / 16; // 2, 4, 8
        if (full_tile) {
            const int page = paged_kv_physical_page(block_table, k0);
            const std::int64_t code_page_base =
                (static_cast<std::int64_t>(page) * kv_heads + kv_head) * kPagedKVPageSize * CodeRowBytes +
                static_cast<std::int64_t>(k0 & kPagedKVPageMask) * CodeRowBytes;
            const std::int64_t scale_page_base =
                (static_cast<std::int64_t>(page) * kv_heads + kv_head) * kPagedKVPageSize * GroupsPerRow +
                static_cast<std::int64_t>(k0 & kPagedKVPageMask) * GroupsPerRow;
            const std::uint8_t* code_src  = g_codes + code_page_base;
            const std::uint8_t* scale_src = g_scales + scale_page_base;
#pragma unroll
            for (int chunk = tid; chunk < Bc * CodeVecPerRow; chunk += Threads) {
                const int key_l = chunk / CodeVecPerRow;
                const int cbyte = (chunk % CodeVecPerRow) * 16;
                std::uint8_t* p = dst_codes + key_l * L::kCodeStride + L::swz_code_byte(key_l, cbyte);
                cp_async<16, Cache::cg>(p, code_src + chunk * 16);
            }
            if (tid < Bc) {
                cp_async<GroupsPerRow, Cache::ca>(dst_scales + tid * L::kScaleStride,
                                                  scale_src + tid * GroupsPerRow);
            }
        } else if constexpr (!Gather) {
            const int page = paged_kv_physical_page(block_table, k0);
            const std::int64_t code_page_base =
                (static_cast<std::int64_t>(page) * kv_heads + kv_head) * kPagedKVPageSize * CodeRowBytes +
                static_cast<std::int64_t>(k0 & kPagedKVPageMask) * CodeRowBytes;
            const std::int64_t scale_page_base =
                (static_cast<std::int64_t>(page) * kv_heads + kv_head) * kPagedKVPageSize * GroupsPerRow +
                static_cast<std::int64_t>(k0 & kPagedKVPageMask) * GroupsPerRow;
            const int4 zero_vec = make_int4(0, 0, 0, 0);
#pragma unroll
            for (int chunk = tid; chunk < Bc * CodeVecPerRow; chunk += Threads) {
                const int key_l = chunk / CodeVecPerRow;
                const int cbyte = (chunk % CodeVecPerRow) * 16;
                std::uint8_t* p = dst_codes + key_l * L::kCodeStride + L::swz_code_byte(key_l, cbyte);
                if (k0 + key_l <= max_query_abs) {
                    cp_async<16, Cache::cg>(p, g_codes + code_page_base + chunk * 16);
                } else {
                    store_vec(p, zero_vec);
                }
            }
            if (tid < Bc) {
                std::uint8_t* p = dst_scales + tid * L::kScaleStride;
                if (k0 + tid <= max_query_abs) {
                    cp_async<GroupsPerRow, Cache::ca>(p, g_scales + scale_page_base + tid * GroupsPerRow);
                } else {
                    store_vec(p, zero_vec);
                }
            }
        } else {
            const int4 zero_vec = make_int4(0, 0, 0, 0);
#pragma unroll
            for (int chunk = tid; chunk < Bc * CodeVecPerRow; chunk += Threads) {
                const int key_l = chunk / CodeVecPerRow;
                const int cbyte = (chunk % CodeVecPerRow) * 16;
                const int key   = gathered_key(kb, key_l);
                std::uint8_t* p = dst_codes + key_l * L::kCodeStride + L::swz_code_byte(key_l, cbyte);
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
                std::uint8_t* p = dst_scales + tid * L::kScaleStride;
                if (key >= 0 && key <= max_query_abs) {
                    const int page = paged_kv_physical_page(block_table, key);
                    const std::int64_t off =
                        (static_cast<std::int64_t>(page) * kv_heads + kv_head) * kPagedKVPageSize *
                            GroupsPerRow +
                        static_cast<std::int64_t>(key & kPagedKVPageMask) * GroupsPerRow;
                    cp_async<GroupsPerRow, Cache::ca>(p, g_scales + off);
                } else {
                    store_vec(p, zero_vec);
                }
            }
        }
    };

    const auto stage_k_raw = [&](int kb) {
        stage_raw_plane(k_code_raw, k_scale_raw, args.k_codes, args.k_scales, kb);
    };
    const auto stage_v_raw = [&](int kb) {
        stage_raw_plane(v_code_raw, v_scale_raw, args.v_codes, args.v_scales, kb);
    };

    // ldmatrix setup matching gqa_attention_prefill_bf16
    const int gid       = lane >> 2;
    const int lid       = lane & 3;
    const int a_mat     = lane >> 3;
    const int a_rin     = lane & 7;
    const int a_rowoff  = a_rin + ((a_mat & 1) << 3);
    const int warp_row0 = warp * 16;

    const unsigned q_sbase     = smem_addr(q_s);
    const unsigned q_lane_base = q_sbase + static_cast<unsigned>(warp_row0 + a_rowoff) *
                                               static_cast<unsigned>(D * sizeof(__half));
    const unsigned q_as        = static_cast<unsigned>((a_mat >> 1) << 4);
    const unsigned q_r         = static_cast<unsigned>(a_rin << 4);

    // Prologue: commit K(cur) and V(cur) into separate XOR-swizzled SMEM slots.
    stage_k_raw(cur_kb);
    cp_commit();
    int nxt_kb = (cur_kb + 1 < n_block_max) ? next_live_kb(cur_kb + 1) : n_block_max;
    stage_v_raw(cur_kb);
    cp_commit();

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
    const float qsc0 = lt0 < tile_tok_count ? s_row_scale_log2[r0] : 0.0f;
    const float qsc1 = lt1 < tile_tok_count ? s_row_scale_log2[r1] : 0.0f;
    const std::uint32_t* mask0 =
        (Sparse && lt0 < tile_tok_count)
            ? args.selection.words + (static_cast<std::int64_t>(batch_row) * width + qrow0) * args.selection.stride
            : nullptr;
    const std::uint32_t* mask1 =
        (Sparse && lt1 < tile_tok_count)
            ? args.selection.words + (static_cast<std::int64_t>(batch_row) * width + qrow1) * args.selection.stride
            : nullptr;
    const std::uint32_t tm0 = (has_tree && lt0 < tile_tok_count) ? s_q_tree[lt0] : 0xFFFFFFFFU;
    const std::uint32_t tm1 = (has_tree && lt1 < tile_tok_count) ? s_q_tree[lt1] : 0xFFFFFFFFU;
    (void)qabs0;
    (void)qabs1;

    while (cur_kb < n_block_max) {
        cp_wait<1>();
        __syncthreads();

        // S = Q K^T in FP16 MMA with direct register PTX e2m1x2 dequantization.
        float score[QKNt][4];
        nvfp4_warp_qk_f16<HeadDim, QKNt, 0>(q_lane_base, q_as, q_r, k_code_raw, k_scale_raw, lane,
                                            score);

        const int k0 = cur_kb * Bc;
        const bool tile_hits_tree =
            has_tree && (Gather || (tree_base >= 0 && (k0 + Bc - 1) >= tree_base));
        const bool full_score_tile = !Sparse && !Gather && !tile_hits_tree && (BrTok <= tile_tok_count) &&
                                     (k0 >= max_q_first) && ((k0 + Bc - 1) <= min_q_last);

        float bm0 = -CUDART_INF_F, bm1 = -CUDART_INF_F;
        if (full_score_tile) {
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                score[nt][0] *= qsc0;
                score[nt][1] *= qsc0;
                score[nt][2] *= qsc1;
                score[nt][3] *= qsc1;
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
                                  (!Sparse || nvfp4_block_visible(mask0, key0, sb, sshift)) &&
                                  args.selection.tree_allows(key0, tree_base, valid_tokens, tm0);
                const bool vis1 = (!Gather || key1 >= 0) && (lt0 < tile_tok_count) &&
                                  key1 >= qf0 && key1 <= ql0 &&
                                  (!Sparse || nvfp4_block_visible(mask0, key1, sb, sshift)) &&
                                  args.selection.tree_allows(key1, tree_base, valid_tokens, tm0);
                const bool vis2 = (!Gather || key0 >= 0) && (lt1 < tile_tok_count) &&
                                  key0 >= qf1 && key0 <= ql1 &&
                                  (!Sparse || nvfp4_block_visible(mask1, key0, sb, sshift)) &&
                                  args.selection.tree_allows(key0, tree_base, valid_tokens, tm1);
                const bool vis3 = (!Gather || key1 >= 0) && (lt1 < tile_tok_count) &&
                                  key1 >= qf1 && key1 <= ql1 &&
                                  (!Sparse || nvfp4_block_visible(mask1, key1, sb, sshift)) &&
                                  args.selection.tree_allows(key1, tree_base, valid_tokens, tm1);
                score[nt][0] = vis0 ? (score[nt][0] * qsc0) : -CUDART_INF_F;
                score[nt][1] = vis1 ? (score[nt][1] * qsc0) : -CUDART_INF_F;
                score[nt][2] = vis2 ? (score[nt][2] * qsc1) : -CUDART_INF_F;
                score[nt][3] = vis3 ? (score[nt][3] * qsc1) : -CUDART_INF_F;
                bm0          = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
                bm1          = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
            }
        }
        bm0 = warp_max<4>(bm0, FullMask);
        bm1 = warp_max<4>(bm1, FullMask);

        const float nm0    = fmaxf(m0, bm0);
        const float nm1    = fmaxf(m1, bm1);
        const float alpha0 = (m0 == -CUDART_INF_F || m0 == nm0) ? (m0 == nm0 ? 1.0f : 0.0f)
                                                               : exp2_approx(m0 - nm0);
        const float alpha1 = (m1 == -CUDART_INF_F || m1 == nm1) ? (m1 == nm1 ? 1.0f : 0.0f)
                                                               : exp2_approx(m1 - nm1);
        m0                 = nm0;
        m1                 = nm1;

        float bl0 = 0.0f, bl1 = 0.0f;
        unsigned p_frag[PVKs][4];
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            const float p00 = (score[nt][0] > -CUDART_INF_F && nm0 > -CUDART_INF_F)
                                  ? exp2_approx(score[nt][0] - nm0)
                                  : 0.0f;
            const float p01 = (score[nt][1] > -CUDART_INF_F && nm0 > -CUDART_INF_F)
                                  ? exp2_approx(score[nt][1] - nm0)
                                  : 0.0f;
            const float p10 = (score[nt][2] > -CUDART_INF_F && nm1 > -CUDART_INF_F)
                                  ? exp2_approx(score[nt][2] - nm1)
                                  : 0.0f;
            const float p11 = (score[nt][3] > -CUDART_INF_F && nm1 > -CUDART_INF_F)
                                  ? exp2_approx(score[nt][3] - nm1)
                                  : 0.0f;
            bl0 += p00 + p01;
            bl1 += p10 + p11;
            const __half2 h01 = __floats2half2_rn(p00, p01);
            const __half2 h23 = __floats2half2_rn(p10, p11);
            const int pk      = nt >> 1;
            if ((nt & 1) == 0) {
                p_frag[pk][0] = *reinterpret_cast<const unsigned*>(&h01);
                p_frag[pk][1] = *reinterpret_cast<const unsigned*>(&h23);
            } else {
                p_frag[pk][2] = *reinterpret_cast<const unsigned*>(&h01);
                p_frag[pk][3] = *reinterpret_cast<const unsigned*>(&h23);
            }
        }
        l0 = fmaf(l0, alpha0, bl0);
        l1 = fmaf(l1, alpha1, bl1);

        // Wait V(cur) and finish all warp K(cur) reads before overlapping K(nxt).
        cp_wait<0>();
        __syncthreads();
        if (nxt_kb < n_block_max) {
            stage_k_raw(nxt_kb);
            cp_commit();
        }

        if (__any_sync(FullMask, alpha0 != 1.0f || alpha1 != 1.0f)) {
#pragma unroll
            for (int n = 0; n < PVNt; ++n) {
                acc[n][0] *= alpha0;
                acc[n][1] *= alpha0;
                acc[n][2] *= alpha1;
                acc[n][3] *= alpha1;
            }
        }

        nvfp4_warp_pv_f16<HeadDim, 0, GroupsPerRow, PVKs, 0>(p_frag, v_code_raw, v_scale_raw, lane,
                                                             acc);
        __syncthreads();
        if (nxt_kb < n_block_max) {
            stage_v_raw(nxt_kb);
            cp_commit();
        }

        cur_kb = nxt_kb;
        nxt_kb = (cur_kb < n_block_max && cur_kb + 1 < n_block_max) ? next_live_kb(cur_kb + 1)
                                                                    : n_block_max;
    }

    l0 = warp_sum<4>(l0, FullMask);
    l1 = warp_sum<4>(l1, FullMask);
    const float inv_l0 = l0 > 0.0f ? (1.0f / l0) : 0.0f;
    const float inv_l1 = l1 > 0.0f ? (1.0f / l1) : 0.0f;
    if constexpr (D == 256) {
        __syncthreads();
        float* s_row = reinterpret_cast<float*>(nvfp4_smem) + warp * D;
        const auto emit_rotated_row = [&](int g, bool hi_half) {
            const int warp_row = warp * 16 + g + (hi_half ? 8 : 0);
            const int lt_g     = warp_row / GPack;
            if (lt_g >= tile_tok_count) { return; }
            if (gid == g) {
                const float inv_l = hi_half ? inv_l1 : inv_l0;
#pragma unroll
                for (int n = 0; n < PVNt; ++n) {
                    const int d0  = n * 8 + 2 * lid;
                    s_row[d0]     = (hi_half ? acc[n][2] : acc[n][0]) * inv_l;
                    s_row[d0 + 1] = (hi_half ? acc[n][3] : acc[n][1]) * inv_l;
                }
            }
            __syncwarp();
            float reg[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) { reg[j] = s_row[lane + 32 * j]; }
            fwht256_regs(reg, lane, kFwht256NormScale);
#pragma unroll
            for (int j = 0; j < 8; ++j) { s_row[lane + 32 * j] = reg[j]; }
            __syncwarp();
            const int qrow_g = t0 + lt_g;
            const int lh_g   = warp_row % GPack;
            const std::int64_t out_base =
                (((static_cast<std::int64_t>(batch_row) * width + qrow_g) * q_heads +
                  (head0 + lh_g)) * D) +
                lane * 8;
            const __nv_bfloat162 b0 =
                __floats2bfloat162_rn(s_row[lane * 8 + 0], s_row[lane * 8 + 1]);
            const __nv_bfloat162 b1 =
                __floats2bfloat162_rn(s_row[lane * 8 + 2], s_row[lane * 8 + 3]);
            const __nv_bfloat162 b2 =
                __floats2bfloat162_rn(s_row[lane * 8 + 4], s_row[lane * 8 + 5]);
            const __nv_bfloat162 b3 =
                __floats2bfloat162_rn(s_row[lane * 8 + 6], s_row[lane * 8 + 7]);
            store_vec(args.out + out_base,
                      make_int4(*reinterpret_cast<const int*>(&b0),
                                *reinterpret_cast<const int*>(&b1),
                                *reinterpret_cast<const int*>(&b2),
                                *reinterpret_cast<const int*>(&b3)));
            __syncwarp();
        };
        for (int g = 0; g < 8; ++g) {
            emit_rotated_row(g, false);
            emit_rotated_row(g, true);
        }
    } else {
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
    const int valid_w =
        args.valid_columns != nullptr ? min(args.width, max(0, args.valid_columns[row])) : args.width;
    if (token >= valid_w) {
        write_zeros();
        return;
    }

    const int group           = args.q_heads / args.kv_heads;
    const int kv_head         = q_head / group;
    const int query_pos       = args.positions[token + args.width * row];
    const bool has_tree       = args.selection.has_tree_mask();
    const int tree_base =
        has_tree
            ? (args.selection.tree_base_pos >= 0 ? args.selection.tree_base_pos
                                                 : args.positions[args.width * row])
            : 0;
    const int query_log =
        (has_tree && args.selection.tree_depths != nullptr && tree_base >= 0)
            ? (tree_base + static_cast<int>(args.selection.tree_depths[args.width * row + token]))
            : query_pos;
    const std::uint32_t q_tree_mask =
        has_tree ? args.selection.tree_ancestor_mask[args.width * row + token] : 0xFFFFFFFFU;
    const int end             = args.selection.last_key(query_pos);
    const int first           = args.sliding_window > 0 ? max(0, query_log + 1 - args.sliding_window) : 0;
    const std::int32_t* table = nvfp4_table(args, row);

    float q_reg[kMaxPerLane] = {};
    for (int i = 0; i < per_lane; ++i) {
        q_reg[i] = __bfloat162float(args.q[q_base + lane + i * 32]);
    }
    if (args.head_dim == 256) {
        float rot[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) { rot[i] = q_reg[i]; }
        fwht256_regs(rot, lane, kFwht256NormScale);
#pragma unroll
        for (int i = 0; i < 8; ++i) { q_reg[i] = rot[i]; }
    }

    float acc[kMaxPerLane] = {};
    float maximum          = -CUDART_INF_F;
    float denominator      = 0.0f;
    const auto accumulate_key = [&](int key) {
        const std::int64_t cell = nvfp4_cell(table, args.kv_heads, kv_head, key);
        float partial           = 0.0f;
        for (int i = 0; i < per_lane; ++i) {
            const int element = lane + i * 32;
            partial = fmaf(q_reg[i],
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
    };

    if (args.selection.uses_compact_ids()) {
        const std::int64_t qrow = static_cast<std::int64_t>(row) * args.width + token;
        const int sel_cnt       = min(args.selection.selected_stride,
                                      max(0, args.selection.selected_counts[qrow]));
        const std::int32_t* sel_row =
            args.selection.selected_blocks + qrow * args.selection.selected_stride;
        const int total_keys = sel_cnt * args.selection.block;
        for (int gk = warp; gk < total_keys; gk += nwarps) {
            const int blk = sel_row[gk / args.selection.block];
            const int key = blk * args.selection.block + (gk % args.selection.block);
            if (key >= first && key <= end &&
                args.selection.tree_allows(key, tree_base, valid_w, q_tree_mask)) {
                accumulate_key(key);
            }
        }
    } else {
        const std::uint32_t* words = args.selection.words;
        const std::int64_t word_row =
            (static_cast<std::int64_t>(row) * args.width + token) * args.selection.stride;

        for (int key = first + warp; key <= end;) {
            if (words != nullptr && (!has_tree || key < tree_base)) {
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
            if (args.selection.tree_allows(key, tree_base, valid_w, q_tree_mask)) {
                accumulate_key(key);
            }
            key += nwarps;
        }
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
        if (args.head_dim == 256) {
            float rot[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) { rot[i] = merged[i] * inv; }
            fwht256_regs(rot, lane, kFwht256NormScale);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                args.out[q_base + lane + i * 32] = __float2bfloat16(rot[i]);
            }
        } else {
            for (int i = 0; i < per_lane; ++i) {
                args.out[q_base + lane + i * 32] = __float2bfloat16(merged[i] * inv);
            }
        }
    }
}

template <int HeadDim, int GPack, bool Sparse, bool Gather, int Br = kGqaPrefillBr>
void launch_nvfp4_flash(const Nvfp4AttendArgs& args, cudaStream_t stream) {
    constexpr int BrTok      = Br / GPack;
    constexpr int Threads    = Br * 2;
    constexpr int smem_bytes = nvfp4_flash_smem_bytes<HeadDim, GPack, Sparse, Gather, Br>();
    const auto kernel        = nvfp4_flash_attend_kernel<HeadDim, GPack, Sparse, Gather, Br>;
    CUDA_CHECK(::sinfer::ops::set_func_attribute_per_device(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
    CUDA_CHECK(::sinfer::ops::set_func_attribute_per_device(
        kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
    const dim3 grid(static_cast<unsigned>(div_up(args.width, BrTok)),
                    static_cast<unsigned>(args.q_heads / GPack),
                    static_cast<unsigned>(args.batch));
    kernel<<<grid, Threads, smem_bytes, stream>>>(args);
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

template <int HeadDim, int GPack, int BrTok, int MaxUnion>
void launch_compact_prefill_dim(const Nvfp4AttendArgs& args, cudaStream_t stream) {
    constexpr int smem_bytes = nvfp4_compact_prefill_smem_bytes<HeadDim, GPack, BrTok, MaxUnion>();
    const auto kernel        = nvfp4_compact_prefill_kernel<HeadDim, GPack, BrTok, MaxUnion>;
    CUDA_CHECK(::sinfer::ops::set_func_attribute_per_device(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
    CUDA_CHECK(::sinfer::ops::set_func_attribute_per_device(
        kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
    const dim3 grid(static_cast<unsigned>((args.width + BrTok - 1) / BrTok),
                    static_cast<unsigned>(args.q_heads / GPack),
                    static_cast<unsigned>(args.batch));
    constexpr int kThreads = ((BrTok * GPack) / 16) * 64;
    kernel<<<grid, kThreads, smem_bytes, stream>>>(
        args.q, args.positions, args.valid_columns, args.table_rows, args.block_tables,
        args.table_stride, args.k_codes, args.v_codes, args.k_scales, args.v_scales,
        args.selection.selected_blocks, args.selection.selected_counts,
        args.selection.selected_stride, args.q_heads, args.kv_heads, args.width, args.batch,
        args.selection.block, args.sliding_window, args.scale, args.selection, args.out);
    CUDA_CHECK(cudaGetLastError());
}

int current_device_max_optin_smem() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { return 49152; }
    static std::atomic<int> cached[64]{};
    int v = cached[dev].load(std::memory_order_acquire);
    if (v == 0) {
        int attr = 0;
        if (cudaDeviceGetAttribute(&attr, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess ||
            attr <= 0) {
            (void)cudaGetLastError();
            attr = 49152;
        }
        cached[dev].store(attr, std::memory_order_release);
        v = attr;
    }
    return v;
}

template <int HeadDim>
bool try_dispatch_nvfp4_compact_prefill_warp(const Nvfp4AttendArgs& args, cudaStream_t stream) {
    constexpr int smem_bytes = detail::nvfp4_compact_prefill_warp_smem_bytes<HeadDim>();
    const auto kernel        = detail::nvfp4_compact_prefill_warp_kernel<HeadDim>;
    if (current_device_max_optin_smem() < smem_bytes) { return false; }
    CUDA_CHECK(::sinfer::ops::set_func_attribute_per_device(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
    CUDA_CHECK(::sinfer::ops::set_func_attribute_per_device(
        kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
    for (int t0 = 0; t0 < args.width; t0 += 65535) {
        const int slice_w = std::min(65535, args.width - t0);
        const dim3 grid(static_cast<unsigned>(slice_w), static_cast<unsigned>(args.kv_heads),
                        static_cast<unsigned>(args.batch));
        kernel<<<grid, 128, smem_bytes, stream>>>(
            args.q, args.positions, args.valid_columns, args.table_rows, args.block_tables,
            args.table_stride, args.k_codes, args.v_codes, args.k_scales, args.v_scales,
            args.selection.selected_blocks, args.selection.selected_counts,
            args.selection.selected_stride, args.q_heads, args.kv_heads, args.width, t0,
            args.batch, args.selection.block, args.sliding_window, args.scale, args.selection,
            args.out);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

std::uint32_t nvfp4_warp_prefill_max_keys() {
    static const std::uint32_t limit = []() -> std::uint32_t {
        const char* raw = std::getenv("LUMENFOLD_NVFP4_WARP_MAX_KEYS");
        if (raw == nullptr || *raw == '\0') { return 32768U; }
        char* end        = nullptr;
        const long value = std::strtol(raw, &end, 10);
        if (end == raw || *end != '\0' || value < 0) { return 32768U; }
        return static_cast<std::uint32_t>(value);
    }();
    return limit;
}

bool nvfp4_union8_enabled() {
    static const bool enabled = []() -> bool {
        const char* raw = std::getenv("LUMENFOLD_NVFP4_UNION8");
        return raw != nullptr && *raw != '\0' && std::strcmp(raw, "0") != 0;
    }();
    return enabled;
}

template <int HeadDim>
bool try_dispatch_nvfp4_compact_prefill(const Nvfp4AttendArgs& args, cudaStream_t stream) {
    if (!args.selection.uses_compact_ids() || args.selection.image_end != 0 ||
        args.selection.block <= 0 || args.selection.selected_stride > 516 ||
        (args.q_heads % args.kv_heads) != 0) {
        return false;
    }
    const int group                   = args.q_heads / args.kv_heads;
    const std::uint32_t warp_max_keys = nvfp4_warp_prefill_max_keys();
    const bool allow_warp =
        args.width < 4 || args.envelope.max_visible_keys <= warp_max_keys;
    if (allow_warp && group <= 16 &&
        try_dispatch_nvfp4_compact_prefill_warp<HeadDim>(args, stream)) {
        return true;
    }
    if (args.selection.has_tree_mask()) {
        return (group <= 16 && try_dispatch_nvfp4_compact_prefill_warp<HeadDim>(args, stream));
    }
    const bool allow_union8 = nvfp4_union8_enabled();
    if (group == 12) {
        constexpr int kSmemWide =
            nvfp4_compact_prefill_smem_bytes<HeadDim, 12, 8, kNvfp4CompactPrefillUnion8>();
        constexpr int kSmemNarrow =
            nvfp4_compact_prefill_smem_bytes<HeadDim, 12, 4, kNvfp4CompactPrefillUnion4>();
        if (allow_union8 && args.width >= 680 && current_device_max_optin_smem() >= kSmemWide) {
            launch_compact_prefill_dim<HeadDim, 12, 8, kNvfp4CompactPrefillUnion8>(args, stream);
            return true;
        }
        if (current_device_max_optin_smem() >= kSmemNarrow) {
            launch_compact_prefill_dim<HeadDim, 12, 4, kNvfp4CompactPrefillUnion4>(args, stream);
            return true;
        }
    }
    if ((group % 8) == 0) {
        constexpr int kSmemWide8 =
            nvfp4_compact_prefill_smem_bytes<HeadDim, 8, 8, kNvfp4CompactPrefillUnion8>();
        constexpr int kSmemNarrow8 =
            nvfp4_compact_prefill_smem_bytes<HeadDim, 8, 4, kNvfp4CompactPrefillUnion4>();
        if (allow_union8 && args.width >= 680 && current_device_max_optin_smem() >= kSmemWide8) {
            launch_compact_prefill_dim<HeadDim, 8, 8, kNvfp4CompactPrefillUnion8>(args, stream);
            return true;
        }
        if (current_device_max_optin_smem() >= kSmemNarrow8) {
            launch_compact_prefill_dim<HeadDim, 8, 4, kNvfp4CompactPrefillUnion4>(args, stream);
            return true;
        }
    }
    if ((group % 4) == 0) {
        constexpr int kSmemWide4 =
            nvfp4_compact_prefill_smem_bytes<HeadDim, 4, 8, kNvfp4CompactPrefillUnion8>();
        constexpr int kSmemNarrow4 =
            nvfp4_compact_prefill_smem_bytes<HeadDim, 4, 4, kNvfp4CompactPrefillUnion4>();
        if (allow_union8 && current_device_max_optin_smem() >= kSmemWide4) {
            launch_compact_prefill_dim<HeadDim, 4, 8, kNvfp4CompactPrefillUnion8>(args, stream);
            return true;
        }
        if (current_device_max_optin_smem() >= kSmemNarrow4) {
            launch_compact_prefill_dim<HeadDim, 4, 4, kNvfp4CompactPrefillUnion4>(args, stream);
            return true;
        }
    }
    if ((group % 2) == 0) {
        constexpr int kSmemWide2 =
            nvfp4_compact_prefill_smem_bytes<HeadDim, 2, 8, kNvfp4CompactPrefillUnion8>();
        if (current_device_max_optin_smem() >= kSmemWide2) {
            launch_compact_prefill_dim<HeadDim, 2, 8, kNvfp4CompactPrefillUnion8>(args, stream);
            return true;
        }
    }
    if (group <= 16 && try_dispatch_nvfp4_compact_prefill_warp<HeadDim>(args, stream)) {
        return true;
    }
    return false;
}

int compact_small_t_splits(int kv_heads, int width, int batch, int group,
                           GqaExecutionEnvelope envelope) {
    const int sm = std::max(1, current_device_sm_count(170));
    if (width == 1) {
        const int max_s   = std::max(1, std::min(85, static_cast<int>((std::min<std::uint32_t>(
                                                        envelope.max_visible_keys, 2052U) +
                                                    23U) /
                                                   24U)));
        const int per_seq = std::max(1, kv_heads * batch);
        const int wanted  = std::max(1, (sm + per_seq - 1) / per_seq);
        return std::min(max_s, wanted);
    }
    const int br         = (group * width <= 64) ? 64 : 96;
    const int row_passes = (group * width + br - 1) / br;
    const int max_s      = (envelope.max_visible_keys <= 16384U) ? 48 : 64;
    const int per_wave   = std::max(1, kv_heads * batch * row_passes);
    const int wanted     = std::max(4, (sm + per_wave - 1) / per_wave);
    return std::min(max_s, wanted);
}

std::size_t round_up_256(std::size_t bytes) { return ((bytes + 255U) / 256U) * 256U; }

} // namespace

bool gqa_nvfp4_compact_small_t_supported(std::int32_t head_dim, std::int32_t q_heads,
                                         std::int32_t kv_heads, std::int32_t width,
                                         const GqaBlockMask& selection) {
    return selection.uses_compact_ids() && selection.image_end == 0 && selection.block > 0 &&
           width >= 1 && width <= kNvfp4CompactVerifyMaxWidth &&
           (head_dim == 64 || head_dim == 128 || head_dim == 256) && kv_heads > 0 &&
           q_heads >= kv_heads && (q_heads % kv_heads) == 0 && (q_heads / kv_heads) <= 16 &&
           (width == 1 || selection.selected_stride <= 544);
}

bool gqa_nvfp4_compact_dense_tree_supported(std::int32_t head_dim, std::int32_t q_heads,
                                            std::int32_t kv_heads, std::int32_t width,
                                            const GqaBlockMask& selection,
                                            GqaExecutionEnvelope envelope) {
    return !selection.uses_compact_ids() && selection.has_tree_mask() &&
           selection.words == nullptr && selection.image_end == 0 && width >= 2 &&
           width <= kNvfp4CompactVerifyMaxWidth &&
           (head_dim == 64 || head_dim == 128 || head_dim == 256) && kv_heads > 0 &&
           q_heads >= kv_heads && (q_heads % kv_heads) == 0 && (q_heads / kv_heads) <= 16 &&
           ((static_cast<int>(envelope.max_visible_keys) + 3) / 4) <= 544;
}

std::size_t gqa_nvfp4_compact_small_t_workspace_bytes(
    std::int32_t head_dim, std::int32_t q_heads, std::int32_t kv_heads,
    std::int32_t batch_size, std::int32_t min_width, std::int32_t max_width,
    GqaExecutionEnvelope envelope) {
    if ((head_dim != 64 && head_dim != 128 && head_dim != 256) || kv_heads <= 0 ||
        q_heads < kv_heads || (q_heads % kv_heads) != 0 || (q_heads / kv_heads) > 16 ||
        batch_size <= 0) {
        return 0;
    }
    const int group      = q_heads / kv_heads;
    const int w_hi       = std::min<int>(max_width, kNvfp4CompactVerifyMaxWidth);
    std::size_t peak     = 0;
    for (int w = std::max(1, min_width); w <= w_hi; ++w) {
        const int splits = compact_small_t_splits(kv_heads, w, batch_size, group, envelope);
        const std::size_t slots =
            static_cast<std::size_t>(batch_size) * w * q_heads * splits;
        std::size_t bytes = round_up_256(slots * head_dim * sizeof(float)) +
                            2 * round_up_256(slots * sizeof(float));
        if (w >= 2) {
            const std::size_t union_stride = static_cast<std::size_t>(w) * 544U;
            bytes += round_up_256(static_cast<std::size_t>(batch_size) * union_stride *
                                  sizeof(std::int32_t)) +
                     round_up_256(static_cast<std::size_t>(batch_size) * union_stride *
                                  sizeof(std::uint16_t)) +
                     round_up_256(static_cast<std::size_t>(batch_size) * sizeof(std::int32_t));
        }
        peak = std::max(peak, bytes);
    }
    return peak;
}

void gqa_nvfp4_compact_small_t_opts(const Tensor& q, const Tensor& positions,
                                    const Tensor& valid_columns, const Tensor& kv_table_rows,
                                    float scale, const PagedKVBatchLayerView& cache,
                                    GqaExecutionEnvelope envelope, const GqaBlockMask& selection,
                                    WorkspaceArena& workspace, Tensor& out, const Tensor* gate,
                                    bool q_fwht256, bool* gate_fused, cudaStream_t stream) {
    require_nvfp4_cache(cache, cache.num_kv_heads);
    const int head_dim = cache.head_dim;
    const int q_heads  = static_cast<int>(q.ne[1]);
    const int kv_heads = cache.num_kv_heads;
    const int width    = static_cast<int>(q.ne[2]);
    const int batch    = static_cast<int>(q.ne[3]);
    const int group    = q_heads / kv_heads;
    const bool compact_supported =
        gqa_nvfp4_compact_small_t_supported(head_dim, q_heads, kv_heads, width, selection);
    const bool dense_tree_supported =
        gqa_nvfp4_compact_dense_tree_supported(head_dim, q_heads, kv_heads, width, selection,
                                               envelope);
    if (!compact_supported && !dense_tree_supported) {
        throw std::invalid_argument("gqa_nvfp4_compact_small_t: unsupported compact shape");
    }
    if (q_fwht256 && (width != 1 || head_dim != 256)) {
        throw std::invalid_argument(
            "gqa_nvfp4_compact_small_t: pre-rotated q_fwht256 requires width == 1 and head_dim == 256");
    }

    const int splits = compact_small_t_splits(kv_heads, width, batch, group, envelope);
    auto scope       = workspace.scope();
    Tensor partial_acc =
        workspace.alloc(DType::FP32, {head_dim, splits, q_heads, width * batch});
    Tensor partial_m = workspace.alloc(DType::FP32, {splits, q_heads, width, batch});
    Tensor partial_l = workspace.alloc(DType::FP32, {splits, q_heads, width, batch});

    const auto* q_ptr          = static_cast<const __nv_bfloat16*>(q.data);
    const auto* pos_ptr        = static_cast<const std::int32_t*>(positions.data);
    const auto* valid_ptr      = device_i32(valid_columns);
    const auto* trows_ptr      = device_i32(kv_table_rows);
    const auto* btable_ptr     = static_cast<const std::int32_t*>(cache.block_tables.data);
    const auto table_stride    = static_cast<std::int32_t>(cache.block_tables.ne[0]);
    const auto* k_codes_ptr    = static_cast<const std::uint8_t*>(cache.k_pages.data);
    const auto* v_codes_ptr    = static_cast<const std::uint8_t*>(cache.v_pages.data);
    const auto* k_scales_ptr   = static_cast<const std::uint8_t*>(cache.k_scale_pages.data);
    const auto* v_scales_ptr   = static_cast<const std::uint8_t*>(cache.v_scale_pages.data);
    auto* acc_ptr              = static_cast<float*>(partial_acc.data);
    auto* m_ptr                = static_cast<float*>(partial_m.data);
    auto* l_ptr                = static_cast<float*>(partial_l.data);
    auto* out_ptr              = static_cast<__nv_bfloat16*>(out.data);
    const auto* gate_ptr =
        gate != nullptr ? static_cast<const __nv_bfloat16*>(gate->data) : nullptr;
    if (gate_fused != nullptr) { *gate_fused = (gate_ptr != nullptr); }

    const auto launch_for_dim = [&]<int Dim>() {
        if (width == 1) {
            const int smem_w1 = nvfp4_compact_w1_smem_bytes<Dim>(group);
            const dim3 grid(static_cast<unsigned>(kv_heads), static_cast<unsigned>(splits),
                            static_cast<unsigned>(batch));
            if constexpr (Dim == 256) {
                if (q_fwht256) {
                    nvfp4_compact_decode_w1_kernel<Dim, true><<<grid, 256, smem_w1, stream>>>(
                        q_ptr, pos_ptr, valid_ptr, trows_ptr, btable_ptr, table_stride,
                        k_codes_ptr, v_codes_ptr, k_scales_ptr, v_scales_ptr,
                        selection.selected_blocks, selection.selected_counts,
                        selection.selected_stride, q_heads, kv_heads, batch, splits,
                        selection.block, envelope.sliding_window, scale, selection, acc_ptr,
                        m_ptr, l_ptr);
                } else {
                    nvfp4_compact_decode_w1_kernel<Dim, false><<<grid, 256, smem_w1, stream>>>(
                        q_ptr, pos_ptr, valid_ptr, trows_ptr, btable_ptr, table_stride,
                        k_codes_ptr, v_codes_ptr, k_scales_ptr, v_scales_ptr,
                        selection.selected_blocks, selection.selected_counts,
                        selection.selected_stride, q_heads, kv_heads, batch, splits,
                        selection.block, envelope.sliding_window, scale, selection, acc_ptr,
                        m_ptr, l_ptr);
                }
            } else {
                nvfp4_compact_decode_w1_kernel<Dim, false><<<grid, 256, smem_w1, stream>>>(
                    q_ptr, pos_ptr, valid_ptr, trows_ptr, btable_ptr, table_stride, k_codes_ptr,
                    v_codes_ptr, k_scales_ptr, v_scales_ptr, selection.selected_blocks,
                    selection.selected_counts, selection.selected_stride, q_heads, kv_heads, batch,
                    splits, selection.block, envelope.sliding_window, scale, selection, acc_ptr,
                    m_ptr, l_ptr);
            }
        } else {
            const int eff_block = dense_tree_supported ? 4 : selection.block;
            const int union_stride =
                dense_tree_supported ? 544 : (width * selection.selected_stride);
            Tensor union_blocks    = workspace.alloc(DType::I32, {union_stride, batch});
            Tensor union_masks     = workspace.alloc(DType::BF16, {union_stride, batch}); // 2B/entry
            Tensor union_counts    = workspace.alloc(DType::I32, {batch});
            if (dense_tree_supported) {
                nvfp4_dense_union_kernel<<<static_cast<unsigned>(batch), 256, 0, stream>>>(
                    pos_ptr, valid_ptr, width, batch, eff_block, selection.tree_base_pos,
                    static_cast<std::int32_t*>(union_blocks.data),
                    static_cast<std::uint16_t*>(union_masks.data),
                    static_cast<std::int32_t*>(union_counts.data), union_stride);
            } else {
                const int tree_blks_extra = selection.has_tree_mask() ? 5 : 0;
                const int total_items_bound =
                    width * (selection.selected_stride + tree_blks_extra);
                const std::int32_t* tree_pos_arg = selection.has_tree_mask() ? pos_ptr : nullptr;
                const std::int32_t tree_base_arg =
                    selection.has_tree_mask() ? selection.tree_base_pos : -1;
                const std::int32_t tree_blk_arg =
                    selection.has_tree_mask() ? selection.block : 0;
                if (width <= 8 && total_items_bound <= kNvfp4CompactMaxItemsW8) {
                    constexpr int kSmemU = nvfp4_compact_union_smem_bytes<kNvfp4CompactMaxItemsW8>();
                    const auto uk = nvfp4_compact_union_kernel<kNvfp4CompactMaxItemsW8>;
                    CUDA_CHECK(::sinfer::ops::set_func_attribute_per_device(
                        uk, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemU));
                    uk<<<static_cast<unsigned>(batch), 512, kSmemU, stream>>>(
                        selection.selected_blocks, selection.selected_counts,
                        selection.selected_stride, valid_ptr, width, batch,
                        static_cast<std::int32_t*>(union_blocks.data),
                        static_cast<std::uint16_t*>(union_masks.data),
                        static_cast<std::int32_t*>(union_counts.data), union_stride, tree_pos_arg,
                        tree_base_arg, tree_blk_arg);
                } else {
                    constexpr int kSmemU =
                        nvfp4_compact_union_smem_bytes<kNvfp4CompactMaxItemsW16>();
                    const auto uk = nvfp4_compact_union_kernel<kNvfp4CompactMaxItemsW16>;
                    CUDA_CHECK(::sinfer::ops::set_func_attribute_per_device(
                        uk, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemU));
                    uk<<<static_cast<unsigned>(batch), 512, kSmemU, stream>>>(
                        selection.selected_blocks, selection.selected_counts,
                        selection.selected_stride, valid_ptr, width, batch,
                        static_cast<std::int32_t*>(union_blocks.data),
                        static_cast<std::uint16_t*>(union_masks.data),
                        static_cast<std::int32_t*>(union_counts.data), union_stride, tree_pos_arg,
                        tree_base_arg, tree_blk_arg);
                }
            }
            const auto run_verify = [&]<int Br>() {
                const int row_passes = (group * width + Br - 1) / Br;
                constexpr int kSmemV = nvfp4_compact_verify_smem_bytes<Dim, Br>();
                const auto vk        = nvfp4_compact_verify_kernel<Dim, Br>;
                CUDA_CHECK(::sinfer::ops::set_func_attribute_per_device(
                    vk, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemV));
                CUDA_CHECK(::sinfer::ops::set_func_attribute_per_device(
                    vk, cudaFuncAttributePreferredSharedMemoryCarveout,
                    cudaSharedmemCarveoutMaxShared));
                const dim3 vgrid(static_cast<unsigned>(kv_heads * row_passes),
                                 static_cast<unsigned>(splits), static_cast<unsigned>(batch));
                vk<<<vgrid, (Br / 16) * 32, kSmemV, stream>>>(
                    q_ptr, pos_ptr, valid_ptr, trows_ptr, btable_ptr, table_stride, k_codes_ptr,
                    v_codes_ptr, k_scales_ptr, v_scales_ptr,
                    static_cast<const std::int32_t*>(union_blocks.data),
                    static_cast<const std::uint16_t*>(union_masks.data),
                    static_cast<const std::int32_t*>(union_counts.data), union_stride, q_heads,
                    kv_heads, width, batch, splits, row_passes, eff_block,
                    envelope.sliding_window, scale, selection, acc_ptr, m_ptr, l_ptr);
            };
            if (group * width <= 64) {
                run_verify.template operator()<64>();
            } else {
                run_verify.template operator()<96>();
            }
        }
        const dim3 mgrid(static_cast<unsigned>(q_heads), static_cast<unsigned>(width),
                         static_cast<unsigned>(batch));
        nvfp4_compact_merge_kernel<Dim><<<mgrid, Dim, 0, stream>>>(
            acc_ptr, m_ptr, l_ptr, valid_ptr, q_heads, width, batch, splits, out_ptr, gate_ptr);
    };

    if (head_dim == 256) {
        launch_for_dim.template operator()<256>();
    } else if (head_dim == 128) {
        launch_for_dim.template operator()<128>();
    } else {
        launch_for_dim.template operator()<64>();
    }
    CUDA_CHECK(cudaGetLastError());
}

void gqa_nvfp4_compact_small_t(const Tensor& q, const Tensor& positions,
                               const Tensor& valid_columns, const Tensor& kv_table_rows,
                               float scale, const PagedKVBatchLayerView& cache,
                               GqaExecutionEnvelope envelope, const GqaBlockMask& selection,
                               WorkspaceArena& workspace, Tensor& out, cudaStream_t stream) {
    gqa_nvfp4_compact_small_t_opts(q, positions, valid_columns, kv_table_rows, scale, cache,
                                   envelope, selection, workspace, out, nullptr, false, nullptr,
                                   stream);
}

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
    if (cache.head_dim == 256) {
        constexpr int kWarpsPerCta = 4;
        const std::int64_t heads =
            static_cast<std::int64_t>(batch) * width * cache.num_kv_heads;
        const int blocks = static_cast<int>((heads + kWarpsPerCta - 1) / kWarpsPerCta);
        nvfp4_kv_append_fwht256_kernel<<<blocks, kWarpsPerCta * 32, 0, stream>>>(args);
    } else {
        const int threads = 256;
        const int blocks  = static_cast<int>((groups + threads - 1) / threads);
        nvfp4_kv_append_kernel<<<blocks, threads, 0, stream>>>(args);
    }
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
        .envelope       = envelope,
        .selection      = selection,
    };

    if (selection.uses_compact_ids()) {
        if (cache.head_dim == 256 && try_dispatch_nvfp4_compact_prefill<256>(args, stream)) {
            return;
        }
        if (cache.head_dim == 128 && try_dispatch_nvfp4_compact_prefill<128>(args, stream)) {
            return;
        }
        if (cache.head_dim == 64 && try_dispatch_nvfp4_compact_prefill<64>(args, stream)) {
            return;
        }
        nvfp4_kv_attend_kernel<<<static_cast<unsigned>(queries), 512, 0, stream>>>(args);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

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
        if (selection.words == nullptr && !selection.has_tree_mask() && selection.image_end == 0 &&
            width >= 64 && (args.q_heads / args.kv_heads) == 16 && kPagedKVPageSize == 64) {
            launch_nvfp4_d128_ws(args.q, args.positions, args.valid_columns, args.table_rows,
                                 args.block_tables, args.k_codes, args.v_codes, args.k_scales,
                                 args.v_scales, args.out, args.q_heads, args.kv_heads, width, batch,
                                 args.table_stride, args.sliding_window, scale, stream);
            return;
        }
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

namespace {

template <DType CacheDType>
__device__ __forceinline__ float generic_kv_elem(const void* pages, const void* scale_pages,
                                                 std::int64_t cell_idx, int head_dim,
                                                 int element) {
    if constexpr (CacheDType == DType::BF16) {
        return __bfloat162float(
            static_cast<const __nv_bfloat16*>(pages)[cell_idx * head_dim + element]);
    } else if constexpr (CacheDType == DType::FP8_E4M3FN) {
        const auto code = static_cast<const std::uint8_t*>(pages)[cell_idx * head_dim + element];
        const __half_raw hr =
            __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(code), __NV_E4M3);
        return __half2float(*reinterpret_cast<const __half*>(&hr));
    } else {
        const auto qv = static_cast<const std::int8_t*>(pages)[cell_idx * head_dim + element];
        const float sc = __half2float(
            static_cast<const __half*>(scale_pages)[cell_idx * (head_dim / kGqaKvQuantGroup) +
                                                    (element / kGqaKvQuantGroup)]);
        return static_cast<float>(qv) * sc;
    }
}

template <DType CacheDType>
__global__ void gqa_tree_generic_attend_kernel(
    const __nv_bfloat16* __restrict__ q, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ valid_columns, const std::int32_t* __restrict__ table_rows,
    const std::int32_t* __restrict__ block_tables, std::int32_t table_stride,
    const void* __restrict__ k_pages, const void* __restrict__ v_pages,
    const void* __restrict__ k_scales, const void* __restrict__ v_scales, int head_dim, int q_heads,
    int kv_heads, int width, int batch, int sliding_window, int sparse_shift, float scale,
    GqaBlockMask selection, __nv_bfloat16* __restrict__ out) {
    constexpr int kWarps      = 8;
    constexpr int kMaxPerLane = 16; // up to head_dim = 512
    const std::int64_t query_idx = static_cast<std::int64_t>(blockIdx.x);
    const std::int64_t total_q   = static_cast<std::int64_t>(q_heads) * width * batch;
    if (query_idx >= total_q) { return; }

    const int q_head = static_cast<int>(query_idx % q_heads);
    const std::int64_t col = query_idx / q_heads;
    const int token        = static_cast<int>(col % width);
    const int row          = static_cast<int>(col / width);
    const int tid          = static_cast<int>(threadIdx.x);
    const int warp         = tid >> 5;
    const int lane         = tid & 31;
    const std::int64_t q_base = (col * q_heads + q_head) * head_dim;

    const auto write_zeros = [&]() {
        for (int e = tid; e < head_dim; e += kWarps * 32) {
            out[q_base + e] = __float2bfloat16(0.0f);
        }
    };
    const int valid_w = valid_columns != nullptr ? min(width, max(0, valid_columns[row])) : width;
    if (token >= valid_w) {
        write_zeros();
        return;
    }

    const int group     = q_heads / kv_heads;
    const int kv_head   = q_head / group;
    const int query_pos = positions[token + width * row];
    if (query_pos < 0) {
        write_zeros();
        return;
    }
    const bool has_tree = selection.has_tree_mask();
    const int tree_base =
        has_tree
            ? (selection.tree_base_pos >= 0 ? selection.tree_base_pos : positions[width * row])
            : 0;
    const int query_log =
        (has_tree && selection.tree_depths != nullptr && tree_base >= 0)
            ? (tree_base + static_cast<int>(selection.tree_depths[width * row + token]))
            : query_pos;
    const std::uint32_t q_tree_mask =
        has_tree ? selection.tree_ancestor_mask[width * row + token] : 0xFFFFFFFFU;
    const int end   = selection.last_key(query_pos);
    const int first = sliding_window > 0 ? max(0, query_log + 1 - sliding_window) : 0;
    const int table_row = table_rows != nullptr ? table_rows[row] : 0;
    const std::int32_t* block_table =
        block_tables + static_cast<std::int64_t>(table_row) * table_stride;

    float q_reg[kMaxPerLane] = {};
    int per_lane             = 0;
    for (int e = lane; e < head_dim; e += 32, ++per_lane) {
        q_reg[per_lane] = __bfloat162float(q[q_base + e]);
    }

    __shared__ float smem_max[kWarps];
    __shared__ float smem_den[kWarps];
    __shared__ float smem_acc[kWarps][32][kMaxPerLane];

    float acc[kMaxPerLane] = {};
    float maximum          = -CUDART_INF_F;
    float denominator      = 0.0f;
    const auto accumulate_key = [&](int key) {
        const int page = paged_kv_physical_page(block_table, key);
        const std::int64_t cell =
            (static_cast<std::int64_t>(page) * kv_heads + kv_head) * kPagedKVPageSize +
            (key & kPagedKVPageMask);
        float partial = 0.0f;
        for (int i = 0, e = lane; i < per_lane; ++i, e += 32) {
            partial = fmaf(
                q_reg[i],
                generic_kv_elem<CacheDType>(k_pages, k_scales, cell, head_dim, e), partial);
        }
#pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) {
            partial += __shfl_xor_sync(0xffffffffu, partial, delta);
        }
        const float score    = partial * scale;
        const float next     = fmaxf(maximum, score);
        const float previous = maximum == -CUDART_INF_F ? 0.0f : __expf(maximum - next);
        const float weight   = __expf(score - next);
        denominator          = denominator * previous + weight;
        for (int i = 0, e = lane; i < per_lane; ++i, e += 32) {
            acc[i] = acc[i] * previous +
                     weight * generic_kv_elem<CacheDType>(v_pages, v_scales, cell, head_dim, e);
        }
        maximum = next;
    };

    if (selection.uses_compact_ids()) {
        const std::int64_t qrow = static_cast<std::int64_t>(row) * width + token;
        const int sel_cnt = min(selection.selected_stride, max(0, selection.selected_counts[qrow]));
        const std::int32_t* sel_row =
            selection.selected_blocks + qrow * selection.selected_stride;
        const int total_sel = sel_cnt * selection.block;
        for (int gk = warp; gk < total_sel; gk += kWarps) {
            const int blk = sel_row[gk / selection.block];
            const int key = blk * selection.block + (gk % selection.block);
            if (key >= first && key <= end && (!has_tree || key < tree_base) &&
                selection.tree_allows(key, tree_base, valid_w, q_tree_mask)) {
                accumulate_key(key);
            }
        }
        if (has_tree && tree_base >= 0) {
            const int tree_start = max(first, tree_base);
            for (int key = tree_start + warp; key <= end; key += kWarps) {
                if (selection.tree_allows(key, tree_base, valid_w, q_tree_mask)) {
                    accumulate_key(key);
                }
            }
        }
    } else {
        const std::uint32_t* words = selection.words;
        const std::int64_t word_row =
            (static_cast<std::int64_t>(row) * width + token) * selection.stride;
        for (int key = first + warp; key <= end;) {
            if (words != nullptr && (!has_tree || key < tree_base)) {
                const int block = nvfp4_sparse_block_id(key, selection.block, sparse_shift);
                const std::uint32_t word = words[word_row + (block >> 5)];
                if (((word >> (block & 31)) & 1u) == 0u) {
                    const int next_key = (block + 1) * selection.block;
                    const int gap      = next_key > key ? next_key - key : 1;
                    const int steps    = (gap + kWarps - 1) / kWarps;
                    key += steps * kWarps;
                    continue;
                }
            }
            if (selection.tree_allows(key, tree_base, valid_w, q_tree_mask)) {
                accumulate_key(key);
            }
            key += kWarps;
        }
    }

    smem_max[warp] = maximum;
    smem_den[warp] = denominator;
    for (int i = 0; i < per_lane; ++i) { smem_acc[warp][lane][i] = acc[i]; }
    __syncthreads();

    float merged_max          = -CUDART_INF_F;
    float merged_den          = 0.0f;
    float merged[kMaxPerLane] = {};
    for (int other = 0; other < kWarps; ++other) {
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
        for (int i = 0, e = lane; i < per_lane; ++i, e += 32) {
            out[q_base + e] = __float2bfloat16(merged[i] * inv);
        }
    }
}

} // namespace

void gqa_tree_generic_attend(const Tensor& q, const Tensor& positions, const Tensor& valid_columns,
                             const Tensor& kv_table_rows, float scale,
                             const PagedKVBatchLayerView& cache, GqaExecutionEnvelope envelope,
                             GqaBlockMask selection, Tensor& out, cudaStream_t stream) {
    const int head_dim = cache.head_dim;
    const int q_heads  = static_cast<int>(q.ne[1]);
    const int kv_heads = cache.num_kv_heads;
    const int width    = static_cast<int>(q.ne[2]);
    const int batch    = static_cast<int>(q.ne[3]);
    if (head_dim <= 0 || head_dim > 512) {
        throw std::invalid_argument("gqa_tree_generic_attend: head_dim exceeds 512");
    }
    if (selection.words != nullptr && selection.block <= 0) {
        throw std::invalid_argument("gqa_tree_generic_attend: QSA block size must be positive");
    }
    const std::int64_t queries = static_cast<std::int64_t>(q_heads) * width * batch;
    if (queries <= 0 || queries > 0x7fffffffLL) {
        throw std::invalid_argument("gqa_tree_generic_attend: query grid does not fit");
    }
    const int table_stride = static_cast<int>(cache.block_tables.ne[0]);
    const int sshift =
        (selection.words != nullptr || selection.uses_compact_ids()) && selection.block > 0
            ? pow2_shift(selection.block)
            : -1;
    const auto* q_ptr      = static_cast<const __nv_bfloat16*>(q.data);
    const auto* pos_ptr    = static_cast<const std::int32_t*>(positions.data);
    const auto* valid_ptr  = device_i32(valid_columns);
    const auto* trows_ptr  = device_i32(kv_table_rows);
    const auto* btable_ptr = static_cast<const std::int32_t*>(cache.block_tables.data);
    auto* out_ptr          = static_cast<__nv_bfloat16*>(out.data);
    if (cache.dtype == DType::BF16) {
        gqa_tree_generic_attend_kernel<DType::BF16><<<static_cast<unsigned>(queries), 256, 0, stream>>>(
            q_ptr, pos_ptr, valid_ptr, trows_ptr, btable_ptr, table_stride, cache.k_pages.data,
            cache.v_pages.data, nullptr, nullptr, head_dim, q_heads, kv_heads, width, batch,
            envelope.sliding_window, sshift, scale, selection, out_ptr);
    } else if (cache.dtype == DType::FP8_E4M3FN) {
        gqa_tree_generic_attend_kernel<DType::FP8_E4M3FN>
            <<<static_cast<unsigned>(queries), 256, 0, stream>>>(
                q_ptr, pos_ptr, valid_ptr, trows_ptr, btable_ptr, table_stride, cache.k_pages.data,
                cache.v_pages.data, nullptr, nullptr, head_dim, q_heads, kv_heads, width, batch,
                envelope.sliding_window, sshift, scale, selection, out_ptr);
    } else if (cache.dtype == DType::I8) {
        gqa_tree_generic_attend_kernel<DType::I8><<<static_cast<unsigned>(queries), 256, 0, stream>>>(
            q_ptr, pos_ptr, valid_ptr, trows_ptr, btable_ptr, table_stride, cache.k_pages.data,
            cache.v_pages.data, cache.k_scale_pages.data, cache.v_scale_pages.data, head_dim,
            q_heads, kv_heads, width, batch, envelope.sliding_window, sshift, scale, selection,
            out_ptr);
    } else {
        throw std::invalid_argument("gqa_tree_generic_attend: unsupported KV dtype");
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace sinfer::ops::detail
