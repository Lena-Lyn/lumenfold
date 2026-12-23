#pragma once

// QSA sparse indexer (design/INFERENCE.md, phase 4). On the full-attention layers of
// Qwen3.8-Flash-Next a small "lightning indexer" scores blocks of `block` cached cells and the
// attention of each query is restricted to the highest-scoring blocks, so a context far longer
// than the attention budget costs a budget-sized attention. llama.cpp's `build_qsa_top_k`
// (study/llama.cpp-master/src/models/qwen4exp.cpp:469) is the oracle.
//
// Each physical page stores pooled block keys and group-32 BF16 scales (without permanent raw
// history keys); incomplete open blocks sit in the tiny `idx_tail` per-slot running ring (or the
// page's boundary fallback slot), preserving speculative rollback, checkpoints, forks, and
// host-tier portability at 4x smaller QSA VRAM footprint.
//
// A block is complete as soon as its last position is cached, so `qsa_indexer_append` folds it
// in the same launch that writes the raw keys.

#include "api/ops/rope.h"
#include "core/arena.h"
#include "core/paged_kv_cache.h"
#include "core/tensor.h"

#include <cstdint>

#include <cuda_runtime.h> // cudaStream_t

namespace sinfer::ops {

// Per page (stored in DType::FP8_E4M3FN, 48 bytes/token = 3,072 bytes/page):
//   [    0,  2048): 16 pooled block keys x 128 FP8 E4M3 elements (contiguous per page)
//   [ 2048,  2176): 16 pooled block keys x 4 group-32 BF16 scales
//   [ 2176,  3072): boundary fallback partial-block tail ([0..2] BF16 keys + int4 MRoPE/pos)
// Padding to 48 bytes/token keeps page stride 3,072 B (2^10 x 3) -> 2,048 pages/granule
// (`72 MiB` granule across 12 layers, identical to 192 B/tok) while eliminating permanent
// `8,704 B/page` raw history keys and bounds (`-1,728 MiB` @ 1M across 12 QSA layers).
inline constexpr std::int32_t kQsaIndexerStorageHeadDim         = 48;
inline constexpr std::int32_t kQsaIndexerPageSize               = 64;
inline constexpr std::int32_t kQsaIndexerBlocksPerPage          = 16;
inline constexpr std::int32_t kQsaIndexerPooledKeysPageOffset   = 0;
inline constexpr std::int32_t kQsaIndexerPooledScalesPageOffset = 2048;
inline constexpr std::int32_t kQsaIndexerPageTailFallbackOffset = 2176;

/// Running circular partial-block raw buffer (`idx_tail`) depth per active lane/slot:
/// covers speculative verify rollback windows (`<= 16`) + partial block `[0..2]` without aliasing.
inline constexpr std::int32_t kQsaIndexerTailRingTokens     = 32;
/// BF16 elements per token in `indexer_tail`: `head_dim` BF16 values + 16 B (`int4` coords+pos).
[[nodiscard]] inline constexpr std::int32_t qsa_indexer_tail_row_bf16_elems(
    std::int32_t head_dim) noexcept {
    return head_dim + 8;
}

struct QsaIndexerGeometry {
    std::int32_t head_dim   = 0; // indexer key/query width
    std::int32_t heads      = 0; // query heads
    std::int32_t block      = 0; // cells per block (the compress ratio)
    std::int32_t top_k      = 0; // cell budget
    std::int32_t rotary_dim = 0;
    float rope_theta        = 0.0F;
    float rms_eps           = 1.0e-6F;
    std::int32_t mrope_height = 0;
    std::int32_t mrope_width = 0;
    /// YaRN's coefficients when the model is served with --rope-scaling: the block keys then turn
    /// as ops::rope's YaRN form turns the indexer queries (rope_theta is not read). Null keeps
    /// the native rotation.
    const RopeYarn* yarn = nullptr;
};

/// Words of a per-row block bitmask covering `keys` cells: one bit per block, LSB first.
[[nodiscard]] std::int32_t qsa_block_mask_words(std::int32_t keys, std::int32_t block);

/// True when every cell of a `keys`-long history is visible to a query at `position`, i.e. the
/// complete blocks fit in the budget and the selection would be the identity. The caller skips
/// the indexer entirely in that case; it is the reason contexts below the budget are exact.
[[nodiscard]] bool qsa_selection_is_dense(std::int32_t keys, const QsaIndexerGeometry& geometry);

/// Writes the raw indexer keys of `T` new columns into their cells and folds every block those
/// columns complete.
///   keys      BF16 [head_dim, T]   raw indexer keys, in column order
///   positions I32  [T]             absolute cache position of each column, ascending
///   key_norm  BF16 [head_dim]      RMSNorm gain of the block key
///   cache     the layer's view; `indexer_pages` and `block_table` are read and written
///   table_rows I32 [S]  block-table row per sequence; column c belongs to sequence
///                       `c / columns_per_row` (one sequence for the whole call when
///                       `columns_per_row` is the column count, one column each when it is 1)
///   rope_positions optional I32 [T] or axis-strided [T,3], defaults to cache positions;
///                  the first member's coordinates are retained with each pooled block.
///   valid_columns  optional I32 [S] count of valid leading columns per sequence (tail columns
///                  `[valid_columns[s], columns_per_row)` are skipped so padded batches stay race-free).
void qsa_indexer_append(const Tensor& keys, const Tensor& positions, const Tensor& table_rows,
                        std::int32_t columns_per_row, const Tensor& key_norm,
                        const QsaIndexerGeometry& geometry, PagedKVBatchLayerView cache,
                        cudaStream_t stream, const Tensor& rope_positions = {},
                        const Tensor& valid_columns = {});

/// Fuses indexer query RMSNorm and RoPE (1D or 3D MRoPE, optionally with YaRN) into one
/// kernel launch, reading contiguous or strided `[tokens, 3]` position tensors directly.
/// Safe to execute in-place (`queries.data == out.data`).
void qsa_query_norm_rope(const Tensor& queries, const Tensor& query_norm,
                         const Tensor& rope_positions, const QsaIndexerGeometry& geometry,
                         Tensor& out, cudaStream_t stream);

/// Selects the visible blocks of every query row and writes its bitmask.
///   q          BF16 [head_dim, heads, rows]  normalised and roped indexer queries
///   positions  I32  [rows]                   absolute position of each query
///   table_rows I32  [rows]                   block-table row of each query's sequence
///   mask       I32  [words, rows]            output bitmask words, `qsa_block_mask_words()` long
/// Bit b of row r is set when block b is visible to that query. The blocks of the incomplete
/// tail are always visible; the complete blocks past the budget are cut on a block boundary,
/// which selects at most the reference's cells and never more (the reference tops its whole
/// blocks up with `block - 1` cells of the next one).
void qsa_indexer_select(const Tensor& q, const Tensor& positions, const Tensor& table_rows,
                        std::int32_t columns_per_row, const QsaIndexerGeometry& geometry,
                        PagedKVBatchLayerView cache, std::int32_t keys, WorkspaceArena& workspace,
                        Tensor& mask, cudaStream_t stream);

/// Query columns per list of `qsa_tile_union`: the prompt attention kernel's tile.
inline constexpr std::int32_t kQsaTileRows = 64;

/// Ints in one list of `qsa_tile_union` over a `keys`-long history: room for every block.
[[nodiscard]] std::int32_t qsa_tile_union_stride(std::int32_t keys, std::int32_t block);

/// Bytes of `qsa_tile_union`'s lists and counts for `rows` mask rows, as the arena lays them out.
[[nodiscard]] std::size_t qsa_tile_union_bytes(std::int32_t rows, std::int32_t keys,
                                               std::int32_t block);

/// For each tile of `kQsaTileRows` consecutive rows of `qsa_indexer_select`'s mask, the blocks
/// any of its rows selected, in ascending order. Attention over one sequence's prompt chunk
/// then reads only those blocks' keys.
///   mask   I32 [words, rows]
///   blocks I32 [qsa_tile_union_stride(), tiles]   tiles = ceil(rows / kQsaTileRows)
///   counts I32 [tiles]                            the length of each list
void qsa_tile_union(const Tensor& mask, Tensor& blocks, Tensor& counts, cudaStream_t stream);

/// Transient bytes `qsa_indexer_select` needs for `rows` queries over a `keys`-long history.
[[nodiscard]] std::size_t qsa_indexer_select_workspace_capacity_bytes(
    std::int32_t rows, std::int32_t keys, const QsaIndexerGeometry& geometry);

/// Compact selected block-ID stride (`I32` elements per query row, aligned to 16 B).
/// Holds up to `top_k / block + 1` selected QSA block IDs (at most 513 for Qwen4Exp -> 516).
[[nodiscard]] inline constexpr std::int32_t qsa_compact_selected_stride(
    const QsaIndexerGeometry& geometry) noexcept {
    const std::int32_t raw = geometry.top_k / geometry.block + 1;
    return ((raw + 3) / 4) * 4;
}

/// Persistent workspace bytes for compact selected block IDs `[stride, rows]` + counts `[rows]`.
[[nodiscard]] std::size_t qsa_compact_selection_bytes(std::int32_t rows,
                                                      const QsaIndexerGeometry& geometry);

/// Transient workspace bytes `qsa_indexer_select_compact` needs for `rows` over `keys`.
[[nodiscard]] std::size_t qsa_indexer_select_compact_workspace_capacity_bytes(
    std::int32_t rows, std::int32_t keys, const QsaIndexerGeometry& geometry);

/// Selects the visible blocks of every query row into compact ascending IDs:
///   selected_blocks I32 [qsa_compact_selected_stride(geometry), rows]
///   selected_counts I32 [rows]
/// Avoids materializing the dense `words x rows` bitmask and `qsa_tile_union`.
void qsa_indexer_select_compact(const Tensor& q, const Tensor& positions, const Tensor& table_rows,
                                std::int32_t columns_per_row, const QsaIndexerGeometry& geometry,
                                PagedKVBatchLayerView cache, std::int32_t keys,
                                WorkspaceArena& workspace, Tensor& selected_blocks,
                                Tensor& selected_counts, cudaStream_t stream);

} // namespace sinfer::ops
