#pragma once

#include "api/ops/sampling.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <vector>

namespace sinfer::ops {

/**
 * Op: dflash_conv, DFlash 2's two-tap dynamic convolution over a draft block's rows.
 *
 * input and out are BF16 [H, W*B]: B lanes of W block rows each, a lane's rows adjacent and in
 * block order. dynamic is BF16 [4*G, W*B], one row's dynamic weights laid out
 * [stage][tap][group]; base is BF16 [H, 2, 2] ([stage][tap][channel] in memory). Channel c
 * belongs to group c / (H/G). For block row t of a lane, stage s and channel c:
 *
 *   w_tap   = base[s][tap][c] + dynamic[t][s][tap][c / (H/G)]          (fp32)
 *   out[t]  = input[t] * w_0 + (t > 0 ? input[t-1] * w_1 : 0) (+ residual[t])
 *
 * computed in fp32 and rounded to BF16 once. A lane's first row has no neighbour: the
 * convolution never reaches across lanes or into the context. Both taps take the weights of
 * the row being written. residual, when given, is BF16 [H, W*B] and may be `out` itself (the
 * stage that adds a sublayer's output to the residual stream in place); input must not overlap
 * out. H/G must be a multiple of 8.
 */
void dflash_conv(const Tensor& input, const Tensor& dynamic, const Tensor& base,
                 std::int32_t stage, std::int32_t width, const Tensor* residual, Tensor& out,
                 cudaStream_t stream);

/**
 * Op: dflash_select_top_k, the candidates of DFlash 2's selector.
 *
 * logits is BF16 [R, C]; for each column, ids (I32 [K, C]) and values (F32 [K, C]) receive the
 * K largest logits among rows [0, domain), ordered by value descending then row ascending. NaN
 * counts as -inf. A column with fewer than K rows pads with row 0 at -inf. 1 <= K <= 32.
 */
void dflash_select_top_k(const Tensor& logits, std::int32_t domain, Tensor& ids, Tensor& values,
                         cudaStream_t stream);

/**
 * Op: dflash_select_top_k_fused, fused W8G32 RowSplit linear + top-K candidate selection.
 *
 * Scores candidate rows directly against `head` (W8G32_F16S RowSplit [R, K]) without
 * materializing [R, C] logits. `row_ids`, if provided, is an I32 [domain] table mapping each
 * candidate index to a head row (negative entries are ignored). `ids` (I32 [req_k, C]) and
 * `values` (F32 [req_k, C]) receive global token ids and scores ordered descending then by id.
 */
void dflash_select_top_k_fused(const Tensor& hidden, const Weight& head, const Tensor* row_ids,
                               std::int32_t domain, Tensor& ids, Tensor& values,
                               const Tensor& scratch, cudaStream_t stream);

namespace detail {

[[nodiscard]] bool dflash_fused_head_supported(const Weight& head, std::int32_t k,
                                               std::int32_t columns) noexcept;

bool dflash_shortlist_prepare(const Weight& output_head, const Tensor* base_token_ids,
                              std::int32_t token_domain, std::int32_t max_columns,
                              std::int32_t selector_top_k);

void dflash_shortlist_note_tokens(const Weight& output_head, const std::int32_t* ids,
                                  std::size_t count, bool is_prompt) noexcept;

void dflash_shortlist_sync_and_upload(const Weight& output_head, const std::int32_t* anchors,
                                      std::int32_t anchor_count, cudaStream_t stream);

[[nodiscard]] bool dflash_shortlist_views(const Weight& output_head, const Tensor* base_token_ids,
                                          const Tensor*& out_row_ids, const Tensor*& out_scratch,
                                          std::int32_t& out_domain) noexcept;

void dflash_shortlist_register_static_base(const Weight& output_head,
                                           std::vector<std::int32_t> base_ids);

[[nodiscard]] bool dflash_shortlist_active(const Weight& output_head,
                                           const Tensor* base_token_ids = nullptr) noexcept;

[[nodiscard]] bool dflash_conv_nvfp4_supported() noexcept;

bool dflash_quantize_bf16_to_nvfp4_a16(Weight& weight, std::shared_ptr<void>& owner_out,
                                       cudaStream_t stream = nullptr);

} // namespace detail

/**
 * Op: dflash_select_walk, DFlash 2's greedy walk through the selector's candidates.
 *
 * For each lane b of B and draft position p of P (column b*P + p of the candidate tensors):
 *
 *   edge[j]  = sum_d predecessor[prev][d] * hidden[d][b*P+p] * successor[ids[j][b*P+p]][d]
 *   draft    = ids[argmax_j (values[j][b*P+p] + edge[j])][b*P+p]   (first maximum wins)
 *
 * where prev is anchors[b] at p = 0 and the draft just chosen after that. ids (I32 [K, P*B])
 * hold token ids in [0, V); values are F32 [K, P*B]; hidden is BF16 [D, P*B]; the codebooks
 * are BF16 [D, V] (a token's D values contiguous). drafts is I32 [P*B]. Sums are fp32.
 * D is a multiple of 32 up to 1024; K is 1..32.
 */
void dflash_select_walk(const Tensor& anchors, const Tensor& ids, const Tensor& values,
                        const Tensor& hidden, const Tensor& predecessor, const Tensor& successor,
                        std::int32_t positions, Tensor& drafts, cudaStream_t stream,
                        const Tensor* frontiers = nullptr,
                        const SamplingConfig* sampling = nullptr,
                        Tensor* draft_dist_ids = nullptr,
                        Tensor* draft_dist_probs = nullptr,
                        Tensor* draft_chosen_prob = nullptr);

/**
 * Op: dflash_hc_mean_streams, averages hyper-connection streams into a single hidden width.
 *
 * residual is contiguous BF16 [streams * hidden, tokens]; hidden is contiguous BF16
 * [hidden, tokens]. hidden % 8 == 0, 16-byte aligned.
 */
void dflash_hc_mean_streams(const Tensor& residual, std::int32_t streams, Tensor& hidden,
                            cudaStream_t stream);

} // namespace sinfer::ops
