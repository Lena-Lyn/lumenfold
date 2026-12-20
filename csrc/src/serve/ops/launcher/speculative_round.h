#pragma once

#include "core/tensor.h"
#include "api/ops/sampling.h"
#include "api/ops/speculative_round.h"

#include <cuda_runtime.h>

namespace sinfer::ops::detail {

void speculative_prepare_verify_inputs_launch(const Tensor& anchors, const Tensor& drafts,
                                              const Tensor& base_positions,
                                              const Tensor& current_extents, Tensor& verify_ids,
                                              Tensor& positions, cudaStream_t stream,
                                              const SamplingConfig* configs);
void speculative_prepare_verify_ids_launch(const Tensor& anchors, const Tensor& drafts,
                                           const Tensor& current_extents, Tensor& verify_ids,
                                           cudaStream_t stream, const SamplingConfig* configs);

/// Untruncated stochastic rows of a verify round: the split route (speculative_exact_*_kernel, true, the default) or
/// the one-CTA wide kernel. Same draws (the normalizer's double sum in another order). Read once from
/// LUMENFOLD_SPEC_EXACT_SPLIT; tests may edit it.
[[nodiscard]] bool& speculative_exact_split();

void speculative_round_set_tier_hint(int tier) noexcept;
[[nodiscard]] int speculative_round_get_tier_hint() noexcept;

void speculative_accept_greedy_drafts_launch(const Tensor& target_tokens, const Tensor& logits,
                                             const Tensor& drafts, const Tensor& current_extents,
                                             Tensor& lengths, Tensor& anchors,
                                             Tensor& licensed_tokens, Tensor& licensed_counts,
                                             Tensor& accepted, std::int32_t token_domain,
                                             const SamplingConfig* configs, DeviceSpan workspace,
                                             cudaStream_t stream, std::int32_t draft_count,
                                             bool split_routes = false,
                                             const Tensor* draft_dist_ids = nullptr,
                                             const Tensor* draft_dist_probs = nullptr,
                                             const Tensor* draft_chosen_prob = nullptr);

void speculative_select_accepted_hidden_launch(const Tensor& hidden, const Tensor& selectors,
                                               Tensor& out, cudaStream_t stream);

void proposal_remap_token_ids_launch(Tensor& proposal_tokens, const std::int32_t* id_map,
                                     std::int32_t n, cudaStream_t stream);

void speculative_prepare_tree_positions_launch(const Tensor& tree_depths,
                                               const Tensor& base_positions,
                                               Tensor& cache_positions, Tensor& rope_positions,
                                               cudaStream_t stream,
                                               const Tensor* base_rope_positions,
                                               Tensor* compact_rope_positions,
                                               const Tensor* tree_count          = nullptr,
                                               Tensor* dflash_rope_positions     = nullptr);

void speculative_accept_tree_drafts_launch(const SpeculativeTreeSpec& tree,
                                           const Tensor& target_tokens, const Tensor& logits,
                                           const Tensor& current_extents, Tensor& lengths,
                                           Tensor& anchors, Tensor& licensed_tokens,
                                           Tensor& licensed_counts, Tensor& accepted,
                                           std::int32_t token_domain, const SamplingConfig* configs,
                                           DeviceSpan workspace, cudaStream_t stream);

void speculative_compact_tree_state_launch(const std::int32_t* winning_nodes,
                                           const std::int32_t* accepted_drafts,
                                           const std::int32_t* base_positions,
                                           const std::int32_t* kv_table_row,
                                           const SpeculativeTreeKvLayerCompaction* kv_layers,
                                           std::int32_t num_kv_layers,
                                           const SpeculativeTreeGdnCompaction* gdn,
                                           const SpeculativeTreeDFlashFeatureCompaction* dflash,
                                           const SpeculativeTreeQsaRawKeysCompaction* qsa,
                                           const std::int32_t* src_licensed_tokens,
                                           std::int32_t* dst_licensed_tokens,
                                           std::int32_t dst_licensed_width,
                                           cudaStream_t stream);

} // namespace sinfer::ops::detail
