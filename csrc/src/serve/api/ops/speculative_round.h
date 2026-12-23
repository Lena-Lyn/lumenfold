#pragma once

#include "core/tensor.h"
#include "api/ops/sampling.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace sinfer::ops {

inline constexpr std::int32_t kSpeculativeTreeMaxNodes         = 32;
inline constexpr std::int32_t kSpeculativeTreeMaxCompactLayers = 32;

struct SpeculativeTreeSpec {
    const std::int32_t* tree_ids      = nullptr; // I32 [M * batch] device: verify token IDs (node 0 = anchor)
    const std::int8_t*  tree_parents  = nullptr; // I8  [M * batch] device: parent[0] = -1, 0 <= parent[i] < i
    const std::int8_t*  tree_depths   = nullptr; // I8  [M * batch] device: depth[0] = 0, depth[i] = depth[parent[i]] + 1
    const std::int32_t* tree_count    = nullptr; // optional I32 [batch] device active node count in [1, M]
    std::int32_t        max_nodes     = 0;       // fixed tree width M in [1, 32]
    std::int32_t*       winning_nodes = nullptr; // I32 [M * batch] device output: winning path [0, v_1, ..., v_a]
    std::int32_t*       winning_leaf  = nullptr; // I32 [batch] device output: winning_nodes[accepted]
    const std::int32_t* tree_q_ids    = nullptr; // optional I32 [M * tree_q_top_k * batch] device
    const float*        tree_q_probs  = nullptr; // optional FP32 [M * tree_q_top_k * batch] device
    std::int32_t        tree_q_top_k  = 0;       // <= 32; when > 0 with non-null q_ids/q_probs, runs Sequoia exact walk
};

struct SpeculativeTreeKvLayerCompaction {
    void* k_pages                      = nullptr;
    void* v_pages                      = nullptr;
    void* k_scales                     = nullptr;
    void* v_scales                     = nullptr;
    const std::int32_t* block_tables   = nullptr;
    std::int32_t table_stride          = 0;
    std::int32_t kv_heads              = 0;
    std::int32_t head_dim              = 0;
    std::int32_t code_bytes_per_cell   = 0; // NVFP4: head_dim/2, BF16: head_dim*2, FP8/I8: head_dim
    std::int32_t scale_bytes_per_cell  = 0; // NVFP4: head_dim/16, I8: (head_dim/64)*2, else 0
};

struct SpeculativeTreeGdnCompaction {
    const void* src_conv               = nullptr;
    void* dst_conv                     = nullptr;
    std::size_t src_conv_layer_stride  = 0;
    std::size_t dst_conv_layer_stride  = 0;
    std::size_t conv_col_bytes         = 0;
    const void* src_key                = nullptr;
    void* dst_key                      = nullptr;
    std::size_t src_key_layer_stride   = 0;
    std::size_t dst_key_layer_stride   = 0;
    std::size_t key_col_bytes          = 0;
    const void* src_value              = nullptr;
    void* dst_value                    = nullptr;
    std::size_t src_value_layer_stride = 0;
    std::size_t dst_value_layer_stride = 0;
    std::size_t value_col_bytes        = 0;
    const void* src_gate               = nullptr;
    void* dst_gate                     = nullptr;
    std::size_t src_gate_layer_stride  = 0;
    std::size_t dst_gate_layer_stride  = 0;
    std::size_t gate_col_bytes         = 0;
    const void* src_beta               = nullptr;
    void* dst_beta                     = nullptr;
    std::size_t src_beta_layer_stride  = 0;
    std::size_t dst_beta_layer_stride  = 0;
    std::size_t beta_col_bytes         = 0;
    std::int32_t layers                = 0;
    std::int32_t src_width             = 0; // optional per-lane column stride in src (0 -> max_nodes)
    std::int32_t dst_width             = 0; // optional per-lane column stride in dst (0 -> src_width)
};

struct SpeculativeTreeDFlashFeatureCompaction {
    const void* src_features           = nullptr; // BF16 [feature_rows, src_width, batch]
    void* dst_features                 = nullptr; // BF16 [feature_rows, dst_width, max_concurrency]
    std::int32_t feature_rows          = 0;
    std::int32_t src_width             = 0;
    std::int32_t dst_width             = 0;
    const std::int32_t* dst_lane       = nullptr; // optional I32 [batch] device lane index (nullptr -> row)
};

struct SpeculativeTreeQsaRawKeysCompaction {
    void* raw_keys                     = nullptr; // BF16 [qsa_head_dim, width, num_layers] (B=1) or strided
    std::int32_t qsa_head_dim          = 0;
    std::int32_t width                 = 0;
    std::int32_t num_layers            = 0;
    std::size_t layer_stride_cols      = 0; // optional column stride between layers (0 -> width)
    std::size_t batch_stride_cols      = 0; // optional column stride between lanes (0 -> width * num_layers)
};

/**
 * Installs an active thread-local tree verification binding so `speculative_accept_greedy_drafts`
 * and `speculative_select_accepted_hidden` execute coupled tree verification and extract the
 * winning tree leaf's hidden state without altering outer runtime callers.
 */
class ScopedSpeculativeTreeContext {
public:
    ScopedSpeculativeTreeContext(const SpeculativeTreeSpec* spec,
                                 const void* expected_hidden,
                                 const void* expected_selectors) noexcept;
    ~ScopedSpeculativeTreeContext();
    ScopedSpeculativeTreeContext(const ScopedSpeculativeTreeContext&) = delete;
    ScopedSpeculativeTreeContext& operator=(const ScopedSpeculativeTreeContext&) = delete;

private:
    bool active_                 = false;
    SpeculativeTreeSpec prev_spec_{};
    const void* prev_hidden_     = nullptr;
    const void* prev_selectors_  = nullptr;
};

// Caller-owned transient capacity for every draft-count and batch-size pair in the inclusive
// domains. token_domain is the fixed sampling profile; invalid domains throw.
// split_routes: the target opts in to the split routes of untruncated stochastic rows (exact split + coupled; DSpark):
// their chunk partials are added. Every target that passes false gets M7's capacity exactly.
[[nodiscard]] std::size_t speculative_accept_greedy_drafts_workspace_capacity_bytes(
    std::int32_t token_domain, std::int32_t min_drafts, std::int32_t max_drafts,
    std::int32_t min_batch, std::int32_t max_batch, bool split_routes = false);

/**
 * Op: speculative_prepare_verify_inputs
 *
 * Math / indexing:
 *   For row b and 0<=j<=K:
 *     verify_ids[j,b] = anchors[b]                         when j=0
 *                       drafts[j-1,b]                     when 0<j<=Pcur[b]
 *                       anchors[b]                        otherwise;
 *     positions[j,b]  = base_positions[b] + min(j,Pcur[b]).
 *
 * Logical shapes:
 *   All tensors are contiguous I32. anchors/base_positions/current_extents are [B], drafts is
 *   [K,B] with K>=1 and B>=1, and verify_ids/positions are [K+1,B]. Each current extent is in
 *   [0,K]. Inputs and outputs do not overlap.
 *
 * Effects:
 *   Writes every physical output element, including safe invalid-tail values. Inputs remain
 *   unchanged, except as below.
 *
 * Reply-phase sampler (configs non-null, a device SamplingConfig[B]; null: as before): a row with
 * configs[b].phase_switch_armed != 0 first has its extent cut -- armed 1 (in its thought): to the index of its first
 * draft equal to configs[b].phase_switch_token (the model's reasoning close), when one lies within it; armed 2 (its
 * output has not yet shown whether it thinks): to 0 -- and the cut extent is written back to current_extents[b], which
 * the round's accept then reads. The verify keeps the uncut shape: positions[j,b] = base_positions[b] + min(j,Pcur[b])
 * with the UNCUT extent (as the host stages valid columns and RoPE positions), and verify_ids past the cut are
 * anchors[b], so no cache row is written twice and every column up to the cut is the option-off forward. Every token
 * such a round commits is drawn with the row's config: the close (or the
 * marker that decides) can only be the round's correction / bonus token, and the next round is staged with the
 * answer's values (runtime/contract/reply_phase.h). Any draft count is valid speculative decoding, and coupled rows
 * (SamplingConfig::speculative_coupled) still commit MTP-off decoding's tokens. Rows with armed 0 are unchanged; the
 * cut adds no launch.
 *
 * Workspace:
 *   None.
 */
void speculative_prepare_verify_inputs(const Tensor& anchors, const Tensor& drafts,
                                       const Tensor& base_positions, const Tensor& current_extents,
                                       Tensor& verify_ids, Tensor& positions, cudaStream_t stream,
                                       const SamplingConfig* configs = nullptr);

/**
 * Prepare only the target verification ids when the caller already owns the matching position
 * matrix. Shapes and id semantics are identical to speculative_prepare_verify_inputs; the
 * existing positions remain untouched.
 */
void speculative_prepare_verify_ids(const Tensor& anchors, const Tensor& drafts,
                                    const Tensor& current_extents, Tensor& verify_ids,
                                    cudaStream_t stream, const SamplingConfig* configs = nullptr);

/**
 * Op: speculative_accept_greedy_drafts
 *
 * Algorithm:
 *   Independently for each row b, greedy mode accepts the longest available draft prefix matching
 *   target_tokens and commits the target token at the first mismatch (or the bonus column).
 *   Sampling mode applies configs[b] to each valid verification column, accepts draft i with
 *   target probability p_i(draft_i), samples from the residual distribution on first rejection,
 *   and samples a bonus from column Pcur[b] when every available draft is accepted. The draft
 *   proposal distribution is one-hot at each greedy draft token.
 *   RNG domains are the speculative accept/correction/bonus SamplePurpose values and logical
 *   positions derived from the old length.
 *
 * Logical shapes:
 *   All Tensor storage is contiguous. target_tokens/licensed_tokens are I32 [K+1,B], drafts is
 *   I32 [K,B], logits is BF16 or FP32 [physical_rows,K+1,B], and
 *   current_extents/lengths/anchors/licensed_counts/accepted are I32 [B]. token_domain is in [1,physical_rows], K>=1, B>=1, and
 *   With no_drafts=true, K=0 and drafts is unused I32 [1,B] storage.
 *   configs points to a device-resident SamplingConfig[B]. Tensor arguments, configs, and
 *   configs[b].token_counts do not overlap except for the explicitly mutated objects.
 *
 * Numeric:
 *   Sampling filtering, penalties, normalization, and RNG semantics are those of sampling.h.
 *
 * Effects:
 *   For each row, let A be the accepted draft count and L=A+1. licensed_tokens[0:A,b] receives
 *   accepted drafts, licensed_tokens[A,b] receives the correction/bonus token, and the remaining
 *   physical slots are zero. licensed_counts[b]=L; accepted[b]=A; anchors[b] becomes the
 *   correction/bonus token; lengths[b]+=L. In sampling mode, each produced token increments
 *   configs[b].token_counts when that pointer is non-null. Greedy mode does not update
 *   token_counts. current_extents and all other inputs remain unchanged. Request statistics are
 *   deliberately outside this Op.
 *
 * Workspace:
 *   Caller-owned transient storage reported by
 *   speculative_accept_greedy_drafts_workspace_capacity_bytes().
 *
 * split_routes (opt-in per target; the DSpark / Inkling family -- every other target passes false and runs M7's
 * launches exactly): untruncated stochastic rows take the split routes -- the exact split (one-hot rule, chunked,
 * every column in parallel) or, for rows with SamplingConfig::speculative_coupled, the coupled rule (each column's
 * token = the ordinary sampler's own draw, a draft accepted iff equal). LUMENFOLD_SPEC_EXACT_SPLIT=0 turns them off,
 * the coupled rule included: such rows then take the one-hot rule in the wide kernel, so MTP on != MTP off at T > 0.
 */
void speculative_accept_greedy_drafts(const Tensor& target_tokens, const Tensor& logits,
                                      const Tensor& drafts, const Tensor& current_extents,
                                      Tensor& lengths, Tensor& anchors, Tensor& licensed_tokens,
                                      Tensor& licensed_counts, Tensor& accepted,
                                      std::int32_t token_domain, const SamplingConfig* configs,
                                      WorkspaceArena& workspace, cudaStream_t stream,
                                      bool no_drafts = false, bool split_routes = false,
                                      const Tensor* draft_dist_ids = nullptr,
                                      const Tensor* draft_dist_probs = nullptr,
                                      const Tensor* draft_chosen_prob = nullptr);

/**
 * Op: speculative_select_accepted_hidden
 *
 * Math / indexing:
 *   out[:,b] = hidden[:,selectors[b],b].
 *
 * Shape / numeric / effects:
 *   hidden is contiguous BF16 [D,T,B], selectors is contiguous I32 [B] with every value in [0,T),
 *   and out is distinct contiguous BF16 [D,B]. The Op exactly copies BF16 bits, writes all of out,
 *   and uses no workspace or other state.
 */
void speculative_select_accepted_hidden(const Tensor& hidden, const Tensor& selectors, Tensor& out,
                                        cudaStream_t stream);

/**
 * Op: proposal_remap_token_ids
 *
 * Math / indexing:
 *   proposal_tokens[i]' = id_map[proposal_tokens[i]] for every proposal token.
 *
 * Effects:
 *   Updates the contiguous non-empty I32 proposal_tokens vector in place; every input id is in
 *   [0,count), and id_map is a distinct device I32 array [count]. There is no workspace or other
 *   state side effect.
 */
void proposal_remap_token_ids(Tensor& proposal_tokens, const std::int32_t* id_map,
                              std::int32_t count, cudaStream_t stream);

/**
 * Fills `cache_positions[row*M + i] = base_cache[row] + min(i, active_n-1)`,
 * `rope_positions[row*M + i] = base_rope[row] + tree_depths[i]`,
 * and optional `compact_rope_positions` / `dflash_rope_positions` across `batch = base_positions.ne[0] >= 1`.
 */
void speculative_prepare_tree_positions(const Tensor& tree_depths, const Tensor& base_positions,
                                        Tensor& cache_positions, Tensor& rope_positions,
                                        cudaStream_t stream,
                                        const Tensor* base_rope_positions = nullptr,
                                        Tensor* compact_rope_positions    = nullptr,
                                        const Tensor* tree_count          = nullptr,
                                        Tensor* dflash_rope_positions     = nullptr);

/**
 * Lossless coupled multi-branch tree verification (`batch >= 1`, `M <= 32`).
 * Evaluates an exact target draw at each active tree node (honoring path penalties, depth RNG,
 * temp, top_k, top_p, min_p), walks `u = 0 -> matching child v` until mismatch, and emits the
 * winning token sequence, accepted count, winning node indices, and winning leaf selector per lane.
 */
void speculative_accept_tree_drafts(const SpeculativeTreeSpec& tree, const Tensor& target_tokens,
                                    const Tensor& logits, const Tensor& current_extents,
                                    Tensor& lengths, Tensor& anchors, Tensor& licensed_tokens,
                                    Tensor& licensed_counts, Tensor& accepted,
                                    std::int32_t token_domain, const SamplingConfig* configs,
                                    WorkspaceArena& workspace, cudaStream_t stream);

/**
 * Compacts surviving winning-tree-path slots (`winning_nodes[row*M + 0..accepted[row]]`) across GQA
 * KV cache layers (`base_pos + winning_nodes[i] -> base_pos + i`), optional GDN replay records,
 * optional DFlash pending features, optional QSA raw keys, and optional `dst_licensed_tokens` for
 * `batch_size >= 1` lanes (`max_nodes` = per-lane tree stride `M`, required when `batch_size > 1`
 * if `dflash`/`qsa`/`gdn` widths are not supplied).
 */
void speculative_compact_tree_state(const std::int32_t* winning_nodes,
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
                                    cudaStream_t stream,
                                    std::int32_t batch_size = 1,
                                    std::int32_t max_nodes = 0);

} // namespace sinfer::ops
