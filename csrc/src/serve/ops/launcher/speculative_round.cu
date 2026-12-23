// Implements: include/sinfer/ops/speculative_round.h
// Match: validated speculative state and BF16 or FP32 verification logits.
// Algorithm assumptions: the shared sampling layout selects either one block
// or a two-launch partial/group pipeline without host reads of device config.
#include "ops/launcher/speculative_round.h"

#include "core/arena.h"
#include "core/device.h"
#include "ops/common/math.h"
#include "ops/common/sampling_workspace.h"
#include "ops/kernel/speculative_round.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>

namespace sinfer::ops::detail {

void speculative_prepare_verify_inputs_launch(const Tensor& anchors, const Tensor& drafts,
                                              const Tensor& base_positions,
                                              const Tensor& current_extents, Tensor& verify_ids,
                                              Tensor& positions, cudaStream_t stream,
                                              const SamplingConfig* configs) {
    constexpr int kBlock = 32;
    const int k          = drafts.ne[0];
    const int batch      = drafts.ne[1];
    // One block per row: the reply-phase cut writes the row's extent back after every thread has read it.
    const dim3 grid(1U, static_cast<unsigned int>(batch));
    speculative_prepare_verify_inputs_kernel<<<grid, kBlock, 0, stream>>>(
        static_cast<const std::int32_t*>(anchors.data),
        static_cast<const std::int32_t*>(drafts.data),
        static_cast<const std::int32_t*>(base_positions.data),
        static_cast<std::int32_t*>(current_extents.data),
        static_cast<std::int32_t*>(verify_ids.data), static_cast<std::int32_t*>(positions.data), k, configs);
    CUDA_CHECK(cudaGetLastError());
}

void speculative_prepare_verify_ids_launch(const Tensor& anchors, const Tensor& drafts,
                                           const Tensor& current_extents, Tensor& verify_ids,
                                           cudaStream_t stream, const SamplingConfig* configs) {
    constexpr int kBlock = 32;
    const int k          = drafts.ne[0];
    const int batch      = drafts.ne[1];
    // One block per row: the reply-phase cut writes the row's extent back after every thread has read it.
    const dim3 grid(1U, static_cast<unsigned int>(batch));
    speculative_prepare_verify_inputs_kernel<<<grid, kBlock, 0, stream>>>(
        static_cast<const std::int32_t*>(anchors.data),
        static_cast<const std::int32_t*>(drafts.data), nullptr,
        static_cast<std::int32_t*>(current_extents.data),
        static_cast<std::int32_t*>(verify_ids.data), nullptr, k, configs);
    CUDA_CHECK(cudaGetLastError());
}

bool& speculative_exact_split() {
    // LUMENFOLD_SPEC_EXACT_SPLIT=0: untruncated speculative rows on the one-CTA wide kernel (read once; tests edit it).
    static bool on = [] {
        const char* raw = std::getenv("LUMENFOLD_SPEC_EXACT_SPLIT");
        return raw == nullptr || raw[0] == '\0' || std::atoi(raw) != 0;
    }();
    return on;
}

bool spec_warp_accept_enabled() noexcept {
    static const bool enabled = [] {
        const char* raw = std::getenv("LUMENFOLD_SPEC_WARP_ACCEPT");
        return raw == nullptr || raw[0] == '\0' || std::atoi(raw) != 0;
    }();
    return enabled;
}

namespace {

bool speculative_hist_filter_enabled() {
    static bool on = [] {
        const char* raw = std::getenv("LUMENFOLD_SPEC_HIST_FILTER");
        return raw == nullptr || raw[0] == '\0' || std::atoi(raw) != 0;
    }();
    return on;
}

thread_local int g_speculative_round_tier_hint = 0;

struct SpeculativeTreeTlsState {
    bool active                 = false;
    SpeculativeTreeSpec spec{};
    const void* expected_hidden = nullptr;
    const void* expected_selectors = nullptr;
};

thread_local SpeculativeTreeTlsState g_speculative_tree_tls{};

template <typename LogitT>
void speculative_accept_tree_drafts_launch_typed(
    const SpeculativeTreeSpec& tree, const Tensor& target_tokens, const Tensor& logits,
    const Tensor& current_extents, Tensor& lengths, Tensor& anchors, Tensor& licensed_tokens,
    Tensor& licensed_counts, Tensor& accepted, std::int32_t token_domain,
    const SamplingConfig* configs, DeviceSpan workspace, cudaStream_t stream) {
    const std::int32_t M             = tree.max_nodes;
    const std::int32_t draft_count   = M - 1;
    const std::int32_t batch         = logits.ne[2];
    const std::int32_t physical_rows = logits.ne[0];
    const int tier                   = g_speculative_round_tier_hint;

    auto* const d_t_tokens   = static_cast<const std::int32_t*>(target_tokens.data);
    auto* const d_logits     = static_cast<const LogitT*>(logits.data);
    auto* const d_extents    = static_cast<const std::int32_t*>(current_extents.data);
    auto* const d_lengths    = static_cast<std::int32_t*>(lengths.data);
    auto* const d_anchors    = static_cast<std::int32_t*>(anchors.data);
    auto* const d_lic_toks   = static_cast<std::int32_t*>(licensed_tokens.data);
    auto* const d_lic_cnts   = static_cast<std::int32_t*>(licensed_counts.data);
    auto* const d_accepted   = static_cast<std::int32_t*>(accepted.data);

    const dim3 node_grid(static_cast<unsigned int>(M), static_cast<unsigned int>(batch), 1U);
    const unsigned int batch_grid = static_cast<unsigned int>(batch);

    const auto launch_walk = [&]() {
        speculative_tree_walk_kernel<<<batch_grid, 32U, 0, stream>>>(
            tree.tree_ids, tree.tree_parents, tree.tree_count, d_extents, d_lengths, d_anchors,
            d_lic_toks, d_lic_cnts, d_accepted, tree.winning_nodes, tree.winning_leaf, configs,
            token_domain, M);
        CUDA_CHECK(cudaGetLastError());
    };

    const bool use_sequoia = (tree.tree_q_ids != nullptr && tree.tree_q_probs != nullptr &&
                              tree.tree_q_top_k > 0);
    if (tier == 1) {
        if (use_sequoia) {
            speculative_tree_sequoia_walk_local_kernel<LogitT>
                <<<batch_grid, kSamplerBlock, 0, stream>>>(
                    d_logits, tree.tree_ids, tree.tree_parents, tree.tree_depths, tree.tree_count,
                    tree.tree_q_ids, tree.tree_q_probs, tree.tree_q_top_k, d_extents, d_lengths,
                    d_anchors, d_lic_toks, d_lic_cnts, d_accepted, tree.winning_nodes,
                    tree.winning_leaf, configs, token_domain, physical_rows, M, false, false, false,
                    /*handle_greedy=*/true);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        speculative_tree_greedy_node_kernel<LogitT><<<node_grid, kSamplerBlock, 0, stream>>>(
            d_logits, d_t_tokens, tree.tree_ids, tree.tree_parents, tree.tree_depths,
            tree.tree_count, d_extents, configs, token_domain, physical_rows, M, d_lic_toks);
        CUDA_CHECK(cudaGetLastError());
        launch_walk();
        return;
    }

    const SamplingWorkspaceLayout layout =
        make_sampling_workspace_layout(token_domain, M, /*include_sort_buffers=*/false);
    const SamplingWorkspace scratch = layout.bind(workspace);
    const std::size_t partial_row_bytes = speculative_split_partial_row_bytes(token_domain, M);
    const std::size_t base_bytes        = layout.bytes * static_cast<std::size_t>(batch);
    const std::size_t split_bytes       = partial_row_bytes * static_cast<std::size_t>(batch);
    const bool split_mem_ok =
        partial_row_bytes != 0 && workspace.bytes >= base_bytes + split_bytes;
    const std::int32_t chunks        = div_up(token_domain, kSamplerFullVocabChunkItems);
    const std::size_t hist_col_bytes = speculative_filtered_col_bytes(chunks);
    const std::size_t hist_total_bytes =
        hist_col_bytes * static_cast<std::size_t>(M) * static_cast<std::size_t>(batch);
    const bool try_hist = (tier == 0) && (token_domain > kSamplerSortTile) &&
                          hist_col_bytes != 0 && speculative_hist_filter_enabled() &&
                          speculative_exact_split();
    const std::size_t split_plus_hist =
        base_bytes + (split_mem_ok ? split_bytes : 0) + hist_total_bytes;
    const bool use_hist_wide = try_hist && workspace.bytes >= split_plus_hist;
    const bool exact_split =
        speculative_exact_split() && split_mem_ok && (tier == 3 || tier == 0);

    if (use_sequoia) {
        const bool seq_run_topk =
            (tier == 2 || (tier == 0 && batch > 1)) && layout.multiblock &&
            token_domain > kSamplerTileItems && workspace.data != nullptr &&
            workspace.bytes >= base_bytes;
        const bool seq_run_hist =
            (tier == 0) && use_hist_wide && token_domain > kSamplerTileItems &&
            workspace.data != nullptr && workspace.bytes >= split_plus_hist;
        const bool seq_run_exact =
            (tier == 3 || (tier == 0 && batch > 1)) && exact_split &&
            token_domain > kSamplerTileItems && workspace.data != nullptr &&
            workspace.bytes >= base_bytes + split_bytes;

        if (seq_run_topk) {
            const std::int32_t spec_chunks  = div_up(token_domain, kSpecPartialTileItems);
            const std::int32_t spec_groups  = sampler_group_count(spec_chunks);
            const unsigned int partial_grid = sampling_resident_grid(
                speculative_sampling_partial_topk_kernel<LogitT>,
                static_cast<std::int64_t>(spec_chunks) * M * batch);
            speculative_sampling_partial_topk_kernel<LogitT>
                <<<partial_grid, kSamplerBlock, 0, stream>>>(
                    d_logits, nullptr, d_extents, configs, token_domain, physical_rows, M,
                    draft_count, batch, scratch, layout.bytes, tree.tree_ids, tree.tree_parents);
            CUDA_CHECK(cudaGetLastError());
            const dim3 build_grid(static_cast<unsigned int>(spec_groups),
                                  static_cast<unsigned int>(M), batch_grid);
            speculative_sampling_build_dist_kernel<<<build_grid, kSamplerGroupBlock, 0, stream>>>(
                d_extents, configs, token_domain, M, spec_chunks, spec_groups, scratch,
                layout.bytes);
            CUDA_CHECK(cudaGetLastError());
            speculative_tree_sequoia_walk_topk_kernel<<<batch_grid, 32U, 0, stream>>>(
                tree.tree_ids, tree.tree_parents, tree.tree_depths, tree.tree_count,
                tree.tree_q_ids, tree.tree_q_probs, tree.tree_q_top_k, d_extents, d_lengths,
                d_anchors, d_lic_toks, d_lic_cnts, d_accepted, tree.winning_nodes,
                tree.winning_leaf, configs, token_domain, M, scratch, layout.bytes);
            CUDA_CHECK(cudaGetLastError());
        }
        if (seq_run_hist) {
            auto* const hist_base = static_cast<unsigned char*>(workspace.data) + base_bytes +
                                    (split_mem_ok ? split_bytes : 0);
            const std::int64_t units     = static_cast<std::int64_t>(chunks) * M * batch;
            const std::int64_t col_units = static_cast<std::int64_t>(M) * batch;
            speculative_filtered_max_kernel<LogitT>
                <<<sampling_resident_grid(speculative_filtered_max_kernel<LogitT>, units),
                   kSamplerBlock, 0, stream>>>(
                    d_logits, nullptr, d_extents, configs, token_domain, physical_rows, draft_count,
                    batch, hist_base, hist_col_bytes, chunks, tree.tree_ids, tree.tree_parents);
            CUDA_CHECK(cudaGetLastError());
            speculative_filtered_hist_kernel<LogitT>
                <<<sampling_resident_grid(speculative_filtered_hist_kernel<LogitT>, units),
                   kSamplerBlock, 0, stream>>>(
                    d_logits, nullptr, d_extents, configs, token_domain, physical_rows, draft_count,
                    batch, hist_base, hist_col_bytes, chunks, tree.tree_ids, tree.tree_parents);
            CUDA_CHECK(cudaGetLastError());
            speculative_filtered_cutoff_kernel
                <<<sampling_resident_grid(speculative_filtered_cutoff_kernel, col_units),
                   kSamplerBlock, 0, stream>>>(d_extents, configs, draft_count, batch, hist_base,
                                               hist_col_bytes, chunks);
            CUDA_CHECK(cudaGetLastError());
            speculative_filtered_gather_kernel<LogitT>
                <<<sampling_resident_grid(speculative_filtered_gather_kernel<LogitT>, units),
                   kSamplerBlock, 0, stream>>>(
                    d_logits, nullptr, d_extents, configs, token_domain, physical_rows, draft_count,
                    batch, hist_base, hist_col_bytes, chunks, tree.tree_ids, tree.tree_parents);
            CUDA_CHECK(cudaGetLastError());
            speculative_tree_sequoia_walk_filtered_kernel<LogitT>
                <<<batch_grid, kSamplerBlock, 0, stream>>>(
                    d_logits, tree.tree_ids, tree.tree_parents, tree.tree_depths, tree.tree_count,
                    tree.tree_q_ids, tree.tree_q_probs, tree.tree_q_top_k, d_extents, d_lengths,
                    d_anchors, d_lic_toks, d_lic_cnts, d_accepted, tree.winning_nodes,
                    tree.winning_leaf, configs, token_domain, physical_rows, M, hist_base,
                    hist_col_bytes);
            CUDA_CHECK(cudaGetLastError());
        }
        if (seq_run_exact) {
            auto* const partials = reinterpret_cast<unsigned long long*>(
                static_cast<unsigned char*>(workspace.data) + base_bytes);
            const std::int64_t units = static_cast<std::int64_t>(chunks) * M * batch;
            speculative_exact_max_kernel<LogitT>
                <<<sampling_resident_grid(speculative_exact_max_kernel<LogitT>, units),
                   kSamplerBlock, 0, stream>>>(
                    d_logits, nullptr, d_extents, configs, token_domain, physical_rows, draft_count,
                    batch, partials, partial_row_bytes, chunks, tree.tree_ids, tree.tree_parents);
            CUDA_CHECK(cudaGetLastError());
            speculative_tree_sequoia_untruncated_partial_kernel<LogitT>
                <<<sampling_resident_grid(
                       speculative_tree_sequoia_untruncated_partial_kernel<LogitT>, units),
                   kSamplerBlock, 0, stream>>>(
                    d_logits, tree.tree_ids, tree.tree_parents, tree.tree_depths, tree.tree_count,
                    tree.tree_q_ids, tree.tree_q_probs, tree.tree_q_top_k, d_extents, d_lengths,
                    configs, token_domain, physical_rows, draft_count, partials, partial_row_bytes,
                    chunks, batch);
            CUDA_CHECK(cudaGetLastError());
            speculative_tree_sequoia_walk_untruncated_kernel<LogitT>
                <<<batch_grid, kSamplerBlock, 0, stream>>>(
                    d_logits, tree.tree_ids, tree.tree_parents, tree.tree_depths, tree.tree_count,
                    tree.tree_q_ids, tree.tree_q_probs, tree.tree_q_top_k, d_extents, d_lengths,
                    d_anchors, d_lic_toks, d_lic_cnts, d_accepted, tree.winning_nodes,
                    tree.winning_leaf, configs, token_domain, physical_rows, M, partials,
                    partial_row_bytes, chunks);
            CUDA_CHECK(cudaGetLastError());
        }
        const bool need_local_untrunc = !seq_run_exact;
        const bool need_local_topk    = !seq_run_topk;
        const bool need_local_wide    = !seq_run_hist;
        speculative_tree_sequoia_walk_local_kernel<LogitT>
            <<<batch_grid, kSamplerBlock, 0, stream>>>(
                d_logits, tree.tree_ids, tree.tree_parents, tree.tree_depths, tree.tree_count,
                tree.tree_q_ids, tree.tree_q_probs, tree.tree_q_top_k, d_extents, d_lengths,
                d_anchors, d_lic_toks, d_lic_cnts, d_accepted, tree.winning_nodes,
                tree.winning_leaf, configs, token_domain, physical_rows, M, need_local_untrunc,
                need_local_topk, need_local_wide, /*handle_greedy=*/true);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    speculative_tree_greedy_node_kernel<LogitT><<<node_grid, kSamplerBlock, 0, stream>>>(
        d_logits, d_t_tokens, tree.tree_ids, tree.tree_parents, tree.tree_depths, tree.tree_count,
        d_extents, configs, token_domain, physical_rows, M, d_lic_toks);
    CUDA_CHECK(cudaGetLastError());

    if (tier == 3 && exact_split) {
        auto* const partials = reinterpret_cast<unsigned long long*>(
            static_cast<unsigned char*>(workspace.data) + base_bytes);
        const std::int64_t units = static_cast<std::int64_t>(chunks) * M * batch;
        speculative_exact_max_kernel<LogitT>
            <<<sampling_resident_grid(speculative_exact_max_kernel<LogitT>, units), kSamplerBlock, 0,
               stream>>>(d_logits, nullptr, d_extents, configs, token_domain, physical_rows,
                         draft_count, batch, partials, partial_row_bytes, chunks, tree.tree_ids,
                         tree.tree_parents);
        CUDA_CHECK(cudaGetLastError());
        speculative_coupled_partial_kernel<LogitT>
            <<<sampling_resident_grid(speculative_coupled_partial_kernel<LogitT>, units),
               kSamplerBlock, 0, stream>>>(
                d_logits, nullptr, d_extents, d_lengths, configs, token_domain, physical_rows,
                draft_count, batch, partials, partial_row_bytes, chunks,
                -std::numeric_limits<float>::infinity(), tree.tree_ids, tree.tree_parents,
                tree.tree_depths);
        CUDA_CHECK(cudaGetLastError());
        speculative_tree_coupled_finalize_nodes_kernel<<<node_grid, kSamplerBlock, 0, stream>>>(
            tree.tree_count, d_extents, configs, M, partials, partial_row_bytes, chunks,
            d_lic_toks);
        CUDA_CHECK(cudaGetLastError());
        launch_walk();
        return;
    }

    if (token_domain <= kSamplerTileItems || workspace.data == nullptr ||
        workspace.bytes < base_bytes) {
        speculative_tree_small_or_local_draw_kernel<LogitT>
            <<<node_grid, kSamplerBlock, 0, stream>>>(
                d_logits, tree.tree_ids, tree.tree_parents, tree.tree_depths, tree.tree_count,
                d_extents, d_lengths, configs, token_domain, physical_rows, M, true, true, true,
                d_lic_toks);
        CUDA_CHECK(cudaGetLastError());
        launch_walk();
        return;
    }

    if (exact_split) {
        auto* const partials = reinterpret_cast<unsigned long long*>(
            static_cast<unsigned char*>(workspace.data) + base_bytes);
        const std::int64_t units = static_cast<std::int64_t>(chunks) * M * batch;
        speculative_exact_max_kernel<LogitT>
            <<<sampling_resident_grid(speculative_exact_max_kernel<LogitT>, units), kSamplerBlock, 0,
               stream>>>(d_logits, nullptr, d_extents, configs, token_domain, physical_rows,
                         draft_count, batch, partials, partial_row_bytes, chunks, tree.tree_ids,
                         tree.tree_parents);
        CUDA_CHECK(cudaGetLastError());
        speculative_coupled_partial_kernel<LogitT>
            <<<sampling_resident_grid(speculative_coupled_partial_kernel<LogitT>, units),
               kSamplerBlock, 0, stream>>>(
                d_logits, nullptr, d_extents, d_lengths, configs, token_domain, physical_rows,
                draft_count, batch, partials, partial_row_bytes, chunks,
                -std::numeric_limits<float>::infinity(), tree.tree_ids, tree.tree_parents,
                tree.tree_depths);
        CUDA_CHECK(cudaGetLastError());
        speculative_tree_coupled_finalize_nodes_kernel<<<node_grid, kSamplerBlock, 0, stream>>>(
            tree.tree_count, d_extents, configs, M, partials, partial_row_bytes, chunks,
            d_lic_toks);
        CUDA_CHECK(cudaGetLastError());
    }

    if (use_hist_wide) {
        auto* const hist_base = static_cast<unsigned char*>(workspace.data) + base_bytes +
                                (split_mem_ok ? split_bytes : 0);
        const std::int64_t units     = static_cast<std::int64_t>(chunks) * M * batch;
        const std::int64_t col_units = static_cast<std::int64_t>(M) * batch;
        speculative_filtered_max_kernel<LogitT>
            <<<sampling_resident_grid(speculative_filtered_max_kernel<LogitT>, units), kSamplerBlock,
               0, stream>>>(d_logits, nullptr, d_extents, configs, token_domain, physical_rows,
                            draft_count, batch, hist_base, hist_col_bytes, chunks, tree.tree_ids,
                            tree.tree_parents);
        CUDA_CHECK(cudaGetLastError());
        speculative_filtered_hist_kernel<LogitT>
            <<<sampling_resident_grid(speculative_filtered_hist_kernel<LogitT>, units),
               kSamplerBlock, 0, stream>>>(
                d_logits, nullptr, d_extents, configs, token_domain, physical_rows, draft_count,
                batch, hist_base, hist_col_bytes, chunks, tree.tree_ids, tree.tree_parents);
        CUDA_CHECK(cudaGetLastError());
        speculative_filtered_cutoff_kernel
            <<<sampling_resident_grid(speculative_filtered_cutoff_kernel, col_units), kSamplerBlock,
               0, stream>>>(d_extents, configs, draft_count, batch, hist_base, hist_col_bytes,
                            chunks);
        CUDA_CHECK(cudaGetLastError());
        speculative_filtered_gather_kernel<LogitT>
            <<<sampling_resident_grid(speculative_filtered_gather_kernel<LogitT>, units),
               kSamplerBlock, 0, stream>>>(
                d_logits, nullptr, d_extents, configs, token_domain, physical_rows, draft_count,
                batch, hist_base, hist_col_bytes, chunks, tree.tree_ids, tree.tree_parents);
        CUDA_CHECK(cudaGetLastError());
        speculative_tree_filtered_draw_kernel<LogitT><<<node_grid, kSamplerBlock, 0, stream>>>(
            d_logits, tree.tree_ids, tree.tree_parents, tree.tree_depths, tree.tree_count,
            d_extents, d_lengths, configs, token_domain, physical_rows, M, hist_base,
            hist_col_bytes, d_lic_toks);
        CUDA_CHECK(cudaGetLastError());
    }

    if (layout.multiblock) {
        const std::int32_t spec_chunks  = div_up(token_domain, kSpecPartialTileItems);
        const std::int32_t spec_groups  = sampler_group_count(spec_chunks);
        const unsigned int partial_grid = sampling_resident_grid(
            speculative_sampling_partial_topk_kernel<LogitT>,
            static_cast<std::int64_t>(spec_chunks) * M * batch);
        speculative_sampling_partial_topk_kernel<LogitT><<<partial_grid, kSamplerBlock, 0, stream>>>(
            d_logits, nullptr, d_extents, configs, token_domain, physical_rows, M, draft_count,
            batch, scratch, layout.bytes, tree.tree_ids, tree.tree_parents);
        CUDA_CHECK(cudaGetLastError());
        const dim3 build_grid(static_cast<unsigned int>(spec_groups),
                              static_cast<unsigned int>(M), batch_grid);
        speculative_sampling_build_dist_kernel<<<build_grid, kSamplerGroupBlock, 0, stream>>>(
            d_extents, configs, token_domain, M, spec_chunks, spec_groups, scratch, layout.bytes);
        CUDA_CHECK(cudaGetLastError());
        speculative_tree_draw_topk_nodes_kernel<<<node_grid, 32U, 0, stream>>>(
            tree.tree_parents, tree.tree_depths, tree.tree_count, d_extents, d_lengths, configs,
            token_domain, M, scratch, layout.bytes, d_lic_toks);
        CUDA_CHECK(cudaGetLastError());
    }

    if (!exact_split || !use_hist_wide || !layout.multiblock) {
        speculative_tree_small_or_local_draw_kernel<LogitT>
            <<<node_grid, kSamplerBlock, 0, stream>>>(
                d_logits, tree.tree_ids, tree.tree_parents, tree.tree_depths, tree.tree_count,
                d_extents, d_lengths, configs, token_domain, physical_rows, M, !exact_split,
                !layout.multiblock, !use_hist_wide, d_lic_toks);
        CUDA_CHECK(cudaGetLastError());
    }

    launch_walk();
}

// One verification round for logits of element type LogitT (BF16 or FP32). The routes,
// their launch order and the workspace are the same for both; only the logit loads differ.
template <typename LogitT>
void speculative_accept_greedy_drafts_launch_typed(
    const Tensor& target_tokens, const Tensor& logits, const Tensor& drafts,
    const Tensor& current_extents, Tensor& lengths, Tensor& anchors, Tensor& licensed_tokens,
    Tensor& licensed_counts, Tensor& accepted, std::int32_t token_domain,
    const SamplingConfig* configs, DeviceSpan workspace, cudaStream_t stream,
    std::int32_t draft_count, bool split_routes, const Tensor* draft_dist_ids,
    const Tensor* draft_dist_probs, const Tensor* draft_chosen_prob) {
    const auto* d_ids    = draft_dist_ids ? static_cast<const std::int32_t*>(draft_dist_ids->data) : nullptr;
    const auto* d_probs  = draft_dist_probs ? static_cast<const float*>(draft_dist_probs->data) : nullptr;
    const auto* d_chosen = draft_chosen_prob ? static_cast<const float*>(draft_chosen_prob->data) : nullptr;
    const std::int32_t d_top_k = draft_dist_ids ? draft_dist_ids->ne[0] : 0;
    const std::int32_t physical_rows     = logits.ne[0];
    const std::int32_t cols              = draft_count + 1;
    const std::int32_t batch             = drafts.ne[1];
    const int tier                       = g_speculative_round_tier_hint;
    const auto launch_greedy_penalty_prepare = [&]() {
        speculative_prepare_greedy_penalty_targets_kernel<LogitT>
            <<<dim3(static_cast<unsigned int>(cols), static_cast<unsigned int>(batch)),
               kSamplerBlock, 0, stream>>>(
                static_cast<const LogitT*>(logits.data),
                static_cast<const std::int32_t*>(drafts.data),
                static_cast<const std::int32_t*>(current_extents.data),
                static_cast<std::int32_t*>(licensed_tokens.data), configs, token_domain,
                physical_rows, draft_count);
        CUDA_CHECK(cudaGetLastError());
    };
    if (tier == 1 && target_tokens.data != nullptr) {
        launch_greedy_penalty_prepare();
        constexpr int kGreedyBlock = 128;
        const int greedy_grid      = std::max(1, div_up(batch, kGreedyBlock));
        speculative_accept_greedy_only_kernel<<<greedy_grid, kGreedyBlock, 0, stream>>>(
            static_cast<const std::int32_t*>(target_tokens.data),
            static_cast<const std::int32_t*>(drafts.data),
            static_cast<const std::int32_t*>(current_extents.data),
            static_cast<std::int32_t*>(lengths.data),
            static_cast<std::int32_t*>(anchors.data),
            static_cast<std::int32_t*>(licensed_tokens.data),
            static_cast<std::int32_t*>(licensed_counts.data),
            static_cast<std::int32_t*>(accepted.data), draft_count, batch, configs,
            static_cast<const std::int32_t*>(licensed_tokens.data));
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const SamplingWorkspaceLayout layout =
        make_sampling_workspace_layout(token_domain, cols, /*include_sort_buffers=*/false);
    const SamplingWorkspace scratch = layout.bind(workspace);
    const SpeculativeSortRowLayout sort_layout =
        make_speculative_sort_row_layout(token_domain, cols);
    const std::size_t partial_row_bytes = speculative_split_partial_row_bytes(token_domain, cols);
    const std::size_t base_bytes = layout.bytes * static_cast<std::size_t>(batch);
    const std::size_t split_bytes = partial_row_bytes * static_cast<std::size_t>(batch);
    const bool split_mem_ok =
        partial_row_bytes != 0 && workspace.bytes >= base_bytes + split_bytes;
    const std::int32_t chunks = div_up(token_domain, kSamplerFullVocabChunkItems);
    const std::size_t hist_col_bytes = speculative_filtered_col_bytes(chunks);
    const std::size_t hist_total_bytes =
        hist_col_bytes * static_cast<std::size_t>(cols) * static_cast<std::size_t>(batch);
    const bool try_hist = (tier == 0) && (token_domain > kSamplerSortTile) &&
                          hist_col_bytes != 0 && speculative_hist_filter_enabled() &&
                          speculative_exact_split();
    const std::size_t split_plus_hist =
        base_bytes + (split_mem_ok ? split_bytes : 0) + hist_total_bytes;
    const bool use_hist_wide = try_hist && workspace.bytes >= split_plus_hist;
    // Untruncated rows in tier 3 (OpenAI default top_k==0, top_p>=1) and tier 0 (when split buffers fit)
    // ALWAYS run on the multi-CTA exact_split / coupled kernels rather than 1-CTA wide fallback.
    const bool exact_split =
        speculative_exact_split() && split_mem_ok &&
        (tier == 3 || (tier == 0 && (split_routes || use_hist_wide)));
    auto* const partials =
        exact_split ? reinterpret_cast<unsigned long long*>(
                          static_cast<unsigned char*>(workspace.data) + base_bytes)
                    : nullptr;
    const std::size_t sort_offset = base_bytes + (exact_split ? split_bytes : 0);
    auto* const hist_base =
        use_hist_wide ? (static_cast<unsigned char*>(workspace.data) + sort_offset) : nullptr;
    const bool need_sort = (tier == 0) && !use_hist_wide;
    const bool need_wide = (tier == 0 && !use_hist_wide) || (tier == 3 && !exact_split);
    if (use_hist_wide) {
        const std::int64_t units = static_cast<std::int64_t>(chunks) * cols * batch;
        const std::int64_t col_units = static_cast<std::int64_t>(cols) * batch;
        speculative_filtered_max_kernel<LogitT>
            <<<sampling_resident_grid(speculative_filtered_max_kernel<LogitT>, units),
               kSamplerBlock, 0, stream>>>(
                static_cast<const LogitT*>(logits.data),
                static_cast<const std::int32_t*>(drafts.data),
                static_cast<const std::int32_t*>(current_extents.data), configs, token_domain,
                physical_rows, draft_count, batch, hist_base, hist_col_bytes, chunks);
        CUDA_CHECK(cudaGetLastError());
        speculative_filtered_hist_kernel<LogitT>
            <<<sampling_resident_grid(speculative_filtered_hist_kernel<LogitT>, units),
               kSamplerBlock, 0, stream>>>(
                static_cast<const LogitT*>(logits.data),
                static_cast<const std::int32_t*>(drafts.data),
                static_cast<const std::int32_t*>(current_extents.data), configs, token_domain,
                physical_rows, draft_count, batch, hist_base, hist_col_bytes, chunks);
        CUDA_CHECK(cudaGetLastError());
        speculative_filtered_cutoff_kernel
            <<<sampling_resident_grid(speculative_filtered_cutoff_kernel, col_units),
               kSamplerBlock, 0, stream>>>(
                static_cast<const std::int32_t*>(current_extents.data), configs, draft_count, batch,
                hist_base, hist_col_bytes, chunks);
        CUDA_CHECK(cudaGetLastError());
        speculative_filtered_gather_kernel<LogitT>
            <<<sampling_resident_grid(speculative_filtered_gather_kernel<LogitT>, units),
               kSamplerBlock, 0, stream>>>(
                static_cast<const LogitT*>(logits.data),
                static_cast<const std::int32_t*>(drafts.data),
                static_cast<const std::int32_t*>(current_extents.data), configs, token_domain,
                physical_rows, draft_count, batch, hist_base, hist_col_bytes, chunks);
        CUDA_CHECK(cudaGetLastError());
        speculative_filtered_accept_kernel<LogitT><<<batch, kSamplerBlock, 0, stream>>>(
            static_cast<const LogitT*>(logits.data), static_cast<const std::int32_t*>(drafts.data),
            static_cast<const std::int32_t*>(current_extents.data),
            static_cast<std::int32_t*>(lengths.data), static_cast<std::int32_t*>(anchors.data),
            static_cast<std::int32_t*>(licensed_tokens.data),
            static_cast<std::int32_t*>(licensed_counts.data),
            static_cast<std::int32_t*>(accepted.data), configs, token_domain, physical_rows,
            draft_count, hist_base, hist_col_bytes, d_ids, d_probs, d_chosen, d_top_k);
        CUDA_CHECK(cudaGetLastError());
    } else if (need_sort && sort_layout.bytes != 0) {
        DeviceSpan sort_backing{
            static_cast<unsigned char*>(workspace.data) + sort_offset,
            workspace.bytes > sort_offset ? workspace.bytes - sort_offset : 0};
        SamplingWorkspace sort_scratch{};
        sort_layout.bind(sort_backing, sort_scratch);
        for (std::int32_t row_offset = 0; row_offset < batch;
             row_offset += kSpeculativeSortWindowRows) {
            const std::int32_t chunk = std::min(batch - row_offset, kSpeculativeSortWindowRows);
            const auto* chunk_logits_ptr =
                static_cast<const LogitT*>(logits.data) +
                static_cast<std::size_t>(row_offset) * cols * physical_rows;
            const Tensor chunk_logits(const_cast<LogitT*>(chunk_logits_ptr), logits.dtype,
                                      {physical_rows, cols, chunk});
            const auto* chunk_drafts = static_cast<const int32_t*>(drafts.data) +
                                       static_cast<std::int64_t>(row_offset) * draft_count;
            const auto* chunk_extents =
                static_cast<const int32_t*>(current_extents.data) + row_offset;
            const auto* sorted = sampling_sort_launch(
                chunk_logits, token_domain, configs + row_offset, chunk_drafts, chunk_extents,
                cols, chunk, sort_scratch, sort_layout.bytes, stream);
            speculative_accept_wide_kernel<LogitT><<<chunk, kSamplerBlock, 0, stream>>>(
                static_cast<const LogitT*>(logits.data), static_cast<const int32_t*>(drafts.data),
                static_cast<const int32_t*>(current_extents.data), static_cast<int32_t*>(lengths.data),
                static_cast<int32_t*>(anchors.data), static_cast<int32_t*>(licensed_tokens.data),
                static_cast<int32_t*>(licensed_counts.data), static_cast<int32_t*>(accepted.data),
                configs, token_domain, physical_rows, draft_count, sorted, sort_layout.bytes,
                exact_split ? 1 : 0, d_ids, d_probs, d_chosen, d_top_k, row_offset);
            CUDA_CHECK(cudaGetLastError());
        }
    } else if (need_wide) {
        speculative_accept_wide_kernel<LogitT><<<batch, kSamplerBlock, 0, stream>>>(
            static_cast<const LogitT*>(logits.data), static_cast<const std::int32_t*>(drafts.data),
            static_cast<const std::int32_t*>(current_extents.data), static_cast<int32_t*>(lengths.data),
            static_cast<int32_t*>(anchors.data), static_cast<int32_t*>(licensed_tokens.data),
            static_cast<int32_t*>(licensed_counts.data), static_cast<int32_t*>(accepted.data), configs,
            token_domain, physical_rows, draft_count, nullptr, 0, exact_split ? 1 : 0,
            d_ids, d_probs, d_chosen, d_top_k);
        CUDA_CHECK(cudaGetLastError());
    }
    if (exact_split) {
        const std::int64_t units  = static_cast<std::int64_t>(chunks) * cols * batch;
        speculative_exact_max_kernel<LogitT>
            <<<sampling_resident_grid(speculative_exact_max_kernel<LogitT>, units), kSamplerBlock, 0, stream>>>(
                static_cast<const LogitT*>(logits.data), static_cast<const std::int32_t*>(drafts.data),
                static_cast<const std::int32_t*>(current_extents.data), configs, token_domain, physical_rows,
                draft_count, batch, partials, partial_row_bytes, chunks);
        CUDA_CHECK(cudaGetLastError());
        speculative_exact_partial_kernel<LogitT>
            <<<sampling_resident_grid(speculative_exact_partial_kernel<LogitT>, units), kSamplerBlock, 0, stream>>>(
                static_cast<const LogitT*>(logits.data), static_cast<const std::int32_t*>(drafts.data),
                static_cast<const std::int32_t*>(current_extents.data),
                static_cast<const std::int32_t*>(lengths.data), configs, token_domain, physical_rows, draft_count,
                batch, partials, partial_row_bytes, chunks, d_ids, d_chosen, d_top_k);
        CUDA_CHECK(cudaGetLastError());
        // Coupled rows (cfg.speculative_coupled): the ordinary sampler's draw per column, greedy accept.
        speculative_coupled_partial_kernel<LogitT>
            <<<sampling_resident_grid(speculative_coupled_partial_kernel<LogitT>, units), kSamplerBlock, 0, stream>>>(
                static_cast<const LogitT*>(logits.data), static_cast<const std::int32_t*>(drafts.data),
                static_cast<const std::int32_t*>(current_extents.data),
                static_cast<const std::int32_t*>(lengths.data), configs, token_domain, physical_rows, draft_count,
                batch, partials, partial_row_bytes, chunks, -std::numeric_limits<float>::infinity());
        CUDA_CHECK(cudaGetLastError());
        speculative_coupled_finalize_kernel<LogitT><<<batch, kSamplerBlock, 0, stream>>>(
            static_cast<const std::int32_t*>(drafts.data), static_cast<const std::int32_t*>(current_extents.data),
            static_cast<std::int32_t*>(lengths.data), static_cast<std::int32_t*>(anchors.data),
            static_cast<std::int32_t*>(licensed_tokens.data), static_cast<std::int32_t*>(licensed_counts.data),
            static_cast<std::int32_t*>(accepted.data), configs, token_domain, draft_count,
            partials, partial_row_bytes, chunks);
        CUDA_CHECK(cudaGetLastError());
        speculative_exact_finalize_kernel<LogitT><<<batch, kSamplerBlock, 0, stream>>>(
            static_cast<const LogitT*>(logits.data), static_cast<const std::int32_t*>(drafts.data),
            static_cast<const std::int32_t*>(current_extents.data), static_cast<std::int32_t*>(lengths.data),
            static_cast<std::int32_t*>(anchors.data), static_cast<std::int32_t*>(licensed_tokens.data),
            static_cast<std::int32_t*>(licensed_counts.data), static_cast<std::int32_t*>(accepted.data), configs,
            token_domain, physical_rows, draft_count, partials, partial_row_bytes, chunks,
            d_ids, d_probs, d_chosen, d_top_k);
        CUDA_CHECK(cudaGetLastError());
    }
    if (tier == 3 && target_tokens.data != nullptr) {
        launch_greedy_penalty_prepare();
        constexpr int kGreedyBlock = 128;
        const int greedy_grid      = std::max(1, div_up(batch, kGreedyBlock));
        speculative_accept_greedy_only_kernel<<<greedy_grid, kGreedyBlock, 0, stream>>>(
            static_cast<const std::int32_t*>(target_tokens.data),
            static_cast<const std::int32_t*>(drafts.data),
            static_cast<const std::int32_t*>(current_extents.data),
            static_cast<std::int32_t*>(lengths.data),
            static_cast<std::int32_t*>(anchors.data),
            static_cast<std::int32_t*>(licensed_tokens.data),
            static_cast<std::int32_t*>(licensed_counts.data),
            static_cast<std::int32_t*>(accepted.data), draft_count, batch, configs,
            static_cast<const std::int32_t*>(licensed_tokens.data));
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (!layout.multiblock) {
        launch_greedy_penalty_prepare();
        speculative_accept_greedy_drafts_kernel<LogitT><<<batch, kSamplerBlock, 0, stream>>>(
            static_cast<const std::int32_t*>(target_tokens.data),
            static_cast<const LogitT*>(logits.data),
            static_cast<const std::int32_t*>(drafts.data),
            static_cast<const std::int32_t*>(current_extents.data),
            static_cast<std::int32_t*>(lengths.data), static_cast<std::int32_t*>(anchors.data),
            static_cast<std::int32_t*>(licensed_tokens.data),
            static_cast<std::int32_t*>(licensed_counts.data),
            static_cast<std::int32_t*>(accepted.data), configs, token_domain, physical_rows,
            draft_count, d_ids, d_probs, d_chosen, d_top_k,
            static_cast<const std::int32_t*>(licensed_tokens.data));
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const std::int32_t spec_chunks = div_up(token_domain, kSpecPartialTileItems);
    const std::int32_t spec_groups = sampler_group_count(spec_chunks);
    const unsigned int partial_grid = sampling_resident_grid(
        speculative_sampling_partial_topk_kernel<LogitT>,
        static_cast<std::int64_t>(spec_chunks) * cols * batch);
    speculative_sampling_partial_topk_kernel<LogitT><<<partial_grid, kSamplerBlock, 0, stream>>>(
        static_cast<const LogitT*>(logits.data),
        static_cast<const std::int32_t*>(drafts.data),
        static_cast<const std::int32_t*>(current_extents.data), configs, token_domain,
        physical_rows, cols, draft_count, batch, scratch, layout.bytes);
    CUDA_CHECK(cudaGetLastError());
    const dim3 build_grid(static_cast<unsigned int>(spec_groups),
                          static_cast<unsigned int>(cols),
                          static_cast<unsigned int>(batch));
    speculative_sampling_build_dist_kernel<<<build_grid, kSamplerGroupBlock, 0, stream>>>(
        static_cast<const std::int32_t*>(current_extents.data), configs, token_domain, cols,
        spec_chunks, spec_groups, scratch, layout.bytes);
    CUDA_CHECK(cudaGetLastError());
    launch_greedy_penalty_prepare();
    if (spec_warp_accept_enabled()) {
        const int accept_warps = std::max(1, std::min<int>(cols, 16));
        speculative_sampling_accept_topk_warp_kernel<<<
            static_cast<unsigned int>(batch), static_cast<unsigned int>(accept_warps * 32), 0,
            stream>>>(
            static_cast<const std::int32_t*>(target_tokens.data),
            static_cast<const std::int32_t*>(drafts.data),
            static_cast<const std::int32_t*>(current_extents.data),
            static_cast<std::int32_t*>(lengths.data), static_cast<std::int32_t*>(anchors.data),
            static_cast<std::int32_t*>(licensed_tokens.data),
            static_cast<std::int32_t*>(licensed_counts.data),
            static_cast<std::int32_t*>(accepted.data), configs, token_domain, cols, scratch,
            layout.bytes, d_ids, d_probs, d_chosen, d_top_k,
            static_cast<const std::int32_t*>(licensed_tokens.data));
    } else {
        speculative_sampling_accept_topk_kernel<<<static_cast<unsigned int>(batch), 32, 0, stream>>>(
            static_cast<const std::int32_t*>(target_tokens.data),
            static_cast<const std::int32_t*>(drafts.data),
            static_cast<const std::int32_t*>(current_extents.data),
            static_cast<std::int32_t*>(lengths.data), static_cast<std::int32_t*>(anchors.data),
            static_cast<std::int32_t*>(licensed_tokens.data),
            static_cast<std::int32_t*>(licensed_counts.data),
            static_cast<std::int32_t*>(accepted.data), configs, token_domain, cols, scratch,
            layout.bytes, d_ids, d_probs, d_chosen, d_top_k,
            static_cast<const std::int32_t*>(licensed_tokens.data));
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void speculative_round_set_tier_hint(int tier) noexcept {
    g_speculative_round_tier_hint = tier;
}

int speculative_round_get_tier_hint() noexcept {
    return g_speculative_round_tier_hint;
}

void speculative_accept_greedy_drafts_launch(const Tensor& target_tokens, const Tensor& logits,
                                             const Tensor& drafts, const Tensor& current_extents,
                                             Tensor& lengths, Tensor& anchors,
                                             Tensor& licensed_tokens, Tensor& licensed_counts,
                                             Tensor& accepted, std::int32_t token_domain,
                                             const SamplingConfig* configs, DeviceSpan workspace,
                                             cudaStream_t stream, std::int32_t draft_count, bool split_routes,
                                             const Tensor* draft_dist_ids,
                                             const Tensor* draft_dist_probs,
                                             const Tensor* draft_chosen_prob) {
    if (g_speculative_tree_tls.active && drafts.ne[1] >= 1 &&
        g_speculative_tree_tls.spec.max_nodes == draft_count + 1) {
        speculative_accept_tree_drafts_launch(
            g_speculative_tree_tls.spec, target_tokens, logits, current_extents, lengths, anchors,
            licensed_tokens, licensed_counts, accepted, token_domain, configs, workspace, stream);
        return;
    }
    if (logits.dtype == DType::FP32) {
        speculative_accept_greedy_drafts_launch_typed<float>(
            target_tokens, logits, drafts, current_extents, lengths, anchors, licensed_tokens,
            licensed_counts, accepted, token_domain, configs, workspace, stream, draft_count, split_routes,
            draft_dist_ids, draft_dist_probs, draft_chosen_prob);
    } else {
        speculative_accept_greedy_drafts_launch_typed<__nv_bfloat16>(
            target_tokens, logits, drafts, current_extents, lengths, anchors, licensed_tokens,
            licensed_counts, accepted, token_domain, configs, workspace, stream, draft_count, split_routes,
            draft_dist_ids, draft_dist_probs, draft_chosen_prob);
    }
}

void speculative_select_accepted_hidden_launch(const Tensor& hidden, const Tensor& selectors,
                                               Tensor& out, cudaStream_t stream) {
    constexpr int kBlock = 256;
    const int rows       = hidden.ne[0];
    const int batch      = hidden.ne[2];
    const std::int32_t* sel_ptr = static_cast<const std::int32_t*>(selectors.data);
    if (g_speculative_tree_tls.active && batch >= 1 &&
        hidden.data == g_speculative_tree_tls.expected_hidden &&
        selectors.data == g_speculative_tree_tls.expected_selectors &&
        g_speculative_tree_tls.spec.winning_leaf != nullptr) {
        sel_ptr = g_speculative_tree_tls.spec.winning_leaf;
    }
    const dim3 grid(static_cast<unsigned int>(std::max(1, div_up(rows, kBlock))),
                    static_cast<unsigned int>(batch));
    speculative_select_accepted_hidden_kernel<<<grid, kBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(hidden.data), sel_ptr,
        static_cast<__nv_bfloat16*>(out.data), rows, hidden.ne[1]);
    CUDA_CHECK(cudaGetLastError());
}

void proposal_remap_token_ids_launch(Tensor& proposal_tokens, const std::int32_t* id_map,
                                     std::int32_t n, cudaStream_t stream) {
    constexpr int kBlock = 256;
    const int count      = proposal_tokens.ne[0];
    const int grid       = std::max(1, div_up(count, kBlock));
    proposal_remap_token_ids_kernel<<<grid, kBlock, 0, stream>>>(
        static_cast<std::int32_t*>(proposal_tokens.data), count, id_map, n);
    CUDA_CHECK(cudaGetLastError());
}

void speculative_prepare_tree_positions_launch(const Tensor& tree_depths,
                                               const Tensor& base_positions,
                                               Tensor& cache_positions, Tensor& rope_positions,
                                               cudaStream_t stream,
                                               const Tensor* base_rope_positions,
                                               Tensor* compact_rope_positions,
                                               const Tensor* tree_count,
                                               Tensor* dflash_rope_positions) {
    const int M            = cache_positions.ne[0];
    const int batch        = base_positions.ne[0];
    const int depth_stride = (tree_depths.ne[1] > 1) ? tree_depths.ne[0] : 0;
    const int tc_stride    = (tree_count != nullptr && tree_count->ne[0] > 1) ? 1 : 0;
    speculative_prepare_tree_positions_kernel<<<static_cast<unsigned int>(batch), 32, 0, stream>>>(
        static_cast<const std::int8_t*>(tree_depths.data),
        static_cast<const std::int32_t*>(base_positions.data),
        base_rope_positions != nullptr ? static_cast<const std::int32_t*>(base_rope_positions->data)
                                       : nullptr,
        static_cast<std::int32_t*>(cache_positions.data),
        static_cast<std::int32_t*>(rope_positions.data),
        compact_rope_positions != nullptr
            ? static_cast<std::int32_t*>(compact_rope_positions->data)
            : nullptr,
        M,
        tree_count != nullptr ? static_cast<const std::int32_t*>(tree_count->data) : nullptr,
        dflash_rope_positions != nullptr ? static_cast<std::int32_t*>(dflash_rope_positions->data)
                                         : nullptr,
        depth_stride, tc_stride);
    CUDA_CHECK(cudaGetLastError());
}

void speculative_accept_tree_drafts_launch(const SpeculativeTreeSpec& tree,
                                           const Tensor& target_tokens, const Tensor& logits,
                                           const Tensor& current_extents, Tensor& lengths,
                                           Tensor& anchors, Tensor& licensed_tokens,
                                           Tensor& licensed_counts, Tensor& accepted,
                                           std::int32_t token_domain, const SamplingConfig* configs,
                                           DeviceSpan workspace, cudaStream_t stream) {
    if (logits.dtype == DType::FP32) {
        speculative_accept_tree_drafts_launch_typed<float>(
            tree, target_tokens, logits, current_extents, lengths, anchors, licensed_tokens,
            licensed_counts, accepted, token_domain, configs, workspace, stream);
    } else {
        speculative_accept_tree_drafts_launch_typed<__nv_bfloat16>(
            tree, target_tokens, logits, current_extents, lengths, anchors, licensed_tokens,
            licensed_counts, accepted, token_domain, configs, workspace, stream);
    }
}

namespace {

void speculative_compact_tree_state_launch_impl(
    const std::int32_t* winning_nodes, const std::int32_t* accepted_drafts,
    const std::int32_t* base_positions, const std::int32_t* kv_table_row,
    const SpeculativeTreeKvLayerCompaction* kv_layers, std::int32_t num_kv_layers,
    const SpeculativeTreeGdnCompaction* gdn, const SpeculativeTreeDFlashFeatureCompaction* dflash,
    const SpeculativeTreeQsaRawKeysCompaction* qsa, const std::int32_t* src_licensed_tokens,
    std::int32_t* dst_licensed_tokens, std::int32_t dst_licensed_width, cudaStream_t stream,
    std::int32_t batch_size, std::int32_t max_nodes) {
    const unsigned int batch_u = static_cast<unsigned int>(batch_size);
    if (kv_layers != nullptr && num_kv_layers > 0) {
        for (std::int32_t off = 0; off < num_kv_layers; off += kSpeculativeTreeMaxCompactLayers) {
            const std::int32_t chunk =
                std::min(kSpeculativeTreeMaxCompactLayers, num_kv_layers - off);
            SpeculativeTreeKvPack pack{};
            pack.count             = chunk;
            std::int32_t max_heads = 1;
            for (std::int32_t i = 0; i < chunk; ++i) {
                pack.layers[i] = kv_layers[off + i];
                max_heads      = std::max(max_heads, pack.layers[i].kv_heads);
            }
            const dim3 grid(static_cast<unsigned int>(chunk),
                            static_cast<unsigned int>(max_heads), batch_u);
            speculative_compact_kv_layers_kernel<<<grid, 128, 0, stream>>>(
                winning_nodes, accepted_drafts, base_positions, kv_table_row, pack, max_nodes);
            CUDA_CHECK(cudaGetLastError());
        }
    }
    if (gdn != nullptr && gdn->layers > 0) {
        const dim3 grid(static_cast<unsigned int>(gdn->layers), 5U, batch_u);
        speculative_compact_gdn_records_kernel<<<grid, 256, 0, stream>>>(
            winning_nodes, accepted_drafts, *gdn, max_nodes);
        CUDA_CHECK(cudaGetLastError());
    }
    const bool need_dflash =
        dflash != nullptr && dflash->src_features != nullptr && dflash->dst_features != nullptr;
    const bool need_qsa = qsa != nullptr && qsa->raw_keys != nullptr && qsa->num_layers > 0;
    const bool need_tok =
        src_licensed_tokens != nullptr && dst_licensed_tokens != nullptr && dst_licensed_width > 0;
    if (need_dflash || need_qsa || need_tok) {
        const int blocks = 2 + (need_qsa ? qsa->num_layers : 0);
        const dim3 grid(static_cast<unsigned int>(blocks), batch_u, 1U);
        speculative_compact_dflash_and_extras_kernel<<<grid, 256, 0, stream>>>(
            winning_nodes, accepted_drafts,
            need_dflash ? *dflash : SpeculativeTreeDFlashFeatureCompaction{},
            need_qsa ? *qsa : SpeculativeTreeQsaRawKeysCompaction{}, src_licensed_tokens,
            dst_licensed_tokens, dst_licensed_width, max_nodes);
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace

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
                                           cudaStream_t stream) {
    const std::int32_t max_nodes =
        (dflash != nullptr && dflash->src_width > 0)
            ? dflash->src_width
            : ((qsa != nullptr && qsa->width > 0)
                   ? qsa->width
                   : ((gdn != nullptr && gdn->src_width > 0) ? gdn->src_width
                                                            : kSpeculativeTreeMaxNodes));
    speculative_compact_tree_state_launch_impl(
        winning_nodes, accepted_drafts, base_positions, kv_table_row, kv_layers, num_kv_layers,
        gdn, dflash, qsa, src_licensed_tokens, dst_licensed_tokens, dst_licensed_width, stream, 1,
        max_nodes);
}

} // namespace sinfer::ops::detail

namespace sinfer::ops {

ScopedSpeculativeTreeContext::ScopedSpeculativeTreeContext(const SpeculativeTreeSpec* spec,
                                                           const void* expected_hidden,
                                                           const void* expected_selectors) noexcept {
    active_                    = detail::g_speculative_tree_tls.active;
    prev_spec_                 = detail::g_speculative_tree_tls.spec;
    prev_hidden_               = detail::g_speculative_tree_tls.expected_hidden;
    prev_selectors_            = detail::g_speculative_tree_tls.expected_selectors;
    if (spec != nullptr && spec->max_nodes > 0 && spec->max_nodes <= kSpeculativeTreeMaxNodes &&
        spec->tree_ids != nullptr && spec->tree_parents != nullptr &&
        spec->winning_nodes != nullptr && spec->winning_leaf != nullptr) {
        detail::g_speculative_tree_tls.active             = true;
        detail::g_speculative_tree_tls.spec               = *spec;
        detail::g_speculative_tree_tls.expected_hidden    = expected_hidden;
        detail::g_speculative_tree_tls.expected_selectors = expected_selectors;
    } else {
        detail::g_speculative_tree_tls.active = false;
    }
}

ScopedSpeculativeTreeContext::~ScopedSpeculativeTreeContext() {
    detail::g_speculative_tree_tls.active             = active_;
    detail::g_speculative_tree_tls.spec               = prev_spec_;
    detail::g_speculative_tree_tls.expected_hidden    = prev_hidden_;
    detail::g_speculative_tree_tls.expected_selectors = prev_selectors_;
}

void speculative_prepare_tree_positions(const Tensor& tree_depths, const Tensor& base_positions,
                                        Tensor& cache_positions, Tensor& rope_positions,
                                        cudaStream_t stream, const Tensor* base_rope_positions,
                                        Tensor* compact_rope_positions,
                                        const Tensor* tree_count,
                                        Tensor* dflash_rope_positions) {
    if (tree_depths.dtype != DType::I8 || !tree_depths.is_contiguous() || tree_depths.data == nullptr ||
        base_positions.dtype != DType::I32 || !base_positions.is_contiguous() ||
        base_positions.data == nullptr || cache_positions.dtype != DType::I32 ||
        !cache_positions.is_contiguous() || cache_positions.data == nullptr ||
        rope_positions.dtype != DType::I32 || !rope_positions.is_contiguous() ||
        rope_positions.data == nullptr) {
        throw std::invalid_argument("speculative_prepare_tree_positions: invalid tensor inputs");
    }
    const std::int32_t M     = cache_positions.ne[0];
    const std::int32_t batch = base_positions.ne[0];
    if (batch < 1 || M <= 0 || M > kSpeculativeTreeMaxNodes || cache_positions.ne[1] != batch ||
        rope_positions.ne[0] != M || rope_positions.ne[1] != batch || tree_depths.ne[0] < M ||
        (tree_depths.ne[1] != 1 && tree_depths.ne[1] != batch)) {
        throw std::invalid_argument("speculative_prepare_tree_positions: invalid tree width");
    }
    if (base_rope_positions != nullptr &&
        (base_rope_positions->dtype != DType::I32 || !base_rope_positions->is_contiguous() ||
         base_rope_positions->data == nullptr || base_rope_positions->ne[0] < batch)) {
        throw std::invalid_argument("speculative_prepare_tree_positions: invalid base_rope_positions");
    }
    if (compact_rope_positions != nullptr &&
        (compact_rope_positions->dtype != DType::I32 || !compact_rope_positions->is_contiguous() ||
         compact_rope_positions->data == nullptr || compact_rope_positions->ne[0] != M ||
         compact_rope_positions->ne[1] != batch)) {
        throw std::invalid_argument("speculative_prepare_tree_positions: invalid compact_rope_positions");
    }
    if (tree_count != nullptr &&
        (tree_count->dtype != DType::I32 || !tree_count->is_contiguous() ||
         tree_count->data == nullptr || (tree_count->ne[0] != 1 && tree_count->ne[0] < batch))) {
        throw std::invalid_argument("speculative_prepare_tree_positions: invalid tree_count");
    }
    if (dflash_rope_positions != nullptr &&
        (dflash_rope_positions->dtype != DType::I32 || !dflash_rope_positions->is_contiguous() ||
         dflash_rope_positions->data == nullptr || dflash_rope_positions->ne[0] != M ||
         dflash_rope_positions->ne[1] != batch)) {
        throw std::invalid_argument("speculative_prepare_tree_positions: invalid dflash_rope_positions");
    }
    detail::speculative_prepare_tree_positions_launch(
        tree_depths, base_positions, cache_positions, rope_positions, stream, base_rope_positions,
        compact_rope_positions, tree_count, dflash_rope_positions);
}

void speculative_accept_tree_drafts(const SpeculativeTreeSpec& tree, const Tensor& target_tokens,
                                    const Tensor& logits, const Tensor& current_extents,
                                    Tensor& lengths, Tensor& anchors, Tensor& licensed_tokens,
                                    Tensor& licensed_counts, Tensor& accepted,
                                    std::int32_t token_domain, const SamplingConfig* configs,
                                    WorkspaceArena& workspace, cudaStream_t stream) {
    if (tree.max_nodes < 1 || tree.max_nodes > kSpeculativeTreeMaxNodes ||
        tree.tree_ids == nullptr || tree.tree_parents == nullptr ||
        tree.winning_nodes == nullptr || tree.winning_leaf == nullptr) {
        throw std::invalid_argument("speculative_accept_tree_drafts: invalid SpeculativeTreeSpec");
    }
    const std::int32_t M     = tree.max_nodes;
    const std::int32_t batch = logits.ne[2];
    if ((logits.dtype != DType::BF16 && logits.dtype != DType::FP32) || !logits.is_contiguous() ||
        logits.data == nullptr || logits.ne[1] != M || batch < 1 ||
        token_domain <= 0 || token_domain > logits.ne[0] || configs == nullptr) {
        throw std::invalid_argument("speculative_accept_tree_drafts: invalid logits or config");
    }
    if (target_tokens.dtype != DType::I32 || target_tokens.ne[0] != M ||
        target_tokens.ne[1] != batch || licensed_tokens.dtype != DType::I32 ||
        licensed_tokens.ne[0] != M || licensed_tokens.ne[1] != batch ||
        current_extents.dtype != DType::I32 || current_extents.ne[0] != batch ||
        lengths.dtype != DType::I32 || lengths.ne[0] != batch ||
        anchors.dtype != DType::I32 || anchors.ne[0] != batch ||
        licensed_counts.dtype != DType::I32 || licensed_counts.ne[0] != batch ||
        accepted.dtype != DType::I32 || accepted.ne[0] != batch) {
        throw std::invalid_argument("speculative_accept_tree_drafts: invalid I32 state tensors");
    }
    auto scratch_scope = workspace.scope();
    const std::size_t bytes = speculative_accept_greedy_drafts_workspace_capacity_bytes(
        token_domain, M - 1, M - 1, batch, batch, /*split_routes=*/true);
    const DeviceSpan scratch = bytes == 0 ? DeviceSpan{} : workspace.alloc_bytes(bytes);
    detail::speculative_accept_tree_drafts_launch(
        tree, target_tokens, logits, current_extents, lengths, anchors, licensed_tokens,
        licensed_counts, accepted, token_domain, configs, scratch, stream);
}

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
                                    std::int32_t batch_size,
                                    std::int32_t max_nodes) {
    if (winning_nodes == nullptr || accepted_drafts == nullptr) {
        throw std::invalid_argument(
            "speculative_compact_tree_state: winning_nodes and accepted_drafts are required");
    }
    if (batch_size < 1) {
        throw std::invalid_argument("speculative_compact_tree_state: batch_size must be >= 1");
    }
    if (kv_layers != nullptr && num_kv_layers > 0 && base_positions == nullptr) {
        throw std::invalid_argument(
            "speculative_compact_tree_state: base_positions required for KV compaction");
    }
    std::int32_t resolved_max_nodes = max_nodes;
    if (resolved_max_nodes <= 0) {
        if (dflash != nullptr && dflash->src_width > 0) {
            resolved_max_nodes = dflash->src_width;
        } else if (qsa != nullptr && qsa->width > 0) {
            resolved_max_nodes = qsa->width;
        } else if (gdn != nullptr && gdn->src_width > 0) {
            resolved_max_nodes = gdn->src_width;
        } else if (batch_size == 1) {
            resolved_max_nodes = kSpeculativeTreeMaxNodes;
        } else {
            throw std::invalid_argument(
                "speculative_compact_tree_state: max_nodes is required when batch_size > 1");
        }
    }
    detail::speculative_compact_tree_state_launch_impl(
        winning_nodes, accepted_drafts, base_positions, kv_table_row, kv_layers, num_kv_layers,
        gdn, dflash, qsa, src_licensed_tokens, dst_licensed_tokens, dst_licensed_width, stream,
        batch_size, resolved_max_nodes);
}

} // namespace sinfer::ops
