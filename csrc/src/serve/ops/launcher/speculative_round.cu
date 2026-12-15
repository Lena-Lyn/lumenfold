// Implements: include/sinfer/ops/speculative_round.h
// Match: validated speculative state and BF16 or FP32 verification logits.
// Algorithm assumptions: the shared sampling layout selects either one block
// or a two-launch partial/group pipeline without host reads of device config.
#include "ops/launcher/speculative_round.h"

#include "ops/common/math.h"
#include "ops/kernel/speculative_round.cuh"
#include "core/device.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>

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
    const dim3 grid(static_cast<unsigned int>(std::max(1, div_up(rows, kBlock))),
                    static_cast<unsigned int>(batch));
    speculative_select_accepted_hidden_kernel<<<grid, kBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(hidden.data),
        static_cast<const std::int32_t*>(selectors.data), static_cast<__nv_bfloat16*>(out.data),
        rows, hidden.ne[1]);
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

} // namespace sinfer::ops::detail
