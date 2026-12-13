#include "api/ops/speculative_round.h"
#include "ops/launcher/speculative_round.h"
#include "ops/common/sampling_workspace.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace sinfer::ops {
namespace {

void require_contiguous_nonnull(const Tensor& t, const char* op, const char* name) {
    if (!t.is_contiguous()) {
        throw std::invalid_argument(std::string(op) + ": " + name + " must be contiguous");
    }
    if (t.data == nullptr) {
        throw std::invalid_argument(std::string(op) + ": " + name + " data must be non-null");
    }
}

void require_dtype(const Tensor& t, DType dtype, const char* op, const char* name) {
    if (t.dtype != dtype) {
        throw std::invalid_argument(std::string(op) + ": invalid dtype for " + name);
    }
    require_contiguous_nonnull(t, op, name);
}

void require_scalar(const Tensor& t, DType dtype, const char* op, const char* name) {
    require_dtype(t, dtype, op, name);
    if (t.ne[0] != 1 || t.ne[1] != 1 || t.ne[2] != 1 || t.ne[3] != 1) {
        throw std::invalid_argument(std::string(op) + ": invalid scalar shape for " + name);
    }
}

void require_vector(const Tensor& t, DType dtype, std::int32_t n, const char* op,
                    const char* name) {
    require_dtype(t, dtype, op, name);
    if (n <= 0 || t.ne[0] != n || t.ne[1] != 1 || t.ne[2] != 1 || t.ne[3] != 1) {
        throw std::invalid_argument(std::string(op) + ": invalid vector shape for " + name);
    }
}

void require_matrix(const Tensor& t, DType dtype, std::int32_t rows, std::int32_t cols,
                    const char* op, const char* name) {
    require_dtype(t, dtype, op, name);
    if (rows <= 0 || cols <= 0 || t.ne[0] != rows || t.ne[1] != cols || t.ne[2] != 1 ||
        t.ne[3] != 1) {
        throw std::invalid_argument(std::string(op) + ": invalid matrix shape for " + name);
    }
}

} // namespace

inline constexpr std::int32_t kSpeculativeAcceptBatchChunk = 32;

std::size_t speculative_accept_greedy_drafts_workspace_capacity_bytes(std::int32_t token_domain,
                                                                      std::int32_t min_drafts,
                                                                      std::int32_t max_drafts,
                                                                      std::int32_t min_batch,
                                                                      std::int32_t max_batch,
                                                                      bool split_routes) {
    if (token_domain <= 0 || min_drafts < 0 || max_drafts < min_drafts || min_batch <= 0 ||
        max_batch < min_batch || max_drafts == std::numeric_limits<std::int32_t>::max()) {
        throw std::invalid_argument("speculative accept workspace: invalid draft interval");
    }
    const std::int32_t effective_batch =
        token_domain > kSamplerSortTile ? std::min(max_batch, kSpeculativeAcceptBatchChunk)
                                        : max_batch;
    const std::int32_t min_cols = min_drafts + 1;
    const std::int32_t max_cols = max_drafts + 1;
    auto per_row_bytes = [&](std::int32_t cols) -> std::size_t {
        std::size_t b =
            make_sampling_workspace_layout(token_domain, cols, /*include_sort_buffers=*/false).bytes;
        if (split_routes) { b += speculative_split_partial_row_bytes(token_domain, cols); }
        return b;
    };
    auto sort_row_bytes = [&](std::int32_t cols) -> std::size_t {
        return make_speculative_sort_row_layout(token_domain, cols).bytes;
    };
    std::size_t row_bytes  = 0;
    std::size_t sort_bytes = 0;
    if (token_domain <= kSamplerTileItems) {
        row_bytes = 0;
    } else if (token_domain <= kSamplerSortTile) {
        if (min_cols <= kSamplerMaxColumns) {
            row_bytes = per_row_bytes(std::min(max_cols, kSamplerMaxColumns));
        }
    } else {
        row_bytes  = per_row_bytes(max_cols);
        sort_bytes = sort_row_bytes(max_cols);
        if (min_cols <= kSamplerMaxColumns && max_cols > kSamplerMaxColumns) {
            row_bytes  = std::max(row_bytes, per_row_bytes(kSamplerMaxColumns));
            sort_bytes = std::max(sort_bytes, sort_row_bytes(kSamplerMaxColumns));
        }
    }
    if (row_bytes != 0 && static_cast<std::size_t>(effective_batch) >
                              std::numeric_limits<std::size_t>::max() / row_bytes) {
        throw std::overflow_error("speculative accept workspace capacity overflows size_t");
    }
    const std::size_t rows_total = row_bytes * static_cast<std::size_t>(effective_batch);
    const std::size_t sort_window =
        static_cast<std::size_t>(std::min(effective_batch, kSpeculativeSortWindowRows));
    if (sort_bytes != 0 &&
        sort_window > (std::numeric_limits<std::size_t>::max() - rows_total) / sort_bytes) {
        throw std::overflow_error("speculative accept workspace capacity overflows size_t");
    }
    return rows_total + sort_bytes * sort_window;
}

void speculative_prepare_verify_inputs(const Tensor& anchors, const Tensor& drafts,
                                       const Tensor& base_positions, const Tensor& current_extents,
                                       Tensor& verify_ids, Tensor& positions, cudaStream_t stream,
                                       const SamplingConfig* configs) {
    constexpr const char* op = "speculative_prepare_verify_inputs";
    const std::int32_t k     = drafts.ne[0];
    const std::int32_t batch = drafts.ne[1];
    if (k < 1) { throw std::invalid_argument("speculative_prepare_verify_inputs: K must be >=1"); }
    if (batch < 1) {
        throw std::invalid_argument("speculative_prepare_verify_inputs: B must be >=1");
    }
    require_vector(anchors, DType::I32, batch, op, "anchors");
    require_matrix(drafts, DType::I32, k, batch, op, "drafts");
    require_vector(base_positions, DType::I32, batch, op, "base_positions");
    require_vector(current_extents, DType::I32, batch, op, "current_extents");
    require_matrix(verify_ids, DType::I32, k + 1, batch, op, "verify_ids");
    require_matrix(positions, DType::I32, k + 1, batch, op, "positions");
    detail::speculative_prepare_verify_inputs_launch(
        anchors, drafts, base_positions, current_extents, verify_ids, positions, stream, configs);
}

void speculative_prepare_verify_ids(const Tensor& anchors, const Tensor& drafts,
                                    const Tensor& current_extents, Tensor& verify_ids,
                                    cudaStream_t stream, const SamplingConfig* configs) {
    constexpr const char* op = "speculative_prepare_verify_ids";
    const std::int32_t k     = drafts.ne[0];
    const std::int32_t batch = drafts.ne[1];
    if (k < 1 || batch < 1) {
        throw std::invalid_argument("speculative_prepare_verify_ids: K and B must be positive");
    }
    require_vector(anchors, DType::I32, batch, op, "anchors");
    require_matrix(drafts, DType::I32, k, batch, op, "drafts");
    require_vector(current_extents, DType::I32, batch, op, "current_extents");
    require_matrix(verify_ids, DType::I32, k + 1, batch, op, "verify_ids");
    detail::speculative_prepare_verify_ids_launch(anchors, drafts, current_extents, verify_ids,
                                                  stream, configs);
}

void speculative_accept_greedy_drafts(const Tensor& target_tokens, const Tensor& logits,
                                      const Tensor& drafts, const Tensor& current_extents,
                                      Tensor& lengths, Tensor& anchors, Tensor& licensed_tokens,
                                      Tensor& licensed_counts, Tensor& accepted,
                                      std::int32_t token_domain, const SamplingConfig* configs,
                                      WorkspaceArena& workspace, cudaStream_t stream,
                                      bool no_drafts, bool split_routes,
                                      const Tensor* draft_dist_ids,
                                      const Tensor* draft_dist_probs,
                                      const Tensor* draft_chosen_prob) {
    constexpr const char* op = "speculative_accept_greedy_drafts";
    const std::int32_t k     = no_drafts ? 0 : drafts.ne[0];
    const std::int32_t batch = drafts.ne[1];
    if (drafts.ne[0] < 1) {
        throw std::invalid_argument("speculative_accept_greedy_drafts: invalid draft storage");
    }
    if (batch < 1) {
        throw std::invalid_argument("speculative_accept_greedy_drafts: B must be >=1");
    }
    require_matrix(target_tokens, DType::I32, k + 1, batch, op, "target_tokens");
    if (logits.dtype != DType::BF16 && logits.dtype != DType::FP32) {
        throw std::invalid_argument(std::string(op) + ": invalid dtype for logits");
    }
    require_contiguous_nonnull(logits, op, "logits");
    if (logits.ne[0] <= 0 || logits.ne[1] != k + 1 || logits.ne[2] != batch || logits.ne[3] != 1) {
        throw std::invalid_argument(
            "speculative_accept_greedy_drafts: logits must be [physical_rows,K+1,B]");
    }
    if (token_domain <= 0 || token_domain > logits.ne[0]) {
        throw std::invalid_argument(
            "speculative_accept_greedy_drafts: token_domain must be in [1, logits.ne[0]]");
    }
    require_matrix(drafts, DType::I32, std::max(1, k), batch, op, "drafts");
    require_vector(current_extents, DType::I32, batch, op, "current_extents");
    require_vector(lengths, DType::I32, batch, op, "lengths");
    require_vector(anchors, DType::I32, batch, op, "anchors");
    require_matrix(licensed_tokens, DType::I32, k + 1, batch, op, "licensed_tokens");
    require_vector(licensed_counts, DType::I32, batch, op, "licensed_counts");
    require_vector(accepted, DType::I32, batch, op, "accepted");
    if (configs == nullptr) {
        throw std::invalid_argument("speculative_accept_greedy_drafts: configs must be non-null");
    }
    const bool any_dist =
        draft_dist_ids != nullptr || draft_dist_probs != nullptr || draft_chosen_prob != nullptr;
    if (any_dist && !no_drafts) {
        if (draft_dist_ids == nullptr || draft_dist_probs == nullptr || draft_chosen_prob == nullptr) {
            throw std::invalid_argument(
                "speculative_accept_greedy_drafts: draft_dist_ids, draft_dist_probs, and draft_chosen_prob must all be non-null");
        }
        require_contiguous_nonnull(*draft_dist_ids, op, "draft_dist_ids");
        require_contiguous_nonnull(*draft_dist_probs, op, "draft_dist_probs");
        require_contiguous_nonnull(*draft_chosen_prob, op, "draft_chosen_prob");
        const std::int32_t top_k = draft_dist_ids->ne[0];
        if (draft_dist_ids->dtype != DType::I32 || top_k < 1 || top_k > 32 ||
            draft_dist_ids->ne[1] != k || draft_dist_ids->ne[2] != batch || draft_dist_ids->ne[3] != 1) {
            throw std::invalid_argument(
                "speculative_accept_greedy_drafts: draft_dist_ids must be I32 [top_k<=32,K,B]");
        }
        if (draft_dist_probs->dtype != DType::FP32 || draft_dist_probs->ne[0] != top_k ||
            draft_dist_probs->ne[1] != k || draft_dist_probs->ne[2] != batch || draft_dist_probs->ne[3] != 1) {
            throw std::invalid_argument(
                "speculative_accept_greedy_drafts: draft_dist_probs must be FP32 [top_k,K,B]");
        }
        if (draft_chosen_prob->dtype != DType::FP32 || draft_chosen_prob->ne[0] != k ||
            draft_chosen_prob->ne[1] != batch || draft_chosen_prob->ne[2] != 1 || draft_chosen_prob->ne[3] != 1) {
            throw std::invalid_argument(
                "speculative_accept_greedy_drafts: draft_chosen_prob must be FP32 [K,B]");
        }
    }
    auto scratch_scope = workspace.scope();
    const std::size_t bytes =
        speculative_accept_greedy_drafts_workspace_capacity_bytes(token_domain, k, k, batch, batch, split_routes);
    const DeviceSpan scratch = bytes == 0 ? DeviceSpan{} : workspace.alloc_bytes(bytes);
    if (token_domain > kSamplerSortTile && batch > kSpeculativeAcceptBatchChunk) {
        for (std::int32_t offset = 0; offset < batch; offset += kSpeculativeAcceptBatchChunk) {
            const std::int32_t chunk = std::min(kSpeculativeAcceptBatchChunk, batch - offset);
            Tensor t_tokens          = target_tokens.slice(1, offset, chunk);
            Tensor t_logits          = logits.slice(2, offset, chunk);
            Tensor t_drafts          = drafts.slice(1, offset, chunk);
            Tensor t_extents         = current_extents.slice(0, offset, chunk);
            Tensor t_lengths         = lengths.slice(0, offset, chunk);
            Tensor t_anchors         = anchors.slice(0, offset, chunk);
            Tensor t_lic_tokens      = licensed_tokens.slice(1, offset, chunk);
            Tensor t_lic_counts      = licensed_counts.slice(0, offset, chunk);
            Tensor t_accepted        = accepted.slice(0, offset, chunk);
            Tensor t_dist_ids, t_dist_probs, t_chosen_prob;
            const bool pass_dist = !no_drafts && draft_dist_ids != nullptr;
            if (pass_dist) {
                t_dist_ids    = draft_dist_ids->slice(2, offset, chunk);
                t_dist_probs  = draft_dist_probs->slice(2, offset, chunk);
                t_chosen_prob = draft_chosen_prob->slice(1, offset, chunk);
            }
            detail::speculative_accept_greedy_drafts_launch(
                t_tokens, t_logits, t_drafts, t_extents, t_lengths, t_anchors, t_lic_tokens,
                t_lic_counts, t_accepted, token_domain, configs + offset, scratch, stream, k,
                split_routes, pass_dist ? &t_dist_ids : nullptr,
                pass_dist ? &t_dist_probs : nullptr, pass_dist ? &t_chosen_prob : nullptr);
        }
        return;
    }
    detail::speculative_accept_greedy_drafts_launch(
        target_tokens, logits, drafts, current_extents, lengths, anchors, licensed_tokens,
        licensed_counts, accepted, token_domain, configs, scratch, stream, k, split_routes,
        no_drafts ? nullptr : draft_dist_ids, no_drafts ? nullptr : draft_dist_probs,
        no_drafts ? nullptr : draft_chosen_prob);
}

void speculative_select_accepted_hidden(const Tensor& hidden, const Tensor& selectors, Tensor& out,
                                        cudaStream_t stream) {
    constexpr const char* op = "speculative_select_accepted_hidden";
    require_dtype(hidden, DType::BF16, op, "hidden");
    if (hidden.ne[0] <= 0 || hidden.ne[1] <= 0 || hidden.ne[2] <= 0 || hidden.ne[3] != 1) {
        throw std::invalid_argument("speculative_select_accepted_hidden: invalid hidden shape");
    }
    require_vector(selectors, DType::I32, hidden.ne[2], op, "selectors");
    require_dtype(out, DType::BF16, op, "out");
    if (out.ne[0] != hidden.ne[0] || out.ne[1] != hidden.ne[2] || out.ne[2] != 1 ||
        out.ne[3] != 1) {
        throw std::invalid_argument("speculative_select_accepted_hidden: invalid output shape");
    }
    detail::speculative_select_accepted_hidden_launch(hidden, selectors, out, stream);
}

void proposal_remap_token_ids(Tensor& proposal_tokens, const std::int32_t* id_map, std::int32_t n,
                              cudaStream_t stream) {
    constexpr const char* op = "proposal_remap_token_ids";
    require_dtype(proposal_tokens, DType::I32, op, "proposal_tokens");
    if (proposal_tokens.ne[0] <= 0 || proposal_tokens.ne[1] != 1 || proposal_tokens.ne[2] != 1 ||
        proposal_tokens.ne[3] != 1) {
        throw std::invalid_argument(
            "proposal_remap_token_ids: proposal_tokens must be a non-empty vector");
    }
    if (id_map == nullptr || n <= 0) {
        throw std::invalid_argument("proposal_remap_token_ids: id_map must be non-null and n>0");
    }
    detail::proposal_remap_token_ids_launch(proposal_tokens, id_map, n, stream);
}

} // namespace sinfer::ops
