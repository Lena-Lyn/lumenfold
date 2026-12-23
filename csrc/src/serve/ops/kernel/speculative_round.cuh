#pragma once

// Implements: include/sinfer/ops/speculative_round.h
// Match: contiguous request-major state and BF16 or FP32 verification logits.
// Algorithm assumptions: small vocabularies use one cooperative block; the
// registered full-vocabulary stochastic route uses the sampling partial/group
// pipeline and caller-owned workspace, while greedy commit remains one thread.

#include "ops/kernel/paged_kv_address.cuh"
#include "ops/kernel/sampling_sorted.cuh"

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>

namespace sinfer::ops {

// Reply-phase sampler (SamplingConfig::phase_switch_armed): the drafts a row may verify. 1 (in its thought): those
// before its first drafted close token (phase_switch_token); 2 (its output has not yet said whether it thinks): none.
// 0 (every other row): all of them. Idempotent: the cut of a cut extent is itself.
__device__ inline int speculative_phase_cut(const std::int32_t* row_drafts, int extent, const SamplingConfig* configs,
                                            int row) {
    if (configs == nullptr) { return extent; }
    const SamplingConfig& cfg = configs[row];
    if (cfg.phase_switch_armed == 0) { return extent; }
    if (cfg.phase_switch_armed == 2) { return 0; }
    for (int i = 0; i < extent; ++i) {
        if (row_drafts[i] == cfg.phase_switch_token) { return i; }
    }
    return extent;
}

__global__ void speculative_prepare_verify_inputs_kernel(const std::int32_t* anchors,
                                                         const std::int32_t* drafts,
                                                         const std::int32_t* base_positions,
                                                         std::int32_t* current_extents,
                                                         std::int32_t* verify_ids,
                                                         std::int32_t* positions, std::int32_t k,
                                                         const SamplingConfig* configs) {
    // One block per row (the launcher's grid is (1, B)): the write-back below follows every thread's read.
    const int row = static_cast<int>(blockIdx.y);
    const int T   = k + 1;
    int extent    = current_extents[row];
    extent        = extent < 0 ? 0 : (extent > k ? k : extent);
    // Reply-phase cut: the accept reads the cut extent, but the verify keeps the round's shape -- its positions run
    // sequentially over the uncut extent, as the host staged the valid columns and RoPE positions -- and only the ids
    // past the cut are the anchor (a token sequence like any other, at its own positions and cache rows). So the
    // forward of every column up to the cut is exactly the option-off forward, and no cache row is written twice.
    int cut = extent;
    if (configs != nullptr && configs[row].phase_switch_armed != 0) {
        cut = speculative_phase_cut(drafts + row * k, extent, configs, row);
    }
    if (cut != extent) {
        __syncthreads();
        // No device printf here: a kernel that can print makes the runtime set up its printf buffer, which lands in
        // the CUDA Graph preparation window (+52 MiB measured) and can exceed the planned graph allowance.
        if (threadIdx.x == 0) { current_extents[row] = cut; }
    }
    for (int j = static_cast<int>(threadIdx.x); j < T; j += blockDim.x) {
        const int off = row * T + j;
        verify_ids[off] =
            j == 0 ? anchors[row] : (j <= cut ? drafts[row * k + j - 1] : anchors[row]);
        if (positions != nullptr) {
            positions[off] = base_positions[row] + (j <= extent ? j : extent);
        }
    }
}

template <typename T>
__device__ inline T* speculative_workspace_offset(T* ptr, std::size_t byte_offset) {
    return ptr == nullptr
               ? nullptr
               : reinterpret_cast<T*>(reinterpret_cast<unsigned char*>(ptr) + byte_offset);
}

__device__ inline SamplingWorkspace
speculative_workspace_row(SamplingWorkspace workspace, std::size_t row_stride, std::int32_t row) {
    const std::size_t offset = static_cast<std::size_t>(row) * row_stride;
    workspace.partial_keys   = speculative_workspace_offset(workspace.partial_keys, offset);
    workspace.dist_idx       = speculative_workspace_offset(workspace.dist_idx, offset);
    workspace.dist_prob      = speculative_workspace_offset(workspace.dist_prob, offset);
    workspace.dist_support   = speculative_workspace_offset(workspace.dist_support, offset);
    workspace.group_done     = speculative_workspace_offset(workspace.group_done, offset);
    workspace.speculative_finalize_count =
        speculative_workspace_offset(workspace.speculative_finalize_count, offset);
    return workspace;
}

// Commits the round's accepted tokens plus one correction/bonus token, then
// advances the target length. The greedy branch
// (config temperature <= 0) is bit-identical to the original argmax accept: keep
// the longest draft prefix whose target argmax matches, then take the target
// argmax at the divergence column. The sampling branch (temperature > 0) runs
// distribution-correct speculative rejection sampling over the verify logits with
// a one-hot (greedy) draft: accept drafts[i] with probability p_i(drafts[i]) under
// the truncated target distribution, resample from the masked residual on the
// first rejection, and draw a bonus from the last column when every draft accepts.
// The draft-proposal path stays greedy, so q is one-hot and the accept test
// collapses to `u < p_i(drafts[i])`. Launch with a single block of kSamplerBlock
// threads; only thread 0 performs the sequential accept/commit while the whole
// block cooperates on the per-column truncated-distribution build.
__device__ __forceinline__ bool speculative_has_penalties(const SamplingConfig& cfg) {
    return cfg.presence_penalty != 0.0f || cfg.frequency_penalty != 0.0f ||
           cfg.repetition_penalty != 1.0f;
}

__device__ __forceinline__ float speculative_draft_q_prob(
    const std::int32_t* q_ids, const float* q_probs, int q_top_k, int token) {
    float q = 0.0f;
    for (int j = 0; j < q_top_k; ++j) {
        if (q_ids[j] == token) { q += q_probs[j]; }
    }
    return q;
}

__device__ __forceinline__ int speculative_sample_residual_support(
    const int* dist_idx, const float* dist_prob, int n, const std::int32_t* q_ids,
    const float* q_probs, int q_top_k, int excluded, float ur) {
    float res_mass = 0.0f;
    for (int j = 0; j < n; ++j) {
        const float r = fmaxf(0.0f, dist_prob[j] - speculative_draft_q_prob(q_ids, q_probs, q_top_k, dist_idx[j]));
        res_mass += r;
    }
    if (!(res_mass > 0.0f)) {
        return sampling_pick_from_support(dist_idx, dist_prob, n, excluded, ur);
    }
    const float goal = ur * res_mass;
    float acc        = 0.0f;
    int picked       = dist_idx[0];
    for (int j = 0; j < n; ++j) {
        const float r = fmaxf(0.0f, dist_prob[j] - speculative_draft_q_prob(q_ids, q_probs, q_top_k, dist_idx[j]));
        if (!(r > 0.0f)) { continue; }
        acc += r;
        picked = dist_idx[j];
        if (goal < acc) { return picked; }
    }
    return picked;
}

template <typename LogitT>
__device__ inline ExactSample speculative_untruncated_exact_with_q(
    const LogitT* logits, int domain, const SamplingConfig& cfg, int position, int purpose,
    ExactSamplingScratch& scratch, int candidate, const std::int32_t* overlay, int overlay_len,
    const std::int32_t* col_q_ids, const float* col_q_probs, int draft_top_k,
    int* sh_q_ids, unsigned int* sh_q_bloom) {
    float max_val = -CUDART_INF_F;
    for (int v = threadIdx.x; v < domain; v += blockDim.x) {
        max_val = fmaxf(max_val, sampling_adjusted_logit(logit_value(logits[v]), v, cfg, overlay, overlay_len));
    }
    max_val = exact_max(max_val, scratch);
    const float floor = cfg.min_p > 0 ? max_val + cfg.temperature * logf(cfg.min_p) : -CUDART_INF_F;
    if (threadIdx.x < 8) { sh_q_bloom[threadIdx.x] = 0u; }
    __syncthreads();
    if (threadIdx.x < draft_top_k) {
        const int id = col_q_ids[threadIdx.x];
        sh_q_ids[threadIdx.x] = id;
        if (id >= 0 && id < domain) { atomicOr(&sh_q_bloom[(id >> 5) & 7], 1u << (id & 31)); }
    }
    __syncthreads();
    double total            = 0.0;
    unsigned long long best = 0ull;
    for (int v = threadIdx.x; v < domain; v += blockDim.x) {
        const float x = sampling_adjusted_logit(logit_value(logits[v]), v, cfg, overlay, overlay_len);
        if (!isfinite(x) || x < floor) { continue; }
        total += exp((double(x) - max_val) / cfg.temperature);
        bool in_q = false;
        if ((sh_q_bloom[(v >> 5) & 7] >> (v & 31)) & 1u) {
            for (int t = 0; t < draft_top_k; ++t) {
                if (sh_q_ids[t] == v) { in_q = true; break; }
            }
        }
        if (!in_q) {
            const auto key = sampling_sort_key(
                (x - max_val) / cfg.temperature + sampling_gumbel(cfg.seed, position, purpose, v), v);
            if (key > best) { best = key; }
        }
    }
    total = exact_sum(total, scratch);
    best  = sampling_block_max_key(best, scratch.keys);
    float accept_prob = 0.0f;
    if (threadIdx.x == 0) {
        float pd = 0.0f;
        if (candidate >= 0 && candidate < domain) {
            const float x = sampling_adjusted_logit(logit_value(logits[candidate]), candidate, cfg, overlay, overlay_len);
            if (isfinite(x) && x >= floor && total > 0.0) {
                pd = static_cast<float>(exp((double(x) - max_val) / cfg.temperature) / total);
            }
        }
        const float qd = candidate >= 0 ? speculative_draft_q_prob(col_q_ids, col_q_probs, draft_top_k, candidate) : 0.0f;
        accept_prob = qd > 0.0f ? (pd >= qd ? 1.0f : (pd / qd)) : pd;
        for (int t = 0; t < draft_top_k; ++t) {
            const int v = col_q_ids[t];
            if (v < 0 || v >= domain) { continue; }
            bool seen = false;
            for (int p = 0; p < t; ++p) {
                if (col_q_ids[p] == v) { seen = true; break; }
            }
            if (seen) { continue; }
            const float qv = speculative_draft_q_prob(col_q_ids, col_q_probs, draft_top_k, v);
            const float xv = sampling_adjusted_logit(logit_value(logits[v]), v, cfg, overlay, overlay_len);
            if (!isfinite(xv) || xv < floor) { continue; }
            const double unnorm_r = exp((double(xv) - max_val) / cfg.temperature) - total * static_cast<double>(qv);
            if (unnorm_r > 0.0) {
                const auto key = sampling_sort_key(
                    static_cast<float>(log(unnorm_r)) + sampling_gumbel(cfg.seed, position, purpose, v), v);
                if (key > best) { best = key; }
            }
        }
    }
    return {best != 0ull ? sampling_key_index(best) : (candidate >= 0 ? candidate : 0), accept_prob};
}

__device__ inline ExactSample speculative_sorted_with_q(
    const unsigned long long* sorted, int domain, const SamplingConfig& cfg, int position, int purpose,
    SortedSamplingScratch& scratch, unsigned long long candidate_key, int candidate,
    const std::int32_t* col_q_ids, const float* col_q_probs, int draft_top_k,
    int* sh_q_ids, float* sh_q_probs) {
    if (!sorted[0]) { return {0, 0.0f}; }
    const float maximum = sampling_key_float(sorted[0]);
    if (threadIdx.x == 0) {
        int low = 0, high = cfg.top_k > 0 ? min(domain, cfg.top_k) : domain;
        const float floor = cfg.min_p > 0 ? maximum + cfg.temperature * logf(cfg.min_p) : -CUDART_INF_F;
        while (low < high) {
            const int mid = low + (high - low) / 2;
            if (sorted[mid] && sampling_key_float(sorted[mid]) >= floor) { low = mid + 1; }
            else { high = mid; }
        }
        scratch.support = low;
        scratch.normalizer = 1.0;
    }
    __syncthreads();
    {
        const int segment = div_up(scratch.support, kSamplerBlock);
        const int begin   = threadIdx.x * segment;
        const int end     = min(begin + segment, scratch.support);
        double mass       = 0.0;
        for (int i = begin; i < end; ++i) {
            mass += exp((double(sampling_key_float(sorted[i])) - maximum) / cfg.temperature);
        }
        scratch.mass[threadIdx.x] = mass;
        __syncthreads();
        for (int step = 1; step < kSamplerBlock; step *= 2) {
            const double add = threadIdx.x >= step ? scratch.mass[threadIdx.x - step] : 0.0;
            __syncthreads();
            scratch.mass[threadIdx.x] += add;
            __syncthreads();
        }
        const double total  = scratch.mass[kSamplerBlock - 1];
        const double prefix = threadIdx.x ? scratch.mass[threadIdx.x - 1] : 0.0;
        if (cfg.top_p < 1.0f) {
            const double target = fmax(double(cfg.top_p) * total, 1e-300);
            if (prefix < target && scratch.mass[threadIdx.x] >= target) {
                double cumulative = prefix;
                for (int i = begin; i < end; ++i) {
                    cumulative += exp((double(sampling_key_float(sorted[i])) - maximum) / cfg.temperature);
                    if (cumulative >= target || i + 1 == end) {
                        scratch.support = i + 1;
                        scratch.normalizer = cumulative;
                        break;
                    }
                }
            }
        } else if (threadIdx.x == 0) { scratch.normalizer = total; }
        __syncthreads();
    }
    if (threadIdx.x < draft_top_k) {
        sh_q_ids[threadIdx.x]   = col_q_ids[threadIdx.x];
        sh_q_probs[threadIdx.x] = col_q_probs[threadIdx.x];
    }
    __syncthreads();
    unsigned long long best_r = 0ull;
    const double norm = scratch.normalizer;
    for (int i = threadIdx.x; i < scratch.support; i += kSamplerBlock) {
        const auto key   = sorted[i];
        const int token  = sampling_key_index(key);
        const double p_v = norm > 0.0 ? (exp((double(sampling_key_float(key)) - maximum) / cfg.temperature) / norm) : 0.0;
        const double q_v = static_cast<double>(speculative_draft_q_prob(sh_q_ids, sh_q_probs, draft_top_k, token));
        const double r_v = p_v - q_v;
        if (r_v > 0.0) {
            const auto draw = sampling_sort_key(
                static_cast<float>(log(r_v)) + sampling_gumbel(cfg.seed, position, purpose, token), token);
            if (draw > best_r) { best_r = draw; }
        }
    }
    best_r = sampling_block_max_key(best_r, scratch.warp_keys);
    float accept_prob = 0.0f;
    if (threadIdx.x == 0) {
        float pd = 0.0f;
        if (candidate_key && scratch.support && candidate_key >= sorted[scratch.support - 1] && norm > 0.0) {
            pd = static_cast<float>(exp((double(sampling_key_float(candidate_key)) - maximum) / cfg.temperature) / norm);
        }
        const float qd = candidate >= 0 ? speculative_draft_q_prob(sh_q_ids, sh_q_probs, draft_top_k, candidate) : 0.0f;
        accept_prob = qd > 0.0f ? (pd >= qd ? 1.0f : (pd / qd)) : pd;
    }
    const int tok = best_r != 0ull ? sampling_key_index(best_r) : (candidate >= 0 ? candidate : sampling_key_index(sorted[0]));
    return {tok, accept_prob};
}

template <typename LogitT>
__global__ void speculative_accept_wide_kernel(
    const LogitT* logits, const int32_t* drafts, const int32_t* extents,
    int32_t* lengths, int32_t* anchors, int32_t* tokens, int32_t* counts, int32_t* accepted,
    const SamplingConfig* configs, int domain, int physical_rows, int k,
    const unsigned long long* sorted, size_t sorted_row_stride, int skip_untruncated = 0,
    const std::int32_t* draft_dist_ids = nullptr, const float* draft_dist_probs = nullptr,
    const float* draft_chosen_prob = nullptr, int draft_top_k = 0, int row_offset = 0) {
    const int local_row = blockIdx.x, row = row_offset + local_row, width = k + 1;
    const SamplingConfig cfg = configs[row];
    if (!sampling_wide(cfg)) { return; }
    // Untruncated rows go to the split route below (speculative_exact_*_kernel) when the launcher runs it.
    if (skip_untruncated && sampling_untruncated(cfg)) { return; }
    const int extent = min(k, max(0, extents[row]));
    const int length = lengths[row];
    const auto* row_drafts = drafts + row * k;
    __shared__ union { ExactSamplingScratch untruncated; SortedSamplingScratch filtered; } scratch;
    __shared__ int sh_q_ids[32];
    __shared__ float sh_q_probs[32];
    __shared__ unsigned int sh_q_bloom[8];
    __shared__ int stop;
    __shared__ int produced;
    for (int col = 0; col <= extent; ++col) {
        const int draft = col < extent ? row_drafts[col] : -1;
        const int purpose = col < extent ? kSamplePurposeSpeculativeCorrection : kSamplePurposeSpeculativeBonus;
        const auto* column = logits + (int64_t(row) * width + col) * physical_rows;
        const bool has_q = col < extent && draft_chosen_prob != nullptr && draft_dist_ids != nullptr &&
                           draft_dist_probs != nullptr && draft_top_k > 0 &&
                           draft_chosen_prob[row * k + col] > 0.0f;
        const std::int32_t* col_q_ids = has_q ? draft_dist_ids + (static_cast<std::int64_t>(row) * k + col) * draft_top_k : nullptr;
        const float* col_q_probs      = has_q ? draft_dist_probs + (static_cast<std::int64_t>(row) * k + col) * draft_top_k : nullptr;
        ExactSample result;
        if (sampling_untruncated(cfg)) {
            if (has_q) {
                result = speculative_untruncated_exact_with_q(column, domain, cfg, length + col + 1,
                    purpose, scratch.untruncated, draft, row_drafts, col, col_q_ids, col_q_probs,
                    draft_top_k, sh_q_ids, sh_q_bloom);
            } else {
                result = sampling_untruncated_exact(column, domain, cfg, length + col + 1,
                    purpose, scratch.untruncated, draft, draft, row_drafts, col);
            }
        } else {
            const auto* keys = sorted ? reinterpret_cast<const unsigned long long*>(
                reinterpret_cast<const char*>(sorted) + local_row * sorted_row_stride) + int64_t(col) * domain :
                sampling_sort_local(column, domain, cfg, scratch.filtered, row_drafts, col);
            const float x = draft >= 0 && draft < domain ? sampling_adjusted_logit(
                logit_value(column[draft]), draft, cfg, row_drafts, col) : -CUDART_INF_F;
            const unsigned long long candidate_key = isfinite(x) ? sampling_sort_key(x, draft) : 0;
            if (has_q) {
                result = speculative_sorted_with_q(keys, domain, cfg, length + col + 1, purpose, scratch.filtered,
                    candidate_key, draft, col_q_ids, col_q_probs, draft_top_k, sh_q_ids, sh_q_probs);
            } else {
                result = sampling_sorted(keys, domain, cfg, length + col + 1, purpose, scratch.filtered,
                    candidate_key, draft);
            }
        }
        if (threadIdx.x == 0) {
            const bool keep = col < extent && sampling_uniform(cfg.seed, length + col + 1,
                kSamplePurposeSpeculativeAccept, 0) < result.candidate_probability;
            tokens[row * width + col] = keep ? draft : result.token;
            stop = !keep;
            produced = col + 1;
        }
        __syncthreads();
        if (stop) { break; }
    }
    if (threadIdx.x == 0) {
        counts[row] = produced;
        accepted[row] = produced - 1;
        anchors[row] = tokens[row * width + produced - 1];
        lengths[row] = length + produced;
        for (int i = produced; i < width; ++i) { tokens[row * width + i] = 0; }
        if (cfg.token_counts) {
            for (int i = 0; i < produced; ++i) {
                const int token = tokens[row * width + i];
                if (token >= 0 && token < domain) { atomicAdd(cfg.token_counts + token, 1); }
            }
        }
    }
}

// ---- Split route for untruncated stochastic rows ---------------------------------------------------------------
// speculative_accept_wide_kernel draws an untruncated row's verify columns with ONE CTA, column after column
// (sampling_untruncated_exact: two passes over the vocabulary, the second with a double-precision exp per token).
// Measured on Inkling (201k vocabulary, M6 benchmark rows): ~1.1 ms per verified column, ~8 ms of a k = 7 round at
// temperature 1, while MTP-off decoding pays nothing for temperature 1 (its draw is split over chunks since S1).
// These three kernels compute the same draws with sampling_untruncated_exact's per-token expressions unchanged, cut
// into kSamplerFullVocabChunkItems-token chunks, every verified column in parallel:
//   1. speculative_exact_max_kernel: per (row, column, chunk) the maximum adjusted logit;
//   2. speculative_exact_partial_kernel: the column maximum from the chunk maxima (exact), then per chunk the double
//      sum of exp((x - max) / T) over the tokens at or above the min_p floor and the best Gumbel key (the draft
//      excluded on a draft column; correction / bonus purposes and positions as before);
//   3. speculative_exact_finalize_kernel: per row, each column's normalizer = its chunk sums in a fixed order, the
//      draft's probability, the sequential accept / correction / bonus walk and the commit of the wide kernel.
// The maximum and the Gumbel winner do not depend on the partition (exact max; strict total order on the keys), so
// the corrections and bonuses drawn are the old route's; the normalizer is the same double sum in another order
// (relative difference ~1e-16), so the accept test u < p(draft) can differ from the old route only when u lies within
// that rounding of p. Deterministic: fixed reduction orders, no atomics, RNG keyed by (seed, position, purpose).
// Partials: [3][width][chunks] u64 per row (max bits, sum bits, key), carved after the batch's sampling layouts for a
// target that opts in (speculative_split_partial_row_bytes; split_routes) -- no other target launches these kernels.
__device__ inline unsigned long long* speculative_exact_slot(unsigned long long* partials, std::size_t row_stride,
                                                             int row, int slot, int width, int col, int chunks) {
    auto* base = reinterpret_cast<unsigned long long*>(reinterpret_cast<unsigned char*>(partials) +
                                                       static_cast<std::size_t>(row) * row_stride);
    return base + (static_cast<std::int64_t>(slot) * width + col) * chunks;
}

// The column maximum from its chunk maxima (every thread of the block returns it).
__device__ inline float speculative_exact_column_max(const unsigned long long* maxima, int chunks,
                                                     ExactSamplingScratch& scratch) {
    float m = -CUDART_INF_F;
    for (int c = threadIdx.x; c < chunks; c += blockDim.x) {
        m = fmaxf(m, __uint_as_float(static_cast<unsigned int>(maxima[c])));
    }
    return exact_max(m, scratch);
}

template <typename LogitT>
__launch_bounds__(kSamplerBlock) __global__ void speculative_exact_max_kernel(
    const LogitT* logits, const std::int32_t* drafts, const std::int32_t* extents,
    const SamplingConfig* configs, int domain, int physical_rows, int k, int batch,
    unsigned long long* partials, std::size_t row_stride, int chunks,
    const std::int32_t* tree_ids = nullptr, const std::int8_t* tree_parents = nullptr) {
    __shared__ SamplingRowAdmission rows;
    __shared__ ExactSamplingScratch scratch;
    __shared__ std::int32_t sh_tree_ov[kSpeculativeTreeMaxNodes];
    __shared__ int sh_tree_ov_len;
    const int width = k + 1;
    // the exact route's rows, and the coupled rows that need a min_p floor
    const auto take = [&](int row) {
        const SamplingConfig& c = configs[row];
        return sampling_untruncated(c) && (c.speculative_coupled == 0 || c.min_p > 0.0f ||
                                           (tree_ids != nullptr && c.min_p > 0.0f));
    };
    sampling_for_each_unit(rows, batch, width, chunks, extents, take, [&](int row, int col, int chunk) {
        if (tree_ids != nullptr && tree_parents != nullptr) {
            if (threadIdx.x == 0) {
                const std::int32_t* row_tree_ids    = tree_ids + static_cast<std::size_t>(row) * width;
                const std::int8_t* row_tree_parents = tree_parents + static_cast<std::size_t>(row) * width;
                std::int32_t rev[kSpeculativeTreeMaxNodes];
                int len = 0;
                int cur = col;
                while (cur > 0 && cur < width && len < kSpeculativeTreeMaxNodes) {
                    rev[len++] = row_tree_ids[cur];
                    const int p = static_cast<int>(row_tree_parents[cur]);
                    if (p < 0 || p >= cur) { break; }
                    cur = p;
                }
                for (int i = 0; i < len; ++i) { sh_tree_ov[i] = rev[len - 1 - i]; }
                sh_tree_ov_len = len;
            }
            __syncthreads();
        }
        const SamplingConfig cfg    = configs[row];
        const std::int32_t* overlay = (tree_ids != nullptr && tree_parents != nullptr) ? sh_tree_ov : (drafts + row * k);
        const int overlay_len       = (tree_ids != nullptr && tree_parents != nullptr) ? sh_tree_ov_len : col;
        const LogitT* column = logits + (static_cast<std::int64_t>(row) * width + col) * physical_rows;
        const int begin      = chunk * kSamplerFullVocabChunkItems;
        const int end        = min(domain, begin + kSamplerFullVocabChunkItems);
        float m              = -CUDART_INF_F;
        for (int v = begin + static_cast<int>(threadIdx.x); v < end; v += blockDim.x) {
            m = fmaxf(m, sampling_adjusted_logit(logit_value(column[v]), v, cfg, overlay, overlay_len));
        }
        m = exact_max(m, scratch);
        if (threadIdx.x == 0) {
            speculative_exact_slot(partials, row_stride, row, 0, width, col, chunks)[chunk] = __float_as_uint(m);
        }
    });
}

template <typename LogitT>
__launch_bounds__(kSamplerBlock) __global__ void speculative_exact_partial_kernel(
    const LogitT* logits, const std::int32_t* drafts, const std::int32_t* extents,
    const std::int32_t* lengths, const SamplingConfig* configs, int domain, int physical_rows, int k,
    int batch, unsigned long long* partials, std::size_t row_stride, int chunks,
    const std::int32_t* draft_dist_ids = nullptr, const float* draft_chosen_prob = nullptr,
    int draft_top_k = 0) {
    __shared__ SamplingRowAdmission rows;
    __shared__ ExactSamplingScratch scratch;
    __shared__ int sh_q_ids[32];
    __shared__ unsigned int sh_q_bloom[8];
    const int width = k + 1;
    const auto take = [&](int row) {
        return sampling_untruncated(configs[row]) && configs[row].speculative_coupled == 0;
    };
    sampling_for_each_unit(rows, batch, width, chunks, extents, take, [&](int row, int col, int chunk) {
        const SamplingConfig cfg    = configs[row];
        const int extent            = min(k, max(0, extents[row]));
        const std::int32_t* overlay = drafts + row * k;
        const LogitT* column = logits + (static_cast<std::int64_t>(row) * width + col) * physical_rows;
        const float top =
            speculative_exact_column_max(speculative_exact_slot(partials, row_stride, row, 0, width, col, chunks),
                                         chunks, scratch);
        const float floor  = cfg.min_p > 0 ? top + cfg.temperature * logf(cfg.min_p) : -CUDART_INF_F;
        const int excluded = col < extent ? overlay[col] : -1;
        const bool has_q   = col < extent && draft_chosen_prob != nullptr && draft_dist_ids != nullptr &&
                             draft_top_k > 0 && draft_chosen_prob[row * k + col] > 0.0f;
        if (threadIdx.x < 8) { sh_q_bloom[threadIdx.x] = 0u; }
        __syncthreads();
        if (has_q && threadIdx.x < draft_top_k) {
            const int id = draft_dist_ids[(static_cast<std::int64_t>(row) * k + col) * draft_top_k + threadIdx.x];
            sh_q_ids[threadIdx.x] = id;
            if (id >= 0 && id < domain) { atomicOr(&sh_q_bloom[(id >> 5) & 7], 1u << (id & 31)); }
        }
        __syncthreads();
        const int purpose  = col < extent ? kSamplePurposeSpeculativeCorrection : kSamplePurposeSpeculativeBonus;
        const int position = lengths[row] + col + 1;
        const int begin    = chunk * kSamplerFullVocabChunkItems;
        const int end      = min(domain, begin + kSamplerFullVocabChunkItems);
        double total            = 0;
        unsigned long long best = 0;
        for (int v = begin + static_cast<int>(threadIdx.x); v < end; v += blockDim.x) {
            const float x = sampling_adjusted_logit(logit_value(column[v]), v, cfg, overlay, col);
            if (!isfinite(x) || x < floor) { continue; }
            total += exp((double(x) - top) / cfg.temperature);
            bool skip = false;
            if (has_q) {
                if ((sh_q_bloom[(v >> 5) & 7] >> (v & 31)) & 1u) {
                    for (int t = 0; t < draft_top_k; ++t) {
                        if (sh_q_ids[t] == v) { skip = true; break; }
                    }
                }
            } else {
                skip = (v == excluded);
            }
            if (!skip) {
                const auto key = sampling_sort_key(
                    (x - top) / cfg.temperature + sampling_gumbel(cfg.seed, position, purpose, v), v);
                if (key > best) { best = key; }
            }
        }
        total = exact_sum(total, scratch);
        best  = sampling_block_max_key(best, scratch.keys);
        if (threadIdx.x == 0) {
            speculative_exact_slot(partials, row_stride, row, 1, width, col, chunks)[chunk] =
                static_cast<unsigned long long>(__double_as_longlong(total));
            speculative_exact_slot(partials, row_stride, row, 2, width, col, chunks)[chunk] = best;
        }
        __syncthreads(); // scratch.keys is reused by the next unit
    });
}

template <typename LogitT>
__launch_bounds__(kSamplerBlock) __global__ void speculative_exact_finalize_kernel(
    const LogitT* logits, const std::int32_t* drafts, const std::int32_t* extents, std::int32_t* lengths,
    std::int32_t* anchors, std::int32_t* tokens, std::int32_t* counts, std::int32_t* accepted,
    const SamplingConfig* configs, int domain, int physical_rows, int k, unsigned long long* partials,
    std::size_t row_stride, int chunks, const std::int32_t* draft_dist_ids = nullptr,
    const float* draft_dist_probs = nullptr, const float* draft_chosen_prob = nullptr,
    int draft_top_k = 0) {
    const int row = static_cast<int>(blockIdx.x), width = k + 1;
    const SamplingConfig cfg = configs[row];
    if (!sampling_untruncated(cfg) || cfg.speculative_coupled != 0) { return; }
    const int extent                = min(k, max(0, extents[row]));
    const int length                = lengths[row];
    const std::int32_t* row_drafts  = drafts + row * k;
    __shared__ ExactSamplingScratch scratch;
    __shared__ int stop;
    __shared__ int produced;
    for (int col = 0; col <= extent; ++col) {
        const unsigned long long* sums = speculative_exact_slot(partials, row_stride, row, 1, width, col, chunks);
        const unsigned long long* keys = speculative_exact_slot(partials, row_stride, row, 2, width, col, chunks);
        const float top =
            speculative_exact_column_max(speculative_exact_slot(partials, row_stride, row, 0, width, col, chunks),
                                         chunks, scratch);
        double s               = 0;
        unsigned long long b   = 0;
        for (int c = threadIdx.x; c < chunks; c += blockDim.x) {
            s += __longlong_as_double(static_cast<long long>(sums[c]));
            if (keys[c] > b) { b = keys[c]; }
        }
        const double total      = exact_sum(s, scratch);
        unsigned long long best = sampling_block_max_key(b, scratch.keys);
        if (threadIdx.x == 0) {
            const int draft    = col < extent ? row_drafts[col] : -1;
            const bool has_q   = col < extent && draft_chosen_prob != nullptr && draft_dist_ids != nullptr &&
                                 draft_dist_probs != nullptr && draft_top_k > 0 &&
                                 draft_chosen_prob[row * k + col] > 0.0f;
            const LogitT* column = logits + (static_cast<std::int64_t>(row) * width + col) * physical_rows;
            const float floor    = cfg.min_p > 0 ? top + cfg.temperature * logf(cfg.min_p) : -CUDART_INF_F;
            float probability = 0;
            if (draft >= 0 && draft < domain) {
                const float x = sampling_adjusted_logit(logit_value(column[draft]), draft, cfg, row_drafts, col);
                if (isfinite(x) && x >= floor && total > 0) {
                    probability = static_cast<float>(exp((double(x) - top) / cfg.temperature) / total);
                }
            }
            float accept_prob = probability;
            if (has_q && draft >= 0) {
                const std::int32_t* col_q_ids = draft_dist_ids + (static_cast<std::int64_t>(row) * k + col) * draft_top_k;
                const float* col_q_probs      = draft_dist_probs + (static_cast<std::int64_t>(row) * k + col) * draft_top_k;
                const float qd = speculative_draft_q_prob(col_q_ids, col_q_probs, draft_top_k, draft);
                if (qd > 0.0f) { accept_prob = probability >= qd ? 1.0f : (probability / qd); }
            }
            const bool keep = col < extent && sampling_uniform(cfg.seed, length + col + 1,
                                                               kSamplePurposeSpeculativeAccept, 0) < accept_prob;
            if (!keep && has_q) {
                const std::int32_t* col_q_ids = draft_dist_ids + (static_cast<std::int64_t>(row) * k + col) * draft_top_k;
                const float* col_q_probs      = draft_dist_probs + (static_cast<std::int64_t>(row) * k + col) * draft_top_k;
                for (int t = 0; t < draft_top_k; ++t) {
                    const int v = col_q_ids[t];
                    if (v < 0 || v >= domain) { continue; }
                    bool seen = false;
                    for (int p = 0; p < t; ++p) {
                        if (col_q_ids[p] == v) { seen = true; break; }
                    }
                    if (seen) { continue; }
                    const float qv = speculative_draft_q_prob(col_q_ids, col_q_probs, draft_top_k, v);
                    const float xv = sampling_adjusted_logit(logit_value(column[v]), v, cfg, row_drafts, col);
                    if (!isfinite(xv) || xv < floor) { continue; }
                    const double unnorm_r = exp((double(xv) - top) / cfg.temperature) - total * static_cast<double>(qv);
                    if (unnorm_r > 0.0) {
                        const auto key = sampling_sort_key(
                            static_cast<float>(log(unnorm_r)) +
                                sampling_gumbel(cfg.seed, length + col + 1, kSamplePurposeSpeculativeCorrection, v),
                            v);
                        if (key > best) { best = key; }
                    }
                }
            }
            const int emitted = keep ? draft : (best != 0ull ? sampling_key_index(best) : (draft >= 0 ? draft : 0));
            tokens[row * width + col] = emitted;
            stop     = !keep;
            produced = col + 1;
        }
        __syncthreads();
        if (stop) { break; }
    }
    if (threadIdx.x == 0) {
        counts[row]   = produced;
        accepted[row] = produced - 1;
        anchors[row]  = tokens[row * width + produced - 1];
        lengths[row]  = length + produced;
        for (int i = produced; i < width; ++i) { tokens[row * width + i] = 0; }
        if (cfg.token_counts) {
            for (int i = 0; i < produced; ++i) {
                const int token = tokens[row * width + i];
                if (token >= 0 && token < domain) { atomicAdd(cfg.token_counts + token, 1); }
            }
        }
    }
}

// ---- Coupled route : untruncated rows with cfg.speculative_coupled -------------------
// Each verified column's token is drawn EXACTLY as ordinary decoding draws the token that follows the column's fed
// token: the Gumbel-max over sampling_adjusted_logit(x) * (1 / T), above the min_p floor, keyed by (seed, the fed
// token's cache position = lengths[row] + col, kSamplePurposeDecode) -- sampling_full_vocab_kernel's per-token
// expression verbatim, in chunks as S1 (sampling_full_vocab_partial_kernel), the winner under the same strict order
// (sampling_better). A draft is accepted iff it equals its column's token (the greedy rule). The committed tokens are
// thus the ones MTP-off decoding samples with the same seed: exact by construction, token-identical with MTP on and
// off at temperature > 0, and independent of the drafts, k, the batch and timing. P(accept d) = p(d), the one-hot
// rule's rate. Columns use the round's overlay (drafts 0 .. col-1) exactly as the other routes. Partials: slot 0 the
// chunk max of the adjusted logits (speculative_exact_max_kernel; min_p rows), slot 1 the chunk's best z (float bits),
// slot 2 its token.
__device__ inline bool speculative_coupled_row(const SamplingConfig& cfg) {
    return sampling_untruncated(cfg) && cfg.speculative_coupled != 0;
}

template <typename LogitT>
__launch_bounds__(kSamplerBlock) __global__ void speculative_coupled_partial_kernel(
    const LogitT* logits, const std::int32_t* drafts, const std::int32_t* extents,
    const std::int32_t* lengths, const SamplingConfig* configs, int domain, int physical_rows, int k,
    int batch, unsigned long long* partials, std::size_t row_stride, int chunks, float no_floor,
    const std::int32_t* tree_ids = nullptr, const std::int8_t* tree_parents = nullptr,
    const std::int8_t* tree_depths = nullptr) {
    __shared__ SamplingRowAdmission rows;
    __shared__ ExactSamplingScratch scratch;
    __shared__ float red_val[kSamplerBlock];
    __shared__ int red_idx[kSamplerBlock];
    __shared__ std::int32_t sh_tree_ov[kSpeculativeTreeMaxNodes];
    __shared__ int sh_tree_ov_len;
    const int width = k + 1;
    const int tid   = static_cast<int>(threadIdx.x);
    const auto take = [&](int row) {
        if (tree_ids != nullptr) { return sampling_untruncated(configs[row]); }
        return speculative_coupled_row(configs[row]);
    };
    sampling_for_each_unit(rows, batch, width, chunks, extents, take, [&](int row, int col, int chunk) {
        if (tree_ids != nullptr && tree_parents != nullptr) {
            if (tid == 0) {
                const std::int32_t* row_tree_ids    = tree_ids + static_cast<std::size_t>(row) * width;
                const std::int8_t* row_tree_parents = tree_parents + static_cast<std::size_t>(row) * width;
                std::int32_t rev[kSpeculativeTreeMaxNodes];
                int len = 0;
                int cur = col;
                while (cur > 0 && cur < width && len < kSpeculativeTreeMaxNodes) {
                    rev[len++] = row_tree_ids[cur];
                    const int p = static_cast<int>(row_tree_parents[cur]);
                    if (p < 0 || p >= cur) { break; }
                    cur = p;
                }
                for (int i = 0; i < len; ++i) { sh_tree_ov[i] = rev[len - 1 - i]; }
                sh_tree_ov_len = len;
            }
            __syncthreads();
        }
        const SamplingConfig cfg    = configs[row];
        const std::int32_t* overlay = (tree_ids != nullptr && tree_parents != nullptr) ? sh_tree_ov : (drafts + row * k);
        const int overlay_len       = (tree_ids != nullptr && tree_parents != nullptr) ? sh_tree_ov_len : col;
        const int depth_pos         = tree_depths != nullptr
                                          ? static_cast<int>(tree_depths[static_cast<std::size_t>(row) * width + col])
                                          : col;
        const LogitT* column = logits + (static_cast<std::int64_t>(row) * width + col) * physical_rows;
        const float inv_temp = 1.0f / cfg.temperature;
        const SampleKey key  = sample_key(cfg, lengths[row] + depth_pos, kSamplePurposeDecode);
        const int position   = key.position;
        float floor_value    = no_floor;
        if (cfg.min_p > 0.0f) {
            const float top = speculative_exact_column_max(
                speculative_exact_slot(partials, row_stride, row, 0, width, col, chunks), chunks, scratch);
            const float scaled_top = __fmul_rn(top, inv_temp);
            floor_value            = scaled_top + __logf(cfg.min_p);
        }
        const int begin = chunk * kSamplerFullVocabChunkItems;
        const int end   = min(domain, begin + kSamplerFullVocabChunkItems);
        float best = -CUDART_INF_F;
        int best_v = INT_MAX;
        for (int v = begin + tid; v < end; v += kSamplerBlock) {
            const float x = sampling_adjusted_logit(logit_value(column[v]), v, cfg, overlay, overlay_len) * inv_temp;
            if (x < floor_value) { continue; }
            const float z = x + sampling_gumbel(cfg.seed, position, key.purpose, static_cast<unsigned>(v));
            if (sampling_better(z, v, best, best_v)) {
                best   = z;
                best_v = v;
            }
        }
        red_val[tid] = best;
        red_idx[tid] = best_v;
        __syncthreads();
        for (int s = kSamplerBlock / 2; s > 0; s >>= 1) {
            if (tid < s && sampling_better(red_val[tid + s], red_idx[tid + s], red_val[tid], red_idx[tid])) {
                red_val[tid] = red_val[tid + s];
                red_idx[tid] = red_idx[tid + s];
            }
            __syncthreads();
        }
        if (tid == 0) {
            speculative_exact_slot(partials, row_stride, row, 1, width, col, chunks)[chunk] =
                __float_as_uint(red_val[0]);
            speculative_exact_slot(partials, row_stride, row, 2, width, col, chunks)[chunk] =
                static_cast<unsigned int>(red_idx[0]);
        }
        __syncthreads(); // red_val / red_idx are reused by the next unit
    });
}

template <typename LogitT>
__launch_bounds__(kSamplerBlock) __global__ void speculative_coupled_finalize_kernel(
    const std::int32_t* drafts, const std::int32_t* extents, std::int32_t* lengths, std::int32_t* anchors,
    std::int32_t* tokens, std::int32_t* counts, std::int32_t* accepted, const SamplingConfig* configs, int domain,
    int k, unsigned long long* partials, std::size_t row_stride, int chunks) {
    const int row = static_cast<int>(blockIdx.x), width = k + 1;
    const int tid = static_cast<int>(threadIdx.x);
    const SamplingConfig cfg = configs[row];
    if (!speculative_coupled_row(cfg)) { return; }
    const int extent               = min(k, max(0, extents[row]));
    const int length               = lengths[row];
    const std::int32_t* row_drafts = drafts + row * k;
    __shared__ float red_val[kSamplerBlock];
    __shared__ int red_idx[kSamplerBlock];
    __shared__ int stop;
    __shared__ int produced;
    for (int col = 0; col <= extent; ++col) {
        const unsigned long long* zs  = speculative_exact_slot(partials, row_stride, row, 1, width, col, chunks);
        const unsigned long long* ids = speculative_exact_slot(partials, row_stride, row, 2, width, col, chunks);
        float best = -CUDART_INF_F;
        int best_v = INT_MAX;
        for (int c = tid; c < chunks; c += kSamplerBlock) {
            const float z = __uint_as_float(static_cast<unsigned int>(zs[c]));
            const int v   = static_cast<int>(static_cast<unsigned int>(ids[c]));
            if (sampling_better(z, v, best, best_v)) {
                best   = z;
                best_v = v;
            }
        }
        red_val[tid] = best;
        red_idx[tid] = best_v;
        __syncthreads();
        for (int s = kSamplerBlock / 2; s > 0; s >>= 1) {
            if (tid < s && sampling_better(red_val[tid + s], red_idx[tid + s], red_val[tid], red_idx[tid])) {
                red_val[tid] = red_val[tid + s];
                red_idx[tid] = red_idx[tid + s];
            }
            __syncthreads();
        }
        if (tid == 0) {
            // as sampling_full_vocab_kernel: no candidate at all (a row of non-finite logits) picks token 0
            const int t     = red_idx[0] == INT_MAX ? 0 : red_idx[0];
            const bool keep = col < extent && row_drafts[col] == t;
            tokens[row * width + col] = t;
            stop     = !keep;
            produced = col + 1;
        }
        __syncthreads();
        if (stop) { break; }
    }
    if (tid == 0) {
        counts[row]   = produced;
        accepted[row] = produced - 1;
        anchors[row]  = tokens[row * width + produced - 1];
        lengths[row]  = length + produced;
        for (int i = produced; i < width; ++i) { tokens[row * width + i] = 0; }
        if (cfg.token_counts) {
            for (int i = 0; i < produced; ++i) {
                const int token = tokens[row * width + i];
                if (token >= 0 && token < domain) { atomicAdd(cfg.token_counts + token, 1); }
            }
        }
    }
}

template <typename LogitT>
__launch_bounds__(kSamplerBlock) __global__ void speculative_accept_greedy_drafts_kernel(
    const std::int32_t* target_tokens, const LogitT* logits, const std::int32_t* drafts,
    const std::int32_t* current_extents, std::int32_t* lengths, std::int32_t* anchors,
    std::int32_t* licensed_tokens, std::int32_t* licensed_counts, std::int32_t* accepted,
    const SamplingConfig* configs, std::int32_t token_domain, std::int32_t physical_rows,
    std::int32_t k, const std::int32_t* draft_dist_ids = nullptr,
    const float* draft_dist_probs = nullptr, const float* draft_chosen_prob = nullptr,
    std::int32_t draft_top_k = 0, const std::int32_t* prepared_targets = nullptr) {
    const int tid                   = threadIdx.x;
    const int row                   = static_cast<int>(blockIdx.x);
    const int cols                  = k + 1;
    int extent                      = current_extents[row];
    extent                          = extent < 0 ? 0 : (extent > k ? k : extent);
    const SamplingConfig cfg        = configs[row];
    if (sampling_wide(cfg)) { return; }
    const std::int32_t* row_targets = target_tokens + row * cols;
    const std::int32_t* row_drafts  = drafts + row * k;
    std::int32_t* row_tokens        = licensed_tokens + row * cols;
    const LogitT* row_logits =
        logits + static_cast<std::int64_t>(row) * cols * physical_rows;

    if (!(cfg.temperature > 0.0f)) {
        if (tid == 0) {
            const bool has_pen = speculative_has_penalties(cfg);
            const std::int32_t* row_src =
                (has_pen && prepared_targets != nullptr) ? (prepared_targets + row * cols) : row_targets;
            int a = 0;
            while (a < extent && row_src[a] == row_drafts[a]) { ++a; }
            const int t_star = row_src[a];

            for (int i = 0; i <= k; ++i) { row_tokens[i] = 0; }
            for (int i = 0; i < a; ++i) { row_tokens[i] = row_drafts[i]; }
            row_tokens[a] = t_star;

            const int produced   = a + 1;
            licensed_counts[row] = produced;
            accepted[row]        = a;
            anchors[row]         = t_star;
            lengths[row] += produced;
            if (cfg.token_counts != nullptr && has_pen) {
                for (int i = 0; i < produced; ++i) {
                    if (row_tokens[i] >= 0) { atomicAdd(&cfg.token_counts[row_tokens[i]], 1); }
                }
            }
        }
        return;
    }

    __shared__ float red_val[kSamplerBlock];
    __shared__ int red_idx[kSamplerBlock];
    __shared__ float cand_val[kSamplerCandidateCap];
    __shared__ int cand_idx[kSamplerCandidateCap];
    __shared__ float prob[kSamplerCandidateCap];
    __shared__ SamplingFallbackStorage fallback_storage;
    __shared__ int n_support;
    __shared__ int a_sh;
    __shared__ int done_sh;
    __shared__ int tstar_sh;
    __shared__ int L_sh;

    const int partial_blocks = div_up(token_domain, kSamplerPartialTileItems);
    const int group_count    = sampler_group_count(partial_blocks);
    // No-op when the scratch/group path owns this shape.
    if (sampler_multiblock_ok(token_domain, cols, partial_blocks, group_count)) { return; }

    if (tid == 0) {
        a_sh     = 0;
        done_sh  = 0;
        tstar_sh = 0;
        L_sh     = lengths[row];
    }
    __syncthreads();

    for (int i = 0; i <= extent; ++i) {
        // Column i is only reached when drafts[0..i-1] were all accepted, so the
        // round-local penalty overlay for this column is exactly those i drafts.
        const std::int64_t base = static_cast<std::int64_t>(i) * physical_rows;
        if (token_domain <= kSamplerTileItems) {
            sampling_build_truncated_small(row_logits, base, token_domain, cfg, red_val, red_idx,
                                           cand_val, cand_idx, prob, &n_support, row_drafts, i);
        } else {
            sampling_build_truncated_block_fast(row_logits, base, token_domain, cfg,
                                                &fallback_storage, cand_val, cand_idx, prob,
                                                &n_support, row_drafts, i);
        }
        if (tid == 0 && done_sh == 0) {
            const int L = L_sh;
            if (i < extent) {
                const int d = row_drafts[i];
                float pd    = 0.0f;
                for (int j = 0; j < n_support; ++j) {
                    if (cand_idx[j] == d) {
                        pd = prob[j];
                        break;
                    }
                }
                const bool has_q = draft_chosen_prob != nullptr && draft_dist_ids != nullptr &&
                                   draft_dist_probs != nullptr && draft_top_k > 0 &&
                                   draft_chosen_prob[row * k + i] > 0.0f;
                const std::int32_t* col_q_ids = has_q ? draft_dist_ids + (static_cast<std::int64_t>(row) * k + i) * draft_top_k : nullptr;
                const float* col_q_probs      = has_q ? draft_dist_probs + (static_cast<std::int64_t>(row) * k + i) * draft_top_k : nullptr;
                const float qd = has_q ? speculative_draft_q_prob(col_q_ids, col_q_probs, draft_top_k, d) : 0.0f;
                const float accept_p = (has_q && qd > 0.0f) ? (pd >= qd ? 1.0f : (pd / qd)) : pd;
                const float u =
                    sampling_uniform(cfg.seed, L + i + 1, kSamplePurposeSpeculativeAccept, 0u);
                if (u < accept_p) {
                    a_sh = i + 1; // accept drafts[i], keep verifying
                } else {
                    const float ur = sampling_uniform(cfg.seed, L + i + 1,
                                                      kSamplePurposeSpeculativeCorrection, 0u);
                    tstar_sh = (has_q && qd > 0.0f)
                        ? speculative_sample_residual_support(cand_idx, prob, n_support, col_q_ids, col_q_probs, draft_top_k, d, ur)
                        : sampling_pick_from_support(cand_idx, prob, n_support, d, ur);
                    done_sh = 1;
                }
            } else {
                // Every draft accepted: bonus token from the last verify column.
                const float u =
                    sampling_uniform(cfg.seed, L + extent + 1, kSamplePurposeSpeculativeBonus, 0u);
                tstar_sh = sampling_pick_from_support(cand_idx, prob, n_support, -1, u);
                done_sh  = 1;
            }
        }
        __syncthreads();
        if (done_sh) { break; }
    }

    if (tid == 0) {
        const int a     = a_sh;
        const int tstar = tstar_sh;
        const int L     = L_sh;

        for (int i = 0; i <= k; ++i) { row_tokens[i] = 0; }
        for (int i = 0; i < a; ++i) { row_tokens[i] = row_drafts[i]; }
        row_tokens[a] = tstar;

        const int produced   = a + 1;
        licensed_counts[row] = produced;
        accepted[row]        = a;
        anchors[row]         = tstar;
        lengths[row]         = L + produced;
        if (cfg.token_counts != nullptr) {
            for (int i = 0; i < produced; ++i) { atomicAdd(&cfg.token_counts[row_tokens[i]], 1); }
        }
    }
}

// Candidate tiles of every verification column a bounded-candidate row licenses, walked
// by a resident grid over [batch][cols][partial] (see sampling_for_each_unit).
inline constexpr int kSpecPartialSubItems  = kSamplerGroupTileItems;
inline constexpr int kSpecPartialSubTiles  = 4;
inline constexpr int kSpecPartialTileItems = kSpecPartialSubItems * kSpecPartialSubTiles;

// Multi-block partial top-K for narrow truncated stochastic rows (`top_k <= 64`).
// Scans 8192-logit chunks in 4 sub-tiles of 2048 using vectorized uint4 BF16 loads
// and threshold pruning against the current CTA top-K floor (`sh_best[cap - 1]`).
template <typename LogitT>
__launch_bounds__(kSamplerBlock) __global__ void speculative_sampling_partial_topk_kernel(
    const LogitT* logits, const std::int32_t* drafts, const std::int32_t* current_extents,
    const SamplingConfig* configs, std::int32_t token_domain, std::int32_t physical_rows,
    std::int32_t cols, std::int32_t k, std::int32_t batch, SamplingWorkspace workspace,
    std::size_t workspace_row_stride, const std::int32_t* tree_ids = nullptr,
    const std::int8_t* tree_parents = nullptr) {
    union SortStorage {
        typename SamplingGroupSort::TempStorage full;
        typename SamplingPartialSort::TempStorage tiny;
    };
    __shared__ SortStorage sort_storage;
    __shared__ SamplingRowAdmission rows;
    __shared__ unsigned long long sh_best[kSamplerCandidateCap];
    __shared__ unsigned long long sh_cand[kSamplerPartialTileItems];
    __shared__ int sh_hits;
    __shared__ std::int32_t sh_tree_ov[kSpeculativeTreeMaxNodes];
    __shared__ int sh_tree_ov_len;
    const auto candidate_route = [&](int row) {
        const SamplingConfig& cfg = configs[row];
        return cfg.temperature > 0.0f && !sampling_wide(cfg) && token_domain > kSamplerTileItems;
    };
    const int spec_chunks = div_up(token_domain, kSpecPartialTileItems);
    // Columns past a row's extent (clamped to [0, k]) are not verified; col <= k always.
    sampling_for_each_unit(rows, batch, cols, spec_chunks, current_extents, candidate_route,
                           [&](int row, int col, int partial) {
        const int tid                         = static_cast<int>(threadIdx.x);
        if (tree_ids != nullptr && tree_parents != nullptr) {
            if (tid == 0) {
                const std::int32_t* row_tree_ids    = tree_ids + static_cast<std::size_t>(row) * cols;
                const std::int8_t* row_tree_parents = tree_parents + static_cast<std::size_t>(row) * cols;
                std::int32_t rev[kSpeculativeTreeMaxNodes];
                int len = 0;
                int cur = col;
                while (cur > 0 && cur < cols && len < kSpeculativeTreeMaxNodes) {
                    rev[len++] = row_tree_ids[cur];
                    const int p = static_cast<int>(row_tree_parents[cur]);
                    if (p < 0 || p >= cur) { break; }
                    cur = p;
                }
                for (int i = 0; i < len; ++i) { sh_tree_ov[i] = rev[len - 1 - i]; }
                sh_tree_ov_len = len;
            }
            __syncthreads();
        }
        const SamplingConfig cfg              = configs[row];
        const SamplingWorkspace row_workspace = speculative_workspace_row(workspace, workspace_row_stride, row);
        if (partial == 0 && tid == 0) {
            row_workspace.group_done[col] = 0;
        }

        const int cap                   = sampling_candidate_cap(cfg, token_domain);
        const int partial_begin         = partial * kSpecPartialTileItems;
        const int partial_end           = min(token_domain, partial_begin + kSpecPartialTileItems);
        const LogitT* col_logits        = logits + (static_cast<std::int64_t>(row) * cols + col) * physical_rows;
        const std::int32_t* row_drafts  = (tree_ids != nullptr && tree_parents != nullptr) ? sh_tree_ov : (drafts + row * k);
        const int overlay_len           = (tree_ids != nullptr && tree_parents != nullptr) ? sh_tree_ov_len : col;
        const bool plain_bf16 =
            std::is_same_v<LogitT, __nv_bfloat16> &&
            ((reinterpret_cast<std::uintptr_t>(col_logits) & 15u) == 0) &&
            cfg.logit_bias == nullptr && cfg.token_bitmask == nullptr &&
            cfg.suppressed_count == 0 && cfg.presence_penalty == 0.0f &&
            cfg.frequency_penalty == 0.0f && cfg.repetition_penalty == 1.0f;

        if (tid < cap) { sh_best[tid] = 0ull; }
        __syncthreads();

        for (int sub = 0; sub < kSpecPartialSubTiles; ++sub) {
            const int sub_begin = partial_begin + sub * kSpecPartialSubItems;
            if (sub_begin >= partial_end) { break; }
            const int v0                        = sub_begin + tid * kSamplerGroupItemsPerThread;
            const unsigned long long thresh_key = (sub > 0) ? sh_best[cap - 1] : 0ull;
            const float thresh_f =
                (thresh_key != 0ull) ? sampling_key_float(thresh_key) : -CUDART_INF_F;
            const bool have_thresh = (sub > 0) && (thresh_key != 0ull) && isfinite(thresh_f);

            unsigned long long keys[kSamplerGroupItemsPerThread];
            bool any_gt = false;
            if constexpr (std::is_same_v<LogitT, __nv_bfloat16>) {
                if (plain_bf16 && (v0 + 7) < partial_end) {
                    const uint4 packed = *reinterpret_cast<const uint4*>(col_logits + v0);
                    const auto* pairs  = reinterpret_cast<const __nv_bfloat162*>(&packed);
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const float2 f2 = __bfloat1622float2(pairs[p]);
                        const int id0   = v0 + 2 * p;
                        const int id1   = id0 + 1;
                        if (have_thresh) {
                            const unsigned long long k0 =
                                (!(f2.x < thresh_f) && isfinite(f2.x))
                                    ? sampling_sort_key(f2.x, id0)
                                    : 0ull;
                            const unsigned long long k1 =
                                (!(f2.y < thresh_f) && isfinite(f2.y))
                                    ? sampling_sort_key(f2.y, id1)
                                    : 0ull;
                            keys[2 * p]     = (k0 > thresh_key) ? k0 : 0ull;
                            keys[2 * p + 1] = (k1 > thresh_key) ? k1 : 0ull;
                        } else {
                            keys[2 * p]     = isfinite(f2.x) ? sampling_sort_key(f2.x, id0) : 0ull;
                            keys[2 * p + 1] = isfinite(f2.y) ? sampling_sort_key(f2.y, id1) : 0ull;
                        }
                        if (keys[2 * p] != 0ull || keys[2 * p + 1] != 0ull) { any_gt = true; }
                    }
                } else {
#pragma unroll
                    for (int item = 0; item < kSamplerGroupItemsPerThread; ++item) {
                        const int v = v0 + item;
                        if (v < partial_end) {
                            const float x = sampling_adjusted_logit(
                                logit_value(col_logits[v]), v, cfg, row_drafts, overlay_len);
                            const unsigned long long ky =
                                isfinite(x) ? sampling_sort_key(x, v) : 0ull;
                            keys[item] = (!have_thresh || ky > thresh_key) ? ky : 0ull;
                            if (keys[item] != 0ull) { any_gt = true; }
                        } else {
                            keys[item] = 0ull;
                        }
                    }
                }
            } else {
#pragma unroll
                for (int item = 0; item < kSamplerGroupItemsPerThread; ++item) {
                    const int v = v0 + item;
                    if (v < partial_end) {
                        const float x = sampling_adjusted_logit(
                            logit_value(col_logits[v]), v, cfg, row_drafts, overlay_len);
                        const unsigned long long ky =
                            isfinite(x) ? sampling_sort_key(x, v) : 0ull;
                        keys[item] = (!have_thresh || ky > thresh_key) ? ky : 0ull;
                        if (keys[item] != 0ull) { any_gt = true; }
                    } else {
                        keys[item] = 0ull;
                    }
                }
            }

            if (__syncthreads_or(any_gt ? 1 : 0) == 0) { continue; }

            if (sub == 0) {
                SamplingGroupSort(sort_storage.full).Sort(keys, SamplingKeyGreater{});
#pragma unroll
                for (int item = 0; item < kSamplerGroupItemsPerThread; ++item) {
                    const int rank = tid * kSamplerGroupItemsPerThread + item;
                    if (rank < cap) { sh_best[rank] = keys[item]; }
                }
                __syncthreads();
            } else {
                if (tid == 0) { sh_hits = 0; }
                __syncthreads();
#pragma unroll
                for (int item = 0; item < kSamplerGroupItemsPerThread; ++item) {
                    if (keys[item] != 0ull) {
                        const int pos = atomicAdd(&sh_hits, 1);
                        if (cap + pos < kSamplerPartialTileItems) { sh_cand[cap + pos] = keys[item]; }
                    }
                }
                __syncthreads();
                const int total_hits = sh_hits;
                if (cap + total_hits <= kSamplerPartialTileItems) {
                    if (tid < cap) { sh_cand[tid] = sh_best[tid]; }
                    __syncthreads();
                    const int n_total = cap + total_hits;
                    unsigned long long tiny_arr[2];
                    tiny_arr[0] = (2 * tid < n_total) ? sh_cand[2 * tid] : 0ull;
                    tiny_arr[1] = (2 * tid + 1 < n_total) ? sh_cand[2 * tid + 1] : 0ull;
                    SamplingPartialSort(sort_storage.tiny).Sort(tiny_arr, SamplingKeyGreater{});
                    if (2 * tid < cap) { sh_best[2 * tid] = tiny_arr[0]; }
                    if (2 * tid + 1 < cap) { sh_best[2 * tid + 1] = tiny_arr[1]; }
                    __syncthreads();
                } else {
                    SamplingGroupSort(sort_storage.full).Sort(keys, SamplingKeyGreater{});
                    if (tid < cap) { sh_cand[tid] = sh_best[tid]; }
#pragma unroll
                    for (int item = 0; item < kSamplerGroupItemsPerThread; ++item) {
                        const int rank = tid * kSamplerGroupItemsPerThread + item;
                        if (rank < cap) { sh_cand[cap + rank] = keys[item]; }
                    }
                    __syncthreads();
                    unsigned long long tiny_arr[2];
                    tiny_arr[0] = (2 * tid < 2 * cap) ? sh_cand[2 * tid] : 0ull;
                    tiny_arr[1] = (2 * tid + 1 < 2 * cap) ? sh_cand[2 * tid + 1] : 0ull;
                    SamplingPartialSort(sort_storage.tiny).Sort(tiny_arr, SamplingKeyGreater{});
                    if (2 * tid < cap) { sh_best[2 * tid] = tiny_arr[0]; }
                    if (2 * tid + 1 < cap) { sh_best[2 * tid + 1] = tiny_arr[1]; }
                    __syncthreads();
                }
            }
        }

        if (tid < cap) {
            const int off                   = sampling_partial_offset(row_workspace, col, partial, tid);
            row_workspace.partial_keys[off] = sh_best[tid];
        }
        __syncthreads(); // sort_storage & sh_best reused by next unit
    });
}

// Builds truncated top-K support distributions for every active (row, col) in parallel.
// When `group_count == 1` (vocab <= 262,144 with 8192-item partials), each column finishes
// in one direct merge without group barriers or extra global rounds.
__launch_bounds__(kSamplerGroupBlock) __global__ void speculative_sampling_build_dist_kernel(
    const std::int32_t* current_extents, const SamplingConfig* configs, std::int32_t token_domain,
    std::int32_t cols, std::int32_t partial_blocks, std::int32_t group_count,
    SamplingWorkspace workspace, std::size_t workspace_row_stride) {
    const int row   = static_cast<int>(blockIdx.z);
    const int group = static_cast<int>(blockIdx.x);
    const int col   = static_cast<int>(blockIdx.y);
    const int tid   = static_cast<int>(threadIdx.x);
    const int k     = cols - 1;
    int extent      = current_extents[row];
    extent          = extent < 0 ? 0 : (extent > k ? k : extent);
    if (col > extent) { return; }
    const SamplingConfig cfg = configs[row];
    if (!(cfg.temperature > 0.0f) || sampling_wide(cfg) || token_domain <= kSamplerTileItems) { return; }

    workspace = speculative_workspace_row(workspace, workspace_row_stride, row);

    __shared__ typename SamplingGroupSort::TempStorage sort_storage;
    __shared__ unsigned long long cand_keys[kSamplerCandidateCap];
    __shared__ float cand_val[kSamplerCandidateCap];
    __shared__ int cand_idx[kSamplerCandidateCap];
    __shared__ float prob[kSamplerCandidateCap];
    __shared__ int n_support;
    __shared__ int sh_valid_cap;
    __shared__ int is_last_group;
    unsigned long long keys[kSamplerGroupItemsPerThread];

    const int cap = sampling_candidate_cap(cfg, token_domain);
    const auto finish_column = [&]() {
#pragma unroll
        for (int item = 0; item < kSamplerGroupItemsPerThread; ++item) {
            const int rank = tid * kSamplerGroupItemsPerThread + item;
            if (rank < cap) { cand_keys[rank] = keys[item]; }
        }
        __syncthreads();
        if (tid < cap && cand_keys[tid] != 0ull) {
            cand_val[tid] = sampling_key_float(cand_keys[tid]);
            cand_idx[tid] = sampling_key_index(cand_keys[tid]);
        }
        if (tid == 0) {
            int vc = 0;
            while (vc < cap && cand_keys[vc] != 0ull) { ++vc; }
            if (vc == 0) {
                cand_val[0] = 0.0f;
                cand_idx[0] = 0;
                vc          = 1;
            }
            sh_valid_cap = vc;
        }
        __syncthreads();

        sampling_normalize_support(cfg, cand_val, cand_idx, prob, &n_support, sh_valid_cap);

        if (tid == 0) {
            workspace.dist_support[col] = n_support;
            for (int j = 0; j < n_support; ++j) {
                const int off            = sampling_dist_offset(col, j);
                workspace.dist_idx[off]  = cand_idx[j];
                workspace.dist_prob[off] = prob[j];
            }
        }
    };

    if (group_count == 1) {
        const int total_n = partial_blocks * cap;
#pragma unroll
        for (int item = 0; item < kSamplerGroupItemsPerThread; ++item) {
            const int p = item * blockDim.x + tid;
            if (p < total_n) {
                const int partial = p / cap;
                const int j       = p - partial * cap;
                keys[item]        = workspace.partial_keys[sampling_partial_offset(workspace, col, partial, j)];
            } else {
                keys[item] = 0ull;
            }
        }
        SamplingGroupSort(sort_storage).Sort(keys, SamplingKeyGreater{});
        finish_column();
        return;
    }

    const int group_begin = group * kSamplerPartialsPerGroup;
    int group_partials    = partial_blocks - group_begin;
    if (group_partials < 0) { group_partials = 0; }
    if (group_partials > kSamplerPartialsPerGroup) { group_partials = kSamplerPartialsPerGroup; }
    const int group_n = group_partials * cap;
#pragma unroll
    for (int item = 0; item < kSamplerGroupItemsPerThread; ++item) {
        const int p = item * blockDim.x + tid;
        if (p < group_n) {
            const int partial = group_begin + p / cap;
            const int j       = p - (p / cap) * cap;
            const int off     = sampling_partial_offset(workspace, col, partial, j);
            keys[item]        = workspace.partial_keys[off];
        } else {
            keys[item] = 0ull;
        }
    }
    SamplingGroupSort(sort_storage).Sort(keys, SamplingKeyGreater{});

#pragma unroll
    for (int item = 0; item < kSamplerGroupItemsPerThread; ++item) {
        const int rank = tid * kSamplerGroupItemsPerThread + item;
        if (rank < cap) {
            const int out_off =
                sampling_partial_offset(workspace, col, partial_blocks + group, rank);
            workspace.partial_keys[out_off] = keys[item];
        }
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence();
        const int done = atomicAdd(&workspace.group_done[col], 1) + 1;
        is_last_group  = (done == group_count) ? 1 : 0;
    }
    __syncthreads();
    if (!is_last_group) { return; }

    const int final_n = group_count * cap;
#pragma unroll
    for (int item = 0; item < kSamplerGroupItemsPerThread; ++item) {
        const int p = item * blockDim.x + tid;
        if (p < final_n) {
            const int partial = partial_blocks + p / cap;
            const int j       = p - (p / cap) * cap;
            const int off     = sampling_partial_offset(workspace, col, partial, j);
            keys[item]        = workspace.partial_keys[off];
        } else {
            keys[item] = 0ull;
        }
    }
    SamplingGroupSort(sort_storage).Sort(keys, SamplingKeyGreater{});
    finish_column();
    if (tid == 0) { workspace.group_done[col] = 0; }
}

// Per-row sequential speculative accept + residual resample + bonus walk over prebuilt top-K
// distributions (and greedy fallback for mixed batches).
template <typename LogitT>
__launch_bounds__(kSamplerBlock) __global__ void speculative_prepare_greedy_penalty_targets_kernel(
    const LogitT* __restrict__ logits, const std::int32_t* __restrict__ drafts,
    const std::int32_t* __restrict__ current_extents, std::int32_t* __restrict__ out_targets,
    const SamplingConfig* configs, std::int32_t token_domain, std::int32_t physical_rows,
    std::int32_t k) {
    const int col = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const SamplingConfig cfg = configs[row];
    if (cfg.temperature > 0.0f || !speculative_has_penalties(cfg)) { return; }
    const int cols   = k + 1;
    int extent       = current_extents[row];
    extent           = extent < 0 ? 0 : (extent > k ? k : extent);
    if (col > extent) { return; }
    const std::int32_t* row_drafts = drafts + row * k;
    const LogitT* column = logits + (static_cast<std::int64_t>(row) * cols + col) * physical_rows;
    __shared__ unsigned long long warp_keys[kSamplerBlock / 32];
    unsigned long long best = 0ull;
    for (int v = static_cast<int>(threadIdx.x); v < token_domain; v += blockDim.x) {
        const float x = sampling_adjusted_logit(logit_value(column[v]), v, cfg, row_drafts, col);
        const unsigned long long key = isfinite(x) ? sampling_sort_key(x, v) : 0ull;
        if (key > best) { best = key; }
    }
    best = sampling_block_max_key(best, warp_keys);
    if (threadIdx.x == 0) {
        const int picked = best != 0ull ? sampling_key_index(best) : 0;
        out_targets[row * cols + col] = picked;
    }
}

__launch_bounds__(32) __global__ void speculative_sampling_accept_topk_kernel(
    const std::int32_t* target_tokens, const std::int32_t* drafts,
    const std::int32_t* current_extents, std::int32_t* lengths, std::int32_t* anchors,
    std::int32_t* licensed_tokens, std::int32_t* licensed_counts, std::int32_t* accepted,
    const SamplingConfig* configs, std::int32_t token_domain, std::int32_t cols,
    SamplingWorkspace workspace, std::size_t workspace_row_stride,
    const std::int32_t* draft_dist_ids = nullptr, const float* draft_dist_probs = nullptr,
    const float* draft_chosen_prob = nullptr, std::int32_t draft_top_k = 0,
    const std::int32_t* prepared_targets = nullptr) {
    if (threadIdx.x != 0) { return; }
    const int row   = static_cast<int>(blockIdx.x);
    const int k     = cols - 1;
    int extent      = current_extents[row];
    extent          = extent < 0 ? 0 : (extent > k ? k : extent);
    const SamplingConfig cfg = configs[row];
    if (sampling_wide(cfg) || token_domain <= kSamplerTileItems) { return; }
    const std::int32_t* row_targets = target_tokens + row * cols;
    const std::int32_t* row_drafts  = drafts + row * k;
    std::int32_t* row_tokens        = licensed_tokens + row * cols;

    if (!(cfg.temperature > 0.0f)) {
        const bool has_pen = speculative_has_penalties(cfg);
        const std::int32_t* row_src =
            (has_pen && prepared_targets != nullptr) ? (prepared_targets + row * cols) : row_targets;
        int a = 0;
        while (a < extent && row_src[a] == row_drafts[a]) { ++a; }
        const int t_star = row_src[a];
        for (int i = 0; i <= k; ++i) { row_tokens[i] = 0; }
        for (int i = 0; i < a; ++i) { row_tokens[i] = row_drafts[i]; }
        row_tokens[a]        = t_star;
        const int produced   = a + 1;
        licensed_counts[row] = produced;
        accepted[row]        = a;
        anchors[row]         = t_star;
        lengths[row] += produced;
        if (cfg.token_counts != nullptr && has_pen) {
            for (int i = 0; i < produced; ++i) {
                if (row_tokens[i] >= 0) { atomicAdd(&cfg.token_counts[row_tokens[i]], 1); }
            }
        }
        return;
    }

    workspace   = speculative_workspace_row(workspace, workspace_row_stride, row);
    const int L = lengths[row];
    int a       = 0;
    int tstar   = 0;
    for (int i = 0; i <= extent; ++i) {
        const int n            = workspace.dist_support[i];
        const int* dist_idx    = workspace.dist_idx + sampling_dist_offset(i, 0);
        const float* dist_prob = workspace.dist_prob + sampling_dist_offset(i, 0);
        if (i < extent) {
            const int d = row_drafts[i];
            float pd    = 0.0f;
            for (int j = 0; j < n; ++j) {
                if (dist_idx[j] == d) {
                    pd = dist_prob[j];
                    break;
                }
            }
            const bool has_q = draft_chosen_prob != nullptr && draft_dist_ids != nullptr &&
                               draft_dist_probs != nullptr && draft_top_k > 0 &&
                               draft_chosen_prob[row * k + i] > 0.0f;
            const std::int32_t* col_q_ids =
                has_q ? draft_dist_ids + (static_cast<std::int64_t>(row) * k + i) * draft_top_k
                      : nullptr;
            const float* col_q_probs =
                has_q ? draft_dist_probs + (static_cast<std::int64_t>(row) * k + i) * draft_top_k
                      : nullptr;
            const float qd =
                has_q ? speculative_draft_q_prob(col_q_ids, col_q_probs, draft_top_k, d) : 0.0f;
            const float accept_p = (has_q && qd > 0.0f) ? (pd >= qd ? 1.0f : (pd / qd)) : pd;
            const float u =
                sampling_uniform(cfg.seed, L + i + 1, kSamplePurposeSpeculativeAccept, 0u);
            if (u < accept_p) {
                a = i + 1;
                continue;
            }
            const float ur =
                sampling_uniform(cfg.seed, L + i + 1, kSamplePurposeSpeculativeCorrection, 0u);
            tstar = (has_q && qd > 0.0f)
                        ? speculative_sample_residual_support(
                              dist_idx, dist_prob, n, col_q_ids, col_q_probs, draft_top_k, d, ur)
                        : sampling_pick_from_support(dist_idx, dist_prob, n, d, ur);
            break;
        }
        const float u =
            sampling_uniform(cfg.seed, L + extent + 1, kSamplePurposeSpeculativeBonus, 0u);
        tstar = sampling_pick_from_support(dist_idx, dist_prob, n, -1, u);
    }
    for (int i = 0; i <= k; ++i) { row_tokens[i] = 0; }
    for (int i = 0; i < a; ++i) { row_tokens[i] = row_drafts[i]; }
    row_tokens[a]        = tstar;
    const int produced   = a + 1;
    licensed_counts[row] = produced;
    accepted[row]        = a;
    anchors[row]         = tstar;
    lengths[row]         = L + produced;
    if (cfg.token_counts != nullptr) {
        for (int i = 0; i < produced; ++i) {
            if (row_tokens[i] >= 0) { atomicAdd(&cfg.token_counts[row_tokens[i]], 1); }
        }
    }
}

// Deadlock-free 1-warp-per-verify-column speculative acceptance over prebuilt top-K support
// (SM120 uniform warp collectives: every __shfl_* and __ballot_sync is executed by all 32 lanes).
__launch_bounds__(512) __global__ void speculative_sampling_accept_topk_warp_kernel(
    const std::int32_t* target_tokens, const std::int32_t* drafts,
    const std::int32_t* current_extents, std::int32_t* lengths, std::int32_t* anchors,
    std::int32_t* licensed_tokens, std::int32_t* licensed_counts, std::int32_t* accepted,
    const SamplingConfig* configs, std::int32_t token_domain, std::int32_t cols,
    SamplingWorkspace workspace, std::size_t workspace_row_stride,
    const std::int32_t* draft_dist_ids = nullptr, const float* draft_dist_probs = nullptr,
    const float* draft_chosen_prob = nullptr, std::int32_t draft_top_k = 0,
    const std::int32_t* prepared_targets = nullptr) {
    const int row            = static_cast<int>(blockIdx.x);
    const SamplingConfig cfg = configs[row];
    if (sampling_wide(cfg) || token_domain <= kSamplerTileItems) { return; }

    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int num_warps  = static_cast<int>(blockDim.x) >> 5;
    const int k          = cols - 1;
    int extent           = current_extents[row];
    extent               = extent < 0 ? 0 : (extent > k ? k : extent);

    const std::int32_t* row_targets = target_tokens + row * cols;
    const std::int32_t* row_drafts  = drafts + row * k;
    std::int32_t* row_tokens        = licensed_tokens + row * cols;

    __shared__ int sh_rejected[kSamplerMaxColumns];
    __shared__ int sh_terminal[kSamplerMaxColumns];

    if (!(cfg.temperature > 0.0f)) {
        if (warp == 0) {
            const bool has_pen = speculative_has_penalties(cfg);
            if (lane == 0) {
                const std::int32_t* row_src =
                    (has_pen && prepared_targets != nullptr) ? (prepared_targets + row * cols)
                                                             : row_targets;
                int a = 0;
                while (a < extent && row_src[a] == row_drafts[a]) { ++a; }
                sh_rejected[0] = a;
                sh_terminal[0] = row_src[a];
            }
            __syncwarp();
            const int a      = sh_rejected[0];
            const int t_star = sh_terminal[0];
            for (int i = lane; i <= k; i += 32) {
                row_tokens[i] = (i < a) ? row_drafts[i] : ((i == a) ? t_star : 0);
            }
            const int produced = a + 1;
            if (lane == 0) {
                licensed_counts[row] = produced;
                accepted[row]        = a;
                anchors[row]         = t_star;
                lengths[row] += produced;
            }
            if (cfg.token_counts != nullptr && has_pen) {
                __syncwarp();
                for (int i = lane; i < produced; i += 32) {
                    const int tok = row_tokens[i];
                    if (tok >= 0) { atomicAdd(&cfg.token_counts[tok], 1); }
                }
            }
        }
        return;
    }

    for (int i = tid; i <= extent; i += static_cast<int>(blockDim.x)) {
        sh_rejected[i] = 0;
        sh_terminal[i] = 0;
    }
    __syncthreads();

    workspace   = speculative_workspace_row(workspace, workspace_row_stride, row);
    const int L = lengths[row];

    for (int col = warp; col <= extent; col += num_warps) {
        const int n            = workspace.dist_support[col];
        const int* dist_idx    = workspace.dist_idx + sampling_dist_offset(col, 0);
        const float* dist_prob = workspace.dist_prob + sampling_dist_offset(col, 0);

        const int idx0 = (lane < n) ? dist_idx[lane] : INT_MAX;
        const int idx1 = (lane + 32 < n) ? dist_idx[lane + 32] : INT_MAX;
        const float p0 = (lane < n) ? dist_prob[lane] : 0.0f;
        const float p1 = (lane + 32 < n) ? dist_prob[lane + 32] : 0.0f;

        bool reject = false;
        int purpose = kSamplePurposeSpeculativeBonus;
        float w0    = p0;
        float w1    = p1;

        if (col < extent) {
            const int d    = row_drafts[col];
            float pd       = ((idx0 == d) ? p0 : 0.0f) + ((idx1 == d) ? p1 : 0.0f);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                pd += __shfl_xor_sync(0xffffffffu, pd, off);
            }
            const bool has_q = draft_chosen_prob != nullptr && draft_dist_ids != nullptr &&
                               draft_dist_probs != nullptr && draft_top_k > 0 &&
                               draft_chosen_prob[row * k + col] > 0.0f;
            const std::int32_t* col_q_ids =
                has_q ? draft_dist_ids + (static_cast<std::int64_t>(row) * k + col) * draft_top_k
                      : nullptr;
            const float* col_q_probs =
                has_q ? draft_dist_probs + (static_cast<std::int64_t>(row) * k + col) * draft_top_k
                      : nullptr;
            float qd = 0.0f;
            if (has_q) {
                for (int qb = 0; qb < draft_top_k; qb += 32) {
                    const int q_id_l   = (qb + lane < draft_top_k) ? col_q_ids[qb + lane] : -1;
                    const float q_pr_l = (qb + lane < draft_top_k && q_id_l >= 0)
                                             ? col_q_probs[qb + lane]
                                             : 0.0f;
                    float qd_chunk     = (q_id_l == d) ? q_pr_l : 0.0f;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        qd_chunk += __shfl_xor_sync(0xffffffffu, qd_chunk, off);
                    }
                    qd += qd_chunk;
                }
            }
            const float accept_p = (has_q && qd > 0.0f) ? (pd >= qd ? 1.0f : (pd / qd)) : pd;
            const float u =
                sampling_uniform(cfg.seed, L + col + 1, kSamplePurposeSpeculativeAccept, 0u);
            reject = !(u < accept_p);
            if (reject) {
                purpose = kSamplePurposeSpeculativeCorrection;
                if (has_q && qd > 0.0f) {
                    float qt0 = 0.0f;
                    float qt1 = 0.0f;
                    if (draft_top_k <= 16) {
                        const int q_id_l   = (lane < draft_top_k) ? col_q_ids[lane] : -1;
                        const float q_pr_l = (lane < draft_top_k && q_id_l >= 0)
                                                 ? col_q_probs[lane]
                                                 : 0.0f;
#pragma unroll
                        for (int c = 0; c < 16; ++c) {
                            const int id_b   = __shfl_sync(0xffffffffu, q_id_l, c);
                            const float pr_b = __shfl_sync(0xffffffffu, q_pr_l, c);
                            if (id_b >= 0) {
                                if (lane < n && idx0 == id_b) { qt0 += pr_b; }
                                if (lane + 32 < n && idx1 == id_b) { qt1 += pr_b; }
                            }
                        }
                    } else {
                        for (int qb = 0; qb < draft_top_k; qb += 32) {
                            const int q_id_l =
                                (qb + lane < draft_top_k) ? col_q_ids[qb + lane] : -1;
                            const float q_pr_l = (qb + lane < draft_top_k && q_id_l >= 0)
                                                     ? col_q_probs[qb + lane]
                                                     : 0.0f;
#pragma unroll
                            for (int c = 0; c < 32; ++c) {
                                const int id_b   = __shfl_sync(0xffffffffu, q_id_l, c);
                                const float pr_b = __shfl_sync(0xffffffffu, q_pr_l, c);
                                if (id_b >= 0) {
                                    if (lane < n && idx0 == id_b) { qt0 += pr_b; }
                                    if (lane + 32 < n && idx1 == id_b) { qt1 += pr_b; }
                                }
                            }
                        }
                    }
                    w0 = (lane < n) ? fmaxf(0.0f, p0 - qt0) : 0.0f;
                    w1 = (lane + 32 < n) ? fmaxf(0.0f, p1 - qt1) : 0.0f;
                    float res_mass = w0 + w1;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        res_mass += __shfl_xor_sync(0xffffffffu, res_mass, off);
                    }
                    if (!(res_mass > 0.0f)) {
                        w0 = (lane < n && idx0 != d) ? p0 : 0.0f;
                        w1 = (lane + 32 < n && idx1 != d) ? p1 : 0.0f;
                    }
                } else {
                    w0 = (lane < n && idx0 != d) ? p0 : 0.0f;
                    w1 = (lane + 32 < n && idx1 != d) ? p1 : 0.0f;
                }
            }
        }

        if (reject || col == extent) {
            float cdf0 = w0;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const float up = __shfl_up_sync(0xffffffffu, cdf0, off);
                if (lane >= off) { cdf0 += up; }
            }
            const float mass0 = __shfl_sync(0xffffffffu, cdf0, 31);
            float cdf1        = w1;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const float up = __shfl_up_sync(0xffffffffu, cdf1, off);
                if (lane >= off) { cdf1 += up; }
            }
            cdf1 += mass0;
            const float mass = __shfl_sync(0xffffffffu, cdf1, 31);
            int selected     = (n > 0) ? dist_idx[0] : 0;
            if (mass > 0.0f) {
                const float ur       = sampling_uniform(cfg.seed, L + col + 1, purpose, 0u);
                const float goal     = ur * mass;
                const unsigned hits0 = __ballot_sync(0xffffffffu, w0 > 0.0f && goal < cdf0);
                const unsigned hits1 = __ballot_sync(0xffffffffu, w1 > 0.0f && goal < cdf1);
                const unsigned pos0  = __ballot_sync(0xffffffffu, w0 > 0.0f);
                const unsigned pos1  = __ballot_sync(0xffffffffu, w1 > 0.0f);
                if (lane == 0) {
                    int slot = 0;
                    if (hits0 != 0u) {
                        slot = __ffs(hits0) - 1;
                    } else if (hits1 != 0u) {
                        slot = 32 + __ffs(hits1) - 1;
                    } else if (pos1 != 0u) {
                        slot = 32 + 31 - __clz(pos1);
                    } else if (pos0 != 0u) {
                        slot = 31 - __clz(pos0);
                    }
                    selected = dist_idx[slot];
                }
            }
            if (lane == 0) {
                sh_rejected[col] = reject ? 1 : 0;
                sh_terminal[col] = selected;
            }
        }
    }

    __syncthreads();
    if (warp == 0) {
        int a = extent;
        for (int c = 0; c < extent; c += 32) {
            const bool rej       = (c + lane < extent) ? (sh_rejected[c + lane] != 0) : false;
            const unsigned fails = __ballot_sync(0xffffffffu, rej);
            if (fails != 0u) {
                a = c + (__ffs(fails) - 1);
                break;
            }
        }
        const int tstar = sh_terminal[a];
        for (int i = lane; i <= k; i += 32) {
            row_tokens[i] = (i < a) ? row_drafts[i] : ((i == a) ? tstar : 0);
        }
        const int produced = a + 1;
        if (lane == 0) {
            licensed_counts[row] = produced;
            accepted[row]        = a;
            anchors[row]         = tstar;
            lengths[row]         = L + produced;
        }
        if (cfg.token_counts != nullptr) {
            __syncwarp();
            for (int i = lane; i < produced; i += 32) {
                const int tok = row_tokens[i];
                if (tok >= 0) { atomicAdd(&cfg.token_counts[tok], 1); }
            }
        }
    }
}

__global__ void speculative_accept_greedy_only_kernel(
    const std::int32_t* __restrict__ target_tokens, const std::int32_t* __restrict__ drafts,
    const std::int32_t* __restrict__ current_extents, std::int32_t* __restrict__ lengths,
    std::int32_t* __restrict__ anchors, std::int32_t* __restrict__ licensed_tokens,
    std::int32_t* __restrict__ licensed_counts, std::int32_t* __restrict__ accepted,
    std::int32_t k, std::int32_t batch, const SamplingConfig* configs = nullptr,
    const std::int32_t* prepared_targets = nullptr) {
    const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= batch) { return; }
    const bool has_cfg = (configs != nullptr);
    if (has_cfg && configs[row].temperature > 0.0f) { return; }
    const int cols                  = k + 1;
    int extent                      = current_extents[row];
    extent                          = extent < 0 ? 0 : (extent > k ? k : extent);
    const bool has_pen              = has_cfg && speculative_has_penalties(configs[row]);
    const std::int32_t* row_targets =
        (has_pen && prepared_targets != nullptr) ? (prepared_targets + row * cols)
                                                 : (target_tokens + row * cols);
    const std::int32_t* row_drafts = drafts + row * k;
    std::int32_t* row_tokens       = licensed_tokens + row * cols;
    int a = 0;
    while (a < extent && row_targets[a] == row_drafts[a]) { ++a; }
    const int t_star = row_targets[a];
    for (int i = 0; i <= k; ++i) { row_tokens[i] = 0; }
    for (int i = 0; i < a; ++i) { row_tokens[i] = row_drafts[i]; }
    row_tokens[a]        = t_star;
    const int produced   = a + 1;
    licensed_counts[row] = produced;
    accepted[row]        = a;
    anchors[row]         = t_star;
    lengths[row] += produced;
    if (has_cfg && configs[row].token_counts != nullptr && has_pen) {
        for (int i = 0; i < produced; ++i) {
            if (row_tokens[i] >= 0) { atomicAdd(&configs[row].token_counts[row_tokens[i]], 1); }
        }
    }
}

// ---- Multi-CTA parallel filtered-wide (tier 0: top_k==0 && top_p<1 or top_k>64) ----
inline constexpr int kSpecFilteredHistBins = 64;

struct alignas(16) SpecFilteredColHeader {
    int cand_cnt;
    int b_cut;
    int need_fallback;
    int empty_col;
    float top;
    float floor_val;
    double total;
    unsigned int hist_cnt[kSpecFilteredHistBins];
    float hist_sum[kSpecFilteredHistBins];
    unsigned long long cand_keys[kSamplerGroupTileItems];
};

__host__ __device__ inline std::size_t speculative_filtered_col_bytes(int chunks) {
    if (chunks <= 0) { return 0; }
    const std::size_t hdr  = (sizeof(SpecFilteredColHeader) + 7u) & ~std::size_t(7);
    const std::size_t cmax = (static_cast<std::size_t>(chunks) * sizeof(float) + 7u) & ~std::size_t(7);
    const std::size_t csum = static_cast<std::size_t>(chunks) * sizeof(double);
    return (hdr + cmax + csum + 255u) & ~std::size_t(255);
}

__device__ __forceinline__ SpecFilteredColHeader* speculative_filtered_col_ptr(
    unsigned char* base, std::size_t col_bytes, int row, int width, int col) {
    return reinterpret_cast<SpecFilteredColHeader*>(
        base + (static_cast<std::size_t>(row) * static_cast<std::size_t>(width) +
                static_cast<std::size_t>(col)) *
                   col_bytes);
}

__device__ __forceinline__ float* speculative_filtered_chunk_max(SpecFilteredColHeader* hdr) {
    const std::size_t off = (sizeof(SpecFilteredColHeader) + 7u) & ~std::size_t(7);
    return reinterpret_cast<float*>(reinterpret_cast<unsigned char*>(hdr) + off);
}

__device__ __forceinline__ double* speculative_filtered_chunk_sum(SpecFilteredColHeader* hdr,
                                                                  int chunks) {
    const std::size_t hdr_sz = (sizeof(SpecFilteredColHeader) + 7u) & ~std::size_t(7);
    const std::size_t cmax_sz =
        (static_cast<std::size_t>(chunks) * sizeof(float) + 7u) & ~std::size_t(7);
    return reinterpret_cast<double*>(reinterpret_cast<unsigned char*>(hdr) + hdr_sz + cmax_sz);
}

__device__ __forceinline__ int speculative_filtered_bin(float x, float top, float inv_t) {
    const float g = (top - x) * inv_t;
    int b         = (g <= 0.0f) ? 0 : (g >= 15.75f ? 63 : static_cast<int>(g * 4.0f));
    if (b < 0) { b = 0; }
    if (b > 63) { b = 63; }
    return b;
}

template <typename LogitT>
__launch_bounds__(kSamplerBlock) __global__ void speculative_filtered_max_kernel(
    const LogitT* logits, const std::int32_t* drafts, const std::int32_t* extents,
    const SamplingConfig* configs, int domain, int physical_rows, int k, int batch,
    unsigned char* hist_base, std::size_t col_bytes, int chunks,
    const std::int32_t* tree_ids = nullptr, const std::int8_t* tree_parents = nullptr) {
    __shared__ SamplingRowAdmission rows;
    __shared__ ExactSamplingScratch scratch;
    __shared__ std::int32_t sh_tree_ov[kSpeculativeTreeMaxNodes];
    __shared__ int sh_tree_ov_len;
    const int width = k + 1;
    const int tid   = static_cast<int>(threadIdx.x);
    const auto take = [&](int row) { return sampling_filtered_wide(configs[row]); };
    sampling_for_each_unit(rows, batch, width, chunks, extents, take, [&](int row, int col, int chunk) {
        if (tree_ids != nullptr && tree_parents != nullptr) {
            if (tid == 0) {
                const std::int32_t* row_tree_ids    = tree_ids + static_cast<std::size_t>(row) * width;
                const std::int8_t* row_tree_parents = tree_parents + static_cast<std::size_t>(row) * width;
                std::int32_t rev[kSpeculativeTreeMaxNodes];
                int len = 0;
                int cur = col;
                while (cur > 0 && cur < width && len < kSpeculativeTreeMaxNodes) {
                    rev[len++] = row_tree_ids[cur];
                    const int p = static_cast<int>(row_tree_parents[cur]);
                    if (p < 0 || p >= cur) { break; }
                    cur = p;
                }
                for (int i = 0; i < len; ++i) { sh_tree_ov[i] = rev[len - 1 - i]; }
                sh_tree_ov_len = len;
            }
            __syncthreads();
        }
        const SamplingConfig cfg    = configs[row];
        const std::int32_t* overlay = (tree_ids != nullptr && tree_parents != nullptr) ? sh_tree_ov : (drafts + row * k);
        const int overlay_len       = (tree_ids != nullptr && tree_parents != nullptr) ? sh_tree_ov_len : col;
        const LogitT* column = logits + (static_cast<std::int64_t>(row) * width + col) * physical_rows;
        SpecFilteredColHeader* hdr  = speculative_filtered_col_ptr(hist_base, col_bytes, row, width, col);
        if (chunk == 0) {
            if (tid < kSpecFilteredHistBins) {
                hdr->hist_cnt[tid] = 0u;
                hdr->hist_sum[tid] = 0.0f;
            }
            if (tid == 0) {
                hdr->cand_cnt      = 0;
                hdr->b_cut         = -1;
                hdr->need_fallback = 0;
                hdr->empty_col     = 0;
                hdr->top           = -CUDART_INF_F;
                hdr->floor_val     = -CUDART_INF_F;
                hdr->total         = 0.0;
            }
        }
        const int begin = chunk * kSamplerFullVocabChunkItems;
        const int end   = min(domain, begin + kSamplerFullVocabChunkItems);
        float m         = -CUDART_INF_F;
        for (int v = begin + tid; v < end; v += blockDim.x) {
            m = fmaxf(m, sampling_adjusted_logit(logit_value(column[v]), v, cfg, overlay, overlay_len));
        }
        m = exact_max(m, scratch);
        if (tid == 0) { speculative_filtered_chunk_max(hdr)[chunk] = m; }
    });
}

template <typename LogitT>
__launch_bounds__(kSamplerBlock) __global__ void speculative_filtered_hist_kernel(
    const LogitT* logits, const std::int32_t* drafts, const std::int32_t* extents,
    const SamplingConfig* configs, int domain, int physical_rows, int k, int batch,
    unsigned char* hist_base, std::size_t col_bytes, int chunks,
    const std::int32_t* tree_ids = nullptr, const std::int8_t* tree_parents = nullptr) {
    __shared__ SamplingRowAdmission rows;
    __shared__ ExactSamplingScratch scratch;
    __shared__ unsigned int sh_cnt[kSpecFilteredHistBins];
    __shared__ unsigned long long sh_sum_u64[kSpecFilteredHistBins];
    __shared__ std::int32_t sh_tree_ov[kSpeculativeTreeMaxNodes];
    __shared__ int sh_tree_ov_len;
    const int width = k + 1;
    const int tid   = static_cast<int>(threadIdx.x);
    const auto take = [&](int row) { return sampling_filtered_wide(configs[row]); };
    sampling_for_each_unit(rows, batch, width, chunks, extents, take, [&](int row, int col, int chunk) {
        if (tree_ids != nullptr && tree_parents != nullptr) {
            if (tid == 0) {
                const std::int32_t* row_tree_ids    = tree_ids + static_cast<std::size_t>(row) * width;
                const std::int8_t* row_tree_parents = tree_parents + static_cast<std::size_t>(row) * width;
                std::int32_t rev[kSpeculativeTreeMaxNodes];
                int len = 0;
                int cur = col;
                while (cur > 0 && cur < width && len < kSpeculativeTreeMaxNodes) {
                    rev[len++] = row_tree_ids[cur];
                    const int p = static_cast<int>(row_tree_parents[cur]);
                    if (p < 0 || p >= cur) { break; }
                    cur = p;
                }
                for (int i = 0; i < len; ++i) { sh_tree_ov[i] = rev[len - 1 - i]; }
                sh_tree_ov_len = len;
            }
            __syncthreads();
        }
        const SamplingConfig cfg    = configs[row];
        const std::int32_t* overlay = (tree_ids != nullptr && tree_parents != nullptr) ? sh_tree_ov : (drafts + row * k);
        const int overlay_len       = (tree_ids != nullptr && tree_parents != nullptr) ? sh_tree_ov_len : col;
        const LogitT* column = logits + (static_cast<std::int64_t>(row) * width + col) * physical_rows;
        SpecFilteredColHeader* hdr = speculative_filtered_col_ptr(hist_base, col_bytes, row, width, col);
        const float* cmax          = speculative_filtered_chunk_max(hdr);
        double* csum               = speculative_filtered_chunk_sum(hdr, chunks);
        float m = -CUDART_INF_F;
        for (int c = tid; c < chunks; c += blockDim.x) { m = fmaxf(m, cmax[c]); }
        const float top = exact_max(m, scratch);
        if (!isfinite(top)) {
            if (tid == 0) { csum[chunk] = 0.0; }
            return;
        }
        if (tid < kSpecFilteredHistBins) {
            sh_cnt[tid]     = 0u;
            sh_sum_u64[tid] = 0ull;
        }
        __syncthreads();
        const float floor_val = cfg.min_p > 0.0f ? top + cfg.temperature * logf(cfg.min_p) : -CUDART_INF_F;
        const float inv_t     = 1.0f / cfg.temperature;
        const int begin       = chunk * kSamplerFullVocabChunkItems;
        const int end         = min(domain, begin + kSamplerFullVocabChunkItems);
        double total          = 0.0;
        for (int v = begin + tid; v < end; v += blockDim.x) {
            const float x = sampling_adjusted_logit(logit_value(column[v]), v, cfg, overlay, overlay_len);
            if (!isfinite(x) || x < floor_val) { continue; }
            const double w = exp((double(x) - top) / cfg.temperature);
            total += w;
            const int b = speculative_filtered_bin(x, top, inv_t);
            atomicAdd(&sh_cnt[b], 1u);
            const unsigned long long w_fp = static_cast<unsigned long long>(
                llround(fmax(0.0, fmin(1.0, w)) * 1099511627776.0));
            if (w_fp > 0ull) { atomicAdd(&sh_sum_u64[b], w_fp); }
        }
        total = exact_sum(total, scratch);
        __syncthreads();
        if (tid == 0) { csum[chunk] = total; }
        if (tid < kSpecFilteredHistBins) {
            if (sh_cnt[tid] > 0u) { atomicAdd(&hdr->hist_cnt[tid], sh_cnt[tid]); }
            if (sh_sum_u64[tid] > 0ull) {
                const float fsum =
                    static_cast<float>(static_cast<double>(sh_sum_u64[tid]) * (1.0 / 1099511627776.0));
                atomicAdd(&hdr->hist_sum[tid], fsum);
            }
        }
        __syncthreads();
    });
}

__launch_bounds__(kSamplerBlock) __global__ void speculative_filtered_cutoff_kernel(
    const std::int32_t* extents, const SamplingConfig* configs, int k, int batch,
    unsigned char* hist_base, std::size_t col_bytes, int chunks) {
    __shared__ SamplingRowAdmission rows;
    __shared__ ExactSamplingScratch scratch;
    const int width = k + 1;
    const int tid   = static_cast<int>(threadIdx.x);
    const auto take = [&](int row) { return sampling_filtered_wide(configs[row]); };
    sampling_for_each_unit(rows, batch, width, 1, extents, take, [&](int row, int col, int /*u*/) {
        const SamplingConfig cfg   = configs[row];
        SpecFilteredColHeader* hdr = speculative_filtered_col_ptr(hist_base, col_bytes, row, width, col);
        const float* cmax          = speculative_filtered_chunk_max(hdr);
        const double* csum         = speculative_filtered_chunk_sum(hdr, chunks);
        float m = -CUDART_INF_F;
        double s = 0.0;
        for (int c = tid; c < chunks; c += blockDim.x) {
            m = fmaxf(m, cmax[c]);
            s += csum[c];
        }
        const float top    = exact_max(m, scratch);
        const double total = exact_sum(s, scratch);
        if (tid == 0) {
            if (!isfinite(top)) {
                hdr->empty_col     = 1;
                hdr->b_cut         = -1;
                hdr->need_fallback = 0;
                hdr->top           = top;
                hdr->floor_val     = -CUDART_INF_F;
                hdr->total         = 0.0;
                return;
            }
            hdr->top       = top;
            hdr->floor_val = cfg.min_p > 0.0f ? top + cfg.temperature * logf(cfg.min_p) : -CUDART_INF_F;
            hdr->total     = total;
            unsigned int pref_cnt = 0u;
            double pref_sum       = 0.0;
            int b_cut             = -1;
            int need_fb           = 1;
            if (cfg.top_k > 0) {
                for (int b = 0; b < kSpecFilteredHistBins - 1; ++b) {
                    pref_cnt += hdr->hist_cnt[b];
                    if (pref_cnt >= static_cast<unsigned int>(cfg.top_k)) {
                        if (pref_cnt <= static_cast<unsigned int>(kSamplerGroupTileItems)) {
                            b_cut   = b;
                            need_fb = 0;
                        }
                        break;
                    }
                }
                if (need_fb && hdr->hist_cnt[kSpecFilteredHistBins - 1] == 0u &&
                    pref_cnt > 0u && pref_cnt <= static_cast<unsigned int>(kSamplerGroupTileItems)) {
                    b_cut   = kSpecFilteredHistBins - 2;
                    need_fb = 0;
                }
            } else {
                const double target = fmax(double(cfg.top_p) * total, 1e-300);
                const double safe   = target * 1.005 + 1e-6;
                for (int b = 0; b < kSpecFilteredHistBins - 1; ++b) {
                    pref_cnt += hdr->hist_cnt[b];
                    pref_sum += static_cast<double>(hdr->hist_sum[b]);
                    if (pref_cnt > 0u &&
                        (pref_sum >= safe ||
                         (b == kSpecFilteredHistBins - 2 &&
                          hdr->hist_cnt[kSpecFilteredHistBins - 1] == 0u))) {
                        if (pref_cnt <= static_cast<unsigned int>(kSamplerGroupTileItems)) {
                            b_cut   = b;
                            need_fb = 0;
                        }
                        break;
                    }
                }
            }
            hdr->b_cut         = b_cut;
            hdr->need_fallback = need_fb;
        }
    });
}

template <typename LogitT>
__launch_bounds__(kSamplerBlock) __global__ void speculative_filtered_gather_kernel(
    const LogitT* logits, const std::int32_t* drafts, const std::int32_t* extents,
    const SamplingConfig* configs, int domain, int physical_rows, int k, int batch,
    unsigned char* hist_base, std::size_t col_bytes, int chunks,
    const std::int32_t* tree_ids = nullptr, const std::int8_t* tree_parents = nullptr) {
    __shared__ SamplingRowAdmission rows;
    __shared__ std::int32_t sh_tree_ov[kSpeculativeTreeMaxNodes];
    __shared__ int sh_tree_ov_len;
    const int width = k + 1;
    const int tid   = static_cast<int>(threadIdx.x);
    const auto take = [&](int row) { return sampling_filtered_wide(configs[row]); };
    sampling_for_each_unit(rows, batch, width, chunks, extents, take, [&](int row, int col, int chunk) {
        if (tree_ids != nullptr && tree_parents != nullptr) {
            if (tid == 0) {
                const std::int32_t* row_tree_ids    = tree_ids + static_cast<std::size_t>(row) * width;
                const std::int8_t* row_tree_parents = tree_parents + static_cast<std::size_t>(row) * width;
                std::int32_t rev[kSpeculativeTreeMaxNodes];
                int len = 0;
                int cur = col;
                while (cur > 0 && cur < width && len < kSpeculativeTreeMaxNodes) {
                    rev[len++] = row_tree_ids[cur];
                    const int p = static_cast<int>(row_tree_parents[cur]);
                    if (p < 0 || p >= cur) { break; }
                    cur = p;
                }
                for (int i = 0; i < len; ++i) { sh_tree_ov[i] = rev[len - 1 - i]; }
                sh_tree_ov_len = len;
            }
            __syncthreads();
        }
        SpecFilteredColHeader* hdr = speculative_filtered_col_ptr(hist_base, col_bytes, row, width, col);
        if (hdr->empty_col != 0 || hdr->need_fallback != 0 || hdr->b_cut < 0) { return; }
        const SamplingConfig cfg    = configs[row];
        const std::int32_t* overlay = (tree_ids != nullptr && tree_parents != nullptr) ? sh_tree_ov : (drafts + row * k);
        const int overlay_len       = (tree_ids != nullptr && tree_parents != nullptr) ? sh_tree_ov_len : col;
        const LogitT* column = logits + (static_cast<std::int64_t>(row) * width + col) * physical_rows;
        const float top       = hdr->top;
        const float floor_val = hdr->floor_val;
        const float inv_t     = 1.0f / cfg.temperature;
        const int b_cut       = hdr->b_cut;
        const int begin       = chunk * kSamplerFullVocabChunkItems;
        const int end         = min(domain, begin + kSamplerFullVocabChunkItems);
        for (int v = begin + tid; v < end; v += blockDim.x) {
            const float x = sampling_adjusted_logit(logit_value(column[v]), v, cfg, overlay, overlay_len);
            if (!isfinite(x) || x < floor_val) { continue; }
            if (speculative_filtered_bin(x, top, inv_t) <= b_cut) {
                const int pos = atomicAdd(&hdr->cand_cnt, 1);
                if (pos < kSamplerGroupTileItems) {
                    hdr->cand_keys[pos] = sampling_sort_key(x, v);
                } else {
                    atomicExch(&hdr->need_fallback, 1);
                }
            }
        }
    });
}

template <typename LogitT>
__launch_bounds__(kSamplerBlock) __global__ void speculative_filtered_accept_kernel(
    const LogitT* logits, const std::int32_t* drafts, const std::int32_t* extents,
    std::int32_t* lengths, std::int32_t* anchors, std::int32_t* tokens, std::int32_t* counts,
    std::int32_t* accepted, const SamplingConfig* configs, int domain, int physical_rows, int k,
    unsigned char* hist_base, std::size_t col_bytes, const std::int32_t* draft_dist_ids = nullptr,
    const float* draft_dist_probs = nullptr, const float* draft_chosen_prob = nullptr,
    int draft_top_k = 0) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const SamplingConfig cfg = configs[row];
    if (!sampling_filtered_wide(cfg)) { return; }

    const int width               = k + 1;
    const int extent              = min(k, max(0, extents[row]));
    const int length              = lengths[row];
    const std::int32_t* row_drafts = drafts + row * k;

    __shared__ union {
        typename SamplingGroupSort::TempStorage sort;
        unsigned long long cand_keys[kSamplerGroupTileItems];
        ExactSamplingScratch exact;
        struct {
            unsigned int cnt[256];
            unsigned long long sum_u64[256];
        } radix;
    } sh;
    __shared__ double sh_mass[kSamplerBlock];
    __shared__ unsigned long long sh_warp_keys[kSamplerBlock / 32];
    __shared__ int sh_q_ids[32];
    __shared__ float sh_q_probs[32];
    __shared__ int sh_support;
    __shared__ double sh_normalizer;
    __shared__ int sh_stop;
    __shared__ int sh_produced;
    __shared__ int sh_fell_short;
    __shared__ unsigned long long sh_prefix;
    __shared__ unsigned int sh_rem;
    __shared__ double sh_acc_sum;

    for (int col = 0; col <= extent; ++col) {
        const int draft     = col < extent ? row_drafts[col] : -1;
        const int purpose   = col < extent ? kSamplePurposeSpeculativeCorrection : kSamplePurposeSpeculativeBonus;
        const int position  = length + col + 1;
        const LogitT* column = logits + (static_cast<std::int64_t>(row) * width + col) * physical_rows;
        const bool has_q    = col < extent && draft_chosen_prob != nullptr && draft_dist_ids != nullptr &&
                              draft_dist_probs != nullptr && draft_top_k > 0 &&
                              draft_chosen_prob[row * k + col] > 0.0f;
        const std::int32_t* col_q_ids =
            has_q ? draft_dist_ids + (static_cast<std::int64_t>(row) * k + col) * draft_top_k : nullptr;
        const float* col_q_probs =
            has_q ? draft_dist_probs + (static_cast<std::int64_t>(row) * k + col) * draft_top_k : nullptr;
        if (has_q && tid < draft_top_k && tid < 32) {
            sh_q_ids[tid]   = col_q_ids[tid];
            sh_q_probs[tid] = col_q_probs[tid];
        }
        __syncthreads();
        const SpecFilteredColHeader* hdr =
            speculative_filtered_col_ptr(hist_base, col_bytes, row, width, col);
        const float top       = hdr->top;
        const float floor_val = hdr->floor_val;

        const float cand_x = (draft >= 0 && draft < domain)
                                 ? sampling_adjusted_logit(logit_value(column[draft]), draft, cfg, row_drafts, col)
                                 : -CUDART_INF_F;
        const unsigned long long candidate_key = isfinite(cand_x) ? sampling_sort_key(cand_x, draft) : 0ull;

        int picked_token = 0;
        float accept_prob = 0.0f;

        if (hdr->empty_col != 0) {
            picked_token = (draft >= 0) ? draft : 0;
            accept_prob  = 0.0f;
        } else {
            bool use_fallback = (hdr->need_fallback != 0 || hdr->cand_cnt <= 0 ||
                                 hdr->cand_cnt > kSamplerGroupTileItems);
            if (!use_fallback) {
                const int n_gath = hdr->cand_cnt;
                unsigned long long keys[kSamplerGroupItemsPerThread];
#pragma unroll
                for (int item = 0; item < kSamplerGroupItemsPerThread; ++item) {
                    const int idx = tid * kSamplerGroupItemsPerThread + item;
                    keys[item]    = (idx < n_gath) ? hdr->cand_keys[idx] : 0ull;
                }
                __syncthreads();
                SamplingGroupSort(sh.sort).Sort(keys, SamplingKeyGreater{});
                __syncthreads();
#pragma unroll
                for (int item = 0; item < kSamplerGroupItemsPerThread; ++item) {
                    sh.cand_keys[tid * kSamplerGroupItemsPerThread + item] = keys[item];
                }
                __syncthreads();
                if (tid == 0) {
                    const int max_cand = (cfg.top_k > 0) ? min(domain, cfg.top_k) : domain;
                    sh_support         = min(n_gath, max_cand);
                    sh_normalizer      = 1.0;
                    sh_fell_short      = 0;
                }
                __syncthreads();
                const int segment = div_up(sh_support, kSamplerBlock);
                const int begin   = tid * segment;
                const int end     = min(begin + segment, sh_support);
                double mass       = 0.0;
                for (int i = begin; i < end; ++i) {
                    mass += exp((double(sampling_key_float(sh.cand_keys[i])) - top) / cfg.temperature);
                }
                sh_mass[tid] = mass;
                __syncthreads();
                for (int step = 1; step < kSamplerBlock; step *= 2) {
                    const double add = tid >= step ? sh_mass[tid - step] : 0.0;
                    __syncthreads();
                    sh_mass[tid] += add;
                    __syncthreads();
                }
                const double gath_total = sh_mass[kSamplerBlock - 1];
                const double prefix     = tid > 0 ? sh_mass[tid - 1] : 0.0;
                const double norm_ref   = (cfg.top_k > 0) ? gath_total : hdr->total;
                const double target     = fmax(double(cfg.top_p) * norm_ref, 1e-300);
                if (cfg.top_p < 1.0f && cfg.top_k <= 0 && gath_total < target) {
                    if (tid == 0) { sh_fell_short = 1; }
                } else {
                    if (cfg.top_p < 1.0f) {
                        if (prefix < target && sh_mass[tid] >= target) {
                            double cumulative = prefix;
                            for (int i = begin; i < end; ++i) {
                                cumulative += exp((double(sampling_key_float(sh.cand_keys[i])) - top) / cfg.temperature);
                                if (cumulative >= target || i + 1 == end) {
                                    sh_support    = i + 1;
                                    sh_normalizer = cumulative;
                                    break;
                                }
                            }
                        }
                    } else if (tid == 0) {
                        sh_normalizer = gath_total;
                    }
                }
                __syncthreads();
                use_fallback = (sh_fell_short != 0);
                if (!use_fallback) {
                    const double norm         = sh_normalizer;
                    unsigned long long best_r = 0ull;
                    for (int i = tid; i < sh_support; i += kSamplerBlock) {
                        const auto ky   = sh.cand_keys[i];
                        const int token = sampling_key_index(ky);
                        if (has_q) {
                            const double p_v =
                                norm > 0.0 ? (exp((double(sampling_key_float(ky)) - top) / cfg.temperature) / norm) : 0.0;
                            const double q_v = static_cast<double>(speculative_draft_q_prob(
                                draft_top_k <= 32 ? sh_q_ids : col_q_ids,
                                draft_top_k <= 32 ? sh_q_probs : col_q_probs, draft_top_k, token));
                            const double r_v = p_v - q_v;
                            if (r_v > 0.0) {
                                const auto draw = sampling_sort_key(
                                    static_cast<float>(log(r_v)) + sampling_gumbel(cfg.seed, position, purpose, token),
                                    token);
                                if (draw > best_r) { best_r = draw; }
                            }
                        } else if (token != draft) {
                            const auto draw = sampling_sort_key(
                                (sampling_key_float(ky) - top) / cfg.temperature +
                                    sampling_gumbel(cfg.seed, position, purpose, token),
                                token);
                            if (draw > best_r) { best_r = draw; }
                        }
                    }
                    best_r = sampling_block_max_key(best_r, sh_warp_keys);
                    if (tid == 0) {
                        float pd = 0.0f;
                        if (candidate_key != 0ull && sh_support > 0 &&
                            candidate_key >= sh.cand_keys[sh_support - 1] && norm > 0.0) {
                            pd = static_cast<float>(
                                exp((double(cand_x) - top) / cfg.temperature) / norm);
                        }
                        const float qd = (has_q && draft >= 0)
                                             ? speculative_draft_q_prob(
                                                   draft_top_k <= 32 ? sh_q_ids : col_q_ids,
                                                   draft_top_k <= 32 ? sh_q_probs : col_q_probs,
                                                   draft_top_k, draft)
                                             : 0.0f;
                        accept_prob  = (has_q && qd > 0.0f) ? (pd >= qd ? 1.0f : (pd / qd)) : pd;
                        picked_token = best_r != 0ull
                                           ? sampling_key_index(best_r)
                                           : (draft >= 0 ? draft : sampling_key_index(sh.cand_keys[0]));
                    }
                }
            }

            if (use_fallback) {
                unsigned long long topk_cut = 0ull;
                double total_topk           = hdr->total;
                if (cfg.top_k > 0) {
                    if (tid == 0) { sh_rem = 0u; }
                    __syncthreads();
                    unsigned int local_valid = 0u;
                    for (int v = tid; v < domain; v += blockDim.x) {
                        const float x = sampling_adjusted_logit(logit_value(column[v]), v, cfg, row_drafts, col);
                        if (isfinite(x) && x >= floor_val) { ++local_valid; }
                    }
                    if (local_valid > 0u) { atomicAdd(&sh_rem, local_valid); }
                    __syncthreads();
                    if (tid == 0) {
                        sh_prefix = 0ull;
                        sh_rem    = min(sh_rem, static_cast<unsigned int>(min(domain, cfg.top_k)));
                    }
                    __syncthreads();
                    if (sh_rem > 0u) {
                        for (int shift = 56; shift >= 0; shift -= 8) {
                            sh.radix.cnt[tid] = 0u;
                            __syncthreads();
                            const unsigned long long mask = (shift == 56) ? 0ull : (~0ull << (shift + 8));
                            const unsigned long long pref = sh_prefix;
                            for (int v = tid; v < domain; v += blockDim.x) {
                                const float x = sampling_adjusted_logit(logit_value(column[v]), v, cfg, row_drafts, col);
                                if (!isfinite(x) || x < floor_val) { continue; }
                                const unsigned long long ky = sampling_sort_key(x, v);
                                if ((ky & mask) == pref) {
                                    atomicAdd(&sh.radix.cnt[255 - static_cast<int>((ky >> shift) & 255ull)], 1u);
                                }
                            }
                            __syncthreads();
                            if (tid == 0) {
                                unsigned int running = 0u;
                                unsigned int rem     = sh_rem;
                                int chosen           = 255;
                                for (int b = 0; b < 256; ++b) {
                                    const unsigned int c = sh.radix.cnt[b];
                                    if (running + c >= rem) {
                                        chosen = b;
                                        break;
                                    }
                                    running += c;
                                }
                                sh_prefix = pref | (static_cast<unsigned long long>(255 - chosen) << shift);
                                sh_rem    = (rem > running) ? (rem - running) : 1u;
                            }
                            __syncthreads();
                        }
                        topk_cut = sh_prefix;
                    }
                    double tsum = 0.0;
                    for (int v = tid; v < domain; v += blockDim.x) {
                        const float x = sampling_adjusted_logit(logit_value(column[v]), v, cfg, row_drafts, col);
                        if (!isfinite(x) || x < floor_val) { continue; }
                        if (sampling_sort_key(x, v) >= topk_cut) {
                            tsum += exp((double(x) - top) / cfg.temperature);
                        }
                    }
                    total_topk = exact_sum(tsum, sh.exact);
                }

                unsigned long long key_cut = topk_cut;
                if (cfg.top_p < 1.0f) {
                    const double target = fmax(double(cfg.top_p) * total_topk, 1e-300);
                    if (tid == 0) {
                        sh_prefix  = 0ull;
                        sh_acc_sum = 0.0;
                    }
                    __syncthreads();
                    for (int shift = 56; shift >= 0; shift -= 8) {
                        sh.radix.sum_u64[tid] = 0ull;
                        __syncthreads();
                        const unsigned long long mask = (shift == 56) ? 0ull : (~0ull << (shift + 8));
                        const unsigned long long pref = sh_prefix;
                        for (int v = tid; v < domain; v += blockDim.x) {
                            const float x = sampling_adjusted_logit(logit_value(column[v]), v, cfg, row_drafts, col);
                            if (!isfinite(x) || x < floor_val) { continue; }
                            const unsigned long long ky = sampling_sort_key(x, v);
                            if (ky < topk_cut || (ky & mask) != pref) { continue; }
                            const double w = exp((double(x) - top) / cfg.temperature);
                            const unsigned long long w_fp = static_cast<unsigned long long>(
                                llround(fmax(0.0, fmin(1.0, w)) * 1099511627776.0));
                            if (w_fp > 0ull) {
                                atomicAdd(&sh.radix.sum_u64[255 - static_cast<int>((ky >> shift) & 255ull)], w_fp);
                            }
                        }
                        __syncthreads();
                        if (tid == 0) {
                            double running = sh_acc_sum;
                            int chosen     = 255;
                            for (int b = 0; b < 256; ++b) {
                                const double bs = static_cast<double>(sh.radix.sum_u64[b]) * (1.0 / 1099511627776.0);
                                if (running + bs >= target) {
                                    chosen = b;
                                    break;
                                }
                                running += bs;
                            }
                            sh_prefix  = pref | (static_cast<unsigned long long>(255 - chosen) << shift);
                            sh_acc_sum = running;
                        }
                        __syncthreads();
                    }
                    if (sh_prefix > key_cut) { key_cut = sh_prefix; }
                }

                double norm_part = 0.0;
                for (int v = tid; v < domain; v += blockDim.x) {
                    const float x = sampling_adjusted_logit(logit_value(column[v]), v, cfg, row_drafts, col);
                    if (!isfinite(x) || x < floor_val) { continue; }
                    if (sampling_sort_key(x, v) >= key_cut) {
                        norm_part += exp((double(x) - top) / cfg.temperature);
                    }
                }
                const double norm = exact_sum(norm_part, sh.exact);

                unsigned long long best_r = 0ull;
                for (int v = tid; v < domain; v += blockDim.x) {
                    const float x = sampling_adjusted_logit(logit_value(column[v]), v, cfg, row_drafts, col);
                    if (!isfinite(x) || x < floor_val) { continue; }
                    if (sampling_sort_key(x, v) < key_cut) { continue; }
                    if (has_q) {
                        const double p_v =
                            norm > 0.0 ? (exp((double(x) - top) / cfg.temperature) / norm) : 0.0;
                        const double q_v = static_cast<double>(speculative_draft_q_prob(
                            draft_top_k <= 32 ? sh_q_ids : col_q_ids,
                            draft_top_k <= 32 ? sh_q_probs : col_q_probs, draft_top_k, v));
                        const double r_v = p_v - q_v;
                        if (r_v > 0.0) {
                            const auto draw = sampling_sort_key(
                                static_cast<float>(log(r_v)) + sampling_gumbel(cfg.seed, position, purpose, v), v);
                            if (draw > best_r) { best_r = draw; }
                        }
                    } else if (v != draft) {
                        const auto draw = sampling_sort_key(
                            (x - top) / cfg.temperature + sampling_gumbel(cfg.seed, position, purpose, v), v);
                        if (draw > best_r) { best_r = draw; }
                    }
                }
                best_r = sampling_block_max_key(best_r, sh_warp_keys);
                if (tid == 0) {
                    float pd = 0.0f;
                    if (candidate_key != 0ull && isfinite(cand_x) && cand_x >= floor_val &&
                        candidate_key >= key_cut && norm > 0.0) {
                        pd = static_cast<float>(exp((double(cand_x) - top) / cfg.temperature) / norm);
                    }
                    const float qd = (has_q && draft >= 0)
                                         ? speculative_draft_q_prob(
                                               draft_top_k <= 32 ? sh_q_ids : col_q_ids,
                                               draft_top_k <= 32 ? sh_q_probs : col_q_probs,
                                               draft_top_k, draft)
                                         : 0.0f;
                    accept_prob  = (has_q && qd > 0.0f) ? (pd >= qd ? 1.0f : (pd / qd)) : pd;
                    picked_token = best_r != 0ull ? sampling_key_index(best_r) : (draft >= 0 ? draft : 0);
                }
            }
        }

        if (tid == 0) {
            const bool keep = col < extent && sampling_uniform(cfg.seed, position,
                                                               kSamplePurposeSpeculativeAccept, 0u) < accept_prob;
            tokens[row * width + col] = keep ? draft : picked_token;
            sh_stop                   = !keep;
            sh_produced               = col + 1;
        }
        __syncthreads();
        if (sh_stop != 0) { break; }
    }

    if (tid == 0) {
        const int prod  = sh_produced;
        counts[row]     = prod;
        accepted[row]   = prod - 1;
        anchors[row]    = tokens[row * width + prod - 1];
        lengths[row]    = length + prod;
        for (int i = prod; i < width; ++i) { tokens[row * width + i] = 0; }
        if (cfg.token_counts != nullptr) {
            for (int i = 0; i < prod; ++i) {
                const int token = tokens[row * width + i];
                if (token >= 0 && token < domain) { atomicAdd(&cfg.token_counts[token], 1); }
            }
        }
    }
}

__global__ void speculative_select_accepted_hidden_kernel(const __nv_bfloat16* hidden,
                                                          const std::int32_t* selectors,
                                                          __nv_bfloat16* out, std::int32_t rows,
                                                          std::int32_t cols) {
    const int batch = static_cast<int>(blockIdx.y);
    const int row   = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) { return; }
    const int col = selectors[batch];
    if (col < 0 || col >= cols) { return; }
    out[static_cast<std::int64_t>(batch) * rows + row] =
        hidden[(static_cast<std::int64_t>(batch) * cols + col) * rows + row];
}

__global__ void proposal_remap_token_ids_kernel(std::int32_t* proposal_tokens,
                                                std::int32_t proposal_count,
                                                const std::int32_t* id_map, std::int32_t n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= proposal_count) { return; }
    const int idx = proposal_tokens[i];
    if (idx >= 0 && idx < n) { proposal_tokens[i] = id_map[idx]; }
}

// ============================================================================
// Wave-2 Track 1: Lossless Coupled Multi-Branch Small-Tree Verification & Compaction
// ============================================================================

__device__ __forceinline__ int speculative_tree_active_nodes(const std::int32_t* tree_count,
                                                             const std::int32_t* current_extents,
                                                             int max_nodes, int row = 0) {
    int n = tree_count != nullptr ? tree_count[row]
                                  : ((current_extents != nullptr ? current_extents[row] : (max_nodes - 1)) + 1);
    if (n < 1) { n = 1; }
    if (n > max_nodes) { n = max_nodes; }
    return n;
}

__device__ __forceinline__ void speculative_tree_path_overlay(
    const std::int32_t* tree_ids, const std::int8_t* tree_parents,
    const std::int8_t* tree_depths, int col, int max_nodes,
    std::int32_t (&overlay)[kSpeculativeTreeMaxNodes], int& overlay_len, int& depth) {
    std::int32_t rev[kSpeculativeTreeMaxNodes];
    int len = 0;
    int cur = col;
    while (cur > 0 && cur < max_nodes && len < kSpeculativeTreeMaxNodes) {
        rev[len++]  = tree_ids[cur];
        const int p = static_cast<int>(tree_parents[cur]);
        if (p < 0 || p >= cur) { break; }
        cur = p;
    }
    for (int i = 0; i < len; ++i) { overlay[i] = rev[len - 1 - i]; }
    overlay_len = len;
    depth       = tree_depths != nullptr ? static_cast<int>(tree_depths[col]) : len;
}

__global__ void speculative_prepare_tree_positions_kernel(
    const std::int8_t* __restrict__ tree_depths, const std::int32_t* __restrict__ base_positions,
    const std::int32_t* __restrict__ base_rope_positions,
    std::int32_t* __restrict__ cache_positions, std::int32_t* __restrict__ rope_positions,
    std::int32_t* __restrict__ compact_rope_positions, int max_nodes,
    const std::int32_t* __restrict__ tree_count = nullptr,
    std::int32_t* __restrict__ dflash_rope_positions = nullptr,
    int depth_stride = 0, int tc_stride = 1) {
    const int row = static_cast<int>(blockIdx.x);
    const int i   = static_cast<int>(threadIdx.x);
    if (i >= max_nodes) { return; }
    const int active_n =
        (tree_count != nullptr) ? max(1, min(max_nodes, tree_count[row * tc_stride])) : max_nodes;
    const int base_c = base_positions[row];
    const int base_r = base_rope_positions != nullptr ? base_rope_positions[row] : base_c;
    const std::int8_t* row_depths =
        (tree_depths != nullptr) ? (tree_depths + static_cast<std::size_t>(row) * depth_stride) : nullptr;
    const int depth_i =
        (row_depths != nullptr)
            ? (i < active_n ? static_cast<int>(row_depths[i]) : 0)
            : min(i, active_n - 1);
    const std::size_t off = static_cast<std::size_t>(row) * max_nodes + i;
    cache_positions[off]  = base_c + min(i, active_n - 1);
    rope_positions[off]   = base_r + depth_i;
    if (compact_rope_positions != nullptr) { compact_rope_positions[off] = base_r + i; }
    if (dflash_rope_positions != nullptr) { dflash_rope_positions[off] = base_c + depth_i; }
}

template <typename LogitT>
__launch_bounds__(kSamplerBlock) __global__ void speculative_tree_greedy_node_kernel(
    const LogitT* __restrict__ logits, const std::int32_t* __restrict__ target_tokens,
    const std::int32_t* __restrict__ tree_ids, const std::int8_t* __restrict__ tree_parents,
    const std::int8_t* __restrict__ tree_depths, const std::int32_t* __restrict__ tree_count,
    const std::int32_t* __restrict__ current_extents, const SamplingConfig* configs, int domain,
    int physical_rows, int max_nodes, std::int32_t* __restrict__ node_targets) {
    const int col            = static_cast<int>(blockIdx.x);
    const int row            = static_cast<int>(blockIdx.y);
    const SamplingConfig cfg = configs[row];
    if (cfg.temperature > 0.0f) { return; }
    const int active_n = speculative_tree_active_nodes(tree_count, current_extents, max_nodes, row);
    if (col >= active_n) { return; }
    const std::size_t node_off = static_cast<std::size_t>(row) * max_nodes + col;
    if (!speculative_has_penalties(cfg) && cfg.logit_bias == nullptr && cfg.token_bitmask == nullptr &&
        cfg.suppressed_count == 0 && target_tokens != nullptr) {
        if (threadIdx.x == 0) { node_targets[node_off] = target_tokens[node_off]; }
        return;
    }
    __shared__ std::int32_t sh_ov[kSpeculativeTreeMaxNodes];
    __shared__ int sh_ov_len;
    __shared__ unsigned long long warp_keys[kSamplerBlock / 32];
    if (threadIdx.x == 0) {
        int dummy_d = 0;
        const std::size_t r_off = static_cast<std::size_t>(row) * max_nodes;
        speculative_tree_path_overlay(
            tree_ids + r_off, tree_parents + r_off,
            tree_depths != nullptr ? (tree_depths + r_off) : nullptr, col, max_nodes, sh_ov,
            sh_ov_len, dummy_d);
    }
    __syncthreads();
    const LogitT* column =
        logits + (static_cast<std::int64_t>(row) * max_nodes + col) * physical_rows;
    unsigned long long best = 0ull;
    for (int v = static_cast<int>(threadIdx.x); v < domain; v += blockDim.x) {
        const float x =
            sampling_adjusted_logit(logit_value(column[v]), v, cfg, sh_ov, sh_ov_len);
        const unsigned long long ky = isfinite(x) ? sampling_sort_key(x, v) : 0ull;
        if (ky > best) { best = ky; }
    }
    best = sampling_block_max_key(best, warp_keys);
    if (threadIdx.x == 0) {
        node_targets[node_off] = best != 0ull ? sampling_key_index(best) : 0;
    }
}

__launch_bounds__(kSamplerBlock) __global__ void speculative_tree_coupled_finalize_nodes_kernel(
    const std::int32_t* __restrict__ tree_count, const std::int32_t* __restrict__ current_extents,
    const SamplingConfig* configs, int max_nodes, unsigned long long* partials,
    std::size_t row_stride, int chunks, std::int32_t* __restrict__ node_targets) {
    const int col            = static_cast<int>(blockIdx.x);
    const int row            = static_cast<int>(blockIdx.y);
    const SamplingConfig cfg = configs[row];
    if (!sampling_untruncated(cfg)) { return; }
    const int active_n = speculative_tree_active_nodes(tree_count, current_extents, max_nodes, row);
    if (col >= active_n) { return; }
    const int tid                 = static_cast<int>(threadIdx.x);
    const unsigned long long* zs  = speculative_exact_slot(partials, row_stride, row, 1, max_nodes, col, chunks);
    const unsigned long long* ids = speculative_exact_slot(partials, row_stride, row, 2, max_nodes, col, chunks);
    __shared__ float red_val[kSamplerBlock];
    __shared__ int red_idx[kSamplerBlock];
    float best = -CUDART_INF_F;
    int best_v = INT_MAX;
    for (int c = tid; c < chunks; c += kSamplerBlock) {
        const float z = __uint_as_float(static_cast<unsigned int>(zs[c]));
        const int v   = static_cast<int>(static_cast<unsigned int>(ids[c]));
        if (sampling_better(z, v, best, best_v)) {
            best   = z;
            best_v = v;
        }
    }
    red_val[tid] = best;
    red_idx[tid] = best_v;
    __syncthreads();
    for (int s = kSamplerBlock / 2; s > 0; s >>= 1) {
        if (tid < s &&
            sampling_better(red_val[tid + s], red_idx[tid + s], red_val[tid], red_idx[tid])) {
            red_val[tid] = red_val[tid + s];
            red_idx[tid] = red_idx[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        node_targets[static_cast<std::size_t>(row) * max_nodes + col] =
            red_idx[0] == INT_MAX ? 0 : red_idx[0];
    }
}

__launch_bounds__(32) __global__ void speculative_tree_draw_topk_nodes_kernel(
    const std::int8_t* __restrict__ tree_parents, const std::int8_t* __restrict__ tree_depths,
    const std::int32_t* __restrict__ tree_count, const std::int32_t* __restrict__ current_extents,
    const std::int32_t* __restrict__ lengths, const SamplingConfig* configs, int token_domain,
    int max_nodes, SamplingWorkspace workspace, std::size_t workspace_row_stride,
    std::int32_t* __restrict__ node_targets) {
    if (threadIdx.x != 0) { return; }
    const int col            = static_cast<int>(blockIdx.x);
    const int row            = static_cast<int>(blockIdx.y);
    const SamplingConfig cfg = configs[row];
    if (!(cfg.temperature > 0.0f) || sampling_wide(cfg) || token_domain <= kSamplerTileItems) {
        return;
    }
    const int active_n = speculative_tree_active_nodes(tree_count, current_extents, max_nodes, row);
    if (col >= active_n) { return; }
    const std::size_t r_off = static_cast<std::size_t>(row) * max_nodes;
    int depth = 0;
    if (tree_depths != nullptr) {
        depth = static_cast<int>(tree_depths[r_off + col]);
    } else if (tree_parents != nullptr) {
        const std::int8_t* row_parents = tree_parents + r_off;
        int cur = col;
        while (cur > 0 && cur < max_nodes && depth < kSpeculativeTreeMaxNodes) {
            ++depth;
            cur = static_cast<int>(row_parents[cur]);
        }
    }
    workspace               = speculative_workspace_row(workspace, workspace_row_stride, row);
    const SampleKey key     = sample_key(cfg, lengths[row] + depth, kSamplePurposeDecode);
    const float u           = sampling_uniform(cfg.seed, key.position, key.purpose, 0u);
    const int n             = workspace.dist_support[col];
    const int* dist_idx     = workspace.dist_idx + sampling_dist_offset(col, 0);
    const float* dist_prob  = workspace.dist_prob + sampling_dist_offset(col, 0);
    node_targets[r_off + col] = sampling_pick_from_support(dist_idx, dist_prob, n, -1, u);
}

template <typename LogitT, typename FilteredShared>
__device__ inline bool speculative_tree_filtered_prepare_col(
    const LogitT* __restrict__ column, const SamplingConfig& cfg, int domain,
    const std::int32_t* sh_ov, int sh_ov_len, const SpecFilteredColHeader* hdr,
    FilteredShared& sh, double (&sh_mass)[kSamplerBlock], int& sh_support,
    double& sh_normalizer, int& sh_fell_short, unsigned long long& sh_prefix,
    unsigned int& sh_rem, double& sh_acc_sum, bool compute_radix_norm, bool& out_use_fallback,
    unsigned long long& out_key_cut, double& out_radix_norm) {
    if (hdr->empty_col != 0) { return false; }
    const int tid         = static_cast<int>(threadIdx.x);
    const float top       = hdr->top;
    const float floor_val = hdr->floor_val;

    bool use_fallback = (hdr->need_fallback != 0 || hdr->cand_cnt <= 0 ||
                         hdr->cand_cnt > kSamplerGroupTileItems);
    if (!use_fallback) {
        const int n_gath = hdr->cand_cnt;
        unsigned long long keys[kSamplerGroupItemsPerThread];
#pragma unroll
        for (int item = 0; item < kSamplerGroupItemsPerThread; ++item) {
            const int idx = tid * kSamplerGroupItemsPerThread + item;
            keys[item]    = (idx < n_gath) ? hdr->cand_keys[idx] : 0ull;
        }
        __syncthreads();
        SamplingGroupSort(sh.sort).Sort(keys, SamplingKeyGreater{});
        __syncthreads();
#pragma unroll
        for (int item = 0; item < kSamplerGroupItemsPerThread; ++item) {
            sh.cand_keys[tid * kSamplerGroupItemsPerThread + item] = keys[item];
        }
        __syncthreads();
        if (tid == 0) {
            const int max_cand = (cfg.top_k > 0) ? min(domain, cfg.top_k) : domain;
            sh_support         = min(n_gath, max_cand);
            sh_normalizer      = 1.0;
            sh_fell_short      = 0;
        }
        __syncthreads();
        const int segment = div_up(sh_support, kSamplerBlock);
        const int begin   = tid * segment;
        const int end     = min(begin + segment, sh_support);
        double mass       = 0.0;
        for (int i = begin; i < end; ++i) {
            mass += exp((double(sampling_key_float(sh.cand_keys[i])) - top) / cfg.temperature);
        }
        sh_mass[tid] = mass;
        __syncthreads();
        for (int step = 1; step < kSamplerBlock; step *= 2) {
            const double add = tid >= step ? sh_mass[tid - step] : 0.0;
            __syncthreads();
            sh_mass[tid] += add;
            __syncthreads();
        }
        const double gath_total = sh_mass[kSamplerBlock - 1];
        const double prefix     = tid > 0 ? sh_mass[tid - 1] : 0.0;
        const double norm_ref   = (cfg.top_k > 0) ? gath_total : hdr->total;
        const double target     = fmax(double(cfg.top_p) * norm_ref, 1e-300);
        if (cfg.top_p < 1.0f && cfg.top_k <= 0 && gath_total < target) {
            if (tid == 0) { sh_fell_short = 1; }
        } else {
            if (cfg.top_p < 1.0f) {
                if (prefix < target && sh_mass[tid] >= target) {
                    double cumulative = prefix;
                    for (int i = begin; i < end; ++i) {
                        cumulative +=
                            exp((double(sampling_key_float(sh.cand_keys[i])) - top) / cfg.temperature);
                        if (cumulative >= target || i + 1 == end) {
                            sh_support    = i + 1;
                            sh_normalizer = cumulative;
                            break;
                        }
                    }
                }
            } else if (tid == 0) {
                sh_normalizer = gath_total;
            }
        }
        __syncthreads();
        use_fallback = (sh_fell_short != 0);
        if (!use_fallback) {
            out_use_fallback = false;
            out_key_cut      = sh_support > 0 ? sh.cand_keys[sh_support - 1] : 0ull;
            out_radix_norm   = sh_normalizer;
            return true;
        }
    }

    // Exact radix cutoff fallback matching speculative_filtered_accept_kernel
    unsigned long long topk_cut = 0ull;
    double total_topk           = hdr->total;
    if (cfg.top_k > 0) {
        if (tid == 0) { sh_rem = 0u; }
        __syncthreads();
        unsigned int local_valid = 0u;
        for (int v = tid; v < domain; v += blockDim.x) {
            const float x = sampling_adjusted_logit(logit_value(column[v]), v, cfg, sh_ov, sh_ov_len);
            if (isfinite(x) && x >= floor_val) { ++local_valid; }
        }
        if (local_valid > 0u) { atomicAdd(&sh_rem, local_valid); }
        __syncthreads();
        if (tid == 0) {
            sh_prefix = 0ull;
            sh_rem    = min(sh_rem, static_cast<unsigned int>(min(domain, cfg.top_k)));
        }
        __syncthreads();
        if (sh_rem > 0u) {
            for (int shift = 56; shift >= 0; shift -= 8) {
                sh.radix.cnt[tid] = 0u;
                __syncthreads();
                const unsigned long long mask = (shift == 56) ? 0ull : (~0ull << (shift + 8));
                const unsigned long long pref = sh_prefix;
                for (int v = tid; v < domain; v += blockDim.x) {
                    const float x =
                        sampling_adjusted_logit(logit_value(column[v]), v, cfg, sh_ov, sh_ov_len);
                    if (!isfinite(x) || x < floor_val) { continue; }
                    const unsigned long long ky = sampling_sort_key(x, v);
                    if ((ky & mask) == pref) {
                        atomicAdd(&sh.radix.cnt[255 - static_cast<int>((ky >> shift) & 255ull)], 1u);
                    }
                }
                __syncthreads();
                if (tid == 0) {
                    unsigned int running = 0u;
                    unsigned int rem     = sh_rem;
                    int chosen           = 255;
                    for (int b = 0; b < 256; ++b) {
                        const unsigned int c = sh.radix.cnt[b];
                        if (running + c >= rem) {
                            chosen = b;
                            break;
                        }
                        running += c;
                    }
                    sh_prefix = pref | (static_cast<unsigned long long>(255 - chosen) << shift);
                    sh_rem    = (rem > running) ? (rem - running) : 1u;
                }
                __syncthreads();
            }
            topk_cut = sh_prefix;
        }
        double tsum = 0.0;
        for (int v = tid; v < domain; v += blockDim.x) {
            const float x = sampling_adjusted_logit(logit_value(column[v]), v, cfg, sh_ov, sh_ov_len);
            if (!isfinite(x) || x < floor_val) { continue; }
            if (sampling_sort_key(x, v) >= topk_cut) {
                tsum += exp((double(x) - top) / cfg.temperature);
            }
        }
        total_topk = exact_sum(tsum, sh.exact);
    }

    unsigned long long key_cut = topk_cut;
    if (cfg.top_p < 1.0f) {
        const double target = fmax(double(cfg.top_p) * total_topk, 1e-300);
        if (tid == 0) {
            sh_prefix  = 0ull;
            sh_acc_sum = 0.0;
        }
        __syncthreads();
        for (int shift = 56; shift >= 0; shift -= 8) {
            sh.radix.sum_u64[tid] = 0ull;
            __syncthreads();
            const unsigned long long mask = (shift == 56) ? 0ull : (~0ull << (shift + 8));
            const unsigned long long pref = sh_prefix;
            for (int v = tid; v < domain; v += blockDim.x) {
                const float x =
                    sampling_adjusted_logit(logit_value(column[v]), v, cfg, sh_ov, sh_ov_len);
                if (!isfinite(x) || x < floor_val) { continue; }
                const unsigned long long ky = sampling_sort_key(x, v);
                if (ky < topk_cut || (ky & mask) != pref) { continue; }
                const double w = exp((double(x) - top) / cfg.temperature);
                const unsigned long long w_fp = static_cast<unsigned long long>(
                    llround(fmax(0.0, fmin(1.0, w)) * 1099511627776.0));
                if (w_fp > 0ull) {
                    atomicAdd(&sh.radix.sum_u64[255 - static_cast<int>((ky >> shift) & 255ull)], w_fp);
                }
            }
            __syncthreads();
            if (tid == 0) {
                double running = sh_acc_sum;
                int chosen     = 255;
                for (int b = 0; b < 256; ++b) {
                    const double bs = static_cast<double>(sh.radix.sum_u64[b]) * (1.0 / 1099511627776.0);
                    if (running + bs >= target) {
                        chosen = b;
                        break;
                    }
                    running += bs;
                }
                sh_prefix  = pref | (static_cast<unsigned long long>(255 - chosen) << shift);
                sh_acc_sum = running;
            }
            __syncthreads();
        }
        if (sh_prefix > key_cut) { key_cut = sh_prefix; }
    }

    double norm = total_topk;
    if (compute_radix_norm && cfg.top_p < 1.0f) {
        double part = 0.0;
        for (int v = tid; v < domain; v += blockDim.x) {
            const float x = sampling_adjusted_logit(logit_value(column[v]), v, cfg, sh_ov, sh_ov_len);
            if (!isfinite(x) || x < floor_val) { continue; }
            if (sampling_sort_key(x, v) >= key_cut) {
                part += exp((double(x) - top) / cfg.temperature);
            }
        }
        norm = exact_sum(part, sh.exact);
    }
    out_use_fallback = true;
    out_key_cut      = key_cut;
    out_radix_norm   = norm;
    return true;
}

template <typename LogitT>
__launch_bounds__(kSamplerBlock) __global__ void speculative_tree_filtered_draw_kernel(
    const LogitT* __restrict__ logits, const std::int32_t* __restrict__ tree_ids,
    const std::int8_t* __restrict__ tree_parents, const std::int8_t* __restrict__ tree_depths,
    const std::int32_t* __restrict__ tree_count, const std::int32_t* __restrict__ current_extents,
    const std::int32_t* __restrict__ lengths, const SamplingConfig* configs, int domain,
    int physical_rows, int max_nodes, unsigned char* hist_base, std::size_t col_bytes,
    std::int32_t* __restrict__ node_targets) {
    const int col            = static_cast<int>(blockIdx.x);
    const int row            = static_cast<int>(blockIdx.y);
    const SamplingConfig cfg = configs[row];
    if (!sampling_filtered_wide(cfg)) { return; }
    const int active_n = speculative_tree_active_nodes(tree_count, current_extents, max_nodes, row);
    if (col >= active_n) { return; }
    const int tid = static_cast<int>(threadIdx.x);
    const std::size_t r_off = static_cast<std::size_t>(row) * max_nodes;

    __shared__ union {
        typename SamplingGroupSort::TempStorage sort;
        unsigned long long cand_keys[kSamplerGroupTileItems];
        ExactSamplingScratch exact;
        struct {
            unsigned int cnt[256];
            unsigned long long sum_u64[256];
        } radix;
    } sh;
    __shared__ double sh_mass[kSamplerBlock];
    __shared__ unsigned long long sh_warp_keys[kSamplerBlock / 32];
    __shared__ std::int32_t sh_ov[kSpeculativeTreeMaxNodes];
    __shared__ int sh_ov_len;
    __shared__ int sh_depth;
    __shared__ int sh_support;
    __shared__ double sh_normalizer;
    __shared__ int sh_fell_short;
    __shared__ unsigned long long sh_prefix;
    __shared__ unsigned int sh_rem;
    __shared__ double sh_acc_sum;

    if (tid == 0) {
        speculative_tree_path_overlay(
            tree_ids + r_off, tree_parents + r_off,
            tree_depths != nullptr ? (tree_depths + r_off) : nullptr, col, max_nodes, sh_ov,
            sh_ov_len, sh_depth);
    }
    __syncthreads();

    const SpecFilteredColHeader* hdr =
        speculative_filtered_col_ptr(hist_base, col_bytes, row, max_nodes, col);
    if (hdr->empty_col != 0) {
        if (tid == 0) { node_targets[r_off + col] = 0; }
        return;
    }
    const SampleKey key  = sample_key(cfg, lengths[row] + sh_depth, kSamplePurposeDecode);
    const int position   = key.position;
    const int purpose    = key.purpose;
    const LogitT* column =
        logits + (static_cast<std::int64_t>(row) * max_nodes + col) * physical_rows;
    const float top       = hdr->top;
    const float floor_val = hdr->floor_val;

    bool use_fallback          = false;
    unsigned long long key_cut = 0ull;
    double radix_norm          = 0.0;
    (void)speculative_tree_filtered_prepare_col(
        column, cfg, domain, sh_ov, sh_ov_len, hdr, sh, sh_mass, sh_support, sh_normalizer,
        sh_fell_short, sh_prefix, sh_rem, sh_acc_sum, false, use_fallback, key_cut, radix_norm);

    unsigned long long best = 0ull;
    if (!use_fallback) {
        for (int i = tid; i < sh_support; i += kSamplerBlock) {
            const auto ky   = sh.cand_keys[i];
            const int token = sampling_key_index(ky);
            const auto draw = sampling_sort_key(
                (sampling_key_float(ky) - top) / cfg.temperature +
                    sampling_gumbel(cfg.seed, position, purpose, static_cast<unsigned>(token)),
                token);
            if (draw > best) { best = draw; }
        }
        best = sampling_block_max_key(best, sh_warp_keys);
        if (tid == 0) {
            node_targets[r_off + col] = best != 0ull ? sampling_key_index(best)
                                                     : sampling_key_index(sh.cand_keys[0]);
        }
        return;
    }

    for (int v = tid; v < domain; v += blockDim.x) {
        const float x = sampling_adjusted_logit(logit_value(column[v]), v, cfg, sh_ov, sh_ov_len);
        if (!isfinite(x) || x < floor_val) { continue; }
        if (sampling_sort_key(x, v) < key_cut) { continue; }
        const auto draw = sampling_sort_key(
            (x - top) / cfg.temperature +
                sampling_gumbel(cfg.seed, position, purpose, static_cast<unsigned>(v)),
            v);
        if (draw > best) { best = draw; }
    }
    best = sampling_block_max_key(best, sh_warp_keys);
    if (tid == 0) { node_targets[r_off + col] = best != 0ull ? sampling_key_index(best) : 0; }
}

template <typename LogitT>
__launch_bounds__(kSamplerBlock) __global__ void speculative_tree_small_or_local_draw_kernel(
    const LogitT* __restrict__ logits, const std::int32_t* __restrict__ tree_ids,
    const std::int8_t* __restrict__ tree_parents, const std::int8_t* __restrict__ tree_depths,
    const std::int32_t* __restrict__ tree_count, const std::int32_t* __restrict__ current_extents,
    const std::int32_t* __restrict__ lengths, const SamplingConfig* configs, int domain,
    int physical_rows, int max_nodes, bool handle_untruncated, bool handle_small_topk,
    bool handle_local_wide, std::int32_t* __restrict__ node_targets) {
    const int col            = static_cast<int>(blockIdx.x);
    const int row            = static_cast<int>(blockIdx.y);
    const SamplingConfig cfg = configs[row];
    if (!(cfg.temperature > 0.0f)) { return; }
    const bool is_untrunc = sampling_untruncated(cfg);
    const bool is_wide    = sampling_wide(cfg);
    const bool take =
        (is_untrunc && handle_untruncated) ||
        (!is_wide && handle_small_topk) ||
        (is_wide && !is_untrunc && handle_local_wide);
    if (!take) { return; }
    const int active_n = speculative_tree_active_nodes(tree_count, current_extents, max_nodes, row);
    if (col >= active_n) { return; }
    const int tid = static_cast<int>(threadIdx.x);
    const std::size_t r_off = static_cast<std::size_t>(row) * max_nodes;

    __shared__ std::int32_t sh_ov[kSpeculativeTreeMaxNodes];
    __shared__ int sh_ov_len;
    __shared__ int sh_depth;
    __shared__ float red_val[kSamplerBlock];
    __shared__ int red_idx[kSamplerBlock];
    __shared__ float cand_val[kSamplerCandidateCap];
    __shared__ int cand_idx[kSamplerCandidateCap];
    __shared__ float prob[kSamplerCandidateCap];
    __shared__ SamplingFallbackStorage fallback_storage;
    __shared__ int n_support;
    __shared__ union {
        ExactSamplingScratch untruncated;
        SortedSamplingScratch filtered;
    } scratch;

    if (tid == 0) {
        speculative_tree_path_overlay(
            tree_ids + r_off, tree_parents + r_off,
            tree_depths != nullptr ? (tree_depths + r_off) : nullptr, col, max_nodes, sh_ov,
            sh_ov_len, sh_depth);
    }
    __syncthreads();

    const SampleKey key  = sample_key(cfg, lengths[row] + sh_depth, kSamplePurposeDecode);
    const LogitT* column =
        logits + (static_cast<std::int64_t>(row) * max_nodes + col) * physical_rows;
    if (is_untrunc) {
        const ExactSample res = sampling_untruncated_exact(
            column, domain, cfg, key.position, key.purpose, scratch.untruncated, -1, -1, sh_ov,
            sh_ov_len);
        if (tid == 0) {
            node_targets[r_off + col] =
                (res.token == INT_MAX || res.token < 0 || res.token >= domain) ? 0 : res.token;
        }
        return;
    }
    if (!is_wide) {
        if (domain <= kSamplerTileItems) {
            sampling_build_truncated_small(column, 0, domain, cfg, red_val, red_idx, cand_val,
                                           cand_idx, prob, &n_support, sh_ov, sh_ov_len);
        } else {
            sampling_build_truncated_block_fast(column, 0, domain, cfg, &fallback_storage, cand_val,
                                                cand_idx, prob, &n_support, sh_ov, sh_ov_len);
        }
        if (tid == 0) {
            const float u = sampling_uniform(cfg.seed, key.position, key.purpose, 0u);
            node_targets[r_off + col] =
                sampling_pick_from_support(cand_idx, prob, n_support, -1, u);
        }
        return;
    }
    if (domain <= kSamplerSortTile) {
        const auto* keys =
            sampling_sort_local(column, domain, cfg, scratch.filtered, sh_ov, sh_ov_len);
        const ExactSample res = sampling_sorted(keys, domain, cfg, key.position, key.purpose,
                                                scratch.filtered, 0ull, -1);
        if (tid == 0) {
            node_targets[r_off + col] =
                (res.token == INT_MAX || res.token < 0 || res.token >= domain) ? 0 : res.token;
        }
        return;
    }
    // Generic radix filtered fallback when domain > kSamplerSortTile without histogram workspace.
    float local_top = -CUDART_INF_F;
    for (int v = tid; v < domain; v += blockDim.x) {
        local_top =
            fmaxf(local_top, sampling_adjusted_logit(logit_value(column[v]), v, cfg, sh_ov, sh_ov_len));
    }
    const float top = exact_max(local_top, scratch.untruncated);
    if (!isfinite(top)) {
        if (tid == 0) { node_targets[r_off + col] = 0; }
        return;
    }
    const float floor_val = cfg.min_p > 0.0f ? top + cfg.temperature * logf(cfg.min_p) : -CUDART_INF_F;
    double local_sum = 0.0;
    for (int v = tid; v < domain; v += blockDim.x) {
        const float x = sampling_adjusted_logit(logit_value(column[v]), v, cfg, sh_ov, sh_ov_len);
        if (isfinite(x) && x >= floor_val) { local_sum += exp((double(x) - top) / cfg.temperature); }
    }
    const double total = exact_sum(local_sum, scratch.untruncated);
    unsigned long long best = 0ull;
    for (int v = tid; v < domain; v += blockDim.x) {
        const float x = sampling_adjusted_logit(logit_value(column[v]), v, cfg, sh_ov, sh_ov_len);
        if (!isfinite(x) || x < floor_val) { continue; }
        const double p_Approx = total;
        (void)p_Approx;
        const auto draw = sampling_sort_key(
            (x - top) / cfg.temperature +
                sampling_gumbel(cfg.seed, key.position, key.purpose, static_cast<unsigned>(v)),
            v);
        if (draw > best) { best = draw; }
    }
    __shared__ unsigned long long warp_keys[kSamplerBlock / 32];
    best = sampling_block_max_key(best, warp_keys);
    if (tid == 0) { node_targets[r_off + col] = best != 0ull ? sampling_key_index(best) : 0; }
}

__launch_bounds__(32) __global__ void speculative_tree_walk_kernel(
    const std::int32_t* __restrict__ tree_ids, const std::int8_t* __restrict__ tree_parents,
    const std::int32_t* __restrict__ tree_count, const std::int32_t* __restrict__ current_extents,
    std::int32_t* __restrict__ lengths, std::int32_t* __restrict__ anchors,
    std::int32_t* __restrict__ licensed_tokens, std::int32_t* __restrict__ licensed_counts,
    std::int32_t* __restrict__ accepted, std::int32_t* __restrict__ winning_nodes,
    std::int32_t* __restrict__ winning_leaf, const SamplingConfig* configs, int domain,
    int max_nodes) {
    if (threadIdx.x != 0) { return; }
    const int row                   = static_cast<int>(blockIdx.x);
    const SamplingConfig cfg        = configs[row];
    const int active_n              = speculative_tree_active_nodes(tree_count, current_extents, max_nodes, row);
    const std::size_t r_off         = static_cast<std::size_t>(row) * max_nodes;
    const std::int32_t* row_ids     = tree_ids + r_off;
    const std::int8_t* row_parents  = tree_parents + r_off;
    std::int32_t* row_lic           = licensed_tokens + r_off;
    std::int32_t* row_win           = winning_nodes + r_off;

    std::int32_t targets[kSpeculativeTreeMaxNodes];
    for (int i = 0; i < active_n; ++i) { targets[i] = row_lic[i]; }

    int u              = 0;
    int a              = 0;
    row_win[0]         = 0;
    std::int32_t tstar = targets[0];
    while (true) {
        int next_v = -1;
        for (int v = u + 1; v < active_n; ++v) {
            if (static_cast<int>(row_parents[v]) == u && row_ids[v] == tstar) {
                next_v = v;
                break;
            }
        }
        if (next_v < 0 || a + 1 >= active_n) { break; }
        row_lic[a] = tstar;
        ++a;
        row_win[a] = next_v;
        u          = next_v;
        tstar      = targets[u];
    }
    row_lic[a] = tstar;
    for (int i = a + 1; i < max_nodes; ++i) { row_lic[i] = 0; }
    const int produced   = a + 1;
    licensed_counts[row] = produced;
    accepted[row]        = a;
    anchors[row]         = tstar;
    winning_leaf[row]    = u;
    lengths[row] += produced;
    if (cfg.token_counts != nullptr &&
        (cfg.temperature > 0.0f || speculative_has_penalties(cfg))) {
        for (int i = 0; i < produced; ++i) {
            const int tok = row_lic[i];
            if (tok >= 0 && tok < domain) { atomicAdd(&cfg.token_counts[tok], 1); }
        }
    }
}

struct SpeculativeTreeKvPack {
    SpeculativeTreeKvLayerCompaction layers[kSpeculativeTreeMaxCompactLayers];
    std::int32_t count = 0;
};

__device__ __forceinline__ void speculative_copy_bytes_block(void* dst_raw, const void* src_raw,
                                                             std::size_t bytes, int tid,
                                                             int block_threads) {
    auto* dst       = static_cast<std::uint8_t*>(dst_raw);
    const auto* src = static_cast<const std::uint8_t*>(src_raw);
    if (((reinterpret_cast<std::uintptr_t>(dst) | reinterpret_cast<std::uintptr_t>(src) | bytes) &
         15u) == 0u) {
        auto* d4       = reinterpret_cast<uint4*>(dst);
        const auto* s4 = reinterpret_cast<const uint4*>(src);
        const std::size_t n4 = bytes >> 4;
        for (std::size_t i = static_cast<std::size_t>(tid); i < n4;
             i += static_cast<std::size_t>(block_threads)) {
            d4[i] = s4[i];
        }
    } else if (((reinterpret_cast<std::uintptr_t>(dst) | reinterpret_cast<std::uintptr_t>(src) |
                 bytes) &
                3u) == 0u) {
        auto* d1       = reinterpret_cast<std::uint32_t*>(dst);
        const auto* s1 = reinterpret_cast<const std::uint32_t*>(src);
        const std::size_t n1 = bytes >> 2;
        for (std::size_t i = static_cast<std::size_t>(tid); i < n1;
             i += static_cast<std::size_t>(block_threads)) {
            d1[i] = s1[i];
        }
    } else {
        for (std::size_t i = static_cast<std::size_t>(tid); i < bytes;
             i += static_cast<std::size_t>(block_threads)) {
            dst[i] = src[i];
        }
    }
}

__global__ void speculative_compact_kv_layers_kernel(
    const std::int32_t* __restrict__ winning_nodes,
    const std::int32_t* __restrict__ accepted_drafts,
    const std::int32_t* __restrict__ base_positions,
    const std::int32_t* __restrict__ kv_table_row,
    SpeculativeTreeKvPack pack,
    int max_nodes) {
    const int layer_idx = static_cast<int>(blockIdx.x);
    const int kv_head   = static_cast<int>(blockIdx.y);
    const int lane_idx  = static_cast<int>(blockIdx.z);
    if (layer_idx >= pack.count) { return; }
    const SpeculativeTreeKvLayerCompaction layer = pack.layers[layer_idx];
    if (kv_head >= layer.kv_heads) { return; }
    const std::size_t r_off = static_cast<std::size_t>(lane_idx) * max_nodes;
    const std::int32_t* row_win = winning_nodes + r_off;
    const int a        = max(0, accepted_drafts[lane_idx]);
    const int base_pos = base_positions[r_off];
    const int row      = kv_table_row != nullptr ? kv_table_row[lane_idx] : lane_idx;
    const std::int32_t* bt =
        layer.block_tables + static_cast<std::int64_t>(row) * layer.table_stride;
    const int tid = static_cast<int>(threadIdx.x);

    for (int step = 1; step <= a; ++step) {
        const int src_slot = row_win[step];
        if (src_slot == step) { continue; }
        const int src_pos  = base_pos + src_slot;
        const int dst_pos  = base_pos + step;
        const int src_page = paged_kv_physical_page(bt, src_pos);
        const int dst_page = paged_kv_physical_page(bt, dst_pos);
        const std::int64_t src_cell =
            (static_cast<std::int64_t>(src_page) * layer.kv_heads + kv_head) * kPagedKVPageSize +
            (src_pos & kPagedKVPageMask);
        const std::int64_t dst_cell =
            (static_cast<std::int64_t>(dst_page) * layer.kv_heads + kv_head) * kPagedKVPageSize +
            (dst_pos & kPagedKVPageMask);
        if (layer.code_bytes_per_cell > 0) {
            const std::size_t cb = static_cast<std::size_t>(layer.code_bytes_per_cell);
            speculative_copy_bytes_block(static_cast<std::uint8_t*>(layer.k_pages) + dst_cell * cb,
                                         static_cast<const std::uint8_t*>(layer.k_pages) + src_cell * cb,
                                         cb, tid, blockDim.x);
            speculative_copy_bytes_block(static_cast<std::uint8_t*>(layer.v_pages) + dst_cell * cb,
                                         static_cast<const std::uint8_t*>(layer.v_pages) + src_cell * cb,
                                         cb, tid, blockDim.x);
        }
        if (layer.scale_bytes_per_cell > 0 && layer.k_scales != nullptr && layer.v_scales != nullptr) {
            const std::size_t sb = static_cast<std::size_t>(layer.scale_bytes_per_cell);
            speculative_copy_bytes_block(
                static_cast<std::uint8_t*>(layer.k_scales) + dst_cell * sb,
                static_cast<const std::uint8_t*>(layer.k_scales) + src_cell * sb, sb, tid,
                blockDim.x);
            speculative_copy_bytes_block(
                static_cast<std::uint8_t*>(layer.v_scales) + dst_cell * sb,
                static_cast<const std::uint8_t*>(layer.v_scales) + src_cell * sb, sb, tid,
                blockDim.x);
        }
        __syncthreads();
    }
}

__global__ void speculative_compact_gdn_records_kernel(
    const std::int32_t* __restrict__ winning_nodes,
    const std::int32_t* __restrict__ accepted_drafts,
    SpeculativeTreeGdnCompaction gdn,
    int max_nodes) {
    const int layer = static_cast<int>(blockIdx.x);
    const int plane = static_cast<int>(blockIdx.y);
    const int row   = static_cast<int>(blockIdx.z);
    if (layer >= gdn.layers) { return; }

    const void* src_base          = nullptr;
    void* dst_base                = nullptr;
    std::size_t src_layer_stride  = 0;
    std::size_t dst_layer_stride  = 0;
    std::size_t col_bytes         = 0;
    if (plane == 0) {
        src_base         = gdn.src_conv;
        dst_base         = gdn.dst_conv;
        src_layer_stride = gdn.src_conv_layer_stride;
        dst_layer_stride = gdn.dst_conv_layer_stride;
        col_bytes        = gdn.conv_col_bytes;
    } else if (plane == 1) {
        src_base         = gdn.src_key;
        dst_base         = gdn.dst_key;
        src_layer_stride = gdn.src_key_layer_stride;
        dst_layer_stride = gdn.dst_key_layer_stride;
        col_bytes        = gdn.key_col_bytes;
    } else if (plane == 2) {
        src_base         = gdn.src_value;
        dst_base         = gdn.dst_value;
        src_layer_stride = gdn.src_value_layer_stride;
        dst_layer_stride = gdn.dst_value_layer_stride;
        col_bytes        = gdn.value_col_bytes;
    } else if (plane == 3) {
        src_base         = gdn.src_gate;
        dst_base         = gdn.dst_gate;
        src_layer_stride = gdn.src_gate_layer_stride;
        dst_layer_stride = gdn.dst_gate_layer_stride;
        col_bytes        = gdn.gate_col_bytes;
    } else {
        src_base         = gdn.src_beta;
        dst_base         = gdn.dst_beta;
        src_layer_stride = gdn.src_beta_layer_stride;
        dst_layer_stride = gdn.dst_beta_layer_stride;
        col_bytes        = gdn.beta_col_bytes;
    }
    if (src_base == nullptr || dst_base == nullptr || col_bytes == 0) { return; }

    const std::int32_t* row_win =
        winning_nodes + static_cast<std::size_t>(row) * static_cast<std::size_t>(max_nodes);
    const int a     = max(0, accepted_drafts[row]);
    const int tid   = static_cast<int>(threadIdx.x);
    const int src_w = gdn.src_width > 0 ? gdn.src_width : max_nodes;
    const int dst_w = gdn.dst_width > 0 ? gdn.dst_width : src_w;
    const auto* src_layer =
        static_cast<const std::uint8_t*>(src_base) +
        static_cast<std::size_t>(layer) * src_layer_stride +
        static_cast<std::size_t>(row) * static_cast<std::size_t>(src_w) * col_bytes;
    auto* dst_layer =
        static_cast<std::uint8_t*>(dst_base) +
        static_cast<std::size_t>(layer) * dst_layer_stride +
        static_cast<std::size_t>(row) * static_cast<std::size_t>(dst_w) * col_bytes;
    const bool in_place = (src_layer == dst_layer);

    for (int step = 0; step <= a; ++step) {
        const int src_slot = row_win[step];
        if (in_place && src_slot == step) { continue; }
        speculative_copy_bytes_block(dst_layer + static_cast<std::size_t>(step) * col_bytes,
                                     src_layer + static_cast<std::size_t>(src_slot) * col_bytes,
                                     col_bytes, tid, blockDim.x);
        if (in_place) { __syncthreads(); }
    }
}

__global__ void speculative_compact_dflash_and_extras_kernel(
    const std::int32_t* __restrict__ winning_nodes,
    const std::int32_t* __restrict__ accepted_drafts,
    SpeculativeTreeDFlashFeatureCompaction dflash,
    SpeculativeTreeQsaRawKeysCompaction qsa,
    const std::int32_t* __restrict__ src_licensed_tokens,
    std::int32_t* __restrict__ dst_licensed_tokens,
    std::int32_t dst_licensed_width,
    int max_nodes) {
    const int kind = static_cast<int>(blockIdx.x);
    const int row  = static_cast<int>(blockIdx.y);
    const int a    = max(0, accepted_drafts[row]);
    const int tid  = static_cast<int>(threadIdx.x);
    const std::int32_t* row_win =
        winning_nodes + static_cast<std::size_t>(row) * static_cast<std::size_t>(max_nodes);

    if (kind == 0) {
        if (dflash.src_features == nullptr || dflash.dst_features == nullptr ||
            dflash.feature_rows <= 0) {
            return;
        }
        const int lane  = dflash.dst_lane != nullptr ? max(0, dflash.dst_lane[row]) : row;
        const int src_w = dflash.src_width > 0 ? dflash.src_width : max_nodes;
        const std::size_t col_bytes =
            static_cast<std::size_t>(dflash.feature_rows) * sizeof(__nv_bfloat16);
        const auto* src_base = static_cast<const std::uint8_t*>(dflash.src_features) +
                               static_cast<std::size_t>(row) * static_cast<std::size_t>(src_w) *
                                   col_bytes;
        auto* dst_base = static_cast<std::uint8_t*>(dflash.dst_features) +
                         static_cast<std::size_t>(lane) * static_cast<std::size_t>(dflash.dst_width) *
                             col_bytes;
        const bool in_place = (src_base == dst_base);
        for (int step = 0; step <= a; ++step) {
            const int src_slot = row_win[step];
            if (in_place && src_slot == step) { continue; }
            speculative_copy_bytes_block(dst_base + static_cast<std::size_t>(step) * col_bytes,
                                         src_base + static_cast<std::size_t>(src_slot) * col_bytes,
                                         col_bytes, tid, blockDim.x);
            if (in_place) { __syncthreads(); }
        }
        return;
    }

    if (kind == 1) {
        if (tid == 0 && src_licensed_tokens != nullptr && dst_licensed_tokens != nullptr &&
            dst_licensed_width > 0) {
            const std::int32_t* src_row =
                src_licensed_tokens +
                static_cast<std::size_t>(row) * static_cast<std::size_t>(max_nodes);
            std::int32_t* dst_row =
                dst_licensed_tokens +
                static_cast<std::size_t>(row) * static_cast<std::size_t>(dst_licensed_width);
            const int prod = min(a + 1, dst_licensed_width);
            if (src_row != dst_row) {
                for (int i = 0; i < prod; ++i) { dst_row[i] = src_row[i]; }
            }
            for (int i = prod; i < dst_licensed_width; ++i) { dst_row[i] = 0; }
        }
        return;
    }

    const int qsa_layer = kind - 2;
    if (qsa.raw_keys == nullptr || qsa_layer < 0 || qsa_layer >= qsa.num_layers ||
        qsa.qsa_head_dim <= 0 || qsa.width <= 0) {
        return;
    }
    const std::size_t col_bytes =
        static_cast<std::size_t>(qsa.qsa_head_dim) * sizeof(__nv_bfloat16);
    const std::size_t layer_cols =
        qsa.layer_stride_cols > 0 ? qsa.layer_stride_cols : static_cast<std::size_t>(qsa.width);
    const std::size_t batch_cols =
        qsa.batch_stride_cols > 0 ? qsa.batch_stride_cols
                                  : layer_cols * static_cast<std::size_t>(qsa.num_layers);
    auto* layer_ptr = static_cast<std::uint8_t*>(qsa.raw_keys) +
                      (static_cast<std::size_t>(row) * batch_cols +
                       static_cast<std::size_t>(qsa_layer) * layer_cols) *
                          col_bytes;
    for (int step = 1; step <= a; ++step) {
        const int src_slot = row_win[step];
        if (src_slot == step) { continue; }
        speculative_copy_bytes_block(layer_ptr + static_cast<std::size_t>(step) * col_bytes,
                                     layer_ptr + static_cast<std::size_t>(src_slot) * col_bytes,
                                     col_bytes, tid, blockDim.x);
        __syncthreads();
    }
}

// ============================================================================
// Sequoia Exact Without-Replacement Multi-Branch Tree Verification
// ============================================================================

__device__ __forceinline__ int speculative_sequoia_load_unique_q(
    const std::int32_t* q_ids_row, const float* q_probs_row, int q_top_k, int domain,
    std::int32_t* u_ids, double* u_probs) {
    int n_q             = 0;
    double q_sum        = 0.0;
    const int k_clamped = min(q_top_k, 32);
    for (int j = 0; j < k_clamped; ++j) {
        const int id  = q_ids_row[j];
        const float p = q_probs_row[j];
        if (id < 0 || id >= domain || !(p > 0.0f) || !isfinite(p)) { continue; }
        int found = -1;
        for (int r = 0; r < n_q; ++r) {
            if (u_ids[r] == id) {
                found = r;
                break;
            }
        }
        if (found >= 0) {
            u_probs[found] += static_cast<double>(p);
        } else {
            u_ids[n_q]   = id;
            u_probs[n_q] = static_cast<double>(p);
            ++n_q;
        }
        q_sum += static_cast<double>(p);
    }
    if (q_sum > 0.0) {
        const double inv = 1.0 / q_sum;
        for (int r = 0; r < n_q; ++r) { u_probs[r] *= inv; }
    }
    return n_q;
}

__device__ __forceinline__ bool speculative_sequoia_in_ids(
    const std::int32_t* u_ids, int n_q, int token) {
    for (int j = 0; j < n_q; ++j) {
        if (u_ids[j] == token) { return true; }
    }
    return false;
}

__device__ __forceinline__ int speculative_sequoia_pick_q_double(
    const std::int32_t* u_ids, const double* probs, int n_q, float u01) {
    double mass = 0.0;
    for (int j = 0; j < n_q; ++j) {
        if (probs[j] > 0.0) { mass += probs[j]; }
    }
    if (!(mass > 0.0)) { return n_q > 0 ? u_ids[0] : 0; }
    const double goal = static_cast<double>(u01) * mass;
    double acc        = 0.0;
    int picked        = u_ids[0];
    for (int j = 0; j < n_q; ++j) {
        if (!(probs[j] > 0.0)) { continue; }
        acc += probs[j];
        picked = u_ids[j];
        if (goal < acc) { return picked; }
    }
    return picked;
}

__device__ __forceinline__ int speculative_sequoia_run_children(
    const std::int32_t* tree_ids, const std::int8_t* tree_parents, int active_n,
    int u, int pos, const SamplingConfig& cfg, const std::int32_t* u_ids,
    const double* u_probs, int n_q, double* p_q, double& m_out, int& out_children_count) {
    int children[kSpeculativeTreeMaxNodes];
    int b = 0;
    for (int v = u + 1; v < active_n; ++v) {
        if (static_cast<int>(tree_parents[v]) == u) { children[b++] = v; }
    }
    out_children_count = b;
    if (b == 0 || n_q <= 0) { return -1; }

    bool excluded[32];
    double q_rem = 0.0;
    for (int j = 0; j < n_q; ++j) {
        excluded[j] = false;
        q_rem += u_probs[j];
    }

    for (int m = 0; m < b; ++m) {
        const int v_m = children[m];
        const int x_m = tree_ids[v_m];
        int j_x       = -1;
        for (int j = 0; j < n_q; ++j) {
            if (u_ids[j] == x_m) {
                j_x = j;
                break;
            }
        }
        const double q_x =
            (j_x >= 0 && !excluded[j_x] && q_rem > 0.0) ? (u_probs[j_x] / q_rem) : 0.0;
        const double p_x   = (j_x >= 0) ? p_q[j_x] : 0.0;
        const double alpha = (q_x > 0.0) ? fmin(1.0, p_x / q_x) : 0.0;
        const float u_acc  = sampling_uniform(cfg.seed, pos, kSamplePurposeSpeculativeAccept,
                                              static_cast<unsigned int>(m));
        if (static_cast<double>(u_acc) < alpha) { return v_m; }

        double p_new[32];
        double z_m = m_out;
        for (int j = 0; j < n_q; ++j) {
            const double q_j   = (!excluded[j] && q_rem > 0.0) ? (u_probs[j] / q_rem) : 0.0;
            const double rem_j = p_q[j] - q_j;
            p_new[j]           = rem_j > 0.0 ? rem_j : 0.0;
            z_m += p_new[j];
        }
        if (z_m > 0.0) {
            const double inv_z = 1.0 / z_m;
            for (int j = 0; j < n_q; ++j) { p_q[j] = p_new[j] * inv_z; }
            m_out *= inv_z;
        }
        if (j_x >= 0 && !excluded[j_x]) {
            excluded[j_x] = true;
            q_rem         = fmax(0.0, q_rem - u_probs[j_x]);
        }
    }
    return -1;
}

__device__ __forceinline__ int speculative_sequoia_pick_from_dist(
    const int* dist_idx, const float* dist_prob, int n, const std::int32_t* u_ids, int n_q,
    bool skip_u_ids, float u01) {
    double mass = 0.0;
    for (int i = 0; i < n; ++i) {
        if (skip_u_ids && speculative_sequoia_in_ids(u_ids, n_q, dist_idx[i])) { continue; }
        if (dist_prob[i] > 0.0f) { mass += static_cast<double>(dist_prob[i]); }
    }
    if (!(mass > 0.0)) {
        for (int i = 0; i < n; ++i) {
            if (dist_prob[i] > 0.0f) { mass += static_cast<double>(dist_prob[i]); }
        }
        skip_u_ids = false;
    }
    if (!(mass > 0.0)) { return n > 0 ? dist_idx[0] : 0; }
    const double goal = static_cast<double>(u01) * mass;
    double acc        = 0.0;
    int picked        = n > 0 ? dist_idx[0] : 0;
    for (int i = 0; i < n; ++i) {
        if (skip_u_ids && speculative_sequoia_in_ids(u_ids, n_q, dist_idx[i])) { continue; }
        if (!(dist_prob[i] > 0.0f)) { continue; }
        acc += static_cast<double>(dist_prob[i]);
        picked = dist_idx[i];
        if (goal < acc) { return picked; }
    }
    return picked;
}

__device__ __forceinline__ void speculative_sequoia_walk_from_dist(
    const std::int32_t* tree_ids, const std::int8_t* tree_parents, int active_n,
    const std::int32_t* tree_q_ids, const float* tree_q_probs, int q_top_k, int domain, int u,
    int pos, const SamplingConfig& cfg, const int* dist_idx, const float* dist_prob, int n,
    int& out_next_u, int& out_terminal_tok) {
    std::int32_t u_ids[32];
    double u_probs[32];
    const int n_q = speculative_sequoia_load_unique_q(
        tree_q_ids + static_cast<std::size_t>(u) * q_top_k,
        tree_q_probs + static_cast<std::size_t>(u) * q_top_k, q_top_k, domain, u_ids, u_probs);
    double p_q[32];
    double s_in = 0.0;
    for (int j = 0; j < n_q; ++j) {
        double p_j   = 0.0;
        const int id = u_ids[j];
        for (int i = 0; i < n; ++i) {
            if (dist_idx[i] == id) {
                p_j = static_cast<double>(dist_prob[i]);
                break;
            }
        }
        p_q[j] = p_j;
        s_in += p_j;
    }
    double m_out = 0.0;
    for (int i = 0; i < n; ++i) {
        if (!speculative_sequoia_in_ids(u_ids, n_q, dist_idx[i])) {
            m_out += static_cast<double>(dist_prob[i]);
        }
    }
    const double norm = s_in + m_out;
    if (norm > 0.0) {
        const double inv = 1.0 / norm;
        for (int j = 0; j < n_q; ++j) { p_q[j] *= inv; }
        m_out *= inv;
    }

    int b = 0;
    const int next_u = speculative_sequoia_run_children(
        tree_ids, tree_parents, active_n, u, pos, cfg, u_ids, u_probs, n_q, p_q, m_out, b);
    if (next_u >= 0) {
        out_next_u       = next_u;
        out_terminal_tok = tree_ids[next_u];
        return;
    }
    out_next_u = -1;
    if (b == 0) {
        const float u_b = sampling_uniform(cfg.seed, pos, kSamplePurposeSpeculativeBonus, 0u);
        out_terminal_tok =
            speculative_sequoia_pick_from_dist(dist_idx, dist_prob, n, u_ids, 0, false, u_b);
        return;
    }
    double m_in = 0.0;
    for (int j = 0; j < n_q; ++j) { m_in += p_q[j]; }
    const float u_coin =
        sampling_uniform(cfg.seed, pos, kSamplePurposeSpeculativeCorrection, 0xfffffffeu);
    if (m_in > 0.0 && (m_out <= 1e-12 || static_cast<double>(u_coin) < m_in / (m_in + m_out))) {
        const float u_in =
            sampling_uniform(cfg.seed, pos, kSamplePurposeSpeculativeCorrection, 0xfffffffdu);
        out_terminal_tok = speculative_sequoia_pick_q_double(u_ids, p_q, n_q, u_in);
    } else {
        const float u_out =
            sampling_uniform(cfg.seed, pos, kSamplePurposeSpeculativeCorrection, 0xfffffffdu);
        out_terminal_tok =
            speculative_sequoia_pick_from_dist(dist_idx, dist_prob, n, u_ids, n_q, true, u_out);
    }
}

__device__ __forceinline__ void speculative_sequoia_commit(
    int u, int a, std::int32_t tstar, const std::int32_t* winning_nodes,
    std::int32_t* licensed_tokens, std::int32_t* licensed_counts, std::int32_t* accepted,
    std::int32_t* anchors, std::int32_t* winning_leaf, std::int32_t* lengths,
    const SamplingConfig& cfg, int domain, int max_nodes) {
    licensed_tokens[a] = tstar;
    for (int i = a + 1; i < max_nodes; ++i) { licensed_tokens[i] = 0; }
    const int produced = a + 1;
    licensed_counts[0] = produced;
    accepted[0]        = a;
    anchors[0]         = tstar;
    winning_leaf[0]    = u;
    lengths[0] += produced;
    if (cfg.token_counts != nullptr &&
        (cfg.temperature > 0.0f || speculative_has_penalties(cfg))) {
        for (int i = 0; i < produced; ++i) {
            const int tok = licensed_tokens[i];
            if (tok >= 0 && tok < domain) { atomicAdd(&cfg.token_counts[tok], 1); }
        }
    }
    (void)winning_nodes;
}

__launch_bounds__(32) __global__ void speculative_tree_sequoia_walk_topk_kernel(
    const std::int32_t* __restrict__ tree_ids, const std::int8_t* __restrict__ tree_parents,
    const std::int8_t* __restrict__ tree_depths, const std::int32_t* __restrict__ tree_count,
    const std::int32_t* __restrict__ tree_q_ids, const float* __restrict__ tree_q_probs,
    int tree_q_top_k, const std::int32_t* __restrict__ current_extents,
    std::int32_t* __restrict__ lengths, std::int32_t* __restrict__ anchors,
    std::int32_t* __restrict__ licensed_tokens, std::int32_t* __restrict__ licensed_counts,
    std::int32_t* __restrict__ accepted, std::int32_t* __restrict__ winning_nodes,
    std::int32_t* __restrict__ winning_leaf, const SamplingConfig* configs, int domain,
    int max_nodes, SamplingWorkspace workspace, std::size_t workspace_row_stride = 0) {
    if (threadIdx.x != 0) { return; }
    const int row            = static_cast<int>(blockIdx.x);
    const SamplingConfig cfg = configs[row];
    if (!(cfg.temperature > 0.0f) || sampling_wide(cfg) || domain <= kSamplerTileItems) {
        return;
    }
    workspace = speculative_workspace_row(workspace, workspace_row_stride, row);
    const int active_n = speculative_tree_active_nodes(tree_count, current_extents, max_nodes, row);
    const std::size_t r_off       = static_cast<std::size_t>(row) * max_nodes;
    const std::size_t q_off       = r_off * static_cast<std::size_t>(tree_q_top_k);
    const std::int32_t* row_ids   = tree_ids + r_off;
    const std::int8_t* row_pars   = tree_parents + r_off;
    const std::int8_t* row_deps   = tree_depths != nullptr ? (tree_depths + r_off) : nullptr;
    const std::int32_t* row_q_ids = tree_q_ids + q_off;
    const float* row_q_probs      = tree_q_probs + q_off;
    std::int32_t* row_lic         = licensed_tokens + r_off;
    std::int32_t* row_win         = winning_nodes + r_off;

    const int base_len = lengths[row];
    int u              = 0;
    int a              = 0;
    row_win[0]         = 0;

    while (true) {
        const int depth        = row_deps != nullptr ? static_cast<int>(row_deps[u]) : a;
        const int pos          = base_len + depth + 1;
        const int n            = workspace.dist_support[u];
        const int* dist_idx    = workspace.dist_idx + sampling_dist_offset(u, 0);
        const float* dist_prob = workspace.dist_prob + sampling_dist_offset(u, 0);
        int next_u             = -1;
        int tstar              = 0;
        speculative_sequoia_walk_from_dist(
            row_ids, row_pars, active_n, row_q_ids, row_q_probs, tree_q_top_k, domain, u, pos, cfg,
            dist_idx, dist_prob, n, next_u, tstar);
        if (next_u >= 0 && a + 1 < active_n) {
            row_lic[a] = tstar;
            ++a;
            row_win[a] = next_u;
            u          = next_u;
        } else {
            speculative_sequoia_commit(u, a, tstar, row_win, row_lic, licensed_counts + row,
                                       accepted + row, anchors + row, winning_leaf + row,
                                       lengths + row, cfg, domain, max_nodes);
            break;
        }
    }
}

template <typename LogitT>
__launch_bounds__(kSamplerBlock) __global__ void speculative_tree_sequoia_walk_filtered_kernel(
    const LogitT* __restrict__ logits, const std::int32_t* __restrict__ tree_ids,
    const std::int8_t* __restrict__ tree_parents, const std::int8_t* __restrict__ tree_depths,
    const std::int32_t* __restrict__ tree_count, const std::int32_t* __restrict__ tree_q_ids,
    const float* __restrict__ tree_q_probs, int tree_q_top_k,
    const std::int32_t* __restrict__ current_extents, std::int32_t* __restrict__ lengths,
    std::int32_t* __restrict__ anchors, std::int32_t* __restrict__ licensed_tokens,
    std::int32_t* __restrict__ licensed_counts, std::int32_t* __restrict__ accepted,
    std::int32_t* __restrict__ winning_nodes, std::int32_t* __restrict__ winning_leaf,
    const SamplingConfig* configs, int domain, int physical_rows, int max_nodes,
    unsigned char* hist_base, std::size_t col_bytes) {
    const int row            = static_cast<int>(blockIdx.x);
    const SamplingConfig cfg = configs[row];
    if (!sampling_filtered_wide(cfg)) { return; }
    const int tid      = static_cast<int>(threadIdx.x);
    const int active_n = speculative_tree_active_nodes(tree_count, current_extents, max_nodes, row);
    const std::size_t r_off       = static_cast<std::size_t>(row) * max_nodes;
    const std::size_t q_off       = r_off * static_cast<std::size_t>(tree_q_top_k);
    const std::int32_t* row_ids   = tree_ids + r_off;
    const std::int8_t* row_pars   = tree_parents + r_off;
    const std::int8_t* row_deps   = tree_depths != nullptr ? (tree_depths + r_off) : nullptr;
    const std::int32_t* row_q_ids = tree_q_ids + q_off;
    const float* row_q_probs      = tree_q_probs + q_off;
    std::int32_t* row_lic         = licensed_tokens + r_off;
    std::int32_t* row_win         = winning_nodes + r_off;

    __shared__ union {
        typename SamplingGroupSort::TempStorage sort;
        unsigned long long cand_keys[kSamplerGroupTileItems];
        ExactSamplingScratch exact;
        struct {
            unsigned int cnt[256];
            unsigned long long sum_u64[256];
        } radix;
    } sh;
    __shared__ double sh_mass[kSamplerBlock];
    __shared__ unsigned long long sh_warp_keys[kSamplerBlock / 32];
    __shared__ std::int32_t sh_ov[kSpeculativeTreeMaxNodes];
    __shared__ int sh_ov_len;
    __shared__ int sh_depth;
    __shared__ int sh_support;
    __shared__ double sh_normalizer;
    __shared__ int sh_fell_short;
    __shared__ unsigned long long sh_prefix;
    __shared__ unsigned int sh_rem;
    __shared__ double sh_acc_sum;
    __shared__ std::int32_t sh_u_ids[32];
    __shared__ double sh_u_probs[32];
    __shared__ double sh_p_q[32];
    __shared__ int sh_n_q;
    __shared__ int sh_cur_u;
    __shared__ int sh_cur_a;
    __shared__ int sh_next_u;
    __shared__ int sh_need_outside;
    __shared__ int sh_terminal_tok;
    __shared__ int sh_purpose;
    __shared__ int sh_pos;

    if (tid == 0) {
        sh_cur_u   = 0;
        sh_cur_a   = 0;
        row_win[0] = 0;
    }
    __syncthreads();

    const int base_len = lengths[row];
    while (true) {
        const int u = sh_cur_u;
        if (tid == 0) {
            speculative_tree_path_overlay(row_ids, row_pars, row_deps, u, max_nodes, sh_ov,
                                          sh_ov_len, sh_depth);
            sh_pos          = base_len + sh_depth + 1;
            sh_next_u       = -1;
            sh_need_outside = 0;
            sh_terminal_tok = 0;
            sh_n_q          = 0;
            sh_purpose      = kSamplePurposeSpeculativeBonus;
        }
        __syncthreads();

        const SpecFilteredColHeader* hdr =
            speculative_filtered_col_ptr(hist_base, col_bytes, row, max_nodes, u);
        if (hdr->empty_col != 0) {
            if (tid == 0) {
                speculative_sequoia_commit(u, sh_cur_a, 0, row_win, row_lic, licensed_counts + row,
                                           accepted + row, anchors + row, winning_leaf + row,
                                           lengths + row, cfg, domain, max_nodes);
            }
            return;
        }

        const LogitT* column =
            logits + (static_cast<std::int64_t>(row) * max_nodes + u) * physical_rows;
        const float top            = hdr->top;
        const float floor_val      = hdr->floor_val;
        bool use_fallback          = false;
        unsigned long long key_cut = 0ull;
        double radix_norm          = 0.0;
        (void)speculative_tree_filtered_prepare_col(
            column, cfg, domain, sh_ov, sh_ov_len, hdr, sh, sh_mass, sh_support, sh_normalizer,
            sh_fell_short, sh_prefix, sh_rem, sh_acc_sum, true, use_fallback, key_cut, radix_norm);

        if (tid == 0) {
            int b = 0;
            for (int v = u + 1; v < active_n; ++v) {
                if (static_cast<int>(row_pars[v]) == u) { ++b; }
            }
            if (b > 0) {
                const int n_q = speculative_sequoia_load_unique_q(
                    row_q_ids + static_cast<std::size_t>(u) * tree_q_top_k,
                    row_q_probs + static_cast<std::size_t>(u) * tree_q_top_k, tree_q_top_k,
                    domain, sh_u_ids, sh_u_probs);
                sh_n_q            = n_q;
                sh_purpose        = kSamplePurposeSpeculativeCorrection;
                const double norm = !use_fallback ? sh_normalizer : radix_norm;
                double s_in       = 0.0;
                for (int j = 0; j < n_q; ++j) {
                    const int tok = sh_u_ids[j];
                    const float x = sampling_adjusted_logit(logit_value(column[tok]), tok, cfg,
                                                            sh_ov, sh_ov_len);
                    double p_j = 0.0;
                    if (isfinite(x) && x >= floor_val && norm > 0.0 &&
                        sampling_sort_key(x, tok) >= key_cut) {
                        p_j = exp((double(x) - top) / cfg.temperature) / norm;
                    }
                    sh_p_q[j] = p_j;
                    s_in += p_j;
                }
                double m_out = fmax(0.0, 1.0 - s_in);
                int dummy_b  = 0;
                const int nxt = speculative_sequoia_run_children(
                    row_ids, row_pars, active_n, u, sh_pos, cfg, sh_u_ids, sh_u_probs, n_q,
                    sh_p_q, m_out, dummy_b);
                if (nxt >= 0 && sh_cur_a + 1 < active_n) {
                    const int accepted_tok = row_ids[nxt];
                    row_lic[sh_cur_a]      = accepted_tok;
                    ++sh_cur_a;
                    row_win[sh_cur_a] = nxt;
                    sh_cur_u          = nxt;
                    sh_next_u         = nxt;
                } else {
                    double m_in = 0.0;
                    for (int j = 0; j < n_q; ++j) { m_in += sh_p_q[j]; }
                    const float u_coin = sampling_uniform(
                        cfg.seed, sh_pos, kSamplePurposeSpeculativeCorrection, 0xfffffffeu);
                    if (m_in > 0.0 &&
                        (m_out <= 1e-12 || static_cast<double>(u_coin) < m_in / (m_in + m_out))) {
                        const float u_in = sampling_uniform(
                            cfg.seed, sh_pos, kSamplePurposeSpeculativeCorrection, 0xfffffffdu);
                        sh_terminal_tok =
                            speculative_sequoia_pick_q_double(sh_u_ids, sh_p_q, n_q, u_in);
                        sh_need_outside = 0;
                    } else {
                        sh_need_outside = 1;
                    }
                }
            } else {
                sh_n_q          = 0;
                sh_purpose      = kSamplePurposeSpeculativeBonus;
                sh_need_outside = 1;
            }
        }
        __syncthreads();

        if (sh_next_u >= 0) { continue; }

        if (sh_need_outside != 0) {
            unsigned long long best = 0ull;
            const int n_q           = sh_n_q;
            const int purpose       = sh_purpose;
            const int pos           = sh_pos;
            if (!use_fallback) {
                for (int i = tid; i < sh_support; i += kSamplerBlock) {
                    const auto ky   = sh.cand_keys[i];
                    const int token = sampling_key_index(ky);
                    if (n_q > 0 && speculative_sequoia_in_ids(sh_u_ids, n_q, token)) { continue; }
                    const auto draw = sampling_sort_key(
                        (sampling_key_float(ky) - top) / cfg.temperature +
                            sampling_gumbel(cfg.seed, pos, purpose, static_cast<unsigned>(token)),
                        token);
                    if (draw > best) { best = draw; }
                }
            } else {
                for (int v = tid; v < domain; v += blockDim.x) {
                    const float x =
                        sampling_adjusted_logit(logit_value(column[v]), v, cfg, sh_ov, sh_ov_len);
                    if (!isfinite(x) || x < floor_val) { continue; }
                    if (sampling_sort_key(x, v) < key_cut) { continue; }
                    if (n_q > 0 && speculative_sequoia_in_ids(sh_u_ids, n_q, v)) { continue; }
                    const auto draw = sampling_sort_key(
                        (x - top) / cfg.temperature +
                            sampling_gumbel(cfg.seed, pos, purpose, static_cast<unsigned>(v)),
                        v);
                    if (draw > best) { best = draw; }
                }
            }
            best = sampling_block_max_key(best, sh_warp_keys);
            if (tid == 0) {
                if (best != 0ull) {
                    sh_terminal_tok = sampling_key_index(best);
                } else if (n_q > 0) {
                    const float u_in = sampling_uniform(
                        cfg.seed, sh_pos, kSamplePurposeSpeculativeCorrection, 0xfffffffdu);
                    sh_terminal_tok = speculative_sequoia_pick_q_double(sh_u_ids, sh_p_q, n_q, u_in);
                } else {
                    sh_terminal_tok = !use_fallback ? sampling_key_index(sh.cand_keys[0]) : 0;
                }
            }
        }
        if (tid == 0) {
            speculative_sequoia_commit(u, sh_cur_a, sh_terminal_tok, row_win, row_lic,
                                       licensed_counts + row, accepted + row, anchors + row,
                                       winning_leaf + row, lengths + row, cfg, domain, max_nodes);
        }
        return;
    }
}

template <typename LogitT>
__launch_bounds__(kSamplerBlock) __global__ void speculative_tree_sequoia_untruncated_partial_kernel(
    const LogitT* __restrict__ logits, const std::int32_t* __restrict__ tree_ids,
    const std::int8_t* __restrict__ tree_parents, const std::int8_t* __restrict__ tree_depths,
    const std::int32_t* __restrict__ tree_count, const std::int32_t* __restrict__ tree_q_ids,
    const float* __restrict__ tree_q_probs, int tree_q_top_k,
    const std::int32_t* __restrict__ extents, const std::int32_t* __restrict__ lengths,
    const SamplingConfig* configs, int domain, int physical_rows, int k,
    unsigned long long* partials, std::size_t row_stride, int chunks, int batch = 1) {
    __shared__ SamplingRowAdmission rows;
    __shared__ ExactSamplingScratch scratch;
    __shared__ std::int32_t sh_tree_ov[kSpeculativeTreeMaxNodes];
    __shared__ int sh_tree_ov_len;
    __shared__ int sh_depth;
    __shared__ int sh_has_child;
    __shared__ int sh_q_ids[32];
    __shared__ unsigned int sh_q_bloom[8];
    const int width = k + 1;
    const int tid   = static_cast<int>(threadIdx.x);
    const auto take = [&](int row) { return sampling_untruncated(configs[row]); };
    sampling_for_each_unit(rows, batch, width, chunks, extents, take, [&](int row, int col, int chunk) {
        const int active_n = speculative_tree_active_nodes(tree_count, extents, width, row);
        if (col >= active_n) { return; }
        const std::size_t r_off       = static_cast<std::size_t>(row) * width;
        const std::int32_t* row_ids   = tree_ids + r_off;
        const std::int8_t* row_pars   = tree_parents + r_off;
        const std::int8_t* row_deps   = tree_depths != nullptr ? (tree_depths + r_off) : nullptr;
        const std::int32_t* row_q_ids = tree_q_ids + r_off * static_cast<std::size_t>(tree_q_top_k);
        const float* row_q_probs      = tree_q_probs + r_off * static_cast<std::size_t>(tree_q_top_k);
        if (tid < 8) { sh_q_bloom[tid] = 0u; }
        if (tid == 0) {
            speculative_tree_path_overlay(row_ids, row_pars, row_deps, col, width, sh_tree_ov,
                                          sh_tree_ov_len, sh_depth);
            int hc = 0;
            for (int v = col + 1; v < active_n; ++v) {
                if (static_cast<int>(row_pars[v]) == col) {
                    hc = 1;
                    break;
                }
            }
            sh_has_child = hc;
        }
        __syncthreads();
        if (sh_has_child != 0 && tid < tree_q_top_k && tid < 32) {
            const std::size_t q_off = static_cast<std::size_t>(col) * tree_q_top_k + tid;
            const int id            = row_q_ids[q_off];
            const float qp          = row_q_probs[q_off];
            const bool valid        = id >= 0 && id < domain && qp > 0.0f && isfinite(qp);
            sh_q_ids[tid]           = valid ? id : -1;
            if (valid) { atomicOr(&sh_q_bloom[(id >> 5) & 7], 1u << (id & 31)); }
        }
        __syncthreads();

        const SamplingConfig cfg = configs[row];
        const LogitT* column =
            logits + (static_cast<std::int64_t>(row) * width + col) * physical_rows;
        const float top = speculative_exact_column_max(
            speculative_exact_slot(partials, row_stride, row, 0, width, col, chunks), chunks,
            scratch);
        const float floor =
            cfg.min_p > 0.0f ? top + cfg.temperature * logf(cfg.min_p) : -CUDART_INF_F;
        const int purpose  = sh_has_child != 0 ? kSamplePurposeSpeculativeCorrection
                                               : kSamplePurposeSpeculativeBonus;
        const int position = lengths[row] + sh_depth + 1;
        const int begin    = chunk * kSamplerFullVocabChunkItems;
        const int end      = min(domain, begin + kSamplerFullVocabChunkItems);
        double total            = 0.0;
        unsigned long long best = 0ull;
        const int skip_lim      = min(tree_q_top_k, 32);
        for (int v = begin + tid; v < end; v += blockDim.x) {
            const float x =
                sampling_adjusted_logit(logit_value(column[v]), v, cfg, sh_tree_ov, sh_tree_ov_len);
            if (!isfinite(x) || x < floor) { continue; }
            total += exp((double(x) - top) / cfg.temperature);
            bool skip = false;
            if (sh_has_child != 0 && ((sh_q_bloom[(v >> 5) & 7] >> (v & 31)) & 1u)) {
                for (int t = 0; t < skip_lim; ++t) {
                    if (sh_q_ids[t] == v) {
                        skip = true;
                        break;
                    }
                }
            }
            if (!skip) {
                const auto key = sampling_sort_key(
                    (x - top) / cfg.temperature +
                        sampling_gumbel(cfg.seed, position, purpose, static_cast<unsigned>(v)),
                    v);
                if (key > best) { best = key; }
            }
        }
        total = exact_sum(total, scratch);
        best  = sampling_block_max_key(best, scratch.keys);
        if (tid == 0) {
            speculative_exact_slot(partials, row_stride, row, 1, width, col, chunks)[chunk] =
                static_cast<unsigned long long>(__double_as_longlong(total));
            speculative_exact_slot(partials, row_stride, row, 2, width, col, chunks)[chunk] = best;
        }
        __syncthreads();
    });
}

template <typename LogitT>
__launch_bounds__(kSamplerBlock) __global__ void speculative_tree_sequoia_walk_untruncated_kernel(
    const LogitT* __restrict__ logits, const std::int32_t* __restrict__ tree_ids,
    const std::int8_t* __restrict__ tree_parents, const std::int8_t* __restrict__ tree_depths,
    const std::int32_t* __restrict__ tree_count, const std::int32_t* __restrict__ tree_q_ids,
    const float* __restrict__ tree_q_probs, int tree_q_top_k,
    const std::int32_t* __restrict__ current_extents, std::int32_t* __restrict__ lengths,
    std::int32_t* __restrict__ anchors, std::int32_t* __restrict__ licensed_tokens,
    std::int32_t* __restrict__ licensed_counts, std::int32_t* __restrict__ accepted,
    std::int32_t* __restrict__ winning_nodes, std::int32_t* __restrict__ winning_leaf,
    const SamplingConfig* configs, int domain, int physical_rows, int max_nodes,
    unsigned long long* partials, std::size_t row_stride, int chunks) {
    const int row            = static_cast<int>(blockIdx.x);
    const SamplingConfig cfg = configs[row];
    if (!sampling_untruncated(cfg)) { return; }
    const int tid      = static_cast<int>(threadIdx.x);
    const int active_n = speculative_tree_active_nodes(tree_count, current_extents, max_nodes, row);
    const std::size_t r_off       = static_cast<std::size_t>(row) * max_nodes;
    const std::size_t q_off       = r_off * static_cast<std::size_t>(tree_q_top_k);
    const std::int32_t* row_ids   = tree_ids + r_off;
    const std::int8_t* row_pars   = tree_parents + r_off;
    const std::int8_t* row_deps   = tree_depths != nullptr ? (tree_depths + r_off) : nullptr;
    const std::int32_t* row_q_ids = tree_q_ids + q_off;
    const float* row_q_probs      = tree_q_probs + q_off;
    std::int32_t* row_lic         = licensed_tokens + r_off;
    std::int32_t* row_win         = winning_nodes + r_off;

    __shared__ ExactSamplingScratch scratch;
    __shared__ std::int32_t sh_ov[kSpeculativeTreeMaxNodes];
    __shared__ int sh_ov_len;
    __shared__ int sh_depth;
    __shared__ int sh_cur_u;
    __shared__ int sh_cur_a;
    __shared__ int sh_next_u;

    if (tid == 0) {
        sh_cur_u   = 0;
        sh_cur_a   = 0;
        row_win[0] = 0;
    }
    __syncthreads();

    const int base_len = lengths[row];
    while (true) {
        const int u = sh_cur_u;
        if (tid == 0) {
            speculative_tree_path_overlay(row_ids, row_pars, row_deps, u, max_nodes, sh_ov,
                                          sh_ov_len, sh_depth);
            sh_next_u = -1;
        }
        __syncthreads();

        const unsigned long long* sums =
            speculative_exact_slot(partials, row_stride, row, 1, max_nodes, u, chunks);
        const unsigned long long* keys =
            speculative_exact_slot(partials, row_stride, row, 2, max_nodes, u, chunks);
        const float top = speculative_exact_column_max(
            speculative_exact_slot(partials, row_stride, row, 0, max_nodes, u, chunks), chunks,
            scratch);
        double s             = 0.0;
        unsigned long long b = 0ull;
        for (int c = tid; c < chunks; c += blockDim.x) {
            s += __longlong_as_double(static_cast<long long>(sums[c]));
            if (keys[c] > b) { b = keys[c]; }
        }
        const double total            = exact_sum(s, scratch);
        const unsigned long long best = sampling_block_max_key(b, scratch.keys);

        if (tid == 0) {
            const int pos = base_len + sh_depth + 1;
            const LogitT* column =
                logits + (static_cast<std::int64_t>(row) * max_nodes + u) * physical_rows;
            const float floor =
                cfg.min_p > 0.0f ? top + cfg.temperature * logf(cfg.min_p) : -CUDART_INF_F;
            std::int32_t u_ids[32];
            double u_probs[32];
            const int n_q = speculative_sequoia_load_unique_q(
                row_q_ids + static_cast<std::size_t>(u) * tree_q_top_k,
                row_q_probs + static_cast<std::size_t>(u) * tree_q_top_k, tree_q_top_k, domain,
                u_ids, u_probs);
            double p_q[32];
            double s_in = 0.0;
            for (int j = 0; j < n_q; ++j) {
                const int tok = u_ids[j];
                const float x =
                    sampling_adjusted_logit(logit_value(column[tok]), tok, cfg, sh_ov, sh_ov_len);
                double p_j = 0.0;
                if (isfinite(x) && x >= floor && total > 0.0) {
                    p_j = exp((double(x) - top) / cfg.temperature) / total;
                }
                p_q[j] = p_j;
                s_in += p_j;
            }
            double m_out = fmax(0.0, 1.0 - s_in);
            int num_c    = 0;
            const int nxt = speculative_sequoia_run_children(
                row_ids, row_pars, active_n, u, pos, cfg, u_ids, u_probs, n_q, p_q, m_out, num_c);
            if (nxt >= 0 && sh_cur_a + 1 < active_n) {
                row_lic[sh_cur_a] = row_ids[nxt];
                ++sh_cur_a;
                row_win[sh_cur_a] = nxt;
                sh_cur_u          = nxt;
                sh_next_u         = nxt;
            } else {
                int tstar = 0;
                if (num_c == 0 || n_q == 0) {
                    tstar = best != 0ull ? sampling_key_index(best) : 0;
                } else {
                    double m_in = 0.0;
                    for (int j = 0; j < n_q; ++j) { m_in += p_q[j]; }
                    const float u_coin = sampling_uniform(
                        cfg.seed, pos, kSamplePurposeSpeculativeCorrection, 0xfffffffeu);
                    if (m_in > 0.0 && (m_out <= 1e-12 || best == 0ull ||
                                       static_cast<double>(u_coin) < m_in / (m_in + m_out))) {
                        const float u_in = sampling_uniform(
                            cfg.seed, pos, kSamplePurposeSpeculativeCorrection, 0xfffffffdu);
                        tstar = speculative_sequoia_pick_q_double(u_ids, p_q, n_q, u_in);
                    } else {
                        tstar = sampling_key_index(best);
                    }
                }
                speculative_sequoia_commit(u, sh_cur_a, tstar, row_win, row_lic,
                                           licensed_counts + row, accepted + row, anchors + row,
                                           winning_leaf + row, lengths + row, cfg, domain,
                                           max_nodes);
            }
        }
        __syncthreads();
        if (sh_next_u < 0) { return; }
    }
}

template <typename LogitT>
__launch_bounds__(kSamplerBlock) __global__ void speculative_tree_sequoia_walk_local_kernel(
    const LogitT* __restrict__ logits, const std::int32_t* __restrict__ tree_ids,
    const std::int8_t* __restrict__ tree_parents, const std::int8_t* __restrict__ tree_depths,
    const std::int32_t* __restrict__ tree_count, const std::int32_t* __restrict__ tree_q_ids,
    const float* __restrict__ tree_q_probs, int tree_q_top_k,
    const std::int32_t* __restrict__ current_extents, std::int32_t* __restrict__ lengths,
    std::int32_t* __restrict__ anchors, std::int32_t* __restrict__ licensed_tokens,
    std::int32_t* __restrict__ licensed_counts, std::int32_t* __restrict__ accepted,
    std::int32_t* __restrict__ winning_nodes, std::int32_t* __restrict__ winning_leaf,
    const SamplingConfig* configs, int domain, int physical_rows, int max_nodes,
    bool handle_untruncated, bool handle_small_topk, bool handle_local_wide,
    bool handle_greedy = true) {
    const int row            = static_cast<int>(blockIdx.x);
    const SamplingConfig cfg = configs[row];
    const bool is_greedy     = !(cfg.temperature > 0.0f);
    const bool is_untrunc    = !is_greedy && sampling_untruncated(cfg);
    const bool is_wide       = !is_greedy && sampling_wide(cfg);
    const bool take =
        (is_greedy && handle_greedy) ||
        (is_untrunc && handle_untruncated) ||
        (!is_greedy && !is_wide && handle_small_topk) ||
        (is_wide && !is_untrunc && handle_local_wide);
    if (!take) { return; }

    const int tid      = static_cast<int>(threadIdx.x);
    const int active_n = speculative_tree_active_nodes(tree_count, current_extents, max_nodes, row);
    const std::size_t r_off       = static_cast<std::size_t>(row) * max_nodes;
    const std::size_t q_off       = r_off * static_cast<std::size_t>(tree_q_top_k);
    const std::int32_t* row_ids   = tree_ids + r_off;
    const std::int8_t* row_pars   = tree_parents + r_off;
    const std::int8_t* row_deps   = tree_depths != nullptr ? (tree_depths + r_off) : nullptr;
    const std::int32_t* row_q_ids = tree_q_ids + q_off;
    const float* row_q_probs      = tree_q_probs + q_off;
    std::int32_t* row_lic         = licensed_tokens + r_off;
    std::int32_t* row_win         = winning_nodes + r_off;

    __shared__ union {
        ExactSamplingScratch untruncated;
        SortedSamplingScratch filtered;
        SamplingFallbackStorage fallback;
        struct {
            unsigned int cnt[256];
            unsigned long long sum_u64[256];
        } radix;
    } sh;
    __shared__ float red_val[kSamplerBlock];
    __shared__ int red_idx[kSamplerBlock];
    __shared__ float cand_val[kSamplerCandidateCap];
    __shared__ int cand_idx[kSamplerCandidateCap];
    __shared__ float prob[kSamplerCandidateCap];
    __shared__ int n_support;
    __shared__ std::int32_t sh_ov[kSpeculativeTreeMaxNodes];
    __shared__ int sh_ov_len;
    __shared__ int sh_depth;
    __shared__ unsigned long long sh_warp_keys[kSamplerBlock / 32];
    __shared__ std::int32_t sh_u_ids[32];
    __shared__ double sh_u_probs[32];
    __shared__ double sh_p_q[32];
    __shared__ int sh_n_q;
    __shared__ int sh_cur_u;
    __shared__ int sh_cur_a;
    __shared__ int sh_next_u;
    __shared__ int sh_need_outside;
    __shared__ int sh_terminal_tok;
    __shared__ int sh_purpose;
    __shared__ int sh_pos;
    __shared__ unsigned long long sh_prefix;
    __shared__ unsigned int sh_rem;
    __shared__ double sh_acc_sum;

    if (tid == 0) {
        sh_cur_u   = 0;
        sh_cur_a   = 0;
        row_win[0] = 0;
    }
    __syncthreads();

    const int base_len = lengths[row];
    while (true) {
        const int u = sh_cur_u;
        if (tid == 0) {
            speculative_tree_path_overlay(row_ids, row_pars, row_deps, u, max_nodes, sh_ov,
                                          sh_ov_len, sh_depth);
            sh_pos          = base_len + sh_depth + 1;
            sh_next_u       = -1;
            sh_need_outside = 0;
            sh_terminal_tok = 0;
            sh_n_q          = 0;
            sh_purpose      = kSamplePurposeSpeculativeBonus;
        }
        __syncthreads();

        const LogitT* column =
            logits + (static_cast<std::int64_t>(row) * max_nodes + u) * physical_rows;

        if (is_greedy) {
            unsigned long long best = 0ull;
            for (int v = tid; v < domain; v += blockDim.x) {
                const float x =
                    sampling_adjusted_logit(logit_value(column[v]), v, cfg, sh_ov, sh_ov_len);
                const unsigned long long ky = isfinite(x) ? sampling_sort_key(x, v) : 0ull;
                if (ky > best) { best = ky; }
            }
            best = sampling_block_max_key(best, sh_warp_keys);
            if (tid == 0) {
                const int tok = best != 0ull ? sampling_key_index(best) : 0;
                int nxt       = -1;
                for (int v = u + 1; v < active_n; ++v) {
                    if (static_cast<int>(row_pars[v]) == u && row_ids[v] == tok) {
                        nxt = v;
                        break;
                    }
                }
                if (nxt >= 0 && sh_cur_a + 1 < active_n) {
                    row_lic[sh_cur_a] = tok;
                    ++sh_cur_a;
                    row_win[sh_cur_a] = nxt;
                    sh_cur_u          = nxt;
                    sh_next_u         = nxt;
                } else {
                    speculative_sequoia_commit(u, sh_cur_a, tok, row_win, row_lic,
                                               licensed_counts + row, accepted + row, anchors + row,
                                               winning_leaf + row, lengths + row, cfg, domain,
                                               max_nodes);
                }
            }
            __syncthreads();
            if (sh_next_u < 0) { return; }
            continue;
        }

        if (!is_wide) {
            if (domain <= kSamplerTileItems) {
                sampling_build_truncated_small(column, 0, domain, cfg, red_val, red_idx, cand_val,
                                               cand_idx, prob, &n_support, sh_ov, sh_ov_len);
            } else {
                sampling_build_truncated_block_fast(column, 0, domain, cfg, &sh.fallback, cand_val,
                                                    cand_idx, prob, &n_support, sh_ov, sh_ov_len);
            }
            if (tid == 0) {
                int nxt = -1;
                int tok = 0;
                speculative_sequoia_walk_from_dist(
                    row_ids, row_pars, active_n, row_q_ids, row_q_probs, tree_q_top_k, domain, u,
                    sh_pos, cfg, cand_idx, prob, n_support, nxt, tok);
                if (nxt >= 0 && sh_cur_a + 1 < active_n) {
                    row_lic[sh_cur_a] = tok;
                    ++sh_cur_a;
                    row_win[sh_cur_a] = nxt;
                    sh_cur_u          = nxt;
                    sh_next_u         = nxt;
                } else {
                    speculative_sequoia_commit(u, sh_cur_a, tok, row_win, row_lic,
                                               licensed_counts + row, accepted + row, anchors + row,
                                               winning_leaf + row, lengths + row, cfg, domain,
                                               max_nodes);
                }
            }
            __syncthreads();
            if (sh_next_u < 0) { return; }
            continue;
        }

        if (is_untrunc) {
            float m_loc = -CUDART_INF_F;
            for (int v = tid; v < domain; v += blockDim.x) {
                m_loc = fmaxf(m_loc, sampling_adjusted_logit(logit_value(column[v]), v, cfg, sh_ov,
                                                             sh_ov_len));
            }
            const float top = exact_max(m_loc, sh.untruncated);
            if (!isfinite(top)) {
                if (tid == 0) {
                    speculative_sequoia_commit(u, sh_cur_a, 0, row_win, row_lic,
                                               licensed_counts + row, accepted + row, anchors + row,
                                               winning_leaf + row, lengths + row, cfg, domain,
                                               max_nodes);
                }
                return;
            }
            const float floor_val =
                cfg.min_p > 0.0f ? top + cfg.temperature * logf(cfg.min_p) : -CUDART_INF_F;
            double lsum = 0.0;
            for (int v = tid; v < domain; v += blockDim.x) {
                const float x =
                    sampling_adjusted_logit(logit_value(column[v]), v, cfg, sh_ov, sh_ov_len);
                if (isfinite(x) && x >= floor_val) {
                    lsum += exp((double(x) - top) / cfg.temperature);
                }
            }
            const double total = exact_sum(lsum, sh.untruncated);
            if (tid == 0) {
                int b = 0;
                for (int v = u + 1; v < active_n; ++v) {
                    if (static_cast<int>(row_pars[v]) == u) { ++b; }
                }
                if (b > 0) {
                    const int n_q = speculative_sequoia_load_unique_q(
                        row_q_ids + static_cast<std::size_t>(u) * tree_q_top_k,
                        row_q_probs + static_cast<std::size_t>(u) * tree_q_top_k, tree_q_top_k,
                        domain, sh_u_ids, sh_u_probs);
                    sh_n_q     = n_q;
                    sh_purpose = kSamplePurposeSpeculativeCorrection;
                    double s_in = 0.0;
                    for (int j = 0; j < n_q; ++j) {
                        const int tok = sh_u_ids[j];
                        const float x = sampling_adjusted_logit(logit_value(column[tok]), tok, cfg,
                                                                sh_ov, sh_ov_len);
                        double p_j = 0.0;
                        if (isfinite(x) && x >= floor_val && total > 0.0) {
                            p_j = exp((double(x) - top) / cfg.temperature) / total;
                        }
                        sh_p_q[j] = p_j;
                        s_in += p_j;
                    }
                    double m_out = fmax(0.0, 1.0 - s_in);
                    int dummy_b  = 0;
                    const int nxt = speculative_sequoia_run_children(
                        row_ids, row_pars, active_n, u, sh_pos, cfg, sh_u_ids, sh_u_probs,
                        n_q, sh_p_q, m_out, dummy_b);
                    if (nxt >= 0 && sh_cur_a + 1 < active_n) {
                        row_lic[sh_cur_a] = row_ids[nxt];
                        ++sh_cur_a;
                        row_win[sh_cur_a] = nxt;
                        sh_cur_u          = nxt;
                        sh_next_u         = nxt;
                    } else {
                        double m_in = 0.0;
                        for (int j = 0; j < n_q; ++j) { m_in += sh_p_q[j]; }
                        const float u_coin = sampling_uniform(
                            cfg.seed, sh_pos, kSamplePurposeSpeculativeCorrection, 0xfffffffeu);
                        if (m_in > 0.0 && (m_out <= 1e-12 ||
                                           static_cast<double>(u_coin) < m_in / (m_in + m_out))) {
                            const float u_in = sampling_uniform(
                                cfg.seed, sh_pos, kSamplePurposeSpeculativeCorrection, 0xfffffffdu);
                            sh_terminal_tok =
                                speculative_sequoia_pick_q_double(sh_u_ids, sh_p_q, n_q, u_in);
                            sh_need_outside = 0;
                        } else {
                            sh_need_outside = 1;
                        }
                    }
                } else {
                    sh_n_q          = 0;
                    sh_purpose      = kSamplePurposeSpeculativeBonus;
                    sh_need_outside = 1;
                }
            }
            __syncthreads();
            if (sh_next_u >= 0) { continue; }
            if (sh_need_outside != 0) {
                unsigned long long best = 0ull;
                const int n_q           = sh_n_q;
                const int purpose       = sh_purpose;
                const int pos           = sh_pos;
                for (int v = tid; v < domain; v += blockDim.x) {
                    const float x =
                        sampling_adjusted_logit(logit_value(column[v]), v, cfg, sh_ov, sh_ov_len);
                    if (!isfinite(x) || x < floor_val) { continue; }
                    if (n_q > 0 && speculative_sequoia_in_ids(sh_u_ids, n_q, v)) { continue; }
                    const auto draw = sampling_sort_key(
                        (x - top) / cfg.temperature +
                            sampling_gumbel(cfg.seed, pos, purpose, static_cast<unsigned>(v)),
                        v);
                    if (draw > best) { best = draw; }
                }
                best = sampling_block_max_key(best, sh_warp_keys);
                if (tid == 0) {
                    if (best != 0ull) {
                        sh_terminal_tok = sampling_key_index(best);
                    } else if (n_q > 0) {
                        const float u_in = sampling_uniform(
                            cfg.seed, sh_pos, kSamplePurposeSpeculativeCorrection, 0xfffffffdu);
                        sh_terminal_tok =
                            speculative_sequoia_pick_q_double(sh_u_ids, sh_p_q, n_q, u_in);
                    }
                }
            }
            if (tid == 0) {
                speculative_sequoia_commit(u, sh_cur_a, sh_terminal_tok, row_win, row_lic,
                                           licensed_counts + row, accepted + row, anchors + row,
                                           winning_leaf + row, lengths + row, cfg, domain,
                                           max_nodes);
            }
            return;
        }

        // Filtered wide local fallback
        if (domain <= kSamplerSortTile) {
            const unsigned long long* sorted =
                sampling_sort_local(column, domain, cfg, sh.filtered, sh_ov, sh_ov_len);
            if (!sorted[0]) {
                if (tid == 0) {
                    speculative_sequoia_commit(u, sh_cur_a, 0, row_win, row_lic,
                                               licensed_counts + row, accepted + row, anchors + row,
                                               winning_leaf + row, lengths + row, cfg, domain,
                                               max_nodes);
                }
                return;
            }
            const float maximum = sampling_key_float(sorted[0]);
            if (tid == 0) {
                int low = 0, high = cfg.top_k > 0 ? min(domain, cfg.top_k) : domain;
                const float floor =
                    cfg.min_p > 0 ? maximum + cfg.temperature * logf(cfg.min_p) : -CUDART_INF_F;
                while (low < high) {
                    const int mid = low + (high - low) / 2;
                    if (sorted[mid] && sampling_key_float(sorted[mid]) >= floor) { low = mid + 1; }
                    else { high = mid; }
                }
                sh.filtered.support    = low;
                sh.filtered.normalizer = 1.0;
            }
            __syncthreads();
            const int segment = div_up(sh.filtered.support, kSamplerBlock);
            const int begin   = tid * segment;
            const int end     = min(begin + segment, sh.filtered.support);
            double mass       = 0.0;
            for (int i = begin; i < end; ++i) {
                mass +=
                    exp((double(sampling_key_float(sorted[i])) - maximum) / cfg.temperature);
            }
            sh.filtered.mass[tid] = mass;
            __syncthreads();
            for (int step = 1; step < kSamplerBlock; step *= 2) {
                const double add = tid >= step ? sh.filtered.mass[tid - step] : 0.0;
                __syncthreads();
                sh.filtered.mass[tid] += add;
                __syncthreads();
            }
            const double total  = sh.filtered.mass[kSamplerBlock - 1];
            const double prefix = tid ? sh.filtered.mass[tid - 1] : 0.0;
            if (cfg.top_p < 1.0f) {
                const double target = fmax(double(cfg.top_p) * total, 1e-300);
                if (prefix < target && sh.filtered.mass[tid] >= target) {
                    double cumulative = prefix;
                    for (int i = begin; i < end; ++i) {
                        cumulative += exp(
                            (double(sampling_key_float(sorted[i])) - maximum) / cfg.temperature);
                        if (cumulative >= target || i + 1 == end) {
                            sh.filtered.support    = i + 1;
                            sh.filtered.normalizer = cumulative;
                            break;
                        }
                    }
                }
            } else if (tid == 0) {
                sh.filtered.normalizer = total;
            }
            __syncthreads();

            const int supp    = sh.filtered.support;
            const double norm = sh.filtered.normalizer;
            const unsigned long long cut_key = supp > 0 ? sorted[supp - 1] : 0ull;
            if (tid == 0) {
                int b = 0;
                for (int v = u + 1; v < active_n; ++v) {
                    if (static_cast<int>(row_pars[v]) == u) { ++b; }
                }
                if (b > 0) {
                    const int n_q = speculative_sequoia_load_unique_q(
                        row_q_ids + static_cast<std::size_t>(u) * tree_q_top_k,
                        row_q_probs + static_cast<std::size_t>(u) * tree_q_top_k, tree_q_top_k,
                        domain, sh_u_ids, sh_u_probs);
                    sh_n_q     = n_q;
                    sh_purpose = kSamplePurposeSpeculativeCorrection;
                    double s_in = 0.0;
                    for (int j = 0; j < n_q; ++j) {
                        const int tok = sh_u_ids[j];
                        const float x = sampling_adjusted_logit(logit_value(column[tok]), tok, cfg,
                                                                sh_ov, sh_ov_len);
                        double p_j = 0.0;
                        if (isfinite(x) && supp > 0 && sampling_sort_key(x, tok) >= cut_key &&
                            norm > 0.0) {
                            p_j = exp((double(x) - maximum) / cfg.temperature) / norm;
                        }
                        sh_p_q[j] = p_j;
                        s_in += p_j;
                    }
                    double m_out = fmax(0.0, 1.0 - s_in);
                    int dummy_b  = 0;
                    const int nxt = speculative_sequoia_run_children(
                        row_ids, row_pars, active_n, u, sh_pos, cfg, sh_u_ids, sh_u_probs,
                        n_q, sh_p_q, m_out, dummy_b);
                    if (nxt >= 0 && sh_cur_a + 1 < active_n) {
                        row_lic[sh_cur_a] = row_ids[nxt];
                        ++sh_cur_a;
                        row_win[sh_cur_a] = nxt;
                        sh_cur_u          = nxt;
                        sh_next_u         = nxt;
                    } else {
                        double m_in = 0.0;
                        for (int j = 0; j < n_q; ++j) { m_in += sh_p_q[j]; }
                        const float u_coin = sampling_uniform(
                            cfg.seed, sh_pos, kSamplePurposeSpeculativeCorrection, 0xfffffffeu);
                        if (m_in > 0.0 && (m_out <= 1e-12 ||
                                           static_cast<double>(u_coin) < m_in / (m_in + m_out))) {
                            const float u_in = sampling_uniform(
                                cfg.seed, sh_pos, kSamplePurposeSpeculativeCorrection, 0xfffffffdu);
                            sh_terminal_tok =
                                speculative_sequoia_pick_q_double(sh_u_ids, sh_p_q, n_q, u_in);
                            sh_need_outside = 0;
                        } else {
                            sh_need_outside = 1;
                        }
                    }
                } else {
                    sh_n_q          = 0;
                    sh_purpose      = kSamplePurposeSpeculativeBonus;
                    sh_need_outside = 1;
                }
            }
            __syncthreads();
            if (sh_next_u >= 0) { continue; }
            if (sh_need_outside != 0) {
                unsigned long long best = 0ull;
                const int n_q           = sh_n_q;
                const int purpose       = sh_purpose;
                const int pos           = sh_pos;
                for (int i = tid; i < supp; i += kSamplerBlock) {
                    const auto ky   = sorted[i];
                    const int token = sampling_key_index(ky);
                    if (n_q > 0 && speculative_sequoia_in_ids(sh_u_ids, n_q, token)) { continue; }
                    const auto draw = sampling_sort_key(
                        (sampling_key_float(ky) - maximum) / cfg.temperature +
                            sampling_gumbel(cfg.seed, pos, purpose, static_cast<unsigned>(token)),
                        token);
                    if (draw > best) { best = draw; }
                }
                best = sampling_block_max_key(best, sh.filtered.warp_keys);
                if (tid == 0) {
                    if (best != 0ull) {
                        sh_terminal_tok = sampling_key_index(best);
                    } else if (n_q > 0) {
                        const float u_in = sampling_uniform(
                            cfg.seed, sh_pos, kSamplePurposeSpeculativeCorrection, 0xfffffffdu);
                        sh_terminal_tok =
                            speculative_sequoia_pick_q_double(sh_u_ids, sh_p_q, n_q, u_in);
                    } else {
                        sh_terminal_tok = sampling_key_index(sorted[0]);
                    }
                }
            }
            if (tid == 0) {
                speculative_sequoia_commit(u, sh_cur_a, sh_terminal_tok, row_win, row_lic,
                                           licensed_counts + row, accepted + row, anchors + row,
                                           winning_leaf + row, lengths + row, cfg, domain,
                                           max_nodes);
            }
            return;
        }

        // Single-block radix filtered fallback (domain > kSamplerSortTile without histogram workspace)
        float m_loc = -CUDART_INF_F;
        for (int v = tid; v < domain; v += blockDim.x) {
            m_loc = fmaxf(
                m_loc, sampling_adjusted_logit(logit_value(column[v]), v, cfg, sh_ov, sh_ov_len));
        }
        const float top = exact_max(m_loc, sh.untruncated);
        if (!isfinite(top)) {
            if (tid == 0) {
                speculative_sequoia_commit(u, sh_cur_a, 0, row_win, row_lic, licensed_counts + row,
                                           accepted + row, anchors + row, winning_leaf + row,
                                           lengths + row, cfg, domain, max_nodes);
            }
            return;
        }
        const float floor_val =
            cfg.min_p > 0.0f ? top + cfg.temperature * logf(cfg.min_p) : -CUDART_INF_F;
        double total_all = 0.0;
        for (int v = tid; v < domain; v += blockDim.x) {
            const float x =
                sampling_adjusted_logit(logit_value(column[v]), v, cfg, sh_ov, sh_ov_len);
            if (isfinite(x) && x >= floor_val) {
                total_all += exp((double(x) - top) / cfg.temperature);
            }
        }
        double total_topk           = exact_sum(total_all, sh.untruncated);
        unsigned long long topk_cut = 0ull;
        if (cfg.top_k > 0) {
            if (tid == 0) { sh_rem = 0u; }
            __syncthreads();
            unsigned int local_valid = 0u;
            for (int v = tid; v < domain; v += blockDim.x) {
                const float x =
                    sampling_adjusted_logit(logit_value(column[v]), v, cfg, sh_ov, sh_ov_len);
                if (isfinite(x) && x >= floor_val) { ++local_valid; }
            }
            if (local_valid > 0u) { atomicAdd(&sh_rem, local_valid); }
            __syncthreads();
            if (tid == 0) {
                sh_prefix = 0ull;
                sh_rem    = min(sh_rem, static_cast<unsigned int>(min(domain, cfg.top_k)));
            }
            __syncthreads();
            if (sh_rem > 0u) {
                for (int shift = 56; shift >= 0; shift -= 8) {
                    sh.radix.cnt[tid] = 0u;
                    __syncthreads();
                    const unsigned long long mask = (shift == 56) ? 0ull : (~0ull << (shift + 8));
                    const unsigned long long pref = sh_prefix;
                    for (int v = tid; v < domain; v += blockDim.x) {
                        const float x = sampling_adjusted_logit(logit_value(column[v]), v, cfg,
                                                                sh_ov, sh_ov_len);
                        if (!isfinite(x) || x < floor_val) { continue; }
                        const unsigned long long ky = sampling_sort_key(x, v);
                        if ((ky & mask) == pref) {
                            atomicAdd(
                                &sh.radix.cnt[255 - static_cast<int>((ky >> shift) & 255ull)], 1u);
                        }
                    }
                    __syncthreads();
                    if (tid == 0) {
                        unsigned int running = 0u;
                        unsigned int rem     = sh_rem;
                        int chosen           = 255;
                        for (int b = 0; b < 256; ++b) {
                            const unsigned int c = sh.radix.cnt[b];
                            if (running + c >= rem) {
                                chosen = b;
                                break;
                            }
                            running += c;
                        }
                        sh_prefix =
                            pref | (static_cast<unsigned long long>(255 - chosen) << shift);
                        sh_rem = (rem > running) ? (rem - running) : 1u;
                    }
                    __syncthreads();
                }
                topk_cut = sh_prefix;
            }
            double tsum = 0.0;
            for (int v = tid; v < domain; v += blockDim.x) {
                const float x =
                    sampling_adjusted_logit(logit_value(column[v]), v, cfg, sh_ov, sh_ov_len);
                if (isfinite(x) && x >= floor_val && sampling_sort_key(x, v) >= topk_cut) {
                    tsum += exp((double(x) - top) / cfg.temperature);
                }
            }
            total_topk = exact_sum(tsum, sh.untruncated);
        }
        unsigned long long key_cut = topk_cut;
        if (cfg.top_p < 1.0f) {
            const double target = fmax(double(cfg.top_p) * total_topk, 1e-300);
            if (tid == 0) {
                sh_prefix  = 0ull;
                sh_acc_sum = 0.0;
            }
            __syncthreads();
            for (int shift = 56; shift >= 0; shift -= 8) {
                sh.radix.sum_u64[tid] = 0ull;
                __syncthreads();
                const unsigned long long mask = (shift == 56) ? 0ull : (~0ull << (shift + 8));
                const unsigned long long pref = sh_prefix;
                for (int v = tid; v < domain; v += blockDim.x) {
                    const float x =
                        sampling_adjusted_logit(logit_value(column[v]), v, cfg, sh_ov, sh_ov_len);
                    if (!isfinite(x) || x < floor_val) { continue; }
                    const unsigned long long ky = sampling_sort_key(x, v);
                    if (ky < topk_cut || (ky & mask) != pref) { continue; }
                    const double w = exp((double(x) - top) / cfg.temperature);
                    const unsigned long long w_fp = static_cast<unsigned long long>(
                        llround(fmax(0.0, fmin(1.0, w)) * 1099511627776.0));
                    if (w_fp > 0ull) {
                        atomicAdd(
                            &sh.radix.sum_u64[255 - static_cast<int>((ky >> shift) & 255ull)],
                            w_fp);
                    }
                }
                __syncthreads();
                if (tid == 0) {
                    double running = sh_acc_sum;
                    int chosen     = 255;
                    for (int b = 0; b < 256; ++b) {
                        const double bs =
                            static_cast<double>(sh.radix.sum_u64[b]) * (1.0 / 1099511627776.0);
                        if (running + bs >= target) {
                            chosen = b;
                            break;
                        }
                        running += bs;
                    }
                    sh_prefix  = pref | (static_cast<unsigned long long>(255 - chosen) << shift);
                    sh_acc_sum = running;
                }
                __syncthreads();
            }
            if (sh_prefix > key_cut) { key_cut = sh_prefix; }
        }
        double norm = total_topk;
        if (cfg.top_p < 1.0f) {
            double part = 0.0;
            for (int v = tid; v < domain; v += blockDim.x) {
                const float x =
                    sampling_adjusted_logit(logit_value(column[v]), v, cfg, sh_ov, sh_ov_len);
                if (isfinite(x) && x >= floor_val && sampling_sort_key(x, v) >= key_cut) {
                    part += exp((double(x) - top) / cfg.temperature);
                }
            }
            norm = exact_sum(part, sh.untruncated);
        }
        if (tid == 0) {
            int b = 0;
            for (int v = u + 1; v < active_n; ++v) {
                if (static_cast<int>(row_pars[v]) == u) { ++b; }
            }
            if (b > 0) {
                const int n_q = speculative_sequoia_load_unique_q(
                    row_q_ids + static_cast<std::size_t>(u) * tree_q_top_k,
                    row_q_probs + static_cast<std::size_t>(u) * tree_q_top_k, tree_q_top_k,
                    domain, sh_u_ids, sh_u_probs);
                sh_n_q     = n_q;
                sh_purpose = kSamplePurposeSpeculativeCorrection;
                double s_in = 0.0;
                for (int j = 0; j < n_q; ++j) {
                    const int tok = sh_u_ids[j];
                    const float x = sampling_adjusted_logit(logit_value(column[tok]), tok, cfg,
                                                            sh_ov, sh_ov_len);
                    double p_j = 0.0;
                    if (isfinite(x) && x >= floor_val && sampling_sort_key(x, tok) >= key_cut &&
                        norm > 0.0) {
                        p_j = exp((double(x) - top) / cfg.temperature) / norm;
                    }
                    sh_p_q[j] = p_j;
                    s_in += p_j;
                }
                double m_out = fmax(0.0, 1.0 - s_in);
                int dummy_b  = 0;
                const int nxt = speculative_sequoia_run_children(
                    row_ids, row_pars, active_n, u, sh_pos, cfg, sh_u_ids, sh_u_probs, n_q,
                    sh_p_q, m_out, dummy_b);
                if (nxt >= 0 && sh_cur_a + 1 < active_n) {
                    row_lic[sh_cur_a] = row_ids[nxt];
                    ++sh_cur_a;
                    row_win[sh_cur_a] = nxt;
                    sh_cur_u          = nxt;
                    sh_next_u         = nxt;
                } else {
                    double m_in = 0.0;
                    for (int j = 0; j < n_q; ++j) { m_in += sh_p_q[j]; }
                    const float u_coin = sampling_uniform(
                        cfg.seed, sh_pos, kSamplePurposeSpeculativeCorrection, 0xfffffffeu);
                    if (m_in > 0.0 &&
                        (m_out <= 1e-12 || static_cast<double>(u_coin) < m_in / (m_in + m_out))) {
                        const float u_in = sampling_uniform(
                            cfg.seed, sh_pos, kSamplePurposeSpeculativeCorrection, 0xfffffffdu);
                        sh_terminal_tok =
                            speculative_sequoia_pick_q_double(sh_u_ids, sh_p_q, n_q, u_in);
                        sh_need_outside = 0;
                    } else {
                        sh_need_outside = 1;
                    }
                }
            } else {
                sh_n_q          = 0;
                sh_purpose      = kSamplePurposeSpeculativeBonus;
                sh_need_outside = 1;
            }
        }
        __syncthreads();
        if (sh_next_u >= 0) { continue; }
        if (sh_need_outside != 0) {
            unsigned long long best = 0ull;
            const int n_q           = sh_n_q;
            const int purpose       = sh_purpose;
            const int pos           = sh_pos;
            for (int v = tid; v < domain; v += blockDim.x) {
                const float x =
                    sampling_adjusted_logit(logit_value(column[v]), v, cfg, sh_ov, sh_ov_len);
                if (!isfinite(x) || x < floor_val || sampling_sort_key(x, v) < key_cut) {
                    continue;
                }
                if (n_q > 0 && speculative_sequoia_in_ids(sh_u_ids, n_q, v)) { continue; }
                const auto draw = sampling_sort_key(
                    (x - top) / cfg.temperature +
                        sampling_gumbel(cfg.seed, pos, purpose, static_cast<unsigned>(v)),
                    v);
                if (draw > best) { best = draw; }
            }
            best = sampling_block_max_key(best, sh_warp_keys);
            if (tid == 0) {
                if (best != 0ull) {
                    sh_terminal_tok = sampling_key_index(best);
                } else if (n_q > 0) {
                    const float u_in = sampling_uniform(
                        cfg.seed, sh_pos, kSamplePurposeSpeculativeCorrection, 0xfffffffdu);
                    sh_terminal_tok = speculative_sequoia_pick_q_double(sh_u_ids, sh_p_q, n_q, u_in);
                }
            }
        }
        if (tid == 0) {
            speculative_sequoia_commit(u, sh_cur_a, sh_terminal_tok, row_win, row_lic,
                                       licensed_counts + row, accepted + row, anchors + row,
                                       winning_leaf + row, lengths + row, cfg, domain, max_nodes);
        }
        return;
    }
}

} // namespace sinfer::ops
