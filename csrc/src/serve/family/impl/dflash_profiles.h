#pragma once

#include "family/impl/runtime/target_support.h"

#include <cstdlib>

namespace sinfer::family {

inline std::uint64_t dflash_qsa_cluster_max_rows() noexcept {
    static const std::uint64_t max_rows = [] {
        const char* raw = std::getenv("LUMENFOLD_QSA_CLUSTER_TOPK_MAX_ROWS");
        if (raw != nullptr && *raw != '\0') {
            char* end        = nullptr;
            const long value = std::strtol(raw, &end, 10);
            if (end != raw && *end == '\0' && value >= 1 && value <= 1024) {
                return static_cast<std::uint64_t>(value);
            }
        }
        return std::uint64_t{512};
    }();
    return max_rows;
}

inline std::uint64_t dflash_qsa_exact_filter_min_cpr() noexcept {
    static const std::uint64_t min_cpr = [] {
        const char* raw = std::getenv("LUMENFOLD_QSA_EXACT_FILTER_MIN_CPR");
        if (raw != nullptr && *raw != '\0') {
            char* end        = nullptr;
            const long value = std::strtol(raw, &end, 10);
            if (end != raw && *end == '\0' && value >= 1) {
                return static_cast<std::uint64_t>(value);
            }
        }
        return std::uint64_t{1};
    }();
    return min_cpr;
}

/// Kernel-topology signature shared between startup profile planning and runtime solo-verify
/// graph lookup so in-place CUDA Graph updates only occur within matching node topologies.
[[nodiscard]] inline std::uint32_t dflash_verify_topology_class(std::uint32_t max_context,
                                                                std::uint32_t target_max,
                                                                std::uint32_t tokens,
                                                                std::uint32_t batch_size) noexcept {
    const bool split_swa = max_context > 96U;
    const bool chunked_target =
        tokens > 6U && (batch_size > 1U || target_max > (tokens <= 12U ? 512U : 1024U));
    const bool bidir_wide_block = tokens > 8U && max_context > 65536U;
    // Mirror qsa_indexer.cu::plan_select_chunks exactly:
    //   - exact_filter: rows >= 64 && cpr >= min_cpr && blocks > 49152 (tile <= 512, chunk 32768)
    //   - single_small / cluster: !exact_filter && rows <= max_cluster_rows && blocks <= 294912
    //     (tiled by fit = max(1, (8<<20) / blocks))
    //   - partitioned fallback: remaining sparse cases (tile <= min(fit, 1024), chunk <= 32768)
    const bool qsa_sparse                = target_max > 2051U;
    const std::uint64_t rows             = static_cast<std::uint64_t>(batch_size) * tokens;
    const std::uint64_t blocks           = (static_cast<std::uint64_t>(target_max) + 3ULL) / 4ULL;
    const std::uint64_t cluster_max_rows = dflash_qsa_cluster_max_rows();
    const bool qsa_exact_filter          = qsa_sparse && (rows >= 64ULL) &&
                                           (static_cast<std::uint64_t>(tokens) >=
                                            dflash_qsa_exact_filter_min_cpr()) &&
                                           (blocks > 49152ULL);
    const bool in_cluster_domain =
        qsa_sparse && !qsa_exact_filter && (rows <= cluster_max_rows) && (blocks <= 294912ULL);
    const bool qsa_single_small =
        in_cluster_domain && ((blocks <= 1024ULL) || (rows >= 2ULL && blocks <= 8192ULL));
    const bool qsa_cluster       = in_cluster_domain && !qsa_single_small;
    std::uint32_t qsa_tile_iters = 0U;
    if (qsa_sparse) {
        std::uint64_t tile      = rows;
        std::uint64_t chunks    = 1ULL;
        std::uint64_t part_flag = 0ULL;
        if (qsa_exact_filter) {
            const std::uint64_t part_blocks = std::min<std::uint64_t>(blocks, 32768ULL);
            tile                            = std::max<std::uint64_t>(1ULL, std::min<std::uint64_t>(rows, 512ULL));
            chunks                          = (blocks + part_blocks - 1ULL) / part_blocks;
            part_flag                       = 1ULL;
        } else if (qsa_single_small || qsa_cluster) {
            const std::uint64_t fit =
                std::max<std::uint64_t>(1ULL, (8ULL << 20) / std::max<std::uint64_t>(1ULL, blocks));
            tile      = std::max<std::uint64_t>(1ULL, std::min<std::uint64_t>(rows, fit));
            chunks    = 1ULL;
            part_flag = 0ULL;
        } else {
            const std::uint64_t chunk_blocks = std::min<std::uint64_t>(blocks, 32768ULL);
            const std::uint64_t fit          = std::max<std::uint64_t>(
                1ULL, (8ULL << 20) / std::max<std::uint64_t>(1ULL, chunk_blocks));
            tile = std::max<std::uint64_t>(
                1ULL, std::min<std::uint64_t>(rows, std::min<std::uint64_t>(fit, 1024ULL)));
            chunks    = (blocks + chunk_blocks - 1ULL) / chunk_blocks;
            part_flag = blocks > 8192ULL ? 1ULL : 0ULL;
        }
        const std::uint64_t iters = (rows + tile - 1ULL) / tile;
        qsa_tile_iters            = static_cast<std::uint32_t>(
            (std::min<std::uint64_t>(iters - 1ULL, 15ULL) << 7U) | (part_flag << 6U) |
            std::min<std::uint64_t>(chunks, 63ULL));
    }
    return (qsa_tile_iters << 6U) |
           (qsa_exact_filter ? 32U : 0U) |
           (bidir_wide_block ? 16U : 0U) |
           (qsa_cluster ? 8U : 0U) |
           (qsa_sparse ? 4U : 0U) |
           (chunked_target ? 2U : 0U) |
           (split_swa ? 1U : 0U);
}

inline std::vector<GraphExecutionProfile> dflash_graph_profiles(std::uint32_t capacity,
                                                                std::uint32_t draft_window,
                                                                std::uint32_t batch_size) {
    if (capacity == 0) { return {}; }
    const std::uint32_t block = draft_window + 1;
    // Keep only non-overlapping bucket ends here; target-visible boundary cuts
    // (128..32768 - block) are added below without 1-7 token sliver bands between them.
    std::vector<std::uint32_t> ends{
        96U, 1023U, 65535U, 131071U, 196607U, 262143U,
    };
    const auto add_target_boundary = [&](std::uint32_t visible_end) {
        if (visible_end >= block) { ends.push_back(visible_end - block); }
    };
    for (const std::uint32_t visible_end : {128U, 512U, 2051U, 4096U, 8198U, 16390U, 32768U, 196608U}) {
        add_target_boundary(visible_end);
    }
    if (draft_window >= 6 && draft_window <= 15) {
        add_target_boundary(draft_window <= 11 ? 512U : 1024U);
    }
    std::sort(ends.begin(), ends.end());
    ends.erase(std::unique(ends.begin(), ends.end()), ends.end());
    auto profiles = graph_profiles_through(capacity - 1, ends);
    for (GraphExecutionProfile& profile : profiles) {
        const std::uint32_t target_max = static_cast<std::uint32_t>(std::min<std::uint64_t>(
            capacity, static_cast<std::uint64_t>(profile.max) + draft_window + 1ULL));
        profile.topology_class = dflash_verify_topology_class(
            profile.max, target_max, draft_window + 1U, batch_size);
    }
    if (batch_size >= 2U && profiles.size() > 1U) {
        std::vector<GraphExecutionProfile> merged;
        merged.reserve(profiles.size());
        for (const GraphExecutionProfile& profile : profiles) {
            const std::uint32_t target_max = static_cast<std::uint32_t>(std::min<std::uint64_t>(
                capacity, static_cast<std::uint64_t>(profile.max) + draft_window + 1ULL));
            if (!merged.empty() && merged.back().topology_class == profile.topology_class &&
                merged.back().min >= 97U && target_max <= 2051U) {
                merged.back().max = profile.max;
            } else {
                merged.push_back(profile);
            }
        }
        profiles = std::move(merged);
    }
    return profiles;
}

} // namespace sinfer::family
