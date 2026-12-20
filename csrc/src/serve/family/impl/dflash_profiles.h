#pragma once

#include "family/impl/runtime/target_support.h"

namespace sinfer::family {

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
    // QSA sparse selection switches kernel topology at dense->sparse (>2051),
    // single-CTA->cluster/partitioned (blocks > 8192, matching kTopkSingleMaxBlocks),
    // cluster->partitioned (rows > 16 || blocks > 294912, kTopkClusterMaxBlocks), and
    // multi-chunk partitioned scans every 32768 blocks (kMaxScoreChunkBlocks).
    const bool qsa_sparse   = target_max > 2051U;
    const std::uint64_t rows = static_cast<std::uint64_t>(batch_size) * tokens;
    const std::uint64_t blocks = (static_cast<std::uint64_t>(target_max) + 3ULL) / 4ULL;
    const bool qsa_cluster =
        qsa_sparse && blocks > 8192ULL && rows <= 16ULL && blocks <= 294912ULL;
    std::uint32_t qsa_tile_iters = 0U;
    if (qsa_sparse && (rows > 16ULL || blocks > 294912ULL)) {
        const std::uint64_t chunk_blocks = std::min<std::uint64_t>(blocks, 32768ULL);
        const std::uint64_t fit = std::max<std::uint64_t>(
            1ULL, (8ULL << 20) / std::max<std::uint64_t>(1ULL, chunk_blocks));
        const std::uint64_t tile =
            std::min<std::uint64_t>(rows, std::min<std::uint64_t>(fit, 1024ULL));
        const std::uint64_t iters     = (rows + tile - 1ULL) / tile;
        const std::uint64_t chunks    = (blocks + chunk_blocks - 1ULL) / chunk_blocks;
        const std::uint64_t part_flag = blocks > 8192ULL ? 1ULL : 0ULL;
        qsa_tile_iters = static_cast<std::uint32_t>(
            (std::min<std::uint64_t>(iters - 1ULL, 15ULL) << 7U) | (part_flag << 6U) |
            std::min<std::uint64_t>(chunks, 63ULL));
    }
    return (qsa_tile_iters << 5U) |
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
    for (const std::uint32_t visible_end : {128U, 512U, 2051U, 4096U, 8198U, 16390U, 32768U}) {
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
