#pragma once

#include "family/impl/runtime/target_support.h"

namespace sinfer::family {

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
    for (const std::uint32_t visible_end : {128U, 512U, 2048U, 4096U, 8198U, 16390U, 32768U}) {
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
        const bool split_swa           = profile.max > 96U;
        const auto tokens              = draft_window + 1U;
        const bool chunked_target =
            tokens > 6U && (batch_size > 1U || target_max > (tokens <= 12U ? 512U : 1024U));
        const bool bidir_wide_block    = tokens > 8U && profile.max > 65536U;
        // QSA sparse selection switches kernel topology at dense->sparse (>2048) and
        // non-pruned->pruned (>32768, kPruneMinBlocks = 8192), and splits into multiple
        // row-tile launches when rows * (target_max / 4) exceeds the 16 MiB score scratch.
        const bool qsa_sparse          = target_max > 2048U;
        const bool qsa_pruned          = target_max > 32768U;
        std::uint32_t qsa_tile_iters   = 0U;
        if (qsa_sparse) {
            const std::uint64_t rows   = static_cast<std::uint64_t>(batch_size) * tokens;
            const std::uint64_t blocks = (static_cast<std::uint64_t>(target_max) + 3ULL) / 4ULL;
            const std::uint64_t tile =
                std::max<std::uint64_t>(1ULL, (4ULL << 20) / std::max<std::uint64_t>(1ULL, blocks));
            const std::uint64_t iters = (rows + tile - 1ULL) / tile;
            if (iters > 1ULL) {
                qsa_tile_iters = static_cast<std::uint32_t>(std::min<std::uint64_t>(iters - 1ULL, 15ULL));
            }
        }
        profile.topology_class = (qsa_tile_iters << 5U) |
                                 (bidir_wide_block ? 16U : 0U) |
                                 (qsa_pruned ? 8U : 0U) |
                                 (qsa_sparse ? 4U : 0U) |
                                 (chunked_target ? 2U : 0U) |
                                 (split_swa ? 1U : 0U);
    }
    return profiles;
}

} // namespace sinfer::family
