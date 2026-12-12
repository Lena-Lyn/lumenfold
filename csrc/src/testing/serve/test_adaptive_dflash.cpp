#include "family/impl/adaptive_dflash.h"

#include <cassert>
#include <limits>

using sinfer::family::AdaptiveDFlash;
using sinfer::family::dflash_draft_windows;

int main() {
    assert((dflash_draft_windows(15, true) == std::vector<std::uint32_t>{0, 1, 3, 7, 15}));
    assert((dflash_draft_windows(5, true) == std::vector<std::uint32_t>{0, 1, 3, 5}));
    assert((dflash_draft_windows(15, false) == std::vector<std::uint32_t>{15}));

    // Non-DSpark GPU DFlash: single-stream and 2-way lock directly onto maximum with zero probes.
    AdaptiveDFlash gpu(7);
    for (int round = 0; round < 128; ++round) {
        assert(gpu.choose(1, 100) == 7);
        gpu.observe(1, 100, 7, 0.01, 4);
        assert(gpu.choose(2, 4096) == 7);
        gpu.observe(2, 4096, 7, 0.015, 8);
    }

    // Overflow k=0 observations (B > spec_max_lanes) remain accepted without throwing.
    gpu.observe(9, 100, 0, 0.02, 9);

    // Concurrent batches (B >= 3) start at k=3 and adapt strictly across {3, 7} (never probing 0/1).
    std::array<unsigned, 16> chosen{};
    for (int round = 0; round < 300; ++round) {
        auto width = gpu.choose(4, 100);
        assert(width == 3 || width == 7);
        if (round >= 172) { ++chosen[width]; }
        gpu.observe(4, 100, width, width == 7 ? 0.012 : 0.020, width == 7 ? 20 : 12);
    }
    assert(chosen[7] > 115);
    assert(gpu.choose(sinfer::kMaximumBatchColumns, 100) == 3);
    assert(gpu.choose(3, 100) == 7);   // B<=32 starts at k=7; no cross-batch contamination
    assert(gpu.choose(4, 3000) == 7);  // B<=32 starts at k=7; no cross-context contamination

    // Recovers back to k=3 when workload shifts.
    chosen = {};
    for (int round = 0; round < 1400; ++round) {
        auto width = gpu.choose(4, 100);
        assert(width == 3 || width == 7);
        if (round >= 1272) { ++chosen[width]; }
        gpu.observe(4, 100, width, width == 3 ? 0.010 : 0.030, 12);
    }
    assert(chosen[3] > 115);

    // Invalid observations do not perturb state.
    const auto before = gpu.choose(4, 100);
    gpu.observe(4, 100, before, std::numeric_limits<double>::quiet_NaN(), 1);
    gpu.observe(4, 100, before, 0, 1);
    gpu.observe(4, 100, before, 1, 0);
    assert(gpu.choose(4, 100) == before);

    // DSpark keeps full window exploration including k=0 on B=1.
    AdaptiveDFlash dspark(7, true);
    std::array<unsigned, 16> dspark_chosen{};
    for (int round = 0; round < 300; ++round) {
        auto width = dspark.choose(1, 100);
        if (round >= 172) { ++dspark_chosen[width]; }
        dspark.observe(1, 100, width, (width == 0 ? 1.0 : 2.0) * (width + 1), width + 1);
    }
    assert(dspark_chosen[0] > 115);
}
