#include "family/impl/adaptive_dflash.h"

#include <array>
#include <cassert>
#include <cmath>
#include <limits>
#include <vector>

using sinfer::family::AdaptiveDFlash;
using sinfer::family::SoloDraftPolicy;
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

    // SoloDraftPolicy: high-confidence (struct) locks onto t=8 immediately with zero short probes.
    {
        SoloDraftPolicy policy;
        const std::array<float, 7> high_conf{0.996f, 0.992f, 0.990f, 0.988f, 0.985f, 0.982f, 0.980f};
        for (int round = 0; round < 64; ++round) {
            const int t = policy.window(high_conf.data(), 7);
            assert(t == 8);
            policy.observe_window(t, 7, high_conf.data(), 7, round == 0 ? 0.0 : 7.4);
        }
        assert(policy.probes_for(2) == 0);
        assert(policy.probes_for(4) == 0);
        assert(std::abs(policy.cost_ms(8) - 7.4) < 1e-2);
    }

    // SoloDraftPolicy: cold graph-capture timing (elapsed <= 0 or NaN) does not poison cost_ms,
    // while still updating acceptance calibration; request boundaries (n_accept == -1) update
    // timing without distorting acceptance bins.
    {
        SoloDraftPolicy policy;
        const std::array<float, 7> mid_conf{0.55f, 0.50f, 0.20f, 0.12f, 0.10f, 0.10f, 0.10f};
        const float rate_before = policy.chance_rate(0.55f);
        policy.observe_window(4, 2, mid_conf.data(), 7, 0.0);
        policy.observe_window(4, 2, mid_conf.data(), 7, std::numeric_limits<double>::quiet_NaN());
        assert(policy.probes_for(4) == 0);
        assert(policy.chance_rate(0.55f) > rate_before);

        const float rate_after_accept = policy.chance_rate(0.55f);
        policy.observe_window(4, -1, mid_conf.data(), 7, 5.5);
        assert(policy.probes_for(4) == 1);
        assert(std::abs(policy.chance_rate(0.55f) - rate_after_accept) < 1e-6f);
    }

    // SoloDraftPolicy: learns 5090 verify-cliff cost curve (~5.8ms at T=2..4, ~7.4ms at T=6..8)
    // and picks t in [2..4] on conversational drafts (even when conf[0] is sharp ~0.92 with a
    // decaying tail, or initially overconfident) while keeping t=8 on struct-grade confidence.
    {
        SoloDraftPolicy policy;
        auto sim_cost = [](int t) -> double {
            static constexpr std::array<double, 9> kMs{0.0, 0.0, 5.64, 5.75, 5.89, 6.95, 7.20, 7.30, 7.35};
            return kMs[static_cast<std::size_t>(t)];
        };
        const std::array<float, 7> conv_conf{0.92f, 0.78f, 0.65f, 0.45f, 0.35f, 0.25f, 0.20f};
        const std::array<float, 7> struct_conf{0.996f, 0.992f, 0.990f, 0.988f, 0.985f, 0.982f, 0.980f};
        std::array<int, 9> conv_counts{};
        for (int round = 0; round < 160; ++round) {
            const int t = policy.window(conv_conf.data(), 7);
            assert(t >= 2 && t <= 8);
            if (round >= 48) { ++conv_counts[static_cast<std::size_t>(t)]; }
            const int accept = (round % 3 == 0) ? std::min(t - 1, 2) : std::min(t - 1, 1);
            policy.observe_window(t, accept, conv_conf.data(), 7, sim_cost(t));
        }
        assert(conv_counts[2] + conv_counts[3] + conv_counts[4] > 95);
        assert(conv_counts[8] < 5);
        assert(policy.window(struct_conf.data(), 7) == 8);
        assert(policy.window(struct_conf.data(), 2) <= 3);
    }

    // SoloDraftPolicy: recalibrates overconfident selector bins (e.g. conf ~0.93 when empirical
    // acceptance on prose is only ~35-45%) quickly into short T=2..4 windows.
    {
        SoloDraftPolicy policy;
        auto sim_cost = [](int t) -> double {
            static constexpr std::array<double, 9> kMs{0.0, 0.0, 5.64, 5.75, 5.89, 6.95, 7.20, 7.30, 7.35};
            return kMs[static_cast<std::size_t>(t)];
        };
        const std::array<float, 7> overconf{0.96f, 0.93f, 0.91f, 0.88f, 0.85f, 0.82f, 0.78f};
        std::array<int, 9> prose_counts{};
        for (int round = 0; round < 160; ++round) {
            const int t = policy.window(overconf.data(), 7);
            if (round >= 64) { ++prose_counts[static_cast<std::size_t>(t)]; }
            const int accept = std::min(t - 1, round % 2); // ~35-45% empirical per step
            policy.observe_window(t, accept, overconf.data(), 7, sim_cost(t));
        }
        assert(prose_counts[2] + prose_counts[3] + prose_counts[4] > 80);
        assert(prose_counts[8] < 10);
    }

    // SoloDraftPolicy: linear cost interpolation & calibrated #520 5090 curve minimize probes and
    // select competitive conv/prose windows even in rep-1 (first 60 rounds) while holding struct t=8.
    {
        SoloDraftPolicy policy;
        policy.observe_window(2, -1, nullptr, 7, 4.58);
        policy.observe_window(4, -1, nullptr, 7, 5.38);
        assert(std::abs(policy.cost_ms(3) - 4.98) < 0.05);
        assert(std::abs(policy.cost_ms(6) - 6.18) < 0.15);

        auto sim_5090 = [](int t) -> double {
            static constexpr std::array<double, 9> kMs{0.0, 0.0, 4.58, 4.98, 5.38, 5.82, 6.26, 6.56, 6.86};
            return kMs[static_cast<std::size_t>(t)];
        };
        const std::array<float, 7> prose_conf{0.58f, 0.36f, 0.22f, 0.14f, 0.10f, 0.08f, 0.06f};
        std::array<int, 9> rep1_counts{};
        for (int round = 0; round < 60; ++round) {
            const int t = policy.window(prose_conf.data(), 7);
            ++rep1_counts[static_cast<std::size_t>(t)];
            const int accept = (round % 4 == 0) ? std::min(t - 1, 2) : ((round % 2 == 0) ? 1 : 0);
            policy.observe_window(t, accept, prose_conf.data(), 7, sim_5090(t));
        }
        assert(rep1_counts[2] + rep1_counts[3] + rep1_counts[4] >= 56);
        assert(rep1_counts[7] + rep1_counts[8] == 0);
        const std::array<float, 7> struct_conf{0.996f, 0.992f, 0.990f, 0.988f, 0.985f, 0.982f, 0.980f};
        assert(policy.window(struct_conf.data(), 7) == 8);
    }
}
