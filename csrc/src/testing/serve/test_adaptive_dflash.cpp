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
    assert((dflash_draft_windows(15, true) == std::vector<std::uint32_t>{0, 1, 2, 3, 7, 15}));
    assert((dflash_draft_windows(7, true) == std::vector<std::uint32_t>{0, 1, 2, 3, 7}));
    assert((dflash_draft_windows(5, true) == std::vector<std::uint32_t>{0, 1, 2, 3, 5}));
    assert((dflash_draft_windows(15, false) == std::vector<std::uint32_t>{15}));

    // Non-DSpark GPU DFlash: B==1 stays at maximum (SoloDraftPolicy adapts k_eff per round).
    AdaptiveDFlash gpu(15);
    for (int round = 0; round < 64; ++round) {
        assert(gpu.choose(1, 100) == 15);
        gpu.observe(1, 100, 15, 0.018, 4);
    }

    // Overflow k=0 observations (B > spec_max_lanes) remain accepted without throwing.
    gpu.observe(9, 100, 0, 0.02, 9);

    // Dense C=32 profile (measured RTX 5090 T=1.0 xhigh): k=3 beats k=0, k=2, k=7, k=15.
    // Must start at k=3, converge quickly, NEVER probe k=15 when k=7 loses, and share
    // the learned optimum across the coarse [25..32] bucket (drain B=32->30->28->25).
    {
        AdaptiveDFlash dense(15);
        auto sim_c32 = [](std::uint32_t k, std::uint32_t b) -> std::pair<double, std::uint32_t> {
            const double scale = static_cast<double>(b) / 32.0;
            if (k == 0) { return {0.0204 * scale, b}; }
            if (k == 1) { return {0.0253 * scale, static_cast<std::uint32_t>(std::lround(1.75 * b))}; }
            if (k == 2) { return {0.0315 * scale, static_cast<std::uint32_t>(std::lround(2.30 * b))}; }
            if (k == 3) { return {0.0352 * scale, static_cast<std::uint32_t>(std::lround(2.70 * b))}; }
            if (k == 7) { return {0.0539 * scale, static_cast<std::uint32_t>(std::lround(3.49 * b))}; }
            return {0.0876 * scale, static_cast<std::uint32_t>(std::lround(3.83 * b))};
        };
        std::array<unsigned, 16> counts{};
        for (int round = 0; round < 160; ++round) {
            const std::uint32_t b = 32U - static_cast<std::uint32_t>(round % 6); // 27..32
            const auto w = dense.choose(b, 512);
            if (round == 0) { assert(w == 3); }
            assert(w != 15); // never jumps past losing k=7
            if (round >= 16) { ++counts[w]; }
            const auto [sec, tok] = sim_c32(w, b);
            dense.observe(b, 512, w, sec, tok);
        }
        assert(counts[3] > 120);
        // Monotonic cross-bucket warm start: B=20 inherits k=3 (never starts at k=15).
        assert(dense.choose(20, 512) == 3);
    }

    // Drop cleanly to k=0 when drafting loses to plain decode at high batch.
    {
        AdaptiveDFlash high_b(15);
        std::array<unsigned, 16> counts{};
        for (int round = 0; round < 160; ++round) {
            const auto w = high_b.choose(64, 1024);
            if (round >= 40) { ++counts[w]; }
            const double sec = 0.025 + 0.012 * w;
            const std::uint32_t tok = static_cast<std::uint32_t>(64.0 * (1.0 + 0.15 * std::min(w, 4U)));
            high_b.observe(64, 1024, w, sec, tok);
        }
        assert(counts[0] > 95);
    }

    // MoE-like B=4 profile: climbs from k=3 to k=7 (and recovers back to k=3 on workload shift).
    {
        AdaptiveDFlash moe(7);
        std::array<unsigned, 16> chosen{};
        for (int round = 0; round < 200; ++round) {
            const auto w = moe.choose(4, 100);
            if (round >= 40) { ++chosen[w]; }
            const double sec = w == 7 ? 0.012 : (w == 3 ? 0.020 : 0.022);
            const std::uint32_t tok = w == 7 ? 20 : (w == 3 ? 12 : 4 + 2 * w);
            moe.observe(4, 100, w, sec, tok);
        }
        assert(chosen[7] > 135);

        // Shift: k=3 beats k=7 sharply; must detect shift & return to k=3 swiftly.
        chosen = {};
        for (int round = 0; round < 200; ++round) {
            const auto w = moe.choose(4, 100);
            if (round >= 60) { ++chosen[w]; }
            const double sec = w == 3 ? 0.010 : (w == 7 ? 0.030 : 0.025);
            moe.observe(4, 100, w, sec, 12);
        }
        assert(chosen[3] > 110);
    }

    // B=2 adapts (not locked at k=15).
    {
        AdaptiveDFlash b2(15);
        std::array<unsigned, 16> counts{};
        for (int round = 0; round < 160; ++round) {
            const auto w = b2.choose(2, 512);
            if (round == 0) { assert(w == 7); }
            if (round >= 30) { ++counts[w]; }
            const double sec = w == 7 ? 0.018 : (w == 15 ? 0.025 : 0.017);
            const std::uint32_t tok = w == 7 ? 8 : (w == 15 ? 8 : 5);
            b2.observe(2, 512, w, sec, tok);
        }
        assert(counts[7] > 110);
        assert(counts[15] < 10);
    }

    // Invalid observations do not perturb state.
    {
        AdaptiveDFlash inv(7);
        const auto before = inv.choose(4, 100);
        inv.observe(4, 100, before, std::numeric_limits<double>::quiet_NaN(), 1);
        inv.observe(4, 100, before, 0, 1);
        inv.observe(4, 100, before, 1, 0);
        assert(inv.choose(4, 100) == before);
    }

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

    // SoloDraftPolicy: cold graph-capture timing does not poison cost_ms.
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

    // SoloDraftPolicy: learns 5090 verify-cliff cost curve and picks t in [2..4] on conversational drafts.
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

    // SoloDraftPolicy: recalibrates overconfident selector bins.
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
            const int accept = std::min(t - 1, round % 2);
            policy.observe_window(t, accept, overconf.data(), 7, sim_cost(t));
        }
        assert(prose_counts[2] + prose_counts[3] + prose_counts[4] > 80);
        assert(prose_counts[8] < 10);
    }

    // SoloDraftPolicy: linear cost interpolation & calibrated #520 5090 curve.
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
    return 0;
}
