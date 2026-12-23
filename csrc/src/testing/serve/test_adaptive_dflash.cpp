#include "family/impl/adaptive_dflash.h"

#include <array>
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

using sinfer::family::AdaptiveDFlash;
using sinfer::family::SoloDraftPolicy;
using sinfer::family::dflash_draft_windows;


void solo_route_policy_6arm_case() {
    using sinfer::family::SoloRouteArm;
    using sinfer::family::SoloRoutePolicy;

    static_assert(SoloRoutePolicy::kArms == 6);
    static_assert(SoloRoutePolicy::kMinDwellRounds == 8);
    static_assert(SoloRoutePolicy::kMinWarmSamples == 3);

    const std::uint32_t mask6 =
        SoloRoutePolicy::arm_bit(SoloRouteArm::SoloCond) |
        SoloRoutePolicy::arm_bit(SoloRouteArm::TreeModeA) |
        SoloRoutePolicy::arm_bit(SoloRouteArm::TreeSequoia) |
        SoloRoutePolicy::arm_bit(SoloRouteArm::TreeModeA8) |
        SoloRoutePolicy::arm_bit(SoloRouteArm::TreeModeA32) |
        SoloRoutePolicy::arm_bit(SoloRouteArm::TreeSequoia32);
    const std::uint32_t mask4 =
        SoloRoutePolicy::arm_bit(SoloRouteArm::SoloCond) |
        SoloRoutePolicy::arm_bit(SoloRouteArm::TreeModeA) |
        SoloRoutePolicy::arm_bit(SoloRouteArm::TreeSequoia) |
        SoloRoutePolicy::arm_bit(SoloRouteArm::TreeModeA8);

    // 1. High-T daily chat (<48K): starts on TreeModeA32, explores TreeModeA/TreeSequoia32 at dwell >= 8, settles on TreeSequoia32 when fastest
    {
        SoloRoutePolicy pol;
        const std::size_t band   = SoloRoutePolicy::ctx_band(4096U);
        const std::size_t sclass = SoloRoutePolicy::sampling_class(1.0F, 0);
        assert(sclass == 2);

        auto util_reward = [&](SoloRouteArm a) -> std::pair<std::int32_t, double> {
            switch (a) {
            case SoloRouteArm::TreeModeA32:   return {3, 4.0}; // 1.00 tok/ms
            case SoloRouteArm::TreeModeA:     return {2, 2.8}; // 1.07 tok/ms
            case SoloRouteArm::TreeSequoia32: return {4, 3.2}; // 1.56 tok/ms (clear winner)
            case SoloRouteArm::TreeSequoia:   return {2, 2.6}; // 1.15 tok/ms
            case SoloRouteArm::TreeModeA8:    return {1, 2.5}; // 0.80 tok/ms
            case SoloRouteArm::SoloCond:      return {1, 3.5}; // 0.57 tok/ms
            }
            return {1, 5.0};
        };

        bool saw_modea32   = false;
        bool saw_modea16   = false;
        bool saw_seq32     = false;
        int first_probe_r  = -1;
        SoloRouteArm final_arm = SoloRouteArm::SoloCond;

        for (int r = 0; r < 90; ++r) {
            const SoloRouteArm a = pol.select(band, sclass, mask6, true, true, 4096U);
            if (r == 0) { assert(a == SoloRouteArm::TreeModeA32); }
            if (a == SoloRouteArm::TreeModeA32) { saw_modea32 = true; }
            if (a == SoloRouteArm::TreeModeA) {
                saw_modea16 = true;
                if (first_probe_r < 0) { first_probe_r = r; }
            }
            if (a == SoloRouteArm::TreeSequoia32) {
                saw_seq32 = true;
                if (first_probe_r < 0) { first_probe_r = r; }
            }
            const auto [acc, ms] = util_reward(a);
            pol.observe(band, sclass, a, acc, ms, true);
            final_arm = a;
        }
        assert(saw_modea32 && saw_modea16 && saw_seq32);
        assert(first_probe_r >= 8 && first_probe_r <= 10); // Early probe at dwell >= 8
        assert(final_arm == SoloRouteArm::TreeSequoia32);

        // New sequence inherits warm band winner immediately!
        const SoloRouteArm next_seq = pol.select(band, sclass, mask6, true, true, 4096U);
        assert(next_seq == SoloRouteArm::TreeSequoia32);
    }

    // 2. High-T daily chat (<48K) where TreeModeA32 is fastest: explores rivals and stays/reverts to TreeModeA32
    {
        SoloRoutePolicy pol;
        const std::size_t band   = SoloRoutePolicy::ctx_band(8192U);
        const std::size_t sclass = 2;
        for (int r = 0; r < 90; ++r) {
            const SoloRouteArm a = pol.select(band, sclass, mask6, true, true, 8192U);
            std::int32_t acc = 2;
            double ms        = 3.0;
            if (a == SoloRouteArm::TreeModeA32) { acc = 5; ms = 3.0; }       // 2.00 tok/ms winner
            else if (a == SoloRouteArm::TreeModeA) { acc = 3; ms = 2.8; }    // 1.43 tok/ms
            else if (a == SoloRouteArm::TreeSequoia32) { acc = 3; ms = 3.6; } // 1.11 tok/ms
            pol.observe(band, sclass, a, acc, ms, true);
        }
        assert(pol.select(band, sclass, mask6, false, true, 8192U) == SoloRouteArm::TreeModeA32);
    }

    // 3. Long-context >=48K dense global-KV: prose stays on TreeModeA8 without probing M=32;
    //    high-TPR code (tpr >= 4.0 on M=16) unlocks TreeModeA and TreeModeA32.
    {
        SoloRoutePolicy prose_pol;
        const std::size_t band = SoloRoutePolicy::ctx_band(50000U);
        bool prose_tried_m32   = false;
        for (int r = 0; r < 40; ++r) {
            const SoloRouteArm a = prose_pol.select(band, 1, mask6, true, true, 50000U);
            if (r == 0) { assert(a == SoloRouteArm::TreeModeA8); }
            if (a == SoloRouteArm::TreeModeA32 || a == SoloRouteArm::TreeSequoia32) {
                prose_tried_m32 = true;
            }
            const double p_ms = (a == SoloRouteArm::TreeModeA8) ? 4.0 : 5.0;
            prose_pol.observe(band, 1, a, 1, p_ms, true); // tpr = 2.0 < 2.75; M=8 faster
        }
        assert(!prose_tried_m32);
        assert(prose_pol.select(band, 1, mask6, false, true, 50000U) == SoloRouteArm::TreeModeA8);

        SoloRoutePolicy code_pol;
        bool code_tried_m16 = false;
        bool code_tried_m32 = false;
        for (int r = 0; r < 60; ++r) {
            const SoloRouteArm a = code_pol.select(band, 1, mask6, true, true, 50000U);
            if (a == SoloRouteArm::TreeModeA) { code_tried_m16 = true; }
            if (a == SoloRouteArm::TreeModeA32) { code_tried_m32 = true; }
            const std::int32_t acc = (a == SoloRouteArm::TreeModeA32) ? 6 : 4;
            const double ms        = (a == SoloRouteArm::TreeModeA32) ? 4.2 : 5.0;
            code_pol.observe(band, 1, a, acc, ms, true);
        }
        assert(code_tried_m16 && code_tried_m32);
        assert(code_pol.select(band, 1, mask6, false, true, 50000U) == SoloRouteArm::TreeModeA32);
    }

    // 4. Legacy 4-arm mask compatibility & needs_timing bounds
    {
        SoloRoutePolicy pol;
        const std::size_t band = SoloRoutePolicy::ctx_band(4096U);
        for (int r = 0; r < 40; ++r) {
            const SoloRouteArm a = pol.select(band, 2, mask4, true, true, 4096U);
            assert(static_cast<std::uint32_t>(a) < 4U);
            assert(pol.needs_timing(band, 2, SoloRouteArm::SoloCond, false));
            pol.observe(band, 2, a, 2, 3.0, true);
        }
        pol.clear_sequence();
        assert(pol.needs_timing(band, 2, SoloRouteArm::TreeModeA, true));
    }
    std::cout << "SoloRoutePolicy 6-arm tests: PASS\n";
}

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
    // =========================================================================
    // Counterfactual AdaptiveDFlash v2 tests (#185/#188)
    // =========================================================================
    {
        struct MixComp { double wt; double p; };
        auto sample_lanes = [](std::mt19937_64& rng, std::uint32_t B, std::uint32_t k,
                               const std::vector<MixComp>& mix,
                               std::vector<std::uint32_t>& acc,
                               std::vector<std::uint32_t>& drf,
                               std::vector<std::uint8_t>& eos) {
            std::uniform_real_distribution<double> u(0.0, 1.0);
            acc.resize(B);
            drf.assign(B, k);
            eos.assign(B, 0U);
            for (std::uint32_t i = 0; i < B; ++i) {
                double r = u(rng), s = 0.0, pv = mix.back().p;
                for (const auto& mc : mix) {
                    s += mc.wt;
                    if (r <= s) { pv = mc.p; break; }
                }
                std::uint32_t c = 0;
                while (c < k && u(rng) < pv) { ++c; }
                acc[i] = c;
            }
        };
        auto expected_tpr = [](std::uint32_t k, const std::vector<MixComp>& mix) {
            double tot = 1.0;
            for (std::uint32_t j = 1; j <= k; ++j) {
                double sj = 0.0;
                for (const auto& mc : mix) { sj += mc.wt * std::pow(mc.p, static_cast<double>(j)); }
                tot += sj;
            }
            return tot;
        };
        auto glimmer_ms = [](std::uint32_t B, std::uint32_t k, std::uint32_t ctx) -> double {
            const double base = 10.2 + 0.16 * B + 0.08 * B * (static_cast<double>(ctx) / 16384.0);
            if (k == 0) { return base; }
            return base + 2.8 + 0.35 * k + 0.023 * B * k + 0.0022 * B * k * k +
                   0.02 * B * k * (static_cast<double>(ctx) / 16384.0);
        };
        auto qwen4_moe_ms = [](std::uint32_t B, std::uint32_t k, std::uint32_t ctx) -> double {
            const double base = 4.2 + 0.04 * B + 0.05 * B * (static_cast<double>(ctx) / 16384.0);
            if (k == 0) { return base; }
            return base + 1.5 + 0.18 * k + 0.008 * B * k +
                   0.015 * B * k * (static_cast<double>(ctx) / 16384.0);
        };

        bool failed = false;
        auto run_case = [&](const char* name, std::uint32_t max_k, auto ms_fn,
                            std::uint32_t n_rounds, auto sched_fn, double min_eff) {
            double eff_sum = 0.0;
            double eff_min = 1e9;
            constexpr int kSeeds = 10;
            const auto windows = dflash_draft_windows(max_k, true);
            for (int seed = 1; seed <= kSeeds; ++seed) {
                std::mt19937_64 rng(static_cast<std::uint64_t>(seed) * 2654435761ULL);
                AdaptiveDFlash pol(max_k);
                std::vector<std::uint32_t> acc, drf;
                std::vector<std::uint8_t> eos;
                double tot_tok = 0.0, tot_ms = 0.0, opt_tok = 0.0, opt_ms = 0.0;
                for (std::uint32_t r = 0; r < n_rounds; ++r) {
                    const auto [B, ctx, mix, wait, pf] = sched_fn(r);
                    const auto k = pol.choose(B, ctx, wait, pf);
                    sample_lanes(rng, B, k, mix, acc, drf, eos);
                    const double ms = ms_fn(B, k, ctx);
                    pol.observe_round(B, ctx, k, ms * 0.001, acc, drf, eos, false);
                    for (auto c : acc) { tot_tok += static_cast<double>(c + 1U); }
                    tot_ms += ms;
                    double best_u = -1.0, best_tpr = 1.0, best_ms = ms_fn(B, 0U, ctx);
                    for (auto w : windows) {
                        const double et = expected_tpr(w, mix);
                        const double wt = ms_fn(B, w, ctx);
                        if (et / wt > best_u) { best_u = et / wt; best_tpr = et; best_ms = wt; }
                    }
                    opt_tok += B * best_tpr;
                    opt_ms += best_ms;
                }
                const double eff = (tot_tok / tot_ms) / (opt_tok / opt_ms);
                eff_sum += eff;
                eff_min = std::min(eff_min, eff);
            }
            const double eff_avg = eff_sum / kSeeds;
            std::cout << name << ": avg=" << (eff_avg * 100.0) << "% min=" << (eff_min * 100.0) << "%\n";
            if (eff_avg < min_eff) { std::cout << "  [FAIL < " << (min_eff*100.0) << "%]" << std::endl; failed = true; }
        };

        struct StepSpec {
            std::uint32_t B;
            std::uint32_t ctx;
            std::vector<MixComp> mix;
            std::uint32_t wait;
            std::uint32_t pf;
        };
        const std::vector<MixComp> glimmer_body{{0.70, 0.60}, {0.30, 0.88}};
        const std::vector<MixComp> glimmer_open{{1.0, 0.88}};
        const std::vector<MixComp> moe_mix{{1.0, 0.82}};
        const std::vector<MixComp> json_mix{{1.0, 0.92}};
        const std::vector<MixComp> prose_mix{{1.0, 0.45}};
        const std::vector<MixComp> low_mix{{1.0, 0.20}};

        run_case("Glimmer C=32 cold+open", 15, glimmer_ms, 160,
                 [&](std::uint32_t r) -> StepSpec { return {32, 512, r < 10 ? glimmer_open : glimmer_body, 0, 0}; }, 0.975);
        run_case("Glimmer C=32 cold steady", 15, glimmer_ms, 160,
                 [&](std::uint32_t) -> StepSpec { return {32, 512, glimmer_body, 0, 0}; }, 0.975);
        run_case("Glimmer C=16 cold+open", 15, glimmer_ms, 160,
                 [&](std::uint32_t r) -> StepSpec { return {16, 512, r < 10 ? glimmer_open : glimmer_body, 0, 0}; }, 0.965);
        run_case("Glimmer C=8  cold+open", 15, glimmer_ms, 160,
                 [&](std::uint32_t r) -> StepSpec { return {8, 512, r < 10 ? glimmer_open : glimmer_body, 0, 0}; }, 0.960);
        run_case("Glimmer C=4  cold+open", 15, glimmer_ms, 160,
                 [&](std::uint32_t r) -> StepSpec { return {4, 512, r < 10 ? glimmer_open : glimmer_body, 0, 0}; }, 0.965);
        run_case("Glimmer C=64 low->k0", 15, glimmer_ms, 160,
                 [&](std::uint32_t) -> StepSpec { return {64, 512, low_mix, 0, 0}; }, 0.98);
        run_case("MoE Qwen4 C=4", 7, qwen4_moe_ms, 160,
                 [&](std::uint32_t) -> StepSpec { return {4, 512, moe_mix, 0, 0}; }, 0.98);
        run_case("MoE Qwen4 C=16", 7, qwen4_moe_ms, 160,
                 [&](std::uint32_t) -> StepSpec { return {16, 512, moe_mix, 0, 0}; }, 0.98);
        run_case("MoE Qwen4 C=32", 7, qwen4_moe_ms, 160,
                 [&](std::uint32_t) -> StepSpec { return {32, 512, moe_mix, 0, 0}; }, 0.98);
        run_case("Shift JSON->prose->JSON B=16", 15, glimmer_ms, 180,
                 [&](std::uint32_t r) -> StepSpec { return {16, 512, (r < 50 || r >= 110) ? json_mix : prose_mix, 0, 0}; }, 0.97);
        run_case("Shift JSON->prose->JSON B=32", 15, glimmer_ms, 180,
                 [&](std::uint32_t r) -> StepSpec { return {32, 512, (r < 50 || r >= 110) ? json_mix : prose_mix, 0, 0}; }, 0.97);
        // Ctx shift 512->131K B=8 (per-phase efficiency so 131K duration does not skew 512 vs 131K)
        {
            double pre_eff_sum = 0.0, post_eff_sum = 0.0;
            constexpr int kSeeds = 10;
            const auto windows = dflash_draft_windows(15, true);
            for (int seed = 1; seed <= kSeeds; ++seed) {
                std::mt19937_64 rng(static_cast<std::uint64_t>(seed) * 2654435761ULL);
                AdaptiveDFlash pol(15);
                std::vector<std::uint32_t> acc, drf;
                std::vector<std::uint8_t> eos;
                double t0=0, m0=0, ot0=0, om0=0, t1=0, m1=0, ot1=0, om1=0;
                for (std::uint32_t r = 0; r < 160; ++r) {
                    const std::uint32_t ctx = r < 60 ? 512U : 131072U;
                    const auto k = pol.choose(8, ctx);
                    sample_lanes(rng, 8, k, glimmer_body, acc, drf, eos);
                    const double ms = glimmer_ms(8, k, ctx);
                    pol.observe_round(8, ctx, k, ms * 0.001, acc, drf, eos);
                    double tok = 0.0; for (auto c : acc) { tok += static_cast<double>(c + 1U); }
                    double bu = -1.0, bt = 1.0, bm = glimmer_ms(8, 0U, ctx);
                    for (auto w : windows) {
                        const double et = expected_tpr(w, glimmer_body);
                        const double wt = glimmer_ms(8, w, ctx);
                        if (et / wt > bu) { bu = et / wt; bt = et; bm = wt; }
                    }
                    if (r < 60) { t0 += tok; m0 += ms; ot0 += 8 * bt; om0 += bm; }
                    else        { t1 += tok; m1 += ms; ot1 += 8 * bt; om1 += bm; }
                }
                pre_eff_sum += (t0 / m0) / (ot0 / om0);
                post_eff_sum += (t1 / m1) / (ot1 / om1);
            }
            const double pre_avg = pre_eff_sum / kSeeds;
            const double post_avg = post_eff_sum / kSeeds;
            std::cout << "Ctx shift 512->131K B=8: pre=" << (pre_avg * 100.0) << "% post=" << (post_avg * 100.0) << "%" << std::endl;
            if (pre_avg < 0.96 || post_avg < 0.96) { failed = true; }
        }

        assert(!failed);
        // Fast shift reaction check (<= 3 rounds to tighten k after JSON->prose at B=32).
        {
            AdaptiveDFlash pol(15);
            std::vector<std::uint32_t> acc(32, 7), drf(32, 7);
            std::vector<std::uint8_t> eos(32, 0);
            for (int r = 0; r < 20; ++r) {
                const auto k = pol.choose(32, 512);
                acc.assign(32, k);
                drf.assign(32, k);
                pol.observe_round(32, 512, k, glimmer_ms(32, k, 512) * 0.001, acc, drf, eos);
            }
            const auto k_json = pol.choose(32, 512);
            assert(k_json >= 7);
            // Switch abruptly to low acceptance (0 drafts accepted on all lanes).
            acc.assign(32, 0);
            drf.assign(32, k_json);
            pol.observe_round(32, 512, k_json, glimmer_ms(32, k_json, 512) * 0.001, acc, drf, eos);
            const auto k_after_1 = pol.choose(32, 512);
            acc.assign(32, 0);
            drf.assign(32, k_after_1);
            pol.observe_round(32, 512, k_after_1, glimmer_ms(32, k_after_1, 512) * 0.001, acc, drf, eos);
            const auto k_after_2 = pol.choose(32, 512);
            std::cout << "JSON->zero-accept reaction: " << k_json << " -> " << k_after_1 << " -> " << k_after_2 << std::endl;
            assert(k_after_2 <= 1);
        }

        // Queue/prefill pressure tightens k and mixed rounds do not pollute pure-decode T_hat.
        {
            AdaptiveDFlash pol(15);
            std::mt19937_64 prng(777);
            std::vector<std::uint32_t> acc, drf;
            std::vector<std::uint8_t> eos;
            // At B=16 with glimmer_body, k=7 slightly edges k=3 when idle, so backlog pressure
            // strictly tightens k to 3 (or lower) to protect TTFT and interleave prefill sooner.
            for (int r = 0; r < 24; ++r) {
                sample_lanes(prng, 16, 7, glimmer_body, acc, drf, eos);
                pol.observe_round(16, 512, 7, glimmer_ms(16, 7, 512) * 0.001, acc, drf, eos);
                sample_lanes(prng, 16, 3, glimmer_body, acc, drf, eos);
                pol.observe_round(16, 512, 3, glimmer_ms(16, 3, 512) * 0.001, acc, drf, eos);
                std::vector<std::uint32_t> a0(16, 0), d0(16, 0);
                std::vector<std::uint8_t> e0(16, 0);
                pol.observe_round(16, 512, 0, glimmer_ms(16, 0, 512) * 0.001, a0, d0, e0);
            }
            const double pred_before = pol.predicted_ms(16, 512, 7);
            const auto k_idle        = pol.choose(16, 512, 0, 0);
            const auto k_pressured   = pol.choose(16, 512, 6, 2);
            std::cout << "Pressure k (B=16): idle=" << k_idle << " pressured=" << k_pressured << std::endl;
            assert(k_idle == 7 && k_pressured < k_idle);
            // Mixed round with huge prefill time must NOT distort pure-decode predicted_ms.
            sample_lanes(prng, 16, 7, glimmer_body, acc, drf, eos);
            pol.observe_round(16, 512, 7, 0.250, acc, drf, eos, /*is_mixed=*/true);
            assert(std::abs(pol.predicted_ms(16, 512, 7) - pred_before) < 1e-6);
            assert(pol.mixed_extra_ms() > 100.0);
        }

        // Right-censoring (EOS truncation + mixed drafted_extents) gives unbiased survival curve.
        {
            AdaptiveDFlash pol(7);
            // 4 lanes draft 7 and accept all 7; 4 lanes draft 2 and get EOS-truncated at 1.
            std::vector<std::uint32_t> acc{7, 7, 7, 7, 1, 1, 1, 1};
            std::vector<std::uint32_t> drf{7, 7, 7, 7, 2, 2, 2, 2};
            std::vector<std::uint8_t> eos{0, 0, 0, 0, 1, 1, 1, 1};
            pol.observe_round(8, 512, 7, 0.020, acc, drf, eos);
            // All uncensored observations accepted -> predicted_tpr(7) stays very high (> 6.5).
            std::cout << "Censored predicted_tpr(7)=" << pol.predicted_tpr(7) << std::endl;
            assert(pol.predicted_tpr(7) > 6.5);
        }

        // Non-DSpark B==1 still stays strictly at maximum (SoloDraftPolicy handles B==1).
        {
            AdaptiveDFlash pol(15);
            std::vector<std::uint32_t> a3(8, 2), d3(8, 3);
            std::vector<std::uint8_t> e8(8, 0);
            pol.observe_round(8, 512, 3, 0.020, a3, d3, e8);
            std::vector<std::uint32_t> a1(1, 0), d1(1, 15);
            std::vector<std::uint8_t> e1(1, 0);
            pol.observe_round(1, 512, 15, 0.999, a1, d1, e1);
            assert(pol.choose(1, 512) == 15);
            assert(pol.predicted_ms(8, 512, 3) < 100.0);
        }

        // Sequential multi-wave (C=4 -> C=8 -> C=16 -> C=32w1 -> C=32w2) with drain tail.
        {
            constexpr int kSeeds = 10;
            struct WaveRes { double tok = 0, ms = 0, otok = 0, oms = 0; };
            std::array<WaveRes, 5> wr{};
            const auto windows = dflash_draft_windows(15, true);
            for (int seed = 1; seed <= kSeeds; ++seed) {
                std::mt19937_64 rng(static_cast<std::uint64_t>(seed) * 999983ULL);
                AdaptiveDFlash pol(15);
                std::vector<std::uint32_t> acc, drf;
                std::vector<std::uint8_t> eos;
                const std::array<std::uint32_t, 5> Bs{4, 8, 16, 32, 32};
                for (std::size_t wi = 0; wi < 5; ++wi) {
                    const std::uint32_t B0 = Bs[wi];
                    for (std::uint32_t r = 0; r < 140; ++r) {
                        const std::uint32_t B = (r >= 115 && B0 >= 8) ? std::max(2U, B0 * (140 - r) / 25U) : B0;
                        const auto& mix = (r < 8) ? glimmer_open : glimmer_body;
                        const auto k = pol.choose(B, 512);
                        sample_lanes(rng, B, k, mix, acc, drf, eos);
                        const double ms = glimmer_ms(B, k, 512);
                        pol.observe_round(B, 512, k, ms * 0.001, acc, drf, eos);
                        for (auto c : acc) { wr[wi].tok += static_cast<double>(c + 1U); }
                        wr[wi].ms += ms;
                        double best_u = -1.0, bt = 1.0, bm = glimmer_ms(B, 0U, 512);
                        for (auto w : windows) {
                            const double et = expected_tpr(w, mix);
                            const double wt = glimmer_ms(B, w, 512);
                            if (et / wt > best_u) { best_u = et / wt; bt = et; bm = wt; }
                        }
                        wr[wi].otok += B * bt;
                        wr[wi].oms += bm;
                    }
                }
            }
            const char* wnames[5] = {"Seq C=4", "Seq C=8", "Seq C=16", "Seq C=32w1", "Seq C=32w2"};
            for (std::size_t wi = 0; wi < 5; ++wi) {
                const double eff = (wr[wi].tok / wr[wi].ms) / (wr[wi].otok / wr[wi].oms);
                std::cout << wnames[wi] << " (incl drain): " << (eff * 100.0) << "%\n";
                assert(eff >= 0.97);
            }
        }
    }
    solo_route_policy_6arm_case();
    return 0;
}
