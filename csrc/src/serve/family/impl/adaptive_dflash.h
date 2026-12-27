#pragma once

#include "api/types.h"
#include "core/limits.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace sinfer::family {

/// Env override `LUMENFOLD_DFLASH_MAX_SPEC_LANES` (default `kDefaultDFlashSpeculationLanes = 64`;
/// `"0"` or `"unlimited"` disables the width ceiling).
inline std::uint32_t dflash_default_speculation_lanes() noexcept {
    static const std::uint32_t value = []() -> std::uint32_t {
        const char* raw = std::getenv("LUMENFOLD_DFLASH_MAX_SPEC_LANES");
        if (raw == nullptr || *raw == '\0') { return kDefaultDFlashSpeculationLanes; }
        if (std::strcmp(raw, "0") == 0 || std::strcmp(raw, "unlimited") == 0) {
            return kSpeculateAtAnyWidth;
        }
        char* end         = nullptr;
        const long parsed = std::strtol(raw, &end, 10);
        if (end != raw && *end == '\0' && parsed >= 1 && parsed <= kMaximumBatchColumns) {
            return static_cast<std::uint32_t>(parsed);
        }
        return kDefaultDFlashSpeculationLanes;
    }();
    return value;
}

/// Env override `LUMENFOLD_DFLASH_MAX_SPEC_TOKENS` (default `kDefaultDFlashMaxSpecTokens = 256`;
/// `"0"` disables aggregate token-budget tapering). Keeps B*(k+1) <= budget for B >= 2 so high
/// concurrency smoothly tapers `k` (e.g. B=33..64 -> k<=3, B=65..128 -> k<=1) without a cliff to 0.
inline std::uint32_t dflash_max_spec_tokens() noexcept {
    static const std::uint32_t value = []() -> std::uint32_t {
        const char* raw = std::getenv("LUMENFOLD_DFLASH_MAX_SPEC_TOKENS");
        if (raw == nullptr || *raw == '\0') { return kDefaultDFlashMaxSpecTokens; }
        if (std::strcmp(raw, "0") == 0 || std::strcmp(raw, "unlimited") == 0) { return 0U; }
        char* end         = nullptr;
        const long parsed = std::strtol(raw, &end, 10);
        if (end != raw && *end == '\0' && parsed >= 1 && parsed <= 65536) {
            return static_cast<std::uint32_t>(parsed);
        }
        return kDefaultDFlashMaxSpecTokens;
    }();
    return value;
}

/// Max draft window permitted for `batch` under aggregate verify token budget `max_spec_tokens`.
inline constexpr std::uint32_t dflash_tapered_window_cap(std::uint32_t batch,
                                                         std::uint32_t draft_window,
                                                         std::uint32_t max_spec_tokens) noexcept {
    if (batch <= 1U || max_spec_tokens == 0U) { return draft_window; }
    const std::uint32_t max_width = max_spec_tokens / batch;
    if (max_width <= 1U) { return 0U; }
    return std::min(draft_window, max_width - 1U);
}

/// The draft windows the runtime captures and chooses from. `dspark` (a DSpark target, family/impl/runtime/
/// dspark_round.h): {0, 1, 2, 3, max} -- the arms its acceptance by content kind asks for (a CPU k-policy study);
/// every other drafter keeps {0, 1, 2, 3, 7, 15, max}.
inline std::vector<std::uint32_t> dflash_draft_windows(std::uint32_t maximum, bool adaptive, bool dspark = false) {
    if (!adaptive) { return {maximum}; }
    std::vector<std::uint32_t> windows{0};
    if (dspark) {
        for (auto width : {1U, 2U, 3U}) {
            if (width < maximum) { windows.push_back(width); }
        }
    } else {
        for (auto width : {1U, 2U, 3U, 7U, 15U}) {
            if (width < maximum) { windows.push_back(width); }
        }
    }
    windows.push_back(maximum);
    return windows;
}

/// Largest captured DFlash draft window `<= min(requested, taper_cap(batch))` (0 when none fits).
inline std::uint32_t dflash_snap_tapered_window(std::uint32_t requested, std::uint32_t batch,
                                                std::uint32_t draft_window, bool include_zero,
                                                bool dspark, std::uint32_t max_spec_tokens) {
    const std::uint32_t cap =
        std::min(requested, dflash_tapered_window_cap(batch, draft_window, max_spec_tokens));
    std::uint32_t best = 0U;
    for (auto window : dflash_draft_windows(draft_window, include_zero, dspark)) {
        if (window <= cap) { best = window; }
    }
    return best;
}

// Counterfactual online optimal controller for batched speculative DFlash width selection.
// Decouples workload acceptance from hardware latency:
//   1. Exact counterfactual acceptance: every non-cancelled lane verifying width `k` yields
//      its accepted draft count `c_i` and drafted extent `d_i`, updating a shared dual-timescale
//      Kaplan-Meier survival curve S(j) = P(c >= j) for ALL k' <= k in the same round with zero
//      probing waste and zero selection bias across opening bursts vs body tokens.
//   2. Monotonic non-negative regularized RLS latency surface T_hat(B, k, L) over O(1)-scaled
//      features [1, 1[k>0], k/8, B/16, (B/16)*(k/8), (B/16)*(1+0.5*k/8)*(L/16K), (B/16)*(k/8)^2],
//      blended smoothly with per-(batch_bucket, context_band, k) direct EMAs.
//   3. Queue/prefill-pressure Lagrangian utility: maximizes E[tpr(k)] / T_hat(B, k, L) when
//      uncongested, and smoothly tightens k toward lower round duration when waiting/prefilling > 0.
// Zero hardcoded model names: dense, MoE, long-context KV-heavy, and shifting tasks all converge
// directly from measured round timings and per-lane acceptance counts.
// For non-DSpark GPU DFlash, B == 1 stays at `maximum` so SoloDraftPolicy adapts k_eff per round.
// Legacy scalar observe() callers (without per-lane arrays) remain supported via the arm-cost EMA.
class AdaptiveDFlash {
    static constexpr std::size_t kBatchBuckets = 11;
    static constexpr std::size_t kContextBands = 5;
    static constexpr std::size_t kMaxDrafts    = 16;
    static constexpr std::size_t kNumFeatures  = 7;
    static constexpr std::uint64_t kBaseReprobe   = 32;
    static constexpr std::uint64_t kMaxReprobe    = 64;
    static constexpr std::uint64_t kShiftCooldown = 8;
    static constexpr double kMinPredMs            = 0.5;
    static constexpr double kForgetFactor         = 0.992;

    struct Arm {
        double seconds              = 0.0;
        double tokens               = 0.0;
        double slow_seconds         = 0.0;
        double slow_tokens          = 0.0;
        double ms_ema               = 0.0;
        std::uint64_t samples       = 0;
        std::uint64_t ms_samples    = 0;
        std::uint64_t last          = 0;
        std::uint64_t next_reprobe  = 0;
        std::uint64_t up_cooldown   = 0;
        std::uint64_t lo_cooldown   = 0;
        std::uint32_t reject_streak = 0;
        double cost() const noexcept {
            return tokens > 0.0 ? seconds / tokens : std::numeric_limits<double>::infinity();
        }
        double slow_cost() const noexcept {
            return slow_tokens > 0.0 ? slow_seconds / slow_tokens
                                     : std::numeric_limits<double>::infinity();
        }
    };

    struct History {
        std::array<Arm, kMaxDrafts> arms{};
        std::uint64_t rounds             = 0;
        std::uint64_t decisions          = 0;
        std::uint64_t next_shift_reprobe = 0;
        std::uint64_t zero_cooldown      = 0;
        std::uint32_t incumbent          = 3;
        std::uint32_t shift_streak       = 0;
        bool initialized                 = false;
        bool shift_reprobe               = false;
    };

    bool dspark_             = false;
    bool has_counterfactual_ = false;
    bool has_accept_obs_     = false;
    std::uint32_t maximum_   = 1;
    std::vector<std::uint32_t> windows_;
    std::array<std::array<History, kContextBands>, kBatchBuckets> histories_{};

    // Counterfactual non-negative ridge-RLS latency model (milliseconds).
    std::array<std::array<double, kNumFeatures>, kNumFeatures> rls_a_{};
    std::array<double, kNumFeatures> rls_b_{};
    std::array<double, kNumFeatures> rls_w_{};
    static constexpr std::array<double, kNumFeatures> kPriorW{
        8.0, 2.0, 1.2, 2.4, 3.84, 3.2, 2.048,
    };
    static constexpr std::array<double, kNumFeatures> kRidge{
        0.05, 0.15, 0.25, 0.25, 0.25, 0.25, 0.50,
    };
    std::uint64_t lat_obs_ = 0;
    std::uint32_t distinct_k_mask_ = 0;
    std::array<std::uint64_t, kContextBands> ctx_band_obs_{};
    double mixed_extra_ms_ = 0.0;
    std::uint64_t mixed_obs_ = 0;

    // Shared dual-timescale Kaplan-Meier acceptance survival curve (positions 1..maximum_).
    std::array<double, kMaxDrafts> fast_pass_{};
    std::array<double, kMaxDrafts> fast_risk_{};
    std::array<std::uint64_t, kMaxDrafts> pos_age_{};
    double last_obs_h_           = 0.70;
    double prev_h_front_         = -1.0;
    double shift_acc_pass_       = 0.0;
    double shift_acc_risk_       = 0.0;
    int shift_acc_sign_          = 0;
    std::uint64_t total_rounds_  = 0;

    static constexpr std::size_t batch_bucket(std::uint32_t batch) noexcept {
        if (batch <= 1U) { return 0; }
        if (batch <= 2U) { return 1; }
        if (batch <= 4U) { return 2; }
        if (batch <= 8U) { return 3; }
        if (batch <= 12U) { return 4; }
        if (batch <= 16U) { return 5; }
        if (batch <= 24U) { return 6; }
        if (batch <= 32U) { return 7; }
        if (batch <= 48U) { return 8; }
        if (batch <= 64U) { return 9; }
        return 10;
    }

    static constexpr std::size_t context_band(std::uint32_t context) noexcept {
        if (context < 2048U) { return 0; }
        if (context < 8192U) { return 1; }
        if (context < 32768U) { return 2; }
        if (context < 98304U) { return 3; }
        return 4;
    }

    static std::array<double, kNumFeatures> latency_features(std::uint32_t batch,
                                                             std::uint32_t drafts,
                                                             std::uint32_t context) noexcept {
        const double b   = static_cast<double>(batch) / 16.0;
        const double d   = static_cast<double>(drafts) / 8.0;
        const double act = drafts > 0U ? 1.0 : 0.0;
        const double l   = std::min(static_cast<double>(context) / 16384.0, 64.0);
        return {1.0, act, d, b, b * d, b * (1.0 + 0.5 * d) * l, b * d * d};
    }

    static int popcount_u32(std::uint32_t mask) noexcept {
        int c = 0;
        while (mask != 0U) {
            c += static_cast<int>(mask & 1U);
            mask >>= 1U;
        }
        return c;
    }

    void solve_nnls() noexcept {
        std::array<std::array<double, kNumFeatures>, kNumFeatures> mat{};
        std::array<double, kNumFeatures> rhs{};
        for (std::size_t i = 0; i < kNumFeatures; ++i) {
            for (std::size_t j = 0; j < kNumFeatures; ++j) {
                mat[i][j] = rls_a_[i][j] + (i == j ? kRidge[i] : 0.0);
            }
            rhs[i] = rls_b_[i] + kRidge[i] * kPriorW[i];
        }
        auto w = rls_w_;
        for (int sweep = 0; sweep < 24; ++sweep) {
            for (std::size_t i = 0; i < kNumFeatures; ++i) {
                double s = rhs[i];
                for (std::size_t j = 0; j < kNumFeatures; ++j) {
                    if (j != i) { s -= mat[i][j] * w[j]; }
                }
                const double diag = mat[i][i];
                w[i] = diag > 1e-12 ? std::max(0.0, s / diag) : 0.0;
            }
        }
        rls_w_ = w;
    }

    void clear_probe_cooldowns() noexcept {
        for (auto& row : histories_) {
            for (auto& h : row) {
                h.zero_cooldown = 0;
                for (auto& arm : h.arms) {
                    arm.up_cooldown = 0;
                    arm.lo_cooldown = 0;
                }
            }
        }
    }

    void clear_up_cooldowns() noexcept {
        for (auto& row : histories_) {
            for (auto& h : row) {
                h.zero_cooldown = 0;
                for (auto& arm : h.arms) { arm.up_cooldown = 0; }
            }
        }
    }

    std::size_t window_index(std::uint32_t width) const noexcept {
        for (std::size_t i = 0; i < windows_.size(); ++i) {
            if (windows_[i] == width) { return i; }
        }
        return 0;
    }

    std::uint32_t snap_window(std::uint32_t target) const noexcept {
        std::uint32_t best = windows_.front();
        std::uint32_t diff = target > best ? target - best : best - target;
        for (auto w : windows_) {
            const std::uint32_t d = target > w ? target - w : w - target;
            if (d < diff || (d == diff && w < best)) {
                best = w;
                diff = d;
            }
        }
        return best;
    }

    void ensure_initialized(History& h, std::size_t bucket, std::size_t band) noexcept {
        if (h.initialized) { return; }
        h.initialized = true;
        if (dspark_) {
            h.incumbent = bucket < 7 ? maximum_ : std::min(3U, maximum_);
            return;
        }
        if (bucket == 0) {
            h.incumbent = maximum_;
            return;
        }
        // Monotonic cross-bucket prior: optimal draft width is non-increasing with batch size.
        int lo = -1;
        int hi = -1;
        for (std::size_t j = 1; j < kBatchBuckets; ++j) {
            if (!histories_[j][band].initialized || &histories_[j][band] == &h) { continue; }
            if (j < bucket) {
                lo = static_cast<int>(j);
            } else if (hi < 0) {
                hi = static_cast<int>(j);
            }
        }
        std::uint32_t guess = bucket <= 3 ? std::min(7U, maximum_) : std::min(3U, maximum_);
        if (lo >= 0 && hi >= 0) {
            const std::uint32_t w_lo = histories_[static_cast<std::size_t>(lo)][band].incumbent;
            const std::uint32_t w_hi = histories_[static_cast<std::size_t>(hi)][band].incumbent;
            const std::size_t d_lo   = bucket - static_cast<std::size_t>(lo);
            const std::size_t d_hi   = static_cast<std::size_t>(hi) - bucket;
            if (w_hi <= w_lo) {
                guess = d_hi <= d_lo ? w_hi : w_lo;
            } else {
                guess = std::min(w_lo, w_hi);
            }
        } else if (lo >= 0) {
            const std::uint32_t w_lo = histories_[static_cast<std::size_t>(lo)][band].incumbent;
            guess = (lo <= 3 && bucket >= 5) ? std::min(w_lo, std::min(3U, maximum_)) : w_lo;
        } else if (hi >= 0) {
            guess = histories_[static_cast<std::size_t>(hi)][band].incumbent;
        }
        h.incumbent = snap_window(guess);
    }

    void reset_neighbor_cooldowns(History& h, std::size_t inc_idx) noexcept {
        if (inc_idx > 0) {
            auto& lo         = h.arms[windows_[inc_idx - 1]];
            lo.reject_streak = 0;
            lo.next_reprobe  = h.decisions + kBaseReprobe;
        }
        if (inc_idx + 1 < windows_.size()) {
            auto& hi         = h.arms[windows_[inc_idx + 1]];
            hi.reject_streak = 0;
            hi.next_reprobe  = h.decisions + kBaseReprobe;
        }
    }

    [[nodiscard]] double linear_pred_ms(std::uint32_t batch, std::uint32_t drafts,
                                        std::uint32_t context) const noexcept {
        const auto x = latency_features(batch, drafts, context);
        double pred  = 0.0;
        for (std::size_t i = 0; i < kNumFeatures; ++i) { pred += rls_w_[i] * x[i]; }
        return std::max(kMinPredMs, pred);
    }

    [[nodiscard]] double hazard(std::uint32_t pos, bool optimistic) const noexcept {
        const double rf = fast_risk_[pos];
        const double pf = fast_pass_[pos];
        if (rf > 0.01 && pos_age_[pos] <= 32ULL) {
            const double h = (pf + 0.8 * last_obs_h_) / (rf + 0.8);
            return std::clamp(h, 0.0, 0.985);
        }
        double h = last_obs_h_;
        if (optimistic && pos_age_[pos] > 32ULL) { h = std::min(0.98, h + 0.03); }
        return std::clamp(h, 0.0, 0.985);
    }

    [[nodiscard]] double utility(std::uint32_t batch, std::uint32_t context, std::uint32_t drafts,
                                 std::uint32_t waiting, std::uint32_t prefilling,
                                 bool optimistic) const noexcept {
        const double t   = predicted_ms(batch, context, drafts);
        const double tpr = predicted_tpr(drafts, optimistic);
        double u         = tpr / std::max(kMinPredMs, t);
        if (waiting > 0U || prefilling > 0U) {
            const double t0 = std::max(kMinPredMs, predicted_ms(batch, context, 0U));
            const double mu =
                std::min(0.45, 0.08 * static_cast<double>(waiting) +
                                   0.12 * static_cast<double>(prefilling));
            u /= (1.0 + mu * std::max(0.0, (t - t0) / t0));
        }
        return u;
    }

    [[nodiscard]] std::uint32_t snap_window_le(std::uint32_t target,
                                               std::uint32_t max_window) const noexcept {
        const std::uint32_t cap = std::min(target, max_window);
        std::uint32_t best      = windows_.front();
        for (auto w : windows_) {
            if (w <= cap) { best = w; }
        }
        return best <= max_window ? best : 0U;
    }

    std::uint32_t choose_counterfactual(History& h, std::uint32_t batch, std::uint32_t context,
                                        std::uint32_t waiting, std::uint32_t prefilling,
                                        std::uint32_t max_window) noexcept {
        std::uint32_t eff_inc = snap_window_le(h.incumbent, max_window);
        if (max_window == 0U) { return 0U; }
        if (lat_obs_ == 0ULL) { return eff_inc; }
        if (!has_accept_obs_) {
            if (eff_inc > 0U) { return eff_inc; }
            const std::uint32_t w1 = windows_[std::min<std::size_t>(1, windows_.size() - 1)];
            return w1 <= max_window ? w1 : 0U;
        }

        // Highest window measured directly in this (bucket, band); used to avoid jumping more than
        // one unmeasured step upward in a single call before timing the intermediate window.
        std::size_t max_timed_idx = 0;
        std::uint32_t n_timed     = 0;
        for (std::size_t i = 0; i < windows_.size(); ++i) {
            if (windows_[i] > max_window) { break; }
            if (h.arms[windows_[i]].ms_samples > 0ULL) {
                max_timed_idx = i;
                ++n_timed;
            }
        }
        const std::size_t inc_idx0 = window_index(eff_inc);
        const std::size_t cap_idx  = n_timed > 0U ? std::max(max_timed_idx, inc_idx0) : inc_idx0;

        const double h_f = last_obs_h_;
        const auto crosses_a16_w4a4 = [&](std::uint32_t cur_w, std::uint32_t next_w) noexcept {
            return (batch * (cur_w + 1U) <= 16U) && (batch * (next_w + 1U) >= 17U);
        };
        // In the peak-bandwidth A16 regime (B >= 2, B*(w+1) <= 16, e.g. B=2, w=7 -> T=16),
        // narrower arms run at virtually identical memory-bandwidth latency while costing a lazy
        // graph capture if unmeasured; only demote to an unmeasured narrower arm when expected
        // acceptance is genuinely low (< 1.8 tpr after warmup).
        const bool hold_peak_a16_down =
            (batch >= 2U) && (batch * (eff_inc + 1U) <= 16U) &&
            (h.rounds < 16ULL || predicted_tpr(eff_inc, false) >= 1.8);
        // Require >= 2 rounds actually reaching the current tail before crossing A16 -> W4A4
        // (prevents single-round luck on Cold B=2 chat while promoting high-acceptance B=2 in 2-3r).
        const bool tail_reached =
            (eff_inc == 0U) ||
            (fast_risk_[eff_inc] >= 2.8 && hazard(eff_inc, false) >= 0.70);

        std::uint32_t best = eff_inc;
        double u_best      = utility(batch, context, best, waiting, prefilling, false);
        for (std::size_t i = 0; i < windows_.size(); ++i) {
            const std::uint32_t w = windows_[i];
            if (w > max_window) { break; }
            if (hold_peak_a16_down && w < eff_inc && h.arms[w].ms_samples == 0ULL) { continue; }
            if (i > cap_idx + 1U && h.arms[w].ms_samples == 0ULL) { continue; }
            if (h.arms[w].ms_samples == 0ULL && crosses_a16_w4a4(eff_inc, w) &&
                (h.arms[eff_inc].ms_samples < 2ULL || h_f < 0.85 || !tail_reached)) {
                continue;
            }
            const double uw = utility(batch, context, w, waiting, prefilling, false);
            if (uw > u_best) {
                u_best = uw;
                best   = w;
            }
        }
        // Require the incumbent arm to stabilize (>= 2 warm graph rounds) before switching
        // incumbent, and gate A16->W4A4 upward jumps on high continuation probability (h_f >= 0.85).
        const bool inc_stable = h.arms[eff_inc].ms_samples >= 2ULL;

        double u_inc       = utility(batch, context, eff_inc, waiting, prefilling, false);
        bool just_promoted = false;
        bool just_demoted  = false;
        if (inc_stable && best != eff_inc && u_best > u_inc * 1.01) {
            const auto& cand = h.arms[best];
            const bool allow_move =
                (cand.ms_samples > 0ULL) ||
                (best < eff_inc ? (total_rounds_ >= cand.lo_cooldown)
                                : (total_rounds_ >= cand.up_cooldown));
            if (allow_move) {
                // Directly promote/demote incumbent (even when cand.ms_samples == 0) so the
                // runtime CUDA-Graph gate (`is_settled_incumbent`) permits lazy capture and
                // Graph-vs-Graph telemetry comparison instead of deadlocking on unmeasured eager
                // probes. If the new incumbent proves slower after >= 2 Graph samples, this loop
                // cleanly reverts to the previous measured arm.
                just_promoted = (best > eff_inc);
                just_demoted  = (best < eff_inc);
                eff_inc       = best;
                h.incumbent   = best;
                u_inc         = u_best;
            }
        }
        const std::size_t inc_idx = window_index(eff_inc);
        if ((just_promoted && h.arms[eff_inc].ms_samples == 0ULL) || just_demoted) {
            return eff_inc;
        }

        if (inc_idx == 0U) {
            if (total_rounds_ >= h.zero_cooldown && windows_.size() > 1U &&
                windows_[1] <= max_window) {
                const std::uint32_t w1 = windows_[1];
                h.zero_cooldown        = total_rounds_ + 20ULL;
                if (h.arms[w1].ms_samples == 0ULL) { h.incumbent = w1; }
                return w1;
            }
            return 0U;
        }

        // Bounded upward promotion/refresh when optimistic utility strongly beats incumbent
        // (for unmeasured arms, promote directly so it lazy-captures a CUDA graph cleanly; for
        // already-measured arms with an existing graph, refresh on cooldown).
        if (inc_stable && !just_promoted && inc_idx + 1U < windows_.size() &&
            windows_[inc_idx + 1U] <= max_window) {
            const std::uint32_t w_up = windows_[inc_idx + 1U];
            auto& up_arm             = h.arms[w_up];
            const bool jump_w4a4     = crosses_a16_w4a4(eff_inc, w_up);
            const bool up_allowed =
                !jump_w4a4 || (h.arms[eff_inc].ms_samples >= 2ULL && h_f >= 0.85 && tail_reached);
            const double u_up_opt = utility(batch, context, w_up, waiting, prefilling, true);
            const bool unmeasured = up_arm.ms_samples == 0ULL;
            if (up_allowed && total_rounds_ >= up_arm.up_cooldown) {
                const bool need_cold_slope = (n_timed < 2U) && (popcount_u32(distinct_k_mask_) < 2) &&
                                             !jump_w4a4 && tail_reached && (h_f >= 0.75);
                const double unmeasured_ratio = need_cold_slope ? 0.78 : 1.05;
                if (unmeasured) {
                    if (u_up_opt >= u_inc * unmeasured_ratio) {
                        h.incumbent = w_up;
                        return w_up;
                    }
                } else if ((u_up_opt >= u_inc * 1.05) ||
                           (pos_age_[w_up] > 48ULL && u_up_opt >= u_inc * 0.97)) {
                    up_arm.up_cooldown = total_rounds_ + 32ULL;
                    return w_up;
                }
            }
        }

        return eff_inc;
    }

    void update_latency_model(std::size_t bucket, std::size_t band, std::uint32_t batch,
                              std::uint32_t context, std::uint32_t drafts, double ms,
                              bool is_mixed) noexcept {
        if (is_mixed) {
            const double pred = predicted_ms(batch, context, drafts);
            const double extra = std::max(0.0, ms - pred);
            mixed_extra_ms_ = mixed_obs_ == 0ULL ? extra : 0.2 * extra + 0.8 * mixed_extra_ms_;
            ++mixed_obs_;
            return;
        }
        auto& arm = histories_[bucket][band].arms[drafts];
        const bool can_clamp =
            lat_obs_ >= 4ULL && (arm.ms_samples >= 1ULL || ctx_band_obs_[band] >= 2ULL);
        double ms_c = ms;
        if (can_clamp) {
            const double pred = predicted_ms(batch, context, drafts);
            ms_c              = std::clamp(ms, 0.35 * pred, 2.5 * pred);
        }
        const auto x = latency_features(batch, drafts, context);
        for (std::size_t i = 0; i < kNumFeatures; ++i) {
            rls_b_[i] = rls_b_[i] * kForgetFactor + x[i] * ms_c;
            for (std::size_t j = 0; j < kNumFeatures; ++j) {
                rls_a_[i][j] = rls_a_[i][j] * kForgetFactor + x[i] * x[j];
            }
        }
        solve_nnls();
        ++lat_obs_;
        ++ctx_band_obs_[band];
        distinct_k_mask_ |= (1U << drafts);

        if (arm.ms_samples == 0ULL) {
            arm.ms_ema = ms_c;
        } else {
            const double alpha = arm.ms_samples < 4ULL ? 0.35 : 0.15;
            arm.ms_ema         = alpha * ms_c + (1.0 - alpha) * arm.ms_ema;
        }
        ++arm.ms_samples;
        arm.last = total_rounds_;
    }

    void update_survival(std::uint32_t drafts, std::span<const std::uint32_t> accepted_drafts,
                         std::span<const std::uint32_t> drafted_extents,
                         std::span<const std::uint8_t> eos_truncated) noexcept {
        for (std::uint32_t j = 1U; j <= maximum_; ++j) { ++pos_age_[j]; }
        if (drafts == 0U || accepted_drafts.empty()) { return; }

        const std::size_t n_lanes = std::min(accepted_drafts.size(), drafted_extents.size());
        std::array<double, kMaxDrafts> round_pass{};
        std::array<double, kMaxDrafts> round_risk{};
        std::uint32_t max_j = 0U;

        for (std::uint32_t j = 1U; j <= drafts; ++j) {
            double risk   = 0.0;
            double passed = 0.0;
            for (std::size_t row = 0; row < n_lanes; ++row) {
                const std::uint32_t d = std::min(drafted_extents[row], drafts);
                if (d < j) { continue; }
                const std::uint32_t c = std::min(accepted_drafts[row], d);
                const bool eos_cut    = row < eos_truncated.size() && eos_truncated[row] != 0U;
                if (c >= j) {
                    risk += 1.0;
                    passed += 1.0;
                } else if (c == j - 1U && !eos_cut) {
                    risk += 1.0;
                }
            }
            if (risk > 0.0) {
                round_risk[j] = risk;
                round_pass[j] = passed;
                max_j         = j;
            }
        }
        if (max_j == 0U) { return; }
        has_accept_obs_ = true;

        // Z-score shift detector: for small batches (B <= 3), pool across 1..max_j and
        // accumulate consecutive same-sign deviations so B=2 (where 1..3 has <= 6 < 10 risks)
        // detects workload transitions in 1-2 rounds instead of lagging behind 64-96 stale EMA risk.
        const std::uint32_t check_top = (n_lanes <= 3U) ? max_j : std::min(3U, max_j);
        double check_r = 0.0, check_p = 0.0, ema_r = 0.0, ema_p = 0.0;
        for (std::uint32_t j = 1U; j <= check_top; ++j) {
            if (round_risk[j] <= 0.0) { continue; }
            check_r += round_risk[j];
            check_p += round_pass[j];
            ema_r += fast_risk_[j];
            ema_p += fast_pass_[j];
        }
        bool shifted = false;
        if (ema_r >= 12.0 && check_r > 0.0) {
            const double cur_h = check_p / check_r;
            const double old_h = ema_p / ema_r;
            const double diff  = cur_h - old_h;
            const int sign     = (diff >= 0.12) ? 1 : (diff <= -0.12 ? -1 : 0);
            if (sign == 0 || sign != shift_acc_sign_) {
                shift_acc_pass_ = sign != 0 ? check_p : 0.0;
                shift_acc_risk_ = sign != 0 ? check_r : 0.0;
                shift_acc_sign_ = sign;
            } else {
                shift_acc_pass_ += check_p;
                shift_acc_risk_ += check_r;
            }
            const double test_r = shift_acc_risk_ > check_r ? shift_acc_risk_ : check_r;
            const double test_p = shift_acc_risk_ > check_r ? shift_acc_pass_ : check_p;
            if (test_r >= 10.0) {
                const double test_h = test_p / test_r;
                const double p_pool = std::clamp((test_p + ema_p) / (test_r + ema_r), 0.05, 0.95);
                const double se =
                    std::sqrt(p_pool * (1.0 - p_pool) * (1.0 / test_r + 1.0 / ema_r));
                const double z_mult = (n_lanes <= 3U) ? 2.8 : 3.0;
                if (std::abs(test_h - old_h) >= std::max(0.14, z_mult * se)) {
                    shifted         = true;
                    shift_acc_pass_ = 0.0;
                    shift_acc_risk_ = 0.0;
                    shift_acc_sign_ = 0;
                    for (std::uint32_t j = 1U; j <= maximum_; ++j) {
                        fast_pass_[j] *= 0.10;
                        fast_risk_[j] *= 0.10;
                        if (j > max_j) { pos_age_[j] = 9999ULL; }
                    }
                    clear_probe_cooldowns();
                }
            }
        } else {
            shift_acc_pass_ = 0.0;
            shift_acc_risk_ = 0.0;
            shift_acc_sign_ = 0;
        }

        const double shift_snap_risk = std::min(4.0, static_cast<double>(n_lanes));
        for (std::uint32_t j = 1U; j <= max_j; ++j) {
            const double risk = round_risk[j];
            if (risk <= 0.0) { continue; }
            const double passed  = round_pass[j];
            const double max_ess = j <= 3U ? 96.0 : 64.0;
            if (fast_risk_[j] < 0.5 || (shifted && risk >= shift_snap_risk)) {
                fast_pass_[j] = passed;
                fast_risk_[j] = risk;
            } else {
                const double alpha     = std::min(0.45, risk / (risk + max_ess * 0.55));
                const double old_r     = std::min(fast_risk_[j], max_ess);
                const double old_scale = old_r / fast_risk_[j];
                const double decay     = 1.0 - alpha;
                fast_pass_[j]          = fast_pass_[j] * old_scale * decay + passed;
                fast_risk_[j]          = old_r * decay + risk;
            }
            pos_age_[j] = 0ULL;
        }

        // For small batches (e.g. B=2), round_risk[j] <= 2 < 3 so falling back to max_j would
        // always sample the failing tail position (pass=0, risk=1) and collapse last_obs_h_ to 0.
        // Use the highest position with >= 3 risk in the round, or pool across 1..max_j otherwise.
        std::uint32_t front_j = 0U;
        for (std::uint32_t j = max_j; j >= 1U; --j) {
            if (round_risk[j] >= 3.0) {
                front_j = j;
                break;
            }
        }
        double h_num = shifted ? 0.0 : (1.0 * last_obs_h_);
        double h_den = shifted ? 0.0 : 1.0;
        if (front_j > 0U) {
            h_num += fast_pass_[front_j];
            h_den += fast_risk_[front_j];
        } else {
            for (std::uint32_t j = 1U; j <= max_j; ++j) {
                h_num += fast_pass_[j];
                h_den += fast_risk_[j];
            }
        }
        const double h_f = std::clamp(h_num / std::max(1e-9, h_den), 0.0, 0.985);
        if (prev_h_front_ >= 0.0 && h_f - prev_h_front_ >= 0.09) { clear_up_cooldowns(); }
        last_obs_h_   = h_f;
        prev_h_front_ = h_f;
    }

public:
    explicit AdaptiveDFlash(std::uint32_t maximum, bool dspark = false)
        : dspark_(dspark), maximum_(maximum), windows_(dflash_draft_windows(maximum, true, dspark)),
          rls_w_(kPriorW) {
        if (maximum == 0 || maximum > 15) {
            throw std::invalid_argument("adaptive DFlash maximum must be in [1,15]");
        }
        pos_age_.fill(9999ULL);
        if (dspark_) {
            for (std::size_t b = 0; b < kBatchBuckets; ++b) {
                const auto initial = b < 7 ? maximum : std::min(3U, maximum);
                for (auto& h : histories_[b]) {
                    h.incumbent   = initial;
                    h.initialized = true;
                }
            }
        }
    }

    [[nodiscard]] double predicted_ms(std::uint32_t batch, std::uint32_t context,
                                      std::uint32_t drafts) const noexcept {
        if (drafts > maximum_) { return kMinPredMs; }
        const double lin       = linear_pred_ms(batch, drafts, context);
        const std::size_t b    = batch_bucket(batch);
        const std::size_t band = context_band(context);
        const auto& arm        = histories_[b][band].arms[drafts];
        if (arm.ms_samples == 0ULL) { return lin; }
        const double blend =
            static_cast<double>(arm.ms_samples) / (static_cast<double>(arm.ms_samples) + 2.0);
        return std::max(kMinPredMs, blend * arm.ms_ema + (1.0 - blend) * lin);
    }

    [[nodiscard]] double predicted_tpr(std::uint32_t drafts,
                                       bool optimistic = false) const noexcept {
        if (drafts == 0U) { return 1.0; }
        const std::uint32_t cap = std::min(drafts, maximum_);
        double survive          = 1.0;
        double total            = 1.0;
        for (std::uint32_t j = 1U; j <= cap; ++j) {
            survive *= hazard(j, optimistic);
            total += survive;
        }
        return total;
    }

    [[nodiscard]] std::uint64_t counterfactual_rounds() const noexcept { return total_rounds_; }
    [[nodiscard]] double mixed_extra_ms() const noexcept { return mixed_extra_ms_; }

    [[nodiscard]] std::uint32_t initial_incumbent_for_batch(std::uint32_t batch) const noexcept {
        if (batch <= 1U) { return maximum_; }
        const std::size_t bucket = batch_bucket(batch);
        if (dspark_) { return snap_window(bucket < 7 ? maximum_ : std::min(3U, maximum_)); }
        const std::uint32_t guess = bucket <= 3 ? std::min(7U, maximum_) : std::min(3U, maximum_);
        return snap_window(guess);
    }

    [[nodiscard]] std::uint32_t incumbent(std::uint32_t batch, std::uint32_t context,
                                          std::uint32_t max_window = kMaxDrafts) const noexcept {
        if (batch == 0U || batch > static_cast<std::uint32_t>(kMaximumBatchColumns)) { return 0U; }
        if (batch == 1U && !dspark_) { return snap_window_le(maximum_, max_window); }
        const std::size_t bucket = batch_bucket(batch);
        const std::size_t band   = context_band(context);
        const auto& h            = histories_[bucket][band];
        const std::uint32_t raw  = h.initialized ? h.incumbent : initial_incumbent_for_batch(batch);
        return snap_window_le(raw, max_window);
    }

    [[nodiscard]] bool is_incumbent(std::uint32_t batch, std::uint32_t context,
                                    std::uint32_t w,
                                    std::uint32_t max_window = kMaxDrafts) const noexcept {
        if (batch == 0U || batch > static_cast<std::uint32_t>(kMaximumBatchColumns)) {
            return false;
        }
        return w == incumbent(batch, context, max_window);
    }

    std::uint32_t choose(std::uint32_t batch, std::uint32_t context,
                         std::uint32_t waiting_requests = 0U,
                         std::uint32_t prefilling_requests = 0U,
                         std::uint32_t max_window = kMaxDrafts) {
        if (batch == 0 || batch > static_cast<std::uint32_t>(kMaximumBatchColumns)) {
            throw std::invalid_argument("adaptive DFlash batch size is out of bounds");
        }
        const std::size_t bucket = batch_bucket(batch);
        const std::size_t band   = context_band(context);
        auto& h                  = histories_[bucket][band];
        ensure_initialized(h, bucket, band);
        ++h.decisions;

        if (dspark_) {
            const std::uint64_t min_samples   = 2;
            const std::uint64_t reprobe_every = 32;
            const double switch_ratio         = 0.9;
            if (h.arms[h.incumbent].samples < min_samples) { return h.incumbent; }
            for (auto width : windows_) {
                if (h.arms[width].samples < min_samples) { return width; }
            }
            auto best = h.incumbent;
            for (auto width : windows_) {
                if (h.arms[width].cost() < h.arms[best].cost()) { best = width; }
            }
            if (h.arms[best].cost() < h.arms[h.incumbent].cost() * switch_ratio) {
                h.incumbent = best;
            }
            if (h.decisions % reprobe_every == 0) {
                return *std::min_element(windows_.begin(), windows_.end(), [&](auto a, auto b) {
                    return h.arms[a].last < h.arms[b].last;
                });
            }
            return h.incumbent;
        }

        if (batch == 1U) { return snap_window_le(maximum_, max_window); }

        if (has_counterfactual_) {
            return choose_counterfactual(h, batch, context, waiting_requests, prefilling_requests,
                                         max_window);
        }

        std::uint32_t eff_inc = snap_window_le(h.incumbent, max_window);
        if (max_window == 0U) { return 0U; }
        const std::uint64_t kMinSamples = bucket <= 3 ? 4ULL : 2ULL;
        constexpr double kSwitchRatio   = 0.97;
        if (h.arms[eff_inc].samples < kMinSamples) { return eff_inc; }

        std::size_t inc_idx = window_index(eff_inc);
        std::array<std::uint32_t, 2> neighbors{};
        std::size_t n_neighbors = 0;
        const bool down_first   = bucket >= 5;
        const auto add_up = [&] {
            if (inc_idx + 1 < windows_.size() && windows_[inc_idx + 1] <= max_window) {
                neighbors[n_neighbors++] = windows_[inc_idx + 1];
            }
        };
        const auto add_dn = [&] {
            if (inc_idx > 0) { neighbors[n_neighbors++] = windows_[inc_idx - 1]; }
        };
        if (down_first) { add_dn(); add_up(); } else { add_up(); add_dn(); }

        const bool hold_peak_a16_down = (batch >= 2U) && (batch * (eff_inc + 1U) <= 16U) &&
                                        (h.rounds < 16ULL) && (last_obs_h_ >= 0.55);
        for (std::size_t i = 0; i < n_neighbors; ++i) {
            const std::uint32_t w = neighbors[i];
            if (hold_peak_a16_down && w < eff_inc) { continue; }
            if (h.arms[w].samples < kMinSamples) {
                h.arms[w].next_reprobe = h.decisions + kBaseReprobe;
                return w;
            }
            if (i == 0 && h.arms[w].cost() < h.arms[eff_inc].cost() * kSwitchRatio) { break; }
        }

        auto best = eff_inc;
        for (auto width : windows_) {
            if (width > max_window) { break; }
            if (h.arms[width].samples >= kMinSamples &&
                h.arms[width].cost() < h.arms[best].cost()) {
                best = width;
            }
        }
        if (best != eff_inc &&
            h.arms[best].cost() < h.arms[eff_inc].cost() * kSwitchRatio) {
            eff_inc         = best;
            h.incumbent     = best;
            h.shift_reprobe = false;
            inc_idx         = window_index(eff_inc);
            reset_neighbor_cooldowns(h, inc_idx);
            n_neighbors = 0;
            if (down_first) { add_dn(); add_up(); } else { add_up(); add_dn(); }
            for (std::size_t i = 0; i < n_neighbors; ++i) {
                if (h.arms[neighbors[i]].samples < kMinSamples) {
                    h.arms[neighbors[i]].next_reprobe = h.decisions + kBaseReprobe;
                    return neighbors[i];
                }
            }
        }

        std::uint32_t probe  = eff_inc;
        std::uint64_t oldest = std::numeric_limits<std::uint64_t>::max();
        for (std::size_t i = 0; i < n_neighbors; ++i) {
            const std::uint32_t w = neighbors[i];
            const auto& arm       = h.arms[w];
            if ((h.shift_reprobe || h.decisions >= arm.next_reprobe) && arm.last < oldest) {
                oldest = arm.last;
                probe  = w;
            }
        }
        if (probe != eff_inc) {
            h.shift_reprobe = false;
            auto& arm       = h.arms[probe];
            const std::uint64_t interval =
                std::min(kMaxReprobe, kBaseReprobe << std::min<std::uint32_t>(arm.reject_streak, 1U));
            arm.next_reprobe = h.decisions + interval;
            return probe;
        }
        return eff_inc;
    }

    // Counterfactual observation using exact per-lane accepted draft counts and drafted extents.
    // `is_mixed` skips updating the pure-decode latency model while still updating the acceptance
    // survival curve and recording mixed prefill overhead separately.
    void observe_round(std::uint32_t batch, std::uint32_t context, std::uint32_t drafts,
                       double seconds, std::span<const std::uint32_t> accepted_drafts,
                       std::span<const std::uint32_t> drafted_extents,
                       std::span<const std::uint8_t> eos_truncated = {},
                       bool is_mixed                               = false) {
        if (!std::isfinite(seconds) || seconds <= 0.0 || batch == 0U) { return; }
        if (std::find(windows_.begin(), windows_.end(), drafts) == windows_.end()) {
            throw std::invalid_argument("unconfigured adaptive DFlash window");
        }
        if (!dspark_ && batch == 1U) { return; }
        if (dspark_) {
            std::uint32_t committed = 0U;
            for (std::size_t i = 0; i < accepted_drafts.size(); ++i) {
                committed += accepted_drafts[i] + 1U;
            }
            observe(batch, context, drafts, seconds, committed);
            return;
        }
        has_counterfactual_      = true;
        const std::size_t bucket = batch_bucket(batch);
        const std::size_t band   = context_band(context);
        ensure_initialized(histories_[bucket][band], bucket, band);
        ++histories_[bucket][band].rounds;
        ++total_rounds_;
        update_latency_model(bucket, band, batch, context, drafts, seconds * 1000.0, is_mixed);
        update_survival(drafts, accepted_drafts, drafted_extents, eos_truncated);
    }

    void observe(std::uint32_t batch, std::uint32_t context, std::uint32_t drafts, double seconds,
                 std::uint32_t committed) {
        if (!std::isfinite(seconds) || seconds <= 0.0 || committed == 0 || batch == 0) { return; }
        if (std::find(windows_.begin(), windows_.end(), drafts) == windows_.end()) {
            throw std::invalid_argument("unconfigured adaptive DFlash window");
        }
        const std::size_t bucket = batch_bucket(batch);
        const std::size_t band   = context_band(context);
        auto& h                  = histories_[bucket][band];
        ensure_initialized(h, bucket, band);
        auto& arm = h.arms[drafts];

        if (dspark_) {
            arm.seconds = arm.samples == 0 ? seconds : 0.25 * seconds + 0.75 * arm.seconds;
            arm.tokens  = arm.samples == 0 ? committed : 0.25 * committed + 0.75 * arm.tokens;
            ++arm.samples;
            arm.last = ++h.rounds;
            return;
        }

        if (has_counterfactual_) {
            if (batch == 1U) { return; }
            ++total_rounds_;
            update_latency_model(bucket, band, batch, context, drafts, seconds * 1000.0, false);
            return;
        }

        double sec_per_lane = seconds / static_cast<double>(batch);
        const double tok_per_lane =
            static_cast<double>(committed) / static_cast<double>(batch);
        if (arm.samples >= 2 && arm.seconds > 0.0) {
            sec_per_lane = std::clamp(sec_per_lane, 0.35 * arm.seconds, 2.5 * arm.seconds);
        }
        const double alpha      = arm.samples < 6 ? 0.30 : 0.18;
        const double slow_alpha = arm.samples < 8 ? 0.20 : 0.05;
        arm.seconds      = arm.samples == 0 ? sec_per_lane
                                            : alpha * sec_per_lane + (1.0 - alpha) * arm.seconds;
        arm.tokens       = arm.samples == 0 ? tok_per_lane
                                            : alpha * tok_per_lane + (1.0 - alpha) * arm.tokens;
        arm.slow_seconds = arm.samples == 0 ? sec_per_lane
                                            : slow_alpha * sec_per_lane + (1.0 - slow_alpha) * arm.slow_seconds;
        arm.slow_tokens  = arm.samples == 0 ? tok_per_lane
                                            : slow_alpha * tok_per_lane + (1.0 - slow_alpha) * arm.slow_tokens;
        ++arm.samples;
        arm.last = ++h.rounds;

        const std::uint64_t min_s = bucket <= 3 ? 4ULL : 2ULL;
        if (drafts == h.incumbent && arm.samples >= 8 && h.decisions >= h.next_shift_reprobe) {
            const double fast_c = arm.cost();
            const double slow_c = arm.slow_cost();
            if (std::isfinite(fast_c) && std::isfinite(slow_c) && slow_c > 0.0 &&
                std::abs(fast_c - slow_c) > 0.25 * slow_c) {
                if (++h.shift_streak >= 2U) {
                    h.shift_reprobe      = true;
                    h.shift_streak       = 0;
                    h.next_shift_reprobe = h.decisions + kShiftCooldown;
                }
            } else {
                h.shift_streak = 0;
            }
        } else if (drafts != h.incumbent && h.arms[h.incumbent].samples >= min_s &&
                   std::isfinite(h.arms[h.incumbent].cost())) {
            const double inc_cost = h.arms[h.incumbent].cost();
            if (arm.cost() > inc_cost * 1.15) {
                arm.reject_streak = std::min(arm.reject_streak + 1U, 1U);
            } else {
                arm.reject_streak = 0;
                arm.next_reprobe  = std::min(arm.next_reprobe, h.decisions + kBaseReprobe);
            }
        }
    }
};

/// Confidence-driven per-round verify window selector for solo (`B == 1`) DFlash2 (adapted from
/// basalt src/spec/draft_policy.cpp, MIT). Chooses `t = argmax_{t in [2..k_cap+1]} E[tokens(t)]
/// / cost_ms(t)` using uncooled draft selector confidences `1 / Z`, decayed empirical acceptance
/// rates per confidence bin, online per-window GPU elapsed cost EMAs, and bounded probing.
class SoloDraftPolicy {
public:
    static constexpr int kMinWindow       = 2;
    static constexpr int kMaxWindow       = 16;
    static constexpr int kChanceBins      = 9;
    static constexpr float kChanceDecay   = 0.97f;
    static constexpr float kChancePriorN  = 4.0f;
    static constexpr double kTailJointMin = 0.55;
    static constexpr double kBasePriorMs  = 4.55;
    static constexpr int kProbes          = 2;
    static constexpr std::uint64_t kStale = 256;
    static constexpr int kProbeCooldown   = 3;
    static constexpr double kScaleAlpha   = 0.2;
    static constexpr double kCostAlpha    = 0.12;

    SoloDraftPolicy() { reset(); }

    void reset() noexcept {
        c_n_.fill(0.0f);
        c_ok_.fill(0.0f);
        cost_.fill(0.0);
        has_.fill(0);
        last_seen_.fill(0);
        scale_          = 0.0;
        rounds_         = 0;
        probe_cooldown_ = 0;
        pending_probe_  = false;
    }

    [[nodiscard]] static int bin_of(float conf) noexcept {
        if (!std::isfinite(conf) || conf <= 0.0f) { return 0; }
        for (int b = 0; b < kChanceBins - 1; ++b) {
            if (conf < kChanceEdge[static_cast<std::size_t>(b)]) { return b; }
        }
        return kChanceBins - 1;
    }

    [[nodiscard]] float chance_rate(float conf) const noexcept {
        const float c       = std::isfinite(conf) ? std::clamp(conf, 0.0f, 1.0f) : 0.0f;
        const std::size_t b = static_cast<std::size_t>(bin_of(c));
        return std::clamp((c_ok_[b] + kChancePriorN * c) / (c_n_[b] + kChancePriorN), 0.0f, 1.0f);
    }

    [[nodiscard]] double cost_ms(int window) const noexcept {
        if (window < kMinWindow || window > kMaxWindow) { return kBasePriorMs; }
        const std::size_t w = static_cast<std::size_t>(window);
        if (has_[w] >= kProbes && cost_[w] > 0.0) { return cost_[w]; }
        const double prior = interpolated_prior(window);
        if (has_[w] > 0 && cost_[w] > 0.0) {
            const double alpha = static_cast<double>(has_[w]) / static_cast<double>(kProbes);
            return alpha * cost_[w] + (1.0 - alpha) * prior;
        }
        return prior;
    }

    [[nodiscard]] int probes_for(int window) const noexcept {
        if (window < kMinWindow || window > kMaxWindow) { return 0; }
        return has_[static_cast<std::size_t>(window)];
    }

    /// Chooses verify width `t in [2 .. k_cap + 1]` given draft confidences `conf[0 .. k_cap - 1]`.
    [[nodiscard]] int window(const float* conf, int k_cap) const noexcept {
        const int max_t = std::clamp(k_cap + 1, kMinWindow, kMaxWindow);
        if (max_t <= kMinWindow || conf == nullptr) { return max_t; }

        double expected[kMaxWindow + 1]{};
        double survive_at[kMaxWindow + 1]{};
        expected[1]       = 1.0;
        double survive    = 1.0;
        double best_score = -1.0;
        int best_t        = kMinWindow;
        for (int t = kMinWindow; t <= max_t; ++t) {
            survive *= static_cast<double>(chance_rate(conf[t - 2]));
            survive_at[t]      = survive;
            expected[t]        = expected[t - 1] + survive;
            const double cm    = cost_ms(t);
            const double score = cm > 0.0 ? (expected[t] / cm) : expected[t];
            if (score > best_score) {
                best_score = score;
                best_t     = t;
            }
        }

        // Skip probes when the full block is high-confidence (struct) or until the argmax settles.
        const double tail_joint = survive;
        if ((best_t == max_t && tail_joint >= kTailJointMin) ||
            has_[static_cast<std::size_t>(best_t)] < kProbes ||
            probe_cooldown_ > 0) {
            pending_probe_ = false;
            return best_t;
        }

        const auto needs_probe = [&](int w) noexcept {
            const std::size_t idx = static_cast<std::size_t>(w);
            return has_[idx] < kProbes || (rounds_ - last_seen_[idx] >= kStale);
        };
        for (int dist = 1; dist <= max_t - kMinWindow; ++dist) {
            const int lo = best_t - dist;
            if (lo >= kMinWindow && needs_probe(lo)) {
                const double lo_cost = cost_ms(lo);
                const bool competitive_down =
                    (dist == 1 && has_[static_cast<std::size_t>(lo)] == 0) ||
                    (lo_cost > 0.0 && (expected[lo] / (lo_cost * 0.90)) >= best_score);
                if (competitive_down) {
                    pending_probe_ = true;
                    return lo;
                }
            }
            const int hi = best_t + dist;
            if (hi <= max_t && needs_probe(hi)) {
                const double hi_cost = cost_ms(hi);
                const bool worth_upward =
                    (dist == 1 && survive_at[hi] >= 0.14) ||
                    (hi_cost > 0.0 && survive_at[hi] >= 0.08 &&
                     (expected[hi] / (hi_cost * 0.88)) >= best_score);
                if (worth_upward) {
                    pending_probe_ = true;
                    return hi;
                }
            }
        }
        pending_probe_ = false;
        return best_t;
    }

    /// Updates confidence-bin acceptance from `[0 .. min(n_accept + 1, t - 1, k) - 1]` (skipped
    /// when `n_accept < 0`) and updates timing EMAs (skipped when `elapsed_ms <= 0`, e.g. on
    /// cold graph-capture rounds so capture latency never poisons policy cost).
    void observe_window(int t, int n_accept, const float* conf, int k, double elapsed_ms) noexcept {
        ++rounds_;
        if (pending_probe_) {
            probe_cooldown_ = kProbeCooldown;
            pending_probe_  = false;
        } else if (probe_cooldown_ > 0) {
            --probe_cooldown_;
        }

        if (n_accept >= 0 && t >= kMinWindow && conf != nullptr && k > 0) {
            const int checked = std::min({n_accept + 1, t - 1, k});
            for (int i = 0; i < checked; ++i) {
                const std::size_t b = static_cast<std::size_t>(bin_of(conf[i]));
                const float ok      = (i < n_accept) ? 1.0f : 0.0f;
                c_ok_[b]            = c_ok_[b] * kChanceDecay + ok;
                c_n_[b]             = c_n_[b] * kChanceDecay + 1.0f;
            }
        }

        if (t >= kMinWindow && t <= kMaxWindow && std::isfinite(elapsed_ms) && elapsed_ms > 0.0) {
            const std::size_t w    = static_cast<std::size_t>(t);
            const double clamped   = (has_[w] >= kProbes && cost_[w] > 0.0)
                                         ? std::clamp(elapsed_ms, 0.25 * cost_[w], 3.0 * cost_[w])
                                         : elapsed_ms;
            if (has_[w] < kProbes) {
                const double alpha = 1.0 / static_cast<double>(has_[w] + 1);
                cost_[w]           = has_[w] == 0 ? clamped : (cost_[w] + alpha * (clamped - cost_[w]));
            } else {
                cost_[w] += kCostAlpha * (clamped - cost_[w]);
            }
            ++has_[w];
            last_seen_[w] = rounds_;

            const double s_sample = clamped / kShape[w];
            scale_ = scale_ <= 0.0 ? s_sample : (scale_ + kScaleAlpha * (s_sample - scale_));
        }
    }

private:
    [[nodiscard]] double interpolated_prior(int window) const noexcept {
        const double fallback =
            kShape[static_cast<std::size_t>(window)] * (scale_ > 0.0 ? scale_ : kBasePriorMs);
        int lo    = 0;
        int hi    = 0;
        int below = 0;
        for (int u = kMinWindow; u <= kMaxWindow; ++u) {
            const std::size_t idx = static_cast<std::size_t>(u);
            if (u == window || has_[idx] <= 0 || cost_[idx] <= 0.0) { continue; }
            if (u < window) {
                below = lo;
                lo    = u;
            } else if (hi == 0) {
                hi = u;
            }
        }
        if (lo > 0 && hi > 0) {
            const double c_lo = cost_[static_cast<std::size_t>(lo)];
            const double c_hi = cost_[static_cast<std::size_t>(hi)];
            return std::max(0.5, c_lo + (c_hi - c_lo) * static_cast<double>(window - lo) /
                                            static_cast<double>(hi - lo));
        }
        if (lo > 0 && below > 0) {
            const double c_lo    = cost_[static_cast<std::size_t>(lo)];
            const double c_below = cost_[static_cast<std::size_t>(below)];
            const double slope   = std::max(0.0, (c_lo - c_below) / static_cast<double>(lo - below));
            return std::max(0.5, c_lo + slope * static_cast<double>(window - lo));
        }
        return fallback;
    }

    // Match basalt src/spec/draft_policy.cpp upper edges (sharp resolution near 1.0).
    static constexpr std::array<float, kChanceBins - 1> kChanceEdge = {
        0.30f, 0.50f, 0.70f, 0.80f, 0.90f, 0.95f, 0.98f, 0.995f,
    };
    // Prior shape relative to t == 2 matching measured RTX 5090 TMA window_gemm verify curve:
    // T=2..8 share NT=1 (~13.8-14.2 ms), T=9..16 use NT=2 (~14.5-15.2 ms, only ~1.06-1.12x).
    static constexpr std::array<double, kMaxWindow + 1> kShape = {
        0.0,  1.0,  1.0,  1.005, 1.01, 1.015, 1.02, 1.025, 1.03,
        1.07, 1.08, 1.09, 1.10,  1.11, 1.12,  1.13, 1.15,
    };

    std::array<float, kChanceBins> c_ok_{};
    std::array<float, kChanceBins> c_n_{};
    std::array<double, kMaxWindow + 1> cost_{};
    std::array<int, kMaxWindow + 1> has_{};
    std::array<std::uint64_t, kMaxWindow + 1> last_seen_{};
    double scale_          = 0.0;
    std::uint64_t rounds_  = 0;
    int probe_cooldown_    = 0;
    mutable bool pending_probe_ = false;
};


/// Unified online utility router for single-stream (B=1) speculative execution mode.
/// Compares SoloCond vs PackedTree Mode A (M=8/16/24/32) vs PackedTree Sequoia (M=16/24/32) using
/// live per-round accepted tokens/round divided by GPU latency, eliminating hardcoded context
/// cutoffs and process-level mode switches.
enum class SoloRouteArm : std::uint8_t {
    SoloCond      = 0,
    TreeModeA     = 1, // PackedTree Mode A, M=16
    TreeSequoia   = 2, // PackedTree Sequoia, M=16
    TreeModeA8    = 3, // PackedTree Mode A, M=8 (long-ctx fallback)
    TreeModeA32   = 4, // PackedTree Mode A, M=32 (promoted for high-TPR sequences)
    TreeSequoia32 = 5, // PackedTree Sequoia, M=24 (default) or M=32 override
    TreeModeA24   = 6, // PackedTree Mode A, M=24 (default high-T solo arm)
};

class SoloRoutePolicy {
public:
    static constexpr std::size_t kArms              = 7;
    static constexpr std::size_t kSamplingClasses   = 3; // 0=greedy, 1=low-T, 2=high-T
    static constexpr std::size_t kCtxBands          = 9;
    static constexpr std::uint32_t kMinWarmSamples  = 3;
    static constexpr std::uint32_t kMinDwellRounds  = 8;
    static constexpr std::uint32_t kReprobeInterval = 96;
    static constexpr std::uint32_t kTimingRefresh   = 32;
    static constexpr double kSwitchMargin           = 1.04;
    static constexpr std::uint32_t kSwitchStreak    = 2;
    static constexpr double kEmaAlphaInit           = 0.30;
    static constexpr double kEmaAlphaSteady         = 0.18;

    static constexpr std::array<SoloRouteArm, kArms> kAllArms{
        SoloRouteArm::SoloCond,
        SoloRouteArm::TreeModeA8,
        SoloRouteArm::TreeModeA,
        SoloRouteArm::TreeModeA32,
        SoloRouteArm::TreeSequoia,
        SoloRouteArm::TreeSequoia32,
        SoloRouteArm::TreeModeA24,
    };

    static constexpr std::size_t ctx_band(std::uint32_t frontier) noexcept {
        if (frontier < 2048U) { return 0; }
        if (frontier < 8192U) { return 1; }
        if (frontier < 16384U) { return 2; }
        if (frontier < 32768U) { return 3; }
        if (frontier < 49152U) { return 4; }
        if (frontier < 65536U) { return 5; }
        if (frontier < 98304U) { return 6; }
        if (frontier < 131072U) { return 7; }
        return 8;
    }

    static constexpr std::size_t sampling_class(float temperature, std::int32_t top_k) noexcept {
        if (temperature <= 0.0F || top_k == 1) { return 0; }
        return (temperature < 0.85F) ? 1 : 2;
    }

    static constexpr std::uint32_t arm_bit(SoloRouteArm a) noexcept {
        return 1U << static_cast<std::uint32_t>(a);
    }

    struct ArmStat {
        double tpr_ema          = 0.0;
        double ms_ema           = 0.0;
        std::uint32_t samples   = 0;
        std::uint32_t tpr_obs   = 0;
        std::uint64_t last_seen = 0;
    };

    void clear_sequence() noexcept {
        for (auto& s : seq_stats_) { s = ArmStat{}; }
        dwell_            = 0;
        switch_streak_    = 0;
        probing_          = false;
        probe_rounds_     = 0;
        last_probe_round_ = 0;
        initialized_      = false;
    }

    void reset_sequence(std::size_t band, std::size_t sclass, SoloRouteArm initial) noexcept {
        for (auto& s : seq_stats_) { s = ArmStat{}; }
        cur_band_         = band;
        cur_sclass_       = sclass;
        active_arm_       = initial;
        dwell_            = 0;
        switch_streak_    = 0;
        probing_          = false;
        probe_rounds_     = 0;
        last_probe_round_ = 0;
        initialized_      = true;
    }

    void observe(std::size_t band, std::size_t sclass, SoloRouteArm arm, std::int32_t accepted,
                 double elapsed_ms, bool timing_valid) noexcept {
        if (band >= kCtxBands || sclass >= kSamplingClasses || accepted < 0) { return; }
        const std::size_t ai = static_cast<std::size_t>(arm);
        if (ai >= kArms) { return; }
        const double tpr = static_cast<double>(accepted) + 1.0;
        ++round_;

        auto update_tpr = [&](ArmStat& st) noexcept {
            const double alpha = (st.tpr_obs < 6U) ? kEmaAlphaInit : kEmaAlphaSteady;
            st.tpr_ema = (st.tpr_obs == 0U) ? tpr : (alpha * tpr + (1.0 - alpha) * st.tpr_ema);
            ++st.tpr_obs;
            st.last_seen = round_;
        };
        // Compute warm peer-arm baseline in this (band, sclass) so a one-time WDDM2 preemption /
        // first-replay spike (e.g. 45-450ms when peer warm arms are ~13ms) cannot poison a new
        // arm's sample 0/1 EMA and falsely mark it band_proven_slower.
        double peer_ms = 0.0;
        for (std::size_t k = 0; k < kArms; ++k) {
            if (k == ai) { continue; }
            const auto& ps = band_stats_[band][sclass][k];
            if (ps.samples >= 2U && ps.ms_ema > 0.0) {
                peer_ms = (peer_ms <= 0.0) ? ps.ms_ema : std::min(peer_ms, ps.ms_ema);
            }
        }
        auto update_ms = [&](ArmStat& st) noexcept {
            if (!timing_valid || !(elapsed_ms > 0.0) || !(elapsed_ms < 5000.0)) { return; }
            double ms_c = elapsed_ms;
            if (st.samples == 0U) {
                if (peer_ms > 0.0 && ms_c > 3.0 * peer_ms) { ms_c = 3.0 * peer_ms; }
            } else if (st.samples == 1U && st.ms_ema > 0.0) {
                if (elapsed_ms < 0.65 * st.ms_ema) {
                    // Sample 0 was a cold/JIT spike; snap EMA to the true warm sample 1.
                    st.ms_ema = elapsed_ms;
                    ++st.samples;
                    return;
                }
                if (elapsed_ms > 4.0 * st.ms_ema) { return; }
                if (elapsed_ms > 2.0 * st.ms_ema) { ms_c = 1.5 * st.ms_ema; }
            } else if (st.samples >= 2U && st.ms_ema > 0.0) {
                if (elapsed_ms > 4.0 * st.ms_ema) { return; }
                ms_c = std::clamp(elapsed_ms, 0.35 * st.ms_ema, 2.5 * st.ms_ema);
            }
            const double alpha = (st.samples < 6U) ? kEmaAlphaInit : kEmaAlphaSteady;
            st.ms_ema = (st.samples == 0U) ? ms_c : (alpha * ms_c + (1.0 - alpha) * st.ms_ema);
            ++st.samples;
        };

        update_tpr(band_stats_[band][sclass][ai]);
        update_ms(band_stats_[band][sclass][ai]);
        if (initialized_ && band == cur_band_ && sclass == cur_sclass_) {
            update_tpr(seq_stats_[ai]);
            update_ms(seq_stats_[ai]);
            ++dwell_;
            if (probing_) {
                ++probe_rounds_;
                if (seq_stats_[ai].samples >= kMinWarmSamples || probe_rounds_ >= 6U) {
                    probing_          = false;
                    probe_rounds_     = 0;
                    // Allow immediate utility comparison to revert an uncompetitive probe in kSwitchStreak rounds.
                    dwell_            = kMinDwellRounds;
                    last_probe_round_ = round_;
                }
            }
        }
    }

    // Only emit GPU ev_round_start/end + ElapsedTime when warming/probing or periodic refresh
    // (avoids 3 WDDM2 driver calls per steady-state round on WSL2).
    [[nodiscard]] bool needs_timing(std::size_t band, std::size_t sclass, SoloRouteArm arm,
                                    bool is_tree, bool suppress_periodic = false) const noexcept {
        (void)is_tree;
        if (band >= kCtxBands || sclass >= kSamplingClasses) { return false; }
        const std::size_t ai = static_cast<std::size_t>(arm);
        if (ai >= kArms) { return false; }
        if (probing_) { return true; }
        if (!initialized_ || band != cur_band_ || sclass != cur_sclass_) { return true; }
        if (band_stats_[band][sclass][ai].samples < kMinWarmSamples) { return true; }
        if (suppress_periodic) { return false; }
        return ((round_ % kTimingRefresh) == 0ULL);
    }

    [[nodiscard]] SoloRouteArm select(std::size_t band, std::size_t sclass,
                                      std::uint32_t eligible_mask, bool can_probe_unwarm,
                                      bool is_dense_global_kv, std::uint32_t frontier_u) noexcept {
        if (eligible_mask == 0U) { return SoloRouteArm::SoloCond; }
        auto pick_default = [&]() noexcept -> SoloRouteArm {
            if (is_dense_global_kv && frontier_u >= 49152U) {
                for (SoloRouteArm a : {SoloRouteArm::TreeModeA8, SoloRouteArm::TreeModeA,
                                       SoloRouteArm::TreeModeA24, SoloRouteArm::TreeModeA32,
                                       SoloRouteArm::SoloCond, SoloRouteArm::TreeSequoia,
                                       SoloRouteArm::TreeSequoia32}) {
                    if ((eligible_mask & arm_bit(a)) != 0U) { return a; }
                }
            }
            if (sclass == 2U && frontier_u < 49152U) {
                for (SoloRouteArm a : {SoloRouteArm::TreeModeA, SoloRouteArm::TreeModeA24,
                                       SoloRouteArm::TreeModeA32, SoloRouteArm::TreeSequoia32,
                                       SoloRouteArm::TreeSequoia, SoloRouteArm::TreeModeA8,
                                       SoloRouteArm::SoloCond}) {
                    if ((eligible_mask & arm_bit(a)) != 0U) { return a; }
                }
            }
            for (SoloRouteArm a : {SoloRouteArm::TreeModeA, SoloRouteArm::TreeModeA24,
                                   SoloRouteArm::TreeModeA32, SoloRouteArm::TreeModeA8,
                                   SoloRouteArm::SoloCond, SoloRouteArm::TreeSequoia,
                                   SoloRouteArm::TreeSequoia32}) {
                if ((eligible_mask & arm_bit(a)) != 0U) { return a; }
            }
            return SoloRouteArm::SoloCond;
        };

        if (!initialized_ || band != cur_band_ || sclass != cur_sclass_) {
            SoloRouteArm keep    = pick_default();
            const std::size_t ki = static_cast<std::size_t>(keep);
            const auto& kb       = band_stats_[band][sclass][ki];
            const double base_u =
                (kb.samples >= kMinWarmSamples && kb.tpr_ema > 0.0 && kb.ms_ema > 0.0)
                    ? (kb.tpr_ema / kb.ms_ema)
                    : -1.0;
            if (base_u > 0.0) {
                double best_u = base_u;
                for (SoloRouteArm cand : kAllArms) {
                    if (cand == keep || cand == SoloRouteArm::TreeModeA24 ||
                        cand == SoloRouteArm::TreeModeA32 ||
                        (eligible_mask & arm_bit(cand)) == 0U) {
                        continue;
                    }
                    const auto& cb = band_stats_[band][sclass][static_cast<std::size_t>(cand)];
                    if (cb.samples >= kMinWarmSamples && cb.tpr_ema > 0.0 && cb.ms_ema > 0.0) {
                        const double cu = cb.tpr_ema / cb.ms_ema;
                        if (cu > best_u * kSwitchMargin) {
                            best_u = cu;
                            keep   = cand;
                        }
                    }
                }
            }
            reset_sequence(band, sclass, keep);
            return active_arm_;
        }

        if ((eligible_mask & arm_bit(active_arm_)) == 0U) {
            active_arm_    = pick_default();
            dwell_         = 0;
            switch_streak_ = 0;
            probing_       = false;
            probe_rounds_  = 0;
            return active_arm_;
        }

        if (probing_) { return active_arm_; }
        const bool multi = (eligible_mask & (eligible_mask - 1U)) != 0U;
        if (!multi) { return active_arm_; }

        auto eff_util = [&](SoloRouteArm a) noexcept -> double {
            const std::size_t ai = static_cast<std::size_t>(a);
            const auto& ss       = seq_stats_[ai];
            const auto& bs       = band_stats_[band][sclass][ai];
            const double tpr     = (ss.tpr_obs >= 2U) ? ss.tpr_ema : bs.tpr_ema;
            const double ms      = (ss.samples >= 2U) ? ss.ms_ema : bs.ms_ema;
            if (tpr > 0.0 && ms > 0.0) { return tpr / ms; }
            return -1.0;
        };

        const bool probe_cooldown_ok =
            (last_probe_round_ == 0ULL) || ((round_ - last_probe_round_) >= kMinDwellRounds);

        // At >=48K dense global-KV, prose stays on M=8 (tpr ~2.2-2.6), while code/structured
        // streams (tpr >= 2.75) can gain substantially from M=16. Probe M=16 early per sequence.
        if (active_arm_ == SoloRouteArm::TreeModeA8 && dwell_ >= kMinDwellRounds &&
            probe_cooldown_ok && can_probe_unwarm &&
            (eligible_mask & arm_bit(SoloRouteArm::TreeModeA)) != 0U) {
            const auto& a8s  = seq_stats_[static_cast<std::size_t>(SoloRouteArm::TreeModeA8)];
            const auto& a16s = seq_stats_[static_cast<std::size_t>(SoloRouteArm::TreeModeA)];
            if (a8s.tpr_obs >= 4U && a8s.tpr_ema >= 2.75 && a16s.samples < kMinWarmSamples) {
                active_arm_    = SoloRouteArm::TreeModeA;
                probing_       = true;
                probe_rounds_  = 0;
                dwell_         = 0;
                switch_streak_ = 0;
                return active_arm_;
            }
        }
        // Keep free prose pinned on M=16 (~13.85ms/r) with zero M=16/24/32 thrash; promote to
        // M=24 (tpr>=4.2) and M=32 (sclass==2, tpr>=4.8) only on high-acceptance turns (vision
        // grounding, tool/JSON, structured code).
        if (active_arm_ == SoloRouteArm::TreeModeA && frontier_u < 49152U && dwell_ >= 8U &&
            probe_cooldown_ok && can_probe_unwarm &&
            (eligible_mask & arm_bit(SoloRouteArm::TreeModeA24)) != 0U) {
            const auto& cur_s = seq_stats_[static_cast<std::size_t>(active_arm_)];
            const auto& a24_s = seq_stats_[static_cast<std::size_t>(SoloRouteArm::TreeModeA24)];
            if (cur_s.tpr_obs >= 6U && cur_s.tpr_ema >= 4.2 && a24_s.samples < kMinWarmSamples) {
                active_arm_    = SoloRouteArm::TreeModeA24;
                probing_       = true;
                probe_rounds_  = 0;
                dwell_         = 0;
                switch_streak_ = 0;
                return active_arm_;
            }
        }
        if ((active_arm_ == SoloRouteArm::TreeModeA24 || active_arm_ == SoloRouteArm::TreeModeA) &&
            sclass == 2U && frontier_u < 49152U && dwell_ >= 8U &&
            probe_cooldown_ok && can_probe_unwarm &&
            (eligible_mask & arm_bit(SoloRouteArm::TreeModeA32)) != 0U) {
            const auto& cur_s = seq_stats_[static_cast<std::size_t>(active_arm_)];
            const auto& a32_s = seq_stats_[static_cast<std::size_t>(SoloRouteArm::TreeModeA32)];
            if (cur_s.tpr_obs >= 6U && cur_s.tpr_ema >= 4.8 && a32_s.samples < kMinWarmSamples) {
                active_arm_    = SoloRouteArm::TreeModeA32;
                probing_       = true;
                probe_rounds_  = 0;
                dwell_         = 0;
                switch_streak_ = 0;
                return active_arm_;
            }
        }
        if (dwell_ >= kMinDwellRounds) {
            if (probe_cooldown_ok && can_probe_unwarm) {
                const bool high_t_chat = (sclass == 2U && frontier_u < 49152U);
                const std::array<SoloRouteArm, kArms> probe_order =
                    high_t_chat
                        ? std::array<SoloRouteArm, kArms>{
                              SoloRouteArm::TreeModeA, SoloRouteArm::TreeModeA24,
                              SoloRouteArm::TreeModeA32, SoloRouteArm::TreeSequoia32,
                              SoloRouteArm::TreeSequoia, SoloRouteArm::TreeModeA8,
                              SoloRouteArm::SoloCond}
                        : std::array<SoloRouteArm, kArms>{
                              SoloRouteArm::TreeModeA, SoloRouteArm::TreeModeA24,
                              SoloRouteArm::TreeModeA32, SoloRouteArm::TreeModeA8,
                              SoloRouteArm::SoloCond, SoloRouteArm::TreeSequoia,
                              SoloRouteArm::TreeSequoia32};
                const auto& a16s = seq_stats_[static_cast<std::size_t>(SoloRouteArm::TreeModeA)];
                const auto& cur_s = seq_stats_[static_cast<std::size_t>(active_arm_)];
                for (SoloRouteArm cand : probe_order) {
                    if (cand == active_arm_ || (eligible_mask & arm_bit(cand)) == 0U) { continue; }
                    if (cand == SoloRouteArm::TreeModeA24 &&
                        !(frontier_u < 49152U && cur_s.tpr_obs >= 6U && cur_s.tpr_ema >= 4.2)) {
                        continue;
                    }
                    if (cand == SoloRouteArm::TreeModeA32 &&
                        !(sclass == 2U && frontier_u < 49152U &&
                          cur_s.tpr_obs >= 6U && cur_s.tpr_ema >= 4.8)) {
                        continue;
                    }
                    const std::size_t ci = static_cast<std::size_t>(cand);
                    const auto& cb = band_stats_[band][sclass][ci];
                    const auto& ab = band_stats_[band][sclass][static_cast<std::size_t>(active_arm_)];
                    const bool band_proven_slower =
                        (cb.samples >= kMinWarmSamples && ab.samples >= kMinWarmSamples &&
                         cb.ms_ema > 0.0 && ab.ms_ema > 0.0 &&
                         (cb.tpr_ema / cb.ms_ema) < (ab.tpr_ema / ab.ms_ema) * 0.98);
                    const bool stale =
                        (seq_stats_[ci].last_seen > 0ULL) && !band_proven_slower &&
                        (round_ > seq_stats_[ci].last_seen) &&
                        (round_ - seq_stats_[ci].last_seen >= kReprobeInterval);
                    const bool cold = (seq_stats_[ci].samples < kMinWarmSamples) && !band_proven_slower;
                    const bool any_mode_a_eligible =
                        (eligible_mask & (arm_bit(SoloRouteArm::TreeModeA) |
                                          arm_bit(SoloRouteArm::TreeModeA8) |
                                          arm_bit(SoloRouteArm::TreeModeA24) |
                                          arm_bit(SoloRouteArm::TreeModeA32))) != 0U;
                    if ((cand == SoloRouteArm::TreeSequoia ||
                         cand == SoloRouteArm::TreeSequoia32) &&
                        sclass < 2U && band_stats_[band][sclass][ci].samples == 0U) {
                        continue;
                    }
                    if (is_dense_global_kv && cand == SoloRouteArm::SoloCond && any_mode_a_eligible) {
                        continue;
                    }
                    if (is_dense_global_kv && frontier_u >= 49152U &&
                        cand == SoloRouteArm::TreeModeA &&
                        band_stats_[band][sclass][ci].samples == 0U &&
                        (eligible_mask & arm_bit(SoloRouteArm::TreeModeA8)) != 0U) {
                        const auto& a8s =
                            seq_stats_[static_cast<std::size_t>(SoloRouteArm::TreeModeA8)];
                        if (a8s.tpr_obs < 4U || a8s.tpr_ema < 2.75) { continue; }
                    }
                    if (is_dense_global_kv && frontier_u >= 49152U &&
                        (cand == SoloRouteArm::TreeModeA32 ||
                         cand == SoloRouteArm::TreeSequoia32) &&
                        band_stats_[band][sclass][ci].samples == 0U &&
                        (a16s.samples < kMinWarmSamples || a16s.tpr_ema < 4.0)) {
                        continue;
                    }
                    if (cold || stale) {
                        active_arm_    = cand;
                        probing_       = true;
                        probe_rounds_  = 0;
                        dwell_         = 0;
                        switch_streak_ = 0;
                        return active_arm_;
                    }
                }
            }

            const double inc_u = eff_util(active_arm_);
            SoloRouteArm best  = active_arm_;
            double best_u      = inc_u;
            for (SoloRouteArm cand : kAllArms) {
                if (cand == active_arm_ || (eligible_mask & arm_bit(cand)) == 0U) { continue; }
                const std::size_t ci = static_cast<std::size_t>(cand);
                if (seq_stats_[ci].samples < kMinWarmSamples) { continue; }
                const double cu = eff_util(cand);
                if (cu > best_u) {
                    best_u = cu;
                    best   = cand;
                }
            }
            if (best != active_arm_ && inc_u > 0.0 && best_u > inc_u * kSwitchMargin) {
                ++switch_streak_;
                if (switch_streak_ >= kSwitchStreak) {
                    active_arm_    = best;
                    dwell_         = 0;
                    switch_streak_ = 0;
                }
            } else {
                switch_streak_ = 0;
            }
        }
        return active_arm_;
    }

private:
    std::array<std::array<std::array<ArmStat, kArms>, kSamplingClasses>, kCtxBands> band_stats_{};
    std::array<ArmStat, kArms> seq_stats_{};
    std::size_t cur_band_           = 0;
    std::size_t cur_sclass_         = 0;
    SoloRouteArm active_arm_        = SoloRouteArm::TreeModeA;
    std::uint32_t dwell_            = 0;
    std::uint32_t switch_streak_    = 0;
    bool probing_                   = false;
    std::uint32_t probe_rounds_     = 0;
    std::uint64_t last_probe_round_ = 0;
    bool initialized_               = false;
    std::uint64_t round_            = 0;
};

} // namespace sinfer::family
