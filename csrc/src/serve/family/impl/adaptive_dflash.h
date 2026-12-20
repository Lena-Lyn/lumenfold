#pragma once

#include "core/limits.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace sinfer::family {

/// The draft windows the runtime captures and chooses from. `dspark` (a DSpark target, family/impl/runtime/
/// dspark_round.h): {0, 1, 2, 3, max} -- the arms its acceptance by content kind asks for (a CPU k-policy study);
/// every other drafter keeps {0, 1, 3, 7, 15, max}.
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

// Bounded online calibration over coarse batch buckets and context bands.
// Each bucket learns per-lane EMA (seconds / committed_token) across the full
// draft window set {0, 1, 2, 3, 7, 15, max} with monotonic cross-bucket warm-start
// and adjacent-only neighbor probing so dense and MoE targets converge naturally
// from measured GPU timings without hardcoded model-name cutoffs. For non-DSpark
// GPU DFlash, B == 1 stays at `maximum` so SoloDraftPolicy adapts k_eff per round
// (including full block on structured text and shorter k_eff at T=1.0), while
// B >= 2 adapts across all windows including k=0 plain decode.
class AdaptiveDFlash {
    static constexpr std::size_t kBatchBuckets = 11;
    static constexpr std::size_t kContextBands = 4;
    static constexpr std::uint64_t kBaseReprobe = 32;
    static constexpr std::uint64_t kMaxReprobe  = 64;
    static constexpr std::uint64_t kShiftCooldown = 8;

    struct Arm {
        double seconds              = 0.0;
        double tokens               = 0.0;
        double slow_seconds         = 0.0;
        double slow_tokens          = 0.0;
        std::uint64_t samples       = 0;
        std::uint64_t last          = 0;
        std::uint64_t next_reprobe  = 0;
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
        std::array<Arm, 16> arms{};
        std::uint64_t rounds             = 0;
        std::uint64_t decisions          = 0;
        std::uint64_t next_shift_reprobe = 0;
        std::uint32_t incumbent          = 3;
        std::uint32_t shift_streak       = 0;
        bool initialized                 = false;
        bool shift_reprobe               = false;
    };

    bool dspark_ = false;
    std::uint32_t maximum_ = 1;
    std::vector<std::uint32_t> windows_;
    std::array<std::array<History, kContextBands>, kBatchBuckets> histories_{};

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
        return 3;
    }

    History& history(std::uint32_t batch, std::uint32_t context) {
        if (batch == 0 || batch > static_cast<std::uint32_t>(kMaximumBatchColumns)) {
            throw std::invalid_argument("adaptive DFlash batch size is out of bounds");
        }
        return histories_[batch_bucket(batch)][context_band(context)];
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

public:
    explicit AdaptiveDFlash(std::uint32_t maximum, bool dspark = false)
        : dspark_(dspark), maximum_(maximum), windows_(dflash_draft_windows(maximum, true, dspark)) {
        if (maximum == 0 || maximum > 15) {
            throw std::invalid_argument("adaptive DFlash maximum must be in [1,15]");
        }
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

    std::uint32_t choose(std::uint32_t batch, std::uint32_t context) {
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

        if (batch == 1U) { return maximum_; }

        const std::uint64_t kMinSamples = bucket <= 3 ? 4ULL : 2ULL;
        constexpr double kSwitchRatio   = 0.97;
        if (h.arms[h.incumbent].samples < kMinSamples) { return h.incumbent; }

        std::size_t inc_idx = window_index(h.incumbent);
        std::array<std::uint32_t, 2> neighbors{};
        std::size_t n_neighbors = 0;
        const bool down_first   = bucket >= 5; // B >= 13 sheds excess width downward first.
        if (down_first) {
            if (inc_idx > 0) { neighbors[n_neighbors++] = windows_[inc_idx - 1]; }
            if (inc_idx + 1 < windows_.size()) { neighbors[n_neighbors++] = windows_[inc_idx + 1]; }
        } else {
            if (inc_idx + 1 < windows_.size()) { neighbors[n_neighbors++] = windows_[inc_idx + 1]; }
            if (inc_idx > 0) { neighbors[n_neighbors++] = windows_[inc_idx - 1]; }
        }

        // First settle immediate adjacent arms; if the preferred neighbor already beats the
        // incumbent clearly, pivot immediately instead of sampling the opposite side first.
        for (std::size_t i = 0; i < n_neighbors; ++i) {
            const std::uint32_t w = neighbors[i];
            if (h.arms[w].samples < kMinSamples) {
                h.arms[w].next_reprobe = h.decisions + kBaseReprobe;
                return w;
            }
            if (i == 0 && h.arms[w].cost() < h.arms[h.incumbent].cost() * kSwitchRatio) {
                break;
            }
        }

        auto best = h.incumbent;
        for (auto width : windows_) {
            if (h.arms[width].samples >= kMinSamples &&
                h.arms[width].cost() < h.arms[best].cost()) {
                best = width;
            }
        }
        if (best != h.incumbent &&
            h.arms[best].cost() < h.arms[h.incumbent].cost() * kSwitchRatio) {
            h.incumbent     = best;
            h.shift_reprobe = false;
            inc_idx         = window_index(h.incumbent);
            reset_neighbor_cooldowns(h, inc_idx);
            n_neighbors = 0;
            if (down_first) {
                if (inc_idx > 0) { neighbors[n_neighbors++] = windows_[inc_idx - 1]; }
                if (inc_idx + 1 < windows_.size()) { neighbors[n_neighbors++] = windows_[inc_idx + 1]; }
            } else {
                if (inc_idx + 1 < windows_.size()) { neighbors[n_neighbors++] = windows_[inc_idx + 1]; }
                if (inc_idx > 0) { neighbors[n_neighbors++] = windows_[inc_idx - 1]; }
            }
            for (std::size_t i = 0; i < n_neighbors; ++i) {
                if (h.arms[neighbors[i]].samples < kMinSamples) {
                    h.arms[neighbors[i]].next_reprobe = h.decisions + kBaseReprobe;
                    return neighbors[i];
                }
            }
        }

        std::uint32_t probe = h.incumbent;
        std::uint64_t oldest = std::numeric_limits<std::uint64_t>::max();
        for (std::size_t i = 0; i < n_neighbors; ++i) {
            const std::uint32_t w = neighbors[i];
            const auto& arm       = h.arms[w];
            if ((h.shift_reprobe || h.decisions >= arm.next_reprobe) && arm.last < oldest) {
                oldest = arm.last;
                probe  = w;
            }
        }
        if (probe != h.incumbent) {
            h.shift_reprobe = false;
            auto& arm       = h.arms[probe];
            const std::uint64_t interval =
                std::min(kMaxReprobe, kBaseReprobe << std::min<std::uint32_t>(arm.reject_streak, 1U));
            arm.next_reprobe = h.decisions + interval;
            return probe;
        }
        return h.incumbent;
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

        // Normalize per lane so drift inside a batch bucket weights rounds evenly.
        double sec_per_lane = seconds / static_cast<double>(batch);
        const double tok_per_lane =
            static_cast<double>(committed) / static_cast<double>(batch);
        if (arm.samples >= 2 && arm.seconds > 0.0) {
            sec_per_lane = std::clamp(sec_per_lane, 0.35 * arm.seconds, 2.5 * arm.seconds);
        }
        const double alpha      = arm.samples < 6 ? 0.30 : 0.18;
        const double slow_alpha = arm.samples < 8 ? 0.20 : 0.05;
        // Ratio of accumulated time and tokens measures throughput. Averaging
        // time/token ratios instead penalizes windows with variable acceptance.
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
    // Prior shape relative to t == 2 matching measured RTX 5090 DFlash2 verify curve (#520).
    static constexpr std::array<double, kMaxWindow + 1> kShape = {
        0.0,  1.0,  1.0,  1.09, 1.18, 1.27, 1.35, 1.41, 1.47,
        1.53, 1.59, 1.65, 1.71, 1.77, 1.83, 1.89, 1.95,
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

} // namespace sinfer::family
