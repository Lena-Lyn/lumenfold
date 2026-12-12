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
        for (auto width : {1U, 3U, 7U, 15U}) {
            if (width < maximum) { windows.push_back(width); }
        }
    }
    windows.push_back(maximum);
    return windows;
}

// Bounded online calibration. Each exact batch size and context band learns its own
// elapsed time per committed token. For non-DSpark GPU DFlash, single-stream and 2-way
// decode stay memory-bandwidth-bound so maximum draft width always dominates (locked
// with zero probe overhead); concurrent batches (B >= 3) adapt across >= 3 windows
// (e.g. {3, 7}) without dragging throughput down on k=0/1 probes. Overflow above
// --spec-max-lanes still routes to k=0 in the runtime scheduler.
class AdaptiveDFlash {
    struct Arm {
        double seconds = 0, tokens = 0;
        std::uint64_t samples = 0, last = 0;
        double cost() const { return seconds / tokens; }
    };

    struct History {
        std::array<Arm, 16> arms{};
        std::uint64_t rounds    = 0;
        std::uint64_t decisions = 0;
        std::uint32_t incumbent = 3;
    };

    bool dspark_ = false;
    std::uint32_t maximum_ = 1;
    std::vector<std::uint32_t> windows_;
    std::vector<std::uint32_t> concurrent_windows_;
    std::array<std::array<History, 5>, kMaximumBatchColumns> histories_{};

    History& history(std::uint32_t batch, std::uint32_t context) {
        if (batch == 0 || batch > histories_.size()) {
            throw std::invalid_argument("adaptive DFlash batch size is out of bounds");
        }
        const auto band = context < 512     ? 0
                          : context < 2048  ? 1
                          : context < 8192  ? 2
                          : context < 32768 ? 3
                                            : 4;
        return histories_[batch - 1][band];
    }
public:
    explicit AdaptiveDFlash(std::uint32_t maximum, bool dspark = false)
        : dspark_(dspark), maximum_(maximum), windows_(dflash_draft_windows(maximum, true, dspark)) {
        if (maximum == 0 || maximum > 15) {
            throw std::invalid_argument("adaptive DFlash maximum must be in [1,15]");
        }
        if (dspark_) {
            concurrent_windows_ = windows_;
        } else {
            const auto floor_width = std::min(3U, maximum);
            for (auto width : windows_) {
                if (width >= floor_width) { concurrent_windows_.push_back(width); }
            }
            if (concurrent_windows_.empty()) { concurrent_windows_.push_back(maximum); }
        }
        for (std::size_t b = 0; b < histories_.size(); ++b) {
            const auto initial = b < 32 ? maximum : std::min(3U, maximum);
            for (auto& h : histories_[b]) { h.incumbent = initial; }
        }
    }

    std::uint32_t choose(std::uint32_t batch, std::uint32_t context) {
        auto& h = history(batch, context);
        ++h.decisions;
        if (!dspark_ && batch <= 2) { return maximum_; }
        const auto& candidates = dspark_ ? windows_ : concurrent_windows_;
        const std::uint64_t min_samples   = dspark_ ? 2 : 4;
        const std::uint64_t reprobe_every = dspark_ ? 32 : 48;
        const double switch_ratio         = dspark_ ? 0.9 : 0.97;
        if (h.arms[h.incumbent].samples < min_samples) { return h.incumbent; }
        for (auto width : candidates) {
            if (h.arms[width].samples < min_samples) { return width; }
        }
        auto best = h.incumbent;
        for (auto width : candidates) {
            if (h.arms[width].cost() < h.arms[best].cost()) { best = width; }
        }
        if (h.arms[best].cost() < h.arms[h.incumbent].cost() * switch_ratio) { h.incumbent = best; }
        if (h.decisions % reprobe_every == 0) {
            return *std::min_element(candidates.begin(), candidates.end(), [&](auto a, auto b) {
                return h.arms[a].last < h.arms[b].last;
            });
        }
        return h.incumbent;
    }

    void observe(std::uint32_t batch, std::uint32_t context, std::uint32_t drafts, double seconds,
                 std::uint32_t committed) {
        if (!std::isfinite(seconds) || seconds <= 0 || committed == 0) { return; }
        if (std::find(windows_.begin(), windows_.end(), drafts) == windows_.end()) {
            throw std::invalid_argument("unconfigured adaptive DFlash window");
        }
        auto& h           = history(batch, context);
        auto& arm         = h.arms[drafts];
        // Ratio of accumulated time and tokens measures throughput. Averaging
        // time/token ratios instead penalizes windows with variable acceptance.
        arm.seconds = arm.samples == 0 ? seconds : 0.25 * seconds + 0.75 * arm.seconds;
        arm.tokens = arm.samples == 0 ? committed : 0.25 * committed + 0.75 * arm.tokens;
        ++arm.samples;
        arm.last = ++h.rounds;
    }
};

} // namespace sinfer::family
