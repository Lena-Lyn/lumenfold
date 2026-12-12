#pragma once

// --kv-admission ondemand (DESIGN-kv-admission.md): the decisions the executor makes when a
// running sequence needs more KV pages than the pool has free. Kept free of the executor and the
// program so the order of growth and idle giveback can be tested on its own.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <span>
#include <vector>

namespace sinfer::runtime {

/// A request holding a lane, as the growth pass sees it.
struct KvGrowthLane {
    std::uint32_t lane = 0;
    /// Arrival rank (the request id): lower arrived earlier. Kept across a forced preemption, so a
    /// resumed request keeps its place ahead of every request that arrived after it.
    std::uint64_t order = 0;
    /// Admitted on demand and recomputable. Growth does not read this and does not preempt.
    /// LUMENFOLD_KV_FORCE_PREEMPT is the only preemption, and it reads the same fact on the
    /// request. A request admitted with its whole reservation never needs to grow.
    bool preemptable = false;
    /// Decode-ready: its next round may write past its entitlement.
    bool needs_growth = false;
};

struct KvGrowthHooks {
    /// Grows the lane's entitlement to cover its next round; false when the pool refused.
    std::function<bool(std::uint32_t lane)> grow;
    /// Gives back some idle KV (a retained prefix-cache lane, the shared prefixes); false when
    /// nothing idle is left.
    std::function<bool()> release_idle;
    /// Not called by `ensure_kv_growth`. A short pool keeps the lane. Preemption runs only from
    /// the LUMENFOLD_KV_FORCE_PREEMPT hook, which calls the executor directly. Tests install
    /// a callback here to prove growth leaves it unused.
    std::function<void(std::uint32_t lane)> preempt;
};

struct KvGrowthOutcome {
    /// Lanes preempted by this pass. `ensure_kv_growth` leaves this empty.
    std::vector<std::uint32_t> preempted;
    /// Decode-ready lanes left out of this round. The first is the oldest that still needed a
    /// page after idle KV was given back; the rest are later decode-ready lanes that were not
    /// grown. Every lane keeps the KV it already holds.
    std::vector<std::uint32_t> blocked;
};

/// The most one unit of work writes past a lane's frontier, in tokens: an ordinary burst of
/// `burst` rounds, a verify round's anchor and drafts (`draft_window + 1`), or a DSpark draft
/// block, whose K / V covers [frontier, frontier + draft_block) whatever k is (0 for any other
/// model); plus one. A lane's entitlement covers this before each round.
[[nodiscard]] constexpr std::uint32_t kv_round_reach(std::uint32_t burst, std::uint32_t draft_window,
                                                     std::uint32_t draft_block) noexcept {
    return std::max({burst, draft_window + 1U, draft_block}) + 1U;
}

/// Whether an engine admits on demand. Growing full-context DFlash reserves; DSpark (draft KV in the text pool)
/// or local-only DFlash (fixed cyclic draft window, no growing draft KV pool) may opt in with an explicit
/// --kv-admission ondemand. Without it this keeps the default rule.
[[nodiscard]] constexpr bool kv_engine_on_demand(bool on_demand_mode, bool pipeline_stage, bool dflash, bool dspark,
                                                 bool explicit_on_demand,
                                                 bool dflash_local_only = false) noexcept {
    return on_demand_mode && !pipeline_stage &&
           (!dflash || ((dspark || dflash_local_only) && explicit_on_demand));
}

/// Whether a DSpark engine verifies untruncated sampled rows by the coupled rule: LUMENFOLD_SPEC_COUPLED and
/// LUMENFOLD_SPEC_EXACT_SPLIT both on (unset, empty or a nonzero integer). The coupled verify is a split route, so the second
/// switch off leaves such rows on the one-hot rule even with the first on (review R8 minor 1).
[[nodiscard]] inline bool kv_dspark_verify_coupled(const char* coupled, const char* exact_split) noexcept {
    const auto on = [](const char* raw) { return raw == nullptr || raw[0] == '\0' || std::atoi(raw) != 0; };
    return on(coupled) && on(exact_split);
}

/// Whether a DSpark row's committed tokens are independent of its drafts, so a recompute after a preemption goes on with
/// the tokens it would have produced: a greedy row, or an untruncated sampled row under coupled verification with no
/// min_p floor (whose coupled draw can differ from ordinary decoding by 1 ulp, review R5 minor 2). A row with top_p < 1 or
/// top_k > 0 keeps the one-hot rejection rule: after a resume its continuation is drawn with other keys. Such rows keep
/// their whole reservation unless LUMENFOLD_KV_TRUNCATED_ONDEMAND=1 (a merge condition).
[[nodiscard]] constexpr bool kv_dspark_row_recomputes_exactly(float temperature, std::int32_t top_k, float top_p,
                                                              float min_p, bool coupled) noexcept {
    return temperature <= 0.0F || (coupled && top_k <= 0 && top_p >= 1.0F && min_p <= 0.0F);
}

/// Grows every lane that needs it, oldest first, and only far enough for the next decode burst.
/// When the pool refuses, idle KV is given back and the lane tries again. If a page is still
/// missing, growth stops. That lane and every later decode-ready lane stay blocked for this
/// round, and every lane keeps the KV it already holds. A newer lane does not take a page an
/// older running lane still needed. Nothing is preempted.
[[nodiscard]] inline KvGrowthOutcome ensure_kv_growth(std::vector<KvGrowthLane> lanes,
                                                      const KvGrowthHooks& hooks) {
    KvGrowthOutcome outcome;
    std::stable_sort(lanes.begin(), lanes.end(),
                     [](const KvGrowthLane& a, const KvGrowthLane& b) { return a.order < b.order; });
    for (std::size_t i = 0; i < lanes.size(); ++i) {
        if (!lanes[i].needs_growth) { continue; }
        while (!hooks.grow(lanes[i].lane)) {
            if (hooks.release_idle && hooks.release_idle()) { continue; }
            for (std::size_t j = i; j < lanes.size(); ++j) {
                if (lanes[j].needs_growth) { outcome.blocked.push_back(lanes[j].lane); }
            }
            return outcome;
        }
    }
    return outcome;
}

/// Where a preempted request goes back into the waiting queue: in arrival order, so it resumes
/// before every request that arrived after it -- the front, when admission is first come, first
/// served -- and after an older preempted request.
[[nodiscard]] inline std::size_t kv_requeue_position(std::span<const std::uint64_t> waiting_orders,
                                                     std::uint64_t order) noexcept {
    for (std::size_t i = 0; i < waiting_orders.size(); ++i) {
        if (waiting_orders[i] > order) { return i; }
    }
    return waiting_orders.size();
}

/// Index of the earliest waiter whose pages fit. `arrival` is the arrival rank
/// (lower arrived earlier). `fits` is nonzero when that waiter's pages fit in
/// what is free. A waiter that does not fit stays waiting: a later one may be
/// chosen only when every earlier one does not fit. An earlier waiter that fits
/// is never passed over for a later one, smaller or larger. Returns
/// `arrival.size()` when none fit. The executor walks in this order and admits
/// only that one; the rest keep waiting.
[[nodiscard]] inline std::size_t first_fitting_arrival(std::span<const std::uint64_t> arrival,
                                                       std::span<const std::uint8_t> fits) noexcept {
    std::size_t chosen = arrival.size();
    std::uint64_t best = 0;
    const std::size_t n = arrival.size() < fits.size() ? arrival.size() : fits.size();
    for (std::size_t i = 0; i < n; ++i) {
        if (fits[i] == 0) { continue; }
        if (chosen == arrival.size() || arrival[i] < best) {
            chosen = i;
            best   = arrival[i];
        }
    }
    return chosen;
}

/// LUMENFOLD_KV_FORCE_PREEMPT=N[xK] (tests): preempt every recomputable decoding request
/// once it has generated N tokens, then every N more, K times in all (default once).
struct KvForcedPreemption {
    std::uint32_t every = 0;
    std::uint32_t times = 1;

    [[nodiscard]] bool due(std::size_t generated, std::uint32_t preempted) const noexcept {
        return every != 0 && preempted < times &&
               generated >= static_cast<std::size_t>(every) * (preempted + 1U);
    }
};

[[nodiscard]] inline KvForcedPreemption parse_kv_forced_preemption(const char* raw) noexcept {
    KvForcedPreemption out;
    if (raw == nullptr || *raw == '\0') { return out; }
    char* end = nullptr;
    const unsigned long every = std::strtoul(raw, &end, 10);
    out.every = static_cast<std::uint32_t>(std::min<unsigned long>(every, 0xFFFFFFFFUL));
    if (end != nullptr && (*end == 'x' || *end == 'X')) {
        const unsigned long times = std::strtoul(end + 1, nullptr, 10);
        out.times = static_cast<std::uint32_t>(std::max<unsigned long>(1, std::min<unsigned long>(times, 1U << 20)));
    }
    return out;
}

/// Thread-local RAII cap on a single prefill/mixed chunk (used by `/v1/control/qos`
/// to bound background prefill chunk sizes while VIP lanes decode). Zero = unset.
class ScopedQosPrefillCap {
public:
    explicit ScopedQosPrefillCap(std::uint32_t cap) noexcept
        : previous_(tls_cap()) {
        tls_cap() = cap;
    }
    ~ScopedQosPrefillCap() { tls_cap() = previous_; }
    ScopedQosPrefillCap(const ScopedQosPrefillCap&)            = delete;
    ScopedQosPrefillCap& operator=(const ScopedQosPrefillCap&) = delete;

    [[nodiscard]] static std::uint32_t current() noexcept {
        return tls_cap();
    }

private:
    static std::uint32_t& tls_cap() noexcept {
        thread_local std::uint32_t value = 0;
        return value;
    }

    std::uint32_t previous_ = 0;
};

} // namespace sinfer::runtime
