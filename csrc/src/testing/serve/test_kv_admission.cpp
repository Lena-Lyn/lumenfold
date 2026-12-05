// --kv-admission ondemand (DESIGN-kv-admission.md): growth stops when the pool cannot cover
// every running lane, a preempted request's queue position (the force hook only), a scheduler
// simulation of many long prompts with no max_tokens, and the KV pool's entitlement accounting
// through growth and shared prefix pages. CPU only: the pool runs on host memory and is never
// bound to a block-table row, so nothing here reaches the device (run it with
// CUDA_VISIBLE_DEVICES= to be sure).

#ifndef KV_ADMISSION_POLICY_ONLY // (a host-only build of the policy checks, for development)
#include "core/paged_kv_cache.h"
#endif
#include "runtime/engine/kv_admission_policy.h"
#include "runtime/engine/pipeline_kv_share.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <initializer_list>
#include <iostream>
#include <map>
#include <memory>
#include <new>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, const std::string& message) {
    if (condition) { return; }
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
}

using sinfer::runtime::KvGrowthHooks;
using sinfer::runtime::KvGrowthLane;
using sinfer::runtime::KvGrowthOutcome;

/// A pool of pages and the lanes holding them, for the policy alone.
struct FakePool {
    std::uint32_t capacity = 0;
    std::uint32_t idle     = 0; // pages held by idle cache (retained lanes, shared prefixes)
    std::map<std::uint32_t, std::uint32_t> held;
    std::map<std::uint32_t, std::uint32_t> wants; // pages each lane needs to grow by
    std::vector<std::uint32_t> preempted;
    std::uint32_t idle_releases = 0;

    [[nodiscard]] std::uint32_t used() const {
        std::uint32_t total = idle;
        for (const auto& [lane, pages] : held) { total += pages; }
        return total;
    }
    KvGrowthHooks hooks() {
        return KvGrowthHooks{
            .grow =
                [this](std::uint32_t lane) {
                    const std::uint32_t need = wants[lane];
                    if (used() + need > capacity) { return false; }
                    held[lane] += need;
                    wants[lane] = 0;
                    return true;
                },
            .release_idle =
                [this] {
                    if (idle == 0) { return false; }
                    idle = idle > 4 ? idle - 4 : 0; // one retained lane at a time
                    ++idle_releases;
                    return true;
                },
            .preempt =
                [this](std::uint32_t lane) {
                    held.erase(lane);
                    wants.erase(lane);
                    preempted.push_back(lane);
                },
        };
    }
};

void test_growth_policy() {
    // Room for everyone: nothing is preempted.
    {
        FakePool pool{.capacity = 100};
        pool.held  = {{0, 10}, {1, 10}};
        pool.wants = {{0, 1}, {1, 1}};
        const auto outcome = sinfer::runtime::ensure_kv_growth(
            {{0, 1, true, true}, {1, 2, true, true}}, pool.hooks());
        check(outcome.preempted.empty() && outcome.blocked.empty() && pool.used() == 22,
              "growth that fits preempts nothing");
    }
    // Short: idle cache goes before any running request.
    {
        FakePool pool{.capacity = 30, .idle = 8};
        pool.held  = {{0, 10}, {1, 11}};
        pool.wants = {{0, 4}, {1, 1}};
        const auto outcome = sinfer::runtime::ensure_kv_growth(
            {{0, 1, true, true}, {1, 2, true, true}}, pool.hooks());
        check(outcome.preempted.empty() && outcome.blocked.empty() && pool.idle_releases >= 1,
              "idle KV is released before growth stops");
    }
    // Short, and idle cache cannot cover it: stop. The newest running request keeps its pages.
    {
        FakePool pool{.capacity = 40};
        pool.held  = {{0, 15}, {1, 12}, {2, 13}};
        pool.wants = {{0, 2}, {1, 0}, {2, 0}};
        auto hooks = pool.hooks();
        int preempts = 0;
        hooks.preempt = [&](std::uint32_t lane) {
            ++preempts;
            pool.preempted.push_back(lane);
        };
        // Lane numbers do not follow arrival: lane 1 arrived last and is not decoding.
        const auto outcome = sinfer::runtime::ensure_kv_growth(
            {{0, 10, true, true}, {1, 30, true, false}, {2, 20, true, true}}, hooks);
        check(preempts == 0 && outcome.preempted.empty() && pool.preempted.empty() &&
                  outcome.blocked == std::vector<std::uint32_t>{0, 2},
              "a short pool blocks the lanes that still needed a page");
        check(pool.held[0] == 15 && pool.held[1] == 12 && pool.held[2] == 13,
              "every lane keeps its KV, including the newest");
    }
    // The lane that cannot grow is the newest: it stays, and so does the older one.
    {
        FakePool pool{.capacity = 30};
        pool.held  = {{0, 15}, {1, 15}};
        pool.wants = {{0, 0}, {1, 1}};
        const auto outcome = sinfer::runtime::ensure_kv_growth(
            {{0, 1, true, true}, {1, 2, true, true}}, pool.hooks());
        check(outcome.preempted.empty() && outcome.blocked == std::vector<std::uint32_t>{1} &&
                  pool.held[0] == 15 && pool.held[1] == 15,
              "the newest lane stays blocked with its KV");
    }
    // A newer lane is not dropped to free pages for an older one.
    {
        FakePool pool{.capacity = 50};
        pool.held  = {{0, 40}, {1, 10}};
        pool.wants = {{0, 0}, {1, 5}};
        const auto outcome = sinfer::runtime::ensure_kv_growth(
            {{0, 1, true, true}, {1, 2, true, true}}, pool.hooks());
        check(outcome.preempted.empty() && outcome.blocked == std::vector<std::uint32_t>{1} &&
                  pool.held[0] == 40 && pool.held[1] == 10,
              "the newer request keeps its pages when the pool is short");
    }
    // A request admitted with its whole reservation is not a victim, and neither is anyone else.
    {
        FakePool pool{.capacity = 30};
        pool.held  = {{0, 10}, {1, 10}, {2, 10}};
        pool.wants = {{0, 2}};
        const auto outcome = sinfer::runtime::ensure_kv_growth(
            {{0, 1, true, true}, {1, 2, true, true}, {2, 3, false, true}}, pool.hooks());
        check(outcome.preempted.empty() && outcome.blocked == std::vector<std::uint32_t>{0, 1, 2} &&
                  pool.held[0] == 10 && pool.held[1] == 10 && pool.held[2] == 10,
              "a short pool blocks every decode lane and keeps a reserved request's KV");
    }
    // Alone and still short (pages no lane owns): blocked, KV kept.
    {
        FakePool pool{.capacity = 20, .idle = 0};
        pool.held  = {{0, 20}};
        pool.wants = {{0, 1}};
        const auto outcome =
            sinfer::runtime::ensure_kv_growth({{0, 1, true, true}}, pool.hooks());
        check(outcome.preempted.empty() && outcome.blocked == std::vector<std::uint32_t>{0} &&
                  pool.held[0] == 20,
              "a lone request that cannot grow is blocked and keeps its KV");
    }
    // Idle giveback is not enough: stop, including a lane that arrived behind a reserved one.
    {
        FakePool pool{.capacity = 30, .idle = 4};
        pool.held  = {{0, 20}, {1, 6}};
        pool.wants = {{0, 8}, {1, 1}};
        const auto outcome = sinfer::runtime::ensure_kv_growth(
            {{0, 1, false, true}, {1, 2, true, true}}, pool.hooks());
        check(pool.idle_releases == 1 && outcome.preempted.empty() &&
                  outcome.blocked == std::vector<std::uint32_t>{0, 1} && pool.held[0] == 20 &&
                  pool.held[1] == 6,
              "after idle giveback a short pool keeps every lane, reserved or not");
    }
    // A newer staged prompt keeps its pages. Growth does not take them for the decoder.
    {
        FakePool pool{.capacity = 30};
        pool.held  = {{0, 10}, {5, 20}};
        pool.wants = {{0, 3}};
        const auto outcome = sinfer::runtime::ensure_kv_growth(
            {{0, 1, true, true}, {5, 7, true, false}}, pool.hooks());
        check(outcome.preempted.empty() && outcome.blocked == std::vector<std::uint32_t>{0} &&
                  pool.held[0] == 10 && pool.held[5] == 20,
              "a newer staged prompt keeps its KV when an older decoder cannot grow");
    }
    // Oldest-first, then stop: a newer lane does not take leftover pages the older one needed.
    {
        FakePool pool{.capacity = 40};
        pool.held  = {{0, 10}, {1, 10}, {2, 10}};
        pool.wants = {{0, 4}, {1, 8}, {2, 1}};
        const auto outcome = sinfer::runtime::ensure_kv_growth(
            {{0, 1, true, true}, {1, 2, true, true}, {2, 3, true, true}}, pool.hooks());
        check(outcome.preempted.empty() && outcome.blocked == std::vector<std::uint32_t>{1, 2} &&
                  pool.held[0] == 14 && pool.held[1] == 10 && pool.held[2] == 10,
              "growth stops before a newer lane takes a page an older lane needed");
    }
}

/// Executor admission order: arrival rank, then the first waiter that fits.
/// A waiter that does not fit stays waiting. A later waiter is not chosen
/// ahead of an earlier one that fits, and a larger later waiter is not chosen
/// ahead of a smaller earlier one that fits.
void test_first_fitting_arrival() {
    const auto pick = [](std::initializer_list<std::uint64_t> order, std::initializer_list<int> fit) {
        const std::vector<std::uint64_t> arrival(order);
        std::vector<std::uint8_t> fits;
        fits.reserve(fit.size());
        for (const int bit : fit) { fits.push_back(bit ? 1U : 0U); }
        return sinfer::runtime::first_fitting_arrival(arrival, fits);
    };
    check(pick({}, {}) == 0, "no waiters");
    check(pick({1, 2, 3}, {0, 0, 0}) == 3, "none fit, all stay waiting");
    // Listed latest-first on purpose: arrival 1 is the choice even though it is last in the span.
    check(pick({7, 4, 1}, {1, 1, 1}) == 2, "the earliest that fits, not the first listed");
    check(pick({1, 2, 9}, {0, 1, 1}) == 1, "a waiter that does not fit is skipped for the next that does");
    check(pick({1, 2, 3}, {1, 0, 1}) == 0, "an earlier waiter that fits is not skipped for a later one");
    check(pick({3, 8, 5}, {0, 1, 1}) == 2, "a smaller earlier waiter is not skipped for a larger later one");
    check(pick({4, 4, 1}, {1, 1, 0}) == 0, "equal arrival keeps the earlier index");
}

void test_requeue_and_forced() {
    const std::vector<std::uint64_t> waiting{12, 15, 40};
    check(sinfer::runtime::kv_requeue_position(waiting, 7) == 0, "a preempted request goes to the front");
    check(sinfer::runtime::kv_requeue_position(waiting, 13) == 1,
          "after an older preempted request, before newer ones");
    check(sinfer::runtime::kv_requeue_position({}, 3) == 0, "empty queue");
    const auto once = sinfer::runtime::parse_kv_forced_preemption("64");
    check(once.every == 64 && once.times == 1 && !once.due(63, 0) && once.due(64, 0) && !once.due(500, 1),
          "forced preemption N fires once at N tokens");
    const auto thrice = sinfer::runtime::parse_kv_forced_preemption("16x3");
    check(thrice.due(32, 1) && !thrice.due(31, 1) && thrice.due(48, 2) && !thrice.due(1000, 3),
          "forced preemption NxK fires every N tokens, K times");
    check(sinfer::runtime::parse_kv_forced_preemption(nullptr).every == 0, "unset is off");
}

/// Default serving never preempts. The force hook is the only path that drops a lane's KV,
/// and only once the request has generated the configured number of tokens. Growth then runs
/// on whoever is still resident and does not preempt again.
void test_preemption_only_when_forced() {
    {
        FakePool pool{.capacity = 20};
        pool.held  = {{0, 10}, {1, 10}};
        pool.wants = {{0, 1}, {1, 1}};
        const auto off = sinfer::runtime::parse_kv_forced_preemption(nullptr);
        check(off.every == 0 && !off.due(1000, 0), "default serving never forces a preemption");
        auto hooks             = pool.hooks();
        const auto preempt     = hooks.preempt;
        int growth_preempts    = 0;
        hooks.preempt          = [&](std::uint32_t lane) {
            ++growth_preempts;
            preempt(lane);
        };
        const auto outcome = sinfer::runtime::ensure_kv_growth(
            {{0, 1, true, true}, {1, 2, true, true}}, hooks);
        check(growth_preempts == 0 && outcome.preempted.empty() && pool.preempted.empty() &&
                  outcome.blocked == std::vector<std::uint32_t>{0, 1} && pool.held[0] == 10 &&
                  pool.held[1] == 10,
              "with the force hook unset, a short pool blocks the round and keeps every lane's KV");
    }
    {
        FakePool pool{.capacity = 20};
        pool.held  = {{0, 10}, {1, 10}};
        pool.wants = {{1, 1}};
        struct Row {
            std::uint32_t lane;
            std::uint64_t order;
            std::size_t generated;
            bool dropped = false;
        };
        std::vector<Row> rows{{0, 1, 4}, {1, 2, 3}};
        const auto force = sinfer::runtime::parse_kv_forced_preemption("4");
        check(force.due(4, 0) && !force.due(3, 0) && !force.due(4, 1),
              "the force hook fires at N tokens and then stops");
        for (auto& row : rows) {
            if (!force.due(row.generated, 0)) { continue; }
            pool.held.erase(row.lane);
            pool.wants.erase(row.lane);
            pool.preempted.push_back(row.lane);
            row.dropped = true;
        }
        std::vector<KvGrowthLane> lanes;
        for (const auto& row : rows) {
            if (!row.dropped) { lanes.push_back({row.lane, row.order, true, true}); }
        }
        auto hooks          = pool.hooks();
        int growth_preempts = 0;
        hooks.preempt       = [&](std::uint32_t) { ++growth_preempts; };
        const auto outcome  = sinfer::runtime::ensure_kv_growth(std::move(lanes), hooks);
        check(pool.preempted == std::vector<std::uint32_t>{0} && growth_preempts == 0 &&
                  outcome.preempted.empty() && pool.held.count(0) == 0 && pool.held[1] == 11,
              "preemption happens only when the force hook says so; the survivor keeps its KV");
    }
    {
        FakePool pool{.capacity = 20};
        pool.held  = {{0, 10}, {1, 10}};
        pool.wants = {{0, 1}, {1, 1}};
        const auto force = sinfer::runtime::parse_kv_forced_preemption("4");
        check(!force.due(3, 0), "three tokens is before a hook of 4");
        auto hooks          = pool.hooks();
        int growth_preempts = 0;
        hooks.preempt       = [&](std::uint32_t) { ++growth_preempts; };
        const auto outcome  = sinfer::runtime::ensure_kv_growth(
            {{0, 1, true, true}, {1, 2, true, true}}, hooks);
        check(growth_preempts == 0 && pool.preempted.empty() && outcome.preempted.empty() &&
                  outcome.blocked == std::vector<std::uint32_t>{0, 1} && pool.held[0] == 10 &&
                  pool.held[1] == 10,
              "a force hook that is not due leaves every lane's KV in place");
    }
}

/// Window KV (review R6 finding 1): the growth reach covers every write of a round. Without a draft
/// block it is the value every model had before; with DSpark's block of 8 and k <= 7 it covers
/// [frontier, frontier + max(extent + 1, 8)) for every extent, as launch_dflash_round maps it.
void test_round_reach() {
    using sinfer::runtime::kv_round_reach;
    for (std::uint32_t window = 0; window <= 16; ++window) {
        check(kv_round_reach(8, window, 0) == std::max<std::uint32_t>(8, window + 1U) + 1U,
              "without a draft block the reach is unchanged");
    }
    for (std::uint32_t window = 0; window <= 7; ++window) {
        for (std::uint32_t extent = 0; extent <= window; ++extent) {
            check(kv_round_reach(8, window, 8) >= std::max<std::uint32_t>(extent + 1U, 8U),
                  "the reach covers a DSpark round's verify columns and draft block");
        }
    }
    check(kv_round_reach(4, 3, 16) == 17, "a block wider than the burst and the window sets the reach");

    // Which DSpark rows may be recomputed: the ones whose committed tokens do not depend on the drafts.
    using sinfer::runtime::kv_dspark_row_recomputes_exactly;
    check(kv_dspark_row_recomputes_exactly(0.0F, 20, 0.95F, 0.0F, true), "a greedy row, whatever its filters");
    check(kv_dspark_row_recomputes_exactly(0.0F, 0, 1.0F, 0.0F, false), "a greedy row without coupling");
    check(kv_dspark_row_recomputes_exactly(1.0F, -1, 1.0F, 0.0F, true), "an untruncated coupled row");
    check(!kv_dspark_row_recomputes_exactly(1.0F, 20, 0.95F, 0.0F, true), "the RL kit's pins keep the reservation");
    check(!kv_dspark_row_recomputes_exactly(1.0F, 20, 1.0F, 0.0F, true), "top_k alone keeps the reservation");
    check(!kv_dspark_row_recomputes_exactly(1.0F, -1, 0.95F, 0.0F, true), "top_p alone keeps the reservation");
    check(!kv_dspark_row_recomputes_exactly(1.0F, -1, 1.0F, 0.05F, true), "a min_p floor keeps the reservation");
    check(!kv_dspark_row_recomputes_exactly(1.0F, -1, 1.0F, 0.0F, false), "one-hot verification keeps the reservation");

    // Review R8 minor 1: either switch off leaves an untruncated sampled row on the one-hot rule.
    using sinfer::runtime::kv_dspark_verify_coupled;
    for (const char* on : {static_cast<const char*>(nullptr), "", "1", "2"}) {
        for (const char* other : {static_cast<const char*>(nullptr), "", "1"}) {
            check(kv_dspark_verify_coupled(on, other), "both switches on (unset, empty or nonzero) is coupled");
        }
        check(!kv_dspark_verify_coupled(on, "0"), "LUMENFOLD_SPEC_EXACT_SPLIT=0 is not coupled");
        check(!kv_dspark_verify_coupled("0", on), "LUMENFOLD_SPEC_COUPLED=0 is not coupled");
    }
    const bool split_off = kv_dspark_verify_coupled(nullptr, "0");
    check(!kv_dspark_row_recomputes_exactly(1.0F, -1, 1.0F, 0.0F, split_off),
          "with the split routes off a sampled row keeps its reservation");
    check(kv_dspark_row_recomputes_exactly(0.0F, -1, 1.0F, 0.0F, split_off),
          "with the split routes off a greedy row may still be recomputed");
    check(kv_dspark_row_recomputes_exactly(1.0F, -1, 1.0F, 0.0F, kv_dspark_verify_coupled(nullptr, nullptr)),
          "with both switches at their defaults a sampled row is recomputable, as before");
}

/// Window KV: without an explicit --kv-admission ondemand every engine takes the rule it had before the DSpark opt-in; with it, the
/// only engine that changes is a one-card DSpark engine in on-demand mode.
void test_engine_on_demand() {
    using sinfer::runtime::kv_engine_on_demand;
    int changed = 0;
    for (int bits = 0; bits < 16; ++bits) {
        const bool on_demand = bits & 1, pipeline = bits & 2, dflash = bits & 4, dspark = bits & 8;
        const bool before = on_demand && !pipeline && !dflash;
        check(kv_engine_on_demand(on_demand, pipeline, dflash, dspark, false) == before,
              "without the explicit flag every engine keeps its old rule");
        if (kv_engine_on_demand(on_demand, pipeline, dflash, dspark, true) != before) {
            ++changed;
            check(on_demand && !pipeline && dflash && dspark, "the explicit flag changes only a one-card DSpark engine");
        }
    }
    check(changed == 1, "the explicit flag changes exactly one engine kind");
}

/// Window KV (review R5 minors 11 c, 12): what a pipeline stage counts against the run's need, and the page size the
/// shared pool is converted with.
void test_pipeline_held_tokens() {
    using sinfer::runtime::pipeline_stage_held_tokens;
    using sinfer::runtime::PipelineStageKvFit;
    const PipelineStageKvFit fit{.resolved_pages = 1000, .minimum_pages = 200, .charge_pages = 175, .page_tokens = 64};
    check(pipeline_stage_held_tokens(64000, fit, 4, false) == 64000 - 4 * 175 * 64, "auto counts real KV");
    check(pipeline_stage_held_tokens(64000, fit, 4, true) == 64000, "an explicit capacity is compared as it stands");
    check(pipeline_stage_held_tokens(1000, fit, 4, false) == 0, "a charge above the pool leaves no real KV");
    const PipelineStageKvFit plain{.resolved_pages = 1000, .minimum_pages = 200, .charge_pages = 0, .page_tokens = 64};
    check(pipeline_stage_held_tokens(64000, plain, 4, false) == 64000 &&
              pipeline_stage_held_tokens(64000, plain, 4, true) == 64000,
          "without a window class both are the capacity");
    PipelineStageKvFit wide = fit;
    wide.page_tokens        = 128;
    check(pipeline_stage_held_tokens(100000, wide, 4, false) == 100000 - 4 * 175 * 128,
          "the charge scales with the curve's page size");
    const std::vector<PipelineStageKvFit> same{wide, wide};
    check(sinfer::runtime::share_pipeline_kv(same, 1).page_tokens == 128, "the share carries the stages' page size");
    const std::vector<PipelineStageKvFit> mixed{fit, wide};
    bool refused = false;
    try {
        (void)sinfer::runtime::share_pipeline_kv(mixed, 1);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    check(refused, "stages with different page sizes are refused");
}

/// A whole engine's scheduling in pages and tokens: first come, first served admission of prompt +
/// headroom (with a watermark while others run), then growth by rounds. A short pool blocks the
/// round and keeps every lane's KV. Preemption is not part of this loop.
enum class SimExpect { Complete, KeepKv, Stall };

struct SimRequest {
    std::uint64_t id = 0;
    std::uint32_t prompt = 0;
    std::uint32_t output = 0;    // what it will generate before it stops
    std::uint32_t generated = 0;
    std::uint32_t preemptions = 0;
    std::uint32_t entitled = 0;  // pages
    std::uint32_t computed = 0;  // tokens of KV it holds (prefill progress, then decode)
    bool decoding = false;
    std::uint32_t limit_pages = 0;
};

struct SimShape {
    std::uint32_t prompt_min = 0, prompt_span = 1, output_min = 0, output_span = 1;
};

void test_simulation(std::uint32_t seed, std::uint32_t requests, std::uint32_t lanes,
                     std::uint32_t capacity_tokens, SimShape shape, SimExpect expect) {
    constexpr std::uint32_t kPage = 64, kContext = 262144, kHeadroom = 256, kReach = 9 + 1;
    const std::uint32_t capacity = capacity_tokens / kPage;
    const std::uint32_t watermark = capacity / 100;
    std::mt19937 rng(seed);
    auto pages_for = [&](std::uint64_t tokens) { return static_cast<std::uint32_t>((tokens + kPage - 1) / kPage); };
    std::deque<std::shared_ptr<SimRequest>> waiting;
    for (std::uint32_t i = 0; i < requests; ++i) {
        auto request = std::make_shared<SimRequest>();
        request->id = i + 1;
        request->prompt = shape.prompt_min + rng() % shape.prompt_span;
        // No max_tokens: the reservation is the whole context; the answer stops on its own.
        request->output = shape.output_min + rng() % shape.output_span;
        request->limit_pages = pages_for(kContext);
        waiting.push_back(request);
    }
    std::vector<std::shared_ptr<SimRequest>> slots(lanes);
    std::vector<std::uint64_t> first_admissions;
    std::uint32_t entitled = 0, completed = 0, preemptions = 0;
    std::uint64_t steps = 0;
    bool fcfs_violated = false, over_capacity = false, stopped_short = false;
    const auto running = [&] {
        for (const auto& s : slots) { if (s) { return true; } }
        return false;
    };
    while (completed < requests && steps < 2000000) {
        ++steps;
        bool progress = false;
        // Admission: strict FCFS, the head waits for its prompt + headroom (+ watermark).
        while (!waiting.empty()) {
            auto& head = waiting.front();
            auto lane = std::find(slots.begin(), slots.end(), nullptr);
            if (lane == slots.end()) { break; }
            const std::uint32_t context = head->prompt + head->generated;
            const std::uint32_t want = std::min(head->limit_pages, pages_for(context + kHeadroom));
            const std::uint32_t reserve = running() ? watermark : 0;
            if (entitled + want + reserve > capacity) { break; }
            if (head->preemptions == 0) {
                if (!first_admissions.empty() && head->id < first_admissions.back()) { fcfs_violated = true; }
                first_admissions.push_back(head->id);
            }
            head->entitled = want;
            head->computed = 0;
            head->decoding = false;
            entitled += want;
            *lane = head;
            waiting.pop_front();
            progress = true;
        }
        // Growth before the round, through the real policy. A blocked lane sits the round out.
        std::vector<KvGrowthLane> view;
        for (std::uint32_t lane = 0; lane < lanes; ++lane) {
            if (slots[lane]) {
                view.push_back({lane, slots[lane]->id, true, slots[lane]->decoding});
            }
        }
        const KvGrowthHooks hooks{
            .grow =
                [&](std::uint32_t lane) {
                    SimRequest& r = *slots[lane];
                    const std::uint32_t want = std::max(
                        r.entitled, std::min(r.limit_pages, pages_for(r.computed + kReach)));
                    if (entitled - r.entitled + want > capacity) { return false; }
                    entitled = entitled - r.entitled + want;
                    r.entitled = want;
                    return true;
                },
            .release_idle = [] { return false; },
            .preempt      = [&](std::uint32_t) { ++preemptions; },
        };
        const KvGrowthOutcome outcome = sinfer::runtime::ensure_kv_growth(view, hooks);
        if (!outcome.preempted.empty() || preemptions != 0) {
            check(false, "growth preempted a running request");
            return;
        }
        std::vector<std::uint8_t> blocked(lanes, 0);
        for (const std::uint32_t lane : outcome.blocked) { blocked[lane] = 1; }
        if (entitled > capacity) { over_capacity = true; }
        // One round: prefill advances by 8k tokens a lane, decode by one token.
        // A lane growth could not entitle does not decode; its KV stays.
        for (std::uint32_t lane = 0; lane < lanes; ++lane) {
            if (!slots[lane] || blocked[lane]) { continue; }
            SimRequest& r = *slots[lane];
            const std::uint32_t context = r.prompt + r.generated;
            if (!r.decoding) {
                const std::uint32_t before = r.computed;
                r.computed = std::min(context, r.computed + 8192);
                const bool ready = r.computed == context;
                if (ready) { r.decoding = true; }
                if (r.computed != before || ready) { progress = true; }
                continue;
            }
            if (pages_for(r.computed + 1) > r.entitled) {
                check(false, "a decode step wrote past its entitlement");
                return;
            }
            ++r.computed;
            ++r.generated;
            progress = true;
            if (r.generated >= r.output) {
                entitled -= r.entitled;
                slots[lane].reset();
                ++completed;
            }
        }
        if (!progress) {
            stopped_short = true;
            break;
        }
    }
    const std::string label = "simulation seed " + std::to_string(seed) + ": ";
    check(preemptions == 0, label + "growth does not preempt");
    check(!fcfs_violated, label + "first admissions are in arrival order");
    check(!over_capacity, label + "entitlement never exceeds the pool");
    std::uint32_t held = 0, running_n = 0;
    for (const auto& slot : slots) {
        if (!slot) { continue; }
        ++running_n;
        check(slot->entitled > 0, label + "a running lane lost its KV");
        held += slot->entitled;
    }
    check(held == entitled, label + "running lanes still hold exactly the entitled pages");
    if (expect == SimExpect::Complete) {
        check(completed == requests && !stopped_short, label + "every request completes (" +
                                                           std::to_string(completed) + "/" +
                                                           std::to_string(requests) + " in " +
                                                           std::to_string(steps) + " rounds)");
        check(entitled == 0 && running_n == 0, label + "every page comes back");
    } else if (expect == SimExpect::Stall) {
        check(stopped_short && completed < requests && running_n > 0,
              label + "growth stops with running lanes still holding KV (" + std::to_string(completed) +
                  "/" + std::to_string(requests) + ")");
    } else if (completed == requests) {
        check(!stopped_short && entitled == 0, label + "a finished run returns every page");
    } else {
        check(stopped_short || steps >= 2000000,
              label + "an unfinished run stopped because the pool could not grow every lane");
        check(running_n > 0, label + "an unfinished run still has its lanes");
    }
    std::cout << label << completed << "/" << requests << " requests, " << steps << " rounds, "
              << running_n << " still running\n";
}

#ifndef KV_ADMISSION_POLICY_ONLY
// ---- The KV pool itself, on host memory -------------------------------------------------------

struct HostPool {
    sinfer::PagedKVPoolLayout layout;
    std::unique_ptr<std::byte[], decltype(&std::free)> memory{nullptr, &std::free};
    std::unique_ptr<sinfer::PagedKVPool> pool;
};

HostPool make_pool(std::uint32_t pages) {
    HostPool out;
    sinfer::LayoutBuilder builder;
    out.layout = sinfer::plan_paged_kv_pool(
        builder, {.page_group_count      = pages,
                  .logical_page_capacity = pages,
                  .table_rows            = 4,
                  .planes = {sinfer::PagedKVPlaneSpec{.dtype = sinfer::DType::BF16,
                                                       .leading_extent = 1,
                                                       .head_extent    = 8}}});
    const std::size_t bytes = builder.finish(256);
    out.memory.reset(static_cast<std::byte*>(std::aligned_alloc(256, (bytes + 255) / 256 * 256)));
    out.pool = std::make_unique<sinfer::PagedKVPool>(sinfer::DeviceSpan{out.memory.get(), bytes}, out.layout);
    return out;
}

bool grow(sinfer::PagedKVAllocation& allocation, std::uint32_t pages) {
    sinfer::PagedKVResize change{.allocation       = &allocation,
                                 .mapped_pages     = allocation.mapped_page_count(),
                                 .page_entitlement = pages};
    try {
        sinfer::resize_paged_kv_bundle(std::span<const sinfer::PagedKVResize>(&change, 1));
        return true;
    } catch (const std::bad_alloc&) {
        return false;
    }
}

void test_pool_accounting() {
    // Growth by rounds within the pool, refusal at the edge, and pages back when a sequence is released.
    {
        HostPool host = make_pool(32);
        auto& pool = *host.pool;
        auto a = pool.reserve(10); // prompt + headroom
        auto b = pool.reserve(10);
        a.materialize_pages(9);
        b.materialize_pages(9);
        check(pool.entitled_pages() == 20 && pool.mapped_pages() == 18, "admission entitles prompt pages only");
        check(grow(a, 16) && pool.entitled_pages() == 26, "a sequence grows its entitlement");
        a.materialize_pages(16);
        check(!grow(b, 17) && pool.entitled_pages() == 26 && b.page_entitlement() == 10,
              "a growth the pool cannot hold is refused and changes nothing");
        b.release(); // every page it owned comes back
        check(pool.entitled_pages() == 16 && pool.mapped_pages() == 16, "releasing a sequence returns its pages");
        check(grow(a, 32) && pool.entitled_pages() == 32, "the survivor grows into them");
        a.materialize_pages(32);
        a.cancel_unmapped_entitlement();
        a.trim_pages(20);
        a.cancel_unmapped_entitlement();
        check(pool.entitled_pages() == 20, "finishing drops entitlement past the mapped pages");
    }
    // Shared prefix pages: a fork borrows them, grows only what it owns, and preempting it returns
    // only its own pages (PR #322's accounting).
    {
        HostPool host = make_pool(64);
        auto& pool = *host.pool;
        auto owner = pool.reserve(12);
        owner.materialize_pages(10);
        auto prefix = pool.share_prefix(owner, 8); // 512 tokens shared at a page boundary
        check(owner.borrowed_pages() == 8 && owner.owned_entitlement() == 4 && pool.entitled_pages() == 12,
              "sharing moves ownership, not totals");
        auto fork = pool.fork_prefix(prefix, 8 * 64, 11, nullptr); // page-aligned: no device copy
        check(fork.borrowed_pages() == 8 && fork.owned_entitlement() == 3 && pool.entitled_pages() == 15,
              "a fork is entitled only its own pages");
        check(grow(fork, 20) && fork.owned_entitlement() == 12 && pool.entitled_pages() == 24,
              "a fork's growth counts only owned pages");
        fork.materialize_pages(20);
        const std::uint32_t mapped_before = pool.mapped_pages();
        fork.release();
        check(pool.entitled_pages() == 12 && pool.mapped_pages() == mapped_before - 12,
              "releasing a fork returns its own pages, the borrowed ones stay");
        check(prefix->mapped_page_count() == 8, "the shared prefix is intact");
        owner.release();
        check(pool.entitled_pages() == 8, "the shared prefix keeps its pages while held");
        prefix.reset();
        check(pool.entitled_pages() == 0 && pool.mapped_pages() == 0 && pool.free_pages() == 64,
              "the last holder returns the shared pages");
    }
}

#endif // KV_ADMISSION_POLICY_ONLY

} // namespace

int main() {
    test_growth_policy();
    test_first_fitting_arrival();
    test_requeue_and_forced();
    test_preemption_only_when_forced();
    test_round_reach();
    test_pipeline_held_tokens();
    test_engine_on_demand();
    // 483k-token RTX 5090 replica, 16 lanes, BFCL-like short requests at the agentic default.
    // Prompt, headroom and the short answers fit together, so everyone finishes with no preemption.
    test_simulation(1, 400, 16, 483328, {500, 4000, 20, 600}, SimExpect::Complete);
    // Many 100k+ prompts, no max_tokens. When the pool cannot grow every running lane, growth
    // stops and those lanes keep their KV; a run that fits still finishes. Nothing is preempted.
    test_simulation(2, 120, 16, 483328, {100000, 120000, 200, 4000}, SimExpect::KeepKv);
    test_simulation(3, 60, 8, 262144 + 4096, {100000, 120000, 200, 4000}, SimExpect::KeepKv);
    test_simulation(4, 200, 64, 483328, {100000, 120000, 200, 4000}, SimExpect::KeepKv);
    test_simulation(5, 80, 16, 262144 + 4096, {20000, 60000, 10000, 60000}, SimExpect::KeepKv);
    test_simulation(6, 300, 64, 483328, {1000, 30000, 1000, 40000}, SimExpect::KeepKv);
    // Two prompts fill the pool. Their outputs do not fit together, so growth stops and both
    // lanes keep the pages they were admitted with.
    test_simulation(7, 2, 2, 64 * 40, {64 * 16, 1, 64 * 20, 1}, SimExpect::Stall);
#ifndef KV_ADMISSION_POLICY_ONLY
    test_pool_accounting();
#endif
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "kv admission: growth, preemption, requeue, simulation and pool accounting pass\n";
    return 0;
}
