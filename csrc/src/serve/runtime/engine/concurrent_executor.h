#pragma once

// Configurable request scheduling and bounded batched decode execution for every backend.

#include "core/device_footprint.h"
#include "core/device_memory_error.h"
#include "core/elastic_kv_region.h"
#include "core/engine_context.h"
#include "api/types.h"
#include "api/family/runtime.h"
#include "api/lane_file_spill.h"
#include "api/ops/lora_store.h"
#include "runtime/contract/types.h"
#include "runtime/engine/admission_policy.h"
#include "runtime/engine/control_plane.h"
#include "runtime/engine/kv_admission_policy.h"
#include "runtime/engine/prefix_anchor.h"
#include "runtime/engine/request_memory.h"
#include "runtime/generation/generation_budget.h"
#include "runtime/generation/readout_policy.h"
#include "api/family/frontend.h"
#include "api/family/prepared_prompt.h"

#include <algorithm>
#include <numeric>
#include <array>
#include <bit>
#include <cassert>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "core/limits.h"
#include <deque>
#include <exception>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <variant>
#include <utility>
#include <vector>

namespace sinfer::runtime {

template <class Instance>
class ConcurrentExecutor {
    struct Request;
    friend struct ConcurrentExecutorTestAccess;

public:
    using Package  = typename Instance::Package;
    using Program  = typename Package::Program;
    using BasePlan = typename Package::RequestBasePlan;
    using Plan     = typename Package::RequestPlan;
    // Pipeline programs (runtime/engine/pipeline_instance.h) expose per-group rounds; the
    // worker loop then keeps several groups in flight across the stages (step C3).
    static constexpr bool kPipelined = requires(typename Package::Program& p) { p.tick(); p.group_count(); };
    // --kv-admission ondemand needs the program to grow lanes and hand back what a recompute
    // needs; a pipeline's stages do not, and keep the reservation at admission.
    /// Named file freeze/resume. Separate from --kv-admission preemption.
    /// A frozen lane stays a waiter. When its snapshot fits in free pages it is
    /// restored from that file, not prefilled again. A fit check that fails
    /// leaves the file in place.
    static constexpr bool kLaneFileSpill = requires(typename Package::Program& program, std::uint32_t lane,
                                                    const std::string& directory) {
        program.capture_lane_files(lane, directory);
        program.poll_lane_file_capture(lane);
        program.commit_lane_file_capture(lane);
        program.lane_file_report(lane);
        program.lane_files_fit(lane);
        program.begin_lane_file_restore(lane);
        program.poll_lane_file_restore(lane);
        program.abort_lane_file_restore(lane);
        program.discard_lane_files(lane);
    };
    static constexpr bool kOnDemandCapable =
        !kPipelined && requires(typename Package::Program& p, std::uint32_t lane,
                                const KvAdmissionOptions& options) {
            p.configure_kv_admission(options);
            p.kv_on_demand();
            p.grow_lane_kv(lane);
            p.capture_resume_state(lane);
            p.lane_kv_tokens(lane);
            p.kv_growth_refusals();
        };
    using Clock    = std::chrono::steady_clock;

    /// The KV pool takes a retained lane back: its conversation goes to the host prefix tier
    /// where the program has one (--prefix-cache-host-gb), else it is evicted.
    void take_back_retained_lane(std::uint32_t lane) noexcept {
        if constexpr (requires(typename Package::Program& p) { p.spill_retained_lane(std::uint32_t{}); }) {
            instance_.program->spill_retained_lane(lane);
        } else {
            instance_.program->evict_retained_lane(lane);
        }
        mark_control_snapshots_dirty();
    }

    /// Window KV: LUMENFOLD_KV_IDLE_RELEASE=0 turns the two idle-KV releases below off (the
    /// behaviour before them: a short head with nothing running is refused, one whose second pass
    /// counted only shared prefixes is retried until it expires). A test / rollback switch.
    static bool idle_kv_release_enabled() noexcept {
        static const bool enabled = [] {
            const char* raw = std::getenv("LUMENFOLD_KV_IDLE_RELEASE");
            return raw == nullptr || std::strcmp(raw, "0") != 0;
        }();
        return enabled;
    }

    /// Window KV: the shared-prefix cache's entries go (pages a running or retained fork borrows stay
    /// with it), and every lane re-plans: a plan that forks a dropped entry would keep its pages.
    /// Returns false when this program has no shared-prefix cache.
    bool drop_shared_prefixes_for_admission() noexcept {
        if (!idle_kv_release_enabled()) { return false; }
        if constexpr (requires(typename Package::Program& p) { p.drop_oldest_shared_prefix(); }) {
            if (!instance_.program->drop_oldest_shared_prefix()) { return false; }
            for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) { invalidate_lane_plans(lane); }
            mark_control_snapshots_dirty();
            return true;
        } else if constexpr (requires(typename Package::Program& p) { p.drop_shared_prefixes(); }) {
            instance_.program->drop_shared_prefixes();
            for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) { invalidate_lane_plans(lane); }
            mark_control_snapshots_dirty();
            return true;
        } else {
            return false;
        }
    }

    /// Window KV: nothing runs (or nothing is active) and the queue head fits on no lane, not even
    /// after the other retained lanes go -- the second pass of find_admission_lane keeps the lane
    /// it would take with everything that lane borrows, and only evicting another lane dropped the
    /// shared prefixes. What still holds pages is idle KV: the shared prefixes and the retained
    /// lanes, the head's own candidate lane included (--max-num-seqs 1 refused every request that
    /// needed the pages its own retained conversation held). Gives back one piece -- first the
    /// retained lane released longest ago (preserving shared prefixes & host tier), then an
    /// unborrowed shared prefix when no retained lane remains -- and returns true; the head
    /// re-plans and tries again. False when nothing idle is left, and only then is the head refused.
    bool release_idle_kv_for_head(const std::shared_ptr<Request>& head) {
        if (!idle_kv_release_enabled()) { return false; }
        std::optional<std::uint32_t> oldest;
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            bool evictable = false;
            if constexpr (requires { instance_.program->has_evictable_retained_lane(lane); }) {
                evictable = instance_.program->has_evictable_retained_lane(lane);
            } else {
                evictable = instance_.program->has_retained_lane(lane);
            }
            if (slots_[lane] == nullptr && evictable &&
                (!oldest || lane_released_at_[lane] < lane_released_at_[*oldest])) {
                oldest = lane;
            }
        }
        if (oldest) {
            take_back_retained_lane(*oldest);
            invalidate_lane_plans(*oldest);
            return true;
        }
        idle_release_head_ = head->id;
        return drop_shared_prefixes_for_admission();
    }
    std::uint64_t idle_release_head_ = ~std::uint64_t{0}; ///< the head the shared prefixes last went for

    ConcurrentExecutor(Instance& instance, const EngineOptions& options)
        : instance_(instance), max_concurrency_(options.max_concurrency),
          max_round_rows_(decode_batch_capacity(options.max_concurrency, options.speculative.backend)),
          speculative_backend_(options.speculative.backend),
          max_outstanding_(static_cast<std::size_t>(options.max_concurrency) +
                           options.max_pending_requests),
          pending_timeout_(std::chrono::milliseconds(options.pending_timeout_ms)),
          admission_capacity_(instance.program->admission_capacity()),
          logical_max_context_(options.max_context) {
        if (max_concurrency_ == 0 || max_concurrency_ > kMaximumConcurrency ||
            options.max_pending_requests == 0 || pending_timeout_.count() <= 0) {
            throw std::invalid_argument("concurrent executor bounds are invalid");
        }
        if (admission_capacity_.active_lanes != max_concurrency_ ||
            admission_capacity_.main_kv_pages == 0) {
            throw std::logic_error("target admission capacity does not match the Engine");
        }
        if constexpr (kOnDemandCapable) {
            instance.program->configure_kv_admission(options.kv_admission);
            kv_on_demand_ = instance.program->kv_on_demand();
            // Readable before the first round publishes (the server_start record is written at attach).
            published_stats_.kv_on_demand = kv_on_demand_ ? 1U : 0U;
        }
        kv_forced_preemption_ = parse_kv_forced_preemption(std::getenv("LUMENFOLD_KV_FORCE_PREEMPT"));
        kv_media_limit_       = options.media_live_bytes / 2;
        {
            const char* why = options.kv_admission.mode == KvAdmission::Reserve ? "" :
                              kPipelined ? " (a pipeline reserves)" :
                              !kv_on_demand_ && options.speculative.backend == SpeculativeBackend::DFlash
                                  ? " (DFlash reserves)" : "";
            std::fprintf(stderr,
                         "kv-admission: %s%s (headroom %u tokens, watermark %.3f of %u pages)\n",
                         kv_on_demand_ ? "ondemand" : "reserve", why,
                         options.kv_admission.headroom_tokens, options.kv_admission.watermark,
                         admission_capacity_.main_kv_pages);
        }
        slots_.resize(max_concurrency_);
        kv_stalled_.assign(max_concurrency_, 0);
        lane_plan_versions_.resize(max_concurrency_);
        lane_released_at_.resize(max_concurrency_);
        cancellation_snapshot_.resize(max_concurrency_);
        ops_context_ = options.ops_context;
        // A thread's CUDA device is its own. Everything this engine owns was allocated on the
        // device the options name, so the thread that launches against it has to be on that
        // device too -- otherwise the launches go to whatever the process default is, which is
        // device 0, and only a run that asked for device 0 works by coincidence.
        device_ = options.devices.empty() ? options.device
                                          : options.devices.front();
        refresh_control_snapshots_locked();
        worker_ = std::thread([this] { worker_loop(); });
    }

    /// Refuse new submissions while asleep. The caller drains in-flight work
    /// first; holding the execution mutex during the transition guarantees the
    /// worker loop is parked, not mid-round.
    void set_asleep(bool asleep) {
        {
            std::lock_guard lock(queue_mutex_);
            asleep_ = asleep;
            accepting_ = !asleep;
        }
        if (!asleep) {
            control_snapshot_dirty_.store(true, std::memory_order_release);
        }
        queue_cv_.notify_all();
    }
    void begin_sleep() {
        std::lock_guard lock(queue_mutex_);
        accepting_ = false;
    }
    [[nodiscard]] bool asleep() const {
        std::lock_guard lock(queue_mutex_);
        return asleep_;
    }
    [[nodiscard]] std::unique_lock<std::mutex> pause_execution() {
        return std::unique_lock<std::mutex>(execution_mutex_);
    }
    /// pause_execution for a caller that must get in at the next round boundary even while the
    /// engine is busy (an in-place adapter swap): a worker that just let the lock go would
    /// otherwise take it again at once, round after round. The worker yields while one waits.
    [[nodiscard]] std::unique_lock<std::mutex> pause_execution_promptly() {
        pause_waiters_.fetch_add(1, std::memory_order_acq_rel);
        std::unique_lock<std::mutex> lock(execution_mutex_);
        pause_waiters_.fetch_sub(1, std::memory_order_acq_rel);
        return lock;
    }

    /// While a group is open on this thread, this executor's submissions are held back and join
    /// the queue together when it closes, in one step, so admission sees a batch (a decision's
    /// rows) whole and prefills its rows together. Pausing execution did that before, but a busy
    /// worker takes the execution lock again at once, so a submission that waited on it arrived
    /// only when the engine had gone idle -- one decision at a time (#14).
    class SubmissionGroup {
    public:
        explicit SubmissionGroup(ConcurrentExecutor& owner)
            : owner_(owner), previous_(std::exchange(open_group_, this)) {}
        ~SubmissionGroup() {
            assert(open_group_ == this && "submission groups close in the order they opened");
            open_group_ = previous_;
            owner_.enqueue_group(held_);
        }
        SubmissionGroup(const SubmissionGroup&)            = delete;
        SubmissionGroup& operator=(const SubmissionGroup&) = delete;

    private:
        friend class ConcurrentExecutor;
        ConcurrentExecutor& owner_;
        SubmissionGroup* previous_;
        std::vector<std::shared_ptr<Request>> held_;
    };
    [[nodiscard]] SubmissionGroup open_group() { return SubmissionGroup(*this); }
    /// Give back what idling holds: every retained (prefix-cache) lane is evicted, so an
    /// elastic pool's granules can go back. Runs between rounds; the scheduler calls it on an
    /// idle model before it would sleep one.
    void shrink_kv() {
        auto paused = pause_execution();
        // Adapter updates may drain only that adapter while other lanes remain
        // active. Archived state must be invalidated independently of idle lanes.
        instance_.program->evict_archived_prefixes();
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            bool evictable = false;
            if constexpr (requires { instance_.program->has_evictable_retained_lane(lane); }) {
                evictable = instance_.program->has_evictable_retained_lane(lane);
            } else {
                evictable = instance_.program->has_retained_lane(lane);
            }
            if (slots_[lane] == nullptr && evictable) {
                instance_.program->evict_retained_lane(lane);
                invalidate_lane_plans(lane);
            }
        }
        instance_.program->kv_settle();
        refresh_control_snapshots_locked();
    }

    /// Freeze, resume, or cancel one lane by the id the server logs (`[req N]`).
    /// These wait until the worker reaches a round boundary. They do not change
    /// which request preemption selects.
    LaneControlStatus freeze_logged_lane(std::uint64_t id, std::string directory, bool hold) {
        return submit_lane_op(LaneControlOp::Kind::Freeze, id, std::move(directory), hold);
    }
    LaneControlStatus resume_logged_lane(std::uint64_t id) {
        return submit_lane_op(LaneControlOp::Kind::Resume, id, {});
    }
    LaneControlStatus cancel_logged_lane(std::uint64_t id) {
        return submit_lane_op(LaneControlOp::Kind::Cancel, id, {});
    }

    [[nodiscard]] static std::int64_t epoch_ms_now() noexcept {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::system_clock::now().time_since_epoch())
            .count();
    }

    [[nodiscard]] static control::SessionSnapshot
    to_session_snapshot(const family::ControlProgramSession& src) {
        control::SessionSnapshot out;
        out.session_id     = src.session_id;
        out.state          = src.state;
        out.token_count    = src.token_count;
        out.vram_bytes     = src.vram_bytes;
        out.host_bytes     = src.host_bytes;
        out.disk_bytes     = src.disk_bytes;
        out.last_active_ms = src.last_active_ms;
        out.priority       = src.priority;
        return out;
    }

    [[nodiscard]] static family::ControlTierTarget
    to_family_tier_target(control::TierTarget target) noexcept {
        switch (target) {
        case control::TierTarget::Host: return family::ControlTierTarget::Host;
        case control::TierTarget::Disk: return family::ControlTierTarget::Disk;
        case control::TierTarget::Vram: return family::ControlTierTarget::Vram;
        case control::TierTarget::All:
        case control::TierTarget::None:
        default: return family::ControlTierTarget::All;
        }
    }

    /// Non-blocking cached telemetry snapshot (`queue_mutex_` + leaf `control_snapshot_mutex_`, zero execution pause).
    [[nodiscard]] control::TelemetrySnapshot control_telemetry(std::uint64_t logical_max_context) const {
        bool is_asleep = false;
        std::uint32_t active = 0;
        std::uint32_t queued = 0;
        {
            std::lock_guard lock(queue_mutex_);
            is_asleep = asleep_;
            queued    = static_cast<std::uint32_t>(pending_.size());
            for (const auto& kv : live_requests_) {
                if (kv.second != nullptr && kv.second->admitted_flag.load(std::memory_order_acquire)) {
                    ++active;
                }
            }
        }
        if (is_asleep) {
            control::TelemetrySnapshot out;
            out.max_num_seqs    = max_concurrency_;
            out.max_model_len   = logical_max_context;
            out.active_lanes    = active;
            out.queued_requests = queued;
            return out;
        }
        control::TelemetrySnapshot out;
        {
            std::lock_guard lock(control_snapshot_mutex_);
            out = cached_control_telemetry_;
        }
        if (logical_max_context != 0) { out.max_model_len = logical_max_context; }
        out.active_lanes    = active;
        out.queued_requests = queued;
        return out;
    }

    /// Non-blocking cached session snapshot (`queue_mutex_` + leaf `control_snapshot_mutex_`, zero execution pause).
    [[nodiscard]] std::vector<control::SessionSnapshot> control_sessions() const {
        {
            std::lock_guard lock(queue_mutex_);
            if (asleep_) { return {}; }
        }
        std::lock_guard lock(control_snapshot_mutex_);
        return cached_control_sessions_;
    }

    /// Queue-only inspection (`queue_mutex_` only, zero execution pause).
    [[nodiscard]] std::vector<control::RequestSnapshot> control_requests() const {
        std::vector<control::RequestSnapshot> out;
        std::vector<control::PriorityArrivalKey> keys;
        {
            std::lock_guard lock(queue_mutex_);
            out.reserve(live_requests_.size());
            keys.reserve(live_requests_.size());
            for (const auto& kv : live_requests_) {
                const auto& req = kv.second;
                if (req == nullptr) { continue; }
                const std::int32_t prio = req->priority.load(std::memory_order_acquire);
                control::RequestSnapshot item;
                item.request_id       = public_request_id(*req);
                item.session_id       = req->session_id;
                item.priority         = prio;
                item.state            = req->admitted_flag.load(std::memory_order_acquire) ? "running" : "queued";
                item.prompt_tokens    = req->prompt_summary.prompt_tokens;
                item.generated_tokens = req->generated_count.load(std::memory_order_acquire);
                out.push_back(std::move(item));
                keys.push_back(control::PriorityArrivalKey{prio, req->id});
            }
        }
        std::vector<std::size_t> order(out.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            return control::priority_arrival_before(keys[a], keys[b]);
        });
        std::vector<control::RequestSnapshot> sorted;
        sorted.reserve(out.size());
        for (const std::size_t idx : order) { sorted.push_back(std::move(out[idx])); }
        return sorted;
    }

    /// Queue-only priority update (`queue_mutex_` only).
    [[nodiscard]] control::PriorityUpdateResult
    control_set_request_priority(std::uint64_t request_id, std::int32_t priority) {
        control::PriorityUpdateResult out;
        std::shared_ptr<Request> match;
        {
            std::lock_guard lock(queue_mutex_);
            for (const auto& kv : live_requests_) {
                const auto& req = kv.second;
                if (req == nullptr) { continue; }
                if (req->options.execution.logged_request_id == request_id) {
                    match = req;
                    break;
                }
                if (match == nullptr && logged_id_matches(*req, request_id)) {
                    match = req;
                }
            }
            if (match == nullptr) {
                out.http_status = 404;
                out.ok          = false;
                out.error       = "request not found or already completed";
                out.error_code  = "request_not_found";
                return out;
            }
            match->priority.store(priority, std::memory_order_release);
        }
        if (!match->session_id.empty()) {
            std::lock_guard lock(control_snapshot_mutex_);
            for (auto& row : cached_control_sessions_) {
                if (row.session_id == match->session_id) { row.priority = priority; }
            }
        }
        control_snapshot_dirty_.store(true, std::memory_order_release);
        queue_cv_.notify_all();
        control::RequestSnapshot item;
        item.request_id       = public_request_id(*match);
        item.session_id       = match->session_id;
        item.priority         = priority;
        item.state            = match->admitted_flag.load(std::memory_order_acquire) ? "running" : "queued";
        item.prompt_tokens    = match->prompt_summary.prompt_tokens;
        item.generated_tokens = match->generated_count.load(std::memory_order_acquire);
        out.request           = std::move(item);
        return out;
    }

    /// Queue/config-only QoS inspection (`qos_mutex_` + `queue_mutex_` separately, zero execution pause).
    [[nodiscard]] control::QosSnapshot control_qos() const {
        control::QosConfig cfg;
        {
            std::lock_guard lock(qos_mutex_);
            cfg = qos_config_;
        }
        return build_qos_snapshot(cfg);
    }

    /// Update orchestrator-configured in-batch QoS isolation policy dynamically.
    [[nodiscard]] control::QosUpdateResult control_set_qos(const control::QosConfig& next) {
        if (next.background_decode_stride == 0) {
            return {400, false, "background_decode_stride must be >= 1",
                    "invalid_background_decode_stride", control_qos()};
        }
        if (next.background_prefill_chunk_cap &&
            *next.background_prefill_chunk_cap < control::kMinQosBackgroundPrefillChunkCap) {
            return {400, false, "background_prefill_chunk_cap must be >= 64 when set",
                    "invalid_background_prefill_chunk_cap", control_qos()};
        }
        {
            std::lock_guard lock(qos_mutex_);
            qos_config_ = next;
            qos_enabled_.store(next.enabled(), std::memory_order_release);
        }
        queue_cv_.notify_all();
        return {200, true, {}, {}, build_qos_snapshot(next)};
    }

    [[nodiscard]] control::SessionActionResult
    control_park_session(const std::string& session_id, control::TierTarget target, bool preempt) {
        if (session_id.empty()) {
            return {400, false, "session_id is required", "invalid_session_id", {}, {}};
        }
        if (target != control::TierTarget::Host && target != control::TierTarget::Disk) {
            return {400, false, "park target must be 'host' or 'disk'", "invalid_target", {}, {}};
        }
        std::shared_future<control::SessionActionResult> deferred_future;
        {
            auto paused = pause_execution_promptly();
            {
                std::lock_guard lock(queue_mutex_);
                if (asleep_ || stopping_ || failed_) {
                    return {503, false, "inference engine is unavailable or asleep", "engine_unavailable", {}, {}};
                }
            }
            std::optional<std::uint32_t> running_lane;
            for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                if (slots_[lane] != nullptr && slots_[lane]->session_id == session_id) {
                    running_lane = lane;
                    break;
                }
            }
            if (running_lane) {
                const auto& req = slots_[*running_lane];
                if (!preempt) {
                    return {409,
                            false,
                            "session is currently running; pass preempt=true to stop and park",
                            "session_running",
                            {},
                            public_request_id(*req)};
                }
                if (req->decode_ready && instance_.program->control_needs_terminal_dflash_sync(*running_lane)) {
                    if (req->pending_terminal_park.active && req->pending_terminal_park.promise) {
                        return {409, false, "session park already in progress", "park_in_progress", {},
                                public_request_id(*req)};
                    }
                    auto prom = std::make_shared<std::promise<control::SessionActionResult>>();
                    deferred_future = prom->get_future().share();
                    req->pending_terminal_park.active      = true;
                    req->pending_terminal_park.target      = target;
                    req->pending_terminal_park.promise     = std::move(prom);
                } else {
                    const auto fam_target = to_family_tier_target(target);
                    auto prog_res = instance_.program->control_park_lane(
                        *running_lane, session_id, fam_target,
                        req->priority.load(std::memory_order_acquire), epoch_ms_now());
                    if (!prog_res.ok) {
                        return {prog_res.http_status, false, prog_res.error, prog_res.error_code, {},
                                public_request_id(*req)};
                    }
                    req->cancelled.store(true, std::memory_order_release);
                    if (prefill_lanes_.contains(*running_lane)) { release_prefill_owner(*running_lane); }
                    complete_cancelled(req);
                    remove_completed_slot(*running_lane);
                    pages_released_ = true;
                    publish_runtime_stats();
                    refresh_control_snapshots_locked();
                    queue_cv_.notify_all();
                    control::SessionActionResult out;
                    out.http_status = prog_res.http_status;
                    out.ok          = prog_res.ok;
                    if (prog_res.session) { out.session = to_session_snapshot(*prog_res.session); }
                    return out;
                }
            } else {
                const auto prog_res = instance_.program->control_park_session(
                    session_id, to_family_tier_target(target));
                for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                    invalidate_lane_plans(lane);
                }
                if (prog_res.ok) {
                    pages_released_ = true;
                    publish_runtime_stats();
                    queue_cv_.notify_all();
                }
                refresh_control_snapshots_locked();
                control::SessionActionResult out;
                out.http_status = prog_res.http_status;
                out.ok          = prog_res.ok;
                out.error       = prog_res.error;
                out.error_code  = prog_res.error_code;
                if (prog_res.session) { out.session = to_session_snapshot(*prog_res.session); }
                return out;
            }
        }
        queue_cv_.notify_all();
        return deferred_future.get();
    }

    [[nodiscard]] control::SessionActionResult
    control_thaw_session(const std::string& session_id, control::TierTarget target) {
        if (session_id.empty()) {
            return {400, false, "session_id is required", "invalid_session_id", {}, {}};
        }
        if (target != control::TierTarget::Host && target != control::TierTarget::Vram) {
            return {400, false, "thaw target must be 'host' or 'vram'", "invalid_target", {}, {}};
        }
        auto paused = pause_execution_promptly();
        {
            std::lock_guard lock(queue_mutex_);
            if (asleep_ || stopping_ || failed_) {
                return {503, false, "inference engine is unavailable or asleep", "engine_unavailable", {}, {}};
            }
        }
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (slots_[lane] != nullptr && slots_[lane]->session_id == session_id) {
                return {409,
                        false,
                        "session is currently running",
                        "session_running",
                        {},
                        public_request_id(*slots_[lane])};
            }
        }
        const auto prog_res = instance_.program->control_thaw_session(
            session_id, to_family_tier_target(target));
        if (prog_res.ok && target == control::TierTarget::Vram) {
            for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                invalidate_lane_plans(lane);
            }
        }
        publish_runtime_stats();
        refresh_control_snapshots_locked();
        control::SessionActionResult out;
        out.http_status = prog_res.http_status;
        out.ok          = prog_res.ok;
        out.error       = prog_res.error;
        out.error_code  = prog_res.error_code;
        if (prog_res.session) { out.session = to_session_snapshot(*prog_res.session); }
        return out;
    }

    void reclaim_idle_transient_vram() {
        auto paused = pause_execution_promptly();
        {
            std::lock_guard lock(queue_mutex_);
            if (asleep_ || stopping_ || failed_) { return; }
        }
        if constexpr (requires { instance_.program->reclaim_idle_transient_vram(); }) {
            instance_.program->reclaim_idle_transient_vram();
        }
        refresh_control_snapshots_locked();
        control_snapshot_settled_idle_ = true;
    }

    [[nodiscard]] control::PrefixCacheClearResult
    control_clear_prefix_cache(control::TierTarget tier) {
        if (tier != control::TierTarget::Vram && tier != control::TierTarget::Host &&
            tier != control::TierTarget::Disk && tier != control::TierTarget::All) {
            return {400, false, "tier must be 'vram', 'host', 'disk', or 'all'",
                    "invalid_target", "all", 0, 0, 0, 0};
        }
        auto paused = pause_execution_promptly();
        {
            std::lock_guard lock(queue_mutex_);
            if (asleep_ || stopping_ || failed_) {
                return {503, false, "inference engine is unavailable or asleep",
                        "engine_unavailable", "all", 0, 0, 0, 0};
            }
        }
        control::PrefixCacheClearResult out;
        switch (tier) {
        case control::TierTarget::Vram: out.tier = "vram"; break;
        case control::TierTarget::Host: out.tier = "host"; break;
        case control::TierTarget::Disk: out.tier = "disk"; break;
        case control::TierTarget::All:
        default: out.tier = "all"; break;
        }
        if constexpr (requires {
                          instance_.program->control_clear_prefix_cache(
                              to_family_tier_target(tier));
                      }) {
            const auto prog_res =
                instance_.program->control_clear_prefix_cache(to_family_tier_target(tier));
            out.http_status          = prog_res.http_status;
            out.ok                   = prog_res.ok;
            out.error                = prog_res.error;
            out.error_code           = prog_res.error_code;
            out.cleared_vram_pages   = prog_res.cleared_vram_pages;
            out.cleared_vram_tokens  = prog_res.cleared_vram_tokens;
            out.cleared_host_entries = prog_res.cleared_host_entries;
            out.cleared_disk_entries = prog_res.cleared_disk_entries;
        } else {
            if (tier == control::TierTarget::Vram || tier == control::TierTarget::All) {
                for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                    if (slots_[lane] == nullptr &&
                        instance_.program->has_evictable_retained_lane(lane)) {
                        instance_.program->evict_retained_lane(lane);
                    }
                }
                if constexpr (requires(typename Package::Program& p) { p.drop_shared_prefixes(); }) {
                    instance_.program->drop_shared_prefixes();
                }
                instance_.program->kv_settle();
                bool any_lane_active = false;
                for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                    if (slots_[lane] != nullptr) {
                        any_lane_active = true;
                        break;
                    }
                }
                if (!any_lane_active) {
                    if constexpr (requires { instance_.program->reclaim_idle_transient_vram(); }) {
                        instance_.program->reclaim_idle_transient_vram();
                    }
                }
            }
        }
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            invalidate_lane_plans(lane);
        }
        note_pages_released();
        publish_runtime_stats();
        refresh_control_snapshots_locked();
        queue_cv_.notify_all();
        return out;
    }

    [[nodiscard]] control::SessionActionResult
    control_evict_session(const std::string& session_id, control::TierTarget tier, bool force) {
        if (session_id.empty()) {
            return {400, false, "session_id is required", "invalid_session_id", {}, {}};
        }
        auto paused = pause_execution_promptly();
        {
            std::lock_guard lock(queue_mutex_);
            if (asleep_ || stopping_ || failed_) {
                return {503, false, "inference engine is unavailable or asleep", "engine_unavailable", {}, {}};
            }
        }
        bool cancelled_running = false;
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            const auto req = slots_[lane];
            if (req == nullptr || req->session_id != session_id) { continue; }
            if (!force) {
                return {409,
                        false,
                        "session is currently running; pass force=true or cancel request first",
                        "session_running",
                        {},
                        public_request_id(*req)};
            }
            if (tier == control::TierTarget::Vram || tier == control::TierTarget::All) {
                req->cancelled.store(true, std::memory_order_release);
                instance_.program->abort_lane(lane);
                if (prefill_lanes_.contains(lane)) { release_prefill_owner(lane); }
                complete_cancelled(req);
                remove_completed_slot(lane);
                instance_.program->kv_settle();
                pages_released_   = true;
                cancelled_running = true;
            } else {
                return {409,
                        false,
                        "cannot keep running session while partially evicting host/disk; cancel or use tier=all",
                        "session_running",
                        {},
                        public_request_id(*req)};
            }
        }
        const auto prog_res = instance_.program->control_evict_session(
            session_id, to_family_tier_target(tier));
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            invalidate_lane_plans(lane);
        }
        publish_runtime_stats();
        refresh_control_snapshots_locked();
        queue_cv_.notify_all();
        if (cancelled_running && !prog_res.ok && prog_res.http_status == 404) {
            return {200, true, "", "", {}, {}};
        }
        control::SessionActionResult out;
        out.http_status = prog_res.http_status;
        out.ok          = prog_res.ok;
        out.error       = prog_res.error;
        out.error_code  = prog_res.error_code;
        if (prog_res.session) { out.session = to_session_snapshot(*prog_res.session); }
        return out;
    }

    [[nodiscard]] control::CancelRequestResult
    control_cancel_request(std::uint64_t request_id, control::TierTarget park_target) {
        if (park_target != control::TierTarget::None && park_target != control::TierTarget::Host &&
            park_target != control::TierTarget::Disk) {
            return {400, false, "park parameter must be 'host', 'disk', or 'none'",
                    "invalid_park_target", request_id, "", "", false, {}};
        }
        std::shared_future<control::SessionActionResult> deferred_future;
        std::string deferred_session;
        std::uint64_t resolved_id = request_id;
        {
            auto paused = pause_execution_promptly();
            std::shared_ptr<Request> pending_match;
            {
                std::lock_guard lock(queue_mutex_);
                if (asleep_ || stopping_ || failed_) {
                    return {503, false, "inference engine is unavailable or asleep",
                            "engine_unavailable", request_id, "", "", false, {}};
                }
                for (auto it = pending_.begin(); it != pending_.end(); ++it) {
                    if (*it && logged_id_matches(**it, request_id)) {
                        pending_match = *it;
                        if (pending_match->options.execution.logged_request_id == request_id) {
                            pending_.erase(it);
                            break;
                        }
                    }
                }
                if (pending_match && pending_match->options.execution.logged_request_id != request_id) {
                    const auto it = std::find(pending_.begin(), pending_.end(), pending_match);
                    if (it != pending_.end()) { pending_.erase(it); }
                }
            }
            if (pending_match) {
                resolved_id = public_request_id(*pending_match);
                pending_match->cancelled.store(true, std::memory_order_release);
                clear_protection_if_head(pending_match);
                complete_cancelled(pending_match);
                publish_runtime_stats();
                refresh_control_snapshots_locked();
                queue_cv_.notify_all();
                return {200, true, "", "", resolved_id, pending_match->session_id, "queued", false, {}};
            }

            const auto hits = find_logged_lanes(request_id);
            if (hits.empty()) {
                return {404, false, "request not found or already completed", "request_not_found",
                        request_id, "", "", false, {}};
            }
            const std::uint32_t lane = hits.front().lane;
            const auto req           = hits.front().request;
            resolved_id              = public_request_id(*req);

            if (park_target == control::TierTarget::None) {
                req->cancelled.store(true, std::memory_order_release);
                instance_.program->abort_lane(lane);
                if (prefill_lanes_.contains(lane)) { release_prefill_owner(lane); }
                complete_cancelled(req);
                remove_completed_slot(lane);
                instance_.program->kv_settle();
                pages_released_ = true;
                publish_runtime_stats();
                refresh_control_snapshots_locked();
                queue_cv_.notify_all();
                return {200, true, "", "", resolved_id, req->session_id, "running", false, {}};
            }

            if (req->decode_ready && instance_.program->control_needs_terminal_dflash_sync(lane)) {
                if (req->pending_terminal_park.active && req->pending_terminal_park.promise) {
                    return {409, false, "session park already in progress", "park_in_progress",
                            resolved_id, req->session_id, "running", false, {}};
                }
                auto prom = std::make_shared<std::promise<control::SessionActionResult>>();
                deferred_future  = prom->get_future().share();
                deferred_session = req->session_id;
                req->pending_terminal_park.active  = true;
                req->pending_terminal_park.target  = park_target;
                req->pending_terminal_park.promise = std::move(prom);
            } else {
                const auto prog_res = instance_.program->control_park_lane(
                    lane, req->session_id, to_family_tier_target(park_target),
                    req->priority.load(std::memory_order_acquire), epoch_ms_now());
                if (!prog_res.ok) {
                    return {prog_res.http_status, false, prog_res.error, prog_res.error_code,
                            resolved_id, req->session_id, "running", false, {}};
                }
                req->cancelled.store(true, std::memory_order_release);
                if (prefill_lanes_.contains(lane)) { release_prefill_owner(lane); }
                complete_cancelled(req);
                remove_completed_slot(lane);
                pages_released_ = true;
                publish_runtime_stats();
                refresh_control_snapshots_locked();
                queue_cv_.notify_all();
                control::CancelRequestResult out{200, true, "", "", resolved_id,
                                                 req->session_id, "running", true, {}};
                if (prog_res.session) { out.session = to_session_snapshot(*prog_res.session); }
                return out;
            }
        }
        queue_cv_.notify_all();
        const auto parked_res = deferred_future.get();
        return {parked_res.http_status, parked_res.ok, parked_res.error, parked_res.error_code,
                resolved_id, deferred_session, "running", parked_res.ok, parked_res.session};
    }

    [[nodiscard]] bool any_active_lane() const {
        std::lock_guard lock(queue_mutex_);
        if (!pending_.empty()) { return true; }
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (slots_[lane] != nullptr) { return true; }
        }
        return false;
    }

    ~ConcurrentExecutor() noexcept {
        {
            std::lock_guard lock(queue_mutex_);
            stopping_ = true;
        }
        queue_cv_.notify_all();
        if (worker_.joinable()) { worker_.join(); }
    }

    ConcurrentExecutor(const ConcurrentExecutor&)            = delete;
    ConcurrentExecutor& operator=(const ConcurrentExecutor&) = delete;

    class Submission {
    public:
        Submission() noexcept = default;

        ~Submission() { reset(); }

        Submission(Submission&& other) noexcept
            : owner_(std::exchange(other.owner_, nullptr)), request_(std::move(other.request_)) {}

        Submission& operator=(Submission&& other) noexcept {
            if (this != &other) {
                reset();
                owner_   = std::exchange(other.owner_, nullptr);
                request_ = std::move(other.request_);
            }
            return *this;
        }

        Submission(const Submission&)            = delete;
        Submission& operator=(const Submission&) = delete;

        GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) {
            if (owner_ == nullptr || request_ == nullptr) {
                throw std::logic_error("concurrent submission is empty");
            }
            ConcurrentExecutor* owner = std::exchange(owner_, nullptr);
            return owner->wait_for_request(std::exchange(request_, nullptr), sink, cancellation);
        }

    private:
        Submission(ConcurrentExecutor& owner, std::shared_ptr<Request> request) noexcept
            : owner_(&owner), request_(std::move(request)) {}

        void reset() noexcept {
            if (owner_ != nullptr && request_ != nullptr) {
                owner_->abandon_request(std::move(request_));
            }
            owner_ = nullptr;
        }

        ConcurrentExecutor* owner_ = nullptr;
        std::shared_ptr<Request> request_;

        friend class ConcurrentExecutor;
    };

    Submission submit(family::PreparedPrompt prompt, PromptSummary prompt_summary,
                      double prepare_seconds, ResolvedRequestOptions options,
                      Clock::time_point pending_deadline = {}, std::shared_ptr<void> lifetime = {}) {
        const Clock::time_point submitted = Clock::now();
        if (pending_deadline == Clock::time_point{}) {
            pending_deadline = submitted + pending_timeout_;
        }
        if (submitted >= pending_deadline) {
            throw RequestError(RequestErrorKind::QueueTimeout,
                               "inference request expired before submission");
        }

        std::uint64_t request_id = 0;
        // A reserved place is already counted in outstanding_ (reserve()), and goes back to its
        // reservation rather than to the queue.
        const std::shared_ptr<SubmissionReservation> reservation =
            options.execution.reservation && options.execution.reservation->issuer() == this &&
                    options.execution.reservation->take()
                ? options.execution.reservation : nullptr;
        // Another executor's places, or none left: this request takes an ordinary place, and
        // keeps no reference to places it does not use.
        if (!reservation) { options.execution.reservation.reset(); }
        {
            std::lock_guard lock(queue_mutex_);
            if (!accepting_ || stopping_ || failed_) {
                if (reservation) { reservation->give_back(); }
                if (!accepting_) {
                    throw RequestError(RequestErrorKind::Unavailable,
                                       "the model is asleep; wake it with POST /wake_up");
                }
                throw RequestError(RequestErrorKind::Unavailable,
                                   "inference engine is unavailable");
            }
            if (!reservation) {
                // The places the oldest waiting reservation needs are spoken for.
                const std::size_t spoken = reservation_waiters_.empty() ? 0 : reservation_waiters_.front().count;
                if (outstanding_ + spoken >= max_outstanding_) {
                    throw RequestError(RequestErrorKind::Overloaded, "inference request queue is full");
                }
                ++outstanding_;
            }
            request_id = next_request_id_++;
        }

        std::shared_ptr<Request> request;
        bool grouped = false;
        try {
            auto output = instance_.loaded->frontend.make_output_session(prompt, options.stop,
                                                                         options.output);
            request = std::make_shared<Request>(request_id, std::move(prompt), std::move(output),
                                                prompt_summary, prepare_seconds, std::move(options),
                                                pending_deadline, submitted, std::move(lifetime));
            if (const auto* ctrl = control::ScopedSubmitControl::current(); ctrl != nullptr) {
                request->priority.store(ctrl->priority, std::memory_order_relaxed);
                request->session_id = ctrl->session_id;
            }
            request->submitted_epoch_ms = epoch_ms_now();
            request->place = reservation;
            for (SubmissionGroup* group = open_group_; group != nullptr && !grouped; group = group->previous_) {
                if (&group->owner_ == this) {
                    group->held_.push_back(request); // joins the queue with its group
                    grouped = true;
                }
            }
        } catch (...) {
            if (reservation) { reservation->give_back(); } else { release_reserved_capacity(); }
            throw;
        }
        if (grouped) { return Submission(*this, std::move(request)); }
        std::size_t submit_prompt_tokens = 0;
        {
            std::lock_guard lock(queue_mutex_);
            if (stopping_ || failed_) {
                if (reservation) {
                    reservation->give_back();
                } else {
                    --outstanding_;
                }
                throw RequestError(RequestErrorKind::Unavailable,
                                   "inference engine is unavailable");
            }
            submit_prompt_tokens = request->prompt_summary.prompt_tokens;
            pending_.push_back(request);
            live_requests_.emplace(request->id, request);
        }
        queue_cv_.notify_one();
        prefetch_elastic_regions_async(device_, submit_prompt_tokens);
        return Submission(*this, std::move(request));
    }

    [[nodiscard]] MemorySummary memory_summary() const {
        std::scoped_lock lock(execution_mutex_);
        MemorySummary out                      = instance_.program->memory_summary();
        out.request_transient                  = instance_.request_memory.summary();
        const KvCapacityResolution& resolution = instance_.kv_capacity_resolution;
        out.kv_capacity_mode                   = resolution.mode;
        out.kv_capacity_page_groups            = resolution.main_page_groups;
        out.kv_capacity_max_page_groups        = resolution.maximum_main_page_groups;
        out.minimum_runtime_reservation_bytes  = resolution.minimum_runtime_reservation_bytes;
        out.kv_capacity_increment_bytes        = resolution.bytes_per_additional_main_page_group;
        out.runtime_reservation_bytes          = resolution.runtime_reservation_bytes;
        out.available_after_weights_bytes      = resolution.available_after_weights_bytes;
        out.available_after_startup_bytes      = resolution.available_after_startup_bytes;
        out.kv_capacity_headroom_bytes         = resolution.automatic_headroom_bytes;
        out.planned_slack_bytes                = resolution.planned_slack_bytes;
        return out;
    }

    [[nodiscard]] RuntimeStats runtime_stats() const {
        RuntimeStats stats;
        {
            std::lock_guard lock(stats_mutex_);
            stats = published_stats_;
        }
        // Read live: callers wait in reserve() while the worker, which publishes, may be idle.
        std::lock_guard lock(queue_mutex_);
        stats.reserving_requests = static_cast<std::uint32_t>(reservation_waiters_.size());
        return stats;
    }

    [[nodiscard]] std::vector<LaneSnapshot> list_lanes() const {
        std::vector<LaneSnapshot> published;
        {
            std::lock_guard lock(stats_mutex_);
            published = published_lanes_;
        }
        std::vector<LaneSnapshot> out;
        out.reserve(published.size());
        // Waiting rows in the snapshot are a round behind. Pending is read live so a
        // request shows up as soon as it is queued, and is not listed twice.
        for (const LaneSnapshot& row : published) {
            if (row.state != "waiting") { out.push_back(row); }
        }
        std::lock_guard lock(queue_mutex_);
        for (const auto& waiting : pending_) {
            if (waiting != nullptr) { out.push_back(lane_snapshot(*waiting, "waiting")); }
        }
        return out;
    }

    /// False once the worker loop has ended on a fatal error: every request from then on is
    /// refused, so the server reports itself unhealthy and exits (see `Engine::healthy`).
    [[nodiscard]] bool worker_alive() const {
        std::lock_guard lock(queue_mutex_);
        return !failed_;
    }

    void reset_memory_peaks() noexcept {
        try {
            std::scoped_lock lock(execution_mutex_);
            instance_.program->reset_memory_peaks();
            instance_.request_memory.reset_peak();
        } catch (...) {}
    }

    /// Queue places taken for submissions that follow (Engine::reserve_submissions): a
    /// multi-question decision takes the places its rows will need before its shared prefix runs,
    /// so it never finds the queue full after that prefix has run on the GPU (#14). Waits for the
    /// places until `deadline`, or until `cancelled` says the caller has gone.
    [[nodiscard]] std::shared_ptr<SubmissionReservation>
    reserve(std::uint32_t count, Clock::time_point deadline, const std::function<bool()>& cancelled) {
        class Places final : public SubmissionReservation {
        public:
            explicit Places(ConcurrentExecutor& owner) : owner_(owner) {}
            // Every submission that took a place holds this reservation, so they have all
            // given their places back by now.
            ~Places() override {
                if (count_ != 0) { owner_.release_reserved_capacity(count_); }
            }
            /// The places are counted in outstanding_ from here on (under queue_mutex_).
            void grant(std::uint32_t count) noexcept {
                count_ = count;
                left_.store(count);
            }
            bool take() noexcept override {
                for (std::uint32_t left = left_.load(); left != 0;) {
                    if (left_.compare_exchange_weak(left, left - 1)) { return true; }
                }
                return false;
            }
            void give_back() noexcept override { left_.fetch_add(1); }
            const void* issuer() const noexcept override { return &owner_; }

        private:
            ConcurrentExecutor& owner_;
            std::uint32_t count_ = 0;
            std::atomic<std::uint32_t> left_{0};
        };
        if (count == 0 || count > max_outstanding_) {
            throw RequestError(RequestErrorKind::Overloaded, "inference request queue is too small");
        }
        // Allocated first, so nothing can fail between counting the places and handing them out.
        auto places = std::make_shared<Places>(*this);
        std::unique_lock lock(queue_mutex_);
        // First come, first served: only the oldest waiting reservation may take places, and the
        // places it waits for are spoken for (submit), so a stream of single requests cannot
        // starve it.
        const std::uint64_t ticket = next_reservation_ticket_++;
        reservation_waiters_.push_back(ReservationWaiter{ticket, count});
        struct Leave { // leaves the line on every exit, a timeout or a cancel included
            ConcurrentExecutor& owner;
            std::unique_lock<std::mutex>& lock;
            std::uint64_t ticket;
            ~Leave() {
                if (!lock.owns_lock()) { lock.lock(); }
                auto& line = owner.reservation_waiters_;
                line.erase(std::find_if(line.begin(), line.end(),
                                        [&](const ReservationWaiter& w) { return w.ticket == ticket; }));
                owner.places_cv_.notify_all();
            }
        };
        {
            const Leave leave{*this, lock, ticket};
            const auto granted = [&] {
                return reservation_waiters_.front().ticket == ticket && outstanding_ <= max_outstanding_ - count;
            };
            const auto closed = [&] { return !accepting_ || stopping_ || failed_; };
            for (;;) {
                if (!accepting_) {
                    throw RequestError(RequestErrorKind::Unavailable,
                                       "the model is asleep; wake it with POST /wake_up");
                }
                if (stopping_ || failed_) {
                    throw RequestError(RequestErrorKind::Unavailable, "inference engine is unavailable");
                }
                if (granted()) { break; }
                if (Clock::now() >= deadline) {
                    throw RequestError(RequestErrorKind::QueueTimeout,
                                       "inference request expired while waiting for queue places");
                }
                lock.unlock(); // the caller's callback may take its own locks
                const bool gone = cancelled && cancelled();
                lock.lock();
                if (gone) { throw RequestError(RequestErrorKind::Cancelled, "inference request was cancelled"); }
                // Places freed while the callback ran are seen at once: the predicate is checked
                // before waiting.
                places_cv_.wait_for(lock, std::chrono::milliseconds(20), [&] { return granted() || closed(); });
            }
            outstanding_ += count;
            places->grant(count);
        }
        return places;
    }

private:
    /// The id printed as `[req N]`. The executor's own counter is one ahead of that
    /// after the startup warmup consumes the first id, so kv-admission logs use this.
    [[nodiscard]] static std::uint64_t public_request_id(const Request& request) noexcept {
        return request.options.execution.logged_request_id != 0 ? request.options.execution.logged_request_id
                                                                : request.id;
    }

    [[nodiscard]] static LaneSnapshot lane_snapshot(const Request& request, const char* state) {
        LaneSnapshot row;
        row.id                = public_request_id(request);
        row.state             = state;
        row.prompt_tokens     = request.prompt_summary.prompt_tokens;
        row.gen_tokens        = static_cast<std::uint32_t>(request.generated.size());
        row.client_request_id = request.options.execution.client_request_id;
        row.spill_bytes =
            (std::strcmp(state, "frozen") == 0 || std::strcmp(state, "host-spilled") == 0)
                ? request.spill_bytes
                : 0;
        return row;
    }

    void log_file_resume(const Request& request, std::uint32_t lane, const LaneSpillFit& fit) const {
        std::fprintf(stderr,
                     "kv-admission: resuming frozen request %llu on lane %u from its file "
                     "(%u text pages, %u free) without prefill\n",
                     static_cast<unsigned long long>(public_request_id(request)), lane, fit.text_pages,
                     fit.free_text_pages);
    }

    void publish_runtime_stats() {
        RuntimeStats snapshot = cumulative_stats_;
        published_lanes_scratch_.clear();
        {
            std::lock_guard lock(queue_mutex_);
            snapshot.waiting_requests = static_cast<std::uint32_t>(pending_.size());
            for (const auto& waiting : pending_) {
                if (waiting == nullptr) { continue; }
                snapshot.kv_preempted_waiting += waiting->kv_preemptions != 0 ? 1U : 0U;
                published_lanes_scratch_.push_back(lane_snapshot(*waiting, "waiting"));
            }
        }
        snapshot.prefilling_requests = static_cast<std::uint32_t>(prefill_lanes_.size());
        const auto kv                       = instance_.program->kv_occupancy();
        snapshot.kv_pages                   = kv.page_group_count;
        snapshot.kv_pages_entitled          = kv.entitled_pages;
        snapshot.kv_pages_in_use            = kv.pages_in_use;
        snapshot.kv_granule_pages           = kv.granule_pages;
        snapshot.kv_pages_resident_at_granule = kv.resident_pages_at_granule;
        snapshot.kv_pages_mapped            = kv.mapped_pages;
        snapshot.kv_page_bytes              = kv.page_bytes;
        snapshot.kv_window_mapped_pages     = kv.window_mapped_pages;
        snapshot.kv_window_charged_pages    = kv.window_charged_pages;
        snapshot.kv_window_floor_pages      = kv.window_floor_pages;
        snapshot.kv_window_granule_pages    = kv.window_granule_pages;
        snapshot.kv_window_page_bytes       = kv.window_page_bytes;
        snapshot.device_oom_rounds          = device_oom_rounds_;
        snapshot.kv_capacity_pages          = kv.capacity_pages;
        snapshot.kv_on_demand               = kv_on_demand_ ? 1U : 0U;
        if constexpr (kOnDemandCapable) {
            snapshot.kv_growth_refusals = instance_.program->kv_growth_refusals();
        }
        if constexpr (requires(const typename Package::Program& p) { p.prefill_graph_refusals(); }) {
            snapshot.prefill_graph_refusals = instance_.program->prefill_graph_refusals();
            snapshot.prefill_graph_capture_failures = instance_.program->prefill_graph_capture_failures();
        }
        if constexpr (requires(const typename Package::Program& p) { p.host_kv_stats(); }) {
            snapshot.host_kv = instance_.program->host_kv_stats();
        }
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (slots_[lane] == nullptr) { continue; }
            ++snapshot.running_requests;
            if (slots_[lane]->decode_ready) { ++snapshot.decode_ready_requests; }
            const char* state = "prefilling";
            if (slots_[lane]->spill_frozen || !slots_[lane]->spill_dir.empty()) {
                state = "frozen";
            } else if (slots_[lane]->host_kv_spilled) {
                state = "host-spilled";
            } else if (slots_[lane]->decode_ready) {
                state = "running";
            }
            published_lanes_scratch_.push_back(lane_snapshot(*slots_[lane], state));
        }
        std::lock_guard lock(stats_mutex_);
        published_stats_ = snapshot;
        published_lanes_.swap(published_lanes_scratch_);
    }

    GenerationResult wait_for_request(std::shared_ptr<Request> request, OutputSink* sink,
                                      const CancellationView& cancellation) {
        struct ConsumerGuard {
            ConcurrentExecutor* owner;
            std::shared_ptr<Request> request;

            ~ConsumerGuard() { owner->release_consumer(request); }
        } guard{this, request};

        std::exception_ptr caller_error;
        std::vector<OutputDelta> events;
        bool prompt_ready_sent = false;
        for (;;) {
            events.clear();
            bool done = false;
            std::optional<std::uint32_t> prompt_ready;
            {
                std::unique_lock lock(request->mutex);
                request->cv.wait_for(lock, std::chrono::milliseconds(10),
                                     [&] { return request->done || !request->events.empty(); });
                events.swap(request->events);
                done         = request->done;
                prompt_ready = request->prompt_ready;
            }

            if (caller_error == nullptr && sink != nullptr) {
                try {
                    if (prompt_ready && !prompt_ready_sent) {
                        prompt_ready_sent = true;
                        sink->prompt_ready(*prompt_ready);
                    }
                    for (OutputDelta& event : events) {
                        if (event.scores) sink->publish_scores(std::move(*event.scores));
                        else sink->publish(std::move(event));
                    }
                } catch (...) {
                    caller_error = std::current_exception();
                    request->cancelled.store(true, std::memory_order_release);
                    queue_cv_.notify_one();
                }
            }

            if (caller_error == nullptr) {
                try {
                    if (cancellation.requested()) {
                        request->cancelled.store(true, std::memory_order_release);
                        queue_cv_.notify_one();
                    }
                } catch (...) {
                    caller_error = std::current_exception();
                    request->cancelled.store(true, std::memory_order_release);
                    queue_cv_.notify_one();
                }
            }
            if (!done) { continue; }

            if (caller_error != nullptr) { std::rethrow_exception(caller_error); }
            std::lock_guard lock(request->mutex);
            if (request->error != nullptr) { std::rethrow_exception(request->error); }
            return std::move(request->result);
        }
    }

    struct Request {
        Request(std::uint64_t request_identity, family::PreparedPrompt input,
                family::OutputSession output_session, PromptSummary summary,
                double frontend_seconds, ResolvedRequestOptions request_options,
                Clock::time_point limit, Clock::time_point submit_time, std::shared_ptr<void> execution_lifetime)
            : id(request_identity), prompt(std::move(input)), output(std::move(output_session)),
              prompt_summary(summary), prepare_seconds(frontend_seconds),
              options(std::move(request_options)), deadline(limit), submitted(submit_time),
              lifetime(std::move(execution_lifetime)) {}

        const std::uint64_t id;
        family::PreparedPrompt prompt;
        family::OutputSession output;
        PromptSummary prompt_summary;
        double prepare_seconds = 0.0;
        ResolvedRequestOptions options;
        Clock::time_point deadline;
        Clock::time_point submitted;
        std::optional<Clock::time_point> admitted; ///< first given a lane
        std::shared_ptr<void> lifetime;
        std::optional<Clock::time_point> first_token;
        std::optional<GenerationBudget> budget;
        std::optional<BeginSummary> begin;
        std::vector<TokenId> generated;
        /// One per entry of `generated`, from the round that sampled it. A route
        /// that does not produce them contributes nothing, so this is either empty
        /// or exactly as long as `generated` -- never partly filled, which would
        /// silently misalign a client reading the two together.
        std::vector<float> generated_logprobs;
        /// Runs of {first index into `generated`, adapter version}; see GenerationResult.
        std::vector<std::array<std::uint32_t, 2>> lora_versions;
        std::size_t scores_published = 0;
        bool prompt_scores_published = false;
        std::string content;
        std::string reasoning;
        std::string tool_content;
        std::optional<std::uint32_t> lane;
        std::atomic<bool> cancelled{false};
        std::atomic<std::int32_t> priority{0};
        std::string session_id;
        std::int64_t submitted_epoch_ms = 0;
        std::atomic<std::uint32_t> generated_count{0};
        std::atomic<bool> admitted_flag{false};
        struct PendingTerminalPark {
            bool active = false;
            control::TierTarget target = control::TierTarget::Host;
            std::shared_ptr<std::promise<control::SessionActionResult>> promise;
        };
        PendingTerminalPark pending_terminal_park;
        bool decode_ready = false;
        /// The prompt's prefix-cache reuse, published under `mutex` when its prefill completes
        /// so the consumer thread can hand it to the sink before the first output.
        std::optional<std::uint32_t> prompt_ready;

        // --kv-admission ondemand. The prompt as it arrived, kept while the request may be
        // preempted (its media payloads too): a resume prefills it again followed by what was
        // generated. Times preempted, and the timings and speculative counts of the lanes it
        // ran on before, which its result adds up.
        bool kv_preemptable = false;
        std::optional<family::PreparedPrompt> kv_original_prompt;
        /// Bytes of prepared media `kv_original_prompt` keeps alive (they count against the
        /// frontend's --media-live-mib budget until the request completes).
        std::size_t kv_retained_media = 0;
        std::uint32_t kv_preemptions = 0;
        std::optional<GenerationTimings> kv_carried_timings;
        std::optional<SpeculativeStats> kv_carried_speculative;

        /// Named file snapshot (<dir>/<id>). Empty until a freeze accepts the lane.
        std::string spill_dir;
        bool spill_frozen = false;
        /// A file restore failed. Auto-resume waits until some other completion
        /// frees pages, so a broken snapshot is not retried every round. The
        /// file stays. A caller asking to resume clears this and tries once.
        bool spill_restore_hold = false;
        /// POST /lanes/{id}/freeze {"hold": true}. Empty pages must not wake it.
        /// Cleared only when an explicit resume starts the file restore.
        bool spill_hold = false;
        std::uint64_t spill_bytes = 0;
        std::uint32_t spill_saved_main    = 0;
        std::uint32_t spill_saved_backend = 0;
        bool host_kv_spilled              = false;

        std::optional<BasePlan> base_plan;
        std::vector<std::optional<Plan>> lane_plans;
        std::vector<std::optional<family::PreparedPrompt>> lane_prompts;
        std::vector<std::uint64_t> lane_plan_versions;
        AdmissionResources admission_resources;
        std::uint64_t remaining_service_work = 0;
        std::optional<Clock::time_point> coalesce_wait_until;
        /// Prompt tokens its prefill has still to compute, and the size class it was staged in
        /// (`stage_prefill`).
        std::uint32_t prefill_remaining      = 0;
        std::uint32_t prefill_class          = 0;
        std::uint64_t backfill_epoch         = 0;
        BackfillClass backfill_class         = BackfillClass::None;

        std::mutex mutex;
        std::condition_variable cv;
        std::vector<OutputDelta> events;
        GenerationResult result;
        std::exception_ptr error;
        bool done              = false;
        bool consumer_released = false;
        bool capacity_released = false;
        /// The reservation this request's queue place came from, if any (Engine::reserve_submissions).
        std::shared_ptr<SubmissionReservation> place;
    };

    struct RoundMembership {
        std::array<std::uint32_t, kMaximumBatchColumns> lanes{};
        std::array<RoundBudget, kMaximumBatchColumns> budgets{};
        std::size_t size = 0;

        [[nodiscard]] bool empty() const noexcept { return size == 0; }

        [[nodiscard]] std::span<const std::uint32_t> lane_span() const noexcept {
            return {lanes.data(), size};
        }

        [[nodiscard]] std::span<const RoundBudget> budget_span() const noexcept {
            return {budgets.data(), size};
        }
    };

    struct ActiveAdmissionSet {
        std::vector<ActiveAdmissionSnapshot> requests;
        std::size_t size = 0;

        [[nodiscard]] std::span<const ActiveAdmissionSnapshot> span() const noexcept {
            return {requests.data(), size};
        }
    };

    enum class AdmissionProgress : std::uint8_t {
        None,
        ControlProgress,
        RanGpuUnit,
    };

    struct LaneChoice {
        std::uint32_t lane  = 0;
        bool evict_retained = false;
    };

    void append_output(const std::shared_ptr<Request>& request,
                       family::PublishedOutput output) {
        if (output.empty()) { return; }
        {
            std::lock_guard lock(request->mutex);
            for (OutputDelta& delta : output) {
                std::string& full = delta.channel == OutputChannel::Reasoning ? request->reasoning
                    : delta.channel == OutputChannel::Tool ? request->tool_content : request->content;
                full += delta.text;
                request->events.push_back(std::move(delta));
            }
        }
        request->cv.notify_one();
    }

    void append_scores(const std::shared_ptr<Request>& request) {
        if (!request->lane || (request->options.execution.top_logprobs < 0 &&
                              request->options.execution.prompt_logprobs < 0)) return;
        if constexpr (requires { instance_.program->logprob_delta(*request->lane, 0, 0, false); }) {
            auto scores = instance_.program->logprob_delta(*request->lane, request->scores_published,
                request->generated.size(), !request->prompt_scores_published);
            request->scores_published = request->generated.size();
            request->prompt_scores_published = true;
            if (scores.prompt.empty() && scores.completion.empty()) return;
            {
                std::lock_guard lock(request->mutex);
                request->events.push_back(OutputDelta{.scores = std::move(scores)});
            }
            request->cv.notify_one();
        }
    }

    static inline thread_local SubmissionGroup* open_group_ = nullptr;

    /// A closing group's submissions join the queue in one step. The executor stopped or went to
    /// sleep meanwhile: they fail, as a submission to it would, and give their places back.
    void enqueue_group(std::vector<std::shared_ptr<Request>>& requests) noexcept {
        if (requests.empty()) { return; }
        bool refused = false;
        bool asleep  = false;
        {
            std::lock_guard lock(queue_mutex_);
            asleep  = !accepting_;
            refused = asleep || stopping_ || failed_;
            if (!refused) {
                for (auto& request : requests) {
                    if (request != nullptr) { live_requests_.emplace(request->id, request); }
                    pending_.push_back(std::move(request));
                }
            }
        }
        if (refused) {
            const char* why = asleep ? "the model is asleep; wake it with POST /wake_up"
                                     : "inference engine is unavailable";
            for (const auto& request : requests) {
                try {
                    complete_error(request, std::make_exception_ptr(
                                                RequestError(RequestErrorKind::Unavailable, why)));
                } catch (...) {}
            }
        }
        requests.clear();
        queue_cv_.notify_one();
    }

    void release_reserved_capacity(std::size_t places = 1) noexcept {
        {
            std::lock_guard lock(queue_mutex_);
            outstanding_ -= std::min(outstanding_, places);
        }
        places_cv_.notify_all(); // reservations waiting for places (reserve)
    }

    /// Keep target-only readouts out of drafter prefill/verification rounds. Use the
    /// same policy as request planning, including plain and image decision readouts.
    bool is_readout(const Request& request) const noexcept {
        return target_only_readout(speculative_backend_, request.options.execution);
    }

    /// A finished request's place: back to its reservation, or to the queue.
    void release_request_capacity(const std::shared_ptr<Request>& request) noexcept {
        if (request->place) {
            request->place->give_back();
        } else {
            release_reserved_capacity();
        }
    }

    void release_consumer(const std::shared_ptr<Request>& request) noexcept {
        bool release = false;
        {
            std::lock_guard lock(request->mutex);
            request->consumer_released = true;
            if (request->done && !request->capacity_released) {
                request->capacity_released = true;
                release                    = true;
            }
        }
        if (release) { release_request_capacity(request); }
    }

    void abandon_request(std::shared_ptr<Request> request) noexcept {
        request->cancelled.store(true, std::memory_order_release);
        queue_cv_.notify_one();
        release_consumer(request);
    }

    bool mark_completed(const std::shared_ptr<Request>& request) noexcept {
        // The worker has consumed/aborted the final GPU round. An abandoned
        // consumer must not release an adapter while that round still reads it.
        request->lifetime.reset();
        bool release = false;
        {
            std::lock_guard lock(request->mutex);
            if (request->consumer_released && !request->capacity_released) {
                request->capacity_released = true;
                release                    = true;
            }
        }
        {
            std::lock_guard lock(queue_mutex_);
            live_requests_.erase(request->id);
        }
        return release;
    }

    void release_planning_state(const std::shared_ptr<Request>& request) noexcept {
        request->base_plan.reset();
        // Per-lane alternatives are only needed while this request waits for admission.
        std::vector<std::optional<Plan>>{}.swap(request->lane_plans);
        std::vector<std::optional<family::PreparedPrompt>>{}.swap(request->lane_prompts);
        std::vector<std::uint64_t>{}.swap(request->lane_plan_versions);
    }

    /// Drops a named file snapshot when the request ends or is cancelled. The GPU
    /// lane is cleared by the caller (abort or the natural retain path).
    void forget_lane_spill(const std::shared_ptr<Request>& request) noexcept {
        if (request->spill_dir.empty()) { return; }
        try {
            if constexpr (kLaneFileSpill) {
                if (request->lane) { instance_.program->discard_lane_files(*request->lane); }
            }
        } catch (...) {}
        request->spill_dir.clear();
        request->spill_frozen = false;
        request->spill_hold   = false;
        request->spill_bytes  = 0;
    }

    static void resolve_pending_terminal_park_error(Request& request, int status,
                                                  const char* message, const char* code) noexcept {
        if (request.pending_terminal_park.active && request.pending_terminal_park.promise) {
            auto prom = std::move(request.pending_terminal_park.promise);
            request.pending_terminal_park.active = false;
            try {
                prom->set_value({status, false, message, code, {}, {}});
            } catch (...) {}
        }
    }

    void complete_error(const std::shared_ptr<Request>& request, std::exception_ptr error) {
        forget_lane_spill(request);
        release_planning_state(request);
        release_kv_original_prompt(request);
        request->prompt = {};
        {
            std::lock_guard lock(request->mutex);
            if (request->done) { return; }
            request->error = std::move(error);
            request->done  = true;
        }
        resolve_pending_terminal_park_error(*request, 409,
                                            "request failed before parking completed",
                                            "request_failed");
        if (mark_completed(request)) { release_request_capacity(request); }
        mark_control_snapshots_dirty();
        request->cv.notify_one();
    }

    [[nodiscard]] std::optional<GenerationResult>
    prepare_success(const std::shared_ptr<Request>& request, FinishReason reason) {
        forget_lane_spill(request);
        release_planning_state(request);
        release_kv_original_prompt(request);
        request->prompt = {};
        GenerationResult result;
        result.prompt                  = request->prompt_summary;
        result.generated_token_ids     = std::move(request->generated);
        result.token_logprobs          = std::move(request->generated_logprobs);
        result.lora_versions           = std::move(request->lora_versions);
        result.content                 = std::move(request->content);
        result.reasoning               = std::move(request->reasoning);
        result.tool_content            = std::move(request->tool_content);
        result.reasoning_tokens        = request->output.reasoning_tokens();
        result.finish_reason           = reason;
        if (reason == FinishReason::StopString) {
            result.stop_sequence = request->output.matched_stop_string();
        }
        result.timings.prepare_seconds = request->prepare_seconds;
        if (request->begin) {
            result.reused_prompt_tokens = request->begin->reused_prompt_tokens;
            result.prefix_reuse_path    = request->begin->prefix_reuse_path;
        }
        if (request->lane) {
            result.timings = instance_.program->generation_timings_lane(*request->lane);
            result.timings.prepare_seconds = request->prepare_seconds;
            result.speculative = instance_.program->speculative_stats_lane(*request->lane);
            if (request->kv_carried_timings) {
                add_carried_timings(result.timings, *request->kv_carried_timings);
            }
            if (request->kv_carried_speculative) {
                add_carried_speculative(result.speculative, *request->kv_carried_speculative);
            }
            if constexpr (requires { instance_.program->collect_logprobs(*request->lane, result); }) {
                instance_.program->collect_logprobs(*request->lane, result);
            }
        }
        if (request->first_token) {
            result.timings.first_token_seconds =
                request->prepare_seconds +
                std::chrono::duration<double>(*request->first_token - request->submitted).count();
        }
        if (request->admitted) {
            result.timings.queue_seconds =
                std::chrono::duration<double>(*request->admitted - request->submitted).count();
        }
        result.timings.total_seconds =
            request->prepare_seconds +
            std::chrono::duration<double>(Clock::now() - request->submitted).count();
        {
            std::lock_guard lock(request->mutex);
            if (request->done) { return std::nullopt; }
        }
        if (request->lane && !request->session_id.empty()) {
            instance_.program->control_update_session_priority(
                request->session_id, request->priority.load(std::memory_order_acquire));
        }
        resolve_pending_terminal_park_error(
            *request, 409,
            reason == FinishReason::Cancelled ? "request cancelled before parking completed"
                                              : "request finished before parking completed",
            reason == FinishReason::Cancelled ? "request_cancelled" : "request_completed");
        if (mark_completed(request)) { release_request_capacity(request); }
        mark_control_snapshots_dirty();
        return result;
    }

    void publish_success(const std::shared_ptr<Request>& request,
                         std::optional<GenerationResult> result) noexcept {
        if (!result) { return; }
        bool release = false;
        {
            std::lock_guard lock(request->mutex);
            if (request->done) { return; }
            request->result = std::move(*result);
            request->done   = true;
            if (request->consumer_released && !request->capacity_released) {
                request->capacity_released = true;
                release                    = true;
            }
        }
        if (release) { release_request_capacity(request); }
        request->cv.notify_one();
    }

    void complete_success(const std::shared_ptr<Request>& request, FinishReason reason) {
        publish_success(request, prepare_success(request, reason));
    }

    [[nodiscard]] std::optional<GenerationResult>
    prepare_cancelled(const std::shared_ptr<Request>& request) {
        resolve_pending_terminal_park_error(*request, 409,
                                            "request cancelled before parking completed",
                                            "request_cancelled");
        (void)request->output.preview_terminal(FinishReason::Cancelled);
        append_output(request, request->output.commit_preview());
        return prepare_success(request, FinishReason::Cancelled);
    }

    void complete_cancelled(const std::shared_ptr<Request>& request) {
        publish_success(request, prepare_cancelled(request));
    }

    /// Opens a version run at the request's next token when its adapter's version moved. Called
    /// in the worker iteration that appends the tokens of the round that just ran, which an
    /// in-place swap (it holds the execution lock) cannot split.
    static void note_lora_version(Request& request) {
        const std::int32_t slot = request.options.execution.lora_slot;
        if (slot < 0) { return; }
        const std::uint32_t version = ::sinfer::ops::lora_store_for_current_device().slot_version(slot);
        if (request.lora_versions.empty() || request.lora_versions.back()[1] != version) {
            request.lora_versions.push_back({static_cast<std::uint32_t>(request.generated.size()), version});
        }
    }

    bool resolve_round(const std::shared_ptr<Request>& request, TokenId token, float logprob,
                       bool cancel_at_boundary,
                       std::optional<GenerationResult>* deferred_result = nullptr) {
        const std::uint32_t lane = *request->lane;
        if (cancel_at_boundary) {
            (void)request->output.preview_terminal(FinishReason::Cancelled);
            instance_.program->abort_lane(lane);
            append_output(request, request->output.commit_preview());
            if (deferred_result != nullptr) {
                *deferred_result = prepare_success(request, FinishReason::Cancelled);
            } else {
                complete_success(request, FinishReason::Cancelled);
            }
            return true;
        }

        const std::span<const TokenId> tokens(&token, 1);
        const OutputDecision decision = request->output.preview(
            tokens, request->budget->remaining(), request->budget->limit_reason());
        if (decision.accepted_tokens != 1) {
            throw std::logic_error("prefill output policy did not accept its licensed token");
        }
        note_lora_version(*request);
        request->generated.push_back(token);
        request->generated_count.store(static_cast<std::uint32_t>(request->generated.size()),
                                       std::memory_order_release);
        request->generated_logprobs.push_back(logprob);
        instance_.program->resolve_prefill_lane(lane, decision.finished());
        request->budget->commit(1);
        auto published = request->output.commit_preview();
        if (!request->first_token) { request->first_token = Clock::now(); }
        append_output(request, std::move(published));
        append_scores(request);
        if (decision.finished()) {
            if (deferred_result != nullptr) {
                *deferred_result = prepare_success(request, decision.finish_reason);
            } else {
                complete_success(request, decision.finish_reason);
            }
            return true;
        }
        return false;
    }

    void invalidate_lane_plans(std::uint32_t lane) noexcept { ++lane_plan_versions_[lane]; }

    void note_pages_released() noexcept {
        pages_released_ = true;
        // A failed file restore holds its lane out of auto-resume. Real pages
        // coming back (a finish, a cancel, a forced preempt) are a new chance.
        for (const auto& request : slots_) {
            if (request != nullptr) { request->spill_restore_hold = false; }
        }
    }

    void remove_completed_slot(std::uint32_t lane) {
        const bool release_anonymous =
            slots_[lane] != nullptr && slots_[lane]->session_id.empty() &&
            !slots_[lane]->pending_terminal_park.active;
        slots_[lane].reset();
        if (release_anonymous) {
            if constexpr (requires { instance_.program->release_anonymous_completed_lane(lane); }) {
                instance_.program->release_anonymous_completed_lane(lane);
            }
        }
        lane_released_at_[lane] = ++lane_release_clock_;
        invalidate_lane_plans(lane);
        note_pages_released();
        mark_control_snapshots_dirty();
    }

    [[nodiscard]] static std::size_t prompt_media_bytes(const family::PreparedPrompt& prompt) {
        std::size_t bytes = 0;
        for (const auto& payload : family::PreparedPromptAccess::view(prompt).media_payloads) {
            if (payload) { bytes += payload->patch_elements * sizeof(std::uint16_t); }
        }
        return bytes;
    }

    void release_kv_original_prompt(const std::shared_ptr<Request>& request) noexcept {
        if (request->kv_retained_media != 0) {
            kv_media_retained_ -= std::min(kv_media_retained_, request->kv_retained_media);
            request->kv_retained_media = 0;
        }
        request->kv_original_prompt.reset();
    }

    static void add_carried_timings(GenerationTimings& into, const GenerationTimings& carried) noexcept {
        into.vision_seconds += carried.vision_seconds;
        into.prefill_seconds += carried.prefill_seconds;
        into.decode_seconds += carried.decode_seconds;
    }

    static void add_carried_speculative(SpeculativeStats& into, const SpeculativeStats& carried) {
        into.rounds += carried.rounds;
        into.drafted_tokens += carried.drafted_tokens;
        into.accepted_tokens += carried.accepted_tokens;
        into.fallback_steps += carried.fallback_steps;
        const auto add = [](std::vector<std::uint64_t>& to, const std::vector<std::uint64_t>& from) {
            if (to.size() < from.size()) { to.resize(from.size(), 0); }
            for (std::size_t i = 0; i < from.size(); ++i) { to[i] += from[i]; }
        };
        add(into.accepted_per_position, carried.accepted_per_position);
        add(into.rounds_per_draft_window, carried.rounds_per_draft_window);
    }

    // ---- --kv-admission ondemand (DESIGN-kv-admission.md) ------------------------------------

    /// Gives back one piece of idle KV for a lane that cannot grow: the retained prefix-cache lane
    /// released longest ago (evicting it drops the shared prefixes, and the host archive too unless
    /// a host tier keeps the conversation), or,
    /// with no lane retained, the shared prefixes alone, once per pass.
    bool release_idle_kv(bool& prefixes_dropped) {
        std::optional<std::uint32_t> oldest;
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            bool evictable = false;
            if constexpr (requires { instance_.program->has_evictable_retained_lane(lane); }) {
                evictable = instance_.program->has_evictable_retained_lane(lane);
            } else {
                evictable = instance_.program->has_retained_lane(lane);
            }
            if (slots_[lane] == nullptr && evictable &&
                (!oldest || lane_released_at_[lane] < lane_released_at_[*oldest])) {
                oldest = lane;
            }
        }
        if (oldest) {
            take_back_retained_lane(*oldest);
            invalidate_lane_plans(*oldest);
            return true;
        }
        if (prefixes_dropped) { return false; }
        if (drop_shared_prefixes_for_admission()) { return true; }
        prefixes_dropped = true;
        instance_.program->evict_archived_prefixes();
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) { invalidate_lane_plans(lane); }
        return true;
    }

    /// Takes a running request off its lane and puts it back into the waiting queue, in arrival
    /// order (at the front: every waiting request arrived after it), with no admission deadline:
    /// it was admitted once. Its pages, its MTP head's pages and its recurrent state go with the
    /// lane; it resumes by prefilling its prompt followed by what it generated, and carries back
    /// what the program needs to go on exactly (KvResumeState).
    void preempt_lane(std::uint32_t lane, const char* why) {
        if constexpr (kOnDemandCapable) {
            const std::shared_ptr<Request> request = slots_[lane];
            if (request == nullptr || !request->kv_preemptable || !request->kv_original_prompt) {
                throw std::logic_error("preempted lane holds no recomputable request");
            }
            const std::uint32_t dropped   = instance_.program->lane_kv_tokens(lane);
            const std::size_t generated   = request->generated.size();
            std::shared_ptr<KvResumeState> state;
            if (generated != 0) {
                state                   = instance_.program->capture_resume_state(lane);
                state->generated_tokens = static_cast<std::uint32_t>(generated);
                GenerationTimings timings = instance_.program->generation_timings_lane(lane);
                SpeculativeStats speculative = instance_.program->speculative_stats_lane(lane);
                if (request->kv_carried_timings) { add_carried_timings(timings, *request->kv_carried_timings); }
                if (request->kv_carried_speculative) {
                    add_carried_speculative(speculative, *request->kv_carried_speculative);
                }
                request->kv_carried_timings     = timings;
                request->kv_carried_speculative = std::move(speculative);
            }
            instance_.program->abort_lane(lane);
            if (prefill_lanes_.contains(lane)) { release_prefill_owner(lane); }
            slots_[lane].reset();
            lane_released_at_[lane] = ++lane_release_clock_;
            invalidate_lane_plans(lane);
            note_pages_released();
            mark_control_snapshots_dirty();

            request->lane.reset();
            request->admitted_flag.store(false, std::memory_order_release);
            request->decode_ready           = false;
            request->prefill_remaining      = 0;
            request->remaining_service_work = 0;
            request->admission_resources    = {};
            request->backfill_epoch         = 0;
            request->backfill_class         = BackfillClass::None;
            if (generated != 0) {
                request->prompt = request->kv_original_prompt->with_continuation(request->generated);
                request->options.execution.resume = std::move(state);
                request->options.execution.requested_output_tokens = request->budget->remaining();
            } else {
                // Preempted before its first token: it waits as it arrived.
                request->prompt = request->kv_original_prompt->clone();
                request->options.execution.resume.reset();
                request->budget.reset();
            }
            request->deadline = Clock::time_point::max();
            ++request->kv_preemptions;
            ++cumulative_stats_.kv_preemptions;
            cumulative_stats_.kv_recomputed_tokens += dropped;
            std::size_t waiting = 0;
            {
                std::lock_guard lock(queue_mutex_);
                const control::PriorityArrivalKey target_key{
                    request->priority.load(std::memory_order_acquire), request->id};
                std::size_t at = pending_.size();
                for (std::size_t i = 0; i < pending_.size(); ++i) {
                    const control::PriorityArrivalKey qk{
                        pending_[i]->priority.load(std::memory_order_acquire), pending_[i]->id};
                    if (control::priority_arrival_before(target_key, qk)) {
                        at = i;
                        break;
                    }
                }
                pending_.insert(pending_.begin() + static_cast<std::ptrdiff_t>(at), request);
                waiting = pending_.size();
            }
            std::fprintf(stderr,
                         "kv-admission: preempted request %llu on lane %u (%s): %u KV tokens dropped, "
                         "%zu generated; %zu waiting, preemptions %llu\n",
                         static_cast<unsigned long long>(public_request_id(*request)), lane, why, dropped, generated,
                         waiting, static_cast<unsigned long long>(cumulative_stats_.kv_preemptions));
        } else {
            (void)lane;
            (void)why;
            throw std::logic_error("this engine cannot preempt");
        }
    }

    /// One stderr line when growth stops, naming the running lanes. `kv_growth_refusals` is the
    /// counter; this line does not count a preemption. Repeated rounds with the same lanes log once.
    void note_kv_pool_short(const std::vector<std::uint32_t>& blocked) {
        if constexpr (kOnDemandCapable) {
            std::uint64_t signature = 1469598103934665603ULL;
            const auto mix          = [&](std::uint64_t value) {
                signature ^= value;
                signature *= 1099511628211ULL;
            };
            for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                mix(slots_[lane] == nullptr ? 0 : slots_[lane]->id + 1);
            }
            for (const std::uint32_t lane : blocked) {
                mix(static_cast<std::uint64_t>(lane) + 0x100000001ULL);
            }
            if (kv_short_log_valid_ && signature == kv_short_logged_) { return; }
            kv_short_log_valid_ = true;
            kv_short_logged_    = signature;

            std::string running;
            std::string held_back;
            char item[64];
            for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                if (slots_[lane] == nullptr) { continue; }
                std::snprintf(item, sizeof(item), " %u:%llu", lane,
                              static_cast<unsigned long long>(public_request_id(*slots_[lane])));
                running += item;
            }
            for (const std::uint32_t lane : blocked) {
                std::snprintf(item, sizeof(item), " %u", lane);
                held_back += item;
            }
            const auto kv = instance_.program->kv_occupancy();
            std::fprintf(stderr,
                         "kv-admission: pool short, refused to grow (growth_refusals %llu, entitled %u/%u pages);"
                         " running%s; blocked this round%s\n",
                         static_cast<unsigned long long>(instance_.program->kv_growth_refusals()),
                         kv.entitled_pages, kv.capacity_pages, running.empty() ? " none" : running.c_str(),
                         held_back.empty() ? " none" : held_back.c_str());
        } else {
            (void)blocked;
        }
    }

    /// Before each round: every decode-ready lane's entitlement covers what the round can write,
    /// growing oldest first. Idle KV goes back when a grow is refused. If a page is still missing,
    /// growth stops and those lanes sit out the round with their KV, MTP state and recurrent state
    /// intact (kv_admission_policy.h). LUMENFOLD_KV_FORCE_PREEMPT is the only preemption.
    [[nodiscard]] std::uint32_t pending_waiter_count() const {
        std::lock_guard lock(queue_mutex_);
        return static_cast<std::uint32_t>(pending_.size());
    }

    [[nodiscard]] bool has_pending_waiters() const {
        return pending_waiter_count() != 0U;
    }

    [[nodiscard]] bool any_host_kv_spilled() const noexcept {
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (slots_[lane] != nullptr && slots_[lane]->host_kv_spilled) { return true; }
        }
        return false;
    }

    /// Restores host-spilled active lanes in strict FIFO arrival order (`request->id`) once GPU KV
    /// pages free up, stopping on the first lane that still does not fit.
    [[nodiscard]] bool restore_host_spilled_lanes() {
        if constexpr (!kOnDemandCapable) {
            return false;
        } else {
            if (!any_host_kv_spilled()) { return false; }
            const control::QosConfig qos_cfg = snapshot_qos_config();
            struct SpilledCandidate {
                bool non_vip = true;
                std::uint64_t order = 0;
                std::uint32_t lane = 0;
            };
            std::vector<SpilledCandidate> spilled;
            for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                const auto& request = slots_[lane];
                if (request != nullptr && request->host_kv_spilled) {
                    const bool is_vip =
                        qos_cfg.enabled() &&
                        qos_cfg.is_vip(request->priority.load(std::memory_order_acquire));
                    spilled.push_back(SpilledCandidate{.non_vip = !is_vip,
                                                     .order   = request->id,
                                                     .lane    = lane});
                }
            }
            std::sort(spilled.begin(), spilled.end(),
                      [](const SpilledCandidate& a, const SpilledCandidate& b) {
                          if (a.non_vip != b.non_vip) { return !a.non_vip; }
                          if (a.order != b.order) { return a.order < b.order; }
                          return a.lane < b.lane;
                      });
            bool restored_any = false;
            for (const auto& candidate : spilled) {
                const std::uint32_t lane = candidate.lane;
                const auto& request = slots_[lane];
                if (request == nullptr || !request->host_kv_spilled) { continue; }
                if (!instance_.program->grow_lane_kv(lane)) { break; }
                request->admission_resources.main_kv_pages    = request->spill_saved_main;
                request->admission_resources.backend_kv_pages = request->spill_saved_backend;
                request->host_kv_spilled                      = false;
                request->decode_ready                         = true;
                kv_stalled_[lane]                             = 0;
                restored_any                                  = true;
                std::fprintf(stderr,
                             "host-tier: restored active request %llu on lane %u from DDR5 RAM\n",
                             static_cast<unsigned long long>(public_request_id(*request)), lane);
            }
            if (restored_any) {
                kv_short_log_valid_ = false;
                publish_runtime_stats();
                mark_control_snapshots_dirty();
            }
            return restored_any;
        }
    }

    void ensure_decode_kv() {
        if constexpr (kOnDemandCapable) {
            std::fill(kv_stalled_.begin(), kv_stalled_.end(), 0);
            bool changed = false;
            if (kv_forced_preemption_.every != 0) {
                for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                    const auto& request = slots_[lane];
                    if (request != nullptr && request->decode_ready && request->kv_preemptable &&
                        kv_forced_preemption_.due(request->generated.size(), request->kv_preemptions)) {
                        preempt_lane(lane, "forced by LUMENFOLD_KV_FORCE_PREEMPT");
                        changed = true;
                    }
                }
            }
            // The force hook is the only preemption. Its pages go to host-spilled in-flight
            // lanes first (FIFO) and then to earliest queued waiters that fit.
            if (pages_released_) {
                if (restore_host_spilled_lanes()) { changed = true; }
                pages_released_ = false;
                (void)admit_available_waiters();
            }
            std::vector<KvGrowthLane> lanes;
            bool growth = false;
            const auto collect_lanes = [&] {
                lanes.clear();
                growth = false;
                for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                    const auto& request = slots_[lane];
                    if (request == nullptr) { continue; }
                    lanes.push_back(KvGrowthLane{.lane         = lane,
                                                 .order        = request->id,
                                                 .preemptable  = request->kv_preemptable,
                                                 .needs_growth = request->decode_ready});
                    growth = growth || request->decode_ready;
                }
            };
            collect_lanes();
            if (growth) {
                bool prefixes_dropped = false;
                const KvGrowthHooks hooks{
                    .grow         = [&](std::uint32_t lane) { return instance_.program->grow_lane_kv(lane); },
                    .release_idle = [&] { return release_idle_kv(prefixes_dropped); },
                    .preempt      = [](std::uint32_t) {
                        throw std::logic_error(
                            "kv growth keeps every running lane; preemption is only "
                            "LUMENFOLD_KV_FORCE_PREEMPT");
                    },
                };
                KvGrowthOutcome outcome = ensure_kv_growth(std::move(lanes), hooks);
                while (!outcome.blocked.empty()) {
                    if constexpr (kPipelined || !requires(typename Package::Program& p) {
                                      p.spill_retained_lane(std::uint32_t{0});
                                      p.host_kv_stats();
                                  }) {
                        break;
                    } else {
                        const control::QosConfig qos_cfg  = snapshot_qos_config();
                        const std::uint32_t blocked_lane  = outcome.blocked.front();
                        const auto& blocked_req           = slots_[blocked_lane];
                        const std::uint64_t blocked_order = blocked_req->id;
                        const bool blocked_vip =
                            qos_cfg.enabled() &&
                            qos_cfg.is_vip(blocked_req->priority.load(std::memory_order_acquire));
                        std::optional<std::uint32_t> victim;
                        bool victim_is_bg = false;
                        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                            const auto& req = slots_[lane];
                            if (req == nullptr || !req->decode_ready || req->host_kv_spilled ||
                                req->spill_frozen || !req->spill_dir.empty() ||
                                prefill_lanes_.contains(lane) || lane == blocked_lane) {
                                continue;
                            }
                            const bool req_vip =
                                qos_cfg.enabled() &&
                                qos_cfg.is_vip(req->priority.load(std::memory_order_acquire));
                            if (qos_cfg.enabled() && !blocked_vip && req_vip) { continue; }
                            const bool is_bg_under_vip = blocked_vip && !req_vip;
                            if (!is_bg_under_vip && req->id <= blocked_order) { continue; }
                            if (!victim || (is_bg_under_vip && !victim_is_bg) ||
                                (is_bg_under_vip == victim_is_bg && req->id > slots_[*victim]->id)) {
                                victim       = lane;
                                victim_is_bg = is_bg_under_vip;
                            }
                        }
                        if (!victim) { break; }
                        const std::uint64_t spills_before = instance_.program->host_kv_stats().spills;
                        instance_.program->spill_retained_lane(*victim);
                        if (instance_.program->host_kv_stats().spills <= spills_before) { break; }
                        const auto& spilled_req                           = slots_[*victim];
                        spilled_req->spill_saved_main                     = spilled_req->admission_resources.main_kv_pages;
                        spilled_req->spill_saved_backend                  = spilled_req->admission_resources.backend_kv_pages;
                        spilled_req->admission_resources.main_kv_pages    = 0;
                        spilled_req->admission_resources.backend_kv_pages = 0;
                        spilled_req->host_kv_spilled                      = true;
                        spilled_req->decode_ready                         = false;
                        changed                                           = true;
                        std::fprintf(stderr,
                                     "host-tier: spilled active request %llu on lane %u to DDR5 RAM to relieve GPU KV pressure\n",
                                     static_cast<unsigned long long>(public_request_id(*spilled_req)), *victim);
                        collect_lanes();
                        if (!growth) {
                            outcome = {};
                            break;
                        }
                        outcome = ensure_kv_growth(std::move(lanes), hooks);
                    }
                }
                if (!outcome.preempted.empty()) {
                    throw std::logic_error(
                        "kv growth keeps every running lane; preemption is only "
                        "LUMENFOLD_KV_FORCE_PREEMPT");
                }
                if (outcome.blocked.empty()) {
                    kv_short_log_valid_ = false;
                } else {
                    for (const std::uint32_t lane : outcome.blocked) { kv_stalled_[lane] = 1; }
                    note_kv_pool_short(outcome.blocked);
                    changed = true;
                }
                bool all_stalled = !outcome.blocked.empty();
                for (std::uint32_t lane = 0; lane < max_concurrency_ && all_stalled; ++lane) {
                    all_stalled = slots_[lane] == nullptr || !slots_[lane]->decode_ready || kv_stalled_[lane] != 0;
                }
                if (all_stalled && prefill_lanes_.empty()) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                }
            } else {
                kv_short_log_valid_ = false;
            }
            if (changed) { publish_runtime_stats(); }
        }
    }

    void consume_service_work(const std::shared_ptr<Request>& request, std::uint64_t work) {
        if (work == 0) {
            throw std::logic_error("request service projection consumed zero quanta");
        }
        // Mixed-token rounds (PATCHES.md #30) legitimately take more steps
        // than the admission-time projection (smaller effective chunks plus
        // the zero-suffix finalize), so the projection saturates instead of
        // failing the engine.
        const std::uint64_t ceiling =
            request->remaining_service_work > 1 ? request->remaining_service_work - 1 : 0;
        request->remaining_service_work -= std::min<std::uint64_t>(work, ceiling);
    }

    [[nodiscard]] std::span<std::uint8_t> snapshot_cancellations() noexcept {
        auto& cancelled = cancellation_snapshot_;
        std::fill(cancelled.begin(), cancelled.end(), 0);
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (slots_[lane] != nullptr) {
                cancelled[lane] = slots_[lane]->cancelled.load(std::memory_order_acquire);
            }
        }
        return cancelled;
    }

    /// Stages an admitted prompt for prefill. Staged prompts share each round's window in order,
    /// so the one at the front takes all of it until it finishes; in arrival order a follow-up
    /// turn of a few thousand tokens then waited behind every new conversation's 100k-token
    /// prompt (141 s to its first token with eight agents on a DGX Spark, the prompts ahead of
    /// it ~35 s each). A prompt now goes ahead of the staged prompts in a larger size class,
    /// a class being a factor of four in tokens still to compute, and behind the rest, so
    /// prompts of similar size keep their arrival order and a long one waits only while much
    /// shorter ones are staged. LUMENFOLD_PREFILL_ORDER=arrival keeps arrival order.
    /// Pipeline stages keep arrival order: every stage must run the same rounds.
    void stage_prefill(std::uint32_t lane) {
        static const bool kArrivalOrder = [] {
            const char* raw = std::getenv("LUMENFOLD_PREFILL_ORDER");
            return raw != nullptr && std::string(raw) == "arrival";
        }();
        const control::QosConfig qos_cfg = snapshot_qos_config();
        Request& request = *slots_[lane];
        const bool incoming_vip =
            qos_cfg.enabled() && qos_cfg.is_vip(request.priority.load(std::memory_order_acquire));
        request.prefill_class =
            kPipelined || kArrivalOrder
                ? 0U
                : static_cast<std::uint32_t>(std::bit_width(request.prefill_remaining) / 2);
        std::size_t position = prefill_lanes_.size();
        for (std::size_t i = 0; i < prefill_lanes_.size(); ++i) {
            const auto& staged = slots_[prefill_lanes_.span()[i]];
            if (staged == nullptr) { continue; }
            const bool staged_vip =
                qos_cfg.enabled() && qos_cfg.is_vip(staged->priority.load(std::memory_order_acquire));
            if (incoming_vip != staged_vip) {
                if (incoming_vip) {
                    position = i;
                    break;
                }
                continue;
            }
            if (staged->prefill_class > request.prefill_class) {
                position = i;
                break;
            }
        }
        prefill_lanes_.insert(position, lane);
    }

    void release_prefill_owner(std::uint32_t lane) noexcept {
        prefill_lanes_.erase(lane);
        instance_.request_memory.deactivate_lane(lane);
    }

    void
    cancel_active_requests(std::span<const std::uint8_t> cancelled_at_boundary) {
        bool changed = false;
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            const std::shared_ptr<Request> request = slots_[lane];
            if (request == nullptr || !cancelled_at_boundary[lane]) { continue; }
            instance_.program->abort_lane(lane);
            if (prefill_lanes_.contains(lane)) {
                release_prefill_owner(lane);
            }
            auto cancelled_result = prepare_cancelled(request);
            remove_completed_slot(lane);
            if (!request->session_id.empty()) { refresh_control_snapshots_safe(); }
            publish_success(request, std::move(cancelled_result));
            changed = true;
        }
        if (changed) { publish_runtime_stats(); }
    }

    [[nodiscard]] bool expire_pending_requests() {
        std::vector<std::shared_ptr<Request>> cancelled;
        std::vector<std::shared_ptr<Request>> expired;
        bool have_pending = false;
        {
            std::lock_guard lock(queue_mutex_);
            const auto now = Clock::now();
            for (auto it = pending_.begin(); it != pending_.end();) {
                if ((*it)->cancelled.load(std::memory_order_acquire)) {
                    cancelled.push_back(*it);
                    it = pending_.erase(it);
                } else if (now >= (*it)->deadline) {
                    expired.push_back(*it);
                    it = pending_.erase(it);
                } else {
                    ++it;
                }
            }
            have_pending = !pending_.empty();
        }
        if (protection_) {
            const auto removed_protected = [&](const std::shared_ptr<Request>& request) {
                return request->id == protection_->head_request_id;
            };
            if (std::any_of(cancelled.begin(), cancelled.end(), removed_protected) ||
                std::any_of(expired.begin(), expired.end(), removed_protected)) {
                protection_.reset();
            }
        }
        for (const auto& request : cancelled) { complete_cancelled(request); }
        for (const auto& request : expired) {
            complete_error(request, std::make_exception_ptr(RequestError(
                                        RequestErrorKind::QueueTimeout,
                                        "inference request expired while waiting for admission")));
        }
        if (!cancelled.empty() || !expired.empty()) { publish_runtime_stats(); }
        return have_pending;
    }

    [[nodiscard]] RoundMembership build_round_membership(
        const control::QosConfig& qos_cfg = {},
        const control::QosRoundDecision& qos_dec = {}) const {
        RoundMembership membership;
        if (!qos_cfg.enabled()) {
            for (std::uint32_t offset = 0;
                 offset < max_concurrency_ && membership.size < max_round_rows_; ++offset) {
                const auto lane = static_cast<std::uint32_t>(
                    (static_cast<std::uint64_t>(next_decode_lane_) + offset) % max_concurrency_);
                const auto& request = slots_[lane];
                if (request == nullptr || !request->decode_ready || kv_stalled_[lane] != 0) {
                    continue;
                }
                if (!request->budget) {
                    throw std::logic_error("decode-ready request has no generation budget");
                }
                membership.lanes[membership.size]   = lane;
                membership.budgets[membership.size] = request->budget->round_budget();
                ++membership.size;
            }
            return membership;
        }
        if (qos_dec.include_vip_decode) {
            struct VipDecodeCandidate {
                std::uint32_t lane = 0;
                std::int32_t priority = 0;
                std::uint64_t arrival_seq = 0;
                RoundBudget budget{};
            };
            std::vector<VipDecodeCandidate> vip_candidates;
            vip_candidates.reserve(max_concurrency_);
            for (std::uint32_t offset = 0; offset < max_concurrency_; ++offset) {
                const auto lane = static_cast<std::uint32_t>(
                    (static_cast<std::uint64_t>(next_vip_decode_lane_) + offset) % max_concurrency_);
                const auto& request = slots_[lane];
                if (request == nullptr || !request->decode_ready || kv_stalled_[lane] != 0) {
                    continue;
                }
                const std::int32_t prio = request->priority.load(std::memory_order_acquire);
                if (!qos_cfg.is_vip(prio)) { continue; }
                if (!request->budget) {
                    throw std::logic_error("decode-ready request has no generation budget");
                }
                vip_candidates.push_back(VipDecodeCandidate{
                    .lane        = lane,
                    .priority    = prio,
                    .arrival_seq = request->id,
                    .budget      = request->budget->round_budget(),
                });
            }
            std::sort(vip_candidates.begin(), vip_candidates.end(),
                      [](const VipDecodeCandidate& a, const VipDecodeCandidate& b) {
                          return control::priority_arrival_before(
                              control::PriorityArrivalKey{a.priority, a.arrival_seq},
                              control::PriorityArrivalKey{b.priority, b.arrival_seq});
                      });
            for (const auto& vip : vip_candidates) {
                if (membership.size >= max_round_rows_) { break; }
                membership.lanes[membership.size]   = vip.lane;
                membership.budgets[membership.size] = vip.budget;
                ++membership.size;
            }
        }
        if (qos_dec.include_background_decode) {
            for (std::uint32_t offset = 0;
                 offset < max_concurrency_ && membership.size < max_round_rows_; ++offset) {
                const auto lane = static_cast<std::uint32_t>(
                    (static_cast<std::uint64_t>(next_decode_lane_) + offset) % max_concurrency_);
                const auto& request = slots_[lane];
                if (request == nullptr || !request->decode_ready || kv_stalled_[lane] != 0) {
                    continue;
                }
                if (qos_cfg.is_vip(request->priority.load(std::memory_order_acquire))) {
                    continue;
                }
                if (!request->budget) {
                    throw std::logic_error("decode-ready request has no generation budget");
                }
                membership.lanes[membership.size]   = lane;
                membership.budgets[membership.size] = request->budget->round_budget();
                ++membership.size;
            }
        }
        return membership;
    }

    [[nodiscard]] ActiveAdmissionSet active_admission_set() const {
        ActiveAdmissionSet active;
        active.requests.resize(max_concurrency_);
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            const auto& request = slots_[lane];
            if (request == nullptr) { continue; }
            if (request->admission_resources.active_lanes == 0 ||
                request->remaining_service_work == 0) {
                throw std::logic_error("active request has no admission accounting");
            }
            active.requests[active.size++] = ActiveAdmissionSnapshot{
                .request_id            = request->id,
                .resources             = request->admission_resources,
                .remaining_work_quanta = request->remaining_service_work,
                .backfill_epoch        = request->backfill_epoch,
                .backfill_class        = request->backfill_class,
            };
        }
        return active;
    }

    /// Pages the ledger can attribute to running requests. The pool's `entitled_pages` minus
    /// this is what admission cannot see -- retained GPU prefixes above all.
    [[nodiscard]] static std::uint32_t
    active_main_kv_pages(const ActiveAdmissionSet& active) noexcept {
        std::uint32_t pages = 0;
        for (const ActiveAdmissionSnapshot& request : active.span()) {
            pages += request.resources.main_kv_pages;
        }
        return pages;
    }

    void resolve_prefill_step(const std::shared_ptr<Request>& request,
                              const PrefillStepResult& step, bool cancel_at_boundary) {
        cumulative_stats_.computed_prefill_tokens += step.processed_prompt_tokens;
        request->prefill_remaining -= std::min(request->prefill_remaining, step.processed_prompt_tokens);
        consume_service_work(request, 1);
        if (cancel_at_boundary) {
            if (!request->lane) { throw std::logic_error("cancelled prefill has no request lane"); }
            const std::uint32_t lane = *request->lane;
            if (prefill_lanes_.contains(lane)) {
                release_prefill_owner(lane);
            }
            instance_.program->abort_lane(lane);
            const std::shared_ptr<Request> req_keep = request;
            auto cancelled_result = prepare_cancelled(req_keep);
            remove_completed_slot(lane);
            if (!req_keep->session_id.empty()) { refresh_control_snapshots_safe(); }
            publish_success(req_keep, std::move(cancelled_result));
            return;
        }
        if (!step.complete) { return; }
        if (!request->lane) { throw std::logic_error("completed prefill has no request lane"); }
        if (prefill_lanes_.contains(*request->lane)) {
            release_prefill_owner(*request->lane);
        }
        // A request resumed after a preemption keeps what its first prefill reused: that is
        // what its prompt cost, and what its client was told.
        if (!request->begin) {
            request->begin = step.summary;
            std::lock_guard lock(request->mutex);
            request->prompt_ready = step.summary.reused_prompt_tokens;
        }
        if (step.round.tokens.size() != 1) {
            throw std::logic_error("prefill did not license exactly one token");
        }
        const float first_logprob =
            step.round.logprobs.empty() ? std::numeric_limits<float>::quiet_NaN()
                                        : step.round.logprobs.front();
        std::optional<GenerationResult> finished_result;
        if (resolve_round(request, step.round.tokens.front(), first_logprob, false,
                          &finished_result)) {
            const std::shared_ptr<Request> req_keep = request;
            remove_completed_slot(*req_keep->lane);
            if (!req_keep->session_id.empty()) { refresh_control_snapshots_safe(); }
            publish_success(req_keep, std::move(finished_result));
        } else {
            request->decode_ready = true;
        }
    }

    /// One prefill step for one staged prompt: its next chunk, or, for a prompt already at its
    /// end, the zero-suffix step that samples its first token.
    void run_prefill_step(std::uint32_t lane, std::uint32_t qos_prefill_cap = 0) {
        if (!prefill_lanes_.contains(lane)) { throw std::logic_error("no request owns staged prefill"); }
        const auto request       = slots_[lane];
        if (request == nullptr || request->decode_ready) {
            throw std::logic_error("staged prefill lane has invalid request state");
        }
        const control::QosConfig qos_cfg = snapshot_qos_config();
        const std::uint32_t effective_cap =
            qos_cfg.is_vip(request->priority.load(std::memory_order_acquire)) ? 0U : qos_prefill_cap;
        const PrefillStepResult step = [&] {
            control::ScopedQosPrefillCap cap_guard(effective_cap);
            try {
                return instance_.program->advance_prefill_lane(lane);
            } catch (const std::bad_alloc& error) {
                throw DeviceOutOfMemory(
                    std::string("device allocation failed during prefill step: ") + error.what());
            }
        }();
        const bool cancel_at_boundary = request->cancelled.load(std::memory_order_acquire);
        resolve_prefill_step(request, step, cancel_at_boundary);
        // A tower/layer slice made progress without consuming prompt tokens. Let the other
        // images reach their text stage too, so ready images can share the next packed round.
        if (!step.complete && step.processed_prompt_tokens == 0 &&
            instance_.request_memory.region(lane).data && prefill_lanes_.contains(lane)) {
            prefill_lanes_.erase(lane);
            prefill_lanes_.add(lane);
        }
        publish_runtime_stats();
    }

    [[nodiscard]] std::vector<std::shared_ptr<Request>> pending_snapshot() const {
        std::lock_guard lock(queue_mutex_);
        return {pending_.begin(), pending_.end()};
    }

    [[nodiscard]] bool erase_pending(const std::shared_ptr<Request>& request) {
        std::lock_guard lock(queue_mutex_);
        const auto it = std::find(pending_.begin(), pending_.end(), request);
        if (it == pending_.end()) { return false; }
        pending_.erase(it);
        return true;
    }

    void clear_protection_if_head(const std::shared_ptr<Request>& request) noexcept {
        if (protection_ && protection_->head_request_id == request->id) { protection_.reset(); }
    }

    void ensure_base_plan(const std::shared_ptr<Request>& request) {
        // An image request admitted on demand keeps its prepared media for a recompute, and
        // that counts against the frontend's live-media budget until it completes: past half
        // of it, an image request takes its whole reservation instead and keeps nothing.
        if (!request->base_plan && kv_on_demand_ && request->kv_preemptions == 0 &&
            request->prompt) {
            const std::size_t media = prompt_media_bytes(request->prompt);
            request->options.execution.reserve_kv =
                media != 0 && kv_media_retained_ + media > kv_media_limit_;
        }
        if (!request->base_plan) {
            request->base_plan.emplace(
                instance_.program->plan_request_base(request->prompt, request->options.execution));
        }
        const RequestPlanSummary& summary = request->base_plan->summary();
        if (summary.admission.active_lanes != 1 || summary.service_work_quanta == 0) {
            throw std::logic_error("target request plan has invalid admission accounting");
        }
    }

    void ensure_lane_plan(const std::shared_ptr<Request>& request, std::uint32_t lane) {
        if (slots_[lane] != nullptr) { return; }
        if (request->lane_plans.empty()) {
            request->lane_plans.resize(max_concurrency_);
            request->lane_prompts.resize(max_concurrency_);
            request->lane_plan_versions.resize(max_concurrency_);
        }
        auto version = lane_plan_versions_[lane];
        if constexpr (requires { instance_.program->prefix_cache_revision(lane); }) {
            // Both counters only increase. A bounded snapshot cache can evict
            // another idle lane without changing its current KV allocation.
            version += instance_.program->prefix_cache_revision(lane);
        }
        if (request->lane_plan_versions[lane] == version &&
            request->lane_plans[lane]) {
            return;
        }
        request->lane_plans[lane].reset();
        request->lane_prompts[lane].reset();
        auto default_plan =
            instance_.program->plan_request_for_lane(lane, request->prompt, *request->base_plan);
        if constexpr (requires { instance_.loaded->frontend.token_texts(std::span<const TokenId>{}); }) {
            if (respell_prefix_enabled() && request->options.execution.allow_prefix_reuse) {
                const auto& view = family::PreparedPromptAccess::view(request->prompt);
                const std::uint32_t default_reuse = default_plan.summary().reusable_prompt_tokens;
                if (!view.has_media() && view.identity.reusable &&
                    view.token_ids.size() == view.token_types.size() &&
                    view.positions.size() == 3 * view.token_ids.size()) {
                    std::vector<std::span<const TokenId>> candidates;
                    if constexpr (requires { instance_.program->retained_prefix_tokens(lane); }) {
                        const auto held_lane = instance_.program->retained_prefix_tokens(lane);
                        if (!held_lane.empty() && default_reuse < held_lane.size()) {
                            candidates.push_back(held_lane);
                        }
                    }
                    if constexpr (requires(typename Package::Program& p) { p.non_lane_prefix_tokens(); }) {
                        auto extra = instance_.program->non_lane_prefix_tokens();
                        candidates.reserve(candidates.size() + extra.size());
                        for (const auto span : extra) {
                            if (!span.empty() && default_reuse < span.size()) {
                                candidates.push_back(span);
                            }
                        }
                    }
                    if (!candidates.empty()) {
                        std::stable_sort(candidates.begin(), candidates.end(),
                                         [](std::span<const TokenId> a, std::span<const TokenId> b) {
                                             return a.size() > b.size();
                                         });
                        auto bytes_of = [&](TokenId id) -> std::string {
                            auto out = instance_.loaded->frontend.token_texts(
                                std::span<const TokenId>(&id, 1));
                            return out.empty() ? std::string{} : std::move(out.front());
                        };
                        const auto n = static_cast<std::int64_t>(view.token_ids.size());
                        std::optional<family::PreparedPrompt> best_prompt;
                        std::optional<typename Package::RequestPlan> best_plan;
                        std::uint32_t best_reuse = default_reuse;
                        for (std::size_t idx = 0; idx < candidates.size(); ++idx) {
                            const auto held = candidates[idx];
                            if (held.size() <= best_reuse) { break; }
                            bool dup = false;
                            for (std::size_t prev = 0; prev < idx; ++prev) {
                                if (candidates[prev].size() == held.size() &&
                                    (candidates[prev].data() == held.data() ||
                                     std::equal(held.begin(), held.end(), candidates[prev].begin()))) {
                                    dup = true;
                                    break;
                                }
                            }
                            if (dup) { continue; }
                            const auto h = static_cast<std::int64_t>(held.size());
                            const auto meet = engine::meet_held(
                                view.token_ids.data(), n, held.data(), h, /*respell=*/true, bytes_of);
                            if (meet.held == h && meet.resume != meet.held && meet.resume <= n &&
                                held.size() + static_cast<std::size_t>(n - meet.resume) <= instance_.capacity) {
                                family::PreparedPromptData spliced = view;
                                const std::size_t tail = static_cast<std::size_t>(n - meet.resume);
                                const std::size_t new_len = held.size() + tail;
                                spliced.token_ids.clear();
                                spliced.token_ids.reserve(new_len);
                                spliced.token_ids.insert(spliced.token_ids.end(), held.begin(), held.end());
                                spliced.token_ids.insert(spliced.token_ids.end(),
                                                         view.token_ids.begin() + meet.resume,
                                                         view.token_ids.end());
                                spliced.token_types.assign(new_len, 0);
                                spliced.positions.resize(new_len * 3);
                                for (int axis = 0; axis < 3; ++axis) {
                                    for (std::size_t i = 0; i < new_len; ++i) {
                                        spliced.positions[static_cast<std::size_t>(axis) * new_len + i] =
                                            static_cast<std::int32_t>(i);
                                    }
                                }
                                if (spliced.identity.rewrite_checkpoint) {
                                    const std::int64_t f = spliced.identity.rewrite_checkpoint->frontier;
                                    if (f >= meet.resume) {
                                        spliced.identity.rewrite_checkpoint->frontier =
                                            static_cast<std::uint32_t>(h + (f - meet.resume));
                                    } else {
                                        spliced.identity.rewrite_checkpoint.reset();
                                    }
                                }
                                auto spliced_prompt = family::PreparedPromptAccess::make(std::move(spliced));
                                auto spliced_base = instance_.program->plan_request_base(
                                    spliced_prompt, request->options.execution);
                                auto spliced_plan = instance_.program->plan_request_for_lane(
                                    lane, spliced_prompt, spliced_base);
                                const std::uint32_t spliced_reuse =
                                    spliced_plan.summary().reusable_prompt_tokens;
                                if (spliced_reuse > best_reuse &&
                                    admission_resources_fit(spliced_plan.summary().reservation,
                                                            admission_capacity_)) {
                                    best_reuse = spliced_reuse;
                                    best_prompt.emplace(std::move(spliced_prompt));
                                    best_plan.emplace(std::move(spliced_plan));
                                }
                            }
                        }
                        if (best_plan) {
                            request->lane_prompts[lane].emplace(std::move(*best_prompt));
                            request->lane_plans[lane].emplace(std::move(*best_plan));
                            request->lane_plan_versions[lane] = version;
                            return;
                        }
                    }
                }
            }
        }
        request->lane_plans[lane].emplace(std::move(default_plan));
        request->lane_plan_versions[lane] = version;
    }

    [[nodiscard]] static std::uint64_t prefix_coalesce_max_ms() noexcept {
        static const std::uint64_t value = [] {
            const char* enabled = std::getenv("LUMENFOLD_PREFIX_COALESCE");
            if (enabled != nullptr && std::strcmp(enabled, "0") == 0) { return std::uint64_t{0}; }
            const char* raw = std::getenv("LUMENFOLD_PREFIX_COALESCE_MAX_MS");
            if (raw == nullptr) { return std::uint64_t{15000}; }
            return static_cast<std::uint64_t>(std::strtoull(raw, nullptr, 10));
        }();
        return value;
    }

    [[nodiscard]] static bool coalesce_vision_boundary_valid(
        const std::vector<family::VisionItem>& items, std::size_t tokens) noexcept {
        bool saw_suffix = false;
        for (const family::VisionItem& item : items) {
            if (item.token_spans.empty()) { return false; }
            const auto& first = item.token_spans.front();
            const auto& last  = item.token_spans.back();
            if (first.count == 0 || last.count == 0 ||
                last.begin > std::numeric_limits<std::size_t>::max() - last.count) {
                return false;
            }
            const std::size_t end = last.begin + last.count;
            if (end <= tokens) {
                if (saw_suffix) { return false; }
            } else if (first.begin >= tokens) {
                saw_suffix = true;
            } else {
                return false;
            }
        }
        return true;
    }

    [[nodiscard]] bool should_coalesce_with_active_prefill(const std::shared_ptr<Request>& request,
                                                           std::uint32_t target_lane) {
        const std::uint64_t max_ms = prefix_coalesce_max_ms();
        if (max_ms == 0 || !request || !request->base_plan ||
            target_lane >= request->lane_plans.size() || !request->lane_plans[target_lane]) {
            return false;
        }
        const auto& exec = request->options.execution;
        if (!exec.allow_prefix_reuse || exec.gpu_prefix || exec.save_gpu_prefix ||
            dflash_candidate_readout(speculative_backend_, exec)) {
            return false;
        }
        if constexpr (requires(const typename Package::Program& p,
                               typename Package::Program& mp) {
                          p.prefill_prefix_state(0U);
                          mp.promote_shared_prefix_capture(0U, 0U, std::uint64_t{0});
                      }) {
            const auto& view = family::PreparedPromptAccess::view(request->prompt);
            if (!view.identity.reusable || view.token_ids.empty()) {
                return false;
            }
            const auto hashes = request->base_plan->shared_prefix_page_hashes();
            if (hashes.empty()) { return false; }
            const auto now = Clock::now();
            if (request->coalesce_wait_until && now >= *request->coalesce_wait_until) {
                return false;
            }
            const std::uint32_t planned_reuse =
                request->lane_plans[target_lane]->summary().reusable_prompt_tokens;
            for (const std::uint32_t active_lane : prefill_lanes_.span()) {
                if (active_lane == target_lane) { continue; }
                const auto info = instance_.program->prefill_prefix_state(active_lane);
                if (!info || info->min_tokens == 0 || info->page_tokens == 0 ||
                    info->page_hashes.empty() || info->lora_slot != exec.lora_slot) {
                    continue;
                }
                const std::uint32_t page_tokens = info->page_tokens;
                const std::size_t min_pages =
                    (static_cast<std::size_t>(info->min_tokens) + page_tokens - 1U) / page_tokens;
                const std::size_t max_shared =
                    std::min<std::size_t>(info->prompt_tokens, view.token_ids.size());
                if (max_shared <= 1U) { continue; }
                const std::size_t max_pages = std::min({hashes.size(), info->page_hashes.size(),
                                                        (max_shared - 1U) / page_tokens});
                if (max_pages < min_pages) { continue; }
                for (std::size_t p = max_pages; p >= min_pages; --p) {
                    const std::uint32_t boundary = static_cast<std::uint32_t>(p * page_tokens);
                    if (boundary <= planned_reuse) { break; }
                    if (view.has_media() &&
                        !coalesce_vision_boundary_valid(view.vision_items, boundary)) {
                        continue;
                    }
                    if (hashes[p - 1] != info->page_hashes[p - 1] ||
                        info->tokens.size() < boundary ||
                        !std::equal(view.token_ids.begin(),
                                    view.token_ids.begin() + boundary,
                                    info->tokens.begin())) {
                        continue;
                    }
                    const bool promoted =
                        boundary > info->cursor &&
                        instance_.program->promote_shared_prefix_capture(
                            active_lane, boundary, hashes[p - 1]);
                    const bool existing_uncrossed =
                        info->shared_capture > info->cursor &&
                        info->shared_capture <= boundary &&
                        info->shared_capture > planned_reuse;
                    if (promoted || existing_uncrossed) {
                        if (!request->coalesce_wait_until) {
                            const auto rem = request->deadline > now
                                                 ? (request->deadline - now)
                                                 : Clock::duration::zero();
                            const auto wait_span = std::min(
                                std::chrono::duration_cast<Clock::duration>(
                                    std::chrono::milliseconds(max_ms)),
                                rem / 2);
                            if (wait_span <= std::chrono::milliseconds(1)) { return false; }
                            request->coalesce_wait_until = now + wait_span;
                        }
                        return true;
                    }
                    break;
                }
            }
        }
        return false;
    }

    void promote_capture_from_pending_peers(std::uint32_t lane,
                                            const std::shared_ptr<Request>& admitted_request) {
        if (prefix_coalesce_max_ms() == 0 || !admitted_request) { return; }
        const auto& exec = admitted_request->options.execution;
        if (!exec.allow_prefix_reuse || exec.gpu_prefix || exec.save_gpu_prefix ||
            dflash_candidate_readout(speculative_backend_, exec)) {
            return;
        }
        if constexpr (requires(const typename Package::Program& p,
                               typename Package::Program& mp) {
                          p.prefill_prefix_state(0U);
                          mp.promote_shared_prefix_capture(0U, 0U, std::uint64_t{0});
                      }) {
            const auto info = instance_.program->prefill_prefix_state(lane);
            if (!info || info->min_tokens == 0 || info->page_tokens == 0 ||
                info->page_hashes.empty() || info->prompt_tokens <= info->cursor + 1U) {
                return;
            }
            std::vector<std::shared_ptr<Request>> peers;
            {
                std::lock_guard lock(queue_mutex_);
                peers.reserve(pending_.size());
                for (const auto& entry : pending_) { peers.push_back(entry); }
            }
            if (peers.empty()) { return; }
            const std::uint32_t page_tokens = info->page_tokens;
            const std::size_t min_pages =
                (static_cast<std::size_t>(info->min_tokens) + page_tokens - 1U) / page_tokens;
            std::size_t best_pages = 0;
            for (const auto& peer : peers) {
                if (!peer || peer->cancelled.load(std::memory_order_acquire)) { continue; }
                const auto& pexec = peer->options.execution;
                if (!pexec.allow_prefix_reuse || pexec.lora_slot != info->lora_slot ||
                    pexec.gpu_prefix || pexec.save_gpu_prefix ||
                    dflash_candidate_readout(speculative_backend_, pexec)) {
                    continue;
                }
                const auto& pview = family::PreparedPromptAccess::view(peer->prompt);
                if (!pview.identity.reusable || pview.token_ids.empty()) {
                    continue;
                }
                const auto peer_hashes = peer->base_plan
                                             ? peer->base_plan->shared_prefix_page_hashes()
                                             : std::span<const std::uint64_t>{};
                if (peer_hashes.empty()) { continue; }
                const std::size_t max_shared =
                    std::min<std::size_t>(info->prompt_tokens, pview.token_ids.size());
                if (max_shared <= 1U) { continue; }
                const std::size_t cap_pages = std::min({info->page_hashes.size(),
                                                        peer_hashes.size(),
                                                        (max_shared - 1U) / page_tokens});
                if (cap_pages < min_pages || cap_pages <= best_pages) { continue; }
                if (info->tokens.size() < cap_pages * page_tokens) { continue; }
                for (std::size_t p = cap_pages; p >= min_pages && p > best_pages; --p) {
                    const std::size_t boundary = p * page_tokens;
                    if (pview.has_media() &&
                        !coalesce_vision_boundary_valid(pview.vision_items, boundary)) {
                        continue;
                    }
                    if (peer_hashes[p - 1] != info->page_hashes[p - 1] ||
                        !std::equal(pview.token_ids.begin(),
                                    pview.token_ids.begin() + boundary,
                                    info->tokens.begin())) {
                        continue;
                    }
                    best_pages = p;
                    break;
                }
            }
            if (best_pages >= min_pages) {
                const std::uint32_t boundary = static_cast<std::uint32_t>(best_pages * page_tokens);
                if (boundary > info->cursor && boundary < info->prompt_tokens) {
                    (void)instance_.program->promote_shared_prefix_capture(
                        lane, boundary, info->page_hashes[best_pages - 1]);
                }
            }
        }
    }

    /// LUMENFOLD_ADMIT_TRACE=1: one line for each admission step that takes 5 ms or more.
    static void admit_trace_step(const char* step, std::uint64_t request_id,
                                 Clock::time_point since) {
        static const bool enabled = std::getenv("LUMENFOLD_ADMIT_TRACE") != nullptr;
        if (!enabled) { return; }
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - since).count();
        if (ms >= 5.0) {
            std::fprintf(stderr, "admit-trace: request %llu %s %.1f ms\n",
                         static_cast<unsigned long long>(request_id), step, ms);
        }
    }

    /// Window KV (LUMENFOLD_KV_BLOCK_TRACE=1, diagnostics only): why the queue head is not
    /// admitted, one line each time the head, the pool's entitled pages or the running count
    /// changes -- the pool, and for each lane its plan's reuse and pages and the two lane tests --
    /// so a head that waits until it expires names what held it.
    void trace_blocked_head(const std::shared_ptr<Request>& head, const char* why) {
        static const bool enabled = std::getenv("LUMENFOLD_KV_BLOCK_TRACE") != nullptr;
        if (!enabled || !head || !head->base_plan) { return; }
        const auto kv = instance_.program->kv_occupancy();
        std::uint32_t running = 0;
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) { running += slots_[lane] != nullptr ? 1U : 0U; }
        const std::array<std::uint64_t, 3> key{head->id, kv.entitled_pages, running};
        if (key == last_block_trace_) { return; }
        last_block_trace_ = key;
        std::string lanes;
        char item[160];
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (slots_[lane] != nullptr) {
                std::snprintf(item, sizeof(item), " L%u:busy", lane);
            } else if (!head->lane_plans[lane]) {
                std::snprintf(item, sizeof(item), " L%u:%s,noplan", lane,
                              instance_.program->has_retained_lane(lane) ? "ret" : "free");
            } else {
                const auto& plan = *head->lane_plans[lane];
                std::snprintf(item, sizeof(item), " L%u:%s,reuse=%u%s,pages=%u,admit=%d,evict=%d", lane,
                              instance_.program->has_retained_lane(lane) ? "ret" : "free",
                              plan.summary().reusable_prompt_tokens, plan.summary().host_restore ? "(host)" : "",
                              plan.summary().admission.main_kv_pages,
                              int(instance_.program->can_admit_lane(lane, plan)),
                              int(instance_.program->can_admit_lane_after_retained_eviction(lane, plan)));
            }
            lanes += item;
        }
        std::fprintf(stderr,
                     "kv-block: head %llu %s: prompt %u reserve %u admission %u | pool entitled %u in_use %u "
                     "mapped %u capacity %u | running %u pressure %d transient %zu |%s\n",
                     static_cast<unsigned long long>(head->id), why, head->base_plan->summary().prompt_tokens,
                     head->base_plan->summary().reservation.main_kv_pages,
                     head->base_plan->summary().admission.main_kv_pages, kv.entitled_pages, kv.pages_in_use,
                     kv.mapped_pages, kv.capacity_pages, running, int(instance_.program->kv_under_pressure()),
                     instance_.request_memory.summary().used_bytes, lanes.c_str());
    }
    std::array<std::uint64_t, 3> last_block_trace_{};

    /// Among free lanes that reuse equally much of a request, the one whose loss costs least:
    /// a lane holding no retained prefix first, then the retained prefix released longest
    /// ago. Picking the lowest index instead handed a new conversation the lane another
    /// agent's conversation was retained on between its turns, and that agent's next turn
    /// then prefilled its whole context again.
    [[nodiscard]] bool cheaper_lane_to_take(std::uint32_t lane, std::uint32_t than) const {
        const bool lane_retained = instance_.program->has_retained_lane(lane);
        const bool than_retained = instance_.program->has_retained_lane(than);
        if (lane_retained != than_retained) { return !lane_retained; }
        return lane_released_at_[lane] < lane_released_at_[than];
    }

    [[nodiscard]] std::optional<LaneChoice>
    find_admission_lane(const std::shared_ptr<Request>& request) {
        std::optional<LaneChoice> selected;
        std::uint32_t selected_reuse = 0;
        // At equal reuse a lane that resumes in place beats a host-tier restore elsewhere (a copy
        // and a second set of pages for a conversation that is still here), then the cheaper lane.
        const auto restores = [&](std::uint32_t lane) {
            return request->lane_plans[lane] && request->lane_plans[lane]->summary().host_restore;
        };
        const auto better = [&](std::uint32_t lane, std::uint32_t reuse) {
            if (!selected || reuse > selected_reuse) { return true; }
            if (reuse < selected_reuse) { return false; }
            if (restores(lane) != restores(selected->lane)) { return !restores(lane); }
            return cheaper_lane_to_take(lane, selected->lane);
        };
        const auto lane_held_by_other_named_session = [&](std::uint32_t lane) {
            if (!instance_.program->has_retained_lane(lane)) { return false; }
            if constexpr (requires { instance_.program->lane_session_id(lane); }) {
                const std::string lane_sid = instance_.program->lane_session_id(lane);
                return !lane_sid.empty() && lane_sid != request->session_id;
            }
            return false;
        };
        // All blank free slots (!has_retained_lane && !has_slot_resources) produce identical
        // plans and admission results; among them only the cheapest (oldest released) can win.
        std::optional<std::uint32_t> canonical_blank_lane;
        const auto is_blank_free_lane = [&](std::uint32_t lane) {
            if (instance_.program->has_retained_lane(lane)) { return false; }
            if constexpr (requires(const typename Package::Program& p, std::uint32_t l) {
                              p.has_slot_resources(l);
                          }) {
                if (instance_.program->has_slot_resources(lane)) { return false; }
            }
            return true;
        };
        const auto can_acquire_slot = [&](std::uint32_t lane) {
            if constexpr (requires(const typename Package::Program& p, std::uint32_t l) {
                              p.can_acquire_slot_resources(l);
                          }) {
                return instance_.program->can_acquire_slot_resources(lane);
            } else {
                (void)lane;
                return true;
            }
        };
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (slots_[lane] != nullptr || lane_held_by_other_named_session(lane)) { continue; }
            if (is_blank_free_lane(lane) &&
                (!canonical_blank_lane ||
                 lane_released_at_[lane] < lane_released_at_[*canonical_blank_lane])) {
                canonical_blank_lane = lane;
            }
        }
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            // A running lane keeps its pages. A frozen lane keeps this slot: its
            // file snapshot is restored onto it, not onto some other lane. A named
            // persistent session in retained_vram keeps its lane unless this request
            // continues that same session_id.
            if (slots_[lane] != nullptr || lane_held_by_other_named_session(lane)) { continue; }
            if (is_blank_free_lane(lane) && (!canonical_blank_lane || lane != *canonical_blank_lane)) {
                continue;
            }
            if (!can_acquire_slot(lane)) { continue; }
            ensure_lane_plan(request, lane);
            const Plan& plan          = *request->lane_plans[lane];
            if (!instance_.request_memory.can_activate_lane(lane, plan.summary().transient_bytes,
                                                           plan.summary().transient_alignment)) { continue; }
            const std::uint32_t reuse = plan.summary().reusable_prompt_tokens;
            if (instance_.program->can_admit_lane(lane, plan) && better(lane, reuse)) {
                selected       = LaneChoice{.lane = lane};
                selected_reuse = reuse;
            }
        }
        if (selected) { return selected; }

        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (slots_[lane] != nullptr || lane_held_by_other_named_session(lane)) { continue; }
            if (is_blank_free_lane(lane) && (!canonical_blank_lane || lane != *canonical_blank_lane)) {
                continue;
            }
            if constexpr (requires(const typename Package::Program& p, std::uint32_t l) {
                              p.can_acquire_lane_state_after_retained_eviction(l);
                          }) {
                if (!instance_.program->can_acquire_lane_state_after_retained_eviction(lane)) {
                    continue;
                }
            } else {
                if (!can_acquire_slot(lane)) { continue; }
            }
            ensure_lane_plan(request, lane);
            const Plan& plan          = *request->lane_plans[lane];
            if (!instance_.request_memory.can_activate_lane(lane, plan.summary().transient_bytes,
                                                           plan.summary().transient_alignment)) { continue; }
            const std::uint32_t reuse = plan.summary().reusable_prompt_tokens;
            if (instance_.program->can_admit_lane_after_retained_eviction(lane, plan) &&
                better(lane, reuse)) {
                selected = LaneChoice{
                    .lane           = lane,
                    .evict_retained = true,
                };
                selected_reuse = reuse;
            }
        }
        return selected;
    }

    [[nodiscard]] AdmissionProgress remove_pending_error(const std::shared_ptr<Request>& request,
                                                         std::exception_ptr error) {
        if (!erase_pending(request)) { return AdmissionProgress::None; }
        clear_protection_if_head(request);
        complete_error(request, std::move(error));
        publish_runtime_stats();
        return AdmissionProgress::ControlProgress;
    }

    [[nodiscard]] AdmissionProgress admit_planned_request(const std::shared_ptr<Request>& request,
                                                          LaneChoice choice,
                                                          BackfillClass backfill_class,
                                                          std::uint64_t backfill_epoch) {
        if (Clock::now() >= request->deadline) {
            return remove_pending_error(
                request, std::make_exception_ptr(RequestError(
                             RequestErrorKind::QueueTimeout,
                             "inference request expired while waiting for admission")));
        }
        if (request->cancelled.load(std::memory_order_acquire)) {
            if (!erase_pending(request)) { return AdmissionProgress::None; }
            clear_protection_if_head(request);
            complete_cancelled(request);
            publish_runtime_stats();
            return AdmissionProgress::ControlProgress;
        }

        const std::uint32_t lane = choice.lane;
        if (!request->lane_plans[lane]) {
            throw std::logic_error("selected admission lane has no request plan");
        }
        if (choice.evict_retained) {
            const auto evict_started = Clock::now();
            bool evicted = false;
            // Oldest-released retained prefixes go first.
            std::vector<std::uint32_t> eviction_order(max_concurrency_);
            std::iota(eviction_order.begin(), eviction_order.end(), 0U);
            std::stable_sort(eviction_order.begin(), eviction_order.end(),
                             [&](std::uint32_t a, std::uint32_t b) {
                                 return lane_released_at_[a] < lane_released_at_[b];
                             });
            for (std::size_t order = 0;
                 order < eviction_order.size() &&
                 !instance_.program->can_admit_lane(lane, *request->lane_plans[lane]);
                 ++order) {
                const std::uint32_t retained_lane = eviction_order[order];
                bool evictable = false;
                if constexpr (requires {
                                  instance_.program->has_evictable_retained_lane(retained_lane);
                              }) {
                    evictable = instance_.program->has_evictable_retained_lane(retained_lane);
                } else {
                    evictable = instance_.program->has_retained_lane(retained_lane);
                }
                if (retained_lane != lane && slots_[retained_lane] == nullptr && evictable) {
                    take_back_retained_lane(retained_lane);
                    invalidate_lane_plans(retained_lane);
                    evicted = true;
                }
            }
            admit_trace_step("evict retained lanes", request->id, evict_started);
            // Window KV: the second pass counted the shared prefixes no kept holder borrows as
            // reclaimable, but only evicting a lane dropped them (evict_retained_lane). With no
            // other lane retained -- every other lane running -- nothing went, and the head was
            // retried until it expired (measured: 8 x 64k, one stream never admitted).
            // Once per head, so a second pass that still disagrees cannot spin the admission loop.
            if (!evicted && idle_release_head_ != request->id &&
                !instance_.program->can_admit_lane(lane, *request->lane_plans[lane])) {
                idle_release_head_ = request->id;
                bool dropped_shared = false;
                while (!instance_.program->can_admit_lane(lane, *request->lane_plans[lane]) &&
                       drop_shared_prefixes_for_admission()) {
                    dropped_shared = true;
                }
                if (dropped_shared) {
                    trace_blocked_head(request, "dropped unborrowed shared prefixes, re-plans");
                    return AdmissionProgress::ControlProgress;
                }
            }
            if (!instance_.program->can_admit_lane(lane, *request->lane_plans[lane])) {
                // `can_admit_lane_after_retained_eviction` chose this lane by summing every
                // `sequences[other].retained && sequences[other].kv`, with no test on the
                // lane's slot; the loop above only evicts lanes whose slot is free, and gates
                // on `has_retained_lane`, which does not test `kv`. The two sets are therefore
                // not the same predicate, and a lane the sum counted can be one the loop
                // declines to free.
                //
                // Today they cannot actually disagree -- `sequence.retained` is set only under
                // `if (terminal)` (program_impl.h `resolve_pending_batch` and
                // `resolve_non_speculative_pending`), and the executor clears every terminal
                // lane's slot inside the same resolution call, before any admission runs, so
                // `retained` never coexists with an occupied slot at this point. That is a
                // reading of two files, not a proof, and it is exactly the shape of invariant
                // that a future prefix, checkpoint or pipeline path breaks quietly.
                //
                // So it is not fatal. Nothing has been taken yet: `erase_pending` is below,
                // the request is still at the front of the queue with its plans, and evicting
                // retained lanes is progress rather than damage. Re-plan this lane and let the
                // round boundary try again. Note what this does NOT do: `try_admit_one` returns
                // straight from here whenever a lane was found, so the `active.size == 0`
                // refusal is never reached on this path. If the pages genuinely never come
                // back, the head is retried until its own queue deadline and then failed with
                // `request_queue_timeout`, and the stuck pages are not reclaimed -- the engine
                // stays alive, which is the point, but the request is not refused early. Claim
                // control progress only when something was actually evicted, so a
                // disagreement that frees nothing cannot spin the admission loop.
                trace_blocked_head(request, evicted ? "evicted retained lanes, still short" : "eviction freed nothing");
                invalidate_lane_plans(lane);
                return evicted ? AdmissionProgress::ControlProgress : AdmissionProgress::None;
            }
        }

        Plan selected_plan = std::move(*request->lane_plans[lane]);
        std::optional<family::PreparedPrompt> selected_prompt;
        if (lane < request->lane_prompts.size() && request->lane_prompts[lane]) {
            selected_prompt = std::move(request->lane_prompts[lane]);
        }
        request->lane_plans[lane].reset();
        if (!erase_pending(request)) { return AdmissionProgress::None; }
        if (!request->admitted) { request->admitted = Clock::now(); }
        release_planning_state(request);

        const RequestPlanSummary summary = selected_plan.summary();
        if (backfill_class == BackfillClass::Temporal) {
            if (!protection_ || protection_->epoch_id != backfill_epoch ||
                summary.service_work_quanta > protection_->temporal_credit) {
                throw std::logic_error("temporal backfill lost its protected credit");
            }
            protection_->temporal_credit -= summary.service_work_quanta;
        }
        clear_protection_if_head(request);

        const bool needs_prefill = summary.reusable_prompt_tokens < summary.prompt_tokens;
        bool target_started      = false;
        // With the deferred first chunk (#30) staging a prompt runs nothing on the GPU: say so, so
        // top_up_prefill_lanes and continuous admission (#41) go on staging the prompts that are
        // waiting, and one round can prefill them together (#14).
        bool ran_gpu_unit        = true;
        try {
            // A resumed request goes on with the budget, tokens and output it already has.
            if (!request->budget) {
                request->budget.emplace(summary.effective_output_tokens,
                                        summary.effective_limit_reason);
                request->generated.reserve(summary.effective_output_tokens);
            }
            request->kv_preemptable = kv_on_demand_ && summary.on_demand_kv;
            if (request->kv_preemptable && !request->kv_original_prompt) {
                request->kv_original_prompt.emplace(request->prompt.clone());
                request->kv_retained_media = prompt_media_bytes(request->prompt);
                kv_media_retained_ += request->kv_retained_media;
            }
            // LUMENFOLD_KV_ADMIT_TRACE=1: one line per admission, in admission order -- what
            // a test reads to check first come, first served and the pages each request took.
            static const bool kv_admit_trace = std::getenv("LUMENFOLD_KV_ADMIT_TRACE") != nullptr;
            if (kv_admit_trace) {
                std::fprintf(stderr,
                             "kv-admit: request %llu lane %u prompt %u reused %u pages %u/%u preemptions %u%s\n",
                             static_cast<unsigned long long>(public_request_id(*request)), lane, summary.prompt_tokens,
                             summary.reusable_prompt_tokens, summary.admission.main_kv_pages,
                             summary.reservation.main_kv_pages, request->kv_preemptions,
                             summary.on_demand_kv ? "" : " reserved");
            }
            request->lane                   = lane;
            request->admission_resources    = summary.admission;
            request->remaining_service_work = summary.service_work_quanta;
            request->prefill_remaining      = summary.prompt_tokens - summary.reusable_prompt_tokens;
            request->backfill_epoch         = backfill_epoch;
            request->backfill_class         = backfill_class;
            request->admitted_flag.store(true, std::memory_order_release);
            slots_[lane]                    = request;
            invalidate_lane_plans(lane);

            TransientRegion transient;
            if (needs_prefill) {
                if (summary.transient_bytes != 0) {
                    instance_.request_memory.activate_lane(lane, summary.transient_bytes, summary.transient_alignment);
                    transient = instance_.request_memory.region(lane);
                }
                stage_prefill(lane);
            }
            publish_runtime_stats();
            request->coalesce_wait_until.reset();
            target_started                = true;
            const auto start_started      = Clock::now();
            const PrefillStepResult first = instance_.program->start_prefill_lane(
                lane, selected_prompt ? std::move(*selected_prompt) : std::move(request->prompt),
                std::move(selected_plan), transient, /*defer_first_chunk=*/true);
            instance_.program->control_bind_lane_session(
                lane, request->session_id,
                request->priority.load(std::memory_order_acquire),
                request->submitted_epoch_ms);
            mark_control_snapshots_dirty();
            admit_trace_step("start prefill", request->id, start_started);
            if (!first.complete && !prefill_lanes_.contains(lane)) {
                // A fully cached prompt can still defer its first-token step (DFlash
                // pipeline stages do this to preserve execution order). Register it
                // even though there were no suffix tokens to reserve above.
                stage_prefill(lane);
            }
            if (!first.complete && prefill_lanes_.contains(lane)) {
                promote_capture_from_pending_peers(lane, request);
            }
            const bool cancel_at_boundary = request->cancelled.load(std::memory_order_acquire);
            const bool ran = first.processed_prompt_tokens != 0 || first.complete;
            if (ran || cancel_at_boundary) {
                const auto resolve_started = Clock::now();
                resolve_prefill_step(request, first, cancel_at_boundary);
                admit_trace_step("resolve prefill step", request->id, resolve_started);
            }
            // New candidate readouts can be staged together in a DFlash engine.
            // Keep GPU-prefix admissions on their old route: changing their batch
            // width also changes the arithmetic of their batched full-vocabulary head.
            // An MTP engine stages its prompts together too: its verify round carries every
            // staged prompt's chunk (launch_mixed_round -> launch_mtp_round), so a burst of
            // arrivals shares one mixed round instead of taking a round each, which at 16
            // lanes on a DGX Spark held the last of a burst 1-3 s for its first token.
            // LUMENFOLD_MTP_STAGE_TOGETHER=0 restores one prompt per pass.
            static const bool kMtpStagesTogether = [] {
                const char* value = std::getenv("LUMENFOLD_MTP_STAGE_TOGETHER");
                return value == nullptr || std::string(value) != "0";
            }();
            static const bool kDFlashStagesTogether = [] {
                const char* value = std::getenv("LUMENFOLD_DFLASH_STAGE_TOGETHER");
                return value == nullptr || std::string(value) != "0";
            }();
            const auto& execution = request->options.execution;
            const bool staged_together =
                speculative_backend_ == SpeculativeBackend::Mtp
                    ? kMtpStagesTogether && !execution.gpu_prefix && !execution.save_gpu_prefix
                    : (speculative_backend_ == SpeculativeBackend::DFlash &&
                       !execution.gpu_prefix && !execution.save_gpu_prefix &&
                       (kDFlashStagesTogether ||
                        dflash_candidate_readout(speculative_backend_, execution)));
            ran_gpu_unit = ran || kPipelined ||
                           (speculative_backend_ != SpeculativeBackend::None && !staged_together);
            publish_runtime_stats();
        } catch (...) {
            const std::exception_ptr error = std::current_exception();
            if (target_started) { instance_.program->abort_lane(lane); }
            if (prefill_lanes_.contains(lane)) {
                release_prefill_owner(lane);
            }
            slots_[lane].reset();
            request->admitted_flag.store(false, std::memory_order_release);
            invalidate_lane_plans(lane);
            note_pages_released();
            mark_control_snapshots_dirty();
            if (is_device_oom(error)) {
                // Survivable, and only this request asked for the memory: its lane is cleaned up
                // above, so it alone fails, in words a client retries, and the lanes decoding
                // beside it carry on.
                complete_error(request, device_oom_failure());
                if constexpr (!kPipelined) {
                    note_device_oom("admitting a request", error, 1);
                    relieve_device_memory();
                    return AdmissionProgress::RanGpuUnit;
                }
                throw;
            }
            complete_error(request, error);
            throw;
        }
        return ran_gpu_unit ? AdmissionProgress::RanGpuUnit : AdmissionProgress::ControlProgress;
    }

    struct ArrivalWaiter {
        std::int32_t priority = 0;
        std::uint64_t order = 0;
        std::shared_ptr<Request> request;
        bool frozen        = false;
        std::uint32_t lane = 0;
        std::optional<LaneChoice> choice;
    };

    [[nodiscard]] bool lane_file_op_inflight(std::uint32_t lane) const noexcept {
        for (const auto& op : lane_file_inflight_) {
            if (op != nullptr && op->lane == lane && !op->finished) { return true; }
        }
        return false;
    }

    /// A slot that still holds GPU pages. A frozen lane has released its pages.
    /// Restoring one has reserved them again and must not be treated as free.
    [[nodiscard]] bool any_page_holder() const {
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            const auto& request = slots_[lane];
            if (request == nullptr) { continue; }
            if (request->spill_frozen && !lane_file_op_inflight(lane)) { continue; }
            if (request->host_kv_spilled) { continue; }
            return true;
        }
        return false;
    }

    [[nodiscard]] bool frozen_waiter_available() const {
        if constexpr (!kLaneFileSpill) {
            return false;
        } else {
            for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                const auto& request = slots_[lane];
                if (request != nullptr && request->spill_frozen && !request->spill_restore_hold &&
                    !request->spill_hold && !lane_file_op_inflight(lane)) {
                    return true;
                }
            }
            return false;
        }
    }

    void collect_arrival_waiters(std::vector<ArrivalWaiter>& waiters) const {
        waiters.clear();
        for (const auto& request : pending_snapshot()) {
            if (request == nullptr) { continue; }
            ArrivalWaiter waiter;
            waiter.priority = request->priority.load(std::memory_order_acquire);
            waiter.order    = request->id;
            waiter.request  = request;
            waiters.push_back(std::move(waiter));
        }
        if constexpr (kLaneFileSpill) {
            for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                const auto& request = slots_[lane];
                if (request == nullptr || !request->spill_frozen || request->spill_restore_hold ||
                    request->spill_hold) {
                    continue;
                }
                if (lane_file_op_inflight(lane)) { continue; }
                ArrivalWaiter waiter;
                waiter.priority = request->priority.load(std::memory_order_acquire);
                waiter.order    = request->id;
                waiter.request  = request;
                waiter.frozen   = true;
                waiter.lane     = lane;
                waiters.push_back(std::move(waiter));
            }
        }
        std::stable_sort(waiters.begin(), waiters.end(),
                         [](const ArrivalWaiter& a, const ArrivalWaiter& b) {
                             return control::priority_arrival_before(
                                 control::PriorityArrivalKey{a.priority, a.order},
                                 control::PriorityArrivalKey{b.priority, b.order});
                         });
    }

    /// The file snapshot fits in free pages. A miss leaves the file where it is.
    [[nodiscard]] bool frozen_snapshot_fits(std::uint32_t lane) {
        if constexpr (!kLaneFileSpill) {
            (void)lane;
            return false;
        } else {
            try {
                const LaneSpillFit fit = instance_.program->lane_files_fit(lane);
                return fit.fits && !fit.missing;
            } catch (...) {
                return false;
            }
        }
    }

    /// Existing file restore: the lane keeps its slot, budget and generated
    /// tokens, and decode continues when the copy finishes. Prefill does not
    /// run. False leaves the lane frozen and does not delete the snapshot.
    [[nodiscard]] bool resume_frozen_waiter(std::uint32_t lane, const std::shared_ptr<Request>& request) {
        if constexpr (!kLaneFileSpill) {
            (void)lane;
            (void)request;
            return false;
        } else {
            if (request == nullptr || !request->spill_frozen || request->spill_restore_hold ||
                request->spill_hold) {
                return false;
            }
            if (request->cancelled.load(std::memory_order_acquire)) { return false; }
            if (lane_file_op_inflight(lane)) { return false; }
            LaneSpillFit fit;
            try {
                fit = instance_.program->lane_files_fit(lane);
            } catch (...) {
                return false;
            }
            if (!fit.fits || fit.missing) { return false; }
            try {
                instance_.program->begin_lane_file_restore(lane);
            } catch (...) {
                try {
                    instance_.program->abort_lane_file_restore(lane);
                } catch (...) {}
                request->admission_resources.main_kv_pages    = 0;
                request->admission_resources.backend_kv_pages = 0;
                request->decode_ready                         = false;
                request->spill_frozen                         = true;
                return false;
            }
            request->admission_resources.main_kv_pages    = request->spill_saved_main;
            request->admission_resources.backend_kv_pages = request->spill_saved_backend;
            auto op           = std::make_shared<LaneControlOp>();
            op->kind          = LaneControlOp::Kind::Resume;
            op->phase         = LaneControlOp::Phase::FlushRestore;
            op->id            = request->options.execution.logged_request_id != 0
                                    ? request->options.execution.logged_request_id
                                    : request->id;
            op->lane          = lane;
            op->status.id     = op->id;
            lane_file_inflight_.push_back(std::move(op));
            lane_file_busy_.store(1, std::memory_order_release);
            log_file_resume(*request, lane, fit);
            return true;
        }
    }

    enum class WaiterProbe : std::uint8_t { Miss, Hit, Restart };

    /// A reservation the whole pool cannot hold is failed. A request that does
    /// not fit in what is free right now stays pending (Restart is only a queue
    /// change: the request was removed, or planning threw).
    [[nodiscard]] WaiterProbe probe_pending_waiter(ArrivalWaiter& waiter) {
        const std::shared_ptr<Request>& request = waiter.request;
        try {
            ensure_base_plan(request);
        } catch (...) {
            (void)remove_pending_error(request, std::current_exception());
            return WaiterProbe::Restart;
        }
        const RequestPlanSummary& summary = request->base_plan->summary();
        if (!admission_resources_fit(summary.reservation, admission_capacity_)) {
            (void)remove_pending_error(
                request, std::make_exception_ptr(RequestError(
                             RequestErrorKind::ContextLengthExceeded,
                             "request reservation exceeds Engine shared KV capacity")));
            return WaiterProbe::Restart;
        }
        try {
            waiter.choice = find_admission_lane(request);
        } catch (...) {
            (void)remove_pending_error(request, std::current_exception());
            return WaiterProbe::Restart;
        }
        return waiter.choice ? WaiterProbe::Hit : WaiterProbe::Miss;
    }

    /// One waiter, the earliest whose pages fit. Pending requests and frozen
    /// lanes share one arrival order (the request id). A running slot is never
    /// a donor. A frozen lane that fits is restored from its file. The others
    /// stay where they are.
    AdmissionProgress try_admit_one() {
        bool control_progress = false;
        const std::uint32_t pass_cap = max_concurrency_ + 2U;
        for (std::uint32_t pass = 0; pass < pass_cap; ++pass) {
            std::vector<ArrivalWaiter> waiters;
            collect_arrival_waiters(waiters);
            if (waiters.empty()) {
                coalescing_pending_ = false;
                protection_.reset();
                return control_progress ? AdmissionProgress::ControlProgress : AdmissionProgress::None;
            }
            bool dropped = false;
            for (const ArrivalWaiter& waiter : waiters) {
                if (waiter.frozen || waiter.request == nullptr) { continue; }
                const std::shared_ptr<Request>& request = waiter.request;
                if (request->cancelled.load(std::memory_order_acquire)) {
                    if (erase_pending(request)) {
                        clear_protection_if_head(request);
                        complete_cancelled(request);
                        publish_runtime_stats();
                        dropped = true;
                    }
                    continue;
                }
                if (Clock::now() >= request->deadline) {
                    if (remove_pending_error(
                            request, std::make_exception_ptr(RequestError(
                                         RequestErrorKind::QueueTimeout,
                                         "inference request expired while waiting for admission"))) !=
                        AdmissionProgress::None) {
                        dropped = true;
                    }
                }
            }
            if (dropped) {
                control_progress = true;
                continue;
            }
            if (prefill_lanes_.full()) {
                return control_progress ? AdmissionProgress::ControlProgress : AdmissionProgress::None;
            }

            const control::QosConfig qos_cfg         = snapshot_qos_config();
            const control::QosRoundDecision qos_dec  = evaluate_qos_state(qos_cfg);
            const bool defer_bg_prefill =
                qos_dec.vip_active && qos_dec.defer_background_prefill;
            bool skipped_for_qos = false;

            // When every free slot is blank and even slot/VRAM headroom is exhausted (with no
            // evictable retained lane), no pending non-frozen waiter can be admitted on this pass.
            bool any_nonblank_free_slot = false;
            std::optional<std::uint32_t> probe_blank_lane;
            for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                if (slots_[lane] != nullptr) { continue; }
                bool slot_held = instance_.program->has_retained_lane(lane);
                if (!slot_held) {
                    if constexpr (requires(const typename Package::Program& p, std::uint32_t l) {
                                      p.has_slot_resources(l);
                                  }) {
                        slot_held = instance_.program->has_slot_resources(lane);
                    }
                }
                if (slot_held) {
                    any_nonblank_free_slot = true;
                    break;
                }
                if (!probe_blank_lane) { probe_blank_lane = lane; }
            }
            bool slot_headroom_exhausted = !any_nonblank_free_slot && !probe_blank_lane;
            if (!any_nonblank_free_slot && probe_blank_lane) {
                bool can_blank_now = true;
                if constexpr (requires(const typename Package::Program& p, std::uint32_t l) {
                                  p.can_acquire_slot_resources(l);
                              }) {
                    can_blank_now =
                        instance_.program->can_acquire_slot_resources(*probe_blank_lane);
                }
                bool can_blank_evict = can_blank_now;
                if (!can_blank_now) {
                    if constexpr (requires(const typename Package::Program& p, std::uint32_t l) {
                                      p.can_acquire_lane_state_after_retained_eviction(l);
                                  }) {
                        can_blank_evict =
                            instance_.program->can_acquire_lane_state_after_retained_eviction(
                                *probe_blank_lane);
                    }
                }
                slot_headroom_exhausted = !can_blank_evict;
            }

            std::vector<std::uint64_t> arrival;
            std::vector<std::uint8_t> fits;
            std::vector<std::uint8_t> coalescing(waiters.size(), 0);
            arrival.reserve(waiters.size());
            fits.reserve(waiters.size());
            bool restart        = false;
            bool any_coalescing = false;
            for (std::size_t i = 0; i < waiters.size(); ++i) {
                ArrivalWaiter& waiter = waiters[i];
                WaiterProbe probe     = WaiterProbe::Miss;
                if (defer_bg_prefill && !waiter.frozen && !qos_cfg.is_vip(waiter.priority)) {
                    skipped_for_qos = true;
                    arrival.push_back(static_cast<std::uint64_t>(i));
                    fits.push_back(0);
                    continue;
                }
                if (waiter.frozen) {
                    if (waiter.request != nullptr &&
                        waiter.request->cancelled.load(std::memory_order_acquire)) {
                        probe = WaiterProbe::Miss;
                    } else {
                        probe = frozen_snapshot_fits(waiter.lane) ? WaiterProbe::Hit : WaiterProbe::Miss;
                    }
                } else if (slot_headroom_exhausted) {
                    // Preserve base_plan validation for oversized/invalid queued requests once.
                    if (!waiter.request->base_plan) {
                        try {
                            ensure_base_plan(waiter.request);
                            if (!admission_resources_fit(waiter.request->base_plan->summary().reservation,
                                                         admission_capacity_)) {
                                (void)remove_pending_error(
                                    waiter.request,
                                    std::make_exception_ptr(RequestError(
                                        RequestErrorKind::ContextLengthExceeded,
                                        "request reservation exceeds Engine shared KV capacity")));
                                probe = WaiterProbe::Restart;
                            }
                        } catch (...) {
                            (void)remove_pending_error(waiter.request, std::current_exception());
                            probe = WaiterProbe::Restart;
                        }
                    }
                } else {
                    probe = probe_pending_waiter(waiter);
                }
                if (probe == WaiterProbe::Restart) {
                    control_progress = true;
                    restart          = true;
                    break;
                }
                if (probe == WaiterProbe::Hit && !waiter.frozen && waiter.choice &&
                    should_coalesce_with_active_prefill(waiter.request, waiter.choice->lane)) {
                    coalescing[i]  = 1;
                    any_coalescing = true;
                    probe          = WaiterProbe::Miss;
                }
                arrival.push_back(static_cast<std::uint64_t>(i));
                fits.push_back(probe == WaiterProbe::Hit ? std::uint8_t{1} : std::uint8_t{0});
                if (probe != WaiterProbe::Hit) { continue; }
                const std::size_t chosen = first_fitting_arrival(
                    std::span<const std::uint64_t>(arrival.data(), arrival.size()),
                    std::span<const std::uint8_t>(fits.data(), fits.size()));
                if (chosen != i) {
                    throw std::logic_error("admission skipped an earlier waiter that fits");
                }
                coalescing_pending_ = any_coalescing;
                if (waiter.frozen) {
                    if (resume_frozen_waiter(waiter.lane, waiter.request)) {
                        return AdmissionProgress::ControlProgress;
                    }
                    // Restore did not start. The snapshot file is unchanged.
                    // Keep walking; this waiter does not take the pages.
                    fits.back() = 0;
                    continue;
                }
                return admit_planned_request(waiter.request, *waiter.choice, BackfillClass::None, 0);
            }
            if (restart) { continue; }
            if (skipped_for_qos) {
                coalescing_pending_ = any_coalescing;
                protection_.reset();
                return control_progress ? AdmissionProgress::ControlProgress : AdmissionProgress::None;
            }
            coalescing_pending_ = any_coalescing;

            // Nobody fit. Idle prefixes are not a running lane. Give one piece
            // back and look again from the front. A request that still does not
            // fit stays pending until pages show up or its own deadline.
            if (!any_page_holder()) {
                for (std::size_t i = 0; i < waiters.size(); ++i) {
                    const ArrivalWaiter& waiter = waiters[i];
                    if (waiter.frozen || waiter.request == nullptr || coalescing[i] != 0) { continue; }
                    if (release_idle_kv_for_head(waiter.request)) {
                        trace_blocked_head(waiter.request, "released idle KV, re-plans");
                        control_progress = true;
                        restart          = true;
                    }
                    break;
                }
            }
            if (restart) { continue; }
            for (std::size_t i = 0; i < waiters.size(); ++i) {
                const ArrivalWaiter& waiter = waiters[i];
                if (waiter.frozen || waiter.request == nullptr || !waiter.request->base_plan ||
                    coalescing[i] != 0) {
                    continue;
                }
                const bool device_wait = instance_.program->kv_under_pressure() ||
                                         instance_.request_memory.summary().used_bytes != 0;
                const char* why = device_wait              ? "waits for device memory"
                                  : any_page_holder()       ? "waits for running lanes"
                                                            : "waits for pages";
                trace_blocked_head(waiter.request, why);
                break;
            }
            protection_.reset();
            return control_progress ? AdmissionProgress::ControlProgress : AdmissionProgress::None;
        }
        protection_.reset();
        return control_progress ? AdmissionProgress::ControlProgress : AdmissionProgress::None;
    }

    /// Admit every waiter that fits, one at a time, earliest first. Stops when
    /// the next one does not fit, a GPU unit ran, or nothing is left waiting.
    AdmissionProgress admit_available_waiters() {
        AdmissionProgress progress = AdmissionProgress::None;
        for (std::uint32_t n = 0; n < max_concurrency_; ++n) {
            const AdmissionProgress step = try_admit_one();
            if (step == AdmissionProgress::None) { break; }
            progress = step;
            if (step == AdmissionProgress::RanGpuUnit) { break; }
            const bool frozen = frozen_waiter_available();
            bool pending      = false;
            {
                std::lock_guard lock(queue_mutex_);
                pending = !pending_.empty();
            }
            if (!pending && !frozen) { break; }
            if (pending && !frozen) {
                bool lane_free = false;
                for (std::uint32_t lane = 0; lane < max_concurrency_ && !lane_free; ++lane) {
                    lane_free = slots_[lane] == nullptr;
                }
                if (!lane_free) { break; }
            }
        }
        return progress;
    }

    /// After a slot finishes or a freeze commits, offer the freed pages before
    /// the next decode. Running lanes are grown only after this, and only with
    /// what the waiters did not take. Their own pages are not taken.
    AdmissionProgress admit_after_pages_released() {
        if (!pages_released_) { return AdmissionProgress::None; }
        const auto started          = Clock::now();
        AdmissionProgress progress = AdmissionProgress::None;
        for (std::uint32_t n = 0; n < max_concurrency_; ++n) {
            if (!pages_released_) { break; }
            pages_released_ = false;
            const AdmissionProgress step = admit_available_waiters();
            if (step != AdmissionProgress::None) { progress = step; }
            if (step == AdmissionProgress::RanGpuUnit) { break; }
            if (step == AdmissionProgress::None && !pages_released_) { break; }
        }
        seg_timer_.admit += std::chrono::duration<double>(Clock::now() - started).count();
        return progress;
    }


    // ---- Steady-state pipeline (step C3) ------------------------------------------------
    struct GroupMeta {
        RoundMembership membership;
        std::array<std::uint32_t, runtime::kMaximumMixedPrefills> staged{};
        std::size_t staged_count  = 0;
        std::uint32_t prefill_lane = 0;
        std::uint32_t next_lane     = 0;
        std::uint32_t next_vip_lane = 0;
        bool prefill_flight        = false;
        bool previous_prefill      = false;
        control::QosConfig last_qos_cfg;
        control::QosRoundDecision last_qos_dec;
    };
    std::vector<GroupMeta> group_meta_;

    void pipelined_iteration(bool have_pending) {
        auto& program = *instance_.program;
        const std::uint32_t groups = program.group_count();
        if (group_meta_.size() != groups) { group_meta_.resize(groups); }
        // M3-C: an elastic window class compacts between rounds, never under one in flight.
        if constexpr (requires { program.kv_round_boundary(); }) {
            bool idle = true;
            for (std::uint32_t g = 0; g < groups && idle; ++g) { idle = !program.group_in_flight(g); }
            if (idle) { program.kv_round_boundary(); }
        }
        const control::QosConfig qos_cfg = snapshot_qos_config();
        if (qos_cfg.enabled()) { reorder_prefill_lanes_for_qos(qos_cfg); }
        control::QosRoundDecision qos_dec = evaluate_qos_state(qos_cfg);
        // Admission is CPU-only (deferred first chunk) and stages the prompt into the mixed
        // prefill set; top_up admits while that set has room and a lane is free, which is
        // exactly the bound the set can hold.
        if (have_pending) {
            const auto t_admit = Clock::now();
            top_up_prefill_lanes();
            if (qos_cfg.enabled()) { reorder_prefill_lanes_for_qos(qos_cfg); }
            qos_dec = evaluate_qos_state(qos_cfg);
            seg_timer_.admit += std::chrono::duration<double>(Clock::now() - t_admit).count();
            admit_trace_step("top-up admission pass (all steps)", 0, t_admit);
        }
        // The round's width, for a draft head deciding whether a verify pays: every lane that
        // is decode-ready, whichever group it rides in.
        {
            std::uint32_t decode_lanes = 0;
            const bool vip_round_only = qos_dec.vip_only_round || qos_dec.isolated_vip_round;
            for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                const auto& request = slots_[lane];
                if (request == nullptr || !request->decode_ready) { continue; }
                const bool is_vip =
                    qos_cfg.enabled() &&
                    qos_cfg.is_vip(request->priority.load(std::memory_order_acquire));
                if (vip_round_only && !is_vip) { continue; }
                if (qos_dec.background_only_round && is_vip) { continue; }
                ++decode_lanes;
            }
            program.set_round_width_hint(decode_lanes);
        }
        // Launch every idle group that has work.
        bool launched = false;
        bool any_decode_launched = false;
        bool any_vip_prefill_launched = false;
        bool deferred_bg_prefill = false;
        const bool any_vip_prefill_pipelined = has_vip_prefill(qos_cfg);
        for (std::uint32_t g = 0; g < groups; ++g) {
            // A group whose flight finished inside an earlier launch of this same loop is
            // handed back by the next tick; until then its lane is neither decode-ready nor
            // free of its prefill, and relaunching it would advance a step that already ran.
            if (program.group_in_flight(g) || program.group_finished_pending(g)) { continue; }
            GroupMeta& meta = group_meta_[g];
            meta.membership = RoundMembership{};
            meta.last_qos_cfg = qos_cfg;
            meta.last_qos_dec = qos_dec;
            if (!qos_cfg.enabled()) {
                for (std::uint32_t offset = 0;
                     offset < max_concurrency_ && meta.membership.size < max_round_rows_;
                     ++offset) {
                    const auto lane = static_cast<std::uint32_t>(
                        (static_cast<std::uint64_t>(meta.next_lane) + offset) % max_concurrency_);
                    if (lane % groups != g) { continue; }
                    const auto& request = slots_[lane];
                    if (request == nullptr || !request->decode_ready) { continue; }
                    if (!request->budget) { throw std::logic_error("decode-ready request has no generation budget"); }
                    meta.membership.lanes[meta.membership.size]   = lane;
                    meta.membership.budgets[meta.membership.size] = request->budget->round_budget();
                    ++meta.membership.size;
                }
            } else {
                if (qos_dec.include_vip_decode) {
                    struct VipDecodeCandidate {
                        std::uint32_t lane = 0;
                        std::int32_t priority = 0;
                        std::uint64_t arrival_seq = 0;
                        RoundBudget budget{};
                    };
                    std::vector<VipDecodeCandidate> vip_candidates;
                    vip_candidates.reserve(max_concurrency_);
                    for (std::uint32_t offset = 0; offset < max_concurrency_; ++offset) {
                        const auto lane = static_cast<std::uint32_t>(
                            (static_cast<std::uint64_t>(meta.next_vip_lane) + offset) % max_concurrency_);
                        if (lane % groups != g) { continue; }
                        const auto& request = slots_[lane];
                        if (request == nullptr || !request->decode_ready) { continue; }
                        const std::int32_t prio =
                            request->priority.load(std::memory_order_acquire);
                        if (!qos_cfg.is_vip(prio)) { continue; }
                        if (!request->budget) { throw std::logic_error("decode-ready request has no generation budget"); }
                        vip_candidates.push_back(VipDecodeCandidate{
                            .lane        = lane,
                            .priority    = prio,
                            .arrival_seq = request->id,
                            .budget      = request->budget->round_budget(),
                        });
                    }
                    std::sort(vip_candidates.begin(), vip_candidates.end(),
                              [](const VipDecodeCandidate& a, const VipDecodeCandidate& b) {
                                  return control::priority_arrival_before(
                                      control::PriorityArrivalKey{a.priority, a.arrival_seq},
                                      control::PriorityArrivalKey{b.priority, b.arrival_seq});
                              });
                    for (const auto& vip : vip_candidates) {
                        if (meta.membership.size >= max_round_rows_) { break; }
                        meta.membership.lanes[meta.membership.size]   = vip.lane;
                        meta.membership.budgets[meta.membership.size] = vip.budget;
                        ++meta.membership.size;
                    }
                }
                if (qos_dec.include_background_decode) {
                    for (std::uint32_t offset = 0;
                         offset < max_concurrency_ && meta.membership.size < max_round_rows_;
                         ++offset) {
                        const auto lane = static_cast<std::uint32_t>(
                            (static_cast<std::uint64_t>(meta.next_lane) + offset) % max_concurrency_);
                        if (lane % groups != g) { continue; }
                        const auto& request = slots_[lane];
                        if (request == nullptr || !request->decode_ready) { continue; }
                        if (qos_cfg.is_vip(request->priority.load(std::memory_order_acquire))) { continue; }
                        if (!request->budget) { throw std::logic_error("decode-ready request has no generation budget"); }
                        meta.membership.lanes[meta.membership.size]   = lane;
                        meta.membership.budgets[meta.membership.size] = request->budget->round_budget();
                        ++meta.membership.size;
                    }
                }
            }
            // Staged prompts of this group: any of them can take a lone prefill step; only the
            // ones the program can advance inside a mixed round ride with the decode lanes.
            meta.staged_count       = 0;
            std::uint32_t lone_lane = max_concurrency_;
            const bool defer_bg_now =
                qos_dec.vip_active &&
                (qos_dec.defer_background_prefill ||
                 (!any_vip_prefill_pipelined && qos_dec.vip_only_round && !meta.membership.empty()));
            for (const std::uint32_t candidate : prefill_lanes_.span()) {
                if (candidate % groups != g) { continue; }
                const auto& owner = slots_[candidate];
                if (owner == nullptr || owner->decode_ready) { continue; }
                const bool owner_vip =
                    qos_cfg.enabled() &&
                    qos_cfg.is_vip(owner->priority.load(std::memory_order_acquire));
                if (qos_dec.background_only_round && owner_vip) { continue; }
                if (defer_bg_now && !owner_vip) {
                    deferred_bg_prefill = true;
                    continue;
                }
                if (owner_vip) { any_vip_prefill_launched = true; }
                if (lone_lane == max_concurrency_) { lone_lane = candidate; }
                if (!program.mixed_round_supported(candidate, meta.membership.size)) { continue; }
                if (meta.staged_count > 0 &&
                    qos_cfg.enabled() &&
                    qos_cfg.is_vip(slots_[meta.staged[0]]->priority.load(std::memory_order_acquire)) &&
                    !owner_vip) {
                    continue;
                }
                if (meta.staged_count > 0 && is_readout(*owner) != is_readout(*slots_[meta.staged[0]])) { continue; }
                meta.staged[meta.staged_count++] = candidate;
            }
            const auto effective_staged_cap = [&](std::uint32_t first_lane) noexcept -> std::uint32_t {
                if (!qos_dec.vip_active || qos_dec.prefill_chunk_cap == 0) { return 0U; }
                const auto& owner = slots_[first_lane];
                if (owner != nullptr &&
                    qos_cfg.is_vip(owner->priority.load(std::memory_order_acquire))) {
                    return 0U;
                }
                return qos_dec.prefill_chunk_cap;
            };
            // Pipeline groups already divide the available prompts. A group may never reach
            // the single-device batch target, and clearing its staged set to wait also sent
            // it through the synchronous lone-prefill fallback below. Advance ready prompts
            // immediately through an asynchronous mixed flight, including a single prompt.
            meta.prefill_flight = false;
            if (meta.staged_count > 0 && !meta.membership.empty()) {
                meta.previous_prefill = false;
                last_round_ = LastRound{"mixed", static_cast<std::uint32_t>(meta.membership.size), meta.staged[0], last_round_.index + 1};
                control::ScopedQosPrefillCap cap_guard(effective_staged_cap(meta.staged[0]));
                program.launch_group_mixed(g, std::span<const std::uint32_t>(meta.staged.data(), meta.staged_count),
                                           meta.membership.lane_span(), meta.membership.budget_span());
                launched = true;
                any_decode_launched = true;
            } else if (lone_lane != max_concurrency_ &&
                       (meta.membership.empty() || !meta.previous_prefill)) {
                meta.previous_prefill = true;
                // Run a prompt separately when it cannot share a decode round.
                // Alternate with ready decode lanes so image encoding cannot starve them.
                static const bool zero_lane_mixed = std::getenv("LUMENFOLD_PIPELINE_LONE_PREFILL") == nullptr;
                if (zero_lane_mixed && meta.staged_count > 0) {
                    last_round_ = LastRound{"mixed", 0, meta.staged[0], last_round_.index + 1};
                    control::ScopedQosPrefillCap cap_guard(effective_staged_cap(meta.staged[0]));
                    program.launch_group_mixed(g, std::span<const std::uint32_t>(meta.staged.data(), meta.staged_count),
                                               std::span<const std::uint32_t>{}, std::span<const RoundBudget>{});
                    launched = true;
                    continue;
                }
                meta.staged_count   = 0;
                meta.prefill_lane   = lone_lane;
                meta.prefill_flight = true;
                last_round_ = LastRound{"prefill", 0, meta.prefill_lane, last_round_.index + 1};
                control::ScopedQosPrefillCap cap_guard(effective_staged_cap(meta.prefill_lane));
                program.launch_group_prefill(g, meta.prefill_lane);
                launched = true;
            } else if (!meta.membership.empty()) {
                meta.previous_prefill = false;
                last_round_ = LastRound{"decode", static_cast<std::uint32_t>(meta.membership.size), 0, last_round_.index + 1};
                program.launch_group_decode(g, meta.membership.lane_span(), meta.membership.budget_span());
                launched = true;
                any_decode_launched = true;
            }
        }
        if (any_decode_launched) {
            record_qos_decode_round(qos_dec, 1);
        } else if (launched && any_vip_prefill_launched) {
            record_qos_vip_prefill_round(qos_dec);
        }
        if (deferred_bg_prefill && qos_dec.vip_active) {
            qos_bg_prefill_deferred_rounds_.fetch_add(1ULL, std::memory_order_relaxed);
        }
        if (!program.any_in_flight() && !program.has_finished_pending()) {
            if (!launched) { std::this_thread::sleep_for(std::chrono::microseconds(200)); }
            return;
        }
        const auto t_round = Clock::now();
        const std::vector<std::uint32_t> finished = program.tick();
        seg_timer_.decode += std::chrono::duration<double>(Clock::now() - t_round).count();
        for (const std::uint32_t g : finished) {
            GroupMeta& meta = group_meta_[g];
            const auto& result = program.group_result(g);
            if (!meta.membership.empty() &&
                result.kind != std::remove_reference_t<decltype(program)>::FlightKind::Prefill) {
                if (!meta.last_qos_cfg.enabled()) {
                    meta.next_lane =
                        (meta.membership.lanes[meta.membership.size - 1] + 1U) % max_concurrency_;
                } else {
                    for (const std::uint32_t m_lane : meta.membership.lane_span()) {
                        const auto& req = slots_[m_lane];
                        if (req == nullptr) { continue; }
                        if (meta.last_qos_cfg.is_vip(req->priority.load(std::memory_order_acquire))) {
                            meta.next_vip_lane = (m_lane + 1U) % max_concurrency_;
                        } else {
                            meta.next_lane = (m_lane + 1U) % max_concurrency_;
                        }
                    }
                }
            }
            switch (result.kind) {
            case std::remove_reference_t<decltype(program)>::FlightKind::Decode:
                process_decode_round(meta.membership, result.round, meta.last_qos_cfg,
                                     meta.last_qos_dec, /*advance_global_cursor=*/false);
                ++cumulative_stats_.decode_rounds;
                seg_timer_.decode_rounds += 1;
                break;
            case std::remove_reference_t<decltype(program)>::FlightKind::Mixed:
                process_decode_round(meta.membership, result.mixed.round, meta.last_qos_cfg,
                                     meta.last_qos_dec, /*advance_global_cursor=*/false);
                if (!meta.membership.empty()) ++cumulative_stats_.decode_rounds;
                seg_timer_.mixed_rounds += 1;
                for (std::size_t i = 0; i < result.mixed.prefill_count && i < meta.staged_count; ++i) {
                    const auto owner = slots_[meta.staged[i]];
                    if (owner == nullptr) { continue; }
                    const bool cancelled_now = owner->cancelled.load(std::memory_order_acquire);
                    resolve_prefill_step(owner, result.mixed.prefill_at(i), cancelled_now);
                }
                publish_runtime_stats();
                break;
            case std::remove_reference_t<decltype(program)>::FlightKind::Prefill: {
                const auto owner = slots_[meta.prefill_lane];
                if (owner != nullptr) {
                    const bool cancelled_now = owner->cancelled.load(std::memory_order_acquire);
                    resolve_prefill_step(owner, result.prefill, cancelled_now);
                }
                publish_runtime_stats();
                break;
            }
            }
        }
    }

    void run_decode_round(const RoundMembership& membership,
                          const control::QosConfig& qos_cfg = {},
                          const control::QosRoundDecision& qos_dec = {}) {
        const std::span<const std::uint32_t> lanes = membership.lane_span();
        // Round chaining (PATCHES.md #32): burst pure-decode stretches, but
        // admission rides the round cadence (one attempt per GPU unit), so
        // the burst length must yield to admission: single rounds while a
        // prefill is staged or a lane is free, full bursts only on full lanes.
        //
        // A free lane takes single rounds whether or not a request waits yet:
        // one that arrived mid-burst waited out the rest of it, up to eight
        // rounds, before its prefill could start, and a closed-loop client's
        // next turn lands just after the burst that finished its last one
        // began. MEASURED (Qwen3-8B-FP8, one H100, 512-token prompts): TTFT
        // p50 52 -> 19 ms at two users, 30 -> 19-20 ms at three to sixteen,
        // the same decode tok/s in total (each stream's share of the round
        // time moves from waiting to decoding); one stream decodes as fast
        // (210 tok/s; Qwen3-0.6B 690 -> 685, Qwen3.5-0.8B 565 -> 563).
        // Under queue pressure: MEASURED (4B, 100 users, 90 s) free-lane
        // bursts of 1 -> 2,661 tok/s, 2 -> 2,174, 4 -> 1,708, with TTFT
        // 1.7 s / 3.3 s / 5.5 s: delaying a free lane's refill by even ONE
        // round costs far more than the host serial a burst amortises.
        // LUMENFOLD_FREE_LANE_BURST repeats the measurement.
        static const std::uint32_t kFreeLaneBurst = [] {
            const char* raw = std::getenv("LUMENFOLD_FREE_LANE_BURST");
            return raw != nullptr ? static_cast<std::uint32_t>(std::max(1, std::atoi(raw))) : 4U;
        }();
        // LUMENFOLD_BURST_CAP caps the full-lane burst (bisection knob:
        // the burst chains rounds device-side, and a mid-burst stop token makes
        // the resolution unwind — cap 1 removes that whole path).
        static const std::uint32_t kSaturatedBurst = [] {
            const char* raw = std::getenv("LUMENFOLD_BURST_CAP");
            return raw != nullptr ? static_cast<std::uint32_t>(std::max(1, std::atoi(raw))) : 8U;
        }();
        std::uint32_t burst_limit = kSaturatedBurst;
        if (qos_dec.throttling_background || !prefill_lanes_.empty() || has_pending_waiters()) {
            burst_limit = 1;
        } else {
            for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                if (slots_[lane] == nullptr) {
                    burst_limit = kFreeLaneBurst;
                    break;
                }
            }
        }
        instance_.program->set_round_burst_limit(burst_limit);
        const auto ready = std::count_if(
            slots_.begin(), slots_.end(),
            [](const auto& request) { return request && request->decode_ready; });
        instance_.program->set_round_width_hint(
            (qos_dec.vip_only_round || qos_dec.background_only_round || qos_dec.isolated_vip_round)
                ? static_cast<std::uint32_t>(lanes.size())
                : static_cast<std::uint32_t>(ready));
        instance_.program->set_dflash_queue_pressure(
            pending_waiter_count(), static_cast<std::uint32_t>(prefill_lanes_.size()));
        const BatchedGeneratedRound round = [&] {
            try {
                return instance_.program->decode_batch(lanes, membership.budget_span());
            } catch (const std::bad_alloc& error) {
                throw DeviceOutOfMemory(
                    std::string("device allocation failed during decode round: ") + error.what());
            }
        }();
        // Commit round/QoS telemetry before complete_success wakes HTTP clients (anonymous slot
        // VMM unmap runs inside process_decode_round -> remove_completed_slot).
        ++cumulative_stats_.decode_rounds;
        record_qos_decode_round(qos_dec, membership.size);
        process_decode_round(membership, round, qos_cfg, qos_dec);
    }

    // Mixed-token round (PATCHES.md #30): one forward advances the staged
    // prefill by a chunk and produces one decode token per active lane.
    // Stage more prompts alongside the ones already waiting, so a single mixed round prefills
    // several at once (#80). Admission with a deferred first chunk is CPU-only, so this costs
    // nothing on the GPU; it stops as soon as an admission would run a unit or finds no work.
    void top_up_prefill_lanes() {
        for (std::uint32_t spins = 0; !prefill_lanes_.full() && spins < max_concurrency_; ++spins) {
            {
                std::lock_guard lock(queue_mutex_);
                if (pending_.empty()) { return; }
            }
            bool lane_free = false;
            for (std::uint32_t lane = 0; lane < max_concurrency_ && !lane_free; ++lane) {
                lane_free = slots_[lane] == nullptr;
            }
            if (!lane_free) { return; }
            const std::size_t before = prefill_lanes_.size();
            if (try_admit_one() != AdmissionProgress::ControlProgress) { return; }
            // A frozen restore (or a cancellation) made progress without staging
            // a prompt. The queue may still hold a prompt that fits.
            if (prefill_lanes_.size() == before) { continue; }
        }
    }

    /// A staged prompt with nothing left to compute (its last chunk ran in an earlier round),
    /// which only needs its first token sampled. LUMENFOLD_EAGER_FINISH=0 leaves such
    /// prompts to the alternation with decode rounds, in staging order.
    [[nodiscard]] std::optional<std::uint32_t>
    staged_prompt_at_end(const control::QosConfig& qos_cfg = {}, bool vip_only = false) const {
        static const bool kEagerFinish = [] {
            const char* raw = std::getenv("LUMENFOLD_EAGER_FINISH");
            return raw == nullptr || std::string(raw) != "0";
        }();
        if (!kEagerFinish) { return std::nullopt; }
        for (const std::uint32_t lane : prefill_lanes_.span()) {
            const auto& owner = slots_[lane];
            if (owner != nullptr && !owner->decode_ready && owner->prefill_remaining == 0) {
                if (vip_only && qos_cfg.enabled() &&
                    !qos_cfg.is_vip(owner->priority.load(std::memory_order_acquire))) {
                    continue;
                }
                return lane;
            }
        }
        return std::nullopt;
    }

    /// Returns how many staged prompts the round advanced.
    std::size_t run_mixed_round(const RoundMembership& membership,
                                const control::QosConfig& qos_cfg = {},
                                const control::QosRoundDecision& qos_dec = {},
                                std::uint32_t qos_prefill_cap = 0) {
        if (prefill_lanes_.empty()) { throw std::logic_error("no request owns staged prefill"); }
        const std::uint32_t lane = prefill_lanes_.front();
        const auto request       = slots_[lane];
        if (request == nullptr || request->decode_ready) {
            throw std::logic_error("staged prefill lane has invalid request state");
        }
        const bool front_vip =
            qos_cfg.enabled() &&
            qos_cfg.is_vip(request->priority.load(std::memory_order_acquire));
        const std::span<const std::uint32_t> lanes = membership.lane_span();
        // Only the prompts the program can still advance ride this round.
        std::array<std::uint32_t, runtime::kMaximumMixedPrefills> staged{};
        std::size_t staged_count = 0;
        for (const std::uint32_t candidate : prefill_lanes_.span()) {
            if (!instance_.program->mixed_round_supported(candidate, membership.size)) { continue; }
            const auto& owner = slots_[candidate];
            if (owner == nullptr || owner->decode_ready) { continue; }
            if (front_vip && !qos_cfg.is_vip(owner->priority.load(std::memory_order_acquire))) {
                continue;
            }
            if (is_readout(*owner) != is_readout(*request)) { continue; }
            staged[staged_count++] = candidate;
        }
        if (staged_count == 0) { throw std::logic_error("mixed round has no advanceable prefill"); }
        const std::uint32_t effective_cap = front_vip ? 0U : qos_prefill_cap;
        const MixedRoundResult mixed = [&] {
            control::ScopedQosPrefillCap cap_guard(effective_cap);
            try {
                return instance_.program->advance_prefill_mixed(
                    std::span<const std::uint32_t>(staged.data(), staged_count), lanes,
                    membership.budget_span());
            } catch (const std::bad_alloc& error) {
                throw DeviceOutOfMemory(
                    std::string("device allocation failed during mixed round: ") + error.what());
            }
        }();
        // What each decode lane got out of the round, for the decode share: a verify round
        // licenses several tokens per lane, an ordinary one exactly one.
        last_mixed_tokens_per_lane_ = 1.0;
        if (!lanes.empty() && mixed.round.row_counts.size() >= lanes.size()) {
            std::uint64_t licensed = 0;
            for (std::size_t row = 0; row < lanes.size(); ++row) {
                licensed += static_cast<std::uint64_t>(std::max(mixed.round.row_counts[row], 1));
            }
            last_mixed_tokens_per_lane_ = static_cast<double>(licensed) / static_cast<double>(lanes.size());
        }
        // Commit round/QoS telemetry before complete_success wakes HTTP clients.
        if (!membership.empty()) {
            ++cumulative_stats_.decode_rounds;
            record_qos_decode_round(qos_dec, membership.size);
        } else if (qos_dec.background_only_round) {
            record_qos_bg_prefill_only_round(qos_dec);
        }
        process_decode_round(membership, mixed.round, qos_cfg, qos_dec);
        // Resolve each staged prompt against its own result. resolve_prefill_step can retire a
        // lane and edit prefill_lanes_, so the lanes were captured before the round ran.
        for (std::size_t i = 0; i < mixed.prefill_count && i < staged_count; ++i) {
            const auto owner = slots_[staged[i]];
            if (owner == nullptr) { continue; }
            const bool cancelled_now = owner->cancelled.load(std::memory_order_acquire);
            resolve_prefill_step(owner, mixed.prefill_at(i), cancelled_now);
        }
        publish_runtime_stats();
        return mixed.prefill_count;
    }

    void process_decode_round(const RoundMembership& membership,
                              const BatchedGeneratedRound& round,
                              const control::QosConfig& qos_cfg = {},
                              const control::QosRoundDecision& qos_dec = {},
                              bool advance_global_cursor = true) {
        (void)qos_dec;
        const std::span<const std::uint32_t> lanes = membership.lane_span();
        std::optional<std::uint32_t> last_vip_lane;
        std::optional<std::uint32_t> last_bg_lane;
        const bool qos_on = qos_cfg.enabled();

        std::array<std::uint8_t, kMaximumBatchColumns> cancelled{};
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            const std::uint32_t lane = lanes[row];
            const auto& req          = slots_[lane];
            if (qos_on && req != nullptr) {
                if (qos_cfg.is_vip(req->priority.load(std::memory_order_acquire))) {
                    last_vip_lane = lane;
                } else {
                    last_bg_lane = lane;
                }
            }
            cancelled[row] =
                req->cancelled.load(std::memory_order_acquire) ? 1U : 0U;
        }

        if (round.row_stride == 0 ||
            (!round.row_counts.empty() && round.row_counts.size() != lanes.size()) ||
            round.tokens.size() < static_cast<std::size_t>(round.row_stride) * lanes.size()) {
            throw std::logic_error("decode batch returned an invalid ragged layout");
        }

        const auto t_preview = Clock::now();
        std::array<std::uint32_t, kMaximumBatchColumns> accepted{};
        std::array<std::uint8_t, kMaximumBatchColumns> terminal{};
        std::array<FinishReason, kMaximumBatchColumns> finish_reasons{};
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            const std::uint32_t lane = lanes[row];
            const auto& request      = slots_[lane];
            const std::uint32_t count =
                round.row_counts.empty() ? 1U : static_cast<std::uint32_t>(round.row_counts[row]);
            if (count == 0 || count > round.row_stride) {
                throw std::logic_error("decode batch returned an invalid licensed row extent");
            }
            const auto row_tokens =
                round.tokens.subspan(row * round.row_stride, static_cast<std::size_t>(count));
            if (cancelled[row]) {
                (void)request->output.preview_terminal(FinishReason::Cancelled);
                accepted[row]       = 0;
                terminal[row]       = 1;
                finish_reasons[row] = FinishReason::Cancelled;
                continue;
            }
            OutputDecision decision{};
            try {
                decision = request->output.preview(row_tokens, request->budget->remaining(),
                                                   request->budget->limit_reason());
            } catch (const std::exception& error) {
                // Name the row before the worker dies: which lane, how deep, and
                // the token ids it just produced. Cheap, and it is what turned a
                // "mixed rounds corrupt sometimes" report into a root cause.
                std::string ids;
                for (const TokenId id : row_tokens) {
                    ids += std::to_string(id);
                    ids += ' ';
                }
                std::fprintf(stderr,
                             "decode round row %zu/%zu lane %u gen=%zu tokens=[ %s]: %s (%s)\n",
                             row, lanes.size(), lane, request->generated.size(), ids.c_str(),
                             error.what(),
                             instance_.program->last_mixed_round_description(row).c_str());
                std::fflush(stderr);
                // LUMENFOLD_SURVIVE_CORRUPTION=1: a diagnostic mode that
                // fails only the corrupted request and keeps serving, so one
                // run collects many attributed events. Never a production
                // setting — a corrupted stream must be fatal by default.
                static const bool survive =
                    std::getenv("LUMENFOLD_SURVIVE_CORRUPTION") != nullptr;
                if (!survive) { throw; }
                (void)request->output.preview_terminal(FinishReason::Cancelled);
                accepted[row]       = 0;
                terminal[row]       = 1;
                finish_reasons[row] = FinishReason::Cancelled;
                cancelled[row]      = 1;
                continue;
            }
            if (decision.accepted_tokens == 0 || decision.accepted_tokens > count ||
                (!decision.finished() && decision.accepted_tokens != count)) {
                throw std::logic_error("output policy returned an invalid licensed prefix");
            }
            accepted[row]       = decision.accepted_tokens;
            terminal[row]       = decision.finished() ? 1 : 0;
            finish_reasons[row] = decision.finish_reason;
            if (request->pending_terminal_park.active && !terminal[row]) {
                (void)request->output.preview_terminal(FinishReason::Cancelled);
                terminal[row]       = 1;
                finish_reasons[row] = FinishReason::Cancelled;
            }
        }

        seg_timer_.preview += std::chrono::duration<double>(Clock::now() - t_preview).count();
        const auto t_resolve = Clock::now();
        if (!lanes.empty()) { // a zero-lane mixed round (pipelined prefill) has nothing to resolve
            instance_.program->resolve_pending_batch(
                lanes, std::span<const std::uint32_t>(accepted.data(), lanes.size()),
                std::span<const std::uint8_t>(terminal.data(), lanes.size()),
                std::span<const std::uint8_t>(cancelled.data(), lanes.size()));
        }
        seg_timer_.resolve += std::chrono::duration<double>(Clock::now() - t_resolve).count();

        const auto t_append = Clock::now();
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            const std::uint32_t lane = lanes[row];
            const auto& request      = slots_[lane];
            if (!cancelled[row]) {
                const auto row_tokens = round.tokens.subspan(
                    row * round.row_stride, static_cast<std::size_t>(accepted[row]));
                note_lora_version(*request);
                request->generated.insert(request->generated.end(), row_tokens.begin(),
                                          row_tokens.end());
                request->generated_count.store(static_cast<std::uint32_t>(request->generated.size()),
                                               std::memory_order_release);
                // A route without probabilities contributes NaN rather than nothing,
                // so the two vectors stay the same length and a client reading them
                // together cannot silently pair a token with another token's number.
                if (round.logprobs.size() >= round.tokens.size()) {
                    const auto row_logprobs = round.logprobs.subspan(
                        row * round.row_stride, static_cast<std::size_t>(accepted[row]));
                    request->generated_logprobs.insert(request->generated_logprobs.end(),
                                                       row_logprobs.begin(), row_logprobs.end());
                } else {
                    request->generated_logprobs.insert(request->generated_logprobs.end(),
                                                       accepted[row],
                                                       std::numeric_limits<float>::quiet_NaN());
                }
                request->budget->commit(accepted[row]);
                consume_service_work(request, accepted[row]);
            }
            auto published = request->output.commit_preview();
            if (!request->first_token && accepted[row] != 0) {
                request->first_token = Clock::now();
            }
            append_output(request, std::move(published));
            if (!cancelled[row]) append_scores(request);
            static const bool trace_rounds = std::getenv("LUMENFOLD_ROUND_TRACE") != nullptr;
            if (trace_rounds && accepted[row] != 0) {
                std::fprintf(stderr, "round-trace: decode-commit lane=%u tokens=%u\n", lane, accepted[row]);
            }
            if (terminal[row]) {
                const std::shared_ptr<Request> req_keep = request;
                auto park_info = req_keep->pending_terminal_park;
                req_keep->pending_terminal_park.active = false;
                req_keep->pending_terminal_park.promise.reset();
                auto finished_result = prepare_success(req_keep, finish_reasons[row]);
                remove_completed_slot(lane);
                bool snapshot_refreshed = false;
                if (park_info.active && park_info.promise) {
                    invalidate_lane_plans(lane);
                    pages_released_ = true;
                    try {
                        const auto fam_target = to_family_tier_target(park_info.target);
                        const auto prog_res   = instance_.program->control_park_lane(
                            lane, req_keep->session_id, fam_target,
                            req_keep->priority.load(std::memory_order_acquire), epoch_ms_now());
                        refresh_control_snapshots_safe();
                        snapshot_refreshed = true;
                        control::SessionActionResult out;
                        out.http_status = prog_res.http_status;
                        out.ok          = prog_res.ok;
                        out.error       = prog_res.error;
                        out.error_code  = prog_res.error_code;
                        if (prog_res.session) { out.session = to_session_snapshot(*prog_res.session); }
                        park_info.promise->set_value(std::move(out));
                    } catch (...) {
                        mark_control_snapshots_dirty();
                        try {
                            park_info.promise->set_exception(std::current_exception());
                        } catch (...) {}
                    }
                }
                if (!snapshot_refreshed && !req_keep->session_id.empty()) {
                    refresh_control_snapshots_safe();
                }
                publish_success(req_keep, std::move(finished_result));
            }
        }
        seg_timer_.append += std::chrono::duration<double>(Clock::now() - t_append).count();
        if (!lanes.empty() && advance_global_cursor) {
            if (!qos_on) {
                next_decode_lane_ = (lanes.back() + 1U) % max_concurrency_;
            } else {
                if (last_vip_lane) { next_vip_decode_lane_ = (*last_vip_lane + 1U) % max_concurrency_; }
                if (last_bg_lane) { next_decode_lane_ = (*last_bg_lane + 1U) % max_concurrency_; }
            }
        }
        cumulative_stats_.decode_row_rounds += lanes.size();
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            if (!cancelled[row]) { cumulative_stats_.committed_decode_tokens += accepted[row]; }
        }
        const auto t_stats = Clock::now();
        publish_runtime_stats();
        seg_timer_.stats += std::chrono::duration<double>(Clock::now() - t_stats).count();
    }

    std::unique_lock<std::mutex> lock_awake_execution() {
        while (pause_waiters_.load(std::memory_order_acquire) > 0) { std::this_thread::yield(); }
        auto lock = pause_execution();
        // Sleep may have won the execution lock after this worker left the queue
        // wait. Recheck before touching program state or unmapped device memory.
        if (asleep()) { lock.unlock(); }
        return lock;
    }

    /// What the requests caught by an engine-wide failure are told.
    ///
    /// A fatal out of the worker loop belongs to the engine, not to whichever requests happened
    /// to be in flight when it fired, and handing them the raw internal exception made every
    /// protocol layer blame the caller for it: a scheduler invariant came back as HTTP 400 with
    /// the scheduler's own message (`decision-index-v1/out-full/logs/server-gpu0-8140.log`
    /// lines 515, 518, 519), and 4xx is exactly what no client retries. Every request submitted
    /// after this point is refused by `submit` with `Unavailable`; give the ones already here
    /// the same answer, so the whole outage reads as one retryable condition. The fatal's own
    /// text is not lost -- the worker prints it on its `engine worker loop fatal:` line before
    /// calling this. A `RequestError` is already the engine's client-facing vocabulary (this is
    /// also the shutdown path), so it is passed through untouched.
    [[nodiscard]] static bool is_device_oom(const std::exception_ptr& error) noexcept {
        if (!error) { return false; }
        try {
            std::rethrow_exception(error);
        } catch (const DeviceOutOfMemory&) {
            return true;
        } catch (...) {
            return false;
        }
    }

    /// What a request is told when its round ran out of device memory: the engine is still
    /// serving, so this is a capacity refusal (HTTP 429), which clients retry and OpenRouter does
    /// not count as downtime -- not the 503 of an engine that is gone.
    [[nodiscard]] static std::exception_ptr device_oom_failure() noexcept {
        return std::make_exception_ptr(RequestError(
            RequestErrorKind::Overloaded,
            "the GPU ran out of memory while serving this request; the engine is still serving "
            "and the request may be retried"));
    }

    /// A round could not get device memory (`DeviceOutOfMemory`: in practice the KV pool mapping
    /// a granule when demand outran the reserve, after it has already given back its free
    /// granules and tried again). The CUDA context is intact, so this is not the end of the
    /// worker: every request holding a lane fails with a retryable error and its lane is aborted,
    /// which returns its KV pages; the per-round state is reset; requests still queued stay
    /// queued; and the loop goes on. Every lane is failed, not only the one that asked for
    /// memory, because the round may have queued work for all of them before it stopped.
    ///
    /// Returns false when the device turns out not to be usable after all (a sticky error when
    /// draining it), in which case everything has been failed as a fatal would.
    bool recover_from_device_oom(const char* what) noexcept {
        std::size_t in_flight = 0;
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            in_flight += slots_[lane] != nullptr ? 1U : 0U;
        }
        std::fprintf(stderr,
                     "engine round #%llu (kind=%s batch=%u prefill_lane=%u lanes=%u) ran out of "
                     "device memory: %s; failing the %zu requests in flight with 429 and "
                     "continuing\n",
                     static_cast<unsigned long long>(last_round_.index), last_round_.kind,
                     last_round_.batch, last_round_.prefill_lane, max_concurrency_, what, in_flight);
        std::fflush(stderr);
        // Let whatever the round already queued finish before its lanes' pages are returned.
        const cudaError_t drained = cudaDeviceSynchronize();
        if (drained != cudaSuccess) {
            std::fprintf(stderr, "engine worker loop fatal: device unusable after out of memory: %s\n",
                         cudaGetErrorString(drained));
            fail_all(std::make_exception_ptr(std::runtime_error(cudaGetErrorString(drained))));
            return false;
        }
        const std::exception_ptr error = device_oom_failure();
        try {
            std::scoped_lock execution_lock(execution_mutex_);
            if (!prefill_lanes_.empty()) {
                instance_.request_memory.deactivate();
                prefill_lanes_.clear();
            }
            protection_.reset();
            for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                if (slots_[lane] != nullptr) {
                    instance_.program->abort_lane(lane);
                    complete_error(slots_[lane], error);
                    slots_[lane].reset();
                    invalidate_lane_plans(lane);
                }
            }
            relieve_device_memory();
            ++device_oom_rounds_;
            publish_runtime_stats();
            refresh_control_snapshots_locked();
        } catch (...) {
            fail_all(std::current_exception());
            return false;
        }
        return true;
    }

    /// An out-of-memory that cost only the request being admitted (see try_admit): said once,
    /// counted with the rounds.
    void note_device_oom(const char* during, const std::exception_ptr& error,
                         std::size_t failed) noexcept {
        std::string what = "unknown";
        try {
            std::rethrow_exception(error);
        } catch (const std::exception& exception) {
            what = exception.what();
        } catch (...) {
        }
        std::fprintf(stderr,
                     "engine ran out of device memory %s: %s; failing %zu request with 429 and "
                     "continuing\n",
                     during, what.c_str(), failed);
        std::fflush(stderr);
        ++device_oom_rounds_;
        publish_runtime_stats();
    }

    /// After an out-of-memory: give back what idle lanes hold (the prefix cache's retained
    /// lanes) so the next round has room, instead of meeting the same shortage again. The
    /// caller holds the execution lock. Best effort.
    void relieve_device_memory() noexcept {
        try {
            for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                bool evictable = false;
                if constexpr (requires { instance_.program->has_evictable_retained_lane(lane); }) {
                    evictable = instance_.program->has_evictable_retained_lane(lane);
                } else {
                    evictable = instance_.program->has_retained_lane(lane);
                }
                if (slots_[lane] == nullptr && evictable) {
                    instance_.program->evict_retained_lane(lane);
                    invalidate_lane_plans(lane);
                }
            }
            if constexpr (requires(typename Package::Program& p) { p.drop_oldest_shared_prefix(); }) {
                while (instance_.program->drop_oldest_shared_prefix()) {
                    for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                        invalidate_lane_plans(lane);
                    }
                }
            }
            instance_.program->kv_settle();
        } catch (...) {
        }
    }

    [[nodiscard]] static std::exception_ptr client_facing_failure(std::exception_ptr error) noexcept {
        if (!error) {
            return std::make_exception_ptr(
                RequestError(RequestErrorKind::Unavailable, "inference engine is unavailable"));
        }
        try {
            std::rethrow_exception(error);
        } catch (const RequestError&) {
            return error;
        } catch (...) {
            return std::make_exception_ptr(RequestError(
                RequestErrorKind::Unavailable,
                "the inference engine failed while this request was in flight"));
        }
    }

    void fail_all(std::exception_ptr fatal) noexcept {
        const std::exception_ptr error = client_facing_failure(std::move(fatal));
        std::scoped_lock execution_lock(execution_mutex_);
        std::vector<std::shared_ptr<Request>> pending;
        {
            std::lock_guard lock(queue_mutex_);
            failed_ = true;
            pending.assign(pending_.begin(), pending_.end());
            pending_.clear();
        }
        if (!prefill_lanes_.empty()) {
            instance_.request_memory.deactivate();
            prefill_lanes_.clear();
        }
        protection_.reset();
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (slots_[lane] != nullptr) {
                instance_.program->abort_lane(lane);
                complete_error(slots_[lane], error);
                slots_[lane].reset();
            }
        }
        for (const auto& request : pending) { complete_error(request, error); }
        publish_runtime_stats();
        refresh_control_snapshots_locked();
    }

    struct LaneControlOp {
        enum class Kind { Freeze, Resume, Cancel };
        enum class Phase { Queued, FlushCapture, FlushRestore };
        Kind kind     = Kind::Freeze;
        Phase phase   = Phase::Queued;
        std::uint64_t id = 0;
        std::string directory;
        bool hold = false;
        std::uint32_t lane = 0;
        std::mutex mu;
        std::condition_variable cv;
        bool finished = false;
        LaneControlStatus status;
    };
    std::deque<std::shared_ptr<LaneControlOp>> lane_ops_;
    std::vector<std::shared_ptr<LaneControlOp>> lane_file_inflight_;
    std::atomic<int> lane_file_busy_{0};

    [[nodiscard]] static bool logged_id_matches(const Request& request, std::uint64_t id) noexcept {
        if (request.options.execution.logged_request_id == id) { return true; }
        return request.options.execution.logged_request_id == 0 && request.id == id;
    }

    struct LoggedLane {
        std::uint32_t lane = 0;
        std::shared_ptr<Request> request;
    };

    [[nodiscard]] std::vector<LoggedLane> find_logged_lanes(std::uint64_t id) const {
        std::vector<LoggedLane> logged;
        std::vector<LoggedLane> fallback;
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (slots_[lane] == nullptr) { continue; }
            if (slots_[lane]->options.execution.logged_request_id == id) {
                logged.push_back(LoggedLane{lane, slots_[lane]});
            } else if (logged_id_matches(*slots_[lane], id)) {
                fallback.push_back(LoggedLane{lane, slots_[lane]});
            }
        }
        return logged.empty() ? fallback : logged;
    }

    [[nodiscard]] bool logged_id_is_pending(std::uint64_t id) const {
        std::lock_guard lock(queue_mutex_);
        for (const auto& request : pending_) {
            if (request && logged_id_matches(*request, id)) { return true; }
        }
        return false;
    }

    [[nodiscard]] static int lane_op_status(const std::exception& error) {
        const std::string message = error.what();
        if (message.find("not between") != std::string::npos || message.find("does not fit") != std::string::npos ||
            message.find("not frozen") != std::string::npos || message.find("already has") != std::string::npos ||
            message.find("missing") != std::string::npos || message.find("not restorable") != std::string::npos) {
            return 409;
        }
        return 500;
    }

    static void finish_lane_op(const std::shared_ptr<LaneControlOp>& op) {
        {
            std::lock_guard lock(op->mu);
            op->finished = true;
        }
        op->cv.notify_all();
    }

    void fail_lane_op(const std::shared_ptr<LaneControlOp>& op, int status, std::string error) {
        op->status.http_status = status;
        op->status.id          = op->id;
        op->status.error       = std::move(error);
        if (op->status.state.empty() && status == 409) { op->status.state = "rejected"; }
        finish_lane_op(op);
    }

    [[nodiscard]] bool lane_group_in_flight(std::uint32_t lane) const {
        if constexpr (requires(typename Package::Program& program) {
                          program.group_in_flight(std::uint32_t{});
                          program.group_count();
                      }) {
            const std::uint32_t groups = instance_.program->group_count();
            return groups > 0 && instance_.program->group_in_flight(lane % groups);
        } else {
            (void)lane;
            return false;
        }
    }

    LaneControlStatus submit_lane_op(typename LaneControlOp::Kind kind, std::uint64_t id, std::string directory,
                                     bool hold = false) {
        if constexpr (!kLaneFileSpill) {
            LaneControlStatus status;
            status.http_status = 501;
            status.id          = id;
            status.error       = "this engine cannot freeze a lane";
            return status;
        }
        auto op        = std::make_shared<LaneControlOp>();
        op->kind       = kind;
        op->id         = id;
        op->directory  = std::move(directory);
        op->hold       = hold;
        op->status.id  = id;
        {
            std::lock_guard lock(queue_mutex_);
            if (stopping_ || failed_ || asleep_) {
                LaneControlStatus status;
                status.http_status = 503;
                status.id          = id;
                status.error       = asleep_ ? "the model is asleep; wake it with POST /wake_up"
                                             : "inference engine is unavailable";
                return status;
            }
            lane_ops_.push_back(op);
        }
        queue_cv_.notify_all();
        std::unique_lock lock(op->mu);
        op->cv.wait(lock, [&] { return op->finished; });
        return op->status;
    }

    void fill_freeze_status(LaneControlOp& op, const LaneSpillCapture& report) const {
        op.status.http_status = 200;
        op.status.id          = op.id;
        op.status.state       = "frozen";
        op.status.dir         = op.directory;
        op.status.frontier    = report.frontier;
        op.status.chunks      = report.chunks;
        op.status.text_pages  = report.text_pages;
        op.status.backend_pages = report.backend_pages;
        op.status.bytes       = report.bytes;
        op.status.boundary    = report.boundary;
    }

    void start_lane_op(const std::shared_ptr<LaneControlOp>& op) {
        if constexpr (!kLaneFileSpill) {
            fail_lane_op(op, 501, "this engine cannot freeze a lane");
            return;
        }
        if (op->kind == LaneControlOp::Kind::Cancel) {
            const auto hits = find_logged_lanes(op->id);
            bool deleted    = false;
            {
                std::lock_guard lock(queue_mutex_);
                for (auto& request : pending_) {
                    if (request && logged_id_matches(*request, op->id)) {
                        deleted = deleted || !request->spill_dir.empty();
                        request->cancelled.store(true, std::memory_order_release);
                    }
                }
            }
            if (hits.empty() && !logged_id_is_pending(op->id)) {
                fail_lane_op(op, 404, "no running request with this id");
                return;
            }
            for (const LoggedLane& hit : hits) {
                deleted = deleted || !hit.request->spill_dir.empty();
                hit.request->cancelled.store(true, std::memory_order_release);
            }
            cancel_active_requests(snapshot_cancellations());
            (void)expire_pending_requests();
            op->status.http_status = 200;
            op->status.id          = op->id;
            op->status.state       = "cancelled";
            op->status.deleted     = deleted;
            finish_lane_op(op);
            return;
        }
        const auto hits = find_logged_lanes(op->id);
        if (hits.size() != 1) {
            if (hits.empty() && logged_id_is_pending(op->id)) {
                fail_lane_op(op, 409, "request is waiting and has no lane yet");
            } else if (hits.empty()) {
                fail_lane_op(op, 404, "no running request with this id");
            } else {
                fail_lane_op(op, 409, "request occupies more than one lane");
            }
            return;
        }
        const LoggedLane& hit       = hits.front();
        const auto& request         = hit.request;
        op->lane                    = hit.lane;
        if (op->kind == LaneControlOp::Kind::Freeze) {
            if (!request->decode_ready || prefill_lanes_.contains(hit.lane) || request->spill_frozen) {
                fail_lane_op(op, 409, request->spill_frozen ? "lane is already frozen" : "request is not between tokens");
                return;
            }
            request->decode_ready = false;
            request->spill_dir    = op->directory;
            try {
                instance_.program->capture_lane_files(hit.lane, op->directory);
            } catch (const std::exception& error) {
                request->decode_ready = true;
                request->spill_dir.clear();
                try {
                    instance_.program->discard_lane_files(hit.lane);
                } catch (...) {}
                fail_lane_op(op, lane_op_status(error), error.what());
                return;
            }
            op->phase = LaneControlOp::Phase::FlushCapture;
            lane_file_inflight_.push_back(op);
            return;
        }
        if (!request->spill_frozen) {
            fail_lane_op(op, 409, "lane is not frozen");
            return;
        }
        if (lane_file_op_inflight(hit.lane)) {
            fail_lane_op(op, 409, "lane restore is already in progress");
            return;
        }
        // The caller asked. A failed auto-restore may try again. A fit miss
        // below does not delete the snapshot and does not drop a hold.
        request->spill_restore_hold = false;
        LaneSpillFit fit;
        try {
            fit = instance_.program->lane_files_fit(hit.lane);
        } catch (const std::exception& error) {
            fail_lane_op(op, lane_op_status(error), error.what());
            return;
        }
        if (!fit.fits) {
            op->status.http_status       = 409;
            op->status.id                = op->id;
            op->status.state             = "frozen";
            op->status.error             = fit.missing ? "snapshot files are missing" : "snapshot does not fit in free GPU pages";
            op->status.text_pages        = fit.text_pages;
            op->status.backend_pages     = fit.backend_pages;
            op->status.free_text_pages   = fit.free_text_pages;
            op->status.free_backend_pages = fit.free_backend_pages;
            op->status.dir               = request->spill_dir;
            finish_lane_op(op);
            return;
        }
        const bool held = request->spill_hold;
        request->spill_hold = false;
        try {
            instance_.program->begin_lane_file_restore(hit.lane);
        } catch (const std::exception& error) {
            request->spill_hold = held;
            try {
                instance_.program->abort_lane_file_restore(hit.lane);
            } catch (...) {}
            op->status.text_pages         = fit.text_pages;
            op->status.backend_pages      = fit.backend_pages;
            op->status.free_text_pages    = fit.free_text_pages;
            op->status.free_backend_pages = fit.free_backend_pages;
            op->status.state              = "frozen";
            fail_lane_op(op, lane_op_status(error), error.what());
            return;
        }
        request->admission_resources.main_kv_pages    = request->spill_saved_main;
        request->admission_resources.backend_kv_pages = request->spill_saved_backend;
        op->phase = LaneControlOp::Phase::FlushRestore;
        lane_file_inflight_.push_back(op);
        log_file_resume(*request, hit.lane, fit);
    }

    void service_lane_file_ops() {
        if constexpr (kLaneFileSpill) { service_lane_file_ops_body(); }
    }

    void service_lane_file_ops_body() {
        for (auto it = lane_file_inflight_.begin(); it != lane_file_inflight_.end();) {
            const std::shared_ptr<LaneControlOp> op = *it;
            const auto& request = op->lane < slots_.size() ? slots_[op->lane] : std::shared_ptr<Request>{};
            if (request == nullptr || request->cancelled.load(std::memory_order_acquire)) {
                fail_lane_op(op, 409, "request was cancelled");
                it = lane_file_inflight_.erase(it);
                continue;
            }
            try {
                if (op->phase == LaneControlOp::Phase::FlushCapture) {
                    const LaneFilePoll poll = instance_.program->poll_lane_file_capture(op->lane);
                    if (poll == LaneFilePoll::Pending) {
                        ++it;
                        continue;
                    }
                    if (poll != LaneFilePoll::Done) {
                        request->decode_ready = true;
                        request->spill_dir.clear();
                        fail_lane_op(op, 500, "writing the lane snapshot failed");
                        it = lane_file_inflight_.erase(it);
                        continue;
                    }
                    instance_.program->commit_lane_file_capture(op->lane);
                    request->spill_saved_main    = request->admission_resources.main_kv_pages;
                    request->spill_saved_backend = request->admission_resources.backend_kv_pages;
                    request->admission_resources.main_kv_pages    = 0;
                    request->admission_resources.backend_kv_pages = 0;
                    request->spill_frozen = true;
                    request->spill_hold   = op->hold;
                    // GPU pages are back. Admission runs before the next decode
                    // and gives them to the earliest waiter that fits, unless this
                    // freeze asked to hold.
                    note_pages_released();
                    fill_freeze_status(*op, instance_.program->lane_file_report(op->lane));
                    request->spill_bytes = op->status.bytes;
                    publish_runtime_stats();
                    mark_control_snapshots_dirty();
                    finish_lane_op(op);
                    it = lane_file_inflight_.erase(it);
                    continue;
                }
                const LaneFilePoll poll = instance_.program->poll_lane_file_restore(op->lane);
                if (poll == LaneFilePoll::Pending) {
                    ++it;
                    continue;
                }
                if (poll != LaneFilePoll::Done) {
                    request->admission_resources.main_kv_pages    = 0;
                    request->admission_resources.backend_kv_pages = 0;
                    request->decode_ready = false;
                    request->spill_frozen = true;
                    // The program released the pages it had reserved for the
                    // copy. Do not retry this lane until some other completion
                    // frees pages, and do not delete its file.
                    request->spill_restore_hold = true;
                    pages_released_             = true;
                    fail_lane_op(op, 500, "reading the lane snapshot failed");
                    it = lane_file_inflight_.erase(it);
                    continue;
                }
                request->spill_frozen = false;
                request->spill_restore_hold = false;
                request->spill_hold = false;
                request->decode_ready = true;
                const LaneSpillCapture report = instance_.program->lane_file_report(op->lane);
                op->status.http_status   = 200;
                op->status.id            = op->id;
                op->status.state         = "running";
                op->status.dir           = request->spill_dir;
                op->status.text_pages    = report.text_pages;
                op->status.backend_pages = report.backend_pages;
                op->status.frontier      = report.frontier;
                op->status.chunks        = report.chunks;
                op->status.bytes         = report.bytes;
                op->status.boundary      = report.boundary;
                publish_runtime_stats();
                mark_control_snapshots_dirty();
                finish_lane_op(op);
                it = lane_file_inflight_.erase(it);
            } catch (const std::exception& error) {
                if (op->phase == LaneControlOp::Phase::FlushCapture && request != nullptr) {
                    // commit throws before it releases pages. Keep decoding on the GPU copy.
                    request->decode_ready = true;
                    request->spill_frozen = false;
                    request->spill_dir.clear();
                    try {
                        instance_.program->discard_lane_files(op->lane);
                    } catch (...) {}
                } else if (op->phase == LaneControlOp::Phase::FlushRestore && request != nullptr) {
                    // The copy did not finish. Back to frozen, file kept, pages
                    // released again. Auto-resume waits for another completion.
                    try {
                        instance_.program->abort_lane_file_restore(op->lane);
                    } catch (...) {}
                    request->admission_resources.main_kv_pages    = 0;
                    request->admission_resources.backend_kv_pages = 0;
                    request->decode_ready                         = false;
                    request->spill_frozen                         = true;
                    request->spill_restore_hold                   = true;
                    pages_released_                               = true;
                }
                fail_lane_op(op, lane_op_status(error), error.what());
                it = lane_file_inflight_.erase(it);
            }
        }
        std::shared_ptr<LaneControlOp> next;
        {
            std::lock_guard lock(queue_mutex_);
            if (!lane_ops_.empty()) { next = lane_ops_.front(); }
        }
        if (next) {
            bool defer = false;
            if (next->kind != LaneControlOp::Kind::Cancel) {
                const auto hits = find_logged_lanes(next->id);
                defer           = hits.size() == 1 && lane_group_in_flight(hits.front().lane);
            }
            if (!defer) {
                {
                    std::lock_guard lock(queue_mutex_);
                    if (!lane_ops_.empty() && lane_ops_.front() == next) { lane_ops_.pop_front(); }
                }
                try {
                    start_lane_op(next);
                } catch (const std::exception& error) {
                    fail_lane_op(next, lane_op_status(error), error.what());
                }
            }
        }
        const bool busy = !lane_file_inflight_.empty();
        lane_file_busy_.store(busy ? 1 : 0, std::memory_order_release);
    }

    void worker_loop() noexcept {
        // This thread was born with the process default device, not the engine's.
        if (const cudaError_t selected = cudaSetDevice(device_); selected != cudaSuccess) {
            std::fprintf(stderr, "engine worker loop fatal: cudaSetDevice(%d): %s\n", device_,
                         cudaGetErrorString(selected));
            fail_all(std::make_exception_ptr(std::runtime_error(cudaGetErrorString(selected))));
            return;
        }
        // Every round this thread runs must resolve op-plane state (Marlin
        // scratch, LoRA banks) in this engine's context -- the same one target
        // construction bound, so captured-graph addresses and eager calls agree.
        if (ops_context_ != nullptr) { ops::bind_ops_context(ops_context_); }
        bool previous_unit_was_decode    = false;
        bool idle_offload_done           = false;
        bool idle_vram_reclaimed         = true;
        bool wide_pools_trim_pending     = false;
        std::optional<Clock::time_point> idle_since;
        std::uint32_t idle_offload_polls = 0;
        std::uint64_t idle_offload_seen  = 0;
        const auto idle_reclaim_cooldown = []() noexcept -> std::chrono::seconds {
            const char* raw = std::getenv("LUMENFOLD_IDLE_RECLAIM_SECONDS");
            if (raw != nullptr && *raw != '\0') {
                const long v = std::strtol(raw, nullptr, 10);
                return std::chrono::seconds(v > 0 ? v : 0);
            }
            return std::chrono::seconds(3);
        }();
        const auto offload_progress_count = [&]() noexcept -> std::uint64_t {
            if constexpr (requires(const typename Package::Program& p) { p.host_kv_stats(); }) {
                const auto stats = instance_.program->host_kv_stats();
                return stats.offloads + stats.spills + stats.entries;
            } else {
                return 0ULL;
            }
        };
        for (;;) {
            {
                std::unique_lock lock(queue_mutex_);
                // Preemptive sleep parks the loop here between rounds even with
                // active lanes; their state is in the offloaded arenas and the
                // requests resume exactly where they stopped after wake.
                queue_cv_.wait(lock, [&] { return !asleep_ || stopping_; });
                // A frozen lane still occupies its slot, but it is not decoding. Waiting on
                // "any slot" here would spin for the whole freeze. A file read in flight
                // wakes on a short timeout so poll can see the ticket finish.
                const auto lane_busy = [&](std::uint32_t lane) {
                    const auto& request = slots_[lane];
                    if (request == nullptr) { return false; }
                    if (request->decode_ready || request->host_kv_spilled ||
                        prefill_lanes_.contains(lane)) {
                        return true;
                    }
                    return lane_group_in_flight(lane);
                };
                if (!stopping_ && pending_.empty()) {
                    bool working = false;
                    for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) { working = working || lane_busy(lane); }
                    const bool file_busy = lane_file_busy_.load(std::memory_order_acquire) != 0;
                    bool need_offload = false;
                    if (!working && lane_ops_.empty() && !file_busy && !idle_offload_done) {
                        if constexpr (requires(const typename Package::Program& p) {
                                          { p.has_pending_background_offload() } -> std::same_as<bool>;
                                      }) {
                            need_offload = instance_.program->has_pending_background_offload();
                        }
                    }
                    if (!working && lane_ops_.empty() && !file_busy && !need_offload) {
                        idle_offload_done  = false;
                        idle_offload_polls = 0;
                        if (!idle_since.has_value()) { idle_since = Clock::now(); }
                        if (wide_pools_trim_pending || !control_snapshot_settled_idle_ ||
                            control_snapshot_dirty_.load(std::memory_order_acquire)) {
                            const bool trim_wide = wide_pools_trim_pending;
                            bool executed        = false;
                            lock.unlock();
                            {
                                auto execution_lock = lock_awake_execution();
                                if (execution_lock.owns_lock()) {
                                    if (trim_wide) {
                                        if constexpr (requires(typename Package::Program& p) {
                                                          p.background_offload();
                                                      }) {
                                            instance_.program->background_offload();
                                        }
                                    }
                                    refresh_control_snapshots_locked();
                                    control_snapshot_settled_idle_ = true;
                                    executed                       = true;
                                }
                            }
                            if (executed && trim_wide) { wide_pools_trim_pending = false; }
                            continue;
                        }
                        const auto wake_pred = [&] {
                            return stopping_ || !lane_ops_.empty() ||
                                   lane_file_busy_.load(std::memory_order_acquire) != 0 ||
                                   (!pending_.empty() && !asleep_) ||
                                   (!asleep_ &&
                                    (!control_snapshot_settled_idle_ ||
                                     control_snapshot_dirty_.load(std::memory_order_acquire)));
                        };
                        if (!idle_vram_reclaimed && !asleep_ &&
                            idle_reclaim_cooldown.count() > 0) {
                            const auto now     = Clock::now();
                            const auto elapsed = now >= *idle_since
                                                     ? (now - *idle_since)
                                                     : Clock::duration::zero();
                            const bool expired =
                                (elapsed >= idle_reclaim_cooldown) ||
                                !queue_cv_.wait_for(lock, idle_reclaim_cooldown - elapsed,
                                                    wake_pred);
                            if (expired) {
                                if (!stopping_ && !asleep_ && pending_.empty() &&
                                    lane_ops_.empty() &&
                                    lane_file_busy_.load(std::memory_order_acquire) == 0) {
                                    lock.unlock();
                                    {
                                        auto execution_lock = lock_awake_execution();
                                        if (execution_lock.owns_lock()) {
                                            if constexpr (requires {
                                                              instance_.program
                                                                  ->reclaim_idle_transient_vram();
                                                          }) {
                                                instance_.program->reclaim_idle_transient_vram();
                                            }
                                            refresh_control_snapshots_locked();
                                            control_snapshot_settled_idle_ = true;
                                            idle_vram_reclaimed            = true;
                                        }
                                    }
                                    continue;
                                }
                            } else if (!stopping_ && pending_.empty() && lane_ops_.empty() &&
                                       lane_file_busy_.load(std::memory_order_acquire) == 0) {
                                continue;
                            }
                        } else {
                            queue_cv_.wait(lock, wake_pred);
                            if (!stopping_ && pending_.empty() && lane_ops_.empty() &&
                                lane_file_busy_.load(std::memory_order_acquire) == 0) {
                                continue;
                            }
                        }
                    } else if (!working && lane_ops_.empty() && (file_busy || need_offload)) {
                        idle_since.reset();
                        if (need_offload && !file_busy) {
                            const std::uint64_t cur = offload_progress_count();
                            if (idle_offload_polls == 0 || cur != idle_offload_seen) {
                                idle_offload_seen  = cur;
                                idle_offload_polls = 1;
                            } else {
                                queue_cv_.wait_for(lock, std::chrono::milliseconds(2), [&] {
                                    return stopping_ || !lane_ops_.empty() || !pending_.empty();
                                });
                                if (++idle_offload_polls >= 64U) {
                                    idle_offload_done = true;
                                }
                            }
                        } else {
                            queue_cv_.wait_for(lock, std::chrono::milliseconds(2), [&] {
                                return stopping_ || !lane_ops_.empty() || !pending_.empty();
                            });
                        }
                    } else {
                        idle_since.reset();
                        wide_pools_trim_pending = true;
                        idle_offload_done       = false;
                        idle_offload_polls      = 0;
                    }
                } else if (!stopping_ && !pending_.empty()) {
                    idle_since.reset();
                    wide_pools_trim_pending = true;
                    idle_offload_done       = false;
                    idle_offload_polls      = 0;
                    // Nothing is decoding and the last pass could not place a waiter
                    // (or the device gate is short). Retry a few milliseconds later
                    // instead of planning that queue in a tight loop.
                    bool working = false;
                    for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) { working = working || lane_busy(lane); }
                    const bool pause = admission_paused_;
                    admission_paused_ = false;
                    if (!working && (pause || instance_.program->kv_under_pressure())) {
                        const std::size_t queued = pending_.size();
                        queue_cv_.wait_for(lock, std::chrono::milliseconds(5), [&] {
                            return stopping_ || !lane_ops_.empty() || pending_.size() != queued;
                        });
                    }
                } else {
                    idle_since.reset();
                    idle_offload_done  = false;
                    idle_offload_polls = 0;
                }
                if (stopping_) {
                    lock.unlock();
                    fail_all(std::make_exception_ptr(RequestError(
                        RequestErrorKind::Unavailable, "inference engine is shutting down")));
                    return;
                }
            }

            try {
                auto execution_lock = lock_awake_execution();
                if (!execution_lock.owns_lock()) { continue; }
                idle_since.reset();
                wide_pools_trim_pending        = true;
                control_snapshot_settled_idle_ = false;
                idle_vram_reclaimed            = false;
                struct ControlSnapshotGuard {
                    ConcurrentExecutor& self;
                    std::unique_lock<std::mutex>& lock;
                    ~ControlSnapshotGuard() {
                        if (lock.owns_lock()) {
                            try {
                                self.maybe_refresh_control_snapshots_locked();
                            } catch (...) {}
                        }
                    }
                } control_snapshot_guard{*this, execution_lock};
                const auto seg_t0                = Clock::now();
                const bool have_pending          = expire_pending_requests();
                auto cancelled_at_boundary = snapshot_cancellations();
                if constexpr (kPipelined) {
                    // A lane whose group is mid-pipeline is cancelled at its group's boundary
                    // (the snapshot is retaken every iteration), never under an in-flight round.
                    for (std::uint32_t g = 0; g < group_meta_.size(); ++g) {
                        if (!instance_.program->group_in_flight(g)) { continue; }
                        const GroupMeta& meta = group_meta_[g];
                        for (std::size_t row = 0; row < meta.membership.size; ++row) {
                            cancelled_at_boundary[meta.membership.lanes[row]] = false;
                        }
                        for (std::size_t i = 0; i < meta.staged_count; ++i) { cancelled_at_boundary[meta.staged[i]] = false; }
                        if (meta.prefill_flight) { cancelled_at_boundary[meta.prefill_lane] = false; }
                    }
                }
                cancel_active_requests(cancelled_at_boundary);
                // Named freeze/resume. One lane, at this boundary. Not the preempt path.
                service_lane_file_ops();
                inject_worker_fault();
                // Host prefix tier: finished copies complete, and one finished conversation goes
                // to host memory while the copy stream is free, so evicting it later is free.
                if constexpr (requires(typename Package::Program& p) { p.background_offload(); }) {
                    instance_.program->background_offload();
                }
                if constexpr (kPipelined) {
                    if (admit_after_pages_released() == AdmissionProgress::RanGpuUnit) {
                        previous_unit_was_decode = false;
                        continue;
                    }
                    seg_timer_.boundary += std::chrono::duration<double>(Clock::now() - seg_t0).count();
                    seg_timer_.maybe_report();
                    pipelined_iteration(have_pending);
                    continue;
                }
                // Elastic overcommit: a device short of KV asks every engine on it for its
                // prefix cache first. Retained lanes are the one thing an idle lane holds.
                if (instance_.program->kv_service_pressure()) {
                    for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                        bool evictable = false;
                        if constexpr (requires {
                                          instance_.program->has_evictable_retained_lane(lane);
                                      }) {
                            evictable = instance_.program->has_evictable_retained_lane(lane);
                        } else {
                            evictable = instance_.program->has_retained_lane(lane);
                        }
                        if (slots_[lane] == nullptr && evictable) {
                            take_back_retained_lane(lane);
                            invalidate_lane_plans(lane);
                            note_pages_released();
                        }
                    }
                }
                // Finish and freeze already set pages_released_. Waiters see those
                // pages before a running lane grows into them. Host-spilled active
                // lanes restore in FIFO order before queued waiters take their pages.
                if constexpr (kOnDemandCapable) {
                    if (kv_on_demand_ &&
                        (pages_released_ ||
                         (!any_page_holder() && prefill_lanes_.empty() && any_host_kv_spilled()))) {
                        const bool restored = restore_host_spilled_lanes();
                        if (!restored && !any_page_holder() && prefill_lanes_.empty() &&
                            any_host_kv_spilled()) {
                            std::this_thread::sleep_for(std::chrono::milliseconds(5));
                        }
                    }
                }
                if (!any_host_kv_spilled() &&
                    admit_after_pages_released() == AdmissionProgress::RanGpuUnit) {
                    previous_unit_was_decode = false;
                    continue;
                }
                if (kv_on_demand_) { ensure_decode_kv(); }
                if (!any_host_kv_spilled() &&
                    admit_after_pages_released() == AdmissionProgress::RanGpuUnit) {
                    previous_unit_was_decode = false;
                    continue;
                }
                const control::QosConfig qos_cfg = snapshot_qos_config();
                if (qos_cfg.enabled()) { reorder_prefill_lanes_for_qos(qos_cfg); }
                const control::QosRoundDecision qos_dec = evaluate_qos_state(qos_cfg);
                const RoundMembership membership        = build_round_membership(qos_cfg, qos_dec);
                seg_timer_.boundary += std::chrono::duration<double>(Clock::now() - seg_t0).count();
                seg_timer_.maybe_report();

                if (!prefill_lanes_.empty()) {
                    const bool had_vip_prefill = has_vip_prefill(qos_cfg);
                    top_up_prefill_lanes();
                    if (qos_cfg.enabled()) { reorder_prefill_lanes_for_qos(qos_cfg); }
                    const control::QosRoundDecision prefill_qos_dec = evaluate_qos_state(qos_cfg);
                    const bool any_vip_prefill                      = has_vip_prefill(qos_cfg);
                    const std::uint32_t bg_prefill_cap =
                        any_vip_prefill ? 0U : prefill_qos_dec.prefill_chunk_cap;
                    const RoundMembership prefill_membership =
                        (qos_cfg.enabled() ||
                         prefill_qos_dec.vip_active != qos_dec.vip_active ||
                         any_vip_prefill != had_vip_prefill)
                            ? build_round_membership(qos_cfg, prefill_qos_dec)
                            : membership;
                    if (!any_vip_prefill && prefill_qos_dec.vip_active &&
                        (prefill_qos_dec.defer_background_prefill ||
                         prefill_qos_dec.vip_only_round) &&
                        !prefill_membership.empty()) {
                        const auto t_decode = Clock::now();
                        last_round_ = LastRound{"decode",
                                                static_cast<std::uint32_t>(prefill_membership.size), 0,
                                                last_round_.index + 1};
                        run_decode_round(prefill_membership, qos_cfg, prefill_qos_dec);
                        qos_bg_prefill_deferred_rounds_.fetch_add(1ULL, std::memory_order_relaxed);
                        seg_timer_.decode +=
                            std::chrono::duration<double>(Clock::now() - t_decode).count();
                        seg_timer_.decode_rounds += 1;
                        previous_unit_was_decode = true;
                        continue;
                    }
                    // A staged prompt whose last chunk has run waits only for the step that
                    // samples its first token off the tail hidden: the head over one column,
                    // no trunk. It ran as the fallback below, one per decode round, and only
                    // once it reached the front, which also kept every prompt behind it out of
                    // the mixed rounds. MEASURED (Gemma 4 26B-A4B + DFlash, DGX Spark, 32
                    // users, 512-token prompts): 3.5 prompts finished per mixed round, each
                    // behind a decode round of its own, so only 1.6 rounds a second carried
                    // prompts and 13 of 32 lanes sat staged for 2.0 s.
                    if (const auto finishing = staged_prompt_at_end(qos_cfg, any_vip_prefill)) {
                        const auto t_finish = Clock::now();
                        last_round_ = LastRound{"prefill", 0, *finishing, last_round_.index + 1};
                        run_prefill_step(*finishing, bg_prefill_cap);
                        seg_timer_.finish +=
                            std::chrono::duration<double>(Clock::now() - t_finish).count();
                        seg_timer_.finish_steps += 1;
                        continue;
                    }
                    if (any_vip_prefill && prefill_qos_dec.background_only_round &&
                        !prefill_membership.empty()) {
                        const auto t_decode = Clock::now();
                        last_round_ = LastRound{"decode",
                                                static_cast<std::uint32_t>(prefill_membership.size), 0,
                                                last_round_.index + 1};
                        run_decode_round(prefill_membership, qos_cfg, prefill_qos_dec);
                        seg_timer_.decode +=
                            std::chrono::duration<double>(Clock::now() - t_decode).count();
                        seg_timer_.decode_rounds += 1;
                        previous_unit_was_decode = true;
                        continue;
                    }
                    // Let the staged set grow before spending a round on it (#88). Bounded, so
                    // a prompt whose neighbours never arrive still goes out promptly.
                    if (!any_vip_prefill && !coalescing_pending_ && have_pending &&
                        prefill_lanes_.size() < mixed_prefill_batch_target() &&
                        !prefill_lanes_.full() && !prefill_membership.empty() &&
                        deferred_mixed_rounds_ < mixed_prefill_batch_wait_rounds()) {
                        ++deferred_mixed_rounds_;
                        const auto t_decode = Clock::now();
                        last_round_         = LastRound{"decode",
                                                static_cast<std::uint32_t>(prefill_membership.size), 0,
                                                last_round_.index + 1};
                        run_decode_round(prefill_membership, qos_cfg, prefill_qos_dec);
                        seg_timer_.decode +=
                            std::chrono::duration<double>(Clock::now() - t_decode).count();
                        seg_timer_.decode_rounds += 1;
                        previous_unit_was_decode = true;
                        continue;
                    }
                    deferred_mixed_rounds_ = 0;
                    // LUMENFOLD_DFLASH_PACKED_PREFILL=0 / LUMENFOLD_MTP_PACKED_PREFILL=0
                    // disable zero-lane packed prefill for the respective speculative backend.
                    static const bool kPackDFlash = [] {
                        const char* value = std::getenv("LUMENFOLD_DFLASH_PACKED_PREFILL");
                        return value == nullptr || std::string(value) != "0";
                    }();
                    static const bool kPackMtp = [] {
                        const char* value = std::getenv("LUMENFOLD_MTP_PACKED_PREFILL");
                        return value == nullptr || std::string(value) != "0";
                    }();
                    const auto& front_exec = slots_[prefill_lanes_.front()]->options.execution;
                    const bool front_target_only =
                        front_exec.gpu_prefix || front_exec.save_gpu_prefix ||
                        dflash_candidate_readout(speculative_backend_, front_exec);
                    const bool candidate_readout = dflash_candidate_readout(
                        speculative_backend_, front_exec);
                    const bool pack_mtp_only = speculative_backend_ == SpeculativeBackend::Mtp &&
                                               kPackMtp && !front_target_only &&
                                               prefill_membership.empty() && !kPipelined;
                    if (pack_mtp_only ||
                        can_pack_prefill_only(speculative_backend_, candidate_readout, kPackDFlash,
                                              !prefill_membership.empty(), previous_unit_was_decode)) {
                        // Prefill the staged prompts without a decode row. A DFlash readout
                        // pack alternates with active reasoning instead of entering its verify
                        // round. Prefill the staged prompts together (#14), in
                        // admission order. The first staged prompt decides: one a packed round
                        // cannot take -- at its end, waiting for the step that samples its first
                        // token, or a shape mixed rounds do not support -- takes a step of its
                        // own; otherwise it and the staged prompts of its kind (generating,
                        // or target-only readouts) share a round. A prompt with no company keeps the
                        // single-lane path and its prefill graphs. Other speculative engines keep
                        // the single-lane path: their packed shapes are not validated.
                        const std::uint32_t front = prefill_lanes_.front();
                        std::size_t packable = 0;
                        if (instance_.program->mixed_round_supported(front, 0)) {
                            for (const std::uint32_t lane : prefill_lanes_.span()) {
                                const auto& owner = slots_[lane];
                                if (owner != nullptr && !owner->decode_ready &&
                                    (!any_vip_prefill ||
                                     qos_cfg.is_vip(owner->priority.load(std::memory_order_acquire))) &&
                                    is_readout(*owner) == is_readout(*slots_[front]) &&
                                    instance_.program->mixed_round_supported(lane, 0)) {
                                    ++packable;
                                }
                            }
                        }
                        static const bool pack_trace = std::getenv("LUMENFOLD_PACK_TRACE") != nullptr;
                        if (pack_trace) {
                            std::fprintf(stderr, "pack-trace: staged=%zu packable=%zu front=%u\n",
                                         prefill_lanes_.size(), packable, front);
                        }
                        if (packable >= 2) {
                            const auto ov = pick_overtake_lane(front, /*match_mixed_kind=*/true, 0);
                            if (ov) { prefill_lanes_.bring_to_front(*ov); }
                            const auto t_packed = Clock::now();
                            last_round_ = LastRound{"packed", 0, ov.value_or(front), last_round_.index + 1};
                            const std::size_t prompts =
                                run_mixed_round(RoundMembership{}, qos_cfg, prefill_qos_dec,
                                                bg_prefill_cap);
                            if (any_vip_prefill) { record_qos_vip_prefill_round(prefill_qos_dec); }
                            const double packed_seconds =
                                std::chrono::duration<double>(Clock::now() - t_packed).count();
                            seg_timer_.mixed += packed_seconds;
                            seg_timer_.mixed_rounds += 1;
                            if (prompts >= 2) { // a long first prompt can take the whole window
                                cumulative_stats_.packed_prefill_rounds += 1;
                                cumulative_stats_.packed_prefill_prompts += prompts;
                            }
                            account_overtake_step(ov.has_value(), packed_seconds, front);
                        } else {
                            const auto ov = pick_overtake_lane(front, /*match_mixed_kind=*/false, 0);
                            const auto t_prefill = Clock::now();
                            run_prefill_step(ov.value_or(front), bg_prefill_cap);
                            if (any_vip_prefill) { record_qos_vip_prefill_round(prefill_qos_dec); }
                            const double solo_seconds =
                                std::chrono::duration<double>(Clock::now() - t_prefill).count();
                            account_overtake_step(ov.has_value(), solo_seconds, front);
                        }
                        previous_unit_was_decode = false;
                        continue;
                    }
                    const auto& first_prefill = slots_[prefill_lanes_.front()];
                    const bool field_batch = prefill_membership.empty() && prefill_lanes_.size() > 1 &&
                        first_prefill && first_prefill->options.execution.gpu_prefix;
                    if ((!prefill_membership.empty() || field_batch) &&
                        instance_.program->mixed_round_supported(prefill_lanes_.front(), prefill_membership.size)) {
                        if (!prefill_membership.empty() && decode_share_credit_s_ > 0.0) {
                            const auto t_decode = Clock::now();
                            last_round_ = LastRound{"decode",
                                                    static_cast<std::uint32_t>(prefill_membership.size), 0,
                                                    last_round_.index + 1};
                            run_decode_round(prefill_membership, qos_cfg, prefill_qos_dec);
                            const double seconds =
                                std::chrono::duration<double>(Clock::now() - t_decode).count();
                            decode_share_credit_s_ -= seconds;
                            seg_timer_.decode += seconds;
                            seg_timer_.decode_rounds += 1;
                            previous_unit_was_decode = true;
                            continue;
                        }
                        const std::uint32_t front = prefill_lanes_.front();
                        const auto ov = pick_overtake_lane(front, /*match_mixed_kind=*/true, prefill_membership.size);
                        if (ov) { prefill_lanes_.bring_to_front(*ov); }
                        const auto t_mixed = Clock::now();
                        last_round_ = LastRound{"mixed",
                                                static_cast<std::uint32_t>(prefill_membership.size),
                                                ov.value_or(front), last_round_.index + 1};
                        const std::size_t prompts =
                            run_mixed_round(prefill_membership, qos_cfg, prefill_qos_dec,
                                            bg_prefill_cap);
                        if (prompts >= 2) {
                            cumulative_stats_.packed_prefill_rounds += 1;
                            cumulative_stats_.packed_prefill_prompts += prompts;
                        }
                        const double mixed_seconds =
                            std::chrono::duration<double>(Clock::now() - t_mixed).count();
                        seg_timer_.mixed += mixed_seconds;
                        seg_timer_.mixed_rounds += 1;
                        if (!prefill_membership.empty() && decode_share() > 0.0 &&
                            mixed_seconds > kDecodeShareMinMixedRound * last_mixed_tokens_per_lane_) {
                            decode_share_credit_s_ = std::min(
                                kDecodeShareCreditCap,
                                decode_share_credit_s_ +
                                    mixed_seconds * decode_share() / (1.0 - decode_share()));
                        }
                        account_overtake_step(ov.has_value(), mixed_seconds, front);
                        // The mixed round carried the decode batch, so the
                        // admission branch may run next (PATCHES.md #32).
                        previous_unit_was_decode = true;
                        continue;
                    }
                    if (!prefill_membership.empty() && !previous_unit_was_decode) {
                        const auto t_decode = Clock::now();
                        run_decode_round(prefill_membership, qos_cfg, prefill_qos_dec);
                        seg_timer_.decode +=
                            std::chrono::duration<double>(Clock::now() - t_decode).count();
                        seg_timer_.decode_rounds += 1;
                        previous_unit_was_decode = true;
                    } else {
                        const std::uint32_t front = prefill_lanes_.front();
                        const auto ov = pick_overtake_lane(front, /*match_mixed_kind=*/false, 0);
                        const auto t_prefill = Clock::now();
                        run_prefill_step(ov.value_or(front), bg_prefill_cap);
                        if (any_vip_prefill) {
                            record_qos_vip_prefill_round(prefill_qos_dec);
                        } else if (prefill_qos_dec.background_only_round) {
                            record_qos_bg_prefill_only_round(prefill_qos_dec);
                        }
                        const double prefill_seconds =
                            std::chrono::duration<double>(Clock::now() - t_prefill).count();
                        seg_timer_.prefill += prefill_seconds;
                        seg_timer_.prefill_steps += 1;
                        account_overtake_step(ov.has_value(), prefill_seconds, front);
                        previous_unit_was_decode = false;
                    }
                    continue;
                }
                decode_share_credit_s_ = 0.0;
                overtake_credit_s_ = 0.0;

                if (!any_host_kv_spilled() && have_pending && (membership.empty() || previous_unit_was_decode)) {
                    const auto t_admit         = Clock::now();
                    // Continuous admission (PATCHES.md #41): with the deferred
                    // first chunk (#30) an admission is CPU-only — it stages
                    // the prompt and leaves the prefill to a mixed round — so
                    // one admission per GPU unit needlessly rations lane
                    // refills and shows up as TTFT. Keep admitting while the
                    // next waiter fits. Arrival order, not a priority score.
                    AdmissionProgress progress = admit_available_waiters();
                    seg_timer_.admit +=
                        std::chrono::duration<double>(Clock::now() - t_admit).count();
                    admit_trace_step("admission pass (all steps)", 0, t_admit);
                    if (progress == AdmissionProgress::RanGpuUnit) {
                        previous_unit_was_decode = false;
                        continue;
                    }
                    // Newly staged prompts go to a mixed round next, which carries the decode rows
                    // too, rather than waiting behind a decode round of their own.
                    if (progress == AdmissionProgress::ControlProgress &&
                        (membership.empty() || !prefill_lanes_.empty())) {
                        continue;
                    }
                }

                if (!membership.empty()) {
                    const auto t_decode = Clock::now();
                    last_round_ = LastRound{"decode",
                                            static_cast<std::uint32_t>(membership.size), 0,
                                            last_round_.index + 1};
                    run_decode_round(membership, qos_cfg, qos_dec);
                    seg_timer_.decode +=
                        std::chrono::duration<double>(Clock::now() - t_decode).count();
                    seg_timer_.decode_rounds += 1;
                    previous_unit_was_decode = true;
                    continue;
                }
                {
                    std::lock_guard lock(queue_mutex_);
                    admission_paused_ = !pending_.empty();
                }
            } catch (const DeviceOutOfMemory& error) {
                if constexpr (kPipelined) {
                    // A pipelined engine has stage flights in flight on other devices, which this
                    // recovery does not unwind: still fatal there.
                    std::fprintf(stderr,
                                 "engine worker loop fatal: %s [last round #%llu kind=%s, pipelined]\n",
                                 error.what(), static_cast<unsigned long long>(last_round_.index),
                                 last_round_.kind);
                    fail_all(std::current_exception());
                    return;
                } else {
                    // Survivable: fail the round's requests, keep the queue, keep serving.
                    if (!recover_from_device_oom(error.what())) { return; }
                    previous_unit_was_decode = false;
                    continue;
                }
            } catch (const std::exception& error) {
                std::fprintf(stderr,
                             "engine worker loop fatal: %s [last round #%llu kind=%s batch=%u "
                             "prefill_lane=%u lanes=%u]\n",
                             error.what(), static_cast<unsigned long long>(last_round_.index),
                             last_round_.kind, last_round_.batch, last_round_.prefill_lane,
                             max_concurrency_);
                fail_all(std::current_exception());
                return;
            } catch (...) {
                std::fprintf(stderr, "engine worker loop fatal: unknown exception\n");
                fail_all(std::current_exception());
                return;
            }
        }
    }

    /// Fault injection for tests (LUMENFOLD_FAULT_WORKER_FATAL=N): once N rounds have run,
    /// the next pass of the worker loop throws an error the worker cannot survive, so the
    /// dead-worker path (/health 503, the process exiting non-zero) can be exercised. Not for
    /// production use.
    void inject_worker_fault() const {
        static const unsigned long long target = [] {
            const char* raw = std::getenv("LUMENFOLD_FAULT_WORKER_FATAL");
            return raw == nullptr ? 0ULL : std::strtoull(raw, nullptr, 10);
        }();
        if (target != 0 && last_round_.index >= target) {
            throw std::runtime_error("injected worker fault (LUMENFOLD_FAULT_WORKER_FATAL)");
        }
    }

    // Failure-path diagnostic (PATCHES.md #49): the wide-band corruption
    // surfaces as a bad token in the frontend, far from the round that
    // produced it. Recording each round's shape costs two stores and names
    // the producing path in the fatal line.
    struct LastRound {
        const char* kind  = "none";
        std::uint32_t batch = 0;
        std::uint32_t prefill_lane = 0;
        std::uint64_t index = 0;
    };
    LastRound last_round_;

    // Batched prefill (#88). A mixed round streams every touched expert once no matter how
    // many columns it carries, so on an MoE the per-prompt cost of prefill falls steeply with
    // width: the 35B's routed GEMMs measure 1.26 us per token at 640 columns and 0.65 at
    // 2,176. Waiting a few rounds to stage several prompts and prefilling them together is
    // therefore real work saved - unlike a dense model, where the column cost is flat and the
    // same trade is algebraically a no-op (see the 27B round-cost model in BENCHMARKS.md).
    //
    // A staged prompt is not decode-ready, so holding it back costs no decode throughput; it
    // costs that prompt's own latency, and only while the deferral bound allows.
    static std::size_t mixed_prefill_batch_target() {
        static const std::size_t target = [] {
            const char* raw = std::getenv("LUMENFOLD_PREFILL_BATCH");
            if (raw == nullptr || *raw == '\0') {
                return std::min(std::size_t{4}, runtime::kMaximumMixedPrefills);
            }
            const long parsed = std::strtol(raw, nullptr, 10);
            if (parsed <= 1) { return std::size_t{1}; }
            return std::min(static_cast<std::size_t>(parsed), runtime::kMaximumMixedPrefills);
        }();
        return target;
    }

    /// Fraction of the time decoding sequences get to themselves while long prompts prefill. A
    /// mixed round gives each decoding sequence one token (an MTP verify round a few), and with
    /// a long prompt at a long context a mixed round takes most of a second (0.75 s with a
    /// 100k-token prompt on the 35B on a DGX Spark), so an agent's reply crawled at about
    /// 1.4 tok/s until every staged prompt was done. After each mixed round that carried decode
    /// rows and took longer than `kDecodeShareMinMixedRound` per token it gave each lane,
    /// decode-only rounds run for share / (1 - share) of its time; prompts keep the rest. A
    /// round whose lanes already decoded at 4 tok/s or more earns nothing: an ordinary mixed
    /// round under 0.25 s, or an MTP round that verified drafts beside the prompt and licensed
    /// ~2.7 tokens a lane, under ~0.7 s.
    /// LUMENFOLD_DECODE_SHARE, in [0, 0.9]; 0 leaves every round mixed.
    static double decode_share() {
        static const double share = [] {
            const char* raw = std::getenv("LUMENFOLD_DECODE_SHARE");
            if (raw == nullptr || *raw == '\0') { return 0.25; }
            return std::clamp(std::strtod(raw, nullptr), 0.0, 0.9);
        }();
        return share;
    }

    static std::uint32_t mixed_prefill_batch_wait_rounds() {
        static const std::uint32_t rounds = [] {
            const char* raw = std::getenv("LUMENFOLD_PREFILL_BATCH_WAIT");
            if (raw == nullptr || *raw == '\0') { return std::uint32_t{2}; }
            const long parsed = std::strtol(raw, nullptr, 10);
            return parsed > 0 ? static_cast<std::uint32_t>(parsed) : std::uint32_t{2};
        }();
        return rounds;
    }

    static double overtake_share() {
        static const double share = [] {
            const char* raw = std::getenv("LUMENFOLD_OVERTAKE_SHARE");
            if (raw == nullptr || *raw == '\0') { return 0.25; }
            return std::clamp(std::strtod(raw, nullptr), 0.0, 0.9);
        }();
        return share;
    }

    static bool respell_prefix_enabled() noexcept {
        static const bool enabled = [] {
            const char* raw = std::getenv("LUMENFOLD_RESPELL_PREFIX");
            return raw == nullptr || std::strcmp(raw, "0") != 0;
        }();
        return enabled;
    }

    [[nodiscard]] std::optional<std::uint32_t>
    pick_overtake_lane(std::uint32_t front_lane, bool match_mixed_kind,
                       std::size_t decode_width) const noexcept {
        if (overtake_credit_s_ <= 0.0 || overtake_share() <= 0.0 || prefill_lanes_.size() < 2) {
            return std::nullopt;
        }
        const auto& front_req = slots_[front_lane];
        if (!front_req || front_req->decode_ready || front_req->prefill_remaining == 0) {
            return std::nullopt;
        }
        const control::QosConfig qos_cfg = snapshot_qos_config();
        const bool front_vip =
            qos_cfg.enabled() &&
            qos_cfg.is_vip(front_req->priority.load(std::memory_order_acquire));
        std::optional<std::uint32_t> best;
        std::uint32_t best_remaining = front_req->prefill_remaining;
        for (const std::uint32_t candidate : prefill_lanes_.span()) {
            if (candidate == front_lane) { continue; }
            const auto& owner = slots_[candidate];
            if (!owner || owner->decode_ready || owner->prefill_remaining == 0) { continue; }
            if (front_vip && !qos_cfg.is_vip(owner->priority.load(std::memory_order_acquire))) {
                continue;
            }
            if (owner->prefill_remaining >= best_remaining) { continue; }
            if (match_mixed_kind &&
                (is_readout(*owner) != is_readout(*front_req) ||
                 !instance_.program->mixed_round_supported(candidate, decode_width))) {
                continue;
            }
            best           = candidate;
            best_remaining = owner->prefill_remaining;
        }
        return best;
    }

    void account_overtake_step(bool did_overtake, double seconds,
                               std::uint32_t original_front) noexcept {
        const double share = overtake_share();
        if (share <= 0.0 || seconds <= 0.0) { return; }
        if (did_overtake) {
            overtake_credit_s_ -= seconds;
            if (overtake_credit_s_ <= 0.0 && prefill_lanes_.contains(original_front)) {
                prefill_lanes_.bring_to_front(original_front);
            }
        } else if (seconds > kOvertakeMinSlowChunk) {
            overtake_credit_s_ = std::min(
                kOvertakeCreditCap,
                overtake_credit_s_ + seconds * share / (1.0 - share));
        }
    }

    std::uint32_t deferred_mixed_rounds_ = 0;
    /// Seconds of decode-only rounds still owed to the decoding sequences while prompts prefill
    /// (`decode_share`). Negative once a decode round overran it; cleared when nothing prefills.
    double decode_share_credit_s_ = 0.0;
    double overtake_credit_s_ = 0.0;
    /// Mean tokens the last mixed round licensed per decode lane (1 for an ordinary round).
    double last_mixed_tokens_per_lane_ = 1.0;
    static constexpr double kDecodeShareCreditCap     = 2.0;
    static constexpr double kDecodeShareMinMixedRound = 0.25;
    static constexpr double kOvertakeCreditCap        = 1.0;
    static constexpr double kOvertakeMinSlowChunk     = 0.05;

    struct SegmentTimer {
        bool enabled = std::getenv("LUMENFOLD_ROUND_TIMING") != nullptr;
        double boundary = 0, admit = 0, mixed = 0, decode = 0, prefill = 0, finish = 0;
        double preview = 0, resolve = 0, append = 0, stats = 0;
        std::uint64_t mixed_rounds = 0, decode_rounds = 0, prefill_steps = 0, finish_steps = 0;
        std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
        void maybe_report() {
            if (!enabled) { return; }
            const auto now = std::chrono::steady_clock::now();
            if (std::chrono::duration<double>(now - last).count() < 5.0) { return; }
            std::fprintf(stderr,
                         "round-timing: boundary %.0fms admit %.0fms mixed %.0fms/%llu decode "
                         "%.0fms/%llu prefill %.0fms/%llu finish %.0fms/%llu | preview %.0fms "
                         "resolve %.0fms append %.0fms stats %.0fms (per 5s)\n",
                         boundary * 1e3, admit * 1e3, mixed * 1e3,
                         static_cast<unsigned long long>(mixed_rounds), decode * 1e3,
                         static_cast<unsigned long long>(decode_rounds), prefill * 1e3,
                         static_cast<unsigned long long>(prefill_steps), finish * 1e3,
                         static_cast<unsigned long long>(finish_steps), preview * 1e3,
                         resolve * 1e3, append * 1e3, stats * 1e3);
            boundary = admit = mixed = decode = prefill = finish = 0;
            preview = resolve = append = stats = 0;
            mixed_rounds = decode_rounds = prefill_steps = finish_steps = 0;
            last         = now;
        }
    };
    SegmentTimer seg_timer_;

    Instance& instance_;
    const std::uint32_t max_concurrency_;
    const std::uint32_t max_round_rows_;
    const SpeculativeBackend speculative_backend_;
    const std::size_t max_outstanding_;
    const std::chrono::milliseconds pending_timeout_;
    const AdmissionResources admission_capacity_;
    const std::uint64_t logical_max_context_;

    mutable std::mutex execution_mutex_;
    std::atomic<int> pause_waiters_{0};
    mutable std::mutex queue_mutex_;
    mutable std::mutex stats_mutex_;
    mutable std::mutex control_snapshot_mutex_;
    control::TelemetrySnapshot cached_control_telemetry_{};
    std::vector<control::SessionSnapshot> cached_control_sessions_;
    std::atomic<bool> control_snapshot_dirty_{true};
    Clock::time_point last_control_snapshot_at_{};
    bool control_snapshot_settled_idle_ = false;
    static constexpr auto kControlSnapshotRefreshInterval = std::chrono::milliseconds(250);

    void mark_control_snapshots_dirty() noexcept {
        control_snapshot_dirty_.store(true, std::memory_order_release);
    }

    [[nodiscard]] control::TelemetrySnapshot
    build_control_telemetry_locked(std::uint64_t logical_max_context) const {
        bool is_asleep = false;
        std::uint32_t active = 0;
        std::uint32_t queued = 0;
        {
            std::lock_guard lock(queue_mutex_);
            is_asleep = asleep_;
            queued    = static_cast<std::uint32_t>(pending_.size());
            for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                if (slots_[lane] != nullptr) { ++active; }
            }
        }
        control::TelemetrySnapshot out;
        if (!is_asleep) {
            const auto prog = instance_.program->control_telemetry();
            out.kv_capacity_tokens     = prog.kv_capacity_tokens;
            out.kv_used_tokens         = prog.kv_used_tokens;
            out.kv_free_tokens         = prog.kv_free_tokens;
            out.kv_page_size           = prog.kv_page_size;
            out.vram_free_bytes        = prog.vram_free_bytes;
            out.vram_total_bytes       = prog.vram_total_bytes;
            out.host_enabled           = prog.host_enabled;
            out.host_capacity_bytes    = prog.host_capacity_bytes;
            out.host_used_bytes        = prog.host_used_bytes;
            out.host_entries           = prog.host_entries;
            out.host_offloads          = prog.host_offloads;
            out.host_restores          = prog.host_restores;
            out.disk_enabled           = prog.disk_enabled;
            out.disk_capacity_bytes    = prog.disk_capacity_bytes;
            out.disk_used_bytes        = prog.disk_used_bytes;
            out.disk_entries           = prog.disk_entries;
            out.disk_spills            = prog.disk_spills;
            out.disk_restores          = prog.disk_restores;
            out.max_num_seqs           = prog.max_num_seqs;
            out.max_model_len          = logical_max_context != 0 ? logical_max_context : prog.max_model_len;
            out.mapped_slot_vram_bytes = prog.mapped_slot_vram_bytes;
            const auto kv              = instance_.program->kv_occupancy();
            const std::uint64_t idle_g = kv.mapped_pages > kv.resident_pages_at_granule
                                             ? (kv.mapped_pages - kv.resident_pages_at_granule)
                                             : 0;
            const std::uint64_t uncomm = kv.mapped_pages > kv.pages_in_use
                                             ? (kv.mapped_pages - kv.pages_in_use)
                                             : 0;
            out.idle_mapped_kv_bytes        = idle_g * kv.page_bytes;
            out.uncommitted_mapped_kv_bytes = uncomm * kv.page_bytes;
            out.device_free_attributed      = sample_device_footprint().attributed;
            if constexpr (requires(const typename Package::Program& p) { p.prefill_graph_refusals(); }) {
                out.prefill_graph_refusals = instance_.program->prefill_graph_refusals();
                out.prefill_graph_capture_failures = instance_.program->prefill_graph_capture_failures();
            }
        } else {
            out.max_num_seqs  = max_concurrency_;
            out.max_model_len = logical_max_context;
        }
        out.active_lanes    = active;
        out.queued_requests = queued;
        return out;
    }

    [[nodiscard]] std::vector<control::SessionSnapshot> build_control_sessions_locked() const {
        {
            std::lock_guard lock(queue_mutex_);
            if (asleep_) { return {}; }
        }
        const auto prog_sessions = instance_.program->control_sessions();
        std::vector<control::SessionSnapshot> out;
        out.reserve(prog_sessions.size() + max_concurrency_);
        std::unordered_map<std::string, std::size_t> by_id;
        for (const auto& s : prog_sessions) {
            if (s.state == "active_vram") { continue; }
            by_id.emplace(s.session_id, out.size());
            out.push_back(to_session_snapshot(s));
        }
        std::unordered_map<std::string, std::uint64_t> active_vram_by_id;
        for (const auto& s : prog_sessions) {
            if (s.vram_bytes > 0) { active_vram_by_id[s.session_id] = s.vram_bytes; }
        }
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            const auto& req = slots_[lane];
            if (req == nullptr || req->session_id.empty()) { continue; }
            auto it = by_id.find(req->session_id);
            if (it == by_id.end()) {
                by_id.emplace(req->session_id, out.size());
                out.push_back(control::SessionSnapshot{.session_id = req->session_id});
                it = by_id.find(req->session_id);
            }
            control::SessionSnapshot& snap = out[it->second];
            snap.state             = "running";
            snap.active_request_id = public_request_id(*req);
            snap.priority          = req->priority.load(std::memory_order_acquire);
            snap.last_active_ms    = epoch_ms_now();
            snap.token_count       = std::max<std::uint32_t>(
                snap.token_count,
                req->prompt_summary.prompt_tokens + req->generated_count.load(std::memory_order_acquire));
            if (auto vit = active_vram_by_id.find(req->session_id); vit != active_vram_by_id.end()) {
                snap.vram_bytes = vit->second;
            }
        }
        std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) {
            return a.session_id < b.session_id;
        });
        return out;
    }

    void refresh_control_snapshots_locked() {
        auto tel       = build_control_telemetry_locked(logical_max_context_);
        auto sessions  = build_control_sessions_locked();
        const auto now = Clock::now();
        {
            std::lock_guard lock(control_snapshot_mutex_);
            cached_control_telemetry_ = std::move(tel);
            cached_control_sessions_  = std::move(sessions);
            last_control_snapshot_at_ = now;
        }
        control_snapshot_dirty_.store(false, std::memory_order_release);
    }

    void refresh_control_snapshots_safe() noexcept {
        try {
            refresh_control_snapshots_locked();
        } catch (...) {
            mark_control_snapshots_dirty();
        }
    }

    void maybe_refresh_control_snapshots_locked() {
        bool due = control_snapshot_dirty_.load(std::memory_order_acquire);
        if (!due) {
            const auto now = Clock::now();
            std::lock_guard lock(control_snapshot_mutex_);
            due = (last_control_snapshot_at_ == Clock::time_point{}) ||
                  (now - last_control_snapshot_at_ >= kControlSnapshotRefreshInterval);
        }
        if (due) { refresh_control_snapshots_locked(); }
    }
    std::condition_variable queue_cv_;
    std::condition_variable places_cv_; ///< with queue_mutex_: reserve() waits here for places
    struct ReservationWaiter {
        std::uint64_t ticket = 0;
        std::uint32_t count  = 0;
    };
    std::deque<ReservationWaiter> reservation_waiters_; ///< guarded by queue_mutex_, oldest first
    std::uint64_t next_reservation_ticket_ = 0;
    bool asleep_ = false; ///< guarded by queue_mutex_; set by sleep(), cleared by wake()
    bool accepting_ = true; ///< close admission while draining, before parking the worker
    // Declared before anything that holds a Request: a request's reserved places go back into it.
    std::size_t outstanding_       = 0;
    std::deque<std::shared_ptr<Request>> pending_;
    std::unordered_map<std::uint64_t, std::shared_ptr<Request>> live_requests_;
    std::uint64_t next_request_id_ = 1;
    std::vector<std::shared_ptr<Request>> slots_;
    // Multi-prompt prefill (#80): several prompts can be staged at once and share a round.
    // The first one owns the round's card; the rest ride along as extra segments.
    class PrefillLaneSet {
      public:
        [[nodiscard]] bool empty() const noexcept { return size_ == 0; }
        [[nodiscard]] std::size_t size() const noexcept { return size_; }
        [[nodiscard]] bool full() const noexcept { return size_ >= lanes_.size(); }
        [[nodiscard]] std::uint32_t front() const { return lanes_.at(0); }
        [[nodiscard]] std::span<const std::uint32_t> span() const noexcept {
            return std::span<const std::uint32_t>(lanes_.data(), size_);
        }
        [[nodiscard]] bool contains(std::uint32_t lane) const noexcept {
            return std::find(lanes_.begin(), lanes_.begin() + static_cast<std::ptrdiff_t>(size_),
                             lane) != lanes_.begin() + static_cast<std::ptrdiff_t>(size_);
        }
        void add(std::uint32_t lane) { insert(size_, lane); }
        void insert(std::size_t position, std::uint32_t lane) {
            if (full() || contains(lane) || position > size_) {
                throw std::logic_error("prefill lane set overflow");
            }
            for (std::size_t i = size_; i > position; --i) { lanes_[i] = lanes_[i - 1]; }
            lanes_[position] = lane;
            ++size_;
        }
        // Erasing keeps the order so the round's card owner stays stable.
        void erase(std::uint32_t lane) noexcept {
            for (std::size_t i = 0; i < size_; ++i) {
                if (lanes_[i] != lane) { continue; }
                for (std::size_t j = i + 1; j < size_; ++j) { lanes_[j - 1] = lanes_[j]; }
                --size_;
                return;
            }
        }
        void bring_to_front(std::uint32_t lane) noexcept {
            for (std::size_t i = 1; i < size_; ++i) {
                if (lanes_[i] != lane) { continue; }
                for (std::size_t j = i; j > 0; --j) { lanes_[j] = lanes_[j - 1]; }
                lanes_[0] = lane;
                return;
            }
        }
        void clear() noexcept { size_ = 0; }

      private:
        std::array<std::uint32_t, runtime::kMaximumMixedPrefills> lanes_{};
        std::size_t size_ = 0;
    };
    PrefillLaneSet prefill_lanes_;
    std::vector<std::uint64_t> lane_plan_versions_;
    /// When each lane last finished a request (a counter, not a time): the eviction order
    /// among retained lanes that a new request would reuse equally little of.
    std::vector<std::uint64_t> lane_released_at_;
    std::uint64_t lane_release_clock_ = 0;
    std::vector<std::uint8_t> cancellation_snapshot_;
    std::uint32_t next_decode_lane_ = 0;
    std::uint32_t next_vip_decode_lane_ = 0;

    [[nodiscard]] control::QosConfig snapshot_qos_config() const {
        if (!qos_enabled_.load(std::memory_order_acquire)) { return {}; }
        std::lock_guard lock(qos_mutex_);
        return qos_config_;
    }

    [[nodiscard]] control::QosSnapshot build_qos_snapshot(const control::QosConfig& cfg) const {
        control::QosSnapshot snap;
        snap.enabled                      = cfg.enabled();
        snap.vip_priority_threshold       = cfg.vip_priority_threshold;
        snap.background_decode_stride     = std::max<std::uint32_t>(1U, cfg.background_decode_stride);
        snap.background_prefill_chunk_cap = cfg.background_prefill_chunk_cap;
        snap.defer_background_prefill     = cfg.defer_background_prefill;
        snap.isolate_vip_batch            = cfg.isolate_vip_batch;
        {
            std::lock_guard lock(queue_mutex_);
            for (const auto& kv : live_requests_) {
                const auto& req = kv.second;
                if (req == nullptr || !req->admitted_flag.load(std::memory_order_acquire)) {
                    continue;
                }
                if (cfg.is_vip(req->priority.load(std::memory_order_acquire))) {
                    ++snap.active_vip_lanes;
                } else {
                    ++snap.active_background_lanes;
                }
            }
            for (const auto& pending_req : pending_) {
                if (pending_req != nullptr &&
                    !pending_req->cancelled.load(std::memory_order_acquire) &&
                    cfg.is_vip(pending_req->priority.load(std::memory_order_acquire))) {
                    ++snap.queued_vip_requests;
                }
            }
        }
        snap.vip_prefill_lanes =
            snap.active_vip_lanes > 0 ? qos_vip_prefill_lanes_.load(std::memory_order_relaxed) : 0U;
        snap.vip_decode_rounds         = qos_vip_decode_rounds_.load(std::memory_order_relaxed);
        snap.background_strided_rounds = qos_bg_strided_rounds_.load(std::memory_order_relaxed);
        snap.background_prefill_deferred_rounds =
            qos_bg_prefill_deferred_rounds_.load(std::memory_order_relaxed);
        snap.vip_only_rounds        = qos_vip_only_rounds_.load(std::memory_order_relaxed);
        snap.background_only_rounds = qos_bg_only_rounds_.load(std::memory_order_relaxed);
        return snap;
    }

    [[nodiscard]] control::QosRoundDecision evaluate_qos_state(const control::QosConfig& cfg) {
        if (!cfg.enabled()) {
            qos_vip_prefill_lanes_.store(0U, std::memory_order_relaxed);
            return {};
        }
        qos_lanes_scratch_.clear();
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            const auto& req = slots_[lane];
            if (req == nullptr) { continue; }
            qos_lanes_scratch_.push_back(control::QosLaneState{
                .lane         = lane,
                .priority     = req->priority.load(std::memory_order_acquire),
                .decode_ready = req->decode_ready,
                .kv_stalled   = (kv_stalled_[lane] != 0) || req->host_kv_spilled,
                .prefilling   = prefill_lanes_.contains(lane),
            });
        }
        std::uint32_t queued_vip = 0;
        {
            std::lock_guard lock(queue_mutex_);
            for (const auto& pending_req : pending_) {
                if (pending_req != nullptr &&
                    !pending_req->cancelled.load(std::memory_order_acquire) &&
                    cfg.is_vip(pending_req->priority.load(std::memory_order_acquire))) {
                    ++queued_vip;
                }
            }
        }
        const auto decision = control::evaluate_qos_round(
            cfg, qos_lanes_scratch_, qos_decode_round_counter_, queued_vip);
        qos_vip_prefill_lanes_.store(decision.vip_prefilling_lanes, std::memory_order_relaxed);
        return decision;
    }

    [[nodiscard]] bool has_vip_prefill(const control::QosConfig& cfg) const noexcept {
        if (!cfg.enabled()) { return false; }
        for (const std::uint32_t lane : prefill_lanes_.span()) {
            const auto& req = slots_[lane];
            if (req != nullptr && cfg.is_vip(req->priority.load(std::memory_order_acquire))) {
                return true;
            }
        }
        return false;
    }

    void reorder_prefill_lanes_for_qos(const control::QosConfig& cfg) {
        if (!cfg.enabled() || prefill_lanes_.size() < 2) { return; }
        struct VipPrefillItem {
            std::uint32_t lane = 0;
            std::int32_t priority = 0;
            std::uint64_t arrival_seq = 0;
        };
        std::array<VipPrefillItem, runtime::kMaximumMixedPrefills> vip{};
        std::array<std::uint32_t, runtime::kMaximumMixedPrefills> bg{};
        std::size_t vip_count = 0;
        std::size_t bg_count  = 0;
        for (const std::uint32_t lane : prefill_lanes_.span()) {
            const auto& req = slots_[lane];
            const std::int32_t prio =
                req != nullptr ? req->priority.load(std::memory_order_acquire) : 0;
            const bool is_vip = req != nullptr && cfg.is_vip(prio);
            if (is_vip) {
                vip[vip_count++] = VipPrefillItem{lane, prio, req->id};
            } else {
                bg[bg_count++] = lane;
            }
        }
        if (vip_count > 1) {
            std::sort(vip.begin(), vip.begin() + static_cast<std::ptrdiff_t>(vip_count),
                      [](const VipPrefillItem& a, const VipPrefillItem& b) {
                          return control::priority_arrival_before(
                              control::PriorityArrivalKey{a.priority, a.arrival_seq},
                              control::PriorityArrivalKey{b.priority, b.arrival_seq});
                      });
        }
        const auto current = prefill_lanes_.span();
        bool matches       = true;
        std::size_t idx    = 0;
        for (std::size_t i = 0; i < vip_count; ++i, ++idx) {
            if (current[idx] != vip[i].lane) {
                matches = false;
                break;
            }
        }
        if (matches) {
            for (std::size_t i = 0; i < bg_count; ++i, ++idx) {
                if (current[idx] != bg[i]) {
                    matches = false;
                    break;
                }
            }
        }
        if (matches) { return; }
        prefill_lanes_.clear();
        for (std::size_t i = 0; i < vip_count; ++i) { prefill_lanes_.add(vip[i].lane); }
        for (std::size_t i = 0; i < bg_count; ++i) { prefill_lanes_.add(bg[i]); }
    }

    void record_qos_vip_prefill_round(const control::QosRoundDecision& qos_dec) noexcept {
        if (!qos_enabled_.load(std::memory_order_acquire) || !qos_dec.vip_active) { return; }
        if (qos_dec.runnable_background_decode_lanes > 0) { ++qos_decode_round_counter_; }
    }

    void record_qos_bg_prefill_only_round(const control::QosRoundDecision& qos_dec) noexcept {
        if (!qos_enabled_.load(std::memory_order_acquire) || !qos_dec.vip_active) { return; }
        ++qos_decode_round_counter_;
        if (qos_dec.background_only_round) {
            qos_bg_only_rounds_.fetch_add(1ULL, std::memory_order_relaxed);
        }
    }

    void record_qos_decode_round(const control::QosRoundDecision& qos_dec,
                                 std::size_t membership_size) noexcept {
        if (membership_size == 0 || !qos_enabled_.load(std::memory_order_acquire)) { return; }
        ++qos_decode_round_counter_;
        if (!qos_dec.vip_active) { return; }
        qos_vip_decode_rounds_.fetch_add(1ULL, std::memory_order_relaxed);
        if (qos_dec.isolated_vip_round) {
            qos_bg_strided_rounds_.fetch_add(1ULL, std::memory_order_relaxed);
        }
        if (qos_dec.vip_only_round) {
            qos_vip_only_rounds_.fetch_add(1ULL, std::memory_order_relaxed);
        }
        if (qos_dec.background_only_round) {
            qos_bg_only_rounds_.fetch_add(1ULL, std::memory_order_relaxed);
        }
    }

    mutable std::mutex qos_mutex_;
    std::atomic<bool> qos_enabled_{false};
    control::QosConfig qos_config_;
    std::vector<control::QosLaneState> qos_lanes_scratch_;
    std::uint64_t qos_decode_round_counter_ = 0;
    std::atomic<std::uint32_t> qos_vip_prefill_lanes_{0};
    std::atomic<std::uint64_t> qos_vip_decode_rounds_{0};
    std::atomic<std::uint64_t> qos_bg_strided_rounds_{0};
    std::atomic<std::uint64_t> qos_bg_prefill_deferred_rounds_{0};
    std::atomic<std::uint64_t> qos_vip_only_rounds_{0};
    std::atomic<std::uint64_t> qos_bg_only_rounds_{0};
    std::optional<AdmissionProtection> protection_;
    std::uint64_t next_protection_epoch_ = 1;
    RuntimeStats cumulative_stats_;
    RuntimeStats published_stats_;
    std::vector<LaneSnapshot> published_lanes_;
    std::vector<LaneSnapshot> published_lanes_scratch_;
    bool stopping_ = false;
    bool failed_   = false;
    std::uint64_t device_oom_rounds_ = 0; ///< rounds recovered from out of device memory
    bool kv_on_demand_ = false;           ///< --kv-admission ondemand, where the program supports it
    /// A finish, a cancel, or a committed freeze released GPU pages. Admission
    /// runs before the next decode and before running lanes grow.
    bool pages_released_ = false;
    /// The last pass left waiters queued and nothing decoding. The worker sleeps
    /// briefly instead of planning that same queue in a tight loop.
    bool admission_paused_ = false;
    /// At least one queued waiter is coalescing behind an active prefill boundary.
    bool coalescing_pending_ = false;
    /// Decode-ready lanes left out of this round because growth could not entitle them. Their KV stays.
    std::vector<std::uint8_t> kv_stalled_;
    /// Dedupes the pool-short stderr line across rounds that still hold the same lanes.
    std::uint64_t kv_short_logged_ = 0;
    bool kv_short_log_valid_       = false;
    KvForcedPreemption kv_forced_preemption_;
    std::size_t kv_media_limit_    = 0; ///< prepared media on-demand requests may keep (bytes)
    std::size_t kv_media_retained_ = 0; ///< prepared media they keep now
    ops::EngineOpsContext* ops_context_ = nullptr;
    int device_ = 0;
    std::thread worker_;
};

/// The executor variant matching a variant of target instances.
///
/// An engine holds whichever executor its loaded target needs, so the two
/// variants have to stay in step: one alternative each, in the same order, plus
/// the empty state an engine has before it constructs one. Writing the second
/// list out by hand meant that adding a target and forgetting this file gave a
/// std::get on the wrong alternative rather than a compile error, so it derives
/// from the first list instead.
template <class TargetVariant> struct ExecutorVariant;

template <class... Instances>
struct ExecutorVariant<std::variant<std::unique_ptr<Instances>...>> {
    using type =
        std::variant<std::monostate, std::unique_ptr<ConcurrentExecutor<Instances>>...>;
};

template <class TargetVariant>
using ExecutorVariantFor = typename ExecutorVariant<TargetVariant>::type;

} // namespace sinfer::runtime
