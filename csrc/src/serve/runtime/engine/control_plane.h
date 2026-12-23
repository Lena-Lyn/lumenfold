#pragma once

#include "api/engine.h"
#include "runtime/engine/kv_admission_policy.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace sinfer::runtime::control {

enum class TierTarget : std::uint8_t {
    Host,
    Disk,
    Vram,
    All,
    None,
};

struct SubmitControlOptions {
    std::int32_t priority = 0;
    std::string session_id;
};

/// Thread-local RAII scope passing caller-controlled priority and session_id
/// into Engine::submit() without widening public api/engine.h headers.
class ScopedSubmitControl {
public:
    explicit ScopedSubmitControl(SubmitControlOptions options)
        : options_(std::move(options)), previous_(tls_current()) {
        tls_current() = &options_;
    }
    ~ScopedSubmitControl() { tls_current() = previous_; }
    ScopedSubmitControl(const ScopedSubmitControl&)            = delete;
    ScopedSubmitControl& operator=(const ScopedSubmitControl&) = delete;

    [[nodiscard]] static const SubmitControlOptions* current() noexcept {
        return tls_current();
    }

private:
    static const SubmitControlOptions*& tls_current() noexcept {
        thread_local const SubmitControlOptions* ptr = nullptr;
        return ptr;
    }

    SubmitControlOptions options_;
    const SubmitControlOptions* previous_ = nullptr;
};

struct TelemetrySnapshot {
    std::uint64_t kv_capacity_tokens = 0;
    std::uint64_t kv_used_tokens = 0;
    std::uint64_t kv_free_tokens = 0;
    std::uint32_t kv_page_size = 0;
    std::uint64_t vram_free_bytes = 0;
    std::uint64_t vram_total_bytes = 0;

    bool host_enabled = false;
    std::uint64_t host_capacity_bytes = 0;
    std::uint64_t host_used_bytes = 0;
    std::uint64_t host_entries = 0;
    std::uint64_t host_offloads = 0;
    std::uint64_t host_restores = 0;

    bool disk_enabled = false;
    std::uint64_t disk_capacity_bytes = 0;
    std::uint64_t disk_used_bytes = 0;
    std::uint64_t disk_entries = 0;
    std::uint64_t disk_spills = 0;
    std::uint64_t disk_restores = 0;

    std::uint32_t max_num_seqs = 0;
    std::uint32_t active_lanes = 0;
    std::uint32_t queued_requests = 0;
    std::uint64_t max_model_len = 0;

    bool yarn_enabled = false;
    double rope_scaling_factor = 1.0;
    bool max_num_seqs_auto = false;
    std::uint32_t virtual_slot_capacity = 0;
    std::uint64_t mapped_slot_vram_bytes = 0;
    std::uint64_t idle_mapped_kv_bytes = 0;
    std::uint64_t uncommitted_mapped_kv_bytes = 0;
    bool device_free_attributed = false;
    std::uint64_t prefill_graph_refusals = 0;
    std::uint64_t prefill_graph_capture_failures = 0;
};

struct PrefixCacheClearResult {
    int http_status = 200;
    bool ok = true;
    std::string error;
    std::string error_code;
    std::string tier = "all";
    std::uint64_t cleared_vram_pages = 0;
    std::uint64_t cleared_vram_tokens = 0;
    std::uint64_t cleared_host_entries = 0;
    std::uint64_t cleared_disk_entries = 0;
};

struct SessionSnapshot {
    std::string session_id;
    std::string state; // "running" | "retained_vram" | "parked_host" | "parked_disk"
    std::uint32_t token_count = 0;
    std::uint64_t vram_bytes = 0;
    std::uint64_t host_bytes = 0;
    std::uint64_t disk_bytes = 0;
    std::int64_t last_active_ms = 0;
    std::int32_t priority = 0;
    std::optional<std::uint64_t> active_request_id;
};

struct RequestSnapshot {
    std::uint64_t request_id = 0;
    std::string session_id;
    std::int32_t priority = 0;
    std::string state; // "running" | "queued"
    std::uint32_t prompt_tokens = 0;
    std::uint32_t generated_tokens = 0;
};

struct SessionActionResult {
    int http_status = 200;
    bool ok = true;
    std::string error;
    std::string error_code;
    std::optional<SessionSnapshot> session;
    std::optional<std::uint64_t> active_request_id;
};

struct PriorityUpdateResult {
    int http_status = 200;
    bool ok = true;
    std::string error;
    std::string error_code;
    std::optional<RequestSnapshot> request;
};

struct CancelRequestResult {
    int http_status = 200;
    bool ok = true;
    std::string error;
    std::string error_code;
    std::uint64_t request_id = 0;
    std::string session_id;
    std::string previous_state; // "running" | "queued"
    bool parked = false;
    std::optional<SessionSnapshot> session;
};

using ScopedQosPrefillCap = sinfer::runtime::ScopedQosPrefillCap;

inline constexpr std::uint32_t kDefaultQosBackgroundPrefillChunkCap = 256;
inline constexpr std::uint32_t kMinQosBackgroundPrefillChunkCap = 64;

struct QosConfig {
    std::optional<std::int32_t> vip_priority_threshold;
    std::uint32_t background_decode_stride = 1;
    std::optional<std::uint32_t> background_prefill_chunk_cap;
    bool defer_background_prefill = false;
    bool isolate_vip_batch = true;

    [[nodiscard]] bool enabled() const noexcept {
        return vip_priority_threshold.has_value();
    }
    [[nodiscard]] bool is_vip(std::int32_t priority) const noexcept {
        return vip_priority_threshold && priority >= *vip_priority_threshold;
    }
};

struct QosSnapshot {
    bool enabled = false;
    std::optional<std::int32_t> vip_priority_threshold;
    std::uint32_t background_decode_stride = 1;
    std::optional<std::uint32_t> background_prefill_chunk_cap;
    bool defer_background_prefill = false;
    bool isolate_vip_batch = true;

    std::uint32_t active_vip_lanes = 0;
    std::uint32_t active_background_lanes = 0;
    std::uint32_t vip_prefill_lanes = 0;
    std::uint32_t queued_vip_requests = 0;
    std::uint64_t vip_decode_rounds = 0;
    std::uint64_t background_strided_rounds = 0;
    std::uint64_t background_prefill_deferred_rounds = 0;
    std::uint64_t vip_only_rounds = 0;
    std::uint64_t background_only_rounds = 0;
};

struct QosUpdateResult {
    int http_status = 200;
    bool ok = true;
    std::string error;
    std::string error_code;
    QosSnapshot qos;
};

struct QosLaneState {
    std::uint32_t lane = 0;
    std::int32_t priority = 0;
    bool decode_ready = false;
    bool kv_stalled = false;
    bool prefilling = false;
};

struct QosRoundDecision {
    bool vip_active = false;
    bool include_vip_decode = true;
    bool include_background_decode = true;
    bool isolated_vip_round = false;
    bool throttling_background = false;
    bool defer_background_prefill = false;
    bool vip_only_round = false;
    bool background_only_round = false;
    std::uint32_t prefill_chunk_cap = 0;
    std::uint32_t active_vip_lanes = 0;
    std::uint32_t active_background_lanes = 0;
    std::uint32_t runnable_vip_decode_lanes = 0;
    std::uint32_t runnable_background_decode_lanes = 0;
    std::uint32_t vip_prefilling_lanes = 0;
    std::uint32_t vip_stalled_lanes = 0;
    std::uint32_t queued_vip_requests = 0;
};

[[nodiscard]] inline QosRoundDecision evaluate_qos_round(
    const QosConfig& config,
    std::span<const QosLaneState> lanes,
    std::uint64_t decode_round_counter,
    std::uint32_t queued_vip_requests = 0) noexcept {
    QosRoundDecision out;
    out.queued_vip_requests = queued_vip_requests;
    if (!config.enabled()) {
        out.active_background_lanes = static_cast<std::uint32_t>(lanes.size());
        for (const auto& lane : lanes) {
            if (lane.decode_ready && !lane.kv_stalled) { ++out.runnable_background_decode_lanes; }
        }
        return out;
    }
    std::uint32_t bg_prefilling_lanes = 0;
    for (const auto& lane : lanes) {
        const bool vip = config.is_vip(lane.priority);
        if (vip) {
            ++out.active_vip_lanes;
            if (lane.decode_ready && !lane.kv_stalled) { ++out.runnable_vip_decode_lanes; }
            if (lane.prefilling) { ++out.vip_prefilling_lanes; }
            if (lane.kv_stalled) { ++out.vip_stalled_lanes; }
        } else {
            ++out.active_background_lanes;
            if (lane.decode_ready && !lane.kv_stalled) { ++out.runnable_background_decode_lanes; }
            if (lane.prefilling && !lane.kv_stalled) { ++bg_prefilling_lanes; }
        }
    }
    out.vip_active = out.runnable_vip_decode_lanes > 0 ||
                     out.vip_prefilling_lanes > 0 ||
                     out.vip_stalled_lanes > 0 ||
                     out.active_vip_lanes > 0 ||
                     out.queued_vip_requests > 0;
    if (!out.vip_active) {
        return out;
    }

    out.defer_background_prefill = config.defer_background_prefill;
    if (!config.defer_background_prefill) {
        if (config.background_prefill_chunk_cap && *config.background_prefill_chunk_cap > 0) {
            out.prefill_chunk_cap = *config.background_prefill_chunk_cap;
        } else {
            out.prefill_chunk_cap = kDefaultQosBackgroundPrefillChunkCap;
        }
    }

    const std::uint32_t stride = std::max<std::uint32_t>(1U, config.background_decode_stride);
    const bool has_vip_decode = out.runnable_vip_decode_lanes > 0;
    const bool has_bg_decode  = out.runnable_background_decode_lanes > 0;

    if (has_vip_decode && has_bg_decode) {
        if (config.isolate_vip_batch) {
            const std::uint64_t bg_period =
                (stride <= 1U) ? 2ULL : static_cast<std::uint64_t>(stride);
            const bool bg_tick =
                ((decode_round_counter + 1ULL) % bg_period) == 0ULL;
            out.throttling_background = true;
            if (bg_tick) {
                out.include_vip_decode        = false;
                out.include_background_decode = true;
                out.background_only_round     = true;
                out.vip_only_round            = false;
                out.isolated_vip_round        = false;
            } else {
                out.include_vip_decode        = true;
                out.include_background_decode = false;
                out.vip_only_round            = true;
                out.background_only_round     = false;
                out.isolated_vip_round        = true;
            }
        } else {
            out.throttling_background = (stride > 1U);
            out.include_vip_decode    = true;
            out.include_background_decode =
                (stride <= 1U) ||
                (((decode_round_counter + 1ULL) % static_cast<std::uint64_t>(stride)) == 0ULL);
            out.isolated_vip_round = !out.include_background_decode;
            out.vip_only_round     = out.isolated_vip_round;
        }
        return out;
    }

    if (has_vip_decode) {
        if (config.isolate_vip_batch) {
            if (bg_prefilling_lanes > 0 && !out.defer_background_prefill) {
                const std::uint64_t bg_period =
                    (stride <= 1U) ? 2ULL : static_cast<std::uint64_t>(stride);
                const bool bg_tick =
                    ((decode_round_counter + 1ULL) % bg_period) == 0ULL;
                if (bg_tick) {
                    out.include_vip_decode        = false;
                    out.include_background_decode = false;
                    out.background_only_round     = true;
                    out.vip_only_round            = false;
                    out.throttling_background     = true;
                    return out;
                }
            }
            out.include_vip_decode        = true;
            out.include_background_decode = false;
            out.vip_only_round            = true;
            out.throttling_background     = out.defer_background_prefill && bg_prefilling_lanes > 0;
        } else {
            out.include_vip_decode = true;
            out.include_background_decode =
                (stride <= 1U) ||
                (((decode_round_counter + 1ULL) % static_cast<std::uint64_t>(stride)) == 0ULL);
        }
        return out;
    }

    if (has_bg_decode) {
        if (out.vip_prefilling_lanes > 0) {
            if (config.isolate_vip_batch || stride > 1U) {
                const std::uint64_t bg_period =
                    (stride <= 1U) ? 2ULL : static_cast<std::uint64_t>(stride);
                const bool bg_tick =
                    ((decode_round_counter + 1ULL) % bg_period) == 0ULL;
                out.throttling_background     = true;
                out.include_vip_decode        = false;
                out.include_background_decode = bg_tick;
                out.background_only_round     = bg_tick;
            } else {
                out.include_vip_decode        = false;
                out.include_background_decode = true;
            }
        } else {
            out.include_vip_decode        = false;
            out.include_background_decode = true;
            out.background_only_round     = true;
        }
        return out;
    }

    out.include_vip_decode        = false;
    out.include_background_decode = false;
    return out;
}

struct PriorityArrivalKey {
    std::int32_t priority = 0;
    std::uint64_t arrival_seq = 0;
};

[[nodiscard]] constexpr bool priority_arrival_before(const PriorityArrivalKey& a,
                                                   const PriorityArrivalKey& b) noexcept {
    if (a.priority != b.priority) { return a.priority > b.priority; }
    return a.arrival_seq < b.arrival_seq;
}

[[nodiscard]] TelemetrySnapshot get_telemetry(const Engine& engine);
[[nodiscard]] PrefixCacheClearResult clear_prefix_cache(
    const Engine& engine, TierTarget tier = TierTarget::All);
void reclaim_idle_transient_vram(const Engine& engine);
[[nodiscard]] std::vector<SessionSnapshot> list_sessions(const Engine& engine);
[[nodiscard]] std::vector<RequestSnapshot> list_requests(const Engine& engine);
[[nodiscard]] PriorityUpdateResult set_request_priority(const Engine& engine,
                                                        std::uint64_t request_id,
                                                        std::int32_t priority);
[[nodiscard]] CancelRequestResult cancel_request(const Engine& engine,
                                                 std::uint64_t request_id,
                                                 TierTarget park_target = TierTarget::None);
[[nodiscard]] SessionActionResult park_session(const Engine& engine,
                                             const std::string& session_id,
                                             TierTarget target,
                                             bool preempt = false);
[[nodiscard]] SessionActionResult thaw_session(const Engine& engine,
                                             const std::string& session_id,
                                             TierTarget target);
[[nodiscard]] SessionActionResult evict_session(const Engine& engine,
                                              const std::string& session_id,
                                              TierTarget tier = TierTarget::All,
                                              bool force = false);
[[nodiscard]] QosSnapshot get_qos(const Engine& engine);
[[nodiscard]] QosUpdateResult set_qos(const Engine& engine, const QosConfig& config);

} // namespace sinfer::runtime::control
