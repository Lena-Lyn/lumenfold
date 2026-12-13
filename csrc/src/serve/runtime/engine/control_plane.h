#pragma once

#include "api/engine.h"
#include "runtime/engine/kv_admission_policy.h"

#include <cstdint>
#include <memory>
#include <optional>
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

struct QosConfig {
    std::optional<std::int32_t> vip_priority_threshold;
    std::uint32_t background_decode_stride = 1;
    std::optional<std::uint32_t> background_prefill_chunk_cap;
    bool defer_background_prefill = false;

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

    std::uint32_t active_vip_lanes = 0;
    std::uint32_t active_background_lanes = 0;
    std::uint64_t vip_decode_rounds = 0;
    std::uint64_t background_strided_rounds = 0;
    std::uint64_t background_prefill_deferred_rounds = 0;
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
    bool include_background_decode = true;
    bool isolated_vip_round = false;
    bool throttling_background = false;
    bool defer_background_prefill = false;
    std::uint32_t prefill_chunk_cap = 0;
    std::uint32_t active_vip_lanes = 0;
    std::uint32_t active_background_lanes = 0;
    std::uint32_t runnable_vip_decode_lanes = 0;
    std::uint32_t runnable_background_decode_lanes = 0;
};

[[nodiscard]] inline QosRoundDecision evaluate_qos_round(
    const QosConfig& config,
    std::span<const QosLaneState> lanes,
    std::uint64_t decode_round_counter) noexcept {
    QosRoundDecision out;
    if (!config.enabled()) {
        out.active_background_lanes = static_cast<std::uint32_t>(lanes.size());
        for (const auto& lane : lanes) {
            if (lane.decode_ready && !lane.kv_stalled) { ++out.runnable_background_decode_lanes; }
        }
        return out;
    }
    for (const auto& lane : lanes) {
        const bool vip = config.is_vip(lane.priority);
        if (vip) {
            ++out.active_vip_lanes;
            if (lane.decode_ready && !lane.kv_stalled) { ++out.runnable_vip_decode_lanes; }
        } else {
            ++out.active_background_lanes;
            if (lane.decode_ready && !lane.kv_stalled) { ++out.runnable_background_decode_lanes; }
        }
    }
    out.vip_active = out.runnable_vip_decode_lanes > 0;
    if (!out.vip_active) {
        return out;
    }
    const std::uint32_t stride = std::max<std::uint32_t>(1U, config.background_decode_stride);
    out.throttling_background = (stride > 1U && out.runnable_background_decode_lanes > 0);
    out.include_background_decode =
        (stride <= 1U) || (((decode_round_counter + 1ULL) % static_cast<std::uint64_t>(stride)) == 0ULL);
    out.isolated_vip_round =
        !out.include_background_decode && out.runnable_background_decode_lanes > 0;
    out.defer_background_prefill = config.defer_background_prefill;
    if (!config.defer_background_prefill && config.background_prefill_chunk_cap &&
        *config.background_prefill_chunk_cap > 0) {
        out.prefill_chunk_cap = *config.background_prefill_chunk_cap;
    }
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
