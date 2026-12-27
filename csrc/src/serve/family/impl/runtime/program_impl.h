#include "family/impl/runtime/target_support.h"
#include "core/device_footprint.h"
#include "core/device_memory_error.h"
#include "core/memory_trace.h"
#include "core/sleep.h"
#include "ops/linear/marlin/marlin_plane.h"
#include "ops/linear/w8a8/w4fp4_plane.h"
#include "ops/linear/w8a8/w8fp8_plane.h"
#include "family/impl/runtime/instance.h"
#include "family/impl/runtime/program.h"
#include <cstdio>
#include <cstdlib>
#include <string_view>
#if defined(__linux__)
#include <malloc.h>
#endif

#include "family/impl/runtime/schedule.h"
#include "api/ops/batch_invariant.h"
#include "api/ops/vision_fp8.h"
#include "ops/linear/mxfp8/mxfp8.h"
#include "api/ops/lora_store.h"
#include "api/ops/sampled_logprob.h"
#include "api/ops/gdn_replay.h"
#include "api/ops/prepare_ragged_prefix.h"
#include "ops/linear/fp8/fp8_cublaslt.h"
#include "ops/linear/nvfp4/nvfp4_cublaslt.h"
#include "ops/linear/nvfp4/nvfp4_dispatch.h"
#include "api/ops/scatter.h"
#include "api/ops/dflash2.h"
#include "api/ops/speculative_round.h"
#include "api/ops/inkling_mix.h"
#include "family/impl/runtime/visit_round.h"
#include "family/impl/runtime/dspark_round.h"
#include "runtime/engine/kv_admission_policy.h"
#include "ops/linear/ggml/ggml_dispatch.h"

#include <atomic>
#include <cuda_runtime.h>
#if defined(__x86_64__)
#include <immintrin.h>
#endif

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace sinfer::family::detail::SINFER_FAMILY_RUNTIME_NS {
inline bool round_trace_enabled() {
    static const bool enabled = std::getenv("LUMENFOLD_ROUND_TRACE") != nullptr;
    return enabled;
}
/// LUMENFOLD_ADMIT_TRACE=1: where a slow admission spends its time (archive, restore,
/// eviction), one line per step that takes 5 ms or more.
inline bool admit_trace_enabled() {
    static const bool enabled = std::getenv("LUMENFOLD_ADMIT_TRACE") != nullptr;
    return enabled;
}
inline void disarm_dflash_doorbell_if_needed(
    const std::optional<family::DFlashDecodeState>& frame,
    const char* reason = "frame") noexcept {
    if (frame) { schedule::dflash_disarm_doorbell_for_frame(*frame, reason); }
}

inline bool window_prepare_needs_stream(const PagedKVAllocation& alloc, const PagedKVPool& pool,
                                        std::uint32_t first, std::uint32_t end,
                                        std::span<const std::uint32_t> pins) noexcept {
    const std::uint32_t window = pool.window_tokens();
    if (window == 0U || alloc.bound_row() < 0) { return false; }
    const std::uint32_t limit =
        pool.logical_page_capacity() * static_cast<std::uint32_t>(kPagedKVPageSize);
    const std::uint32_t clamped_end    = std::min(end, limit);
    const std::uint32_t committed_last = KvWindowPages::pages_for(first);
    const std::uint32_t keep_first     = KvWindowPages::keep_first_page(first, window);
    const std::uint64_t reach          = std::min<std::uint64_t>(
        std::max(clamped_end, first),
        static_cast<std::uint64_t>(first) + pool.window_forward_tokens());
    const std::uint32_t map_last = std::max(KvWindowPages::pages_for(reach), committed_last);
    const auto slots             = alloc.window_slots();
    const auto is_pinned         = [&](std::uint32_t logical) noexcept -> bool {
        for (const std::uint32_t pin : pins) {
            const auto [p_first, p_last] = KvWindowPages::pin_pages(pin, window);
            if (logical >= p_first && logical < p_last) { return true; }
        }
        return false;
    };
    for (const KvWindowSlot& s : slots) {
        if (s.logical < keep_first && !is_pinned(s.logical)) { return true; }
    }
    const auto is_live = [&](std::uint32_t logical) noexcept -> bool {
        const auto it = std::lower_bound(
            slots.begin(), slots.end(), logical,
            [](const KvWindowSlot& slot, std::uint32_t v) noexcept { return slot.logical < v; });
        return it != slots.end() && it->logical == logical;
    };
    for (std::uint32_t page = std::max(keep_first, committed_last); page < map_last; ++page) {
        if (!is_live(page)) { return true; }
    }
    return false;
}

inline bool trim_allocation_needs_stream(const PagedKVAllocation& alloc, bool has_window,
                                         std::uint32_t tokens) noexcept {
    const std::uint32_t pages = KvWindowPages::pages_for(tokens);
    if (pages < alloc.mapped_page_count()) { return true; }
    if (has_window) {
        for (const KvWindowSlot& s : alloc.window_slots()) {
            if (s.logical >= pages) { return true; }
        }
    }
    return false;
}

inline bool window_compact_may_move(const PagedKVPool& pool,
                                    const std::vector<SequenceState>& sequences) noexcept {
    if (!pool.window_elastic()) { return false; }
    static const bool shuffle = [] {
        const char* raw = std::getenv("LUMENFOLD_KV_WINDOW_SHUFFLE");
        return raw != nullptr && std::strcmp(raw, "1") == 0;
    }();
    if (shuffle) { return true; }
    const PagedKVWindowOccupancy wocc = pool.window_occupancy();
    const std::uint32_t granule       = wocc.granule_pages;
    if (granule == 0U) { return false; }
    // Mirror PagedKVPool::compact_window_class exactly: count distinct granules holding LIVE
    // window pages (NOT mapped_granules, which includes pre-mapped floor reserve granules!).
    std::vector<std::int32_t> used;
    used.reserve(static_cast<std::size_t>(wocc.lane_in_use) + 1U);
    used.push_back(pool.window_sentinel_page());
    std::uint32_t seq_live_pages = 0U;
    for (const SequenceState& seq : sequences) {
        if (!seq.kv) { continue; }
        for (const KvWindowSlot& s : seq.kv->text.window_slots()) {
            used.push_back(s.physical);
            ++seq_live_pages;
        }
    }
    // If any holder outside `sequences` owns live lane pages, disarm conservatively.
    if (seq_live_pages != wocc.lane_in_use) { return true; }
    std::sort(used.begin(), used.end());
    std::uint32_t granules = 0U;
    for (std::size_t i = 0; i < used.size(); ++i) {
        if (i == 0 || static_cast<std::uint32_t>(used[i]) / granule !=
                          static_cast<std::uint32_t>(used[i - 1]) / granule) {
            ++granules;
        }
    }
    const auto in_use = static_cast<std::uint32_t>(used.size());
    static const std::uint32_t slack = [] {
        const char* raw = std::getenv("LUMENFOLD_KV_WINDOW_COMPACT_SLACK");
        return raw != nullptr && *raw != '\0'
                   ? static_cast<std::uint32_t>(std::strtoul(raw, nullptr, 10))
                   : 1U;
    }();
    return granules > (in_use + granule - 1U) / granule + slack;
}

inline void admit_trace_step(const char* step, std::uint32_t lane,
                             std::chrono::steady_clock::time_point since) {
    if (!admit_trace_enabled()) { return; }
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - since).count();
    if (ms >= 5.0) { std::fprintf(stderr, "admit-trace: lane %u %s %.1f ms\n", lane, step, ms); }
}
/// Whether a decision's first token projects only its candidates' head rows (sample_from_hidden).
/// LUMENFOLD_CANDIDATE_HEAD=0 projects the whole head and samples, as before, for comparison;
/// the candidate logits are the same bits either way.
inline bool candidate_only_first_tokens() {
    static const bool enabled = [] {
        const char* value = std::getenv("LUMENFOLD_CANDIDATE_HEAD");
        return value == nullptr || std::string(value) != "0";
    }();
    return enabled;
}
// FNV-1a over every slot's layer-0 recurrent state, so a lane's state can be followed across
// rounds and its writers identified.
template <typename Pool>
void round_trace_state(const Pool& pool, cudaStream_t stream, const char* when) {
    if (!round_trace_enabled() || pool.layer_count() == 0) { return; }
    std::string line = std::string("round-trace: state ") + when;
    for (std::int32_t slot = 0; slot < pool.slot_count(); ++slot) {
        if (slot >= pool.spec.slot_count && !pool.checkpoint_slots[slot - pool.spec.slot_count]) {
            continue;
        }
        const Tensor t = pool.spec.has_recurrent() ? pool.recurrent_slot(0, slot) : pool.conv_slot(0, slot);
        std::vector<unsigned char> host(t.bytes());
        CUDA_CHECK(cudaMemcpyAsync(host.data(), t.data, t.bytes(), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::uint64_t h = 1469598103934665603ULL;
        for (unsigned char byte : host) { h = (h ^ byte) * 1099511628211ULL; }
        char buf[48];
        std::snprintf(buf, sizeof(buf), " s%d=%016llx", slot, static_cast<unsigned long long>(h));
        line += buf;
    }
    std::fprintf(stderr, "%s\n", line.c_str());
}
} // namespace sinfer::family::detail::SINFER_FAMILY_RUNTIME_NS
#include <utility>

namespace sinfer::family::detail::SINFER_FAMILY_RUNTIME_NS {
namespace {

/// DSpark under --spec-adaptive: the k policy (LUMENFOLD_DSPARK_K_POLICY). 1 (DEFAULT, "static"): each lane's
/// cap per content kind (tool JSON / structure 7, thinking 3, text 2; a CPU k-policy study); 2 ("lane", opt-in): the cap
/// from the content kind AND this request's own acceptance on it (family::DSparkLaneStats, the Variant's
/// dspark_draft_cap; priced with 1-stream round times, so slower at 8 streams -- rows2: -4 % T0, -8 % T1 -- and its
/// statistics are not yet carried across a KV preemption, so a sampled rollout that is preempted may not reproduce);
/// 0 ("measured"): the measured AdaptiveDFlash choice per batch size and context band, no caps. Under 1 / 2 a lane's
/// extent is its own cap whatever the batch (the window is the smallest captured one holding every cap), so its
/// drafts, and its sampled tokens, do not depend on the other lanes or on timing.
[[nodiscard]] int dspark_k_policy(const TextGeometry& g) {
    if (family::dspark_drafter<Variant>(g)) {
        static const int mode = [] {
            const char* raw = std::getenv("LUMENFOLD_DSPARK_K_POLICY");
            if (raw != nullptr && std::string_view(raw) == "measured") { return 0; }
            if (raw != nullptr && std::string_view(raw) == "lane") { return 2; }
            return 1;
        }();
        return mode;
    } else {
        return 0;
    }
}

[[nodiscard]] bool dspark_kind_policy(const TextGeometry& g) { return dspark_k_policy(g) != 0; }

/// Decay of a lane's acceptance counts per round of the same content kind (window ~10 rounds).
inline constexpr float kDSparkStatsDecay = 0.9f;

template <class V, class Sequence>
[[nodiscard]] std::uint32_t dspark_lane_cap_if(const TextGeometry& g, const Sequence& sequence) {
    if constexpr (family::dspark_capable<V>()) {
        if (family::dspark_drafter<V>(g)) {
            return V::dspark_draft_cap(std::span<const TokenId>(sequence.ledger.data(), sequence.ledger.size()),
                                       dspark_k_policy(g) == 2 ? &sequence.dspark_stats : nullptr);
        }
    }
    (void)g;
    (void)sequence;
    return std::numeric_limits<std::uint32_t>::max();
}

/// The round's content kind and extent of a lane, kept for the acceptance update after the round (policy "lane").
template <class V, class Sequence>
void dspark_note_round_if(const TextGeometry& g, Sequence& sequence, std::uint32_t extent) {
    if constexpr (family::dspark_capable<V>()) {
        if (family::dspark_drafter<V>(g)) {
            sequence.dspark_stats.kind   = V::dspark_content_kind(std::span<const TokenId>(sequence.ledger.data(), sequence.ledger.size()));
            sequence.dspark_stats.extent = extent;
            sequence.dspark_stats.noted  = true;
            return;
        }
    }
    (void)g;
    (void)sequence;
    (void)extent;
}

/// DSpark targets only (reviews R6 finding 4 = R7 minor 3): how many consecutive draws may share one staged stop
/// barrier. While produced < min_tokens the stop ids are barred for draws produced + 1 .. min_tokens and allowed from
/// the next one; a verify round or a chained ordinary burst stages the barrier once, so it must end at min_tokens and
/// the next round is staged without it. Verify column j is draw produced + 1 + j: extent <= draws - 1. A burst of n
/// rounds: n <= draws. MTP on and off then lift the barrier at the same token, at any load. Other targets: no limit,
/// their rounds keep the per-round barrier (they stay token-identical; lifting it there is a separate change).
template <class V, class Request, class Sequence>
[[nodiscard]] std::uint32_t dspark_barrier_draws_if(const TextGeometry& g, const Request& request,
                                                    const Sequence& sequence) {
    if (family::dspark_drafter<V>(g)) {
        if (request.stop_barrier_count == 0) { return std::numeric_limits<std::uint32_t>::max(); }
        const std::size_t ledger   = sequence.ledger.size();
        const std::size_t produced = ledger > request.prompt_tokens ? ledger - request.prompt_tokens : 0;
        if (produced >= request.min_tokens) { return std::numeric_limits<std::uint32_t>::max(); }
        return static_cast<std::uint32_t>(request.min_tokens - produced);
    }
    return std::numeric_limits<std::uint32_t>::max();
}

/// The block-table row a lane's draft KV is addressed with: DFlash's own pool row, or -- for a DSpark target, whose
/// draft planes are text-pool planes (family/impl/runtime/dspark_round.h) -- the text pool's row.
template <class Sequence>
[[nodiscard]] std::int32_t draft_kv_row(const TextGeometry& g, const Sequence& sequence) {
    if (family::dspark_drafter<Variant>(g)) { return sequence.kv->text.bound_row(); }
    return sequence.kv->backend ? sequence.kv->backend->bound_row() : 0;
}

using Clock = std::chrono::steady_clock;

std::int32_t checked_i32(std::uint32_t value, const char* label) {
    if (value > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error(label);
    }
    return static_cast<std::int32_t>(value);
}

std::array<std::int32_t, 3> prompt_rope_position(const PreparedPromptData& prompt,
                                                 std::uint32_t token) {
    const std::size_t tokens = prompt.token_ids.size();
    if (token >= tokens || prompt.positions.size() != 3 * tokens) {
        throw std::invalid_argument("MTP bridge position is outside prepared prompt metadata");
    }
    return {prompt.positions[token], prompt.positions[tokens + token],
            prompt.positions[2 * tokens + token]};
}

schedule::MtpGqaEnvelopes mtp_gqa_envelopes(std::uint32_t max_frontier, std::uint32_t k,
                                            std::uint32_t capacity) {
    const auto visible = [capacity](std::uint64_t value) {
        return static_cast<std::uint32_t>(std::min<std::uint64_t>(capacity, value));
    };
    schedule::MtpGqaEnvelopes out;
    out.target_verify = {1, visible(static_cast<std::uint64_t>(max_frontier) + k + 1ULL)};
    out.batch         = out.target_verify;
    for (std::uint32_t step = 0; step + 1 < k; ++step) {
        out.ar[step] = {1, visible(static_cast<std::uint64_t>(max_frontier) + k + step + 2ULL)};
    }
    return out;
}

schedule::DFlashEnvelopes dflash_envelopes(std::uint32_t min_frontier, std::uint32_t max_frontier,
                                           std::uint32_t k) {
    (void)min_frontier;
    return schedule::DFlashEnvelopes{
        .local  = {0, max_frontier},
        .full   = {0, max_frontier},
        .append = {0, k + 1},
    };
}

DecodeGraphProfile& select_graph_profile(DecodeGraphFamily& family, std::uint32_t batch_size,
                                         std::uint32_t frontier, const char* label) {
    const auto it = std::find_if(
        family.profiles.begin(), family.profiles.end(), [&](const DecodeGraphProfile& profile) {
            return profile.batch_size == batch_size && profile.min_execution_frontier <= frontier &&
                   frontier <= profile.max_execution_frontier;
        });
    if (it == family.profiles.end()) {
        throw std::logic_error(std::string(label) + " CUDA Graph coverage is incomplete");
    }
    return *it;
}

void validate_graph_profiles(const std::vector<GraphExecutionProfile>& profiles,
                             std::uint32_t max_frontier, const char* label) {
    if (profiles.empty() || profiles.front().min != 0 || profiles.back().max != max_frontier) {
        throw std::logic_error(std::string(label) + " CUDA Graph coverage has invalid endpoints");
    }
    for (std::size_t i = 0; i < profiles.size(); ++i) {
        if (profiles[i].min > profiles[i].max ||
            (i != 0 && profiles[i].min != profiles[i - 1].max + 1)) {
            throw std::logic_error(std::string(label) + " CUDA Graph coverage has a gap");
        }
    }
}

DecodeGraphTopology& select_graph_topology(DecodeGraphFamily& family, std::uint32_t topology_class,
                                           const char* label) {
    const auto it = std::find_if(family.topologies.begin(), family.topologies.end(),
                                 [topology_class](const DecodeGraphTopology& topology) {
                                     return topology.topology_class == topology_class;
                                 });
    if (it == family.topologies.end()) {
        throw std::logic_error(std::string(label) + " CUDA Graph topology is unavailable");
    }
    return *it;
}

bool update_graph_in_place_enabled() noexcept {
    static const bool enabled = [] {
        const char* raw = std::getenv("LUMENFOLD_GRAPH_UPDATE_INPLACE");
        return raw == nullptr || std::strcmp(raw, "0") != 0;
    }();
    return enabled;
}

inline bool lazy_long_ctx_graphs_enabled() noexcept {
    static const bool enabled = [] {
        const char* raw = std::getenv("LUMENFOLD_LAZY_LONG_CTX_GRAPHS");
        return !(raw != nullptr && raw[0] == '0' && raw[1] == '\0');
    }();
    return enabled;
}

inline std::uint32_t checkpoint_max_concurrency() noexcept {
    static const std::uint32_t limit = []() -> std::uint32_t {
        const char* raw = std::getenv("LUMENFOLD_CHECKPOINT_MAX_CONCURRENCY");
        if (raw != nullptr && *raw != '\0') {
            char* end        = nullptr;
            const long value = std::strtol(raw, &end, 10);
            if (end != raw && *end == '\0' && value >= 0 && value <= 4096) {
                return static_cast<std::uint32_t>(value);
            }
        }
        return 16U;
    }();
    return limit;
}

template <class Prepare>
void instantiate_graph_family(DecodeGraphFamily& family, const char* label, DeviceContext& device,
                              Prepare&& prepare, std::uint32_t eager_batch_limit) {
    if (family.profiles.empty()) {
        throw std::logic_error(std::string(label) + " CUDA Graph family has no profiles");
    }

    const bool lazy_long_ctx = lazy_long_ctx_graphs_enabled();
    for (std::size_t i = 0; i < family.profiles.size(); ++i) {
        DecodeGraphProfile& profile = family.profiles[i];
        const bool must_be_ready =
            profile.batch_size <= eager_batch_limit &&
            (!lazy_long_ctx || profile.min_execution_frontier < 32768U);
        if (must_be_ready && !profile.definition.ready()) {
            throw std::logic_error(std::string(label) + " CUDA Graph definition is empty");
        }
        const auto existing =
            std::find_if(family.topologies.begin(), family.topologies.end(),
                         [&](const DecodeGraphTopology& topology) {
                             return topology.topology_class == profile.topology_class;
                         });
        if (existing != family.topologies.end()) {
            if (!existing->installed_profile.has_value() && profile.definition.ready()) {
                existing->executable.instantiate(profile.definition);
                existing->installed_profile = i;
            }
            continue;
        }

        family.topologies.emplace_back();
        DecodeGraphTopology& topology = family.topologies.back();
        topology.topology_class       = profile.topology_class;
        topology.batch_size           = profile.batch_size;
        if (profile.definition.ready()) {
            topology.executable.instantiate(profile.definition);
            topology.installed_profile = i;
        }
    }

    const auto install_and_upload = [&](DecodeGraphTopology& topology, std::size_t profile_index) {
        DecodeGraphProfile& profile = family.profiles[profile_index];
        if (topology.installed_profile != profile_index) {
            topology.executable.update(profile.definition);
            topology.installed_profile = profile_index;
        }
        topology.executable.upload(device.stream);
        device.synchronize();
    };

    bool instantiated_any = false;
    for (DecodeGraphTopology& topology : family.topologies) {
        if (!topology.installed_profile.has_value()) {
            continue;
        }
        instantiated_any = true;
        std::optional<std::size_t> first_profile;
        for (std::size_t i = 0; i < family.profiles.size(); ++i) {
            if (family.profiles[i].topology_class == topology.topology_class &&
                family.profiles[i].definition.ready()) {
                if (!first_profile) {
                    first_profile = i;
                    install_and_upload(topology, i);

                    DecodeGraphProfile& profile = family.profiles[i];
                    prepare(profile.min_execution_frontier, profile.batch_size);
                    device.synchronize();
                    topology.executable.launch(device.stream);
                    device.synchronize();
                    continue;
                }
                install_and_upload(topology, i);
            }
        }
        if (!first_profile) {
            throw std::logic_error(std::string(label) + " CUDA Graph topology has no definitions");
        }
        if (topology.installed_profile != *first_profile) {
            install_and_upload(topology, *first_profile);
        }
        topology.last_use = 1;
    }
    // Instantiation is where a family's executables take their device memory, so the trace
    // shows what each family (and each round flavor) holds against the plan's allowance.
    if (instantiated_any && memory_trace_enabled()) {
        trace_memory_phase((std::string(label) + " graphs instantiated").c_str());
    }
}

[[nodiscard]] std::unique_ptr<ElasticPrefixPool>
make_workspace_prefix_pool(const SequencePlanImpl& plan, DeviceContext& device_in,
                           const void* engine_scope) {
    if (!plan.elastic_kv || plan.workspace.capacity == 0) { return nullptr; }
    return std::make_unique<ElasticPrefixPool>(ElasticPrefixPoolSpec{
        .device           = device_in.device,
        .fence_stream     = device_in.stream,
        .bytes            = plan.workspace.capacity,
        .granule_bytes    = kElasticKvGranuleBytes,
        // KV (512 MiB) and slot pools (256 MiB) already hold back device headroom for workspaces
        // and graphs; leaving this region at 0 explicit headroom avoids false workspace OOM when
        // KV fills right up to its own headroom fence.
        .headroom_bytes   = 0,
        .free_bytes_probe = nullptr,
        .engine_scope     = engine_scope,
    });
}

[[nodiscard]] std::size_t default_state_headroom_bytes() noexcept {
    static const std::size_t bytes = [] {
        const char* raw = std::getenv("LUMENFOLD_STATE_HEADROOM_MIB");
        const long mib  = raw != nullptr && *raw != '\0' ? std::strtol(raw, nullptr, 10) : 256;
        return static_cast<std::size_t>(mib > 0 ? mib : 0) << 20;
    }();
    return bytes;
}

[[nodiscard]] std::size_t
aligned_prefix_ranges_bytes(const std::vector<ElasticPrefixRange>& ranges,
                            std::size_t granule_bytes) noexcept {
    if (ranges.empty() || granule_bytes == 0) { return 0; }
    std::vector<std::pair<std::size_t, std::size_t>> spans;
    spans.reserve(ranges.size());
    for (const ElasticPrefixRange& r : ranges) {
        if (r.byte_len == 0) { continue; }
        const std::size_t begin_g = r.byte_offset / granule_bytes;
        const std::size_t end_g =
            (r.byte_offset + r.byte_len + granule_bytes - 1U) / granule_bytes;
        spans.emplace_back(begin_g, end_g);
    }
    if (spans.empty()) { return 0; }
    std::sort(spans.begin(), spans.end());
    std::size_t granules = 0;
    std::size_t cur_begin = spans.front().first;
    std::size_t cur_end   = spans.front().second;
    for (std::size_t i = 1; i < spans.size(); ++i) {
        if (spans[i].first <= cur_end) {
            cur_end = std::max(cur_end, spans[i].second);
        } else {
            granules += (cur_end - cur_begin);
            cur_begin = spans[i].first;
            cur_end   = spans[i].second;
        }
    }
    granules += (cur_end - cur_begin);
    return granules * granule_bytes;
}

void reclaim_kv_reserves_for(family::DecoderState& decoder) noexcept {
    const auto reclaim_pool = [](family::PagedKVCache* cache) noexcept {
        if (cache == nullptr) { return; }
        cache->pool().release_reserve();
        if (ElasticKvRegion* r = cache->pool().elastic_region(); r != nullptr) {
            r->release_reserve();
        }
        if (ElasticKvRegion* wr = cache->pool().window_elastic_region(); wr != nullptr) {
            wr->release_reserve();
        }
        cache->pool().wait_idle();
        cache->pool().flush_reserve_release();
        if (ElasticKvRegion* r = cache->pool().elastic_region(); r != nullptr) {
            r->flush_reserve_release();
        }
        if (ElasticKvRegion* wr = cache->pool().window_elastic_region(); wr != nullptr) {
            wr->flush_reserve_release();
        }
        cache->pool().wait_idle();
    };
    reclaim_pool(&decoder.text_kv);
    reclaim_pool(decoder.mtp_cache());
}

void trim_default_cuda_mem_pool(int device_id) noexcept {
    cudaMemPool_t pool = nullptr;
    if (cudaDeviceGetDefaultMemPool(&pool, device_id) == cudaSuccess && pool != nullptr) {
        cudaMemPoolTrimTo(pool, 0);
    }
    (void)cudaDeviceGraphMemTrim(device_id);
}

bool evict_wide_decode_graphs_family(DecodeGraphFamily& fam, std::uint32_t max_keep_batch,
                                     DeviceContext& device, bool& synced) noexcept {
    bool evicted = false;
    for (DecodeGraphTopology& t : fam.topologies) {
        if ((!t.executable.ready() && t.last_use == 0) || t.batch_size <= max_keep_batch) { continue; }
        if (!synced) {
            try { device.synchronize(); } catch (...) {}
            synced = true;
        }
        schedule::invalidate_dflash_graphs_for_base_exec(&t.executable);
        schedule::invalidate_ordinary_graphs_for_base_exec(&t.executable);
        t.executable = DecodeGraphExecutable{};
        t.installed_profile.reset();
        t.last_use = 0;
        evicted    = true;
    }
    for (DecodeGraphProfile& p : fam.profiles) {
        if (p.batch_size > max_keep_batch && p.definition.ready()) {
            p.definition.reset();
            evicted = true;
        }
    }
    return evicted;
}

bool evict_wide_decode_graphs_flavors(DecodeGraphFlavors& f, std::uint32_t max_keep_batch,
                                      DeviceContext& device, bool& synced) noexcept {
    bool evicted = evict_wide_decode_graphs_family(f.rounds, max_keep_batch, device, synced);
    evicted |= evict_wide_decode_graphs_family(f.base_rounds, max_keep_batch, device, synced);
    return evicted;
}

} // namespace

std::size_t ProgramImplCore::device_raw_free_bytes() const noexcept {
    std::size_t free_bytes  = 0;
    std::size_t total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    return free_bytes;
}

void ProgramImplCore::evict_cold_decode_graphs(const DecodeGraphTopology* preserve,
                                               std::size_t target_avail_bytes,
                                               std::uint64_t min_idle_rounds) noexcept {
    bool synced = false;
    while (device_raw_free_bytes() < target_avail_bytes) {
        DecodeGraphTopology* victim = nullptr;
        const auto find_victim = [&](bool only_wide, bool cold_only) {
            const auto scan_family = [&](DecodeGraphFamily& fam) {
                for (DecodeGraphTopology& t : fam.topologies) {
                    if (&t == preserve || !t.executable.ready()) { continue; }
                    if (only_wide && t.batch_size <= 2) { continue; }
                    if (cold_only &&
                        t.last_use + std::max<std::uint64_t>(4ULL, min_idle_rounds) >=
                            graph_topology_use_seq_) {
                        continue;
                    }
                    if (victim == nullptr || t.last_use < victim->last_use) { victim = &t; }
                }
            };
            const auto scan_flavors = [&](DecodeGraphFlavors& f) {
                scan_family(f.rounds);
                scan_family(f.base_rounds);
            };
            scan_flavors(ordinary_graphs);
            scan_flavors(ordinary_chained_graphs);
            scan_flavors(mtp_graphs);
            scan_flavors(mtp_narrow_graphs);
            for (DecodeGraphFlavors& df : dflash_graphs) { scan_flavors(df); }
        };
        find_victim(/*only_wide=*/true, /*cold_only=*/min_idle_rounds > 0);
        if (victim == nullptr && min_idle_rounds == 0) {
            const bool protect_warm =
                preserve == nullptr && device_raw_free_bytes() >= (64ULL << 20);
            find_victim(/*only_wide=*/false, /*cold_only=*/protect_warm);
        }
        if (victim == nullptr) { break; }
        if (!synced) {
            try { device.synchronize(); } catch (...) {}
            synced = true;
        }
        schedule::invalidate_dflash_graphs_for_base_exec(&victim->executable);
        schedule::invalidate_ordinary_graphs_for_base_exec(&victim->executable);
        victim->executable = DecodeGraphExecutable{};
        victim->installed_profile.reset();
        victim->last_use = 0;
    }
}

bool ProgramImplCore::reclaim_wide_graphs_and_excess_pools(std::uint32_t max_keep_batch,
                                                           bool evict_prefill) noexcept {
    bool synced    = false;
    bool reclaimed = false;
    bool any_lane_active = false;
    for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
        const Lifecycle st = requests[lane].lifecycle;
        if (st == Lifecycle::Prefilling || st == Lifecycle::Active || st == Lifecycle::Pending) {
            any_lane_active = true;
            break;
        }
    }
    const bool idle_zero_pools =
        (max_keep_batch == 0U) ||
        (!any_lane_active && in_flight_.rows == 0 && !mixed_in_flight_.valid && evict_prefill);
    const std::uint32_t graph_keep_batch =
        (max_keep_batch == 0U) ? std::min<std::uint32_t>(1U, eager_decode_graph_batch_limit_)
                               : max_keep_batch;

    reclaimed |= evict_wide_decode_graphs_flavors(ordinary_graphs, graph_keep_batch, device, synced);
    reclaimed |= evict_wide_decode_graphs_flavors(ordinary_chained_graphs, graph_keep_batch,
                                                  device, synced);
    reclaimed |= evict_wide_decode_graphs_flavors(mtp_graphs, graph_keep_batch, device, synced);
    reclaimed |= evict_wide_decode_graphs_flavors(mtp_narrow_graphs, graph_keep_batch, device,
                                                  synced);
    const std::uint32_t b2_keep_window =
        (speculative_backend == SpeculativeBackend::DFlash && !family::dspark_drafter<Variant>(cfg) &&
         !pipeline_stage() && batch_capacity >= 2U && max_keep_batch > 0U)
            ? (adaptive_dflash ? adaptive_dflash->initial_incumbent_for_batch(2U) : draft_window)
            : 0U;
    for (std::size_t wi = 0; wi < dflash_graphs.size(); ++wi) {
        const std::uint32_t keep_w =
            (b2_keep_window > 0U && wi == static_cast<std::size_t>(b2_keep_window))
                ? std::max<std::uint32_t>(graph_keep_batch, 2U)
                : graph_keep_batch;
        reclaimed |= evict_wide_decode_graphs_flavors(dflash_graphs[wi], keep_w, device, synced);
    }
    lazy_warmed_batches_.erase(
        std::remove_if(lazy_warmed_batches_.begin(), lazy_warmed_batches_.end(),
                       [&](const LazyGraphWarmKey& k) {
                           if (b2_keep_window > 0U &&
                               static_cast<std::size_t>(b2_keep_window) < dflash_graphs.size() &&
                               k.batch_size <= 2U) {
                               const auto& keep_df = dflash_graphs[b2_keep_window];
                               if (k.family == &keep_df.rounds ||
                                   k.family == &keep_df.base_rounds) {
                                   return false;
                               }
                           }
                           return k.batch_size > graph_keep_batch;
                       }),
        lazy_warmed_batches_.end());
    if (schedule::has_wide_dflash_graphs(device.device, graph_keep_batch)) {
        if (!synced) {
            try { device.synchronize(); } catch (...) {}
            synced = true;
        }
        reclaimed |= schedule::evict_wide_dflash_graphs(device.device, graph_keep_batch);
    }
    if (evict_prefill && prefill_graphs && prefill_graphs->evict_under_pressure() != 0) {
        reclaimed = true;
    }
    if (release_empty_unretained_lane_slots()) { reclaimed = true; }
    if (in_flight_.rows == 0 && !mixed_in_flight_.valid) {
        const std::uint32_t clamped =
            idle_zero_pools ? 0U : std::min<std::uint32_t>(max_keep_batch, batch_capacity);
        if (gdn_replay_pool_ && gdn_replay_pool_->mapped_bytes() > 0) {
            bool shrunk_replay = false;
            for (std::uint32_t r = clamped; r < gdn_replay_pool_->slot_count(); ++r) {
                if (gdn_replay_pool_->has_slot(r)) {
                    gdn_replay_pool_->release(r);
                    shrunk_replay = true;
                }
            }
            if (shrunk_replay) {
                last_replay_rows_ = std::min(last_replay_rows_, clamped);
                reclaimed         = true;
            }
        }
        if (round_prefix_pool_ && round_prefix_pool_->mapped_bytes() > 0) {
            const std::size_t before_bytes = round_prefix_pool_->mapped_bytes();
            if (clamped == 0) {
                round_prefix_pool_->release_all();
                last_round_prefix_ranges_.clear();
                reclaimed = true;
            } else {
                const std::uint32_t spec_w =
                    speculative_backend == SpeculativeBackend::DFlash
                        ? (active_dflash_window > 0 ? active_dflash_window + 1U : draft_window + 1U)
                        : (draft_window + 1U);
                std::vector<ElasticPrefixRange> ranges = round_prefix_ranges_for(
                    io.ordinary ? clamped : 0U, io.mtp_decode ? clamped : 0U,
                    io.dflash_decode ? clamped : 0U, spec_w,
                    speculative_token_bitmask_in_prefix_ ? clamped : 0U, spec_w);
                const std::size_t target_bytes =
                    aligned_prefix_ranges_bytes(ranges, round_prefix_pool_->granule_bytes());
                if (target_bytes < before_bytes) {
                    round_prefix_pool_->shrink_to_ranges(ranges);
                    last_round_prefix_ranges_ = std::move(ranges);
                    reclaimed                 = true;
                }
            }
        }
        if (dflash) {
            const std::size_t commit_mapped = schedule::dflash_commit_mapped_bytes(&*dflash);
            if ((clamped == 0U && commit_mapped > 0ULL) ||
                (clamped <= 2U && commit_mapped > (32ULL << 20))) {
                schedule::release_dflash_commit_elastic_pool(&*dflash);
                reclaimed = true;
            }
        }
        if (clamped == 0U && workspace_prefix_pool_ && workspace_prefix_pool_->mapped_bytes() > 0) {
            bool any_vision = false;
            for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
                if (requests[lane].prefill &&
                    (requests[lane].prefill->vision || requests[lane].prefill->media_workspace)) {
                    any_vision = true;
                    break;
                }
            }
            if (!any_vision) {
                workspace_prefix_pool_->release_all();
                workspace_mapped_high_water_ = 0;
                reclaimed                    = true;
            }
        }
    }
    if (reclaimed) {
        try { flush_lane_slot_releases(); } catch (...) {}
        trim_default_cuda_mem_pool(device.device);
        ++elastic_release_epoch_;
    }
    return reclaimed;
}

void ProgramImplCore::reclaim_graph_memory_under_pressure() noexcept {
    try { device.synchronize(); } catch (...) {}
    std::uint32_t active_lanes = 0U;
    for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
        const Lifecycle st = requests[lane].lifecycle;
        if (st == Lifecycle::Prefilling || st == Lifecycle::Active || st == Lifecycle::Pending) {
            ++active_lanes;
        }
    }
    const std::uint32_t keep_batch =
        std::max<std::uint32_t>(eager_decode_graph_batch_limit_, active_lanes);
    (void)reclaim_wide_graphs_and_excess_pools(keep_batch);
    release_prefill_scratch_if_idle();
    reclaim_kv_reserves_for(*decoder);
    const std::size_t target_headroom = std::max<std::size_t>(
        required_admission_headroom_bytes(std::max<std::uint32_t>(1U, count_held_slot_lanes()),
                                          /*include_round_buffers=*/false),
        kDefaultElasticKvHeadroomBytes + (std::size_t{256} << 20));
    if (shared_prefix_storage) {
        shared_prefix_storage->trim_free();
        while (!shared_prefixes.empty() && device_budget_free_bytes(device.device) < target_headroom) {
            if (!drop_oldest_shared_prefix()) { break; }
            shared_prefix_storage->trim_free();
        }
        if (shared_prefixes.empty()) { shared_prefix_storage.reset(); }
    }
    schedule::evict_dflash_graphs_under_pressure(device.device, target_headroom);
    evict_cold_decode_graphs(nullptr, target_headroom);
    if (in_flight_.rows == 0 && !mixed_in_flight_.valid) {
        release_transient_elastic_pools_if_idle(/*release_empty_lanes=*/true);
        try { flush_lane_slot_releases(); } catch (...) {}
    }
    trim_default_cuda_mem_pool(device.device);
}

void ProgramImplCore::reclaim_light_headroom_for_admission() noexcept {
    (void)release_empty_unretained_lane_slots();
    release_prefill_scratch_if_idle();
    reclaim_kv_reserves_for(*decoder);
    try { flush_lane_slot_releases(); } catch (...) {}
    const std::uint32_t target_rows =
        std::min<std::uint32_t>(count_held_slot_lanes() + 1U, batch_capacity);
    const std::size_t target_headroom =
        required_admission_headroom_bytes(target_rows, /*include_round_buffers=*/true);
    // Under high-concurrency admission pressure (e.g. Qwen4 C=64), reclaim optional 42 MiB/slot
    // rewrite checkpoints before starving active decode lanes: first retained idle checkpoints,
    // then pure-decode Active lanes whose checkpoint capture already completed.
    if (device_raw_free_bytes() < target_headroom) {
        bool released_any_ckpt = false;
        while (device_raw_free_bytes() < target_headroom) {
            SequenceState* victim = nullptr;
            for (auto& candidate : sequences) {
                if (!candidate.retained || !decoder->has_checkpoint(candidate.lane)) { continue; }
                if (!victim || checkpoint_last_use[candidate.lane] < checkpoint_last_use[victim->lane]) {
                    victim = &candidate;
                }
            }
            if (!victim) { break; }
            if (host_tier_state && host_tier_state->pool) {
                try {
                    poll_host_copies();
                    drain_host_losses();
                    bool has_ckpt_snapshot = false;
                    if (lane_has_current_snapshot(victim->lane)) {
                        const auto image  = host_tier_state->lane_snapshot[victim->lane].lock();
                        has_ckpt_snapshot = image && image->tier && image->tier->has_checkpoint;
                    }
                    if (!has_ckpt_snapshot) {
                        (void)snapshot_lane(victim->lane, HostTier::kCopySpill);
                    }
                    fence_lane_copies(victim->lane);
                } catch (...) {}
            }
            decoder->release_checkpoint(victim->lane);
            victim->rewrite_checkpoint = {};
            ++checkpoint_revisions[victim->lane];
            released_any_ckpt = true;
            try { decoder->flush_checkpoint_releases(); } catch (...) {}
        }
        while (device_raw_free_bytes() < target_headroom) {
            SequenceState* victim = nullptr;
            for (auto& candidate : sequences) {
                if (requests[candidate.lane].lifecycle != Lifecycle::Active ||
                    !candidate.rewrite_checkpoint.valid ||
                    !decoder->has_checkpoint(candidate.lane)) {
                    continue;
                }
                if (!victim || checkpoint_last_use[candidate.lane] < checkpoint_last_use[victim->lane]) {
                    victim = &candidate;
                }
            }
            if (!victim) { break; }
            if (host_tier_state && host_tier_state->pool) {
                try { fence_lane_copies(victim->lane); } catch (...) {}
            }
            decoder->release_checkpoint(victim->lane);
            victim->rewrite_checkpoint = {};
            ++checkpoint_revisions[victim->lane];
            released_any_ckpt = true;
            try { decoder->flush_checkpoint_releases(); } catch (...) {}
        }
        if (released_any_ckpt) {
            try { flush_lane_slot_releases(); } catch (...) {}
        }
    }
    if (device_raw_free_bytes() < target_headroom) {
        // Evict only truly stale wide graphs (>= 32 rounds idle) without thrashing active decode graphs.
        evict_cold_decode_graphs(nullptr, target_headroom, /*min_idle_rounds=*/32ULL);
    }
    trim_default_cuda_mem_pool(device.device);
}

DecodeGraphExecutable* ProgramImplCore::install_decode_graph(DecodeGraphFamily& family,
                                                             DecodeGraphProfile& profile,
                                                             const char* label) {
    DecodeGraphTopology& topology   = select_graph_topology(family, profile.topology_class, label);
    if (profile.batch_size > eager_decode_graph_batch_limit_) {
        proactive_wide_trim_done_ = false;
    }
    const std::size_t profile_index = static_cast<std::size_t>(&profile - family.profiles.data());
    topology.last_use               = ++graph_topology_use_seq_;
    if (topology.installed_profile == profile_index && topology.executable.ready()) {
        return &topology.executable;
    }
    const bool update_in_place = update_graph_in_place_enabled();
    const bool had_ready       = topology.executable.ready();
    const bool elastic_mode    = has_any_elastic_slot_pool() ||
                                 decoder->text_kv.pool().elastic_region() != nullptr;
    const std::size_t kLazyDecodeGraphSoftFloorBytes =
        (profile.batch_size <= 2 ? 128ULL : 256ULL) << 20;
    const std::size_t kLazyDecodeGraphHardFloorBytes =
        (profile.batch_size <= 2 ? 64ULL : 192ULL) << 20;
    if (!had_ready && elastic_mode) {
        if (device_raw_free_bytes() < kLazyDecodeGraphSoftFloorBytes) {
            try { device.synchronize(); } catch (...) {}
            evict_cold_decode_graphs(&topology, kLazyDecodeGraphSoftFloorBytes);
            schedule::evict_dflash_graphs_under_pressure(device.device, kLazyDecodeGraphSoftFloorBytes);
        }
        if (device_raw_free_bytes() < kLazyDecodeGraphHardFloorBytes) {
            topology.installed_profile.reset();
            topology.last_use = 0;
            return nullptr;
        }
    }
    const auto apply_profile = [&] {
        if (update_in_place && topology.executable.ready()) {
            if (topology.executable.update(profile.definition)) {
                topology.executable.upload(device.stream);
            }
        } else {
            if (topology.executable.ready()) {
                device.synchronize();
                schedule::invalidate_dflash_graphs_for_base_exec(&topology.executable);
                schedule::invalidate_ordinary_graphs_for_base_exec(&topology.executable);
            }
            topology.executable.instantiate(profile.definition);
            topology.executable.upload(device.stream);
        }
        topology.installed_profile = profile_index;
    };
    try {
        apply_profile();
        return &topology.executable;
    } catch (const std::exception&) {
        (void)cudaGetLastError();
        if (!elastic_mode) { throw; }
        try {
            device.synchronize();
            schedule::invalidate_dflash_graphs_for_base_exec(&topology.executable);
            schedule::invalidate_ordinary_graphs_for_base_exec(&topology.executable);
            topology.executable = DecodeGraphExecutable{};
            topology.installed_profile.reset();
            evict_cold_decode_graphs(&topology, 256ULL << 20);
            schedule::evict_dflash_graphs_under_pressure(device.device, 256ULL << 20);
            if (device_raw_free_bytes() >= kLazyDecodeGraphHardFloorBytes) {
                topology.executable.instantiate(profile.definition);
                topology.executable.upload(device.stream);
                topology.installed_profile = profile_index;
                return &topology.executable;
            }
        } catch (const std::exception&) {
            (void)cudaGetLastError();
        }
        topology.executable = DecodeGraphExecutable{};
        topology.installed_profile.reset();
        topology.last_use = 0;
        return nullptr;
    }
}

bool ProgramImplCore::lazy_batch_warmed(const DecodeGraphFamily& family,
                                        std::uint32_t batch_size) const noexcept {
    return std::find(lazy_warmed_batches_.begin(), lazy_warmed_batches_.end(),
                     LazyGraphWarmKey{&family, batch_size}) != lazy_warmed_batches_.end();
}

void ProgramImplCore::mark_lazy_batch_warmed(const DecodeGraphFamily& family,
                                             std::uint32_t batch_size) {
    if (!lazy_batch_warmed(family, batch_size)) {
        lazy_warmed_batches_.push_back(LazyGraphWarmKey{&family, batch_size});
    }
}

template <class CaptureFn>
DecodeGraphExecutable*
ProgramImplCore::prepare_decode_graph_for_round(DecodeGraphFamily& family,
                                                DecodeGraphProfile& profile, const char* label,
                                                bool can_lazy_capture, CaptureFn&& capture_fn) {
    if (profile.definition.ready()) {
        return install_decode_graph(family, profile, label);
    }
    if (!lazy_batch_warmed(family, profile.batch_size)) {
        mark_lazy_batch_warmed(family, profile.batch_size);
        return nullptr;
    }
    if (!can_lazy_capture) { return nullptr; }
    constexpr std::size_t kLazyDecodeGraphHardFloorBytes = 192ULL << 20;
    if (device_raw_free_bytes() < kLazyDecodeGraphHardFloorBytes) {
        try { device.synchronize(); } catch (...) {}
        evict_cold_decode_graphs(nullptr, kLazyDecodeGraphHardFloorBytes);
        schedule::evict_dflash_graphs_under_pressure(device.device,
                                                     kLazyDecodeGraphHardFloorBytes);
        if (device_raw_free_bytes() < kLazyDecodeGraphHardFloorBytes) { return nullptr; }
    }
    try {
        device.synchronize();
        capture_fn();
    } catch (const std::exception& e) {
        (void)cudaGetLastError();
        std::fprintf(stderr, "decode-graph: lazy capture failed for %s b=%u: %s\n", label,
                     profile.batch_size, e.what());
        profile.definition.reset();
        return nullptr;
    }
    DecodeGraphExecutable* exec = install_decode_graph(family, profile, label);
    if (exec == nullptr) {
        std::fprintf(stderr, "decode-graph: lazy instantiate failed for %s b=%u\n", label,
                     profile.batch_size);
        profile.definition.reset();
        return nullptr;
    }
    if (std::getenv("LUMENFOLD_GRAPH_LOG") != nullptr) {
        std::fprintf(stderr, "decode-graph: lazy captured %s b=%u [%u..%u]\n", label,
                     profile.batch_size, profile.min_execution_frontier,
                     profile.max_execution_frontier);
    }
    return exec;
}

bool ProgramImplCore::evict_oldest_retained_lane() noexcept {
    std::optional<std::uint32_t> best_lane;
    bool best_holds_state         = false;
    std::int32_t best_priority    = 0;
    std::int64_t best_last_active = 0;
    double best_value             = 0.0;
    std::int64_t max_active       = 0;
    for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
        if (has_evictable_retained_lane(lane)) {
            max_active = std::max(max_active, sequences[lane].last_active_ms);
        }
    }
    for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
        if (!has_evictable_retained_lane(lane)) { continue; }
        const Lifecycle st = requests[lane].lifecycle;
        if (st == Lifecycle::Active || st == Lifecycle::Prefilling || st == Lifecycle::Pending) {
            continue;
        }
        const bool holds_state = decoder->has_lane_state(
            LinearStateSlots::current_state_slot(lane, max_concurrency));
        const std::int32_t prio = sequences[lane].session_priority;
        const std::int64_t ts   = sequences[lane].last_active_ms;
        // Weight retained lanes by recompute cost (frontier length) over staleness so long
        // reusable contexts resist eviction against short one-shot prompts at similar recency.
        const double recompute_cost =
            std::max(1.0, std::log2(2.0 + static_cast<double>(sequences[lane].execution_frontier)));
        const double age_ms = std::max(1.0, static_cast<double>(max_active - ts + 1));
        const double value  = recompute_cost / age_ms;
        if (!best_lane ||
            (holds_state != best_holds_state
                 ? holds_state
                 : (prio != best_priority
                        ? prio < best_priority
                        : (std::fabs(value - best_value) > 1e-12 ? value < best_value
                                                                 : ts < best_last_active)))) {
            best_lane        = lane;
            best_holds_state = holds_state;
            best_priority    = prio;
            best_last_active = ts;
            best_value       = value;
        }
    }
    if (!best_lane) { return false; }
    try { archive_sequence(sequences[*best_lane]); } catch (...) {}
    evict_retained_lane(*best_lane);
    return true;
}

bool ProgramImplCore::has_any_elastic_slot_pool() const noexcept {
    return decoder->has_elastic_state() || gdn_pending_pool_ != nullptr ||
           dflash_slot_pool_ != nullptr || sampling_pool_ != nullptr ||
           slot_prefix_pool_ != nullptr;
}

bool ProgramImplCore::has_slot_resources(std::uint32_t lane) const noexcept {
    const std::uint32_t state_slot = LinearStateSlots::current_state_slot(lane, max_concurrency);
    return decoder->has_lane_state(state_slot) &&
           (!gdn_pending_pool_ || gdn_pending_pool_->has_slot(lane)) &&
           (!dflash_slot_pool_ || dflash_slot_pool_->has_slot(lane)) &&
           (!sampling_pool_ || sampling_pool_->has_slot(lane)) &&
           (!slot_prefix_pool_ ||
            (lane < slot_prefix_lane_held_.size() && slot_prefix_lane_held_[lane] != 0));
}

std::uint32_t ProgramImplCore::count_held_slot_lanes() const noexcept {
    std::uint32_t count = 0;
    for (std::uint32_t l = 0; l < max_concurrency; ++l) {
        if (has_slot_resources(l)) { ++count; }
    }
    return count;
}

std::size_t ProgramImplCore::unmapped_replay_bytes_for(std::uint32_t target_rows) const noexcept {
    if (!gdn_replay_pool_ || target_rows == 0) { return 0; }
    const std::uint32_t cap = std::min<std::uint32_t>(target_rows, gdn_replay_pool_->slot_count());
    std::size_t unmapped    = 0;
    for (std::uint32_t r = 0; r < cap; ++r) {
        if (!gdn_replay_pool_->has_slot(r)) { unmapped += gdn_replay_pool_->slot_bytes(); }
    }
    return unmapped;
}

std::size_t
ProgramImplCore::unmapped_round_prefix_bytes_for(std::uint32_t target_rows) const noexcept {
    if (!round_prefix_pool_ || target_rows == 0 || batch_capacity == 0) { return 0; }
    const std::uint32_t clamped = std::min<std::uint32_t>(target_rows, batch_capacity);
    const std::uint32_t spec_w =
        speculative_backend == SpeculativeBackend::DFlash
            ? (active_dflash_window > 0 ? active_dflash_window + 1U : draft_window + 1U)
            : (draft_window + 1U);
    const std::vector<ElasticPrefixRange> ranges = round_prefix_ranges_for(
        io.ordinary ? clamped : 0U, io.mtp_decode ? clamped : 0U, io.dflash_decode ? clamped : 0U,
        spec_w, speculative_token_bitmask_in_prefix_ ? clamped : 0U, spec_w);
    const std::size_t needed = aligned_prefix_ranges_bytes(ranges, round_prefix_pool_->granule_bytes());
    const std::size_t mapped = round_prefix_pool_->mapped_bytes();
    return needed > mapped ? (needed - mapped) : 0ULL;
}

std::size_t ProgramImplCore::required_admission_headroom_bytes(
    std::uint32_t target_rows, bool include_round_buffers) const noexcept {
    const std::size_t work_cap = workspace_storage.capacity();
    const std::size_t mapped_work =
        workspace_prefix_pool_
            ? std::max(workspace_mapped_high_water_, workspace_prefix_pool_->mapped_bytes())
            : work_cap;
    const std::size_t unmapped_work = work_cap > mapped_work ? (work_cap - mapped_work) : 0ULL;
    const std::size_t replay_need =
        include_round_buffers ? unmapped_replay_bytes_for(target_rows) : 0ULL;
    const std::size_t round_need =
        include_round_buffers ? unmapped_round_prefix_bytes_for(target_rows) : 0ULL;
    const std::size_t fence = std::max(slot_headroom_bytes_, default_state_headroom_bytes());
    const std::size_t cushion = 192ULL << 20;
    return fence + unmapped_work + replay_need + round_need + cushion;
}

bool ProgramImplCore::can_acquire_slot_resources(std::uint32_t lane) const noexcept {
    if (!has_slot_resources(lane) &&
        (workspace_prefix_pool_ || gdn_replay_pool_ || round_prefix_pool_)) {
        const std::uint32_t held_slots  = count_held_slot_lanes();
        const std::uint32_t target_rows = std::min<std::uint32_t>(held_slots + 1U, batch_capacity);
        const std::size_t required =
            required_admission_headroom_bytes(target_rows, /*include_round_buffers=*/true);
        const auto current_free = [&]() noexcept {
            std::size_t free_bytes  = 0;
            std::size_t total_bytes = 0;
            if (!budgeted_mem_get_info(free_bytes, total_bytes)) { return std::size_t{0}; }
            return free_bytes;
        };
        if (current_free() < required) {
            if (held_slots == 0 || last_admission_reclaim_epoch_ != elastic_release_epoch_) {
                last_admission_reclaim_epoch_ = elastic_release_epoch_;
                if (held_slots == 0) {
                    const_cast<ProgramImplCore*>(this)->reclaim_graph_memory_under_pressure();
                } else {
                    const_cast<ProgramImplCore*>(this)->reclaim_light_headroom_for_admission();
                }
            }
            if (current_free() < required) { return false; }
        }
    }
    const std::uint32_t state_slot = LinearStateSlots::current_state_slot(lane, max_concurrency);
    if (!decoder->can_acquire_lane_state(state_slot)) { return false; }
    if (gdn_pending_pool_ && !gdn_pending_pool_->can_acquire(lane)) { return false; }
    if (dflash_slot_pool_ && !dflash_slot_pool_->can_acquire(lane)) { return false; }
    if (sampling_pool_ && !sampling_pool_->can_acquire(lane)) { return false; }
    if (slot_prefix_pool_) {
        if (lane >= slot_prefix_lane_held_.size()) { return false; }
        if (slot_prefix_lane_held_[lane] == 0) {
            std::vector<std::uint32_t> need;
            for (const std::uint32_t g : slot_prefix_lane_granules_[lane]) {
                if (slot_prefix_granule_refs_[g] == 0) { need.push_back(g); }
            }
            if (!slot_prefix_pool_->can_ensure_granules(need)) { return false; }
        }
    }
    return true;
}

bool ProgramImplCore::try_acquire_slot_prefix_lane(std::uint32_t lane) {
    if (!slot_prefix_pool_ || lane >= slot_prefix_lane_held_.size()) { return true; }
    if (slot_prefix_lane_held_[lane] != 0) { return true; }
    std::vector<std::uint32_t> need;
    for (const std::uint32_t g : slot_prefix_lane_granules_[lane]) {
        if (slot_prefix_granule_refs_[g] == 0) { need.push_back(g); }
    }
    if (!slot_prefix_pool_->try_ensure_granules(need)) { return false; }
    for (const std::uint32_t g : slot_prefix_lane_granules_[lane]) {
        ++slot_prefix_granule_refs_[g];
    }
    slot_prefix_lane_held_[lane] = 1;
    return true;
}

void ProgramImplCore::release_slot_prefix_lane(std::uint32_t lane) noexcept {
    if (!slot_prefix_pool_ || lane >= slot_prefix_lane_held_.size() ||
        slot_prefix_lane_held_[lane] == 0) {
        return;
    }
    slot_prefix_lane_held_[lane] = 0;
    std::vector<std::uint32_t> drop;
    for (const std::uint32_t g : slot_prefix_lane_granules_[lane]) {
        if (slot_prefix_granule_refs_[g] > 0 && --slot_prefix_granule_refs_[g] == 0) {
            drop.push_back(g);
        }
    }
    slot_prefix_pool_->release_granules(drop);
}

bool ProgramImplCore::try_acquire_slot_resources(std::uint32_t slot) {
    const bool dec_was     = decoder->has_lane_state(slot);
    const bool pending_was = slot < max_concurrency && gdn_pending_pool_
                                 ? gdn_pending_pool_->has_slot(slot)
                                 : true;
    const bool dflash_was = slot < max_concurrency && dflash_slot_pool_
                                ? dflash_slot_pool_->has_slot(slot)
                                : true;
    const bool sampling_was = slot < max_concurrency && sampling_pool_
                                  ? sampling_pool_->has_slot(slot)
                                  : true;
    const bool prefix_was =
        slot < max_concurrency && slot_prefix_pool_
            ? (slot < slot_prefix_lane_held_.size() && slot_prefix_lane_held_[slot] != 0)
            : true;
    if (dec_was && pending_was && dflash_was && sampling_was && prefix_was) { return true; }
    if (slot < max_concurrency &&
        (workspace_prefix_pool_ || gdn_replay_pool_ || round_prefix_pool_)) {
        const std::uint32_t held_slots  = count_held_slot_lanes();
        const std::uint32_t target_rows = std::min<std::uint32_t>(held_slots + 1U, batch_capacity);
        const std::size_t required =
            required_admission_headroom_bytes(target_rows, /*include_round_buffers=*/true);
        std::size_t free_bytes  = 0;
        std::size_t total_bytes = 0;
        if (!budgeted_mem_get_info(free_bytes, total_bytes) || free_bytes < required) {
            return false;
        }
    }
    const auto rollback = [&]() noexcept {
        if (slot < max_concurrency) {
            if (!prefix_was) { release_slot_prefix_lane(slot); }
            if (sampling_pool_ && !sampling_was) { sampling_pool_->release(slot); }
            if (dflash_slot_pool_ && !dflash_was) { dflash_slot_pool_->release(slot); }
            if (gdn_pending_pool_ && !pending_was) { gdn_pending_pool_->release(slot); }
        }
        if (!dec_was) { decoder->release_lane_state(slot); }
    };
    if (!decoder->try_acquire_lane_state(slot)) { return false; }
    try {
        if (slot < max_concurrency) {
            if (gdn_pending_pool_ && !gdn_pending_pool_->try_acquire(slot)) {
                rollback();
                return false;
            }
            if (dflash_slot_pool_ && !dflash_slot_pool_->try_acquire(slot)) {
                rollback();
                return false;
            }
            if (sampling_pool_ && !sampling_pool_->try_acquire(slot)) {
                rollback();
                return false;
            }
            if (slot_prefix_pool_ && !try_acquire_slot_prefix_lane(slot)) {
                rollback();
                return false;
            }
            if (!sampling_was && sampling_pool_) {
                Tensor counts = token_counts.slice(1, static_cast<std::int32_t>(slot), 1);
                CUDA_CHECK(cudaMemsetAsync(counts.data, 0, counts.bytes(), device.stream));
            }
            if (!dflash_was && dflash_slot_pool_ && dflash) {
                for (std::uint32_t layer = 0; layer < dflash->local.layer_count(); ++layer) {
                    const CyclicKVCacheLayerView view = dflash->local.layer_view(layer);
                    const Tensor k = view.k.slice(3, static_cast<std::int32_t>(slot), 1);
                    const Tensor v = view.v.slice(3, static_cast<std::int32_t>(slot), 1);
                    CUDA_CHECK(cudaMemsetAsync(k.data, 0, k.bytes(), device.stream));
                    CUDA_CHECK(cudaMemsetAsync(v.data, 0, v.bytes(), device.stream));
                }
            }
            if (!prefix_was && slot_prefix_pool_) {
                Tensor cfg_slot = sampling_config.slice(1, static_cast<std::int32_t>(slot), 1);
                CUDA_CHECK(cudaMemsetAsync(cfg_slot.data, 0, cfg_slot.bytes(), device.stream));
                if (dflash) {
                    Tensor pending =
                        dflash->pending_features.slice(2, static_cast<std::int32_t>(slot), 1);
                    CUDA_CHECK(cudaMemsetAsync(pending.data, 0, pending.bytes(), device.stream));
                    if (dflash->dspark_f_rnn.data != nullptr) {
                        Tensor frnn =
                            dflash->dspark_f_rnn.slice(1, static_cast<std::int32_t>(slot), 1);
                        CUDA_CHECK(cudaMemsetAsync(frnn.data, 0, frnn.bytes(), device.stream));
                    }
                }
            }
        }
    } catch (...) {
        rollback();
        throw;
    }
    return true;
}

void ProgramImplCore::release_lane_slot_resources(std::uint32_t slot) noexcept {
    decoder->release_lane_state(slot);
    if (slot < max_concurrency) {
        if (gdn_pending_pool_) { gdn_pending_pool_->release(slot); }
        if (dflash_slot_pool_) { dflash_slot_pool_->release(slot); }
        if (sampling_pool_) { sampling_pool_->release(slot); }
        release_slot_prefix_lane(slot);
    }
    ++elastic_release_epoch_;
}

void ProgramImplCore::flush_lane_slot_releases() {
    decoder->flush_state_releases();
    if (gdn_pending_pool_) { gdn_pending_pool_->flush_releases(); }
    if (gdn_replay_pool_) { gdn_replay_pool_->flush_releases(); }
    if (dflash_slot_pool_) { dflash_slot_pool_->flush_releases(); }
    if (sampling_pool_) { sampling_pool_->flush_releases(); }
    if (slot_prefix_pool_) { slot_prefix_pool_->flush_releases(); }
    if (round_prefix_pool_) { round_prefix_pool_->flush_releases(); }
    if (workspace_prefix_pool_) { workspace_prefix_pool_->flush_releases(); }
    if (dflash) { schedule::flush_dflash_commit_elastic_pool(&*dflash); }
    decoder->flush_checkpoint_releases();
}

std::vector<ElasticPrefixRange> ProgramImplCore::round_prefix_ranges_for(
    std::uint32_t ordinary_batch, std::uint32_t mtp_batch, std::uint32_t dflash_batch,
    std::uint32_t dflash_width, std::uint32_t spec_bitmask_batch,
    std::uint32_t spec_bitmask_width) const {
    std::vector<ElasticPrefixRange> ranges;
    if (!round_prefix_pool_) { return ranges; }
    const auto add_slice = [&](const TensorRegion& reg, std::size_t active_units,
                               std::size_t total_units) {
        if (active_units == 0 || reg.region.bytes == 0 || total_units == 0) { return; }
        const std::size_t clamped = std::min(active_units, total_units);
        const std::size_t unit_bytes = reg.region.bytes / total_units;
        ranges.push_back(ElasticPrefixRange{reg.region.offset, unit_bytes * clamped});
    };
    const std::size_t batch_cap = round_state_layout_.spec.batch_capacity;
    const std::size_t spec_cols = static_cast<std::size_t>(round_state_layout_.spec.draft_window) + 1U;
    if (round_state_layout_.ordinary && ordinary_batch > 0) {
        add_slice(round_state_layout_.ordinary->logits, ordinary_batch, batch_cap);
        add_slice(round_state_layout_.ordinary->hidden, ordinary_batch, batch_cap);
    }
    if (round_state_layout_.mtp_decode && mtp_batch > 0) {
        add_slice(round_state_layout_.mtp_decode->target_logits, mtp_batch, batch_cap);
        add_slice(round_state_layout_.mtp_decode->target_hidden, mtp_batch, batch_cap);
        add_slice(round_state_layout_.mtp_decode->proposal_logits, mtp_batch, batch_cap);
        add_slice(round_state_layout_.mtp_decode->alignment_hidden, mtp_batch, batch_cap);
    }
    if (round_state_layout_.dflash_decode && dflash_batch > 0 && dflash_width > 0) {
        const std::size_t clamped_b = std::min<std::size_t>(dflash_batch, batch_cap);
        const std::size_t clamped_w = std::min<std::size_t>(dflash_width, spec_cols);
        add_slice(round_state_layout_.dflash_decode->target_logits, clamped_b * clamped_w,
                  batch_cap * spec_cols);
        add_slice(round_state_layout_.dflash_decode->target_hidden, clamped_b * clamped_w,
                  batch_cap * spec_cols);
    }
    if (speculative_token_bitmask_in_prefix_ && speculative_token_bitmask_region_ &&
        spec_bitmask_batch > 0 && spec_bitmask_width > 0) {
        const std::size_t clamped_b = std::min<std::size_t>(spec_bitmask_batch, batch_cap);
        const std::size_t clamped_w = std::min<std::size_t>(spec_bitmask_width, spec_cols);
        add_slice(*speculative_token_bitmask_region_, clamped_b * clamped_w, batch_cap * spec_cols);
    }
    return ranges;
}

bool ProgramImplCore::ensure_round_prefix_ranges(
    std::uint32_t ordinary_batch, std::uint32_t mtp_batch, std::uint32_t dflash_batch,
    std::uint32_t dflash_width, std::uint32_t spec_bitmask_batch,
    std::uint32_t spec_bitmask_width, bool shrink_excess) {
    if (!round_prefix_pool_) { return true; }
    std::vector<ElasticPrefixRange> ranges =
        round_prefix_ranges_for(ordinary_batch, mtp_batch, dflash_batch, dflash_width,
                                spec_bitmask_batch, spec_bitmask_width);
    if (!round_prefix_pool_->try_ensure_ranges(ranges)) {
        try { flush_lane_slot_releases(); } catch (...) {}
        if (!round_prefix_pool_->try_ensure_ranges(ranges)) {
            reclaim_graph_memory_under_pressure();
            try { flush_lane_slot_releases(); } catch (...) {}
            if (!round_prefix_pool_->try_ensure_ranges(ranges)) { return false; }
        }
    }
    if (shrink_excess) { round_prefix_pool_->shrink_to_ranges(ranges); }
    if (ordinary_batch > eager_decode_graph_batch_limit_ ||
        mtp_batch > eager_decode_graph_batch_limit_ ||
        dflash_batch > eager_decode_graph_batch_limit_) {
        proactive_wide_trim_done_ = false;
    }
    last_round_prefix_ranges_ = std::move(ranges);
    return true;
}

bool ProgramImplCore::ensure_replay_rows(std::uint32_t rows, bool shrink_excess) {
    if (!gdn_replay_pool_) { return true; }
    const std::uint32_t cap          = gdn_replay_pool_->slot_count();
    const std::uint32_t target_rows  = std::min(rows, cap);
    std::uint32_t acquired_end       = 0;
    for (std::uint32_t r = 0; r < target_rows; ++r) {
        if (gdn_replay_pool_->has_slot(r)) {
            acquired_end = r + 1U;
            continue;
        }
        bool ok = gdn_replay_pool_->try_acquire(r);
        if (!ok) {
            try { flush_lane_slot_releases(); } catch (...) {}
            ok = gdn_replay_pool_->try_acquire(r);
        }
        if (!ok) {
            reclaim_graph_memory_under_pressure();
            try { flush_lane_slot_releases(); } catch (...) {}
            ok = gdn_replay_pool_->try_acquire(r);
        }
        if (!ok) { return false; }
        acquired_end = r + 1U;
    }
    if (shrink_excess) {
        for (std::uint32_t r = acquired_end; r < cap; ++r) { gdn_replay_pool_->release(r); }
        last_replay_rows_ = acquired_end;
    } else {
        last_replay_rows_ = std::max(last_replay_rows_, acquired_end);
    }
    return true;
}

bool ProgramImplCore::release_empty_unretained_lane_slots() noexcept {
    if (!has_any_elastic_slot_pool()) { return false; }
    bool released_any = false;
    for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
        if (requests[lane].lifecycle != Lifecycle::Empty || has_retained_lane(lane) ||
            sequences[lane].kv) {
            continue;
        }
        const std::uint32_t state_slot =
            LinearStateSlots::current_state_slot(lane, max_concurrency);
        const bool held =
            decoder->has_lane_state(state_slot) ||
            (gdn_pending_pool_ && gdn_pending_pool_->has_slot(lane)) ||
            (dflash_slot_pool_ && dflash_slot_pool_->has_slot(lane)) ||
            (sampling_pool_ && sampling_pool_->has_slot(lane)) ||
            (slot_prefix_pool_ && lane < slot_prefix_lane_held_.size() &&
             slot_prefix_lane_held_[lane] != 0);
        if (held) {
            release_lane_slot_resources(state_slot);
            released_any = true;
        }
    }
    return released_any;
}

void ProgramImplCore::release_transient_elastic_pools_if_idle(bool release_empty_lanes) noexcept {
    if (in_flight_.rows != 0 || mixed_in_flight_.valid) { return; }
    for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
        const Lifecycle state = requests[lane].lifecycle;
        if (state == Lifecycle::Prefilling || state == Lifecycle::Active ||
            state == Lifecycle::Pending) {
            return;
        }
    }
    bool released_any = false;
    if (release_empty_lanes) {
        if (release_empty_unretained_lane_slots()) { released_any = true; }
        const std::uint32_t scratch =
            LinearStateSlots::prefill_scratch_state_slot(max_concurrency);
        if (decoder->has_elastic_state() && decoder->has_lane_state(scratch)) {
            release_prefill_scratch_if_idle();
            released_any = true;
        }
    }
    if (gdn_replay_pool_) {
        if (gdn_replay_pool_->mapped_bytes() > 0) { released_any = true; }
        for (std::uint32_t r = 0; r < gdn_replay_pool_->slot_count(); ++r) {
            gdn_replay_pool_->release(r);
        }
        last_replay_rows_ = 0;
    }
    if (round_prefix_pool_) {
        if (round_prefix_pool_->mapped_bytes() > 0) { released_any = true; }
        round_prefix_pool_->release_all();
        last_round_prefix_ranges_.clear();
    }
    if (workspace_prefix_pool_) {
        if (workspace_prefix_pool_->mapped_bytes() > 0) { released_any = true; }
        workspace_prefix_pool_->release_all();
        workspace_mapped_high_water_ = 0;
    }
    if (dflash) {
        if (schedule::dflash_commit_mapped_bytes(&*dflash) > 0) { released_any = true; }
        schedule::release_dflash_commit_elastic_pool(&*dflash);
    }
    if (released_any) {
        try { flush_lane_slot_releases(); } catch (...) {}
        trim_default_cuda_mem_pool(device.device);
#if defined(__linux__)
        if (release_empty_lanes) { malloc_trim(0); }
#endif
        ++elastic_release_epoch_;
    }
}

void ProgramImplCore::reclaim_idle_transient_vram() noexcept {
    if (in_flight_.rows != 0 || mixed_in_flight_.valid) { return; }
    for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
        const Lifecycle state = requests[lane].lifecycle;
        if (state == Lifecycle::Prefilling || state == Lifecycle::Active ||
            state == Lifecycle::Pending) {
            return;
        }
    }
    try { device.synchronize(); } catch (...) {}
    flush_deferred_anonymous_lanes(/*wait_for_copies=*/true);
    release_transient_elastic_pools_if_idle(/*release_empty_lanes=*/true);
    if (shared_prefix_storage) {
        shared_prefix_storage->trim_free();
        if (shared_prefixes.empty()) { shared_prefix_storage.reset(); }
    }
    if (decoder->text_kv.pool().occupancy().pages_in_use == 0) {
        reclaim_kv_reserves_for(*decoder);
    }
    (void)reclaim_wide_graphs_and_excess_pools(
        std::min<std::uint32_t>(1U, eager_decode_graph_batch_limit_), /*evict_prefill=*/true);
    try { flush_lane_slot_releases(); } catch (...) {}
    try { device.synchronize(); } catch (...) {}
    trim_default_cuda_mem_pool(device.device);
}

bool ProgramImplCore::acquire_lane_state_with_reclaim(std::uint32_t slot) {
    if (!has_any_elastic_slot_pool()) { return true; }
    if (try_acquire_slot_resources(slot)) { return true; }
    flush_deferred_anonymous_lanes(/*wait_for_copies=*/false);
    if (try_acquire_slot_resources(slot)) { return true; }
    if (release_empty_unretained_lane_slots()) {
        try { flush_lane_slot_releases(); } catch (...) {}
        if (try_acquire_slot_resources(slot)) { return true; }
    } else {
        try { flush_lane_slot_releases(); } catch (...) {}
        if (try_acquire_slot_resources(slot)) { return true; }
    }
    reclaim_graph_memory_under_pressure();
    if (try_acquire_slot_resources(slot)) { return true; }
    while (evict_oldest_retained_lane()) {
        try { flush_lane_slot_releases(); } catch (...) {}
        if (try_acquire_slot_resources(slot)) { return true; }
    }
    return false;
}

void ProgramImplCore::ensure_lane_state(std::uint32_t lane) {
    if (!acquire_lane_state_with_reclaim(
            LinearStateSlots::current_state_slot(lane, max_concurrency))) {
        throw DeviceOutOfMemory("lane state elastic pool out of device memory");
    }
}

bool ProgramImplCore::can_acquire_lane_state_after_retained_eviction(
    std::uint32_t lane) const noexcept {
    if (can_acquire_slot_resources(lane)) { return true; }
    for (std::uint32_t other = 0; other < max_concurrency; ++other) {
        if (other == lane || !has_evictable_retained_lane(other)) { continue; }
        if (decoder->has_lane_state(
                LinearStateSlots::current_state_slot(other, max_concurrency)) ||
            (gdn_pending_pool_ && gdn_pending_pool_->has_slot(other)) ||
            (dflash_slot_pool_ && dflash_slot_pool_->has_slot(other)) ||
            (sampling_pool_ && sampling_pool_->has_slot(other)) ||
            (slot_prefix_pool_ && other < slot_prefix_lane_held_.size() &&
             slot_prefix_lane_held_[other] != 0) ||
            decoder->has_checkpoint(other)) {
            return true;
        }
    }
    return false;
}

void ProgramImplCore::release_prefill_scratch_if_idle() noexcept {
    if (!decoder->has_elastic_state()) { return; }
    const std::uint32_t scratch = LinearStateSlots::prefill_scratch_state_slot(max_concurrency);
    if (!decoder->has_lane_state(scratch)) { return; }
    for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
        if (requests[lane].lifecycle == Lifecycle::Prefilling &&
            requests[lane].prefill && requests[lane].prefill->use_graph &&
            requests[lane].prefill->cursor < requests[lane].prefill->prompt_tokens) {
            return;
        }
    }
    release_lane_slot_resources(scratch);
}

void ProgramImplCore::configure_stage(const SequencePlanImpl& plan) {
    if (plan.pipeline_stage_first == 0 && plan.pipeline_stage_last == 0) { return; }
    const int layers = cfg.layers;
    if (plan.pipeline_stage_first < 0 || plan.pipeline_stage_last > layers ||
        plan.pipeline_stage_first >= plan.pipeline_stage_last) {
        throw std::invalid_argument("pipeline stage layer range is invalid");
    }
    if (plan.pipeline_boundary_columns == 0) {
        throw std::invalid_argument("pipeline stage needs a boundary column capacity");
    }
    stage.first   = plan.pipeline_stage_first;
    stage.last    = plan.pipeline_stage_last;
    stage.columns = static_cast<std::int32_t>(plan.pipeline_boundary_columns);
    stage.residual_bytes = static_cast<std::size_t>(cfg.residual) * dtype_size(plan.geometry.residual_dtype());
    stage.column_bytes = stage.residual_bytes;
    if (plan.features.dflash()) {
        stage.column_bytes += static_cast<std::size_t>(plan.geometry.dflash.feature_rows) * sizeof(std::uint16_t)
                              + 2 * sizeof(std::int32_t);
    }
    stage_boundary_bytes_ = stage.column_bytes * plan.pipeline_boundary_columns;
    if (stage.first > 0) {
        // The stage owns its import buffer (the driver copies the previous stage's export
        // into it), so stages can run different micro-batches at the same time.
        if (plan.pipeline_import_pinned != nullptr) {
            stage.import_pinned = plan.pipeline_import_pinned;
        } else {
            CUDA_CHECK(cudaHostAlloc(&stage_import.data, stage_boundary_bytes_, cudaHostAllocPortable));
            stage.import_pinned = stage_import.data;
        }
    }
    if (stage.last < layers || plan.features.dflash()) {
        CUDA_CHECK(cudaHostAlloc(&stage_export.data, stage_boundary_bytes_, cudaHostAllocPortable));
        stage.export_pinned = stage_export.data;
    }
    if (stage_import.data) { std::memset(stage_import.data, 0, stage_boundary_bytes_); }
    if (stage_export.data) { std::memset(stage_export.data, 0, stage_boundary_bytes_); }
    if (family::dspark_drafter<Variant>(cfg) && plan.features.dflash()) {
        // DSpark on a pipeline: the stage with the head holds the drafter and proposes each
        // round's drafts before the first stage launches; the first stage verifies them from its draft import.
        const std::size_t bytes = 2 * schedule::kDSparkDraftImportStride * sizeof(std::int32_t);
        if (stage.last >= layers) {
            CUDA_CHECK(cudaHostAlloc(&dspark_draft_export.data, bytes, cudaHostAllocPortable));
            std::memset(dspark_draft_export.data, 0, bytes);
        } else if (stage.first == 0) {
            CUDA_CHECK(cudaHostAlloc(&dspark_draft_import.data, bytes, cudaHostAllocPortable));
            std::memset(dspark_draft_import.data, 0, bytes);
            stage.draft_import_pinned = dspark_draft_import.data;
        }
    }
    std::fprintf(stderr, "pipeline stage: layers [%d, %d) of %d, boundary %u columns%s%s\n", stage.first,
                 stage.last, layers, plan.pipeline_boundary_columns, stage.first > 0 ? ", imports" : "",
                 stage.last < layers ? ", exports" : "");
}

ProgramImplCore::ProgramImplCore(const LoadedModelData& model_in, const SequencePlanImpl& plan,
                                 DeviceContext& device_in)
    : cfg(model_in.geometry), model(model_in), device(device_in), capacity(plan.capacity),
      kv_capacity(plan.kv_capacity), max_concurrency(plan.max_concurrency),
      batch_capacity(decode_batch_capacity(plan.max_concurrency, plan.speculative_backend)),
      prefill_chunk(plan.prefill_chunk), draft_window(plan.draft_window),
      adaptive_dflash(plan.adaptive_dflash ? std::make_optional<AdaptiveDFlash>(plan.draft_window, family::dspark_drafter<Variant>(model_in.geometry))
                                           : std::nullopt),
      active_dflash_window(plan.draft_window), speculative_max_lanes(plan.speculative_max_lanes),
      speculative_backend(plan.speculative_backend), kv_dtype(plan.kv_dtype),
      kv_quant_group(plan.kv_quant_group), checkpoint_last_use(plan.max_concurrency),
      checkpoint_revisions(plan.max_concurrency),
      proposal_head(plan.proposal_head), vision_enabled(plan.features.vision),
      use_cuda_graph(plan.use_cuda_graph), kv_payload_bytes(plan.persistent.kv_payload_bytes),
      graph_allowance_bytes(plan.graph_allowance_bytes), workspace_plan(plan.workspace),
      persistent(plan.persistent.bytes),
      workspace_prefix_pool_(make_workspace_prefix_pool(plan, device_in, this)),
      workspace_storage(workspace_prefix_pool_
                            ? DeviceArena(DeviceSpan{workspace_prefix_pool_->base(),
                                                     plan.workspace.capacity})
                            : DeviceArena(plan.workspace.capacity)),
      work(DeviceSpan{workspace_storage.base(), workspace_storage.capacity()}),
      sequences(plan.max_concurrency), requests(plan.max_concurrency),
      round_host(sizeof(TokenId) + sizeof(float)),
      ordinary_host(
          plan.speculative_backend != SpeculativeBackend::DFlash
              ? std::make_optional<PinnedHostBuffer>(sizeof(family::OrdinaryDecodeIngress) +
                                                     sizeof(family::OrdinaryDecodeEgress))
              : std::nullopt),
      ordinary_burst_host(
          plan.speculative_backend != SpeculativeBackend::DFlash
              ? std::make_optional<PinnedHostBuffer>(sizeof(family::OrdinaryDecodeEgress) *
                                                     kChainBurstLimit)
              : std::nullopt),
      mtp_host(plan.speculative_backend == SpeculativeBackend::Mtp
                   ? std::make_optional<PinnedHostBuffer>(sizeof(family::MtpDecodeIngress) +
                                                          sizeof(family::MtpDecodeEgress))
                   : std::nullopt),
      dflash_host(std::nullopt) {
    elastic_vision_budget_ = plan.elastic_kv && plan.features.vision && plan.media_live_bytes != 0;
    media_live_bytes_      = plan.media_live_bytes;
    if (model.weights_arena == nullptr) {
        throw std::invalid_argument("Qwen3.6 model view has no owning weight arena");
    }
    // Sleep mode: the workspace is per-round scratch, fully rewritten before any
    // read, so its pages can be dropped rather than backed up to host. The
    // persistent arena keeps the Offload default -- it holds KV values and
    // init-once fills (position cells, zeroed states, table rows) that must
    // come back byte-identical, and backing it up also keeps the prefix cache
    // warm across a sleep.
    if (!workspace_prefix_pool_) { sleep_tag_region(workspace_storage.base(), SleepTag::Discard); }
    // A trunk-block draft head is not in `model.mtp`: its block is bound where the trunk's
    // layers are, and the target answers for it. `Variant::mtp_block` refuses if the run asked
    // for a head the artifact did not carry.
    // ...and a pipeline stage before the last carries no head at all: the head runs where the
    // logits are, and the other stages adopt its decisions.
    const bool plan_holds_head =
        !(plan.pipeline_stage_last > 0 && plan.pipeline_stage_last < cfg.layers);
    const bool mtp_view_matches = mtp_block_is_trunk_layer<Variant>()
                                      ? true
                                      : model.mtp.has_value() == (plan.features.mtp() && plan_holds_head);
    if (model.features != plan.features || !mtp_view_matches ||
        model.dflash.has_value() != plan.features.dflash() ||
        model.optimized_proposal.has_value() != plan.features.optimized_proposal() ||
        model.vision.has_value() != plan.features.vision) {
        throw std::invalid_argument(
            "Qwen3.6 loaded weights do not match the frozen startup features");
    }
    if (model.mtp.has_value() && model.dflash.has_value()) {
        throw std::invalid_argument("MTP and DFlash model views are mutually exclusive");
    }
    configure_stage(plan);
    const DeviceSpan backing = persistent.alloc_bytes(plan.persistent.bytes, 256);
    // LUMENFOLD_ELASTIC_KV_RESERVE=N: granules kept mapped ahead of demand (0 maps on
    // demand only, every emptied granule going straight back) -- a bisection knob.
    const std::uint32_t elastic_reserve = [] {
        const char* raw = std::getenv("LUMENFOLD_ELASTIC_KV_RESERVE");
        return raw != nullptr && *raw != '\0' ? static_cast<std::uint32_t>(std::atoi(raw)) : 1U;
    }();
    const PagedKVElasticOptions elastic_kv{
        .device           = device.device,
        .fence_stream     = device.stream,
        .reserve_granules = elastic_reserve,
        // Retain recently freed granules warm (within cap and headroom) so back-to-back
        // requests do not trigger cuMemUnmap/cuMemCreate storms on WSL2 /dev/dxg.
        .warm_granules    = [&] {
            if (elastic_reserve == 0U) { return 0U; }
            const char* raw = std::getenv("LUMENFOLD_ELASTIC_KV_WARM_GRANULES");
            return raw != nullptr && *raw != '\0'
                       ? static_cast<std::uint32_t>(std::atoi(raw))
                       : 64U;
        }(),
        // Overcommit gate headroom: what stays free for lazily captured graphs and workspace
        // growth. A capture that cannot instantiate is fatal, so this errs large.
        .headroom_bytes = [] {
            const char* raw = std::getenv("LUMENFOLD_ELASTIC_KV_HEADROOM_MIB");
            const long default_mib =
                static_cast<long>(kDefaultElasticKvHeadroomBytes >> 20);
            const long mib =
                raw != nullptr && *raw != '\0' ? std::strtol(raw, nullptr, 10) : default_mib;
            return static_cast<std::size_t>(mib > 0 ? mib : 0) << 20;
        }(),
        .state_headroom_bytes = default_state_headroom_bytes(),
        .engine_scope = this,
    };
    decoder = std::make_unique<family::DecoderState>(backing, plan.persistent.decoder, &elastic_kv);
    decoder->configure_checkpoints(plan.persistent.checkpoints, elastic_kv);
    // M3-C: the capacity curve counted this charge per lane (layouts_impl.h); the pool
    // must book the same, or a context-length request could fit the curve and not the ledger.
    if (plan.persistent.kv_window_lane_charge_pages != decoder->text_kv.pool().window_lane_charge_pages()) {
        throw std::logic_error("planned KV window lane charge " +
                               std::to_string(plan.persistent.kv_window_lane_charge_pages) +
                               " differs from the pool's " +
                               std::to_string(decoder->text_kv.pool().window_lane_charge_pages()));
    }
    const std::size_t slot_headroom_bytes =
        elastic_kv.state_headroom_bytes != 0 ? elastic_kv.state_headroom_bytes
                                             : elastic_kv.headroom_bytes;
    slot_headroom_bytes_ = slot_headroom_bytes;
    if (plan.persistent.replay_records) {
        const auto& rl = *plan.persistent.replay_records;
        DeviceSpan row_backing = backing;
        if (rl.row_slot_stride_bytes != 0 && rl.spec.record_capacity > 0) {
            gdn_replay_pool_ = std::make_unique<ElasticSlotPool>(ElasticSlotPoolSpec{
                .device           = device.device,
                .fence_stream     = device.stream,
                .slot_count       = static_cast<std::uint32_t>(rl.spec.record_capacity),
                .slot_bytes       = rl.row_slot_stride_bytes,
                .floor_slots      = rl.row_floor_slots,
                .zero_floor       = rl.row_zero_floor,
                .overcommit       = rl.row_zero_floor ||
                                    rl.row_floor_slots <
                                        static_cast<std::uint32_t>(rl.spec.record_capacity),
                .headroom_bytes   = slot_headroom_bytes,
                .free_bytes_probe = elastic_kv.free_bytes_probe,
                .engine_scope     = this,
            });
            row_backing = DeviceSpan(gdn_replay_pool_->base(), gdn_replay_pool_->bytes());
        }
        DeviceSpan pending_backing = backing;
        if (rl.pending_slot_stride_bytes != 0 && rl.spec.pending_slots > 0) {
            gdn_pending_pool_ = std::make_unique<ElasticSlotPool>(ElasticSlotPoolSpec{
                .device           = device.device,
                .fence_stream     = device.stream,
                .slot_count       = static_cast<std::uint32_t>(rl.spec.pending_slots),
                .slot_bytes       = rl.pending_slot_stride_bytes,
                .floor_slots      = rl.pending_floor_slots,
                .zero_floor       = rl.pending_zero_floor,
                .overcommit       = rl.pending_zero_floor ||
                                    rl.pending_floor_slots <
                                        static_cast<std::uint32_t>(rl.spec.pending_slots),
                .headroom_bytes   = slot_headroom_bytes,
                .free_bytes_probe = elastic_kv.free_bytes_probe,
                .engine_scope     = this,
            });
            pending_backing = DeviceSpan(gdn_pending_pool_->base(), gdn_pending_pool_->bytes());
        }
        replay_records.emplace(backing, row_backing, pending_backing, rl);
        if (speculative_backend == SpeculativeBackend::DFlash) {
            dflash_record_storage = replay_records;
        }
        if (replay_records->defers_fold()) {
            deferred_fold_columns.assign(static_cast<std::size_t>(replay_records->spec.pending_slots), 0);
            CUDA_CHECK(cudaMemsetAsync(replay_records->pending_columns.data, 0,
                                       replay_records->pending_columns.bytes(), device.stream));
            std::fprintf(stderr, "engine: %s folds each round's accepted linear-attention "
                                 "transitions into the next verify (LUMENFOLD_DEFER_GDN_FOLD=0 "
                                 "folds every round)\n",
                         speculative_backend == SpeculativeBackend::DFlash ? "DFlash" : "MTP");
        }
    }
    if (replay_records.has_value() != (speculative_backend != SpeculativeBackend::None && !model.gdn_layers.empty())) {
        throw std::logic_error("ReplaySSM records do not match the sequence plan");
    }
    if (plan.persistent.slot_prefix_bytes != 0) {
        slot_prefix_pool_ = std::make_unique<ElasticPrefixPool>(ElasticPrefixPoolSpec{
            .device           = device.device,
            .fence_stream     = device.stream,
            .bytes            = plan.persistent.slot_prefix_bytes,
            .granule_bytes    = kElasticKvGranuleBytes,
            .headroom_bytes   = slot_headroom_bytes,
            .free_bytes_probe = elastic_kv.free_bytes_probe,
            .engine_scope     = this,
        });
        slot_prefix_granule_refs_.assign(slot_prefix_pool_->granule_count(), 0);
        slot_prefix_lane_held_.assign(max_concurrency, 0);
        slot_prefix_lane_granules_.resize(max_concurrency);
        const auto add_lane_granules = [&](const TensorRegion& reg, std::size_t lane_bytes) {
            if (lane_bytes == 0 || reg.region.bytes == 0) { return; }
            for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
                const std::size_t off = reg.region.offset + static_cast<std::size_t>(lane) * lane_bytes;
                const std::size_t begin_g = off / kElasticKvGranuleBytes;
                const std::size_t end_g =
                    (off + lane_bytes + kElasticKvGranuleBytes - 1U) / kElasticKvGranuleBytes;
                for (std::size_t g = begin_g; g < end_g; ++g) {
                    slot_prefix_lane_granules_[lane].push_back(static_cast<std::uint32_t>(g));
                }
            }
        };
        if (plan.persistent.slot_buffers_in_prefix) {
            add_lane_granules(plan.persistent.sampling_config,
                              plan.persistent.sampling_config.region.bytes / max_concurrency);
            add_lane_granules(plan.persistent.tail_hidden,
                              plan.persistent.tail_hidden.region.bytes / max_concurrency);
            add_lane_granules(plan.persistent.rewrite_checkpoint_hidden,
                              plan.persistent.rewrite_checkpoint_hidden.region.bytes / max_concurrency);
            if (plan.persistent.dflash) {
                add_lane_granules(plan.persistent.dflash->pending_features,
                                  plan.persistent.dflash->pending_features.region.bytes / max_concurrency);
                if (plan.persistent.dflash->dspark_f_rnn) {
                    add_lane_granules(*plan.persistent.dflash->dspark_f_rnn,
                                      plan.persistent.dflash->dspark_f_rnn->region.bytes / max_concurrency);
                }
            }
        }
        for (auto& gvec : slot_prefix_lane_granules_) {
            std::sort(gvec.begin(), gvec.end());
            gvec.erase(std::unique(gvec.begin(), gvec.end()), gvec.end());
        }
    }
    if (plan.persistent.round_prefix_bytes != 0) {
        round_prefix_pool_ = std::make_unique<ElasticPrefixPool>(ElasticPrefixPoolSpec{
            .device           = device.device,
            .fence_stream     = device.stream,
            .bytes            = plan.persistent.round_prefix_bytes,
            .granule_bytes    = kElasticKvGranuleBytes,
            .headroom_bytes   = slot_headroom_bytes,
            .free_bytes_probe = elastic_kv.free_bytes_probe,
            .engine_scope     = this,
        });
    }
    round_state_layout_                 = plan.persistent.round;
    speculative_token_bitmask_region_   = plan.persistent.speculative_token_bitmask;
    speculative_token_bitmask_in_prefix_ = plan.persistent.speculative_token_bitmask_in_prefix;
    const DeviceSpan slot_prefix_backing =
        slot_prefix_pool_ ? DeviceSpan(slot_prefix_pool_->base(), slot_prefix_pool_->bytes())
                          : backing;
    const DeviceSpan round_prefix_backing =
        round_prefix_pool_ ? DeviceSpan(round_prefix_pool_->base(), round_prefix_pool_->bytes())
                           : backing;
    if (plan.persistent.dflash) {
        DeviceSpan dflash_local_backing = backing;
        if (plan.persistent.dflash->local.slot_stride_bytes != 0 &&
            plan.persistent.dflash->local.lane_capacity > 0) {
            dflash_slot_pool_ = std::make_unique<ElasticSlotPool>(ElasticSlotPoolSpec{
                .device           = device.device,
                .fence_stream     = device.stream,
                .slot_count       = static_cast<std::uint32_t>(plan.persistent.dflash->local.lane_capacity),
                .slot_bytes       = plan.persistent.dflash->local.slot_stride_bytes,
                .floor_slots      = 0U,
                .zero_floor       = true,
                .overcommit       = true,
                .headroom_bytes   = slot_headroom_bytes,
                .free_bytes_probe = elastic_kv.free_bytes_probe,
                .engine_scope     = this,
            });
            dflash_local_backing = DeviceSpan(dflash_slot_pool_->base(), dflash_slot_pool_->bytes());
        }
        dflash.emplace(backing, dflash_local_backing,
                       plan.persistent.slot_buffers_in_prefix ? slot_prefix_backing : backing,
                       *plan.persistent.dflash, *decoder);
        if (pipeline_stage()) { stage.features = &dflash->prefill_features; }
        if (family::dspark_drafter<Variant>(cfg)) {
            // Review R5 minor 3: the split routes carry the coupled verify, so switching them off leaves the row on the
            // one-hot rule even though LUMENFOLD_SPEC_COUPLED still reads 1. Debug knob: say so at startup.
            const char* coupled_raw = std::getenv("LUMENFOLD_SPEC_COUPLED");
            const char* split_raw   = std::getenv("LUMENFOLD_SPEC_EXACT_SPLIT");
            const bool coupled_on = coupled_raw == nullptr || coupled_raw[0] == '\0' || std::atoi(coupled_raw) != 0;
            const bool split_on   = split_raw == nullptr || split_raw[0] == '\0' || std::atoi(split_raw) != 0;
            if (coupled_on && !split_on) {
                std::fprintf(stderr, "engine: WARNING LUMENFOLD_SPEC_EXACT_SPLIT=0 disables coupled verification: untruncated "
                                     "sampled rows use the one-hot rule, so MTP on != MTP off at temperature > 0\n");
            }
        }
    }
    if (dflash.has_value() != plan.features.dflash()) {
        throw std::logic_error("DFlash state does not match the frozen sequence plan");
    }

    io = family::RoundState(backing, round_prefix_backing, plan.persistent.round);
    if (io.mtp.has_value() != (speculative_backend == SpeculativeBackend::Mtp)) {
        throw std::logic_error("round-state MTP extension does not match the sequence plan");
    }
    if (io.mtp_decode.has_value() != (speculative_backend == SpeculativeBackend::Mtp)) {
        throw std::logic_error("MTP decode frame does not match the sequence plan");
    }
    if (io.ordinary.has_value() != (speculative_backend != SpeculativeBackend::DFlash)) {
        throw std::logic_error("ordinary decode frame does not match the sequence plan");
    }
    if (io.dflash_prefill.has_value() != (speculative_backend == SpeculativeBackend::DFlash)) {
        throw std::logic_error("DFlash prefill scratch does not match the sequence plan");
    }
    if (io.dflash_decode.has_value() != (speculative_backend == SpeculativeBackend::DFlash)) {
        throw std::logic_error("DFlash decode frame does not match the sequence plan");
    }
    prefill_hidden                  = plan.persistent.prefill_hidden.bind(backing);
    if (plan.persistent.sampling_slot_stride_bytes != 0 && plan.persistent.sampling_slots > 0) {
        sampling_pool_ = std::make_unique<ElasticSlotPool>(ElasticSlotPoolSpec{
            .device           = device.device,
            .fence_stream     = device.stream,
            .slot_count       = plan.persistent.sampling_slots,
            .slot_bytes       = plan.persistent.sampling_slot_stride_bytes,
            .floor_slots      = plan.persistent.sampling_floor_slots,
            .zero_floor       = plan.persistent.sampling_zero_floor,
            .overcommit       = plan.persistent.sampling_zero_floor ||
                                plan.persistent.sampling_floor_slots <
                                    plan.persistent.sampling_slots,
            .headroom_bytes   = slot_headroom_bytes,
            .free_bytes_probe = elastic_kv.free_bytes_probe,
            .engine_scope     = this,
        });
        const DeviceSpan sampling_backing(sampling_pool_->base(), sampling_pool_->bytes());
        token_counts  = plan.persistent.token_counts.bind(sampling_backing);
        logit_bias    = plan.persistent.logit_bias.bind(sampling_backing);
        token_bitmask = plan.persistent.token_bitmask.bind(sampling_backing);
        const auto widen_sampling = [&](Tensor& t, std::int32_t rows) {
            t = Tensor(t.data, t.dtype, {rows, static_cast<std::int32_t>(max_concurrency)});
            t.nb[1] = static_cast<std::int64_t>(plan.persistent.sampling_slot_stride_bytes);
            t.nb[2] = t.nb[1] * static_cast<std::int64_t>(max_concurrency);
        };
        widen_sampling(token_counts, cfg.token_domain);
        widen_sampling(logit_bias, cfg.token_domain);
        widen_sampling(token_bitmask, (cfg.token_domain + 31) / 32);
    } else {
        token_counts  = plan.persistent.token_counts.bind(backing);
        logit_bias    = plan.persistent.logit_bias.bind(backing);
        token_bitmask = plan.persistent.token_bitmask.bind(backing);
    }
    if (draft_window > 0) {
        speculative_constraints = std::make_unique<family::detail::SpeculativeConstraintRound>(
            plan.persistent.speculative_token_bitmask.bind(
                speculative_token_bitmask_in_prefix_ ? round_prefix_backing : backing),
            draft_window + 1, (cfg.token_domain + 31) / 32, batch_capacity);
    }
    const DeviceSpan slot_cfg_backing =
        plan.persistent.slot_buffers_in_prefix ? slot_prefix_backing : backing;
    sampling_config                 = plan.persistent.sampling_config.bind(slot_cfg_backing);
    tail_hidden_store               = plan.persistent.tail_hidden.bind(slot_cfg_backing);
    rewrite_checkpoint_hidden_store = plan.persistent.rewrite_checkpoint_hidden.bind(slot_cfg_backing);
    for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
        SequenceState& sequence = sequences[lane];
        sequence.lane           = lane;
        sequence.tail_hidden    = tail_hidden_store.slice(1, static_cast<std::int32_t>(lane), 1);
        sequence.rewrite_checkpoint_hidden =
            rewrite_checkpoint_hidden_store.slice(1, static_cast<std::int32_t>(lane), 1);
        sequence.ledger.reserve(static_cast<std::size_t>(capacity) + 1ULL);
        sequence.prefix_identity.reserve(static_cast<std::size_t>(capacity) + 1ULL);
    }

    set_device_i32(io.text_kv_table_row, 0);
    set_device_i32(io.backend_kv_table_row, 0);

    CUDA_CHECK(cudaMalloc(&chain_one_storage, sizeof(std::int32_t)));
    chain_one = Tensor(chain_one_storage, DType::I32, {1});
    narrow_counts_.fill(1);
    set_device_i32(chain_one, 1);

    host_tokens = static_cast<TokenId*>(round_host.data());
    host_token_logprob =
        reinterpret_cast<float*>(static_cast<unsigned char*>(round_host.data()) + sizeof(TokenId));
    *host_token_logprob = std::numeric_limits<float>::quiet_NaN();
    if (ordinary_host) {
        ordinary_host_ingress = static_cast<family::OrdinaryDecodeIngress*>(ordinary_host->data());
        ordinary_host_egress  = reinterpret_cast<family::OrdinaryDecodeEgress*>(
            static_cast<unsigned char*>(ordinary_host->data()) +
            sizeof(family::OrdinaryDecodeIngress));
        *ordinary_host_ingress = {};
        *ordinary_host_egress  = {};
    }
    if (ordinary_burst_host) {
        ordinary_burst_host_egress =
            static_cast<family::OrdinaryDecodeEgress*>(ordinary_burst_host->data());
        for (std::uint32_t round = 0; round < kChainBurstLimit; ++round) {
            ordinary_burst_host_egress[round] = {};
        }
    }
    if (mtp_host) {
        mtp_host_ingress = static_cast<family::MtpDecodeIngress*>(mtp_host->data());
        mtp_host_egress  = reinterpret_cast<family::MtpDecodeEgress*>(
            static_cast<unsigned char*>(mtp_host->data()) + sizeof(family::MtpDecodeIngress));
        *mtp_host_ingress = {};
        *mtp_host_egress  = {};
    }
    if (speculative_backend == SpeculativeBackend::DFlash) {
        const auto align128 = [](std::size_t n) { return (n + 127U) & ~std::size_t{127}; };
        const std::size_t ingress_sz = align128(sizeof(family::DFlashDecodeIngress));
        const std::size_t egress_sz  = align128(sizeof(family::DFlashDecodeEgress));
        const std::size_t total_sz   = ingress_sz + egress_sz + 128U;
        CUDA_CHECK(cudaHostAlloc(&dflash_mapped_base_, total_sz,
                                 cudaHostAllocMapped | cudaHostAllocPortable));
        std::memset(dflash_mapped_base_, 0, total_sz);
        auto* base_bytes = static_cast<unsigned char*>(dflash_mapped_base_);
        dflash_host_ingress = reinterpret_cast<family::DFlashDecodeIngress*>(base_bytes);
        dflash_host_egress  = reinterpret_cast<family::DFlashDecodeEgress*>(base_bytes + ingress_sz);
        dflash_egress_epoch_host_ = reinterpret_cast<std::uint64_t*>(base_bytes + ingress_sz + egress_sz);
        CUDA_CHECK(cudaHostGetDevicePointer(&dflash_mapped_ingress_dev_, dflash_host_ingress, 0));
        CUDA_CHECK(cudaHostGetDevicePointer(&dflash_mapped_egress_dev_, dflash_host_egress, 0));
        CUDA_CHECK(cudaHostGetDevicePointer(
            reinterpret_cast<void**>(&dflash_egress_epoch_host_dev_), dflash_egress_epoch_host_, 0));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dflash_egress_dev_epoch_), sizeof(std::uint64_t)));
        CUDA_CHECK(cudaMemsetAsync(dflash_egress_dev_epoch_, 0, sizeof(std::uint64_t), device.stream));
    }
    if (io.dflash_prefill) {
        CUDA_CHECK(cudaMemsetAsync(io.dflash_prefill->produced_count.data, 0,
                                   io.dflash_prefill->produced_count.bytes(), device.stream));
    }
    CUDA_CHECK(cudaMemsetAsync(io.rope_delta.data, 0, io.rope_delta.bytes(), device.stream));
    if (io.mtp) {
        CUDA_CHECK(
            cudaMemsetAsync(io.mtp->position.data, 0, io.mtp->position.bytes(), device.stream));
    }
    if (!sampling_pool_) {
        CUDA_CHECK(cudaMemsetAsync(token_counts.data, 0, token_counts.bytes(), device.stream));
    }
    if (!slot_prefix_pool_) {
        CUDA_CHECK(cudaMemsetAsync(sampling_config.data, 0, sampling_config.bytes(), device.stream));
    }
    device.synchronize();
    trace_memory_phase("program state bound");
    // Both cuBLASLt routes build their handle and workspace on first use, and capture cannot
    // cudaMalloc. Build them here, while nothing is capturing (#85).
    ops::detail::nvfp4_cublaslt_prewarm();
    ops::detail::fp8_cublaslt_prewarm();
    // The BF16 plane too, now that a shape off its small registry routes here: its device
    // state is a 32 MiB workspace, and allocating that inside the capture window charges it
    // to the graph allowance. qwen4exp already prewarms it for the same reason.
    ops::detail::bf16_cublaslt_prewarm();
    trace_memory_phase("cuBLASLt prewarmed");
    // --vision-fp8: the tower's block projections get MXFP8 copies now, once, beside the BF16
    // weights (family/vision_fp8.h); a device or tower that cannot take them says so and stays
    // BF16.
    if (vision_enabled && model.vision && ops::vision_fp8()) {
        ops::detail::mxfp8_cublaslt_prewarm();
        vision_fp8_ = family::prepare_vision_fp8(*model.vision, model.vision_geometry, device.stream);
        trace_memory_phase("vision MXFP8 projections prepared");
    }
    // Adapters are bound by now (the target binds them with its frontend), so this is the
    // engine's answer for its whole life: which flavors its rounds take and, below, which
    // graphs it captures for them. The plan decided it from the options, and sized the graph
    // allowance for those graphs; an engine whose store bound nothing has no second flavor.
    base_rounds_ = plan.base_rounds && ops::lora_enabled();
    // A visit-schedule target's verify records: the per-visit conv state before a speculative round
    // and the round's conv inputs, which the resolve folds (family/impl/runtime/visit_round.h).
    if (family::visit_schedule<Variant>() && speculative_backend != SpeculativeBackend::None) {
        const auto channels = static_cast<std::size_t>(decoder->linear_attention.spec.conv_channels);
        const auto visits   = static_cast<std::size_t>(decoder->linear_attention.layer_count());
        const auto width    = static_cast<std::size_t>(speculative_round_width());
        const auto rows     = static_cast<std::size_t>(batch_capacity);
        const std::size_t old_bytes = (channels * 3 * visits * rows * 2 + 255) & ~std::size_t{255};
        if (!plan.persistent.visit_records ||
            plan.persistent.visit_records->bytes < old_bytes + channels * width * visits * rows * 2) {
            throw std::logic_error("visit records: the persistent layout planned no (or a smaller) region");
        }
        const DeviceSpan records = plan.persistent.visit_records->bind(backing);
        io.visit_records_old    = records.data;
        io.visit_records_inputs = static_cast<std::byte*>(records.data) + old_bytes;
        io.visit_records_visits = static_cast<std::int32_t>(visits);
        io.visit_records_width  = static_cast<std::int32_t>(width);
        io.visit_records_batch  = static_cast<std::int32_t>(rows);
    }
    // A visit-schedule target's persistent state for the compute stream (the MoE op's counters): zeroed once here,
    // then owned by the target's kernels (they leave it zeroed at the end of every call).
    if (plan.persistent.visit_target_state) {
        const DeviceSpan state = plan.persistent.visit_target_state->bind(backing);
        CUDA_CHECK(cudaMemsetAsync(state.data, 0, state.bytes, device.stream));
        io.visit_target_state = state.data;
    }
    // Rollout Routing Replay: when the engine runs with LUMENFOLD_CAPTURE_ROUTING=1 every
    // main-model forward copies each layer's selected expert ids into a fixed buffer, which the
    // graphs captured below record. Allocated before prepare_graphs() so they bake its address.
    if (const char* capture = std::getenv("LUMENFOLD_CAPTURE_ROUTING");
        capture != nullptr && std::string_view(capture) == "1") {
        // MTP verify rounds are captured (the head's own mixture never is); DFlash's drafter and
        // its rounds have not been validated with capture, so it is refused rather than guessed.
        if (speculative_backend == SpeculativeBackend::DFlash) {
            throw std::invalid_argument(
                "routing capture (--capture-routing) runs with --spec mtp or without --spec, not DFlash");
        }
        if (pipeline_stage()) {
            throw std::invalid_argument("routing capture (--capture-routing) runs on a single-stage engine");
        }
        if (cfg.experts_per_token <= 0) {
            throw std::invalid_argument("routing capture (--capture-routing) needs a mixture-of-experts model");
        }
        routing_capture_enabled = true;
        routing_layers          = cfg.layers;
        routing_top_k           = cfg.experts_per_token;
        // The widest forward: a prompt chunk (a mixed round's prompts and decode columns share
        // its window) or a verify round's columns for every lane.
        routing_columns = static_cast<std::int32_t>(
            std::max<std::uint32_t>(prefill_chunk, batch_capacity * speculative_round_width()));
        const std::size_t routing_bytes = static_cast<std::size_t>(routing_layers) * routing_columns *
                                          routing_top_k * sizeof(std::int32_t);
        CUDA_CHECK(cudaMalloc(&routing_device, routing_bytes));
        CUDA_CHECK(cudaMemset(routing_device, 0xFF, routing_bytes));
        io.routing_capture         = routing_device;
        io.routing_capture_columns = routing_columns;
        io.routing_capture_top_k   = routing_top_k;
        io.routing_capture_layers  = routing_layers;
        routing_ordinary_rows      = batch_capacity;
        routing_ordinary_host      = std::make_unique<PinnedHostBuffer>(
            static_cast<std::size_t>(kChainBurstLimit) * routing_layers * routing_ordinary_rows *
            routing_top_k * sizeof(std::int32_t));
        routing_round_host         = std::make_unique<PinnedHostBuffer>(routing_bytes);
        std::fprintf(stderr, "routing capture: on (%d layers x top-%d, %d columns, %.1f MiB%s)\n",
                     routing_layers, routing_top_k, routing_columns,
                     static_cast<double>(routing_bytes) / (1024.0 * 1024.0),
                     speculative_backend == SpeculativeBackend::Mtp ? ", MTP verify rounds" : "");
    }
    prepare_graphs();
    work.reset();
    work.reset_peak();
    workspace_logical_peak_bytes = 0;
    // The shared-prefix cache cuts a capturing prompt at the prefix boundary, which a fixed
    // batch-invariant cut schedule forbids. An MTP head's KV and the boundary's hidden go with
    // the prefix (PATCHES #150); a DFlash drafter keeps context it does not copy.
    // A visit-schedule target takes the shared prefixes and the host tier like every other target: its per-visit
    // conv state travels in the prefix images (prefix_state_tensors, merge M2).
    if ((speculative_backend == SpeculativeBackend::None || speculative_backend == SpeculativeBackend::Mtp ||
         (speculative_backend == SpeculativeBackend::DFlash && dflash && !dflash->full)) &&
        !pipeline_stage() && !ops::batch_invariant()) {
        const std::uint32_t default_slots =
            std::max<std::uint32_t>(128U, max_concurrency * 2U);
        const char* raw = std::getenv("LUMENFOLD_SHARED_PREFIX_SLOTS");
        if (raw == nullptr || *raw == '\0') {
            shared_prefix_slots = default_slots;
        } else {
            errno                   = 0;
            char* end               = nullptr;
            const unsigned long val = std::strtoul(raw, &end, 10);
            if (end == raw || *end != '\0' || errno == ERANGE ||
                val > std::numeric_limits<std::uint32_t>::max()) {
                std::fprintf(stderr,
                             "shared-prefix: invalid LUMENFOLD_SHARED_PREFIX_SLOTS='%s'; using default %u\n",
                             raw, default_slots);
                shared_prefix_slots = default_slots;
            } else {
                shared_prefix_slots = static_cast<std::uint32_t>(val);
            }
        }
        const std::uint32_t cap_pages = decoder->text_kv.pool().capacity_pages();
        const std::uint32_t active_reserve =
            std::min<std::uint32_t>(cap_pages / 8U, std::max<std::uint32_t>(1U, max_concurrency));
        shared_prefix_page_budget = std::max<std::uint32_t>(1U, cap_pages > active_reserve ? cap_pages - active_reserve : cap_pages);
    }
    configure_host_tier(plan.prefix_cache_host_bytes, plan.weights_identity,
                        plan.prefix_cache_disk_bytes, plan.prefix_cache_disk_dir);
}

bool ProgramImplCore::base_round_for(std::span<const std::uint32_t> lanes,
                                     std::span<const std::uint32_t> more) const noexcept {
    if (!base_rounds_) { return false; }
    const auto selects_none = [&](std::uint32_t lane) {
        return lane < max_concurrency && requests[lane].lora_slot < 0;
    };
    return std::all_of(lanes.begin(), lanes.end(), selects_none) &&
           std::all_of(more.begin(), more.end(), selects_none);
}

ProgramImplCore::~ProgramImplCore() noexcept {
    if (io.dflash_decode) {
        schedule::dflash_disarm_doorbell_for_frame(*io.dflash_decode);
    }
    if (device.stream != nullptr) { (void)cudaStreamSynchronize(device.stream); }
    if (dflash_egress_dev_epoch_ != nullptr) {
        (void)cudaFree(dflash_egress_dev_epoch_);
        dflash_egress_dev_epoch_ = nullptr;
    }
    if (dflash_mapped_base_ != nullptr) {
        (void)cudaFreeHost(dflash_mapped_base_);
        dflash_mapped_base_ = nullptr;
        dflash_host_ingress = nullptr;
        dflash_host_egress  = nullptr;
        dflash_egress_epoch_host_ = nullptr;
    }
    if (dflash) {
        schedule::release_dflash_commit_elastic_pool(&*dflash);
        schedule::flush_dflash_commit_elastic_pool(&*dflash);
    }
    if (chain_one_storage != nullptr) { (void)cudaFree(chain_one_storage); }
    if (routing_device != nullptr) { (void)cudaFree(routing_device); }
}

bool ProgramImplCore::can_admit_lane(std::uint32_t lane, const RequestPlan& plan) const noexcept {
    if (lane >= max_concurrency || plan.impl_ == nullptr) { return false; }
    if (plan.impl_->archived &&
        (is_rewrite_checkpoint_restore(plan.impl_->reuse) ||
         plan.impl_->rewrite_checkpoint_action == RewriteCheckpointAction::KeepExisting ||
         plan.impl_->rewrite_checkpoint_action == RewriteCheckpointAction::ReclassifyExisting) &&
        !can_acquire_rewrite_checkpoint(lane)) { return false; }
    if (!can_acquire_slot_resources(lane)) { return false; }
    const RequestControl& request = requests[lane];
    if (request.lifecycle == Lifecycle::Prefilling || request.lifecycle == Lifecycle::Active ||
        request.lifecycle == Lifecycle::Pending) {
        return false;
    }
    const SequenceState& sequence = sequences[lane];
    // The pool's own test: the page arithmetic, and for an overcommitting elastic pool the
    // device gate — a refusal there must keep the request pending, not fail its reservation.
    const auto can_replace = [](const PagedKVPool& pool, std::uint32_t old_pages,
                                std::uint32_t new_pages, std::uint32_t extra = 0) {
        return pool.can_replace_entitlement(old_pages, new_pages, extra);
    };
    const std::uint32_t old_text = sequence.kv ? sequence.kv->text.owned_entitlement() : 0;
    // M3-C: a lane without an allocation gets one, and an elastic window class books its
    // window pages with it (0 for every model without one). A lane that has one keeps its charge.
    const std::uint32_t window_charge = sequence.kv ? 0U : decoder->text_kv.pool().window_lane_charge_pages();
    if (!can_replace(decoder->text_kv.pool(), old_text, plan.summary().admission.main_kv_pages, window_charge) ||
        !leaves_kv_watermark(lane, old_text, 0, plan.summary().admission.main_kv_pages + window_charge)) {
        return false;
    }
    const family::PagedKVCache* backend = backend_kv_cache();
    if (backend == nullptr) { return plan.summary().admission.backend_kv_pages == 0; }
    const std::uint32_t old_backend =
        sequence.kv && sequence.kv->backend ? sequence.kv->backend->owned_entitlement() : 0;
    return can_replace(backend->pool(), old_backend, plan.summary().admission.backend_kv_pages);
}

bool ProgramImplCore::leaves_kv_watermark(std::uint32_t lane, std::uint32_t old_pages,
                                          std::uint32_t reclaimable_pages,
                                          std::uint32_t new_pages) const noexcept {
    // --kv-admission ondemand: while other requests run, an admission leaves this many pages
    // free for their growth, so a full pool does not turn every round into a preemption.
    if (!kv_on_demand_ || kv_watermark_pages == 0) { return true; }
    bool others_running = false;
    for (std::uint32_t other = 0; other < max_concurrency && !others_running; ++other) {
        const Lifecycle state = requests[other].lifecycle;
        others_running = other != lane && (state == Lifecycle::Prefilling ||
                                           state == Lifecycle::Active || state == Lifecycle::Pending);
    }
    if (!others_running) { return true; }
    const PagedKVPool& pool = decoder->text_kv.pool();
    const std::uint64_t committed = static_cast<std::uint64_t>(pool.entitled_pages()) - old_pages -
                                    std::min<std::uint64_t>(reclaimable_pages,
                                                            pool.entitled_pages() - old_pages);
    return committed + new_pages + kv_watermark_pages <= pool.capacity_pages();
}

bool ProgramImplCore::can_admit_lane_after_retained_eviction(
    std::uint32_t lane, const RequestPlan& plan) const noexcept {
    if (lane >= max_concurrency || plan.impl_ == nullptr) { return false; }
    if (plan.impl_->archived &&
        (is_rewrite_checkpoint_restore(plan.impl_->reuse) ||
         plan.impl_->rewrite_checkpoint_action == RewriteCheckpointAction::KeepExisting ||
         plan.impl_->rewrite_checkpoint_action == RewriteCheckpointAction::ReclassifyExisting) &&
        !can_acquire_rewrite_checkpoint(lane)) { return false; }
    if (!can_acquire_lane_state_after_retained_eviction(lane)) { return false; }
    const RequestControl& request = requests[lane];
    if (request.lifecycle == Lifecycle::Prefilling || request.lifecycle == Lifecycle::Active ||
        request.lifecycle == Lifecycle::Pending) {
        return false;
    }

    // Evicting the other retained lanes drops the shared prefixes too, so what comes back is
    // every entitled page except those of the allocations a holder that stays still reaches:
    // a lane that is not retained (this one included) or a GPU prefix image, directly or
    // through the prefixes it borrows from. Adding up the retained lanes' own pages and the
    // shared-prefix table missed the pages a retained lane borrows from a shared prefix the
    // table had already let go (4 slots): with agentic traffic, where each turn's prompt
    // extends the last one, that is most of what retained lanes hold, and an idle replica
    // refused a long request although evicting would have made room (2026-10-17, 429
    // "insufficient KV capacity while GPU prefixes are retained"). A pending plan that still
    // borrows a dropped prefix keeps its pages; the executor re-plans and retries.
    const auto kept_pages = [&](bool backend_pool) {
        std::unordered_set<const PagedKVAllocation*> kept;
        const auto keep = [&](const SequenceKVBundle* kv) {
            if (kv == nullptr || (backend_pool && !kv->backend)) { return; }
            const PagedKVAllocation* allocation = backend_pool ? &*kv->backend : &kv->text;
            for (; allocation != nullptr && kept.insert(allocation).second;
                 allocation = allocation->prefix()) {}
        };
        for (std::uint32_t other = 0; other < max_concurrency; ++other) {
            if ((other == lane || !sequences[other].retained || is_protected_named_lane(other)) &&
                sequences[other].kv) {
                keep(&*sequences[other].kv);
            }
        }
        for (const auto& entry : gpu_prefixes) {
            if (entry.second) { keep(entry.second->pages.get()); }
        }
        std::uint32_t pages = 0;
        // (+ the window pages an elastic window class booked for them, M3-C; 0 otherwise)
        for (const PagedKVAllocation* allocation : kept) {
            pages += allocation->owned_entitlement() + allocation->window_charge();
        }
        return pages;
    };
    const auto reclaimable = [&](const PagedKVPool& pool, bool backend_pool) {
        const std::uint32_t kept = kept_pages(backend_pool);
        return kept < pool.entitled_pages() ? pool.entitled_pages() - kept : 0U;
    };
    const std::uint32_t reclaimable_text = reclaimable(decoder->text_kv.pool(), false);

    // The retained lanes' entitlements go back before the new one is taken: the pool's test
    // with them folded into the pages being replaced (device gate included).
    const auto can_replace = [](const PagedKVPool& pool, std::uint32_t old_pages,
                                std::uint32_t reclaimable_pages, std::uint32_t new_pages,
                                std::uint32_t extra = 0) {
        if (old_pages > pool.entitled_pages() ||
            reclaimable_pages > pool.entitled_pages() - old_pages) {
            return false;
        }
        return pool.can_replace_entitlement(old_pages + reclaimable_pages, new_pages, extra);
    };

    const SequenceState& sequence = sequences[lane];
    const std::uint32_t old_text  = sequence.kv ? sequence.kv->text.owned_entitlement() : 0;
    // M3-C: as in can_admit_lane, a new allocation's window charge (0 without one).
    const std::uint32_t window_charge = sequence.kv ? 0U : decoder->text_kv.pool().window_lane_charge_pages();
    if (!can_replace(decoder->text_kv.pool(), old_text, reclaimable_text,
                     plan.summary().admission.main_kv_pages, window_charge) ||
        !leaves_kv_watermark(lane, old_text, reclaimable_text,
                             plan.summary().admission.main_kv_pages + window_charge)) {
        return false;
    }

    const family::PagedKVCache* backend = backend_kv_cache();
    if (backend == nullptr) { return plan.summary().admission.backend_kv_pages == 0; }
    const std::uint32_t old_backend =
        sequence.kv && sequence.kv->backend ? sequence.kv->backend->owned_entitlement() : 0;
    return can_replace(backend->pool(), old_backend, reclaimable(backend->pool(), true),
                       plan.summary().admission.backend_kv_pages);
}

runtime::AdmissionResources ProgramImplCore::admission_capacity() const noexcept {
    const family::PagedKVCache* backend = backend_kv_cache();
    return runtime::AdmissionResources{
        .active_lanes     = max_concurrency,
        .main_kv_pages    = decoder->text_kv.pool().capacity_pages(),
        .backend_kv_pages = backend != nullptr ? backend->pool().capacity_pages() : 0U,
    };
}

runtime::PrefillStepResult ProgramImplCore::start_prefill_lane(std::uint32_t lane,
                                                               PreparedPromptData&& prompt,
                                                               RequestPlan&& plan,
                                                               runtime::TransientRegion transient,
                                                               bool defer_first_chunk) {
    if (lane >= max_concurrency) { throw std::out_of_range("request lane is out of range"); }
    SequenceState& sequence = sequences[lane];
    RequestControl& request = requests[lane];
    if (plan.impl_ == nullptr) { throw std::invalid_argument("request plan is empty"); }
    RequestPlanImpl& request_plan = *plan.impl_;
    if (request.lifecycle == Lifecycle::Prefilling || request.lifecycle == Lifecycle::Active ||
        request.lifecycle == Lifecycle::Pending) {
        throw std::logic_error("staged prefill requires a free request lane");
    }
    // Fixed for the request's lifetime, so it is read once here and staged per
    // round rather than looked up on the hot path.
    request.lora_slot         = request_plan.lora_slot;
    request.min_tokens        = request_plan.min_tokens;
    request.stop_barrier_count = request_plan.stop_barrier_count;
    request.resumed_tokens     = request_plan.resume ? request_plan.resume->generated_tokens : 0U;
    // Reply-phase sampler: the walk for the close token starts at the end of the request's own prompt, so a request
    // resumed after a KV preemption whose generated tokens already hold the close answers with the reply values from
    // its prefill's own draw on.
    request.reply = request_plan.reply;
    if (request.reply.pending()) {
        request.reply.frontier = prompt.token_ids.size() - std::min<std::size_t>(request.resumed_tokens,
                                                                                 prompt.token_ids.size());
        (void)request.reply.advance(prompt.token_ids);
    }
    request.text_kv_page_limit = request_plan.summary.on_demand_kv ? request_plan.text_kv_page_limit : 0U;
    request.backend_kv_page_limit =
        request_plan.summary.on_demand_kv ? request_plan.backend_kv_page_limit : 0U;

    const std::uint32_t prompt_tokens = static_cast<std::uint32_t>(prompt.token_ids.size());
    if (prompt_tokens != request_plan.summary.prompt_tokens ||
        (request_plan.vision.has_value() && !prompt.has_media())) {
        throw std::invalid_argument("request plan does not describe the prepared prompt");
    }
    if (prompt.identity.rewrite_checkpoint &&
        (prompt.identity.rewrite_checkpoint->frontier == 0 ||
         prompt.identity.rewrite_checkpoint->frontier > prompt_tokens)) {
        throw std::invalid_argument("prepared prompt has an invalid rewrite checkpoint");
    }
    const bool suffix_has_visual = std::any_of(
        prompt.token_types.begin() + static_cast<std::ptrdiff_t>(request_plan.reuse_base),
        prompt.token_types.end(), [](std::uint8_t type) { return type != 0; });
    if (suffix_has_visual != request_plan.vision.has_value()) {
        throw std::invalid_argument("request plan does not describe the prompt suffix modality");
    }
    if (request_plan.summary.transient_bytes != 0 &&
        (transient.data == nullptr || transient.size < request_plan.summary.transient_bytes ||
         transient.alignment < request_plan.summary.transient_alignment)) {
        throw std::invalid_argument("request transient region does not satisfy the plan");
    }
    if (request_plan.archived && request_plan.archived->tier && !request_plan.host_lease) {
        request_plan.host_lease = lease_host_snapshot(*request_plan.archived);
        if (!request_plan.host_lease) {
            if (prompt.has_media() || request_plan.gpu_prefix) {
                throw std::runtime_error("host tier snapshot became unavailable before prefill");
            }
            request_plan.archived.reset();
            request_plan.reuse                          = ReusePath::FullReset;
            request_plan.reuse_base                     = 0;
            request_plan.reusable_scores                = 0;
            request_plan.summary.host_restore           = false;
            request_plan.summary.reusable_prompt_tokens = 0;
            if (request_plan.rewrite_checkpoint_action == RewriteCheckpointAction::KeepExisting ||
                request_plan.rewrite_checkpoint_action == RewriteCheckpointAction::ReclassifyExisting ||
                request_plan.rewrite_checkpoint_action == RewriteCheckpointAction::DeferCapture) {
                if (prompt.identity.rewrite_checkpoint) {
                    request_plan.rewrite_checkpoint_action  = RewriteCheckpointAction::CaptureNew;
                    request_plan.rewrite_checkpoint_capture = *prompt.identity.rewrite_checkpoint;
                } else {
                    request_plan.rewrite_checkpoint_action = RewriteCheckpointAction::Drop;
                    request_plan.rewrite_checkpoint_capture.reset();
                }
            }
        }
    }
    if (request_plan.archived || request_plan.shared_prefix ||
        request_plan.reuse == ReusePath::FullReset ||
        request_plan.reuse_base < sequence.execution_frontier ||
        is_rewrite_checkpoint_restore(request_plan.reuse)) {
        const auto archive_started = std::chrono::steady_clock::now();
        archive_sequence(sequence);
        admit_trace_step("archive previous", lane, archive_started);
    }
    // This request is about to rewrite the lane's pages and state; a host-tier copy of what they
    // held (just taken, or a background one) runs first.
    disarm_dflash_doorbell_if_needed(io.dflash_decode, "admit");
    fence_lane_copies(lane);
    const auto restore_started = std::chrono::steady_clock::now();
    if (request_plan.device_prefix) { restore_gpu_prefix(sequence, request_plan); }
    else if (request_plan.shared_prefix) { restore_shared_prefix(sequence, request_plan); }
    else if (request_plan.archived) { restore_archived_sequence(sequence, request_plan); }
    if (request_plan.device_prefix || request_plan.shared_prefix || request_plan.archived) {
        if (sequence.lane < deferred_fold_columns.size() &&
            deferred_fold_columns[sequence.lane] != 0) {
            deferred_fold_columns[sequence.lane] = 0;
            deferred_fold_counts_dirty           = true;
            flush_deferred_fold_counts();
        }
    }
    admit_trace_step("restore prefix", lane, restore_started);
    if (request_plan.reuse == ReusePath::FullReset) { ++reuse_requests_none; }
    else if (request_plan.archived) { ++reuse_requests_host; reuse_tokens_host += request_plan.reuse_base; }
    else if (request_plan.shared_prefix) { ++reuse_requests_shared; reuse_tokens_shared += request_plan.reuse_base; }
    else { ++reuse_requests_gpu; reuse_tokens_gpu += request_plan.reuse_base; }
    if (host_tier_state) {
        auto& tier = *host_tier_state;
        if (request_plan.archived) { tier.lane_parent[lane] = request_plan.archived; }
        else if (request_plan.reuse != ReusePath::FullReset && !request_plan.shared_prefix && !request_plan.device_prefix) {
            tier.lane_parent[lane] = tier.lane_snapshot[lane];
        } else {
            tier.lane_parent[lane].reset();
        }
        tier.lane_snapshot[lane].reset();
        tier.lane_started[lane] = ++tier.clock;
    }
    sequence.target_only = request_plan.target_only;
    request.target_only = request_plan.target_only;
    request.gpu_prefix = request_plan.gpu_prefix;
    request.save_gpu_prefix = request_plan.save_gpu_prefix;
    request.gpu_storage = request_plan.gpu_storage;
    sequence.cacheable = request_plan.retain_prefix;
    // The adapter bytes this request's rounds run under; its plan was made against the same
    // (a swap moves the KV generation clock, and the executor re-plans on it).
    const std::uint64_t lora_generation = adapter_kv_generation(request_plan.lora_slot);
    if (request_plan.reuse != ReusePath::FullReset &&
        (!sequence.retained ||
         !family::detail::prefix_matches(prompt, sequence.ledger, sequence.prefix_identity,
                                          request_plan.reuse_base, request_plan.lora_slot, lora_generation))) {
        throw std::logic_error("planned resident prefix is no longer reusable");
    }
    // Re-seed DFlash ShortlistCtxRing on prefix-cache hits (VRAM / shared / Host / Disk) so
    // cached prompt prefixes populate the shortlist identically to cold prompt prefill.
    if (io.dflash_decode) {
        schedule::dflash_reset_suffix_lane(*io.dflash_decode, static_cast<std::int32_t>(sequence.lane));
    }
    if (request_plan.reuse != ReusePath::FullReset && request_plan.reuse_base > 0U &&
        speculative_backend == SpeculativeBackend::DFlash &&
        ((proposal_head == ProposalHead::Optimized && model.optimized_proposal.has_value()) ||
         (model.output_head.qdata != nullptr &&
          (model.output_head.qtype == QType::NVFP4 ||
           model.output_head.qtype == QType::NVFP4_A16)))) {
        const std::size_t n_base = std::min<std::size_t>(
            static_cast<std::size_t>(request_plan.reuse_base), sequence.ledger.size());
        if (n_base > 0U) {
            ops::detail::dflash_shortlist_note_tokens(
                model.output_head, sequence.ledger.data(), n_base, /*is_prompt=*/true);
        }
    }
    if (is_rewrite_checkpoint_restore(request_plan.reuse) &&
        (!sequence.rewrite_checkpoint.valid ||
         sequence.rewrite_checkpoint.frontier != request_plan.reuse_base ||
         request_plan.reuse != restore_path(sequence.rewrite_checkpoint.kind))) {
        throw std::logic_error("planned rewrite checkpoint is unavailable");
    }
    if (request_plan.rewrite_checkpoint_action == RewriteCheckpointAction::KeepExisting &&
        (!prompt.identity.rewrite_checkpoint || !sequence.rewrite_checkpoint.valid ||
         sequence.rewrite_checkpoint.kind != prompt.identity.rewrite_checkpoint->kind ||
         sequence.rewrite_checkpoint.frontier != prompt.identity.rewrite_checkpoint->frontier ||
         request_plan.reuse == ReusePath::FullReset ||
         !family::detail::prefix_matches(prompt, sequence.ledger, sequence.prefix_identity,
                                          sequence.rewrite_checkpoint.frontier,
                                          request_plan.lora_slot, lora_generation))) {
        throw std::logic_error("planned rewrite checkpoint retention is unavailable");
    }
    if (request_plan.rewrite_checkpoint_action == RewriteCheckpointAction::ReclassifyExisting &&
        (!prompt.identity.rewrite_checkpoint || !sequence.rewrite_checkpoint.valid ||
         sequence.rewrite_checkpoint.kind == prompt.identity.rewrite_checkpoint->kind ||
         sequence.rewrite_checkpoint.frontier != prompt.identity.rewrite_checkpoint->frontier ||
         request_plan.reuse == ReusePath::FullReset ||
         !family::detail::prefix_matches(prompt, sequence.ledger, sequence.prefix_identity,
                                          sequence.rewrite_checkpoint.frontier,
                                          request_plan.lora_slot, lora_generation))) {
        throw std::logic_error("planned rewrite checkpoint reclassification is unavailable");
    }
    if (request_plan.rewrite_checkpoint_action == RewriteCheckpointAction::CaptureNew &&
        (!request_plan.rewrite_checkpoint_capture || !prompt.identity.rewrite_checkpoint ||
         request_plan.rewrite_checkpoint_capture->kind !=
             prompt.identity.rewrite_checkpoint->kind ||
         request_plan.rewrite_checkpoint_capture->frontier !=
             prompt.identity.rewrite_checkpoint->frontier ||
         request_plan.rewrite_checkpoint_capture->frontier <= request_plan.reuse_base ||
         request_plan.rewrite_checkpoint_capture->frontier > prompt_tokens)) {
        throw std::logic_error("planned rewrite checkpoint capture is invalid");
    }
    // lumenfold vendor patch (PATCHES.md #24): with opt-in deferral the
    // frontier legitimately lies AHEAD of the reuse base (the capture is
    // skipped, not already-held); the invariant relaxes to "the prompt
    // still describes a checkpoint".
    static const bool defer_capture_enabled = [] {
        const char* env = std::getenv("LUMENFOLD_DEFER_REWRITE_CHECKPOINT");
        return env != nullptr && env[0] == '1';
    }();
    if (request_plan.rewrite_checkpoint_action == RewriteCheckpointAction::DeferCapture &&
        (!prompt.identity.rewrite_checkpoint ||
         (!defer_capture_enabled &&
          (request_plan.reuse == ReusePath::FullReset ||
           prompt.identity.rewrite_checkpoint->frontier > request_plan.reuse_base)))) {
        throw std::logic_error("planned rewrite checkpoint deferral is invalid");
    }

    const auto started       = Clock::now();
    const std::uint32_t base = request_plan.reuse_base;
    const std::uint32_t initial_mtp_extent =
        !request_plan.target_only && speculative_backend == SpeculativeBackend::Mtp
            && !request_plan.constraint ? std::min({draft_window,
                        request_plan.summary.effective_output_tokens > 1
                            ? request_plan.summary.effective_output_tokens - 2
                            : 0U,
                        capacity - prompt_tokens > 0 ? capacity - prompt_tokens - 1 : 0U})
            : 0U;
    request.prompt_scores.clear();
    if (request_plan.prompt_logprobs >= 0) {
        request.prompt_scores.assign(sequence.cached_scores.begin(), sequence.cached_scores.begin() + request_plan.reusable_scores);
        for (auto& score : request.prompt_scores) {
            if (score.top.size() > std::size_t(request_plan.prompt_logprobs)) score.top.resize(request_plan.prompt_logprobs);
        }
        request.prompt_scores.resize(prompt_tokens);
    }
    sequence.cached_scores.resize(request_plan.reusable_scores);
    request.lifecycle = Lifecycle::Empty;
    sequence.retained = false;
    try {
        ensure_lane_state(lane);
        if (request_plan.reuse == ReusePath::FullReset) {
            sequence.kv.reset();
            ordered_reset(sequence);
            sequence.ledger.clear();
            sequence.text_kv_valid = 0;
            sequence.mtp_kv_valid  = 0;
            reserve_sequence_kv(sequence, request_plan.text_kv_page_entitlement,
                                request_plan.backend_kv_page_entitlement);
        } else if (request_plan.reuse == ReusePath::AppendAtFrontier) {
            static const bool reuse_trace = std::getenv("LUMENFOLD_REUSE_TRACE") != nullptr;
            if (reuse_trace) {
                std::fprintf(stderr,
                             "reuse-trace: begin-append lane %u base %u prompt %u kv_valid %u\n",
                             sequence.lane, base, prompt_tokens, sequence.text_kv_valid);
            }
            if (!sequence.kv) {
                throw std::logic_error("resident prefix has no KV allocation bundle");
            }
            if (sequence.text_kv_valid < base) {
                throw std::logic_error("resident Text KV is shorter than the append frontier");
            }
            if (!request_plan.target_only && speculative_backend == SpeculativeBackend::Mtp) {
                const std::uint32_t mtp_base = base == 0 ? 0 : base - 1;
                if (!request_plan.prepare_mtp || sequence.mtp_kv_valid < mtp_base) {
                    throw std::logic_error("resident MTP KV is shorter than the bridge frontier");
                }
                sequence.mtp_kv_valid = mtp_base;
            } else if (!request_plan.target_only && speculative_backend == SpeculativeBackend::DFlash &&
                       sequence.dflash_context_frontier != base) {
                throw std::logic_error("resident DFlash context is not at the append frontier");
            }
            const std::uint32_t append_lane = sequence.lane;
            settle_deferred_folds(std::span<const std::uint32_t>(&append_lane, 1));
            trim_sequence_kv(sequence, base, backend_kv_valid(sequence));
            resize_sequence_kv_entitlement(sequence, request_plan.text_kv_page_entitlement,
                                           request_plan.backend_kv_page_entitlement);
            sequence.text_kv_valid = base;
            sequence.ledger.resize(base);
        } else if (is_rewrite_checkpoint_restore(request_plan.reuse)) {
            if (!sequence.kv || sequence.text_kv_valid < base) {
                throw std::logic_error("resident rewrite checkpoint has no complete KV allocation");
            }
            sequence.text_kv_valid = base;
            if (!request_plan.target_only && speculative_backend == SpeculativeBackend::Mtp) {
                const std::uint32_t mtp_base = base == 0 ? 0 : base - 1;
                if (!request_plan.prepare_mtp || sequence.mtp_kv_valid < mtp_base) {
                    throw std::logic_error(
                        "rewrite-checkpoint MTP KV is shorter than the bridge frontier");
                }
                sequence.mtp_kv_valid = mtp_base;
            } else if (!request_plan.target_only && speculative_backend == SpeculativeBackend::DFlash) {
                if (!dflash || (dflash->full && !sequence.kv->backend) || sequence.dflash_context_frontier < base) {
                    throw std::logic_error("planned DFlash rewrite checkpoint is unavailable");
                }
                dflash->restore_rewrite_checkpoint(static_cast<std::int32_t>(sequence.lane),
                                                   device.stream);
                sequence.dflash_context_frontier = base;
            }
            trim_sequence_kv(sequence, base, backend_kv_valid(sequence));
            resize_sequence_kv_entitlement(sequence, request_plan.text_kv_page_entitlement,
                                           request_plan.backend_kv_page_entitlement);
            if (sequence.lane < deferred_fold_columns.size() &&
                deferred_fold_columns[sequence.lane] != 0) {
                deferred_fold_columns[sequence.lane] = 0;
                deferred_fold_counts_dirty           = true;
                flush_deferred_fold_counts();
            }
            decoder->copy_state_slot(
                LinearStateSlots::rewrite_checkpoint_state_slot(sequence.lane, max_concurrency),
                LinearStateSlots::current_state_slot(sequence.lane, max_concurrency),
                device.stream);
            if (base == prompt_tokens) { copy_tail(sequence, sequence.rewrite_checkpoint_hidden); }
            sequence.ledger.resize(base);
        } else {
            throw std::logic_error("request plan has an invalid prefix reuse path");
        }

        trim_sequence_kv(sequence, base, backend_kv_valid(sequence));
        bind_sequence_kv(sequence);
        const std::uint32_t backend_materialized =
            !request_plan.target_only && speculative_backend == SpeculativeBackend::Mtp
                ? std::min(capacity,
                           prompt_tokens + (initial_mtp_extent == 0 ? 0U : initial_mtp_extent - 1U))
            : !request_plan.target_only && speculative_backend == SpeculativeBackend::DFlash ? prompt_tokens
                                                                : 0U;
        materialize_sequence_kv(sequence, prompt_tokens, backend_materialized);
        request.prompt_logprobs = request_plan.prompt_logprobs;
        request.top_logprobs = request_plan.top_logprobs;
        request.capture_routing = routing_capture_enabled && request_plan.capture_routing;
        request.routed_rows.clear();
        if (request.capture_routing) {
            // Prompt tokens served from a reused prefix were not run: their rows stay -1.
            request.routed_rows.assign(static_cast<std::size_t>(prompt_tokens) * routing_layers *
                                           routing_top_k, std::int16_t{-1});
        }
        request.next_token_candidates = request_plan.next_token_candidates;
        request.next_token_logits.clear();
        request.cache_prompt = request_plan.cache_prompt;
        request.completion_scores.clear();
        if (request_plan.resume) { request.completion_scores = request_plan.resume->completion_scores; }
        request.constraint = request_plan.constraint ? request_plan.constraint->create_state() : nullptr;
        // A resumed request's grammar state starts at its own prompt's end and replays the
        // tokens it generated before it was preempted (update_constraint walks the ledger).
        request.constraint_frontier = prompt_tokens - request.resumed_tokens;
        request.token_bitmask_host.clear();
        request.logit_bias_host.clear();
        if (!request_plan.logit_bias.empty()) {
            request.logit_bias_host.resize(cfg.token_domain, 0.0F);
            for (const auto& [token, bias] : request_plan.logit_bias) {
                request.logit_bias_host[token] = bias;
            }
            Tensor bias = logit_bias.slice(1, static_cast<std::int32_t>(sequence.lane), 1);
            CUDA_CHECK(cudaMemcpyAsync(bias.data, request.logit_bias_host.data(), bias.bytes(),
                                       cudaMemcpyHostToDevice, device.stream));
            request_plan.sampling.logit_bias = static_cast<const float*>(bias.data);
        }
        // The token a resumed request's prefill samples is the one its next decode step would
        // have drawn; it takes that step's RNG key (SamplingConfig::continue_decode_key).
        request_plan.sampling.continue_decode_key = request_plan.resume ? 1 : 0;
        install_sampling(sequence, request, request_plan.sampling);
        if (request_plan.resume && request.sampling_host.token_counts != nullptr &&
            request_plan.resume->token_counts.size() == static_cast<std::size_t>(cfg.token_domain)) {
            // The penalties go on counting what this request generated before it was preempted.
            // Pageable source: the copy is staged before this returns.
            CUDA_CHECK(cudaMemcpyAsync(request.sampling_host.token_counts,
                                       request_plan.resume->token_counts.data(),
                                       request_plan.resume->token_counts.size() * sizeof(std::int32_t),
                                       cudaMemcpyHostToDevice, device.stream));
        }
        sequence.rope_delta = prompt.rope_delta;
        set_device_i32(io.rope_delta, sequence.rope_delta);

        // Prefill CUDA graphs (PATCHES.md #27): graph prompts compute their GDN/conv state in
        // the shared scratch slot so captured bodies stay lane-independent. The scratch is
        // owned per CHUNK, not per prompt: every graph chunk restores lane→scratch before it
        // runs and saves scratch→lane after (advance_prefill and the mixed round below).
        // Seeding once at begin was the cross-request leak of 2026-08-29: with two staged
        // prompts in flight, the other prompt's chunks ran the scratch between this prompt's
        // begin and its first chunk, so the chunk started from the other prompt's recurrent
        // state — the "capital of France in a primes answer" blends, and (through an eager
        // mixed continuation reading the lane slot instead) the invalid-UTF-8 crashes.
        const bool prefill_uses_graph = prefill_graphs.has_value() &&
                                        (speculative_backend == SpeculativeBackend::None ||
                                         (speculative_backend == SpeculativeBackend::DFlash && !pipeline_stage()) ||
                                         request_plan.target_only) &&
                                        !request_plan.gpu_prefix && !request_plan.save_gpu_prefix &&
                                        !request_plan.vision && !request_plan.prepare_mtp && !prompt.has_media() &&
                                        base < prompt_tokens;

        bool checkpoint_allowed_by_concurrency = true;
        if (request_plan.rewrite_checkpoint_action == RewriteCheckpointAction::CaptureNew) {
            const std::uint32_t max_ckpt_conc = checkpoint_max_concurrency();
            if (max_ckpt_conc > 0U) {
                std::uint32_t running_lanes = 0U;
                for (std::uint32_t i = 0; i < max_concurrency; ++i) {
                    if (i == sequence.lane) { continue; }
                    const Lifecycle st = requests[i].lifecycle;
                    if (st == Lifecycle::Prefilling || st == Lifecycle::Active ||
                        st == Lifecycle::Pending) {
                        ++running_lanes;
                    }
                }
                checkpoint_allowed_by_concurrency = running_lanes < max_ckpt_conc;
            }
        }
        if (request_plan.rewrite_checkpoint_action == RewriteCheckpointAction::CaptureNew &&
            (!checkpoint_allowed_by_concurrency || !acquire_rewrite_checkpoint(sequence))) {
            request_plan.rewrite_checkpoint_capture.reset();
            request_plan.rewrite_checkpoint_action = RewriteCheckpointAction::DeferCapture;
        }
        if (request_plan.rewrite_checkpoint_action == RewriteCheckpointAction::Drop) {
            decoder->release_checkpoint(sequence.lane);
        } else if (decoder->has_checkpoint(sequence.lane)) {
            checkpoint_last_use[sequence.lane] = ++checkpoint_clock;
        }
        if (request_plan.rewrite_checkpoint_action == RewriteCheckpointAction::Drop ||
            request_plan.rewrite_checkpoint_action == RewriteCheckpointAction::CaptureNew) {
            sequence.rewrite_checkpoint = {};
        } else if (request_plan.rewrite_checkpoint_action ==
                   RewriteCheckpointAction::ReclassifyExisting) {
            sequence.rewrite_checkpoint.kind = prompt.identity.rewrite_checkpoint->kind;
        }
        request.timings            = {};
        request.pending            = {};
        sequence.mtp_draft_count   = 0;
        sequence.dspark_stats      = {};
        sequence.tail_hidden_valid = base == prompt_tokens && sequence.tail_hidden_valid;
        sequence.ledger.assign(prompt.token_ids.begin(), prompt.token_ids.end());
        sequence.prefix_identity.assign(prompt, request_plan.lora_slot, lora_generation);
        if (io.dflash_decode) {
            schedule::dflash_invalidate_suffix_lane(*io.dflash_decode, sequence.lane);
        }



        if (request_plan.vision) {
            std::vector<bool> used(prompt.media_payloads.size(), false);
            for (const VisionUseSpan& use : request_plan.vision->uses) {
                if (use.item_index >= used.size()) {
                    throw std::logic_error("Vision plan references a missing media payload");
                }
                used[use.item_index] = true;
            }
            for (std::size_t i = 0; i < used.size(); ++i) {
                if (!used[i]) { prompt.media_payloads[i].reset(); }
            }
        }
        if (prompt.has_media() && !request_plan.vision) { prompt.release_all_media_payloads(); }

        // Snapshot admission and prefix-cache settings must not select different
        // recurrent arithmetic. Use the global layer schedule so pipeline stages
        // choose identical boundaries, including a stage holding only attention.
        bool recurrent = cfg.ple_ngram > 0;
        for (int layer = 0; layer < cfg.layers; ++layer) {
            recurrent = recurrent || !cfg.layer_attends(layer);
        }
        const std::optional<std::uint32_t> recurrent_boundary =
            recurrent && prompt.identity.rewrite_checkpoint
                ? std::optional<std::uint32_t>(prompt.identity.rewrite_checkpoint->frontier)
                : std::nullopt;
        RequestControl::Prefill prefill{
            .prompt                     = std::move(prompt),
            .vision_plan                = std::move(request_plan.vision),
            .vision                     = nullptr,
            .transient                  = transient,
            .rewrite_checkpoint_capture = request_plan.rewrite_checkpoint_capture,
            .recurrent_boundary         = recurrent_boundary,
            .base                       = base,
            .cursor                     = base,
            .prompt_tokens              = prompt_tokens,
            .initial_mtp_extent         = initial_mtp_extent,
            .elapsed_seconds            = 0.0,
            .prepare_mtp                = request_plan.prepare_mtp,
            .use_graph                  = prefill_uses_graph,
            .reuse                      = request_plan.reuse,
            .mtp_bridge                 = request_plan.mtp_bridge,
        };
        request.prefill.emplace(std::move(prefill));
        auto& staged = *request.prefill;
        staged.shared_restore = request_plan.shared_prefix != nullptr;
        staged.page_hashes    = request_plan.page_hashes;
        if (request_plan.page_hashes && shared_prefix_slots != 0 && !request_plan.target_only) {
            plan_shared_prefix_capture(staged, *request_plan.page_hashes);
        }
        if (request_plan.media_budget && !staged.vision_plan) {
            // This lane reuses the image. The pages were held in case another lane had to encode.
            request_plan.media_budget->release();
        }
        if (staged.vision_plan) {
            staged.media_budget = request_plan.media_budget;
            // Growth no longer preempts a running lane, so the encode hole does not have to
            // survive decode for a later recompute. A forced preemption prefills again and
            // holds a new hole then. Release once the image tokens are in the residual.
            WorkspaceArena* encode_workspace = &work;
            runtime::TransientRegion region  = staged.transient;
            if (staged.media_budget && staged.media_budget->base != nullptr) {
                if (staged.media_budget->workspace_bytes != 0) {
                    staged.media_workspace.emplace(DeviceSpan{
                        staged.media_budget->base, staged.media_budget->workspace_bytes});
                    encode_workspace = &*staged.media_workspace;
                }
                region = runtime::TransientRegion{
                    static_cast<std::byte*>(staged.media_budget->base) +
                        staged.media_budget->transient_offset,
                    staged.media_budget->transient_bytes, 256};
            }
            if (encode_workspace == &work) {
                mark_workspace_usage(workspace_plan.vision_encode);
            } else {
                workspace_logical_peak_bytes =
                    std::max(workspace_logical_peak_bytes, workspace_plan.vision_encode);
            }
            staged.vision = std::make_unique<schedule::VisionPrefillSession>(
                device, model, *encode_workspace, staged.prompt, *staged.vision_plan, region,
                &vision_output_cache);
        }
        staged.elapsed_seconds = std::chrono::duration<double>(Clock::now() - started).count();
        // lumenfold vendor patch (PATCHES.md #23): segment timing probe.
        if (std::getenv("LUMENFOLD_PREFILL_TIMING") != nullptr) {
            std::fprintf(stderr, "prefill-timing: staging %.3f ms\n",
                         staged.elapsed_seconds * 1e3);
        }
        request.lifecycle      = Lifecycle::Prefilling;
        // A reused prefix's MTP bridge is one head column: it runs here, and the suffix after
        // it then rides the decode rounds as a fresh prompt does, instead of prefilling alone
        // at admission while every running lane waits for it (a multi-second stall for a long
        // suffix). LUMENFOLD_MTP_REUSE_MIXED=0 keeps the classic order below.
        static const bool reuse_mixed = [] {
            const char* value = std::getenv("LUMENFOLD_MTP_REUSE_MIXED");
            return value == nullptr || std::strcmp(value, "0") != 0;
        }();
        if (reuse_mixed && defer_first_chunk && staged.mtp_bridge == MtpBridgeMode::BeforeSuffix &&
            !pipeline_stage() && !staged.vision && request.prompt_logprobs < 0) {
            (void)advance_prefill(sequence, request, true);
        }
        // Deferred first chunk (PATCHES.md #30): leave the staged prefill to
        // the executor loop so it can ride a mixed round with the active
        // decode lanes -- or, for a shape no mixed round takes, a lone prefill
        // step. A draft-head prompt defers too: on a pipeline the deferred path
        // is the one that respects stage ownership, and a first chunk run at
        // admission shares a stage's boundary buffers with whatever round is in
        // flight there. A bridge the block above did not run (a pipeline stage, an image
        // prompt, prompt logprobs, or LUMENFOLD_MTP_REUSE_MIXED=0) keeps the classic order.
        if (defer_first_chunk &&
            ((pipeline_stage() && !request_plan.target_only && speculative_backend == SpeculativeBackend::DFlash) ||
             (staged.mtp_bridge == MtpBridgeMode::None && staged.cursor < staged.prompt_tokens))) {
            return runtime::PrefillStepResult{
                .summary = runtime::BeginSummary{.prompt_tokens        = staged.prompt_tokens,
                                                 .reused_prompt_tokens = staged.base,
                                                 .prefix_reuse_path    = reported_reuse(staged)},
                .processed_prompt_tokens = 0};
        }
        return advance_prefill(sequence, request);
    } catch (...) {
        try {
            device.synchronize();
        } catch (...) {}
        clear_lane(sequence, request);
        throw;
    }
}

runtime::PrefillStepResult ProgramImplCore::advance_prefill_lane(std::uint32_t lane) {
    if (lane >= max_concurrency) { throw std::out_of_range("request lane is out of range"); }
    return advance_prefill(sequences[lane], requests[lane]);
}

void ProgramImplCore::replace_pending_tokens(std::span<const std::uint32_t> lanes,
                                             std::span<const TokenId> tokens) {
    if (lanes.size() != tokens.size()) {
        throw std::invalid_argument("pending token replacement has inconsistent membership");
    }
    for (std::size_t i = 0; i < lanes.size(); ++i) {
        const std::uint32_t lane = lanes[i];
        if (lane >= max_concurrency) { throw std::out_of_range("request lane is out of range"); }
        RequestControl& request = requests[lane];
        SequenceState& sequence = sequences[lane];
        if ((request.pending.kind != PendingKind::Begin && request.pending.kind != PendingKind::Ordinary) ||
            request.pending.produced != 1 || sequence.ledger.empty()) {
            throw std::logic_error("pending token replacement needs one pending token on the lane");
        }
        sequence.ledger.back() = tokens[i];
    }
}

void ProgramImplCore::resolve_prefill_lane(std::uint32_t lane, bool terminal) {
    if (lane >= max_concurrency) { throw std::out_of_range("request lane is out of range"); }
    if (requests[lane].pending.kind != PendingKind::Begin) {
        throw std::logic_error("resolve_prefill_lane requires a pending prefill token");
    }
    resolve_non_speculative_pending(sequences[lane], requests[lane], 1, terminal);
}

void ProgramImplCore::resolve_pending_batch(std::span<const std::uint32_t> lanes,
                                            std::span<const std::uint32_t> accepted_tokens,
                                            std::span<const std::uint8_t> terminal,
                                            std::span<const std::uint8_t> cancelled) {
    if (lanes.empty() || lanes.size() > batch_capacity || accepted_tokens.size() != lanes.size() ||
        terminal.size() != lanes.size() || cancelled.size() != lanes.size()) {
        throw std::invalid_argument("pending batch resolution has inconsistent membership");
    }

    if (speculative_backend == SpeculativeBackend::None) {
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            const std::uint32_t lane = lanes[row];
            if (lane >= max_concurrency || requests[lane].lifecycle != Lifecycle::Pending ||
                requests[lane].pending.kind != PendingKind::Ordinary) {
                throw std::logic_error("ordinary pending batch no longer matches Program state");
            }
            if (cancelled[row]) {
                clear_lane(sequences[lane], requests[lane]);
            } else {
                resolve_non_speculative_pending(sequences[lane], requests[lane],
                                                accepted_tokens[row], terminal[row] != 0);
            }
        }
        return;
    }

    if (!replay_records && !model.gdn_layers.empty()) {
        throw std::logic_error("speculative pending batch has no ReplaySSM records");
    }

    std::array<ops::GdnReplayFoldRow, kMaximumBatchColumns> fold_rows{};
    std::array<std::int32_t, kMaximumBatchColumns> hidden_selectors{};
    bool needs_hidden_correction = false;
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        const std::uint32_t lane = lanes[row];
        if (lane >= max_concurrency || requests[lane].lifecycle != Lifecycle::Pending ||
            requests[lane].pending.kind != PendingKind::Speculative) {
            throw std::logic_error("speculative pending batch no longer matches Program state");
        }
        const PendingCandidate& pending = requests[lane].pending;
        const SequenceState& sequence   = sequences[lane];
        if (sequence.execution_frontier != pending.base_E ||
            sequence.ledger_frontier != pending.base_S ||
            sequence.ledger.size() != pending.base_S ||
            sequence.prefix_identity.size() != pending.base_S ||
            sequence.text_kv_valid != pending.base_E ||
            (speculative_backend == SpeculativeBackend::Mtp &&
             sequence.mtp_kv_valid != pending.base_E) ||
            (speculative_backend == SpeculativeBackend::DFlash &&
             sequence.dflash_context_frontier != pending.base_E)) {
            throw std::logic_error("speculative pending row is not at its recorded base");
        }
        const std::uint32_t committed = cancelled[row] ? 0U : accepted_tokens[row];
        if ((cancelled[row] && accepted_tokens[row] != 0) ||
            (!cancelled[row] && (committed == 0 || committed > pending.produced ||
                                 (!terminal[row] && committed != pending.produced)))) {
            throw std::logic_error("speculative pending row has an invalid committed prefix");
        }
        fold_rows[row] = ops::GdnReplayFoldRow{
            .linear_state_slot = LinearStateSlots::current_state_slot(lane, max_concurrency),
            // A narrow round updated its state in place and recorded nothing: zero columns,
            // which the fold treats as a strict no-op for the row.
            .commit_columns    = pending.in_place_state ? 0 : static_cast<std::int32_t>(committed),
        };
        const bool partial_terminal =
            !cancelled[row] && terminal[row] && committed < pending.produced;
        hidden_selectors[row] =
            static_cast<std::int32_t>(partial_terminal ? committed - 1U : pending.produced - 1U);
        needs_hidden_correction = needs_hidden_correction || partial_terminal;
    }

    // A round that ran narrow updated its state in place and left nothing to fold; a round
    // of only such rows enqueues no fold and waits for nothing.
    bool anything_to_fold = false;
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        anything_to_fold = anything_to_fold || fold_rows[row].commit_columns > 0;
    }
    // A lane that goes on decoding keeps its accepted transitions for its next verify, which
    // reads its state anyway and applies them first: the round then reads the recurrent state
    // once rather than twice. A finishing or cancelled lane folds now; its state is what a
    // later turn reuses. Every row's count is set here, so a verify never sees a stale one.
    const bool defer = replay_records && replay_records->defers_fold();
    std::array<ops::GdnReplayFoldRow, kMaximumBatchColumns> fold_now{};
    std::array<ops::GdnReplayFoldRow, kMaximumBatchColumns> fold_later{};
    bool anything_now = false, anything_later = false;
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        fold_now[row]   = fold_rows[row];
        fold_later[row] = {fold_rows[row].linear_state_slot, 0};
        if (defer && fold_rows[row].commit_columns > 0 && !cancelled[row] && !terminal[row]) {
            fold_later[row]             = fold_rows[row];
            fold_now[row].commit_columns = 0;
        }
        anything_now   = anything_now || fold_now[row].commit_columns > 0;
        anything_later = anything_later || fold_later[row].commit_columns > 0;
        if (defer) {
            deferred_fold_columns.at(lanes[row]) = fold_later[row].commit_columns;
            deferred_fold_counts_dirty           = true;
        }
    }
    const auto tail_started = Clock::now();
    bool any_terminal_dflash_append = false;
    if (speculative_backend == SpeculativeBackend::DFlash) {
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            if (!cancelled[row] && terminal[row]) {
                any_terminal_dflash_append = true;
                break;
            }
        }
    }
    const bool resolve_enqueues_stream =
        (anything_now && static_cast<bool>(replay_records)) || anything_later ||
        (defer && deferred_fold_counts_dirty) || (io.visit_records_old != nullptr) ||
        (anything_to_fold && !decoder->ple.empty() && decoder->ple.spec.snapshot_width > 0) ||
        (needs_hidden_correction && stage_holds_head()) || any_terminal_dflash_append;
    if (resolve_enqueues_stream) {
        // Must disarm a persistent While doorbell BEFORE enqueuing any work onto device.stream,
        // otherwise those kernels/copies queue behind the While loop instead of running before the
        // next doorbell ring.
        disarm_dflash_doorbell_if_needed(io.dflash_decode, "resolve");
    }
    try {
        if (anything_now && replay_records) {
            ops::gdn_replay_fold(*replay_records, decoder->linear_attention.all_layers_view(),
                                 std::span<const ops::GdnReplayFoldRow>(fold_now.data(), lanes.size()),
                                 device.stream);
        }
        if (anything_later) {
            ops::gdn_replay_stash(*replay_records, decoder->linear_attention.all_layers_view(),
                                  std::span<const ops::GdnReplayFoldRow>(fold_later.data(), lanes.size()),
                                  device.stream);
        }
        if (defer) { flush_deferred_fold_counts(); }
        // A visit-schedule target's conv state: every row that ran a verify (not a narrow, in-place
        // round) becomes the last 3 of [state before the round | its committed inputs].
        if (io.visit_records_old != nullptr) {
            std::array<ops::InklingConvFoldRow, kMaximumBatchColumns> visit_rows{};
            std::size_t visit_count = 0;
            for (std::size_t row = 0; row < lanes.size(); ++row) {
                if (requests[lanes[row]].pending.in_place_state) { continue; }
                visit_rows[visit_count++] = ops::InklingConvFoldRow{
                    .row = static_cast<std::int32_t>(row), .slot = fold_rows[row].linear_state_slot,
                    .committed = static_cast<std::int32_t>(cancelled[row] ? 0U : accepted_tokens[row])};
            }
            const auto& conv = decoder->linear_attention.conv;
            const ops::InklingConvPool pool{
                conv.front().data,
                conv.size() > 1 ? (static_cast<const std::byte*>(conv[1].data) -
                                   static_cast<const std::byte*>(conv[0].data)) / 2 : 0,
                decoder->linear_attention.conv_slot_stride_elements(),
                static_cast<std::int32_t>(conv.size())};
            ops::inkling_conv_fold(pool, std::span<const ops::InklingConvFoldRow>(visit_rows.data(), visit_count),
                                   ops::InklingConvRecords{io.visit_records_old, io.visit_records_inputs,
                                                           io.visit_records_visits, io.visit_records_width,
                                                           io.visit_records_batch},
                                   device.stream);
        }
        // The n-gram PLE layer wrote its state from the round's last column, rejected drafts
        // included; its snapshots hold the state after each column, and the committed prefix's
        // last one is what the next round must start from.
        if (anything_to_fold && !decoder->ple.empty() && decoder->ple.spec.snapshot_width > 0) {
            for (std::size_t row = 0; row < lanes.size(); ++row) {
                if (fold_rows[row].commit_columns > 0) {
                    decoder->ple.commit_snapshot(fold_rows[row].linear_state_slot,
                                                 fold_rows[row].commit_columns - 1, device.stream);
                }
            }
        }

        // The correction re-selects a column of the round's device frame, which only the
        // stage with the head filled -- and which matters only there, where the tail hidden
        // is read.
        if (needs_hidden_correction && stage_holds_head()) {
            const auto batch = static_cast<std::int32_t>(lanes.size());
            Tensor selector_tensor;
            Tensor hidden;
            Tensor selected;
            Tensor destinations;
            if (speculative_backend == SpeculativeBackend::Mtp && io.mtp_decode) {
                family::MtpDecodeState& frame = *io.mtp_decode;
                selector_tensor                = frame.current_extents.slice(0, 0, batch);
                hidden                         = frame.target_hidden.slice(2, 0, batch);
                selected     = frame.target_continuation_hidden.slice(1, 0, batch);
                destinations = frame.lanes.slice(0, 0, batch);
            } else if (speculative_backend == SpeculativeBackend::DFlash && io.dflash_decode) {
                family::DFlashDecodeState& frame = *io.dflash_decode;
                selector_tensor                   = frame.proposal_extents.slice(0, 0, batch);
                hidden                            = frame.target_hidden.slice(2, 0, batch);
                selected     = frame.target_continuation_hidden.slice(1, 0, batch);
                destinations = frame.lanes.slice(0, 0, batch);
            } else {
                throw std::logic_error("partial speculative commit has no target frame");
            }
            CUDA_CHECK(cudaMemcpyAsync(selector_tensor.data, hidden_selectors.data(),
                                       lanes.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice,
                                       device.stream));
            ops::speculative_select_accepted_hidden(hidden, selector_tensor, selected,
                                                    device.stream);
            ops::scatter(selected, destinations, tail_hidden_store, device.stream);
        }

        bool appended_dflash_context = false;
        if (speculative_backend == SpeculativeBackend::DFlash) {
            std::array<std::uint32_t, kMaximumBatchColumns> append_lanes{};
            std::array<std::uint32_t, kMaximumBatchColumns> append_starts{};
            std::array<std::uint32_t, kMaximumBatchColumns> append_counts{};
            std::size_t append_size = 0;
            for (std::size_t row = 0; row < lanes.size(); ++row) {
                if (!cancelled[row] && terminal[row]) {
                    append_lanes[append_size]  = lanes[row];
                    append_starts[append_size] = requests[lanes[row]].pending.base_E;
                    append_counts[append_size] = accepted_tokens[row];
                    ++append_size;
                }
            }
            if (append_size != 0) {
                appended_dflash_context = true;
                enqueue_dflash_context_append(
                    std::span<const std::uint32_t>(append_lanes.data(), append_size),
                    std::span<const std::uint32_t>(append_starts.data(), append_size),
                    std::span<const std::uint32_t>(append_counts.data(), append_size));
            }
        }

        // Only sync on active DFlash rounds when a host-staged buffer (dflash_host_ingress or
        // hidden_selectors) was touched or immediate fold ran; steady-state stash/PLE snapshot
        // commits stay stream-ordered before the next round launch on device.stream.
        const bool did_immediate_fold =
            (anything_now && static_cast<bool>(replay_records)) ||
            (io.visit_records_old != nullptr);
        const bool need_resolve_sync =
            needs_hidden_correction || appended_dflash_context ||
            (speculative_backend == SpeculativeBackend::DFlash ? did_immediate_fold : anything_to_fold);
        if (need_resolve_sync) {
            if (speculative_backend == SpeculativeBackend::DFlash && io.dflash_decode) {
                schedule::dflash_disarm_doorbell_for_frame(*io.dflash_decode);
            }
            device.synchronize();
        }
        work.reset();
    } catch (...) {
        disarm_dflash_doorbell_if_needed(io.dflash_decode);
        try {
            device.synchronize();
        } catch (...) {}
        work.reset();
        for (const std::uint32_t lane : lanes) {
            if (lane < max_concurrency) { clear_lane(sequences[lane], requests[lane]); }
        }
        throw;
    }

    const double tail_seconds = std::chrono::duration<double>(Clock::now() - tail_started).count();
    if (adaptive_dflash && !dflash_measurement_cold) {
        std::uint32_t frontier = 0;
        bool complete = true;
        std::array<std::uint32_t, kMaximumBatchColumns> obs_accepted_drafts{};
        std::array<std::uint32_t, kMaximumBatchColumns> obs_drafted_extents{};
        std::array<std::uint8_t, kMaximumBatchColumns> obs_eos_truncated{};
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            // Terminal rounds count too: EOS-truncated rows are marked right-censored
            // so the survival curve remains unbiased while short answers still calibrate.
            complete = complete && !cancelled[row];
            const PendingCandidate& pending = requests[lanes[row]].pending;
            const std::uint32_t committed   = accepted_tokens[row];
            obs_accepted_drafts[row]        = committed > 0U ? committed - 1U : 0U;
            obs_drafted_extents[row]        = pending.drafted_extent;
            obs_eos_truncated[row] =
                (terminal[row] != 0U && committed < pending.produced) ? 1U : 0U;
            frontier = std::max(frontier, pending.base_E);
        }
        if (complete) {
            adaptive_dflash->observe_round(
                static_cast<std::uint32_t>(lanes.size()), frontier, active_dflash_window,
                std::chrono::duration<double>(Clock::now() - dflash_measurement_started).count(),
                std::span<const std::uint32_t>(obs_accepted_drafts.data(), lanes.size()),
                std::span<const std::uint32_t>(obs_drafted_extents.data(), lanes.size()),
                std::span<const std::uint8_t>(obs_eos_truncated.data(), lanes.size()),
                dflash_measurement_mixed);
        }
    }

    try {
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            SequenceState& sequence = sequences[lanes[row]];
            RequestControl& request = requests[lanes[row]];
            if (cancelled[row]) {
                clear_lane(sequence, request);
                continue;
            }

            const PendingCandidate pending = request.pending;
            const std::uint32_t committed  = accepted_tokens[row];
            if constexpr (family::dspark_capable<Variant>()) {
                if (adaptive_dflash && dspark_k_policy(cfg) == 2 && speculative_backend == SpeculativeBackend::DFlash) {
                    sequence.dspark_stats.observe(committed, kDSparkStatsDecay);
                }
            }
            // Each lane keeps its decision; another round may already be copying into
            // the shared egress.
            const TokenId* token_base = request.outcome.licensed_tokens.data();
            sequence.ledger.insert(sequence.ledger.end(), token_base, token_base + committed);
            sequence.prefix_identity.append_generated(committed, sequence.rope_delta);
            sequence.execution_frontier = pending.base_E + committed;
            sequence.ledger_frontier    = pending.base_S + committed;
            sequence.text_kv_valid      = sequence.execution_frontier;
            sequence.tail_hidden_valid  = true;

            if (speculative_backend == SpeculativeBackend::Mtp) {
                sequence.mtp_kv_valid = sequence.execution_frontier;
                if (terminal[row]) {
                    sequence.mtp_draft_count = 0;
                } else {
                    const std::int32_t next  = request.outcome.next_extent;
                    sequence.mtp_draft_count = static_cast<std::uint32_t>(next);
                    for (std::uint32_t step = 0; step < sequence.mtp_draft_count; ++step) {
                        sequence.mtp_drafts[step] = request.outcome.next_drafts[step];
                    }
                }
            } else {
                const bool dflash_synced_in_place =
                    speculative_backend == SpeculativeBackend::DFlash &&
                    !family::dspark_drafter<Variant>(cfg) && stage_holds_head() &&
                    !pipeline_stage();
                sequence.dflash_context_frontier =
                    (terminal[row] || dflash_synced_in_place) ? sequence.execution_frontier
                                                              : pending.base_E;
            }

            if (terminal[row] || speculative_backend != SpeculativeBackend::DFlash) {
                trim_sequence_kv(sequence, sequence.text_kv_valid, backend_kv_valid(sequence));
            } else {
                // Keep up to 1 speculative lookahead KV page (+64 tokens) mapped during active
                // DFlash decode so crossing every 64-token page boundary does not free/re-map the
                // same page and disarm the persistent While doorbell on consecutive rounds.
                const std::uint32_t mapped_tokens =
                    sequence.kv
                        ? static_cast<std::uint32_t>(sequence.kv->text.mapped_page_count()) *
                              static_cast<std::uint32_t>(kPagedKVPageSize)
                        : sequence.text_kv_valid;
                const std::uint32_t keep_main = std::min<std::uint32_t>(
                    std::min<std::uint32_t>(capacity, mapped_tokens),
                    sequence.text_kv_valid + static_cast<std::uint32_t>(kPagedKVPageSize));
                trim_sequence_kv(sequence,
                                 std::max<std::uint32_t>(sequence.text_kv_valid, keep_main),
                                 backend_kv_valid(sequence));
            }
            if (terminal[row]) {
                finish_terminal_sequence(sequence, request);
                request.lifecycle = Lifecycle::Complete;
            } else {
                request.lifecycle = Lifecycle::Active;
            }
            request.pending = {};
            request.timings.decode_seconds += tail_seconds;
        }
    } catch (...) {
        for (const std::uint32_t lane : lanes) {
            if (lane < max_concurrency) { clear_lane(sequences[lane], requests[lane]); }
        }
        throw;
    }
}

void ProgramImplCore::abort_lane(std::uint32_t lane) noexcept {
    if (lane >= max_concurrency) { return; }
    clear_lane(sequences[lane], requests[lane]);
}

bool ProgramImplCore::has_retained_lane(std::uint32_t lane) const noexcept {
    return lane < max_concurrency && sequences[lane].retained;
}

std::span<const TokenId> ProgramImplCore::retained_prefix_tokens(std::uint32_t lane) const noexcept {
    if (lane >= max_concurrency || !sequences[lane].retained ||
        !sequences[lane].prefix_identity.text_only()) {
        return {};
    }
    const std::uint32_t frontier = reusable_append_frontier(sequences[lane]);
    if (frontier == 0 || frontier > sequences[lane].ledger.size()) { return {}; }
    if (speculative_backend == SpeculativeBackend::DFlash &&
        sequences[lane].dflash_context_frontier != sequences[lane].execution_frontier) {
        return {};
    }
    return std::span<const TokenId>(sequences[lane].ledger.data(), frontier);
}

void ProgramImplCore::evict_archived_prefixes() noexcept {
    std::unordered_set<const ArchivedSequence*> protected_archives;
    std::vector<kvtier::Key> evicted_disk_keys;
    try {
        for (const auto& [unused_sid, rec] : control_sessions_map) {
            if (auto img = rec.pinned_archive ? rec.pinned_archive : rec.weak_archive.lock()) {
                protected_archives.insert(img.get());
            }
        }
        (void)archived_prefixes.erase_if([&](const ArchivedSequence& value) {
            if (!value.state.session_id.empty() || protected_archives.contains(&value)) {
                return false;
            }
            if (value.tier) {
                const bool keep_disk = !pipeline_stage() && host_tier_state &&
                                       host_tier_state->disk_store &&
                                       !value.tier->disk_objects.empty();
                bool all_on_disk = false;
                if (keep_disk) {
                    std::vector<std::uint8_t> present(value.tier->disk_objects.size(), 0);
                    host_tier_state->disk_store->contains(value.tier->disk_objects, present);
                    all_on_disk = std::all_of(present.begin(), present.end(),
                                              [](std::uint8_t p) { return p != 0; });
                }
                if (value.tier->pool) {
                    const auto old_entry        = value.tier->entry;
                    value.tier->resident_in_ram = false;
                    value.tier->entry           = 0;
                    value.tier->chunk_objects.clear();
                    value.tier->boundary   = 0;
                    value.tier->checkpoint = 0;
                    if (old_entry != 0) { value.tier->pool->drop_entry(old_entry); }
                }
                if (all_on_disk) {
                    // Pressure eviction frees VRAM/RAM without wiping persisted NVMe cache.
                    return false;
                }
                if (host_tier_state && host_tier_state->disk_store &&
                    !value.tier->disk_objects.empty()) {
                    for (const auto& obj : value.tier->disk_objects) {
                        evicted_disk_keys.push_back(obj.key);
                    }
                }
            }
            return true;
        });
    } catch (...) {}
    if (host_tier_state) {
        for (std::uint32_t lane = 0; lane < max_concurrency && lane < host_tier_state->lane_snapshot.size();
             ++lane) {
            if (!is_protected_named_lane(lane)) { host_tier_state->lane_snapshot[lane].reset(); }
        }
        ++host_tier_state->epoch;
        if (host_tier_state->disk_store && !evicted_disk_keys.empty()) {
            try {
                host_tier_state->pending_disk_erases.insert(
                    host_tier_state->pending_disk_erases.end(),
                    evicted_disk_keys.begin(), evicted_disk_keys.end());
                flush_pending_disk_erases();
            } catch (...) {}
        }
    }
    prune_gpu_prefixes();
    drop_shared_prefixes();
}

bool ProgramImplCore::has_evictable_retained_lane(std::uint32_t lane) const noexcept {
    return has_retained_lane(lane) && sequences[lane].session_id.empty();
}

bool ProgramImplCore::is_protected_named_lane(std::uint32_t lane) const noexcept {
    return has_retained_lane(lane) && !sequences[lane].session_id.empty();
}

std::string ProgramImplCore::lane_session_id(std::uint32_t lane) const {
    return lane < max_concurrency ? sequences[lane].session_id : std::string{};
}

void ProgramImplCore::flush_deferred_anonymous_lanes(bool wait_for_copies) noexcept {
    if (host_tier && host_tier_state) {
        if (wait_for_copies) {
            for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
                if (requests[lane].lifecycle == Lifecycle::Complete &&
                    sequences[lane].session_id.empty() &&
                    lane < host_tier_state->lane_copy.size() &&
                    host_tier_state->lane_copy[lane] != nullptr) {
                    finish_lane_host_copies(lane);
                }
            }
        }
        poll_host_copies();
    }
    for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
        if (requests[lane].lifecycle != Lifecycle::Complete ||
            !sequences[lane].session_id.empty()) {
            continue;
        }
        if (host_tier && host_tier_state && lane < host_tier_state->lane_copy.size() &&
            host_tier_state->lane_copy[lane] != nullptr) {
            continue;
        }
        const bool keep_warm_slot = (lane == 0);
        const bool any_lane_held =
            has_retained_lane(lane) || sequences[lane].kv || decoder->has_checkpoint(lane) ||
            (!keep_warm_slot &&
             (decoder->has_lane_state(lane) || (sampling_pool_ && sampling_pool_->has_slot(lane)) ||
              (dflash_slot_pool_ && dflash_slot_pool_->has_slot(lane)) ||
              (gdn_pending_pool_ && gdn_pending_pool_->has_slot(lane)) ||
              (slot_prefix_pool_ && lane < slot_prefix_lane_held_.size() &&
               slot_prefix_lane_held_[lane] != 0)));
        if (any_lane_held) {
            clear_lane(sequences[lane], requests[lane], keep_warm_slot);
        } else {
            requests[lane].lifecycle = Lifecycle::Empty;
        }
    }
}

void ProgramImplCore::release_anonymous_completed_lane(std::uint32_t lane) noexcept {
    if (lane >= max_concurrency || !sequences[lane].session_id.empty() ||
        (requests[lane].lifecycle != Lifecycle::Empty &&
         requests[lane].lifecycle != Lifecycle::Complete)) {
        return;
    }
    // Archive anonymous completed conversations to the host/archived prefix tier before
    // freeing GPU slot resources so multi-turn harnesses (like DSH without session_id) hit
    // cached prefixes across turns while preserving 0-lane idle VRAM when cleared.
    if (has_retained_lane(lane) && sequences[lane].cacheable && !sequences[lane].target_only &&
        sequences[lane].kv && !sequences[lane].ledger.empty()) {
        try {
            if (!host_tier || !lane_has_current_snapshot(lane)) {
                archive_sequence(sequences[lane]);
            }
        } catch (...) {
            (void)cudaGetLastError();
        }
    }
    // Never synchronously fence the D2H host-tier copy on the decode thread: live lanes keep
    // decoding while copy_stream reads this lane, and flush_deferred_anonymous_lanes clears it
    // once the copy event signals (or on idle / reuse).
    if (host_tier && host_tier_state && lane < host_tier_state->lane_copy.size() &&
        host_tier_state->lane_copy[lane] != nullptr) {
        return;
    }
    const bool keep_warm_slot = (lane == 0);
    const bool any_lane_held =
        has_retained_lane(lane) || sequences[lane].kv || decoder->has_checkpoint(lane) ||
        (!keep_warm_slot &&
         (decoder->has_lane_state(lane) || (sampling_pool_ && sampling_pool_->has_slot(lane)) ||
          (dflash_slot_pool_ && dflash_slot_pool_->has_slot(lane)) ||
          (gdn_pending_pool_ && gdn_pending_pool_->has_slot(lane)) ||
          (slot_prefix_pool_ && lane < slot_prefix_lane_held_.size() &&
           slot_prefix_lane_held_[lane] != 0)));
    if (any_lane_held) {
        clear_lane(sequences[lane], requests[lane], keep_warm_slot);
    } else if (requests[lane].lifecycle == Lifecycle::Complete) {
        requests[lane].lifecycle = Lifecycle::Empty;
    }
}

void ProgramImplCore::evict_retained_lane(std::uint32_t lane) noexcept {
    // Host snapshots hold no device memory, and shared prefixes are reclaimed incrementally when
    // admission or explicit invalidation (evict_archived_prefixes) needs their pages.
    if (!has_retained_lane(lane)) { return; }
    const auto cleared = std::chrono::steady_clock::now();
    clear_lane(sequences[lane], requests[lane]);
    admit_trace_step("evict: clear retained lane", lane, cleared);
}

TokenScoreDelta ProgramImplCore::logprob_delta(std::uint32_t lane, std::size_t first, std::size_t end, bool prompt) const {
    const auto& request = requests.at(lane);
    TokenScoreDelta delta;
    delta.first_completion_token = first;
    if (prompt && request.prompt_logprobs >= 0) delta.prompt = request.prompt_scores;
    if (request.top_logprobs >= 0) {
        if (first > end || end > request.completion_scores.size()) throw std::logic_error("score stream is not aligned with committed tokens");
        delta.completion.assign(request.completion_scores.begin() + first, request.completion_scores.begin() + end);
    }
    return delta;
}

void ProgramImplCore::collect_logprobs(std::uint32_t lane, GenerationResult& result) {
    if (lane >= max_concurrency) return;
    if (requests[lane].capture_routing) {
        // Rows by sequence position: the prompt, then each generated token that was fed back
        // through the model. The last generated token never was, so its row is -1 (as is any
        // reused prompt token); the serve layer sizes the result to prompt + completion.
        result.routed_experts = requests[lane].routed_rows;
        result.routed_layers  = static_cast<std::uint32_t>(routing_layers);
        result.routed_top_k   = static_cast<std::uint32_t>(routing_top_k);
    }
    result.next_token_logits = requests[lane].next_token_logits;
    result.prompt_logprobs = requests[lane].prompt_scores;
    result.completion_logprobs = requests[lane].completion_scores;
    result.completion_logprobs.resize(std::min(result.completion_logprobs.size(), result.generated_token_ids.size()));
    cache_logprobs(lane, result);
}

void ProgramImplCore::read_routing_columns(std::uint32_t lane, std::uint32_t first_position,
                                           std::uint32_t columns) {
    if (!routing_capture_enabled || lane >= max_concurrency || columns == 0) return;
    if (!requests[lane].capture_routing) return;
    const std::uint32_t usable = std::min<std::uint32_t>(columns, static_cast<std::uint32_t>(routing_columns));
    routing_host_scratch.resize(static_cast<std::size_t>(routing_layers) * usable * routing_top_k);
    // The lone prefill chunk has just run (columns [0, usable) are its prompt positions) and its
    // step synchronizes anyway, so this one reads back at once.
    enqueue_routing_copy(routing_host_scratch.data(), 0, usable);
    device.synchronize();
    store_routing_columns(lane, routing_host_scratch.data(), usable,
                          {.column = 0, .position = first_position, .count = usable});
}

void ProgramImplCore::enqueue_routing_copy(void* host, std::uint32_t first_column, std::uint32_t columns) {
    if (columns == 0) { return; }
    if (first_column + columns > static_cast<std::uint32_t>(routing_columns)) {
        throw std::logic_error("routing capture copy runs past the capture buffer");
    }
    const std::size_t k = static_cast<std::size_t>(routing_top_k);
    // [layers][columns][k], packed, out of the [layers][routing_columns][k] buffer.
    CUDA_CHECK(cudaMemcpy2DAsync(host, columns * k * sizeof(std::int32_t),
                                 routing_device + static_cast<std::size_t>(first_column) * k,
                                 static_cast<std::size_t>(routing_columns) * k * sizeof(std::int32_t),
                                 columns * k * sizeof(std::int32_t), static_cast<std::size_t>(routing_layers),
                                 cudaMemcpyDeviceToHost, device.stream));
}

void ProgramImplCore::store_routing_columns(std::uint32_t lane, const void* host, std::uint32_t host_columns,
                                            routing_replay::RoutingSpan span) {
    if (lane >= max_concurrency || !requests[lane].capture_routing) { return; }
    routing_replay::store_routing_rows(requests[lane].routed_rows, static_cast<const std::int32_t*>(host),
                                       static_cast<std::size_t>(routing_layers), host_columns,
                                       static_cast<std::size_t>(routing_top_k), span);
}

std::int32_t* ProgramImplCore::routing_ordinary_slot(std::uint32_t round) const noexcept {
    return static_cast<std::int32_t*>(routing_ordinary_host->data()) +
           static_cast<std::size_t>(round) * routing_layers * routing_ordinary_rows * routing_top_k;
}

void ProgramImplCore::cache_logprobs(std::uint32_t lane, const GenerationResult& result) {
    auto& sequence = sequences[lane];
    if (result.prompt_logprobs.empty() && result.completion_logprobs.empty()) return;
    if (sequence.retained) {
        sequence.cached_scores.resize(sequence.ledger.size());
        for (std::size_t i = 1; i < result.prompt_logprobs.size() && i < sequence.cached_scores.size(); ++i) {
            const auto& score = result.prompt_logprobs[i];
            auto& cached = sequence.cached_scores[i];
            if (cached.selected.token_id != score.selected.token_id || cached.top.size() <= score.top.size()) cached = score;
        }
        for (std::size_t i = 0; i < result.completion_logprobs.size(); ++i) {
            const auto position = requests[lane].prompt_tokens + i;
            if (position < sequence.cached_scores.size()) sequence.cached_scores[position] = result.completion_logprobs[i];
        }
    }
}

std::function<void(const Tensor&, int, bool)> ProgramImplCore::score_observer(std::uint32_t lane) {
    auto& request = requests[lane];
    if (!stage_holds_head() || (request.prompt_logprobs < 0 && request.top_logprobs < 0 && request.next_token_candidates.empty())) return {};
    return [this, lane](const Tensor& logits, int position, bool generated) {
        auto& request = requests[lane];
        if (generated && (request.top_logprobs >= 0 || !request.next_token_candidates.empty())) {
            TokenId token = 0;
            if (request.top_logprobs >= 0) {
                CUDA_CHECK(cudaMemcpyAsync(&token, io.token.data, sizeof(token), cudaMemcpyDeviceToHost, device.stream));
                device.synchronize();
            }
            score_completion(lane, logits, token);
        } else if (!generated && request.prompt_logprobs >= 0 && request.prefill) {
            const auto& prompt = request.prefill->prompt.token_ids;
            const int count = std::min(logits.ne[1], int(prompt.size()) - position);
            if (count <= 0) return;
            auto scores = ops::score_logprobs_batch(logits, std::span<const TokenId>(prompt).subspan(position, count),
                cfg.token_domain, request.prompt_logprobs, device.stream);
            std::move(scores.begin(), scores.end(), request.prompt_scores.begin() + position);
        }
    };
}

void ProgramImplCore::score_prefill_hidden(std::uint32_t lane, const Tensor& hidden, int base) {
    if (!stage_holds_head() || requests[lane].prompt_logprobs < 0) return;
    mark_workspace_usage(workspace_plan.text_prefill_b1);
    work.reset();
    schedule::TextContext card(device, model, work, {}, decoder->linear_attention, io, prefill_hidden, prefill_chunk, 0);
    card.set_stage(stage);
    card.score_prompt_start = std::max<std::size_t>(1, sequences[lane].cached_scores.size());
    card.score_prompt_end = requests[lane].prefill->prompt_tokens;
    card.logprob_observer = score_observer(lane);
    const auto previous = ops::lora_current_round();
    const bool adapter = ops::lora_active();
    if (adapter) {
        auto& store = ops::lora_store_for_current_device();
        ops::LoraRound round;
        round.uniform = true;
        round.scratch = store.scratch(hidden.ne[1]);
        store.write_uniform_slot(requests[lane].lora_slot, device.stream);
        round.uniform_cell = store.uniform_cell();
        ops::lora_set_round(round);
    }
    try { card.observe_prompt_logits(hidden, base, device.stream); }
    catch (...) { if (adapter) ops::lora_set_round(previous); throw; }
    if (adapter) ops::lora_set_round(previous);
}

void ProgramImplCore::append_completion_score(std::uint32_t lane, const RawTokenScores& score) {
    if (stage_holds_head() && requests[lane].top_logprobs >= 0) {
        requests[lane].completion_scores.push_back({score.selected, {score.top.begin(), score.top.begin() + score.count}});
    }
}

void ProgramImplCore::score_completion(std::uint32_t lane, const Tensor& logits, TokenId token) {
    auto& request = requests[lane];
    if (stage_holds_head() && !request.next_token_candidates.empty()) {
        request.next_token_logits = ops::gather_candidate_logits(
            logits, request.next_token_candidates, cfg.token_domain, device.stream,
            DeviceSpan{candidate_readout_storage.base(), candidate_readout_storage.capacity()}, candidate_readout_host);
        if (take_injected_fault(InjectedFault::NanReadout)) {
            std::fill(request.next_token_logits.begin(), request.next_token_logits.end(),
                      std::numeric_limits<float>::quiet_NaN());
        }
    }
    if (stage_holds_head() && request.top_logprobs >= 0) {
        request.completion_scores.push_back(ops::score_logprobs(
            logits, token, cfg.token_domain, request.top_logprobs, device.stream));
    }
}

void ProgramImplCore::finish_readout_prefills(std::span<const std::uint32_t> lanes,
                                               runtime::MixedRoundResult& result) {
    const auto started = Clock::now();
    std::vector<std::size_t> ready;
    for (std::size_t i = 0; i < lanes.size(); ++i) {
        const auto& r = requests[lanes[i]];
        // Saved GPU-prefix readouts use this batched head. An ordinary decision
        // keeps its zero-suffix candidate-head path, including when DFlash is bypassed.
        if (r.target_only && (r.gpu_prefix || r.save_gpu_prefix) && r.prefill &&
            r.prefill->cursor == r.prefill->prompt_tokens &&
            !r.next_token_candidates.empty()) ready.push_back(i);
    }
    while (!ready.empty()) {
        const auto adapter_slot = requests[lanes[ready.front()]].lora_slot;
        std::vector<std::size_t> group;
        auto hidden_frame = io.ordinary ? io.ordinary->hidden : io.dflash_decode->target_hidden.view(
            {io.dflash_decode->target_hidden.ne[0], io.dflash_decode->target_hidden.ne[1] * io.dflash_decode->target_hidden.ne[2]});
        auto logits_frame = io.ordinary ? io.ordinary->logits : io.dflash_decode->target_logits.view(
            {io.dflash_decode->target_logits.ne[0], io.dflash_decode->target_logits.ne[1] * io.dflash_decode->target_logits.ne[2]});
        const auto cap = static_cast<std::size_t>(hidden_frame.ne[1]);
        for (auto it = ready.begin(); it != ready.end() && group.size() < cap;) {
            if (requests[lanes[*it]].lora_slot == adapter_slot) {
                group.push_back(*it); it = ready.erase(it);
            } else ++it;
        }
        if (group.empty()) throw std::logic_error("readout batch has no head capacity");
        if (stage_holds_head()) {
            const auto n = static_cast<int>(group.size());
            auto hidden = hidden_frame.slice(1, 0, n);
            auto logits = logits_frame.slice(1, 0, n);
            for (int row = 0; row < n; ++row) {
                const auto& source = sequences[lanes[group[row]]].tail_hidden;
                auto destination = hidden.slice(1, row, 1);
                CUDA_CHECK(cudaMemcpyAsync(destination.data, source.data, source.bytes(), cudaMemcpyDeviceToDevice, device.stream));
            }
            mark_workspace_usage(n <= 1 ? workspace_plan.ordinary_round_b1
                                        : workspace_plan.ordinary_round);
            work.reset();
            schedule::TextContext card(device, model, work, {}, decoder->linear_attention, io,
                                       prefill_hidden, prefill_chunk, 0);
            card.set_stage(stage);
            const auto previous = ops::lora_current_round();
            const bool adapter = ops::lora_active();
            if (adapter) {
                auto& store = ops::lora_store_for_current_device();
                ops::LoraRound round;
                round.uniform = true;
                round.scratch = store.scratch(n);
                store.write_uniform_slot(adapter_slot, device.stream);
                round.uniform_cell = store.uniform_cell();
                ops::lora_set_round(round);
            }
            try { card.logits_from_hidden(hidden, logits); }
            catch (...) { if (adapter) ops::lora_set_round(previous); throw; }
            if (adapter) ops::lora_set_round(previous);
            for (int row = 0; row < n; ++row) {
                const auto lane = lanes[group[row]];
                score_completion(lane, logits.slice(1, row, 1), requests[lane].next_token_candidates.front());
            }
        }
        for (const auto index : group) {
            const auto lane = lanes[index];
            auto& sequence = sequences[lane];
            auto& request = requests[lane];
            const auto tokens = request.prefill->prompt_tokens;
            request.readout_token = request.next_token_candidates.front();
            sequence.ledger.push_back(request.readout_token);
            sequence.prefix_identity.append_generated(1, sequence.rope_delta);
            request.timings.prefill_seconds = request.prefill->elapsed_seconds +
                std::chrono::duration<double>(Clock::now() - started).count();
            request.prefill.reset();
            request.prompt_tokens = tokens;
            request.pending = PendingCandidate{.kind=PendingKind::Begin, .prompt_tokens=tokens, .produced=1};
            request.lifecycle = Lifecycle::Pending;
            result.prefills[index].complete = true;
            result.prefills[index].round = runtime::GeneratedRound{
                .tokens = std::span<const TokenId>(&request.readout_token, 1),
                .logprobs = std::span<const float>(&request.readout_logprob, 1)};
        }
    }
}

GenerationTimings ProgramImplCore::generation_timings_lane(std::uint32_t lane) const noexcept {
    return lane < max_concurrency ? requests[lane].timings : GenerationTimings{};
}

SpeculativeStats ProgramImplCore::speculative_stats_lane(std::uint32_t lane) const noexcept {
    return lane < max_concurrency ? requests[lane].speculative_stats : SpeculativeStats{};
}

namespace {

// Capturing and Sealed still belong to commit_lane_file_capture. Frozen already
// returned its GPU pages and must keep the directory for resume.
[[nodiscard]] bool file_spill_keeps_snapshot(
    const std::vector<family::detail::LaneFileSpillState>& spills, std::uint32_t lane) noexcept {
    if (lane >= spills.size()) { return false; }
    switch (spills[lane].phase) {
    case family::detail::LaneFileSpillState::Phase::Capturing:
    case family::detail::LaneFileSpillState::Phase::Sealed:
    case family::detail::LaneFileSpillState::Phase::Frozen:
        return true;
    case family::detail::LaneFileSpillState::Phase::Empty:
    case family::detail::LaneFileSpillState::Phase::Restoring:
        return false;
    }
    return false;
}

} // namespace

void ProgramImplCore::finish_terminal_sequence(SequenceState& sequence,
                                               RequestControl& request) {
    const std::uint32_t finish_lane = sequence.lane;
    settle_deferred_folds(std::span<const std::uint32_t>(&finish_lane, 1));
    // A saved GPU prefix takes the allocation off the lane. File freeze
    // still owns the pages until its commit, so this does not steal them.
    if (request.save_gpu_prefix &&
        !file_spill_keeps_snapshot(lane_file_spills, sequence.lane)) {
        release_sequence_growth_entitlement(sequence);
        unbind_sequence_kv(sequence);
        capture_gpu_prefix(sequence, request.save_gpu_prefix, request.gpu_storage);
    }
    const bool has_checkpoint =
        sequence.rewrite_checkpoint.valid && decoder->has_checkpoint(sequence.lane);
    const bool can_retain =
        !request.save_gpu_prefix && !request.target_only && sequence.cacheable &&
        !file_spill_keeps_snapshot(lane_file_spills, sequence.lane) &&
        sequence.kv.has_value() && !sequence.ledger.empty() &&
        (reusable_append_frontier(sequence) != 0 || has_checkpoint);
    if (can_retain) {
        release_sequence_growth_entitlement(sequence);
        unbind_sequence_kv(sequence);
        if (sequence.lane < max_concurrency && sampling_pool_) {
            sampling_pool_->release(sequence.lane);
        }
        sequence.retained = true;
        if (!sequence.session_id.empty()) {
            sequence.last_active_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                          std::chrono::system_clock::now().time_since_epoch())
                                          .count();
        }
        if (request.cache_prompt && sequence.session_id.empty()) { archive_sequence(sequence); }
    } else {
        release_ended_sequence(sequence);
    }
    request.gpu_prefix.reset();
    request.save_gpu_prefix.reset();
    request.gpu_storage.reset();
}

void ProgramImplCore::release_ended_sequence(SequenceState& sequence) noexcept {
    // A finished request must not stay retained. Dropping growth entitlement
    // alone leaves mapped pages on an idle lane that admission and eviction
    // cannot see. File freeze keeps its spill objects and directory; freeing
    // those GPU pages is release_spilled_lane_pages, from commit_lane_file_capture.
    sequence.retained = false;
    if (sequence.lane < deferred_fold_columns.size() && deferred_fold_columns[sequence.lane] != 0) {
        deferred_fold_columns[sequence.lane] = 0;
        deferred_fold_counts_dirty           = true;
    }
    if (host_tier_state && sequence.lane < host_tier_state->lane_snapshot.size()) {
        host_tier_state->lane_snapshot[sequence.lane].reset();
    }
    if (file_spill_keeps_snapshot(lane_file_spills, sequence.lane)) { return; }
    fence_lane_copies(sequence.lane);
    release_sequence_growth_entitlement(sequence);
    unbind_sequence_kv(sequence);
    sequence.kv.reset();
    sequence.text_kv_valid           = 0;
    sequence.mtp_kv_valid            = 0;
    sequence.dflash_context_frontier = 0;
    decoder->release_checkpoint(sequence.lane);
    if (sequence.lane != 0) {
        release_lane_slot_resources(
            LinearStateSlots::current_state_slot(sequence.lane, max_concurrency));
    }
    sequence.rewrite_checkpoint = {};
    // The task is over. Drop its tokens. The lane keeps the capacity it reserved
    // at startup, so the next request does not allocate those buffers again.
    sequence.ledger.clear();
    sequence.cached_scores.clear();
    sequence.prefix_identity.clear();
    sequence.ledger_frontier    = 0;
    sequence.execution_frontier = 0;
    sequence.session_id.clear();
    sequence.session_priority   = 0;
    sequence.last_active_ms     = 0;
}

void ProgramImplCore::clear_lane(SequenceState& sequence, RequestControl& request,
                                 bool keep_warm_slot) noexcept {
    // A host-tier copy may still read this lane's pages and state: whatever reuses them comes
    // after it. The encode budget is not released here: a preempted image request still holds
    // it on its base plan and encodes again when it is resumed.
    fence_lane_copies(sequence.lane);
    drop_active_host_spill(sequence.lane);
    if (host_tier_state && sequence.lane < host_tier_state->lane_snapshot.size()) {
        host_tier_state->lane_snapshot[sequence.lane].reset();
    }
    // A deferred fold belongs to the request: the lane's next one starts from its own state.
    if (sequence.lane < deferred_fold_columns.size() && deferred_fold_columns[sequence.lane] != 0) {
        deferred_fold_columns[sequence.lane] = 0;
        deferred_fold_counts_dirty           = true;
    }
    request.prefill.reset();
    request.gpu_prefix.reset();
    request.save_gpu_prefix.reset();
    request.gpu_storage.reset();
    decoder->release_checkpoint(sequence.lane);
    if (!keep_warm_slot) {
        release_lane_slot_resources(
            LinearStateSlots::current_state_slot(sequence.lane, max_concurrency));
    }
    sequence.kv.reset();
    if (io.dflash_decode) {
        schedule::dflash_invalidate_suffix_lane(*io.dflash_decode, sequence.lane);
    }
    request.lifecycle           = Lifecycle::Empty;
    sequence.execution_frontier = 0;
    sequence.ledger_frontier    = 0;
    sequence.ledger.clear();
    sequence.cached_scores.clear();
    sequence.prefix_identity.clear();
    sequence.text_kv_valid           = 0;
    sequence.mtp_kv_valid            = 0;
    sequence.dflash_context_frontier = 0;
    sequence.mtp_draft_count         = 0;
    sequence.tail_hidden_valid       = false;
    sequence.retained                = false;
    sequence.rewrite_checkpoint      = {};
    sequence.session_id.clear();
    sequence.session_priority        = 0;
    sequence.last_active_ms          = 0;
    request.pending                  = {};
}

void ProgramImplCore::flush_deferred_fold_counts() {
    const auto& fold_records = dflash_record_storage ? dflash_record_storage : replay_records;
    if (!deferred_fold_counts_dirty || !fold_records || !fold_records->defers_fold()) { return; }
    disarm_dflash_doorbell_if_needed(io.dflash_decode);
    // Pageable source: the copy is staged before this returns, so the counts can change after.
    CUDA_CHECK(cudaMemcpyAsync(fold_records->pending_columns.data, deferred_fold_columns.data(),
                               deferred_fold_columns.size() * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, device.stream));
    deferred_fold_counts_dirty = false;
}

void ProgramImplCore::settle_deferred_folds(std::span<const std::uint32_t> lanes) {
    const auto& fold_records = dflash_record_storage ? dflash_record_storage : replay_records;
    if (!fold_records || !fold_records->defers_fold()) { return; }
    std::vector<ops::GdnReplayFoldRow> rows;
    for (const std::uint32_t lane : lanes) {
        if (lane < deferred_fold_columns.size() && deferred_fold_columns[lane] > 0) {
            rows.push_back({LinearStateSlots::current_state_slot(lane, max_concurrency),
                            deferred_fold_columns[lane]});
            deferred_fold_columns[lane] = 0;
        }
    }
    if (rows.empty()) { return; }
    disarm_dflash_doorbell_if_needed(io.dflash_decode);
    for (std::size_t first = 0; first < rows.size(); first += kMaximumBatchColumns) {
        const std::size_t count = std::min<std::size_t>(kMaximumBatchColumns, rows.size() - first);
        ops::gdn_replay_fold_pending(*fold_records, decoder->linear_attention.all_layers_view(),
                                     std::span<const ops::GdnReplayFoldRow>(rows.data() + first, count),
                                     device.stream);
    }
    deferred_fold_counts_dirty = true;
    flush_deferred_fold_counts();
}

family::PagedKVCache* ProgramImplCore::backend_kv_cache() noexcept {
    if (speculative_backend == SpeculativeBackend::Mtp) { return decoder->mtp_cache(); }
    if (speculative_backend == SpeculativeBackend::DFlash && dflash) { return dflash->full ? &*dflash->full : nullptr; }
    return nullptr;
}

const family::PagedKVCache* ProgramImplCore::backend_kv_cache() const noexcept {
    if (speculative_backend == SpeculativeBackend::Mtp) { return decoder->mtp_cache(); }
    if (speculative_backend == SpeculativeBackend::DFlash && dflash) { return dflash->full ? &*dflash->full : nullptr; }
    return nullptr;
}

std::uint32_t ProgramImplCore::backend_kv_valid(const SequenceState& sequence) const noexcept {
    if (sequence.target_only) { return 0; }
    if (speculative_backend == SpeculativeBackend::Mtp) { return sequence.mtp_kv_valid; }
    if (speculative_backend == SpeculativeBackend::DFlash) {
        return sequence.dflash_context_frontier;
    }
    return 0;
}

void ProgramImplCore::reserve_sequence_kv(SequenceState& sequence, std::uint32_t text_pages,
                                          std::uint32_t backend_pages) {
    if (sequence.kv) { throw std::logic_error("sequence already owns a KV allocation bundle"); }
    if (text_pages == 0 || (backend_pages != 0 && backend_kv_cache() == nullptr)) {
        throw std::invalid_argument("KV allocation entitlement does not match the active backend");
    }

    std::array<PagedKVReservation, 2> reservations{};
    std::size_t count     = 0;
    reservations[count++] = PagedKVReservation{
        .pool             = &decoder->text_kv.pool(),
        .page_entitlement = text_pages,
    };
    if (family::PagedKVCache* backend = backend_kv_cache(); backend != nullptr && backend_pages != 0) {
        reservations[count++] = PagedKVReservation{
            .pool             = &backend->pool(),
            .page_entitlement = backend_pages,
        };
    }

    std::vector<PagedKVAllocation> allocations =
        reserve_paged_kv_bundle(std::span<const PagedKVReservation>(reservations.data(), count));
    SequenceKVBundle bundle;
    bundle.text = std::move(allocations[0]);
    if (count == 2) { bundle.backend.emplace(std::move(allocations[1])); }
    sequence.kv.emplace(std::move(bundle));
}

void ProgramImplCore::resize_sequence_kv_entitlement(SequenceState& sequence,
                                                     std::uint32_t text_pages,
                                                     std::uint32_t backend_pages) {
    if (!sequence.kv || text_pages == 0 ||
        (sequence.kv->backend.has_value() != (backend_pages != 0))) {
        throw std::invalid_argument("KV resize entitlement does not match the sequence bundle");
    }
    std::array<PagedKVResize, 2> changes{};
    std::size_t count = 0;
    changes[count++]  = PagedKVResize{
         .allocation       = &sequence.kv->text,
         .mapped_pages     = sequence.kv->text.mapped_page_count(),
         .page_entitlement = text_pages,
    };
    if (sequence.kv->backend) {
        changes[count++] = PagedKVResize{
            .allocation       = &*sequence.kv->backend,
            .mapped_pages     = sequence.kv->backend->mapped_page_count(),
            .page_entitlement = backend_pages,
        };
    }
    resize_paged_kv_bundle(std::span<PagedKVResize>(changes.data(), count));
}

void ProgramImplCore::bind_sequence_kv(SequenceState& sequence) {
    if (!sequence.kv || sequence.kv->text.bound_row() >= 0 ||
        (sequence.kv->backend && sequence.kv->backend->bound_row() >= 0)) {
        throw std::logic_error("KV allocation bundle is unavailable or already bound");
    }
    disarm_dflash_doorbell_if_needed(io.dflash_decode);
    const std::int32_t row = static_cast<std::int32_t>(sequence.lane);
    sequence.kv->text.bind_row(row, device.stream);
    try {
        if (sequence.kv->backend) { sequence.kv->backend->bind_row(row, device.stream); }
        set_device_i32(io.text_kv_table_row, sequence.kv->text.bound_row());
        set_device_i32(io.backend_kv_table_row,
                       sequence.kv->backend ? sequence.kv->backend->bound_row() : 0);

        // Stage the controls at execution, after this pipeline stage becomes free.
        if (!sequence.target_only && speculative_backend == SpeculativeBackend::DFlash) {
            if (!dflash || !io.dflash_decode || (dflash->full && !sequence.kv->backend)) {
                throw std::logic_error("DFlash prefill state is incomplete");
            }
            // Admission can overlap an unconsumed round whose DMA still reads
            // dflash_host_ingress. Prefill stages its own device controls only
            // when advance_prefill owns this pipeline stage.
        }
    } catch (...) {
        if (sequence.kv->backend && sequence.kv->backend->bound_row() >= 0) {
            sequence.kv->backend->unbind_row();
        }
        sequence.kv->text.unbind_row();
        throw;
    }
}

void ProgramImplCore::unbind_sequence_kv(SequenceState& sequence) noexcept {
    if (!sequence.kv) { return; }
    if (sequence.kv->backend) { sequence.kv->backend->unbind_row(); }
    sequence.kv->text.unbind_row();
}

void ProgramImplCore::materialize_sequence_kv(SequenceState& sequence, std::uint32_t main_tokens,
                                              std::uint32_t backend_tokens) {
    if (!sequence.kv || main_tokens > capacity || backend_tokens > capacity) {
        throw std::logic_error("KV materialization request is outside the sequence bundle");
    }
    if (speculative_backend == SpeculativeBackend::DFlash && dflash && !dflash->full) { backend_tokens = 0; }
    if (backend_tokens != 0 && !sequence.kv->backend) {
        throw std::logic_error("backend KV materialization requested without an allocation");
    }
    const bool need_text_mat = main_tokens > sequence.kv->text.mapped_token_capacity();
    const bool need_backend_mat =
        backend_tokens != 0 && backend_tokens > sequence.kv->backend->mapped_token_capacity();
    bool need_window_mat = false;
    if (window_paging()) {
        const std::uint32_t w_first = std::min(sequence.text_kv_valid, main_tokens);
        const bool w_running        = requests[sequence.lane].lifecycle != Lifecycle::Empty;
        need_window_mat             = window_prepare_needs_stream(
            sequence.kv->text, decoder->text_kv.pool(), w_first,
            w_running ? main_tokens : w_first, window_pins(sequence));
    }
    if (need_text_mat || need_backend_mat || need_window_mat) {
        // Block-table H2D updates (full KV, DFlash KV, or SWA window KV) enqueue on device.stream
        // and MUST execute before the next decode round; disarm any running persistent While
        // doorbell first (keeping its compiled graph cached for ~30us re-launch).
        disarm_dflash_doorbell_if_needed(io.dflash_decode,
                                         need_text_mat ? "mat_text"
                                                       : (need_backend_mat ? "mat_backend" : "mat_window"));
    }
    if (need_text_mat) {
        // Before materializing a large prompt's KV pages (e.g. 500K-1M), proactively release
        // idle wide-batch graphs and excess pools if the incoming KV growth would dip near
        // headroom. Keeping this before `materialize_tokens()` prevents transient headroom dips
        // on the first 1M request immediately following a high-concurrency burst.
        if (!proactive_wide_trim_done_ && main_tokens >= 262144U) {
            if (ElasticKvRegion* region = decoder->text_kv.pool().elastic_region();
                region != nullptr) {
                const std::size_t page_bytes = decoder->text_kv.pool().full_page_bytes();
                const std::size_t new_pages =
                    (main_tokens - sequence.kv->text.mapped_token_capacity() +
                     kPagedKVPageSize - 1U) /
                    kPagedKVPageSize;
                const std::size_t est_bytes = new_pages * page_bytes;
                const std::size_t in_use_bytes =
                    static_cast<std::size_t>(decoder->text_kv.pool().occupancy().pages_in_use) *
                    page_bytes;
                const std::size_t mapped_bytes = region->mapped_bytes();
                const std::size_t warm_free =
                    mapped_bytes > in_use_bytes ? (mapped_bytes - in_use_bytes) : 0ULL;
                const std::size_t net_new = est_bytes > warm_free ? (est_bytes - warm_free) : 0ULL;
                const std::size_t proactive_floor =
                    kDefaultElasticKvHeadroomBytes + (std::size_t{512} << 20);
                if (device_raw_free_bytes() < net_new + proactive_floor) {
                    std::uint32_t active_lanes = 0U;
                    for (std::uint32_t l = 0; l < max_concurrency; ++l) {
                        const Lifecycle st = requests[l].lifecycle;
                        if (l == sequence.lane || st == Lifecycle::Prefilling ||
                            st == Lifecycle::Active || st == Lifecycle::Pending) {
                            ++active_lanes;
                        }
                    }
                    const std::uint32_t keep_batch =
                        std::max<std::uint32_t>(eager_decode_graph_batch_limit_, active_lanes);
                    (void)reclaim_wide_graphs_and_excess_pools(keep_batch, /*evict_prefill=*/true);
                    if (keep_batch <= eager_decode_graph_batch_limit_) {
                        proactive_wide_trim_done_ = true;
                    }
                }
            }
        }
        sequence.kv->text.materialize_tokens(main_tokens, device.stream);
    }
    if (need_backend_mat) {
        sequence.kv->backend->materialize_tokens(backend_tokens, device.stream);
    }
    if (window_paging()) { prepare_window_kv(sequence, main_tokens); }
}

void ProgramImplCore::materialize_graph_chunk_window(SequenceState& sequence, std::uint32_t cursor,
                                                     std::uint32_t nominal) {
    // The window is rounded from the chunk's cursor, which prefix reuse and
    // rewrite-checkpoint restores place at arbitrary frontiers; the request's
    // entitlement covers this (PrefillGraphFamily::graph_prefill_reach), so the
    // mapping cannot fall outside it. Past capacity the graph declines to run
    // and the eager body writes only the real tokens, already mapped.
    const std::uint32_t window =
        cursor + static_cast<std::uint32_t>(PrefillGraphFamily::chunk_bucket_for(nominal));
    if (window > capacity) { return; }
    materialize_sequence_kv(sequence, window, 0);
}

void ProgramImplCore::trim_sequence_kv(SequenceState& sequence, std::uint32_t main_tokens,
                                       std::uint32_t backend_tokens) {
    if (!sequence.kv || main_tokens > capacity || backend_tokens > main_tokens) {
        throw std::logic_error("KV trim request is outside the sequence bundle");
    }
    if (speculative_backend == SpeculativeBackend::DFlash && dflash && !dflash->full) { backend_tokens = 0; }
    if (backend_tokens != 0 && !sequence.kv->backend) {
        throw std::logic_error("backend KV trim requested without an allocation");
    }
    if (trim_allocation_needs_stream(sequence.kv->text, window_paging(), main_tokens) ||
        (sequence.kv->backend &&
         trim_allocation_needs_stream(*sequence.kv->backend, false, backend_tokens))) {
        disarm_dflash_doorbell_if_needed(io.dflash_decode, "trim_kv");
    }
    sequence.kv->text.trim_tokens(main_tokens, device.stream);
    if (sequence.kv->backend) { sequence.kv->backend->trim_tokens(backend_tokens, device.stream); }
}

void ProgramImplCore::release_sequence_growth_entitlement(SequenceState& sequence) noexcept {
    if (!sequence.kv) { return; }
    sequence.kv->text.cancel_unmapped_entitlement();
    if (sequence.kv->backend) { sequence.kv->backend->cancel_unmapped_entitlement(); }
}

family::PagedKVCacheView ProgramImplCore::text_kv_view(const SequenceState& sequence) const {
    if (!sequence.kv) { throw std::logic_error("sequence has no KV allocation bundle"); }
    return decoder->text_kv.execution_view(sequence.kv->text);
}

family::PagedKVCacheView ProgramImplCore::mtp_kv_view(const SequenceState& sequence) const {
    if (sequence.target_only) return {};
    if (speculative_backend != SpeculativeBackend::Mtp) { return {}; }
    if (decoder->mtp_cache() == nullptr || !sequence.kv || !sequence.kv->backend) {
        throw std::logic_error("sequence has no MTP KV allocation");
    }
    return decoder->mtp_cache()->execution_view(*sequence.kv->backend);
}

void ProgramImplCore::set_device_i32(Tensor& tensor, std::int32_t value) {
    CUDA_CHECK(
        cudaMemcpyAsync(tensor.data, &value, sizeof(value), cudaMemcpyHostToDevice, device.stream));
}

void ProgramImplCore::ordered_reset(SequenceState& sequence) {
    if (round_trace_enabled()) { std::fprintf(stderr, "round-trace: ordered_reset lane=%u\n", sequence.lane); }
    if (sequence.lane < deferred_fold_columns.size() && deferred_fold_columns[sequence.lane] != 0) {
        deferred_fold_columns[sequence.lane] = 0;
        deferred_fold_counts_dirty           = true;
        flush_deferred_fold_counts();
    }
    decoder->reset_state_slot(
        LinearStateSlots::current_state_slot(sequence.lane, max_concurrency), device.stream);
    work.reset();
    set_device_i32(io.pos, 0);
    set_device_i32(io.rope_pos, 0);
    set_device_i32(io.rope_delta, 0);
    if (io.mtp) { set_device_i32(io.mtp->position, 0); }
    sequence.text_kv_valid           = 0;
    sequence.mtp_kv_valid            = 0;
    sequence.dflash_context_frontier = 0;
}

void ProgramImplCore::prepare_graphs() {
    if (!use_cuda_graph) { return; }
    SequenceState& sequence = sequences[0];

    const std::uint32_t eager_batch_limit = [&] {
        const char* raw = std::getenv("LUMENFOLD_EAGER_DECODE_GRAPH_BATCH");
        if (raw != nullptr && *raw != '\0') {
            const unsigned long val = std::strtoul(raw, nullptr, 10);
            if (val >= 1UL) { return std::min(batch_capacity, static_cast<std::uint32_t>(val)); }
        }
        const bool lazy = has_any_elastic_slot_pool() ||
                          decoder->text_kv.pool().elastic_region() != nullptr;
        return lazy ? 1U : batch_capacity;
    }();
    eager_decode_graph_batch_limit_ = eager_batch_limit;
    std::uint32_t dflash_b2_precapture_window = [&]() -> std::uint32_t {
        if (speculative_backend != SpeculativeBackend::DFlash || !io.dflash_decode || !dflash ||
            family::dspark_drafter<Variant>(cfg) || pipeline_stage() || batch_capacity < 2U ||
            eager_batch_limit >= 2U) {
            return 0U;
        }
        const std::uint32_t spec_limit =
            speculative_max_lanes != kSpeculateAtAnyWidth
                ? std::min(batch_capacity, speculative_max_lanes)
                : batch_capacity;
        if (spec_limit < 2U) { return 0U; }
        const std::uint32_t w =
            adaptive_dflash ? adaptive_dflash->initial_incumbent_for_batch(2U) : draft_window;
        return (w > 0U && w <= draft_window) ? w : 0U;
    }();
    const std::uint32_t capture_row_limit =
        std::max(eager_batch_limit, dflash_b2_precapture_window > 0U ? 2U : eager_batch_limit);

    std::vector<PagedKVAllocation> text_capture_allocations;
    std::vector<PagedKVAllocation> mtp_capture_allocations;
    std::vector<PagedKVAllocation> dflash_capture_allocations;
    const auto reserve_capture_rows = [&](family::PagedKVCache& cache,
                                          std::vector<PagedKVAllocation>& allocations,
                                          const char* label,
                                          std::uint32_t rows_to_reserve) {
        PagedKVPool& pool = cache.pool();
        if (pool.capacity_pages() < batch_capacity) {
            throw std::invalid_argument(std::string(label) +
                                        " cannot provide one Paged KV page per decode batch row");
        }
        allocations.reserve(rows_to_reserve);
        for (std::uint32_t row = 0; row < rows_to_reserve; ++row) {
            // One page, and one window page where the pool has a window class (window_capture_fill).
            allocations.push_back(pool.reserve(1, pool.has_window_class() ? 1U : 0U));
            PagedKVAllocation& allocation = allocations.back();
            allocation.bind_row(static_cast<std::int32_t>(row), device.stream);
            allocation.materialize_pages(1, device.stream);

            // Capture profiles exercise arbitrary context envelopes. Repeating each row's private
            // page across its temporary table keeps every dummy read/write address valid without
            // reserving C full contexts solely for graph construction.
            const std::int32_t page = allocation.page_ids().front();
            std::vector<std::int32_t> repeated(pool.logical_page_capacity(), page);
            Tensor table = pool.block_table_row(static_cast<std::int32_t>(row));
            CUDA_CHECK(cudaMemcpyAsync(table.data, repeated.data(), table.bytes(),
                                       cudaMemcpyHostToDevice, device.stream));
            // The window class's table the same way: a private window page, never the sentinel.
            if (pool.has_window_class()) { allocation.window_capture_fill(device.stream); }
        }
    };
    reserve_capture_rows(decoder->text_kv, text_capture_allocations, "target KV cache",
                         capture_row_limit);
    if (speculative_backend == SpeculativeBackend::Mtp) {
        reserve_capture_rows(*decoder->mtp_cache(), mtp_capture_allocations, "MTP KV cache",
                             eager_batch_limit);
    } else if (speculative_backend == SpeculativeBackend::DFlash) {
        if (dflash->full) {
            reserve_capture_rows(*dflash->full, dflash_capture_allocations, "DFlash Full KV cache",
                                 capture_row_limit);
        }
    }
    device.synchronize();

    // An elastic KV region maps a reserve of granules ahead of demand on a worker thread, and the
    // capture rows' first pages set it off: KV memory, bounded by the region's own cap, not graph
    // memory. Let this engine's regions finish that work on both sides of the measurement, and
    // leave out what every elastic region on the device (another engine's in this process too)
    // mapped or unmapped meanwhile. Otherwise a refill landing in the window fails the startup
    // (it did for Rune under --gpu-memory-limit-mib).
    const auto settled_elastic_kv_bytes = [&] {
        const auto settle = [](family::PagedKVCache* cache) {
            if (cache == nullptr) { return; }
            cache->pool().wait_idle();
        };
        settle(&decoder->text_kv);
        // The draft caches have a region only if they are ever built elastic.
        if (speculative_backend == SpeculativeBackend::Mtp) { settle(decoder->mtp_cache()); }
        if (speculative_backend == SpeculativeBackend::DFlash && dflash->full) { settle(&*dflash->full); }
        try { flush_lane_slot_releases(); } catch (...) {}
        return elastic_kv_mapped_bytes(device.device);
    };
    const std::size_t elastic_before = settled_elastic_kv_bytes();
    const DeviceFootprint footprint_before = sample_device_footprint();

    const auto clear_stable_controls = [&] {
        std::vector<Tensor> controls{
            io.token,
            io.pos,
            io.rope_pos,
            io.rope_delta,
        };
        if (io.mtp) {
            controls.push_back(io.mtp->position);
            controls.push_back(io.mtp->draft_tokens);
            controls.push_back(io.mtp->target_input_ids);
            controls.push_back(io.mtp->target_positions);
        }
        if (io.dflash_prefill) { controls.push_back(io.dflash_prefill->produced_count); }
        for (const Tensor& tensor : controls) {
            CUDA_CHECK(cudaMemsetAsync(tensor.data, 0, tensor.bytes(), device.stream));
        }
    };
    const auto zero_capture_pages = [&](family::PagedKVCache& cache,
                                        const std::vector<PagedKVAllocation>& allocations,
                                        std::uint32_t batch_size) {
        std::vector<std::int32_t> pages;
        pages.reserve(batch_size);
        for (std::uint32_t row = 0; row < batch_size; ++row) {
            pages.push_back(allocations[row].page_ids().front());
        }
        cache.pool().zero_pages(pages, device.stream);
    };
    const auto zero_cyclic_lane = [&](CyclicKVCache& cache, std::uint32_t lane) {
        for (std::uint32_t layer = 0; layer < cache.layer_count(); ++layer) {
            const CyclicKVCacheLayerView view = cache.layer_view(layer);
            const Tensor k                    = view.k.slice(3, static_cast<std::int32_t>(lane), 1);
            const Tensor v                    = view.v.slice(3, static_cast<std::int32_t>(lane), 1);
            CUDA_CHECK(cudaMemsetAsync(k.data, 0, k.bytes(), device.stream));
            CUDA_CHECK(cudaMemsetAsync(v.data, 0, v.bytes(), device.stream));
        }
    };

    const auto prepare_representative = [&](std::uint32_t frontier, std::uint32_t batch_size) {
        if (batch_size == 0 || batch_size > batch_capacity) {
            throw std::logic_error("CUDA Graph representative batch is invalid");
        }
        const std::uint32_t spec_w =
            speculative_backend == SpeculativeBackend::DFlash
                ? (active_dflash_window + 1U)
                : (draft_window + 1U);
        if (replay_records && !ensure_replay_rows(batch_size, /*shrink_excess=*/true)) {
            throw std::bad_alloc();
        }
        if (!ensure_round_prefix_ranges(
                io.ordinary ? batch_size : 0U,
                io.mtp_decode ? batch_size : 0U,
                io.dflash_decode ? batch_size : 0U,
                spec_w,
                speculative_token_bitmask_in_prefix_ ? batch_size : 0U,
                spec_w,
                /*shrink_excess=*/true)) {
            throw std::bad_alloc();
        }
        ensure_workspace_bytes(batch_size <= 1U ? workspace_plan.elastic_reservation()
                                                : workspace_plan.capacity);
        work.reset();
        clear_stable_controls();
        zero_capture_pages(decoder->text_kv, text_capture_allocations, batch_size);
        if (decoder->mtp_cache() != nullptr) {
            zero_capture_pages(*decoder->mtp_cache(), mtp_capture_allocations, batch_size);
        }
        if (dflash && dflash->full) { zero_capture_pages(*dflash->full, dflash_capture_allocations, batch_size); }
        for (std::uint32_t row = 0; row < batch_size; ++row) {
            const std::uint32_t slot = LinearStateSlots::current_state_slot(row, max_concurrency);
            if (decoder->has_lane_state(slot)) {
                decoder->reset_state_slot(slot, device.stream);
            }
            if (dflash && has_slot_resources(row)) {
                zero_cyclic_lane(dflash->local, row);
                const Tensor pending =
                    dflash->pending_features.slice(2, static_cast<std::int32_t>(row), 1);
                CUDA_CHECK(cudaMemsetAsync(pending.data, 0, pending.bytes(), device.stream));
            }
        }
        set_device_i32(io.pos, checked_i32(frontier, "graph representative position"));
        set_device_i32(io.rope_pos, checked_i32(frontier, "graph representative rope position"));
        if (io.mtp) {
            set_device_i32(io.mtp->position,
                           checked_i32(frontier, "graph representative MTP position"));
        }
        if (io.dflash_decode) {
            *dflash_host_ingress       = {};
            *dflash_host_egress        = {};
            const std::uint32_t extent = std::min(active_dflash_window, capacity - frontier - 1U);
            for (std::uint32_t row = 0; row < batch_size; ++row) {
                dflash_host_ingress->anchors[row] = 0;
                dflash_host_ingress->execution_frontiers[row] =
                    checked_i32(frontier, "graph representative DFlash frontier");
                dflash_host_ingress->context_frontiers[row] =
                    checked_i32(frontier, "graph representative DFlash context frontier");
                dflash_host_ingress->proposal_extents[row] = static_cast<std::int32_t>(extent);
                dflash_host_ingress->target_valid_columns[row] =
                    static_cast<std::int32_t>(extent + 1U);
                for (std::uint32_t j = 0; j <= active_dflash_window; ++j) {
                    dflash_host_ingress
                        ->target_rope_positions[row * (active_dflash_window + 1U) + j] =
                        static_cast<std::int32_t>(frontier + std::min(j, extent));
                }
                dflash_host_ingress->text_kv_table_rows[row]   = static_cast<std::int32_t>(row);
                dflash_host_ingress->dflash_kv_table_rows[row] = static_cast<std::int32_t>(row);
                const std::uint32_t slot =
                    LinearStateSlots::current_state_slot(row, max_concurrency);
                dflash_host_ingress->lanes[row] =
                    static_cast<std::int32_t>(has_slot_resources(row) ? row : 0U);
                dflash_host_ingress->sampling[row]             = {};
                dflash_host_ingress->lora_slots[row] = -1;
            }
        }
        if (io.mtp_decode) {
            *mtp_host_ingress          = {};
            *mtp_host_egress           = {};
            const std::uint32_t extent = std::min(draft_window, capacity - frontier - 1U);
            const std::uint32_t width  = draft_window + 1U;
            for (std::uint32_t row = 0; row < batch_size; ++row) {
                mtp_host_ingress->anchors[row] = 0;
                mtp_host_ingress->base_frontiers[row] =
                    checked_i32(frontier, "graph representative MTP frontier");
                mtp_host_ingress->remaining_budgets[row] =
                    checked_i32(capacity, "graph representative MTP budget");
                mtp_host_ingress->current_extents[row] = static_cast<std::int32_t>(extent);
                mtp_host_ingress->target_valid_columns[row] =
                    static_cast<std::int32_t>(extent + 1U);
                for (std::uint32_t step = 0; step < draft_window; ++step) {
                    mtp_host_ingress->current_drafts[row * draft_window + step] = 0;
                }
                for (std::uint32_t column = 0; column < width; ++column) {
                    mtp_host_ingress->target_rope_positions[row * width + column] =
                        checked_i32(frontier + std::min(column, extent),
                                    "graph representative MTP RoPE position");
                }
                mtp_host_ingress->text_kv_table_rows[row] = static_cast<std::int32_t>(row);
                mtp_host_ingress->mtp_kv_table_rows[row]  = static_cast<std::int32_t>(row);
                mtp_host_ingress->lanes[row] =
                    static_cast<std::int32_t>(has_slot_resources(row) ? row : 0U);
                mtp_host_ingress->rope_deltas[row]        = 0;
                mtp_host_ingress->sampling[row]           = {};
                mtp_host_ingress->lora_slots[row] = -1;
            }
        }
        if (io.ordinary) {
            *ordinary_host_ingress = {};
            *ordinary_host_egress  = {};
            for (std::uint32_t row = 0; row < batch_size; ++row) {
                ordinary_host_ingress->tokens[row] = 0;
                ordinary_host_ingress->cache_positions[row] =
                    checked_i32(frontier, "graph representative ordinary position");
                ordinary_host_ingress->rope_positions[row] =
                    checked_i32(frontier, "graph representative ordinary RoPE position");
                ordinary_host_ingress->text_kv_table_rows[row] = static_cast<std::int32_t>(row);
                ordinary_host_ingress->lanes[row] =
                    static_cast<std::int32_t>(has_slot_resources(row) ? row : 0U);
                ordinary_host_ingress->sampling[row]           = {};
                ordinary_host_ingress->lora_slots[row]         = -1;
            }
        }
    };
    const auto ensure_capture_batch = [&](std::uint32_t batch_size, std::uint32_t spec_w) {
        if (replay_records && !ensure_replay_rows(batch_size, /*shrink_excess=*/false)) {
            throw std::bad_alloc();
        }
        if (!ensure_round_prefix_ranges(
                io.ordinary ? batch_size : 0U,
                io.mtp_decode ? batch_size : 0U,
                io.dflash_decode ? batch_size : 0U,
                spec_w,
                speculative_token_bitmask_in_prefix_ ? batch_size : 0U,
                spec_w,
                /*shrink_excess=*/false)) {
            throw std::bad_alloc();
        }
    };
    const auto execution_core = [&] {
        return schedule::ExecutionCore{device,
                                       model,
                                       work,
                                       decoder->linear_attention,
                                       replay_records ? &*replay_records : nullptr,
                                       io,
                                       prefill_hidden,
                                       prefill_chunk,
                                       proposal_head, &decoder->ple, stage};
    };

    // An engine whose rounds can be base rounds (ops::ScopedLoraBaseRound) captures every
    // family in both flavors: a graph records the launches its capture saw, and a base round
    // launches different kernels from any other round of an adapter-serving engine.
    //
    // Each flavor's routes run once eagerly before *anything* is captured. A warmup is what
    // derives the quant planes a route reads and settles the scratch they stage through, and a
    // capture bakes those addresses -- so a plane first derived for one flavor after the other
    // flavor's graphs exist could move scratch those graphs already hold.
    constexpr std::array<bool, 2> kRoundFlavors{false, true};
    const std::size_t round_flavors = base_rounds_ ? kRoundFlavors.size() : 1;
    const auto warm_base_rounds = [&](const auto& warm) {
        if (!base_rounds_) { return; }
        ops::ScopedLoraBaseRound base_round(true);
        warm();
    };

    if (has_any_elastic_slot_pool()) {
        const std::uint32_t startup_slots = std::min(batch_capacity, capture_row_limit);
        for (std::uint32_t row = 0; row < startup_slots; ++row) {
            const std::uint32_t slot = LinearStateSlots::current_state_slot(row, max_concurrency);
            if (!try_acquire_slot_resources(slot)) {
                if (row == 0U) { throw std::bad_alloc(); }
                if (row == 1U && eager_batch_limit < 2U) { dflash_b2_precapture_window = 0U; }
            }
        }
    }

    if (speculative_backend == SpeculativeBackend::None) {
        const auto ordinary_profiles = ordinary_graph_profiles(capacity);
        validate_graph_profiles(ordinary_profiles, capacity - 1, "ordinary");
        const std::uint32_t ordinary_batch_limit = eager_batch_limit;
        schedule::OrdinaryBatchContext ordinary_state{execution_core(),      decoder->text_kv,
                                                      *io.ordinary,          *ordinary_host_ingress,
                                                      *ordinary_host_egress, tail_hidden_store,
                                                      chain_one};
        const GraphExecutionProfile code_warm = ordinary_profiles.front();
        const auto warm_ordinary = [&] {
            prepare_representative(code_warm.min, 1);
            device.synchronize();
            schedule::ordinary_decode_batch(ordinary_state, 1,
                                            {code_warm.min + 1, code_warm.max + 1}, nullptr);
            device.synchronize();
            // Marlin band (PATCHES.md #33): derived planes must exist before the
            // captures, and only a band-sized round derives them (a capturing
            // stream may look one up but never derive). Warm one, then freeze the
            // shared scratch so the captures can bake its addresses.
            if (ordinary_batch_limit >= ops::detail::marlin_min_band_tokens()) {
                const std::uint32_t band =
                    std::min<std::uint32_t>(ordinary_batch_limit,
                                            ops::detail::marlin_fixed_m());
                prepare_representative(code_warm.min, band);
                device.synchronize();
                schedule::ordinary_decode_batch(ordinary_state, static_cast<std::int32_t>(band),
                                                {code_warm.min + 1, code_warm.max + 1}, nullptr);
                device.synchronize();
                prepare_representative(code_warm.min, 1);
                device.synchronize();
            }
            // A route that stages through the engine-slot scratch (a K-quant or block-FP8
            // projection given no caller workspace: ops::detail::ggml::scratch_for) sizes it by
            // the round's width, and a capture may not grow it. Warm the widest round so every
            // capture below finds the scratch it needs already there.
            if (ordinary_batch_limit > 1) {
                prepare_representative(code_warm.min, ordinary_batch_limit);
                device.synchronize();
                schedule::ordinary_decode_batch(ordinary_state,
                                                static_cast<std::int32_t>(ordinary_batch_limit),
                                                {code_warm.min + 1, code_warm.max + 1}, nullptr);
                device.synchronize();
                prepare_representative(code_warm.min, 1);
                device.synchronize();
            }
        };
        warm_ordinary();
        warm_base_rounds(warm_ordinary);
        trace_memory_phase("decode warmed");

        // Warmup above has run every op once, so every weight that can adopt
        // Marlin residency already has. Close adoption HERE — before the first
        // capture, not merely before the last family — because a weight that
        // adopts between two captures leaves them disagreeing and the next exec
        // update fails with cudaErrorGraphExecUpdateFailure.
        ops::detail::marlin_fp8_close_adoption();
        for (std::size_t flavor = 0; flavor < round_flavors; ++flavor) {
            const bool base_round = kRoundFlavors[flavor];
            ops::ScopedLoraBaseRound flavor_scope(base_round);
            DecodeGraphFamily& graphs = ordinary_graphs.of(base_round);
            graphs.profiles.reserve(ordinary_profiles.size() * batch_capacity);
            for (std::uint32_t batch_size = 1; batch_size <= batch_capacity; ++batch_size) {
                const bool capture_now = batch_size <= ordinary_batch_limit;
                if (capture_now) { ensure_capture_batch(batch_size, 1U); }
                for (const GraphExecutionProfile planned : ordinary_profiles) {
                    graphs.profiles.emplace_back();
                    DecodeGraphProfile& profile    = graphs.profiles.back();
                    profile.batch_size             = batch_size;
                    profile.min_execution_frontier = planned.min;
                    profile.max_execution_frontier = planned.max;
                    profile.topology_class =
                        planned.topology_class * batch_capacity + (batch_size - 1U);
                    if (capture_now) {
                        const ops::GqaExecutionEnvelope envelope{planned.min + 1, planned.max + 1};
                        schedule::capture_ordinary_decode_batch(
                            ordinary_state, static_cast<std::int32_t>(batch_size), envelope,
                            profile.definition);
                    }
                }
            }
        }

        // Round chaining (PATCHES.md #32): the chained flavor of every
        // ordinary profile, captured over the same representative state. A pipeline stage
        // has no sampled tokens to chain (the head lives on the last stage), so it keeps
        // the family empty and always runs single rounds.
        if (!pipeline_stage()) {
            for (std::size_t flavor = 0; flavor < round_flavors; ++flavor) {
            const bool base_round = kRoundFlavors[flavor];
            ops::ScopedLoraBaseRound flavor_scope(base_round);
            schedule::ordinary_decode_batch_chained(ordinary_state, 1,
                                                    {code_warm.min + 1, code_warm.max + 1}, nullptr);
            device.synchronize();
            DecodeGraphFamily& graphs = ordinary_chained_graphs.of(base_round);
            graphs.profiles.reserve(ordinary_profiles.size() * batch_capacity);
            for (std::uint32_t batch_size = 1; batch_size <= batch_capacity; ++batch_size) {
                const bool capture_now = batch_size <= ordinary_batch_limit;
                if (capture_now) { ensure_capture_batch(batch_size, 1U); }
                for (const GraphExecutionProfile planned : ordinary_profiles) {
                    graphs.profiles.emplace_back();
                    DecodeGraphProfile& profile    = graphs.profiles.back();
                    profile.batch_size             = batch_size;
                    profile.min_execution_frontier = planned.min;
                    profile.max_execution_frontier = planned.max;
                    profile.topology_class =
                        planned.topology_class * batch_capacity + (batch_size - 1U);
                    if (capture_now) {
                        const ops::GqaExecutionEnvelope envelope{planned.min + 1, planned.max + 1};
                        schedule::capture_ordinary_decode_batch_chained(
                            ordinary_state, static_cast<std::int32_t>(batch_size), envelope,
                            profile.definition);
                    }
                }
            }
        }
        } // !pipeline_stage
    }

    if (speculative_backend == SpeculativeBackend::Mtp) {
        const auto planned_profiles = mtp_graph_profiles(capacity, draft_window);
        validate_graph_profiles(planned_profiles, capacity - 1, "MTP");
        schedule::MtpBatchContext mtp_state{
            execution_core(),  decoder->text_kv, *decoder->mtp_cache(), *io.mtp_decode,
            *mtp_host_ingress, *mtp_host_egress, tail_hidden_store, chain_one};
        mtp_state.execution.constraints = speculative_constraints.get();
        const GraphExecutionProfile code_warm = planned_profiles.front();
        // The narrow round's family, when a width limit can reach it. Its ingress shape is
        // the round's own: nothing drafted, one valid column, rope positions at stride one.
        const bool narrow_reachable = speculative_max_lanes != kSpeculateAtAnyWidth;
        // As for the ordinary family, a route that stages through the engine-slot scratch sizes
        // it by the round's width and a capture may not grow it, so each warm-up runs the widest
        // round before the one-lane round the captures start from. Warming one lane alone left a
        // block-FP8 projection that runs as a GEMV at four columns (a 35B-A3B with three drafts,
        // off Hopper) to first need its scratch at eight, inside the two-lane capture, and MTP
        // refused to start above one sequence.
        const auto warm_wide = [&] {
            const auto round = [&](std::uint32_t batch_size) {
                prepare_representative(code_warm.min, batch_size);
                device.synchronize();
                schedule::mtp_decode_batch(mtp_state, static_cast<std::int32_t>(batch_size),
                                           draft_window,
                                           mtp_gqa_envelopes(code_warm.max, draft_window, capacity),
                                           nullptr);
                device.synchronize();
            };
            if (eager_batch_limit > 1) { round(eager_batch_limit); }
            round(1);
        };
        const auto warm_narrow = [&] {
            const auto round = [&](std::uint32_t batch_size) {
                prepare_representative(code_warm.min, batch_size);
                for (std::uint32_t row = 0; row < batch_capacity; ++row) {
                    mtp_host_ingress->current_extents[row]      = 0;
                    mtp_host_ingress->target_valid_columns[row] = 1;
                    mtp_host_ingress->target_rope_positions[row] =
                        checked_i32(code_warm.min, "graph representative narrow rope position");
                }
                device.synchronize();
                schedule::mtp_decode_batch(mtp_state, static_cast<std::int32_t>(batch_size),
                                           draft_window,
                                           mtp_gqa_envelopes(code_warm.max, draft_window, capacity),
                                           nullptr, /*narrow=*/true);
                device.synchronize();
            };
            if (eager_batch_limit > 1) { round(eager_batch_limit); }
            round(1);
        };
        warm_base_rounds([&] {
            warm_wide();
            if (narrow_reachable) { warm_narrow(); }
        });
        trace_memory_phase("MTP decode warmed");

        for (std::size_t flavor = 0; flavor < round_flavors; ++flavor) {
            const bool base_round = kRoundFlavors[flavor];
            ops::ScopedLoraBaseRound flavor_scope(base_round);
            warm_wide();
            DecodeGraphFamily& graphs = mtp_graphs.of(base_round);
            graphs.profiles.reserve(planned_profiles.size() * batch_capacity);
            for (std::uint32_t batch_size = 1; batch_size <= batch_capacity; ++batch_size) {
                const bool capture_now = batch_size <= eager_batch_limit;
                if (capture_now) { ensure_capture_batch(batch_size, draft_window + 1U); }
                for (const GraphExecutionProfile planned : planned_profiles) {
                    graphs.profiles.emplace_back();
                    DecodeGraphProfile& profile    = graphs.profiles.back();
                    profile.batch_size             = batch_size;
                    profile.min_execution_frontier = planned.min;
                    profile.max_execution_frontier = planned.max;
                    profile.topology_class =
                        planned.topology_class * batch_capacity + (batch_size - 1U);
                    if (capture_now) {
                        schedule::capture_mtp_decode_batch(
                            mtp_state, static_cast<std::int32_t>(batch_size), draft_window,
                            mtp_gqa_envelopes(planned.max, draft_window, capacity),
                            profile.definition);
                    }
                }
            }
            if (!narrow_reachable) { continue; }
            warm_narrow();
            DecodeGraphFamily& narrow_graphs = mtp_narrow_graphs.of(base_round);
            narrow_graphs.profiles.reserve(planned_profiles.size() * batch_capacity);
            for (std::uint32_t batch_size = 1; batch_size <= batch_capacity; ++batch_size) {
                const bool capture_now = batch_size <= eager_batch_limit;
                if (capture_now) { ensure_capture_batch(batch_size, draft_window + 1U); }
                for (const GraphExecutionProfile planned : planned_profiles) {
                    narrow_graphs.profiles.emplace_back();
                    DecodeGraphProfile& profile    = narrow_graphs.profiles.back();
                    profile.batch_size             = batch_size;
                    profile.min_execution_frontier = planned.min;
                    profile.max_execution_frontier = planned.max;
                    profile.topology_class =
                        planned.topology_class * batch_capacity + (batch_size - 1U);
                    if (capture_now) {
                        schedule::capture_mtp_decode_batch(
                            mtp_state, static_cast<std::int32_t>(batch_size), draft_window,
                            mtp_gqa_envelopes(planned.max, draft_window, capacity),
                            profile.definition, /*narrow=*/true);
                    }
                }
            }
        }
    }
    if (speculative_backend == SpeculativeBackend::DFlash) {
        const bool dspark = family::dspark_drafter<Variant>(cfg);
        const std::uint32_t spec_batch_limit =
            (!dspark && speculative_max_lanes != kSpeculateAtAnyWidth)
                ? std::min(batch_capacity, speculative_max_lanes)
                : batch_capacity;
        const std::uint32_t dflash_max_tokens =
            dspark ? 0U : family::dflash_max_spec_tokens();
        const bool dflash_taper_active =
            !dspark && dflash_max_tokens > 0U && spec_batch_limit > 1U &&
            static_cast<std::uint64_t>(spec_batch_limit) * (draft_window + 1ULL) >
                dflash_max_tokens;
        const bool dflash_include_zero =
            adaptive_dflash.has_value() || dflash_taper_active ||
            (!dspark && spec_batch_limit < batch_capacity);
        const auto dflash_pair_reachable = [&](std::uint32_t window, std::uint32_t batch_size) {
            if (dspark || pipeline_stage()) { return true; }
            if (window == 0U) {
                return batch_size > spec_batch_limit ||
                       (dflash_max_tokens > 0U && batch_size > 1U &&
                        family::dflash_tapered_window_cap(batch_size, draft_window,
                                                          dflash_max_tokens) == 0U) ||
                       (adaptive_dflash && batch_size >= 2U);
            }
            if (batch_size > spec_batch_limit) { return false; }
            if (dflash_max_tokens > 0U && batch_size > 1U &&
                static_cast<std::uint64_t>(batch_size) * (window + 1ULL) > dflash_max_tokens) {
                return false;
            }
            if (!adaptive_dflash) {
                const std::uint32_t snapped = family::dflash_snap_tapered_window(
                    draft_window, batch_size, draft_window, dflash_include_zero, dspark,
                    dflash_max_tokens);
                return window == snapped;
            }
            if (batch_size == 1U) { return window == draft_window; }
            return true;
        };
        for (auto window : dflash_draft_windows(draft_window, dflash_include_zero, dspark)) {
            std::uint32_t window_max_batch = window == 0 ? batch_capacity : spec_batch_limit;
            if (window > 0U && dflash_max_tokens > 0U) {
                const std::uint32_t token_cap_batch =
                    std::max<std::uint32_t>(1U, dflash_max_tokens / (window + 1U));
                window_max_batch = std::min(window_max_batch, token_cap_batch);
            }
            bool any_batch_reachable = false;
            bool any_eager_batch     = false;
            for (std::uint32_t b = 1; b <= window_max_batch; ++b) {
                if (dflash_pair_reachable(window, b)) {
                    any_batch_reachable = true;
                    if (b <= eager_batch_limit) { any_eager_batch = true; }
                }
            }
            if (!any_batch_reachable) { continue; }
            bind_dflash_window(window);
            const auto batch_one_profiles = dflash_graph_profiles(capacity, window, 1);
            validate_graph_profiles(batch_one_profiles, capacity - 1, "DFlash");
            schedule::DFlashBatchContext dflash_state{
                execution_core(),     decoder->text_kv,    *dflash,          *io.dflash_decode,
                *dflash_host_ingress, *dflash_host_egress, tail_hidden_store, {},
                dflash_mapped_ingress_dev_, dflash_mapped_egress_dev_,
                dflash_egress_dev_epoch_, dflash_egress_epoch_host_dev_, nullptr};
            dflash_state.execution.constraints    = nullptr;
            const GraphExecutionProfile code_warm = batch_one_profiles.front();
            const ops::GqaExecutionEnvelope code_warm_target{
                1, static_cast<std::uint32_t>(std::min<std::uint64_t>(
                       capacity, static_cast<std::uint64_t>(code_warm.max) + window + 1ULL))};
            const auto warm = [&] {
                prepare_representative(code_warm.min, 1);
                device.synchronize();
                schedule::dflash_decode_batch(dflash_state, 1, window,
                                              dflash_envelopes(code_warm.min, code_warm.max, window),
                                              code_warm_target, nullptr);
                device.synchronize();
            };
            if (any_eager_batch) { warm_base_rounds(warm); }

            for (std::size_t flavor = 0; flavor < round_flavors; ++flavor) {
                const bool base_round = kRoundFlavors[flavor];
                ops::ScopedLoraBaseRound flavor_scope(base_round);
                if (any_eager_batch) { warm(); }
                DecodeGraphFamily& graphs = dflash_graphs[window].of(base_round);
                graphs.profiles.reserve(batch_one_profiles.size() * window_max_batch);
                const bool precapture_b2_flavor =
                    (dflash_b2_precapture_window > 0U) &&
                    (window == dflash_b2_precapture_window) && (flavor == round_flavors - 1U);
                for (std::uint32_t batch_size = 1; batch_size <= window_max_batch; ++batch_size) {
                    if (!dflash_pair_reachable(window, batch_size)) { continue; }
                    const bool capture_all_now   = batch_size <= eager_batch_limit;
                    const bool capture_b2_front  = !capture_all_now && precapture_b2_flavor &&
                                                   batch_size == 2U;
                    if (capture_all_now || capture_b2_front) {
                        ensure_capture_batch(batch_size, window + 1U);
                    }
                    const auto planned_profiles =
                        batch_size == 1 ? batch_one_profiles
                                        : dflash_graph_profiles(capacity, window, batch_size);
                    validate_graph_profiles(planned_profiles, capacity - 1, "DFlash");
                    bool warmed_b2_for_window = false;
                    for (std::size_t p_idx = 0; p_idx < planned_profiles.size(); ++p_idx) {
                        const GraphExecutionProfile planned = planned_profiles[p_idx];
                        graphs.profiles.emplace_back();
                        DecodeGraphProfile& profile    = graphs.profiles.back();
                        profile.batch_size             = batch_size;
                        profile.min_execution_frontier = planned.min;
                        profile.max_execution_frontier = planned.max;
                        profile.topology_class =
                            planned.topology_class * batch_capacity + (batch_size - 1U);
                        // For b=2 default incumbent, pre-capture short-context front profiles
                        // (0..96 and merged 97..2043) so cold B=2 prompts >= 97 tokens hit a
                        // ready CUDA graph on round 1 with zero lazy captures.
                        const bool capture_b2_this =
                            capture_b2_front &&
                            (p_idx == 0U || (p_idx == 1U && planned.max <= 2048U));
                        const bool eager_profile_allowed =
                            !lazy_long_ctx_graphs_enabled() || planned.min < 32768U;
                        const bool capture_profile =
                            (capture_all_now && eager_profile_allowed) || capture_b2_this;
                        if (capture_profile) {
                            const ops::GqaExecutionEnvelope target_envelope{
                                1, static_cast<std::uint32_t>(std::min<std::uint64_t>(
                                       capacity, static_cast<std::uint64_t>(planned.max) + window +
                                                     1ULL))};
                            if (capture_b2_this) {
                                if (!warmed_b2_for_window) {
                                    prepare_representative(planned.min, 2U);
                                    device.synchronize();
                                    schedule::dflash_decode_batch(
                                        dflash_state, 2, window,
                                        dflash_envelopes(planned.min, planned.max, window),
                                        target_envelope, nullptr);
                                    device.synchronize();
                                    warmed_b2_for_window = true;
                                }
                                prepare_representative(planned.min, 2U);
                                device.synchronize();
                            }
                            schedule::capture_dflash_decode_batch(
                                dflash_state, static_cast<std::int32_t>(batch_size), window,
                                dflash_envelopes(planned.min, planned.max, window), target_envelope,
                                profile.definition);
                            if (capture_b2_this) { mark_lazy_batch_warmed(graphs, 2U); }
                        }
                    }
                    if (warmed_b2_for_window) {
                        prepare_representative(code_warm.min, 1U);
                        device.synchronize();
                    }
                }
            }
        }
    }

    for (std::size_t flavor = 0; flavor < round_flavors; ++flavor) {
        DecodeGraphFamily& graphs = ordinary_graphs.of(kRoundFlavors[flavor]);
        if (!graphs.profiles.empty()) {
            instantiate_graph_family(graphs, flavor == 0 ? "ordinary" : "ordinary base",
                                     device, prepare_representative, eager_batch_limit);
        }
        DecodeGraphFamily& chained = ordinary_chained_graphs.of(kRoundFlavors[flavor]);
        if (!chained.profiles.empty()) {
            instantiate_graph_family(chained,
                                     flavor == 0 ? "ordinary chained" : "ordinary chained base",
                                     device, prepare_representative, eager_batch_limit);
        }
    }
    ops::detail::marlin_plane_freeze_scratch();
    if (speculative_backend == SpeculativeBackend::Mtp) {
        // The narrow round's representative: the same batch, in the narrow ingress shape.
        const auto prepare_narrow = [&](std::uint32_t frontier, std::uint32_t batch_size) {
            prepare_representative(frontier, batch_size);
            for (std::uint32_t row = 0; row < batch_capacity; ++row) {
                mtp_host_ingress->current_extents[row]      = 0;
                mtp_host_ingress->target_valid_columns[row] = 1;
                mtp_host_ingress->target_rope_positions[row] =
                    checked_i32(frontier, "graph representative narrow rope position");
            }
        };
        for (std::size_t flavor = 0; flavor < round_flavors; ++flavor) {
            instantiate_graph_family(mtp_graphs.of(kRoundFlavors[flavor]),
                                     flavor == 0 ? "MTP" : "MTP base", device,
                                     prepare_representative, eager_batch_limit);
            DecodeGraphFamily& narrow_graphs = mtp_narrow_graphs.of(kRoundFlavors[flavor]);
            if (!narrow_graphs.profiles.empty()) {
                instantiate_graph_family(narrow_graphs,
                                         flavor == 0 ? "MTP narrow" : "MTP narrow base", device,
                                         prepare_narrow, eager_batch_limit);
            }
        }
    }
    if (speculative_backend == SpeculativeBackend::DFlash) {
        const bool dspark = family::dspark_drafter<Variant>(cfg);
        const std::uint32_t spec_batch_limit =
            (!dspark && speculative_max_lanes != kSpeculateAtAnyWidth)
                ? std::min(batch_capacity, speculative_max_lanes)
                : batch_capacity;
        const std::uint32_t dflash_max_tokens =
            dspark ? 0U : family::dflash_max_spec_tokens();
        const bool dflash_taper_active =
            !dspark && dflash_max_tokens > 0U && spec_batch_limit > 1U &&
            static_cast<std::uint64_t>(spec_batch_limit) * (draft_window + 1ULL) >
                dflash_max_tokens;
        const bool dflash_include_zero =
            adaptive_dflash.has_value() || dflash_taper_active ||
            (!dspark && spec_batch_limit < batch_capacity);
        for (auto window : dflash_draft_windows(draft_window, dflash_include_zero, dspark)) {
            bool any_captured = false;
            bool any_eager    = false;
            for (std::size_t flavor = 0; flavor < round_flavors; ++flavor) {
                const DecodeGraphFamily& fam = dflash_graphs[window].of(kRoundFlavors[flavor]);
                if (!fam.profiles.empty()) {
                    any_captured = true;
                    for (const DecodeGraphProfile& profile : fam.profiles) {
                        if (profile.batch_size <= eager_batch_limit || profile.definition.ready()) {
                            any_eager = true;
                            break;
                        }
                    }
                }
            }
            if (!any_captured) { continue; }
            if (any_eager) { bind_dflash_window(window); }
            for (std::size_t flavor = 0; flavor < round_flavors; ++flavor) {
                DecodeGraphFamily& graphs = dflash_graphs[window].of(kRoundFlavors[flavor]);
                if (!graphs.profiles.empty()) {
                    instantiate_graph_family(graphs,
                                             flavor == 0 ? "DFlash" : "DFlash base", device,
                                             prepare_representative, eager_batch_limit);
                }
            }
        }
        bind_dflash_window(draft_window);
        if (dflash_egress_epoch_host_ != nullptr) {
            device.synchronize();
            dflash_egress_epoch_expected_ =
                __atomic_load_n(dflash_egress_epoch_host_, __ATOMIC_ACQUIRE);
        }
    }

    ordered_reset(sequence);
    clear_stable_controls();
    decoder->zero_active_state_slots(device.stream);
    if (dflash) {
        for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
            if (!dflash_slot_pool_ || dflash_slot_pool_->has_slot(lane)) {
                zero_cyclic_lane(dflash->local, lane);
            }
        }
        CUDA_CHECK(cudaMemsetAsync(dflash->prefill_features.data, 0,
                                   dflash->prefill_features.bytes(), device.stream));
        CUDA_CHECK(cudaMemsetAsync(dflash->prefill_positions.data, 0,
                                   dflash->prefill_positions.bytes(), device.stream));
        if (!slot_prefix_pool_) {
            CUDA_CHECK(cudaMemsetAsync(dflash->pending_features.data, 0,
                                       dflash->pending_features.bytes(), device.stream));
        } else {
            for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
                if (lane < slot_prefix_lane_held_.size() && slot_prefix_lane_held_[lane] != 0) {
                    Tensor pending =
                        dflash->pending_features.slice(2, static_cast<std::int32_t>(lane), 1);
                    CUDA_CHECK(cudaMemsetAsync(pending.data, 0, pending.bytes(), device.stream));
                }
            }
        }
    }
    if (!sampling_pool_) {
        CUDA_CHECK(cudaMemsetAsync(token_counts.data, 0, token_counts.bytes(), device.stream));
    } else {
        for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
            if (sampling_pool_->has_slot(lane)) {
                Tensor counts = token_counts.slice(1, static_cast<std::int32_t>(lane), 1);
                CUDA_CHECK(cudaMemsetAsync(counts.data, 0, counts.bytes(), device.stream));
            }
        }
    }
    device.synchronize();
    if (has_any_elastic_slot_pool() || gdn_replay_pool_ || round_prefix_pool_) {
        for (std::uint32_t s = 0;
             s <= static_cast<std::uint32_t>(LinearStateSlots::prefill_scratch_state_slot(max_concurrency));
             ++s) {
            release_lane_slot_resources(s);
        }
        if (gdn_replay_pool_) {
            for (std::uint32_t r = 0; r < gdn_replay_pool_->slot_count(); ++r) {
                gdn_replay_pool_->release(r);
            }
            last_replay_rows_ = 0;
        }
        if (round_prefix_pool_) {
            round_prefix_pool_->release_all();
            last_round_prefix_ranges_.clear();
        }
        flush_lane_slot_releases();
    }

    const std::size_t elastic_after        = settled_elastic_kv_bytes();
    const DeviceFootprint footprint_after = sample_device_footprint();
    const DeviceFootprintDelta prepared    = device_footprint_delta(footprint_before,
                                                                    footprint_after);
    // Derived quant planes (fp8/fp4 registries) allocate lazily during the
    // pre-capture warmup decode; they carry their own VRAM guard and are not
    // graph memory, so exclude them. Both sides of this subtraction are the
    // bytes this process allocated -- the registries accumulate the sizes they
    // ask for, and the measurement above is per-process wherever the driver
    // will attribute it -- so a neighbouring process cannot move either one.
    const std::size_t plane_bytes = ops::detail::w8_derived_plane_bytes() +
                                    ops::detail::marlin_plane_bytes() +
                                    ops::detail::ggml::scratch_bytes();
    // KV mapped in the window is left out; KV unmapped in it would hide as much graph memory.
    const std::size_t kv_growth = elastic_after > elastic_before ? elastic_after - elastic_before : 0;
    const std::size_t kv_shrink = elastic_before > elastic_after ? elastic_before - elastic_after : 0;
    const std::size_t counted   = prepared.bytes + kv_shrink;
    const std::size_t excluded  = plane_bytes + kv_growth;
    const std::size_t consumed  = counted > excluded ? counted - excluded : 0;
    graph_observed_bytes           = prepared.attributed ? consumed : 0;
    graph_unattributed_delta_bytes = prepared.attributed ? 0 : consumed;
    trace_memory_phase("decode graphs captured");
    if (consumed > graph_allowance_bytes) {
        // Refuse only on a figure that is this engine's own. Unattributed, the
        // number counts every process on the card: a second engine loading its
        // weights inside this window once aborted a startup with an allowance
        // error naming bytes this one had never allocated. Say so and continue
        // -- the headroom the pool reserves is what actually protects serving,
        // and it is checked against the device, not against this delta.
        if (!prepared.attributed) {
            std::fprintf(stderr,
                         "CUDA Graph preparation: device free fell by %zu bytes against a planned "
                         "allowance of %zu, but this figure counts every process on the device "
                         "(%s), so it is recorded as unattributed_device_delta_bytes rather than "
                         "graph_observed_bytes and is reported rather than enforced.\n",
                         consumed, graph_allowance_bytes, device_footprint_attribution_note());
            std::fflush(stderr);
        } else {
            throw std::runtime_error("CUDA Graph preparation consumed " + std::to_string(consumed) +
                                     " bytes, exceeding the planned allowance of " +
                                     std::to_string(graph_allowance_bytes) + " bytes");
        }
    }
    // lumenfold vendor patch (PATCHES.md #27): prefill CUDA graphs.
    static const bool prefill_graph_vetoed = [] {
        const char* env = std::getenv("LUMENFOLD_PREFILL_GRAPH");
        return env != nullptr && env[0] == '0';
    }();
    // DFlash and MTP engines also serve target-only / non-drafting requests; capture the
    // target prefill graph body so target-only prefills replay graphs. (Standard MTP prefills
    // with prepare_mtp populate 1-layer mtp_kv and stay eager in TextContext::prefill_impl.)
    if (!prefill_graph_vetoed && !family::visit_schedule<Variant>()) {
        // The fp4 cutlass epilogue's device alpha scalar initializes lazily
        // with a synchronous copy; force it now so no captured body ever
        // triggers that init mid-capture (capture would be invalidated).
        (void)ops::detail::w4fp4_alpha_one();
        // LUMENFOLD_PREFILL_GRAPH_BUDGET_MIB: what graphs captured after startup may
        // hold (0 captures none after startup).
        const std::size_t lazy_graph_budget = [] {
            const char* raw = std::getenv("LUMENFOLD_PREFILL_GRAPH_BUDGET_MIB");
            if (raw == nullptr || *raw == '\0') {
                return PrefillGraphFamily::kDynamicLazyBudgetBytes;
            }
            errno               = 0;
            char* end           = nullptr;
            const long long mib = std::strtoll(raw, &end, 10);
            if (end == raw || *end != '\0' || errno == ERANGE || mib < 0 ||
                static_cast<unsigned long long>(mib) >
                    (std::numeric_limits<std::size_t>::max() >> 20)) {
                throw std::invalid_argument(
                    std::string("invalid LUMENFOLD_PREFILL_GRAPH_BUDGET_MIB: ") + raw);
            }
            return static_cast<std::size_t>(mib) << 20;
        }();
        prefill_graphs.emplace(device, std::min(prefill_chunk, capacity), capacity,
                               LinearStateSlots::prefill_scratch_state_slot(max_concurrency),
                               lazy_graph_budget);
        const auto effective_chunk =
            static_cast<std::int32_t>(std::min(prefill_chunk, capacity));

        // One EAGER warmup prefill chunk first: the decode warmup above only
        // derives quant planes for decode-routed weights, but capture must
        // find every plane the prefill body looks up already derived (the
        // registries correctly refuse to derive mid-capture and the dispatch
        // would bake the int8 fallback into the graph). Runs inside the
        // dummy-row window on the scratch state slot; the state/page zeroing
        // below cleans up after it.
        schedule::TextContext capture_card(device, model, work, {},
                                           decoder->linear_attention, io, prefill_hidden,
                                           prefill_chunk, 0, {}, &decoder->text_kv,
                                           nullptr);
        capture_card.set_ple_state(&decoder->ple);
        // A pipeline stage warms up and captures its own layer span only (the other
        // layers are not materialised on this device).
        capture_card.set_stage(stage);
        capture_card.set_linear_state_slots(
            prefill_graphs->scratch_state_slot(),
            kNoRewriteCheckpointSlot);
        capture_card.set_gdn_state_action(schedule::GdnStateAction::UpdateInPlace, nullptr);
        if (has_any_elastic_slot_pool()) {
            const std::uint32_t slot0 = LinearStateSlots::current_state_slot(0, max_concurrency);
            const std::uint32_t scratch =
                static_cast<std::uint32_t>(prefill_graphs->scratch_state_slot());
            if (!try_acquire_slot_resources(slot0) || !try_acquire_slot_resources(scratch)) {
                throw std::bad_alloc();
            }
        }
        prepare_representative(1, 1);
        set_device_i32(io.text_kv_table_row, 0); // the bound dummy row
        // Capture the prefill graphs with the adapter kernels in them. A graph
        // records the launches it sees, so one captured while no round is
        // published carries no delta at all and every request replaying it is
        // served the base model -- while the decode graph, captured through a
        // path that does publish, applies one. That split is what made an
        // adapter's output vary with which graph a request happened to use.
        //
        // The slot the kernels read is a device cell, not a launch argument, so
        // capturing with the cell holding -1 records the work without binding it
        // to any adapter: each replay reads whatever the round wrote.
        struct LoraCaptureScope {
            bool held = false;
            LoraCaptureScope(std::int32_t columns, cudaStream_t stream) {
                if (!ops::lora_active()) { return; }
                ops::LoraRound round;
                round.uniform = true;
                round.scratch = ops::lora_store_for_current_device().scratch(columns);
                if (round.scratch.data == nullptr) { return; }
                ops::lora_store_for_current_device().write_uniform_slot(-1, stream);
                round.uniform_cell = ops::lora_store_for_current_device().uniform_cell();
                ops::lora_set_round(round);
                held = true;
            }
            ~LoraCaptureScope() {
                if (held) { ops::lora_clear_round(); }
            }
        } lora_capture(static_cast<std::int32_t>(effective_chunk), device.stream);
        const bool use_dflash_startup_sink =
            speculative_backend == SpeculativeBackend::DFlash && dflash.has_value() && !pipeline_stage();
        schedule::DFlashFeatureSink startup_sink{};
        if (use_dflash_startup_sink) {
            startup_sink.features        = &dflash->prefill_features;
            startup_sink.positions       = &dflash->prefill_positions;
            startup_sink.layers          = model.geometry.dflash.target_layers();
            startup_sink.stage           = stage;
            startup_sink.stream          = device.stream;
            startup_sink.consume_prefill = [](const Tensor&, const Tensor&, bool) {};
        }
        const auto warm_prefill = [&] {
            const std::vector<int> warm_ids(static_cast<std::size_t>(effective_chunk), 0);
            const schedule::PrefillChunkResult warm =
                use_dflash_startup_sink
                    ? capture_card.prefill_chunk(std::span<const int>(warm_ids), 0,
                                                 static_cast<std::uint32_t>(effective_chunk), false,
                                                 startup_sink)
                    : capture_card.prefill_chunk(std::span<const int>(warm_ids), 0,
                                                 static_cast<std::uint32_t>(effective_chunk), false);
            if (warm.processed_tokens == 0) {
                throw std::logic_error("prefill graph warmup chunk made no progress");
            }
            device.synchronize();
        };
        warm_prefill();
        {
            // Fast (<0.5s) startup pre-tune for nvfp4_cublaslt at bt=32 ONLY (covers T=16..32
            // batched decode without slow full-model prefill_chunk loops) plus FusedProjEntry
            // materialization across ALL DFlash layers so live B=2/4/8 batches never stall.
            static const bool prewarm_nvfp4_buckets = [] {
                const char* raw = std::getenv("LUMENFOLD_NVFP4_PREWARM_BUCKETS");
                return !(raw != nullptr && std::strcmp(raw, "0") == 0);
            }();
            const auto is_nvfp4_w = [](const Weight& w) noexcept {
                return w.qdata != nullptr && w.scales != nullptr &&
                       (w.qtype == QType::NVFP4 ||
                        (w.qtype == QType::NVFP4_A16 &&
                         w.layout == QuantLayout::BlockScaleK16M128x4));
            };
            const auto is_tunable_w = [&](const Weight& w) noexcept {
                return is_nvfp4_w(w) || (w.qdata != nullptr && w.qtype == QType::BF16_CTRL && w.layout == QuantLayout::Contiguous);
            };
            const auto proj_policy = [](const Weight& w) noexcept {
                return w.qtype == QType::NVFP4 ? ops::LinearPolicy::AllowA4
                                               : ops::LinearPolicy::A16Only;
            };
            bool has_nvfp4_model = is_nvfp4_w(model.output_head);
            if (!has_nvfp4_model && !model.full_layers.empty()) {
                has_nvfp4_model = is_nvfp4_w(model.full_layers[0].output);
            }
            if (!has_nvfp4_model && !model.gdn_layers.empty()) {
                has_nvfp4_model = is_nvfp4_w(model.gdn_layers[0].output);
            }
            if constexpr (Variant::supports_dflash) {
                if (!has_nvfp4_model && model.dflash.has_value()) {
                    has_nvfp4_model = is_nvfp4_w(model.dflash->feature_projection);
                }
            }
            if (prewarm_nvfp4_buckets && has_nvfp4_model) {
                struct PrewarmShapeKey {
                    int qtype;
                    std::int32_t n;
                    std::int32_t k;
                    bool operator==(const PrewarmShapeKey& o) const noexcept {
                        return qtype == o.qtype && n == o.n && k == o.k;
                    }
                };
                // Materialize FusedProjEntry once across ALL DFlash layers before bucket sweeps.
                if constexpr (Variant::supports_dflash) {
                    if (model.dflash.has_value()) {
                        for (const auto& dl : model.dflash->layers) {
                            if (is_nvfp4_w(dl.query) && is_nvfp4_w(dl.key) && is_nvfp4_w(dl.value)) {
                                const Weight ws[3] = {dl.query, dl.key, dl.value};
                                ops::detail::nvfp4_prewarm_fused_projections(ws, device.stream);
                            }
                            if (is_nvfp4_w(dl.context_key) && is_nvfp4_w(dl.context_value)) {
                                const Weight ws[2] = {dl.context_key, dl.context_value};
                                ops::detail::nvfp4_prewarm_fused_projections(ws, device.stream);
                            }
                            if (is_nvfp4_w(dl.gate) && is_nvfp4_w(dl.up)) {
                                const Weight ws[2] = {dl.gate, dl.up};
                                ops::detail::nvfp4_prewarm_fused_projections(ws, device.stream);
                            }
                        }
                    }
                }
                // Pre-tune cuBLASLt/NVFP4 token buckets {32, 64, 128} so B=2/4/8 (w=7 -> T=16/32/64,
                // w=15 -> T=32/64/128, and W4A4 output_head proposals) never stall on Round-1 TTFT.
                constexpr std::int32_t kPrewarmTs[] = {32, 64, 128};
                for (const std::int32_t prewarm_t : kPrewarmTs) {
                    std::vector<PrewarmShapeKey> seen_shapes;
                    const auto tune_single_nvfp4 = [&](const Weight& w) {
                        if (!is_tunable_w(w) || w.n <= 0 || w.k <= 0) { return; }
                        const PrewarmShapeKey shape{static_cast<int>(w.qtype), w.n, w.k};
                        if (std::find(seen_shapes.begin(), seen_shapes.end(), shape) !=
                            seen_shapes.end()) {
                            return;
                        }
                        const std::size_t avail =
                            work.capacity() > work.used() ? (work.capacity() - work.used()) : 0U;
                        const std::size_t io_bytes =
                            (static_cast<std::size_t>(w.k) + static_cast<std::size_t>(w.n)) *
                            static_cast<std::size_t>(prewarm_t) * sizeof(std::uint16_t);
                        const std::size_t extra_bytes =
                            (w.qtype == QType::NVFP4)
                                ? (static_cast<std::size_t>(w.k) *
                                       static_cast<std::size_t>(prewarm_t) +
                                   (std::size_t{2} << 20))
                                : (std::size_t{1} << 20);
                        if (avail < io_bytes + extra_bytes) { return; }
                        seen_shapes.push_back(shape);
                        auto ws_scope = work.scope();
                        Tensor x      = work.alloc(DType::BF16, {w.k, prewarm_t});
                        Tensor y      = work.alloc(DType::BF16, {w.n, prewarm_t});
                        CUDA_CHECK(cudaMemsetAsync(x.data, 0, x.bytes(), device.stream));
                        ops::linear(x, w, y, proj_policy(w), work, device.stream);
                    };
                    const auto tune_projs_nvfp4 = [&](std::span<const Weight> ws) {
                        if (ws.empty()) { return; }
                        std::int32_t total_n     = 0;
                        const std::int32_t k_dim = ws[0].k;
                        const QType first_qt     = ws[0].qtype;
                        bool all_nvfp4           = true;
                        for (const auto& w : ws) {
                            if (!is_tunable_w(w) || w.n <= 0 || w.k != k_dim || w.qtype != first_qt) {
                                return;
                            }
                            if (!is_nvfp4_w(w)) { all_nvfp4 = false; }
                            total_n += w.n;
                        }
                        const PrewarmShapeKey shape{static_cast<int>(first_qt) + 256, total_n, k_dim};
                        if (std::find(seen_shapes.begin(), seen_shapes.end(), shape) !=
                            seen_shapes.end()) {
                            return;
                        }
                        const std::size_t avail =
                            work.capacity() > work.used() ? (work.capacity() - work.used()) : 0U;
                        const std::size_t need =
                            static_cast<std::size_t>(k_dim + total_n) *
                                static_cast<std::size_t>(prewarm_t) * sizeof(std::uint16_t) +
                            (std::size_t{2} << 20);
                        if (avail < need) { return; }
                        seen_shapes.push_back(shape);
                        if (all_nvfp4 && prewarm_t == 32) {
                            ops::detail::nvfp4_prewarm_fused_projections(ws, device.stream);
                        }
                        auto ws_scope = work.scope();
                        Tensor x      = work.alloc(DType::BF16, {k_dim, prewarm_t});
                        CUDA_CHECK(cudaMemsetAsync(x.data, 0, x.bytes(), device.stream));
                        std::vector<Tensor> outs;
                        outs.reserve(ws.size());
                        std::vector<ops::LinearProjection> projs;
                        projs.reserve(ws.size());
                        for (const auto& w : ws) {
                            outs.push_back(work.alloc(DType::BF16, {w.n, prewarm_t}));
                        }
                        for (std::size_t i = 0; i < ws.size(); ++i) {
                            projs.push_back(ops::LinearProjection{ws[i], outs[i], proj_policy(ws[i])});
                        }
                        ops::linear_projections(x, std::span<const ops::LinearProjection>(projs), &work,
                                                device.stream);
                    };

                    // All unique (qtype, N, K) shapes across target layers, output_head, and proposal head.
                    tune_single_nvfp4(model.output_head);
                    if (model.optimized_proposal.has_value()) {
                        tune_single_nvfp4(model.optimized_proposal->head);
                    }
                    for (const auto& l0 : model.full_layers) {
                        [&]<class ProjT, class MixT>(const ProjT& p, const MixT& m) {
                            if constexpr (requires(const ProjT& q) {
                                              is_tunable_w(q.query);
                                              is_tunable_w(q.output_gate);
                                              is_tunable_w(q.key);
                                              is_tunable_w(q.value);
                                          }) {
                                if (is_tunable_w(p.query) && is_tunable_w(p.output_gate) &&
                                    is_tunable_w(p.key) && is_tunable_w(p.value)) {
                                    const Weight ws[4] = {p.query, p.output_gate, p.key, p.value};
                                    tune_projs_nvfp4(ws);
                                } else if (is_tunable_w(p.query) && is_tunable_w(p.key) &&
                                           is_tunable_w(p.value)) {
                                    const Weight ws[3] = {p.query, p.key, p.value};
                                    tune_projs_nvfp4(ws);
                                }
                            } else if constexpr (requires(const ProjT& q) {
                                                     is_tunable_w(q.query);
                                                     is_tunable_w(q.key);
                                                     is_tunable_w(q.value);
                                                 }) {
                                if (is_tunable_w(p.query) && is_tunable_w(p.key) &&
                                    is_tunable_w(p.value)) {
                                    const Weight ws[3] = {p.query, p.key, p.value};
                                    tune_projs_nvfp4(ws);
                                }
                            }
                            if constexpr (requires(const ProjT& q) {
                                              is_tunable_w(q.query_key_value);
                                          }) {
                                tune_single_nvfp4(p.query_key_value);
                            }
                            tune_single_nvfp4(l0.output);
                            bool tuned_mlp_gu = false;
                            if constexpr (requires(const MixT& x) { is_tunable_w(x.fused_gate_up); }) {
                                if (is_tunable_w(m.fused_gate_up)) {
                                    tune_single_nvfp4(m.fused_gate_up);
                                    tuned_mlp_gu = true;
                                }
                            }
                            if constexpr (requires(const MixT& x) { is_tunable_w(x.gate_up); }) {
                                if (!tuned_mlp_gu && is_tunable_w(m.gate_up)) {
                                    tune_single_nvfp4(m.gate_up);
                                    tuned_mlp_gu = true;
                                }
                            }
                            if constexpr (requires(const MixT& x) {
                                              is_tunable_w(x.gate);
                                              is_tunable_w(x.up);
                                          }) {
                                if (!tuned_mlp_gu && is_tunable_w(m.gate) && is_tunable_w(m.up)) {
                                    const Weight ws[2] = {m.gate, m.up};
                                    tune_projs_nvfp4(ws);
                                }
                            }
                            if constexpr (requires(const MixT& x) { is_tunable_w(x.down); }) {
                                tune_single_nvfp4(m.down);
                            }
                        }(l0.projection, l0.post_mixer);
                    }
                    for (const auto& gl : model.gdn_layers) { tune_single_nvfp4(gl.output); }

                    if constexpr (Variant::supports_dflash) {
                        if (model.dflash.has_value()) {
                            const auto& df = *model.dflash;
                            tune_single_nvfp4(df.feature_projection);
                            tune_single_nvfp4(df.selector_projection);
                            if (!df.layers.empty()) {
                                const auto& l0 = df.layers[0];
                                if (is_nvfp4_w(l0.query) && is_nvfp4_w(l0.key) &&
                                    is_nvfp4_w(l0.value)) {
                                    const Weight ws[3] = {l0.query, l0.key, l0.value};
                                    tune_projs_nvfp4(ws);
                                } else {
                                    tune_single_nvfp4(l0.query_key_value);
                                }
                                if (is_nvfp4_w(l0.context_key) && is_nvfp4_w(l0.context_value)) {
                                    const Weight ws[2] = {l0.context_key, l0.context_value};
                                    tune_projs_nvfp4(ws);
                                }
                                tune_single_nvfp4(l0.attention_output);
                                if (is_nvfp4_w(l0.gate) && is_nvfp4_w(l0.up)) {
                                    const Weight ws[2] = {l0.gate, l0.up};
                                    tune_projs_nvfp4(ws);
                                } else {
                                    tune_single_nvfp4(l0.gate_up);
                                }
                                tune_single_nvfp4(l0.down);
                                tune_single_nvfp4(l0.attention_conv_projection);
                                tune_single_nvfp4(l0.mlp_conv_projection);
                            }
                        }
                    }
                }
                device.synchronize();
                work.reset();
            }
        }
        trace_memory_phase("prefill warmed");
        // The base flavor's prefill routes read planes of their own (the wide sparse-MoE
        // family, the fused projections). Derive them now as well: its buckets are captured
        // on first use, under a live request, and a capture may look a plane up but never
        // derive one.
        warm_base_rounds(warm_prefill);

        // Now precapture every bucket so first requests replay instead of
        // paying capture. The capture card mirrors the decode one — empty KV
        // view, base 0 — the captured body reaches KV only through the pool
        // plus device-side table rows.
        //
        // Only the flavor every engine has is pinned here. A base round's buckets
        // (the key carries the flavor) are captured on first use, inside the budget
        // #228 put on graphs captured while serving, so an adapter-serving engine
        // starts with the graph memory it always had and a bucket that does not
        // fit runs the eager base body.
        if (use_dflash_startup_sink) {
            prefill_graphs->set_startup_dflash_sink(&startup_sink);
        }
        capture_card.set_prefill_graph_family(&*prefill_graphs);
        capture_card.precapture_prefill_graphs(effective_chunk);
        device.synchronize();
        work.reset();
        prefill_graphs->set_startup_dflash_sink(nullptr);
        prefill_graphs->prewarm_cublaslt();
        prefill_graphs->finish_startup();
        if (use_dflash_startup_sink) {
            CUDA_CHECK(cudaMemsetAsync(dflash->prefill_features.data, 0,
                                       dflash->prefill_features.bytes(), device.stream));
            CUDA_CHECK(cudaMemsetAsync(dflash->prefill_positions.data, 0,
                                       dflash->prefill_positions.bytes(), device.stream));
            device.synchronize();
        }
        trace_memory_phase("prefill graphs captured");
        if (has_any_elastic_slot_pool()) {
            decoder->zero_active_state_slots(device.stream);
            device.synchronize();
            release_lane_slot_resources(LinearStateSlots::current_state_slot(0, max_concurrency));
            release_lane_slot_resources(
                static_cast<std::uint32_t>(prefill_graphs->scratch_state_slot()));
        }
        release_transient_elastic_pools_if_idle(/*release_empty_lanes=*/true);
        flush_lane_slot_releases();
    }

    for (PagedKVAllocation& allocation : dflash_capture_allocations) { allocation.unbind_row(); }
    dflash_capture_allocations.clear();
    for (PagedKVAllocation& allocation : mtp_capture_allocations) { allocation.unbind_row(); }
    mtp_capture_allocations.clear();
    for (PagedKVAllocation& allocation : text_capture_allocations) { allocation.unbind_row(); }
    text_capture_allocations.clear();

    if (has_any_elastic_slot_pool()) {
        decoder->zero_active_state_slots(device.stream);
        device.synchronize();
        for (std::uint32_t row = 0; row < max_concurrency; ++row) {
            release_lane_slot_resources(LinearStateSlots::current_state_slot(row, max_concurrency));
        }
        if (prefill_graphs) {
            release_lane_slot_resources(
                static_cast<std::uint32_t>(prefill_graphs->scratch_state_slot()));
        }
    }
    release_transient_elastic_pools_if_idle(/*release_empty_lanes=*/true);
    flush_lane_slot_releases();

}

/// The request's sampling config for this round, with the minimum-length barrier
/// raised or lowered.
///
/// A request that asked for a minimum length bars the stop ids until it has
/// produced that many tokens, and this is where "how many so far" is known: the
/// ledger holds the prompt and everything generated after it. A request that asked
/// for no minimum has nothing barred and this returns its config untouched.
ops::SamplingConfig ProgramImplCore::staged_sampling(RequestControl& request,
                                                     const SequenceState& sequence) const {
    update_constraint(sequence, request);
    // Reply-phase sampler: from the round after the model's close token the draws take the reply values; until then
    // the config is the request's own with the verify's draft cut armed (runtime/contract/reply_phase.h).
    if (request.reply.advance(sequence.ledger)) {
        static const bool trace = [] {
            const char* raw = std::getenv("LUMENFOLD_TRACE_REPLY_PHASE");
            return raw != nullptr && raw[0] != '\0' && raw[0] != '0';
        }();
        if (trace) {
            // The switch token (the close, or a first content marker) is the last of its round when the verify cut the
            // drafts after it.
            std::fprintf(stderr, "reply-phase: lane=%u answer starts after generated token %zu, ledger %zu, round ended there: %s\n",
                         sequence.lane, request.reply.frontier - 1 - request.prompt_tokens, sequence.ledger.size(),
                         request.reply.frontier == sequence.ledger.size() ? "yes" : "no");
        }
    }
    ops::SamplingConfig staged = request.reply.apply(request.sampling_host);
    if (request.stop_barrier_count == 0) { return staged; }
    const std::size_t ledger   = sequence.ledger.size();
    const std::size_t produced = ledger > request.prompt_tokens ? ledger - request.prompt_tokens : 0;
    staged.suppressed_count =
        produced < request.min_tokens ? static_cast<std::int32_t>(request.stop_barrier_count) : 0;
    return staged;
}

void ProgramImplCore::update_constraint(const SequenceState& sequence, RequestControl& request) const {
    if (!request.constraint) { return; }
    while (request.constraint_frontier < sequence.ledger.size()) {
        request.constraint->accept(sequence.ledger[request.constraint_frontier++]);
    }
    request.token_bitmask_host.resize((cfg.token_domain + 31) / 32);
    request.constraint->fill(request.token_bitmask_host);
    Tensor mask = token_bitmask.slice(1, static_cast<std::int32_t>(sequence.lane), 1);
    CUDA_CHECK(cudaMemcpyAsync(mask.data, request.token_bitmask_host.data(), mask.bytes(),
                               cudaMemcpyHostToDevice, device.stream));
    request.sampling_host.token_bitmask = static_cast<const std::int32_t*>(mask.data);
}

void ProgramImplCore::install_sampling(SequenceState& sequence, RequestControl& request,
                                       const ops::SamplingConfig& config) {
    Tensor counts = token_counts.slice(1, static_cast<std::int32_t>(sequence.lane), 1)
                        .view({cfg.token_domain});
    CUDA_CHECK(cudaMemsetAsync(counts.data, 0, counts.bytes(), device.stream));
    request.sampling_host     = config;
    if (family::dspark_drafter<Variant>(cfg)) {
        // DSpark: coupled verification of untruncated sampled rows (ops/kernel/speculative_round.cuh) --
        // MTP on commits the tokens MTP-off decoding samples. LUMENFOLD_SPEC_COUPLED=0: the one-hot rejection rule.
        // LUMENFOLD_SPEC_EXACT_SPLIT=0 has the same effect whatever this flag says (the coupled verify is a split route;
        // the engine warns at startup).
        static const bool coupled = [] {
            const char* raw = std::getenv("LUMENFOLD_SPEC_COUPLED");
            return raw == nullptr || raw[0] == '\0' || std::atoi(raw) != 0;
        }();
        request.sampling_host.speculative_coupled = coupled ? 1 : 0;
    }
    update_constraint(sequence, request);
    const auto request_backend = request.target_only ? SpeculativeBackend::None : speculative_backend;
    const auto request_window = request.target_only ? 0U : draft_window;
    request.speculative_stats = SpeculativeStats{
        .backend                 = request_backend,
        .enabled                 = request_backend != SpeculativeBackend::None,
        .draft_window            = request_window,
        .accepted_per_position   = std::vector<std::uint64_t>(request_window, 0),
        .rounds_per_draft_window = request_backend == SpeculativeBackend::DFlash
                                       ? std::vector<std::uint64_t>(request_window + 1, 0)
                                       : std::vector<std::uint64_t>{},
    };
    const bool penalties = request.sampling_host.presence_penalty != 0.0F ||
                           request.sampling_host.frequency_penalty != 0.0F ||
                           request.sampling_host.repetition_penalty != 1.0F;
    request.sampling_host.token_counts =
        penalties ? static_cast<std::int32_t*>(counts.data) : nullptr;
    Tensor config_lane = sampling_config.slice(1, static_cast<std::int32_t>(sequence.lane), 1);
    // The lane's config read by the prefill's draw: the request's own, or -- reply-phase sampler -- its phase's
    // (start_prefill_lane has walked the prompt for the close token). A request without reply values copies
    // sampling_host itself, as before.
    request.sampling_installed = request.reply.apply(request.sampling_host);
    const ops::SamplingConfig& installed = request.reply.armed ? request.sampling_installed : request.sampling_host;
    CUDA_CHECK(cudaMemcpyAsync(config_lane.data, &installed,
                               sizeof(installed), cudaMemcpyHostToDevice,
                               device.stream));
}

void ProgramImplCore::copy_tail(SequenceState& sequence, const Tensor& source) {
    // The lane's stored hidden is as wide as the round's, which a trunk-block draft head widens
    // to the residual: this is exactly the tensor it reads back as `h`.
    if (source.dtype != DType::BF16 || source.ne[0] != tail_hidden_store.ne[0] ||
        source.ne[1] != 1) {
        throw std::logic_error("target tail hidden has an invalid shape");
    }
    CUDA_CHECK(cudaMemcpyAsync(sequence.tail_hidden.data, source.data, sequence.tail_hidden.bytes(),
                               cudaMemcpyDeviceToDevice, device.stream));
    sequence.tail_hidden_valid = true;
}

void ProgramImplCore::copy_round_token() {
    CUDA_CHECK(cudaMemcpyAsync(host_tokens, io.token.data, sizeof(TokenId), cudaMemcpyDeviceToHost,
                               device.stream));
    if (io.logprob.data != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(host_token_logprob, io.logprob.data, sizeof(float),
                                   cudaMemcpyDeviceToHost, device.stream));
    }
}

void ProgramImplCore::ensure_workspace_bytes(std::size_t bytes) {
    if (!workspace_prefix_pool_ || bytes == 0) { return; }
    const std::size_t clamped = std::min(bytes, workspace_storage.capacity());
    if (clamped <= workspace_mapped_high_water_) { return; }
    auto retry_map = [&]() {
        return workspace_prefix_pool_->try_ensure_range(0, clamped);
    };
    if (!retry_map()) {
        flush_deferred_anonymous_lanes(/*wait_for_copies=*/false);
        try { flush_lane_slot_releases(); } catch (...) {}
        if (!retry_map()) {
            reclaim_graph_memory_under_pressure();
            flush_deferred_anonymous_lanes(/*wait_for_copies=*/true);
            try { flush_lane_slot_releases(); } catch (...) {}
            reclaim_kv_reserves_for(*decoder);
            trim_default_cuda_mem_pool(device.device);
            if (!retry_map()) {
                while (evict_oldest_retained_lane()) {
                    try { flush_lane_slot_releases(); } catch (...) {}
                    reclaim_kv_reserves_for(*decoder);
                    trim_default_cuda_mem_pool(device.device);
                    if (retry_map()) { break; }
                }
                if (!retry_map()) {
                    throw DeviceOutOfMemory("workspace prefix pool out of device memory");
                }
            }
        }
    }
    workspace_mapped_high_water_ = std::max(
        workspace_mapped_high_water_,
        std::min(workspace_storage.capacity(), workspace_prefix_pool_->mapped_bytes()));
}

void ProgramImplCore::mark_workspace_usage(std::size_t phase_bytes) {
    ensure_workspace_bytes(phase_bytes);
    workspace_logical_peak_bytes = std::max(workspace_logical_peak_bytes, phase_bytes);
}

void ProgramImplCore::enqueue_dflash_context_append(std::span<const std::uint32_t> lanes,
                                                    std::span<const std::uint32_t> starts,
                                                    std::span<const std::uint32_t> counts) {
    if (speculative_backend != SpeculativeBackend::DFlash || !dflash || !io.dflash_decode ||
        lanes.empty() || lanes.size() > batch_capacity || starts.size() != lanes.size() ||
        counts.size() != lanes.size()) {
        throw std::logic_error("DFlash context append has invalid membership");
    }
    // DSpark on a pipeline: only the stage with the head holds the drafter (and its context); the others skip it.
    if (family::dspark_drafter<Variant>(cfg) && pipeline_stage() && !stage_holds_head()) { return; }
    disarm_dflash_doorbell_if_needed(io.dflash_decode);

    std::uint32_t minimum_count = draft_window + 1U;
    std::uint32_t maximum_count = 0;
    *dflash_host_ingress        = {};
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        const std::uint32_t lane = lanes[row];
        if (lane >= max_concurrency || counts[row] == 0 || counts[row] > draft_window + 1U ||
            std::find(lanes.begin(), lanes.begin() + static_cast<std::ptrdiff_t>(row), lane) !=
                lanes.begin() + static_cast<std::ptrdiff_t>(row)) {
            throw std::logic_error("DFlash context append contains an invalid row");
        }
        SequenceState& sequence   = sequences[lane];
        const std::uint32_t start = starts[row];
        const std::uint64_t end64 = static_cast<std::uint64_t>(start) + counts[row];
        const std::uint32_t end   = static_cast<std::uint32_t>(end64);
        if (!sequence.kv || sequence.kv->text.bound_row() < 0 ||
            (dflash->full && (!sequence.kv->backend || sequence.kv->backend->bound_row() < 0)) || end64 > capacity) {
            throw std::logic_error("DFlash context append is outside retained target storage");
        }
        dflash_host_ingress->context_frontiers[row] =
            checked_i32(start, "DFlash append context frontier");
        dflash_host_ingress->execution_frontiers[row] =
            checked_i32(end, "DFlash append target frontier");
        dflash_host_ingress->dflash_kv_table_rows[row] = draft_kv_row(cfg, sequence);
        dflash_host_ingress->lanes[row]                = static_cast<std::int32_t>(lane);
        materialize_sequence_kv(sequence, std::max(sequence.text_kv_valid, end), end);
        minimum_count = std::min(minimum_count, counts[row]);
        maximum_count = std::max(maximum_count, counts[row]);
    }

    family::DFlashDecodeState& frame = *io.dflash_decode;
    static const bool enq_mapped = [] {
        const char* raw = std::getenv("LUMENFOLD_DFLASH_MAPPED_INGRESS");
        return !(raw != nullptr && std::atoi(raw) == 0);
    }();
    if (dflash_mapped_ingress_dev_ != nullptr && enq_mapped) {
        std::atomic_thread_fence(std::memory_order_release);
        ops::detail::dflash_copy_ingress_mapped_launch(
            frame.ingress.data, dflash_mapped_ingress_dev_,
            ops::detail::DFlashIngressCopyLayout{
                static_cast<std::uint32_t>(offsetof(family::DFlashDecodeIngress, anchors)),
                static_cast<std::uint32_t>(offsetof(family::DFlashDecodeIngress, execution_frontiers)),
                static_cast<std::uint32_t>(offsetof(family::DFlashDecodeIngress, context_frontiers)),
                static_cast<std::uint32_t>(offsetof(family::DFlashDecodeIngress, proposal_extents)),
                static_cast<std::uint32_t>(offsetof(family::DFlashDecodeIngress, target_valid_columns)),
                static_cast<std::uint32_t>(offsetof(family::DFlashDecodeIngress, target_rope_positions)),
                static_cast<std::uint32_t>(offsetof(family::DFlashDecodeIngress, text_kv_table_rows)),
                static_cast<std::uint32_t>(offsetof(family::DFlashDecodeIngress, dflash_kv_table_rows)),
                static_cast<std::uint32_t>(offsetof(family::DFlashDecodeIngress, lanes)),
                static_cast<std::uint32_t>(offsetof(family::DFlashDecodeIngress, lora_slots)),
                static_cast<std::uint32_t>(offsetof(family::DFlashDecodeIngress, sampling)),
                static_cast<std::uint32_t>(sizeof(ops::SamplingConfig)),
            },
            static_cast<std::int32_t>(lanes.size()),
            static_cast<std::int32_t>(draft_window + 1U), device.stream);
    } else {
        CUDA_CHECK(cudaMemcpyAsync(frame.ingress.data, dflash_host_ingress,
                                   sizeof(family::DFlashDecodeIngress), cudaMemcpyHostToDevice,
                                   device.stream));
    }
    const auto batch     = static_cast<std::int32_t>(lanes.size());
    Tensor lane_tensor   = frame.lanes.slice(0, 0, batch);
    Tensor device_starts = frame.context_frontiers.slice(0, 0, batch);
    Tensor device_ends   = frame.execution_frontiers.slice(0, 0, batch);
    Tensor table_rows    = frame.dflash_kv_table_rows.slice(0, 0, batch);
    Tensor positions     = frame.append_positions.slice(1, 0, batch);
    Tensor device_counts = frame.append_counts.slice(0, 0, batch);

    mark_workspace_usage(workspace_plan.dflash_context);
    work.reset();
    Tensor features =
        work.alloc(DType::BF16, {model.geometry.dflash.feature_rows,
                                 static_cast<std::int32_t>(draft_window + 1U), batch});
    ops::prepare_ragged_prefix(dflash->pending_features, lane_tensor, device_starts, device_ends,
                               features, positions, device_counts, device.stream);

    schedule::DFlashAppendContext state{{device, model, work, decoder->linear_attention,
                                         replay_records ? &*replay_records : nullptr, io,
                                         prefill_hidden, prefill_chunk, proposal_head,
                                         &decoder->ple, stage},
                                        *dflash};
    schedule::dflash_append_context(state, features, positions, device_counts, lane_tensor,
                                    table_rows, {minimum_count, maximum_count});
}

void ProgramImplCore::validate_licensed_tokens(std::span<const TokenId> tokens) const {
    for (const TokenId token : tokens) {
        if (token < 0 || token >= cfg.token_domain) {
            throw std::runtime_error("target returned a token outside the 248077-token domain");
        }
    }
}

runtime::PrefillStepResult ProgramImplCore::advance_prefill(SequenceState& sequence,
                                                            RequestControl& request,
                                                            bool bridge_only) {
    if (request.lifecycle != Lifecycle::Prefilling || !request.prefill) {
        throw std::logic_error("staged prefill step requires an active concurrent request");
    }
    // A prompt that selects no adapter prefills on the base routes (#262), through the prefill
    // graphs of that flavor (PrefillGraphFamily::Key) where it replays one.
    ops::ScopedLoraBaseRound base_scope(base_rounds_ && request.lora_slot < 0);

    RequestControl::Prefill& staged = *request.prefill;
    const runtime::BeginSummary summary{.prompt_tokens        = staged.prompt_tokens,
                                        .reused_prompt_tokens = staged.base,
                                        .prefix_reuse_path    = reported_reuse(staged)};
    std::uint32_t processed_prompt_tokens = 0;
    const auto started                    = Clock::now();
    disarm_dflash_doorbell_if_needed(io.dflash_decode);
    try {
        const std::uint32_t qos_cap = runtime::ScopedQosPrefillCap::current();
        if (staged.vision && staged.cursor < staged.prompt_tokens) {
            std::uint32_t encode_chunk = prefill_chunk;
            if (qos_cap != 0) {
                const std::uint32_t capped = std::min(prefill_chunk, std::max<std::uint32_t>(qos_cap, 1U));
                if (staged.vision->chunk_length(staged.cursor, capped) != 0) {
                    encode_chunk = capped;
                }
            }
            const auto nominal = std::min(encode_chunk, staged.prompt_tokens - staged.cursor);
            if (!staged.vision->chunk_ready(staged.cursor, nominal)) {
                if (staged.media_workspace) {
                    workspace_logical_peak_bytes =
                        std::max(workspace_logical_peak_bytes, workspace_plan.vision_encode);
                } else {
                    mark_workspace_usage(workspace_plan.vision_encode);
                }
                const bool ready = schedule::advance_vision_encoding(*staged.vision, staged.cursor,
                    nominal, request.lora_slot, device.stream);
                device.synchronize();
                staged.vision->release_encoded_media_payloads();
                staged.elapsed_seconds += std::chrono::duration<double>(Clock::now() - started).count();
                if (round_trace_enabled()) {
                    std::fprintf(stderr, "round-trace: vision-step lane=%u complete=%d\n", sequence.lane, int(ready));
                }
                return runtime::PrefillStepResult{.summary = summary, .processed_prompt_tokens = 0};
            }
        }
        if (staged.cursor == staged.base && staged.base > 0 && staged.base < staged.prompt_tokens &&
            request.prompt_logprobs >= 0 && sequence.cached_scores.size() <= staged.base) {
            const auto& boundary = is_rewrite_checkpoint_restore(staged.reuse)
                ? sequence.rewrite_checkpoint_hidden : sequence.tail_hidden;
            score_prefill_hidden(sequence.lane, boundary, staged.base - 1);
        }
        if (staged.use_graph &&
            !acquire_lane_state_with_reclaim(
                static_cast<std::uint32_t>(
                    LinearStateSlots::prefill_scratch_state_slot(max_concurrency)))) {
            staged.use_graph = false;
        }
        schedule::PrefillContext schedule_state{
            {device, model, work, decoder->linear_attention,
             replay_records ? &*replay_records : nullptr, io, prefill_hidden, prefill_chunk,
             proposal_head, &decoder->ple, stage},
            text_kv_view(sequence),
            mtp_kv_view(sequence),
            decoder->text_kv,
            request.target_only ? nullptr : decoder->mtp_cache(),
            dflash && !request.target_only ? &*dflash : nullptr,
            staged.cursor,
            static_cast<const ops::SamplingConfig*>(
                sampling_config.slice(1, static_cast<std::int32_t>(sequence.lane), 1).data),
            &sequence.rewrite_checkpoint_hidden,
            // Graph prompts run every chunk (graph or eager fallback alike) on
            // the shared scratch state slot (PATCHES.md #27).
            staged.use_graph
                ? LinearStateSlots::prefill_scratch_state_slot(max_concurrency)
                : LinearStateSlots::current_state_slot(sequence.lane, max_concurrency),
            staged.rewrite_checkpoint_capture
                ? LinearStateSlots::rewrite_checkpoint_state_slot(sequence.lane, max_concurrency)
                : kNoRewriteCheckpointSlot,
            staged.initial_mtp_extent,
            sequence.lane,
            staged.use_graph && prefill_graphs.has_value() ? &*prefill_graphs : nullptr,
            requests[sequence.lane].lora_slot};
        schedule_state.score_prompt = request.prompt_logprobs >= 0;
        schedule_state.rope_delta         = staged.prompt.rope_delta;
        schedule_state.score_prompt_start = std::max<std::size_t>(1, sequence.cached_scores.size());
        schedule_state.score_prompt_end = staged.prompt_tokens;
        schedule_state.logprob_observer = score_observer(sequence.lane);

        // The single-sequence table-row scalars are staged when a lane binds its KV, but an
        // admission between that bind and this launch binds another lane and restages them —
        // every lone prefill of the first lane then wrote its KV through the second lane's
        // block table, and read its own page's previous occupant back for the rest of the
        // request. Stage this lane's rows here, at launch, as the mixed round does per segment.
        set_device_i32(io.text_kv_table_row, sequence.kv->text.bound_row());
        set_device_i32(io.backend_kv_table_row,
                       sequence.kv->backend ? sequence.kv->backend->bound_row() : 0);

        if (dflash && io.dflash_decode) {
            // Set the prefill controls without touching the decode DMA source.
            Tensor lane                                  = io.dflash_decode->lanes.slice(0, 0, 1);
            Tensor row = io.dflash_decode->dflash_kv_table_rows.slice(0, 0, 1);
            set_device_i32(lane, static_cast<std::int32_t>(sequence.lane));
            set_device_i32(row, draft_kv_row(cfg, sequence));
        }

        if (staged.mtp_bridge == MtpBridgeMode::BeforeSuffix) {
            if (staged.cursor != staged.base || staged.base == 0 ||
                staged.cursor >= staged.prompt_tokens) {
                throw std::logic_error("staged MTP bridge is outside the reusable suffix");
            }
            mark_workspace_usage(workspace_plan.mtp_prefill);
            const Tensor& previous_hidden = is_rewrite_checkpoint_restore(staged.reuse)
                                                ? sequence.rewrite_checkpoint_hidden
                                                : sequence.tail_hidden;
            const schedule::MtpBridgeInput bridge{
                .previous_hidden = &previous_hidden,
                .position        = checked_i32(staged.base - 1, "MTP bridge position"),
                .rope_position   = prompt_rope_position(staged.prompt, staged.base - 1),
            };
            // The bridge runs the head, which only the stage with the logits carries; a
            // stage before it keeps the bookkeeping and nothing else.
            if (stage_holds_head()) {
                if (staged.vision) {
                    schedule::mtp_bridge_multimodal(schedule_state, staged.prompt, *staged.vision,
                                                    bridge);
                } else {
                    Tensor bridge_token = io.mtp->target_input_ids.slice(0, 0, 1);
                    const TokenId token = staged.prompt.token_ids[staged.base];
                    CUDA_CHECK(cudaMemcpyAsync(bridge_token.data, &token, sizeof(token),
                                               cudaMemcpyHostToDevice, device.stream));
                    schedule::mtp_bridge_and_propose(schedule_state, bridge_token, previous_hidden,
                                                     bridge.position, bridge.rope_position, false);
                }
            }
            sequence.mtp_kv_valid = staged.base;
            staged.mtp_bridge     = MtpBridgeMode::None;
        }
        if (bridge_only) {
            staged.elapsed_seconds += std::chrono::duration<double>(Clock::now() - started).count();
            return runtime::PrefillStepResult{.summary = summary, .processed_prompt_tokens = 0};
        }

        if (staged.cursor < staged.prompt_tokens) {
            std::uint32_t effective_chunk = prefill_chunk;
            if (qos_cap != 0 && !ops::batch_invariant()) {
                const std::uint32_t capped = std::min(prefill_chunk, std::max<std::uint32_t>(qos_cap, 1U));
                if (!staged.vision || staged.vision->chunk_length(staged.cursor, capped) != 0) {
                    effective_chunk = capped;
                }
            }
            std::uint32_t nominal = std::min(effective_chunk, staged.prompt_tokens - staged.cursor);
            // --batch-invariant: the same fixed cuts a shared round would make.
            if (ops::batch_invariant() && !staged.vision) { nominal = invariant_prefill_piece(staged); }
            if (const auto boundary = staged.chunk_boundary(); boundary && staged.cursor < *boundary) {
                nominal = std::min(nominal, *boundary - staged.cursor);
            }
            const bool final_candidate = staged.cursor + nominal == staged.prompt_tokens;
            mark_workspace_usage(staged.prepare_mtp ? workspace_plan.mtp_prefill_b1
                                                    : workspace_plan.text_prefill_b1);
            if (!request.target_only && speculative_backend == SpeculativeBackend::DFlash) {
                mark_workspace_usage(workspace_plan.dflash_context);
            }
            schedule::PrefillChunkResult result;
            if (staged.use_graph) {
                materialize_graph_chunk_window(sequence, staged.cursor, nominal);
                // Chunk-atomic scratch ownership: restore this prompt's state into the shared
                // scratch slot right before its chunk runs (the lane slot always holds the
                // prompt's current state — zeros after a reset, the resident state for
                // prefix-append, or the previous chunk's save).
                decoder->copy_state_slot(
                    LinearStateSlots::current_state_slot(sequence.lane, max_concurrency),
                    LinearStateSlots::prefill_scratch_state_slot(max_concurrency), device.stream);
            }
            const std::optional<std::uint32_t> rewrite_checkpoint_capture_frontier =
                staged.rewrite_checkpoint_capture
                    ? std::optional<std::uint32_t>(staged.rewrite_checkpoint_capture->frontier)
                    : std::nullopt;
            // Window-bounded KV maps each chunk's window pages as the chunk runs (admission mapped
            // only the full-context planes of the whole prompt). On the graph path too: near capacity
            // the graph window above maps nothing and the eager body runs (prepare is idempotent).
            if (window_paging()) {
                materialize_sequence_kv(sequence, staged.cursor + nominal, 0);
            }
            if (staged.vision) {
                if (staged.media_workspace) {
                    workspace_logical_peak_bytes =
                        std::max(workspace_logical_peak_bytes, workspace_plan.vision_encode);
                } else {
                    mark_workspace_usage(workspace_plan.vision_encode);
                }
                result = schedule::prefill_multimodal_chunk(
                    schedule_state, staged.prompt, *staged.vision, nominal,
                    rewrite_checkpoint_capture_frontier, final_candidate);
            } else {
                result = schedule::prefill_text_chunk(
                    schedule_state, std::span<const TokenId>(staged.prompt.token_ids), nominal,
                    rewrite_checkpoint_capture_frontier, final_candidate);
            }
            if (result.layer_slice_pending) {
                staged.elapsed_seconds += std::chrono::duration<double>(Clock::now() - started).count();
                if (round_trace_enabled()) {
                    std::fprintf(stderr, "round-trace: image-text-step lane=%u cursor=%u\n",
                                 sequence.lane, staged.cursor);
                }
                return runtime::PrefillStepResult{.summary = summary, .has_stage_residual = true};
            }
            if (result.processed_tokens == 0 || result.processed_tokens > nominal) {
                throw std::logic_error("ordinary prefill chunk made invalid progress");
            }
            processed_prompt_tokens = result.processed_tokens;
            if (request.capture_routing) {
                // Columns [0, processed) of this chunk are prompt positions [cursor, cursor + processed).
                read_routing_columns(sequence.lane, staged.cursor, result.processed_tokens);
            }
            if (staged.vision) { staged.vision->release_encoded_media_payloads(); }
            if (std::getenv("LUMENFOLD_PREFILL_TIMING") != nullptr) {
                std::fprintf(stderr, "prefill-timing: chunk nominal %u processed %u final %d\n",
                             nominal, result.processed_tokens, int(result.finalized));
            }
            {
                static const bool state_trace =
                    std::getenv("LUMENFOLD_STATE_TRACE") != nullptr;
                if (state_trace || round_trace_enabled()) {
                    std::fprintf(stderr,
                                 "round-trace: prefill lane=%u cursor=%u nominal=%u graph=%d\n",
                                 sequence.lane, staged.cursor, nominal, int(staged.use_graph));
                }
            }
            if (staged.use_graph) {
                // Chunk-atomic scratch ownership: save the chunk's end state back to the lane
                // so the next chunk (this prompt's or another's) can restore its own.
                decoder->copy_state_slot(
                    LinearStateSlots::prefill_scratch_state_slot(max_concurrency),
                    LinearStateSlots::current_state_slot(sequence.lane, max_concurrency),
                    device.stream);
            }
            staged.cursor += result.processed_tokens;
            if (staged.rewrite_checkpoint_capture &&
                staged.cursor == staged.rewrite_checkpoint_capture->frontier) {
                decoder->copy_state_slot(
                    LinearStateSlots::current_state_slot(sequence.lane, max_concurrency),
                    LinearStateSlots::rewrite_checkpoint_state_slot(sequence.lane, max_concurrency),
                    device.stream);
            }
            if (staged.media_budget && staged.vision_plan) {
                std::uint32_t last_image = 0;
                for (const auto& use : staged.vision_plan->uses) {
                    last_image = std::max(last_image, use.end);
                }
                // The image tokens are in the residual. cudaFree inside release waits for the
                // chunk that just read them, then the live pages go back to the KV pool.
                if (!staged.keep_media_for_recompute && last_image != 0 &&
                    staged.cursor >= last_image) {
                    staged.media_budget->release();
                }
            }
            sequence.text_kv_valid = staged.cursor;
            if (window_paging()) { settle_window_kv(sequence); }
            if (staged.prepare_mtp) { sequence.mtp_kv_valid = staged.cursor; }
            if (!request.target_only && speculative_backend == SpeculativeBackend::DFlash) {
                sequence.dflash_context_frontier = staged.cursor;
            }
            if (staged.shared_capture && staged.cursor == *staged.shared_capture) {
                // The chunk's last column, which the chunk left in place.
                capture_shared_prefix(sequence, staged,
                                      prefill_hidden.slice(
                                          1, static_cast<std::int32_t>(result.processed_tokens) - 1, 1));
            }

            if (!result.finalized) {
                if (staged.cursor == staged.prompt_tokens) {
                    throw std::logic_error("staged prefill reached the prompt without sampling");
                }
                staged.elapsed_seconds +=
                    std::chrono::duration<double>(Clock::now() - started).count();
                // lumenfold vendor patch (PATCHES.md #23): segment timing probe.
                if (std::getenv("LUMENFOLD_PREFILL_TIMING") != nullptr) {
                    std::fprintf(
                        stderr, "prefill-timing: slice %.3f ms (cursor %u/%u)\n",
                        std::chrono::duration<double>(Clock::now() - started).count() * 1e3,
                        staged.cursor, staged.prompt_tokens);
                }
                return runtime::PrefillStepResult{
                    .summary = summary, .processed_prompt_tokens = processed_prompt_tokens};
            }
            if (staged.cursor != staged.prompt_tokens) {
                throw std::logic_error("staged prefill sampled before the prompt frontier");
            }
            // (The chunk-atomic save above already parked the final state in the lane slot.)
            copy_tail(sequence, prefill_hidden.slice(
                                    1, static_cast<std::int32_t>(result.processed_tokens) - 1, 1));
        } else {
            if (!ensure_round_prefix_ranges(1U, 0, 0, 0, 0, 0)) {
                throw DeviceOutOfMemory("round prefix pool out of device memory during prefill");
            }
            mark_workspace_usage(workspace_plan.ordinary_round_b1);
            if (!sequence.tail_hidden_valid) {
                throw std::logic_error("zero-suffix reuse has no target tail hidden");
            }
            if (round_trace_enabled()) {
                std::fprintf(stderr, "round-trace: zero-suffix lane=%u prompt_tokens=%u\n",
                             sequence.lane, staged.prompt_tokens);
            }
            // A decision's first token needs its candidates' logits and nothing else (#14's
            // latency follow-up): their head rows alone, no sampling, the same values. Up to 16
            // candidates: each row is its own small launch, and past a few dozen the whole head
            // is cheaper.
            const bool candidate_only =
                candidate_only_first_tokens() && stage_holds_head() &&
                (speculative_backend == SpeculativeBackend::None || request.target_only) &&
                !request.next_token_candidates.empty() && request.next_token_candidates.size() <= 16 &&
                !request.gpu_prefix && !request.save_gpu_prefix &&
                request.top_logprobs < 0 && request.prompt_logprobs < 0 &&
                request.constraint == nullptr && request.logit_bias_host.empty() &&
                request.lora_slot < 0;
            if (candidate_only) {
                schedule_state.candidate_only   = std::span<const std::int32_t>(
                    request.next_token_candidates.data(), request.next_token_candidates.size());
                schedule_state.candidate_logits = &request.next_token_logits;
            }
            schedule::sample_from_hidden(schedule_state, sequence.tail_hidden,
                                         checked_i32(staged.prompt_tokens, "sample position"),
                                         ops::kSamplePurposePrefill);
            set_device_i32(io.rope_pos, checked_i32(staged.prompt_tokens, "rope position") +
                                            sequence.rope_delta);
            if (staged.prepare_mtp) {
                if (staged.mtp_bridge != MtpBridgeMode::AfterExactHit) {
                    throw std::logic_error("zero-suffix MTP reuse has no exact-hit bridge");
                }
                mark_workspace_usage(workspace_plan.mtp_prefill_b1);
                if (stage_holds_head()) {
                    const auto bridge_rope =
                        prompt_rope_position(staged.prompt, staged.prompt_tokens - 1);
                    schedule::mtp_bridge_and_propose(
                        schedule_state, io.token, sequence.tail_hidden,
                        checked_i32(staged.prompt_tokens - 1, "MTP full-prefix bridge position"),
                        bridge_rope, staged.initial_mtp_extent != 0);
                }
                sequence.mtp_kv_valid = staged.prompt_tokens;
                staged.mtp_bridge     = MtpBridgeMode::None;
            }
        }

        copy_round_token();
        std::array<TokenId, family::kMtpDecodeMaximumDrafts> initial_drafts{};
        // A stage without the head proposed nothing; it adopts the head stage's first drafts
        // (adopt_lane_draft_state) and starts with none of its own.
        const std::uint32_t proposed_extent = stage_holds_head() ? staged.initial_mtp_extent : 0U;
        if (staged.prepare_mtp && proposed_extent != 0) {
            CUDA_CHECK(cudaMemcpyAsync(initial_drafts.data(), io.mtp->draft_tokens.data,
                                       proposed_extent * sizeof(TokenId),
                                       cudaMemcpyDeviceToHost, device.stream));
        }
        const auto pre_sync = Clock::now();
        device.synchronize();
        staged.elapsed_seconds += std::chrono::duration<double>(Clock::now() - started).count();
        // lumenfold vendor patch (PATCHES.md #23): segment timing probe.
        if (std::getenv("LUMENFOLD_PREFILL_TIMING") != nullptr) {
            std::fprintf(stderr, "prefill-timing: compute+sync %.3f ms (sync tail %.3f ms)\n",
                         std::chrono::duration<double>(Clock::now() - started).count() * 1e3,
                         std::chrono::duration<double>(Clock::now() - pre_sync).count() * 1e3);
        }
        const double vision_seconds = staged.vision ? staged.vision->elapsed_seconds() : 0.0;
        const std::optional<RewriteCheckpointSpec> rewrite_checkpoint_capture =
            staged.rewrite_checkpoint_capture;
        const std::uint32_t prompt_tokens = staged.prompt_tokens;

        validate_licensed_tokens(std::span<const TokenId>(host_tokens, 1));
        if (sequence.ledger.size() != prompt_tokens) {
            throw std::logic_error("candidate token ledger does not match prompt length");
        }
        sequence.ledger.push_back(host_tokens[0]);
        if (round_trace_enabled()) {
            std::fprintf(stderr, "round-trace: sampled prefill lane=%u pos=%zu token=%d\n",
                         sequence.lane, sequence.ledger.size() - 1, host_tokens[0]);
        }
        round_trace_state(decoder->linear_attention, device.stream, "post-prefill");
        sequence.prefix_identity.append_generated(1, sequence.rope_delta);
        sequence.text_kv_valid = prompt_tokens;
        if (staged.prepare_mtp) {
            if (sequence.mtp_kv_valid != prompt_tokens) {
                throw std::logic_error("staged MTP prefill did not reach the prompt frontier");
            }
            sequence.mtp_draft_count = proposed_extent;
            std::copy_n(initial_drafts.begin(), proposed_extent, sequence.mtp_drafts.begin());
        } else if (!request.target_only && speculative_backend == SpeculativeBackend::DFlash &&
                   sequence.dflash_context_frontier != prompt_tokens) {
            throw std::logic_error("staged DFlash prefill did not reach the prompt frontier");
        }
        sequence.tail_hidden_valid      = true;
        request.timings.vision_seconds  = vision_seconds;
        request.timings.prefill_seconds = std::max(0.0, staged.elapsed_seconds - vision_seconds);
        if (rewrite_checkpoint_capture) {
            const std::uint32_t frontier = rewrite_checkpoint_capture->frontier;
            if (frontier == 0 || frontier > prompt_tokens || sequence.text_kv_valid < frontier) {
                throw std::logic_error("rewrite checkpoint was not materialized by Text prefill");
            }
            if (!request.target_only && speculative_backend == SpeculativeBackend::Mtp &&
                (!staged.prepare_mtp || sequence.mtp_kv_valid < frontier - 1)) {
                throw std::logic_error("rewrite checkpoint has no complete MTP prefix");
            }
            if (!request.target_only && speculative_backend == SpeculativeBackend::DFlash &&
                (!dflash || !sequence.kv || (dflash->full && !sequence.kv->backend) ||
                 sequence.dflash_context_frontier < frontier)) {
                throw std::logic_error("rewrite checkpoint has no complete DFlash prefix");
            }
            sequence.rewrite_checkpoint = RewriteCheckpoint{
                .valid = true, .kind = rewrite_checkpoint_capture->kind, .frontier = frontier};
        }

        staged.prompt.release_all_media_payloads();

        request.prefill.reset();
        request.pending   = PendingCandidate{.kind          = PendingKind::Begin,
                                             .base_E        = 0,
                                             .base_S        = 0,
                                             .prompt_tokens = prompt_tokens,
                                             .produced      = 1};
        // Kept for the life of the request, not just this pending step: the
        // minimum-length barrier measures what has been generated as the ledger
        // beyond the prompt, every round. A resumed request's own prompt is shorter than the
        // prefill's by the tokens it had generated.
        request.prompt_tokens = prompt_tokens - request.resumed_tokens;
        request.lifecycle = Lifecycle::Pending;
        return runtime::PrefillStepResult{
            .summary = summary,
            .round   = runtime::GeneratedRound{
                .tokens   = std::span<const TokenId>(host_tokens, 1),
                .logprobs = std::span<const float>(host_token_logprob, 1)},
            .processed_prompt_tokens = processed_prompt_tokens,
            .complete                = true,
        };
    } catch (...) {
        try {
            device.synchronize();
        } catch (...) {}
        clear_lane(sequence, request);
        throw;
    }
}

// Launch half of the round lifecycle (runtime/contract/round_lifecycle.h):
// enqueue the round and its egress copies, record what consume will need, and
// return WITHOUT synchronizing.
runtime::RoundHandle
ProgramImplCore::launch_ordinary_round(std::span<const std::uint32_t> lanes,
                                       std::span<const runtime::RoundBudget> budgets) {
    if (speculative_backend != SpeculativeBackend::None) {
        throw std::logic_error("ordinary batch execution requires the ordinary backend");
    }
    if (lanes.empty() || lanes.size() > batch_capacity || budgets.size() != lanes.size()) {
        throw std::invalid_argument("ordinary batch membership is invalid");
    }
    disarm_dflash_doorbell_if_needed(io.dflash_decode);

    std::uint32_t maximum_frontier = 0;
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        const std::uint32_t lane = lanes[row];
        if (lane >= max_concurrency ||
            std::find(lanes.begin(), lanes.begin() + static_cast<std::ptrdiff_t>(row), lane) !=
                lanes.begin() + static_cast<std::ptrdiff_t>(row)) {
            throw std::invalid_argument("ordinary batch contains an invalid or duplicate lane");
        }
        const SequenceState& sequence = sequences[lane];
        const RequestControl& request = requests[lane];
        if (request.lifecycle != Lifecycle::Active ||
            budgets[row].generated_tokens_remaining == 0 || !sequence.kv ||
            sequence.kv->text.bound_row() < 0 || sequence.execution_frontier >= capacity ||
            sequence.ledger_frontier != sequence.execution_frontier + 1 ||
            sequence.ledger.size() != sequence.ledger_frontier ||
            sequence.prefix_identity.size() != sequence.ledger_frontier) {
            throw std::logic_error("ordinary batch row is not decode-ready");
        }
        maximum_frontier = std::max(maximum_frontier, sequence.execution_frontier);
    }

    // No row selects an adapter: the round takes the base routes, eagerly or through the
    // graphs captured for them (#262). Held to the end of the launch, which is where the body
    // runs when no graph replays it.
    const bool base_round = base_round_for(lanes);
    ops::ScopedLoraBaseRound base_scope(base_round);

    const auto start = Clock::now();
    round_trace_state(decoder->linear_attention, device.stream, "pre-ordinary");
    try {
        settle_deferred_folds(lanes);
        // Round chaining (PATCHES.md #32): launch up to round_burst_limit
        // consecutive rounds; the chained flavor consumes the previous
        // round's sampled tokens device-side, async D2H DMA stages earlier
        // rounds' egress into pinned burst slots before the next round
        // overwrites ordinary.egress (leaving burst == 1 and the final round
        // zero-overhead in ordinary_host_egress), and one synchronize covers
        // the whole burst.
        std::uint32_t burst = std::min(round_burst_limit, kChainBurstLimit);
        for (const runtime::RoundBudget& budget : budgets) {
            burst = std::min(burst, budget.generated_tokens_remaining);
        }
        burst = std::min(burst, capacity - maximum_frontier);
        for (const auto lane : lanes) {
            burst = std::min(burst, dspark_barrier_draws_if<Variant>(cfg, requests[lane], sequences[lane]));
        }
        // A chained burst stages each row's config once, so a reply-phase row before its answer takes one round at a
        // time and the round after its switch is staged with the reply values. BATCH-WIDE, like a constrained row:
        // while any such row is in this ordinary round, the whole batch runs unchained (speculative rounds -- MTP,
        // DFlash -- do not chain and are not affected).
        if (burst == 0 || pipeline_stage() || std::any_of(lanes.begin(), lanes.end(), [&](auto lane) {
                return requests[lane].constraint != nullptr || requests[lane].reply.pending();
            })) { burst = 1; }

        const std::uint32_t ordinary_rows = static_cast<std::uint32_t>(lanes.size());
        if (!ensure_round_prefix_ranges(ordinary_rows, 0, 0, 0, 0, 0)) {
            throw std::bad_alloc();
        }
        DecodeGraphFamily* ordinary_family   = nullptr;
        DecodeGraphProfile* ordinary_profile = nullptr;
        DecodeGraphFamily* chained_family    = nullptr;
        DecodeGraphProfile* chained_profile  = nullptr;
        DecodeGraphExecutable* executable    = nullptr;
        DecodeGraphExecutable* chained       = nullptr;
        ops::GqaExecutionEnvelope envelope{maximum_frontier + 1, maximum_frontier + burst};
        if (use_cuda_graph) {
            ordinary_family = &ordinary_graphs.of(base_round);
            ordinary_profile =
                &select_graph_profile(*ordinary_family, static_cast<std::uint32_t>(lanes.size()),
                                      maximum_frontier, "ordinary batch");
            envelope = {ordinary_profile->min_execution_frontier + 1,
                        ordinary_profile->max_execution_frontier + 1};
            burst = std::min(burst,
                             ordinary_profile->max_execution_frontier - maximum_frontier + 1);
            const bool ordinary_will_run_eager =
                ordinary_profile->batch_size > eager_decode_graph_batch_limit_ &&
                !ordinary_profile->definition.ready() &&
                !lazy_batch_warmed(*ordinary_family, ordinary_profile->batch_size);
            if (!ordinary_will_run_eager && burst > 1 &&
                !ordinary_chained_graphs.of(base_round).profiles.empty()) {
                chained_family  = &ordinary_chained_graphs.of(base_round);
                chained_profile = &select_graph_profile(
                    *chained_family, static_cast<std::uint32_t>(lanes.size()), maximum_frontier,
                    "ordinary chained batch");
            } else {
                burst = 1;
            }
        }

        for (std::size_t row = 0; row < lanes.size(); ++row) {
            SequenceState& sequence            = sequences[lanes[row]];
            RequestControl& request            = requests[lanes[row]];
            const std::uint32_t frontier       = sequence.execution_frontier;
            ordinary_host_ingress->tokens[row] = sequence.ledger.back();
            if (round_trace_enabled()) {
                std::fprintf(stderr, "round-trace: ordinary row=%zu lane=%u frontier=%u token=%d table_row=%d\n",
                             row, sequence.lane, sequence.execution_frontier, sequence.ledger.back(),
                             sequence.kv->text.bound_row());
            }
            ordinary_host_ingress->cache_positions[row] =
                checked_i32(frontier, "ordinary batch position");
            ordinary_host_ingress->rope_positions[row] =
                checked_i32(frontier, "ordinary batch RoPE position") + sequence.rope_delta;
            ordinary_host_ingress->text_kv_table_rows[row] = sequence.kv->text.bound_row();
            ordinary_host_ingress->lanes[row]    = static_cast<std::int32_t>(sequence.lane);
            ordinary_host_ingress->sampling[row] = staged_sampling(request, sequence);
            ordinary_host_ingress->lora_slots[row] = request.lora_slot;
            if (std::getenv("LUMENFOLD_LORA_DEBUG") != nullptr) {
                std::fprintf(stderr, "lora-debug: row=%zu lane=%u slot=%d\n", row,
                             static_cast<unsigned>(sequence.lane), request.lora_slot);
            }
            materialize_sequence_kv(sequence, frontier + burst, 0);
        }

        schedule::OrdinaryBatchContext schedule_state{
            {device, model, work, decoder->linear_attention,
             replay_records ? &*replay_records : nullptr, io, prefill_hidden, prefill_chunk,
             proposal_head, &decoder->ple, stage},
            decoder->text_kv,
            *io.ordinary,
            *ordinary_host_ingress,
            *ordinary_host_egress,
            tail_hidden_store,
            chain_one};

        if (!ensure_round_prefix_ranges(static_cast<std::uint32_t>(lanes.size()), 0, 0, 0, 0, 0)) {
            throw DeviceOutOfMemory("round prefix pool out of device memory during ordinary round");
        }
        mark_workspace_usage(lanes.size() <= 1 ? workspace_plan.ordinary_round_b1
                                               : workspace_plan.ordinary_round);
        const std::int32_t rows_i32            = static_cast<std::int32_t>(lanes.size());
        if (ordinary_family != nullptr && ordinary_profile != nullptr) {
            executable = prepare_decode_graph_for_round(
                *ordinary_family, *ordinary_profile, "ordinary batch", true, [&] {
                    schedule::capture_ordinary_decode_batch(schedule_state, rows_i32, envelope,
                                                            ordinary_profile->definition);
                });
            if (executable == nullptr) { burst = 1; }
        }
        family::OrdinaryDecodeState& ordinary = *io.ordinary;
        bool include_logprobs                  = false;
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            if (ordinary_host_ingress->sampling[row].top_logprobs >= 0) {
                include_logprobs = true;
                break;
            }
        }
        const std::size_t burst_egress_bytes = include_logprobs
            ? offsetof(family::OrdinaryDecodeEgress, scores) +
                  lanes.size() * sizeof(RawTokenScores)
            : offsetof(family::OrdinaryDecodeEgress, scores);
        for (std::uint32_t round = 0; round < burst; ++round) {
            if (round == 0) {
                schedule::ordinary_decode_batch(schedule_state, rows_i32, envelope, executable);
                if (burst > 1) {
                    // The classic round-0 body carries no chain tail; advance
                    // the frame the same way the chained flavor does so round
                    // 1 consumes round 0's sampled tokens at the next
                    // position instead of replaying round 0.
                    Tensor tokens          = ordinary.tokens.slice(0, 0, rows_i32);
                    Tensor sampled         = ordinary.sampled_tokens.slice(0, 0, rows_i32);
                    Tensor cache_positions = ordinary.cache_positions.slice(0, 0, rows_i32);
                    Tensor rope_positions  = ordinary.rope_positions.slice(0, 0, rows_i32);
                    CUDA_CHECK(cudaMemcpyAsync(tokens.data, sampled.data,
                                               lanes.size() * sizeof(std::int32_t),
                                               cudaMemcpyDeviceToDevice, device.stream));
                    ops::offset_i32_positions(cache_positions, chain_one, cache_positions,
                                              device.stream);
                    ops::offset_i32_positions(rope_positions, chain_one, rope_positions,
                                              device.stream);
                }
            } else {
                if (round == 1 && chained == nullptr && chained_family != nullptr &&
                    chained_profile != nullptr) {
                    chained = prepare_decode_graph_for_round(
                        *chained_family, *chained_profile, "ordinary chained batch", true, [&] {
                            schedule::capture_ordinary_decode_batch_chained(
                                schedule_state, rows_i32, envelope, chained_profile->definition);
                        });
                }
                schedule::ordinary_decode_batch_chained(schedule_state, rows_i32, envelope,
                                                        chained);
            }
            if (round + 1U < burst) {
                CUDA_CHECK(cudaMemcpyAsync(ordinary_burst_host_egress + round,
                                           ordinary.egress.data, burst_egress_bytes,
                                           cudaMemcpyDeviceToHost, device.stream));
            }
            if (routing_capture_enabled) {
                // Column `row` is lane `lanes[row]`'s input token of this round; each round of a
                // burst has its own slot, copied before the next round overwrites the buffer.
                enqueue_routing_copy(routing_ordinary_slot(round), 0,
                                     static_cast<std::uint32_t>(lanes.size()));
            }
        }
        in_flight_ = InFlightRound{.id    = ++in_flight_counter_,
                                   .rows  = static_cast<std::uint32_t>(lanes.size()),
                                   .burst = burst,
                                   .start = start};
        std::copy(lanes.begin(), lanes.end(), in_flight_.lanes.begin());
        return runtime::RoundHandle{.id = in_flight_.id, .rows = in_flight_.rows};
    } catch (...) {
        in_flight_.rows = 0;
        in_flight_.id   = 0;
        try {
            device.synchronize();
        } catch (...) {}
        for (const std::uint32_t lane : lanes) {
            if (lane < max_concurrency) { clear_lane(sequences[lane], requests[lane]); }
        }
        throw;
    }
}

// Consume half of the round lifecycle (runtime/contract/round_lifecycle.h).
// Everything here needs the device's answers, so this is the half that waits;
// the launch half deliberately does not, which is what lets a caller start the
// next round before this one is read back.
runtime::BatchedGeneratedRound
ProgramImplCore::consume_ordinary_round(runtime::RoundHandle handle) {
    if (!handle.valid() || handle.id != in_flight_.id) {
        throw std::logic_error("consuming a decode round that is not in flight");
    }
    struct ClearInFlight {
        InFlightRound& r;
        ~ClearInFlight() noexcept {
            r.rows = 0;
            r.id   = 0;
        }
    } clear_guard{in_flight_};
    const std::span<const std::uint32_t> lanes(in_flight_.lanes.data(), in_flight_.rows);
    const std::uint32_t burst = in_flight_.burst;
    const auto start          = in_flight_.start;
    try {
        device.synchronize();

        const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
        round_trace_state(decoder->linear_attention, device.stream, "post-round");
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            SequenceState& sequence    = sequences[lanes[row]];
            RequestControl& request    = requests[lanes[row]];
            const std::uint32_t base_E = sequence.execution_frontier;
            const std::uint32_t base_S = sequence.ledger_frontier;
            TokenId* row_tokens        = burst_tokens.data() + row * burst;
            float* row_logprobs        = burst_logprobs.data() + row * burst;
            const auto egress_for      = [&](std::uint32_t round) noexcept
                -> const family::OrdinaryDecodeEgress& {
                return (round + 1U == burst) ? *ordinary_host_egress
                                             : ordinary_burst_host_egress[round];
            };
            for (std::uint32_t round = 0; round < burst; ++round) {
                const family::OrdinaryDecodeEgress& egress = egress_for(round);
                row_tokens[round]   = egress.sampled_tokens[row];
                row_logprobs[round] = egress.sampled_logprobs[row];
            }
            validate_licensed_tokens(std::span<const TokenId>(row_tokens, burst));
            if (request.capture_routing) {
                // Round r of the burst ran the lane's token at position base_E + r.
                for (std::uint32_t round = 0; round < burst; ++round) {
                    store_routing_columns(lanes[row], routing_ordinary_slot(round),
                                          static_cast<std::uint32_t>(lanes.size()),
                                          {.column = row, .position = base_E + round, .count = 1});
                }
            }
            for (std::uint32_t round = 0; round < burst; ++round) {
                append_completion_score(lanes[row], egress_for(round).scores[row]);
            }
            sequence.text_kv_valid     = base_E + burst;
            sequence.tail_hidden_valid = true;
            for (std::uint32_t round = 0; round < burst; ++round) {
                sequence.ledger.push_back(row_tokens[round]);
                if (round_trace_enabled()) {
                    std::fprintf(stderr, "round-trace: sampled ordinary lane=%u pos=%zu token=%d\n",
                                 sequence.lane, sequence.ledger.size() - 1, row_tokens[round]);
                }
            }
            sequence.prefix_identity.append_generated(burst, sequence.rope_delta);
            burst_counts[row] = static_cast<std::int32_t>(burst);
            request.pending   = PendingCandidate{.kind          = PendingKind::Ordinary,
                                                 .base_E        = base_E,
                                                 .base_S        = base_S,
                                                 .prompt_tokens = 0,
                                                 .produced      = burst};
            request.lifecycle = Lifecycle::Pending;
            request.timings.decode_seconds += seconds;
        }
        return runtime::BatchedGeneratedRound{
            .tokens     = std::span<const TokenId>(burst_tokens.data(), lanes.size() * burst),
            .logprobs   = std::span<const float>(burst_logprobs.data(), lanes.size() * burst),
            .row_counts = std::span<const std::int32_t>(burst_counts.data(), lanes.size()),
            .row_stride = burst};
    } catch (...) {
        try {
            device.synchronize();
        } catch (...) {}
        for (const std::uint32_t lane : lanes) {
            if (lane < max_concurrency) { clear_lane(sequences[lane], requests[lane]); }
        }
        throw;
    }
}

// The synchronous form every caller used before the split: launch, then
// consume immediately. Kept so targets and tests that do not overlap read the
// same as they always did.
runtime::BatchedGeneratedRound
ProgramImplCore::decode_ordinary_batch(std::span<const std::uint32_t> lanes,
                                       std::span<const runtime::RoundBudget> budgets) {
    return consume_ordinary_round(launch_ordinary_round(lanes, budgets));
}

std::string ProgramImplCore::last_mixed_round_description(std::size_t row) const {
    const LastMixedRound& last = last_mixed_round;
    std::string out = "last mixed round: band=" + std::to_string(last.band) +
                      " graph=" + (last.graph_hit ? "1" : "0") +
                      " max_frontier=" + std::to_string(last.maximum_frontier);
    if (row < last.row_frontiers.size()) {
        out += " row_frontier=" + std::to_string(last.row_frontiers[row]);
    }
    return out;
}

std::uint32_t ProgramImplCore::invariant_prefill_chunk() const noexcept {
    if (!ops::batch_invariant()) { return 0; }
    // A mixed round's window is prefill_chunk less one column per decode row. Leaving room for
    // the widest decode batch means a staged prompt's next piece always fits beside it, so the
    // cut never has to move to where that round's window happens to end. The reserve is rounded
    // up to the 128-token alignment, so every --max-num-seqs up to 128 cuts at the same places
    // (1920 tokens apart under the default 2048-token window).
    constexpr std::uint32_t kAlignment = 128;
    const std::uint32_t decode_rows    = std::min(batch_capacity, prefill_chunk);
    const std::uint32_t reserve        = (decode_rows + kAlignment - 1) / kAlignment * kAlignment;
    const std::uint32_t chunk          = prefill_chunk > reserve ? prefill_chunk - reserve : 0;
    return std::max(chunk, kAlignment);
}

std::uint32_t
ProgramImplCore::invariant_prefill_piece(const RequestControl::Prefill& staged) const noexcept {
    const std::uint32_t chunk = invariant_prefill_chunk();
    const std::uint32_t left  = staged.prompt_tokens - staged.cursor;
    if (chunk == 0) { return left; }
    return std::min(chunk - staged.cursor % chunk, left);
}

bool ProgramImplCore::mixed_round_supported(std::uint32_t prefill_lane, std::uint32_t decode_rows) const noexcept {
    if (prefill_lane >= max_concurrency) {
        return false;
    }
    const RequestControl& request = requests[prefill_lane];
    if (request.lifecycle != Lifecycle::Prefilling || !request.prefill) { return false; }
    const RequestControl::Prefill& staged = *request.prefill;
    if (request.target_only && decode_rows > 0) return false;
    if (prefill_chunk <= decode_rows * (speculative_backend == SpeculativeBackend::DFlash ? draft_window + 1 : 1)) {
        return false;
    }
    // --batch-invariant: the prompt's next piece must fit whole beside the decode rows; a
    // smaller window would cut it where this round, not the prompt, decides.
    if (ops::batch_invariant() && staged.cursor < staged.prompt_tokens &&
        invariant_prefill_piece(staged) > prefill_chunk - decode_rows) {
        return false;
    }
    const auto reserved_columns = decode_rows *
        (speculative_backend == SpeculativeBackend::DFlash ? draft_window + 1 : 1);
    if (staged.vision && (prefill_chunk <= reserved_columns ||
        staged.vision->chunk_length(staged.cursor, prefill_chunk - reserved_columns) == 0)) {
        return false;
    }
    if (staged.vision && !staged.vision->chunk_ready(staged.cursor, prefill_chunk - reserved_columns)) {
        return false;
    }
    // A ready image may join a prefill-only pack. Preserve layer slicing beside decoders,
    // and never restart a text block whose saved residual has already advanced.
    if (staged.vision && (staged.vision->text_in_progress(staged.cursor) ||
        (decode_rows > 0 && speculative_backend == SpeculativeBackend::None &&
         staged.vision->needs_text_slicing(staged.cursor, prefill_chunk - reserved_columns)))) {
        return false;
    }
    if (staged.mtp_bridge != MtpBridgeMode::None ||
        staged.cursor >= staged.prompt_tokens || staged.prompt.token_ids.empty()) {
        return false;
    }
    if (request.target_only) return true;
    if (speculative_backend == SpeculativeBackend::Mtp) {
        // Under the draft head a mixed round takes the whole prompt and aligns the head over
        // every column but the last, which pairs with the token not yet sampled; the prompt
        // then finishes as a no-head prompt does, with a zero-suffix step off its tail hidden,
        // where the exact-hit bridge pairs that column, proposes, and hands the lane its
        // first drafts (consume marks the lane for it).
        return staged.prepare_mtp;
    }
    return !staged.prepare_mtp;
}

runtime::RoundHandle
ProgramImplCore::launch_mixed_round(std::span<const std::uint32_t> prefill_lanes,
                                       std::span<const std::uint32_t> lanes,
                                       std::span<const runtime::RoundBudget> budgets, schedule::TargetVerifyFrameView* verify) {
    // No decode lanes is allowed: the round is then a batched prefill step (pipeline stages
    // use it so a prompt's chunk is an asynchronous round like any other).
    // Under the draft head the decode lanes run as a narrow round's do -- one column each,
    // the head aligned on it, nothing proposed -- and the head is aligned over every prompt
    // segment as well, so a prompt rides the decode rounds instead of running alone.
    if (speculative_backend == SpeculativeBackend::DFlash && !verify && !lanes.empty()) {
        // Reject before launching the drafter: a readout has no drafter context to
        // append or verify, even if a caller bypasses the scheduler's eligibility check.
        for (const auto lane : prefill_lanes) {
            if (requests.at(lane).target_only) {
                throw std::logic_error("target-only prefill cannot join a DFlash decode round");
            }
        }
        auto handle = launch_dflash_round(lanes, budgets, prefill_lanes);
        mixed_in_flight_.id = handle.id;
        return handle;
    }
    disarm_dflash_doorbell_if_needed(io.dflash_decode);
    // Under the draft head the decode lanes verify their drafts in the round that carries the
    // prompts: launch_mtp_round runs its verify forward as this mixed round (it comes back
    // here with the verify frame), so a prompt arriving costs the running lanes no drafts.
    // LUMENFOLD_MTP_MIXED_VERIFY=0 keeps the older shape: decode lanes one column each,
    // nothing proposed, and the round after it verifying nothing. Pipeline stages and narrow
    // rounds keep it too.
    static const bool mtp_mixed_verify = [] {
        const char* value = std::getenv("LUMENFOLD_MTP_MIXED_VERIFY");
        return value == nullptr || std::strcmp(value, "0") != 0;
    }();
    if (speculative_backend == SpeculativeBackend::Mtp && mtp_mixed_verify && !verify &&
        !lanes.empty() && !prefill_lanes.empty() && !pipeline_stage() &&
        !narrow_round_for(lanes.size()) && !requests.at(prefill_lanes.front()).target_only &&
        prefill_chunk > static_cast<std::uint32_t>(lanes.size()) * (draft_window + 1U)) {
        auto handle = launch_mtp_round(lanes, budgets, prefill_lanes);
        mixed_in_flight_.id = handle.id;
        return handle;
    }
    const bool target_only = !prefill_lanes.empty() && requests.at(prefill_lanes.front()).target_only;
    const bool flash = speculative_backend == SpeculativeBackend::DFlash && !target_only;
    const auto verify_width = verify ? static_cast<std::uint32_t>(verify->ids.ne[0]) : 1U;
    const auto decode_columns = static_cast<std::uint32_t>(lanes.size()) * verify_width;
    const bool head = speculative_backend == SpeculativeBackend::Mtp && !target_only;
    // The decode lanes belong to the speculative round that launched this one: it staged
    // their columns, and it samples, accepts and aligns them.
    const bool mtp_verify = head && verify != nullptr;
    const bool speculative_decode = flash || mtp_verify;
    if (lanes.size() > batch_capacity ||
        budgets.size() != lanes.size() ||
        prefill_lanes.empty() || prefill_lanes.size() > runtime::kMaximumMixedPrefills ||
        (head && (!io.mtp_decode || decoder->mtp_cache() == nullptr))) {
        throw std::invalid_argument("mixed round requires plain or MTP decode lanes and prefill lanes");
    }
    for (std::size_t i = 0; i < prefill_lanes.size(); ++i) {
        const std::uint32_t lane = prefill_lanes[i];
        if (lane >= max_concurrency ||
            std::find(prefill_lanes.begin(), prefill_lanes.begin() + static_cast<std::ptrdiff_t>(i),
                      lane) != prefill_lanes.begin() + static_cast<std::ptrdiff_t>(i)) {
            throw std::invalid_argument("mixed round has an invalid or duplicate prefill lane");
        }
        const RequestControl& request = requests[lane];
        if (request.lifecycle != Lifecycle::Prefilling || !request.prefill) {
            throw std::logic_error("mixed round requires active prefill lanes");
        }
        const RequestControl::Prefill& entry = *request.prefill;
        const SequenceState& staged_sequence = sequences[lane];
        if (request.target_only != target_only || (target_only && !lanes.empty()) ||
            entry.prepare_mtp != head || entry.cursor >= entry.prompt_tokens ||
            entry.mtp_bridge != MtpBridgeMode::None ||
            (head && (!staged_sequence.kv || !staged_sequence.kv->backend ||
                      staged_sequence.kv->backend->bound_row() < 0))) {
            throw std::logic_error("mixed round does not support this staged prefill");
        }
    }
    // Decode lanes that ride here without verifying run one column in place, so their
    // deferred folds land first; verifying ones apply them in the record (launch_mtp_round
    // and launch_dflash_round brought the counts up to date). A DFlash round drafting nothing
    // verifies one column, which updates the state in place too.
    if (!(speculative_decode && verify != nullptr && verify_width > 1)) {
        settle_deferred_folds(lanes);
    }
    // The first staged prompt owns the card (its KV view and cursor); every prompt's KV is
    // addressed per segment through the batch view and its own table row.
    const std::uint32_t prefill_lane = prefill_lanes.front();
    SequenceState& prefill_sequence  = sequences[prefill_lane];
    RequestControl& prefill_request  = requests[prefill_lane];
    RequestControl::Prefill& staged  = *prefill_request.prefill;

    std::uint32_t maximum_frontier = 0;
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        const std::uint32_t lane = lanes[row];
        if (lane >= max_concurrency || std::find(prefill_lanes.begin(), prefill_lanes.end(), lane) != prefill_lanes.end() ||
            std::find(lanes.begin(), lanes.begin() + static_cast<std::ptrdiff_t>(row), lane) !=
                lanes.begin() + static_cast<std::ptrdiff_t>(row)) {
            throw std::invalid_argument("mixed round contains an invalid or duplicate lane");
        }
        const SequenceState& sequence = sequences[lane];
        const RequestControl& request = requests[lane];
        if (request.lifecycle != Lifecycle::Active ||
            budgets[row].generated_tokens_remaining == 0 || !sequence.kv ||
            sequence.kv->text.bound_row() < 0 || sequence.execution_frontier >= capacity ||
            sequence.ledger_frontier != sequence.execution_frontier + 1 ||
            (head && (!sequence.kv->backend || sequence.kv->backend->bound_row() < 0 ||
                      sequence.mtp_kv_valid != sequence.execution_frontier))) {
            throw std::logic_error("mixed round row is not decode-ready");
        }
        maximum_frontier = std::max(maximum_frontier, sequence.execution_frontier);
    }

    // Neither a staged prompt nor a decode row selects an adapter: the base routes, as in
    // launch_ordinary_round. One adapter row anywhere keeps the whole round on the
    // adapter-capable ones, where its base rows contribute no delta.
    const bool base_round = base_round_for(lanes, prefill_lanes);
    ops::ScopedLoraBaseRound base_scope(base_round);

    const auto start        = Clock::now();
    const std::int32_t rows = static_cast<std::int32_t>(lanes.size());
    last_mixed_round.maximum_frontier = maximum_frontier;
    last_mixed_round.band             = -1;
    last_mixed_round.graph_hit        = false;
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        last_mixed_round.row_frontiers[row] = sequences[lanes[row]].execution_frontier;
    }
    try {
        for (const auto lane : prefill_lanes) {
            const auto& entry = *requests[lane].prefill;
            const auto& sequence = sequences[lane];
            if (entry.cursor == entry.base && entry.base > 0 && requests[lane].prompt_logprobs >= 0 &&
                sequence.cached_scores.size() <= entry.base) {
                const auto& boundary = is_rewrite_checkpoint_restore(entry.reuse)
                    ? sequence.rewrite_checkpoint_hidden : sequence.tail_hidden;
                score_prefill_hidden(lane, boundary, entry.base - 1);
            }
        }

        for (std::size_t row = 0; !speculative_decode && row < lanes.size(); ++row) {
            SequenceState& sequence            = sequences[lanes[row]];
            RequestControl& request            = requests[lanes[row]];
            const std::uint32_t frontier       = sequence.execution_frontier;
            ordinary_host_ingress->tokens[row] = sequence.ledger.back();
            if (round_trace_enabled()) {
                std::fprintf(stderr, "round-trace: ordinary row=%zu lane=%u frontier=%u token=%d table_row=%d\n",
                             row, sequence.lane, sequence.execution_frontier, sequence.ledger.back(),
                             sequence.kv->text.bound_row());
            }
            ordinary_host_ingress->cache_positions[row] =
                checked_i32(frontier, "mixed round position");
            ordinary_host_ingress->rope_positions[row] =
                checked_i32(frontier, "mixed round RoPE position") + sequence.rope_delta;
            ordinary_host_ingress->text_kv_table_rows[row] = sequence.kv->text.bound_row();
            ordinary_host_ingress->lanes[row]    = static_cast<std::int32_t>(sequence.lane);
            ordinary_host_ingress->sampling[row] = staged_sampling(request, sequence);
            ordinary_host_ingress->lora_slots[row] = request.lora_slot;
            if (std::getenv("LUMENFOLD_LORA_DEBUG") != nullptr) {
                std::fprintf(stderr, "lora-debug: row=%zu lane=%u slot=%d\n", row,
                             static_cast<unsigned>(sequence.lane), request.lora_slot);
            }
            materialize_sequence_kv(sequence, frontier + 1, head ? frontier + 1 : 0);
        }
        // Mixed-round graphs (PATCHES.md #30) pad the decode batch to its
        // bucket by duplicating row 0: a pad column recomputes that lane's
        // own update, so every state/KV write lands as identical bytes.
        const std::int32_t batch_bucket =
            rows > 0 ? PrefillGraphFamily::batch_bucket_for(rows) : 0;
        if (batch_bucket < rows) {
            throw std::logic_error("mixed round bucket is smaller than the decode row count");
        }
        for (std::int32_t row = rows; rows > 0 && !speculative_decode && row < batch_bucket; ++row) {
            const std::size_t pad                          = static_cast<std::size_t>(row);
            ordinary_host_ingress->tokens[pad]             = ordinary_host_ingress->tokens[0];
            ordinary_host_ingress->cache_positions[pad]    = ordinary_host_ingress->cache_positions[0];
            ordinary_host_ingress->rope_positions[pad]     = ordinary_host_ingress->rope_positions[0];
            ordinary_host_ingress->text_kv_table_rows[pad] = ordinary_host_ingress->text_kv_table_rows[0];
            ordinary_host_ingress->lanes[pad]              = ordinary_host_ingress->lanes[0];
            ordinary_host_ingress->sampling[pad]           = ordinary_host_ingress->sampling[0];
            ordinary_host_ingress->lora_slots[pad]         = ordinary_host_ingress->lora_slots[0];
        }
        family::OrdinaryDecodeState ordinary;
        if (rows > 0 && !speculative_decode && !target_only) {
            ordinary = *io.ordinary;
            CUDA_CHECK(cudaMemcpyAsync(ordinary.ingress.data, ordinary_host_ingress,
                                       sizeof(family::OrdinaryDecodeIngress), cudaMemcpyHostToDevice,
                                       device.stream));
        }

        // The workspace plan covers prefill_chunk columns; the decode batch
        // rides in the same window, so the chunk shrinks by the batch size.
        // When active decode lanes are waiting in the round, cap mixed prefill tokens
        // (LUMENFOLD_MIXED_PREFILL_TOKENS, default 512; 0 disables) so decode ITL
        // stays smooth while standalone prefill (lanes.empty()) keeps full prefill_chunk.
        const std::uint32_t base_mixed_cap =
            prefill_chunk > decode_columns
                ? prefill_chunk - decode_columns
                : 1U;
        const std::uint32_t qos_cap = runtime::ScopedQosPrefillCap::current();
        const std::uint32_t mixed_chunk_cap = [&]() noexcept -> std::uint32_t {
            if (ops::batch_invariant() || pipeline_stage()) {
                return base_mixed_cap;
            }
            std::uint32_t cap = base_mixed_cap;
            if (!lanes.empty()) {
                static const std::int64_t env_cap = []() -> std::int64_t {
                    const char* raw = std::getenv("LUMENFOLD_MIXED_PREFILL_TOKENS");
                    if (raw == nullptr || *raw == '\0') { return -1; }
                    char* end = nullptr;
                    const unsigned long parsed = std::strtoul(raw, &end, 10);
                    if (end == raw || *end != '\0') { return -1; }
                    return static_cast<std::int64_t>(parsed);
                }();
                if (env_cap >= 0) {
                    if (env_cap != 0) {
                        cap = std::min(cap, std::max<std::uint32_t>(static_cast<std::uint32_t>(env_cap), 64U));
                    }
                } else {
                    // Single waiting prompt keeps 512-tok mixed chunks for smooth decode ITL;
                    // multi-prompt arrival waves pack up to 2048 tok to avoid chopping dense
                    // bursts into many redundant full-weight reads.
                    const std::uint32_t wave_cap = prefill_lanes.size() >= 2 ? 2048U : 512U;
                    cap = std::min(cap, wave_cap);
                }
            }
            if (qos_cap != 0) {
                cap = std::min(cap, std::max<std::uint32_t>(qos_cap, 1U));
            }
            if (cap < base_mixed_cap && staged.vision &&
                staged.vision->chunk_length(staged.cursor, cap) == 0) {
                return base_mixed_cap;
            }
            return cap;
        }();
        // Every staged prompt draws from the same window: give each one its remaining
        // tokens in turn until the window is spent, so a round packs as many short prompts
        // as fit and still chunks a long one exactly as before (#80).
        std::array<std::uint32_t, runtime::kMaximumMixedPrefills> nominals{};
        // A prompt cut at its recurrent boundary brings the rest after it as a second segment
        // when the window has room: splits[i] is then its first segment's length. A chat
        // prompt's boundary (where the next turn's template would rewrite it) sits a few tokens
        // before its end, and a round of its own for those few tokens cost a whole round, the
        // decode lanes' verify included. The second segment starts from exactly the state and
        // keys the first leaves, as a chunk of the next round would, so the boundary still cuts
        // the recurrent scan where it did; a rewrite checkpoint there is copied layer by layer
        // between the two. Under DFlash the drafter takes the two segments' features in turn
        // and saves its own checkpoint between them (consume_mixed_round). MEASURED (Gemma 4
        // 26B-A4B, DGX Spark, 32 users, ~515-token chat prompts): without the split DFlash ran
        // 6.5 mixed rounds for 3.9 prompts where MTP ran 3.5. LUMENFOLD_MIXED_SPLIT=0 keeps
        // a round per segment.
        std::array<std::uint32_t, runtime::kMaximumMixedPrefills> splits{};
        static const bool kSplitPrompts = [] {
            const char* value = std::getenv("LUMENFOLD_MIXED_SPLIT");
            return value == nullptr || std::strcmp(value, "0") != 0;
        }();
        std::array<schedule::VisionChunk, runtime::kMaximumMixedPrefills> vision_chunks{};
        std::uint32_t window_left = mixed_chunk_cap;
        std::size_t staged_count  = 0;
        const bool invariant_cuts = ops::batch_invariant();
        const bool split_prompts  = kSplitPrompts && !invariant_cuts && !target_only &&
                                   !pipeline_stage() && decoder->ple.empty() &&
                                   schedule::TextContext::mixed_split_segments_supported();
        static const bool kPackedFairSlice = [] {
            const char* value = std::getenv("LUMENFOLD_PACKED_FAIR_SLICE");
            return value == nullptr || std::string(value) != "0";
        }();
        std::size_t eligible_fair = 0;
        if (kPackedFairSlice && prefill_lanes.size() >= 2 && !invariant_cuts && !pipeline_stage()) {
            const std::size_t max_peers = std::min<std::size_t>(
                prefill_lanes.size(),
                std::min<std::size_t>(runtime::kMaximumMixedPrefills,
                                      std::max<std::size_t>(1, window_left / kPagedKVPageSize)));
            while (eligible_fair < max_peers) {
                const auto& peer = requests[prefill_lanes[eligible_fair]];
                if (peer.prefill->vision || peer.gpu_prefix || peer.save_gpu_prefix) { break; }
                ++eligible_fair;
            }
        }
        if (eligible_fair >= 2) {
            const auto capped_want = [&](const RequestControl::Prefill& entry) {
                std::uint32_t want = entry.prompt_tokens - entry.cursor;
                if (const auto boundary = entry.chunk_boundary();
                    boundary && entry.cursor < *boundary && !split_prompts) {
                    want = std::min(want, *boundary - entry.cursor);
                }
                return want;
            };
            for (std::size_t i = 0; i < eligible_fair && window_left > 0; ++i) {
                const std::uint32_t want = capped_want(*requests[prefill_lanes[i]].prefill);
                const std::uint32_t peers_left = static_cast<std::uint32_t>(eligible_fair - i);
                const std::uint32_t fair_cap =
                    std::max<std::uint32_t>(kPagedKVPageSize, window_left / peers_left);
                nominals[i] = std::min({window_left, want, fair_cap});
                window_left -= nominals[i];
                ++staged_count;
            }
            for (std::size_t i = 0; i < staged_count && window_left > 0; ++i) {
                const std::uint32_t want = capped_want(*requests[prefill_lanes[i]].prefill);
                if (want > nominals[i]) {
                    const std::uint32_t extra = std::min(window_left, want - nominals[i]);
                    nominals[i] += extra;
                    window_left -= extra;
                }
            }
            for (std::size_t i = 0; i < staged_count; ++i) {
                const RequestControl::Prefill& entry = *requests[prefill_lanes[i]].prefill;
                if (const auto boundary = entry.chunk_boundary();
                    boundary && entry.cursor < *boundary) {
                    const std::uint32_t to_boundary = *boundary - entry.cursor;
                    if (nominals[i] > to_boundary) {
                        if (split_prompts && *boundary < entry.prompt_tokens &&
                            (!entry.shared_capture || *entry.shared_capture <= entry.cursor) &&
                            (!entry.rewrite_checkpoint_capture ||
                             (entry.rewrite_checkpoint_capture->frontier == *boundary &&
                              decoder->text_kv.qsa_tail_layers() == 0))) {
                            splits[i] = to_boundary;
                        } else {
                            window_left += nominals[i] - to_boundary;
                            nominals[i] = to_boundary;
                        }
                    }
                }
            }
        } else {
            for (std::size_t i = 0; i < prefill_lanes.size() && window_left > 0; ++i) {
                const RequestControl::Prefill& entry = *requests[prefill_lanes[i]].prefill;
                const std::uint32_t want = entry.prompt_tokens - entry.cursor;
                nominals[i]              = std::min(window_left, want);
                if (invariant_cuts && !entry.vision) {
                    // --batch-invariant: a prompt advances by whole pieces between its own fixed
                    // cuts. One that does not fit in what is left of the window waits for a later
                    // round instead of being cut where this round's company leaves off.
                    const std::uint32_t piece = invariant_prefill_piece(entry);
                    if (piece > window_left) { break; }
                    nominals[i] = piece;
                }
                if (const auto boundary = entry.chunk_boundary(); boundary && entry.cursor < *boundary) {
                    nominals[i] = std::min(nominals[i], *boundary - entry.cursor);
                    if (split_prompts && !entry.vision && nominals[i] == *boundary - entry.cursor &&
                        *boundary < entry.prompt_tokens && window_left > nominals[i] &&
                        (!entry.shared_capture || *entry.shared_capture <= entry.cursor) &&
                        (!entry.rewrite_checkpoint_capture ||
                         (entry.rewrite_checkpoint_capture->frontier == *boundary &&
                          decoder->text_kv.qsa_tail_layers() == 0))) {
                        splits[i] = nominals[i];
                        nominals[i] += std::min(window_left - nominals[i], entry.prompt_tokens - *boundary);
                    }
                }
                if (entry.vision) {
                    nominals[i] = entry.vision->chunk_length(entry.cursor, nominals[i]);
                    if (nominals[i] == 0) { break; }
                    if (entry.media_workspace) {
                        workspace_logical_peak_bytes =
                            std::max(workspace_logical_peak_bytes, workspace_plan.vision_encode);
                    } else {
                        mark_workspace_usage(workspace_plan.vision_encode);
                    }
                    vision_chunks[i] = schedule::prepare_mixed_vision(*entry.vision, entry.cursor,
                        nominals[i], requests[prefill_lanes[i]].lora_slot, device.stream);
                    nominals[i] = vision_chunks[i].length;
                }
                window_left -= nominals[i];
                ++staged_count;
            }
        }
        if (staged_count == 0 || nominals[0] == 0) {
            throw std::logic_error("mixed round staged no prefill tokens");
        }
        // How many prompt tokens this round consumes must not depend on whether a CUDA graph
        // is available: the pipeline runs the same round on every stage, each with its own
        // graph family, and a stage that replays the graph would otherwise advance a prompt by
        // the graph's 128-rounded chunk while a stage that fell back to the eager body advanced
        // it by the unrounded nominal. The cursors then diverge and the lane's later stages read
        // a KV frontier the earlier ones never wrote — coherent output for a different context.
        // So decide the plan first, from state every stage shares, and let only the *mechanism*
        // vary.
        static const bool kNoMixedGraph = std::getenv("LUMENFOLD_NO_MIXED_GRAPH") != nullptr;
        const std::uint32_t graph_budget =
            prefill_chunk > static_cast<std::uint32_t>(batch_bucket)
                ? std::min(prefill_chunk - static_cast<std::uint32_t>(batch_bucket),
                           qos_cap != 0 ? qos_cap : prefill_chunk)
                : 0U;
        const std::uint32_t graph_cap = (graph_budget / 128U) * 128U;
        const std::uint32_t graph_nominal =
            std::min(graph_cap, staged.prompt_tokens - staged.cursor);
        const auto boundary = staged.chunk_boundary();
        // Target-only packs have no ordinary decode frame. Their lone-prompt graph
        // route is advance_prefill; a packed chunk stays eager even if it fills the window.
        if (staged.use_graph &&
            !acquire_lane_state_with_reclaim(
                static_cast<std::uint32_t>(
                    LinearStateSlots::prefill_scratch_state_slot(max_concurrency)))) {
            staged.use_graph = false;
        }
        const bool graph_planned = !kNoMixedGraph && !head && !flash && !target_only && staged_count == 1 &&
                                   splits[0] == 0 && staged.use_graph && prefill_graphs.has_value() &&
                                   batch_bucket == rows && graph_nominal > 0 &&
                                   (!boundary || staged.cursor >= *boundary ||
                                    staged.cursor + graph_nominal <= *boundary);
        if (graph_planned) {
            nominals[0]  = graph_nominal; // the graph's chunk, eager fallback included
            staged_count = 1;
        }
        const std::uint32_t nominal = nominals[0];
        const bool final_candidate = staged.cursor + nominal == staged.prompt_tokens;
        mark_workspace_usage(workspace_plan.text_prefill);
        if (!ensure_round_prefix_ranges(static_cast<std::uint32_t>(lanes.size()), 0, 0, 0, 0, 0)) {
            throw DeviceOutOfMemory("round prefix pool out of device memory during mixed round");
        }
        mark_workspace_usage(workspace_plan.ordinary_round);
        if (head) {
            mark_workspace_usage(workspace_plan.mtp_prefill);
            mark_workspace_usage(workspace_plan.mtp_round);
        }

        // The first staged prompt owns the card's per-sequence views, the head's included;
        // each segment carries its own head view for the alignment (a fixed-tail head appends
        // through it, a trunk-block head addresses the batch view by the segment's row).
        schedule::TextContext card(device, model, work, text_kv_view(prefill_sequence),
                                   decoder->linear_attention, io, prefill_hidden, prefill_chunk,
                                   staged.cursor,
                                   head ? mtp_kv_view(prefill_sequence) : family::PagedKVCacheView{},
                                   &decoder->text_kv, target_only ? nullptr : decoder->mtp_cache());
        card.set_ple_state(&decoder->ple);
        card.set_stage(stage);
        card.set_sampling(static_cast<const ops::SamplingConfig*>(
            sampling_config.slice(1, static_cast<std::int32_t>(prefill_sequence.lane), 1).data));
        // Graph prompts run every chunk (graph or eager fallback alike) on
        // the shared scratch state slot (PATCHES.md #27) so mixed rounds and
        // classic chunks of one prompt stay on a single state stream.
        card.set_linear_state_slots(
            staged.use_graph
                ? LinearStateSlots::prefill_scratch_state_slot(max_concurrency)
                : LinearStateSlots::current_state_slot(prefill_sequence.lane, max_concurrency),
            staged.rewrite_checkpoint_capture
                ? LinearStateSlots::rewrite_checkpoint_state_slot(prefill_sequence.lane,
                                                                  max_concurrency)
                : kNoRewriteCheckpointSlot);
        card.set_gdn_state_action(schedule::GdnStateAction::UpdateInPlace, nullptr);
        if (staged.use_graph && prefill_graphs.has_value()) {
            card.set_prefill_graph_family(&*prefill_graphs);
        }
        set_device_i32(io.text_kv_table_row, prefill_sequence.kv->text.bound_row());
        if (round_trace_enabled()) {
            for (std::size_t row = 0; row < lanes.size(); ++row) {
                const SequenceState& sequence = sequences[lanes[row]];
                std::fprintf(stderr, "round-trace: mixed row=%zu lane=%u frontier=%u token=%d table_row=%d\n",
                             row, sequence.lane, sequence.execution_frontier, sequence.ledger.back(),
                             sequence.kv->text.bound_row());
            }
            for (std::size_t i = 0; i < staged_count; ++i) {
                const SequenceState& sequence = sequences[prefill_lanes[i]];
                std::fprintf(stderr, "round-trace: mixed staged lane=%u cursor=%u nominal=%u prompt_tokens=%u table_row=%d\n",
                             sequence.lane, requests[prefill_lanes[i]].prefill->cursor, nominals[i],
                             requests[prefill_lanes[i]].prefill->prompt_tokens, sequence.kv->text.bound_row());
            }
            round_trace_state(decoder->linear_attention, device.stream, "pre-mixed");
        }

        if (!speculative_decode && !target_only && rows > 0) {
            const std::uint32_t ord_rows =
                static_cast<std::uint32_t>(std::max<std::int32_t>(rows, batch_bucket));
            const std::uint32_t mtp_rows_need =
                (head && stage_holds_head()) ? static_cast<std::uint32_t>(rows) : 0U;
            if (!ensure_round_prefix_ranges(ord_rows, mtp_rows_need, 0, 0, 0, 0)) {
                throw DeviceOutOfMemory("round prefix pool out of device memory for mixed decode");
            }
        }

        schedule::TextContext::MixedDecodeSlice slice;
        if (!speculative_decode && !target_only) {
            slice.ids                = ordinary.tokens.slice(0, 0, rows);
            slice.lora_slots         = ordinary.lora_slots.slice(0, 0, rows);
            slice.cache_positions    = ordinary.cache_positions.slice(0, 0, rows);
            slice.rope_positions     = ordinary.rope_positions.slice(0, 0, rows);
            slice.kv_table_rows      = ordinary.text_kv_table_rows.slice(0, 0, rows);
            slice.linear_state_slots = ordinary.lanes.slice(0, 0, rows);
            slice.envelope           = {maximum_frontier + 1, maximum_frontier + 1};
            slice.hidden             = ordinary.hidden.slice(1, 0, rows);
            slice.logits             = ordinary.logits.slice(1, 0, rows);
        } else { slice.ids = io.token.slice(0, 0, 0); }

        if (verify) {
            const auto columns = static_cast<std::int32_t>(decode_columns);
            slice.ids = verify->ids.view({columns});
            slice.lora_slots = (flash ? io.dflash_decode->lora_slots : io.mtp_decode->lora_slots)
                                   .slice(0, 0, rows);
            slice.cache_positions = verify->cache_positions.view({columns});
            slice.rope_positions = verify->rope_positions.view({columns});
            slice.kv_table_rows = verify->kv_table_rows;
            slice.linear_state_slots = verify->lanes;
            slice.hidden = verify->target_hidden.view({verify->target_hidden.ne[0], columns});
            slice.logits = verify->target_logits.view({verify->target_logits.ne[0], columns});
            slice.width = verify_width;
            slice.valid_columns = verify->valid_columns;
            slice.replay_records = verify->replay_records;
            slice.envelope = {1, std::min(capacity, maximum_frontier + verify_width)};
        }
        schedule::DFlashFeatureSink mixed_sink;
        if (flash) {
            mixed_sink.features = &dflash->prefill_features;
            mixed_sink.positions = &dflash->prefill_positions;
            mixed_sink.layers = model.geometry.dflash.target_layers();
            mixed_sink.stage = stage;
            mixed_sink.stream = device.stream;
        }
        (void)final_candidate;
        schedule::PrefillChunkResult chunk{};
        bool graph_hit = false;
        // Mixed-round graphs are ON. Two causes of the corruption they used to
        // produce have been found and fixed: a pad column racing a live lane on
        // its GDN state slot (#50, fixed by capturing per exact decode width),
        // and an unbanded attention envelope (#55, below).
        // LUMENFOLD_NO_MIXED_GRAPH=1 forces the eager path for bisecting.
        if (graph_planned) {
            // The graph ladder rounds the chunk up to a 128 bucket, so the
            // nominal leaves room for both the rounding and the batch bucket
            // inside the prefill_chunk workspace window (graph_nominal above).
            if (graph_nominal > 0) {
                materialize_graph_chunk_window(prefill_sequence, staged.cursor, graph_nominal);
            }
            if (graph_nominal > 0) {
                schedule::TextContext::MixedDecodeSlice bucket_slice;
                bucket_slice.ids                = ordinary.tokens.slice(0, 0, batch_bucket);
                bucket_slice.lora_slots         = ordinary.lora_slots.slice(0, 0, batch_bucket);
                bucket_slice.cache_positions    = ordinary.cache_positions.slice(0, 0, batch_bucket);
                bucket_slice.rope_positions     = ordinary.rope_positions.slice(0, 0, batch_bucket);
                bucket_slice.kv_table_rows      = ordinary.text_kv_table_rows.slice(0, 0, batch_bucket);
                bucket_slice.linear_state_slots = ordinary.lanes.slice(0, 0, batch_bucket);
                // Band the decode envelope exactly as the ordinary decode graphs
                // do, and key the capture on that band, so a replay can never
                // see a frontier outside the window it was captured for. The
                // graph previously baked {1, kv_capacity} here — the one
                // structural difference between it and that proven path.
                // A round without decode rows (a pipeline stage prefilling a
                // staged prompt asynchronously) has no decode band: the decode
                // blocks of the body are skipped for batch 0, so the envelope
                // and band are placeholders and the key carries bucket 0.
                // (Both flavors of the ordinary family hold the same profile list; the band is
                // read off the one every engine has.)
                DecodeGraphProfile* mixed_profile =
                    rows > 0 ? &select_graph_profile(ordinary_graphs.rounds,
                                                     static_cast<std::uint32_t>(rows),
                                                     maximum_frontier, "mixed round")
                             : nullptr;
                bucket_slice.envelope = mixed_profile
                                            ? ops::GqaExecutionEnvelope{mixed_profile->min_execution_frontier + 1,
                                                                 mixed_profile->max_execution_frontier + 1}
                                            : ops::GqaExecutionEnvelope{1, 1};
                bucket_slice.hidden             = ordinary.hidden.slice(1, 0, batch_bucket);
                bucket_slice.logits             = ordinary.logits.slice(1, 0, batch_bucket);
                // The band is part of the key. This used to pass
                // mixed_profile.topology_class, which graph_profiles_through
                // never sets, so it was zero for every band and the key never
                // carried the band at all: the first mixed graph captured for a
                // (chunk, batch) pair — captured while every lane was young,
                // with the low band's max_visible baked into its attention grid
                // — replayed for the rest of the process, truncating attention
                // for every lane that later crossed the band edge. That was the
                // decode-heavy corruption: victims were always lanes past 512,
                // always in mixed rounds, and runs whose lanes never crossed a
                // band (long prompts, short generations, a moved edge) were
                // clean. The profile's index identifies the band exactly.
                const auto mixed_band =
                    mixed_profile ? static_cast<std::int32_t>(mixed_profile -
                                                              ordinary_graphs.rounds.profiles.data())
                                  : 0;
                last_mixed_round.band = mixed_band;
                // Chunk-atomic scratch ownership (see advance_prefill): the captured mixed
                // body runs the prompt's columns on the shared scratch slot.
                decoder->copy_state_slot(
                    LinearStateSlots::current_state_slot(prefill_sequence.lane, max_concurrency),
                    LinearStateSlots::prefill_scratch_state_slot(max_concurrency), device.stream);
                if (ops::lora_active()) {
                    ops::lora_store_for_current_device().write_uniform_slot(prefill_request.lora_slot, device.stream);
                }
                if (card.try_mixed_graph_chunk(
                        std::span<const TokenId>(staged.prompt.token_ids), staged.cursor,
                        graph_nominal, bucket_slice, batch_bucket, mixed_band)) {
                    graph_hit                  = true;
                    last_mixed_round.graph_hit = true;
                    chunk     = schedule::PrefillChunkResult{.processed_tokens = graph_nominal,
                                                             .finalized        = false};
                }
            }
        }
        if (!graph_hit) {
            std::array<schedule::TextContext::MixedPrefillSegment, 2 * runtime::kMaximumMixedPrefills>
                segments{};
            std::size_t segment_count = 0;
            for (std::size_t i = 0; i < staged_count; ++i) {
                SequenceState& sequence              = sequences[prefill_lanes[i]];
                const RequestControl::Prefill& entry = *requests[prefill_lanes[i]].prefill;
                // Each prompt's chunk must own the KV it is about to write.
                {
                    static const bool timing =
                        std::getenv("LUMENFOLD_PREFILL_TIMING") != nullptr;
                    const auto t0 = Clock::now();
                    materialize_sequence_kv(sequence, entry.cursor + nominals[i],
                                            (head || flash) ? entry.cursor + nominals[i] : 0);
                    if (timing) {
                        std::fprintf(stderr, "mtp-timing: materialize KV through %u (head %d): %.1f ms\n",
                                     entry.cursor + nominals[i], int(head),
                                     std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
                    }
                }
                const auto segment = [&](std::uint32_t begin, std::uint32_t length, std::int32_t capture) {
                    return schedule::TextContext::MixedPrefillSegment{
                        .ids = std::span<const TokenId>(entry.prompt.token_ids).subspan(begin, length),
                        .kv_base      = static_cast<std::int32_t>(begin),
                        .kv_table_row = sequence.kv->text.bound_row(),
                        .state_slot   = static_cast<std::int32_t>(
                            LinearStateSlots::current_state_slot(sequence.lane, max_concurrency)),
                        .finalize         = false,
                        .mtp_kv_table_row = head && stage_holds_head()
                                                ? sequence.kv->backend->bound_row()
                                                : -1,
                        .mtp_kv = head && stage_holds_head() ? mtp_kv_view(sequence)
                                                              : family::PagedKVCacheView{},
                        // Every column but the prompt's last pairs with the prompt's next token;
                        // the last pairs with the token the zero-suffix step samples (the bridge).
                        .mtp_shifted_ids =
                            head ? std::span<const TokenId>(entry.prompt.token_ids)
                                       .subspan(begin + 1, std::min(length, entry.prompt_tokens - begin - 1))
                                 : std::span<const TokenId>{},
                        .lora_slot = requests[prefill_lanes[i]].lora_slot,
                        .prompt = &entry.prompt,
                        .vision = entry.vision ? &vision_chunks[i] : nullptr,
                        .capture_slot = capture,
                    };
                };
                if (splits[i] == 0) {
                    segments[segment_count++] = segment(entry.cursor, nominals[i], -1);
                    continue;
                }
                // The prompt's two segments; a rewrite checkpoint at the boundary between them is
                // taken in the round, layer by layer (consume copies the boundary's hidden).
                const bool capture = entry.rewrite_checkpoint_capture &&
                                     entry.rewrite_checkpoint_capture->frontier == entry.cursor + splits[i];
                segments[segment_count++] = segment(
                    entry.cursor, splits[i],
                    capture ? LinearStateSlots::rewrite_checkpoint_state_slot(sequence.lane, max_concurrency)
                            : -1);
                segments[segment_count++] = segment(entry.cursor + splits[i], nominals[i] - splits[i], -1);
            }
            chunk = card.mixed_chunk_multi(
                std::span<const schedule::TextContext::MixedPrefillSegment>(segments.data(),
                                                                            segment_count),
                slice, schedule::TextContext::MixedPrefillFinalize{}, flash ? &mixed_sink : nullptr);
        }

        if (flash && verify) {
            std::uint32_t prefix_columns = 0;
            for (std::size_t i = 0; i < staged_count; ++i) { prefix_columns += nominals[i]; }
            Tensor features = dflash->prefill_features.slice(1, prefix_columns, decode_columns)
                .view({model.geometry.dflash.feature_rows, static_cast<int>(verify_width), rows});
            ops::scatter_bf16_batch(features, verify->lanes, verify->valid_columns,
                                    dflash->pending_features, device.stream);
        }
        if (speculative_decode && verify && stage_holds_head()) {
            // The verify forward's own argmax, which the accept reads as the target tokens.
            Tensor logits = verify->target_logits.view({verify->target_logits.ne[0], static_cast<int>(decode_columns)});
            Tensor tokens = verify->target_tokens.view({static_cast<int>(decode_columns)});
            ops::argmax(logits, tokens, cfg.token_domain, device.stream);
        }
        if (round_trace_enabled()) { std::fprintf(stderr, "round-trace: mixed graph_hit=%d verify_width=%u\n", int(graph_hit), verify_width); }
        if (rows > 0 && !speculative_decode) {
            Tensor sampled         = ordinary.sampled_tokens.slice(0, 0, rows);
            Tensor cache_positions = ordinary.cache_positions.slice(0, 0, rows);
            Tensor lanes_tensor    = ordinary.lanes.slice(0, 0, rows);
            ops::scatter(slice.hidden, lanes_tensor, tail_hidden_store, device.stream);
            ops::sample(slice.logits, sampled, cfg.token_domain, ordinary.sampling,
                        cache_positions, ops::kSamplePurposeDecode, work, device.stream);
            Tensor sampled_logprobs = ordinary.sampled_logprobs.slice(0, 0, rows);
            ops::sampled_logprob(slice.logits, sampled, sampled_logprobs, cfg.token_domain,
                                 ordinary.sampling, device.stream);
            auto* scores = reinterpret_cast<RawTokenScores*>(static_cast<std::byte*>(ordinary.egress.data) +
                offsetof(family::OrdinaryDecodeEgress, scores));
            ops::score_logprobs_device(slice.logits, sampled, cfg.token_domain, ordinary.sampling, scores, device.stream);
            CUDA_CHECK(cudaMemcpyAsync(ordinary_host_egress, ordinary.egress.data,
                                       offsetof(family::OrdinaryDecodeEgress, scores) + rows * sizeof(RawTokenScores), cudaMemcpyDeviceToHost,
                                       device.stream));
            if (head && stage_holds_head()) {
                // The head, aligned on every decode column with the token just sampled from
                // it, so its cache stays current for the round that is narrow no longer: the
                // narrow round's alignment step, over the ordinary frame's buffers read as
                // width-one views. The valid-column and row vectors ride the MTP frame's,
                // filled through its pinned ingress.
                family::MtpDecodeState& frame = *io.mtp_decode;
                const std::int32_t wide       = ordinary.hidden.ne[0];
                for (std::size_t row = 0; row < lanes.size(); ++row) {
                    mtp_host_ingress->target_valid_columns[row] = 1;
                    mtp_host_ingress->mtp_kv_table_rows[row] =
                        sequences[lanes[row]].kv->backend->bound_row();
                }
                const std::size_t column_ids = lanes.size() * sizeof(std::int32_t);
                CUDA_CHECK(cudaMemcpyAsync(frame.target_valid_columns.data,
                                           mtp_host_ingress->target_valid_columns.data(), column_ids,
                                           cudaMemcpyHostToDevice, device.stream));
                CUDA_CHECK(cudaMemcpyAsync(frame.mtp_kv_table_rows.data,
                                           mtp_host_ingress->mtp_kv_table_rows.data(), column_ids,
                                           cudaMemcpyHostToDevice, device.stream));
                Tensor alignment_ids   = Tensor(ordinary.sampled_tokens.data, DType::I32, {1, rows});
                Tensor alignment_input = Tensor(ordinary.hidden.data, DType::BF16, {wide, 1, rows});
                Tensor alignment_pos   = Tensor(ordinary.cache_positions.data, DType::I32, {1, rows});
                Tensor alignment_rope  = Tensor(ordinary.rope_positions.data, DType::I32, {1, rows});
                Tensor alignment_valid = frame.target_valid_columns.slice(0, 0, rows);
                Tensor alignment_rows  = frame.mtp_kv_table_rows.slice(0, 0, rows);
                Tensor alignment_out   = Tensor(frame.alignment_hidden.data, DType::BF16, {wide, 1, rows});
                ops::ScopedLoraColumns alignment_lora(ordinary.lora_slots.slice(0, 0, rows));
                card.mtp_forward_decode_batch(
                    alignment_ids, alignment_input, alignment_pos, alignment_rope, alignment_valid,
                    alignment_rows, mtp_gqa_envelopes(maximum_frontier, draft_window, capacity).batch,
                    alignment_out);
            }
        }
        if (routing_capture_enabled) {
            // The forward's columns: each staged prompt's segments in order, then the decode rows
            // (or, under the draft head, the verify frame) -- behind the graph's bucketed chunk on
            // a graph hit. The head's alignment and proposals since then capture nothing.
            std::uint32_t prompt_columns = 0;
            for (std::size_t i = 0; i < staged_count; ++i) { prompt_columns += nominals[i]; }
            routing_decode_offset =
                graph_hit ? static_cast<std::uint32_t>(prefill_graphs->bucket_for(static_cast<std::int32_t>(nominals[0])))
                          : prompt_columns;
            routing_round_columns = routing_decode_offset + decode_columns;
            enqueue_routing_copy(routing_round_host->data(), 0, routing_round_columns);
        }
        // The round is enqueued; consume_mixed_round synchronises and commits it.
        mixed_in_flight_.valid        = true;
        mixed_in_flight_.id           = ++mixed_in_flight_counter_;
        mixed_in_flight_.start        = start;
        mixed_in_flight_.rows         = static_cast<std::uint32_t>(lanes.size());
        std::copy(lanes.begin(), lanes.end(), mixed_in_flight_.lanes.begin());
        mixed_in_flight_.prefill_lane_count = static_cast<std::uint32_t>(prefill_lanes.size());
        std::copy(prefill_lanes.begin(), prefill_lanes.end(), mixed_in_flight_.prefill_lanes.begin());
        mixed_in_flight_.staged_count = staged_count;
        mixed_in_flight_.graph_hit    = graph_hit;
        mixed_in_flight_.chunk        = chunk;
        mixed_in_flight_.nominals     = nominals;
        mixed_in_flight_.splits       = splits;
        mixed_in_flight_.mtp_verify   = mtp_verify;
        return runtime::RoundHandle{.id = mixed_in_flight_.id, .rows = mixed_in_flight_.rows};
    } catch (...) {
        try {
            device.synchronize();
        } catch (...) {}
        for (auto lane : prefill_lanes) { clear_lane(sequences[lane], requests[lane]); }
        for (const std::uint32_t lane : lanes) {
            if (lane < max_concurrency) { clear_lane(sequences[lane], requests[lane]); }
        }
        throw;
    }
}

runtime::MixedRoundResult ProgramImplCore::consume_mixed_round(runtime::RoundHandle handle) {
    if (!handle.valid() || !mixed_in_flight_.valid || handle.id != mixed_in_flight_.id) {
        throw std::logic_error("consuming a mixed round that is not in flight");
    }
    MixedInFlight& flight = mixed_in_flight_;
    flight.valid          = false;
    const std::span<const std::uint32_t> lanes(flight.lanes.data(), flight.rows);
    const std::span<const std::uint32_t> prefill_lanes(flight.prefill_lanes.data(), flight.prefill_lane_count);
    const auto start                                  = flight.start;
    const std::size_t staged_count                    = flight.staged_count;
    const bool graph_hit                              = flight.graph_hit;
    const schedule::PrefillChunkResult chunk          = flight.chunk;
    const std::array<std::uint32_t, runtime::kMaximumMixedPrefills> nominals = flight.nominals;
    const std::array<std::uint32_t, runtime::kMaximumMixedPrefills> splits   = flight.splits;
    const std::uint32_t prefill_lane = prefill_lanes.front();
    SequenceState& prefill_sequence  = sequences[prefill_lane];
    RequestControl& prefill_request  = requests[prefill_lane];
    try {
        const bool flash = speculative_backend == SpeculativeBackend::DFlash && !prefill_request.target_only;
        // The decode lanes verified drafts in an MTP round that carried the prompts: that
        // round's consume reads and records them, as for a round without prompts.
        const bool mtp_verify = flight.mtp_verify;
        runtime::BatchedGeneratedRound speculative_round;
        if (flash && !lanes.empty()) { speculative_round = consume_dflash_round(handle); }
        else if (mtp_verify) { speculative_round = consume_mtp_round(handle); }
        else { device.synchronize(); }

        const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
        round_trace_state(decoder->linear_attention, device.stream, "post-round");
        const bool head = speculative_backend == SpeculativeBackend::Mtp && !prefill_request.target_only;
        for (std::size_t row = 0; !flash && !mtp_verify && row < lanes.size(); ++row) {
            append_completion_score(lanes[row], ordinary_host_egress->scores[row]);
        }
        if (head && !mtp_verify) {
            // Under the draft head the decode rows resolve as a narrow round's do: one token
            // licensed per lane, nothing proposed, the recurrent state updated in place with
            // nothing to fold. The stage with the head decides and exports the decision; the
            // others wait, pending with nothing produced, for the driver to bring it.
            outcome_export_.clear();
            if (stage_holds_head()) {
                outcome_export_.resize(lanes.size() * sizeof(SpeculativeOutcome));
            }
            for (std::size_t row = 0; row < lanes.size(); ++row) {
                SequenceState& sequence = sequences[lanes[row]];
                RequestControl& request = requests[lanes[row]];
                std::uint32_t produced  = 0;
                if (stage_holds_head()) {
                    const TokenId token = ordinary_host_egress->sampled_tokens[row];
                    validate_licensed_tokens(std::span<const TokenId>(&token, 1));
                    SpeculativeOutcome& outcome = request.outcome;
                    outcome                     = SpeculativeOutcome{};
                    outcome.licensed_count      = 1;
                    outcome.accepted_drafts     = 0;
                    outcome.next_extent         = 0;
                    outcome.licensed_tokens[0]  = token;
                    std::memcpy(outcome_export_.data() + row * sizeof(SpeculativeOutcome),
                                &outcome, sizeof(SpeculativeOutcome));
                    request.speculative_stats.fallback_steps += 1;
                    produced = 1;
                    if (round_trace_enabled()) {
                        std::fprintf(stderr, "round-trace: sampled mixed lane=%u pos=%zu token=%d (head)\n",
                                     sequence.lane, sequence.ledger.size(), token);
                    }
                    // One column behind the prompts: the lane's anchor at its frontier.
                    if (routing_capture_enabled) {
                        store_routing_columns(lanes[row], routing_round_host->data(), routing_round_columns,
                                              {.column   = routing_decode_offset + row,
                                               .position = sequence.execution_frontier,
                                               .count    = 1});
                    }
                }
                request.pending   = PendingCandidate{.kind           = PendingKind::Speculative,
                                                     .base_E         = sequence.execution_frontier,
                                                     .base_S         = sequence.ledger_frontier,
                                                     .prompt_tokens  = 0,
                                                     .produced       = produced,
                                                     .in_place_state = true};
                request.lifecycle = Lifecycle::Pending;
                request.timings.decode_seconds += seconds;
            }
        }
        for (std::size_t row = 0; !head && !flash && row < lanes.size(); ++row) {
            SequenceState& sequence    = sequences[lanes[row]];
            RequestControl& request    = requests[lanes[row]];
            const std::uint32_t base_E = sequence.execution_frontier;
            const std::uint32_t base_S = sequence.ledger_frontier;
            const TokenId token        = ordinary_host_egress->sampled_tokens[row];
            validate_licensed_tokens(std::span<const TokenId>(&token, 1));
            if (routing_capture_enabled) {
                // One column behind the prompts: the lane's last token, at base_E.
                store_routing_columns(lanes[row], routing_round_host->data(), routing_round_columns,
                                      {.column = routing_decode_offset + row, .position = base_E, .count = 1});
            }
            sequence.text_kv_valid     = base_E + 1;
            sequence.tail_hidden_valid = true;
            sequence.ledger.push_back(token);
            if (round_trace_enabled()) {
                std::fprintf(stderr, "round-trace: sampled mixed lane=%u pos=%zu token=%d\n",
                             sequence.lane, sequence.ledger.size() - 1, token);
            }
            sequence.prefix_identity.append_generated(1, sequence.rope_delta);
            request.pending   = PendingCandidate{.kind          = PendingKind::Ordinary,
                                                 .base_E        = base_E,
                                                 .base_S        = base_S,
                                                 .prompt_tokens = 0,
                                                 .produced      = 1};
            request.lifecycle = Lifecycle::Pending;
            request.timings.decode_seconds += seconds;
        }

        runtime::MixedRoundResult result;
        if (!flash && !mtp_verify && !lanes.empty()) { result.round = runtime::BatchedGeneratedRound{
            .tokens   = std::span<const TokenId>(ordinary_host_egress->sampled_tokens.data(),
                                               lanes.size()),
            .logprobs = std::span<const float>(ordinary_host_egress->sampled_logprobs.data(),
                                               lanes.size())}; }
        if (flash || mtp_verify) { result.round = speculative_round; }
        // Each staged prompt advances by its own chunk; the graph path processes exactly the
        // first one, so its count matches what the forward consumed.
        // The plan (which prompts, how many tokens each) was fixed before the forward, so a
        // graph replay and the eager body advance the cursors identically.
        std::uint32_t column = 0;
        result.prefill_count = staged_count;
        for (std::size_t i = 0; i < result.prefill_count; ++i) {
            const std::uint32_t lane_id          = prefill_lanes[i];
            SequenceState& sequence              = sequences[lane_id];
            RequestControl::Prefill& entry       = *requests[lane_id].prefill;
            const std::uint32_t processed        = nominals[i];
            const runtime::BeginSummary summary{.prompt_tokens        = entry.prompt_tokens,
                                                .reused_prompt_tokens = entry.base,
                                                .prefix_reuse_path    = reported_reuse(entry)};
            score_prefill_hidden(lane_id, prefill_hidden.slice(1, column, processed), entry.cursor);
            const bool split_checkpoint = splits[i] > 0 && entry.rewrite_checkpoint_capture &&
                                          entry.cursor + splits[i] == entry.rewrite_checkpoint_capture->frontier;
            if (flash) {
                if (stage_holds_head()) {
                    Tensor count = io.pos;
                    Tensor lane = io.rope_pos;
                    Tensor row = io.backend_kv_table_row;
                    set_device_i32(lane, lane_id);
                    set_device_i32(row, draft_kv_row(cfg, sequence));
                    schedule::DFlashAppendContext context{{device, model, work, decoder->linear_attention,
                        replay_records ? &*replay_records : nullptr, io, prefill_hidden, prefill_chunk,
                        proposal_head, &decoder->ple, stage}, *dflash};
                    const auto append = [&](std::uint32_t offset, std::uint32_t length) {
                        set_device_i32(count, static_cast<std::int32_t>(length));
                        mark_workspace_usage(workspace_plan.dflash_context);
                        work.reset();
                        Tensor features = dflash->prefill_features.slice(1, column + offset, length)
                            .view({model.geometry.dflash.feature_rows, static_cast<int>(length), 1});
                        Tensor positions = dflash->prefill_positions.slice(0, column + offset, length)
                            .view({static_cast<int>(length), 1});
                        schedule::dflash_append_context(context, features, positions, count, lane, row,
                                                        {length, length});
                    };
                    // A prompt split at its rewrite checkpoint: the drafter's window is saved
                    // where the first segment ends, as a round ending there would have saved it.
                    if (split_checkpoint) {
                        append(0, splits[i]);
                        dflash->save_rewrite_checkpoint(sequence.lane, device.stream);
                        append(splits[i], processed - splits[i]);
                    } else {
                        append(0, processed);
                    }
                }
                sequence.dflash_context_frontier = entry.cursor + processed;
            }
            if (split_checkpoint) {
                // The prompt's two segments took the checkpoint's state between them, layer by
                // layer; its hidden is the first segment's last column.
                Tensor hidden = prefill_hidden.slice(1, column + splits[i] - 1, 1);
                CUDA_CHECK(cudaMemcpyAsync(sequence.rewrite_checkpoint_hidden.data, hidden.data,
                    hidden.bytes(), cudaMemcpyDeviceToDevice, device.stream));
            }
            if (routing_capture_enabled) {
                // This prompt's columns [column, column + processed) ran its positions from the cursor.
                store_routing_columns(lane_id, routing_round_host->data(), routing_round_columns,
                                      {.column = column, .position = entry.cursor, .count = processed});
            }
            entry.cursor += processed;
            if (entry.vision) { entry.vision->release_encoded_media_payloads(); }
            sequence.text_kv_valid = entry.cursor;
            if (window_paging()) { settle_window_kv(sequence); }
            // The head's KV followed the trunk's through the segment (on the stage that
            // holds the head; the others keep the count, as the lone chunk does) -- to the
            // column before the prompt's last, whose pairing waits for the sampled token: the
            // prompt finishes with the zero-suffix step and its exact-hit bridge, exactly as
            // a prompt whose whole prefix was reused does.
            if (head) {
                const bool reached_end = entry.cursor == entry.prompt_tokens;
                sequence.mtp_kv_valid  = entry.cursor - (reached_end ? 1U : 0U);
                if (reached_end) { entry.mtp_bridge = MtpBridgeMode::AfterExactHit; }
            }
            result.prefills[i]     = runtime::PrefillStepResult{
                    .summary = summary, .processed_prompt_tokens = processed,
                    .feature_offset = column,
                    .feature_base = flash ? static_cast<std::int32_t>(entry.cursor - processed) : -1};
            if (entry.use_graph && graph_hit) {
                // Chunk-atomic scratch ownership: park the chunk's end state in the lane slot
                // whether or not the prompt is finished — another prompt's chunk may run the
                // scratch before this one's next chunk.
                decoder->copy_state_slot(
                    LinearStateSlots::prefill_scratch_state_slot(max_concurrency),
                    LinearStateSlots::current_state_slot(sequence.lane, max_concurrency),
                    device.stream);
            }
            if (entry.cursor == entry.prompt_tokens) {
                // The next ordinary advance takes the zero-suffix path off the tail hidden
                // (reusing the whole finalize machinery). Each prompt's last column sits at
                // the end of its own segment.
                copy_tail(sequence,
                          prefill_hidden.slice(
                              1, static_cast<std::int32_t>(column + processed) - 1, 1));
                sequence.tail_hidden_valid = true;
            }
            if (entry.rewrite_checkpoint_capture && entry.cursor == entry.rewrite_checkpoint_capture->frontier) {
                decoder->copy_state_slot(
                    LinearStateSlots::current_state_slot(sequence.lane, max_concurrency),
                    LinearStateSlots::rewrite_checkpoint_state_slot(sequence.lane, max_concurrency), device.stream);
                Tensor hidden = prefill_hidden.slice(1, column + processed - 1, 1);
                CUDA_CHECK(cudaMemcpyAsync(sequence.rewrite_checkpoint_hidden.data, hidden.data,
                    hidden.bytes(), cudaMemcpyDeviceToDevice, device.stream));
                if (flash && stage_holds_head()) { dflash->save_rewrite_checkpoint(sequence.lane, device.stream); }
            }
            if (entry.shared_capture && entry.cursor == *entry.shared_capture) {
                capture_shared_prefix(sequence, entry,
                                      prefill_hidden.slice(
                                          1, static_cast<std::int32_t>(column + processed) - 1, 1));
            }
            requests[lane_id].prefill->elapsed_seconds += seconds;
            column += processed;
        }
        if (prefill_request.target_only) finish_readout_prefills(prefill_lanes.first(result.prefill_count), result);
        return result;
    } catch (...) {
        try {
            device.synchronize();
        } catch (...) {}
        for (auto lane : prefill_lanes) { clear_lane(sequences[lane], requests[lane]); }
        for (const std::uint32_t lane : lanes) {
            if (lane < max_concurrency) { clear_lane(sequences[lane], requests[lane]); }
        }
        throw;
    }
}

runtime::MixedRoundResult
ProgramImplCore::advance_prefill_mixed(std::span<const std::uint32_t> prefill_lanes,
                                       std::span<const std::uint32_t> lanes,
                                       std::span<const runtime::RoundBudget> budgets) {
    return consume_mixed_round(launch_mixed_round(prefill_lanes, lanes, budgets));
}

runtime::RoundHandle
ProgramImplCore::launch_mtp_round(std::span<const std::uint32_t> lanes,
                                  std::span<const runtime::RoundBudget> budgets,
                                  std::span<const std::uint32_t> prefill_lanes) {
    if (speculative_backend != SpeculativeBackend::Mtp || !io.mtp_decode ||
        decoder->mtp_cache() == nullptr) {
        throw std::logic_error("MTP batch execution requires the MTP backend");
    }
    if (lanes.empty() || lanes.size() > batch_capacity || budgets.size() != lanes.size()) {
        throw std::invalid_argument("MTP batch membership is invalid");
    }
    disarm_dflash_doorbell_if_needed(io.dflash_decode);
    if (in_flight_.id != 0 && in_flight_.rows != 0) {
        // The ordinary round tolerates a stale record because its consume clears nothing;
        // here a launch over an unconsumed round would hand two rounds one egress.
    }

    const std::uint32_t width      = draft_window + 1;
    std::uint32_t maximum_frontier = 0;
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        const std::uint32_t lane = lanes[row];
        if (lane >= max_concurrency ||
            std::find(lanes.begin(), lanes.begin() + static_cast<std::ptrdiff_t>(row), lane) !=
                lanes.begin() + static_cast<std::ptrdiff_t>(row)) {
            throw std::invalid_argument("MTP batch contains an invalid or duplicate lane");
        }
        const SequenceState& sequence = sequences[lane];
        const RequestControl& request = requests[lane];
        if (request.lifecycle != Lifecycle::Active ||
            budgets[row].generated_tokens_remaining == 0 || !sequence.kv || !sequence.kv->backend ||
            sequence.kv->text.bound_row() < 0 || sequence.kv->backend->bound_row() < 0 ||
            sequence.execution_frontier >= capacity ||
            sequence.mtp_kv_valid != sequence.execution_frontier ||
            sequence.ledger_frontier != sequence.execution_frontier + 1 ||
            sequence.ledger.size() != sequence.ledger_frontier ||
            sequence.prefix_identity.size() != sequence.ledger_frontier ||
            sequence.mtp_draft_count > draft_window) {
            throw std::logic_error("MTP batch row is not decode-ready");
        }
        maximum_frontier = std::max(maximum_frontier, sequence.execution_frontier);
    }

    // Too many lanes in flight to pay for a verify: the narrow round, one column per lane.
    const bool narrow  = narrow_round_for(lanes.size());
    if (narrow && !prefill_lanes.empty()) {
        throw std::logic_error("a narrow MTP round cannot carry staged prompts");
    }
    // No row selects an adapter, staged prompts included: the base routes, as in
    // launch_ordinary_round.
    const bool base_round = base_round_for(lanes, prefill_lanes);
    ops::ScopedLoraBaseRound base_scope(base_round);
    const auto started = Clock::now();
    try {
        // A verify applies its lanes' deferred folds itself; a narrow round updates the state
        // in place, so they land first.
        if (narrow) { settle_deferred_folds(lanes); }
        flush_deferred_fold_counts();
        const std::uint32_t rows_u32 = static_cast<std::uint32_t>(lanes.size());
        if (!ensure_replay_rows(rows_u32) ||
            !ensure_round_prefix_ranges(0, rows_u32, 0, 0, narrow ? 0U : rows_u32,
                                        narrow ? 0U : width)) {
            throw DeviceOutOfMemory("replay/round prefix pool out of device memory during MTP round");
        }
        DecodeGraphExecutable* executable = nullptr;
        DecodeGraphProfile* profile_ptr   = nullptr;
        schedule::MtpGqaEnvelopes envelopes =
            mtp_gqa_envelopes(maximum_frontier, draft_window, capacity);
        DecodeGraphFamily& family = (narrow ? mtp_narrow_graphs : mtp_graphs).of(base_round);
        // A round carrying prompts runs eagerly: the prompts' chunks are not in any graph.
        if (use_cuda_graph && !family.profiles.empty() && prefill_lanes.empty()) {
            profile_ptr = &select_graph_profile(
                family, static_cast<std::uint32_t>(lanes.size()), maximum_frontier,
                narrow ? "MTP narrow batch" : "MTP batch");
            envelopes =
                mtp_gqa_envelopes(profile_ptr->max_execution_frontier, draft_window, capacity);
        }

        bool any_constrained = false;
        speculative_constraints->reset();
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            SequenceState& sequence           = sequences[lanes[row]];
            RequestControl& request           = requests[lanes[row]];
            const std::uint32_t frontier      = sequence.execution_frontier;
            const std::uint32_t max_by_budget = budgets[row].generated_tokens_remaining > 1
                                                    ? budgets[row].generated_tokens_remaining - 1
                                                    : 0;
            const std::uint32_t adaptive_cap = adaptive_mtp_draft_cap(lanes.size());
            const std::uint32_t extent =
                narrow ? 0U
                       : std::min({sequence.mtp_draft_count, adaptive_cap, draft_window, max_by_budget,
                                   capacity - sequence.execution_frontier - 1});
            mtp_host_ingress->anchors[row]        = sequence.ledger.back();
            mtp_host_ingress->base_frontiers[row] = checked_i32(frontier, "MTP batch frontier");
            mtp_host_ingress->remaining_budgets[row] =
                checked_i32(budgets[row].generated_tokens_remaining, "MTP batch remaining budget");
            mtp_host_ingress->current_extents[row]      = static_cast<std::int32_t>(extent);
            mtp_host_ingress->target_valid_columns[row] = static_cast<std::int32_t>(extent + 1);
            for (std::uint32_t j = 0; j < draft_window; ++j) {
                mtp_host_ingress->current_drafts[row * draft_window + j] =
                    j < extent ? sequence.mtp_drafts[j] : sequence.ledger.back();
            }
            if (narrow) {
                // The narrow body reads the rope positions as [1, B]: stride one.
                mtp_host_ingress->target_rope_positions[row] =
                    checked_i32(frontier, "MTP batch RoPE position") + sequence.rope_delta;
            } else {
                for (std::uint32_t j = 0; j < width; ++j) {
                    const std::uint32_t position = frontier + std::min(j, extent);
                    mtp_host_ingress->target_rope_positions[row * width + j] =
                        checked_i32(position, "MTP batch RoPE position") + sequence.rope_delta;
                }
            }
            mtp_host_ingress->text_kv_table_rows[row] = sequence.kv->text.bound_row();
            mtp_host_ingress->mtp_kv_table_rows[row]  = sequence.kv->backend->bound_row();
            mtp_host_ingress->lanes[row]              = static_cast<std::int32_t>(sequence.lane);
            mtp_host_ingress->rope_deltas[row]        = sequence.rope_delta;
            mtp_host_ingress->sampling[row]           = staged_sampling(request, sequence);
            mtp_host_ingress->lora_slots[row]           = request.lora_slot;
            if (request.constraint != nullptr) { any_constrained = true; }
            if (!narrow) speculative_constraints->stage(row, request.constraint.get(), mtp_host_ingress->sampling[row]);
            materialize_sequence_kv(sequence, frontier + extent + 1,
                                    std::min(capacity, frontier + extent + draft_window));
        }

        schedule::MtpBatchContext schedule_state{{device, model, work, decoder->linear_attention,
                                                  replay_records ? &*replay_records : nullptr, io,
                                                  prefill_hidden, prefill_chunk, proposal_head,
                                                  &decoder->ple, stage},
                                                 decoder->text_kv,
                                                 *decoder->mtp_cache(),
                                                 *io.mtp_decode,
                                                 *mtp_host_ingress,
                                                 *mtp_host_egress,
                                                 tail_hidden_store,
                                                 chain_one};
        schedule_state.execution.constraints = speculative_constraints.get();
        if (!prefill_lanes.empty()) {
            // The verify forward is the mixed round: each staged prompt's chunk beside the
            // lanes' draft columns, the head aligned over the prompts' segments there and
            // over the lanes' accepted columns after the accept, as in any wide round.
            schedule_state.mixed_target = [&](schedule::TextContext&, schedule::TargetVerifyFrameView frame,
                                              ops::GqaExecutionEnvelope) {
                (void)launch_mixed_round(prefill_lanes, lanes, budgets, &frame);
            };
        }

        mark_workspace_usage(lanes.size() <= 1 ? workspace_plan.mtp_round_b1
                                               : workspace_plan.mtp_round);
        if (profile_ptr != nullptr) {
            executable = prepare_decode_graph_for_round(
                family, *profile_ptr, narrow ? "MTP narrow batch" : "MTP batch", !any_constrained,
                [&] {
                    schedule::capture_mtp_decode_batch(
                        schedule_state, static_cast<std::int32_t>(lanes.size()), draft_window,
                        envelopes, profile_ptr->definition, narrow);
                });
        }
        schedule::mtp_decode_batch(schedule_state, static_cast<std::int32_t>(lanes.size()),
                                   draft_window, envelopes, executable, narrow);
        if (routing_capture_enabled && prefill_lanes.empty()) {
            // The verify forward's columns: lane row r's [r * width, + width), or one column per
            // lane in a narrow round. (A round carrying prompts copied its columns, verify frame
            // behind the prompts, in launch_mixed_round.)
            routing_decode_offset = 0;
            routing_round_columns = static_cast<std::uint32_t>(lanes.size()) * (narrow ? 1U : width);
            enqueue_routing_copy(routing_round_host->data(), 0, routing_round_columns);
        }

        in_flight_ = InFlightRound{.id     = ++in_flight_counter_,
                                   .rows   = static_cast<std::uint32_t>(lanes.size()),
                                   .burst  = 0,
                                   .start  = started,
                                   .narrow = narrow};
        std::copy(lanes.begin(), lanes.end(), in_flight_.lanes.begin());
        std::copy(budgets.begin(), budgets.end(), in_flight_.budgets.begin());
        return runtime::RoundHandle{.id = in_flight_.id, .rows = in_flight_.rows};
    } catch (...) {
        in_flight_.rows = 0;
        in_flight_.id   = 0;
        try {
            device.synchronize();
        } catch (...) {}
        for (const auto lane : prefill_lanes) {
            if (lane < max_concurrency) { clear_lane(sequences[lane], requests[lane]); }
        }
        for (const std::uint32_t lane : lanes) {
            if (lane < max_concurrency) { clear_lane(sequences[lane], requests[lane]); }
        }
        throw;
    }
}

runtime::BatchedGeneratedRound ProgramImplCore::consume_mtp_round(runtime::RoundHandle handle) {
    if (!handle.valid() || handle.id != in_flight_.id) {
        throw std::logic_error("consuming an MTP round that is not in flight");
    }
    struct ClearInFlight {
        InFlightRound& r;
        ~ClearInFlight() noexcept {
            r.rows = 0;
            r.id   = 0;
        }
    } clear_guard{in_flight_};
    const std::span<const std::uint32_t> lanes(in_flight_.lanes.data(), in_flight_.rows);
    const std::span<const runtime::RoundBudget> budgets(in_flight_.budgets.data(), in_flight_.rows);
    const auto started          = in_flight_.start;
    const bool narrow           = in_flight_.narrow;
    const std::uint32_t width   = draft_window + 1;
    // A narrow round wrote one token per lane at stride one, and licensed exactly that.
    const std::uint32_t stride  = narrow ? 1U : width;
    try {
        device.synchronize();
        speculative_constraints->check();
        const double seconds = std::chrono::duration<double>(Clock::now() - started).count();

        if (!stage_holds_head()) {
            // This stage ran the verify forward for its layers and exported the residual;
            // the decision is made where the logits are. The lanes wait, pending with nothing
            // produced, until the driver brings that decision in `adopt_speculative_outcome`.
            for (std::size_t row = 0; row < lanes.size(); ++row) {
                SequenceState& sequence = sequences[lanes[row]];
                RequestControl& request = requests[lanes[row]];
                request.pending         = PendingCandidate{
                            .kind           = PendingKind::Speculative,
                            .base_E         = sequence.execution_frontier,
                            .base_S         = sequence.ledger_frontier,
                            .prompt_tokens  = 0,
                            .produced       = 0,
                            .in_place_state = narrow,
                };
                request.lifecycle = Lifecycle::Pending;
                request.timings.decode_seconds += seconds;
            }
            outcome_export_.clear();
            return runtime::BatchedGeneratedRound{
                .tokens     = std::span<const TokenId>(mtp_host_egress->licensed_tokens.data(),
                                                       lanes.size() * width),
                .row_counts = std::span<const std::int32_t>(headless_counts_.data(), lanes.size()),
                .row_stride = width};
        }

        outcome_export_.resize(lanes.size() * sizeof(SpeculativeOutcome));
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            SequenceState& sequence       = sequences[lanes[row]];
            RequestControl& request       = requests[lanes[row]];
            const std::uint32_t base_E    = sequence.execution_frontier;
            const std::uint32_t base_S    = sequence.ledger_frontier;
            // A narrow round licenses its one sampled token and proposes nothing.
            const std::int32_t count_i    = narrow ? 1 : mtp_host_egress->licensed_counts[row];
            const std::int32_t accepted_i = narrow ? 0 : mtp_host_egress->accepted_drafts[row];
            const std::int32_t next_i     = narrow ? 0 : mtp_host_egress->next_extents[row];
            if (count_i <= 0 || count_i > static_cast<std::int32_t>(width) || accepted_i < 0 ||
                accepted_i + 1 != count_i || next_i < 0 ||
                next_i > static_cast<std::int32_t>(draft_window) ||
                static_cast<std::uint32_t>(count_i) > budgets[row].generated_tokens_remaining ||
                static_cast<std::uint64_t>(base_E) + static_cast<std::uint32_t>(count_i) >
                    capacity) {
                throw std::runtime_error("MTP batch returned invalid row metadata");
            }
            const std::span<const TokenId> row_tokens(mtp_host_egress->licensed_tokens.data() +
                                                          row * stride,
                                                      static_cast<std::size_t>(count_i));
            validate_licensed_tokens(row_tokens);
            if (routing_capture_enabled) {
                // The anchor (base_E) and the count_i - 1 drafts it accepted are the sequence's
                // tokens now; the rejected drafts' columns are dropped, and the token sampled
                // after them gets its row when the next round runs it as the anchor.
                store_routing_columns(lanes[row], routing_round_host->data(), routing_round_columns,
                                      routing_replay::verify_routing_span(
                                          routing_decode_offset, row, stride, base_E,
                                          static_cast<std::size_t>(count_i)));
            }
            for (int col = 0; col < count_i; ++col) {
                append_completion_score(lanes[row], mtp_host_egress->scores[row * stride + col]);
            }
            // The lane's own copy of the decision (see SpeculativeOutcome): the egress is
            // the next round's the moment that round launches.
            SpeculativeOutcome& outcome = request.outcome;
            outcome                     = SpeculativeOutcome{};
            outcome.licensed_count      = count_i;
            outcome.accepted_drafts     = accepted_i;
            outcome.next_extent         = next_i;
            std::copy(row_tokens.begin(), row_tokens.end(), outcome.licensed_tokens.begin());
            for (std::int32_t step = 0; step < next_i; ++step) {
                outcome.next_drafts[static_cast<std::size_t>(step)] =
                    mtp_host_egress->next_drafts[static_cast<std::size_t>(step) * batch_capacity + row];
            }
            std::memcpy(outcome_export_.data() + row * sizeof(SpeculativeOutcome), &outcome,
                        sizeof(SpeculativeOutcome));

            const std::uint32_t pcur =
                narrow ? 0U : static_cast<std::uint32_t>(mtp_host_ingress->current_extents[row]);
            if (pcur == 0) {
                request.speculative_stats.fallback_steps += 1;
            } else {
                request.speculative_stats.rounds += 1;
                request.speculative_stats.drafted_tokens += pcur;
                request.speculative_stats.accepted_tokens += static_cast<std::uint32_t>(accepted_i);
                for (std::int32_t i = 0; i < accepted_i; ++i) {
                    request.speculative_stats.accepted_per_position[static_cast<std::size_t>(i)] +=
                        1;
                }
            }
            request.pending = PendingCandidate{
                .kind           = PendingKind::Speculative,
                .base_E         = base_E,
                .base_S         = base_S,
                .prompt_tokens  = 0,
                .produced       = static_cast<std::uint32_t>(count_i),
                .in_place_state = narrow,
            };
            request.lifecycle = Lifecycle::Pending;
            request.timings.decode_seconds += seconds;
        }
        return runtime::BatchedGeneratedRound{
            .tokens     = std::span<const TokenId>(mtp_host_egress->licensed_tokens.data(),
                                                   lanes.size() * stride),
            .row_counts = std::span<const std::int32_t>(
                narrow ? narrow_counts_.data() : mtp_host_egress->licensed_counts.data(),
                lanes.size()),
            .row_stride = stride};
    } catch (...) {
        try {
            device.synchronize();
        } catch (...) {}
        for (const std::uint32_t lane : lanes) {
            if (lane < max_concurrency) { clear_lane(sequences[lane], requests[lane]); }
        }
        throw;
    }
}

runtime::BatchedGeneratedRound
ProgramImplCore::decode_mtp_batch(std::span<const std::uint32_t> lanes,
                                  std::span<const runtime::RoundBudget> budgets) {
    return consume_mtp_round(launch_mtp_round(lanes, budgets));
}

void ProgramImplCore::adopt_speculative_outcome(std::span<const std::uint32_t> lanes,
                                                std::span<const std::byte> outcome) {
    if (speculative_backend == SpeculativeBackend::None) {
        throw std::logic_error("adopting a speculative outcome requires a speculative backend");
    }
    if (stage_holds_head()) {
        throw std::logic_error("the stage with the head decides its own speculative rounds");
    }
    if (lanes.empty() || lanes.size() > batch_capacity ||
        outcome.size() != lanes.size() * sizeof(SpeculativeOutcome)) {
        throw std::invalid_argument("speculative outcome does not match the round's membership");
    }
    const std::uint32_t width = draft_window + 1;
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        const std::uint32_t lane = lanes[row];
        if (lane >= max_concurrency) { throw std::out_of_range("request lane is out of range"); }
        RequestControl& request       = requests[lane];
        const SequenceState& sequence = sequences[lane];
        if (request.lifecycle != Lifecycle::Pending ||
            request.pending.kind != PendingKind::Speculative || request.pending.produced != 0) {
            throw std::logic_error(
                "adopting a speculative outcome needs a headless pending round on the lane");
        }
        SpeculativeOutcome adopted{};
        std::memcpy(&adopted, outcome.data() + row * sizeof(SpeculativeOutcome),
                    sizeof(SpeculativeOutcome));
        const std::int32_t count_i = adopted.licensed_count;
        if (count_i <= 0 || count_i > static_cast<std::int32_t>(width) ||
            adopted.accepted_drafts < 0 || adopted.accepted_drafts + 1 != count_i ||
            adopted.next_extent < 0 || adopted.next_extent > static_cast<std::int32_t>(draft_window) ||
            static_cast<std::uint64_t>(sequence.execution_frontier) +
                    static_cast<std::uint32_t>(count_i) >
                capacity) {
            throw std::runtime_error("adopted speculative outcome has invalid row metadata");
        }
        validate_licensed_tokens(std::span<const TokenId>(adopted.licensed_tokens.data(),
                                                          static_cast<std::size_t>(count_i)));
        request.outcome          = adopted;
        request.pending.produced = static_cast<std::uint32_t>(count_i);
    }
}

void ProgramImplCore::adopt_pipeline_prefill_features(std::uint32_t lane,
    std::span<const std::byte> packet, std::uint32_t tokens, std::int32_t mixed_base) {
    if (!stage.features || tokens == 0) { return; }
    // DSpark on a pipeline: only the stage with the head holds the drafter, and it appended these columns itself.
    if (family::dspark_drafter<Variant>(cfg)) { return; }
    // Classifier frontiers contain only target-model state. Pipeline packets
    // keep the model's fixed stride, but their draft feature columns are unused.
    if (lane < max_concurrency && requests[lane].target_only) { return; }
    if (lane >= max_concurrency || tokens > static_cast<std::uint32_t>(dflash->prefill_positions.ne[0]) ||
        packet.size() < static_cast<std::size_t>(tokens) * stage.column_bytes) {
        throw std::invalid_argument("DFlash prefill feature transfer is out of bounds");
    }
    const auto feature_bytes = static_cast<std::size_t>(model.geometry.dflash.feature_rows) * sizeof(std::uint16_t);
    CUDA_CHECK(cudaMemcpy2DAsync(dflash->prefill_features.data, dflash->prefill_features.nb[1],
        packet.data() + stage.residual_bytes, stage.column_bytes, feature_bytes, tokens,
        cudaMemcpyHostToDevice, device.stream));
    if (mixed_base < 0) {
        CUDA_CHECK(cudaMemcpy2DAsync(dflash->prefill_positions.data, sizeof(std::int32_t),
            packet.data() + stage.residual_bytes + feature_bytes + sizeof(std::int32_t), stage.column_bytes,
            sizeof(std::int32_t), tokens, cudaMemcpyHostToDevice, device.stream));
    } else {
        Tensor positions = dflash->prefill_positions.slice(0, 0, tokens);
        ops::fill_i32_positions(positions, mixed_base, device.stream);
    }
    auto& sequence = sequences[lane];
    Tensor count = io.pos;
    Tensor lane_tensor = io.rope_pos;
    Tensor row = io.backend_kv_table_row;
    set_device_i32(count, static_cast<std::int32_t>(tokens));
    set_device_i32(lane_tensor, static_cast<std::int32_t>(lane));
    set_device_i32(row, draft_kv_row(cfg, sequence));
    schedule::DFlashAppendContext state{{device, model, work, decoder->linear_attention,
        replay_records ? &*replay_records : nullptr, io, prefill_hidden, prefill_chunk,
        proposal_head, &decoder->ple, stage}, *dflash};
    mark_workspace_usage(workspace_plan.dflash_context);
    work.reset();
    Tensor features = dflash->prefill_features.slice(1, 0, tokens).view(
        {model.geometry.dflash.feature_rows, static_cast<std::int32_t>(tokens), 1});
    Tensor positions = dflash->prefill_positions.slice(0, 0, tokens).view({static_cast<std::int32_t>(tokens), 1});
    schedule::dflash_append_context(state, features, positions, count, lane_tensor, row, {tokens, tokens});
    std::int32_t checkpoint = 0;
    std::memcpy(&checkpoint, packet.data() + stage.residual_bytes + feature_bytes, sizeof(checkpoint));
    const auto& prefill = requests[lane].prefill;
    const bool mixed_checkpoint = mixed_base >= 0 && prefill && prefill->rewrite_checkpoint_capture &&
        prefill->rewrite_checkpoint_capture->frontier == static_cast<std::uint32_t>(mixed_base) + tokens;
    if ((mixed_base < 0 && checkpoint) || mixed_checkpoint) {
        dflash->save_rewrite_checkpoint(static_cast<std::int32_t>(lane), device.stream);
    }
    device.synchronize();
    work.reset();
}

void ProgramImplCore::adopt_pipeline_decode_features(std::span<const std::uint32_t> lanes,
    std::span<const std::byte> packet) {
    if (!stage.features || lanes.empty()) { return; }
    // DSpark on a pipeline: the drafter stage keeps its own pending features (the first stage proposes nothing).
    if (family::dspark_drafter<Variant>(cfg)) { return; }
    const auto width   = active_dflash_window + 1U;
    const auto columns = width * lanes.size();
    if (lanes.size() > batch_capacity || columns > static_cast<std::size_t>(dflash->prefill_features.ne[1]) ||
        packet.size() < columns * stage.column_bytes) {
        throw std::invalid_argument("DFlash decode feature transfer is out of bounds");
    }
    const auto bytes = static_cast<std::size_t>(model.geometry.dflash.feature_rows) * sizeof(std::uint16_t);
    CUDA_CHECK(cudaMemcpy2DAsync(dflash->prefill_features.data, dflash->prefill_features.nb[1],
        packet.data() + stage.residual_bytes, stage.column_bytes, bytes, columns,
        cudaMemcpyHostToDevice, device.stream));
    std::vector<std::int32_t> selected(lanes.begin(), lanes.end());
    std::vector<std::int32_t> counts(lanes.size(), static_cast<std::int32_t>(width));
    auto& frame = *io.dflash_decode;
    Tensor lane_tensor = frame.lanes.slice(0, 0, lanes.size());
    Tensor valid = frame.target_valid_columns.slice(0, 0, lanes.size());
    CUDA_CHECK(cudaMemcpyAsync(lane_tensor.data, selected.data(), selected.size() * sizeof(std::int32_t),
        cudaMemcpyHostToDevice, device.stream));
    CUDA_CHECK(cudaMemcpyAsync(valid.data, counts.data(), counts.size() * sizeof(std::int32_t),
        cudaMemcpyHostToDevice, device.stream));
    Tensor compact = dflash->prefill_features.slice(1, 0, columns).view(
        {model.geometry.dflash.feature_rows, static_cast<std::int32_t>(width), static_cast<std::int32_t>(lanes.size())});
    ops::scatter_bf16_batch(compact, lane_tensor, valid, dflash->pending_features, device.stream);
    device.synchronize();
}

std::span<const std::byte> ProgramImplCore::lane_draft_state(std::uint32_t lane) const {
    if (lane >= max_concurrency) { throw std::out_of_range("request lane is out of range"); }
    const SequenceState& sequence = sequences[lane];
    const LaneDraftState state{.count = sequence.mtp_draft_count, .drafts = sequence.mtp_drafts};
    std::memcpy(draft_state_export_.data(), &state, sizeof(state));
    return std::span<const std::byte>(draft_state_export_.data(), sizeof(state));
}

void ProgramImplCore::adopt_lane_draft_state(std::uint32_t lane, std::span<const std::byte> state) {
    if (lane >= max_concurrency) { throw std::out_of_range("request lane is out of range"); }
    if (state.size() != sizeof(LaneDraftState)) {
        throw std::invalid_argument("lane draft state has the wrong size");
    }
    LaneDraftState adopted{};
    std::memcpy(&adopted, state.data(), sizeof(adopted));
    if (adopted.count > draft_window) {
        throw std::invalid_argument("adopted draft state is wider than the draft window");
    }
    validate_licensed_tokens(std::span<const TokenId>(adopted.drafts.data(), adopted.count));
    SequenceState& sequence  = sequences[lane];
    sequence.mtp_draft_count = adopted.count;
    sequence.mtp_drafts      = adopted.drafts;
}

void ProgramImplCore::bind_dflash_window(std::uint32_t drafts) {
    if (drafts > draft_window) {
        throw std::invalid_argument("DFlash window exceeds configured maximum");
    }
    active_dflash_window = drafts;
    io.dflash_decode->set_width(drafts + 1);
    if (dflash_record_storage) {
        // k == 0 updates GDN state in place and never records active draft columns,
        // while pending folds still read the full-width pending_* planes.
        replay_records = drafts == 0 ? *dflash_record_storage
                                     : dflash_record_storage->with_width(drafts + 1);
    }
    speculative_constraints->set_width(drafts + 1);
}

std::uint32_t ProgramImplCore::select_dflash_draft_window(std::span<const std::uint32_t> lanes) {
    if (lanes.empty()) { return draft_window; }
    const bool dspark = family::dspark_drafter<Variant>(cfg);
    if (!dspark &&
        speculative_max_lanes != kSpeculateAtAnyWidth &&
        lanes.size() > speculative_max_lanes) {
        return 0;
    }
    const std::uint32_t batch_u32       = static_cast<std::uint32_t>(lanes.size());
    const std::uint32_t max_spec_tokens = dspark ? 0U : family::dflash_max_spec_tokens();
    const std::uint32_t taper_cap =
        dspark ? draft_window
               : family::dflash_tapered_window_cap(batch_u32, draft_window, max_spec_tokens);
    if (!adaptive_dflash) {
        if (taper_cap >= draft_window) { return draft_window; }
        const std::uint32_t spec_batch_limit =
            (!dspark && speculative_max_lanes != kSpeculateAtAnyWidth)
                ? std::min(max_concurrency, speculative_max_lanes)
                : max_concurrency;
        const bool include_zero =
            (!dspark && max_spec_tokens > 0U && spec_batch_limit > 1U &&
             static_cast<std::uint64_t>(spec_batch_limit) * (draft_window + 1ULL) >
                 max_spec_tokens) ||
            (!dspark && spec_batch_limit < max_concurrency);
        return family::dflash_snap_tapered_window(draft_window, batch_u32, draft_window,
                                                  include_zero, dspark, max_spec_tokens);
    }
    if (dspark_kind_policy(cfg)) {
        // DSpark (static per content kind): the smallest captured window that holds every lane's cap.
        std::uint32_t cap = 0;
        for (auto lane : lanes) { cap = std::max(cap, std::min(draft_window, dspark_lane_cap_if<Variant>(cfg, sequences.at(lane)))); }
        for (auto window : dflash_draft_windows(draft_window, true, true)) {
            if (window >= cap) { return window; }
        }
        return draft_window;
    }
    std::uint32_t frontier = 0;
    for (auto lane : lanes) {
        frontier = std::max(frontier, sequences.at(lane).execution_frontier);
    }
    return adaptive_dflash->choose(batch_u32, frontier, dflash_waiting_hint_,
                                   dflash_prefilling_hint_, taper_cap);
}

void ProgramImplCore::check_dflash_row(std::span<const std::uint32_t> lanes, std::size_t row,
                                       const runtime::RoundBudget& budget, const char* what) const {
    const std::uint32_t lane = lanes[row];
    if (lane >= max_concurrency ||
        std::find(lanes.begin(), lanes.begin() + static_cast<std::ptrdiff_t>(row), lane) !=
            lanes.begin() + static_cast<std::ptrdiff_t>(row)) {
        throw std::invalid_argument(std::string(what) + " contains an invalid or duplicate lane");
    }
    const SequenceState& sequence = sequences[lane];
    const RequestControl& request = requests[lane];
    if (request.lifecycle != Lifecycle::Active ||
        budget.generated_tokens_remaining == 0 || !sequence.kv || sequence.kv->text.bound_row() < 0 ||
        (dflash->full && (!sequence.kv->backend || sequence.kv->backend->bound_row() < 0)) ||
        sequence.execution_frontier >= capacity ||
        sequence.text_kv_valid != sequence.execution_frontier ||
        sequence.dflash_context_frontier > sequence.execution_frontier ||
        sequence.execution_frontier - sequence.dflash_context_frontier > draft_window + 1U ||
        sequence.ledger_frontier != sequence.execution_frontier + 1 ||
        sequence.ledger.size() != sequence.ledger_frontier ||
        sequence.prefix_identity.size() != sequence.ledger_frontier) {
        throw std::logic_error(std::string(what) + " row is not decode-ready");
    }
}

runtime::RoundHandle
ProgramImplCore::launch_dflash_round(std::span<const std::uint32_t> lanes,
                                     std::span<const runtime::RoundBudget> budgets, std::span<const std::uint32_t> prefill_lanes) {
    if (speculative_backend != SpeculativeBackend::DFlash || !io.dflash_decode || !dflash) {
        throw std::logic_error("DFlash batch execution requires the DFlash backend");
    }
    if (lanes.empty() || lanes.size() > batch_capacity || budgets.size() != lanes.size()) {
        throw std::invalid_argument("DFlash batch membership is invalid");
    }
    flush_deferred_anonymous_lanes(/*wait_for_copies=*/false);

    const auto selected_window =
        pipeline_dflash_window ? *pipeline_dflash_window : select_dflash_draft_window(lanes);
    pipeline_dflash_window.reset();
    bind_dflash_window(selected_window);
    const std::uint32_t width           = active_dflash_window + 1U;
    std::uint32_t maximum_frontier      = 0;
    std::uint32_t maximum_target_tokens = 1;
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        const std::uint32_t lane = lanes[row];
        check_dflash_row(lanes, row, budgets[row], "DFlash batch");
        const SequenceState& sequence = sequences[lane];
        const std::uint32_t max_by_budget = budgets[row].generated_tokens_remaining > 1
                                                ? budgets[row].generated_tokens_remaining - 1U
                                                : 0U;
        const std::uint32_t lane_cap      = adaptive_dflash && dspark_kind_policy(cfg)
                                                ? dspark_lane_cap_if<Variant>(cfg, sequence)
                                                : std::numeric_limits<std::uint32_t>::max();
        const std::uint32_t barrier_cap   = dspark_barrier_draws_if<Variant>(cfg, requests[lane], sequence) - 1U;
        const std::uint32_t extent        = std::min(
            {active_dflash_window, max_by_budget, capacity - sequence.execution_frontier - 1U, lane_cap, barrier_cap});
        maximum_frontier = std::max(maximum_frontier, sequence.execution_frontier);
        maximum_target_tokens =
            std::max(maximum_target_tokens, sequence.execution_frontier + extent + 1U);
    }

    // No row selects an adapter, staged prompts included: the base routes, as in
    // launch_ordinary_round.
    const bool base_round = base_round_for(lanes, prefill_lanes);
    ops::ScopedLoraBaseRound base_scope(base_round);
    const auto started = Clock::now();
    try {
        // A verify applies its lanes' deferred folds itself; a round drafting nothing updates
        // the state in place, so they land first.
        if (active_dflash_window == 0) { settle_deferred_folds(lanes); }
        flush_deferred_fold_counts();
        const std::uint32_t real_rows_u32 = static_cast<std::uint32_t>(lanes.size());
        std::uint32_t padded_rows_u32     = real_rows_u32;
        if (!ensure_replay_rows(real_rows_u32) ||
            !ensure_round_prefix_ranges(0, 0, real_rows_u32, width, real_rows_u32, width)) {
            throw DeviceOutOfMemory(
                "replay/round prefix pool out of device memory during DFlash round");
        }
        dflash_measurement_started = Clock::now();
        dflash_measurement_mixed = !prefill_lanes.empty();
        dflash_measurement_cold  = false;
        bool any_constrained       = false;
        speculative_constraints->reset();
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            SequenceState& sequence           = sequences[lanes[row]];
            RequestControl& request           = requests[lanes[row]];
            const std::uint32_t frontier      = sequence.execution_frontier;
            const std::uint32_t max_by_budget = budgets[row].generated_tokens_remaining > 1
                                                    ? budgets[row].generated_tokens_remaining - 1U
                                                    : 0U;
            const std::uint32_t lane_cap = adaptive_dflash && dspark_kind_policy(cfg)
                                               ? dspark_lane_cap_if<Variant>(cfg, sequence)
                                               : std::numeric_limits<std::uint32_t>::max();
            const std::uint32_t barrier_cap = dspark_barrier_draws_if<Variant>(cfg, request, sequence) - 1U;
            const std::uint32_t extent =
                std::min({active_dflash_window, max_by_budget, capacity - frontier - 1U, lane_cap, barrier_cap});
            if (adaptive_dflash && dspark_k_policy(cfg) == 2) { dspark_note_round_if<Variant>(cfg, sequence, extent); }
            dflash_host_ingress->anchors[row] = sequence.ledger.back();
            dflash_host_ingress->execution_frontiers[row] =
                checked_i32(frontier, "DFlash batch frontier");
            dflash_host_ingress->context_frontiers[row] =
                checked_i32(sequence.dflash_context_frontier, "DFlash context frontier");
            dflash_host_ingress->proposal_extents[row]     = static_cast<std::int32_t>(extent);
            dflash_host_ingress->target_valid_columns[row] = static_cast<std::int32_t>(extent + 1U);
            for (std::uint32_t j = 0; j <= active_dflash_window; ++j) {
                const auto position = frontier + std::min(j, extent);
                dflash_host_ingress->target_rope_positions[row * width + j] =
                    checked_i32(position, "DFlash batch RoPE position") + sequence.rope_delta;
            }
            dflash_host_ingress->text_kv_table_rows[row]   = sequence.kv->text.bound_row();
            dflash_host_ingress->dflash_kv_table_rows[row] = draft_kv_row(cfg, sequence);
            dflash_host_ingress->lanes[row]    = static_cast<std::int32_t>(sequence.lane);
            dflash_host_ingress->sampling[row] = staged_sampling(request, sequence);
            dflash_host_ingress->lora_slots[row] = request.lora_slot;
            if (request.constraint != nullptr) { any_constrained = true; }
            speculative_constraints->stage(row, request.constraint.get(), dflash_host_ingress->sampling[row]);
            // DSpark writes its block's own K / V at [frontier, frontier + 8) of the draft planes whatever k is
            // (dspark_round.h): those pages are mapped too (capped at the sequence capacity).
            const std::uint32_t verify_end = frontier + extent + 1U;
            materialize_sequence_kv(sequence,
                                    family::dspark_drafter<Variant>(cfg)
                                        ? std::min(capacity, std::max(verify_end, frontier + 8U))
                                        : verify_end,
                                    frontier);
        }

        schedule::DFlashBatchContext schedule_state{{device, model, work, decoder->linear_attention,
                                                     replay_records ? &*replay_records : nullptr,
                                                     io, prefill_hidden, prefill_chunk,
                                                     proposal_head, &decoder->ple, stage},
                                                    decoder->text_kv,
                                                    *dflash,
                                                    *io.dflash_decode,
                                                    *dflash_host_ingress,
                                                    *dflash_host_egress,
                                                    tail_hidden_store,
                                                    {},
                                                    dflash_mapped_ingress_dev_,
                                                    dflash_mapped_egress_dev_,
                                                    dflash_egress_dev_epoch_,
                                                    dflash_egress_epoch_host_dev_,
                                                    &dflash_last_mapped_egress_used_};
        schedule_state.execution.constraints =
            any_constrained ? speculative_constraints.get() : nullptr;
        if (!prefill_lanes.empty()) {
            schedule_state.mixed_target = [&](schedule::TextContext&, schedule::TargetVerifyFrameView frame,
                                               ops::GqaExecutionEnvelope) {
                (void)launch_mixed_round(prefill_lanes, lanes, budgets, &frame);
            };
        }

        // For stateless (0-GDN) targets, bucket batch size during graph replay so drain
        // waves (B=31..1) reuse a compact ladder instead of lazy-capturing + autotuning
        // every integer B. GDN targets keep exact B per PATCHES.md #50.
        static const bool kExactDFlashBatch = [] {
            const char* raw = std::getenv("LUMENFOLD_DFLASH_EXACT_BATCH");
            return raw != nullptr && std::strcmp(raw, "1") == 0;
        }();
        const bool can_pad_batch =
            use_cuda_graph && prefill_lanes.empty() && model.gdn_layers.empty() &&
            !any_constrained && !pipeline_stage() && !family::dspark_drafter<Variant>(cfg) &&
            !kExactDFlashBatch && real_rows_u32 >= 3U;
        if (can_pad_batch) {
            const std::uint32_t spec_batch_limit =
                speculative_max_lanes != kSpeculateAtAnyWidth
                    ? std::min(batch_capacity, speculative_max_lanes)
                    : batch_capacity;
            const std::uint32_t dflash_max_tokens = family::dflash_max_spec_tokens();
            std::uint32_t window_batch_cap =
                active_dflash_window == 0U ? batch_capacity : spec_batch_limit;
            if (active_dflash_window > 0U && dflash_max_tokens > 0U) {
                window_batch_cap = std::min(
                    window_batch_cap,
                    std::max<std::uint32_t>(1U, dflash_max_tokens / (active_dflash_window + 1U)));
            }
            constexpr std::array<std::uint32_t, 14> kBuckets{
                1U, 2U, 4U, 8U, 12U, 16U, 20U, 24U, 28U, 32U, 48U, 64U, 96U, 128U};
            std::uint32_t bucket = window_batch_cap;
            for (const std::uint32_t b : kBuckets) {
                if (b >= real_rows_u32) {
                    bucket = std::min(b, window_batch_cap);
                    break;
                }
            }
            if (bucket > real_rows_u32) {
                int tmpl = -1;
                for (std::size_t row = 0; row < lanes.size(); ++row) {
                    const auto& sc = dflash_host_ingress->sampling[row];
                    if (sc.token_counts == nullptr && sc.logit_bias == nullptr &&
                        sc.token_bitmask == nullptr && sc.top_logprobs < 0 &&
                        sc.repetition_penalty == 1.0F && sc.frequency_penalty == 0.0F &&
                        sc.presence_penalty == 0.0F) {
                        tmpl = static_cast<int>(row);
                        break;
                    }
                }
                if (tmpl >= 0 && ensure_replay_rows(bucket) &&
                    ensure_round_prefix_ranges(0, 0, bucket, width, bucket, width)) {
                    const std::size_t t = static_cast<std::size_t>(tmpl);
                    for (std::uint32_t r = real_rows_u32; r < bucket; ++r) {
                        dflash_host_ingress->anchors[r]              = dflash_host_ingress->anchors[t];
                        dflash_host_ingress->execution_frontiers[r]  = dflash_host_ingress->execution_frontiers[t];
                        dflash_host_ingress->context_frontiers[r]    = dflash_host_ingress->execution_frontiers[t];
                        dflash_host_ingress->proposal_extents[r]     = dflash_host_ingress->proposal_extents[t];
                        dflash_host_ingress->target_valid_columns[r] = dflash_host_ingress->target_valid_columns[t];
                        for (std::uint32_t j = 0; j <= active_dflash_window; ++j) {
                            dflash_host_ingress->target_rope_positions[r * width + j] =
                                dflash_host_ingress->target_rope_positions[t * width + j];
                        }
                        dflash_host_ingress->text_kv_table_rows[r]   = dflash_host_ingress->text_kv_table_rows[t];
                        dflash_host_ingress->dflash_kv_table_rows[r] = dflash_host_ingress->dflash_kv_table_rows[t];
                        dflash_host_ingress->lanes[r]                = dflash_host_ingress->lanes[t];
                        dflash_host_ingress->lora_slots[r]           = dflash_host_ingress->lora_slots[t];
                        dflash_host_ingress->sampling[r]             = dflash_host_ingress->sampling[t];
                    }
                    padded_rows_u32 = bucket;
                }
            }
        }

        DecodeGraphExecutable* executable   = nullptr;
        DecodeGraphFamily* dflash_family    = nullptr;
        DecodeGraphProfile* dflash_profile  = nullptr;
        schedule::DFlashEnvelopes envelopes =
            dflash_envelopes(0, maximum_frontier, active_dflash_window);
        ops::GqaExecutionEnvelope target_envelope{1, maximum_target_tokens};
        if (use_cuda_graph && prefill_lanes.empty()) {
            dflash_family = &dflash_graphs[active_dflash_window].of(base_round);
            dflash_profile = &select_graph_profile(
                *dflash_family, padded_rows_u32, maximum_frontier, "DFlash batch");
            envelopes       = dflash_envelopes(dflash_profile->min_execution_frontier,
                                               dflash_profile->max_execution_frontier,
                                               active_dflash_window);
            target_envelope = {
                1, static_cast<std::uint32_t>(std::min<std::uint64_t>(
                       capacity, static_cast<std::uint64_t>(dflash_profile->max_execution_frontier) +
                                     active_dflash_window + 1ULL))};
        }

        mark_workspace_usage(padded_rows_u32 <= 1 ? workspace_plan.dflash_round_b1
                                                  : workspace_plan.dflash_round);
        const bool is_base_tier1 =
            !any_constrained &&
            schedule::classify_dflash_speculative_tier(
                *dflash_host_ingress, static_cast<std::int32_t>(padded_rows_u32)) == 1 &&
            !schedule::any_dflash_want_logprobs(
                *dflash_host_ingress, static_cast<std::int32_t>(padded_rows_u32));
        bool dflash_graph_was_ready   = true;
        bool dflash_did_lazy_capture  = false;
        if (dflash_family != nullptr && dflash_profile != nullptr) {
            if (is_base_tier1) {
                dflash_graph_was_ready = dflash_profile->definition.ready();
                const std::uint32_t live_batch_u32 = static_cast<std::uint32_t>(lanes.size());
                const std::uint32_t live_taper_cap =
                    family::dspark_drafter<Variant>(cfg)
                        ? draft_window
                        : family::dflash_tapered_window_cap(live_batch_u32, draft_window,
                                                            family::dflash_max_spec_tokens());
                const bool is_settled_incumbent =
                    (padded_rows_u32 <= 1U) || !adaptive_dflash ||
                    adaptive_dflash->is_incumbent(live_batch_u32, maximum_frontier,
                                                  active_dflash_window, live_taper_cap);
                const bool can_lazy_capture = !any_constrained && is_settled_incumbent;
                executable = prepare_decode_graph_for_round(
                    *dflash_family, *dflash_profile, "DFlash batch", can_lazy_capture, [&] {
                        schedule::capture_dflash_decode_batch(
                            schedule_state, static_cast<std::int32_t>(padded_rows_u32),
                            active_dflash_window, envelopes, target_envelope,
                            dflash_profile->definition, /*runtime_lazy=*/true);
                    });
                dflash_did_lazy_capture = !dflash_graph_was_ready && dflash_profile->definition.ready();
            } else {
                // Skip capturing an unused tier=1 (greedy) graph on sampled/logprob rounds;
                // run_dflash_variant_graph captures the live variant directly under this anchor.
                DecodeGraphTopology& topology =
                    select_graph_topology(*dflash_family, dflash_profile->topology_class,
                                          "DFlash batch");
                topology.last_use = ++graph_topology_use_seq_;
                if (padded_rows_u32 > eager_decode_graph_batch_limit_) {
                    proactive_wide_trim_done_ = false;
                }
                executable = &topology.executable;
            }
        }
        if (sinfer::family::detail::dflash_suffix_spec_enabled()) {
            for (std::size_t row = 0; row < lanes.size(); ++row) {
                const SequenceState& seq = sequences[lanes[row]];
                schedule::dflash_stage_suffix_ledger(
                    *io.dflash_decode, static_cast<std::int32_t>(row),
                    static_cast<std::int32_t>(lanes.size()), seq.ledger.data(), seq.ledger.size());
            }
        }
        // Exclude eager warmups and lazy CUDA graph captures from AdaptiveDFlash timing.
        dflash_last_mapped_egress_used_ = false;
        if (dflash_mapped_ingress_dev_ != nullptr) {
            std::atomic_thread_fence(std::memory_order_release);
        }
        dflash_measurement_started = Clock::now();
        const auto gt_l0 = Clock::now();
        schedule::dflash_decode_batch(schedule_state, static_cast<std::int32_t>(padded_rows_u32),
                                      active_dflash_window, envelopes, target_envelope, executable);
        const auto gt_l1 = Clock::now();
        static const bool gap_trace = std::getenv("LUMENFOLD_DFLASH_GAP_TRACE") != nullptr;
        if (gap_trace) {
            const double prep_us = std::chrono::duration<double, std::micro>(gt_l0 - started).count();
            const double subm_us = std::chrono::duration<double, std::micro>(gt_l1 - gt_l0).count();
            static double s_prep = 0, s_subm = 0; static int s_n = 0;
            s_prep += prep_us; s_subm += subm_us;
            if (++s_n == 100) {
                std::fprintf(stderr, "[gap-trace] launch(n=100): prep=%.1fus submit=%.1fus\n", s_prep/100.0, s_subm/100.0);
                s_prep = s_subm = 0; s_n = 0;
            }
        }
        if (schedule::consume_dflash_round_cold() ||
            (use_cuda_graph &&
             ((is_base_tier1 && (!dflash_graph_was_ready || dflash_did_lazy_capture)) ||
              executable == nullptr))) {
            dflash_measurement_cold = true;
        }
        const bool used_mapped_egress = dflash_last_mapped_egress_used_;
        if (used_mapped_egress) { ++dflash_egress_epoch_expected_; }
        in_flight_ = InFlightRound{.id = ++in_flight_counter_,
                                    .rows = static_cast<std::uint32_t>(lanes.size()),
                                    .start = started,
                                    .wait_mapped_egress = used_mapped_egress,
                                    .expected_egress_epoch = dflash_egress_epoch_expected_};
        std::copy(lanes.begin(), lanes.end(), in_flight_.lanes.begin());
        std::copy(budgets.begin(), budgets.end(), in_flight_.budgets.begin());
        return runtime::RoundHandle{.id = in_flight_.id, .rows = in_flight_.rows};
    } catch (...) {
        in_flight_.rows = 0;
        in_flight_.id   = 0;
        disarm_dflash_doorbell_if_needed(io.dflash_decode);
        try { device.synchronize(); } catch (...) {}
        if (dflash_egress_epoch_host_ != nullptr) {
            dflash_egress_epoch_expected_ =
                __atomic_load_n(dflash_egress_epoch_host_, __ATOMIC_ACQUIRE);
        }
        for (const auto lane : prefill_lanes) {
            if (lane < max_concurrency) { clear_lane(sequences[lane], requests[lane]); }
        }
        for (const auto lane : lanes) {
            if (lane < max_concurrency) { clear_lane(sequences[lane], requests[lane]); }
        }
        throw;
    }
}

bool ProgramImplCore::pipeline_drafts_on_head() const noexcept {
    return family::dspark_drafter<Variant>(cfg) && speculative_backend == SpeculativeBackend::DFlash && pipeline_stage() &&
           stage_holds_head() && dspark_draft_export.data != nullptr;
}

std::span<const std::byte> ProgramImplCore::prepare_pipeline_drafts(std::span<const std::uint32_t> lanes,
                                                                    std::span<const runtime::RoundBudget> budgets,
                                                                    std::uint32_t window) {
    // DSpark on a pipeline: the first half of launch_dflash_round's round on the drafter stage
    // -- the same ingress for the same lanes / budgets / window, the context append and the proposal -- ahead of the
    // first stage's launch. The round's own launch here later stages the same ingress again and verifies only.
    if (!pipeline_drafts_on_head() || !io.dflash_decode || !dflash) {
        throw std::logic_error("only the DSpark drafter stage of a pipeline proposes ahead of a round");
    }
    if (lanes.empty() || lanes.size() > batch_capacity || budgets.size() != lanes.size()) {
        throw std::invalid_argument("DSpark pipeline proposal membership is invalid");
    }
    // launch_dflash_round's row check, for every row before anything is written (M8b review): a lane at capacity
    // (frontier >= capacity) would underflow `capacity - frontier - 1U` below
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        check_dflash_row(lanes, row, budgets[row], "DSpark pipeline proposal");
    }
    bind_dflash_window(window);
    const std::uint32_t width      = active_dflash_window + 1U;
    std::uint32_t maximum_frontier = 0;
    disarm_dflash_doorbell_if_needed(io.dflash_decode);
    try {
    const std::uint32_t rows_u32 = static_cast<std::uint32_t>(lanes.size());
    if (!ensure_replay_rows(rows_u32) ||
        !ensure_round_prefix_ranges(0, 0, rows_u32, width, rows_u32, width)) {
        throw DeviceOutOfMemory(
            "replay/round prefix pool out of device memory during DSpark proposal");
    }
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        const std::uint32_t lane = lanes[row];
        SequenceState& sequence = sequences[lane];
        RequestControl& request = requests[lane];
        const std::uint32_t frontier      = sequence.execution_frontier;
        const std::uint32_t max_by_budget = budgets[row].generated_tokens_remaining > 1
                                                ? budgets[row].generated_tokens_remaining - 1U
                                                : 0U;
        const std::uint32_t lane_cap = adaptive_dflash && dspark_kind_policy(cfg)
                                           ? dspark_lane_cap_if<Variant>(cfg, sequence)
                                           : std::numeric_limits<std::uint32_t>::max();
        const std::uint32_t barrier_cap = dspark_barrier_draws_if<Variant>(cfg, request, sequence) - 1U;
        const std::uint32_t extent =
            std::min({active_dflash_window, max_by_budget, capacity - frontier - 1U, lane_cap, barrier_cap});
        maximum_frontier = std::max(maximum_frontier, frontier);
        dflash_host_ingress->anchors[row] = sequence.ledger.back();
        dflash_host_ingress->execution_frontiers[row] = checked_i32(frontier, "DFlash batch frontier");
        dflash_host_ingress->context_frontiers[row] =
            checked_i32(sequence.dflash_context_frontier, "DFlash context frontier");
        dflash_host_ingress->proposal_extents[row]     = static_cast<std::int32_t>(extent);
        dflash_host_ingress->target_valid_columns[row] = static_cast<std::int32_t>(extent + 1U);
        for (std::uint32_t j = 0; j <= active_dflash_window; ++j) {
            const auto position = frontier + std::min(j, extent);
            dflash_host_ingress->target_rope_positions[row * width + j] =
                checked_i32(position, "DFlash batch RoPE position") + sequence.rope_delta;
        }
        dflash_host_ingress->text_kv_table_rows[row]   = sequence.kv->text.bound_row();
        dflash_host_ingress->dflash_kv_table_rows[row] = draft_kv_row(cfg, sequence);
        dflash_host_ingress->lanes[row]                = static_cast<std::int32_t>(sequence.lane);
        dflash_host_ingress->sampling[row]             = staged_sampling(request, sequence);
        dflash_host_ingress->lora_slots[row]           = request.lora_slot;
        // The proposal writes the block's own K / V at [frontier, frontier + 8) of the draft planes (dspark_round.h).
        materialize_sequence_kv(sequence, std::min(capacity, std::max(frontier + extent + 1U, frontier + 8U)), frontier);
    }
    schedule::DFlashBatchContext schedule_state{{device, model, work, decoder->linear_attention,
                                                 replay_records ? &*replay_records : nullptr,
                                                 io, prefill_hidden, prefill_chunk,
                                                 proposal_head, &decoder->ple, stage},
                                                decoder->text_kv,
                                                *dflash,
                                                *io.dflash_decode,
                                                *dflash_host_ingress,
                                                *dflash_host_egress,
                                                tail_hidden_store};
    mark_workspace_usage(lanes.size() <= 1 ? workspace_plan.dflash_round_b1
                                           : workspace_plan.dflash_round);
    schedule::dflash_pipeline_propose(schedule_state, static_cast<std::int32_t>(lanes.size()), active_dflash_window,
                                      dflash_envelopes(0, maximum_frontier, active_dflash_window),
                                      dspark_draft_export.data);
    device.synchronize();
    } catch (...) {
        // as launch_dflash_round: a failed proposal clears its lanes (M8b review)
        try {
            device.synchronize();
        } catch (...) {}
        work.reset();
        for (const std::uint32_t lane : lanes) {
            if (lane < max_concurrency) { clear_lane(sequences[lane], requests[lane]); }
        }
        throw;
    }
    return std::span<const std::byte>(static_cast<const std::byte*>(dspark_draft_export.data),
                                      2 * schedule::kDSparkDraftImportStride * sizeof(std::int32_t));
}

runtime::BatchedGeneratedRound ProgramImplCore::consume_dflash_round(runtime::RoundHandle handle) {
    if (!handle.valid() || handle.id != in_flight_.id) {
        throw std::logic_error("consuming a DFlash round that is not in flight");
    }
    struct ClearInFlight {
        InFlightRound& r;
        ~ClearInFlight() noexcept {
            r.rows = 0;
            r.id   = 0;
        }
    } clear_guard{in_flight_};
    const std::span<const std::uint32_t> lanes(in_flight_.lanes.data(), in_flight_.rows);
    const std::span<const runtime::RoundBudget> budgets(in_flight_.budgets.data(), in_flight_.rows);
    const auto started = in_flight_.start;
    const auto gt_c0 = Clock::now();
    std::chrono::steady_clock::time_point gt_c1 = gt_c0;
    const std::uint32_t width = active_dflash_window + 1U;
    try {
        if (in_flight_.wait_mapped_egress && dflash_egress_epoch_host_ != nullptr) {
            const std::uint64_t target_epoch = in_flight_.expected_egress_epoch;
            const auto poll_start            = Clock::now();
            auto next_check                  = poll_start + std::chrono::milliseconds(50);
            const auto fallback_at           = poll_start + std::chrono::milliseconds(500);
            std::uint32_t spins              = 0;
            while (__atomic_load_n(dflash_egress_epoch_host_, __ATOMIC_ACQUIRE) < target_epoch) {
#if defined(__x86_64__)
                _mm_pause();
#endif
                if ((++spins & 1023U) == 0U) {
                    const auto now = Clock::now();
                    if (now >= fallback_at) {
                        disarm_dflash_doorbell_if_needed(io.dflash_decode);
                        device.synchronize();
                        dflash_egress_epoch_expected_ =
                            __atomic_load_n(dflash_egress_epoch_host_, __ATOMIC_ACQUIRE);
                        break;
                    }
                    if (now >= next_check) {
                        const cudaError_t q = cudaStreamQuery(device.stream);
                        if (q != cudaSuccess && q != cudaErrorNotReady) { CUDA_CHECK(q); }
                        next_check = now + std::chrono::milliseconds(50);
                    }
                }
            }
        } else {
            device.synchronize();
        }
        gt_c1 = Clock::now();
        speculative_constraints->check();
        if (!stage_holds_head()) {
            outcome_export_.clear();
            for (const auto lane : lanes) {
                auto& sequence = sequences[lane];
                auto& request = requests[lane];
                sequence.dflash_context_frontier = sequence.execution_frontier;
                request.pending = PendingCandidate{.kind = PendingKind::Speculative,
                    .base_E = sequence.execution_frontier, .base_S = sequence.ledger_frontier,
                    .in_place_state = active_dflash_window == 0};
                request.lifecycle = Lifecycle::Pending;
                request.timings.decode_seconds += std::chrono::duration<double>(Clock::now() - started).count();
            }
            return runtime::BatchedGeneratedRound{.row_counts = std::span<const std::int32_t>(
                headless_counts_.data(), lanes.size()), .row_stride = width};
        }
        outcome_export_.resize(lanes.size() * sizeof(SpeculativeOutcome));
        const double seconds = std::chrono::duration<double>(Clock::now() - started).count();
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            SequenceState& sequence       = sequences[lanes[row]];
            RequestControl& request       = requests[lanes[row]];
            const std::uint32_t base_E    = sequence.execution_frontier;
            const std::uint32_t base_S    = sequence.ledger_frontier;
            const std::int32_t count_i    = dflash_host_egress->licensed_counts[row];
            const std::int32_t accepted_i = dflash_host_egress->accepted_drafts[row];
            const std::uint32_t extent =
                std::min({active_dflash_window, budgets[row].generated_tokens_remaining - 1U,
                          capacity - base_E - 1U});
            if (count_i <= 0 || count_i > static_cast<std::int32_t>(width) || accepted_i < 0 ||
                accepted_i + 1 != count_i || accepted_i > static_cast<std::int32_t>(extent) ||
                static_cast<std::uint32_t>(count_i) > budgets[row].generated_tokens_remaining ||
                static_cast<std::uint64_t>(base_E) + static_cast<std::uint32_t>(count_i) >
                    capacity) {
                throw std::runtime_error("DFlash batch returned invalid row metadata: row=" +
                    std::to_string(row) + " count=" + std::to_string(count_i) +
                    " accepted=" + std::to_string(accepted_i) + " extent=" + std::to_string(extent));
            }
            const std::span<const TokenId> row_tokens(dflash_host_egress->licensed_tokens.data() +
                                                          row * width,
                                                      static_cast<std::size_t>(count_i));
            validate_licensed_tokens(row_tokens);
            for (int col = 0; col < count_i; ++col) {
                append_completion_score(lanes[row], dflash_host_egress->scores[row * width + col]);
            }
            request.outcome = SpeculativeOutcome{.licensed_count = count_i, .accepted_drafts = accepted_i};
            std::copy(row_tokens.begin(), row_tokens.end(), request.outcome.licensed_tokens.begin());
            std::memcpy(outcome_export_.data() + row * sizeof(SpeculativeOutcome),
                        &request.outcome, sizeof(SpeculativeOutcome));
            const std::uint32_t drafted_extent =
                (lanes.size() == 1 && io.dflash_decode)
                    ? schedule::dflash_effective_solo_extent(*io.dflash_decode, base_E, extent)
                    : extent;
            request.speculative_stats.rounds_per_draft_window[drafted_extent] += 1;
            if (drafted_extent == 0) {
                request.speculative_stats.fallback_steps += 1;
            } else {
                request.speculative_stats.rounds += 1;
                request.speculative_stats.drafted_tokens += drafted_extent;
                request.speculative_stats.accepted_tokens += static_cast<std::uint32_t>(accepted_i);
                for (std::int32_t i = 0; i < accepted_i; ++i) {
                    request.speculative_stats.accepted_per_position[static_cast<std::size_t>(i)] +=
                        1;
                }
            }
            sequence.dflash_context_frontier = base_E;
            request.pending                  = PendingCandidate{
                                 .kind          = PendingKind::Speculative,
                                 .base_E        = base_E,
                                 .base_S        = base_S,
                                 .prompt_tokens = 0,
                                 .produced       = static_cast<std::uint32_t>(count_i),
                                 .drafted_extent = drafted_extent,
                                 .in_place_state = active_dflash_window == 0,
            };
            request.lifecycle = Lifecycle::Pending;
            request.timings.decode_seconds += seconds;
        }
        static const bool gap_trace_c = std::getenv("LUMENFOLD_DFLASH_GAP_TRACE") != nullptr;
        if (gap_trace_c) {
            const auto gt_c2 = Clock::now();
            const double poll_us = std::chrono::duration<double, std::micro>(gt_c1 - gt_c0).count();
            const double tail_us = std::chrono::duration<double, std::micro>(gt_c2 - gt_c1).count();
            static double s_poll = 0, s_tail = 0; static int s_cn = 0;
            s_poll += poll_us; s_tail += tail_us;
            if (++s_cn == 100) {
                std::fprintf(stderr, "[gap-trace] consume(n=100): wait=%.1fus tail=%.1fus\n", s_poll/100.0, s_tail/100.0);
                s_poll = s_tail = 0; s_cn = 0;
            }
        }
        return runtime::BatchedGeneratedRound{
            .tokens     = std::span<const TokenId>(dflash_host_egress->licensed_tokens.data(),
                                                   lanes.size() * width),
            .row_counts = std::span<const std::int32_t>(dflash_host_egress->licensed_counts.data(),
                                                        lanes.size()),
            .row_stride = width};
    } catch (...) {
        disarm_dflash_doorbell_if_needed(io.dflash_decode);
        try {
            device.synchronize();
        } catch (...) {}
        if (dflash_egress_epoch_host_ != nullptr) {
            dflash_egress_epoch_expected_ =
                __atomic_load_n(dflash_egress_epoch_host_, __ATOMIC_ACQUIRE);
        }
        for (const std::uint32_t lane : lanes) {
            if (lane < max_concurrency) { clear_lane(sequences[lane], requests[lane]); }
        }
        throw;
    }
}

runtime::BatchedGeneratedRound
ProgramImplCore::decode_dflash_batch(std::span<const std::uint32_t> lanes,
                                      std::span<const runtime::RoundBudget> budgets) {
    return consume_dflash_round(launch_dflash_round(lanes, budgets));
}

runtime::BatchedGeneratedRound
ProgramImplCore::decode_batch(std::span<const std::uint32_t> lanes,
                              std::span<const runtime::RoundBudget> budgets) {
    flush_deferred_anonymous_lanes(/*wait_for_copies=*/false);
    if (speculative_backend == SpeculativeBackend::None) {
        return decode_ordinary_batch(lanes, budgets);
    }
    if (speculative_backend == SpeculativeBackend::Mtp) { return decode_mtp_batch(lanes, budgets); }
    return decode_dflash_batch(lanes, budgets);
}

std::uint32_t ProgramImplCore::reusable_append_frontier(const SequenceState& sequence) const noexcept {
    if (sequence.tail_hidden_valid) { return sequence.execution_frontier; }
    // A truncated burst leaves attention KV valid through the accepted prefix,
    // but its final hidden vector belongs to a later token. Replay the last
    // input to recover it. Recurrent mixers/ngram inputs require a checkpoint.
    if (speculative_backend == SpeculativeBackend::None &&
        decoder->linear_attention.layer_count() == 0 && decoder->ple.empty() &&
        sequence.execution_frontier > 1) {
        return sequence.execution_frontier - 1;
    }
    return 0;
}

bool ProgramImplCore::can_acquire_rewrite_checkpoint(std::uint32_t lane) const noexcept {
    if (decoder->can_acquire_checkpoint(lane)) { return true; }
    for (const auto& candidate : sequences) {
        if (candidate.lane != lane && candidate.retained && decoder->has_checkpoint(candidate.lane)) {
            return true;
        }
    }
    return false;
}

bool ProgramImplCore::acquire_rewrite_checkpoint(SequenceState& sequence) {
    if (decoder->try_acquire_checkpoint(sequence.lane)) { return true; }
    SequenceState* oldest = nullptr;
    double best_score     = 0.0;
    std::uint64_t max_use = 0;
    for (const auto& candidate : sequences) {
        if (candidate.lane != sequence.lane && candidate.retained &&
            decoder->has_checkpoint(candidate.lane)) {
            max_use = std::max(max_use, checkpoint_last_use[candidate.lane]);
        }
    }
    for (auto& candidate : sequences) {
        if (candidate.lane == sequence.lane || !candidate.retained ||
            !decoder->has_checkpoint(candidate.lane)) { continue; }
        const double recompute_cost = std::max(
            1.0, std::log2(2.0 + static_cast<double>(candidate.rewrite_checkpoint.frontier)));
        const double age =
            static_cast<double>(max_use >= checkpoint_last_use[candidate.lane]
                                    ? (max_use - checkpoint_last_use[candidate.lane] + 1)
                                    : 1);
        const double score = recompute_cost / age;
        if (!oldest || score < best_score - 1e-12 ||
            (std::fabs(score - best_score) <= 1e-12 &&
             checkpoint_last_use[candidate.lane] < checkpoint_last_use[oldest->lane])) {
            oldest     = &candidate;
            best_score = score;
        }
    }
    if (!oldest) { return false; } // All snapshot pages belong to active requests.
    if (host_tier_state && host_tier_state->pool) {
        poll_host_copies();
        drain_host_losses();
        bool has_ckpt_snapshot = false;
        if (lane_has_current_snapshot(oldest->lane)) {
            const auto image = host_tier_state->lane_snapshot[oldest->lane].lock();
            has_ckpt_snapshot = image && image->tier && image->tier->has_checkpoint;
        }
        if (!has_ckpt_snapshot) {
            (void)snapshot_lane(oldest->lane, HostTier::kCopySpill);
        }
        fence_lane_copies(oldest->lane);
    }
    decoder->release_checkpoint(oldest->lane);
    oldest->rewrite_checkpoint = {};
    ++checkpoint_revisions[oldest->lane];
    try { decoder->flush_checkpoint_releases(); } catch (...) {}
    return decoder->try_acquire_checkpoint(sequence.lane);
}

void ProgramImplCore::resolve_non_speculative_pending(SequenceState& sequence,
                                                      RequestControl& request,
                                                      std::uint32_t accepted_tokens,
                                                      bool terminal) {
    if (request.lifecycle != Lifecycle::Pending) {
        throw std::logic_error("pending resolution requires a pending generated round");
    }
    const std::uint32_t produced = request.pending.produced;
    if ((request.pending.kind != PendingKind::Begin &&
         request.pending.kind != PendingKind::Ordinary) ||
        produced == 0 || accepted_tokens == 0 || accepted_tokens > produced ||
        (!terminal && accepted_tokens != produced) ||
        (request.pending.kind == PendingKind::Begin && produced != 1)) {
        throw std::logic_error("non-speculative pending round must commit a licensed prefix");
    }

    switch (request.pending.kind) {
    case PendingKind::Begin:
        sequence.execution_frontier = request.pending.prompt_tokens;
        sequence.ledger_frontier    = request.pending.prompt_tokens + 1;
        break;
    case PendingKind::Ordinary:
        if (accepted_tokens < produced) {
            // The stop fell inside the burst. Shrink to the accepted prefix so
            // the frontier check below holds. A terminal round then drops the
            // allocation instead of retaining the discarded continuation.
            sequence.ledger.resize(request.pending.base_S + accepted_tokens);
            sequence.prefix_identity.truncate(request.pending.base_S + accepted_tokens);
            sequence.text_kv_valid =
                std::min(sequence.text_kv_valid, request.pending.base_E + accepted_tokens);
            sequence.tail_hidden_valid = false;
        }
        sequence.execution_frontier = request.pending.base_E + accepted_tokens;
        sequence.ledger_frontier    = request.pending.base_S + accepted_tokens;
        break;
    case PendingKind::Speculative:
    case PendingKind::None:
        throw std::logic_error("non-speculative pending round has an invalid kind");
    }
    if (sequence.ledger_frontier != sequence.execution_frontier + 1 ||
        sequence.ledger.size() != sequence.ledger_frontier ||
        sequence.prefix_identity.size() != sequence.ledger_frontier) {
        throw std::logic_error("resolved round did not establish a valid frontier");
    }
    trim_sequence_kv(sequence, sequence.text_kv_valid, backend_kv_valid(sequence));
    if (terminal) { sequence.mtp_draft_count = 0; }
    request.lifecycle = terminal ? Lifecycle::Complete : Lifecycle::Active;
    request.pending   = {};
    if (terminal) { finish_terminal_sequence(sequence, request); }
}

MemorySummary ProgramImplCore::memory_summary() const noexcept {
    MemorySummary out;
    out.device      = device.device;
    out.max_context = capacity;
    out.kv_capacity = kv_capacity;
    out.kv_cache = kv_dtype == DType::BF16        ? KvCacheStorage::BFloat16
                   : kv_dtype == DType::FP8_E4M3FN ? KvCacheStorage::Fp8E4M3
                   : kv_dtype == DType::NVFP4      ? KvCacheStorage::Nvfp4
                                                   : KvCacheStorage::Int8Group64;
    DeviceArena& weights = *model.weights_arena;
    out.weights = ArenaMemorySummary{weights.capacity(), weights.used(), weights.peak_used()};
    out.sequence =
        ArenaMemorySummary{persistent.capacity(), persistent.used(), persistent.peak_used()};
    const auto snapshot_bytes = decoder->checkpoint_mapped_bytes() + decoder->state_mapped_bytes() +
                                (gdn_pending_pool_ ? gdn_pending_pool_->mapped_bytes() : 0) +
                                (gdn_replay_pool_ ? gdn_replay_pool_->mapped_bytes() : 0) +
                                (dflash_slot_pool_ ? dflash_slot_pool_->mapped_bytes() : 0) +
                                (sampling_pool_ ? sampling_pool_->mapped_bytes() : 0) +
                                (slot_prefix_pool_ ? slot_prefix_pool_->mapped_bytes() : 0) +
                                (round_prefix_pool_ ? round_prefix_pool_->mapped_bytes() : 0) +
                                (dflash ? schedule::dflash_commit_mapped_bytes(&*dflash) : 0);
    out.sequence.capacity_bytes += snapshot_bytes;
    out.sequence.used_bytes += snapshot_bytes;
    out.sequence.peak_used_bytes +=
        decoder->checkpoint_peak_bytes() + decoder->state_peak_bytes() +
        (gdn_pending_pool_ ? gdn_pending_pool_->peak_bytes() : 0) +
        (gdn_replay_pool_ ? gdn_replay_pool_->peak_bytes() : 0) +
        (dflash_slot_pool_ ? dflash_slot_pool_->peak_bytes() : 0) +
        (sampling_pool_ ? sampling_pool_->peak_bytes() : 0) +
        (slot_prefix_pool_ ? slot_prefix_pool_->peak_bytes() : 0) +
        (round_prefix_pool_ ? round_prefix_pool_->peak_bytes() : 0);
    // A classifier's snapshots and admitted requests share one state arena.
    auto add_state = [&](const GpuPrefixStorage* storage) {
        if (!storage) { return; }
        const std::size_t allocated = storage->allocated_bytes();
        out.sequence.capacity_bytes += allocated;
        out.sequence.used_bytes += allocated;
        out.sequence.peak_used_bytes += allocated;
    };
    for (auto it = gpu_prefixes.begin(); it != gpu_prefixes.end(); ++it) {
        const auto* storage = it->second->storage.get();
        const bool counted = std::any_of(gpu_prefixes.begin(), it,
            [&](const auto& entry) { return entry.second->storage.get() == storage; });
        if (!counted) add_state(storage);
    }
    for (std::size_t i = 0; i < requests.size(); ++i) {
        const auto* storage = requests[i].gpu_storage.get();
        if (!storage) continue;
        const bool captured = std::any_of(gpu_prefixes.begin(), gpu_prefixes.end(),
            [&](const auto& entry) { return entry.second->storage.get() == storage; });
        const bool counted = std::any_of(requests.begin(), requests.begin() + i,
            [&](const auto& request) { return request.gpu_storage.get() == storage; });
        if (!captured && !counted) add_state(storage);
    }
    out.workspace = ArenaMemorySummary{
        workspace_storage.capacity(),
        workspace_prefix_pool_ ? workspace_prefix_pool_->mapped_bytes() : work.used(),
        work.peak_used()};
    out.workspace.capacity_bytes += candidate_readout_storage.capacity();
    out.workspace.used_bytes += candidate_readout_storage.capacity();
    out.workspace.peak_used_bytes += candidate_readout_storage.capacity();
    out.workspace_logical_peak_bytes = workspace_logical_peak_bytes;
    out.cuda_graph_allowance_bytes          = graph_allowance_bytes;
    out.cuda_graph_observed_bytes           = graph_observed_bytes;
    out.cuda_graph_unattributed_delta_bytes = graph_unattributed_delta_bytes;
    out.kv_payload_bytes             = kv_payload_bytes;

    out.conversation_checkpoints      = decoder->checkpoint_capacity();
    out.conversation_checkpoint_bytes = decoder->checkpoint_reservation_bytes();
    out.host_prefix_cache_bytes       = host_tier_state && host_tier_state->pool ? host_tier_state->budget : 0;
    return out;
}

PagedKVOccupancy ProgramImplCore::kv_occupancy() const noexcept {
    return decoder->text_kv.pool().occupancy();
}

bool ProgramImplCore::kv_service_pressure() noexcept {
    decoder->text_kv.pool().flush_reserve_release();
    if (decoder->mtp_kv) { decoder->mtp_kv->pool().flush_reserve_release(); }
    // M3-C: an elastic window class flushes too, and compacts at this round boundary.
    if (ElasticKvRegion* region = decoder->text_kv.pool().window_elastic_region()) {
        region->flush_reserve_release();
        if (window_compact_may_move(decoder->text_kv.pool(), sequences)) {
            disarm_dflash_doorbell_if_needed(io.dflash_decode, "kv_compact");
        }
        compact_window_kv();
    }
    const bool under_pressure = kv_under_pressure();
    if (under_pressure) {
        if (io.dflash_decode) { schedule::dflash_disarm_doorbell_for_frame(*io.dflash_decode); }
        reclaim_graph_memory_under_pressure();
    } else if (!proactive_wide_trim_done_) {
        if (ElasticKvRegion* region = decoder->text_kv.pool().elastic_region();
            region != nullptr && region->mapped_bytes() >= (2ULL << 30) &&
            ((++proactive_headroom_probe_counter_ & 3U) == 0U)) {
            const std::size_t proactive_floor =
                kDefaultElasticKvHeadroomBytes + (std::size_t{1024} << 20);
            if (device_raw_free_bytes() < proactive_floor) {
                std::uint32_t active_lanes = 0U;
                bool any_prefilling        = false;
                for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
                    const Lifecycle st = requests[lane].lifecycle;
                    if (st == Lifecycle::Prefilling) { any_prefilling = true; }
                    if (st == Lifecycle::Prefilling || st == Lifecycle::Active ||
                        st == Lifecycle::Pending) {
                        ++active_lanes;
                    }
                }
                const std::uint32_t keep_batch =
                    std::max<std::uint32_t>(eager_decode_graph_batch_limit_, active_lanes);
                if (io.dflash_decode) { schedule::dflash_disarm_doorbell_for_frame(*io.dflash_decode); }
                (void)reclaim_wide_graphs_and_excess_pools(
                    keep_batch, /*evict_prefill=*/!any_prefilling);
                if (keep_batch <= eager_decode_graph_batch_limit_) {
                    proactive_wide_trim_done_ = true;
                }
            }
        }
    }
    return under_pressure;
}

void ProgramImplCore::kv_round_boundary() noexcept {
    // The pipelined executor has no kv_service_pressure: the main region's releases (a limit lowered
    // by window charges, set_foreign_bytes; a reserve given back) happen here (out-of-memory review).
    decoder->text_kv.pool().flush_reserve_release();
    if (decoder->mtp_kv) { decoder->mtp_kv->pool().flush_reserve_release(); }
    if (ElasticKvRegion* region = decoder->text_kv.pool().window_elastic_region()) {
        region->flush_reserve_release();
        if (window_compact_may_move(decoder->text_kv.pool(), sequences)) {
            disarm_dflash_doorbell_if_needed(io.dflash_decode, "kv_compact");
        }
        compact_window_kv();
    }
}

bool ProgramImplCore::kv_under_pressure() const noexcept {
    if (decoder->text_kv.pool().elastic_region() == nullptr &&
        (!decoder->mtp_kv || decoder->mtp_kv->pool().elastic_region() == nullptr) &&
        !has_any_elastic_slot_pool() && !gdn_replay_pool_ && !round_prefix_pool_ &&
        decoder->checkpoint_capacity() == 0) {
        return false;
    }
    if (elastic_kv_device_pressure(device.device)) { return true; }
    if (device_raw_free_bytes() < (192ULL << 20)) {
        for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
            if (has_retained_lane(lane)) { return true; }
        }
    }
    return false;
}

void ProgramImplCore::kv_settle() noexcept {
    try { flush_lane_slot_releases(); } catch (...) {}
    decoder->text_kv.pool().wait_idle();
    if (decoder->mtp_kv) { decoder->mtp_kv->pool().wait_idle(); }
}

void ProgramImplCore::configure_kv_admission(const runtime::KvAdmissionOptions& options) noexcept {
    kv_admission  = options;
    // Growing full-context DFlash reserves; DSpark or local-only DFlash (fixed cyclic window,
    // no growing draft KV) opts in with explicit --kv-admission ondemand.
    const bool dflash_local_only =
        speculative_backend == SpeculativeBackend::DFlash && dflash && !dflash->full;
    kv_on_demand_ = runtime::kv_engine_on_demand(options.mode == KvAdmission::OnDemand, pipeline_stage(),
                                                 speculative_backend == SpeculativeBackend::DFlash,
                                                 family::dspark_drafter<Variant>(cfg), options.explicit_on_demand,
                                                 dflash_local_only);
    const double fraction = std::clamp(static_cast<double>(options.watermark), 0.0, 0.5);
    kv_watermark_pages    = kv_on_demand_
                                ? static_cast<std::uint32_t>(
                                      fraction * static_cast<double>(decoder->text_kv.pool().capacity_pages()))
                                : 0U;
}

bool ProgramImplCore::grow_lane_kv(std::uint32_t lane) {
    if (lane >= max_concurrency) { return true; }
    if (has_active_host_spill(lane) && !restore_active_host_spill(lane)) { return false; }
    if (!kv_on_demand_) { return true; }
    SequenceState& sequence = sequences[lane];
    const RequestControl& request = requests[lane];
    if (request.text_kv_page_limit == 0 || !sequence.kv || request.lifecycle != Lifecycle::Active) {
        return true;
    }
    const auto pages_for = [](std::uint64_t tokens) {
        return static_cast<std::uint32_t>((tokens + kPagedKVPageSize - 1) / kPagedKVPageSize);
    };
    // The most one unit writes past the frontier: an ordinary burst of kChainBurstLimit rounds,
    // or a verify round's anchor and drafts (whose head writes draft_window further).
    // A DSpark round also writes its draft block at [frontier, frontier + block) (dspark_round.h).
    const std::uint32_t draft_block =
        family::dspark_drafter<Variant>(cfg) && speculative_backend == SpeculativeBackend::DFlash
            ? static_cast<std::uint32_t>(cfg.dflash.block_size)
            : 0U;
    const std::uint64_t reach = runtime::kv_round_reach(kChainBurstLimit, draft_window, draft_block);
    const std::uint64_t frontier = sequence.execution_frontier;
    PagedKVAllocation& text = sequence.kv->text;
    const std::uint32_t text_pages = std::max(
        text.page_entitlement(),
        std::min(request.text_kv_page_limit, pages_for(std::min<std::uint64_t>(capacity, frontier + reach))));
    std::uint32_t backend_pages = 0;
    if (sequence.kv->backend) {
        backend_pages = std::max(
            sequence.kv->backend->page_entitlement(),
            std::min(request.backend_kv_page_limit,
                     pages_for(std::min<std::uint64_t>(capacity, frontier + reach + draft_window))));
    }
    const bool text_grows    = text_pages > text.page_entitlement();
    const bool backend_grows = sequence.kv->backend && backend_pages > sequence.kv->backend->page_entitlement();
    if (!text_grows && !backend_grows) { return true; }
    std::array<PagedKVResize, 2> changes{};
    std::size_t count = 0;
    if (text_grows) {
        if (!decoder->text_kv.pool().can_replace_entitlement(text.owned_entitlement(),
                                                             text_pages - text.borrowed_pages())) {
            ++kv_growth_refusals;
            return false;
        }
        changes[count++] = PagedKVResize{.allocation       = &text,
                                         .mapped_pages     = text.mapped_page_count(),
                                         .page_entitlement = text_pages};
    }
    if (backend_grows) {
        PagedKVAllocation& backend = *sequence.kv->backend;
        if (!backend_kv_cache()->pool().can_replace_entitlement(backend.owned_entitlement(),
                                                                backend_pages - backend.borrowed_pages())) {
            ++kv_growth_refusals;
            return false;
        }
        changes[count++] = PagedKVResize{.allocation       = &backend,
                                         .mapped_pages     = backend.mapped_page_count(),
                                         .page_entitlement = backend_pages};
    }
    try {
        resize_paged_kv_bundle(std::span<const PagedKVResize>(changes.data(), count));
    } catch (const std::bad_alloc&) {
        ++kv_growth_refusals;
        return false;
    }
    return true;
}

std::shared_ptr<runtime::KvResumeState> ProgramImplCore::capture_resume_state(std::uint32_t lane) {
    if (lane >= max_concurrency) { throw std::out_of_range("request lane is out of range"); }
    const RequestControl& request = requests[lane];
    auto state = std::make_shared<runtime::KvResumeState>();
    if (request.sampling_host.token_counts != nullptr) {
        state->token_counts.resize(static_cast<std::size_t>(cfg.token_domain));
        CUDA_CHECK(cudaMemcpyAsync(state->token_counts.data(), request.sampling_host.token_counts,
                                   state->token_counts.size() * sizeof(std::int32_t),
                                   cudaMemcpyDeviceToHost, device.stream));
        device.synchronize();
    }
    state->completion_scores = request.completion_scores;
    return state;
}

void ProgramImplCore::reset_memory_peaks() noexcept {
    decoder->reset_checkpoint_peak();
    model.weights_arena->reset_peak();
    persistent.reset_peak();
    work.reset_peak();
    workspace_logical_peak_bytes = 0;
}

} // namespace sinfer::family::detail::SINFER_FAMILY_RUNTIME_NS
