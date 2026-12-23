#pragma once
#include "family/impl/adaptive_dflash.h"
#include "runtime/contract/constraint.h"
#include "family/impl/runtime/speculative_constraint.h"
#include <api/family/text_geometry.h>

#include "runtime/contract/round_lifecycle.h"
#include "runtime/contract/reply_phase.h"
#include "family/impl/runtime/instance.h"
// Qwen3.6 family runtime implementation; instantiated only by exact variants.

#include "core/arena.h"
#include "core/device_footprint.h"
#include "core/elastic_kv_region.h"
#include <cuda_runtime.h>
#include "core/paged_kv_cache.h"
#include "core/gdn_replay_records.h"
#include "api/ops/lora_store.h"
#include "api/ops/sampling.h"
#include "core/decode_graph.h"
#include <api/family/prepared_prompt.h>

#include "family/impl/runtime/layouts.h"
#include "family/impl/runtime/prefill_graph.h"
#include "family/impl/kv_tier/lane_spill_state.h"
#include "api/lane_file_spill.h"
#include "family/impl/runtime/dflash_context.h"
#include "family/impl/runtime/dspark_round.h"
#include "family/impl/runtime/linear_state_slots.h"
#include "family/impl/runtime/prefix_identity.h"
#include "family/impl/runtime/routing_rows.h"
#include "family/impl/archive_storage.h"
#include "family/impl/kv_tier/file_store.h"
#include "family/impl/kv_tier/host_pool.h"
#include "family/impl/kv_tier/keys.h"
#include "family/impl/radix_prefix_cache.h"
#include "family/impl/runtime/text_context.h"
#include "family/impl/runtime/vision_context.h"
#include "family/impl/runtime/vision_prefill.h"
#include "family/vision_fp8.h"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <cstdio>
#include <cstdint>
#include <limits>
#include <deque>
#include <memory>
#include <string>
#include <atomic>
#include <memory>
#include <mutex>
#include <thread>
#include <condition_variable>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace sinfer::family::detail::SINFER_FAMILY_RUNTIME_NS {

using PreparedPromptData    = family::PreparedPromptData;
struct ArchivedSequence;
struct GpuPrefix;
struct GpuPrefixStorage;
struct SharedPrefix;
using RewriteCheckpointKind = family::RewriteCheckpointKind;
using RewriteCheckpointSpec = family::RewriteCheckpointSpec;

using ReusePath = sinfer::PrefixReusePath;

[[nodiscard]] constexpr bool is_rewrite_checkpoint_restore(ReusePath path) noexcept {
    return path == ReusePath::RestoreTurnCheckpoint || path == ReusePath::RestoreResponseCheckpoint;
}

[[nodiscard]] constexpr ReusePath restore_path(RewriteCheckpointKind kind) noexcept {
    return kind == RewriteCheckpointKind::TurnClosure ? ReusePath::RestoreTurnCheckpoint
                                                      : ReusePath::RestoreResponseCheckpoint;
}

enum class RewriteCheckpointAction : std::uint8_t {
    Drop,
    KeepExisting,
    ReclassifyExisting,
    CaptureNew,
    DeferCapture,
};

enum class MtpBridgeMode : std::uint8_t {
    None,
    BeforeSuffix,
    AfterExactHit,
};

} // namespace sinfer::family::detail::SINFER_FAMILY_RUNTIME_NS

namespace sinfer::family::detail {

template <>
struct RequestBasePlanImpl<SINFER_FAMILY_VARIANT> {
    runtime::RequestPlanSummary summary;
    // One-step readout for finite-choice classification. Values are raw logits,
    // in this token order, independent of sampling filters and penalties.
    std::vector<TokenId> next_token_candidates;
    bool cache_prompt = false;
    bool target_only = false;
    std::shared_ptr<const GpuPrefixKey> gpu_prefix;
    std::shared_ptr<const GpuPrefixKey> save_gpu_prefix;
    std::shared_ptr<SINFER_FAMILY_RUNTIME_NS::GpuPrefixStorage> gpu_storage;
    int prompt_logprobs = -1;
    int top_logprobs = -1;
    /// Rollout Routing Replay: return this request's MoE routing (needs LUMENFOLD_CAPTURE_ROUTING=1).
    bool capture_routing = false;
    ops::SamplingConfig sampling;
    std::unordered_map<TokenId, float> logit_bias;
    std::shared_ptr<const CompiledTokenConstraint> constraint;
    std::uint32_t text_kv_page_entitlement    = 0;
    std::uint32_t backend_kv_page_entitlement = 0;
    /// The pages the request may grow to (its reserve-mode entitlement); equal to the two above
    /// unless it is admitted on demand.
    std::uint32_t text_kv_page_limit    = 0;
    std::uint32_t backend_kv_page_limit = 0;
    /// A request the executor preempted and re-admits (--kv-admission ondemand).
    std::shared_ptr<const runtime::KvResumeState> resume;
    std::shared_ptr<const family::VisionControl> vision_control;
    std::size_t vision_transient_bytes = 0;
    /// Elastic encode workspace, charged at plan time and released once the image tokens are consumed.
    std::shared_ptr<MediaEncodeBudget> media_budget;
    std::optional<family::RewriteCheckpointSpec> rewrite_checkpoint;
    bool allow_prefix_reuse = false;
    /// Chained hashes of the prompt's whole 64-token pages before its last token, for the
    /// shared-prefix cache; null when the request cannot use it.
    std::shared_ptr<const std::vector<std::uint64_t>> page_hashes;
    /// The adapter slot the request selected; copied into RequestControl at admit.
    std::int32_t lora_slot = -1;
    /// A minimum length and the stop ids barred until it is reached; both copied
    /// into RequestControl at admit, where the per-round staging reads them.
    std::uint32_t min_tokens         = 0;
    std::uint32_t stop_barrier_count = 0;
    /// Reply-phase sampler (runtime/contract/reply_phase.h): armed, close token and reply values; copied into
    /// RequestControl at admit.
    runtime::ReplyPhase reply;
};

template <>
struct RequestPlanImpl<SINFER_FAMILY_VARIANT> {
    runtime::RequestPlanSummary summary;
    SINFER_FAMILY_RUNTIME_NS::ReusePath reuse = SINFER_FAMILY_RUNTIME_NS::ReusePath::FullReset;
    std::uint32_t reuse_base                  = 0;
    SINFER_FAMILY_RUNTIME_NS::MtpBridgeMode mtp_bridge =
        SINFER_FAMILY_RUNTIME_NS::MtpBridgeMode::None;
    bool prepare_mtp = false;
    bool retain_prefix = true;
    std::shared_ptr<const SINFER_FAMILY_RUNTIME_NS::ArchivedSequence> archived;
    std::shared_ptr<const SINFER_FAMILY_RUNTIME_NS::GpuPrefix> device_prefix;
    std::shared_ptr<SINFER_FAMILY_RUNTIME_NS::SharedPrefix> shared_prefix;
    std::shared_ptr<const std::vector<std::uint64_t>> page_hashes;
    /// A host-tier restore: keeps the snapshot's objects in the pool while the plan exists.
    std::shared_ptr<family::detail::HostKvPool::Lease> host_lease;
    std::optional<SINFER_FAMILY_RUNTIME_NS::VisionPrefillPlan> vision;
    std::shared_ptr<MediaEncodeBudget> media_budget;
    SINFER_FAMILY_RUNTIME_NS::RewriteCheckpointAction rewrite_checkpoint_action =
        SINFER_FAMILY_RUNTIME_NS::RewriteCheckpointAction::Drop;
    std::optional<family::RewriteCheckpointSpec> rewrite_checkpoint_capture;
    std::uint32_t reusable_scores = 0;
    // One-step readout for finite-choice classification. Values are raw logits,
    // in this token order, independent of sampling filters and penalties.
    std::vector<TokenId> next_token_candidates;
    bool cache_prompt = false;
    bool target_only = false;
    std::shared_ptr<const GpuPrefixKey> gpu_prefix;
    std::shared_ptr<const GpuPrefixKey> save_gpu_prefix;
    std::shared_ptr<SINFER_FAMILY_RUNTIME_NS::GpuPrefixStorage> gpu_storage;
    int prompt_logprobs = -1;
    int top_logprobs = -1;
    /// Rollout Routing Replay: return this request's MoE routing (needs LUMENFOLD_CAPTURE_ROUTING=1).
    bool capture_routing = false;
    ops::SamplingConfig sampling;
    std::unordered_map<TokenId, float> logit_bias;
    std::shared_ptr<const CompiledTokenConstraint> constraint;
    std::uint32_t text_kv_page_entitlement    = 0;
    std::uint32_t backend_kv_page_entitlement = 0;
    std::uint32_t text_kv_page_limit          = 0;
    std::uint32_t backend_kv_page_limit       = 0;
    std::shared_ptr<const runtime::KvResumeState> resume;
    /// The adapter slot the request selected; read once at admission.
    std::int32_t lora_slot = -1;
    std::uint32_t min_tokens         = 0;
    std::uint32_t stop_barrier_count = 0;
    runtime::ReplyPhase reply;
};

} // namespace sinfer::family::detail

namespace sinfer::family::detail::SINFER_FAMILY_RUNTIME_NS {

using RequestPlanImpl     = family::detail::RequestPlanImpl<Variant>;
using RequestBasePlanImpl = family::detail::RequestBasePlanImpl<Variant>;

enum class PendingKind : std::uint8_t {
    None,
    Begin,
    Ordinary,
    Speculative,
};

struct PendingCandidate {
    PendingKind kind            = PendingKind::None;
    std::uint32_t base_E        = 0;
    std::uint32_t base_S        = 0;
    std::uint32_t prompt_tokens = 0;
    std::uint32_t produced       = 0;
    std::uint32_t drafted_extent = 0;
    /// A speculative round that ran narrow: one column, its recurrent state already updated
    /// in place, nothing recorded -- the resolve folds zero columns for this lane.
    bool in_place_state = false;
};

/// What one speculative round decided for one lane, copied out of the round's host egress
/// the moment the round is consumed. The egress is one buffer per program, and the next
/// round's copy into it is enqueued as soon as that round launches -- so a lane whose
/// resolution comes after another round's launch (a pipeline keeping several groups in
/// flight) would read the wrong round's decision from it. This is the lane's own copy, and
/// it is also the record a stage without the head adopts from the stage that has it.
struct SpeculativeOutcome {
    std::int32_t licensed_count  = 0;
    std::int32_t accepted_drafts = 0;
    std::int32_t next_extent     = 0;
    std::array<TokenId, family::kDFlashDecodeMaximumWidth> licensed_tokens{};
    std::array<TokenId, family::kMtpDecodeMaximumDrafts> next_drafts{};
};
static_assert(std::is_trivially_copyable_v<SpeculativeOutcome>);

/// A lane's draft state after a prefill: what the head proposed for the first round. On a
/// pipeline only the stage with the head proposes anything; the others adopt this.
struct LaneDraftState {
    std::uint32_t count = 0;
    std::array<TokenId, family::kMtpDecodeMaximumDrafts> drafts{};
};
static_assert(std::is_trivially_copyable_v<LaneDraftState>);

enum class Lifecycle : std::uint8_t {
    Empty,
    Prefilling,
    Active,
    Pending,
    Complete,
};

struct RewriteCheckpoint {
    bool valid                 = false;
    RewriteCheckpointKind kind = RewriteCheckpointKind::TurnClosure;
    std::uint32_t frontier     = 0;
};

struct SequenceKVBundle {
    PagedKVAllocation text;
    std::optional<PagedKVAllocation> backend;
};

struct DecodeGraphProfile {
    std::uint32_t batch_size             = 1;
    std::uint32_t min_execution_frontier = 0;
    std::uint32_t max_execution_frontier = 0;
    std::uint32_t topology_class         = 0;
    DecodeGraphDefinition definition;
};

struct DecodeGraphTopology {
    std::uint32_t topology_class = 0;
    std::uint32_t batch_size     = 1;
    std::uint64_t last_use       = 0;
    DecodeGraphExecutable executable;
    std::optional<std::size_t> installed_profile;
};

struct DecodeGraphFamily {
    std::vector<DecodeGraphProfile> profiles;
    std::vector<DecodeGraphTopology> topologies;
};

/// A decode graph family and its base-round twin.
///
/// A graph records the launches its capture saw, and a base round -- one none of whose rows
/// selects an adapter, run under ops::ScopedLoraBaseRound -- launches the base routes where
/// any other round of an adapter-serving engine launches the adapter-capable ones. They are
/// different graphs over the same profiles, so an engine that carries adapters captures both
/// and each round replays the one of its own flavor. `rounds` is the family every engine has;
/// `base_rounds` stays empty unless the engine's rounds can be base rounds.
struct DecodeGraphFlavors {
    DecodeGraphFamily rounds;
    DecodeGraphFamily base_rounds;
    [[nodiscard]] DecodeGraphFamily& of(bool base_round) noexcept {
        return base_round ? base_rounds : rounds;
    }
};

// Target model continuation for one logical sequence. This state remains meaningful after the
// request which produced it has finished, so it is deliberately separate from request lifecycle,
// output, sampling, and round-control state.
struct SequenceState {
    std::optional<SequenceKVBundle> kv;
    Tensor tail_hidden;
    Tensor rewrite_checkpoint_hidden;
    std::uint32_t lane = 0;

    std::uint32_t execution_frontier = 0;
    std::uint32_t ledger_frontier    = 0;
    std::vector<TokenId> ledger;
    std::vector<TokenScore> cached_scores;
    family::detail::ResidentPrefixIdentity prefix_identity;
    std::int32_t rope_delta               = 0;
    std::uint32_t text_kv_valid           = 0;
    std::uint32_t mtp_kv_valid            = 0;
    std::uint32_t dflash_context_frontier = 0;
    std::array<TokenId, family::kMtpDecodeMaximumDrafts> mtp_drafts{};
    std::uint32_t mtp_draft_count = 0;
    bool tail_hidden_valid        = false;
    bool retained                 = false;
    bool cacheable                = true;
    bool target_only              = false;
    RewriteCheckpoint rewrite_checkpoint;
    /// DSpark targets only (dspark_round.h): this request's draft acceptance by content kind; reset at every request
    /// start, never copied with the metadata. Every other target leaves it untouched.
    family::DSparkLaneStats dspark_stats{};
    std::string session_id;
    std::int32_t session_priority = 0;
    std::int64_t last_active_ms = 0;
    void copy_metadata(const SequenceState& source) {
        execution_frontier = source.execution_frontier; ledger_frontier = source.ledger_frontier;
        ledger = source.ledger; cached_scores = source.cached_scores;
        prefix_identity = source.prefix_identity; rope_delta = source.rope_delta;
        text_kv_valid = source.text_kv_valid; mtp_kv_valid = source.mtp_kv_valid;
        dflash_context_frontier = source.dflash_context_frontier;
        mtp_drafts = source.mtp_drafts; mtp_draft_count = source.mtp_draft_count;
        tail_hidden_valid = source.tail_hidden_valid; retained = source.retained;
        cacheable = source.cacheable; target_only = source.target_only;
        rewrite_checkpoint = source.rewrite_checkpoint;
        session_id = source.session_id;
        session_priority = source.session_priority;
        last_active_ms = source.last_active_ms;
    }
};

struct GpuPrefixStorage {
    std::vector<std::unique_ptr<DeviceArena>> slots;
    std::size_t stride     = 0;
    std::uint32_t capacity = 0;
    int device             = 0;
    std::vector<std::uint32_t> free;

    GpuPrefixStorage(std::size_t bytes, std::uint32_t count)
        : slots(count), stride(bytes), capacity(count) {
        if (cudaGetDevice(&device) != cudaSuccess) {
            (void)cudaGetLastError();
            device = 0;
        }
        free.reserve(count);
        for (std::uint32_t i = 0; i < count; ++i) free.push_back(count - i - 1);
    }

    [[nodiscard]] bool has_free_slot() const noexcept {
        const std::lock_guard<std::mutex> lock(mutex_);
        return !free.empty();
    }

    [[nodiscard]] bool has_allocated_free_slot() const noexcept {
        const std::lock_guard<std::mutex> lock(mutex_);
        for (const std::uint32_t idx : free) {
            if (idx < slots.size() && slots[idx]) { return true; }
        }
        return false;
    }

    [[nodiscard]] std::size_t allocated_bytes() const noexcept {
        const std::lock_guard<std::mutex> lock(mutex_);
        return allocated_bytes_;
    }

    [[nodiscard]] void* slot_base(std::uint32_t slot) const noexcept {
        const std::lock_guard<std::mutex> lock(mutex_);
        if (slot >= slots.size() || !slots[slot]) { return nullptr; }
        return slots[slot]->base();
    }

    [[nodiscard]] std::optional<std::uint32_t>
    try_acquire_slot(std::size_t min_free_headroom_bytes) noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        if (free.empty()) { return std::nullopt; }
        // Reuse an already-allocated recycled slot first (zero cudaMalloc, zero headroom cost).
        for (std::size_t i = free.size(); i > 0; --i) {
            const std::uint32_t idx = free[i - 1];
            if (idx < slots.size() && slots[idx]) {
                free[i - 1] = free.back();
                free.pop_back();
                return idx;
            }
        }
        if (stride == 0) { return std::nullopt; }
        const auto now = std::chrono::steady_clock::now();
        if (alloc_retry_after_ != std::chrono::steady_clock::time_point{} &&
            now < alloc_retry_after_) {
            return std::nullopt;
        }
        // Shared-prefix slots are evictable cache reclaimed under real VRAM pressure
        // (reclaim_graph_memory_under_pressure); gating them against the full virtual
        // elastic KV ceiling deadlocks capture at 0 entries whenever pool_bytes >= raw_free.
        const std::size_t free_bytes = device_budget_free_bytes(device);
        const std::size_t max_sz     = std::numeric_limits<std::size_t>::max();
        const std::size_t needed =
            stride > max_sz - min_free_headroom_bytes ? max_sz : (stride + min_free_headroom_bytes);
        if (free_bytes < needed) { return std::nullopt; }
        const std::uint32_t idx = free.back();
        if (idx >= slots.size()) {
            free.pop_back();
            return std::nullopt;
        }
        try {
            slots[idx] = std::make_unique<DeviceArena>(stride);
        } catch (const std::exception& err) {
            (void)cudaGetLastError();
            alloc_retry_after_ = now + std::chrono::seconds(5);
            std::fprintf(stderr,
                         "gpu-prefix: lazy slot alloc (%zu B, %zu B allocated) failed (%s); "
                         "retrying new allocs in 5 s\n",
                         stride, allocated_bytes_, err.what());
            return std::nullopt;
        }
        free.pop_back();
        allocated_bytes_ += slots[idx]->capacity();
        alloc_retry_after_ = {};
        return idx;
    }

    // Defer cudaFree until trim_free() after stream/device synchronization.
    void release_slot(std::uint32_t slot) noexcept {
        const std::lock_guard<std::mutex> lock(mutex_);
        if (slot < slots.size()) { free.push_back(slot); }
    }

    // Caller must synchronize streams that last touched released slots before calling.
    std::size_t trim_free() noexcept {
        std::vector<std::unique_ptr<DeviceArena>> doomed;
        std::size_t freed = 0;
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            for (const std::uint32_t idx : free) {
                if (idx < slots.size() && slots[idx]) {
                    freed += slots[idx]->capacity();
                    doomed.push_back(std::move(slots[idx]));
                }
            }
            allocated_bytes_ = allocated_bytes_ > freed ? (allocated_bytes_ - freed) : 0;
            if (freed > 0) { alloc_retry_after_ = {}; }
        }
        return freed;
    }

private:
    mutable std::mutex mutex_;
    std::size_t allocated_bytes_ = 0;
    std::chrono::steady_clock::time_point alloc_retry_after_{};
};
struct GpuPrefix {
    std::weak_ptr<const GpuPrefixKey> key;
    SequenceState state;
    std::shared_ptr<SequenceKVBundle> pages;
    std::shared_ptr<GpuPrefixStorage> storage;
    std::uint32_t slot = 0;
    std::vector<Tensor> current;
    ~GpuPrefix() { if (storage) storage->release_slot(slot); }
};

// A prompt prefix several conversations share (a system prompt, tool definitions), kept on
// the GPU at a page boundary: its full KV pages, which forks borrow in place, and a copy of
// the lane's recurrent state there. `state` is the sequence a fork resumes from.
//
// Under MTP it also keeps the head's KV pages and the trunk's hidden at the prefix's last
// token. The head's column at that token was paired with the capturing prompt's next token,
// which a fork's prompt need not share: a fork borrows the head's pages through `tokens - 1`
// only (the boundary page is its own copy), and its MTP bridge pairs `hidden` with its own
// next token, as an append to a retained conversation does.
struct SharedPrefix {
    std::uint64_t hash = 0;
    std::uint32_t tokens = 0;
    SequenceState state;
    std::shared_ptr<const PagedKVAllocation> pages;
    std::shared_ptr<const PagedKVAllocation> backend_pages; // MTP only
    std::shared_ptr<GpuPrefixStorage> storage;
    std::uint32_t slot = 0;
    std::vector<Tensor> current;
    Tensor hidden; // MTP only: the trunk's hidden at token `tokens - 1`
    // Window-bounded KV: a copy of the window pages behind `tokens`, which a fork copies back
    // (forks never borrow window pages). Null when the model has no windowed layers.
    std::shared_ptr<const PagedKVWindowImage> window;
    std::uint64_t last_use = 0;
    std::uint32_t hits = 0;
    bool host_offloaded = false;
    mutable std::atomic<std::uint32_t> async_copy_pins{0};
    ~SharedPrefix() { if (storage) storage->release_slot(slot); }
};

/// Where one host-tier snapshot's bytes are (--prefix-cache-host-gb; api/kv_tier.h): whole
/// 1,024-token chunks, each one pool block holding every KV plane of its 16 pages, then a boundary
/// object with the pages past the last chunk and the state at the append frontier, and a second
/// boundary with the state at the rewrite checkpoint when there is one.
struct HostSnapshot {
    /// A range of bytes inside one object: block `block` of it, at `offset`.
    struct Piece {
        std::uint32_t block  = 0;
        std::size_t offset   = 0;
        std::size_t bytes    = 0;
    };
    std::shared_ptr<family::detail::HostKvPool> pool;
    family::detail::HostKvPool::EntryId entry = 0;
    std::uint32_t chunks = 0, text_pages = 0, backend_pages = 0;
    std::vector<family::detail::HostKvPool::ObjectId> chunk_objects;
    family::detail::HostKvPool::ObjectId boundary = 0, checkpoint = 0;
    bool has_checkpoint = false;
    std::vector<Piece> tail_text, tail_backend; ///< one per plane: the tail pages' image
    std::vector<Piece> state, checkpoint_state; ///< one per state tensor
    // Window-bounded KV: the window pages behind the frontier (boundary object) and behind the
    // rewrite checkpoint (checkpoint object): their logical page numbers, one piece per window plane.
    std::vector<std::uint32_t> window_logical, checkpoint_window_logical;
    std::vector<Piece> window, checkpoint_window;
    std::uint64_t bytes = 0;                    ///< bytes this snapshot wrote (new objects only)
    bool state_has_draft  = true;
    bool state_has_hidden = true;
    bool resident_in_ram  = true;
    std::uint64_t shared_prefix_hash = 0;
    std::vector<kvtier::ObjectRef> disk_objects;
    std::vector<std::uint32_t> disk_chunk_blocks;
    std::uint32_t disk_boundary_blocks   = 0;
    std::uint32_t disk_checkpoint_blocks = 0;
    ~HostSnapshot() {
        if (pool && entry != 0) { pool->drop_entry(entry); }
    }
};

/// A finished lane's prefix kept in host memory after its lane went to another request or, with
/// the host tier, after the KV pool took the lane back. The legacy archive keeps every byte in
/// `storage` (the views below are its tensors and KV planes); a host-tier snapshot keeps them in
/// the pool (`tier`).
struct ArchivedSequence {
    SequenceState state;
    family::detail::ArchiveBlock storage;
    std::uint32_t text_pages = 0, backend_pages = 0;
    std::vector<std::byte*> text, backend;
    // Window-bounded KV: the window pages the lane held (logical page numbers) and their planes.
    std::vector<std::uint32_t> window_logical;
    std::vector<std::byte*> window;
    std::vector<std::span<std::byte>> current, checkpoint;
    std::unique_ptr<HostSnapshot> tier;
};

// Request/round control is not retained with a reusable SequenceState. A later concurrent Engine
// gives every occupied request slot its own instance of this state.
struct RequestControl {
    Lifecycle lifecycle = Lifecycle::Empty;
    PendingCandidate pending;
    /// Valid while `pending.kind == Speculative`: the round's decision for this lane.
    SpeculativeOutcome outcome;
    // One-step readout for finite-choice classification. Values are raw logits,
    // in this token order, independent of sampling filters and penalties.
    std::vector<TokenId> next_token_candidates;
    bool cache_prompt = false;
    bool target_only = false;
    std::shared_ptr<const GpuPrefixKey> gpu_prefix;
    std::shared_ptr<const GpuPrefixKey> save_gpu_prefix;
    std::shared_ptr<GpuPrefixStorage> gpu_storage;
    int prompt_logprobs = -1;
    int top_logprobs = -1;
    /// Rollout Routing Replay: return this request's MoE routing (needs LUMENFOLD_CAPTURE_ROUTING=1).
    bool capture_routing = false;
    /// One row per sequence position: n_layers x top_k expert ids (int16), -1 where none was captured.
    std::vector<std::int16_t> routed_rows;
    std::vector<TokenScore> prompt_scores;
    std::vector<TokenScore> completion_scores;
    std::vector<float> next_token_logits;
    TokenId readout_token = 0;
    float readout_logprob = std::numeric_limits<float>::quiet_NaN();
    ops::SamplingConfig sampling_host;
    std::vector<float> logit_bias_host;
    std::unique_ptr<TokenConstraintState> constraint;
    std::vector<std::int32_t> token_bitmask_host;
    std::size_t constraint_frontier = 0;
    /// The adapter slot this request selected; staged per lane every round.
    std::int32_t lora_slot = -1;
    /// A minimum length, and what it takes to honour it: the stop ids stay barred
    /// in `sampling_host` until the request has produced this many tokens. Zero
    /// means the request asked for no minimum and nothing is ever barred.
    std::uint32_t min_tokens         = 0;
    std::uint32_t stop_barrier_count = 0;
    /// Reply-phase sampler: the thought is drawn with `sampling_host`, the answer with its reply values
    /// (runtime/contract/reply_phase.h); staged_sampling() and install_sampling() apply it. Off for every request
    /// without reply values.
    runtime::ReplyPhase reply;
    /// install_sampling's copy source for a reply-phase request (kept alive with the request).
    ops::SamplingConfig sampling_installed;
    std::uint32_t prompt_tokens      = 0;
    /// Trailing prompt tokens this request generated before a KV preemption (0 otherwise):
    /// its own prompt is the first `prompt_tokens` of the prefill's.
    std::uint32_t resumed_tokens     = 0;
    /// --kv-admission ondemand: the pages this request's sequence may grow to (its reserve-mode
    /// entitlement). Zero when it was admitted with all of them.
    std::uint32_t text_kv_page_limit    = 0;
    std::uint32_t backend_kv_page_limit = 0;
    GenerationTimings timings;
    SpeculativeStats speculative_stats;

    struct Prefill {
        PreparedPromptData prompt;
        std::optional<VisionPrefillPlan> vision_plan;
        /// Declared before `vision`: the session dies first, then this view, then the budget.
        std::shared_ptr<MediaEncodeBudget> media_budget;
        std::optional<DeviceArena> media_workspace;
        /// On-demand admission may recompute the image, so the encode hole stays until the
        /// request ends. Reserve-mode requests return it once the image tokens are consumed.
        bool keep_media_for_recompute = false;
        std::unique_ptr<schedule::VisionPrefillSession> vision;
        runtime::TransientRegion transient;
        std::optional<RewriteCheckpointSpec> rewrite_checkpoint_capture;
        // Recurrent prefill keeps its chunk boundaries when snapshot storage is unavailable.
        std::optional<std::uint32_t> recurrent_boundary;
        // A shared-prefix capture: the chunk stops here and the lane's state is kept.
        std::optional<std::uint32_t> shared_capture;
        std::uint64_t shared_capture_hash = 0;
        std::shared_ptr<const std::vector<std::uint64_t>> page_hashes;
        std::vector<std::pair<std::uint32_t, std::uint64_t>> pending_shared_captures;
        bool shared_restore = false; // resumed from a shared prefix (reported, not a path)
        [[nodiscard]] std::optional<std::uint32_t> chunk_boundary() const noexcept {
            std::optional<std::uint32_t> boundary;
            if (recurrent_boundary) { boundary = recurrent_boundary; }
            else if (rewrite_checkpoint_capture) { boundary = rewrite_checkpoint_capture->frontier; }
            if (shared_capture && cursor < *shared_capture &&
                (!boundary || cursor >= *boundary || *shared_capture < *boundary)) {
                boundary = shared_capture;
            }
            return boundary;
        }
        std::uint32_t base               = 0;
        std::uint32_t cursor             = 0;
        std::uint32_t prompt_tokens      = 0;
        std::uint32_t initial_mtp_extent = 0;
        double elapsed_seconds           = 0.0;
        bool prepare_mtp                 = false;
        bool use_graph                   = false;
        ReusePath reuse                  = ReusePath::FullReset;
        MtpBridgeMode mtp_bridge         = MtpBridgeMode::None;
    };

    std::optional<Prefill> prefill;
};

class ProgramImplCore {
public:
    ProgramImplCore(const LoadedModelData& model, const SequencePlanImpl& plan,
                    DeviceContext& device);

    /// The dimensions this program runs at: the weights' own, which is the target's compiled
    /// config with the artifact's declaration laid over it.
    family::TextGeometry cfg;
    ~ProgramImplCore() noexcept;

    [[nodiscard]] RequestBasePlan
    plan_request_base(const PreparedPromptData& prompt,
                      const runtime::ResolvedExecutionOptions& options);
    [[nodiscard]] RequestPlan plan_request_for_lane(std::uint32_t lane,
                                                    const PreparedPromptData& prompt,
                                                    const RequestBasePlan& base);
    [[nodiscard]] bool can_admit_lane(std::uint32_t lane, const RequestPlan& plan) const noexcept;
    [[nodiscard]] bool
    can_admit_lane_after_retained_eviction(std::uint32_t lane,
                                           const RequestPlan& plan) const noexcept;
    [[nodiscard]] runtime::AdmissionResources admission_capacity() const noexcept;
    [[nodiscard]] runtime::PrefillStepResult start_prefill_lane(std::uint32_t lane,
                                                                PreparedPromptData&& prompt,
                                                                RequestPlan&& plan,
                                                                runtime::TransientRegion transient,
                                                                bool defer_first_chunk = false);
    [[nodiscard]] runtime::PrefillStepResult advance_prefill_lane(std::uint32_t lane);
    [[nodiscard]] runtime::BatchedGeneratedRound
    decode_batch(std::span<const std::uint32_t> lanes,
                 std::span<const runtime::RoundBudget> budgets);
    [[nodiscard]] runtime::MixedRoundResult
    advance_prefill_mixed(std::span<const std::uint32_t> prefill_lanes, std::span<const std::uint32_t> lanes,
                          std::span<const runtime::RoundBudget> budgets);
    [[nodiscard]] bool mixed_round_supported(std::uint32_t prefill_lane, std::uint32_t decode_rows) const noexcept;
    /// --batch-invariant (api/ops/batch_invariant.h): prompts are cut only at multiples of this
    /// many tokens from position zero, whatever else shares their rounds. Zero when off.
    [[nodiscard]] std::uint32_t invariant_prefill_chunk() const noexcept;
    /// The prompt tokens a staged prefill advances by next under --batch-invariant: up to its
    /// next invariant cut, or to its end.
    [[nodiscard]] std::uint32_t invariant_prefill_piece(const RequestControl::Prefill& staged) const noexcept;
    [[nodiscard]] std::string last_mixed_round_description(std::size_t row) const;
    void set_round_burst_limit(std::uint32_t limit) noexcept { round_burst_limit = limit; }
    [[nodiscard]] std::uint32_t reusable_append_frontier(const SequenceState& sequence) const noexcept;
    [[nodiscard]] bool can_acquire_rewrite_checkpoint(std::uint32_t lane) const noexcept;
    [[nodiscard]] bool acquire_rewrite_checkpoint(SequenceState& sequence);
    /// The KV generation of what adapter `slot` holds now (ops::lora_slot_kv_generation; 0 for
    /// the base model): a resident, archived or shared prefix is reused only by a request whose
    /// adapter slot still holds the bytes it was computed under.
    [[nodiscard]] static std::uint64_t adapter_kv_generation(std::int32_t slot) noexcept {
        return ::sinfer::ops::lora_slot_kv_generation(slot);
    }
    /// Whether `identity`'s values were computed under what its adapter slot holds now. False
    /// after an in-place swap of that adapter (or a reload into its slot): such state is never
    /// reused, archived or copied to the host tier.
    [[nodiscard]] static bool adapter_kv_current(const family::detail::ResidentPrefixIdentity& identity) noexcept {
        return identity.lora_generation() == adapter_kv_generation(identity.lora_slot());
    }
    /// Drops archived and shared prefixes computed under adapter bytes their slot no longer
    /// holds (nothing can match them again), once per change of the adapters' KV generations.
    void drop_stale_adapter_prefixes() noexcept;
    [[nodiscard]] std::uint64_t prefix_cache_revision(std::uint32_t lane) const noexcept {
        // The adapters' KV generation clock too: a plan made before an in-place swap named state
        // computed under the old bytes, and is made again.
        return decoder->checkpoint_revision() + archived_prefixes.revision() + shared_prefix_revision +
               (lane < checkpoint_revisions.size() ? checkpoint_revisions[lane] : 0) +
               ::sinfer::ops::lora_kv_generation_clock();
    }
    void resolve_prefill_lane(std::uint32_t lane, bool terminal);
    void resolve_pending_batch(std::span<const std::uint32_t> lanes,
                               std::span<const std::uint32_t> accepted_tokens,
                               std::span<const std::uint8_t> terminal,
                               std::span<const std::uint8_t> cancelled);
    void abort_lane(std::uint32_t lane) noexcept;
    /// Applies the lanes' deferred folds now, for a round that reads their state without the
    /// replay-record verify that would apply them (an ordinary, narrow or one-column round).
    void settle_deferred_folds(std::span<const std::uint32_t> lanes);
    /// Brings the device's deferred fold counts up to date before a round can read them.
    void flush_deferred_fold_counts();
    [[nodiscard]] bool has_retained_lane(std::uint32_t lane) const noexcept;
    [[nodiscard]] bool has_slot_resources(std::uint32_t lane) const noexcept;
    [[nodiscard]] bool can_acquire_slot_resources(std::uint32_t lane) const noexcept;
    [[nodiscard]] bool can_acquire_lane_state_after_retained_eviction(std::uint32_t lane) const noexcept;
    [[nodiscard]] bool has_evictable_retained_lane(std::uint32_t lane) const noexcept;
    [[nodiscard]] bool is_protected_named_lane(std::uint32_t lane) const noexcept;
    [[nodiscard]] std::string lane_session_id(std::uint32_t lane) const;
    [[nodiscard]] std::span<const TokenId> retained_prefix_tokens(std::uint32_t lane) const noexcept;
    void evict_retained_lane(std::uint32_t lane) noexcept;
    void release_anonymous_completed_lane(std::uint32_t lane) noexcept;
    void flush_deferred_anonymous_lanes(bool wait_for_copies) noexcept;
    void reclaim_idle_transient_vram() noexcept;
    /// The KV pool needs a retained lane's pages back. With the host tier its conversation goes
    /// to host memory first (when it fits) and the other snapshots stay; without it this is
    /// `evict_retained_lane`. Counted either way (HostKvStats::spills / dropped_lanes).
    void spill_retained_lane(std::uint32_t lane) noexcept;
    /// Named file snapshot of one running lane (chunks + boundary). Not the prefix host cache.
    void capture_lane_files(std::uint32_t lane, const std::string& directory);
    [[nodiscard]] LaneFilePoll poll_lane_file_capture(std::uint32_t lane);
    /// Files are durable. Drops the lane's GPU pages and any host-RAM copy of it.
    void commit_lane_file_capture(std::uint32_t lane);
    [[nodiscard]] LaneSpillCapture lane_file_report(std::uint32_t lane) const;
    [[nodiscard]] LaneSpillFit lane_files_fit(std::uint32_t lane);
    void begin_lane_file_restore(std::uint32_t lane);
    [[nodiscard]] LaneFilePoll poll_lane_file_restore(std::uint32_t lane);
    void abort_lane_file_restore(std::uint32_t lane) noexcept;
    void discard_lane_files(std::uint32_t lane) noexcept;
    [[nodiscard]] std::string lane_file_directory(std::uint32_t lane) const;
    [[nodiscard]] bool lane_file_capturing(std::uint32_t lane) const noexcept;
    [[nodiscard]] bool lane_file_restoring(std::uint32_t lane) const noexcept;
    /// A failed pipeline restore: back to frozen, GPU pages released again.
    void revert_lane_file_restore(std::uint32_t lane) noexcept;
    void evict_archived_prefixes() noexcept;
    [[nodiscard]] HostKvStats host_kv_stats() const noexcept;
    TokenScoreDelta logprob_delta(std::uint32_t lane, std::size_t first, std::size_t end, bool prompt) const;
    void cache_logprobs(std::uint32_t lane, const GenerationResult& result);
    void collect_logprobs(std::uint32_t lane, GenerationResult& result);
    /// Rollout Routing Replay (LUMENFOLD_CAPTURE_ROUTING=1): every main-model forward copies each
    /// MoE layer's selected expert ids into `routing_device` ([layers][routing_columns][top_k] I32, a fixed
    /// buffer the decode and prefill graphs record). A round's launch copies the columns it ran to pinned
    /// host memory in stream order (a later forward may be enqueued before the round is consumed); its
    /// consumer stores the columns of the lanes that asked for routing into RequestControl::routed_rows by
    /// sequence position (routing_rows.h).
    void read_routing_columns(std::uint32_t lane, std::uint32_t first_position, std::uint32_t columns);
    void enqueue_routing_copy(void* host, std::uint32_t first_column, std::uint32_t columns);
    void store_routing_columns(std::uint32_t lane, const void* host, std::uint32_t host_columns,
                               routing_replay::RoutingSpan span);
    [[nodiscard]] std::int32_t* routing_ordinary_slot(std::uint32_t round) const noexcept;
    bool routing_capture_enabled          = false;
    std::int32_t routing_layers           = 0;
    std::int32_t routing_top_k            = 0;
    std::int32_t routing_columns          = 0;
    std::int32_t* routing_device          = nullptr;
    std::vector<std::int32_t> routing_host_scratch;
    /// Ordinary rounds: one [layers][rows][top_k] slot per round of a chained burst.
    std::unique_ptr<PinnedHostBuffer> routing_ordinary_host;
    std::uint32_t routing_ordinary_rows   = 0;
    /// Mixed and speculative rounds: the round's first `routing_round_columns` columns
    /// ([layers][routing_round_columns][top_k]); its decode or verify columns start at
    /// `routing_decode_offset`, behind the prompt segments a mixed round carries.
    std::unique_ptr<PinnedHostBuffer> routing_round_host;
    std::uint32_t routing_round_columns   = 0;
    std::uint32_t routing_decode_offset   = 0;
    std::function<void(const Tensor&, int, bool)> score_observer(std::uint32_t lane);
    void score_prefill_hidden(std::uint32_t lane, const Tensor& hidden, int base);
    void append_completion_score(std::uint32_t lane, const RawTokenScores& score);
    void score_completion(std::uint32_t lane, const Tensor& logits, TokenId token);
    void finish_readout_prefills(std::span<const std::uint32_t> lanes, runtime::MixedRoundResult& result);
    [[nodiscard]] GenerationTimings generation_timings_lane(std::uint32_t lane) const noexcept;
    [[nodiscard]] SpeculativeStats speculative_stats_lane(std::uint32_t lane) const noexcept;

    [[nodiscard]] MemorySummary memory_summary() const noexcept;
    /// Main KV pool occupancy. Cheap and allocation-free: the executor samples it every
    /// time it publishes runtime stats.
    [[nodiscard]] PagedKVOccupancy kv_occupancy() const noexcept;
    /// Blocks until an elastic Main pool has no map or unmap work pending (no-op otherwise).
    void kv_settle() noexcept;
    /// An elastic Main pool on a device whose gate recently refused an entitlement.
    [[nodiscard]] bool kv_under_pressure() const noexcept;
    /// Round boundary: perform a reserve release another engine asked for, report pressure.
    bool kv_service_pressure() noexcept;
    void kv_round_boundary() noexcept; ///< M3-C: window-class compaction (pipelined executor)

    /// --kv-admission (DESIGN-kv-admission.md), set once by the executor before any request is
    /// planned. On demand only where a recompute reproduces a sequence: not on a pipeline stage
    /// and not with a DFlash drafter, whose context has its own growth rules.
    void configure_kv_admission(const runtime::KvAdmissionOptions& options) noexcept;
    [[nodiscard]] bool kv_on_demand() const noexcept { return kv_on_demand_; }
    /// Grows a decode-ready lane's entitlement (both pools, together) to cover what its next
    /// unit can write: an eight-round burst or one verify round, never past the reservation it
    /// was admitted under. Host bookkeeping only. False when the pool, or an overcommitting
    /// pool's device gate, refused; nothing changed then.
    [[nodiscard]] bool grow_lane_kv(std::uint32_t lane);
    /// What a preempted request needs back when it is recomputed: its penalty counts (a device
    /// copy, waited for) and its completion scores. The caller then aborts the lane.
    [[nodiscard]] std::shared_ptr<runtime::KvResumeState> capture_resume_state(std::uint32_t lane);
    /// Tokens of KV the lane holds (what a preemption drops).
    [[nodiscard]] std::uint32_t lane_kv_tokens(std::uint32_t lane) const noexcept {
        return lane < max_concurrency ? sequences[lane].text_kv_valid : 0U;
    }
    /// An admission that takes `new_pages` for `lane` (giving back `old_pages` it holds and the
    /// `reclaimable_pages` an eviction frees) leaves the on-demand watermark free.
    [[nodiscard]] bool leaves_kv_watermark(std::uint32_t lane, std::uint32_t old_pages,
                                           std::uint32_t reclaimable_pages,
                                           std::uint32_t new_pages) const noexcept;
    runtime::KvAdmissionOptions kv_admission{.mode = KvAdmission::Reserve};
    bool kv_on_demand_               = false;
    std::uint32_t kv_watermark_pages = 0;
    std::uint64_t kv_growth_refusals = 0;

    void reset_memory_peaks() noexcept;

    const LoadedModelData& model;
    DeviceContext& device;
    schedule::StageSpan stage{}; // pipeline stage of this program (whole model by default)
    // Pinned export buffer of a stage before the last ([residual, boundary columns] BF16).
    struct PinnedBoundary {
        void* data = nullptr;
        ~PinnedBoundary() { if (data != nullptr) { cudaFreeHost(data); } }
    } stage_export, stage_import;
    // DSpark on a pipeline: the drafter stage's verify ids / positions for the round
    // (export, on the stage with the head) and their copy on the first stage (import). Empty for every other target.
    PinnedBoundary dspark_draft_export, dspark_draft_import;
    std::size_t stage_boundary_bytes_ = 0;
    [[nodiscard]] const void* stage_export_buffer() const noexcept { return stage_export.data; }
    [[nodiscard]] void* stage_import_buffer() const noexcept { return stage_import.data; }
    [[nodiscard]] std::size_t stage_boundary_bytes() const noexcept { return stage_boundary_bytes_; }
    [[nodiscard]] std::int32_t stage_boundary_columns() const noexcept { return stage.columns; }
    /// True for a program that runs only part of the model (a pipeline stage).
    [[nodiscard]] bool pipeline_stage() const noexcept {
        return stage.first > 0 || (stage.last >= 0 && stage.last < cfg.layers);
    }
    /// True where the logits are: a whole-model program, or the pipeline stage that runs the
    /// last layer. A speculative round is decided here and adopted everywhere else.
    [[nodiscard]] bool stage_holds_head() const noexcept {
        return !(stage.last >= 0 && stage.last < cfg.layers);
    }
    /// The pipeline chooses one draft count and applies it to every stage of the flight.
    [[nodiscard]] std::uint32_t select_dflash_draft_window(std::span<const std::uint32_t> lanes);
    /// DSpark on a pipeline: the stage with the head holds the drafter and proposes each round's drafts before the
    /// round's first stage launches (prepare_pipeline_drafts); the first stage takes them through its draft import.
    /// False for every other target and for a whole-model program.
    [[nodiscard]] bool pipeline_drafts_on_head() const noexcept;
    [[nodiscard]] void* pipeline_draft_import_buffer() const noexcept { return dspark_draft_import.data; }
    /// On the drafter stage: append the lanes' pending context and propose `window` drafts for the round the driver
    /// is about to launch (its lanes, budgets and draft window); returns the verify ids and positions as the first
    /// stage's draft import takes them (kDSparkDraftImportStride layout). Valid until the next call.
    [[nodiscard]] std::span<const std::byte> prepare_pipeline_drafts(std::span<const std::uint32_t> lanes,
                                                                     std::span<const runtime::RoundBudget> budgets,
                                                                     std::uint32_t window);

    void set_dflash_draft_window(std::uint32_t drafts) { pipeline_dflash_window = drafts; }
    /// Maximum columns per lane; pipeline storage remains sized for the configured ceiling.
    [[nodiscard]] std::uint32_t speculative_round_width() const noexcept {
        return speculative_backend != SpeculativeBackend::None ? draft_window + 1U : 1U;
    }
    /// How many decode lanes the executor has in flight this round, across every group of a
    /// pipeline: the MTP round verifies drafts only while that is within
    /// `speculative_max_lanes`, and runs its narrow round otherwise. A program that is never
    /// told sees its own batch.
    void set_round_width_hint(std::uint32_t lanes) noexcept { round_width_hint_ = lanes; }
    void set_dflash_queue_pressure(std::uint32_t waiting, std::uint32_t prefilling) noexcept {
        dflash_waiting_hint_    = waiting;
        dflash_prefilling_hint_ = prefilling;
    }
    /// Adaptive MTP draft budget by active batch width: keeps full draft_window up to
    /// speculative_max_lanes, tapers smoothly (<=2 at +1..+2 lanes, <=1 at +3..+4 lanes),
    /// and drops to narrow (0 drafts) beyond speculative_max_lanes + 4.
    [[nodiscard]] std::uint32_t adaptive_mtp_draft_cap(std::size_t lanes) const noexcept {
        static const bool adaptive = [] {
            const char* raw = std::getenv("LUMENFOLD_MTP_ADAPTIVE");
            return raw == nullptr || std::strcmp(raw, "0") != 0;
        }();
        const std::uint32_t width =
            std::max<std::uint32_t>(round_width_hint_, static_cast<std::uint32_t>(lanes));
        if (speculative_max_lanes == kSpeculateAtAnyWidth || width <= speculative_max_lanes) {
            return draft_window;
        }
        if (!adaptive) { return 0U; }
        if (width <= speculative_max_lanes + 2U) { return std::min<std::uint32_t>(draft_window, 2U); }
        if (width <= speculative_max_lanes + 4U) { return std::min<std::uint32_t>(draft_window, 1U); }
        return 0U;
    }
    [[nodiscard]] bool narrow_round_for(std::size_t lanes) const noexcept {
        // LUMENFOLD_MTP_FORCE_NARROW=1: every MTP round narrow, whatever the width -- the
        // diagnostic that isolates the narrow round from the switch into it.
        static const bool force_narrow = std::getenv("LUMENFOLD_MTP_FORCE_NARROW") != nullptr;
        if (force_narrow) { return true; }
        if (speculative_max_lanes == kSpeculateAtAnyWidth) { return false; }
        return adaptive_mtp_draft_cap(lanes) == 0U;
    }
    /// The decision of the round this program last consumed, one `SpeculativeOutcome` per
    /// row in the round's lane order, for the pipeline driver to hand to the stages without
    /// the head. Valid until the next consume.
    [[nodiscard]] std::span<const std::byte> speculative_outcome() const noexcept {
        return std::span<const std::byte>(outcome_export_.data(), outcome_export_.size());
    }
    /// A stage without the head: takes the head stage's decision for these lanes, whose
    /// rounds it ran headless and left pending with nothing produced. After this the lanes
    /// resolve exactly as they do on the head stage.
    void adopt_speculative_outcome(std::span<const std::uint32_t> lanes,
                                   std::span<const std::byte> outcome);
    /// The lane's draft state (`LaneDraftState`) after its prefill completed, and its
    /// adoption on a stage whose own prefill proposed nothing.
    [[nodiscard]] std::span<const std::byte> lane_draft_state(std::uint32_t lane) const;
    void adopt_lane_draft_state(std::uint32_t lane, std::span<const std::byte> state);
    void adopt_pipeline_prefill_features(std::uint32_t lane, std::span<const std::byte> packet,
                                          std::uint32_t tokens, std::int32_t mixed_base = -1);
    void adopt_pipeline_decode_features(std::span<const std::uint32_t> lanes,
                                         std::span<const std::byte> packet);

    void configure_stage(const SequencePlanImpl& plan);
    /// Pipeline stages without the head record a placeholder token per round; the driver
    /// replaces each lane's last ledger entry with the token the last stage sampled.
    void replace_pending_tokens(std::span<const std::uint32_t> lanes, std::span<const TokenId> tokens);
    /// Pipeline driver access to the decode round's two halves, whichever round the backend
    /// runs: the ordinary round, or the MTP verify round.
    [[nodiscard]] runtime::RoundHandle launch_decode_round(std::span<const std::uint32_t> lanes,
                                                           std::span<const runtime::RoundBudget> budgets) {
        if (speculative_backend == SpeculativeBackend::Mtp) { return launch_mtp_round(lanes, budgets); }
        if (speculative_backend == SpeculativeBackend::DFlash) {
            return launch_dflash_round(lanes, budgets);
        }
        return launch_ordinary_round(lanes, budgets);
    }
    [[nodiscard]] runtime::BatchedGeneratedRound consume_decode_round(runtime::RoundHandle handle) {
        if (speculative_backend == SpeculativeBackend::Mtp) { return consume_mtp_round(handle); }
        if (speculative_backend == SpeculativeBackend::DFlash) { return consume_dflash_round(handle); }
        return consume_ordinary_round(handle);
    }
    [[nodiscard]] runtime::RoundHandle launch_mixed_round(std::span<const std::uint32_t> prefill_lanes,
                                                          std::span<const std::uint32_t> lanes,
                                                          std::span<const runtime::RoundBudget> budgets,
                                                          schedule::TargetVerifyFrameView* verify = nullptr);
    [[nodiscard]] runtime::MixedRoundResult consume_mixed_round(runtime::RoundHandle handle);
    const std::uint32_t capacity;
    const std::uint32_t kv_capacity;
    const std::uint32_t max_concurrency;
    const std::uint32_t batch_capacity;
    const std::uint32_t prefill_chunk;
    const std::uint32_t draft_window;
    std::optional<AdaptiveDFlash> adaptive_dflash;
    std::uint32_t active_dflash_window = 0;
    std::optional<std::uint32_t> pipeline_dflash_window;
    std::optional<GdnReplayRecords> dflash_record_storage;
    std::chrono::steady_clock::time_point dflash_measurement_started{};
    bool dflash_measurement_mixed = false;
    bool dflash_measurement_cold  = false;
    std::uint32_t dflash_waiting_hint_    = 0;
    std::uint32_t dflash_prefilling_hint_ = 0;
    const std::uint32_t speculative_max_lanes;
    const SpeculativeBackend speculative_backend;
    const DType kv_dtype;
    const std::int32_t kv_quant_group;
    std::uint64_t checkpoint_clock = 0;
    std::vector<std::uint64_t> checkpoint_last_use;
    std::vector<std::uint64_t> checkpoint_revisions;
    // Shape of the most recent mixed round, kept for the corruption
    // attribution line: which band the graph was captured for, the batch's
    // maximum frontier, and each row's own frontier.
    struct LastMixedRound {
        std::uint32_t maximum_frontier = 0;
        std::int32_t band              = -1;
        bool graph_hit                 = false;
        std::array<std::uint32_t, kMaximumBatchColumns> row_frontiers{};
    };
    LastMixedRound last_mixed_round{};
    const ProposalHead proposal_head;
    const bool vision_enabled;
    /// Elastic KV does not reserve the vision workspace at startup. An image request holds
    /// `media_live_bytes_` of free pages for the encode.
    bool elastic_vision_budget_ = false;
    std::size_t media_live_bytes_ = 0;
    const bool use_cuda_graph;
    const std::size_t kv_payload_bytes;
    const std::size_t graph_allowance_bytes;
    std::size_t graph_observed_bytes           = 0;
    std::size_t graph_unattributed_delta_bytes = 0;
    const WorkspacePlan workspace_plan;

    DeviceArena persistent;
    std::unique_ptr<ElasticPrefixPool> workspace_prefix_pool_;
    DeviceArena workspace_storage;
    WorkspaceArena work;
    std::unique_ptr<family::DecoderState> decoder;
    std::unique_ptr<ElasticSlotPool> gdn_pending_pool_;
    std::unique_ptr<ElasticSlotPool> gdn_replay_pool_;
    std::unique_ptr<ElasticSlotPool> dflash_slot_pool_;
    std::unique_ptr<ElasticSlotPool> sampling_pool_;
    std::unique_ptr<ElasticPrefixPool> slot_prefix_pool_;
    std::unique_ptr<ElasticPrefixPool> round_prefix_pool_;
    std::vector<std::vector<std::uint32_t>> slot_prefix_lane_granules_;
    std::vector<std::uint32_t> slot_prefix_granule_refs_;
    std::vector<std::uint8_t> slot_prefix_lane_held_;
    family::RoundStateLayout round_state_layout_;
    std::optional<TensorRegion> speculative_token_bitmask_region_;
    bool speculative_token_bitmask_in_prefix_ = false;
    std::uint32_t last_replay_rows_           = 0;
    std::vector<ElasticPrefixRange> last_round_prefix_ranges_;
    std::size_t slot_headroom_bytes_          = 0;
    mutable std::uint64_t elastic_release_epoch_        = 0;
    mutable std::uint64_t last_admission_reclaim_epoch_ = std::numeric_limits<std::uint64_t>::max();
    std::optional<GdnReplayRecords> replay_records;
    /// Each lane's deferred GDN fold (replay_records->defers_fold()): the transitions its last
    /// round accepted and its next verify applies, as the device's pending_columns holds them
    /// once `deferred_fold_counts_dirty` is flushed. Zero for a lane with nothing pending.
    std::vector<std::int32_t> deferred_fold_columns;
    bool deferred_fold_counts_dirty = false;
    std::optional<DFlashPersistentState> dflash;
    family::RoundState io;
    Tensor prefill_hidden;
    Tensor sampling_config;
    Tensor token_counts;
    Tensor logit_bias;
    Tensor token_bitmask;
    std::unique_ptr<family::detail::SpeculativeConstraintRound> speculative_constraints;
    // One stable readout workspace per program, reused by every field/branch.
    DeviceArena candidate_readout_storage{256 * (sizeof(TokenId) + sizeof(float))};
    std::array<float, 256> candidate_readout_host{};
    Tensor tail_hidden_store;
    Tensor rewrite_checkpoint_hidden_store;

    std::vector<SequenceState> sequences;
    std::vector<RequestControl> requests;
    // Host snapshots retain complete continuation state without reserving another active
    // lane or increasing the GPU KV pool. Each pipeline stage has a bounded local cache.
    static constexpr std::size_t kArchivedPrefixBytes = 512ULL << 20;
    family::detail::RadixPrefixCache<ArchivedSequence> archived_prefixes{kArchivedPrefixBytes};
    /// Page-locked storage for `archived_prefixes`, made at the first archive; null if the host
    /// refused it (`archive_arena_refused`), and images then use the heap.
    std::shared_ptr<family::detail::PinnedArchiveArena> archive_arena;
    bool archive_arena_refused = false;
    // The host tier (--prefix-cache-host-gb, family/impl/runtime/host_tier_impl.h). Set at
    // startup, everything above still indexes snapshots, but their bytes live in the process's
    // host pool, a retained lane taken back under pressure goes there instead of being dropped,
    // finished conversations are copied there in the background, and every copy runs on a
    // stream of its own. Off (no flag), the archive behaves as it always has.
    struct HostTier;
    std::unique_ptr<HostTier> host_tier_state;
    bool host_tier = false;
    family::detail::VisionOutputCache vision_output_cache;
    void configure_host_tier(const std::optional<std::size_t>& budget, std::uint64_t weights_identity,
                             const std::optional<std::size_t>& disk_budget = std::nullopt,
                             const std::string& disk_dir = {});
    /// Round boundary: completes finished copies, unindexes what the pool dropped, and copies
    /// finished conversations or shared prefixes to the host while the copy stream is free.
    void background_offload() noexcept;
    [[nodiscard]] bool has_pending_background_offload() const noexcept;
    /// Copies a retained lane's conversation to the host tier; false when it did not fit.
    bool snapshot_lane(std::uint32_t lane, int reason, bool skip_disk = false, bool control_force = false);
    bool snapshot_shared_prefix(const std::shared_ptr<SharedPrefix>& entry);
    bool snapshot_sequence_to_host(
        const SequenceState& seq_state, std::span<const std::int32_t> text_ids,
        std::span<const std::int32_t> backend_ids, std::span<const KvWindowSlot> window_slots,
        std::span<const Tensor> state_now, bool state_has_draft, bool state_has_hidden,
        bool has_checkpoint, std::uint32_t checkpoint_frontier,
        std::span<const KvWindowSlot> ckpt_window_slots, std::span<const Tensor> state_saved,
        std::uint32_t copy_lane, int reason, kvkeys::BoundaryKind boundary_kind,
        std::uint64_t shared_hash, std::shared_ptr<const SharedPrefix> shared_pin = {},
        bool skip_disk = false, bool control_force = false);
    [[nodiscard]] bool lane_has_current_snapshot(std::uint32_t lane) const noexcept;
    [[nodiscard]] bool has_host_snapshot(const ArchivedSequence& image) noexcept;
    void restore_host_snapshot(SequenceState& sequence, const RequestPlanImpl& plan);
    /// The compute stream waits for a copy still reading or writing this lane's pages or state.
    void fence_lane_copies(std::uint32_t lane) noexcept;
    void finish_lane_host_copies(std::uint32_t lane) noexcept;
    void poll_host_copies() noexcept;
    void flush_pending_disk_erases() noexcept;
    void drain_host_losses();
    [[nodiscard]] bool wait_for_host_room(std::chrono::steady_clock::time_point deadline) noexcept;
    [[nodiscard]] std::shared_ptr<family::detail::HostKvPool::Lease> lease_host_snapshot(const ArchivedSequence& image);
    struct ControlSessionRecord {
        std::string session_id;
        std::int32_t priority = 0;
        std::int64_t last_active_ms = 0;
        std::shared_ptr<ArchivedSequence> pinned_archive;
        std::weak_ptr<ArchivedSequence> weak_archive;
    };
    std::unordered_map<std::string, ControlSessionRecord> control_sessions_map;
    void record_control_archive(const std::shared_ptr<ArchivedSequence>& image, bool pin_archive);
    [[nodiscard]] std::shared_ptr<ArchivedSequence> find_control_archive(const std::string& session_id) noexcept;
    void archive_sequence_impl(const SequenceState& sequence, bool control_force,
                               std::shared_ptr<ArchivedSequence>* created_out = nullptr);
    [[nodiscard]] std::uint64_t lane_vram_bytes(std::uint32_t lane) const noexcept;
    [[nodiscard]] family::ControlHostDiskTelemetry control_telemetry() noexcept;
    [[nodiscard]] std::vector<family::ControlProgramSession> control_sessions() noexcept;
    void control_bind_lane_session(std::uint32_t lane, std::string session_id,
                                   std::int32_t priority, std::int64_t last_active_ms) noexcept;
    void control_update_session_priority(const std::string& session_id,
                                         std::int32_t priority) noexcept;
    [[nodiscard]] bool control_needs_terminal_dflash_sync(std::uint32_t lane) const noexcept;
    [[nodiscard]] family::ControlProgramResult control_park_lane(std::uint32_t lane,
                                                                 const std::string& session_id,
                                                                 family::ControlTierTarget target,
                                                                 std::int32_t priority,
                                                                 std::int64_t last_active_ms);
    [[nodiscard]] family::ControlProgramResult control_park_session(const std::string& session_id,
                                                                    family::ControlTierTarget target);
    [[nodiscard]] bool control_can_thaw_vram(const std::string& session_id) noexcept;
    [[nodiscard]] family::ControlProgramResult control_thaw_session(const std::string& session_id,
                                                                    family::ControlTierTarget target);
    [[nodiscard]] family::ControlProgramResult control_evict_session(const std::string& session_id,
                                                                     family::ControlTierTarget tier);
    [[nodiscard]] family::ControlPrefixClearResult
    control_clear_prefix_cache(family::ControlTierTarget tier);
    /// Prompt tokens requests reused, by where they came from (HostKvStats).
    std::uint64_t reuse_tokens_gpu = 0, reuse_tokens_shared = 0, reuse_tokens_host = 0;
    std::uint64_t reuse_requests_gpu = 0, reuse_requests_shared = 0, reuse_requests_host = 0, reuse_requests_none = 0;
    std::uint64_t host_dropped_lanes = 0, host_archived = 0, host_refused = 0, host_superseded = 0;
    std::uint64_t legacy_restores = 0;
    std::unordered_map<const GpuPrefixKey*, std::shared_ptr<GpuPrefix>> gpu_prefixes;
    void prune_gpu_prefixes();
    void capture_gpu_prefix(SequenceState& sequence, const std::shared_ptr<const GpuPrefixKey>& key,
                             const std::shared_ptr<GpuPrefixStorage>& storage);
    void restore_gpu_prefix(SequenceState& sequence, const RequestPlanImpl& plan);

    // Shared-prefix cache (LUMENFOLD_SHARED_PREFIX_SLOTS, 0 disables): a page-aligned
    // prompt prefix seen in an earlier request is captured once, mid-prefill, and later
    // requests on any lane fork it instead of prefilling it again. Under MTP the capture also
    // takes the head's KV and the trunk's hidden at the boundary (`boundary_hidden`, the
    // chunk's last column), which a fork's bridge reads.
    std::uint32_t shared_prefix_slots = 0;
    std::uint32_t shared_prefix_page_budget = 0;
    std::unordered_map<std::uint64_t, std::shared_ptr<SharedPrefix>> shared_prefixes;
    // Page hashes earlier requests carried, in two generations so the set stays bounded.
    std::array<std::unordered_set<std::uint64_t>, 2> shared_prefix_seen;
    std::shared_ptr<GpuPrefixStorage> shared_prefix_storage;
    std::uint64_t shared_prefix_clock = 0;
    std::uint64_t shared_prefix_revision = 0;
    // The adapters' KV generation clock drop_stale_adapter_prefixes last acted on.
    std::uint64_t adapter_kv_clock_seen = 0;
    [[nodiscard]] std::shared_ptr<const std::vector<std::uint64_t>>
    shared_prefix_hashes(const PreparedPromptData& prompt, std::int32_t lora_slot) const;
    [[nodiscard]] std::shared_ptr<SharedPrefix> find_shared_prefix(const PreparedPromptData& prompt,
        const std::vector<std::uint64_t>& hashes, std::int32_t lora_slot) const;
    void plan_shared_prefix_capture(RequestControl::Prefill& staged,
                                    const std::vector<std::uint64_t>& hashes);
    void capture_shared_prefix(SequenceState& sequence, RequestControl::Prefill& staged,
                               const Tensor& boundary_hidden);
    void restore_shared_prefix(SequenceState& sequence, const RequestPlanImpl& plan);
    [[nodiscard]] std::uint32_t shared_prefix_pages() const noexcept;
    void drop_shared_prefixes() noexcept;
    [[nodiscard]] bool drop_oldest_shared_prefix() noexcept;
    [[nodiscard]] bool drop_oldest_shared_prefix_impl(bool allow_borrowed_pages) noexcept;
    [[nodiscard]] std::uint32_t shared_prefix_min_tokens() const noexcept;
    [[nodiscard]] std::optional<family::InFlightPrefillPrefix>
    prefill_prefix_state(std::uint32_t lane) const noexcept;
    [[nodiscard]] bool promote_shared_prefix_capture(std::uint32_t lane, std::uint32_t boundary_tokens,
                                                     std::uint64_t boundary_hash) noexcept;
    [[nodiscard]] std::vector<std::span<const TokenId>> non_lane_prefix_tokens();
    [[nodiscard]] std::size_t shared_prefix_count() const noexcept { return shared_prefixes.size(); }
    [[nodiscard]] static ReusePath reported_reuse(const RequestControl::Prefill& staged) noexcept {
        return staged.shared_restore ? ReusePath::SharedPrefix : staged.reuse;
    }

    DecodeGraphFlavors ordinary_graphs;
    // Round chaining (PATCHES.md #32): the chained flavor of every ordinary
    // profile, plus the device 1-scalar its in-graph increments read and the
    // host-side burst plumbing (pinned per-round egress buffers filled via
    // async D2H DMA for rounds before the tail, row-major token assembly for
    // the ragged round result).
    DecodeGraphFlavors ordinary_chained_graphs;
    void* chain_one_storage = nullptr;
    Tensor chain_one;
    static constexpr std::uint32_t kChainBurstLimit = 8;
        // Round lifecycle state (runtime/contract/round_lifecycle.h): what the
    // launch half hands the consume half. Depth is one today; overlap means
    // rotating these per in-flight round.
    struct InFlightRound {
        std::uint64_t id    = 0;
        std::uint32_t rows  = 0;
        std::uint32_t burst = 0;
        std::chrono::steady_clock::time_point start{};
        std::array<std::uint32_t, kMaximumBatchColumns> lanes{};
        /// The MTP round checks what it licensed against the budget when it consumes.
        std::array<runtime::RoundBudget, kMaximumBatchColumns> budgets{};
        /// An MTP round that verified nothing: one column per lane, tokens at stride one.
        bool narrow = false;
        bool wait_mapped_egress = false;
        std::uint64_t expected_egress_epoch = 0;
    };
    InFlightRound in_flight_{};
    std::uint32_t round_width_hint_ = 0;
    /// A narrow round licenses exactly one token per lane.
    std::array<std::int32_t, kMaximumBatchColumns> narrow_counts_{};
    /// `speculative_outcome()`: the last consumed MTP round's decisions, row-major.
    std::vector<std::byte> outcome_export_;
    /// `lane_draft_state()`: one record, rewritten per call.
    mutable std::array<std::byte, sizeof(LaneDraftState)> draft_state_export_{};
    /// A headless stage's MTP round licenses nothing itself; its result carries these.
    std::array<std::int32_t, kMaximumBatchColumns> headless_counts_{};
    std::uint64_t in_flight_counter_ = 0;
    // A mixed round between launch and consume (the pipeline driver's seam).
    struct MixedInFlight {
        bool valid          = false;
        std::uint64_t id    = 0;
        std::chrono::steady_clock::time_point start{};
        std::uint32_t rows  = 0;
        std::array<std::uint32_t, kMaximumBatchColumns> lanes{};
        std::uint32_t prefill_lane_count = 0;
        std::array<std::uint32_t, runtime::kMaximumMixedPrefills> prefill_lanes{};
        std::size_t staged_count = 0;
        bool graph_hit           = false;
        schedule::PrefillChunkResult chunk{};
        std::array<std::uint32_t, runtime::kMaximumMixedPrefills> nominals{};
        /// Per prompt, its first segment's length when it brought two (0: one segment).
        std::array<std::uint32_t, runtime::kMaximumMixedPrefills> splits{};
        /// The decode lanes verified their drafts in this round (an MTP round carrying the
        /// prompts): consume reads them through consume_mtp_round.
        bool mtp_verify = false;
    };
    MixedInFlight mixed_in_flight_{};
    std::uint64_t mixed_in_flight_counter_ = 0;

    std::array<TokenId, kMaximumBatchColumns * kChainBurstLimit> burst_tokens{};
    std::array<float, kMaximumBatchColumns * kChainBurstLimit> burst_logprobs{};
    std::array<std::int32_t, kMaximumBatchColumns> burst_counts{};
    std::uint32_t round_burst_limit = 1;
    // Prefill CUDA graphs (PATCHES.md #27); engaged in prepare_graphs when the
    // backend is plain decode and LUMENFOLD_PREFILL_GRAPH != 0.
    std::optional<PrefillGraphFamily> prefill_graphs;
    [[nodiscard]] std::uint64_t prefill_graph_refusals() const noexcept {
        return prefill_graphs ? prefill_graphs->refusals() : 0;
    }
    [[nodiscard]] std::uint64_t prefill_graph_capture_failures() const noexcept {
        return prefill_graphs ? prefill_graphs->capture_failures() : 0;
    }
    DecodeGraphFlavors mtp_graphs;
    /// The narrow round's graphs, captured only when a width limit makes them reachable.
    DecodeGraphFlavors mtp_narrow_graphs;
    std::array<DecodeGraphFlavors, 16> dflash_graphs;
    /// Whether this program runs base rounds (ops::ScopedLoraBaseRound): it carries adapters,
    /// so a round that selects none has a cheaper flavor to take. Decided once, before the
    /// graphs are captured, because it decides which graphs exist -- by the sequence plan
    /// (SequencePlanImpl::base_rounds), whose graph allowance has to hold them.
    ///
    /// Not under --batch-invariant: the two flavors are the same model through different
    /// kernels, so a base request's bits would depend on whether an adapter request shared
    /// its round -- exactly what that mode promises they do not. Not on a pipeline stage,
    /// where every stage must take the same flavor for a round and that has not been proven.
    /// And not with in-place Marlin residency opted into (LUMENFOLD_MARLIN_FP8): a base
    /// round's fused MLP would adopt a weight the adapter route then could not read.
    bool base_rounds_ = false;
    /// --vision-fp8: the MXFP8 copies of the vision tower's block projections, held for the
    /// program's life (VisionContext finds them through family::find_vision_fp8).
    std::shared_ptr<const family::VisionFp8Weights> vision_fp8_;
    /// Whether a round over these lanes is a base round: none of their requests selects an
    /// adapter. `more` is a mixed round's other half (its staged prompts beside its decoders).
    [[nodiscard]] bool base_round_for(std::span<const std::uint32_t> lanes,
                                      std::span<const std::uint32_t> more = {}) const noexcept;

    PinnedHostBuffer round_host;
    TokenId* host_tokens = nullptr;
/// The step token's log-probability, pinned beside it in `round_host`.
float* host_token_logprob = nullptr;
    std::optional<PinnedHostBuffer> ordinary_host;
    family::OrdinaryDecodeIngress* ordinary_host_ingress = nullptr;
    family::OrdinaryDecodeEgress* ordinary_host_egress   = nullptr;
    std::optional<PinnedHostBuffer> ordinary_burst_host;
    family::OrdinaryDecodeEgress* ordinary_burst_host_egress = nullptr;
    std::optional<PinnedHostBuffer> mtp_host;
    family::MtpDecodeIngress* mtp_host_ingress = nullptr;
    family::MtpDecodeEgress* mtp_host_egress   = nullptr;
    std::optional<PinnedHostBuffer> dflash_host;
    family::DFlashDecodeIngress* dflash_host_ingress = nullptr;
    family::DFlashDecodeEgress* dflash_host_egress   = nullptr;
    void* dflash_mapped_base_                        = nullptr;
    void* dflash_mapped_ingress_dev_                 = nullptr;
    void* dflash_mapped_egress_dev_                  = nullptr;
    std::uint64_t* dflash_egress_epoch_host_         = nullptr;
    std::uint64_t* dflash_egress_epoch_host_dev_     = nullptr;
    std::uint64_t* dflash_egress_dev_epoch_          = nullptr;
    std::uint64_t dflash_egress_epoch_expected_      = 0;
    bool dflash_last_mapped_egress_used_             = false;

    std::size_t workspace_logical_peak_bytes = 0;
    std::size_t workspace_mapped_high_water_ = 0;
    std::uint64_t graph_topology_use_seq_    = 0;
    std::uint32_t eager_decode_graph_batch_limit_ = 1U;
    std::uint32_t proactive_headroom_probe_counter_ = 0U;
    bool proactive_wide_trim_done_ = false;
    struct LazyGraphWarmKey {
        const DecodeGraphFamily* family = nullptr;
        std::uint32_t batch_size        = 0;
        bool operator==(const LazyGraphWarmKey&) const noexcept = default;
    };
    std::vector<LazyGraphWarmKey> lazy_warmed_batches_;

private:
    [[nodiscard]] std::size_t device_raw_free_bytes() const noexcept;
    void evict_cold_decode_graphs(const DecodeGraphTopology* preserve,
                                  std::size_t target_avail_bytes,
                                  std::uint64_t min_idle_rounds = 0) noexcept;
    void reclaim_graph_memory_under_pressure() noexcept;
    bool reclaim_wide_graphs_and_excess_pools(std::uint32_t max_keep_batch,
                                              bool evict_prefill = true) noexcept;
    void reclaim_light_headroom_for_admission() noexcept;
    [[nodiscard]] std::uint32_t count_held_slot_lanes() const noexcept;
    [[nodiscard]] std::size_t unmapped_replay_bytes_for(std::uint32_t target_rows) const noexcept;
    [[nodiscard]] std::size_t unmapped_round_prefix_bytes_for(std::uint32_t target_rows) const noexcept;
    [[nodiscard]] std::size_t required_admission_headroom_bytes(
        std::uint32_t target_rows, bool include_round_buffers = true) const noexcept;
    [[nodiscard]] bool lazy_batch_warmed(const DecodeGraphFamily& family,
                                         std::uint32_t batch_size) const noexcept;
    void mark_lazy_batch_warmed(const DecodeGraphFamily& family, std::uint32_t batch_size);
    template <class CaptureFn>
    [[nodiscard]] DecodeGraphExecutable*
    prepare_decode_graph_for_round(DecodeGraphFamily& family, DecodeGraphProfile& profile,
                                   const char* label, bool can_lazy_capture,
                                   CaptureFn&& capture_fn);
    [[nodiscard]] DecodeGraphExecutable* install_decode_graph(DecodeGraphFamily& family,
                                                              DecodeGraphProfile& profile,
                                                              const char* label);
    [[nodiscard]] bool has_any_elastic_slot_pool() const noexcept;
    [[nodiscard]] bool try_acquire_slot_resources(std::uint32_t slot);
    [[nodiscard]] bool try_acquire_slot_prefix_lane(std::uint32_t lane);
    void release_slot_prefix_lane(std::uint32_t lane) noexcept;
    void release_lane_slot_resources(std::uint32_t slot) noexcept;
    void flush_lane_slot_releases();
    [[nodiscard]] bool acquire_lane_state_with_reclaim(std::uint32_t slot);
    void ensure_lane_state(std::uint32_t lane);
    [[nodiscard]] std::vector<ElasticPrefixRange> round_prefix_ranges_for(
        std::uint32_t ordinary_batch, std::uint32_t mtp_batch, std::uint32_t dflash_batch,
        std::uint32_t dflash_width, std::uint32_t spec_bitmask_batch,
        std::uint32_t spec_bitmask_width) const;
    [[nodiscard]] bool ensure_round_prefix_ranges(
        std::uint32_t ordinary_batch, std::uint32_t mtp_batch, std::uint32_t dflash_batch,
        std::uint32_t dflash_width, std::uint32_t spec_bitmask_batch,
        std::uint32_t spec_bitmask_width, bool shrink_excess = false);
    [[nodiscard]] bool ensure_replay_rows(std::uint32_t rows, bool shrink_excess = false);
    [[nodiscard]] bool release_empty_unretained_lane_slots() noexcept;
    void release_transient_elastic_pools_if_idle(bool release_empty_lanes = false) noexcept;
    [[nodiscard]] bool evict_oldest_retained_lane() noexcept;
    void release_prefill_scratch_if_idle() noexcept;
    void clear_lane(SequenceState& sequence, RequestControl& request,
                    bool keep_warm_slot = false) noexcept;
    void release_ended_sequence(SequenceState& sequence) noexcept;
    void finish_terminal_sequence(SequenceState& sequence, RequestControl& request);
    void ordered_reset(SequenceState& sequence);
    [[nodiscard]] RequestPlan plan_request_for_sequence(std::uint32_t lane,
        const SequenceState& sequence, const PreparedPromptData& prompt,
        const RequestBasePlan& base, bool archived = false);
    [[nodiscard]] std::vector<Tensor> prefix_state_tensors(const SequenceState& sequence,
                                                          bool checkpoint, bool draft = true,
                                                          bool hidden = true) const;
    void archive_sequence(const SequenceState& sequence);
    void restore_archived_sequence(SequenceState& sequence, const RequestPlanImpl& plan);
    [[nodiscard]] bool snapshot_active_lane_for_host_spill(std::uint32_t lane);
    [[nodiscard]] bool restore_active_host_spill(std::uint32_t lane);
    void drop_active_host_spill(std::uint32_t lane) noexcept;
    [[nodiscard]] bool has_active_host_spill(std::uint32_t lane) const noexcept;
    void prepare_graphs();
    void bind_dflash_window(std::uint32_t drafts);
    [[nodiscard]] ops::SamplingConfig staged_sampling(RequestControl& request,
                                                      const SequenceState& sequence) const;
    void update_constraint(const SequenceState& sequence, RequestControl& request) const;
    void install_sampling(SequenceState& sequence, RequestControl& request,
                          const ops::SamplingConfig& config);
    void set_device_i32(Tensor& tensor, std::int32_t value);
    void copy_tail(SequenceState& sequence, const Tensor& source);
    void copy_round_token();
    void resolve_non_speculative_pending(SequenceState& sequence, RequestControl& request,
                                         std::uint32_t accepted_tokens, bool terminal);
    /// One step of a staged prompt: its next chunk, or with `bridge_only` just a reused
    /// prefix's MTP bridge (the chunk is left to a later step).
    [[nodiscard]] runtime::PrefillStepResult advance_prefill(SequenceState& sequence,
                                                             RequestControl& request,
                                                             bool bridge_only = false);
    void enqueue_dflash_context_append(std::span<const std::uint32_t> lanes,
                                       std::span<const std::uint32_t> starts,
                                       std::span<const std::uint32_t> counts);
    void validate_licensed_tokens(std::span<const TokenId> tokens) const;
    void ensure_workspace_bytes(std::size_t bytes);
    void mark_workspace_usage(std::size_t phase_bytes);
    [[nodiscard]] runtime::RoundHandle
    launch_ordinary_round(std::span<const std::uint32_t> lanes,
                          std::span<const runtime::RoundBudget> budgets);
    [[nodiscard]] runtime::BatchedGeneratedRound
    consume_ordinary_round(runtime::RoundHandle handle);
    [[nodiscard]] static constexpr std::uint32_t maximum_rounds_in_flight() noexcept {
        return 1;
    }
    [[nodiscard]] runtime::BatchedGeneratedRound
    decode_ordinary_batch(std::span<const std::uint32_t> lanes,
                          std::span<const runtime::RoundBudget> budgets);
    [[nodiscard]] runtime::BatchedGeneratedRound
    decode_mtp_batch(std::span<const std::uint32_t> lanes,
                     std::span<const runtime::RoundBudget> budgets);
    /// The MTP round's two halves (the ordinary round's seam, for the pipeline): launch
    /// stages the ingress and enqueues the round without synchronising; consume waits, reads
    /// the egress into each lane's `SpeculativeOutcome` and records the pending candidate.
    /// A stage without the head runs the verify forward only and leaves the lanes pending
    /// with nothing produced, for `adopt_speculative_outcome`.
    /// With `prefill_lanes`, the staged prompts' chunks ride the verify forward as a mixed
    /// round does (launch_mixed_round routes there), so the lanes keep verifying drafts.
    [[nodiscard]] runtime::RoundHandle
    launch_mtp_round(std::span<const std::uint32_t> lanes,
                     std::span<const runtime::RoundBudget> budgets,
                     std::span<const std::uint32_t> prefill_lanes = {});
    [[nodiscard]] runtime::BatchedGeneratedRound consume_mtp_round(runtime::RoundHandle handle);
    [[nodiscard]] runtime::BatchedGeneratedRound
    decode_dflash_batch(std::span<const std::uint32_t> lanes,
                        std::span<const runtime::RoundBudget> budgets);
    [[nodiscard]] runtime::RoundHandle
    launch_dflash_round(std::span<const std::uint32_t> lanes,
                         std::span<const runtime::RoundBudget> budgets,
                         std::span<const std::uint32_t> prefill_lanes = {});
    /// The decode-readiness check of row `row` of a DFlash round (launch_dflash_round and the DSpark pipeline
    /// proposal share it): a valid, unique lane, active with budget, KV bound, frontier below capacity, ledgers aligned.
    void check_dflash_row(std::span<const std::uint32_t> lanes, std::size_t row,
                          const runtime::RoundBudget& budget, const char* what) const;
    [[nodiscard]] runtime::BatchedGeneratedRound consume_dflash_round(runtime::RoundHandle handle);
    void reserve_sequence_kv(SequenceState& sequence, std::uint32_t text_pages,
                             std::uint32_t backend_pages);
    void resize_sequence_kv_entitlement(SequenceState& sequence, std::uint32_t text_pages,
                                        std::uint32_t backend_pages);
    void bind_sequence_kv(SequenceState& sequence);
    void unbind_sequence_kv(SequenceState& sequence) noexcept;
    void materialize_sequence_kv(SequenceState& sequence, std::uint32_t main_tokens,
                                 std::uint32_t backend_tokens = 0);
    // Maps the pages a graph chunk starting at `cursor` will write: its whole
    // 128-rounded bucket, pad columns included, which admission (mapped to the
    // prompt only) does not cover. A window past capacity is left unmapped --
    // the graph layer refuses such a chunk and the eager body writes only the
    // real tokens, which admission already mapped.
    void materialize_graph_chunk_window(SequenceState& sequence, std::uint32_t cursor,
                                        std::uint32_t nominal);
    void trim_sequence_kv(SequenceState& sequence, std::uint32_t main_tokens,
                          std::uint32_t backend_tokens = 0);
    // Window-bounded KV pages (prefix_cache_impl.h). All of them do
    // nothing unless the text pool has a window class, which only a model with windowed layers has.
    [[nodiscard]] bool window_paging() const noexcept;
    /// Frontiers whose window the sequence must keep: its rewrite checkpoint, and the one its
    /// running prefill will capture.
    [[nodiscard]] std::vector<std::uint32_t> window_pins(const SequenceState& sequence) const;
    /// Before a forward (from materialize_sequence_kv): release what fell behind the window, map
    /// the forward's pages. A lane not running a request (admission, restores) maps none ahead.
    void prepare_window_kv(SequenceState& sequence, std::uint32_t main_tokens);
    /// After a prefill chunk's tokens are committed: keep only the window behind them (+ pins).
    void settle_window_kv(SequenceState& sequence);
    /// May a plan resume `sequence` at `base` as far as its windowed layers go? A resident lane
    /// asks its pages; a saved state (`archived`: archive, host tier, shared prefix) holds the
    /// window behind its frontier and behind its rewrite checkpoint only.
    [[nodiscard]] bool window_reusable(const SequenceState& sequence, std::uint32_t base,
                                       bool archived) const noexcept;
    /// M3-C: at a round boundary, compact an elastic window class (bitwise page moves); lanes
    /// whose pages a host-tier copy may still read stay put. noexcept: a failure only skips it.
    void compact_window_kv() noexcept;
    void release_sequence_growth_entitlement(SequenceState& sequence) noexcept;
    [[nodiscard]] family::PagedKVCache* backend_kv_cache() noexcept;
    [[nodiscard]] const family::PagedKVCache* backend_kv_cache() const noexcept;
    [[nodiscard]] std::uint32_t backend_kv_valid(const SequenceState& sequence) const noexcept;
    [[nodiscard]] family::PagedKVCacheView text_kv_view(const SequenceState& sequence) const;
    [[nodiscard]] family::PagedKVCacheView mtp_kv_view(const SequenceState& sequence) const;
    [[nodiscard]] family::detail::LaneFileSpillState& lane_spill(std::uint32_t lane);
    void release_spilled_lane_pages(std::uint32_t lane) noexcept;
    /// Weights fingerprint captured for file-spill keys even when the host tier is off.
    std::uint64_t spill_weights_identity_ = 0;
    std::vector<family::detail::LaneFileSpillState> lane_file_spills;
};

/// The host tier of one program (configure_host_tier).
struct ProgramImplCore::HostTier {
    std::shared_ptr<family::detail::HostKvPool> pool;
    family::detail::HostKvPool::OwnerId owner = 0;
    std::size_t budget = 0;
    /// Every archive and restore copy runs here, ordered after the compute stream's work by an
    /// event, so a copy never holds up the lanes that are decoding.
    cudaStream_t copy_stream = nullptr;
    /// What makes this program's KV bytes its own (kvkeys::namespace_root).
    std::vector<std::uint8_t> model;
    /// Bumped by every invalidation; names an adapter whose content digest is unknown.
    std::uint64_t epoch = 0;
    std::size_t block_bytes = 0;
    /// Byte offset of each plane's 16 pages inside a chunk block.
    std::vector<std::size_t> text_offset, backend_offset;
    static constexpr int kCopyBackground  = 0;
    static constexpr int kCopySpill       = 1;
    static constexpr int kCopyTakeover    = 2;
    static constexpr int kCopyRestore     = 3;
    static constexpr int kCopyControlHost = 4;
    struct SharedCopyPin {
        std::shared_ptr<const SharedPrefix> entry;
        SharedCopyPin() noexcept = default;
        explicit SharedCopyPin(std::shared_ptr<const SharedPrefix> p) noexcept
            : entry(std::move(p)) {
            if (entry) { entry->async_copy_pins.fetch_add(1U, std::memory_order_relaxed); }
        }
        SharedCopyPin(const SharedCopyPin& other) noexcept : entry(other.entry) {
            if (entry) { entry->async_copy_pins.fetch_add(1U, std::memory_order_relaxed); }
        }
        SharedCopyPin(SharedCopyPin&& other) noexcept = default;
        SharedCopyPin& operator=(const SharedCopyPin& other) noexcept {
            if (this != &other) {
                reset();
                entry = other.entry;
                if (entry) { entry->async_copy_pins.fetch_add(1U, std::memory_order_relaxed); }
            }
            return *this;
        }
        SharedCopyPin& operator=(SharedCopyPin&& other) noexcept {
            if (this != &other) {
                reset();
                entry = std::move(other.entry);
            }
            return *this;
        }
        ~SharedCopyPin() { reset(); }
        void reset() noexcept {
            if (entry) {
                entry->async_copy_pins.fetch_sub(1U, std::memory_order_release);
                entry.reset();
            }
        }
    };
    struct Copy {
        cudaEvent_t start = nullptr, done = nullptr;
        int reason        = 0;
        std::uint32_t lane = 0;
        std::vector<family::detail::HostKvPool::ObjectId> created;
        std::shared_ptr<family::detail::HostKvPool::Lease> lease;
        std::uint64_t bytes = 0;
        std::weak_ptr<const ArchivedSequence> archived;
        SharedCopyPin shared_pin;
        bool skip_disk = false;
    };
    struct DiskPut {
        kvtier::Ticket ticket = 0;
        std::shared_ptr<family::detail::HostKvPool::Lease> lease;
        std::vector<std::unique_ptr<std::byte[]>> staging;
        std::vector<kvtier::Key> keys;
    };
    struct DiskStageJob {
        std::weak_ptr<const ArchivedSequence> archived;
        std::shared_ptr<family::detail::HostKvPool::Lease> lease;
        std::vector<kvtier::Key> keys;
    };
    std::shared_ptr<family::detail::FileKvStore> disk_store;
    std::deque<DiskPut> disk_puts;
    std::mutex disk_stage_mutex;
    std::condition_variable disk_stage_cv;
    bool disk_stage_stop = false;
    bool disk_stage_busy = false;
    std::deque<DiskStageJob> disk_stage_queue;
    std::vector<kvtier::Key> disk_stage_active_keys;
    std::deque<DiskPut> disk_stage_done;
    std::thread disk_stage_thread;
    std::mutex disk_mutex;
    std::vector<kvtier::Key> disk_evicted;
    std::vector<kvtier::Key> pending_disk_erases;
    std::vector<kvtier::Key> in_flight_disk_reads;
    std::deque<Copy> copies;
    /// Per lane: the last copy that reads or writes its pages or state, null once it has run.
    std::vector<cudaEvent_t> lane_copy;
    /// Per lane: the snapshot of its retained conversation as it is now, if one was taken.
    std::vector<std::weak_ptr<const ArchivedSequence>> lane_snapshot;
    /// Per lane: the snapshot its sequence continues (restored from, or taken of it on the GPU
    /// before this turn); its next snapshot supersedes that one.
    std::vector<std::weak_ptr<const ArchivedSequence>> lane_parent;
    /// Per lane: when its sequence last started a request (background copies go oldest first).
    std::vector<std::uint64_t> lane_started;
    std::uint64_t clock = 0;
    std::vector<cudaEvent_t> spare_events;
    std::uint64_t spills = 0, spills_free = 0, offloads = 0, restores = 0, restored_tokens = 0;
    std::uint64_t disk_spills = 0, disk_restores = 0;
    std::uint64_t offload_bytes = 0, restore_bytes = 0;
    LatencyHistogram offload_ms, restore_ms;
    struct ActiveSpill;
    std::vector<std::unique_ptr<ActiveSpill>> active_spills;
    std::uint64_t spill_seq = 0;
    [[nodiscard]] cudaEvent_t event();
    void recycle(cudaEvent_t event) noexcept;
    ~HostTier();
};

} // namespace sinfer::family::detail::SINFER_FAMILY_RUNTIME_NS

namespace sinfer::family::detail {

template <>
class ProgramImpl<SINFER_FAMILY_VARIANT> final : public SINFER_FAMILY_RUNTIME_NS::ProgramImplCore {
public:
    using SINFER_FAMILY_RUNTIME_NS::ProgramImplCore::ProgramImplCore;
};

} // namespace sinfer::family::detail
