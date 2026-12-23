#pragma once

// A KV plane region whose physical memory follows demand.
//
// The pool's planes are reserved as one virtual span and backed granule by
// granule through CUDA VMM (cuMemAddressReserve + cuMemCreate/cuMemMap), the
// same primitive sleep mode uses for whole arenas. A granule is the run of
// pages whose bytes, in every plane, fill a whole mapping quantum; it is
// mapped when the first of its pages is taken and eligible to go back once
// the last is returned. Addresses never move, so tensors, block tables and
// captured graphs keep pointing where they always did; a kernel only ever
// reaches a page a published block table names, and those are mapped.
//
// Two policies keep the driver calls off the round loop. A reserve of the
// lowest unmapped granules is mapped ahead on a worker thread, because the
// pool hands out low page ids first; and a granule that empties is unmapped
// on that thread only after an event recorded on the engine's stream has
// passed, so nothing in flight can still touch it. The executor thread maps
// synchronously only when demand outruns the reserve.

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace sinfer {

struct ElasticKvPlane {
    std::size_t offset     = 0; ///< byte offset of the plane within the region
    std::size_t page_bytes = 0; ///< bytes one page occupies in this plane (its page stride)
};

/// Describes one contiguous CUDA VMM allocation span covering `[first_g, first_g + count)` granules.
struct ElasticVmmSpan {
    std::uint32_t first_g = 0;
    std::uint32_t count   = 0;
    std::uint64_t handle  = 0; ///< primary-plane CUmemGenericAllocationHandle while mapped
};

/// Returns true when coalesced multi-granule VMM batch mapping is enabled
/// (`LUMENFOLD_VMM_BATCH_MAP`, default ON; `"0"` falls back to single-granule maps).
[[nodiscard]] bool vmm_batch_map_enabled() noexcept;

/// Triggers non-blocking background VMM prefetch across eligible elastic regions on
/// `device` for an incoming request with `prompt_tokens`. Leaves zero-floor/idle pools reclaimable.
void prefetch_elastic_regions_async(int device, std::size_t prompt_tokens) noexcept;

struct ElasticKvRegionSpec {
    int device                 = 0;
    cudaStream_t fence_stream  = nullptr; ///< the stream whose completion retires a granule
    std::size_t bytes          = 0;       ///< virtual span covering every plane
    std::uint32_t page_count   = 0;
    std::uint32_t granule_pages = 0; ///< pages per mapping granule, every plane's span a quantum multiple
    std::uint32_t reserve_granules = 4; ///< mapped-but-free granules kept ahead of demand; trimming starts at twice this
    /// Emptied granules retained warm for reuse without pre-mapping ahead of demand (0 uses
    /// reserve_granules + 1 when reserve_granules > 0, else 0). Bounded by the region's granule
    /// limit and device headroom, and dropped immediately under device pressure or release_reserve.
    std::uint32_t warm_granules    = 0;
    /// Pages that may be physically mapped at once (0 = all unless `zero_floor` is true).
    /// Its bytes are committed to the process-wide elastic budget at construction: a later engine
    /// on the same device sees this region's unmapped remainder as spoken for, so co-resident
    /// pools that could not all fill at once are refused at startup, as arena pools are, not mid-round.
    std::uint32_t cap_pages        = 0;
    /// True allows `cap_pages == 0` to represent a literal 0 MiB physical guarantee (demand-only).
    bool zero_floor                = false;
    /// Overcommit: `cap_pages` is a guaranteed floor rather than a ceiling. Entitlements past
    /// it are admitted through `try_entitle`, a device-wide gate over every region's
    /// outstanding (entitled or guaranteed, not yet mapped) bytes against the memory actually
    /// free, so co-resident pools share the device's idle KV instead of each holding its own.
    bool overcommit                = false;
    /// Bytes the gate never entitles into: CUDA graphs are captured lazily per bucket and a
    /// capture that cannot instantiate is fatal, and workspaces grow with the widest round.
    std::size_t headroom_bytes     = 0;
    /// Tests: what the gate reads as free device bytes (default cudaMemGetInfo).
    std::size_t (*free_bytes_probe)() = nullptr;
    /// Optional token grouping regions owned by the same engine instance. Sibling overcommitting
    /// pools (`overcommit == true`, e.g., active lane state/checkpoints) ignore same-engine
    /// non-overcommit pools' unmapped reservations when checking headroom, while other engines and
    /// whole-device accounting (`elastic_kv_unmapped_commitment`) still see every region.
    const void* engine_scope          = nullptr;
    std::vector<ElasticKvPlane> planes;
};

/// Bytes every elastic region on `device` could still map that are spoken for — its guaranteed
/// cap or its entitlement, whichever is larger, less what it has mapped: what a new engine must
/// leave free. Zero when no region is registered there.
[[nodiscard]] std::size_t elastic_kv_unmapped_commitment(int device) noexcept;

/// Bytes every elastic region on `device` has mapped, in this process (all its engines).
[[nodiscard]] std::size_t elastic_kv_mapped_bytes(int device) noexcept;

/// True while a region on `device` was recently refused an entitlement by the gate: regions
/// there give up their reserve and executors give up retained lanes until it clears.
[[nodiscard]] bool elastic_kv_device_pressure(int device) noexcept;

class ElasticKvRegion {
public:
    explicit ElasticKvRegion(ElasticKvRegionSpec spec);
    ~ElasticKvRegion();

    ElasticKvRegion(const ElasticKvRegion&)            = delete;
    ElasticKvRegion& operator=(const ElasticKvRegion&) = delete;

    [[nodiscard]] void* base() const noexcept;
    [[nodiscard]] std::size_t bytes() const noexcept;
    [[nodiscard]] std::uint32_t granule_count() const noexcept;
    [[nodiscard]] std::uint32_t granule_pages() const noexcept;
    /// Physical bytes one granule costs across every plane.
    [[nodiscard]] std::size_t granule_bytes() const noexcept;
    /// Optional sibling-engine scope token used to skip same-engine non-overcommit pools.
    [[nodiscard]] const void* engine_scope() const noexcept;

    /// The page is now in use: its granule is mapped before this returns.
    void acquire_page(std::int32_t page);
    /// Ensures every granule covering `[first_g, first_g + count)` is mapped, coalescing
    /// contiguous unmapped runs into bounded batch VMM allocations.
    void map_granules_batch(std::uint32_t first_g, std::uint32_t count);
    /// Batch-acquires pages, coalescing unmapped granules before bumping refcounts.
    void acquire_pages(std::span<const std::int32_t> pages);
    /// Acquires one reference on each granule in `[first_g, first_g + count)`.
    void acquire_granule_range(std::uint32_t first_g, std::uint32_t count);
    /// Acquires one reference on each distinct granule id in `granules`.
    void acquire_granules(std::span<const std::uint32_t> granules);
    /// The page is free again. A granule with no pages left is unmapped on the worker once
    /// the fence stream has drained, unless it is inside the reserve.
    void release_page(std::int32_t page) noexcept;
    /// Batch-releases pages; unmaps a multi-granule span only once all of its granules are free.
    void release_pages(std::span<const std::int32_t> pages) noexcept;
    /// Releases one reference on each granule in `[first_g, first_g + count)`.
    void release_granule_range(std::uint32_t first_g, std::uint32_t count) noexcept;
    /// Releases one reference on each distinct granule id in `granules`.
    void release_granules(std::span<const std::uint32_t> granules) noexcept;
    /// Non-blocking submission-time VMM prefetch onto the worker thread without bumping refcounts.
    void prefetch_range_async(std::uint32_t first_g, std::uint32_t count) noexcept;
    void prefetch_granules_async(std::span<const std::uint32_t> granules) noexcept;
    /// Returns the currently mapped VMM spans (primary-plane handles).
    [[nodiscard]] std::vector<ElasticVmmSpan> mapped_spans() const;

    [[nodiscard]] std::size_t mapped_bytes() const noexcept;
    [[nodiscard]] std::uint32_t mapped_granules() const noexcept;
    /// Granules the region may hold mapped at once: its committed cap (under overcommit, the
    /// larger entitlement the gate granted), rounded up to whole granules. The reserve stays
    /// within it, demand at the limit trades a free granule for the one it needs, and the pool
    /// chooses pages so that the granules holding pages fit inside it.
    [[nodiscard]] std::uint32_t granule_limit() const noexcept;
    /// Bytes of this region's limit that another region maps on its behalf: an elastic window
    /// class (M3-C) books its holders' window pages in this pool's page ledger, but maps them in
    /// its own region, so automatic sizing planned them once, inside this region's cap. The
    /// granule limit leaves them out, so the two regions together stay inside the plan. Before
    /// this, both could fill at once: on 2026-11-23 an Inkling-2-Mini engine mapped the main pool towards its
    /// cap while eight lanes held window pages, left 4 MiB free and aborted
    /// (out-of-memory diagnosis, finding F1). When the new limit is below what
    /// is mapped, the free granules go back at the next round boundary (flush_reserve_release; the
    /// pipelined executor flushes at its idle boundaries, kv_round_boundary).
    void set_foreign_bytes(std::size_t bytes) noexcept;
    /// The region that maps the foreign bytes. Whatever it maps past its own limit is left out
    /// of this region's limit too, so the two stay inside the plan while its emptied or
    /// partly used granules wait to go back. Both regions must outlive each other's use: the
    /// pool that owns them both sets this once.
    void set_foreign_region(const ElasticKvRegion& other) noexcept;
    /// Mapped past the granule limit (its entitlement fell, e.g. a window class whose holders left):
    /// the free granules go back at the next round boundary. A worker unmap otherwise keeps up to
    /// the trim threshold of emptied granules, past the entitlement the plan counted.
    void release_above_limit() noexcept;
    /// Which granules are mapped right now (one entry per granule, nonzero when mapped). A
    /// snapshot: the worker may map or unmap a free granule a moment later.
    [[nodiscard]] std::vector<std::uint8_t> mapped_granule_mask() const;

    /// Sleep mode: back up every granule holding pages, unmap everything. Returns bytes released.
    std::size_t sleep();
    /// Map the granules that held pages, restore them, and let the reserve refill. Returns bytes mapped.
    std::size_t wake();

    /// Overcommit gate: may the pool's entitlement become `pages`? Within the guaranteed cap
    /// always; beyond it when every region's outstanding bytes plus this growth still fit the
    /// device's free memory. Records the entitlement when it says yes; a no flags pressure on
    /// the device and asks the other regions there to release their reserves.
    [[nodiscard]] bool try_entitle(std::uint32_t pages) noexcept;
    /// Side-effect-free probe of whether `try_entitle(pages)` currently fits within device headroom.
    [[nodiscard]] bool can_entitle(std::uint32_t pages) const noexcept;
    /// Records the pool's entitlement without gating (decreases, and the per-round resync).
    void set_entitled_pages(std::uint32_t pages) noexcept;
    /// Another region on the device is short: give back every free granule, reserve included.
    /// Any thread may ask; the engine's own thread performs it at its next round boundary
    /// through `flush_reserve_release`, since only that thread may fence the engine's stream.
    void release_reserve() noexcept;
    void flush_reserve_release() noexcept;

    /// Blocks until the worker has no pending map or unmap work (tests, teardown, and graph
    /// preparation, which measures memory around it).
    void wait_idle();

private:
    friend class ElasticPrefixPool;
    void shrink_partial_spans() noexcept;

    struct Impl;
    std::shared_ptr<Impl> impl_;
};

struct ElasticSlotPoolSpec {
    int device                        = 0;
    cudaStream_t fence_stream         = nullptr;
    std::uint32_t slot_count          = 0;
    std::size_t slot_bytes            = 0;
    std::uint32_t floor_slots         = 0;
    bool zero_floor                   = false;
    bool overcommit                   = false;
    std::size_t headroom_bytes        = 0;
    std::size_t (*free_bytes_probe)() = nullptr;
    const void* engine_scope          = nullptr;
};

/// Slot-major VMM pool over `ElasticKvRegion` with guaranteed floor slots and dynamic overcommit.
class ElasticSlotPool {
public:
    explicit ElasticSlotPool(const ElasticSlotPoolSpec& spec);

    [[nodiscard]] void* base() const noexcept;
    [[nodiscard]] std::size_t bytes() const noexcept;
    [[nodiscard]] std::size_t slot_bytes() const noexcept { return slot_bytes_; }
    [[nodiscard]] std::uint32_t slot_count() const noexcept { return slot_count_; }
    [[nodiscard]] std::uint32_t floor_slots() const noexcept { return floor_slots_; }
    [[nodiscard]] bool overcommit() const noexcept { return overcommit_; }
    [[nodiscard]] std::size_t reservation_bytes() const noexcept {
        return slot_bytes_ * static_cast<std::size_t>(floor_slots_);
    }
    [[nodiscard]] std::size_t mapped_bytes() const noexcept;
    [[nodiscard]] std::size_t peak_bytes() const noexcept;
    [[nodiscard]] bool has_slot(std::uint32_t slot) const noexcept;
    [[nodiscard]] bool can_acquire(std::uint32_t slot) const noexcept;
    [[nodiscard]] bool try_acquire(std::uint32_t slot);
    void release(std::uint32_t slot) noexcept;
    void flush_releases();

private:
    std::uint32_t slot_count_  = 0;
    std::size_t slot_bytes_    = 0;
    std::uint32_t floor_slots_ = 0;
    bool overcommit_           = false;
    std::unique_ptr<ElasticKvRegion> region_;
    std::vector<std::uint8_t> acquired_;
    std::uint32_t acquired_count_ = 0;
    std::size_t peak_bytes_       = 0;
};

struct ElasticPrefixPoolSpec {
    int device                        = 0;
    cudaStream_t fence_stream         = nullptr;
    std::size_t bytes                 = 0;
    std::size_t granule_bytes         = std::size_t{2} << 20;
    std::size_t headroom_bytes        = 0;
    std::size_t (*free_bytes_probe)() = nullptr;
    const void* engine_scope          = nullptr;
};

struct ElasticPrefixRange {
    std::size_t byte_offset = 0;
    std::size_t byte_len    = 0;
};

/// Granule-mapped zero-floor overcommit VMM pool for contiguous tensors whose active prefix grows
/// with batch width or active lanes while keeping fixed virtual addresses for CUDA Graphs.
class ElasticPrefixPool {
public:
    using Span = ElasticVmmSpan;

    explicit ElasticPrefixPool(const ElasticPrefixPoolSpec& spec);

    [[nodiscard]] void* base() const noexcept;
    [[nodiscard]] std::size_t bytes() const noexcept;
    [[nodiscard]] std::size_t granule_bytes() const noexcept { return granule_bytes_; }
    [[nodiscard]] std::uint32_t granule_count() const noexcept { return granules_; }
    [[nodiscard]] std::size_t mapped_bytes() const noexcept;
    [[nodiscard]] std::size_t peak_bytes() const noexcept;
    [[nodiscard]] bool can_ensure_range(std::size_t byte_offset,
                                        std::size_t byte_len) const noexcept;
    [[nodiscard]] bool try_ensure_range(std::size_t byte_offset, std::size_t byte_len);
    [[nodiscard]] bool can_ensure_granules(std::span<const std::uint32_t> granules) const noexcept;
    [[nodiscard]] bool try_ensure_granules(std::span<const std::uint32_t> granules);
    void release_granules(std::span<const std::uint32_t> granules) noexcept;
    [[nodiscard]] bool try_ensure_ranges(std::span<const ElasticPrefixRange> ranges);
    void shrink_to_ranges(std::span<const ElasticPrefixRange> keep_ranges) noexcept;
    void release_range_above(std::size_t byte_offset, std::size_t span_bytes,
                             std::size_t keep_bytes) noexcept;
    void release_range(std::size_t byte_offset, std::size_t byte_len) noexcept;
    void release_all() noexcept;
    void flush_releases();
    /// Non-blocking submission-time prefetch for byte range `[byte_offset, byte_offset + byte_len)`.
    void prefetch_range_async(std::size_t byte_offset, std::size_t byte_len) noexcept;
    /// Non-blocking submission-time prefetch for specific granule indices.
    void prefetch_granules_async(std::span<const std::uint32_t> granules) noexcept;
    [[nodiscard]] const std::vector<Span>& spans() const noexcept { return spans_; }

private:
    void sync_spans() noexcept;

    std::size_t total_bytes_   = 0;
    std::size_t granule_bytes_ = 0;
    std::uint32_t granules_    = 0;
    std::unique_ptr<ElasticKvRegion> region_;
    std::vector<std::uint8_t> active_;
    std::vector<Span> spans_;
    std::uint32_t active_count_ = 0;
    std::size_t peak_bytes_     = 0;
};

} // namespace sinfer
