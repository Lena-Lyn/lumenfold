#include "core/elastic_kv_region.h"

#include "core/device.h"
#include "core/device_footprint.h"
#include "core/device_memory_error.h"
#include "core/engine_context.h"
#include "core/sleep.h"
#include "core/unified_memory.h"

#include <cuda.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace sinfer {
namespace {

void driver_check(CUresult result, const char* what) {
    if (result == CUDA_SUCCESS) { return; }
    const char* text = nullptr;
    cuGetErrorString(result, &text);
    throw std::runtime_error(std::string(what) + " failed: " +
                             (text != nullptr ? text : "unknown CUDA driver error"));
}

CUmemAllocationProp allocation_prop(int device) {
    CUmemAllocationProp prop = {};
    prop.type                = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type       = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id         = device;
    return prop;
}

// The process-wide commitment ledger: each region's guaranteed cap, its entitlement and what
// it has mapped, all in bytes. Outstanding is what it may still map that is spoken for.
struct Commitment {
    int device               = 0;
    std::size_t cap          = 0;
    std::size_t entitled     = 0;
    std::size_t mapped       = 0;
    ElasticKvRegion* region  = nullptr;
    bool overcommit          = false;
    const void* engine_scope = nullptr;

    [[nodiscard]] std::size_t outstanding() const noexcept {
        const std::size_t spoken_for = std::max(cap, entitled);
        return spoken_for > mapped ? spoken_for - mapped : 0;
    }
};
std::mutex& ledger_mutex() {
    static std::mutex instance;
    return instance;
}
std::map<const void*, Commitment>& ledger() {
    static std::map<const void*, Commitment> instance;
    return instance;
}
// Pressure: the last time the gate refused a region on each device.
using PressureClock = std::chrono::steady_clock;
constexpr auto kPressureHold = std::chrono::seconds(2);
std::map<int, PressureClock::time_point>& pressure_marks() {
    static std::map<int, PressureClock::time_point> instance;
    return instance;
}
// Caller holds the ledger mutex.
std::size_t outstanding_on(int device, const void* except,
                           const void* exclude_sibling_non_overcommit_scope = nullptr) noexcept {
    std::size_t bytes = 0;
    for (const auto& [key, entry] : ledger()) {
        if (entry.device != device || key == except) { continue; }
        if (exclude_sibling_non_overcommit_scope != nullptr && !entry.overcommit &&
            entry.engine_scope == exclude_sibling_non_overcommit_scope) {
            continue;
        }
        bytes += entry.outstanding();
    }
    return bytes;
}
// Free memory as this process may use it: under --gpu-memory-limit-mib, its remaining budget.
std::size_t region_device_free_bytes(int device) noexcept { return device_budget_free_bytes(device); }

} // namespace

std::size_t elastic_kv_unmapped_commitment(int device) noexcept {
    const std::lock_guard<std::mutex> lock(ledger_mutex());
    return outstanding_on(device, nullptr);
}

std::size_t elastic_kv_mapped_bytes(int device) noexcept {
    const std::lock_guard<std::mutex> lock(ledger_mutex());
    std::size_t bytes = 0;
    for (const auto& [key, entry] : ledger()) {
        if (entry.device == device) { bytes += entry.mapped; }
    }
    return bytes;
}

bool elastic_kv_device_pressure(int device) noexcept {
    const std::lock_guard<std::mutex> lock(ledger_mutex());
    const auto it = pressure_marks().find(device);
    return it != pressure_marks().end() && PressureClock::now() - it->second < kPressureHold;
}

struct ElasticKvRegion::Impl {
    struct Granule {
        bool mapped              = false;
        std::uint32_t used_pages = 0;
        std::uint64_t generation = 0; ///< bumped on every acquire; a stale unmap job skips
        std::vector<CUmemGenericAllocationHandle> handles; ///< one per plane while mapped
        std::vector<void*> backup;                         ///< pinned host, one per plane, while asleep
    };
    struct Job {
        enum class Kind { Trim, Unmap } kind = Kind::Trim;
        std::uint32_t granule                = 0;
        std::uint64_t generation             = 0;
        cudaEvent_t fence                    = nullptr;
        bool forced                          = false; ///< a release: past the reserve threshold
    };

    ElasticKvRegionSpec spec;
    CUdeviceptr va            = 0;
    std::size_t granule_bytes = 0;
    std::uint32_t granules    = 0;
    std::vector<Granule> state;
    std::size_t mapped = 0; ///< bytes currently mapped
    bool asleep        = false;

    mutable std::mutex mutex;
    std::condition_variable cv;
    std::deque<Job> jobs;
    bool stopping = false;
    bool busy     = false;
    bool release_requested = false; ///< another region on the device is short
    std::thread worker;
    /// Bytes of the limit another region maps instead (set_foreign_bytes).
    std::atomic<std::size_t> foreign_bytes{0};
    /// The region that maps those bytes (set_foreign_region): its ledger key, or null.
    std::atomic<const void*> foreign_region{nullptr};

    // ---- device mapping (caller holds mutex) ----

    /// Fault injection for tests (LUMENFOLD_FAULT_KV_OOM=N): the N-th on-demand map in
    /// this process fails once as if the device were out of memory. Not for production use.
    static bool fault_injected_oom() {
        static const long target = [] {
            const char* raw = std::getenv("LUMENFOLD_FAULT_KV_OOM");
            return raw == nullptr ? 0L : std::strtol(raw, nullptr, 10);
        }();
        static std::atomic<long> maps{0};
        const bool inject = target > 0 && maps.fetch_add(1) + 1 == target;
        if (inject) {
            std::fprintf(stderr, "elastic kv: injected out-of-memory (LUMENFOLD_FAULT_KV_OOM=%ld)\n", target);
        }
        return inject;
    }

    /// Give back up to `at_most` mapped granules no page uses (the reserve, and granules waiting
    /// for their unmap job), highest first: the pool hands out low page ids first, so those are
    /// the ones demand reaches last. The engine's stream is drained first, so nothing still in
    /// flight can touch them; inside a capture that is impossible, and nothing is released.
    /// Returns the granules released. Executor thread only, with the mutex held.
    std::uint32_t reclaim_free_granules(std::uint32_t at_most = ~std::uint32_t{0}) {
        // A null fence stream is the legacy stream, which release_page fences on.
        cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(spec.fence_stream, &capturing) != cudaSuccess ||
            capturing != cudaStreamCaptureStatusNone) {
            (void)cudaGetLastError();
            return 0;
        }
        if (cudaStreamSynchronize(spec.fence_stream) != cudaSuccess) { return 0; }
        std::uint32_t released = 0;
        for (std::uint32_t g = granules; g-- > 0 && released < at_most;) {
            if (state[g].mapped && state[g].used_pages == 0) {
                unmap_granule(g);
                ++released;
            }
        }
        return released;
    }

    std::uint32_t mapped_granule_count() const noexcept {
        std::uint32_t count = 0;
        for (const Granule& granule : state) { count += granule.mapped ? 1U : 0U; }
        return count;
    }

    /// Granules the region may hold mapped at once: its committed cap, or under overcommit the
    /// larger entitlement the device gate granted. Automatic KV sizing plans the device around
    /// that many bytes and leaves the rest to the engine's other allocations, so the reserve and
    /// the emptied granules kept for reuse have to fit inside it too. Mapping past it is what
    /// filled the device in the 2026-09-24 fuzz run: 951 pages in use, 1,072 mapped, a cap of
    /// 1,010, and the next map failed.
    std::uint32_t mapped_granule_limit() const noexcept {
        std::size_t bytes = 0;
        std::size_t overshoot = 0;
        {
            const std::lock_guard<std::mutex> ledger_lock(ledger_mutex());
            const auto it = ledger().find(this);
            if (it == ledger().end()) { return granules; }
            bytes = std::max(it->second.cap, it->second.entitled);
            // The foreign region mapped past its own limit (its holders left and their granules
            // still hold other pages, or wait for the next round boundary's release): those bytes
            // are not free yet either. Without this the limit rose by the whole charge as soon as
            // the holders left, while the other region still held the memory.
            if (const void* other = foreign_region.load(std::memory_order_relaxed); other != nullptr) {
                const auto at = ledger().find(other);
                if (at != ledger().end()) {
                    const std::size_t other_limit = std::max(at->second.cap, at->second.entitled);
                    overshoot = at->second.mapped > other_limit ? at->second.mapped - other_limit : 0;
                }
            }
        }
        // What another region maps out of this one's plan (an elastic window class's charged
        // pages) is not this region's to map.
        const std::size_t foreign = foreign_bytes.load(std::memory_order_relaxed) + overshoot;
        bytes = bytes > foreign ? bytes - foreign : 0;
        if (granule_bytes == 0) { return granules; }
        return static_cast<std::uint32_t>(
            std::min<std::size_t>(granules, (bytes + granule_bytes - 1) / granule_bytes));
    }

    std::size_t device_free_bytes() const noexcept {
        return spec.free_bytes_probe != nullptr ? spec.free_bytes_probe()
                                                : region_device_free_bytes(spec.device);
    }

    /// Before an on-demand map at the limit: trade a granule no page uses for the one demand
    /// needs. With none to trade -- every mapped granule holds a page, and the pool's lowest free
    /// page lies in an unmapped one -- the map goes past the plan only while the device keeps
    /// the headroom free; otherwise it is refused as out of memory, which the executor recovers
    /// from, instead of taking memory a workspace or a graph capture was promised.
    void make_room_for_demand() {
        const std::uint32_t limit = mapped_granule_limit();
        const std::uint32_t count = mapped_granule_count();
        if (count < limit) { return; }
        if (reclaim_free_granules(count - limit + 1) != 0 && mapped_granule_count() < limit) {
            return;
        }
        const std::size_t free_bytes = device_free_bytes();
        if (free_bytes >= spec.headroom_bytes + granule_bytes) { return; }
        throw DeviceOutOfMemory(
            "elastic kv: the KV cache is at its planned size (" + std::to_string(count) +
            " granules mapped, " + std::to_string((count * granule_bytes) >> 20) +
            " MiB), every mapped granule holds pages, and mapping another would leave less than " +
            std::to_string(spec.headroom_bytes >> 20) + " MiB free on the device (" +
            std::to_string(free_bytes >> 20) + " MiB free)");
    }

    /// Map granule `g` on every plane. `on_demand` is the executor's own call for pages it is
    /// handing out: when the device is out of memory it first reclaims the free granules and
    /// tries once more, and a failure that remains is a `DeviceOutOfMemory` the executor can
    /// recover from. The worker's reserve refill never reclaims (it would only trade one free
    /// granule for another).
    void map_granule(std::uint32_t g, bool on_demand = false) {
        Granule& granule = state[g];
        if (granule.mapped) { return; }
        if (on_demand) { make_room_for_demand(); }
        const CUmemAllocationProp prop = allocation_prop(spec.device);
        CUmemAccessDesc access         = {};
        access.location                = prop.location;
        access.flags                   = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        granule.handles.assign(spec.planes.size(), {});
        for (std::size_t p = 0; p < spec.planes.size(); ++p) {
            const std::size_t span = spec.planes[p].page_bytes * spec.granule_pages;
            const CUdeviceptr at   = va + spec.planes[p].offset + span * g;
            CUmemGenericAllocationHandle handle{};
            const bool injected = on_demand && p == 0 && fault_injected_oom();
            // An injected failure stands for a card that stays full: no reclaim, no retry.
            CUresult created = injected ? CUDA_ERROR_OUT_OF_MEMORY : cuMemCreate(&handle, span, &prop, 0);
            if (created == CUDA_ERROR_OUT_OF_MEMORY && on_demand && !injected) {
                const std::uint32_t released = reclaim_free_granules();
                if (released != 0) {
                    std::fprintf(stderr,
                                 "elastic kv: out of device memory mapping granule %u; released "
                                 "%u free granules (%zu MiB) and retrying\n",
                                 g, released, (released * granule_bytes) >> 20);
                    created = cuMemCreate(&handle, span, &prop, 0);
                }
            }
            if (created != CUDA_SUCCESS) {
                for (std::size_t q = 0; q < p; ++q) { unmap_plane(g, q); }
                granule.handles.clear();
                if (created == CUDA_ERROR_OUT_OF_MEMORY) {
                    std::size_t free_bytes = 0, total_bytes = 0;
                    (void)device_mem_get_info(&free_bytes, &total_bytes);
                    throw DeviceOutOfMemory("cuMemCreate failed: out of memory mapping " +
                                            std::to_string(span >> 20) + " MiB of KV cache (" +
                                            std::to_string(free_bytes >> 20) +
                                            " MiB free on the device)");
                }
                driver_check(created, "cuMemCreate");
            }
            CUresult mapped_result = cuMemMap(at, span, 0, handle, 0);
            if (mapped_result == CUDA_SUCCESS) {
                mapped_result = cuMemSetAccess(at, span, &access, 1);
                if (mapped_result != CUDA_SUCCESS) { (void)cuMemUnmap(at, span); }
            }
            if (mapped_result != CUDA_SUCCESS) {
                (void)cuMemRelease(handle);
                for (std::size_t q = 0; q < p; ++q) { unmap_plane(g, q); }
                granule.handles.clear();
                if (mapped_result == CUDA_ERROR_OUT_OF_MEMORY) {
                    throw DeviceOutOfMemory("cuMemMap failed: out of memory mapping KV cache");
                }
                driver_check(mapped_result, "cuMemMap");
            }
            granule.handles[p] = handle;
        }
        granule.mapped = true;
        mapped += granule_bytes;
        const std::lock_guard<std::mutex> ledger_lock(ledger_mutex());
        ledger()[this].mapped = mapped;
    }

    void unmap_plane(std::uint32_t g, std::size_t p) {
        const std::size_t span = spec.planes[p].page_bytes * spec.granule_pages;
        const CUdeviceptr at   = va + spec.planes[p].offset + span * g;
        (void)cuMemUnmap(at, span);
        (void)cuMemRelease(state[g].handles[p]);
    }

    void unmap_granule(std::uint32_t g) {
        Granule& granule = state[g];
        if (!granule.mapped) { return; }
        for (std::size_t p = 0; p < spec.planes.size(); ++p) { unmap_plane(g, p); }
        granule.handles.clear();
        granule.mapped = false;
        mapped -= granule_bytes;
        const std::lock_guard<std::mutex> ledger_lock(ledger_mutex());
        ledger()[this].mapped = mapped;
    }

    // Trim only well above the reserve/warm pool: a granule freed by one request and needed by the
    // next must not go through an unmap and a map (96 driver calls on the 27B) in between.
    std::uint32_t trim_threshold() const noexcept {
        if (elastic_kv_device_pressure(spec.device)) { return 0; } // the device is short: no reserve
        const std::uint32_t base = spec.reserve_granules == 0 ? 0U : spec.reserve_granules + 1U;
        if (spec.warm_granules <= base) { return base; }
        // Keep freed granules warm only while ample headroom remains for lazy captures and workspaces.
        if (device_free_bytes() < spec.headroom_bytes + 2 * granule_bytes) { return base; }
        return spec.warm_granules;
    }

    std::uint32_t mapped_free_count() const noexcept {
        std::uint32_t count = 0;
        for (const Granule& granule : state) {
            if (granule.mapped && granule.used_pages == 0) { ++count; }
        }
        return count;
    }

    // ---- worker ----

    void run() {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            cv.wait(lock, [&] { return stopping || !jobs.empty(); });
            if (stopping) { return; }
            Job job = jobs.front();
            jobs.pop_front();
            busy = true;
            if (job.kind == Job::Kind::Trim) {
                // Map the lowest unmapped granules until the reserve is met. The pool hands out
                // low page ids first, so these are the granules demand reaches next.
                if (!asleep && !elastic_kv_device_pressure(spec.device)) {
                    // Never past the limit: a reserve granule is still device memory.
                    const std::uint32_t limit = mapped_granule_limit();
                    for (std::uint32_t g = 0; g < granules &&
                                              mapped_free_count() < spec.reserve_granules &&
                                              mapped_granule_count() < limit;
                         ++g) {
                        if (!state[g].mapped) {
                            // The reserve only saves the round loop a driver call. It never maps
                            // into the headroom the device keeps free for lazily captured graphs,
                            // workspaces and stream-ordered allocations -- the same line an
                            // on-demand map at the limit respects (make_room_for_demand). Without
                            // it, after an on-demand reclaim this loop mapped the device down to
                            // 4 MiB and the next cudaMallocAsync aborted the engine (2026-11-23).
                            if (device_free_bytes() < spec.headroom_bytes + granule_bytes) { break; }
                            try {
                                map_granule(g);
                            } catch (const std::exception& error) {
                                // Out of VRAM ahead of demand is not an error yet; the executor
                                // maps on demand and reports the failure where it matters.
                                std::fprintf(stderr, "elastic kv: reserve map skipped: %s\n",
                                             error.what());
                                break;
                            }
                        }
                    }
                }
            } else {
                // The fence was recorded when the granule emptied; wait for it off the lock so a
                // busy stream never stalls an acquire, then re-check under the lock.
                lock.unlock();
                if (job.fence != nullptr) {
                    (void)cudaEventSynchronize(job.fence);
                    (void)cudaEventDestroy(job.fence);
                }
                lock.lock();
                Granule& granule = state[job.granule];
                if (!asleep && granule.mapped && granule.used_pages == 0 &&
                    granule.generation == job.generation &&
                    (job.forced || mapped_granule_count() > mapped_granule_limit() ||
                     mapped_free_count() > trim_threshold())) {
                    unmap_granule(job.granule);
                }
            }
            busy = false;
            cv.notify_all();
        }
    }

    void post(Job job) {
        jobs.push_back(job);
        cv.notify_all();
    }
};

ElasticKvRegion::ElasticKvRegion(ElasticKvRegionSpec spec) : impl_(std::make_unique<Impl>()) {
    Impl& impl = *impl_;
    impl.spec  = std::move(spec);
    if (impl.spec.bytes == 0 || impl.spec.page_count == 0 || impl.spec.granule_pages == 0 ||
        impl.spec.planes.empty()) {
        throw std::invalid_argument("elastic kv region: empty specification");
    }
    CUDA_CHECK(cudaSetDevice(impl.spec.device));
    CUDA_CHECK(cudaFree(nullptr)); // the driver API needs an initialized context
    const CUmemAllocationProp prop = allocation_prop(impl.spec.device);
    std::size_t granularity        = 0;
    driver_check(
        cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM),
        "cuMemGetAllocationGranularity");
    impl.granules = (impl.spec.page_count + impl.spec.granule_pages - 1) / impl.spec.granule_pages;
    for (const ElasticKvPlane& plane : impl.spec.planes) {
        const std::size_t span = plane.page_bytes * impl.spec.granule_pages;
        if (plane.page_bytes == 0 || plane.offset % granularity != 0 || span % granularity != 0 ||
            plane.offset + span * impl.granules > impl.spec.bytes) {
            throw std::invalid_argument(
                "elastic kv region: a plane is not aligned to the mapping granularity (" +
                std::to_string(granularity) + " bytes) or overruns the span");
        }
        impl.granule_bytes += span;
    }
    if (impl.spec.bytes % granularity != 0) {
        throw std::invalid_argument("elastic kv region: span is not a granularity multiple");
    }
    {
        // Commit the cap against what is free once every other region's unmapped remainder is
        // set aside. The same refusal an arena pool gets at cudaMalloc time, without paying it.
        const std::uint32_t cap_pages =
            impl.spec.zero_floor
                ? 0U
                : (impl.spec.cap_pages != 0 ? impl.spec.cap_pages : impl.spec.page_count);
        const std::size_t cap_granules = (cap_pages + impl.spec.granule_pages - 1) / impl.spec.granule_pages;
        const std::size_t cap_bytes    = cap_granules * impl.granule_bytes;
        const std::size_t free_bytes =
            impl.spec.free_bytes_probe != nullptr ? impl.spec.free_bytes_probe() : region_device_free_bytes(impl.spec.device);
        const std::lock_guard<std::mutex> lock(ledger_mutex());
        const std::size_t spoken_for =
            outstanding_on(impl.spec.device, impl_.get(),
                           impl.spec.overcommit ? impl.spec.engine_scope : nullptr);
        if (cap_bytes > free_bytes - std::min(spoken_for, free_bytes)) {
            throw std::runtime_error(
                "elastic kv region: a cap of " + std::to_string(cap_bytes >> 20) +
                " MiB does not fit beside " + std::to_string(spoken_for >> 20) +
                " MiB already committed to other engines with " + std::to_string(free_bytes >> 20) +
                " MiB free");
        }
        ledger()[impl_.get()] = Commitment{impl.spec.device,
                                           cap_bytes,
                                           0,
                                           0,
                                           this,
                                           impl.spec.overcommit,
                                           impl.spec.engine_scope};
    }
    driver_check(cuMemAddressReserve(&impl.va, impl.spec.bytes, granularity, 0, 0),
                 "cuMemAddressReserve");
    impl.state.assign(impl.granules, Impl::Granule{});
    impl.worker = std::thread([this] { impl_->run(); });
    {
        const std::lock_guard<std::mutex> lock(impl.mutex);
        impl.post(Impl::Job{Impl::Job::Kind::Trim});
    }
    // Sleep mode sees the region through hooks rather than as a fixed span: only the
    // granules holding pages are backed up, and the footprint is what is mapped.
    sleep_register_sparse(this, SparseRegionHooks{
                                    .owner        = ops::current_ops_owner(),
                                    .device       = impl.spec.device,
                                    .sleep_fn     = [this] { return sleep(); },
                                    .wake_fn      = [this] { return wake(); },
                                    .mapped_bytes = [this] { return mapped_bytes(); },
                                });
}

ElasticKvRegion::~ElasticKvRegion() {
    sleep_unregister_sparse(this);
    Impl& impl = *impl_;
    {
        const std::lock_guard<std::mutex> lock(ledger_mutex());
        ledger().erase(impl_.get());
    }
    {
        const std::lock_guard<std::mutex> lock(impl.mutex);
        impl.stopping = true;
        impl.cv.notify_all();
    }
    if (impl.worker.joinable()) { impl.worker.join(); }
    for (Impl::Job& job : impl.jobs) {
        if (job.fence != nullptr) { (void)cudaEventDestroy(job.fence); }
    }
    for (std::uint32_t g = 0; g < impl.granules; ++g) {
        impl.unmap_granule(g);
        for (void* backup : impl.state[g].backup) {
            if (backup != nullptr) { (void)cudaFreeHost(backup); }
        }
    }
    if (impl.va != 0) { (void)cuMemAddressFree(impl.va, impl.spec.bytes); }
}

void* ElasticKvRegion::base() const noexcept { return reinterpret_cast<void*>(impl_->va); }
std::size_t ElasticKvRegion::bytes() const noexcept { return impl_->spec.bytes; }
std::uint32_t ElasticKvRegion::granule_count() const noexcept { return impl_->granules; }
std::uint32_t ElasticKvRegion::granule_pages() const noexcept { return impl_->spec.granule_pages; }
std::size_t ElasticKvRegion::granule_bytes() const noexcept { return impl_->granule_bytes; }
const void* ElasticKvRegion::engine_scope() const noexcept { return impl_->spec.engine_scope; }

void ElasticKvRegion::acquire_page(std::int32_t page) {
    Impl& impl = *impl_;
    const ScopedDevice selected(impl.spec.device);
    if (page < 0 || static_cast<std::uint32_t>(page) >= impl.spec.page_count) {
        throw std::out_of_range("elastic kv region: page out of range");
    }
    const std::uint32_t g = static_cast<std::uint32_t>(page) / impl.spec.granule_pages;
    const std::lock_guard<std::mutex> lock(impl.mutex);
    if (impl.asleep) { throw std::logic_error("elastic kv region: acquire while asleep"); }
    Impl::Granule& granule = impl.state[g];
    ++granule.generation;
    if (!granule.mapped) { impl.map_granule(g, /*on_demand=*/true); } // demand outran the reserve
    ++granule.used_pages;
    if (granule.used_pages == 1) { impl.post(Impl::Job{Impl::Job::Kind::Trim}); } // top the reserve up
}

void ElasticKvRegion::release_page(std::int32_t page) noexcept try {
    Impl& impl = *impl_;
    const ScopedDevice selected(impl.spec.device);
    if (page < 0 || static_cast<std::uint32_t>(page) >= impl.spec.page_count) { return; }
    const std::uint32_t g = static_cast<std::uint32_t>(page) / impl.spec.granule_pages;
    const std::lock_guard<std::mutex> lock(impl.mutex);
    Impl::Granule& granule = impl.state[g];
    if (granule.used_pages == 0) { return; }
    if (--granule.used_pages != 0) { return; }
    // Empty. The fence is recorded on the engine's stream now, at the round boundary that freed
    // the page; nothing captured is in progress here, but a capture in flight would swallow the
    // record into the graph, so leave the granule mapped in that case and let a later release
    // retire it.
    cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
    if (impl.spec.fence_stream != nullptr &&
        (cudaStreamIsCapturing(impl.spec.fence_stream, &capturing) != cudaSuccess ||
         capturing != cudaStreamCaptureStatusNone)) {
        return;
    }
    cudaEvent_t fence = nullptr;
    if (cudaEventCreateWithFlags(&fence, cudaEventDisableTiming) != cudaSuccess) { return; }
    if (cudaEventRecord(fence, impl.spec.fence_stream) != cudaSuccess) {
        (void)cudaEventDestroy(fence);
        return;
    }
    impl.post(Impl::Job{Impl::Job::Kind::Unmap, g, granule.generation, fence});
} catch (...) {
    // Retirement is best effort, including when the CUDA device is unavailable.
}

std::size_t ElasticKvRegion::mapped_bytes() const noexcept {
    const std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->mapped;
}

std::uint32_t ElasticKvRegion::granule_limit() const noexcept { return impl_->mapped_granule_limit(); }

void ElasticKvRegion::set_foreign_bytes(std::size_t bytes) noexcept {
    Impl& impl = *impl_;
    const std::lock_guard<std::mutex> lock(impl.mutex);
    impl.foreign_bytes.store(bytes, std::memory_order_relaxed);
    // Mapped past the lower limit: the free granules go back at the next round boundary. Granules
    // holding pages stay; the pool's page choice packs new pages into them first.
    if (impl.mapped_granule_count() > impl.mapped_granule_limit()) { impl.release_requested = true; }
}

void ElasticKvRegion::set_foreign_region(const ElasticKvRegion& other) noexcept {
    impl_->foreign_region.store(other.impl_.get(), std::memory_order_relaxed);
}

void ElasticKvRegion::release_above_limit() noexcept {
    Impl& impl = *impl_;
    const std::lock_guard<std::mutex> lock(impl.mutex);
    if (impl.mapped_granule_count() > impl.mapped_granule_limit()) { impl.release_requested = true; }
}

std::vector<std::uint8_t> ElasticKvRegion::mapped_granule_mask() const {
    const std::lock_guard<std::mutex> lock(impl_->mutex);
    std::vector<std::uint8_t> mask(impl_->granules, 0);
    for (std::uint32_t g = 0; g < impl_->granules; ++g) { mask[g] = impl_->state[g].mapped ? 1 : 0; }
    return mask;
}

std::uint32_t ElasticKvRegion::mapped_granules() const noexcept {
    const std::lock_guard<std::mutex> lock(impl_->mutex);
    std::uint32_t count = 0;
    for (const Impl::Granule& granule : impl_->state) { count += granule.mapped ? 1U : 0U; }
    return count;
}

bool ElasticKvRegion::can_entitle(std::uint32_t pages) const noexcept {
    const Impl& impl = *impl_;
    const std::size_t granules = (static_cast<std::size_t>(pages) + impl.spec.granule_pages - 1) /
                                 impl.spec.granule_pages;
    const std::size_t bytes = granules * impl.granule_bytes;
    const std::lock_guard<std::mutex> lock(ledger_mutex());
    const auto it = ledger().find(impl_.get());
    if (it == ledger().end()) { return false; }
    const Commitment& mine = it->second;
    if (bytes <= mine.cap || bytes <= mine.entitled) { return true; }
    if (!impl.spec.overcommit) { return false; }
    const std::size_t others =
        outstanding_on(impl.spec.device, impl_.get(), impl.spec.engine_scope);
    const std::size_t growth = bytes > mine.mapped ? bytes - mine.mapped : 0;
    const std::size_t slack  = std::max(2 * impl.granule_bytes, impl.spec.headroom_bytes);
    const std::size_t free_bytes =
        impl.spec.free_bytes_probe != nullptr ? impl.spec.free_bytes_probe() : region_device_free_bytes(impl.spec.device);
    return others + growth + slack <= free_bytes;
}

bool ElasticKvRegion::try_entitle(std::uint32_t pages) noexcept {
    Impl& impl = *impl_;
    const std::size_t granules = (static_cast<std::size_t>(pages) + impl.spec.granule_pages - 1) /
                                 impl.spec.granule_pages;
    const std::size_t bytes = granules * impl.granule_bytes;
    std::vector<ElasticKvRegion*> to_release;
    {
        const std::lock_guard<std::mutex> lock(ledger_mutex());
        Commitment& mine = ledger()[impl_.get()];
        // Within the guarantee, or not growing: nothing to ask.
        if (bytes <= mine.cap || bytes <= mine.entitled) {
            mine.entitled = bytes;
            return true;
        }
        if (!impl.spec.overcommit) { return false; }
        // Beyond the guarantee: every region's outstanding bytes, this growth on top of what is
        // already mapped here, and two granules of slack for the reserve maps in flight must
        // fit what the device has free right now.
        const std::size_t others =
            outstanding_on(impl.spec.device, impl_.get(), impl.spec.engine_scope);
        const std::size_t growth = bytes > mine.mapped ? bytes - mine.mapped : 0;
        // Two granules cover the reserve maps in flight; the spec's headroom is what the
        // engine keeps for graph captures and workspace growth.
        const std::size_t slack = std::max(2 * impl.granule_bytes, impl.spec.headroom_bytes);
        const std::size_t free_bytes =
            impl.spec.free_bytes_probe != nullptr ? impl.spec.free_bytes_probe() : region_device_free_bytes(impl.spec.device);
        if (others + growth + slack <= free_bytes) {
            mine.entitled = bytes;
            return true;
        }
        pressure_marks()[impl.spec.device] = PressureClock::now();
        for (const auto& [key, entry] : ledger()) {
            if (entry.device == impl.spec.device && key != impl_.get() && entry.region != nullptr) {
                to_release.push_back(entry.region);
            }
        }
    }
    // Off the ledger lock: each region takes its own mutex to post the job.
    for (ElasticKvRegion* region : to_release) { region->release_reserve(); }
    return false;
}

void ElasticKvRegion::set_entitled_pages(std::uint32_t pages) noexcept {
    Impl& impl = *impl_;
    const std::size_t granules = (static_cast<std::size_t>(pages) + impl.spec.granule_pages - 1) /
                                 impl.spec.granule_pages;
    const std::lock_guard<std::mutex> lock(ledger_mutex());
    ledger()[impl_.get()].entitled = granules * impl.granule_bytes;
}

void ElasticKvRegion::release_reserve() noexcept {
    Impl& impl = *impl_;
    const std::lock_guard<std::mutex> lock(impl.mutex);
    impl.release_requested = true;
}

void ElasticKvRegion::flush_reserve_release() noexcept try {
    Impl& impl = *impl_;
    const ScopedDevice selected(impl.spec.device);
    const std::lock_guard<std::mutex> lock(impl.mutex);
    if (impl.asleep || impl.stopping) { return; }
    // A foreign region's overshoot lowers the limit without telling this one: past it, the free
    // granules above the limit go back, highest first (only those: the overshoot is usually
    // transient, and giving back the whole reserve would only map it again a round later).
    std::uint32_t at_most = ~std::uint32_t{0};
    if (!impl.release_requested) {
        if (impl.foreign_region.load(std::memory_order_relaxed) == nullptr) { return; }
        const std::uint32_t count = impl.mapped_granule_count();
        const std::uint32_t limit = impl.mapped_granule_limit();
        if (count <= limit) { return; }
        at_most = count - limit;
    }
    // Only the engine's own thread may fence its stream: a record from anywhere else lands
    // inside whatever that thread is capturing and invalidates the capture. Same rule as
    // release_page: while a capture is in flight, leave it for the next boundary.
    cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
    if (impl.spec.fence_stream != nullptr &&
        (cudaStreamIsCapturing(impl.spec.fence_stream, &capturing) != cudaSuccess ||
         capturing != cudaStreamCaptureStatusNone)) {
        return;
    }
    impl.release_requested = false;
    std::uint32_t posted = 0;
    for (std::uint32_t g = impl.granules; g-- > 0 && posted < at_most;) {
        Impl::Granule& granule = impl.state[g];
        if (!granule.mapped || granule.used_pages != 0) { continue; }
        cudaEvent_t fence = nullptr;
        if (impl.spec.fence_stream != nullptr) {
            if (cudaEventCreateWithFlags(&fence, cudaEventDisableTiming) != cudaSuccess) { continue; }
            if (cudaEventRecord(fence, impl.spec.fence_stream) != cudaSuccess) {
                (void)cudaEventDestroy(fence);
                continue;
            }
        }
        impl.post(Impl::Job{Impl::Job::Kind::Unmap, g, granule.generation, fence, /*forced=*/true});
        ++posted;
    }
} catch (...) {
    // Keep the region mapped if its device cannot be bound for retirement.
}

void ElasticKvRegion::wait_idle() {
    std::unique_lock<std::mutex> lock(impl_->mutex);
    impl_->cv.wait(lock, [&] { return impl_->jobs.empty() && !impl_->busy; });
}

std::size_t ElasticKvRegion::sleep() {
    wait_idle();
    Impl& impl = *impl_;
    const std::lock_guard<std::mutex> lock(impl.mutex);
    if (impl.asleep) { return 0; }
    CUDA_CHECK(cudaSetDevice(impl.spec.device));
    std::size_t released = 0;
    for (std::uint32_t g = 0; g < impl.granules; ++g) {
        Impl::Granule& granule = impl.state[g];
        if (!granule.mapped) { continue; }
        if (granule.used_pages != 0) {
            granule.backup.assign(impl.spec.planes.size(), nullptr);
            for (std::size_t p = 0; p < impl.spec.planes.size(); ++p) {
                const std::size_t span = impl.spec.planes[p].page_bytes * impl.spec.granule_pages;
                const auto at = reinterpret_cast<const void*>(impl.va + impl.spec.planes[p].offset +
                                                              span * g);
                CUDA_CHECK(cudaMallocHost(&granule.backup[p], span));
                CUDA_CHECK(cudaMemcpy(granule.backup[p], at, span, cudaMemcpyDeviceToHost));
            }
        }
        impl.unmap_granule(g);
        released += impl.granule_bytes;
    }
    impl.asleep = true;
    return released;
}

std::size_t ElasticKvRegion::wake() {
    Impl& impl = *impl_;
    std::size_t mapped = 0;
    {
        const std::lock_guard<std::mutex> lock(impl.mutex);
        if (!impl.asleep) { return 0; }
        CUDA_CHECK(cudaSetDevice(impl.spec.device));
        for (std::uint32_t g = 0; g < impl.granules; ++g) {
            Impl::Granule& granule = impl.state[g];
            if (granule.used_pages == 0) {
                // Emptied while asleep (its requests were failed or cancelled meanwhile): nothing
                // to restore, and the pinned backup is no longer anyone's.
                for (void* backup : granule.backup) {
                    if (backup != nullptr) { (void)cudaFreeHost(backup); }
                }
                granule.backup.clear();
                continue;
            }
            if (granule.backup.empty()) {
                if (!granule.mapped) { throw std::logic_error("live sleeping granule has no backup"); }
                continue; // completed by an earlier wake attempt
            }
            if (granule.backup.size() != impl.spec.planes.size()) {
                throw std::logic_error("sleep backup does not cover every cache plane");
            }
            const bool already_mapped = granule.mapped;
            impl.map_granule(g); // throws on OOM; granules already woken stay woken for a retry
            if (!already_mapped) { mapped += impl.granule_bytes; }
            for (std::size_t p = 0; p < impl.spec.planes.size(); ++p) {
                const std::size_t span = impl.spec.planes[p].page_bytes * impl.spec.granule_pages;
                const auto at = reinterpret_cast<void*>(impl.va + impl.spec.planes[p].offset + span * g);
                if (granule.backup[p] != nullptr) {
                    const auto copied = cudaMemcpy(at, granule.backup[p], span, cudaMemcpyHostToDevice);
                    if (copied != cudaSuccess) {
                        throw std::runtime_error(std::string("elastic KV restore failed: ") + cudaGetErrorString(copied));
                    }
                    (void)cudaFreeHost(granule.backup[p]);
                    granule.backup[p] = nullptr;
                }
            }
            granule.backup.clear();
        }
        impl.asleep = false;
        impl.post(Impl::Job{Impl::Job::Kind::Trim});
    }
    return mapped;
}

ElasticSlotPool::ElasticSlotPool(const ElasticSlotPoolSpec& spec)
    : slot_count_(spec.slot_count), slot_bytes_(spec.slot_bytes),
      floor_slots_(std::min(spec.floor_slots, spec.slot_count)),
      overcommit_(spec.overcommit && floor_slots_ < slot_count_), acquired_(slot_count_, 0) {
    const bool allow_zero_floor =
        (spec.zero_floor || (floor_slots_ == 0 && overcommit_)) && floor_slots_ == 0;
    if (slot_count_ == 0 || slot_bytes_ == 0 || (floor_slots_ == 0 && !allow_zero_floor) ||
        (allow_zero_floor && !overcommit_)) {
        throw std::invalid_argument("Invalid elastic slot pool specification");
    }
    region_ = std::make_unique<ElasticKvRegion>(ElasticKvRegionSpec{
        .device           = spec.device,
        .fence_stream     = spec.fence_stream,
        .bytes            = slot_bytes_ * static_cast<std::size_t>(slot_count_),
        .page_count       = slot_count_,
        .granule_pages    = 1,
        .reserve_granules = 0,
        .cap_pages        = floor_slots_,
        .zero_floor       = floor_slots_ == 0,
        .overcommit       = overcommit_,
        .headroom_bytes   = spec.headroom_bytes,
        .free_bytes_probe = spec.free_bytes_probe,
        .engine_scope     = spec.engine_scope,
        .planes           = {{.offset = 0, .page_bytes = slot_bytes_}},
    });
}

void* ElasticSlotPool::base() const noexcept { return region_ ? region_->base() : nullptr; }

std::size_t ElasticSlotPool::bytes() const noexcept { return region_ ? region_->bytes() : 0; }

std::size_t ElasticSlotPool::mapped_bytes() const noexcept {
    return region_ ? region_->mapped_bytes() : 0;
}

std::size_t ElasticSlotPool::peak_bytes() const noexcept {
    return std::max(peak_bytes_, mapped_bytes());
}

bool ElasticSlotPool::has_slot(std::uint32_t slot) const noexcept {
    return slot < acquired_.size() && acquired_[slot] != 0;
}

bool ElasticSlotPool::can_acquire(std::uint32_t slot) const noexcept {
    if (slot >= acquired_.size()) { return false; }
    if (acquired_[slot] != 0) { return true; }
    return region_->can_entitle(acquired_count_ + 1U);
}

bool ElasticSlotPool::try_acquire(std::uint32_t slot) {
    if (slot >= acquired_.size()) {
        throw std::out_of_range("Elastic slot pool index out of range");
    }
    if (acquired_[slot] != 0) { return true; }
    const std::uint32_t needed = acquired_count_ + 1U;
    if (overcommit_ && !region_->try_entitle(needed)) { return false; }
    try {
        region_->acquire_page(static_cast<std::int32_t>(slot));
        peak_bytes_ = std::max(peak_bytes_, region_->mapped_bytes());
    } catch (const DeviceOutOfMemory&) {
        region_->release_page(static_cast<std::int32_t>(slot));
        if (overcommit_) {
            region_->set_entitled_pages(acquired_count_);
            region_->release_above_limit();
        }
        return false;
    } catch (...) {
        region_->release_page(static_cast<std::int32_t>(slot));
        if (overcommit_) {
            region_->set_entitled_pages(acquired_count_);
            region_->release_above_limit();
        }
        throw;
    }
    acquired_[slot] = 1;
    ++acquired_count_;
    return true;
}

void ElasticSlotPool::release(std::uint32_t slot) noexcept {
    if (slot >= acquired_.size() || acquired_[slot] == 0) { return; }
    acquired_[slot] = 0;
    --acquired_count_;
    region_->release_page(static_cast<std::int32_t>(slot));
    if (overcommit_) {
        region_->set_entitled_pages(acquired_count_);
        region_->release_above_limit();
    }
}

void ElasticSlotPool::flush_releases() {
    if (region_) {
        region_->flush_reserve_release();
        region_->wait_idle();
    }
}

ElasticPrefixPool::ElasticPrefixPool(const ElasticPrefixPoolSpec& spec) {
    if (spec.bytes == 0 || spec.granule_bytes == 0) {
        throw std::invalid_argument("Invalid elastic prefix pool specification");
    }
    CUDA_CHECK(cudaSetDevice(spec.device));
    CUDA_CHECK(cudaFree(nullptr));
    const CUmemAllocationProp prop = allocation_prop(spec.device);
    std::size_t hw_granularity     = 0;
    driver_check(
        cuMemGetAllocationGranularity(&hw_granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM),
        "cuMemGetAllocationGranularity");
    if (hw_granularity == 0 || spec.granule_bytes < hw_granularity ||
        (spec.granule_bytes % hw_granularity) != 0) {
        throw std::invalid_argument("Elastic prefix pool granule_bytes is not hardware-aligned");
    }
    granule_bytes_             = spec.granule_bytes;
    const std::size_t granules = (spec.bytes + granule_bytes_ - 1) / granule_bytes_;
    if (granules == 0 || granules > std::numeric_limits<std::uint32_t>::max()) {
        throw std::out_of_range("Elastic prefix pool granule count exceeds uint32");
    }
    granules_    = static_cast<std::uint32_t>(granules);
    total_bytes_ = static_cast<std::size_t>(granules_) * granule_bytes_;
    active_.assign(granules_, 0);
    region_ = std::make_unique<ElasticKvRegion>(ElasticKvRegionSpec{
        .device           = spec.device,
        .fence_stream     = spec.fence_stream,
        .bytes            = total_bytes_,
        .page_count       = granules_,
        .granule_pages    = 1,
        .reserve_granules = 0,
        .warm_granules    = 0,
        .cap_pages        = 0,
        .zero_floor       = true,
        .overcommit       = true,
        .headroom_bytes   = spec.headroom_bytes,
        .free_bytes_probe = spec.free_bytes_probe,
        .engine_scope     = spec.engine_scope,
        .planes           = {{.offset = 0, .page_bytes = granule_bytes_}},
    });
}

void* ElasticPrefixPool::base() const noexcept { return region_ ? region_->base() : nullptr; }

std::size_t ElasticPrefixPool::bytes() const noexcept { return region_ ? region_->bytes() : 0; }

std::size_t ElasticPrefixPool::mapped_bytes() const noexcept {
    return region_ ? region_->mapped_bytes() : 0;
}

std::size_t ElasticPrefixPool::peak_bytes() const noexcept {
    return std::max(peak_bytes_, mapped_bytes());
}

bool ElasticPrefixPool::can_ensure_range(std::size_t byte_offset,
                                         std::size_t byte_len) const noexcept {
    if (byte_len == 0) { return true; }
    if (!region_ || byte_offset > total_bytes_ || byte_len > total_bytes_ - byte_offset) {
        return false;
    }
    const std::size_t begin_g = byte_offset / granule_bytes_;
    const std::size_t end_g   = (byte_offset + byte_len + granule_bytes_ - 1) / granule_bytes_;
    std::uint32_t to_add      = 0;
    for (std::size_t g = begin_g; g < end_g; ++g) {
        if (active_[g] == 0) { ++to_add; }
    }
    if (to_add == 0) { return true; }
    return region_->can_entitle(active_count_ + to_add);
}

bool ElasticPrefixPool::try_ensure_range(std::size_t byte_offset, std::size_t byte_len) {
    if (byte_len == 0) { return true; }
    if (!region_ || byte_offset > total_bytes_ || byte_len > total_bytes_ - byte_offset) {
        throw std::out_of_range("Elastic prefix pool range out of bounds");
    }
    const std::size_t begin_g = byte_offset / granule_bytes_;
    const std::size_t end_g   = (byte_offset + byte_len + granule_bytes_ - 1) / granule_bytes_;
    std::uint32_t to_add      = 0;
    for (std::size_t g = begin_g; g < end_g; ++g) {
        if (active_[g] == 0) { ++to_add; }
    }
    if (to_add == 0) { return true; }
    const std::uint32_t needed = active_count_ + to_add;
    if (!region_->try_entitle(needed)) { return false; }
    std::vector<std::uint32_t> newly_acquired;
    newly_acquired.reserve(to_add);
    const auto rollback = [&]() noexcept {
        for (const std::uint32_t g : newly_acquired) {
            region_->release_page(static_cast<std::int32_t>(g));
        }
        region_->set_entitled_pages(active_count_);
        region_->release_above_limit();
    };
    try {
        for (std::size_t g = begin_g; g < end_g; ++g) {
            if (active_[g] != 0) { continue; }
            region_->acquire_page(static_cast<std::int32_t>(g));
            newly_acquired.push_back(static_cast<std::uint32_t>(g));
        }
        peak_bytes_ = std::max(peak_bytes_, region_->mapped_bytes());
    } catch (const DeviceOutOfMemory&) {
        rollback();
        return false;
    } catch (...) {
        rollback();
        throw;
    }
    for (const std::uint32_t g : newly_acquired) { active_[g] = 1; }
    active_count_ = needed;
    return true;
}

bool ElasticPrefixPool::can_ensure_granules(
    std::span<const std::uint32_t> granules) const noexcept {
    if (granules.empty()) { return true; }
    if (!region_) { return false; }
    std::vector<std::uint8_t> seen(granules_, 0);
    std::uint32_t to_add = 0;
    for (const std::uint32_t g : granules) {
        if (g >= granules_) { return false; }
        if (active_[g] == 0 && seen[g] == 0) {
            seen[g] = 1;
            ++to_add;
        }
    }
    if (to_add == 0) { return true; }
    return region_->can_entitle(active_count_ + to_add);
}

bool ElasticPrefixPool::try_ensure_granules(std::span<const std::uint32_t> granules) {
    if (granules.empty()) { return true; }
    if (!region_) { throw std::logic_error("Elastic prefix pool has no backing region"); }
    std::vector<std::uint32_t> missing;
    missing.reserve(granules.size());
    std::vector<std::uint8_t> seen(granules_, 0);
    for (const std::uint32_t g : granules) {
        if (g >= granules_) { throw std::out_of_range("Elastic prefix pool granule out of bounds"); }
        if (active_[g] == 0 && seen[g] == 0) {
            seen[g] = 1;
            missing.push_back(g);
        }
    }
    if (missing.empty()) { return true; }
    const std::uint32_t needed = active_count_ + static_cast<std::uint32_t>(missing.size());
    if (!region_->try_entitle(needed)) { return false; }
    std::vector<std::uint32_t> newly_acquired;
    newly_acquired.reserve(missing.size());
    const auto rollback = [&]() noexcept {
        for (const std::uint32_t g : newly_acquired) {
            region_->release_page(static_cast<std::int32_t>(g));
        }
        region_->set_entitled_pages(active_count_);
        region_->release_above_limit();
    };
    try {
        for (const std::uint32_t g : missing) {
            region_->acquire_page(static_cast<std::int32_t>(g));
            newly_acquired.push_back(g);
        }
        peak_bytes_ = std::max(peak_bytes_, region_->mapped_bytes());
    } catch (const DeviceOutOfMemory&) {
        rollback();
        return false;
    } catch (...) {
        rollback();
        throw;
    }
    for (const std::uint32_t g : newly_acquired) { active_[g] = 1; }
    active_count_ = needed;
    return true;
}

void ElasticPrefixPool::release_granules(std::span<const std::uint32_t> granules) noexcept {
    if (!region_ || granules.empty()) { return; }
    bool any_released = false;
    for (const std::uint32_t g : granules) {
        if (g >= granules_ || active_[g] == 0) { continue; }
        active_[g] = 0;
        --active_count_;
        region_->release_page(static_cast<std::int32_t>(g));
        any_released = true;
    }
    if (any_released) {
        region_->set_entitled_pages(active_count_);
        region_->release_above_limit();
    }
}

bool ElasticPrefixPool::try_ensure_ranges(std::span<const ElasticPrefixRange> ranges) {
    if (ranges.empty()) { return true; }
    if (!region_) { throw std::logic_error("Elastic prefix pool has no backing region"); }
    std::vector<std::uint32_t> missing;
    std::vector<std::uint8_t> seen(granules_, 0);
    for (const ElasticPrefixRange& r : ranges) {
        if (r.byte_len == 0) { continue; }
        if (r.byte_offset > total_bytes_ || r.byte_len > total_bytes_ - r.byte_offset) {
            throw std::out_of_range("Elastic prefix pool range out of bounds");
        }
        const std::size_t begin_g = r.byte_offset / granule_bytes_;
        const std::size_t end_g   = (r.byte_offset + r.byte_len + granule_bytes_ - 1) / granule_bytes_;
        for (std::size_t g = begin_g; g < end_g; ++g) {
            if (active_[g] == 0 && seen[g] == 0) {
                seen[g] = 1;
                missing.push_back(static_cast<std::uint32_t>(g));
            }
        }
    }
    return try_ensure_granules(missing);
}

void ElasticPrefixPool::shrink_to_ranges(std::span<const ElasticPrefixRange> keep_ranges) noexcept {
    if (!region_ || active_count_ == 0) { return; }
    if (keep_ranges.empty()) {
        release_all();
        return;
    }
    std::vector<std::uint8_t> keep(granules_, 0);
    for (const ElasticPrefixRange& r : keep_ranges) {
        if (r.byte_len == 0 || r.byte_offset >= total_bytes_) { continue; }
        const std::size_t clamped_len = std::min(r.byte_len, total_bytes_ - r.byte_offset);
        const std::size_t begin_g     = r.byte_offset / granule_bytes_;
        const std::size_t end_g =
            (r.byte_offset + clamped_len + granule_bytes_ - 1) / granule_bytes_;
        for (std::size_t g = begin_g; g < end_g; ++g) { keep[g] = 1; }
    }
    bool any_released = false;
    for (std::uint32_t g = 0; g < granules_; ++g) {
        if (active_[g] != 0 && keep[g] == 0) {
            active_[g] = 0;
            --active_count_;
            region_->release_page(static_cast<std::int32_t>(g));
            any_released = true;
        }
    }
    if (any_released) {
        region_->set_entitled_pages(active_count_);
        region_->release_above_limit();
    }
}

void ElasticPrefixPool::release_range_above(std::size_t byte_offset, std::size_t span_bytes,
                                            std::size_t keep_bytes) noexcept {
    if (!region_ || span_bytes == 0 || byte_offset >= total_bytes_) { return; }
    const std::size_t clamped_span  = std::min(span_bytes, total_bytes_ - byte_offset);
    const std::size_t clamped_keep  = std::min(keep_bytes, clamped_span);
    const std::size_t keep_end_g    = clamped_keep == 0
                                          ? (byte_offset / granule_bytes_)
                                          : ((byte_offset + clamped_keep + granule_bytes_ - 1) /
                                             granule_bytes_);
    const std::size_t span_end_g    =
        (byte_offset + clamped_span + granule_bytes_ - 1) / granule_bytes_;
    bool any_released = false;
    for (std::size_t g = keep_end_g; g < span_end_g; ++g) {
        if (active_[g] == 0) { continue; }
        active_[g] = 0;
        --active_count_;
        region_->release_page(static_cast<std::int32_t>(g));
        any_released = true;
    }
    if (any_released) {
        region_->set_entitled_pages(active_count_);
        region_->release_above_limit();
    }
}

void ElasticPrefixPool::release_range(std::size_t byte_offset, std::size_t byte_len) noexcept {
    release_range_above(byte_offset, byte_len, 0);
}

void ElasticPrefixPool::release_all() noexcept {
    if (!region_ || active_count_ == 0) { return; }
    for (std::uint32_t g = 0; g < granules_; ++g) {
        if (active_[g] == 0) { continue; }
        active_[g] = 0;
        region_->release_page(static_cast<std::int32_t>(g));
    }
    active_count_ = 0;
    region_->set_entitled_pages(0);
    region_->release_above_limit();
}

void ElasticPrefixPool::flush_releases() {
    if (region_) {
        region_->flush_reserve_release();
        region_->wait_idle();
    }
}

} // namespace sinfer
