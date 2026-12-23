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
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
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
    int device                        = 0;
    std::size_t cap                   = 0;
    std::size_t entitled              = 0;
    std::size_t mapped                = 0;
    ElasticKvRegion* region           = nullptr;
    bool overcommit                   = false;
    bool zero_floor                   = false;
    std::uint32_t granule_pages       = 0;
    std::uint32_t reserve_granules    = 0;
    std::size_t granule_bytes         = 0;
    const void* engine_scope          = nullptr;
    std::weak_ptr<void> weak_impl;
    void (*prefetch_fn)(const std::shared_ptr<void>&, std::uint32_t) noexcept = nullptr;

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

bool vmm_batch_map_enabled() noexcept {
    static const bool enabled = [] {
        const char* raw = std::getenv("LUMENFOLD_VMM_BATCH_MAP");
        if (raw == nullptr || raw[0] == '\0') { return true; }
        const std::string_view value(raw);
        return value != "0" && value != "false" && value != "off" && value != "OFF";
    }();
    return enabled;
}

void prefetch_elastic_regions_async(int device, std::size_t prompt_tokens) noexcept try {
    if (elastic_kv_device_pressure(device)) { return; }
    struct Pending {
        std::weak_ptr<void> weak;
        void (*fn)(const std::shared_ptr<void>&, std::uint32_t) noexcept = nullptr;
        std::uint32_t target_granules                                     = 0;
    };
    std::vector<Pending> targets;
    {
        const std::lock_guard<std::mutex> lock(ledger_mutex());
        for (const auto& [key, entry] : ledger()) {
            (void)key;
            if (entry.device != device || entry.zero_floor || entry.cap == 0 ||
                entry.granule_bytes == 0 || entry.granule_pages == 0 ||
                entry.prefetch_fn == nullptr) {
                continue;
            }
            const std::uint32_t cap_granules = static_cast<std::uint32_t>(
                std::min<std::size_t>(entry.cap / entry.granule_bytes,
                                      std::numeric_limits<std::uint32_t>::max()));
            if (cap_granules == 0) { continue; }
            const std::size_t est_pages =
                std::max<std::size_t>(1U, (prompt_tokens + 63U) / 64U); // matches kPagedKVPageSize=64
            const std::size_t est_granules =
                (est_pages + entry.granule_pages - 1U) / entry.granule_pages;
            const std::uint32_t desired = static_cast<std::uint32_t>(std::min<std::size_t>(
                cap_granules, est_granules + entry.reserve_granules));
            if (desired > 0) {
                targets.push_back(Pending{entry.weak_impl, entry.prefetch_fn, desired});
            }
        }
    }
    for (const Pending& p : targets) {
        if (auto impl = p.weak.lock()) { p.fn(impl, p.target_granules); }
    }
} catch (...) {
    // Submission-time VMM prefetch is strictly best-effort and non-blocking.
}

struct ElasticKvRegion::Impl {
    static constexpr std::uint32_t kNoSpan           = ~std::uint32_t{0};
    static constexpr std::uint32_t kMaxBatchGranules = 8U;

    struct Span {
        bool active              = false;
        bool in_flight_batch     = false; ///< pinned during multi-chunk batch acquire before refs bump
        std::uint32_t first_g    = 0;
        std::uint32_t count      = 0;
        std::uint64_t generation = 0; ///< bumped whenever any granule in this span is acquired
        std::vector<CUmemGenericAllocationHandle> handles; ///< one per plane while active
    };
    struct Granule {
        bool mapped              = false;
        std::uint32_t used_pages = 0;
        std::uint64_t generation = 0; ///< bumped on every acquire; a stale unmap job skips
        std::uint32_t span_index = kNoSpan;
        std::vector<void*> backup; ///< pinned host, one per plane, while asleep
    };
    struct Job {
        enum class Kind { Trim, Unmap, Prefetch } kind = Kind::Trim;
        std::uint32_t span_index = kNoSpan;
        std::uint64_t generation = 0;
        cudaEvent_t fence        = nullptr;
        bool forced              = false; ///< a release: past the reserve threshold
        std::vector<std::uint32_t> prefetch_granules;
    };

    ElasticKvRegionSpec spec;
    CUdeviceptr va            = 0;
    std::size_t granule_bytes = 0;
    std::uint32_t granules    = 0;
    std::vector<Granule> state;
    std::vector<Span> spans;
    std::vector<std::uint32_t> free_span_indices;
    std::uint64_t next_span_generation = 0;
    std::size_t mapped                 = 0; ///< bytes currently mapped
    bool asleep                        = false;

    mutable std::mutex mutex;
    std::condition_variable cv;
    std::deque<Job> jobs;
    bool stopping          = false;
    bool busy              = false;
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

    std::uint32_t allocate_span_slot() {
        if (!free_span_indices.empty()) {
            const std::uint32_t idx = free_span_indices.back();
            free_span_indices.pop_back();
            return idx;
        }
        const std::uint32_t idx = static_cast<std::uint32_t>(spans.size());
        spans.emplace_back();
        return idx;
    }

    bool span_all_unused(const Span& s) const noexcept {
        if (!s.active) { return false; }
        for (std::uint32_t g = s.first_g; g < s.first_g + s.count; ++g) {
            if (state[g].used_pages != 0) { return false; }
        }
        return true;
    }

    bool span_has_unused(const Span& s) const noexcept {
        if (!s.active) { return false; }
        for (std::uint32_t g = s.first_g; g < s.first_g + s.count; ++g) {
            if (state[g].used_pages == 0) { return true; }
        }
        return false;
    }

    /// Give back up to `at_most` mapped granules no page uses (the reserve, and spans whose
    /// granules are all unused), highest first: the pool hands out low page ids first, so those
    /// are the ones demand reaches last. The engine's stream is drained first, so nothing still in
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
        std::uint32_t g        = granules;
        while (g > 0 && released < at_most) {
            --g;
            if (!state[g].mapped || state[g].span_index == kNoSpan) { continue; }
            const std::uint32_t span_idx = state[g].span_index;
            const Span& s                = spans[span_idx];
            const std::uint32_t first_g  = s.first_g;
            if (span_all_unused(s) && !s.in_flight_batch) { released += unmap_span(span_idx); }
            g = first_g;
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
        std::size_t bytes     = 0;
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
            if (const void* other = foreign_region.load(std::memory_order_relaxed);
                other != nullptr) {
                const auto at = ledger().find(other);
                if (at != ledger().end()) {
                    const std::size_t other_limit = std::max(at->second.cap, at->second.entitled);
                    overshoot =
                        at->second.mapped > other_limit ? at->second.mapped - other_limit : 0;
                }
            }
        }
        // What another region maps out of this one's plan (an elastic window class's charged
        // pages) is not this region's to map.
        const std::size_t foreign = foreign_bytes.load(std::memory_order_relaxed) + overshoot;
        bytes                     = bytes > foreign ? bytes - foreign : 0;
        if (granule_bytes == 0) { return granules; }
        return static_cast<std::uint32_t>(
            std::min<std::size_t>(granules, (bytes + granule_bytes - 1) / granule_bytes));
    }

    std::size_t device_free_bytes() const noexcept {
        return spec.free_bytes_probe != nullptr ? spec.free_bytes_probe()
                                                : region_device_free_bytes(spec.device);
    }

    /// Before an on-demand map at the limit: trade spans no page uses for what demand needs.
    /// With none to trade -- every span holds a page, and the pool's lowest free page lies in
    /// an unmapped one -- the map goes past the plan only while the device keeps the headroom
    /// free; otherwise it is refused as out of memory, which the executor recovers from, instead
    /// of taking memory a workspace or a graph capture was promised.
    void make_room_for_demand(std::uint32_t need_granules) {
        const std::uint32_t limit = mapped_granule_limit();
        std::uint32_t count       = mapped_granule_count();
        if (count + need_granules <= limit) { return; }
        const std::uint32_t target_reclaim = (count + need_granules) - limit;
        if (reclaim_free_granules(target_reclaim) != 0 &&
            mapped_granule_count() + need_granules <= limit) {
            return;
        }
        count                        = mapped_granule_count();
        const std::size_t free_bytes = device_free_bytes();
        if (free_bytes >=
            spec.headroom_bytes + static_cast<std::size_t>(need_granules) * granule_bytes) {
            return;
        }
        throw DeviceOutOfMemory(
            "elastic kv: the KV cache is at its planned size (" + std::to_string(count) +
            " granules mapped, " + std::to_string((count * granule_bytes) >> 20) +
            " MiB), every mapped granule holds pages, and mapping " +
            std::to_string(need_granules) + " more would leave less than " +
            std::to_string(spec.headroom_bytes >> 20) + " MiB free on the device (" +
            std::to_string(free_bytes >> 20) + " MiB free)");
    }

    void unmap_plane_range(std::uint32_t first_g, std::uint32_t count, std::size_t p,
                           CUmemGenericAllocationHandle handle) noexcept {
        const std::size_t unit = spec.planes[p].page_bytes * spec.granule_pages;
        const std::size_t span = unit * count;
        const CUdeviceptr at   = va + spec.planes[p].offset + unit * first_g;
        (void)cuMemUnmap(at, span);
        (void)cuMemRelease(handle);
    }

    /// Map contiguous unmapped granules `[first_g, first_g + count)` as ONE physical VMM span per
    /// plane (`cuMemCreate + cuMemMap + cuMemSetAccess`). If `allow_oom_split && count > 1` and a
    /// non-injected OOM prevents contiguous physical allocation, returns false so callers can fall
    /// back to smaller chunks without leaking any handle.
    bool try_map_unmapped_span(std::uint32_t first_g, std::uint32_t count, bool on_demand,
                               bool allow_oom_split) {
        if (count == 0 || first_g + count > granules) { return true; }
        for (std::uint32_t g = first_g; g < first_g + count; ++g) {
            if (state[g].mapped) {
                throw std::logic_error("elastic kv: try_map_unmapped_span called on mapped granule");
            }
        }
        if (on_demand) { make_room_for_demand(count); }
        const CUmemAllocationProp prop = allocation_prop(spec.device);
        CUmemAccessDesc access         = {};
        access.location                = prop.location;
        access.flags                   = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        std::vector<CUmemGenericAllocationHandle> handles(spec.planes.size());
        for (std::size_t p = 0; p < spec.planes.size(); ++p) {
            const std::size_t unit = spec.planes[p].page_bytes * spec.granule_pages;
            const std::size_t span = unit * count;
            const CUdeviceptr at   = va + spec.planes[p].offset + unit * first_g;
            CUmemGenericAllocationHandle handle{};
            const bool injected = on_demand && p == 0 && fault_injected_oom();
            // An injected failure stands for a card that stays full: no reclaim, no retry.
            CUresult created =
                injected ? CUDA_ERROR_OUT_OF_MEMORY : cuMemCreate(&handle, span, &prop, 0);
            if (created == CUDA_ERROR_OUT_OF_MEMORY && on_demand && !injected) {
                const std::uint32_t released = reclaim_free_granules();
                if (released != 0) {
                    std::fprintf(stderr,
                                 "elastic kv: out of device memory mapping span [%u..%u); released "
                                 "%u free granules (%zu MiB) and retrying\n",
                                 first_g, first_g + count, released,
                                 (released * granule_bytes) >> 20);
                    created = cuMemCreate(&handle, span, &prop, 0);
                }
            }
            if (created != CUDA_SUCCESS) {
                for (std::size_t q = 0; q < p; ++q) {
                    unmap_plane_range(first_g, count, q, handles[q]);
                }
                if (created == CUDA_ERROR_OUT_OF_MEMORY && !injected && allow_oom_split &&
                    count > 1) {
                    return false;
                }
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
                for (std::size_t q = 0; q < p; ++q) {
                    unmap_plane_range(first_g, count, q, handles[q]);
                }
                if (mapped_result == CUDA_ERROR_OUT_OF_MEMORY) {
                    if (!injected && allow_oom_split && count > 1) { return false; }
                    throw DeviceOutOfMemory("cuMemMap failed: out of memory mapping KV cache");
                }
                driver_check(mapped_result, "cuMemMap");
            }
            handles[p] = handle;
        }
        const std::uint32_t span_idx = allocate_span_slot();
        Span& s                      = spans[span_idx];
        s.active                     = true;
        s.in_flight_batch            = false;
        s.first_g                    = first_g;
        s.count                      = count;
        s.generation                 = ++next_span_generation;
        s.handles                    = std::move(handles);
        for (std::uint32_t g = first_g; g < first_g + count; ++g) {
            state[g].mapped     = true;
            state[g].span_index = span_idx;
        }
        mapped += static_cast<std::size_t>(count) * granule_bytes;
        const std::lock_guard<std::mutex> ledger_lock(ledger_mutex());
        ledger()[this].mapped = mapped;
        return true;
    }

    void map_granule(std::uint32_t g, bool on_demand = false) {
        if (state[g].mapped) { return; }
        (void)try_map_unmapped_span(g, 1U, on_demand, /*allow_oom_split=*/false);
    }

    std::uint32_t unmap_span(std::uint32_t span_idx) noexcept {
        if (span_idx >= spans.size()) { return 0; }
        Span& s = spans[span_idx];
        if (!s.active) { return 0; }
        const std::uint32_t count = s.count;
        for (std::size_t p = 0; p < spec.planes.size(); ++p) {
            unmap_plane_range(s.first_g, count, p, s.handles[p]);
        }
        for (std::uint32_t g = s.first_g; g < s.first_g + count; ++g) {
            state[g].mapped     = false;
            state[g].span_index = kNoSpan;
        }
        s.handles.clear();
        s.active          = false;
        s.in_flight_batch = false;
        s.count           = 0;
        free_span_indices.push_back(span_idx);
        mapped -= static_cast<std::size_t>(count) * granule_bytes;
        const std::lock_guard<std::mutex> ledger_lock(ledger_mutex());
        ledger()[this].mapped = mapped;
        return count;
    }

    void release_batch_pins(const std::vector<std::uint32_t>& span_indices) noexcept {
        for (const std::uint32_t span_idx : span_indices) {
            if (span_idx < spans.size()) { spans[span_idx].in_flight_batch = false; }
        }
    }

    void rollback_new_spans(const std::vector<std::uint32_t>& newly_mapped_spans) noexcept {
        release_batch_pins(newly_mapped_spans);
        for (auto it = newly_mapped_spans.rbegin(); it != newly_mapped_spans.rend(); ++it) {
            const std::uint32_t span_idx = *it;
            if (span_idx < spans.size() && spans[span_idx].active &&
                span_all_unused(spans[span_idx])) {
                (void)unmap_span(span_idx);
            }
        }
    }

    void map_granules_batch_locked(std::uint32_t first_g, std::uint32_t count, bool on_demand,
                                   std::vector<std::uint32_t>* newly_mapped_spans,
                                   bool pin_new_spans = false) {
        if (count == 0) { return; }
        if (first_g > granules || count > granules - first_g) {
            throw std::out_of_range("elastic kv region: granule range out of bounds");
        }
        const std::uint32_t max_chunk = vmm_batch_map_enabled() ? kMaxBatchGranules : 1U;
        std::uint32_t g               = first_g;
        const std::uint32_t end_g     = first_g + count;
        while (g < end_g) {
            while (g < end_g && state[g].mapped) { ++g; }
            if (g == end_g) { break; }
            std::uint32_t run_end = g;
            while (run_end < end_g && !state[run_end].mapped) { ++run_end; }
            while (g < run_end) {
                std::uint32_t chunk = std::min(run_end - g, max_chunk);
                while (!try_map_unmapped_span(g, chunk, on_demand, /*allow_oom_split=*/chunk > 1)) {
                    chunk = std::max<std::uint32_t>(1U, chunk / 2U);
                }
                if (state[g].span_index != kNoSpan) {
                    if (pin_new_spans) { spans[state[g].span_index].in_flight_batch = true; }
                    if (newly_mapped_spans != nullptr) {
                        newly_mapped_spans->push_back(state[g].span_index);
                    }
                }
                g += chunk;
            }
        }
    }

    void post_unmap_jobs_for_spans(const std::vector<std::uint32_t>& span_indices,
                                   bool forced) noexcept {
        if (span_indices.empty()) { return; }
        cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
        if (spec.fence_stream != nullptr &&
            (cudaStreamIsCapturing(spec.fence_stream, &capturing) != cudaSuccess ||
             capturing != cudaStreamCaptureStatusNone)) {
            return;
        }
        if (spec.fence_stream == nullptr && !forced) {
            if (cudaStreamIsCapturing(nullptr, &capturing) != cudaSuccess ||
                capturing != cudaStreamCaptureStatusNone) {
                return;
            }
        }
        for (const std::uint32_t span_idx : span_indices) {
            if (span_idx >= spans.size()) { continue; }
            const Span& s = spans[span_idx];
            if (!s.active || !span_all_unused(s)) { continue; }
            cudaEvent_t fence = nullptr;
            if (!forced || spec.fence_stream != nullptr) {
                if (cudaEventCreateWithFlags(&fence, cudaEventDisableTiming) != cudaSuccess) {
                    continue;
                }
                if (cudaEventRecord(fence, spec.fence_stream) != cudaSuccess) {
                    (void)cudaEventDestroy(fence);
                    continue;
                }
            }
            post(Job{Job::Kind::Unmap, span_idx, s.generation, fence, forced, {}});
        }
    }

    void acquire_granule_refs_locked(std::span<const std::uint32_t> granule_refs) {
        if (granule_refs.empty()) { return; }
        if (asleep) { throw std::logic_error("elastic kv region: acquire while asleep"); }
        // Phase 1: bump refcounts on already-mapped granules FIRST so `make_room_for_demand`
        // in Phase 2 cannot reclaim a warm/reserve granule we are about to use in this batch.
        std::vector<std::uint32_t> phase1_granules;
        std::vector<std::uint32_t> unmapped_granules;
        std::vector<std::uint32_t> unmapped_refs;
        phase1_granules.reserve(granule_refs.size());
        unmapped_granules.reserve(granule_refs.size());
        unmapped_refs.reserve(granule_refs.size());
        bool any_newly_used = false;
        for (const std::uint32_t g : granule_refs) {
            Granule& granule = state[g];
            if (granule.mapped) {
                ++granule.generation;
                if (granule.span_index != kNoSpan) { ++spans[granule.span_index].generation; }
                if (++granule.used_pages == 1U) { any_newly_used = true; }
                phase1_granules.push_back(g);
            } else {
                unmapped_granules.push_back(g);
                unmapped_refs.push_back(g);
            }
        }
        if (!unmapped_granules.empty()) {
            std::sort(unmapped_granules.begin(), unmapped_granules.end());
            unmapped_granules.erase(
                std::unique(unmapped_granules.begin(), unmapped_granules.end()),
                unmapped_granules.end());
            std::vector<std::uint32_t> newly_mapped;
            try {
                std::size_t i = 0;
                while (i < unmapped_granules.size()) {
                    const std::uint32_t g0 = unmapped_granules[i];
                    if (state[g0].mapped) {
                        ++i;
                        continue;
                    }
                    std::uint32_t run_len = 1;
                    while (i + run_len < unmapped_granules.size() &&
                           unmapped_granules[i + run_len] == g0 + run_len &&
                           !state[g0 + run_len].mapped) {
                        ++run_len;
                    }
                    map_granules_batch_locked(g0, run_len, /*on_demand=*/true, &newly_mapped,
                                              /*pin_new_spans=*/true);
                    i += run_len;
                }
            } catch (...) {
                rollback_new_spans(newly_mapped);
                std::vector<std::uint32_t> emptied;
                for (auto it = phase1_granules.rbegin(); it != phase1_granules.rend(); ++it) {
                    Granule& gr = state[*it];
                    if (gr.used_pages > 0 && --gr.used_pages == 0 && gr.span_index != kNoSpan &&
                        span_all_unused(spans[gr.span_index]) &&
                        std::find(emptied.begin(), emptied.end(), gr.span_index) ==
                            emptied.end()) {
                        emptied.push_back(gr.span_index);
                    }
                }
                post_unmap_jobs_for_spans(emptied, /*forced=*/false);
                throw;
            }
            release_batch_pins(newly_mapped);
            for (const std::uint32_t g : unmapped_refs) {
                Granule& granule = state[g];
                ++granule.generation;
                if (granule.span_index != kNoSpan) { ++spans[granule.span_index].generation; }
                if (++granule.used_pages == 1U) { any_newly_used = true; }
            }
        }
        if (any_newly_used && spec.reserve_granules > 0) {
            post(Job{Job::Kind::Trim, kNoSpan, 0, nullptr, false, {}});
        }
    }

    void release_granule_refs_locked(std::span<const std::uint32_t> granule_refs) noexcept {
        std::vector<std::uint32_t> emptied_spans;
        for (const std::uint32_t g : granule_refs) {
            if (g >= granules) { continue; }
            Granule& granule = state[g];
            if (granule.used_pages == 0 || --granule.used_pages != 0) { continue; }
            const std::uint32_t span_idx = granule.span_index;
            if (span_idx != kNoSpan && span_all_unused(spans[span_idx]) &&
                std::find(emptied_spans.begin(), emptied_spans.end(), span_idx) ==
                    emptied_spans.end()) {
                emptied_spans.push_back(span_idx);
            }
        }
        post_unmap_jobs_for_spans(emptied_spans, /*forced=*/false);
    }

    void shrink_partial_spans_locked() noexcept try {
        if (asleep || stopping) { return; }
        bool any_partial = false;
        for (const Span& s : spans) {
            if (s.active && s.count > 1 && !span_all_unused(s) && span_has_unused(s)) {
                any_partial = true;
                break;
            }
        }
        if (!any_partial) { return; }
        cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(spec.fence_stream, &capturing) != cudaSuccess ||
            capturing != cudaStreamCaptureStatusNone) {
            (void)cudaGetLastError();
            return;
        }
        if (cudaStreamSynchronize(spec.fence_stream) != cudaSuccess) { return; }

        const CUmemAllocationProp prop = allocation_prop(spec.device);
        std::size_t granularity        = 0;
        if (cuMemGetAllocationGranularity(&granularity, &prop,
                                          CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS ||
            granularity == 0) {
            return;
        }
        CUmemAccessDesc access = {};
        access.location        = prop.location;
        access.flags           = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

        const std::size_t span_count_before = spans.size();
        for (std::size_t si = 0; si < span_count_before; ++si) {
            if (!spans[si].active || spans[si].count <= 1 || span_all_unused(spans[si]) ||
                !span_has_unused(spans[si])) {
                continue;
            }
            const Span old_meta = spans[si];
            struct SubSpan {
                std::uint32_t first_g = 0;
                std::uint32_t count   = 0;
                std::vector<CUmemGenericAllocationHandle> handles;
            };
            std::vector<SubSpan> sub_spans;
            for (std::uint32_t g = old_meta.first_g; g < old_meta.first_g + old_meta.count;) {
                if (state[g].used_pages == 0) {
                    ++g;
                    continue;
                }
                std::uint32_t run_end = g;
                while (run_end < old_meta.first_g + old_meta.count &&
                       state[run_end].used_pages > 0) {
                    ++run_end;
                }
                sub_spans.push_back(SubSpan{g, run_end - g, {}});
                g = run_end;
            }
            if (sub_spans.empty()) { continue; }

            bool prep_ok                = true;
            const auto cleanup_prepared = [&]() noexcept {
                for (SubSpan& ss : sub_spans) {
                    for (const CUmemGenericAllocationHandle h : ss.handles) {
                        if (h != 0) { (void)cuMemRelease(h); }
                    }
                    ss.handles.clear();
                }
            };

            for (SubSpan& ss : sub_spans) {
                ss.handles.assign(spec.planes.size(), CUmemGenericAllocationHandle{});
                for (std::size_t p = 0; p < spec.planes.size(); ++p) {
                    const std::size_t unit      = spec.planes[p].page_bytes * spec.granule_pages;
                    const std::size_t sub_bytes = unit * ss.count;
                    CUmemGenericAllocationHandle h_sub{};
                    if (cuMemCreate(&h_sub, sub_bytes, &prop, 0) != CUDA_SUCCESS) {
                        prep_ok = false;
                        break;
                    }
                    ss.handles[p] = h_sub;

                    CUdeviceptr tmp_va = 0;
                    if (cuMemAddressReserve(&tmp_va, sub_bytes, granularity, 0, 0) !=
                        CUDA_SUCCESS) {
                        prep_ok = false;
                        break;
                    }
                    bool copied = false;
                    if (cuMemMap(tmp_va, sub_bytes, 0, h_sub, 0) == CUDA_SUCCESS) {
                        if (cuMemSetAccess(tmp_va, sub_bytes, &access, 1) == CUDA_SUCCESS) {
                            const void* src_ptr = reinterpret_cast<const void*>(
                                va + spec.planes[p].offset + unit * ss.first_g);
                            if (cudaMemcpyAsync(reinterpret_cast<void*>(tmp_va), src_ptr, sub_bytes,
                                                cudaMemcpyDeviceToDevice, spec.fence_stream) ==
                                    cudaSuccess &&
                                cudaStreamSynchronize(spec.fence_stream) == cudaSuccess) {
                                copied = true;
                            } else {
                                (void)cudaGetLastError();
                            }
                        }
                        (void)cuMemUnmap(tmp_va, sub_bytes);
                    }
                    (void)cuMemAddressFree(tmp_va, sub_bytes);
                    if (!copied) {
                        prep_ok = false;
                        break;
                    }
                }
                if (!prep_ok) { break; }
            }

            if (!prep_ok) {
                cleanup_prepared();
                continue;
            }

            // Unmap old span VA WITHOUT releasing physical handles so we can atomically roll back
            // if any replacement sub-span fails cuMemMap or cuMemSetAccess.
            const std::vector<CUmemGenericAllocationHandle> old_handles = old_meta.handles;
            for (std::size_t p = 0; p < spec.planes.size(); ++p) {
                const std::size_t unit = spec.planes[p].page_bytes * spec.granule_pages;
                const std::size_t span = unit * old_meta.count;
                const CUdeviceptr at   = va + spec.planes[p].offset + unit * old_meta.first_g;
                (void)cuMemUnmap(at, span);
            }
            struct MappedSub {
                std::size_t sub_idx = 0;
                std::size_t planes  = 0;
            };
            std::vector<MappedSub> mapped_subs;
            bool all_ok = true;
            for (std::size_t sub_i = 0; sub_i < sub_spans.size(); ++sub_i) {
                SubSpan& ss               = sub_spans[sub_i];
                std::size_t mapped_planes = 0;
                bool map_ok               = true;
                for (std::size_t p = 0; p < spec.planes.size(); ++p) {
                    const std::size_t unit      = spec.planes[p].page_bytes * spec.granule_pages;
                    const std::size_t sub_bytes = unit * ss.count;
                    const CUdeviceptr at        = va + spec.planes[p].offset + unit * ss.first_g;
                    if (cuMemMap(at, sub_bytes, 0, ss.handles[p], 0) != CUDA_SUCCESS ||
                        cuMemSetAccess(at, sub_bytes, &access, 1) != CUDA_SUCCESS) {
                        (void)cuMemUnmap(at, sub_bytes);
                        map_ok = false;
                        break;
                    }
                    ++mapped_planes;
                }
                if (!map_ok) {
                    all_ok = false;
                    mapped_subs.push_back(MappedSub{sub_i, mapped_planes});
                    break;
                }
                mapped_subs.push_back(MappedSub{sub_i, mapped_planes});
            }
            if (!all_ok) {
                // Roll back all partial sub-span mappings and restore original span handles.
                for (const MappedSub& ms : mapped_subs) {
                    const SubSpan& ss = sub_spans[ms.sub_idx];
                    for (std::size_t q = 0; q < ms.planes; ++q) {
                        const std::size_t unit = spec.planes[q].page_bytes * spec.granule_pages;
                        const CUdeviceptr at   = va + spec.planes[q].offset + unit * ss.first_g;
                        (void)cuMemUnmap(at, unit * ss.count);
                    }
                }
                cleanup_prepared();
                for (std::size_t p = 0; p < spec.planes.size(); ++p) {
                    const std::size_t unit = spec.planes[p].page_bytes * spec.granule_pages;
                    const std::size_t span = unit * old_meta.count;
                    const CUdeviceptr at   = va + spec.planes[p].offset + unit * old_meta.first_g;
                    if (cuMemMap(at, span, 0, old_handles[p], 0) != CUDA_SUCCESS ||
                        cuMemSetAccess(at, span, &access, 1) != CUDA_SUCCESS) {
                        std::fprintf(stderr,
                                     "elastic kv: CRITICAL rollback cuMemMap/cuMemSetAccess failed on span [%u..%u) plane %zu\n",
                                     old_meta.first_g, old_meta.first_g + old_meta.count, p);
                    }
                }
                continue;
            }
            // All sub-spans are mapped and accessible: now commit span table and release old handles.
            for (std::size_t p = 0; p < spec.planes.size(); ++p) {
                (void)cuMemRelease(old_handles[p]);
            }
            for (std::uint32_t g = old_meta.first_g; g < old_meta.first_g + old_meta.count; ++g) {
                state[g].mapped     = false;
                state[g].span_index = kNoSpan;
            }
            spans[si].handles.clear();
            spans[si].active          = false;
            spans[si].in_flight_batch = false;
            spans[si].count           = 0;
            free_span_indices.push_back(static_cast<std::uint32_t>(si));
            mapped -= static_cast<std::size_t>(old_meta.count) * granule_bytes;
            for (SubSpan& ss : sub_spans) {
                const std::uint32_t new_idx = allocate_span_slot();
                Span& new_span              = spans[new_idx];
                new_span.active             = true;
                new_span.first_g            = ss.first_g;
                new_span.count              = ss.count;
                new_span.generation         = ++next_span_generation;
                new_span.handles            = std::move(ss.handles);
                for (std::uint32_t g = ss.first_g; g < ss.first_g + ss.count; ++g) {
                    state[g].mapped     = true;
                    state[g].span_index = new_idx;
                }
                mapped += static_cast<std::size_t>(ss.count) * granule_bytes;
            }
        }
        const std::lock_guard<std::mutex> ledger_lock(ledger_mutex());
        ledger()[this].mapped = mapped;
    } catch (...) {
        // Best-effort shrink only; preserve live mappings on error.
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

    void post_prefetch_granules(std::vector<std::uint32_t> target) noexcept try {
        std::sort(target.begin(), target.end());
        target.erase(std::unique(target.begin(), target.end()), target.end());
        target.erase(std::remove_if(target.begin(), target.end(),
                                    [&](std::uint32_t g) { return g >= granules; }),
                     target.end());
        if (target.empty()) { return; }
        const std::lock_guard<std::mutex> lock(mutex);
        if (stopping || asleep) { return; }
        target.erase(std::remove_if(target.begin(), target.end(),
                                    [&](std::uint32_t g) { return state[g].mapped; }),
                     target.end());
        if (target.empty()) { return; }
        for (Job& existing : jobs) {
            if (existing.kind == Job::Kind::Prefetch) {
                existing.prefetch_granules.insert(existing.prefetch_granules.end(), target.begin(),
                                                  target.end());
                std::sort(existing.prefetch_granules.begin(), existing.prefetch_granules.end());
                existing.prefetch_granules.erase(
                    std::unique(existing.prefetch_granules.begin(),
                                existing.prefetch_granules.end()),
                    existing.prefetch_granules.end());
                if (existing.prefetch_granules.size() > granules) {
                    existing.prefetch_granules.resize(granules);
                }
                cv.notify_all();
                return;
            }
        }
        if (target.size() > granules) { target.resize(granules); }
        Job job;
        job.kind              = Job::Kind::Prefetch;
        job.prefetch_granules = std::move(target);
        post(std::move(job));
    } catch (...) {
        // Non-blocking prefetch is best-effort.
    }

    void post_prefetch_range(std::uint32_t first_g, std::uint32_t count) noexcept try {
        if (count == 0 || first_g >= granules) { return; }
        const std::uint32_t end_g = static_cast<std::uint32_t>(
            std::min<std::size_t>(granules, static_cast<std::size_t>(first_g) + count));
        std::vector<std::uint32_t> ids;
        ids.reserve(end_g - first_g);
        for (std::uint32_t g = first_g; g < end_g; ++g) { ids.push_back(g); }
        post_prefetch_granules(std::move(ids));
    } catch (...) {
        // Non-blocking prefetch is best-effort.
    }

    // ---- worker ----

    void run() {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            cv.wait(lock, [&] { return stopping || !jobs.empty(); });
            if (stopping) { return; }
            Job job = std::move(jobs.front());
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
                            if (device_free_bytes() < spec.headroom_bytes + granule_bytes) {
                                break;
                            }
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
            } else if (job.kind == Job::Kind::Prefetch) {
                if (!asleep && !elastic_kv_device_pressure(spec.device)) {
                    const std::uint32_t max_chunk =
                        vmm_batch_map_enabled() ? kMaxBatchGranules : 1U;
                    std::size_t idx     = 0;
                    const std::size_t n = job.prefetch_granules.size();
                    while (idx < n && !stopping && !asleep &&
                           !elastic_kv_device_pressure(spec.device)) {
                        const std::uint32_t g0 = job.prefetch_granules[idx];
                        if (g0 >= granules || state[g0].mapped) {
                            ++idx;
                            continue;
                        }
                        std::uint32_t run_len = 1;
                        while (idx + run_len < n && g0 + run_len < granules &&
                               job.prefetch_granules[idx + run_len] == g0 + run_len &&
                               !state[g0 + run_len].mapped) {
                            ++run_len;
                        }
                        std::uint32_t cur = g0;
                        std::uint32_t rem = run_len;
                        while (rem > 0 && !stopping && !asleep &&
                               !elastic_kv_device_pressure(spec.device)) {
                            const std::uint32_t limit = mapped_granule_limit();
                            const std::uint32_t count = mapped_granule_count();
                            if (count >= limit) {
                                rem = 0;
                                idx = n;
                                break;
                            }
                            const std::size_t free_bytes = device_free_bytes();
                            if (granule_bytes == 0 ||
                                free_bytes < spec.headroom_bytes + granule_bytes) {
                                rem = 0;
                                idx = n;
                                break;
                            }
                            const std::size_t headroom_granules =
                                (free_bytes - spec.headroom_bytes) / granule_bytes;
                            const std::uint32_t avail_limit = limit - count;
                            std::uint32_t chunk             = static_cast<std::uint32_t>(
                                std::min<std::size_t>(
                                    {rem, max_chunk, avail_limit, headroom_granules}));
                            if (chunk == 0) {
                                rem = 0;
                                idx = n;
                                break;
                            }
                            try {
                                while (!try_map_unmapped_span(cur, chunk, /*on_demand=*/false,
                                                              /*allow_oom_split=*/chunk > 1)) {
                                    chunk = std::max<std::uint32_t>(1U, chunk / 2U);
                                }
                            } catch (const std::exception&) {
                                rem = 0;
                                idx = n;
                                break;
                            }
                            cur += chunk;
                            rem -= chunk;
                        }
                        idx += run_len;
                    }
                }
            } else {
                // The fence was recorded when the span emptied; wait for it off the lock so a
                // busy stream never stalls an acquire, then re-check under the lock.
                lock.unlock();
                if (job.fence != nullptr) {
                    (void)cudaEventSynchronize(job.fence);
                    (void)cudaEventDestroy(job.fence);
                }
                lock.lock();
                if (!asleep && job.span_index < spans.size()) {
                    const Span& s = spans[job.span_index];
                    if (s.active && s.generation == job.generation && span_all_unused(s) &&
                        (job.forced || mapped_granule_count() > mapped_granule_limit() ||
                         mapped_free_count() > trim_threshold())) {
                        (void)unmap_span(job.span_index);
                    }
                }
            }
            busy = false;
            cv.notify_all();
        }
    }

    void cancel_queued_alloc_jobs_locked() noexcept {
        jobs.erase(std::remove_if(jobs.begin(), jobs.end(),
                                  [](const Job& job) noexcept {
                                      return job.kind == Job::Kind::Prefetch ||
                                             job.kind == Job::Kind::Trim;
                                  }),
                   jobs.end());
    }

    void post(Job job) {
        jobs.push_back(std::move(job));
        cv.notify_all();
    }
};

ElasticKvRegion::ElasticKvRegion(ElasticKvRegionSpec spec) : impl_(std::make_shared<Impl>()) {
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
                                           impl.spec.zero_floor,
                                           impl.spec.granule_pages,
                                           impl.spec.reserve_granules,
                                           impl.granule_bytes,
                                           impl.spec.engine_scope,
                                           impl_,
                                           nullptr};
    }
    try {
        driver_check(cuMemAddressReserve(&impl.va, impl.spec.bytes, granularity, 0, 0),
                     "cuMemAddressReserve");
        {
            const std::lock_guard<std::mutex> lock(impl.mutex);
            impl.state.assign(impl.granules, Impl::Granule{});
        }
        impl.worker = std::thread([this] { impl_->run(); });
        {
            const std::lock_guard<std::mutex> lock(impl.mutex);
            impl.post(Impl::Job{Impl::Job::Kind::Trim, Impl::kNoSpan, 0, nullptr, false, {}});
        }
        const auto prefetch_cb = +[](const std::shared_ptr<void>& erased,
                                     std::uint32_t target_granules) noexcept {
            if (auto p = std::static_pointer_cast<Impl>(erased)) {
                p->post_prefetch_range(0, target_granules);
            }
        };
        const std::lock_guard<std::mutex> lock(ledger_mutex());
        if (const auto it = ledger().find(impl_.get()); it != ledger().end()) {
            it->second.prefetch_fn = prefetch_cb;
        }
    } catch (...) {
        const std::lock_guard<std::mutex> lock(ledger_mutex());
        ledger().erase(impl_.get());
        throw;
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
    {
        const std::lock_guard<std::mutex> lock(impl.mutex);
        for (std::size_t si = 0; si < impl.spans.size(); ++si) {
            (void)impl.unmap_span(static_cast<std::uint32_t>(si));
        }
        for (std::uint32_t g = 0; g < impl.granules; ++g) {
            for (void* backup : impl.state[g].backup) {
                if (backup != nullptr) { (void)cudaFreeHost(backup); }
            }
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
    if (!granule.mapped) { impl.map_granule(g, /*on_demand=*/true); } // demand outran the reserve
    ++granule.generation;
    if (granule.span_index != Impl::kNoSpan) { ++impl.spans[granule.span_index].generation; }
    ++granule.used_pages;
    if (granule.used_pages == 1 && impl.spec.reserve_granules > 0) {
        impl.post(Impl::Job{Impl::Job::Kind::Trim, Impl::kNoSpan, 0, nullptr, false, {}}); // top the reserve up
    }
}

void ElasticKvRegion::map_granules_batch(std::uint32_t first_g, std::uint32_t count) {
    if (count == 0) { return; }
    Impl& impl = *impl_;
    const ScopedDevice selected(impl.spec.device);
    const std::lock_guard<std::mutex> lock(impl.mutex);
    if (impl.asleep) {
        throw std::logic_error("elastic kv region: map_granules_batch while asleep");
    }
    std::vector<std::uint32_t> newly_mapped;
    try {
        impl.map_granules_batch_locked(first_g, count, /*on_demand=*/true, &newly_mapped,
                                       /*pin_new_spans=*/true);
        impl.release_batch_pins(newly_mapped);
    } catch (...) {
        impl.rollback_new_spans(newly_mapped);
        throw;
    }
}

void ElasticKvRegion::acquire_pages(std::span<const std::int32_t> pages) {
    if (pages.empty()) { return; }
    Impl& impl = *impl_;
    std::vector<std::uint32_t> refs;
    refs.reserve(pages.size());
    for (const std::int32_t page : pages) {
        if (page < 0 || static_cast<std::uint32_t>(page) >= impl.spec.page_count) {
            throw std::out_of_range("elastic kv region: page out of range");
        }
        refs.push_back(static_cast<std::uint32_t>(page) / impl.spec.granule_pages);
    }
    const ScopedDevice selected(impl.spec.device);
    const std::lock_guard<std::mutex> lock(impl.mutex);
    impl.acquire_granule_refs_locked(refs);
}

void ElasticKvRegion::acquire_granule_range(std::uint32_t first_g, std::uint32_t count) {
    if (count == 0) { return; }
    Impl& impl = *impl_;
    if (first_g > impl.granules || count > impl.granules - first_g) {
        throw std::out_of_range("elastic kv region: granule range out of bounds");
    }
    std::vector<std::uint32_t> refs(count);
    for (std::uint32_t i = 0; i < count; ++i) { refs[i] = first_g + i; }
    const ScopedDevice selected(impl.spec.device);
    const std::lock_guard<std::mutex> lock(impl.mutex);
    impl.acquire_granule_refs_locked(refs);
}

void ElasticKvRegion::acquire_granules(std::span<const std::uint32_t> granules) {
    if (granules.empty()) { return; }
    Impl& impl = *impl_;
    std::vector<std::uint32_t> sorted;
    sorted.reserve(granules.size());
    for (const std::uint32_t g : granules) {
        if (g >= impl.granules) {
            throw std::out_of_range("elastic kv region: granule out of bounds");
        }
        sorted.push_back(g);
    }
    std::sort(sorted.begin(), sorted.end());
    sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
    const ScopedDevice selected(impl.spec.device);
    const std::lock_guard<std::mutex> lock(impl.mutex);
    impl.acquire_granule_refs_locked(sorted);
}

void ElasticKvRegion::release_page(std::int32_t page) noexcept try {
    Impl& impl = *impl_;
    if (page < 0 || static_cast<std::uint32_t>(page) >= impl.spec.page_count) { return; }
    const std::uint32_t g = static_cast<std::uint32_t>(page) / impl.spec.granule_pages;
    const ScopedDevice selected(impl.spec.device);
    const std::lock_guard<std::mutex> lock(impl.mutex);
    impl.release_granule_refs_locked({&g, 1});
} catch (...) {
    // Retirement is best effort, including when the CUDA device is unavailable.
}

void ElasticKvRegion::release_pages(std::span<const std::int32_t> pages) noexcept try {
    if (pages.empty()) { return; }
    Impl& impl = *impl_;
    std::vector<std::uint32_t> refs;
    refs.reserve(pages.size());
    for (const std::int32_t page : pages) {
        if (page < 0 || static_cast<std::uint32_t>(page) >= impl.spec.page_count) { continue; }
        refs.push_back(static_cast<std::uint32_t>(page) / impl.spec.granule_pages);
    }
    const ScopedDevice selected(impl.spec.device);
    const std::lock_guard<std::mutex> lock(impl.mutex);
    impl.release_granule_refs_locked(refs);
} catch (...) {
    // Retirement is best effort, including when the CUDA device is unavailable.
}

void ElasticKvRegion::release_granule_range(std::uint32_t first_g, std::uint32_t count) noexcept try {
    if (count == 0) { return; }
    Impl& impl = *impl_;
    if (first_g >= impl.granules) { return; }
    const std::uint32_t end_g = static_cast<std::uint32_t>(
        std::min<std::size_t>(impl.granules, static_cast<std::size_t>(first_g) + count));
    std::vector<std::uint32_t> refs(end_g - first_g);
    for (std::uint32_t g = first_g; g < end_g; ++g) { refs[g - first_g] = g; }
    const ScopedDevice selected(impl.spec.device);
    const std::lock_guard<std::mutex> lock(impl.mutex);
    impl.release_granule_refs_locked(refs);
} catch (...) {
    // Retirement is best effort, including when the CUDA device is unavailable.
}

void ElasticKvRegion::release_granules(std::span<const std::uint32_t> granules) noexcept try {
    if (granules.empty()) { return; }
    Impl& impl = *impl_;
    std::vector<std::uint32_t> sorted;
    sorted.reserve(granules.size());
    for (const std::uint32_t g : granules) {
        if (g < impl.granules) { sorted.push_back(g); }
    }
    std::sort(sorted.begin(), sorted.end());
    sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
    const ScopedDevice selected(impl.spec.device);
    const std::lock_guard<std::mutex> lock(impl.mutex);
    impl.release_granule_refs_locked(sorted);
} catch (...) {
    // Retirement is best effort, including when the CUDA device is unavailable.
}

void ElasticKvRegion::prefetch_range_async(std::uint32_t first_g, std::uint32_t count) noexcept {
    impl_->post_prefetch_range(first_g, count);
}

void ElasticKvRegion::prefetch_granules_async(std::span<const std::uint32_t> granules) noexcept try {
    if (granules.empty()) { return; }
    impl_->post_prefetch_granules(std::vector<std::uint32_t>(granules.begin(), granules.end()));
} catch (...) {
    // Non-blocking prefetch is best-effort.
}

std::vector<ElasticVmmSpan> ElasticKvRegion::mapped_spans() const {
    const std::lock_guard<std::mutex> lock(impl_->mutex);
    std::vector<ElasticVmmSpan> out;
    for (const Impl::Span& s : impl_->spans) {
        if (!s.active) { continue; }
        const std::uint64_t primary_handle =
            s.handles.empty() ? 0ULL : static_cast<std::uint64_t>(s.handles.front());
        out.push_back(ElasticVmmSpan{s.first_g, s.count, primary_handle});
    }
    std::sort(out.begin(), out.end(),
              [](const ElasticVmmSpan& a, const ElasticVmmSpan& b) { return a.first_g < b.first_g; });
    return out;
}

void ElasticKvRegion::shrink_partial_spans() noexcept try {
    wait_idle();
    Impl& impl = *impl_;
    const ScopedDevice selected(impl.spec.device);
    const std::lock_guard<std::mutex> lock(impl.mutex);
    impl.shrink_partial_spans_locked();
} catch (...) {
    // Best-effort shrink.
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
    impl.cancel_queued_alloc_jobs_locked();
}

void ElasticKvRegion::flush_reserve_release() noexcept try {
    Impl& impl = *impl_;
    const ScopedDevice selected(impl.spec.device);
    const std::lock_guard<std::mutex> lock(impl.mutex);
    if (impl.asleep || impl.stopping) { return; }
    // A foreign region's overshoot lowers the limit without telling this one: past it, the free
    // spans above the limit go back, highest first (only those: the overshoot is usually
    // transient, and giving back the whole reserve would only map it again a round later).
    std::uint32_t at_most       = ~std::uint32_t{0};
    const bool explicit_release = impl.release_requested;
    if (!explicit_release) {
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
    if (explicit_release) { impl.cancel_queued_alloc_jobs_locked(); }
    std::vector<std::uint32_t> spans_to_unmap;
    std::uint32_t posted = 0;
    std::uint32_t g      = impl.granules;
    while (g > 0 && posted < at_most) {
        --g;
        const Impl::Granule& granule = impl.state[g];
        if (!granule.mapped || granule.span_index == Impl::kNoSpan) { continue; }
        const std::uint32_t span_idx = granule.span_index;
        const Impl::Span& s          = impl.spans[span_idx];
        const std::uint32_t first_g  = s.first_g;
        if (impl.span_all_unused(s)) {
            spans_to_unmap.push_back(span_idx);
            posted += s.count;
        }
        g = first_g;
    }
    impl.post_unmap_jobs_for_spans(spans_to_unmap, /*forced=*/true);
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
    try {
        for (std::uint32_t g = 0; g < impl.granules; ++g) {
            Impl::Granule& granule = impl.state[g];
            if (!granule.mapped || granule.used_pages == 0) { continue; }
            granule.backup.assign(impl.spec.planes.size(), nullptr);
            for (std::size_t p = 0; p < impl.spec.planes.size(); ++p) {
                const std::size_t span = impl.spec.planes[p].page_bytes * impl.spec.granule_pages;
                const auto at =
                    reinterpret_cast<const void*>(impl.va + impl.spec.planes[p].offset + span * g);
                CUDA_CHECK(cudaMallocHost(&granule.backup[p], span));
                CUDA_CHECK(cudaMemcpy(granule.backup[p], at, span, cudaMemcpyDeviceToHost));
            }
        }
    } catch (...) {
        for (std::uint32_t g = 0; g < impl.granules; ++g) {
            for (void* backup : impl.state[g].backup) {
                if (backup != nullptr) { (void)cudaFreeHost(backup); }
            }
            impl.state[g].backup.clear();
        }
        throw;
    }
    std::size_t released = 0;
    for (std::size_t si = 0; si < impl.spans.size(); ++si) {
        if (!impl.spans[si].active) { continue; }
        released += static_cast<std::size_t>(impl.unmap_span(static_cast<std::uint32_t>(si))) *
                    impl.granule_bytes;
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
        impl.post(Impl::Job{Impl::Job::Kind::Trim, Impl::kNoSpan, 0, nullptr, false, {}});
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
        if (region_->mapped_bytes() > static_cast<std::size_t>(acquired_count_) * slot_bytes_) {
            if (acquired_count_ == 0 && floor_slots_ == 0) { region_->release_reserve(); }
            region_->release_above_limit();
        }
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

void ElasticPrefixPool::sync_spans() noexcept {
    if (!region_) {
        spans_.clear();
        return;
    }
    try {
        spans_ = region_->mapped_spans();
    } catch (...) {
        // Keep last-known spans if allocation fails.
    }
}

void ElasticPrefixPool::prefetch_range_async(std::size_t byte_offset,
                                             std::size_t byte_len) noexcept {
    if (byte_len == 0 || !region_ || byte_offset >= total_bytes_) { return; }
    const std::size_t clamped_len = std::min(byte_len, total_bytes_ - byte_offset);
    const std::uint32_t begin_g   = static_cast<std::uint32_t>(byte_offset / granule_bytes_);
    const std::uint32_t end_g =
        static_cast<std::uint32_t>((byte_offset + clamped_len + granule_bytes_ - 1) / granule_bytes_);
    region_->prefetch_range_async(begin_g, end_g - begin_g);
}

void ElasticPrefixPool::prefetch_granules_async(std::span<const std::uint32_t> granules) noexcept {
    if (granules.empty() || !region_) { return; }
    region_->prefetch_granules_async(granules);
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

    struct Run {
        std::uint32_t first_g = 0;
        std::uint32_t count   = 0;
    };
    std::vector<Run> acquired_runs;
    const auto rollback = [&]() noexcept {
        for (auto it = acquired_runs.rbegin(); it != acquired_runs.rend(); ++it) {
            region_->release_granule_range(it->first_g, it->count);
        }
        region_->set_entitled_pages(active_count_);
        region_->release_above_limit();
        sync_spans();
    };
    try {
        std::size_t g = begin_g;
        while (g < end_g) {
            if (active_[g] != 0) {
                ++g;
                continue;
            }
            std::size_t run_end = g;
            while (run_end < end_g && active_[run_end] == 0) { ++run_end; }
            const std::uint32_t first = static_cast<std::uint32_t>(g);
            const std::uint32_t cnt   = static_cast<std::uint32_t>(run_end - g);
            region_->acquire_granule_range(first, cnt);
            acquired_runs.push_back(Run{first, cnt});
            g = run_end;
        }
        peak_bytes_ = std::max(peak_bytes_, region_->mapped_bytes());
    } catch (const DeviceOutOfMemory&) {
        rollback();
        return false;
    } catch (...) {
        rollback();
        throw;
    }
    for (const Run& r : acquired_runs) {
        for (std::uint32_t g = r.first_g; g < r.first_g + r.count; ++g) { active_[g] = 1; }
    }
    active_count_ = needed;
    sync_spans();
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
    std::sort(missing.begin(), missing.end());
    const std::uint32_t needed = active_count_ + static_cast<std::uint32_t>(missing.size());
    if (!region_->try_entitle(needed)) { return false; }
    const auto rollback = [&]() noexcept {
        region_->set_entitled_pages(active_count_);
        region_->release_above_limit();
        sync_spans();
    };
    try {
        region_->acquire_granules(missing);
        peak_bytes_ = std::max(peak_bytes_, region_->mapped_bytes());
    } catch (const DeviceOutOfMemory&) {
        rollback();
        return false;
    } catch (...) {
        rollback();
        throw;
    }
    for (const std::uint32_t g : missing) { active_[g] = 1; }
    active_count_ = needed;
    sync_spans();
    return true;
}

void ElasticPrefixPool::release_granules(std::span<const std::uint32_t> granules) noexcept {
    if (!region_ || granules.empty()) { return; }
    std::vector<std::uint32_t> to_release;
    to_release.reserve(granules.size());
    for (const std::uint32_t g : granules) {
        if (g >= granules_ || active_[g] == 0) { continue; }
        active_[g] = 0;
        --active_count_;
        to_release.push_back(g);
    }
    if (!to_release.empty()) {
        region_->release_granules(to_release);
        region_->set_entitled_pages(active_count_);
        region_->release_above_limit();
        sync_spans();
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
    std::vector<std::uint32_t> to_release;
    for (std::uint32_t g = 0; g < granules_; ++g) {
        if (active_[g] != 0 && keep[g] == 0) {
            active_[g] = 0;
            --active_count_;
            to_release.push_back(g);
        }
    }
    if (!to_release.empty()) {
        region_->release_granules(to_release);
        region_->set_entitled_pages(active_count_);
        region_->release_above_limit();
        sync_spans();
    }
}

void ElasticPrefixPool::release_range_above(std::size_t byte_offset, std::size_t span_bytes,
                                            std::size_t keep_bytes) noexcept {
    if (!region_ || span_bytes == 0 || byte_offset >= total_bytes_) { return; }
    const std::size_t clamped_span = std::min(span_bytes, total_bytes_ - byte_offset);
    const std::size_t clamped_keep = std::min(keep_bytes, clamped_span);
    const std::size_t keep_end_g =
        clamped_keep == 0
            ? (byte_offset / granule_bytes_)
            : ((byte_offset + clamped_keep + granule_bytes_ - 1) / granule_bytes_);
    const std::size_t span_end_g =
        (byte_offset + clamped_span + granule_bytes_ - 1) / granule_bytes_;
    std::vector<std::uint32_t> to_release;
    for (std::size_t g = keep_end_g; g < span_end_g; ++g) {
        if (active_[g] == 0) { continue; }
        active_[g] = 0;
        --active_count_;
        to_release.push_back(static_cast<std::uint32_t>(g));
    }
    if (!to_release.empty()) {
        region_->release_granules(to_release);
        region_->set_entitled_pages(active_count_);
        region_->release_above_limit();
        sync_spans();
    }
}

void ElasticPrefixPool::release_range(std::size_t byte_offset, std::size_t byte_len) noexcept {
    release_range_above(byte_offset, byte_len, 0);
}

void ElasticPrefixPool::release_all() noexcept {
    if (!region_) { return; }
    if (active_count_ == 0) {
        if (region_->mapped_bytes() > 0) {
            region_->set_entitled_pages(0);
            region_->release_reserve();
            region_->release_above_limit();
            sync_spans();
        }
        return;
    }
    std::vector<std::uint32_t> to_release;
    to_release.reserve(active_count_);
    for (std::uint32_t g = 0; g < granules_; ++g) {
        if (active_[g] == 0) { continue; }
        active_[g] = 0;
        to_release.push_back(g);
    }
    region_->release_granules(to_release);
    active_count_ = 0;
    region_->set_entitled_pages(0);
    region_->release_reserve();
    region_->release_above_limit();
    sync_spans();
}

void ElasticPrefixPool::flush_releases() {
    if (region_) {
        region_->wait_idle();
        region_->shrink_partial_spans();
        if (region_->mapped_bytes() > static_cast<std::size_t>(active_count_) * granule_bytes_) {
            region_->release_above_limit();
            if (active_count_ == 0) { region_->release_reserve(); }
        }
        region_->flush_reserve_release();
        region_->wait_idle();
        sync_spans();
    }
}

} // namespace sinfer
