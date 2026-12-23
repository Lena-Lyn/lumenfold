#pragma once

#include "core/device.h"

#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace sinfer::family::detail {

struct VisionOutputCacheKey {
    std::array<std::uint8_t, 32> content_digest{};
    std::uint64_t model_digest   = 0;
    std::uint8_t modality         = 0;
    std::int32_t grid_t           = 0;
    std::int32_t grid_h           = 0;
    std::int32_t grid_w           = 0;
    std::uint64_t patch_count     = 0;
    std::uint64_t merged_count    = 0;
    std::int32_t output_hidden    = 0;
    std::int32_t deepstack_layers = 0;
    std::uint64_t timestamps_hash = 0;

    bool operator==(const VisionOutputCacheKey& other) const noexcept {
        return content_digest == other.content_digest && model_digest == other.model_digest &&
               modality == other.modality &&
               grid_t == other.grid_t && grid_h == other.grid_h && grid_w == other.grid_w &&
               patch_count == other.patch_count && merged_count == other.merged_count &&
               output_hidden == other.output_hidden &&
               deepstack_layers == other.deepstack_layers &&
               timestamps_hash == other.timestamps_hash;
    }
};

struct VisionOutputCacheKeyHash {
    std::size_t operator()(const VisionOutputCacheKey& key) const noexcept {
        std::uint64_t h = 0xcbf29ce484222325ULL;
        const auto mix = [&](std::uint64_t v) noexcept {
            h ^= v;
            h *= 0x100000001b3ULL;
        };
        for (std::size_t i = 0; i < 4; ++i) {
            std::uint64_t word = 0;
            std::memcpy(&word, key.content_digest.data() + i * 8, sizeof(word));
            mix(word);
        }
        mix(key.model_digest);
        mix(static_cast<std::uint64_t>(key.modality));
        mix(static_cast<std::uint32_t>(key.grid_t));
        mix(static_cast<std::uint32_t>(key.grid_h));
        mix(static_cast<std::uint32_t>(key.grid_w));
        mix(key.patch_count);
        mix(key.merged_count);
        mix(static_cast<std::uint32_t>(key.output_hidden));
        mix(static_cast<std::uint32_t>(key.deepstack_layers));
        mix(key.timestamps_hash);
        return static_cast<std::size_t>(h ^ (h >> 33));
    }
};

/// Host-RAM LRU cache of encoded ViT output tensors indexed by image digest and grid geometry.
/// Lets requests with non-matching text prefixes (e.g., background helpers with altered tools)
/// skip re-running the vision transformer on unchanged history images.
class VisionOutputCache {
public:
    using Payload = std::shared_ptr<const std::vector<std::byte>>;

    explicit VisionOutputCache(std::size_t capacity_bytes = default_capacity_bytes())
        : capacity_bytes_(capacity_bytes) {}

    [[nodiscard]] static std::size_t default_capacity_bytes() noexcept {
        const char* raw = std::getenv("LUMENFOLD_VISION_OUTPUT_CACHE_MIB");
        if (raw == nullptr || *raw == '\0') { return 256ULL << 20; }
        if (raw[0] == '-' || raw[0] == '+') {
            std::fprintf(stderr, "vision-output-cache: invalid LUMENFOLD_VISION_OUTPUT_CACHE_MIB='%s' "
                                 "(must be nonnegative integer MiB); using 256 MiB\n", raw);
            return 256ULL << 20;
        }
        errno                  = 0;
        char* end              = nullptr;
        const unsigned long long v = std::strtoull(raw, &end, 10);
        if (end == raw || *end != '\0' || errno == ERANGE ||
            v > (std::numeric_limits<std::size_t>::max() >> 20)) {
            std::fprintf(stderr, "vision-output-cache: invalid LUMENFOLD_VISION_OUTPUT_CACHE_MIB='%s'; "
                                 "using 256 MiB\n", raw);
            return 256ULL << 20;
        }
        return static_cast<std::size_t>(v) << 20;
    }

    [[nodiscard]] bool enabled() const noexcept { return capacity_bytes_ != 0; }
    [[nodiscard]] std::size_t capacity_bytes() const noexcept { return capacity_bytes_; }
    [[nodiscard]] std::size_t used_bytes() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return used_bytes_;
    }
    [[nodiscard]] std::uint64_t hits() const noexcept { return hits_.load(std::memory_order_relaxed); }
    [[nodiscard]] std::uint64_t misses() const noexcept { return misses_.load(std::memory_order_relaxed); }
    [[nodiscard]] std::uint64_t oversize_drops() const noexcept {
        return oversize_drops_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] std::uint64_t evictions() const noexcept { return evictions_.load(std::memory_order_relaxed); }

    [[nodiscard]] Payload lookup(const VisionOutputCacheKey& key, void* device_dst,
                                 std::size_t expected_bytes, cudaStream_t stream) {
        if (capacity_bytes_ == 0 || device_dst == nullptr || expected_bytes == 0) { return {}; }
        Payload payload;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            const auto it = map_.find(key);
            if (it == map_.end() || !it->second.payload ||
                it->second.payload->size() != expected_bytes) {
                misses_.fetch_add(1, std::memory_order_relaxed);
                return {};
            }
            lru_.splice(lru_.begin(), lru_, it->second.lru_it);
            payload = it->second.payload;
            hits_.fetch_add(1, std::memory_order_relaxed);
        }
        CUDA_CHECK(cudaMemcpyAsync(device_dst, payload->data(), payload->size(),
                                   cudaMemcpyHostToDevice, stream));
        return payload;
    }

    void insert(const VisionOutputCacheKey& key, const void* device_src, std::size_t bytes,
                cudaStream_t stream) {
        if (capacity_bytes_ == 0 || device_src == nullptr || bytes == 0) { return; }
        if (bytes > capacity_bytes_ / 4) {
            const auto drops = oversize_drops_.fetch_add(1, std::memory_order_relaxed) + 1;
            if (drops == 1 || (drops % 32 == 0)) {
                std::fprintf(stderr,
                             "vision-output-cache: dropped oversize item (%zu bytes > cap/4 %zu bytes, drop #%llu)\n",
                             bytes, capacity_bytes_ / 4, static_cast<unsigned long long>(drops));
            }
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            const auto it = map_.find(key);
            if (it != map_.end() && it->second.payload && it->second.payload->size() == bytes) {
                return;
            }
        }
        auto buf = std::make_shared<std::vector<std::byte>>(bytes);
        CUDA_CHECK(cudaMemcpyAsync(buf->data(), device_src, bytes, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::lock_guard<std::mutex> lock(mutex_);
        if (const auto existing = map_.find(key); existing != map_.end()) {
            used_bytes_ -= existing->second.payload ? existing->second.payload->size() : 0;
            lru_.erase(existing->second.lru_it);
            map_.erase(existing);
        }
        while (used_bytes_ + bytes > capacity_bytes_ && !lru_.empty()) {
            const auto victim_key = lru_.back();
            lru_.pop_back();
            const auto victim = map_.find(victim_key);
            if (victim != map_.end()) {
                used_bytes_ -= victim->second.payload ? victim->second.payload->size() : 0;
                map_.erase(victim);
                evictions_.fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (used_bytes_ + bytes > capacity_bytes_) { return; }
        lru_.push_front(key);
        map_.emplace(key, Entry{std::move(buf), lru_.begin()});
        used_bytes_ += bytes;
    }

private:
    struct Entry {
        Payload payload;
        std::list<VisionOutputCacheKey>::iterator lru_it;
    };

    mutable std::mutex mutex_;
    std::size_t capacity_bytes_ = 0;
    std::size_t used_bytes_     = 0;
    std::atomic<std::uint64_t> hits_{0};
    std::atomic<std::uint64_t> misses_{0};
    std::atomic<std::uint64_t> oversize_drops_{0};
    std::atomic<std::uint64_t> evictions_{0};
    std::list<VisionOutputCacheKey> lru_;
    std::unordered_map<VisionOutputCacheKey, Entry, VisionOutputCacheKeyHash> map_;
};

} // namespace sinfer::family::detail
