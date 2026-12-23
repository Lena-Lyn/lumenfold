// Directory of KV-tier objects backed by parallel 4 KiB-aligned O_DIRECT I/O
// (with automatic buffered pread/pwrite fallback when O_DIRECT is unsupported),
// xxHash64 integrity verification (adapted from jesdga95/basalt MIT), and an
// in-memory LRU index enforcing the configured disk byte budget.
#include "family/impl/kv_tier/file_store.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <filesystem>
#include <list>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace sinfer::family::detail {
namespace {

constexpr char kMagicV1[4]              = {'S', 'G', 'K', '1'};
constexpr char kMagicV2[4]              = {'S', 'G', 'K', '2'};
constexpr std::size_t kSectorBytes      = 4096;
constexpr std::size_t kHeaderV1Bytes    = 24;
constexpr std::size_t kHeaderV2Bytes    = 4096;
constexpr std::size_t kIoChunkBytes     = std::size_t{4} << 20; // 4 MiB aligned staging window
constexpr std::uint64_t kHeaderHashSeed = 0x4C465F4B5632ULL;

constexpr std::uint64_t kPrime64_1 = 0x9E3779B185EBCA87ULL;
constexpr std::uint64_t kPrime64_2 = 0xC2B2AE3D27D4EB4FULL;
constexpr std::uint64_t kPrime64_3 = 0x165667B19E3779F9ULL;
constexpr std::uint64_t kPrime64_4 = 0x85EBCA77C2B2AE63ULL;
constexpr std::uint64_t kPrime64_5 = 0x27D4EB2F165667C5ULL;

[[nodiscard]] constexpr std::size_t align_up_sector(std::size_t bytes) noexcept {
    return ((bytes + kSectorBytes - 1) / kSectorBytes) * kSectorBytes;
}

[[nodiscard]] constexpr std::uint64_t disk_bytes_for(std::uint64_t payload_bytes) noexcept {
    const std::uint64_t padded =
        ((payload_bytes + kSectorBytes - 1) / kSectorBytes) * kSectorBytes;
    return static_cast<std::uint64_t>(kHeaderV2Bytes) + padded;
}

[[nodiscard]] std::uint32_t load_u32_le(const std::uint8_t* src) noexcept {
    return static_cast<std::uint32_t>(src[0]) |
           (static_cast<std::uint32_t>(src[1]) << 8) |
           (static_cast<std::uint32_t>(src[2]) << 16) |
           (static_cast<std::uint32_t>(src[3]) << 24);
}

[[nodiscard]] std::uint64_t load_u64_le(const std::uint8_t* src) noexcept {
    std::uint64_t value = 0;
    for (int i = 0; i < 8; ++i) {
        value |= static_cast<std::uint64_t>(src[i]) << (8 * i);
    }
    return value;
}

void store_u32_le(std::uint8_t* dst, std::uint32_t value) noexcept {
    for (int i = 0; i < 4; ++i) { dst[i] = static_cast<std::uint8_t>(value >> (8 * i)); }
}

void store_u64_le(std::uint8_t* dst, std::uint64_t value) noexcept {
    for (int i = 0; i < 8; ++i) { dst[i] = static_cast<std::uint8_t>(value >> (8 * i)); }
}

[[nodiscard]] constexpr std::uint64_t rotl64(std::uint64_t x, int r) noexcept {
    return (x << r) | (x >> (64 - r));
}

[[nodiscard]] constexpr std::uint64_t xxh64_round(std::uint64_t acc, std::uint64_t input) noexcept {
    acc += input * kPrime64_2;
    acc = rotl64(acc, 31);
    acc *= kPrime64_1;
    return acc;
}

[[nodiscard]] constexpr std::uint64_t xxh64_merge_round(std::uint64_t acc,
                                                        std::uint64_t val) noexcept {
    val = xxh64_round(0, val);
    acc ^= val;
    acc = acc * kPrime64_1 + kPrime64_4;
    return acc;
}

[[nodiscard]] std::uint64_t xxh64(const void* data, std::size_t len,
                                  std::uint64_t seed = 0) noexcept {
    const auto* p   = static_cast<const std::uint8_t*>(data);
    const auto* end = p + len;
    std::uint64_t h64 = 0;
    if (len >= 32) {
        const auto* const limit = end - 32;
        std::uint64_t v1        = seed + kPrime64_1 + kPrime64_2;
        std::uint64_t v2        = seed + kPrime64_2;
        std::uint64_t v3        = seed;
        std::uint64_t v4        = seed - kPrime64_1;
        do {
            v1 = xxh64_round(v1, load_u64_le(p + 0));
            v2 = xxh64_round(v2, load_u64_le(p + 8));
            v3 = xxh64_round(v3, load_u64_le(p + 16));
            v4 = xxh64_round(v4, load_u64_le(p + 24));
            p += 32;
        } while (p <= limit);
        h64 = rotl64(v1, 1) + rotl64(v2, 7) + rotl64(v3, 12) + rotl64(v4, 18);
        h64 = xxh64_merge_round(h64, v1);
        h64 = xxh64_merge_round(h64, v2);
        h64 = xxh64_merge_round(h64, v3);
        h64 = xxh64_merge_round(h64, v4);
    } else {
        h64 = seed + kPrime64_5;
    }
    h64 += static_cast<std::uint64_t>(len);
    while (p + 8 <= end) {
        h64 ^= xxh64_round(0, load_u64_le(p));
        h64 = rotl64(h64, 27) * kPrime64_1 + kPrime64_4;
        p += 8;
    }
    if (p + 4 <= end) {
        h64 ^= static_cast<std::uint64_t>(load_u32_le(p)) * kPrime64_1;
        h64 = rotl64(h64, 23) * kPrime64_2 + kPrime64_3;
        p += 4;
    }
    while (p < end) {
        h64 ^= static_cast<std::uint64_t>(*p) * kPrime64_5;
        h64 = rotl64(h64, 11) * kPrime64_1;
        ++p;
    }
    h64 ^= h64 >> 33;
    h64 *= kPrime64_2;
    h64 ^= h64 >> 29;
    h64 *= kPrime64_3;
    h64 ^= h64 >> 32;
    return h64;
}

class AlignedBuffer {
public:
    AlignedBuffer() = default;
    ~AlignedBuffer() { std::free(ptr_); }

    AlignedBuffer(const AlignedBuffer&)            = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    std::uint8_t* ensure(std::size_t bytes) {
        const std::size_t needed = std::max(kSectorBytes, align_up_sector(bytes));
        if (needed <= capacity_) { return ptr_; }
        void* fresh = nullptr;
        if (::posix_memalign(&fresh, kSectorBytes, needed) != 0 || fresh == nullptr) {
            throw std::bad_alloc();
        }
        std::free(ptr_);
        ptr_      = static_cast<std::uint8_t*>(fresh);
        capacity_ = needed;
        return ptr_;
    }

private:
    std::uint8_t* ptr_    = nullptr;
    std::size_t capacity_ = 0;
};

[[nodiscard]] std::uint8_t* thread_staging_buffer(std::size_t bytes) {
    thread_local AlignedBuffer buffer;
    return buffer.ensure(bytes);
}

struct ScopedFd {
    int fd = -1;
    ~ScopedFd() {
        if (fd >= 0) { ::close(fd); }
    }
    ScopedFd()                           = default;
    explicit ScopedFd(int f) noexcept : fd(f) {}
    ScopedFd(const ScopedFd&)            = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
    void reset(int f = -1) noexcept {
        if (fd >= 0) { ::close(fd); }
        fd = f;
    }
};

struct DirectIoTracker {
    std::atomic<bool> supported{
#ifdef O_DIRECT
        true
#else
        false
#endif
    };
    std::atomic<bool> observed{false};
    std::atomic<std::uint64_t> fallbacks{0};
    std::atomic<std::uint32_t> consecutive_einval{0};

    void record_success() noexcept {
        observed.store(true, std::memory_order_relaxed);
        consecutive_einval.store(0, std::memory_order_relaxed);
    }

    void record_fallback(const char* op, const char* path, int err_code, bool open_level) noexcept {
        const std::uint64_t n = fallbacks.fetch_add(1, std::memory_order_relaxed) + 1;
        const std::uint32_t consec =
            consecutive_einval.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n <= 4 || (n & (n - 1)) == 0) {
            std::fprintf(stderr,
                         "disk prefix cache: O_DIRECT fallback #%llu on %s (%s, errno=%d: %s, consec=%u)\n",
                         static_cast<unsigned long long>(n), op, path, err_code,
                         std::strerror(err_code), consec);
        }
        // Only disable O_DIRECT after sustained consecutive failures (never on one file/offset EINVAL).
        if ((open_level && consec >= 4U) || consec >= 8U) {
            if (supported.exchange(false, std::memory_order_relaxed)) {
                std::fprintf(stderr,
                             "disk prefix cache: disabling O_DIRECT after %u consecutive fallback errors\n",
                             consec);
            }
        }
    }
};

[[nodiscard]] bool open_for_read(const std::filesystem::path& path, ScopedFd& out, bool try_direct,
                                 bool& used_direct, DirectIoTracker* tracker = nullptr) {
    used_direct = false;
#ifdef O_DIRECT
    if (try_direct) {
        const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (fd >= 0) {
            out.reset(fd);
            used_direct = true;
            return true;
        }
        if (errno != EINVAL && errno != EOPNOTSUPP) { return false; }
        if (tracker) { tracker->record_fallback("open_read", path.c_str(), errno, true); }
    }
#else
    (void)try_direct;
    (void)tracker;
#endif
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) { return false; }
    out.reset(fd);
    return true;
}

[[nodiscard]] bool open_for_write(const std::string& path, ScopedFd& out, bool try_direct,
                                  bool& used_direct, DirectIoTracker* tracker = nullptr) {
    used_direct = false;
#ifdef O_DIRECT
    if (try_direct) {
        const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_DIRECT | O_CLOEXEC, 0644);
        if (fd >= 0) {
            out.reset(fd);
            used_direct = true;
            return true;
        }
        if (errno != EINVAL && errno != EOPNOTSUPP) { return false; }
        if (tracker) { tracker->record_fallback("open_write", path.c_str(), errno, true); }
    }
#else
    (void)try_direct;
    (void)tracker;
#endif
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) { return false; }
    out.reset(fd);
    return true;
}

enum class IoStatus { Ok, DirectUnsupported, LegacyUnaligned, Failed };

[[nodiscard]] IoStatus pwrite_all(int fd, const void* buf, std::size_t bytes,
                                  std::uint64_t offset) noexcept {
    const auto* src         = static_cast<const std::uint8_t*>(buf);
    std::size_t written_sum = 0;
    while (written_sum < bytes) {
        const ssize_t n = ::pwrite(fd, src + written_sum, bytes - written_sum,
                                   static_cast<off_t>(offset + written_sum));
        if (n < 0) {
            if (errno == EINTR) { continue; }
            if (errno == EINVAL) { return IoStatus::DirectUnsupported; }
            return IoStatus::Failed;
        }
        if (n == 0) { return IoStatus::Failed; }
        written_sum += static_cast<std::size_t>(n);
    }
    return IoStatus::Ok;
}

[[nodiscard]] IoStatus pread_all(int fd, void* buf, std::size_t bytes, std::uint64_t offset,
                                 std::size_t* out_read = nullptr) noexcept {
    auto* dst            = static_cast<std::uint8_t*>(buf);
    std::size_t read_sum = 0;
    while (read_sum < bytes) {
        const ssize_t n =
            ::pread(fd, dst + read_sum, bytes - read_sum, static_cast<off_t>(offset + read_sum));
        if (n < 0) {
            if (errno == EINTR) { continue; }
            if (errno == EINVAL) { return IoStatus::DirectUnsupported; }
            return IoStatus::Failed;
        }
        if (n == 0) { break; }
        read_sum += static_cast<std::size_t>(n);
    }
    if (out_read) { *out_read = read_sum; }
    return read_sum == bytes ? IoStatus::Ok : IoStatus::Failed;
}

[[nodiscard]] std::string hex_key(const kvtier::Key& key) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(32, '0');
    for (int i = 0; i < 16; ++i) {
        const std::uint8_t byte                  = key.bytes[static_cast<std::size_t>(i)];
        out[static_cast<std::size_t>(i * 2)]     = kHex[byte >> 4];
        out[static_cast<std::size_t>(i * 2 + 1)] = kHex[byte & 0x0f];
    }
    return out;
}

[[nodiscard]] bool parse_hex_key(std::string_view name, kvtier::Key& out) noexcept {
    if (name.size() != 32) { return false; }
    const auto nibble = [](char c) noexcept -> int {
        if (c >= '0' && c <= '9') { return c - '0'; }
        if (c >= 'a' && c <= 'f') { return 10 + (c - 'a'); }
        if (c >= 'A' && c <= 'F') { return 10 + (c - 'A'); }
        return -1;
    };
    for (int i = 0; i < 16; ++i) {
        const int hi = nibble(name[static_cast<std::size_t>(i * 2)]);
        const int lo = nibble(name[static_cast<std::size_t>(i * 2 + 1)]);
        if (hi < 0 || lo < 0) { return false; }
        out.bytes[static_cast<std::size_t>(i)] = static_cast<std::uint8_t>((hi << 4) | lo);
    }
    return true;
}

[[nodiscard]] std::filesystem::path object_path(const std::filesystem::path& root,
                                                const kvtier::Key& key) {
    return root / "obj" / hex_key(key);
}

void encode_header_v2(std::uint8_t* header, const kvtier::ObjectRef& object,
                      std::uint64_t payload_hash) noexcept {
    std::memset(header, 0, kHeaderV2Bytes);
    std::memcpy(header, kMagicV2, sizeof(kMagicV2));
    header[4] = static_cast<std::uint8_t>(object.kind);
    store_u32_le(header + 8, object.first_token);
    store_u32_le(header + 12, object.tokens);
    store_u64_le(header + 16, object.bytes);
    store_u64_le(header + 24, payload_hash);
    const std::uint64_t header_hash = xxh64(header, 32, kHeaderHashSeed);
    store_u64_le(header + 32, header_hash);
}

[[nodiscard]] bool decode_header_v2(const std::uint8_t* header, kvtier::ObjectRef& object,
                                    std::uint64_t& payload_hash) noexcept {
    if (std::memcmp(header, kMagicV2, sizeof(kMagicV2)) != 0) { return false; }
    const std::uint64_t expected_header_hash = load_u64_le(header + 32);
    if (xxh64(header, 32, kHeaderHashSeed) != expected_header_hash) { return false; }
    object.kind        = static_cast<kvtier::Kind>(header[4]);
    object.first_token = load_u32_le(header + 8);
    object.tokens      = load_u32_le(header + 12);
    object.bytes       = load_u64_le(header + 16);
    payload_hash       = load_u64_le(header + 24);
    return true;
}

[[nodiscard]] bool decode_header_v1(const std::uint8_t* header, kvtier::ObjectRef& object) noexcept {
    if (std::memcmp(header, kMagicV1, sizeof(kMagicV1)) != 0) { return false; }
    object.kind        = static_cast<kvtier::Kind>(header[4]);
    object.first_token = load_u32_le(header + 8);
    object.tokens      = load_u32_le(header + 12);
    object.bytes       = load_u64_le(header + 16);
    return true;
}

[[nodiscard]] bool inspect_existing_file(const std::filesystem::path& path, const kvtier::Key& key,
                                         kvtier::ObjectRef& out_ref,
                                         std::uint64_t& out_disk_bytes) noexcept {
    struct stat st {};
    if (::stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
        return false;
    }
    const auto file_size = static_cast<std::uint64_t>(st.st_size);
    if (file_size < kHeaderV1Bytes) { return false; }
    ScopedFd fd;
    bool used_direct = false;
    if (!open_for_read(path, fd, false, used_direct)) { return false; }
    std::array<std::uint8_t, 64> buf{};
    std::size_t got = 0;
    (void)pread_all(fd.fd, buf.data(), std::min<std::size_t>(file_size, buf.size()), 0, &got);
    if (got < kHeaderV1Bytes) { return false; }

    out_ref.key = key;
    if (got >= 40 && std::memcmp(buf.data(), kMagicV2, sizeof(kMagicV2)) == 0) {
        std::uint64_t payload_hash = 0;
        if (!decode_header_v2(buf.data(), out_ref, payload_hash)) { return false; }
        const std::uint64_t expected_size = disk_bytes_for(out_ref.bytes);
        if (file_size < expected_size) { return false; }
        out_disk_bytes = file_size;
        return true;
    }
    if (decode_header_v1(buf.data(), out_ref)) {
        if (file_size < kHeaderV1Bytes + out_ref.bytes) { return false; }
        out_disk_bytes = file_size;
        return true;
    }
    return false;
}

[[nodiscard]] bool write_object_temp_file(const std::filesystem::path& final_path,
                                          std::string& out_temp_path,
                                          const kvtier::ObjectRef& object, const kvtier::Span& span,
                                          std::uint64_t temp_id, bool try_direct,
                                          DirectIoTracker& direct_tracker,
                                          bool& out_used_direct) {
    out_temp_path.clear();
    if (span.data == nullptr && object.bytes != 0) { return false; }
    if (span.bytes < object.bytes) { return false; }

    const std::uint64_t payload_hash =
        object.bytes == 0 ? xxh64(nullptr, 0, 0) : xxh64(span.data, object.bytes, 0);
    const std::string temp_path =
        final_path.string() + ".partial." + std::to_string(temp_id);
    const auto cleanup_temp = [&] {
        std::error_code ignored;
        std::filesystem::remove(temp_path, ignored);
    };

    const auto write_pass = [&](bool attempt_direct) -> IoStatus {
        ScopedFd fd;
        bool opened_direct = false;
        if (!open_for_write(temp_path, fd, attempt_direct, opened_direct, &direct_tracker)) {
            return IoStatus::Failed;
        }
        out_used_direct = opened_direct;

        const std::size_t total_payload = static_cast<std::size_t>(object.bytes);
        const std::size_t total_padded  = align_up_sector(total_payload);

        // Fast small/single-buffer path: coalesce 4 KiB header + aligned payload into 1 pwrite
        // when the payload fits within the 4 MiB staging window.
        if (kHeaderV2Bytes + total_padded <= kIoChunkBytes) {
            const std::size_t write_len = kHeaderV2Bytes + total_padded;
            std::uint8_t* stage         = thread_staging_buffer(write_len);
            encode_header_v2(stage, object, payload_hash);
            if (total_payload != 0) {
                std::memcpy(stage + kHeaderV2Bytes, span.data, total_payload);
            }
            if (total_padded > total_payload) {
                std::memset(stage + kHeaderV2Bytes + total_payload, 0,
                            total_padded - total_payload);
            }
            const IoStatus st = pwrite_all(fd.fd, stage, write_len, 0);
            if (st != IoStatus::Ok) { return st; }
            return IoStatus::Ok;
        }

        // Write aligned 4 KiB header first.
        std::uint8_t* hdr = thread_staging_buffer(kHeaderV2Bytes);
        encode_header_v2(hdr, object, payload_hash);
        if (const IoStatus st = pwrite_all(fd.fd, hdr, kHeaderV2Bytes, 0); st != IoStatus::Ok) {
            return st;
        }

        // Zero-copy O_DIRECT path when caller Span is already 4 KiB aligned in address and size.
        const auto ptr_addr = reinterpret_cast<std::uintptr_t>(span.data);
        if ((ptr_addr % kSectorBytes) == 0 && (total_payload % kSectorBytes) == 0) {
            const IoStatus st = pwrite_all(fd.fd, span.data, total_payload, kHeaderV2Bytes);
            if (st != IoStatus::Ok) { return st; }
            return IoStatus::Ok;
        }

        // Chunked 4 KiB-aligned staging path for large unaligned caller spans.
        std::uint8_t* stage      = thread_staging_buffer(kIoChunkBytes);
        const auto* src          = static_cast<const std::uint8_t*>(span.data);
        std::size_t done         = 0;
        std::uint64_t file_off   = kHeaderV2Bytes;
        while (done < total_payload) {
            const std::size_t chunk        = std::min(kIoChunkBytes, total_payload - done);
            const std::size_t padded_chunk = align_up_sector(chunk);
            std::memcpy(stage, src + done, chunk);
            if (padded_chunk > chunk) { std::memset(stage + chunk, 0, padded_chunk - chunk); }
            const IoStatus st = pwrite_all(fd.fd, stage, padded_chunk, file_off);
            if (st != IoStatus::Ok) { return st; }
            done += chunk;
            file_off += padded_chunk;
        }
        return IoStatus::Ok;
    };

    IoStatus st = write_pass(try_direct);
    if (st == IoStatus::DirectUnsupported) {
        direct_tracker.record_fallback("pwrite", temp_path.c_str(), EINVAL, false);
        out_used_direct = false;
        st              = write_pass(false);
    } else if (st == IoStatus::Ok && out_used_direct) {
        direct_tracker.record_success();
    }
    if (st != IoStatus::Ok) {
        cleanup_temp();
        return false;
    }

    out_temp_path = temp_path;
    return true;
}

[[nodiscard]] bool read_object_file(const std::filesystem::path& path,
                                    const kvtier::ObjectRef& wanted, const kvtier::Span& span,
                                    bool try_direct, DirectIoTracker& direct_tracker,
                                    bool& out_corrupted) {
    out_corrupted = false;
    if (span.data == nullptr && wanted.bytes != 0) { return false; }
    if (span.bytes < wanted.bytes) { return false; }

    bool used_direct_ok = false;
    const auto read_pass = [&](bool attempt_direct) -> IoStatus {
        ScopedFd fd;
        bool opened_direct = false;
        if (!open_for_read(path, fd, attempt_direct, opened_direct, &direct_tracker)) {
            if (errno == ENOENT || errno == ENOTDIR) { out_corrupted = true; }
            return IoStatus::Failed;
        }
        used_direct_ok = opened_direct;

        // First read 4 KiB header sector (or as much as exists for legacy SGK1 files).
        std::uint8_t* hdr  = thread_staging_buffer(kHeaderV2Bytes);
        std::size_t hdr_n  = 0;
        const IoStatus hst = pread_all(fd.fd, hdr, kHeaderV2Bytes, 0, &hdr_n);
        if (hst == IoStatus::DirectUnsupported) { return IoStatus::DirectUnsupported; }

        if (hdr_n >= 40 && std::memcmp(hdr, kMagicV2, sizeof(kMagicV2)) == 0) {
            if (hdr_n < kHeaderV2Bytes) {
                out_corrupted = true;
                return IoStatus::Failed;
            }
            kvtier::ObjectRef stored;
            stored.key                 = wanted.key;
            std::uint64_t payload_hash = 0;
            if (!decode_header_v2(hdr, stored, payload_hash)) {
                out_corrupted = true;
                return IoStatus::Failed;
            }
            if (stored.bytes != wanted.bytes) { return IoStatus::Failed; }
            const std::size_t total_payload = static_cast<std::size_t>(wanted.bytes);
            if (total_payload == 0) {
                if (payload_hash != xxh64(nullptr, 0, 0)) {
                    out_corrupted = true;
                    return IoStatus::Failed;
                }
                return IoStatus::Ok;
            }

            const auto ptr_addr = reinterpret_cast<std::uintptr_t>(span.data);
            if ((ptr_addr % kSectorBytes) == 0 && (total_payload % kSectorBytes) == 0) {
                const IoStatus pst = pread_all(fd.fd, span.data, total_payload, kHeaderV2Bytes);
                if (pst == IoStatus::DirectUnsupported) { return IoStatus::DirectUnsupported; }
                if (pst != IoStatus::Ok) {
                    out_corrupted = true;
                    return IoStatus::Failed;
                }
            } else {
                std::uint8_t* stage    = thread_staging_buffer(kIoChunkBytes);
                auto* dst              = static_cast<std::uint8_t*>(span.data);
                std::size_t done       = 0;
                std::uint64_t file_off = kHeaderV2Bytes;
                while (done < total_payload) {
                    const std::size_t chunk        = std::min(kIoChunkBytes, total_payload - done);
                    const std::size_t padded_chunk = align_up_sector(chunk);
                    std::size_t got                = 0;
                    const IoStatus pst =
                        pread_all(fd.fd, stage, padded_chunk, file_off, &got);
                    if (pst == IoStatus::DirectUnsupported) { return IoStatus::DirectUnsupported; }
                    if (pst != IoStatus::Ok || got < padded_chunk) {
                        out_corrupted = true;
                        return IoStatus::Failed;
                    }
                    std::memcpy(dst + done, stage, chunk);
                    done += chunk;
                    file_off += padded_chunk;
                }
            }

            if (xxh64(span.data, total_payload, 0) != payload_hash) {
                out_corrupted = true;
                return IoStatus::Failed;
            }
            return IoStatus::Ok;
        }

        // Legacy SGK1 fallback (unaligned 24-byte header).
        if (hdr_n < kHeaderV1Bytes) {
            out_corrupted = true;
            return IoStatus::Failed;
        }
        kvtier::ObjectRef stored;
        stored.key = wanted.key;
        if (!decode_header_v1(hdr, stored)) {
            out_corrupted = true;
            return IoStatus::Failed;
        }
        if (stored.bytes != wanted.bytes) { return IoStatus::Failed; }
        if (wanted.bytes == 0) { return IoStatus::Ok; }
        if (opened_direct) {
            // Unaligned offset (24) cannot safely pread under O_DIRECT: retry this single legacy object buffered.
            return IoStatus::LegacyUnaligned;
        }
        const IoStatus pst =
            pread_all(fd.fd, span.data, static_cast<std::size_t>(wanted.bytes), kHeaderV1Bytes);
        if (pst != IoStatus::Ok && pst != IoStatus::DirectUnsupported &&
            pst != IoStatus::LegacyUnaligned) {
            out_corrupted = true;
        }
        return pst;
    };

    IoStatus st = read_pass(try_direct);
    if (st == IoStatus::DirectUnsupported) {
        direct_tracker.record_fallback("pread", path.c_str(), EINVAL, false);
        st = read_pass(false);
    } else if (st == IoStatus::LegacyUnaligned) {
        st = read_pass(false);
    } else if (st == IoStatus::Ok && used_direct_ok) {
        direct_tracker.record_success();
    }
    return st == IoStatus::Ok;
}

} // namespace

struct FileKvStore::Impl {
    struct Entry {
        kvtier::ObjectRef ref;
        std::uint64_t disk_bytes      = 0;
        std::uint32_t active_ops      = 0;
        std::uint64_t generation      = 0;
        std::uint64_t hits            = 0;
        std::uint64_t last_access_seq = 0;
        bool corrupted                = false;
    };

    struct TicketState {
        kvtier::Ticket id = 0;
        bool is_put       = false;
        std::vector<kvtier::ObjectRef> objects;
        std::vector<kvtier::Span> spans;
        std::vector<std::uint8_t> pinned_puts;
        std::atomic<std::size_t> remaining{0};
        std::atomic<bool> failed{false};
        std::atomic<bool> finished{false};
        std::atomic<int> result{SINFER_KVTIER_PENDING};
    };

    struct WorkItem {
        std::shared_ptr<TicketState> ticket;
        std::size_t index = 0;
    };

    Impl(std::filesystem::path root_dir, std::size_t budget_bytes, std::size_t threads)
        : root(std::move(root_dir)), budget_bytes_(budget_bytes) {
        scan_existing_objects();
        std::size_t count = threads;
        if (count == 0) {
            const unsigned hw = std::thread::hardware_concurrency();
            count             = hw == 0 ? 4U : std::clamp<std::size_t>(hw, 4U, 8U);
        }
        workers.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            workers.emplace_back([this] { worker_loop(); });
        }
    }

    ~Impl() {
        {
            std::lock_guard lock(queue_mutex);
            stop = true;
        }
        cv.notify_all();
        for (auto& w : workers) {
            if (w.joinable()) { w.join(); }
        }
    }

    void scan_existing_objects() {
        struct Discovered {
            kvtier::ObjectRef ref;
            std::uint64_t disk_bytes = 0;
            std::filesystem::file_time_type mtime{};
        };
        std::vector<Discovered> items;
        std::error_code ec;
        const auto obj_dir = root / "obj";
        for (std::filesystem::directory_iterator it(obj_dir, ec), end; it != end && !ec;
             it.increment(ec)) {
            if (!it->is_regular_file(ec)) { continue; }
            const std::string name = it->path().filename().string();
            if (name.find(".partial") != std::string::npos) {
                std::filesystem::remove(it->path(), ec);
                continue;
            }
            kvtier::Key key;
            if (!parse_hex_key(name, key)) { continue; }
            kvtier::ObjectRef ref;
            std::uint64_t dbytes = 0;
            if (!inspect_existing_file(it->path(), key, ref, dbytes)) {
                std::error_code rm_ec;
                std::filesystem::remove(it->path(), rm_ec);
                const std::uint64_t c = corrupt_removed_.fetch_add(1, std::memory_order_relaxed) + 1;
                if (c <= 4 || (c & (c - 1)) == 0) {
                    std::fprintf(stderr,
                                 "disk prefix cache: removed corrupt/truncated file #%llu: %s\n",
                                 static_cast<unsigned long long>(c), name.c_str());
                }
                continue;
            }
            const auto mtime = it->last_write_time(ec);
            items.push_back(Discovered{ref, dbytes, mtime});
        }
        std::stable_sort(items.begin(), items.end(), [](const Discovered& a, const Discovered& b) {
            if (a.mtime != b.mtime) { return a.mtime < b.mtime; }
            return std::memcmp(a.ref.key.bytes.data(), b.ref.key.bytes.data(), 16) < 0;
        });

        std::lock_guard lock(index_mutex);
        for (const auto& item : items) {
            auto [it, inserted] = by_key.emplace(item.ref.key, lru.end());
            if (inserted) {
                lru.push_back(Entry{item.ref, item.disk_bytes, 0, ++next_entry_gen, 0, ++next_access_seq, false});
                it->second = std::prev(lru.end());
                used_bytes_ += item.disk_bytes;
            }
        }
        std::vector<kvtier::ObjectRef> evicted;
        evict_over_budget_locked({}, evicted);
    }

    void evict_over_budget_locked(const std::unordered_set<kvtier::Key, kvtier::KeyHash>& pinned,
                                  std::vector<kvtier::ObjectRef>& out_removed) {
        if (budget_bytes_ == 0) { return; }
        // Hit/cost/kind-aware eviction (GDSF-style): shared Chunk objects and frequently hit
        // entries resist eviction against large single-use Boundary files.
        while (used_bytes_ > budget_bytes_) {
            auto victim      = lru.end();
            double best_cost = 0.0;
            for (auto it = lru.begin(); it != lru.end(); ++it) {
                if (it->active_ops > 0 || pinned.contains(it->ref.key)) { continue; }
                const double kind_weight = it->ref.kind == kvtier::Kind::Chunk ? 4.0 : 1.0;
                const double age = static_cast<double>(
                    next_access_seq >= it->last_access_seq ? (next_access_seq - it->last_access_seq + 1) : 1);
                const double size_mib = std::max(0.25, static_cast<double>(it->disk_bytes) / (1024.0 * 1024.0));
                const double score =
                    (kind_weight * static_cast<double>(it->hits + 1)) / (size_mib * age);
                if (victim == lru.end() || score < best_cost - 1e-15 ||
                    (std::fabs(score - best_cost) <= 1e-15 && it->last_access_seq < victim->last_access_seq)) {
                    victim    = it;
                    best_cost = score;
                }
            }
            if (victim == lru.end()) { break; }
            const kvtier::Key victim_key = victim->ref.key;
            const auto p                 = object_path(root, victim_key);
            used_bytes_ -= std::min(used_bytes_, static_cast<std::size_t>(victim->disk_bytes));
            out_removed.push_back(victim->ref);
            std::error_code ignored;
            std::filesystem::remove(p, ignored);
            by_key.erase(victim_key);
            lru.erase(victim);
            evictions_.fetch_add(1, std::memory_order_relaxed);
        }
    }

    void set_budget(std::size_t new_budget) {
        std::vector<kvtier::ObjectRef> evicted;
        {
            std::lock_guard lock(index_mutex);
            budget_bytes_ = new_budget;
            evict_over_budget_locked({}, evicted);
        }
        notify_removed(evicted);
    }

    [[nodiscard]] std::size_t budget() const noexcept {
        std::lock_guard lock(index_mutex);
        return budget_bytes_;
    }

    [[nodiscard]] std::size_t used() const noexcept {
        std::lock_guard lock(index_mutex);
        return used_bytes_;
    }

    [[nodiscard]] std::size_t entries() const noexcept {
        std::lock_guard lock(index_mutex);
        return by_key.size();
    }

    [[nodiscard]] std::vector<std::string> list_keys() const {
        std::vector<std::string> keys;
        {
            std::lock_guard lock(index_mutex);
            keys.reserve(by_key.size());
            for (const auto& [unused_key, entry_it] : by_key) {
                if (!entry_it->corrupted) { keys.push_back(hex_key(entry_it->ref.key)); }
            }
        }
        std::sort(keys.begin(), keys.end());
        return keys;
    }

    [[nodiscard]] bool direct_io() const noexcept {
        return direct_tracker.observed.load(std::memory_order_relaxed) ||
               direct_tracker.supported.load(std::memory_order_relaxed);
    }

    [[nodiscard]] std::uint64_t direct_io_fallbacks() const noexcept {
        return direct_tracker.fallbacks.load(std::memory_order_relaxed);
    }

    [[nodiscard]] std::uint64_t corrupt_removed() const noexcept {
        return corrupt_removed_.load(std::memory_order_relaxed);
    }

    [[nodiscard]] std::uint64_t oversize_rejected() const noexcept {
        return oversize_rejected_.load(std::memory_order_relaxed);
    }

    [[nodiscard]] std::uint64_t evictions() const noexcept {
        return evictions_.load(std::memory_order_relaxed);
    }

    void contains(std::span<const kvtier::ObjectRef> objects, std::span<std::uint8_t> present) {
        std::lock_guard lock(index_mutex);
        for (std::size_t i = 0; i < objects.size() && i < present.size(); ++i) {
            present[i] = 0;
            const auto it = by_key.find(objects[i].key);
            if (it == by_key.end() || it->second->corrupted) { continue; }
            if (it->second->ref.bytes != objects[i].bytes) { continue; }
            present[i] = 1;
        }
    }

    [[nodiscard]] kvtier::Ticket enqueue(bool is_put, std::span<const kvtier::ObjectRef> objects,
                                         std::span<const kvtier::Span> spans) {
        auto ticket        = std::make_shared<TicketState>();
        ticket->is_put     = is_put;
        ticket->objects.assign(objects.begin(), objects.end());
        ticket->spans.assign(spans.begin(), spans.end());
        if (is_put) { ticket->pinned_puts.assign(objects.size(), 0); }
        ticket->remaining.store(objects.size(), std::memory_order_relaxed);

        kvtier::Ticket id = 0;
        {
            std::lock_guard lock(queue_mutex);
            id = next_ticket++;
            if (id == 0) { id = next_ticket++; }
            ticket->id = id;
            tickets.emplace(id, ticket);

            if (objects.empty()) {
                ticket->result.store(SINFER_KVTIER_DONE, std::memory_order_release);
                ticket->finished.store(true, std::memory_order_release);
            } else {
                for (std::size_t i = 0; i < objects.size(); ++i) {
                    work_queue.push_back(WorkItem{ticket, i});
                }
            }
        }
        if (objects.empty()) {
            const kvtier::Listener cb = copy_listener();
            if (cb) {
                try {
                    cb(ticket->objects, ticket->is_put);
                } catch (...) {
                    ticket->result.store(SINFER_KVTIER_FAILED, std::memory_order_release);
                }
            }
            return id;
        }
        cv.notify_all();
        return id;
    }

    [[nodiscard]] int poll(kvtier::Ticket ticket_id) {
        std::lock_guard lock(queue_mutex);
        const auto it = tickets.find(ticket_id);
        if (it == tickets.end()) { return SINFER_KVTIER_FAILED; }
        if (!it->second->finished.load(std::memory_order_acquire)) {
            return SINFER_KVTIER_PENDING;
        }
        const int status = it->second->result.load(std::memory_order_acquire);
        tickets.erase(it);
        return status;
    }

    void erase(std::span<const kvtier::Key> keys) {
        std::vector<kvtier::ObjectRef> removed;
        {
            std::lock_guard lock(index_mutex);
            for (const kvtier::Key& key : keys) {
                const auto it = by_key.find(key);
                if (it != by_key.end()) {
                    const auto entry_it = it->second;
                    used_bytes_ -= std::min(used_bytes_, static_cast<std::size_t>(entry_it->disk_bytes));
                    removed.push_back(entry_it->ref);
                    std::error_code ignored;
                    std::filesystem::remove(object_path(root, key), ignored);
                    lru.erase(entry_it);
                    by_key.erase(it);
                    continue;
                }
                const auto p = object_path(root, key);
                kvtier::ObjectRef fallback;
                std::uint64_t dbytes = 0;
                if (inspect_existing_file(p, key, fallback, dbytes)) {
                    removed.push_back(fallback);
                    std::error_code ignored;
                    std::filesystem::remove(p, ignored);
                }
            }
        }
        notify_removed(removed);
    }

    void set_listener(kvtier::Listener cb) {
        std::lock_guard lock(listener_mutex);
        listener_ = std::move(cb);
    }

private:
    [[nodiscard]] kvtier::Listener copy_listener() const {
        std::lock_guard lock(listener_mutex);
        return listener_;
    }

    void notify_removed(const std::vector<kvtier::ObjectRef>& removed) const {
        if (removed.empty()) { return; }
        const kvtier::Listener cb = copy_listener();
        if (cb) { cb(removed, false); }
    }

    void record_put_locked(const kvtier::ObjectRef& obj, std::uint64_t disk_bytes, bool pin_active) {
        const auto existing = by_key.find(obj.key);
        if (existing != by_key.end()) {
            used_bytes_ -= std::min(used_bytes_, static_cast<std::size_t>(existing->second->disk_bytes));
            existing->second->ref             = obj;
            existing->second->disk_bytes      = disk_bytes;
            existing->second->generation      = ++next_entry_gen;
            existing->second->last_access_seq = ++next_access_seq;
            existing->second->corrupted       = false;
            if (pin_active) { ++existing->second->active_ops; }
            used_bytes_ += static_cast<std::size_t>(disk_bytes);
            lru.splice(lru.end(), lru, existing->second);
        } else {
            lru.push_back(Entry{obj, disk_bytes, pin_active ? 1U : 0U, ++next_entry_gen, 0, ++next_access_seq, false});
            by_key.emplace(obj.key, std::prev(lru.end()));
            used_bytes_ += static_cast<std::size_t>(disk_bytes);
        }
    }

    [[nodiscard]] bool commit_put_temp_file(const std::string& temp_path,
                                            const std::filesystem::path& final_path,
                                            const kvtier::ObjectRef& obj,
                                            std::uint64_t disk_bytes) {
        bool committed = false;
        {
            std::lock_guard lock(index_mutex);
            if (budget_bytes_ == 0 || disk_bytes <= budget_bytes_) {
                std::error_code error;
                std::filesystem::rename(temp_path, final_path, error);
                if (!error) {
                    record_put_locked(obj, disk_bytes, /*pin_active=*/true);
                    committed = true;
                }
            }
        }
        if (!committed) {
            std::error_code ignored;
            std::filesystem::remove(temp_path, ignored);
        }
        return committed;
    }

    void finish_put_budget(const TicketState& ticket) {
        std::vector<kvtier::ObjectRef> evicted;
        {
            std::lock_guard lock(index_mutex);
            std::unordered_set<kvtier::Key, kvtier::KeyHash> keep;
            for (std::size_t i = 0; i < ticket.objects.size(); ++i) {
                if (i >= ticket.pinned_puts.size() || ticket.pinned_puts[i] == 0) { continue; }
                const auto& obj = ticket.objects[i];
                keep.insert(obj.key);
                const auto it = by_key.find(obj.key);
                if (it != by_key.end() && it->second->active_ops > 0) {
                    --it->second->active_ops;
                }
            }
            if (budget_bytes_ > 0 && used_bytes_ > budget_bytes_) {
                evict_over_budget_locked(keep, evicted);
            }
        }
        notify_removed(evicted);
    }

    void mark_get_hit_and_touch(const kvtier::Key& key, std::uint64_t pinned_gen) {
        std::vector<kvtier::ObjectRef> evicted;
        {
            std::lock_guard lock(index_mutex);
            const auto it = by_key.find(key);
            if (it != by_key.end()) {
                if (pinned_gen != 0 && it->second->active_ops > 0) { --it->second->active_ops; }
                ++it->second->hits;
                it->second->last_access_seq = ++next_access_seq;
                lru.splice(lru.end(), lru, it->second);
            }
            if (budget_bytes_ > 0 && used_bytes_ > budget_bytes_) {
                evict_over_budget_locked({}, evicted);
            }
        }
        notify_removed(evicted);
    }

    void release_get_pin(const kvtier::Key& key, std::uint64_t pinned_gen, bool remove_from_index) {
        std::vector<kvtier::ObjectRef> removed;
        {
            std::lock_guard lock(index_mutex);
            const auto it = by_key.find(key);
            if (it != by_key.end()) {
                if (pinned_gen != 0 && it->second->active_ops > 0) { --it->second->active_ops; }
                if (remove_from_index && pinned_gen != 0 && it->second->generation == pinned_gen) {
                    it->second->corrupted = true;
                }
                if (it->second->corrupted && it->second->active_ops == 0) {
                    used_bytes_ -= std::min(used_bytes_, static_cast<std::size_t>(it->second->disk_bytes));
                    removed.push_back(it->second->ref);
                    std::error_code ignored;
                    std::filesystem::remove(object_path(root, key), ignored);
                    lru.erase(it->second);
                    by_key.erase(it);
                    const std::uint64_t c = corrupt_removed_.fetch_add(1, std::memory_order_relaxed) + 1;
                    if (c <= 4 || (c & (c - 1)) == 0) {
                        std::fprintf(stderr,
                                     "disk prefix cache: purged corrupt/missing object #%llu (%s)\n",
                                     static_cast<unsigned long long>(c), hex_key(key).c_str());
                    }
                }
            }
            if (budget_bytes_ > 0 && used_bytes_ > budget_bytes_) {
                evict_over_budget_locked({}, removed);
            }
        }
        notify_removed(removed);
    }

    [[nodiscard]] std::uint64_t pin_for_get(const kvtier::Key& key) {
        std::lock_guard lock(index_mutex);
        const auto it = by_key.find(key);
        if (it == by_key.end() || it->second->corrupted) { return 0; }
        ++it->second->active_ops;
        return it->second->generation;
    }

    void process_item(const std::shared_ptr<TicketState>& ticket, std::size_t index) {
        bool ok = false;
        try {
            const kvtier::ObjectRef& obj = ticket->objects[index];
            const kvtier::Span& span     = ticket->spans[index];
            const auto path              = object_path(root, obj.key);
            const bool try_direct        = direct_tracker.supported.load(std::memory_order_relaxed);
            if (ticket->is_put) {
                const std::uint64_t needed = disk_bytes_for(obj.bytes);
                std::size_t cur_budget     = 0;
                {
                    std::lock_guard lock(index_mutex);
                    cur_budget = budget_bytes_;
                }
                if (cur_budget > 0 && needed > cur_budget) {
                    const std::uint64_t r = oversize_rejected_.fetch_add(1, std::memory_order_relaxed) + 1;
                    if (r <= 4 || (r & (r - 1)) == 0) {
                        std::fprintf(stderr,
                                     "disk prefix cache: rejected oversize object #%llu (%llu B > budget %zu B)\n",
                                     static_cast<unsigned long long>(r),
                                     static_cast<unsigned long long>(needed), cur_budget);
                    }
                    ok = false;
                } else {
                    bool used_direct = false;
                    std::string temp_path;
                    ok = write_object_temp_file(path, temp_path, obj, span,
                                                temp_seq.fetch_add(1, std::memory_order_relaxed),
                                                try_direct, direct_tracker, used_direct);
                    if (ok) {
                        ok = commit_put_temp_file(temp_path, path, obj, needed);
                        if (ok) { ticket->pinned_puts[index] = 1; }
                    }
                }
            } else {
                const std::uint64_t pinned_gen = pin_for_get(obj.key);
                bool corrupted                 = false;
                ok = read_object_file(path, obj, span, try_direct, direct_tracker, corrupted);
                if (ok) {
                    mark_get_hit_and_touch(obj.key, pinned_gen);
                } else {
                    release_get_pin(obj.key, pinned_gen, corrupted);
                }
            }
        } catch (...) {
            ok = false;
        }
        if (!ok) { ticket->failed.store(true, std::memory_order_release); }

        if (ticket->remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            int final_status =
                ticket->failed.load(std::memory_order_acquire) ? SINFER_KVTIER_FAILED
                                                               : SINFER_KVTIER_DONE;
            if (ticket->is_put && final_status == SINFER_KVTIER_DONE) {
                const kvtier::Listener cb = copy_listener();
                if (cb) {
                    try {
                        cb(ticket->objects, true);
                    } catch (...) {
                        final_status = SINFER_KVTIER_FAILED;
                    }
                }
            }
            if (ticket->is_put) { finish_put_budget(*ticket); }
            ticket->result.store(final_status, std::memory_order_release);
            ticket->finished.store(true, std::memory_order_release);
        }
    }

    void worker_loop() {
        for (;;) {
            WorkItem item;
            {
                std::unique_lock lock(queue_mutex);
                cv.wait(lock, [&] { return stop || !work_queue.empty(); });
                if (stop && work_queue.empty()) { return; }
                item = std::move(work_queue.front());
                work_queue.pop_front();
            }
            process_item(item.ticket, item.index);
        }
    }

    const std::filesystem::path root;
    mutable std::mutex index_mutex;
    std::list<Entry> lru;
    std::unordered_map<kvtier::Key, std::list<Entry>::iterator, kvtier::KeyHash> by_key;
    std::size_t budget_bytes_      = 0;
    std::size_t used_bytes_        = 0;
    std::uint64_t next_entry_gen   = 0;
    std::uint64_t next_access_seq  = 0;

    std::mutex queue_mutex;
    std::condition_variable cv;
    std::deque<WorkItem> work_queue;
    std::unordered_map<kvtier::Ticket, std::shared_ptr<TicketState>> tickets;
    kvtier::Ticket next_ticket = 1;
    bool stop                  = false;

    mutable std::mutex listener_mutex;
    kvtier::Listener listener_;

    std::atomic<std::uint64_t> temp_seq{1};
    DirectIoTracker direct_tracker;
    std::atomic<std::uint64_t> corrupt_removed_{0};
    std::atomic<std::uint64_t> oversize_rejected_{0};
    std::atomic<std::uint64_t> evictions_{0};
    std::vector<std::thread> workers;
};

FileKvStore::FileKvStore(std::string root, std::size_t budget_bytes, std::size_t io_threads)
    : root_(std::move(root)) {
    if (root_.empty()) { throw std::invalid_argument("file KV store needs a directory"); }
    std::filesystem::create_directories(std::filesystem::path(root_) / "obj");
    impl_ = std::make_unique<Impl>(std::filesystem::path(root_), budget_bytes, io_threads);
}

FileKvStore::~FileKvStore() = default;

void FileKvStore::set_budget_bytes(std::size_t budget_bytes) { impl_->set_budget(budget_bytes); }

std::size_t FileKvStore::budget_bytes() const noexcept { return impl_->budget(); }

std::size_t FileKvStore::used_bytes() const noexcept { return impl_->used(); }

std::size_t FileKvStore::entry_count() const noexcept { return impl_->entries(); }

std::vector<std::string> FileKvStore::list_keys() const { return impl_->list_keys(); }

bool FileKvStore::parse_key_hex(std::string_view hex, kvtier::Key& out) noexcept {
    return parse_hex_key(hex, out);
}

bool FileKvStore::direct_io() const noexcept { return impl_->direct_io(); }

std::uint64_t FileKvStore::direct_io_fallbacks() const noexcept {
    return impl_->direct_io_fallbacks();
}

std::uint64_t FileKvStore::corrupt_removed() const noexcept {
    return impl_->corrupt_removed();
}

std::uint64_t FileKvStore::oversize_rejected() const noexcept {
    return impl_->oversize_rejected();
}

std::uint64_t FileKvStore::evictions() const noexcept {
    return impl_->evictions();
}

void FileKvStore::remove_tree(const std::string& path) noexcept {
    if (path.empty()) { return; }
    std::error_code error;
    std::filesystem::remove_all(path, error);
}

kvtier::Caps FileKvStore::caps() const {
    return kvtier::Caps{.persistent           = 1,
                        .cross_process        = 1,
                        .zero_copy_registered = 0,
                        .async                = 1,
                        .chunk_tokens         = kvtier::kChunkTokens};
}

bool FileKvStore::register_host(void*, std::size_t) { return true; }

void FileKvStore::contains(std::span<const kvtier::ObjectRef> objects,
                           std::span<std::uint8_t> present) {
    impl_->contains(objects, present);
}

kvtier::Ticket FileKvStore::put(std::span<const kvtier::ObjectRef> objects,
                                std::span<const kvtier::Span> spans) {
    if (objects.size() != spans.size()) {
        throw std::invalid_argument("kvtier put needs one span per object");
    }
    return impl_->enqueue(true, objects, spans);
}

kvtier::Ticket FileKvStore::get(std::span<const kvtier::ObjectRef> objects,
                                std::span<const kvtier::Span> spans) {
    if (objects.size() != spans.size()) {
        throw std::invalid_argument("kvtier get needs one span per object");
    }
    return impl_->enqueue(false, objects, spans);
}

int FileKvStore::poll(kvtier::Ticket ticket) { return impl_->poll(ticket); }

void FileKvStore::erase(std::span<const kvtier::Key> keys) { impl_->erase(keys); }

void FileKvStore::set_listener(kvtier::Listener listener) {
    impl_->set_listener(std::move(listener));
}

namespace {
FileKvStore* as_store(void* ctx) { return static_cast<FileKvStore*>(ctx); }

std::vector<kvtier::ObjectRef> refs_of(const sinfer_kvtier_object* objects, std::size_t count) {
    std::vector<kvtier::ObjectRef> out;
    out.reserve(count);
    for (std::size_t i = 0; i < count; ++i) { out.push_back(kvtier::from_c(objects[i])); }
    return out;
}
} // namespace

sinfer_kvtier_v1 file_store_c_table(FileKvStore* store) {
    sinfer_kvtier_v1 table{};
    table.abi_version   = SINFER_KVTIER_ABI_VERSION;
    table.ctx           = store;
    table.caps          = [](void* ctx) { return as_store(ctx)->caps(); };
    table.register_host = [](void* ctx, void* base, std::size_t bytes) {
        return as_store(ctx)->register_host(base, bytes) ? 0 : -1;
    };
    table.contains = [](void* ctx, const sinfer_kvtier_object* objects, std::size_t count,
                        std::uint8_t* present) {
        const auto refs = refs_of(objects, count);
        as_store(ctx)->contains(refs, std::span<std::uint8_t>(present, count));
    };
    table.put = [](void* ctx, const sinfer_kvtier_object* objects, const sinfer_kvtier_span* spans,
                   std::size_t count) {
        const auto refs = refs_of(objects, count);
        return as_store(ctx)->put(refs, std::span<const kvtier::Span>(spans, count));
    };
    table.get = [](void* ctx, const sinfer_kvtier_object* objects, const sinfer_kvtier_span* spans,
                   std::size_t count) {
        const auto refs = refs_of(objects, count);
        return as_store(ctx)->get(refs, std::span<const kvtier::Span>(spans, count));
    };
    table.poll  = [](void* ctx, std::uint64_t ticket) { return as_store(ctx)->poll(ticket); };
    table.erase = [](void* ctx, const sinfer_kvtier_key* keys, std::size_t count) {
        std::vector<kvtier::Key> out(count);
        for (std::size_t i = 0; i < count; ++i) { std::memcpy(out[i].bytes.data(), keys[i].bytes, 16); }
        as_store(ctx)->erase(out);
    };
    table.set_listener = [](void* ctx,
                            void (*callback)(void*, const sinfer_kvtier_object*, std::size_t, int),
                            void* listener_ctx) {
        if (callback == nullptr) {
            as_store(ctx)->set_listener({});
            return;
        }
        as_store(ctx)->set_listener(
            [callback, listener_ctx](std::span<const kvtier::ObjectRef> refs, bool stored) {
                std::vector<sinfer_kvtier_object> objects;
                objects.reserve(refs.size());
                for (const auto& ref : refs) { objects.push_back(kvtier::to_c(ref)); }
                callback(listener_ctx, objects.data(), objects.size(), stored ? 1 : 0);
            });
    };
    table.close = [](void*) {};
    return table;
}

} // namespace sinfer::family::detail