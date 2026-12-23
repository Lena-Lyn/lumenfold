// File KV-tier back end (api/kv_tier.h). One directory holds the objects: each
// chunk or boundary is one 4 KiB-aligned file using O_DIRECT parallel I/O
// (falling back to buffered pread/pwrite when O_DIRECT is unsupported), verified
// with xxHash64 integrity checksums and bounded by an LRU disk budget.
#pragma once

#include "api/kv_tier.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace sinfer::family::detail {

class FileKvStore final : public kvtier::Backend {
public:
    explicit FileKvStore(std::string root, std::size_t budget_bytes = 0, std::size_t io_threads = 0);
    ~FileKvStore() override;

    FileKvStore(const FileKvStore&)            = delete;
    FileKvStore& operator=(const FileKvStore&) = delete;

    [[nodiscard]] const std::string& root() const noexcept { return root_; }
    void set_budget_bytes(std::size_t budget_bytes);
    [[nodiscard]] std::size_t budget_bytes() const noexcept;
    [[nodiscard]] std::size_t used_bytes() const noexcept;
    [[nodiscard]] std::size_t entry_count() const noexcept;
    [[nodiscard]] std::vector<std::string> list_keys() const;
    [[nodiscard]] static bool parse_key_hex(std::string_view hex, kvtier::Key& out) noexcept;
    [[nodiscard]] bool direct_io() const noexcept;
    [[nodiscard]] std::uint64_t direct_io_fallbacks() const noexcept;
    [[nodiscard]] std::uint64_t corrupt_removed() const noexcept;
    [[nodiscard]] std::uint64_t oversize_rejected() const noexcept;
    [[nodiscard]] std::uint64_t evictions() const noexcept;

    /// Deletes `path` and everything under it. Missing paths are not an error.
    static void remove_tree(const std::string& path) noexcept;

    [[nodiscard]] kvtier::Caps caps() const override;
    bool register_host(void* base, std::size_t bytes) override;
    void contains(std::span<const kvtier::ObjectRef> objects, std::span<std::uint8_t> present) override;
    [[nodiscard]] kvtier::Ticket put(std::span<const kvtier::ObjectRef> objects,
                                     std::span<const kvtier::Span> spans) override;
    [[nodiscard]] kvtier::Ticket get(std::span<const kvtier::ObjectRef> objects,
                                     std::span<const kvtier::Span> spans) override;
    [[nodiscard]] int poll(kvtier::Ticket ticket) override;
    void erase(std::span<const kvtier::Key> keys) override;
    void set_listener(kvtier::Listener listener) override;

private:
    struct Impl;
    std::string root_;
    std::unique_ptr<Impl> impl_;
};

/// The file store as the C table an external back end exports (`sinfer_kvtier_v1`).
[[nodiscard]] sinfer_kvtier_v1 file_store_c_table(FileKvStore* store);

} // namespace sinfer::family::detail
