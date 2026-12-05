// File KV-tier back end (api/kv_tier.h). One directory holds the objects: a
// chunk or a boundary is one file. put and get return before the bytes move;
// poll reports the ticket. A small caller-owned staging buffer is the copy
// source and destination -- this store does not allocate a pinned pool.
#pragma once

#include "api/kv_tier.h"

#include <memory>
#include <string>

namespace sinfer::family::detail {

class FileKvStore final : public kvtier::Backend {
public:
    explicit FileKvStore(std::string root);
    ~FileKvStore() override;

    FileKvStore(const FileKvStore&)            = delete;
    FileKvStore& operator=(const FileKvStore&) = delete;

    [[nodiscard]] const std::string& root() const noexcept { return root_; }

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
    struct Worker;
    std::string root_;
    std::unique_ptr<Worker> worker_;
};

/// The file store as the C table an external back end exports (`sinfer_kvtier_v1`).
[[nodiscard]] sinfer_kvtier_v1 file_store_c_table(FileKvStore* store);

} // namespace sinfer::family::detail
