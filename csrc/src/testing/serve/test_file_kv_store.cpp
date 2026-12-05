// File KV store (family/impl/kv_tier/file_store.cpp), no GPU: put, get and erase of one
// chunk object and one boundary object through the same C table the host pool test drives.
// put/get are asynchronous; the test polls until the ticket leaves PENDING.
#include "family/impl/kv_tier/file_store.h"
#include "family/impl/kv_tier/host_pool.h"

#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <thread>
#include <vector>

namespace kvtier = sinfer::kvtier;
using sinfer::family::detail::CBackend;
using sinfer::family::detail::FileKvStore;

namespace {

kvtier::ObjectRef object(kvtier::Kind kind, std::uint8_t tag, std::uint64_t bytes) {
    kvtier::ObjectRef ref;
    ref.key.bytes.fill(tag);
    ref.key.bytes[15] = static_cast<std::uint8_t>(kind);
    ref.kind          = kind;
    ref.first_token   = kind == kvtier::Kind::Chunk ? 0 : 1024;
    ref.tokens        = kind == kvtier::Kind::Chunk ? 1024 : 17;
    ref.bytes         = bytes;
    return ref;
}

int wait_poll(CBackend& backend, kvtier::Ticket ticket) {
    for (int i = 0; i < 5000; ++i) {
        const int status = backend.poll(ticket);
        if (status != SINFER_KVTIER_PENDING) { return status; }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return SINFER_KVTIER_FAILED;
}

void roundtrip() {
    const auto root = std::filesystem::temp_directory_path() / "lumenfold-file-kv-store-test";
    std::filesystem::remove_all(root);
    auto store = std::make_unique<FileKvStore>(root.string());
    auto table = sinfer::family::detail::file_store_c_table(store.get());
    CBackend backend(&table);
    const auto caps = backend.caps();
    assert(caps.chunk_tokens == kvtier::kChunkTokens);
    assert(caps.async == 1);
    assert(caps.persistent == 1);
    assert(caps.zero_copy_registered == 0);

    constexpr std::size_t kChunkBytes    = 4096;
    constexpr std::size_t kBoundaryBytes = 1536;
    std::vector<std::uint8_t> chunk(kChunkBytes);
    std::vector<std::uint8_t> boundary(kBoundaryBytes);
    for (std::size_t i = 0; i < chunk.size(); ++i) { chunk[i] = static_cast<std::uint8_t>(i * 3 + 1); }
    for (std::size_t i = 0; i < boundary.size(); ++i) { boundary[i] = static_cast<std::uint8_t>(0xA5 ^ i); }
    const kvtier::ObjectRef refs[] = {object(kvtier::Kind::Chunk, 1, chunk.size()),
                                      object(kvtier::Kind::Boundary, 2, boundary.size())};
    const kvtier::Span inputs[]    = {kvtier::Span{chunk.data(), chunk.size()},
                                      kvtier::Span{boundary.data(), boundary.size()}};
    std::size_t stored = 0;
    std::size_t removed = 0;
    backend.set_listener([&](std::span<const kvtier::ObjectRef> objects, bool is_stored) {
        (is_stored ? stored : removed) += objects.size();
    });

    const auto put = backend.put(refs, inputs);
    assert(wait_poll(backend, put) == SINFER_KVTIER_DONE);
    assert(backend.poll(put) == SINFER_KVTIER_FAILED); // a finished ticket is forgotten
    assert(stored == 2);
    assert(std::filesystem::is_directory(root / "obj"));
    assert(!std::filesystem::is_empty(root / "obj"));

    std::uint8_t present[2] = {};
    backend.contains(refs, present);
    assert(present[0] == 1 && present[1] == 1);

    std::vector<std::uint8_t> chunk_out(kChunkBytes, 0);
    std::vector<std::uint8_t> boundary_out(kBoundaryBytes, 0);
    const kvtier::Span outputs[] = {kvtier::Span{chunk_out.data(), chunk_out.size()},
                                    kvtier::Span{boundary_out.data(), boundary_out.size()}};
    const auto got = backend.get(refs, outputs);
    assert(wait_poll(backend, got) == SINFER_KVTIER_DONE);
    assert(chunk_out == chunk);
    assert(boundary_out == boundary);

    backend.erase(std::span<const kvtier::Key>(&refs[0].key, 1));
    backend.contains(refs, present);
    assert(present[0] == 0 && present[1] == 1);
    assert(removed == 1);

    std::vector<std::uint8_t> missing_buf(kChunkBytes, 7);
    const kvtier::Span missing_span{missing_buf.data(), missing_buf.size()};
    const auto missing = backend.get(std::span<const kvtier::ObjectRef>(refs, 1),
                                     std::span<const kvtier::Span>(&missing_span, 1));
    assert(wait_poll(backend, missing) == SINFER_KVTIER_FAILED);
    assert(missing_buf[0] == 7);

    backend.erase(std::span<const kvtier::Key>(&refs[1].key, 1));
    backend.contains(std::span<const kvtier::ObjectRef>(refs + 1, 1), std::span<std::uint8_t>(present + 1, 1));
    assert(present[1] == 0);
    assert(removed == 2);

    store.reset();
    std::filesystem::remove_all(root);
    std::cout << "file KV store: OK\n";
}

} // namespace

int main() {
    roundtrip();
    return 0;
}
