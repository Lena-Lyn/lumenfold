// The host KV tier's pool and keys (family/impl/kv_tier/), without a GPU: chained SHA-256 keys,
// shared chunks, least-recently-used eviction of whole entries across owners, leases, readiness,
// abandoned writes, and the C back-end table (api/kv_tier.h) driven through CBackend.
#include "family/impl/kv_tier/host_pool.h"
#include "family/impl/kv_tier/keys.h"
#include "family/impl/runtime/prefix_identity.h"
#include "family/impl/runtime/vision_output_cache.h"

#include <cuda_runtime.h>

#include <cassert>
#include <cstring>
#include <iostream>
#include <numeric>
#include <thread>
#include <unordered_set>
#include <vector>

using sinfer::family::detail::CBackend;
using sinfer::family::detail::HostKvPool;
namespace kvkeys = sinfer::family::detail::kvkeys;
namespace kvtier = sinfer::kvtier;

namespace {

kvtier::ObjectRef chunk(std::uint8_t tag, std::size_t bytes) {
    kvtier::ObjectRef ref;
    ref.key.bytes.fill(tag);
    ref.kind  = kvtier::Kind::Chunk;
    ref.bytes = bytes;
    return ref;
}

void keys() {
    std::vector<std::int32_t> tokens(3000);
    std::iota(tokens.begin(), tokens.end(), 7);
    const std::vector<std::uint8_t> model{1, 2, 3};
    const kvkeys::AdapterDigest base{};
    kvkeys::AdapterDigest adapter{};
    adapter[0] = 9;
    const auto root = kvkeys::namespace_root(model, base);
    const auto chain = kvkeys::chunk_chain(root, tokens, 2);
    assert(chain.size() == 2);
    // Deterministic, and chained: chunk 1's key depends on chunk 0's tokens.
    assert(kvkeys::chunk_chain(root, tokens, 2) == chain);
    auto changed = tokens;
    changed[5] = 1;
    const auto other = kvkeys::chunk_chain(root, changed, 2);
    assert(other[0] != chain[0] && other[1] != chain[1]);
    // A change after chunk 0 leaves its key alone.
    changed = tokens;
    changed[1500] = 1;
    assert(kvkeys::chunk_chain(root, changed, 2)[0] == chain[0]);
    // The namespace separates models, adapters and tenants.
    assert(kvkeys::namespace_root(model, adapter) != root);
    assert(kvkeys::namespace_root(std::vector<std::uint8_t>{1, 2, 4}, base) != root);
    assert(kvkeys::namespace_root(model, base, "tenant") != root);
    // A draft head's chunk also names the next token; a boundary names its frontier and kind.
    assert(!(kvkeys::chunk_key(chain[0], 5) == kvkeys::chunk_key(chain[0], 6)));
    assert(!(kvkeys::chunk_key(chain[0], std::nullopt) == kvkeys::chunk_key(chain[0], 5)));
    const auto tail = std::span<const std::int32_t>(tokens).subspan(2048, 100);
    assert(!(kvkeys::boundary_key(chain[1], tail, kvkeys::BoundaryKind::AppendFrontier, 2148) ==
             kvkeys::boundary_key(chain[1], tail, kvkeys::BoundaryKind::RewriteCheckpoint, 2148)));

    // Multimodal chunk salts leave earlier pure-text chunk keys unchanged and separate distinct
    // image payloads that happen to share token IDs.
    assert(kvkeys::chunk_chain(root, tokens, 2, {}) == chain);
    kvkeys::Digest saltA{}, saltB{};
    saltA.fill(0xAA);
    saltB.fill(0xBB);
    const std::array<std::optional<kvkeys::Digest>, 2> mmA{std::nullopt, saltA};
    const std::array<std::optional<kvkeys::Digest>, 2> mmB{std::nullopt, saltB};
    const auto chainA = kvkeys::chunk_chain(root, tokens, 2, mmA);
    const auto chainB = kvkeys::chunk_chain(root, tokens, 2, mmB);
    assert(chainA[0] == chain[0]);
    assert(chainA[1] != chain[1]);
    assert(chainA[1] != chainB[1]);
    assert(kvkeys::boundary_key(chain[1], tail, kvkeys::BoundaryKind::AppendFrontier, 2148, std::nullopt) ==
           kvkeys::boundary_key(chain[1], tail, kvkeys::BoundaryKind::AppendFrontier, 2148));
    assert(!(kvkeys::boundary_key(chain[1], tail, kvkeys::BoundaryKind::AppendFrontier, 2148, saltA) ==
             kvkeys::boundary_key(chain[1], tail, kvkeys::BoundaryKind::AppendFrontier, 2148, saltB)));

    // Vision boundary safety guard matches prefix truncation rules.
    sinfer::family::VisionItem item;
    item.modality = sinfer::family::PromptModality::Image;
    item.grid     = {1, 8, 16};
    item.token_spans = {{64, 128}}; // [64, 192)
    assert(sinfer::family::detail::vision_boundary_valid(std::span(&item, 1), 0));
    assert(sinfer::family::detail::vision_boundary_valid(std::span(&item, 1), 64));
    assert(!sinfer::family::detail::vision_boundary_valid(std::span(&item, 1), 65));
    assert(!sinfer::family::detail::vision_boundary_valid(std::span(&item, 1), 128));
    assert(!sinfer::family::detail::vision_boundary_valid(std::span(&item, 1), 191));
    assert(sinfer::family::detail::vision_boundary_valid(std::span(&item, 1), 192));
    assert(sinfer::family::detail::vision_boundary_valid(std::span(&item, 1), 256));
    std::cout << "keys: OK\n";
}

void pool() {
    auto pool = HostKvPool::create_unpinned(1024, 8);
    assert(pool->capacity_bytes() == 8 * 1024);
    const auto a = pool->add_owner();
    const auto b = pool->add_owner();

    // Owner a writes an entry of a shared chunk and a 2-block boundary.
    auto shared = pool->acquire(chunk(1, 1024), a);
    auto own    = pool->acquire(chunk(2, 1500), a);
    assert(shared && shared->created && own && own->created);
    assert(pool->block_count(own->object) == 2 && pool->used_bytes() == 3 * 1024);
    std::memset(pool->block(shared->object, 0).data(), 0x11, 1024);
    const auto ea = pool->add_entry(a, {shared->object, own->object});
    // Not ready yet: the writer may lease it (its copy stream orders the read), another owner not.
    assert(pool->lease(ea, a));
    assert(!pool->lease(ea, b));
    pool->mark_ready(std::vector<HostKvPool::ObjectId>{shared->object, own->object});
    assert(pool->lease(ea, b));

    // Owner b finds the shared chunk stored: no new blocks.
    auto again = pool->acquire(chunk(1, 1024), b);
    assert(again && !again->created && again->object == shared->object);
    auto b_own = pool->acquire(chunk(3, 1024), b);
    assert(b_own && b_own->created);
    const auto eb = pool->add_entry(b, {again->object, b_own->object});
    pool->mark_ready(std::vector<HostKvPool::ObjectId>{b_own->object});
    assert(pool->used_bytes() == 4 * 1024 && pool->shared_objects() == 1);

    // Room for 5 more blocks evicts the least recently used entry no lease holds: a's (b's is
    // newer). Its own blocks go; the shared chunk stays with b. a learns of it.
    pool->touch(eb);
    {
        auto lease = pool->lease(eb, b);
        auto big   = pool->acquire(chunk(4, 5 * 1024), b);
        assert(big && big->created);
        assert(!pool->alive(ea) && pool->alive(eb));
        const auto dropped = pool->take_dropped(a);
        assert(dropped.size() == 1 && dropped[0] == ea);
        assert(pool->take_dropped(a).empty());
        // One block is free, and nothing is left to evict while b's entry is leased.
        assert(pool->used_bytes() == 7 * 1024);
        assert(!pool->acquire(chunk(5, 2 * 1024), b));
        pool->release_objects(std::vector<HostKvPool::Placement>{*big});
    }
    // A writer that gives up an unfinished object poisons it: an entry that found it cannot lease.
    auto unfinished = pool->acquire(chunk(6, 1024), a);
    auto finder     = pool->acquire(chunk(6, 1024), b);
    assert(unfinished && unfinished->created && finder && !finder->created);
    const auto eb2 = pool->add_entry(b, {finder->object});
    pool->release_objects(std::vector<HostKvPool::Placement>{*unfinished});
    assert(!pool->lease(eb2, b));
    // ... and the next writer of that key starts afresh.
    auto fresh = pool->acquire(chunk(6, 1024), a);
    assert(fresh && fresh->created && fresh->object != finder->object);
    pool->release_objects(std::vector<HostKvPool::Placement>{*fresh});
    pool->drop_entry(eb2);

    // Dropping an owner's entries returns their blocks.
    pool->drop_owner(b);
    assert(pool->entries() == 0 && pool->used_bytes() == 0);
    std::cout << "pool: OK\n";
}

void backend() {
    auto pool  = HostKvPool::create_unpinned(64, 16);
    auto table = sinfer::family::detail::host_pool_c_table(pool.get());
    CBackend backend(&table);
    assert(backend.caps().chunk_tokens == kvtier::kChunkTokens);
    std::size_t stored = 0, removed = 0;
    backend.set_listener([&](std::span<const kvtier::ObjectRef> refs, bool is_stored) {
        (is_stored ? stored : removed) += refs.size();
    });
    std::vector<std::uint8_t> data(100);
    std::iota(data.begin(), data.end(), 0);
    const auto ref = chunk(7, data.size());
    const kvtier::Span in{data.data(), data.size()};
    const auto put = backend.put(std::span<const kvtier::ObjectRef>(&ref, 1), std::span<const kvtier::Span>(&in, 1));
    assert(backend.poll(put) == SINFER_KVTIER_DONE && stored == 1);
    std::uint8_t present = 0;
    backend.contains(std::span<const kvtier::ObjectRef>(&ref, 1), std::span<std::uint8_t>(&present, 1));
    assert(present == 1);
    std::vector<std::uint8_t> out(100, 0);
    const kvtier::Span target{out.data(), out.size()};
    const auto get = backend.get(std::span<const kvtier::ObjectRef>(&ref, 1), std::span<const kvtier::Span>(&target, 1));
    assert(backend.poll(get) == SINFER_KVTIER_DONE && out == data);
    backend.erase(std::span<const kvtier::Key>(&ref.key, 1));
    backend.contains(std::span<const kvtier::ObjectRef>(&ref, 1), std::span<std::uint8_t>(&present, 1));
    assert(present == 0 && removed == 1);
    const auto missing = backend.get(std::span<const kvtier::ObjectRef>(&ref, 1), std::span<const kvtier::Span>(&target, 1));
    assert(backend.poll(missing) == SINFER_KVTIER_FAILED);
    std::cout << "C back end: OK\n";
}

void concurrent_tickets() {
    auto pool = HostKvPool::create_unpinned(64, 64);
    auto table = sinfer::family::detail::host_pool_c_table(pool.get());
    CBackend backend(&table);
    std::vector<std::uint8_t> data(128, 0x5A);

    constexpr int kThreads = 4;
    constexpr int kIters   = 40;
    std::vector<std::vector<kvtier::Ticket>> per_thread(kThreads);
    std::vector<std::thread> workers;
    for (int t = 0; t < kThreads; ++t) {
        workers.emplace_back([&, t] {
            for (int i = 0; i < kIters; ++i) {
                const auto ref = chunk(static_cast<std::uint8_t>(t * 50 + (i % 40)), data.size());
                const kvtier::Span in{data.data(), data.size()};
                const auto tk = backend.put(std::span(&ref, 1), std::span(&in, 1));
                assert(tk != 0);
                assert(backend.poll(tk) != SINFER_KVTIER_PENDING);
                per_thread[t].push_back(tk);
            }
        });
    }
    for (auto& w : workers) { w.join(); }

    std::unordered_set<kvtier::Ticket> seen;
    for (const auto& vec : per_thread) {
        for (const auto tk : vec) { assert(seen.insert(tk).second); }
    }
    std::cout << "concurrent tickets: OK\n";
}

void vision_output_cache_test() {
    sinfer::family::detail::VisionOutputCache disabled(0);
    assert(!disabled.enabled());

    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        std::cout << "vision_output_cache: SKIP (no CUDA device)\n";
        return;
    }
    sinfer::family::detail::VisionOutputCache cache(4096); // max single entry = 1024 B
    void* d_src = nullptr;
    void* d_dst = nullptr;
    assert(cudaMalloc(&d_src, 1024) == cudaSuccess);
    assert(cudaMalloc(&d_dst, 1024) == cudaSuccess);
    std::vector<std::uint8_t> host_in(512, 0x3C), host_out(512, 0);
    assert(cudaMemcpy(d_src, host_in.data(), 512, cudaMemcpyHostToDevice) == cudaSuccess);

    sinfer::family::detail::VisionOutputCacheKey k1{};
    k1.content_digest.fill(1);
    k1.patch_count = 64;
    k1.merged_count = 16;
    k1.output_hidden = 16;
    assert(!cache.lookup(k1, d_dst, 512, nullptr));
    cache.insert(k1, d_src, 512, nullptr);
    assert(cache.used_bytes() == 512);
    auto pin = cache.lookup(k1, d_dst, 512, nullptr);
    assert(pin != nullptr);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    assert(cudaMemcpy(host_out.data(), d_dst, 512, cudaMemcpyDeviceToHost) == cudaSuccess);
    assert(host_in == host_out);

    // LRU eviction respects 4096-byte cap when 5 entries of 1024 bytes are inserted.
    for (std::uint8_t i = 2; i <= 6; ++i) {
        sinfer::family::detail::VisionOutputCacheKey ki = k1;
        ki.content_digest[0] = i;
        cache.insert(ki, d_src, 1024, nullptr);
    }
    assert(cache.used_bytes() <= 4096);
    assert(!cache.lookup(k1, d_dst, 512, nullptr));
    cudaFree(d_src);
    cudaFree(d_dst);
    std::cout << "vision_output_cache: OK\n";
}

} // namespace

int main() {
    keys();
    pool();
    backend();
    concurrent_tickets();
    vision_output_cache_test();
    std::cout << "host KV pool: OK\n";
    return 0;
}
