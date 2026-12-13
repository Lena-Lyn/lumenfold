// File KV store (family/impl/kv_tier/file_store.cpp), no GPU: put, get and erase of one
// chunk object and one boundary object through the same C table the host pool test drives.
// put/get are asynchronous; the test polls until the ticket leaves PENDING.
#include "family/impl/kv_tier/file_store.h"
#include "family/impl/kv_tier/host_pool.h"

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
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
    {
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
    {
        const auto listed = store->list_keys();
        assert(listed.size() == 2);
        kvtier::Key parsed{};
        for (const std::string& hex : listed) { assert(FileKvStore::parse_key_hex(hex, parsed)); }
    }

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
    }

    store.reset();
    std::filesystem::remove_all(root);
    std::cout << "file KV store: OK\n";
}

void checksum_and_lru_budget() {
    const auto root = std::filesystem::temp_directory_path() / "lumenfold-file-kv-store-lru-test";
    std::filesystem::remove_all(root);
    // Each 4096-byte payload occupies 8192 bytes on disk (4096B aligned header + 4096B aligned payload).
    constexpr std::size_t kPayloadBytes = 4096;
    constexpr std::size_t kBudgetBytes  = 16384; // Fits exactly 2 objects, evicts on 3rd.
    auto store = std::make_unique<FileKvStore>(root.string(), kBudgetBytes, 4);
    auto table = sinfer::family::detail::file_store_c_table(store.get());
    {
        CBackend backend(&table);
        std::size_t stored  = 0;
        std::size_t removed = 0;
        std::vector<kvtier::Key> removed_keys;
        backend.set_listener([&](std::span<const kvtier::ObjectRef> objects, bool is_stored) {
            if (is_stored) {
                stored += objects.size();
            } else {
                removed += objects.size();
                for (const auto& obj : objects) { removed_keys.push_back(obj.key); }
            }
        });

        const auto make_buf = [](std::uint8_t seed) {
            std::vector<std::uint8_t> data(kPayloadBytes);
            for (std::size_t i = 0; i < data.size(); ++i) {
                data[i] = static_cast<std::uint8_t>((i * 17 + seed) & 0xffU);
            }
            return data;
        };

        const auto r1 = object(kvtier::Kind::Chunk, 11, kPayloadBytes);
        const auto r2 = object(kvtier::Kind::Chunk, 22, kPayloadBytes);
        const auto r3 = object(kvtier::Kind::Chunk, 33, kPayloadBytes);
        auto d1       = make_buf(11);
        auto d2       = make_buf(22);
        auto d3       = make_buf(33);

        const kvtier::Span s1{d1.data(), d1.size()};
        const kvtier::Span s2{d2.data(), d2.size()};
        const kvtier::Span s3{d3.data(), d3.size()};
        assert(wait_poll(backend, backend.put(std::span(&r1, 1), std::span(&s1, 1))) == SINFER_KVTIER_DONE);
        assert(wait_poll(backend, backend.put(std::span(&r2, 1), std::span(&s2, 1))) == SINFER_KVTIER_DONE);
        assert(stored == 2 && removed == 0);
        assert(store->used_bytes() == 16384 && store->entry_count() == 2);

        // Touch r1 via get() so r2 becomes the LRU victim when r3 arrives.
        std::vector<std::uint8_t> out(kPayloadBytes, 0);
        const kvtier::Span sout{out.data(), out.size()};
        assert(wait_poll(backend, backend.get(std::span(&r1, 1), std::span(&sout, 1))) == SINFER_KVTIER_DONE);
        assert(out == d1);

        assert(wait_poll(backend, backend.put(std::span(&r3, 1), std::span(&s3, 1))) == SINFER_KVTIER_DONE);
        assert(stored == 3 && removed == 1);
        assert(removed_keys.size() == 1 && removed_keys[0] == r2.key);
        assert(store->used_bytes() <= kBudgetBytes && store->entry_count() == 2);

        const kvtier::ObjectRef all_refs[3] = {r1, r2, r3};
        std::uint8_t present[3]            = {};
        backend.contains(all_refs, present);
        assert(present[0] == 1 && present[1] == 0 && present[2] == 1);

        // Corrupt 1 payload byte on disk for r1 and verify xxHash64 catches it cleanly.
        for (const auto& entry : std::filesystem::directory_iterator(root / "obj")) {
            const std::string fname = entry.path().filename().string();
            if (fname.rfind("0b0b", 0) == 0) {
                FILE* fp = std::fopen(entry.path().c_str(), "r+b");
                assert(fp != nullptr);
                assert(std::fseek(fp, 4100, SEEK_SET) == 0);
                int byte = std::fgetc(fp);
                assert(byte != EOF);
                assert(std::fseek(fp, 4100, SEEK_SET) == 0);
                assert(std::fputc(byte ^ 0x55, fp) != EOF);
                std::fclose(fp);
                break;
            }
        }
        std::fill(out.begin(), out.end(), 0);
        assert(wait_poll(backend, backend.get(std::span(&r1, 1), std::span(&sout, 1))) == SINFER_KVTIER_FAILED);
    }

    // Reopen existing directory and verify scan_existing_objects drops corrupted r1 and retains r3.
    {
        auto reopened = std::make_unique<FileKvStore>(root.string(), kBudgetBytes, 4);
        assert(reopened->entry_count() == 1);
        assert(reopened->used_bytes() == 8192);
    }

    // Also test parallel multi-object aligned/unaligned batch put + get (>4 MiB + small objects).
    {
        constexpr std::size_t kBigBytes = 5ULL << 20;
        std::vector<std::uint8_t> big(kBigBytes);
        for (std::size_t i = 0; i < big.size(); ++i) { big[i] = static_cast<std::uint8_t>((i * 29 + 7) & 0xffU); }
        std::vector<kvtier::ObjectRef> batch_refs;
        std::vector<kvtier::Span> batch_spans;
        std::vector<std::vector<std::uint8_t>> smalls(6, std::vector<std::uint8_t>(2049, 0x3C));
        batch_refs.push_back(object(kvtier::Kind::Chunk, 44, big.size()));
        batch_spans.push_back(kvtier::Span{big.data(), big.size()});
        for (std::uint8_t i = 0; i < 6; ++i) {
            batch_refs.push_back(object(kvtier::Kind::Boundary, static_cast<std::uint8_t>(50 + i), smalls[i].size()));
            batch_spans.push_back(kvtier::Span{smalls[i].data(), smalls[i].size()});
        }
        auto unlimited = std::make_unique<FileKvStore>(root.string(), 0, 4);
        const auto pt = unlimited->put(batch_refs, batch_spans);
        while (unlimited->poll(pt) == SINFER_KVTIER_PENDING) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        std::vector<std::uint8_t> big_out(kBigBytes, 0);
        std::vector<std::vector<std::uint8_t>> small_outs(6, std::vector<std::uint8_t>(2049, 0));
        std::vector<kvtier::Span> out_spans;
        out_spans.push_back(kvtier::Span{big_out.data(), big_out.size()});
        for (std::size_t i = 0; i < 6; ++i) {
            out_spans.push_back(kvtier::Span{small_outs[i].data(), small_outs[i].size()});
        }
        const auto gt = unlimited->get(batch_refs, out_spans);
        int st = SINFER_KVTIER_PENDING;
        while ((st = unlimited->poll(gt)) == SINFER_KVTIER_PENDING) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        assert(st == SINFER_KVTIER_DONE);
        assert(big_out == big);
        for (std::size_t i = 0; i < 6; ++i) { assert(small_outs[i] == smalls[i]); }
    }

    store.reset();
    std::filesystem::remove_all(root);
    std::cout << "file KV store xxHash64 + LRU budget + parallel batch: OK\n";
}

void concurrent_soak_and_recovery() {
    const auto root =
        std::filesystem::temp_directory_path() / "lumenfold-file-kv-store-soak-test";
    std::filesystem::remove_all(root);

    // 1. Corrupt / truncated hex files and leftover .partial files are unlinked on reopen,
    //    and missing files (unlinked externally) purge accounting cleanly on get().
    {
        auto store = std::make_unique<FileKvStore>(root.string(), 0, 4);
        auto table = sinfer::family::detail::file_store_c_table(store.get());
        CBackend backend(&table);

        std::atomic<std::size_t> stored{0};
        std::atomic<std::size_t> removed{0};
        backend.set_listener([&](std::span<const kvtier::ObjectRef> objects, bool is_stored) {
            if (is_stored) {
                stored.fetch_add(objects.size(), std::memory_order_relaxed);
            } else {
                removed.fetch_add(objects.size(), std::memory_order_relaxed);
            }
        });

        std::vector<std::uint8_t> buf_a(4096, 0x11);
        std::vector<std::uint8_t> buf_b(4096, 0x22);
        const kvtier::ObjectRef ref_a = object(kvtier::Kind::Chunk, 0xA1, buf_a.size());
        const kvtier::ObjectRef ref_b = object(kvtier::Kind::Chunk, 0xB2, buf_b.size());
        const kvtier::ObjectRef refs[] = {ref_a, ref_b};
        const kvtier::Span spans[]     = {kvtier::Span{buf_a.data(), buf_a.size()},
                                          kvtier::Span{buf_b.data(), buf_b.size()}};
        assert(wait_poll(backend, backend.put(refs, spans)) == SINFER_KVTIER_DONE);
        assert(stored.load() == 2);
        assert(store->entry_count() == 2);

        // Drop a leftover .partial file and a corrupt 32-hex object file alongside ref_a/ref_b.
        {
            FILE* fp = std::fopen((root / "obj" / "deadbeef.partial").c_str(), "wb");
            assert(fp != nullptr);
            std::fputs("stale", fp);
            std::fclose(fp);
        }
        {
            FILE* fp = std::fopen((root / "obj" / "ffffffffffffffffffffffffffffffff").c_str(), "wb");
            assert(fp != nullptr);
            std::fputs("BAD1", fp);
            std::fclose(fp);
        }

        // Unlink ref_a directly from disk and verify get() catches ENOENT, purges entry & accounting.
        std::filesystem::path ref_a_path;
        for (const auto& entry : std::filesystem::directory_iterator(root / "obj")) {
            if (entry.path().filename().string().rfind("a1a1", 0) == 0) {
                ref_a_path = entry.path();
                break;
            }
        }
        assert(!ref_a_path.empty());
        assert(std::filesystem::remove(ref_a_path));

        std::vector<std::uint8_t> out_a(4096, 0);
        std::vector<std::uint8_t> out_b(4096, 0);
        const kvtier::Span outs[] = {kvtier::Span{out_a.data(), out_a.size()},
                                     kvtier::Span{out_b.data(), out_b.size()}};
        assert(wait_poll(backend, backend.get(refs, outs)) == SINFER_KVTIER_FAILED);
        assert(removed.load() >= 1);
        assert(store->entry_count() == 1);

        std::uint8_t present[2] = {};
        backend.contains(refs, present);
        assert(present[0] == 0 && present[1] == 1);
    }

    // Reopen directory: startup scan must retain only ref_b and unlink leftover .partial / corrupt hex.
    {
        auto reopened = std::make_unique<FileKvStore>(root.string(), 0, 4);
        assert(reopened->entry_count() == 1);
        std::size_t file_count = 0;
        for (const auto& entry : std::filesystem::directory_iterator(root / "obj")) {
            (void)entry;
            ++file_count;
        }
        assert(file_count == 1);
    }

    // 2. Concurrent multi-thread put/get/overwrite/erase soak under tight LRU budget.
    std::filesystem::remove_all(root);
    {
        constexpr std::size_t kBudgetBytes = 256ULL << 10;
        auto store = std::make_unique<FileKvStore>(root.string(), kBudgetBytes, 6);
        auto table = sinfer::family::detail::file_store_c_table(store.get());
        CBackend backend(&table);

        constexpr int kThreads = 6;
        constexpr int kIters   = 120;
        std::vector<std::thread> workers;
        workers.reserve(kThreads);
        for (int t = 0; t < kThreads; ++t) {
            workers.emplace_back([&, t] {
                std::vector<std::uint8_t> payload(8192);
                std::vector<std::uint8_t> readback(8192);
                for (int iter = 0; iter < kIters; ++iter) {
                    const std::uint8_t tag =
                        static_cast<std::uint8_t>((iter % 2) == 0 ? (10 + (iter % 6))
                                                                  : (40 + t * 8 + (iter % 8)));
                    std::fill(payload.begin(), payload.end(),
                              static_cast<std::uint8_t>((t * 31 + iter) & 0xffU));
                    const kvtier::ObjectRef ref = object(kvtier::Kind::Chunk, tag, payload.size());
                    const kvtier::Span in{payload.data(), payload.size()};
                    const int pst = wait_poll(backend, backend.put(std::span(&ref, 1), std::span(&in, 1)));
                    assert(pst == SINFER_KVTIER_DONE);

                    const kvtier::Span out{readback.data(), readback.size()};
                    const int gst = wait_poll(backend, backend.get(std::span(&ref, 1), std::span(&out, 1)));
                    assert(gst == SINFER_KVTIER_DONE || gst == SINFER_KVTIER_FAILED);

                    if ((iter % 3) == 0) {
                        const kvtier::Key k = ref.key;
                        backend.erase(std::span(&k, 1));
                    }
                    assert(store->used_bytes() <= kBudgetBytes);
                }
            });
        }
        for (auto& w : workers) { w.join(); }

        // Erase all possible keys and verify zero leftover bytes, entries, or .partial files.
        std::vector<kvtier::Key> all_keys;
        for (int k = 0; k < 256; ++k) {
            all_keys.push_back(object(kvtier::Kind::Chunk, static_cast<std::uint8_t>(k), 8192).key);
        }
        backend.erase(all_keys);
        assert(store->entry_count() == 0);
        assert(store->used_bytes() == 0);

        for (const auto& entry : std::filesystem::directory_iterator(root / "obj")) {
            (void)entry;
            assert(false && "expected zero remaining files after full erase");
        }
    }

    std::filesystem::remove_all(root);
    std::cout << "file KV store concurrent soak + recovery + zero-drift erase: OK\n";
}

std::string hex_key_str(const kvtier::Key& key) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(32, '0');
    for (int i = 0; i < 16; ++i) {
        const std::uint8_t byte                  = key.bytes[static_cast<std::size_t>(i)];
        out[static_cast<std::size_t>(i * 2)]     = kHex[byte >> 4];
        out[static_cast<std::size_t>(i * 2 + 1)] = kHex[byte & 0x0f];
    }
    return out;
}

void write_u32_le(std::uint8_t* dst, std::uint32_t value) noexcept {
    for (int i = 0; i < 4; ++i) { dst[i] = static_cast<std::uint8_t>(value >> (8 * i)); }
}

void write_u64_le(std::uint8_t* dst, std::uint64_t value) noexcept {
    for (int i = 0; i < 8; ++i) { dst[i] = static_cast<std::uint8_t>(value >> (8 * i)); }
}

void legacy_v1_preserves_direct_io() {
    const auto root = std::filesystem::temp_directory_path() / "lumenfold-file-kv-store-v1-test";
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root / "obj");

    const kvtier::ObjectRef v1_ref = object(kvtier::Kind::Boundary, 0x51, 777);
    std::vector<std::uint8_t> v1_payload(v1_ref.bytes);
    for (std::size_t i = 0; i < v1_payload.size(); ++i) {
        v1_payload[i] = static_cast<std::uint8_t>((i * 7 + 13) & 0xffU);
    }

    std::uint8_t hdr_v1[24]{};
    hdr_v1[0] = 'S';
    hdr_v1[1] = 'G';
    hdr_v1[2] = 'K';
    hdr_v1[3] = '1';
    hdr_v1[4] = static_cast<std::uint8_t>(v1_ref.kind);
    write_u32_le(hdr_v1 + 8, v1_ref.first_token);
    write_u32_le(hdr_v1 + 12, v1_ref.tokens);
    write_u64_le(hdr_v1 + 16, v1_ref.bytes);

    {
        std::ofstream os(root / "obj" / hex_key_str(v1_ref.key), std::ios::binary | std::ios::trunc);
        assert(os.good());
        os.write(reinterpret_cast<const char*>(hdr_v1), sizeof(hdr_v1));
        os.write(reinterpret_cast<const char*>(v1_payload.data()),
                 static_cast<std::streamsize>(v1_payload.size()));
        assert(os.good());
    }

    auto store        = std::make_unique<FileKvStore>(root.string());
    const bool before = store->direct_io();
    auto table        = sinfer::family::detail::file_store_c_table(store.get());
    {
        CBackend backend(&table);
        std::vector<std::uint8_t> v1_out(v1_ref.bytes, 0);
        const kvtier::Span out_span{v1_out.data(), v1_out.size()};
        assert(wait_poll(backend, backend.get(std::span(&v1_ref, 1), std::span(&out_span, 1))) ==
               SINFER_KVTIER_DONE);
        assert(v1_out == v1_payload);
        // Reading a legacy unaligned SGK1 file must fall back only for that single object,
        // preserving O_DIRECT support for subsequent V2 traffic.
        assert(store->direct_io() == before);

        const kvtier::ObjectRef v2_ref = object(kvtier::Kind::Chunk, 0x52, 8192);
        std::vector<std::uint8_t> v2_in(v2_ref.bytes, 0x3C);
        std::vector<std::uint8_t> v2_out(v2_ref.bytes, 0);
        const kvtier::Span in_span{v2_in.data(), v2_in.size()};
        const kvtier::Span get_span{v2_out.data(), v2_out.size()};
        assert(wait_poll(backend, backend.put(std::span(&v2_ref, 1), std::span(&in_span, 1))) ==
               SINFER_KVTIER_DONE);
        assert(wait_poll(backend, backend.get(std::span(&v2_ref, 1), std::span(&get_span, 1))) ==
               SINFER_KVTIER_DONE);
        assert(v2_out == v2_in);
        assert(store->direct_io() == before);
    }

    std::filesystem::remove_all(root);
    std::cout << "file KV store legacy SGK1 preserves direct IO: OK\n";
}

void host_pool_wait_for_lease_room() {
    using sinfer::family::detail::HostKvPool;
    auto pool = HostKvPool::create_unpinned(4096, 1);
    const auto owner = pool->add_owner();
    const kvtier::ObjectRef ref1 = object(kvtier::Kind::Chunk, 0x61, 4096);
    const kvtier::ObjectRef ref2 = object(kvtier::Kind::Chunk, 0x62, 4096);

    auto p1 = pool->acquire(ref1, owner);
    assert(p1.has_value());
    pool->mark_ready(std::span(&p1->object, 1));
    const auto entry1 = pool->add_entry(owner, {p1->object}, /*pinned=*/false);
    auto lease1       = pool->lease(entry1, owner);
    assert(static_cast<bool>(lease1));
    assert(pool->active_leases() == 1);

    // Pool is full while lease1 is held. Waiting with an expired/short deadline must fail boundedly.
    assert(!pool->acquire(ref2, owner).has_value());
    {
        const auto cur_free   = pool->free_bytes();
        const auto cur_leases = pool->active_leases();
        pool->wait_for_room_change(std::chrono::steady_clock::now() + std::chrono::milliseconds(5),
                                   cur_free, cur_leases);
        assert(pool->active_leases() == 1);
        assert(!pool->acquire(ref2, owner).has_value());
    }

    // Release lease1 asynchronously from another thread: wait_for_room_change wakes and acquire succeeds.
    std::thread releaser([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        lease1.reset();
    });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    std::optional<HostKvPool::Placement> p2;
    while (std::chrono::steady_clock::now() < deadline) {
        const auto cur_free   = pool->free_bytes();
        const auto cur_leases = pool->active_leases();
        p2 = pool->acquire(ref2, owner);
        if (p2) { break; }
        pool->wait_for_room_change(deadline, cur_free, cur_leases);
    }
    releaser.join();
    assert(p2.has_value());
    pool->release_objects(std::span(&*p2, 1));
    assert(pool->active_leases() == 0);
    std::cout << "host pool active lease room wait: OK\n";
}

} // namespace

int main() {
    roundtrip();
    checksum_and_lru_budget();
    concurrent_soak_and_recovery();
    legacy_v1_preserves_direct_io();
    host_pool_wait_for_lease_room();
    return 0;
}
