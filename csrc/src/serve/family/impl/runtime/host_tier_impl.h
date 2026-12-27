// The host prefix tier's program side (--prefix-cache-host-gb; objects and keys in
// api/kv_tier.h, memory in family/impl/kv_tier/host_pool.h).
//
// A finished conversation stays retained on its lane as before. At a round boundary with the
// copy stream free, the oldest retained lane without a current snapshot is copied to the host in
// the background: the 1,024-token chunks the pool does not already hold (a longer turn of the
// same conversation, or another conversation with the same opening, stored the rest), the pages
// past the last chunk, and the recurrent state at the conversation's frontiers. When the KV pool
// then needs the lane, eviction costs nothing; a lane without a snapshot is copied at that moment
// instead of dropped. A later turn that finds the snapshot is restored with host-to-device copies.
//
// Every copy runs on the tier's copy stream, after an event on the compute stream that orders it
// behind the work that wrote (or last read) those pages. Background copies hold up nothing: the
// compute stream waits for one only when the lane it reads is touched again first (a resumed or
// evicted lane, fence_lane_copies). A restore's copies are waited for before the lane's next GPU
// work, without a host synchronisation.
#include "family/impl/runtime/target_support.h"
#include "family/impl/frontend/digest.h"
#include "family/impl/runtime/program.h"
#include "family/impl/runtime/schedule.h"

#include "api/ops/lora_store.h"
#include "core/device_footprint.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <unistd.h>
#include <functional>
#include <thread>
#include <unordered_set>

namespace sinfer::family::detail::SINFER_FAMILY_RUNTIME_NS {

namespace host_tier_detail {

enum Reason : int {
    kBackground  = ProgramImplCore::HostTier::kCopyBackground,
    kSpill       = ProgramImplCore::HostTier::kCopySpill,
    kTakeover    = ProgramImplCore::HostTier::kCopyTakeover,
    kRestore     = ProgramImplCore::HostTier::kCopyRestore,
    kControlHost = ProgramImplCore::HostTier::kCopyControlHost,
};

inline void append_u32_le(std::vector<std::uint8_t>& out, std::uint32_t value) {
    for (int i = 0; i < 4; ++i) { out.push_back(static_cast<std::uint8_t>(value >> (8 * i))); }
}

inline void append_u64_le(std::vector<std::uint8_t>& out, std::uint64_t value) {
    for (int i = 0; i < 8; ++i) { out.push_back(static_cast<std::uint8_t>(value >> (8 * i))); }
}
struct DiskManifestMeta {
    std::filesystem::path path;
    std::vector<std::uint8_t> model_sig;
    std::uint64_t block_bytes    = 0;
    std::uint32_t window_planes  = 0;
    std::chrono::steady_clock::time_point last_save{};
    bool dirty = false;
};

inline std::mutex& manifest_mutex() {
    static std::mutex mu;
    return mu;
}

inline std::map<const ProgramImplCore::HostTier*, DiskManifestMeta>& manifest_registry() {
    static std::map<const ProgramImplCore::HostTier*, DiskManifestMeta> reg;
    return reg;
}

inline constexpr std::array<std::uint8_t, 8> kManifestMagic{'L', 'F', 'P', 'I', 1, 0, 0, 0};

inline std::uint64_t fnv1a64(const std::uint8_t* data, std::size_t n) noexcept {
    std::uint64_t h = 14695981039346656037ULL;
    for (std::size_t i = 0; i < n; ++i) {
        h ^= data[i];
        h *= 1099511628211ULL;
    }
    return h;
}

struct BinWriter {
    std::vector<std::uint8_t> buf;
    void u8(std::uint8_t v) { buf.push_back(v); }
    void b(bool v) { buf.push_back(v ? 1U : 0U); }
    void u32(std::uint32_t v) { append_u32_le(buf, v); }
    void i32(std::int32_t v) { append_u32_le(buf, static_cast<std::uint32_t>(v)); }
    void u64(std::uint64_t v) { append_u64_le(buf, v); }
    void bytes(const void* p, std::size_t n) {
        const auto* c = static_cast<const std::uint8_t*>(p);
        buf.insert(buf.end(), c, c + n);
    }
    void pieces(const std::vector<HostSnapshot::Piece>& v) {
        u32(static_cast<std::uint32_t>(v.size()));
        for (const auto& x : v) {
            u32(x.block);
            u64(static_cast<std::uint64_t>(x.offset));
            u64(static_cast<std::uint64_t>(x.bytes));
        }
    }
    void u32vec(const std::vector<std::uint32_t>& v) {
        u32(static_cast<std::uint32_t>(v.size()));
        for (const auto x : v) { u32(x); }
    }
    void i32vec(const std::vector<std::int32_t>& v) {
        u32(static_cast<std::uint32_t>(v.size()));
        for (const auto x : v) { i32(x); }
    }
};

struct BinReader {
    const std::uint8_t* data = nullptr;
    std::size_t size         = 0;
    std::size_t pos          = 0;
    bool ok                  = true;
    bool take(void* dst, std::size_t n) {
        if (!ok || n > size - pos) {
            ok = false;
            return false;
        }
        std::memcpy(dst, data + pos, n);
        pos += n;
        return true;
    }
    std::uint8_t u8() { std::uint8_t v = 0; (void)take(&v, 1); return v; }
    bool b() { return u8() != 0; }
    std::uint32_t u32() {
        std::uint8_t raw[4]{};
        if (!take(raw, 4)) { return 0; }
        return static_cast<std::uint32_t>(raw[0]) |
               (static_cast<std::uint32_t>(raw[1]) << 8) |
               (static_cast<std::uint32_t>(raw[2]) << 16) |
               (static_cast<std::uint32_t>(raw[3]) << 24);
    }
    std::int32_t i32() { return static_cast<std::int32_t>(u32()); }
    std::uint64_t u64() {
        std::uint8_t raw[8]{};
        if (!take(raw, 8)) { return 0; }
        std::uint64_t v = 0;
        for (int i = 0; i < 8; ++i) { v |= static_cast<std::uint64_t>(raw[i]) << (8 * i); }
        return v;
    }
    bool pieces(std::vector<HostSnapshot::Piece>& out, std::uint32_t max_n = 65536U) {
        const std::uint32_t n = u32();
        if (!ok || n > max_n) { ok = false; return false; }
        out.resize(n);
        for (std::uint32_t i = 0; i < n; ++i) {
            out[i].block  = u32();
            out[i].offset = static_cast<std::size_t>(u64());
            out[i].bytes  = static_cast<std::size_t>(u64());
        }
        return ok;
    }
    bool u32vec(std::vector<std::uint32_t>& out, std::uint32_t max_n = 4194304U) {
        const std::uint32_t n = u32();
        if (!ok || n > max_n) { ok = false; return false; }
        out.resize(n);
        for (std::uint32_t i = 0; i < n; ++i) { out[i] = u32(); }
        return ok;
    }
    bool i32vec(std::vector<std::int32_t>& out, std::uint32_t max_n = 4194304U) {
        const std::uint32_t n = u32();
        if (!ok || n > max_n) { ok = false; return false; }
        out.resize(n);
        for (std::uint32_t i = 0; i < n; ++i) { out[i] = i32(); }
        return ok;
    }
};

inline void mark_disk_manifest_dirty(const ProgramImplCore::HostTier* tier) noexcept {
    std::lock_guard<std::mutex> lock(manifest_mutex());
    const auto it = manifest_registry().find(tier);
    if (it != manifest_registry().end()) { it->second.dirty = true; }
}

inline void save_disk_prefix_manifest(ProgramImplCore& core,
                                      const ProgramImplCore::HostTier& tier,
                                      bool force) noexcept {
    if (!tier.disk_store) { return; }
    DiskManifestMeta meta;
    {
        std::lock_guard<std::mutex> lock(manifest_mutex());
        const auto it = manifest_registry().find(&tier);
        if (it == manifest_registry().end() || (!it->second.dirty && !force)) { return; }
        const auto now = std::chrono::steady_clock::now();
        if (!force && it->second.last_save.time_since_epoch().count() != 0 &&
            now - it->second.last_save < std::chrono::seconds(2)) {
            return;
        }
        meta = it->second;
    }
    try {
        std::vector<const ArchivedSequence*> entries;
        (void)core.archived_prefixes.erase_if([&](const ArchivedSequence& val) {
            if (val.tier != nullptr && !val.tier->disk_objects.empty() &&
                val.state.session_id.empty() && val.state.prefix_identity.text_only() &&
                val.state.prefix_identity.lora_slot() == -1 &&
                val.state.rope_delta == 0 && val.state.execution_frontier > 0 &&
                !val.state.ledger.empty() &&
                val.state.execution_frontier <= val.state.ledger.size()) {
                entries.push_back(&val);
            }
            return false;
        });

        BinWriter w;
        w.buf.reserve(4096 + entries.size() * 4096);
        w.bytes(kManifestMagic.data(), kManifestMagic.size());
        w.u32(static_cast<std::uint32_t>(meta.model_sig.size()));
        if (!meta.model_sig.empty()) { w.bytes(meta.model_sig.data(), meta.model_sig.size()); }
        w.u64(meta.block_bytes);
        w.u32(meta.window_planes);
        w.u32(static_cast<std::uint32_t>(entries.size()));

        for (const ArchivedSequence* val : entries) {
            const auto& st   = val->state;
            const auto& snap = *val->tier;
            w.u32(st.execution_frontier);
            w.u32(st.ledger_frontier);
            w.i32(st.rope_delta);
            w.u32(st.text_kv_valid);
            w.u32(st.mtp_kv_valid);
            w.u32(st.dflash_context_frontier);
            w.b(st.tail_hidden_valid);
            w.b(st.rewrite_checkpoint.valid);
            w.u8(static_cast<std::uint8_t>(st.rewrite_checkpoint.kind));
            w.u32(st.rewrite_checkpoint.frontier);
            w.i32vec(st.ledger);

            w.u32(val->text_pages);
            w.u32(val->backend_pages);

            w.u32(snap.chunks);
            w.u32(snap.text_pages);
            w.u32(snap.backend_pages);
            w.b(snap.has_checkpoint);
            w.b(snap.state_has_draft);
            w.b(snap.state_has_hidden);
            w.u64(snap.bytes);
            w.u32(snap.disk_boundary_blocks);
            w.u32(snap.disk_checkpoint_blocks);
            w.pieces(snap.tail_text);
            w.pieces(snap.tail_backend);
            w.pieces(snap.state);
            w.pieces(snap.checkpoint_state);
            w.u32vec(snap.window_logical);
            w.u32vec(snap.checkpoint_window_logical);
            w.pieces(snap.window);
            w.pieces(snap.checkpoint_window);
            w.u32vec(snap.disk_chunk_blocks);
            w.u32(static_cast<std::uint32_t>(snap.disk_objects.size()));
            for (const auto& obj : snap.disk_objects) {
                w.bytes(obj.key.bytes.data(), obj.key.bytes.size());
                w.u8(static_cast<std::uint8_t>(obj.kind));
                w.u32(obj.first_token);
                w.u32(obj.tokens);
                w.u64(obj.bytes);
            }
        }
        const std::uint64_t sum = fnv1a64(w.buf.data(), w.buf.size());
        w.u64(sum);

        std::error_code ec;
        std::filesystem::create_directories(meta.path.parent_path(), ec);
        std::filesystem::path tmp = meta.path;
        tmp += ".tmp";
        const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) { return; }
        std::size_t off = 0;
        bool write_ok   = true;
        while (off < w.buf.size()) {
            const ssize_t n = ::write(fd, w.buf.data() + off, w.buf.size() - off);
            if (n <= 0) {
                write_ok = false;
                break;
            }
            off += static_cast<std::size_t>(n);
        }
        if (write_ok && ::fsync(fd) != 0) { write_ok = false; }
        (void)::close(fd);
        if (!write_ok) {
            std::filesystem::remove(tmp, ec);
            return;
        }
        std::filesystem::rename(tmp, meta.path, ec);
        if (ec) {
            std::filesystem::remove(tmp, ec);
            return;
        }
        std::lock_guard<std::mutex> lock(manifest_mutex());
        const auto it = manifest_registry().find(&tier);
        if (it != manifest_registry().end()) {
            it->second.dirty     = false;
            it->second.last_save = std::chrono::steady_clock::now();
        }
    } catch (...) {}
}

inline void load_disk_prefix_manifest(ProgramImplCore& core,
                                      ProgramImplCore::HostTier& tier,
                                      const std::filesystem::path& path,
                                      std::uint32_t window_planes) noexcept {
    if (!tier.disk_store || !tier.pool) { return; }
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) { return; }
    try {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in) { return; }
        const std::streamsize fsize = in.tellg();
        if (fsize < static_cast<std::streamsize>(kManifestMagic.size() + 24)) { return; }
        if (static_cast<std::uint64_t>(fsize) > (std::uint64_t{256} << 20)) { return; }
        std::vector<std::uint8_t> buf(static_cast<std::size_t>(fsize));
        in.seekg(0, std::ios::beg);
        if (!in.read(reinterpret_cast<char*>(buf.data()), fsize)) { return; }

        const std::size_t body_len = buf.size() - 8;
        BinReader sum_r{buf.data() + body_len, 8, 0, true};
        const std::uint64_t stored_sum = sum_r.u64();
        if (!sum_r.ok || stored_sum != fnv1a64(buf.data(), body_len)) {
            std::fprintf(stderr, "disk prefix cache: manifest %s checksum mismatch; ignoring\n",
                         path.c_str());
            return;
        }
        BinReader r{buf.data(), body_len, 0, true};
        std::array<std::uint8_t, 8> magic{};
        if (!r.take(magic.data(), magic.size()) || magic != kManifestMagic) { return; }
        const std::uint32_t sig_len = r.u32();
        if (!r.ok || sig_len > 65536U || sig_len > r.size - r.pos) { return; }
        std::vector<std::uint8_t> sig(sig_len);
        if (sig_len > 0 && !r.take(sig.data(), sig_len)) { return; }
        const std::uint64_t block_bytes   = r.u64();
        const std::uint32_t file_win_pl   = r.u32();
        const std::uint32_t entry_count   = r.u32();
        if (!r.ok || sig != tier.model || block_bytes != tier.block_bytes ||
            file_win_pl != window_planes || entry_count > 100000U) {
            std::fprintf(stderr,
                         "disk prefix cache: manifest %s layout/model changed; ignoring\n",
                         path.c_str());
            return;
        }

        std::size_t restored = 0;
        std::size_t skipped  = 0;
        std::unordered_set<kvtier::Key, kvtier::KeyHash> unique_keys;
        std::uint64_t unique_bytes = 0;

        for (std::uint32_t e = 0; e < entry_count && r.ok; ++e) {
            auto image = std::make_shared<ArchivedSequence>();
            auto snap  = std::make_unique<HostSnapshot>();
            auto& st   = image->state;

            st.execution_frontier         = r.u32();
            st.ledger_frontier            = r.u32();
            st.rope_delta                 = r.i32();
            st.text_kv_valid              = r.u32();
            st.mtp_kv_valid               = r.u32();
            st.dflash_context_frontier    = r.u32();
            st.tail_hidden_valid          = r.b();
            st.rewrite_checkpoint.valid   = r.b();
            st.rewrite_checkpoint.kind    = static_cast<RewriteCheckpointKind>(r.u8());
            st.rewrite_checkpoint.frontier = r.u32();
            if (!r.i32vec(st.ledger)) { break; }

            image->text_pages    = r.u32();
            image->backend_pages = r.u32();

            snap->chunks                 = r.u32();
            snap->text_pages             = r.u32();
            snap->backend_pages          = r.u32();
            snap->has_checkpoint         = r.b();
            snap->state_has_draft        = r.b();
            snap->state_has_hidden       = r.b();
            snap->bytes                  = r.u64();
            snap->disk_boundary_blocks   = r.u32();
            snap->disk_checkpoint_blocks = r.u32();
            if (!r.pieces(snap->tail_text) || !r.pieces(snap->tail_backend) ||
                !r.pieces(snap->state) || !r.pieces(snap->checkpoint_state) ||
                !r.u32vec(snap->window_logical) || !r.u32vec(snap->checkpoint_window_logical) ||
                !r.pieces(snap->window) || !r.pieces(snap->checkpoint_window) ||
                !r.u32vec(snap->disk_chunk_blocks)) {
                break;
            }
            const std::uint32_t obj_n = r.u32();
            if (!r.ok || obj_n > 65536U) { break; }
            snap->disk_objects.resize(obj_n);
            for (std::uint32_t i = 0; i < obj_n && r.ok; ++i) {
                auto& obj = snap->disk_objects[i];
                (void)r.take(obj.key.bytes.data(), obj.key.bytes.size());
                obj.kind        = static_cast<kvtier::Kind>(r.u8());
                obj.first_token = r.u32();
                obj.tokens      = r.u32();
                obj.bytes       = r.u64();
            }
            if (!r.ok) { break; }

            const std::size_t expected_objs =
                static_cast<std::size_t>(snap->chunks) + 1U + (snap->has_checkpoint ? 1U : 0U);
            if (st.rope_delta != 0 || st.execution_frontier == 0 || st.ledger.empty() ||
                st.execution_frontier > st.ledger.size() ||
                snap->disk_objects.size() != expected_objs) {
                ++skipped;
                continue;
            }
            std::vector<std::uint8_t> present(snap->disk_objects.size(), 0);
            tier.disk_store->contains(snap->disk_objects, present);
            bool all_present = true;
            for (const std::uint8_t pflag : present) {
                if (pflag == 0) {
                    all_present = false;
                    break;
                }
            }
            if (!all_present) {
                ++skipped;
                continue;
            }

            snap->pool               = tier.pool;
            snap->entry              = 0;
            snap->resident_in_ram    = false;
            snap->shared_prefix_hash = 0;
            st.prefix_identity.clear();
            st.prefix_identity.append_generated(st.ledger.size(), 0);
            st.retained  = true;
            st.cacheable = true;

            const std::uint32_t frontier      = st.execution_frontier;
            const std::uint32_t ckpt_frontier = st.rewrite_checkpoint.frontier;
            const bool has_ckpt = snap->has_checkpoint && st.rewrite_checkpoint.valid;
            image->tier = std::move(snap);

            std::vector<std::uint32_t> boundaries{frontier};
            if (has_ckpt && ckpt_frontier != 0 && ckpt_frontier != frontier &&
                ckpt_frontier <= st.ledger.size()) {
                boundaries.push_back(ckpt_frontier);
            }
            const std::size_t index_bytes =
                sizeof(ArchivedSequence) + st.ledger.size() * (9 * sizeof(TokenId) + 1);
            if (core.archived_prefixes.insert(st.ledger, boundaries, image, index_bytes)) {
                ++restored;
                for (const auto& obj : image->tier->disk_objects) {
                    if (unique_keys.insert(obj.key).second) { unique_bytes += obj.bytes; }
                }
            } else {
                ++skipped;
            }
        }
        std::fprintf(stderr,
                     "disk prefix cache: restored %zu indexed prefixes (%zu skipped, %.2f GiB on NVMe) across restart\n",
                     restored, skipped, static_cast<double>(unique_bytes) / (1ULL << 30));
    } catch (const std::exception& err) {
        std::fprintf(stderr, "disk prefix cache: failed loading manifest %s: %s\n",
                     path.c_str(), err.what());
    }
}


/// Computes an optional per-range SHA-256 salt binding multimodal token types, 3D MRoPE positions,
/// and overlapping VisionItem identities. Returns std::nullopt on pure-text ranges so text-only
/// prefix keys stay bit-identical to pure-text sequences.
[[nodiscard]] inline std::optional<kvkeys::Digest>
multimodal_range_salt(const family::detail::ResidentPrefixIdentity& id,
                      std::size_t begin, std::size_t end) {
    if (id.text_only() || begin >= end || end > id.size()) { return std::nullopt; }
    const auto& types = id.token_types();
    const auto& pos   = id.positions();
    const auto& items = id.vision_items();
    bool dirty        = false;
    for (std::size_t i = begin; i < end; ++i) {
        if (types[i] != 0 ||
            pos[0][i] != static_cast<std::int32_t>(i) ||
            pos[1][i] != static_cast<std::int32_t>(i) ||
            pos[2][i] != static_cast<std::int32_t>(i)) {
            dirty = true;
            break;
        }
    }
    std::vector<const family::VisionItem*> overlapping;
    for (const auto& item : items) {
        if (item.token_spans.empty()) {
            dirty = true;
            overlapping.push_back(&item);
            continue;
        }
        const std::size_t ibegin = item.token_spans.front().begin;
        const std::size_t iend   = item.token_spans.back().begin + item.token_spans.back().count;
        if (iend > begin && ibegin < end) {
            dirty = true;
            overlapping.push_back(&item);
        }
    }
    if (!dirty) { return std::nullopt; }

    std::vector<std::uint8_t> buf;
    buf.reserve(16 + (end - begin) * 13ULL + overlapping.size() * 96ULL);
    append_u64_le(buf, static_cast<std::uint64_t>(begin));
    append_u64_le(buf, static_cast<std::uint64_t>(end));
    buf.insert(buf.end(), types.begin() + static_cast<std::ptrdiff_t>(begin),
               types.begin() + static_cast<std::ptrdiff_t>(end));
    for (int axis = 0; axis < 3; ++axis) {
        for (std::size_t i = begin; i < end; ++i) {
            append_u32_le(buf, static_cast<std::uint32_t>(pos[axis][i]));
        }
    }
    append_u64_le(buf, static_cast<std::uint64_t>(overlapping.size()));
    for (const auto* item : overlapping) {
        buf.push_back(static_cast<std::uint8_t>(item->modality));
        append_u32_le(buf, static_cast<std::uint32_t>(item->grid.temporal));
        append_u32_le(buf, static_cast<std::uint32_t>(item->grid.height));
        append_u32_le(buf, static_cast<std::uint32_t>(item->grid.width));
        append_u64_le(buf, static_cast<std::uint64_t>(item->patch_begin));
        append_u64_le(buf, static_cast<std::uint64_t>(item->patch_count));
        buf.insert(buf.end(), item->content_digest.begin(), item->content_digest.end());
        append_u64_le(buf, static_cast<std::uint64_t>(item->timestamps.size()));
        for (const double ts : item->timestamps) {
            std::uint64_t bits = 0;
            std::memcpy(&bits, &ts, sizeof(bits));
            append_u64_le(buf, bits);
        }
        append_u64_le(buf, static_cast<std::uint64_t>(item->token_spans.size()));
        for (const auto& sp : item->token_spans) {
            append_u64_le(buf, static_cast<std::uint64_t>(sp.begin));
            append_u64_le(buf, static_cast<std::uint64_t>(sp.count));
        }
    }
    return family::frontend_internal::sha256(buf);
}

inline void trim_default_cuda_mem_pool(int device_id) noexcept {
    cudaMemPool_t pool = nullptr;
    if (cudaDeviceGetDefaultMemPool(&pool, device_id) == cudaSuccess && pool != nullptr) {
        (void)cudaMemPoolTrimTo(pool, 0);
    }
    (void)cudaDeviceGraphMemTrim(device_id);
}

[[nodiscard]] inline std::size_t
aligned_prefix_ranges_bytes(const std::vector<ElasticPrefixRange>& ranges,
                            std::size_t granule_bytes) noexcept {
    if (ranges.empty() || granule_bytes == 0) { return 0; }
    std::vector<std::pair<std::size_t, std::size_t>> spans;
    spans.reserve(ranges.size());
    for (const ElasticPrefixRange& r : ranges) {
        if (r.byte_len == 0) { continue; }
        const std::size_t begin_g = r.byte_offset / granule_bytes;
        const std::size_t end_g =
            (r.byte_offset + r.byte_len + granule_bytes - 1U) / granule_bytes;
        spans.emplace_back(begin_g, end_g);
    }
    if (spans.empty()) { return 0; }
    std::sort(spans.begin(), spans.end());
    std::size_t granules  = 0;
    std::size_t cur_begin = spans.front().first;
    std::size_t cur_end   = spans.front().second;
    for (std::size_t i = 1; i < spans.size(); ++i) {
        if (spans[i].first <= cur_end) {
            cur_end = std::max(cur_end, spans[i].second);
        } else {
            granules += (cur_end - cur_begin);
            cur_begin = spans[i].first;
            cur_end   = spans[i].second;
        }
    }
    granules += (cur_end - cur_begin);
    return granules * granule_bytes;
}

[[nodiscard]] inline std::int64_t control_epoch_ms_now() noexcept {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

struct ScopedCudaDeviceNoThrow {
    int prev = -1;
    bool restore = false;
    explicit ScopedCudaDeviceNoThrow(int target) noexcept {
        if (target >= 0 && cudaGetDevice(&prev) == cudaSuccess) {
            if (prev != target) {
                if (cudaSetDevice(target) == cudaSuccess) {
                    restore = true;
                } else {
                    (void)cudaGetLastError();
                }
            }
        } else {
            (void)cudaGetLastError();
        }
    }
    ~ScopedCudaDeviceNoThrow() {
        if (restore && prev >= 0) {
            if (cudaSetDevice(prev) != cudaSuccess) { (void)cudaGetLastError(); }
        }
    }
};

[[nodiscard]] inline std::vector<kvtier::Key> disk_keys_less_sorted(std::vector<kvtier::Key> keys) {
    const auto less = [](const kvtier::Key& a, const kvtier::Key& b) {
        return std::memcmp(a.bytes.data(), b.bytes.data(), a.bytes.size()) < 0;
    };
    std::sort(keys.begin(), keys.end(), less);
    keys.erase(std::unique(keys.begin(), keys.end(),
                          [](const kvtier::Key& a, const kvtier::Key& b) { return a.bytes == b.bytes; }),
               keys.end());
    return keys;
}

[[nodiscard]] inline bool stage_disk_put_for_snapshot(
    const HostSnapshot& snap,
    ProgramImplCore::HostTier& tier,
    ProgramImplCore::HostTier::DiskPut& out) {
    if (!tier.disk_store || !tier.pool || !snap.resident_in_ram ||
        snap.disk_objects.empty() || !tier.pool->alive(snap.entry)) {
        return false;
    }
    const auto& refs = snap.disk_objects;
    std::vector<family::detail::HostKvPool::ObjectId> obj_ids;
    obj_ids.reserve(refs.size());
    for (auto cid : snap.chunk_objects) { obj_ids.push_back(cid); }
    if (refs.size() > snap.chunk_objects.size()) { obj_ids.push_back(snap.boundary); }
    if (snap.has_checkpoint) { obj_ids.push_back(snap.checkpoint); }
    if (obj_ids.size() != refs.size()) { return false; }

    std::vector<std::uint8_t> present(refs.size(), 0);
    tier.disk_store->contains(refs, present);
    std::vector<kvtier::ObjectRef> put_refs;
    std::vector<kvtier::Span> put_spans;
    std::vector<std::unique_ptr<std::byte[]>> staging;
    for (std::size_t i = 0; i < refs.size(); ++i) {
        if (present[i] != 0) { continue; }
        const auto oid = obj_ids[i];
        const std::size_t bc = tier.pool->block_count(oid);
        if (bc == 1) {
            put_refs.push_back(refs[i]);
            put_spans.push_back(kvtier::Span{
                tier.pool->block(oid, 0).data(), refs[i].bytes});
        } else if (bc > 1) {
            auto buf = std::make_unique_for_overwrite<std::byte[]>(refs[i].bytes);
            std::size_t copied = 0;
            for (std::size_t b = 0; b < bc && copied < refs[i].bytes; ++b) {
                auto blk = tier.pool->block(oid, b);
                const std::size_t n = std::min<std::size_t>(blk.size(), refs[i].bytes - copied);
                std::memcpy(buf.get() + copied, blk.data(), n);
                copied += n;
            }
            put_refs.push_back(refs[i]);
            put_spans.push_back(kvtier::Span{buf.get(), refs[i].bytes});
            staging.push_back(std::move(buf));
        }
    }
    if (put_refs.empty()) { return false; }
    auto lease = std::make_shared<family::detail::HostKvPool::Lease>(tier.pool->hold(snap.entry));
    if (!*lease) { return false; }
    std::vector<kvtier::Key> disk_keys;
    disk_keys.reserve(put_refs.size());
    for (const auto& pr : put_refs) {
        disk_keys.push_back(pr.key);
    }
    out.lease   = std::move(lease);
    out.staging = std::move(staging);
    out.keys    = std::move(disk_keys);
    out.ticket  = tier.disk_store->put(put_refs, put_spans);
    return true;
}

inline void splice_staged_disk_puts(ProgramImplCore::HostTier& tier) noexcept {
    std::deque<ProgramImplCore::HostTier::DiskPut> ready;
    {
        std::lock_guard lock(tier.disk_stage_mutex);
        if (tier.disk_stage_done.empty()) { return; }
        ready.swap(tier.disk_stage_done);
    }
    while (!ready.empty()) {
        tier.disk_puts.push_back(std::move(ready.front()));
        ready.pop_front();
        ++tier.disk_spills;
    }
}

inline void drain_disk_stage(ProgramImplCore::HostTier& tier) noexcept {
    {
        std::unique_lock lock(tier.disk_stage_mutex);
        tier.disk_stage_cv.wait(lock, [&] {
            return tier.disk_stage_queue.empty() && !tier.disk_stage_busy;
        });
    }
    splice_staged_disk_puts(tier);
}

inline void run_disk_stage_worker(ProgramImplCore::HostTier* tier) noexcept {
    for (;;) {
        ProgramImplCore::HostTier::DiskStageJob job;
        {
            std::unique_lock lock(tier->disk_stage_mutex);
            tier->disk_stage_cv.wait(lock, [&] {
                return tier->disk_stage_stop || !tier->disk_stage_queue.empty();
            });
            if (tier->disk_stage_stop && tier->disk_stage_queue.empty()) { return; }
            job = std::move(tier->disk_stage_queue.front());
            tier->disk_stage_queue.pop_front();
            tier->disk_stage_busy        = true;
            tier->disk_stage_active_keys = std::move(job.keys);
        }
        ProgramImplCore::HostTier::DiskPut dp;
        bool staged = false;
        try {
            if (const auto image = job.archived.lock(); image && image->tier) {
                staged = stage_disk_put_for_snapshot(*image->tier, *tier, dp);
            }
        } catch (...) {
            staged = false;
        }
        job.lease.reset();
        {
            std::lock_guard lock(tier->disk_stage_mutex);
            if (staged) { tier->disk_stage_done.push_back(std::move(dp)); }
            tier->disk_stage_active_keys.clear();
            tier->disk_stage_busy = false;
        }
        tier->disk_stage_cv.notify_all();
    }
}

inline constexpr std::uint32_t kChunkPages = kvtier::kChunkTokens / static_cast<std::uint32_t>(kPagedKVPageSize);

[[nodiscard]] inline std::uint32_t pages_for(std::uint32_t tokens) noexcept {
    return (tokens + static_cast<std::uint32_t>(kPagedKVPageSize) - 1) / static_cast<std::uint32_t>(kPagedKVPageSize);
}

/// Copies logical pages [first, last) of `pool` (device ids `ids[first..last)`) to or from a host
/// image that starts at logical page `image_first` and holds `image_pages` pages per plane, at
/// `host(plane)` -- PagedKVPool::download_pages_to's layout, for a slice of it.
inline void copy_pages(const PagedKVPool& pool, std::span<const std::int32_t> ids, std::uint32_t first,
                       std::uint32_t last, std::uint32_t image_first, std::uint32_t image_pages,
                       const std::function<std::byte*(std::size_t plane)>& host, bool to_host,
                       cudaStream_t stream) {
    if (last <= first) { return; }
    if (last > ids.size() || first < image_first || last > image_first + image_pages) {
        throw std::logic_error("host snapshot page range outside its image");
    }
    // Only a page-major pool maps in granules (PagedKVOccupancy::granule_pages), so this names
    // the layout without widening the pool's interface.
    const bool page_major = pool.occupancy().granule_pages != 0;
    // The full-context planes: all of them without a window class (window pages travel in the
    // boundary objects, never in chunks).
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    thread_local std::vector<void*> tl_dsts;
    thread_local std::vector<const void*> tl_srcs;
    thread_local std::vector<std::size_t> tl_sizes;
    tl_dsts.clear();
    tl_srcs.clear();
    tl_sizes.clear();
    for (std::size_t i = 0; i < pool.full_plane_count(); ++i) {
        const Tensor& plane     = pool.full_plane(i);
        const int page_axis     = page_major ? 3 : 2;
        const auto stride       = static_cast<std::size_t>(plane.nb[page_axis]);
        const std::size_t heads = page_major ? 1 : static_cast<std::size_t>(plane.ne[3]);
        std::byte* image        = host(i);
        auto* device_base       = static_cast<std::byte*>(plane.data);
        for (std::uint32_t run = first; run < last;) {
            std::uint32_t end = run + 1;
            while (end < last && ids[end] == ids[end - 1] + 1) { ++end; }
            std::byte* h = image + static_cast<std::size_t>(run - image_first) * stride;
            std::byte* d = device_base + static_cast<std::size_t>(ids[run]) * stride;
            const std::size_t width        = static_cast<std::size_t>(end - run) * stride;
            const std::size_t host_pitch   = static_cast<std::size_t>(image_pages) * stride;
            const std::size_t device_pitch = page_major ? width : static_cast<std::size_t>(plane.nb[3]);
            for (std::size_t hd = 0; hd < heads; ++hd) {
                std::byte* hh = h + hd * host_pitch;
                std::byte* dd = d + hd * device_pitch;
                tl_dsts.push_back(to_host ? hh : dd);
                tl_srcs.push_back(to_host ? dd : hh);
                tl_sizes.push_back(width);
            }
            run = end;
        }
    }
    if (!tl_dsts.empty()) {
        cudaMemcpyAttributes attr{};
        attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
        attr.flags          = cudaMemcpyFlagDefault;
        const cudaError_t be =
            cudaMemcpyBatchAsync(tl_dsts.data(), tl_srcs.data(), tl_sizes.data(), tl_dsts.size(),
                                 attr, stream);
        if (be == cudaSuccess) { return; }
        if (be != cudaErrorNotSupported) { CUDA_CHECK(be); }
        (void)cudaGetLastError();
    }
#endif
    for (std::size_t i = 0; i < pool.full_plane_count(); ++i) {
        const Tensor& plane     = pool.full_plane(i);
        const int page_axis     = page_major ? 3 : 2;
        const auto stride       = static_cast<std::size_t>(plane.nb[page_axis]);
        const std::size_t heads = page_major ? 1 : static_cast<std::size_t>(plane.ne[3]);
        std::byte* image        = host(i);
        auto* device_base       = static_cast<std::byte*>(plane.data);
        for (std::uint32_t run = first; run < last;) {
            std::uint32_t end = run + 1;
            while (end < last && ids[end] == ids[end - 1] + 1) { ++end; }
            std::byte* h = image + static_cast<std::size_t>(run - image_first) * stride;
            std::byte* d = device_base + static_cast<std::size_t>(ids[run]) * stride;
            const std::size_t width       = static_cast<std::size_t>(end - run) * stride;
            const std::size_t host_pitch  = static_cast<std::size_t>(image_pages) * stride;
            const std::size_t device_pitch = page_major ? width : static_cast<std::size_t>(plane.nb[3]);
            if (to_host) {
                CUDA_CHECK(cudaMemcpy2DAsync(h, host_pitch, d, device_pitch, width, heads,
                                             cudaMemcpyDeviceToHost, stream));
            } else {
                CUDA_CHECK(cudaMemcpy2DAsync(d, device_pitch, h, host_pitch, width, heads,
                                             cudaMemcpyHostToDevice, stream));
            }
            run = end;
        }
    }
}

/// Lays pieces one after another in blocks of `block_bytes`, a piece never straddling two.
struct Packer {
    std::size_t block_bytes;
    std::uint32_t block = 0;
    std::size_t offset  = 0;
    bool fits           = true;
    HostSnapshot::Piece place(std::size_t bytes) {
        if (bytes > block_bytes) { fits = false; return {}; }
        if (offset + bytes > block_bytes) {
            ++block;
            offset = 0;
        }
        HostSnapshot::Piece piece{block, offset, bytes};
        offset += archive_aligned(bytes);
        return piece;
    }
    [[nodiscard]] std::size_t total() const noexcept { return static_cast<std::size_t>(block) * block_bytes + std::max<std::size_t>(offset, 1); }
};

inline void append_u64(std::vector<std::uint8_t>& out, std::uint64_t value) {
    for (int i = 0; i < 8; ++i) { out.push_back(static_cast<std::uint8_t>(value >> (8 * i))); }
}

} // namespace host_tier_detail

cudaEvent_t ProgramImplCore::HostTier::event() {
    if (!spare_events.empty()) {
        cudaEvent_t event = spare_events.back();
        spare_events.pop_back();
        return event;
    }
    cudaEvent_t event = nullptr;
    CUDA_CHECK(cudaEventCreate(&event));
    return event;
}

void ProgramImplCore::HostTier::recycle(cudaEvent_t event) noexcept {
    if (event != nullptr) {
        try { spare_events.push_back(event); } catch (...) { (void)cudaEventDestroy(event); }
    }
}

struct ProgramImplCore::HostTier::ActiveSpill {
    std::shared_ptr<family::detail::HostKvPool> pool;
    family::detail::HostKvPool::EntryId entry = 0;
    family::detail::HostKvPool::Lease lease;
    std::uint32_t frontier      = 0;
    std::uint32_t chunks        = 0;
    std::uint32_t text_pages    = 0;
    std::uint32_t backend_pages = 0;
    std::uint32_t backend_tokens = 0;
    std::uint32_t text_kv_valid  = 0;
    std::uint32_t mtp_kv_valid  = 0;
    std::uint32_t dflash_context_frontier = 0;
    std::uint32_t mtp_draft_count         = 0;
    std::array<TokenId, family::kMtpDecodeMaximumDrafts> mtp_drafts{};
    bool has_backend                      = false;
    std::vector<family::detail::HostKvPool::ObjectId> chunk_objects;
    family::detail::HostKvPool::ObjectId boundary = 0;
    std::vector<HostSnapshot::Piece> tail_text, tail_backend, state, window;
    std::vector<std::uint32_t> window_logical;
    std::uint64_t bytes = 0;
    ~ActiveSpill() {
        lease.reset();
        if (pool && entry != 0) { pool->drop_entry(entry); }
    }
};

ProgramImplCore::HostTier::~HostTier() {
    if (copy_stream != nullptr) { (void)cudaStreamSynchronize(copy_stream); }
    if (disk_stage_thread.joinable()) {
        {
            std::lock_guard lock(disk_stage_mutex);
            disk_stage_stop = true;
        }
        disk_stage_cv.notify_all();
        disk_stage_thread.join();
    }
    host_tier_detail::splice_staged_disk_puts(*this);
    {
        std::lock_guard<std::mutex> lock(host_tier_detail::manifest_mutex());
        host_tier_detail::manifest_registry().erase(this);
    }
    if (disk_store) {
        disk_store->set_listener({});
        while (!disk_puts.empty()) {
            const int st = disk_store->poll(disk_puts.front().ticket);
            if (st != SINFER_KVTIER_PENDING) {
                disk_puts.pop_front();
            } else {
                std::this_thread::sleep_for(std::chrono::microseconds(100));
            }
        }
        disk_store.reset();
    }
    for (auto& copy : copies) {
        if (copy.start) { (void)cudaEventDestroy(copy.start); }
        if (copy.done) { (void)cudaEventDestroy(copy.done); }
    }
    copies.clear();
    active_spills.clear();
    for (cudaEvent_t event : spare_events) { (void)cudaEventDestroy(event); }
    if (copy_stream != nullptr) { (void)cudaStreamDestroy(copy_stream); }
    if (pool) { pool->drop_owner(owner); }
}

void ProgramImplCore::configure_host_tier(const std::optional<std::size_t>& budget,
                                          std::uint64_t weights_identity,
                                          const std::optional<std::size_t>& disk_budget,
                                          const std::string& disk_dir) {
    using namespace host_tier_detail;
    spill_weights_identity_ = weights_identity;
    std::optional<std::size_t> resolved_disk_budget = disk_budget;
    if (!resolved_disk_budget) {
        if (const char* raw = std::getenv("LUMENFOLD_PREFIX_CACHE_DISK_GB");
            raw != nullptr && *raw != '\0') {
            char* end        = nullptr;
            const double gib = std::strtod(raw, &end);
            if (end != raw && *end == '\0' && gib >= 0.0 && gib <= 16384.0) {
                resolved_disk_budget = static_cast<std::size_t>(gib * static_cast<double>(1ULL << 30));
            }
        }
    }
    std::optional<std::size_t> effective_budget = budget;
    if (!effective_budget && resolved_disk_budget && *resolved_disk_budget > 0) {
        effective_budget = kArchivedPrefixBytes;
    }
    if (!effective_budget) { return; }
    host_tier  = true;
    auto tier  = std::make_unique<HostTier>();
    tier->budget = *effective_budget;
    // The pool decides what stays; the index only finds it.
    archived_prefixes.configure(std::numeric_limits<std::size_t>::max() / 4, std::size_t{1} << 20);
    const auto& text_pool           = decoder->text_kv.pool();
    const PagedKVPool* backend_pool = backend_kv_cache() ? &backend_kv_cache()->pool() : nullptr;
    auto& model = tier->model;
    for (const std::uint64_t value :
         {weights_identity, static_cast<std::uint64_t>(cfg.layers), static_cast<std::uint64_t>(cfg.hidden),
          static_cast<std::uint64_t>(cfg.token_domain), static_cast<std::uint64_t>(kv_dtype),
          static_cast<std::uint64_t>(kv_quant_group), static_cast<std::uint64_t>(speculative_backend),
          static_cast<std::uint64_t>(draft_window), static_cast<std::uint64_t>(static_cast<std::uint32_t>(stage.first)),
          static_cast<std::uint64_t>(static_cast<std::uint32_t>(stage.last)),
          static_cast<std::uint64_t>(kPagedKVPageSize), static_cast<std::uint64_t>(text_pool.plane_count()),
          static_cast<std::uint64_t>(backend_pool ? backend_pool->plane_count() : 0)}) {
        append_u64(model, value);
    }
    std::size_t offset = 0;
    // The full-context planes (all of them without a window class: window pages are not in chunks).
    for (std::size_t plane = 0; plane < text_pool.full_plane_count(); ++plane) {
        append_u64(model, text_pool.image_plane_bytes(plane, 1));
        tier->text_offset.push_back(offset);
        offset += archive_aligned(text_pool.image_plane_bytes(plane, kChunkPages));
    }
    for (std::size_t plane = 0; backend_pool && plane < backend_pool->plane_count(); ++plane) {
        append_u64(model, backend_pool->image_plane_bytes(plane, 1));
        tier->backend_offset.push_back(offset);
        offset += archive_aligned(backend_pool->image_plane_bytes(plane, kChunkPages));
    }
    // A checkpoint's state has the current state's geometry (its slot is mapped only while a lane
    // holds one, so it cannot be asked here).
    std::size_t largest = 0;
    for (const auto& tensor : prefix_state_tensors(sequences.front(), false)) {
        largest = std::max(largest, tensor.bytes());
    }
    tier->block_bytes = (std::max(offset, largest) + 4095) / 4096 * 4096;
    tier->lane_copy.assign(max_concurrency, nullptr);
    tier->lane_snapshot.resize(max_concurrency);
    tier->lane_parent.resize(max_concurrency);
    tier->lane_started.assign(max_concurrency, 0);
    tier->active_spills.resize(max_concurrency);
    if (*effective_budget != 0) {
        const auto started = std::chrono::steady_clock::now();
        std::string error;
        tier->pool = family::detail::HostKvPool::attach(tier->block_bytes, *effective_budget, &error);
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        if (!tier->pool) {
            std::fprintf(stderr,
                         "host prefix cache: %.1f GiB page-locked for GPU %d not available (%s)\n",
                         static_cast<double>(*effective_budget) / (1ULL << 30), device.device, error.c_str());
        } else {
            tier->budget = tier->pool->capacity_bytes();
            tier->owner  = tier->pool->add_owner();
            {
                int prio_lo = 0, prio_hi = 0;
                const bool has_prio =
                    (cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi) == cudaSuccess) &&
                    (prio_lo != prio_hi);
                if (!has_prio) { (void)cudaGetLastError(); }
                CUDA_CHECK(has_prio
                               ? cudaStreamCreateWithPriority(&tier->copy_stream, cudaStreamNonBlocking, prio_lo)
                               : cudaStreamCreateWithFlags(&tier->copy_stream, cudaStreamNonBlocking));
            }
            std::fprintf(stderr,
                         "host prefix cache: %.1f GiB page-locked for GPU %d in %.1f s (%.1f MiB blocks, "
                         "process pool %.1f GiB)\n",
                         static_cast<double>(tier->budget) / (1ULL << 30), device.device, seconds,
                         static_cast<double>(tier->block_bytes) / (1 << 20),
                         static_cast<double>(tier->pool->capacity_bytes()) / (1ULL << 30));
        }
    }
    // Always initialize NVMe disk tier independently of pinned host RAM pool success.
    if (resolved_disk_budget && *resolved_disk_budget > 0) {
        std::string dir = disk_dir;
        if (dir.empty()) {
            if (const char* env_dir = std::getenv("LUMENFOLD_PREFIX_CACHE_DISK_DIR");
                env_dir != nullptr && *env_dir != '\0') {
                dir = env_dir;
            } else if (const char* xdg = std::getenv("XDG_CACHE_HOME");
                       xdg != nullptr && *xdg != '\0') {
                dir = (std::filesystem::path(xdg) / "lumenfold" / "kv_tier").string();
            } else if (const char* home = std::getenv("HOME");
                       home != nullptr && *home != '\0') {
                dir = (std::filesystem::path(home) / ".cache" / "lumenfold" / "kv_tier").string();
            } else {
                dir = "/tmp/lumenfold-kv-tier";
            }
        }
        try {
            tier->disk_store = std::make_shared<family::detail::FileKvStore>(dir, *resolved_disk_budget);
            HostTier* raw    = tier.get();
            tier->disk_store->set_listener(
                [raw](std::span<const kvtier::ObjectRef> objects, bool stored) {
                    if (stored) { return; }
                    std::lock_guard lock(raw->disk_mutex);
                    for (const auto& obj : objects) { raw->disk_evicted.push_back(obj.key); }
                });
            // If pinned RAM pool failed (or --prefix-cache-host-gb 0), create a bounded
            // pageable staging pool so NVMe disk tier remains fully operational.
            if (!tier->pool) {
                std::size_t avail_bytes = 256ULL << 20;
                {
                    std::ifstream in("/proc/meminfo");
                    std::string key, unit;
                    std::size_t kb = 0;
                    while (in >> key >> kb >> unit) {
                        if (key == "MemAvailable:") {
                            avail_bytes = kb * 1024ULL;
                            break;
                        }
                    }
                }
                const std::size_t max_stage_bytes =
                    std::min<std::size_t>(512ULL << 20, avail_bytes / 8);
                const std::size_t min_stage_blocks = 8;
                const std::size_t stage_blocks =
                    std::max<std::size_t>(min_stage_blocks, max_stage_bytes / tier->block_bytes);
                tier->pool   = family::detail::HostKvPool::create_unpinned(tier->block_bytes, stage_blocks);
                tier->budget = 0;
                tier->owner  = tier->pool->add_owner();
                {
                int prio_lo = 0, prio_hi = 0;
                const bool has_prio =
                    (cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi) == cudaSuccess) &&
                    (prio_lo != prio_hi);
                if (!has_prio) { (void)cudaGetLastError(); }
                CUDA_CHECK(has_prio
                               ? cudaStreamCreateWithPriority(&tier->copy_stream, cudaStreamNonBlocking, prio_lo)
                               : cudaStreamCreateWithFlags(&tier->copy_stream, cudaStreamNonBlocking));
            }
                std::fprintf(stderr,
                             "host prefix cache: using %.1f MiB pageable staging pool (%zu blocks) "
                             "to keep NVMe disk tier active without page-locked RAM\n",
                             static_cast<double>(tier->pool->capacity_bytes()) / (1ULL << 20),
                             stage_blocks);
            }
            std::fprintf(stderr,
                         "disk prefix cache: %.1f GiB at %s (O_DIRECT=%s, fallbacks=%llu, corrupt_removed=%llu, entries=%zu, used=%.2f GiB)\n",
                         static_cast<double>(*resolved_disk_budget) / (1ULL << 30), dir.c_str(),
                         tier->disk_store->direct_io() ? "on" : "fallback",
                         static_cast<unsigned long long>(tier->disk_store->direct_io_fallbacks()),
                         static_cast<unsigned long long>(tier->disk_store->corrupt_removed()),
                         tier->disk_store->entry_count(),
                         static_cast<double>(tier->disk_store->used_bytes()) / (1ULL << 30));
            const std::filesystem::path manifest_path =
                std::filesystem::path(dir) / "prefix_index.v1.bin";
            const std::uint32_t win_planes =
                static_cast<std::uint32_t>(text_pool.window_plane_count());
            {
                std::lock_guard<std::mutex> lock(host_tier_detail::manifest_mutex());
                host_tier_detail::manifest_registry()[tier.get()] =
                    host_tier_detail::DiskManifestMeta{
                        manifest_path, tier->model, tier->block_bytes, win_planes, {}, false};
            }
            host_tier_detail::load_disk_prefix_manifest(*this, *tier, manifest_path, win_planes);
            tier->disk_stage_thread =
                std::thread(host_tier_detail::run_disk_stage_worker, tier.get());
        } catch (const std::exception& err) {
            std::fprintf(stderr, "disk prefix cache disabled (%s): %s\n", dir.c_str(), err.what());
            tier->disk_store.reset();
        }
    }
    if (!tier->pool && !tier->disk_store) {
        // Revert cleanly so the 512 MiB archived_prefixes fallback stays functional instead of
        // silently dropping every evicted conversation.
        host_tier = false;
        archived_prefixes.configure(kArchivedPrefixBytes, 1024);
        std::fprintf(stderr,
                     "host prefix cache: neither host RAM pool nor disk tier active; "
                     "falling back to %.1f MiB archived_prefixes cache\n",
                     static_cast<double>(kArchivedPrefixBytes) / (1ULL << 20));
        return;
    }
    host_tier_state = std::move(tier);
}

bool ProgramImplCore::lane_has_current_snapshot(std::uint32_t lane) const noexcept {
    if (!host_tier_state || lane >= host_tier_state->lane_snapshot.size()) { return false; }
    const auto image = host_tier_state->lane_snapshot[lane].lock();
    if (!image || !image->tier || !host_tier_state->pool) { return false; }
    const SequenceState& sequence = sequences[lane];
    try {
        if (!sequence.retained || image->state.ledger.size() != sequence.ledger.size() ||
            image->state.execution_frontier != sequence.execution_frontier) {
            return false;
        }
        if (image->tier->resident_in_ram && host_tier_state->pool->alive(image->tier->entry)) {
            return true;
        }
        if (host_tier_state->disk_store && !image->tier->disk_objects.empty()) {
            std::vector<std::uint8_t> present(image->tier->disk_objects.size(), 0);
            host_tier_state->disk_store->contains(image->tier->disk_objects, present);
            return std::all_of(present.begin(), present.end(), [](std::uint8_t p) { return p != 0; });
        }
        return false;
    } catch (...) {
        return false;
    }
}

void ProgramImplCore::fence_lane_copies(std::uint32_t lane) noexcept {
    if (!host_tier_state || lane >= host_tier_state->lane_copy.size()) { return; }
    cudaEvent_t& event = host_tier_state->lane_copy[lane];
    if (event == nullptr) { return; }
    // A copy still reads (or writes) this lane's pages and state: everything the compute stream
    // does from here on comes after it. The host does not wait.
    if (cudaStreamWaitEvent(device.stream, event, 0) != cudaSuccess) { (void)cudaGetLastError(); }
    event = nullptr;
}

void ProgramImplCore::poll_host_copies() noexcept {
    if (!host_tier_state) { return; }
    auto& tier = *host_tier_state;
    while (!tier.copies.empty()) {
        auto& copy = tier.copies.front();
        const cudaError_t state = cudaEventQuery(copy.done);
        if (state == cudaErrorNotReady) { break; }
        if (state != cudaSuccess) { (void)cudaGetLastError(); }
        float ms = 0.0F;
        if (cudaEventElapsedTime(&ms, copy.start, copy.done) == cudaSuccess) {
            (copy.reason == host_tier_detail::kRestore ? tier.restore_ms : tier.offload_ms).add(ms);
        } else {
            (void)cudaGetLastError();
        }
        try {
            if (!copy.created.empty() && tier.pool) { tier.pool->mark_ready(copy.created); }
            if (!copy.skip_disk && copy.reason != host_tier_detail::kRestore && tier.disk_store && tier.pool) {
                if (const auto image = copy.archived.lock(); image && image->tier &&
                    image->tier->resident_in_ram && !image->tier->disk_objects.empty() &&
                    tier.pool->alive(image->tier->entry)) {
                    std::vector<kvtier::Key> keys;
                    keys.reserve(image->tier->disk_objects.size());
                    for (const auto& obj : image->tier->disk_objects) { keys.push_back(obj.key); }
                    if (tier.disk_stage_thread.joinable()) {
                        auto lease = copy.lease;
                        {
                            std::lock_guard lock(tier.disk_stage_mutex);
                            tier.disk_stage_queue.push_back(
                                HostTier::DiskStageJob{copy.archived, std::move(lease), std::move(keys)});
                        }
                        tier.disk_stage_cv.notify_one();
                    } else {
                        HostTier::DiskPut dp;
                        if (host_tier_detail::stage_disk_put_for_snapshot(*image->tier, tier, dp)) {
                            tier.disk_puts.push_back(std::move(dp));
                            ++tier.disk_spills;
                        }
                    }
                }
            }
        } catch (...) {}
        if (copy.lane < tier.lane_copy.size() && tier.lane_copy[copy.lane] == copy.done) {
            tier.lane_copy[copy.lane] = nullptr;
        }
        tier.recycle(copy.start);
        tier.recycle(copy.done);
        tier.copies.pop_front();
    }
    if (tier.disk_store) {
        host_tier_detail::splice_staged_disk_puts(tier);
        bool any_finished = false;
        for (auto it = tier.disk_puts.begin(); it != tier.disk_puts.end();) {
            const int st = tier.disk_store->poll(it->ticket);
            if (st == SINFER_KVTIER_PENDING) {
                ++it;
            } else {
                if (st == SINFER_KVTIER_DONE) { any_finished = true; }
                it = tier.disk_puts.erase(it);
            }
        }
        if (any_finished) { host_tier_detail::mark_disk_manifest_dirty(&tier); }
        flush_pending_disk_erases();
        if (any_finished || !tier.disk_puts.empty()) {
            host_tier_detail::save_disk_prefix_manifest(*this, tier, tier.disk_puts.empty() && any_finished);
        }
    }
}

void ProgramImplCore::drain_host_losses() {
    if (!host_tier_state || !host_tier_state->pool) { return; }
    auto& tier          = *host_tier_state;
    auto clear_shared   = [&](std::uint64_t hash) {
        if (hash == 0) { return; }
        const auto it = shared_prefixes.find(hash);
        if (it != shared_prefixes.end() && it->second) { it->second->host_offloaded = false; }
    };
    auto dropped = tier.pool->take_dropped(tier.owner);
    std::vector<kvtier::Key> orphan_disk_keys;
    auto collect_orphan_disk = [&](const ArchivedSequence& value) {
        if (tier.disk_store && value.tier) {
            for (const auto& obj : value.tier->disk_objects) {
                orphan_disk_keys.push_back(obj.key);
            }
        }
    };
    if (!dropped.empty()) {
        std::sort(dropped.begin(), dropped.end());
        auto handle_dropped_archive = [&](const ArchivedSequence& value) {
            if (!value.tier || !value.tier->resident_in_ram ||
                !std::binary_search(dropped.begin(), dropped.end(), value.tier->entry)) {
                return false;
            }
            if (tier.disk_store && !value.tier->disk_objects.empty()) {
                std::vector<std::uint8_t> present(value.tier->disk_objects.size(), 0);
                tier.disk_store->contains(value.tier->disk_objects, present);
                const bool all_on_disk = std::all_of(present.begin(), present.end(),
                                                     [](std::uint8_t p) { return p != 0; });
                if (all_on_disk) {
                    value.tier->resident_in_ram = false;
                    value.tier->entry           = 0;
                    value.tier->chunk_objects.clear();
                    value.tier->boundary   = 0;
                    value.tier->checkpoint = 0;
                    return false;
                }
            }
            clear_shared(value.tier->shared_prefix_hash);
            collect_orphan_disk(value);
            return true;
        };
        (void)archived_prefixes.erase_if(handle_dropped_archive);
        for (auto it = control_sessions_map.begin(); it != control_sessions_map.end();) {
            auto img = it->second.pinned_archive ? it->second.pinned_archive : it->second.weak_archive.lock();
            if (img && handle_dropped_archive(*img)) {
                it->second.pinned_archive.reset();
                it->second.weak_archive.reset();
                bool has_lane = false;
                for (std::uint32_t l = 0; l < max_concurrency; ++l) {
                    if (sequences[l].retained && sequences[l].session_id == it->first) {
                        has_lane = true;
                        break;
                    }
                }
                if (!has_lane) {
                    it = control_sessions_map.erase(it);
                    continue;
                }
            }
            ++it;
        }
    }
    if (tier.disk_store) {
        std::vector<kvtier::Key> disk_lost;
        {
            std::lock_guard lock(tier.disk_mutex);
            disk_lost.swap(tier.disk_evicted);
        }
        if (!disk_lost.empty()) {
            const auto key_less = [](const kvtier::Key& a, const kvtier::Key& b) {
                return std::memcmp(a.bytes.data(), b.bytes.data(), a.bytes.size()) < 0;
            };
            std::sort(disk_lost.begin(), disk_lost.end(), key_less);
            auto handle_disk_lost = [&](const ArchivedSequence& value) {
                if (!value.tier) { return false; }
                bool lost_any = false;
                for (const auto& obj : value.tier->disk_objects) {
                    if (std::binary_search(disk_lost.begin(), disk_lost.end(), obj.key, key_less)) {
                        lost_any = true;
                        break;
                    }
                }
                if (!lost_any) { return false; }
                if (value.tier->resident_in_ram) {
                    // Still alive in DDR5 RAM: clear stale disk_objects unless the background disk
                    // stage worker currently holds/references them, and schedule remaining unshared
                    // fragments for orphan cleanup.
                    bool staging_busy = false;
                    {
                        std::lock_guard lock(tier.disk_stage_mutex);
                        for (const auto& obj : value.tier->disk_objects) {
                            if (std::find(tier.disk_stage_active_keys.begin(),
                                          tier.disk_stage_active_keys.end(),
                                          obj.key) != tier.disk_stage_active_keys.end()) {
                                staging_busy = true;
                                break;
                            }
                            for (const auto& job : tier.disk_stage_queue) {
                                if (std::find(job.keys.begin(), job.keys.end(), obj.key) !=
                                    job.keys.end()) {
                                    staging_busy = true;
                                    break;
                                }
                            }
                            if (staging_busy) { break; }
                        }
                    }
                    if (staging_busy) { return false; }
                    for (const auto& obj : value.tier->disk_objects) {
                        if (!std::binary_search(disk_lost.begin(), disk_lost.end(), obj.key, key_less)) {
                            orphan_disk_keys.push_back(obj.key);
                        }
                    }
                    value.tier->disk_objects.clear();
                    return false;
                }
                clear_shared(value.tier->shared_prefix_hash);
                for (const auto& obj : value.tier->disk_objects) {
                    if (!std::binary_search(disk_lost.begin(), disk_lost.end(), obj.key, key_less)) {
                        orphan_disk_keys.push_back(obj.key);
                    }
                }
                return true;
            };
            (void)archived_prefixes.erase_if(handle_disk_lost);
            for (auto it = control_sessions_map.begin(); it != control_sessions_map.end();) {
                auto img = it->second.pinned_archive ? it->second.pinned_archive : it->second.weak_archive.lock();
                if (img && handle_disk_lost(*img)) {
                    it->second.pinned_archive.reset();
                    it->second.weak_archive.reset();
                    bool has_lane = false;
                    for (std::uint32_t l = 0; l < max_concurrency; ++l) {
                        if (sequences[l].retained && sequences[l].session_id == it->first) {
                            has_lane = true;
                            break;
                        }
                    }
                    if (!has_lane) {
                        it = control_sessions_map.erase(it);
                        continue;
                    }
                }
                ++it;
            }
        }
        if (!orphan_disk_keys.empty()) {
            tier.pending_disk_erases.insert(tier.pending_disk_erases.end(),
                                            orphan_disk_keys.begin(),
                                            orphan_disk_keys.end());
            flush_pending_disk_erases();
        }
    }
}

void ProgramImplCore::flush_pending_disk_erases() noexcept {
    if (!host_tier_state || !host_tier_state->disk_store) { return; }
    auto& tier = *host_tier_state;
    if (tier.pending_disk_erases.empty()) { return; }
    try {
        const auto key_less = [](const kvtier::Key& a, const kvtier::Key& b) {
            return std::memcmp(a.bytes.data(), b.bytes.data(), a.bytes.size()) < 0;
        };
        const auto key_eq = [](const kvtier::Key& a, const kvtier::Key& b) {
            return a.bytes == b.bytes;
        };
        std::sort(tier.pending_disk_erases.begin(), tier.pending_disk_erases.end(), key_less);
        tier.pending_disk_erases.erase(
            std::unique(tier.pending_disk_erases.begin(), tier.pending_disk_erases.end(), key_eq),
            tier.pending_disk_erases.end());

        std::vector<kvtier::Key> in_flight_keys;
        for (const auto& copy : tier.copies) {
            if (const auto arch = copy.archived.lock(); arch && arch->tier) {
                for (const auto& obj : arch->tier->disk_objects) {
                    in_flight_keys.push_back(obj.key);
                }
            }
        }
        for (const auto& dp : tier.disk_puts) {
            for (const auto& key : dp.keys) { in_flight_keys.push_back(key); }
        }
        {
            std::lock_guard lock(tier.disk_stage_mutex);
            for (const auto& key : tier.disk_stage_active_keys) { in_flight_keys.push_back(key); }
            for (const auto& job : tier.disk_stage_queue) {
                for (const auto& key : job.keys) { in_flight_keys.push_back(key); }
            }
            for (const auto& dp : tier.disk_stage_done) {
                for (const auto& key : dp.keys) { in_flight_keys.push_back(key); }
            }
        }
        for (const auto& key : tier.in_flight_disk_reads) { in_flight_keys.push_back(key); }
        std::sort(in_flight_keys.begin(), in_flight_keys.end(), key_less);

        std::vector<kvtier::Key> live_archived_keys;
        (void)archived_prefixes.erase_if([&](const ArchivedSequence& value) {
            if (value.tier) {
                for (const auto& obj : value.tier->disk_objects) {
                    live_archived_keys.push_back(obj.key);
                }
            }
            return false;
        });
        for (const auto& entry : control_sessions_map) {
            if (auto img = entry.second.pinned_archive ? entry.second.pinned_archive
                                                       : entry.second.weak_archive.lock()) {
                if (img->tier) {
                    for (const auto& obj : img->tier->disk_objects) {
                        live_archived_keys.push_back(obj.key);
                    }
                }
            }
        }
        std::sort(live_archived_keys.begin(), live_archived_keys.end(), key_less);

        std::vector<kvtier::Key> defer;
        std::vector<kvtier::Key> to_erase;
        for (const auto& key : tier.pending_disk_erases) {
            if (std::binary_search(in_flight_keys.begin(), in_flight_keys.end(), key, key_less)) {
                defer.push_back(key);
            } else if (!std::binary_search(live_archived_keys.begin(), live_archived_keys.end(), key, key_less)) {
                to_erase.push_back(key);
            }
        }
        tier.pending_disk_erases.swap(defer);
        if (!to_erase.empty()) {
            tier.disk_store->erase(to_erase);
            std::sort(to_erase.begin(), to_erase.end(), key_less);
            std::lock_guard lock(tier.disk_mutex);
            tier.disk_evicted.erase(
                std::remove_if(tier.disk_evicted.begin(), tier.disk_evicted.end(),
                               [&](const kvtier::Key& k) {
                                   return std::binary_search(to_erase.begin(), to_erase.end(), k, key_less);
                               }),
                tier.disk_evicted.end());
        }
    } catch (...) {}
}

bool ProgramImplCore::wait_for_host_room(std::chrono::steady_clock::time_point deadline) noexcept {
    if (!host_tier_state || !host_tier_state->pool) { return false; }
    auto& tier = *host_tier_state;
    const auto total_pins = [&]() noexcept {
        return tier.copies.size() + (tier.disk_store ? tier.disk_puts.size() : std::size_t{0});
    };
    const std::size_t init_pins   = total_pins();
    const std::size_t init_leases = tier.pool->active_leases();
    const std::size_t init_free   = tier.pool->free_bytes();
    poll_host_copies();
    try { drain_host_losses(); } catch (...) {}
    if (total_pins() < init_pins || tier.pool->active_leases() < init_leases ||
        tier.pool->free_bytes() > init_free) {
        return true;
    }
    auto backoff = std::chrono::microseconds(200);
    while (std::chrono::steady_clock::now() < deadline) {
        const std::size_t cur_pins   = total_pins();
        const std::size_t cur_leases = tier.pool->active_leases();
        const std::size_t cur_free   = tier.pool->free_bytes();
        if (cur_pins == 0 && cur_leases == 0 && !tier.pool->has_inflight_writes()) {
            return false;
        }
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) { break; }
        const auto step_deadline = std::min(deadline, now + backoff);
        if (cur_pins > 0) {
            std::this_thread::sleep_until(step_deadline);
        } else {
            tier.pool->wait_for_room_change(step_deadline, cur_free, cur_leases);
        }
        poll_host_copies();
        try { drain_host_losses(); } catch (...) {}
        if (total_pins() < init_pins || tier.pool->active_leases() < init_leases ||
            tier.pool->free_bytes() > init_free) {
            return true;
        }
        backoff = std::min(backoff * 2, std::chrono::microseconds(2000));
    }
    poll_host_copies();
    try { drain_host_losses(); } catch (...) {}
    return total_pins() < init_pins || tier.pool->active_leases() < init_leases ||
           tier.pool->free_bytes() > init_free;
}

bool ProgramImplCore::has_host_snapshot(const ArchivedSequence& image) noexcept {
    if (!image.tier || !host_tier_state || !host_tier_state->pool) { return false; }
    poll_host_copies();
    try { drain_host_losses(); } catch (...) { return false; }
    const auto& tier = *host_tier_state;
    if (image.tier->resident_in_ram) {
        return tier.pool->alive(image.tier->entry);
    }
    if (!tier.disk_store || image.tier->disk_objects.empty()) { return false; }
    try {
        std::vector<std::uint8_t> present(image.tier->disk_objects.size(), 0);
        tier.disk_store->contains(image.tier->disk_objects, present);
        return std::all_of(present.begin(), present.end(), [](std::uint8_t p) { return p != 0; });
    } catch (...) {
        return false;
    }
}

std::shared_ptr<family::detail::HostKvPool::Lease> ProgramImplCore::lease_host_snapshot(const ArchivedSequence& image) {
    if (!image.tier || !host_tier_state || !host_tier_state->pool) { return nullptr; }
    poll_host_copies();
    drain_host_losses();
    auto& tier = *host_tier_state;
    if (!image.tier->resident_in_ram) {
        if (!tier.disk_store || image.tier->disk_objects.empty()) { return nullptr; }
        const auto& refs = image.tier->disk_objects;
        std::vector<std::uint8_t> present(refs.size(), 0);
        tier.disk_store->contains(refs, present);
        for (const std::uint8_t p : present) {
            if (p == 0) { return nullptr; }
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(5000);
        std::vector<family::detail::HostKvPool::Placement> placements;
        std::vector<family::detail::HostKvPool::ObjectId> objects;
        std::vector<family::detail::HostKvPool::ObjectId> created;
        std::vector<kvtier::ObjectRef> fetch_refs;
        std::vector<kvtier::Span> fetch_spans;
        std::vector<std::pair<family::detail::HostKvPool::ObjectId, std::vector<std::byte>>> multi_block_targets;
        for (;;) {
            placements.clear();
            objects.clear();
            created.clear();
            fetch_refs.clear();
            fetch_spans.clear();
            multi_block_targets.clear();
            placements.reserve(refs.size());
            objects.reserve(refs.size());
            bool room_ok = true;
            for (std::size_t i = 0; i < refs.size(); ++i) {
                auto placement = tier.pool->acquire(refs[i], tier.owner);
                if (!placement) {
                    tier.pool->release_objects(placements);
                    room_ok = false;
                    break;
                }
                placements.push_back(*placement);
                objects.push_back(placement->object);
                if (placement->created) {
                    created.push_back(placement->object);
                    fetch_refs.push_back(refs[i]);
                    const std::size_t bc = tier.pool->block_count(placement->object);
                    if (bc == 1) {
                        fetch_spans.push_back(kvtier::Span{
                            tier.pool->block(placement->object, 0).data(), refs[i].bytes});
                    } else {
                        multi_block_targets.emplace_back(
                            placement->object, std::vector<std::byte>(refs[i].bytes));
                        fetch_spans.push_back(kvtier::Span{
                            multi_block_targets.back().second.data(), refs[i].bytes});
                    }
                }
            }
            if (room_ok) { break; }
            if (!wait_for_host_room(deadline)) { return nullptr; }
        }
        if (!fetch_refs.empty()) {
            const std::size_t read_pin_base = tier.in_flight_disk_reads.size();
            for (const auto& ref : fetch_refs) {
                tier.in_flight_disk_reads.push_back(ref.key);
            }
            struct ReadPinGuard {
                ProgramImplCore* core;
                ProgramImplCore::HostTier& tier;
                std::size_t base;
                ~ReadPinGuard() {
                    if (tier.in_flight_disk_reads.size() > base) {
                        tier.in_flight_disk_reads.resize(base);
                    }
                    if (!tier.pending_disk_erases.empty()) {
                        core->flush_pending_disk_erases();
                    }
                }
            } read_pin_guard{this, tier, read_pin_base};
            const auto ticket = tier.disk_store->get(fetch_refs, fetch_spans);
            int st = SINFER_KVTIER_PENDING;
            while ((st = tier.disk_store->poll(ticket)) == SINFER_KVTIER_PENDING) {
                std::this_thread::sleep_for(std::chrono::microseconds(100));
            }
            if (st != SINFER_KVTIER_DONE) {
                tier.pool->release_objects(placements);
                return nullptr;
            }
            for (const auto& [obj_id, buf] : multi_block_targets) {
                std::size_t off = 0;
                const std::size_t bc = tier.pool->block_count(obj_id);
                for (std::size_t b = 0; b < bc && off < buf.size(); ++b) {
                    auto blk = tier.pool->block(obj_id, b);
                    const std::size_t n = std::min(blk.size(), buf.size() - off);
                    std::memcpy(blk.data(), buf.data() + off, n);
                    off += n;
                }
            }
            tier.pool->mark_ready(created);
            ++tier.disk_restores;
        }
        if (objects.size() < image.tier->chunks + 1U) {
            tier.pool->release_objects(placements);
            return nullptr;
        }
        image.tier->chunk_objects.assign(objects.begin(), objects.begin() + image.tier->chunks);
        image.tier->boundary = objects[image.tier->chunks];
        if (image.tier->has_checkpoint && objects.size() > image.tier->chunks + 1U) {
            image.tier->checkpoint = objects[image.tier->chunks + 1U];
        }
        image.tier->entry           = tier.pool->add_entry(tier.owner, std::move(objects));
        image.tier->resident_in_ram = true;
    }
    auto lease = tier.pool->lease(image.tier->entry, tier.owner);
    if (!lease) { return nullptr; }
    return std::make_shared<family::detail::HostKvPool::Lease>(std::move(lease));
}

bool ProgramImplCore::snapshot_sequence_to_host(
    const SequenceState& seq_state, std::span<const std::int32_t> text_ids,
    std::span<const std::int32_t> backend_ids, std::span<const KvWindowSlot> window_slots,
    std::span<const Tensor> state_now, bool state_has_draft, bool state_has_hidden,
    bool checkpoint, std::uint32_t checkpoint_frontier,
    std::span<const KvWindowSlot> ckpt_window_slots, std::span<const Tensor> state_saved,
    std::uint32_t copy_lane, int reason, kvkeys::BoundaryKind boundary_kind,
    std::uint64_t shared_hash, std::shared_ptr<const SharedPrefix> shared_pin,
    bool skip_disk, bool control_force) {
    using namespace host_tier_detail;
    if (!host_tier_state || !host_tier_state->pool) { return false; }
    auto& tier = *host_tier_state;
    if (seq_state.target_only || (!control_force && (!seq_state.retained || !seq_state.cacheable)) ||
        seq_state.ledger.empty()) {
        return false;
    }
    if (!adapter_kv_current(seq_state.prefix_identity)) { return false; }
    const std::uint32_t frontier = reusable_append_frontier(seq_state);
    if (frontier == 0 || frontier > seq_state.ledger.size()) { return false; }
    drain_host_losses();
    const bool archived_window = shared_hash != 0;
    if (!window_reusable(seq_state, frontier, archived_window)) { return false; }
    if (checkpoint &&
        (checkpoint_frontier == 0 || checkpoint_frontier > frontier ||
         !window_reusable(seq_state, checkpoint_frontier, archived_window))) {
        checkpoint          = false;
        checkpoint_frontier = 0;
    }
    const auto& text_pool           = decoder->text_kv.pool();
    const bool draft_pages          = !backend_ids.empty();
    const PagedKVPool* backend_pool = draft_pages ? &backend_kv_cache()->pool() : nullptr;
    const std::uint32_t text_pages =
        std::min<std::uint32_t>(static_cast<std::uint32_t>(text_ids.size()), pages_for(frontier));
    const bool mtp_backend            = draft_pages && speculative_backend == SpeculativeBackend::Mtp;
    const std::uint32_t draft_tokens  =
        !draft_pages ? 0U : (mtp_backend ? (frontier > 0U ? frontier - 1U : 0U) : frontier);
    const std::uint32_t backend_pages = std::min<std::uint32_t>(
        static_cast<std::uint32_t>(backend_ids.size()), pages_for(draft_tokens));
    if (text_pages < pages_for(frontier) || (draft_pages && backend_pages < pages_for(draft_tokens))) {
        return false;
    }
    std::uint32_t chunks = (draft_pages ? draft_tokens : frontier) / kvtier::kChunkTokens;
    chunks = std::min({chunks, text_pages / kChunkPages, draft_pages ? backend_pages / kChunkPages : chunks});

    const std::int32_t slot = seq_state.prefix_identity.lora_slot();
    kvkeys::AdapterDigest adapter{};
    if (slot >= 0) {
        adapter = ops::lora_store_for_current_device().slot_identity(slot);
        if (adapter == kvkeys::AdapterDigest{}) {
            std::vector<std::uint8_t> bytes;
            append_u64(bytes, static_cast<std::uint64_t>(slot));
            append_u64(bytes, tier.epoch);
            append_u64(bytes, tier.owner);
            append_u64(bytes, seq_state.prefix_identity.lora_generation());
            adapter = kvkeys::adapter_digest(bytes);
        }
    }
    const auto root   = kvkeys::namespace_root(tier.model, adapter);
    const auto ledger = std::span<const std::int32_t>(seq_state.ledger);
    const std::size_t chain_chunks = frontier / kvtier::kChunkTokens;
    std::vector<std::optional<kvkeys::Digest>> chunk_salts;
    if (!seq_state.prefix_identity.text_only()) {
        chunk_salts.reserve(chain_chunks);
        for (std::size_t c = 0; c < chain_chunks; ++c) {
            chunk_salts.push_back(host_tier_detail::multimodal_range_salt(
                seq_state.prefix_identity, c * kvtier::kChunkTokens, (c + 1) * kvtier::kChunkTokens));
        }
    }
    const auto chain = kvkeys::chunk_chain(root, ledger, chain_chunks, chunk_salts);

    auto snapshot = std::make_unique<HostSnapshot>();
    snapshot->state_has_draft    = state_has_draft;
    snapshot->state_has_hidden   = state_has_hidden;
    snapshot->shared_prefix_hash = shared_hash;

    std::vector<std::int32_t> window_physical, checkpoint_window_physical;
    if (window_paging()) {
        const auto collect = [&](std::span<const KvWindowSlot> slots, std::uint32_t at,
                                 std::vector<std::uint32_t>& logical,
                                 std::vector<std::int32_t>& physical) {
            const std::uint32_t window = text_pool.window_tokens();
            for (std::uint32_t page = KvWindowPages::keep_first_page(at, window);
                 page < KvWindowPages::pages_for(at); ++page) {
                const auto it = std::lower_bound(slots.begin(), slots.end(), page,
                    [](const KvWindowSlot& slot, std::uint32_t value) { return slot.logical < value; });
                if (it == slots.end() || it->logical != page) { return false; }
                logical.push_back(page);
                physical.push_back(it->physical);
            }
            return true;
        };
        if (!collect(window_slots, frontier, snapshot->window_logical, window_physical) ||
            (checkpoint && !collect(ckpt_window_slots, checkpoint_frontier,
                                    snapshot->checkpoint_window_logical, checkpoint_window_physical))) {
            return false;
        }
    }
    snapshot->chunks        = chunks;
    snapshot->text_pages    = text_pages;
    snapshot->backend_pages = backend_pages;
    std::vector<family::detail::HostKvPool::Placement> placements;
    const auto give_back = [&] {
        tier.pool->release_objects(placements);
        ++host_refused;
        return false;
    };
    const std::uint32_t tail_first = chunks * kChunkPages;
    Packer boundary_pack{tier.block_bytes};
    for (std::size_t plane = 0; plane < text_pool.full_plane_count(); ++plane) {
        snapshot->tail_text.push_back(boundary_pack.place(text_pool.image_plane_bytes(plane, text_pages - tail_first)));
    }
    for (std::size_t plane = 0; !window_physical.empty() && plane < text_pool.window_plane_count(); ++plane) {
        snapshot->window.push_back(
            boundary_pack.place(text_pool.window_image_plane_bytes(plane, window_physical.size())));
    }
    for (std::size_t plane = 0; backend_pool && plane < backend_pool->plane_count(); ++plane) {
        snapshot->tail_backend.push_back(
            boundary_pack.place(backend_pool->image_plane_bytes(plane, backend_pages - std::min(backend_pages, tail_first))));
    }
    for (const auto& tensor : state_now) {
        if (!tensor.is_contiguous()) { return give_back(); }
        snapshot->state.push_back(boundary_pack.place(tensor.bytes()));
    }
    Packer checkpoint_pack{tier.block_bytes};
    for (const auto& tensor : state_saved) {
        if (!tensor.is_contiguous()) { return give_back(); }
        snapshot->checkpoint_state.push_back(checkpoint_pack.place(tensor.bytes()));
    }
    for (std::size_t plane = 0; !checkpoint_window_physical.empty() && plane < text_pool.window_plane_count();
         ++plane) {
        snapshot->checkpoint_window.push_back(
            checkpoint_pack.place(text_pool.window_image_plane_bytes(plane, checkpoint_window_physical.size())));
    }
    if (!boundary_pack.fits || !checkpoint_pack.fits) { return give_back(); }

    std::vector<kvtier::ObjectRef> acquire_refs;
    acquire_refs.reserve(chunks + 1U + (checkpoint ? 1U : 0U));
    for (std::uint32_t c = 0; c < chunks; ++c) {
        kvtier::ObjectRef ref;
        ref.key = kvkeys::chunk_key(
            chain[c], mtp_backend ? std::optional<std::int32_t>(ledger[(c + 1) * kvtier::kChunkTokens])
                                  : std::nullopt);
        ref.kind        = kvtier::Kind::Chunk;
        ref.first_token = c * kvtier::kChunkTokens;
        ref.tokens      = kvtier::kChunkTokens;
        ref.bytes       = tier.block_bytes;
        acquire_refs.push_back(ref);
    }
    const std::uint32_t tail_tokens_first = chunks * kvtier::kChunkTokens;
    {
        kvtier::ObjectRef ref;
        ref.key = kvkeys::boundary_key(
            chunks ? chain[chunks - 1] : root,
            ledger.subspan(tail_tokens_first, frontier - tail_tokens_first),
            boundary_kind, frontier,
            host_tier_detail::multimodal_range_salt(seq_state.prefix_identity, tail_tokens_first, frontier));
        ref.kind        = kvtier::Kind::Boundary;
        ref.first_token = tail_tokens_first;
        ref.tokens      = frontier - tail_tokens_first;
        ref.bytes       = boundary_pack.total();
        acquire_refs.push_back(ref);
    }
    if (checkpoint) {
        const std::uint32_t whole = checkpoint_frontier / kvtier::kChunkTokens;
        kvtier::ObjectRef ref;
        ref.key = kvkeys::boundary_key(
            whole ? chain[whole - 1] : root,
            ledger.subspan(whole * kvtier::kChunkTokens, checkpoint_frontier - whole * kvtier::kChunkTokens),
            kvkeys::BoundaryKind::RewriteCheckpoint, checkpoint_frontier,
            host_tier_detail::multimodal_range_salt(seq_state.prefix_identity,
                                                    whole * kvtier::kChunkTokens, checkpoint_frontier));
        ref.kind        = kvtier::Kind::Boundary;
        ref.first_token = whole * kvtier::kChunkTokens;
        ref.tokens      = checkpoint_frontier - ref.first_token;
        ref.bytes       = checkpoint_pack.total();
        acquire_refs.push_back(ref);
    }
    snapshot->has_checkpoint = checkpoint;
    snapshot->disk_objects   = acquire_refs;

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(5000);
    for (;;) {
        placements.clear();
        placements.reserve(acquire_refs.size());
        bool room_ok = true;
        for (const auto& ref : acquire_refs) {
            auto placement = tier.pool->acquire(ref, tier.owner);
            if (!placement) {
                tier.pool->release_objects(placements);
                placements.clear();
                room_ok = false;
                break;
            }
            placements.push_back(*placement);
        }
        if (room_ok) { break; }
        if ((reason != host_tier_detail::kSpill && reason != host_tier_detail::kControlHost) ||
            !wait_for_host_room(deadline)) {
            return give_back();
        }
    }
    for (std::uint32_t c = 0; c < chunks; ++c) { snapshot->chunk_objects.push_back(placements[c].object); }
    snapshot->boundary = placements[chunks].object;
    if (checkpoint) { snapshot->checkpoint = placements[chunks + 1U].object; }

    cudaEvent_t ordered = tier.event();
    cudaEvent_t start   = nullptr;
    cudaEvent_t done    = nullptr;
    std::vector<family::detail::HostKvPool::ObjectId> created;
    try {
        CUDA_CHECK(cudaEventRecord(ordered, device.stream));
        CUDA_CHECK(cudaStreamWaitEvent(tier.copy_stream, ordered, 0));
        start = tier.event();
        done  = tier.event();
        CUDA_CHECK(cudaEventRecord(start, tier.copy_stream));
        std::uint64_t bytes = 0;
        for (std::uint32_t c = 0; c < chunks; ++c) {
            if (!placements[c].created) { continue; }
            std::byte* block = tier.pool->block(placements[c].object, 0).data();
            copy_pages(text_pool, text_ids, c * kChunkPages, (c + 1) * kChunkPages, c * kChunkPages, kChunkPages,
                       [&](std::size_t plane) { return block + tier.text_offset[plane]; }, true, tier.copy_stream);
            if (backend_pool) {
                copy_pages(*backend_pool, backend_ids, c * kChunkPages, (c + 1) * kChunkPages, c * kChunkPages,
                           kChunkPages, [&](std::size_t plane) { return block + tier.backend_offset[plane]; }, true,
                           tier.copy_stream);
            }
            created.push_back(placements[c].object);
            bytes += tier.block_bytes;
        }
        const auto piece_at = [&](family::detail::HostKvPool::ObjectId object, const HostSnapshot::Piece& piece) {
            return tier.pool->block(object, piece.block).data() + piece.offset;
        };
        const auto& boundary_placement = placements[chunks];
        if (boundary_placement.created) {
            copy_pages(text_pool, text_ids, tail_first, text_pages, tail_first, text_pages - tail_first,
                       [&](std::size_t plane) { return piece_at(snapshot->boundary, snapshot->tail_text[plane]); }, true,
                       tier.copy_stream);
            if (backend_pool && backend_pages > tail_first) {
                copy_pages(*backend_pool, backend_ids, tail_first, backend_pages, tail_first, backend_pages - tail_first,
                           [&](std::size_t plane) { return piece_at(snapshot->boundary, snapshot->tail_backend[plane]); },
                           true, tier.copy_stream);
            }
            for (std::size_t i = 0; i < state_now.size(); ++i) {
                CUDA_CHECK(cudaMemcpyAsync(piece_at(snapshot->boundary, snapshot->state[i]), state_now[i].data,
                                           state_now[i].bytes(), cudaMemcpyDeviceToHost, tier.copy_stream));
            }
            if (!window_physical.empty()) {
                std::vector<std::byte*> planes;
                for (const auto& piece : snapshot->window) { planes.push_back(piece_at(snapshot->boundary, piece)); }
                text_pool.download_window_pages_to(window_physical, planes, tier.copy_stream);
            }
            created.push_back(snapshot->boundary);
            bytes += boundary_pack.total();
        }
        if (checkpoint && placements.back().created) {
            for (std::size_t i = 0; i < state_saved.size(); ++i) {
                CUDA_CHECK(cudaMemcpyAsync(piece_at(snapshot->checkpoint, snapshot->checkpoint_state[i]),
                                           state_saved[i].data, state_saved[i].bytes(), cudaMemcpyDeviceToHost,
                                           tier.copy_stream));
            }
            if (!checkpoint_window_physical.empty()) {
                std::vector<std::byte*> planes;
                for (const auto& piece : snapshot->checkpoint_window) {
                    planes.push_back(piece_at(snapshot->checkpoint, piece));
                }
                text_pool.download_window_pages_to(checkpoint_window_physical, planes, tier.copy_stream);
            }
            created.push_back(snapshot->checkpoint);
            bytes += checkpoint_pack.total();
        }
        CUDA_CHECK(cudaEventRecord(done, tier.copy_stream));
        tier.recycle(ordered);
        ordered = nullptr;
        snapshot->bytes = bytes;
    } catch (...) {
        (void)cudaStreamSynchronize(tier.copy_stream);
        (void)cudaGetLastError();
        tier.recycle(ordered);
        tier.recycle(start);
        tier.recycle(done);
        (void)give_back();
        throw;
    }

    std::vector<family::detail::HostKvPool::ObjectId> objects;
    objects.reserve(placements.size());
    for (const auto& placement : placements) { objects.push_back(placement.object); }
    snapshot->pool  = tier.pool;
    snapshot->entry = tier.pool->add_entry(tier.owner, std::move(objects));
    auto writer = std::make_shared<family::detail::HostKvPool::Lease>(tier.pool->hold(snapshot->entry));

    auto image = std::make_shared<ArchivedSequence>();
    image->state.copy_metadata(seq_state);
    if (control_force && image->state.ledger.size() > image->state.execution_frontier) {
        image->state.ledger.resize(image->state.execution_frontier);
        image->state.ledger_frontier = image->state.execution_frontier;
    }
    if (!checkpoint) { image->state.rewrite_checkpoint = {}; }
    image->text_pages    = text_pages;
    image->backend_pages = backend_pages;
    const std::uint64_t bytes = snapshot->bytes;
    image->tier = std::move(snapshot);
    const std::size_t ledger_limit = image->state.ledger.size();
    std::vector<kvtier::Key> superseded_disk_keys;
    if (copy_lane < max_concurrency) {
        const auto parent = tier.lane_parent[copy_lane].lock();
        host_superseded += archived_prefixes.erase_if([&](const ArchivedSequence& value) {
            bool superseded = false;
            const auto& old = value.state.ledger;
            if (old.size() <= ledger_limit &&
                std::equal(old.begin(), old.end(), image->state.ledger.begin()) &&
                value.state.prefix_identity.is_prefix_of(seq_state.prefix_identity)) {
                superseded = true;
            } else if (&value == parent.get() && value.state.rewrite_checkpoint.valid) {
                const std::size_t through = std::min<std::size_t>(value.state.rewrite_checkpoint.frontier, old.size());
                superseded = through != 0 && through < ledger_limit &&
                             std::equal(old.begin(), old.begin() + static_cast<std::ptrdiff_t>(through),
                                        image->state.ledger.begin());
            }
            if (superseded && value.tier && tier.disk_store) {
                for (const auto& obj : value.tier->disk_objects) {
                    superseded_disk_keys.push_back(obj.key);
                }
            }
            return superseded;
        });
        tier.lane_parent[copy_lane].reset();
    }
    std::vector<std::uint32_t> boundaries{frontier};
    if (checkpoint && checkpoint_frontier != frontier) { boundaries.push_back(checkpoint_frontier); }
    const std::size_t index_bytes = sizeof(ArchivedSequence) + ledger_limit * (9 * sizeof(TokenId) + 1);
    const bool inserted = archived_prefixes.insert(image->state.ledger, boundaries, image, index_bytes);
    if (!inserted) {
        ++host_refused;
    } else {
        ++host_archived;
    }
    if (!seq_state.session_id.empty()) {
        record_control_archive(image, control_force);
    }
    const bool copy_skip_disk = skip_disk || (!inserted && seq_state.session_id.empty());
    if (!inserted && seq_state.session_id.empty()) {
        // Entry was not indexed anywhere: drop it immediately so its blocks return as soon as
        // the in-flight writer lease releases in poll_host_copies.
        tier.pool->drop_entry(image->tier->entry);
        image->tier->resident_in_ram = false;
    }
    tier.copies.push_back(HostTier::Copy{start, done, reason, copy_lane, std::move(created),
                                         std::move(writer), bytes, image,
                                         HostTier::SharedCopyPin{std::move(shared_pin)},
                                         copy_skip_disk});
    if (copy_lane < tier.lane_copy.size()) {
        tier.lane_copy[copy_lane] = done;
        if (inserted || !seq_state.session_id.empty()) {
            tier.lane_snapshot[copy_lane] = image;
        }
    }
    if (!superseded_disk_keys.empty() && tier.disk_store) {
        tier.pending_disk_erases.insert(tier.pending_disk_erases.end(),
                                        superseded_disk_keys.begin(),
                                        superseded_disk_keys.end());
        flush_pending_disk_erases();
    }
    tier.offload_bytes += bytes;
    if (reason == kBackground || reason == kControlHost) { ++tier.offloads; }
    if (reason == kSpill) { ++tier.spills; }
    return true;
}

bool ProgramImplCore::snapshot_lane(std::uint32_t lane, int reason, bool skip_disk, bool control_force) {
    if (!host_tier_state || !host_tier_state->pool || lane >= max_concurrency) { return false; }
    const SequenceState& sequence = sequences[lane];
    if (!sequence.kv) { return false; }
    const std::uint32_t frontier = reusable_append_frontier(sequence);
    const bool checkpoint = sequence.rewrite_checkpoint.valid && decoder->has_checkpoint(lane) &&
                            sequence.rewrite_checkpoint.frontier != 0 &&
                            sequence.rewrite_checkpoint.frontier <= frontier;
    const std::uint32_t checkpoint_frontier = checkpoint ? sequence.rewrite_checkpoint.frontier : 0;
    const auto text_ids    = sequence.kv->text.page_ids();
    const auto backend_ids = sequence.kv->backend ? sequence.kv->backend->page_ids()
                                                  : std::span<const std::int32_t>{};
    std::vector<KvWindowSlot> window_slots_buf;
    std::span<const KvWindowSlot> window_slots;
    if (window_paging()) {
        const auto s = sequence.kv->text.window_slots();
        window_slots_buf.assign(s.begin(), s.end());
        window_slots = window_slots_buf;
    }
    const auto state_now   = prefix_state_tensors(sequence, false);
    const auto state_saved = checkpoint ? prefix_state_tensors(sequence, true) : std::vector<Tensor>{};
    return snapshot_sequence_to_host(sequence, text_ids, backend_ids, window_slots, state_now,
                                     /*state_has_draft=*/true, /*state_has_hidden=*/true,
                                     checkpoint, checkpoint_frontier, window_slots, state_saved,
                                     lane, reason, kvkeys::BoundaryKind::AppendFrontier, 0, {},
                                     skip_disk, control_force);
}

bool ProgramImplCore::snapshot_shared_prefix(const std::shared_ptr<SharedPrefix>& entry) {
    if (!entry || !host_tier_state || !host_tier_state->pool || entry->host_offloaded ||
        !entry->pages || entry->tokens < kvtier::kChunkTokens) {
        return false;
    }
    const bool dflash_local =
        speculative_backend == SpeculativeBackend::DFlash && dflash && !dflash->full;
    const std::size_t dflash_tensors =
        (dflash && dflash_local) ? (2ULL * dflash->local.layer_count() + 1ULL) : 0ULL;
    std::vector<Tensor> state_now = entry->current;
    const bool has_hidden         = entry->hidden.data != nullptr && state_now.size() >= dflash_tensors;
    if (has_hidden) {
        state_now.insert(state_now.begin() + static_cast<std::ptrdiff_t>(state_now.size() - dflash_tensors),
                         entry->hidden);
    }
    const auto text_ids    = entry->pages->page_ids();
    const auto backend_ids = entry->backend_pages ? entry->backend_pages->page_ids()
                                                  : std::span<const std::int32_t>{};
    const auto window_slots = entry->window ? entry->window->slots() : std::span<const KvWindowSlot>{};
    const bool ok = snapshot_sequence_to_host(
        entry->state, text_ids, backend_ids, window_slots, state_now,
        /*state_has_draft=*/dflash_local, /*state_has_hidden=*/has_hidden,
        /*checkpoint=*/false, /*checkpoint_frontier=*/0, {}, {},
        max_concurrency, host_tier_detail::kBackground, kvkeys::BoundaryKind::SharedPrefix,
        entry->hash, entry);
    if (ok) { entry->host_offloaded = true; }
    return ok;
}

void ProgramImplCore::restore_host_snapshot(SequenceState& sequence, const RequestPlanImpl& plan) {
    using namespace host_tier_detail;
    auto& tier                 = *host_tier_state;
    const ArchivedSequence& image = *plan.archived;
    const HostSnapshot& snapshot  = *image.tier;
    clear_lane(sequence, requests[sequence.lane]);
    ensure_lane_state(sequence.lane);
    sequence.copy_metadata(image.state);
    if (speculative_backend == SpeculativeBackend::DFlash && dflash && !dflash->full &&
        !snapshot.state_has_draft) {
        // SWA-only DFlash (dflash->local, no paged dflash->full) travels in snapshot.state.
        // If a snapshot omitted draft state, reset the frontier so DFlash rebuilds cleanly
        // instead of reading uninitialized local KV.
        sequence.dflash_context_frontier = 0U;
    }
    reserve_sequence_kv(sequence, plan.text_kv_page_entitlement, plan.backend_kv_page_entitlement);
    // Window-bounded KV: map the saved window pages first (materializing checks the reuse point's
    // window), the frontier's and, when the checkpoint comes along, the checkpoint's; their bytes
    // are uploaded with the rest below, the checkpoint's first so the frontier's copy wins where
    // they share a page (the frontier's has the answer's tokens past the checkpoint).
    const bool checkpoint_window = image.state.rewrite_checkpoint.valid && snapshot.has_checkpoint &&
                                   !snapshot.checkpoint_window_logical.empty();
    std::vector<std::int32_t> window_physical, checkpoint_window_physical;
    if (!snapshot.window_logical.empty()) {
        std::vector<std::uint32_t> logical = snapshot.window_logical;
        if (checkpoint_window) {
            logical.insert(logical.end(), snapshot.checkpoint_window_logical.begin(),
                           snapshot.checkpoint_window_logical.end());
            std::sort(logical.begin(), logical.end());
            logical.erase(std::unique(logical.begin(), logical.end()), logical.end());
        }
        const auto physical = sequence.kv->text.window_map_restored(logical, device.stream);
        const auto lookup = [&](const std::vector<std::uint32_t>& wanted) {
            std::vector<std::int32_t> out;
            for (const std::uint32_t page : wanted) {
                const auto at = std::lower_bound(logical.begin(), logical.end(), page) - logical.begin();
                out.push_back(physical[static_cast<std::size_t>(at)]);
            }
            return out;
        };
        window_physical = lookup(snapshot.window_logical);
        if (checkpoint_window) { checkpoint_window_physical = lookup(snapshot.checkpoint_window_logical); }
    }
    // Paged backend KV tokens only (MTP or DFlash full-attention KV). SWA-only DFlash
    // (dflash->local) has no paged backend pool; its KV + pending_features travel in
    // snapshot.state and sequence.dflash_context_frontier is preserved via copy_metadata.
    const auto backend_tokens = speculative_backend == SpeculativeBackend::Mtp
        ? plan.reuse_base - 1
        : (speculative_backend == SpeculativeBackend::DFlash && dflash && dflash->full ? plan.reuse_base : 0);
    materialize_sequence_kv(sequence, plan.reuse_base, backend_tokens);
    const auto text_ids    = sequence.kv->text.page_ids();
    const auto backend_ids = sequence.kv->backend ? sequence.kv->backend->page_ids() : std::span<const std::int32_t>{};
    const auto text_need    = static_cast<std::uint32_t>(text_ids.size());
    const auto backend_need = static_cast<std::uint32_t>(backend_ids.size());
    if (text_need > snapshot.text_pages || backend_need > snapshot.backend_pages) {
        throw std::logic_error("host prefix snapshot holds fewer pages than its restore needs");
    }
    const auto& text_pool           = decoder->text_kv.pool();
    const PagedKVPool* backend_pool = sequence.kv->backend ? &backend_kv_cache()->pool() : nullptr;
    const auto piece_at = [&](family::detail::HostKvPool::ObjectId object, const HostSnapshot::Piece& piece) {
        return tier.pool->block(object, piece.block).data() + piece.offset;
    };
    const std::uint32_t tail_first = snapshot.chunks * kChunkPages;
    const auto restore_pages = [&](const PagedKVPool& pool, std::span<const std::int32_t> ids, std::uint32_t need,
                                   std::uint32_t held, const std::vector<std::size_t>& offsets,
                                   const std::vector<HostSnapshot::Piece>& tail) {
        for (std::uint32_t c = 0; c < snapshot.chunks && c * kChunkPages < need; ++c) {
            std::byte* block = tier.pool->block(snapshot.chunk_objects[c], 0).data();
            copy_pages(pool, ids, c * kChunkPages, std::min(need, (c + 1) * kChunkPages), c * kChunkPages, kChunkPages,
                       [&](std::size_t plane) { return block + offsets[plane]; }, false, tier.copy_stream);
        }
        if (need > tail_first) {
            copy_pages(pool, ids, tail_first, need, tail_first, held - tail_first,
                       [&](std::size_t plane) { return piece_at(snapshot.boundary, tail[plane]); }, false,
                       tier.copy_stream);
        }
    };
    cudaEvent_t ordered = tier.event();
    cudaEvent_t start   = tier.event();
    cudaEvent_t done    = tier.event();
    CUDA_CHECK(cudaEventRecord(ordered, device.stream));
    CUDA_CHECK(cudaStreamWaitEvent(tier.copy_stream, ordered, 0));
    CUDA_CHECK(cudaEventRecord(start, tier.copy_stream));
    restore_pages(text_pool, text_ids, text_need, snapshot.text_pages, tier.text_offset, snapshot.tail_text);
    const auto restore_window = [&](family::detail::HostKvPool::ObjectId object,
                                    const std::vector<HostSnapshot::Piece>& pieces,
                                    const std::vector<std::int32_t>& physical) {
        if (physical.empty()) { return; }
        std::vector<const std::byte*> planes;
        for (const auto& piece : pieces) { planes.push_back(piece_at(object, piece)); }
        text_pool.upload_window_pages_from(planes, static_cast<std::uint32_t>(physical.size()), physical,
                                           tier.copy_stream);
    };
    restore_window(snapshot.checkpoint, snapshot.checkpoint_window, checkpoint_window_physical);
    restore_window(snapshot.boundary, snapshot.window, window_physical);
    if (backend_pool) {
        restore_pages(*backend_pool, backend_ids, backend_need, snapshot.backend_pages, tier.backend_offset,
                      snapshot.tail_backend);
    }
    const auto upload = [&](family::detail::HostKvPool::ObjectId object, const std::vector<HostSnapshot::Piece>& pieces,
                            const std::vector<Tensor>& tensors) {
        if (pieces.size() != tensors.size()) { throw std::logic_error("prefix state layout changed"); }
        for (std::size_t i = 0; i < tensors.size(); ++i) {
            if (!tensors[i].is_contiguous() || tensors[i].bytes() != pieces[i].bytes) {
                throw std::logic_error("prefix state geometry changed");
            }
            CUDA_CHECK(cudaMemcpyAsync(tensors[i].data, piece_at(object, pieces[i]), pieces[i].bytes,
                                       cudaMemcpyHostToDevice, tier.copy_stream));
        }
    };
    upload(snapshot.boundary, snapshot.state,
           prefix_state_tensors(sequence, false, snapshot.state_has_draft, snapshot.state_has_hidden));
    if (sequence.rewrite_checkpoint.valid) {
        if (snapshot.has_checkpoint && acquire_rewrite_checkpoint(sequence)) {
            upload(snapshot.checkpoint, snapshot.checkpoint_state, prefix_state_tensors(sequence, true));
        } else {
            sequence.rewrite_checkpoint = {};
            if (is_rewrite_checkpoint_restore(plan.reuse)) {
                throw std::logic_error("admitted prefix checkpoint lost its state slot");
            }
        }
    }
    CUDA_CHECK(cudaEventRecord(done, tier.copy_stream));
    // The lane's next GPU work reads these bytes; the host goes on staging.
    CUDA_CHECK(cudaStreamWaitEvent(device.stream, done, 0));
    tier.recycle(ordered);
    std::uint64_t bytes = static_cast<std::uint64_t>(text_need) * text_pool.occupancy().page_bytes;
    if (backend_pool) { bytes += static_cast<std::uint64_t>(backend_need) * backend_pool->occupancy().page_bytes; }
    for (const auto& piece : snapshot.state) { bytes += piece.bytes; }
    tier.copies.push_back(HostTier::Copy{start, done, kRestore, sequence.lane, {}, plan.host_lease, bytes});
    tier.restore_bytes += bytes;
    ++tier.restores;
    tier.restored_tokens += plan.reuse_base;
    ++checkpoint_revisions[sequence.lane];
}

bool ProgramImplCore::has_pending_background_offload() const noexcept {
    if (!host_tier_state || !host_tier_state->pool) { return false; }
    if (!host_tier_state->copies.empty() || !host_tier_state->disk_puts.empty()) { return true; }
    {
        std::lock_guard lock(host_tier_state->disk_stage_mutex);
        if (host_tier_state->disk_stage_busy || !host_tier_state->disk_stage_queue.empty() ||
            !host_tier_state->disk_stage_done.empty()) { return true; }
    }
    static const std::uint32_t min_tokens = [] {
        const char* raw = std::getenv("LUMENFOLD_HOST_TIER_MIN_TOKENS");
        return raw ? static_cast<std::uint32_t>(std::strtoul(raw, nullptr, 10))
                   : std::min<std::uint32_t>(kvtier::kChunkTokens, 1024U);
    }();
    for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
        const SequenceState& sequence = sequences[lane];
        if (sequence.retained && sequence.cacheable && !sequence.target_only && sequence.kv &&
            sequence.session_id.empty() && adapter_kv_current(sequence.prefix_identity) &&
            sequence.ledger.size() >= min_tokens &&
            requests[lane].lifecycle != Lifecycle::Prefilling &&
            requests[lane].lifecycle != Lifecycle::Active &&
            requests[lane].lifecycle != Lifecycle::Pending && !lane_has_current_snapshot(lane)) {
            return true;
        }
    }
    for (const auto& [unused, entry] : shared_prefixes) {
        if (entry && !entry->host_offloaded && entry->tokens >= min_tokens && entry->pages &&
            adapter_kv_current(entry->state.prefix_identity)) {
            return true;
        }
    }
    return false;
}

void ProgramImplCore::background_offload() noexcept {
    {
        const host_tier_detail::ScopedCudaDeviceNoThrow dev_scope(device.device);
        if (in_flight_.rows == 0 && !mixed_in_flight_.valid) {
            std::uint32_t active_lanes     = 0U;
            bool any_vision_workspace_live = false;
            for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
                const Lifecycle st = requests[lane].lifecycle;
                if (st == Lifecycle::Prefilling || st == Lifecycle::Active ||
                    st == Lifecycle::Pending) {
                    ++active_lanes;
                    if (requests[lane].prefill &&
                        (requests[lane].prefill->vision ||
                         requests[lane].prefill->media_workspace)) {
                        any_vision_workspace_live = true;
                    }
                }
            }
            if (active_lanes <= 1U) {
                const bool kv_empty = decoder->text_kv.pool().occupancy().pages_in_use == 0;
                const std::uint32_t keep_rows =
                    (active_lanes == 0U && kv_empty) ? 0U : std::min<std::uint32_t>(1U, batch_capacity);
                const std::size_t dflash_mapped_commit =
                    dflash ? schedule::dflash_commit_mapped_bytes(&*dflash) : 0ULL;
                std::size_t dflash_single_row_aligned = 0ULL;
                if (dflash && dflash_mapped_commit > 0ULL && keep_rows > 0U) {
                    const auto& dcfg = model.geometry.dflash;
                    // Match ensure_dflash_commit_device() max_w (includes ops::kSpeculativeTreeMaxNodes).
                    std::size_t frame_w =
                        static_cast<std::size_t>(std::max(draft_window, active_dflash_window)) + 1U;
                    if (io.dflash_decode) {
                        frame_w = std::max<std::size_t>(
                            frame_w, static_cast<std::size_t>(std::max(0, io.dflash_decode->append_positions.ne[0])));
                    }
                    const std::size_t max_w = std::max<std::size_t>(
                        static_cast<std::size_t>(ops::kSpeculativeTreeMaxNodes), frame_w);
                    const auto align256 = [](std::size_t bytes) noexcept {
                        return (bytes + 255U) & ~std::size_t{255};
                    };
                    const std::size_t single_row_commit_bytes =
                        align256(static_cast<std::size_t>(dcfg.feature_rows) * max_w *
                                 sizeof(std::uint16_t)) +
                        align256(max_w * sizeof(std::int32_t)) + 2U * align256(sizeof(std::int32_t)) +
                        2U * align256(static_cast<std::size_t>(dcfg.hidden) * max_w *
                                      sizeof(std::uint16_t)) +
                        (1U + 2U * static_cast<std::size_t>(dcfg.layers)) *
                            align256(static_cast<std::size_t>(dcfg.kv_size()) * max_w *
                                     sizeof(std::uint16_t)) +
                        65536U;
                    constexpr std::size_t kDFlashGranule = 2ULL << 20;
                    dflash_single_row_aligned =
                        ((single_row_commit_bytes + kDFlashGranule - 1U) / kDFlashGranule) *
                        kDFlashGranule;
                }
                const bool has_wide_replay =
                    gdn_replay_pool_ && gdn_replay_pool_->mapped_bytes() > 0 &&
                    (keep_rows == 0U || last_replay_rows_ > keep_rows);
                bool has_wide_round_prefix = false;
                if (round_prefix_pool_ && round_prefix_pool_->mapped_bytes() > 0) {
                    if (keep_rows == 0U) {
                        has_wide_round_prefix = true;
                    } else if (last_replay_rows_ > keep_rows) {
                        has_wide_round_prefix = true;
                    } else {
                        const std::uint32_t spec_w_chk =
                            speculative_backend == SpeculativeBackend::DFlash
                                ? (active_dflash_window > 0 ? active_dflash_window + 1U
                                                            : draft_window + 1U)
                                : (draft_window + 1U);
                        const std::vector<ElasticPrefixRange> keep_chk = round_prefix_ranges_for(
                            io.ordinary ? keep_rows : 0U,
                            io.mtp_decode ? keep_rows : 0U,
                            io.dflash_decode ? keep_rows : 0U,
                            spec_w_chk,
                            speculative_token_bitmask_in_prefix_ ? keep_rows : 0U,
                            spec_w_chk);
                        const std::size_t tgt_chk =
                            host_tier_detail::aligned_prefix_ranges_bytes(
                                keep_chk, round_prefix_pool_->granule_bytes());
                        has_wide_round_prefix = (tgt_chk < round_prefix_pool_->mapped_bytes());
                    }
                }
                const bool has_wide_dflash =
                    dflash && dflash_mapped_commit > 0ULL &&
                    (keep_rows == 0U || dflash_mapped_commit > dflash_single_row_aligned);
                const bool has_wide_ws =
                    workspace_prefix_pool_ && workspace_prefix_pool_->mapped_bytes() > 0 &&
                    active_lanes == 0U && !any_vision_workspace_live && kv_empty;

                if (has_wide_replay || has_wide_round_prefix || has_wide_dflash || has_wide_ws) {
                    bool trimmed = false;
                    if (gdn_replay_pool_ && gdn_replay_pool_->mapped_bytes() > 0) {
                        bool shrunk_replay = false;
                        for (std::uint32_t r = keep_rows; r < gdn_replay_pool_->slot_count(); ++r) {
                            if (gdn_replay_pool_->has_slot(r)) {
                                gdn_replay_pool_->release(r);
                                shrunk_replay = true;
                            }
                        }
                        if (shrunk_replay) {
                            last_replay_rows_ = std::min(last_replay_rows_, keep_rows);
                            trimmed           = true;
                        }
                    }
                    if (round_prefix_pool_ && round_prefix_pool_->mapped_bytes() > 0) {
                        const std::size_t before_bytes = round_prefix_pool_->mapped_bytes();
                        if (keep_rows == 0U) {
                            round_prefix_pool_->release_all();
                            last_round_prefix_ranges_.clear();
                            trimmed = true;
                        } else if (last_replay_rows_ >= keep_rows && has_wide_round_prefix) {
                            const std::uint32_t spec_w =
                                speculative_backend == SpeculativeBackend::DFlash
                                    ? (active_dflash_window > 0 ? active_dflash_window + 1U
                                                                : draft_window + 1U)
                                    : (draft_window + 1U);
                            std::vector<ElasticPrefixRange> keep_ranges = round_prefix_ranges_for(
                                io.ordinary ? keep_rows : 0U,
                                io.mtp_decode ? keep_rows : 0U,
                                io.dflash_decode ? keep_rows : 0U,
                                spec_w,
                                speculative_token_bitmask_in_prefix_ ? keep_rows : 0U,
                                spec_w);
                            const std::size_t target_bytes =
                                host_tier_detail::aligned_prefix_ranges_bytes(
                                    keep_ranges, round_prefix_pool_->granule_bytes());
                            if (target_bytes < before_bytes) {
                                round_prefix_pool_->shrink_to_ranges(keep_ranges);
                                last_round_prefix_ranges_ = std::move(keep_ranges);
                                trimmed                   = true;
                            }
                        }
                    }
                    if (has_wide_dflash) {
                        if (io.dflash_decode) { schedule::dflash_disarm_doorbell_for_frame(*io.dflash_decode); }
                        schedule::release_dflash_commit_elastic_pool(&*dflash);
                        trimmed = true;
                    }
                    if (has_wide_ws && workspace_prefix_pool_) {
                        workspace_prefix_pool_->release_all();
                        workspace_mapped_high_water_ = 0;
                        trimmed                      = true;
                    }
                    if (trimmed) {
                        if (io.dflash_decode) { schedule::dflash_disarm_doorbell_for_frame(*io.dflash_decode); }
                        try { flush_lane_slot_releases(); } catch (...) {}
                        host_tier_detail::trim_default_cuda_mem_pool(device.device);
                        ++elastic_release_epoch_;
                    }
                }
                if (active_lanes == 0U && kv_empty && in_flight_.rows == 0 && !mixed_in_flight_.valid) {
                    if (shared_prefix_storage) {
                        std::size_t freed_shared = 0;
                        if (shared_prefix_storage->has_allocated_free_slot()) {
                            try { device.synchronize(); } catch (...) {}
                            freed_shared = shared_prefix_storage->trim_free();
                        }
                        if (shared_prefixes.empty()) {
                            shared_prefix_storage.reset();
                        }
                        if (freed_shared > 0) {
                            host_tier_detail::trim_default_cuda_mem_pool(device.device);
                        }
                    }
                    const std::uint32_t keep_b =
                        std::min<std::uint32_t>(1U, eager_decode_graph_batch_limit_);
                    const bool has_lazy_pf = prefill_graphs && prefill_graphs->lazy_graph_bytes() > 0;
                    const bool has_wide_df = schedule::has_wide_dflash_graphs(device.device, keep_b);
                    const bool has_wide_lazy = std::any_of(
                        lazy_warmed_batches_.begin(), lazy_warmed_batches_.end(),
                        [&](const LazyGraphWarmKey& k) noexcept { return k.batch_size > keep_b; });
                    if (has_lazy_pf || has_wide_df || has_wide_lazy) {
                        if (io.dflash_decode) { schedule::dflash_disarm_doorbell_for_frame(*io.dflash_decode); }
                        (void)reclaim_wide_graphs_and_excess_pools(keep_b, /*evict_prefill=*/true);
                        try { flush_lane_slot_releases(); } catch (...) {}
                        host_tier_detail::trim_default_cuda_mem_pool(device.device);
                    }
                }
            }
        }
    }
    if (!host_tier_state || !host_tier_state->pool) { return; }
    auto& tier = *host_tier_state;
    try {
        poll_host_copies();
        drain_host_losses();
        std::size_t bg_in_flight = 0;
        for (const auto& copy : tier.copies) {
            if (copy.reason != host_tier_detail::kBackground) {
                // Leave the copy stream free when a foreground spill or restore is active.
                return;
            }
            ++bg_in_flight;
        }
        static const std::uint32_t min_tokens = [] {
            const char* raw = std::getenv("LUMENFOLD_HOST_TIER_MIN_TOKENS");
            return raw ? static_cast<std::uint32_t>(std::strtoul(raw, nullptr, 10))
                       : std::min<std::uint32_t>(kvtier::kChunkTokens, 1024U);
        }();
        // Derive background offload concurrency from live pool capacity & block geometry (and
        // concurrency) rather than a hardcoded 4U / 512 MiB constant.
        const std::size_t block_quantum = std::max<std::size_t>(1, tier.block_bytes * 16U);
        const std::size_t pool_slots    = std::max<std::size_t>(1U, tier.pool->capacity_bytes() / block_quantum);
        const std::size_t max_bg_cap    = std::max<std::size_t>(4U, max_concurrency);
        const std::size_t max_bg_in_flight = std::min(pool_slots, max_bg_cap);
        std::size_t bg_pending = bg_in_flight + (tier.disk_store ? tier.disk_puts.size() : std::size_t{0});
        while (bg_pending < max_bg_in_flight) {
            std::optional<std::uint32_t> pick;
            for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
                const SequenceState& sequence = sequences[lane];
                if (!sequence.retained || !sequence.cacheable || sequence.target_only || !sequence.kv ||
                    !sequence.session_id.empty() || !adapter_kv_current(sequence.prefix_identity) ||
                    sequence.ledger.size() < min_tokens ||
                    requests[lane].lifecycle == Lifecycle::Prefilling ||
                    requests[lane].lifecycle == Lifecycle::Active ||
                    requests[lane].lifecycle == Lifecycle::Pending || lane_has_current_snapshot(lane)) {
                    continue;
                }
                if (!pick || tier.lane_started[lane] < tier.lane_started[*pick]) { pick = lane; }
            }
            if (pick) {
                if (!snapshot_lane(*pick, host_tier_detail::kBackground)) { break; }
                ++bg_pending;
                continue;
            }
            std::shared_ptr<SharedPrefix> pick_shared;
            for (const auto& [unused, entry] : shared_prefixes) {
                if (!entry || entry->host_offloaded || entry->tokens < min_tokens || !entry->pages ||
                    !adapter_kv_current(entry->state.prefix_identity)) {
                    continue;
                }
                if (!pick_shared || entry->last_use < pick_shared->last_use) {
                    pick_shared = entry;
                }
            }
            if (!pick_shared || !snapshot_shared_prefix(pick_shared)) { break; }
            ++bg_pending;
        }
    } catch (...) {
        // Opportunistic: the lane keeps its GPU copy, and a spill can still take one.
        (void)cudaGetLastError();
    }
}

bool ProgramImplCore::has_active_host_spill(std::uint32_t lane) const noexcept {
    return host_tier_state && lane < host_tier_state->active_spills.size() &&
           host_tier_state->active_spills[lane] != nullptr;
}

void ProgramImplCore::drop_active_host_spill(std::uint32_t lane) noexcept {
    if (host_tier_state && lane < host_tier_state->active_spills.size()) {
        host_tier_state->active_spills[lane].reset();
    }
}

bool ProgramImplCore::snapshot_active_lane_for_host_spill(std::uint32_t lane) {
    using namespace host_tier_detail;
    if (!host_tier_state || !host_tier_state->pool || lane >= max_concurrency || pipeline_stage()) {
        return false;
    }
    auto& tier = *host_tier_state;
    if (tier.active_spills.size() != max_concurrency) { tier.active_spills.resize(max_concurrency); }
    if (tier.active_spills[lane] != nullptr) { return false; }

    SequenceState& sequence = sequences[lane];
    RequestControl& request = requests[lane];
    if (request.lifecycle != Lifecycle::Active || request.pending.kind != PendingKind::None ||
        !sequence.kv || !sequence.tail_hidden_valid) {
        return false;
    }
    const std::uint32_t frontier = sequence.execution_frontier;
    if (frontier == 0 || frontier > sequence.ledger.size() || !window_reusable(sequence, frontier, false)) {
        return false;
    }

    poll_host_copies();
    drain_host_losses();
    fence_lane_copies(lane);
    const std::array<std::uint32_t, 1> one{lane};
    settle_deferred_folds(one);

    const auto& text_pool           = decoder->text_kv.pool();
    const bool has_backend          = sequence.kv->backend.has_value();
    const PagedKVPool* backend_pool = has_backend ? backend_kv_cache() ? &backend_kv_cache()->pool() : nullptr : nullptr;
    if (has_backend && !sequence.target_only && backend_pool == nullptr) { return false; }

    const auto text_ids          = sequence.kv->text.page_ids();
    const std::uint32_t text_pages = std::min<std::uint32_t>(static_cast<std::uint32_t>(text_ids.size()),
                                                               pages_for(frontier));
    if (text_pages < pages_for(frontier)) { return false; }

    // Paged backend KV tokens only; SWA-only dflash->local KV travels in spill->state
    // and spill->dflash_context_frontier is saved verbatim below.
    const std::uint32_t backend_tokens = (has_backend && !sequence.target_only)
        ? (speculative_backend == SpeculativeBackend::Mtp
               ? std::max(sequence.mtp_kv_valid, frontier > 0 ? frontier - 1U : 0U)
               : (dflash && !dflash->full ? 0U : sequence.dflash_context_frontier))
        : 0U;
    const auto backend_ids = has_backend ? sequence.kv->backend->page_ids() : std::span<const std::int32_t>{};
    const std::uint32_t backend_pages = (has_backend && backend_tokens != 0)
        ? std::min<std::uint32_t>(static_cast<std::uint32_t>(backend_ids.size()), pages_for(backend_tokens))
        : 0U;
    if (backend_tokens != 0 && backend_pages < pages_for(backend_tokens)) { return false; }

    std::uint32_t chunks =
        (backend_tokens != 0 ? std::min(frontier, backend_tokens) : frontier) / kvtier::kChunkTokens;
    chunks = std::min(chunks, text_pages / kChunkPages);
    if (backend_pool && backend_tokens != 0) {
        chunks = std::min(chunks, backend_pages / kChunkPages);
    }

    auto spill = std::make_unique<HostTier::ActiveSpill>();
    std::vector<std::int32_t> window_physical;
    if (window_paging()) {
        const auto slots            = sequence.kv->text.window_slots();
        const std::uint32_t window  = text_pool.window_tokens();
        for (std::uint32_t page = KvWindowPages::keep_first_page(frontier, window);
             page < KvWindowPages::pages_for(frontier); ++page) {
            const auto it = std::lower_bound(slots.begin(), slots.end(), page,
                [](const KvWindowSlot& slot, std::uint32_t value) { return slot.logical < value; });
            if (it == slots.end() || it->logical != page) { return false; }
            spill->window_logical.push_back(page);
            window_physical.push_back(it->physical);
        }
    }

    const auto state_now = prefix_state_tensors(sequence, false);
    const std::uint32_t tail_first = chunks * kChunkPages;
    Packer boundary_pack{tier.block_bytes};
    for (std::size_t plane = 0; plane < text_pool.full_plane_count(); ++plane) {
        const std::uint32_t tail_pages = text_pages > tail_first ? text_pages - tail_first : 0;
        spill->tail_text.push_back(boundary_pack.place(text_pool.image_plane_bytes(plane, tail_pages)));
    }
    for (std::size_t plane = 0; !window_physical.empty() && plane < text_pool.window_plane_count(); ++plane) {
        spill->window.push_back(
            boundary_pack.place(text_pool.window_image_plane_bytes(plane, window_physical.size())));
    }
    for (std::size_t plane = 0; backend_pool && has_backend && plane < backend_pool->plane_count(); ++plane) {
        const std::uint32_t tail_pages = backend_pages > tail_first ? backend_pages - tail_first : 0;
        spill->tail_backend.push_back(boundary_pack.place(backend_pool->image_plane_bytes(plane, tail_pages)));
    }
    for (const auto& tensor : state_now) {
        if (!tensor.is_contiguous()) { return false; }
        spill->state.push_back(boundary_pack.place(tensor.bytes()));
    }
    if (!boundary_pack.fits) {
        ++host_refused;
        return false;
    }

    // Unique non-sharing cryptographic keys per active spill (safe for vision, LoRA, target_only).
    std::array<std::uint8_t, 24> tag{};
    const std::uint64_t owner_u64 = tier.owner;
    const std::uint64_t epoch_u64 = tier.epoch;
    const std::uint64_t seq_u64   = ++tier.spill_seq;
    std::memcpy(tag.data(), &owner_u64, 8);
    std::memcpy(tag.data() + 8, &epoch_u64, 8);
    std::memcpy(tag.data() + 16, &seq_u64, 8);
    const auto spill_root = kvkeys::namespace_root(tier.model, kvkeys::adapter_digest(tag), "active-spill");

    std::vector<family::detail::HostKvPool::Placement> placements;
    const auto give_back = [&] {
        tier.pool->release_objects(placements);
        ++host_refused;
        return false;
    };
    for (std::uint32_t c = 0; c < chunks; ++c) {
        kvtier::ObjectRef ref;
        ref.key         = kvkeys::boundary_key(spill_root, {}, kvkeys::BoundaryKind::AppendFrontier, c);
        ref.kind        = kvtier::Kind::Chunk;
        ref.first_token = c * kvtier::kChunkTokens;
        ref.tokens      = kvtier::kChunkTokens;
        ref.bytes       = tier.block_bytes;
        auto placement  = tier.pool->acquire(ref, tier.owner);
        if (!placement || !placement->created) {
            if (placement) { placements.push_back(*placement); }
            return give_back();
        }
        placements.push_back(*placement);
        spill->chunk_objects.push_back(placement->object);
    }
    {
        kvtier::ObjectRef ref;
        ref.key         = kvkeys::boundary_key(spill_root, {}, kvkeys::BoundaryKind::AppendFrontier, chunks);
        ref.kind        = kvtier::Kind::Boundary;
        ref.first_token = chunks * kvtier::kChunkTokens;
        ref.tokens      = frontier - ref.first_token;
        ref.bytes       = boundary_pack.total();
        auto placement  = tier.pool->acquire(ref, tier.owner);
        if (!placement || !placement->created) {
            if (placement) { placements.push_back(*placement); }
            return give_back();
        }
        placements.push_back(*placement);
        spill->boundary = placement->object;
    }

    cudaEvent_t ordered = tier.event();
    cudaEvent_t start   = nullptr;
    cudaEvent_t done    = nullptr;
    std::vector<family::detail::HostKvPool::ObjectId> created;
    std::uint64_t bytes = 0;
    try {
        CUDA_CHECK(cudaEventRecord(ordered, device.stream));
        CUDA_CHECK(cudaStreamWaitEvent(tier.copy_stream, ordered, 0));
        start = tier.event();
        done  = tier.event();
        CUDA_CHECK(cudaEventRecord(start, tier.copy_stream));
        for (std::uint32_t c = 0; c < chunks; ++c) {
            std::byte* block = tier.pool->block(spill->chunk_objects[c], 0).data();
            copy_pages(text_pool, text_ids, c * kChunkPages, (c + 1) * kChunkPages, c * kChunkPages, kChunkPages,
                       [&](std::size_t plane) { return block + tier.text_offset[plane]; }, true, tier.copy_stream);
            if (backend_pool && backend_pages > c * kChunkPages) {
                copy_pages(*backend_pool, backend_ids, c * kChunkPages, (c + 1) * kChunkPages, c * kChunkPages,
                           kChunkPages, [&](std::size_t plane) { return block + tier.backend_offset[plane]; }, true,
                           tier.copy_stream);
            }
            created.push_back(spill->chunk_objects[c]);
            bytes += tier.block_bytes;
        }
        const auto piece_at = [&](family::detail::HostKvPool::ObjectId object, const HostSnapshot::Piece& piece) {
            return tier.pool->block(object, piece.block).data() + piece.offset;
        };
        if (text_pages > tail_first) {
            copy_pages(text_pool, text_ids, tail_first, text_pages, tail_first, text_pages - tail_first,
                       [&](std::size_t plane) { return piece_at(spill->boundary, spill->tail_text[plane]); }, true,
                       tier.copy_stream);
        }
        if (backend_pool && backend_pages > tail_first) {
            copy_pages(*backend_pool, backend_ids, tail_first, backend_pages, tail_first, backend_pages - tail_first,
                       [&](std::size_t plane) { return piece_at(spill->boundary, spill->tail_backend[plane]); },
                       true, tier.copy_stream);
        }
        for (std::size_t i = 0; i < state_now.size(); ++i) {
            CUDA_CHECK(cudaMemcpyAsync(piece_at(spill->boundary, spill->state[i]), state_now[i].data,
                                       state_now[i].bytes(), cudaMemcpyDeviceToHost, tier.copy_stream));
        }
        if (!window_physical.empty()) {
            std::vector<std::byte*> planes;
            for (const auto& piece : spill->window) { planes.push_back(piece_at(spill->boundary, piece)); }
            text_pool.download_window_pages_to(window_physical, planes, tier.copy_stream);
        }
        CUDA_CHECK(cudaEventRecord(done, tier.copy_stream));
        // Order compute-stream page reuse / future writes on `lane` strictly behind the D2H copy.
        CUDA_CHECK(cudaStreamWaitEvent(device.stream, done, 0));
        tier.recycle(ordered);
        ordered = nullptr;
        created.push_back(spill->boundary);
        bytes += boundary_pack.total();
    } catch (...) {
        (void)cudaStreamSynchronize(tier.copy_stream);
        (void)cudaGetLastError();
        tier.recycle(ordered);
        tier.recycle(start);
        tier.recycle(done);
        (void)give_back();
        throw;
    }

    std::vector<family::detail::HostKvPool::ObjectId> objects;
    objects.reserve(placements.size());
    for (const auto& placement : placements) { objects.push_back(placement.object); }
    spill->pool                    = tier.pool;
    spill->entry                   = tier.pool->add_entry(tier.owner, std::move(objects), /*pinned=*/true);
    spill->lease                   = tier.pool->hold(spill->entry);
    spill->frontier                = frontier;
    spill->chunks                  = chunks;
    spill->text_pages              = text_pages;
    spill->backend_pages           = backend_pages;
    spill->backend_tokens          = backend_tokens;
    spill->text_kv_valid           = sequence.text_kv_valid;
    spill->mtp_kv_valid            = sequence.mtp_kv_valid;
    spill->dflash_context_frontier = sequence.dflash_context_frontier;
    spill->mtp_draft_count         = sequence.mtp_draft_count;
    spill->mtp_drafts              = sequence.mtp_drafts;
    spill->has_backend             = has_backend;
    spill->bytes                   = bytes;

    auto writer = std::make_shared<family::detail::HostKvPool::Lease>(tier.pool->hold(spill->entry));
    tier.active_spills[lane] = std::move(spill);
    tier.copies.push_back(HostTier::Copy{start, done, kSpill, lane, std::move(created), std::move(writer), bytes});
    tier.lane_copy[lane] = done;
    tier.offload_bytes += bytes;
    ++tier.spills;

    // Release GPU KV pages, active recurrent state slot, and checkpoint slot while retaining request/sequence state on the lane.
    decoder->release_checkpoint(lane);
    decoder->release_lane_state(LinearStateSlots::current_state_slot(lane, max_concurrency));
    sequence.kv.reset();
    sequence.tail_hidden_valid = false;
    return true;
}

bool ProgramImplCore::restore_active_host_spill(std::uint32_t lane) {
    using namespace host_tier_detail;
    if (!host_tier_state || !host_tier_state->pool || lane >= max_concurrency ||
        lane >= host_tier_state->active_spills.size()) {
        return false;
    }
    auto& tier     = *host_tier_state;
    auto& slot_ptr = tier.active_spills[lane];
    if (!slot_ptr) { return false; }
    HostTier::ActiveSpill& spill = *slot_ptr;
    SequenceState& sequence      = sequences[lane];
    const RequestControl& request = requests[lane];
    if (request.lifecycle != Lifecycle::Active || sequence.kv) { return false; }

    poll_host_copies();
    drain_host_losses();
    if (!tier.pool->alive(spill.entry)) { return false; }

    // Ensure enough GPU KV fits BOTH the spilled frontier and its next generation unit (`reach`).
    const std::uint32_t draft_block =
        family::dspark_drafter<Variant>(cfg) && speculative_backend == SpeculativeBackend::DFlash
            ? static_cast<std::uint32_t>(cfg.dflash.block_size)
            : 0U;
    const std::uint64_t reach = runtime::kv_round_reach(kChainBurstLimit, draft_window, draft_block);
    std::uint32_t need_text   = spill.text_pages;
    if (request.text_kv_page_limit != 0) {
        const std::uint32_t target_text = std::min(
            request.text_kv_page_limit,
            pages_for(std::min<std::uint64_t>(capacity, static_cast<std::uint64_t>(spill.frontier) + reach)));
        need_text = std::max(need_text, target_text);
    }
    std::uint32_t need_backend = 0U;
    if (spill.has_backend) {
        need_backend = std::max<std::uint32_t>(1U, spill.backend_pages);
        if (request.backend_kv_page_limit != 0) {
            const std::uint32_t target_backend = std::min(
                request.backend_kv_page_limit,
                pages_for(std::min<std::uint64_t>(
                    capacity, static_cast<std::uint64_t>(spill.frontier) + reach + draft_window)));
            need_backend = std::max(need_backend, target_backend);
        }
        if (backend_kv_cache() == nullptr) { return false; }
    }

    auto& text_pool           = decoder->text_kv.pool();
    PagedKVPool* backend_pool = spill.has_backend ? &backend_kv_cache()->pool() : nullptr;
    if (!text_pool.can_reserve(need_text)) {
        ++kv_growth_refusals;
        return false;
    }
    if (backend_pool && !backend_pool->can_reserve(need_backend)) {
        ++kv_growth_refusals;
        return false;
    }

    const std::uint32_t state_slot = LinearStateSlots::current_state_slot(lane, max_concurrency);
    if (!can_acquire_slot_resources(lane)) {
        reclaim_graph_memory_under_pressure();
        try { flush_lane_slot_releases(); } catch (...) {}
        if (!can_acquire_slot_resources(lane)) {
            ++kv_growth_refusals;
            return false;
        }
    }

    try {
        reserve_sequence_kv(sequence, need_text, need_backend);
    } catch (const std::bad_alloc&) {
        ++kv_growth_refusals;
        return false;
    }
    if (!acquire_lane_state_with_reclaim(state_slot)) {
        sequence.kv.reset();
        ++kv_growth_refusals;
        return false;
    }

    cudaEvent_t ordered = nullptr;
    cudaEvent_t start   = nullptr;
    cudaEvent_t done    = nullptr;
    try {
        std::vector<std::int32_t> window_physical;
        if (!spill.window_logical.empty()) {
            window_physical = sequence.kv->text.window_map_restored(spill.window_logical, device.stream);
        }
        const std::uint32_t backend_tokens = spill.backend_tokens;
        materialize_sequence_kv(sequence, spill.frontier, backend_tokens);

        const auto text_ids    = sequence.kv->text.page_ids();
        const auto backend_ids = sequence.kv->backend ? sequence.kv->backend->page_ids() : std::span<const std::int32_t>{};
        if (text_ids.size() < spill.text_pages ||
            (backend_pool && backend_ids.size() < spill.backend_pages)) {
            throw std::logic_error("active host spill restore acquired fewer pages than needed");
        }

        const auto piece_at = [&](family::detail::HostKvPool::ObjectId object, const HostSnapshot::Piece& piece) {
            return tier.pool->block(object, piece.block).data() + piece.offset;
        };
        const std::uint32_t tail_first = spill.chunks * kChunkPages;

        ordered = tier.event();
        start   = tier.event();
        done    = tier.event();
        CUDA_CHECK(cudaEventRecord(ordered, device.stream));
        CUDA_CHECK(cudaStreamWaitEvent(tier.copy_stream, ordered, 0));
        CUDA_CHECK(cudaEventRecord(start, tier.copy_stream));

        for (std::uint32_t c = 0; c < spill.chunks && c * kChunkPages < spill.text_pages; ++c) {
            std::byte* block = tier.pool->block(spill.chunk_objects[c], 0).data();
            copy_pages(text_pool, text_ids, c * kChunkPages,
                       std::min(spill.text_pages, (c + 1) * kChunkPages), c * kChunkPages, kChunkPages,
                       [&](std::size_t plane) { return block + tier.text_offset[plane]; }, false,
                       tier.copy_stream);
            if (backend_pool && c * kChunkPages < spill.backend_pages) {
                copy_pages(*backend_pool, backend_ids, c * kChunkPages,
                           std::min(spill.backend_pages, (c + 1) * kChunkPages), c * kChunkPages, kChunkPages,
                           [&](std::size_t plane) { return block + tier.backend_offset[plane]; }, false,
                           tier.copy_stream);
            }
        }
        if (spill.text_pages > tail_first) {
            copy_pages(text_pool, text_ids, tail_first, spill.text_pages, tail_first,
                       spill.text_pages - tail_first,
                       [&](std::size_t plane) { return piece_at(spill.boundary, spill.tail_text[plane]); }, false,
                       tier.copy_stream);
        }
        if (backend_pool && spill.backend_pages > tail_first) {
            copy_pages(*backend_pool, backend_ids, tail_first, spill.backend_pages, tail_first,
                       spill.backend_pages - tail_first,
                       [&](std::size_t plane) { return piece_at(spill.boundary, spill.tail_backend[plane]); },
                       false, tier.copy_stream);
        }
        if (!window_physical.empty()) {
            std::vector<const std::byte*> planes;
            for (const auto& piece : spill.window) { planes.push_back(piece_at(spill.boundary, piece)); }
            text_pool.upload_window_pages_from(planes, static_cast<std::uint32_t>(window_physical.size()),
                                               window_physical, tier.copy_stream);
        }
        const auto state_now = prefix_state_tensors(sequence, false);
        if (spill.state.size() != state_now.size()) {
            throw std::logic_error("active host spill prefix state layout changed");
        }
        for (std::size_t i = 0; i < state_now.size(); ++i) {
            if (!state_now[i].is_contiguous() || state_now[i].bytes() != spill.state[i].bytes) {
                throw std::logic_error("active host spill prefix state geometry changed");
            }
            CUDA_CHECK(cudaMemcpyAsync(state_now[i].data, piece_at(spill.boundary, spill.state[i]),
                                       spill.state[i].bytes, cudaMemcpyHostToDevice, tier.copy_stream));
        }

        CUDA_CHECK(cudaEventRecord(done, tier.copy_stream));
        CUDA_CHECK(cudaStreamWaitEvent(device.stream, done, 0));
        tier.recycle(ordered);
        ordered = nullptr;

        if (sequence.kv->text.bound_row() < 0) { bind_sequence_kv(sequence); }
        sequence.text_kv_valid           = spill.text_kv_valid;
        sequence.mtp_kv_valid            = spill.mtp_kv_valid;
        sequence.dflash_context_frontier = spill.dflash_context_frontier;
        sequence.mtp_draft_count         = spill.mtp_draft_count;
        sequence.mtp_drafts              = spill.mtp_drafts;
        sequence.tail_hidden_valid       = true;

        auto restore_lease = std::make_shared<family::detail::HostKvPool::Lease>(tier.pool->hold(spill.entry));
        const std::uint64_t bytes = spill.bytes;
        const std::uint32_t restored_toks = spill.frontier;
        tier.copies.push_back(
            HostTier::Copy{start, done, kRestore, lane, {}, std::move(restore_lease), bytes});
        tier.lane_copy[lane] = done;
        tier.restore_bytes += bytes;
        ++tier.restores;
        tier.restored_tokens += restored_toks;
        slot_ptr.reset();
        return true;
    } catch (...) {
        (void)cudaStreamSynchronize(tier.copy_stream);
        (void)cudaGetLastError();
        tier.recycle(ordered);
        tier.recycle(start);
        tier.recycle(done);
        decoder->release_lane_state(state_slot);
        sequence.kv.reset();
        throw;
    }
}

void ProgramImplCore::spill_retained_lane(std::uint32_t lane) noexcept {
    if (is_protected_named_lane(lane)) { return; }
    if (!has_retained_lane(lane)) {
        if (lane < max_concurrency && requests[lane].lifecycle == Lifecycle::Active &&
            host_tier_state && host_tier_state->pool) {
            const auto started = std::chrono::steady_clock::now();
            try {
                (void)snapshot_active_lane_for_host_spill(lane);
            } catch (...) {
                (void)cudaGetLastError();
                ++host_dropped_lanes;
            }
            admit_trace_step("evict: spill active lane to host", lane, started);
            return;
        }
        evict_retained_lane(lane);
        return;
    }
    const SequenceState& sequence = sequences[lane];
    const bool keepable = sequence.cacheable && !sequence.target_only && sequence.kv && !sequence.ledger.empty();
    if (!keepable) {
        evict_retained_lane(lane);
        return;
    }
    if (!host_tier_state || !host_tier_state->pool) {
        ++host_dropped_lanes;
        evict_retained_lane(lane);
        return;
    }
    const auto started = std::chrono::steady_clock::now();
    try {
        poll_host_copies();
        drain_host_losses();
        if (lane_has_current_snapshot(lane)) {
            ++host_tier_state->spills_free;
        } else if (!snapshot_lane(lane, host_tier_detail::kSpill)) {
            ++host_dropped_lanes;
        }
    } catch (...) {
        (void)cudaGetLastError();
        ++host_dropped_lanes;
    }
    admit_trace_step("evict: spill retained lane to host", lane, started);
    // clear_lane fences the lane's copy, so the pages go back only behind it.
    evict_retained_lane(lane);
}

HostKvStats ProgramImplCore::host_kv_stats() const noexcept {
    HostKvStats out;
    out.entries      = static_cast<std::uint32_t>(archived_prefixes.size());
    out.dropped_lanes = host_dropped_lanes;
    out.archived     = host_archived;
    out.refused      = host_refused;
    out.superseded   = host_superseded;
    out.gpu_hit_requests    = reuse_requests_gpu;
    out.shared_hit_requests = reuse_requests_shared;
    out.host_hit_requests   = reuse_requests_host;
    out.miss_requests       = reuse_requests_none;
    out.gpu_hit_tokens      = reuse_tokens_gpu;
    out.shared_hit_tokens   = reuse_tokens_shared;
    out.host_hit_tokens     = reuse_tokens_host;
    if (!host_tier) {
        out.capacity_bytes = kArchivedPrefixBytes;
        out.used_bytes     = archived_prefixes.bytes();
        out.budget_bytes   = kArchivedPrefixBytes;
        return out;
    }
    if (!host_tier_state) { return out; }
    const auto& tier = *host_tier_state;
    out.budget_bytes    = tier.budget;
    out.spills          = tier.spills;
    out.spills_free     = tier.spills_free;
    out.offloads        = tier.offloads;
    out.restores        = tier.restores;
    out.restored_tokens = tier.restored_tokens;
    out.offload_bytes   = tier.offload_bytes;
    out.restore_bytes   = tier.restore_bytes;
    out.offload_ms      = tier.offload_ms;
    out.restore_ms      = tier.restore_ms;
    if (tier.pool) {
        try {
            out.capacity_bytes = tier.pool->capacity_bytes();
            out.used_bytes     = tier.pool->used_bytes();
            out.evictions      = tier.pool->evictions();
            out.shared_objects = tier.pool->shared_objects();
        } catch (...) {}
    }
    return out;
}

void ProgramImplCore::finish_lane_host_copies(std::uint32_t lane) noexcept {
    if (!host_tier_state) { return; }
    auto& tier = *host_tier_state;
    for (auto it = tier.copies.rbegin(); it != tier.copies.rend(); ++it) {
        if (it->lane == lane && it->done != nullptr) {
            if (cudaEventSynchronize(it->done) != cudaSuccess) { (void)cudaGetLastError(); }
            break;
        }
    }
    poll_host_copies();
}

void ProgramImplCore::record_control_archive(const std::shared_ptr<ArchivedSequence>& image,
                                             bool pin_archive) {
    if (!image || image->state.session_id.empty()) { return; }
    auto& rec = control_sessions_map[image->state.session_id];
    auto prev = rec.pinned_archive ? rec.pinned_archive : rec.weak_archive.lock();
    rec.session_id = image->state.session_id;
    rec.priority = image->state.session_priority;
    rec.last_active_ms = image->state.last_active_ms;
    rec.weak_archive = image;
    if (pin_archive) {
        rec.pinned_archive = image;
    } else {
        rec.pinned_archive.reset();
    }
    if (prev && prev.get() != image.get()) {
        std::vector<kvtier::Key> stale_keys;
        if (host_tier_state && host_tier_state->disk_store && prev->tier) {
            for (const auto& obj : prev->tier->disk_objects) {
                stale_keys.push_back(obj.key);
            }
        }
        (void)archived_prefixes.erase_if([&](const ArchivedSequence& val) {
            if (&val == image.get() || val.state.session_id != image->state.session_id) {
                return false;
            }
            if (host_tier_state && host_tier_state->disk_store && val.tier) {
                for (const auto& obj : val.tier->disk_objects) {
                    stale_keys.push_back(obj.key);
                }
            }
            return true;
        });
        prev.reset();
        if (host_tier_state && host_tier_state->disk_store && !stale_keys.empty()) {
            host_tier_state->pending_disk_erases.insert(host_tier_state->pending_disk_erases.end(),
                                                        stale_keys.begin(), stale_keys.end());
            flush_pending_disk_erases();
        }
    }
}

std::shared_ptr<ArchivedSequence>
ProgramImplCore::find_control_archive(const std::string& session_id) noexcept {
    const auto it = control_sessions_map.find(session_id);
    if (it == control_sessions_map.end()) { return nullptr; }
    if (it->second.pinned_archive) { return it->second.pinned_archive; }
    return it->second.weak_archive.lock();
}

std::uint64_t ProgramImplCore::lane_vram_bytes(std::uint32_t lane) const noexcept {
    if (lane >= max_concurrency || !sequences[lane].kv) { return 0; }
    const auto& kv = *sequences[lane].kv;
    const auto& occ = decoder->text_kv.pool().occupancy();
    const std::size_t main_page_bytes =
        occ.window_page_bytes ? decoder->text_kv.pool().full_page_bytes() : occ.page_bytes;
    std::uint64_t bytes =
        static_cast<std::uint64_t>(kv.text.mapped_page_count()) * main_page_bytes;
    if (occ.window_page_bytes != 0) {
        bytes += static_cast<std::uint64_t>(kv.text.window_slots().size()) * occ.window_page_bytes;
    }
    if (kv.backend && backend_kv_cache() != nullptr) {
        bytes += static_cast<std::uint64_t>(kv.backend->mapped_page_count()) *
                 backend_kv_cache()->pool().occupancy().page_bytes;
    }
    return bytes;
}

family::ControlHostDiskTelemetry ProgramImplCore::control_telemetry() noexcept {
    const host_tier_detail::ScopedCudaDeviceNoThrow dev_scope(device.device);
    poll_host_copies();
    try { drain_host_losses(); } catch (...) {}

    family::ControlHostDiskTelemetry out;
    const auto occ = decoder->text_kv.pool().occupancy();
    out.kv_page_size       = static_cast<std::uint32_t>(kPagedKVPageSize);
    out.kv_capacity_tokens = static_cast<std::uint64_t>(occ.capacity_pages) * out.kv_page_size;
    out.kv_used_tokens     = static_cast<std::uint64_t>(occ.pages_in_use) * out.kv_page_size;
    out.kv_free_tokens =
        occ.capacity_pages > occ.pages_in_use
            ? static_cast<std::uint64_t>(occ.capacity_pages - occ.pages_in_use) * out.kv_page_size
            : 0ULL;

    std::size_t vram_free = 0, vram_total = 0;
    if (budgeted_mem_get_info(vram_free, vram_total)) {
        out.vram_free_bytes  = vram_free;
        out.vram_total_bytes = vram_total;
    }

    std::unordered_set<const ArchivedSequence*> counted_ram;
    auto count_if_ram = [&](const ArchivedSequence& val) {
        if (!counted_ram.insert(&val).second) { return; }
        if (!host_tier) {
            if (val.storage.data != nullptr) { ++out.host_entries; }
        } else if (host_tier_state && host_tier_state->pool && val.tier &&
                   val.tier->resident_in_ram &&
                   host_tier_state->pool->alive(val.tier->entry)) {
            ++out.host_entries;
        }
    };
    try {
        (void)archived_prefixes.erase_if([&](const ArchivedSequence& val) {
            count_if_ram(val);
            return false;
        });
        for (const auto& [sid, rec] : control_sessions_map) {
            if (auto img = rec.pinned_archive ? rec.pinned_archive : rec.weak_archive.lock()) {
                count_if_ram(*img);
            }
        }
    } catch (...) {}

    if (!host_tier) {
        out.host_enabled        = archived_prefixes.capacity() > 0;
        out.host_capacity_bytes = archived_prefixes.capacity();
        out.host_used_bytes     = archived_prefixes.bytes();
        out.host_offloads       = host_archived;
        out.host_restores       = reuse_requests_host + legacy_restores;
    } else if (host_tier_state) {
        const auto& tier = *host_tier_state;
        if (tier.pool) {
            try {
                out.host_enabled        = tier.budget > 0;
                out.host_capacity_bytes = tier.budget > 0 ? tier.pool->capacity_bytes() : 0;
                out.host_used_bytes     = tier.budget > 0 ? tier.pool->used_bytes() : 0;
                out.host_offloads       = tier.offloads;
                out.host_restores       = tier.restores;
            } catch (...) {}
        }
        if (tier.disk_store) {
            try {
                out.disk_enabled        = true;
                out.disk_capacity_bytes = tier.disk_store->budget_bytes();
                out.disk_used_bytes     = tier.disk_store->used_bytes();
                out.disk_entries        = tier.disk_store->entry_count();
                out.disk_spills         = tier.disk_spills;
                out.disk_restores       = tier.disk_restores;
            } catch (...) {}
        }
    }
    out.max_num_seqs  = max_concurrency;
    out.max_model_len = capacity;
    out.mapped_slot_vram_bytes =
        decoder->state_mapped_bytes() + decoder->checkpoint_mapped_bytes() +
        (gdn_pending_pool_ ? gdn_pending_pool_->mapped_bytes() : 0ULL) +
        (gdn_replay_pool_ ? gdn_replay_pool_->mapped_bytes() : 0ULL) +
        (dflash_slot_pool_ ? dflash_slot_pool_->mapped_bytes() : 0ULL) +
        (sampling_pool_ ? sampling_pool_->mapped_bytes() : 0ULL) +
        (slot_prefix_pool_ ? slot_prefix_pool_->mapped_bytes() : 0ULL) +
        (round_prefix_pool_ ? round_prefix_pool_->mapped_bytes() : 0ULL) +
        (workspace_prefix_pool_ ? workspace_prefix_pool_->mapped_bytes() : 0ULL) +
        (dflash ? schedule::dflash_commit_mapped_bytes(&*dflash) : 0ULL);
    return out;
}

std::vector<family::ControlProgramSession> ProgramImplCore::control_sessions() noexcept {
    const host_tier_detail::ScopedCudaDeviceNoThrow dev_scope(device.device);
    poll_host_copies();
    try { drain_host_losses(); } catch (...) {}

    std::unordered_map<std::string, family::ControlProgramSession> merged;
    auto inspect_archive = [&](const ArchivedSequence& img, std::uint64_t& host_b,
                               std::uint64_t& disk_b, std::uint32_t& tok_cnt) {
        host_b = 0;
        disk_b = 0;
        tok_cnt = img.state.execution_frontier != 0
                      ? img.state.execution_frontier
                      : static_cast<std::uint32_t>(img.state.ledger.size());
        if (!img.tier) {
            if (img.storage.data != nullptr) { host_b = img.storage.size; }
            return;
        }
        if (host_tier_state && host_tier_state->pool && img.tier->resident_in_ram) {
            if (host_tier_state->pool->alive(img.tier->entry)) {
                host_b = img.tier->bytes;
            } else {
                img.tier->resident_in_ram = false;
                img.tier->entry = 0;
                img.tier->chunk_objects.clear();
                img.tier->boundary = 0;
                img.tier->checkpoint = 0;
            }
        }
        if (host_tier_state && host_tier_state->disk_store && !img.tier->disk_objects.empty()) {
            try {
                std::vector<std::uint8_t> present(img.tier->disk_objects.size(), 0);
                host_tier_state->disk_store->contains(img.tier->disk_objects, present);
                bool all_present = true;
                std::uint64_t sum = 0;
                for (std::size_t i = 0; i < present.size(); ++i) {
                    if (present[i] != 0) {
                        sum += img.tier->disk_objects[i].bytes;
                    } else {
                        all_present = false;
                    }
                }
                if (all_present) {
                    disk_b = sum;
                }
            } catch (...) {}
        }
    };

    for (auto it = control_sessions_map.begin(); it != control_sessions_map.end();) {
        auto img = find_control_archive(it->first);
        std::uint64_t hb = 0, db = 0;
        std::uint32_t tc = 0;
        if (img) {
            inspect_archive(*img, hb, db, tc);
            if (hb == 0 && db == 0) {
                it->second.pinned_archive.reset();
                it->second.weak_archive.reset();
            }
        }
        if (hb > 0 || db > 0) {
            family::ControlProgramSession row;
            row.session_id     = it->first;
            row.state          = hb > 0 ? "parked_host" : "parked_disk";
            row.token_count    = tc;
            row.host_bytes     = hb;
            row.disk_bytes     = db;
            row.last_active_ms = it->second.last_active_ms;
            row.priority       = it->second.priority;
            merged.emplace(it->first, std::move(row));
            ++it;
        } else {
            bool on_lane = false;
            for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
                if (sequences[lane].retained && sequences[lane].kv &&
                    sequences[lane].session_id == it->first) {
                    on_lane = true;
                    break;
                }
            }
            if (!on_lane) {
                it = control_sessions_map.erase(it);
            } else {
                ++it;
            }
        }
    }

    for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
        const SequenceState& seq = sequences[lane];
        if (!seq.kv || seq.session_id.empty()) { continue; }
        auto& row = merged[seq.session_id];
        row.session_id     = seq.session_id;
        row.state          = seq.retained ? "retained_vram" : "active_vram";
        row.token_count    = seq.execution_frontier != 0
                                 ? seq.execution_frontier
                                 : static_cast<std::uint32_t>(seq.ledger.size());
        row.vram_bytes     = lane_vram_bytes(lane);
        row.vram_lane      = lane;
        row.last_active_ms = std::max(row.last_active_ms, seq.last_active_ms);
        row.priority       = seq.session_priority;
    }

    std::vector<family::ControlProgramSession> out;
    out.reserve(merged.size());
    for (auto& kv : merged) { out.push_back(std::move(kv.second)); }
    std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) {
        return a.session_id < b.session_id;
    });
    return out;
}

void ProgramImplCore::control_bind_lane_session(std::uint32_t lane, std::string session_id,
                                                std::int32_t priority,
                                                std::int64_t last_active_ms) noexcept {
    if (lane >= max_concurrency) { return; }
    SequenceState& seq = sequences[lane];
    seq.session_id       = std::move(session_id);
    seq.session_priority = priority;
    seq.last_active_ms   = last_active_ms;
    if (!seq.session_id.empty()) {
        if (auto it = control_sessions_map.find(seq.session_id); it != control_sessions_map.end()) {
            it->second.priority       = priority;
            it->second.last_active_ms = std::max(it->second.last_active_ms, last_active_ms);
        }
    }
}

void ProgramImplCore::control_update_session_priority(const std::string& session_id,
                                                     std::int32_t priority) noexcept {
    if (session_id.empty()) { return; }
    for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
        if (sequences[lane].session_id == session_id) {
            sequences[lane].session_priority = priority;
        }
    }
    if (auto it = control_sessions_map.find(session_id); it != control_sessions_map.end()) {
        it->second.priority = priority;
    }
}

bool ProgramImplCore::control_needs_terminal_dflash_sync(std::uint32_t lane) const noexcept {
    if (lane >= max_concurrency) { return false; }
    const SequenceState& seq = sequences[lane];
    return speculative_backend == SpeculativeBackend::DFlash && !seq.target_only &&
           seq.dflash_context_frontier < seq.execution_frontier;
}

family::ControlProgramResult ProgramImplCore::control_park_lane(
    std::uint32_t lane, const std::string& session_id, family::ControlTierTarget target,
    std::int32_t priority, std::int64_t last_active_ms) {
    const host_tier_detail::ScopedCudaDeviceNoThrow dev_scope(device.device);
    if (lane >= max_concurrency || !sequences[lane].kv || sequences[lane].execution_frontier == 0) {
        return {409, false, "lane holds no active sequence state to park", "lane_empty", {}};
    }
    if (target != family::ControlTierTarget::Host && target != family::ControlTierTarget::Disk) {
        return {400, false, "park target must be 'host' or 'disk'", "invalid_target", {}};
    }
    if (target == family::ControlTierTarget::Disk &&
        (!host_tier_state || !host_tier_state->disk_store)) {
        return {409, false, "NVMe disk tier is not enabled (pass --prefix-cache-disk-gb)",
                "disk_tier_disabled", {}};
    }
    if (target == family::ControlTierTarget::Host && host_tier &&
        (!host_tier_state || !host_tier_state->pool)) {
        return {409, false, "host DDR5 tier is disabled (--prefix-cache-host-gb 0)",
                "host_tier_disabled", {}};
    }
    if (target == family::ControlTierTarget::Host && !host_tier &&
        archived_prefixes.capacity() == 0) {
        return {409, false, "host DDR5 tier is disabled", "host_tier_disabled", {}};
    }

    SequenceState& seq = sequences[lane];
    if (seq.target_only || seq.ledger.empty()) {
        return {409, false,
                "session state cannot be parked (empty or target-only sequence)",
                "session_not_parkable", {}};
    }
    if (control_needs_terminal_dflash_sync(lane)) {
        return {409, false, "lane requires round boundary DFlash sync before parking",
                "dflash_sync_required", {}};
    }

    settle_deferred_folds({&lane, 1});
    device.synchronize();

    // Preserve active lane KV binding, ledger, and retention state intact until host/disk
    // snapshotting succeeds; otherwise an error leaves an actively running lane intact.
    const std::string prev_session_id      = seq.session_id;
    const std::int32_t prev_priority       = seq.session_priority;
    const std::int64_t prev_last_active_ms = seq.last_active_ms;
    const auto restore_seq_meta = [&] {
        seq.session_id       = prev_session_id;
        seq.session_priority = prev_priority;
        seq.last_active_ms   = prev_last_active_ms;
    };
    const auto finalize_parked_lane = [&] {
        unbind_sequence_kv(seq);
        if (seq.ledger.size() > seq.execution_frontier) {
            seq.ledger.resize(seq.execution_frontier);
        }
        seq.ledger_frontier = seq.execution_frontier;
        seq.retained        = true;
        evict_retained_lane(lane);
        kv_settle();
    };
    seq.session_id       = session_id;
    seq.session_priority = priority;
    seq.last_active_ms   = last_active_ms;

    std::shared_ptr<ArchivedSequence> image;
    if (!host_tier) {
        if (target == family::ControlTierTarget::Disk) {
            restore_seq_meta();
            return {409, false, "NVMe disk tier is not enabled (pass --prefix-cache-disk-gb)",
                    "disk_tier_disabled", {}};
        }
        // Check if an identical up-to-date archive already exists cleanly.
        const std::size_t frontier_len =
            std::min<std::size_t>(seq.ledger.size(), seq.execution_frontier);
        const std::span<const TokenId> frontier_ledger(seq.ledger.data(), frontier_len);
        auto existing = archived_prefixes.match(
            frontier_ledger,
            [&](const ArchivedSequence& val) -> std::uint32_t {
                return (val.state.session_id == session_id &&
                        val.state.ledger.size() == frontier_len &&
                        val.state.execution_frontier == seq.execution_frontier &&
                        val.state.prefix_identity.is_prefix_of(seq.prefix_identity))
                           ? val.state.execution_frontier
                           : 0U;
            },
            false);
        if (existing) {
            image = std::const_pointer_cast<ArchivedSequence>(existing);
            image->state.session_id       = session_id;
            image->state.session_priority = priority;
            image->state.last_active_ms   = last_active_ms;
            if (!session_id.empty()) { record_control_archive(image, true); }
        } else {
            archive_sequence_impl(seq, /*control_force=*/true, &image);
        }
        if (!image) {
            restore_seq_meta();
            return {409, false, "host DDR5 tier capacity exhausted", "host_tier_full", {}};
        }
        finalize_parked_lane();
    } else {
        auto& tier = *host_tier_state;
        poll_host_copies();
        drain_host_losses();
        if (lane_has_current_snapshot(lane)) {
            finish_lane_host_copies(lane);
            image = std::const_pointer_cast<ArchivedSequence>(tier.lane_snapshot[lane].lock());
        }
        if (!image || !image->tier || !image->tier->resident_in_ram ||
            !tier.pool->alive(image->tier->entry)) {
            if (!snapshot_lane(lane, host_tier_detail::kControlHost, /*skip_disk=*/true,
                               /*control_force=*/true)) {
                restore_seq_meta();
                return {409, false, "host DDR5 tier capacity exhausted", "host_tier_full", {}};
            }
            finish_lane_host_copies(lane);
            image = std::const_pointer_cast<ArchivedSequence>(tier.lane_snapshot[lane].lock());
        }
        if (!image || !image->tier || !image->tier->resident_in_ram) {
            restore_seq_meta();
            return {500, false, "failed to snapshot session to host tier", "snapshot_failed", {}};
        }
        image->state.session_id       = session_id;
        image->state.session_priority = priority;
        image->state.last_active_ms   = last_active_ms;
        if (!session_id.empty()) { record_control_archive(image, true); }

        if (target == family::ControlTierTarget::Disk) {
            host_tier_detail::drain_disk_stage(tier);
            for (auto it = tier.disk_puts.begin(); it != tier.disk_puts.end();) {
                while (tier.disk_store->poll(it->ticket) == SINFER_KVTIER_PENDING) {
                    std::this_thread::sleep_for(std::chrono::microseconds(100));
                }
                it = tier.disk_puts.erase(it);
            }
            HostTier::DiskPut dp;
            if (host_tier_detail::stage_disk_put_for_snapshot(*image->tier, tier, dp)) {
                int st = SINFER_KVTIER_PENDING;
                while ((st = tier.disk_store->poll(dp.ticket)) == SINFER_KVTIER_PENDING) {
                    std::this_thread::sleep_for(std::chrono::microseconds(100));
                }
                if (st != SINFER_KVTIER_DONE) {
                    restore_seq_meta();
                    return {500, false, "NVMe disk write failed while parking session",
                            "disk_write_failed", {}};
                }
                ++tier.disk_spills;
            }
            if (!has_host_snapshot(*image)) {
                restore_seq_meta();
                return {500, false, "NVMe disk verification failed after write",
                        "disk_verify_failed", {}};
            }
            const auto old_entry = image->tier->entry;
            image->tier->resident_in_ram = false;
            image->tier->entry           = 0;
            image->tier->chunk_objects.clear();
            image->tier->boundary   = 0;
            image->tier->checkpoint = 0;
            if (old_entry != 0) { tier.pool->drop_entry(old_entry); }
            drain_host_losses();
        }
        finalize_parked_lane();
    }

    family::ControlProgramResult res;
    if (!session_id.empty()) {
        for (const auto& s : control_sessions()) {
            if (s.session_id == session_id) {
                res.session = s;
                break;
            }
        }
    }
    return res;
}

family::ControlProgramResult ProgramImplCore::control_park_session(
    const std::string& session_id, family::ControlTierTarget target) {
    const host_tier_detail::ScopedCudaDeviceNoThrow dev_scope(device.device);
    if (session_id.empty()) {
        return {400, false, "session_id is required", "invalid_session_id", {}};
    }
    if (target != family::ControlTierTarget::Host && target != family::ControlTierTarget::Disk) {
        return {400, false, "park target must be 'host' or 'disk'", "invalid_target", {}};
    }
    std::optional<std::uint32_t> best_lane;
    std::vector<std::uint32_t> duplicate_lanes;
    for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
        if (sequences[lane].retained && sequences[lane].kv &&
            sequences[lane].session_id == session_id) {
            if (!best_lane) {
                best_lane = lane;
            } else {
                const auto& cur  = sequences[lane];
                const auto& prev = sequences[*best_lane];
                const bool newer = (cur.last_active_ms != prev.last_active_ms)
                                       ? (cur.last_active_ms > prev.last_active_ms)
                                       : (reusable_append_frontier(cur) > reusable_append_frontier(prev));
                if (newer) {
                    duplicate_lanes.push_back(*best_lane);
                    best_lane = lane;
                } else {
                    duplicate_lanes.push_back(lane);
                }
            }
        }
    }
    if (best_lane) {
        auto res = control_park_lane(*best_lane, session_id, target,
                                     sequences[*best_lane].session_priority,
                                     sequences[*best_lane].last_active_ms);
        if (res.ok && !duplicate_lanes.empty()) {
            for (const std::uint32_t dup_lane : duplicate_lanes) {
                evict_retained_lane(dup_lane);
            }
            kv_settle();
            for (const auto& s : control_sessions()) {
                if (s.session_id == session_id) { res.session = s; break; }
            }
        }
        return res;
    }

    poll_host_copies();
    try { drain_host_losses(); } catch (...) {}
    auto image = find_control_archive(session_id);
    if (!image) {
        return {404, false, "session not found", "session_not_found", {}};
    }
    if (target == family::ControlTierTarget::Host) {
        const bool in_ram = !image->tier
                                ? (image->storage.data != nullptr)
                                : (host_tier_state && host_tier_state->pool &&
                                   image->tier->resident_in_ram &&
                                   host_tier_state->pool->alive(image->tier->entry));
        if (in_ram) {
            record_control_archive(image, true);
            family::ControlProgramResult res;
            for (const auto& s : control_sessions()) {
                if (s.session_id == session_id) { res.session = s; break; }
            }
            return res;
        }
        return {409, false,
                "session is parked on disk; call /v1/control/sessions/{id}/thaw to load to host",
                "session_on_disk", {}};
    }

    if (!host_tier_state || !host_tier_state->disk_store) {
        return {409, false, "NVMe disk tier is not enabled (pass --prefix-cache-disk-gb)",
                "disk_tier_disabled", {}};
    }
    auto& tier = *host_tier_state;
    if (!image->tier) {
        return {409, false, "session archive cannot spill to disk without host pool",
                "disk_spill_unsupported", {}};
    }
    if (!image->tier->resident_in_ram) {
        if (!has_host_snapshot(*image)) {
            return {404, false, "session disk objects no longer present", "session_not_found", {}};
        }
        family::ControlProgramResult res;
        for (const auto& s : control_sessions()) {
            if (s.session_id == session_id) { res.session = s; break; }
        }
        return res;
    }

    host_tier_detail::drain_disk_stage(tier);
    for (auto it = tier.disk_puts.begin(); it != tier.disk_puts.end();) {
        while (tier.disk_store->poll(it->ticket) == SINFER_KVTIER_PENDING) {
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        it = tier.disk_puts.erase(it);
    }
    HostTier::DiskPut dp;
    if (host_tier_detail::stage_disk_put_for_snapshot(*image->tier, tier, dp)) {
        int st = SINFER_KVTIER_PENDING;
        while ((st = tier.disk_store->poll(dp.ticket)) == SINFER_KVTIER_PENDING) {
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        if (st != SINFER_KVTIER_DONE) {
            return {500, false, "NVMe disk write failed while parking session",
                    "disk_write_failed", {}};
        }
        ++tier.disk_spills;
    }
    if (!has_host_snapshot(*image)) {
        return {500, false, "NVMe disk verification failed after write",
                "disk_verify_failed", {}};
    }
    const auto old_entry = image->tier->entry;
    image->tier->resident_in_ram = false;
    image->tier->entry           = 0;
    image->tier->chunk_objects.clear();
    image->tier->boundary   = 0;
    image->tier->checkpoint = 0;
    if (old_entry != 0 && tier.pool) { tier.pool->drop_entry(old_entry); }
    drain_host_losses();
    record_control_archive(image, true);

    family::ControlProgramResult res;
    for (const auto& s : control_sessions()) {
        if (s.session_id == session_id) { res.session = s; break; }
    }
    return res;
}

bool ProgramImplCore::control_can_thaw_vram(const std::string& session_id) noexcept {
    const host_tier_detail::ScopedCudaDeviceNoThrow dev_scope(device.device);
    for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
        if (sequences[lane].retained && sequences[lane].kv &&
            sequences[lane].session_id == session_id) {
            return true;
        }
    }
    auto image = find_control_archive(session_id);
    if (!image) { return false; }
    bool free_lane = false;
    for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
        if (!sequences[lane].kv && !sequences[lane].retained &&
            requests[lane].lifecycle == Lifecycle::Empty) {
            free_lane = true;
            break;
        }
    }
    if (!free_lane) { return false; }
    for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
        if (!sequences[lane].kv && !sequences[lane].retained &&
            requests[lane].lifecycle == Lifecycle::Empty) {
            if (!can_acquire_slot_resources(lane)) { return false; }
            break;
        }
    }
    const std::uint32_t frontier = reusable_append_frontier(image->state);
    if (frontier == 0) { return false; }
    const std::uint32_t need_text = host_tier_detail::pages_for(frontier);
    const std::uint32_t backend_tokens =
        (speculative_backend == SpeculativeBackend::Mtp && frontier > 0) ? (frontier - 1)
        : (speculative_backend == SpeculativeBackend::DFlash && dflash && dflash->full) ? frontier
                                                                                         : 0U;
    const std::uint32_t need_backend = host_tier_detail::pages_for(backend_tokens);
    if (!decoder->text_kv.pool().can_reserve(need_text)) { return false; }
    if (need_backend != 0 &&
        (!backend_kv_cache() || !backend_kv_cache()->pool().can_reserve(need_backend))) {
        return false;
    }
    return true;
}

family::ControlProgramResult ProgramImplCore::control_thaw_session(
    const std::string& session_id, family::ControlTierTarget target) {
    const host_tier_detail::ScopedCudaDeviceNoThrow dev_scope(device.device);
    if (session_id.empty()) {
        return {400, false, "session_id is required", "invalid_session_id", {}};
    }
    if (target != family::ControlTierTarget::Host && target != family::ControlTierTarget::Vram) {
        return {400, false, "thaw target must be 'host' or 'vram'", "invalid_target", {}};
    }
    poll_host_copies();
    try { drain_host_losses(); } catch (...) {}

    for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
        if (sequences[lane].retained && sequences[lane].kv &&
            sequences[lane].session_id == session_id) {
            if (target == family::ControlTierTarget::Vram) {
                family::ControlProgramResult res;
                for (const auto& s : control_sessions()) {
                    if (s.session_id == session_id) { res.session = s; break; }
                }
                return res;
            }
            return {409, false, "session is already resident in VRAM; call /park to move to host",
                    "session_in_vram", {}};
        }
    }

    auto image = find_control_archive(session_id);
    if (!image) {
        return {404, false, "session not found", "session_not_found", {}};
    }
    auto rec_it = control_sessions_map.find(session_id);
    const std::int32_t priority      = rec_it != control_sessions_map.end() ? rec_it->second.priority : 0;
    const std::int64_t last_active   = rec_it != control_sessions_map.end() ? rec_it->second.last_active_ms : 0;

    if (target == family::ControlTierTarget::Host) {
        if (!image->tier) {
            if (image->storage.data == nullptr) {
                return {404, false, "session archive no longer in memory", "session_not_found", {}};
            }
            family::ControlProgramResult res;
            for (const auto& s : control_sessions()) {
                if (s.session_id == session_id) { res.session = s; break; }
            }
            return res;
        }
        auto lease = lease_host_snapshot(*image);
        if (!lease) {
            return {409, false, "failed to load session from NVMe disk into host DDR5 tier",
                    "thaw_host_failed", {}};
        }
        lease.reset();
        record_control_archive(image, true);
        family::ControlProgramResult res;
        for (const auto& s : control_sessions()) {
            if (s.session_id == session_id) { res.session = s; break; }
        }
        return res;
    }

    // Target == Vram
    std::optional<std::uint32_t> target_lane;
    for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
        if (!sequences[lane].kv && !sequences[lane].retained &&
            requests[lane].lifecycle == Lifecycle::Empty) {
            target_lane = lane;
            break;
        }
    }
    if (!target_lane) {
        return {409, false,
                "no free lane available in VRAM; park or evict an existing session first",
                "no_free_lane", {}};
    }
    try { flush_lane_slot_releases(); } catch (...) {}
    if (!can_acquire_slot_resources(*target_lane)) {
        return {409, false, "insufficient VRAM headroom for slot state thaw",
                "kv_capacity_exhausted", {}};
    }
    const std::uint32_t frontier = reusable_append_frontier(image->state);
    if (frontier == 0) {
        return {409, false, "archived session has zero reusable tokens", "session_unrestorable", {}};
    }
    const std::uint32_t need_text = host_tier_detail::pages_for(frontier);
    const std::uint32_t backend_tokens =
        (speculative_backend == SpeculativeBackend::Mtp && frontier > 0) ? (frontier - 1)
        : (speculative_backend == SpeculativeBackend::DFlash && dflash && dflash->full) ? frontier
                                                                                         : 0U;
    const std::uint32_t need_backend = host_tier_detail::pages_for(backend_tokens);
    if (!decoder->text_kv.pool().can_reserve(need_text) ||
        (need_backend != 0 &&
         (!backend_kv_cache() || !backend_kv_cache()->pool().can_reserve(need_backend)))) {
        return {409, false,
                "insufficient free VRAM KV pages to thaw session; park or evict existing sessions first",
                "kv_capacity_exhausted", {}};
    }

    std::shared_ptr<family::detail::HostKvPool::Lease> lease;
    if (image->tier) {
        lease = lease_host_snapshot(*image);
        if (!lease) {
            return {409, false, "host/disk snapshot unavailable for session thaw",
                    "host_snapshot_unavailable", {}};
        }
    } else if (image->storage.data == nullptr) {
        return {404, false, "legacy host archive no longer present", "session_not_found", {}};
    }

    RequestPlanImpl thaw_plan;
    thaw_plan.archived                  = image;
    thaw_plan.host_lease                = std::move(lease);
    thaw_plan.reuse_base                = frontier;
    thaw_plan.text_kv_page_entitlement  = need_text;
    thaw_plan.backend_kv_page_entitlement = need_backend;
    thaw_plan.reuse                     = ReusePath::AppendAtFrontier;

    SequenceState& dest = sequences[*target_lane];
    restore_archived_sequence(dest, thaw_plan);
    finish_lane_host_copies(*target_lane);
    device.synchronize();
    if (!host_tier) { ++legacy_restores; }

    dest.retained         = true;
    dest.session_id       = session_id;
    dest.session_priority = priority;
    dest.last_active_ms   = last_active;
    if (host_tier_state && *target_lane < host_tier_state->lane_snapshot.size()) {
        host_tier_state->lane_snapshot[*target_lane] = image;
    }

    family::ControlProgramResult res;
    for (const auto& s : control_sessions()) {
        if (s.session_id == session_id) { res.session = s; break; }
    }
    return res;
}

family::ControlProgramResult ProgramImplCore::control_evict_session(
    const std::string& session_id, family::ControlTierTarget tier_scope) {
    const host_tier_detail::ScopedCudaDeviceNoThrow dev_scope(device.device);
    if (session_id.empty()) {
        return {400, false, "session_id is required", "invalid_session_id", {}};
    }
    poll_host_copies();
    try { drain_host_losses(); } catch (...) {}

    std::vector<std::uint32_t> retained_lanes;
    for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
        if (sequences[lane].retained && sequences[lane].kv &&
            sequences[lane].session_id == session_id) {
            retained_lanes.push_back(lane);
        }
    }
    auto image = find_control_archive(session_id);
    if (retained_lanes.empty() && !image) {
        return {404, false, "session not found", "session_not_found", {}};
    }

    const bool evict_vram =
        (tier_scope == family::ControlTierTarget::Vram || tier_scope == family::ControlTierTarget::All);
    const bool evict_host =
        (tier_scope == family::ControlTierTarget::Host || tier_scope == family::ControlTierTarget::All);
    const bool evict_disk =
        (tier_scope == family::ControlTierTarget::Disk || tier_scope == family::ControlTierTarget::All);

    if (evict_vram && !retained_lanes.empty()) {
        for (const std::uint32_t lane : retained_lanes) {
            evict_retained_lane(lane);
        }
        kv_settle();
    }

    if (evict_host || evict_disk) {
        if (!host_tier_state) {
            if (evict_host) {
                (void)archived_prefixes.erase_if([&](const ArchivedSequence& val) {
                    return &val == image.get() || val.state.session_id == session_id;
                });
                if (auto it = control_sessions_map.find(session_id); it != control_sessions_map.end()) {
                    it->second.pinned_archive.reset();
                    it->second.weak_archive.reset();
                }
            }
        } else {
            auto& tier = *host_tier_state;
            for (const auto& c : tier.copies) {
                const auto c_img = c.archived.lock();
                if (c.done != nullptr &&
                    (c_img.get() == image.get() || (c_img && c_img->state.session_id == session_id))) {
                    if (cudaEventSynchronize(c.done) != cudaSuccess) { (void)cudaGetLastError(); }
                }
            }
            poll_host_copies();
            if (tier.disk_store) {
                host_tier_detail::drain_disk_stage(tier);
                for (auto it = tier.disk_puts.begin(); it != tier.disk_puts.end();) {
                    while (tier.disk_store->poll(it->ticket) == SINFER_KVTIER_PENDING) {
                        std::this_thread::sleep_for(std::chrono::microseconds(100));
                    }
                    it = tier.disk_puts.erase(it);
                }
            }

            std::vector<kvtier::ObjectRef> candidate_disk_objs;
            auto evict_one_archive = [&](const ArchivedSequence& val) {
                if (!val.tier) { return; }
                if (evict_host && val.tier->resident_in_ram && tier.pool) {
                    const auto old_entry = val.tier->entry;
                    val.tier->resident_in_ram = false;
                    val.tier->entry           = 0;
                    val.tier->chunk_objects.clear();
                    val.tier->boundary   = 0;
                    val.tier->checkpoint = 0;
                    if (old_entry != 0) { tier.pool->drop_entry(old_entry); }
                }
                if (evict_disk && !val.tier->disk_objects.empty()) {
                    candidate_disk_objs.insert(candidate_disk_objs.end(),
                                               val.tier->disk_objects.begin(),
                                               val.tier->disk_objects.end());
                }
            };
            if (image) { evict_one_archive(*image); }
            (void)archived_prefixes.erase_if([&](const ArchivedSequence& val) {
                if (&val != image.get() && val.state.session_id != session_id) { return false; }
                if (&val != image.get()) { evict_one_archive(val); }
                if (!val.tier) { return evict_host; }
                return !val.tier->resident_in_ram && (evict_disk || !has_host_snapshot(val));
            });
            if (evict_host && tier.pool) { drain_host_losses(); }

            if (evict_disk && tier.disk_store && !candidate_disk_objs.empty()) {
                std::vector<kvtier::Key> protected_keys;
                auto collect_from = [&](const ArchivedSequence& other) {
                    if (&other == image.get() || other.state.session_id == session_id || !other.tier) {
                        return;
                    }
                    for (const auto& obj : other.tier->disk_objects) {
                        protected_keys.push_back(obj.key);
                    }
                };
                (void)archived_prefixes.erase_if([&](const ArchivedSequence& val) {
                    collect_from(val);
                    return false;
                });
                for (const auto& entry : control_sessions_map) {
                    if (entry.first == session_id) { continue; }
                    const auto& rec = entry.second;
                    if (auto o = rec.pinned_archive ? rec.pinned_archive : rec.weak_archive.lock()) {
                        collect_from(*o);
                    }
                }
                for (const auto& copy : tier.copies) {
                    if (const auto o = copy.archived.lock();
                        o && o.get() != image.get() && o->state.session_id != session_id) {
                        collect_from(*o);
                    }
                }
                for (const auto& dp : tier.disk_puts) {
                    protected_keys.insert(protected_keys.end(), dp.keys.begin(), dp.keys.end());
                }
                const auto sorted_protected = host_tier_detail::disk_keys_less_sorted(std::move(protected_keys));
                const auto key_less = [](const kvtier::Key& a, const kvtier::Key& b) {
                    return std::memcmp(a.bytes.data(), b.bytes.data(), a.bytes.size()) < 0;
                };
                std::vector<kvtier::Key> to_erase;
                for (const auto& obj : candidate_disk_objs) {
                    if (!std::binary_search(sorted_protected.begin(), sorted_protected.end(),
                                            obj.key, key_less)) {
                        to_erase.push_back(obj.key);
                    }
                }
                if (!to_erase.empty()) {
                    const auto sorted_erased = host_tier_detail::disk_keys_less_sorted(std::move(to_erase));
                    tier.disk_store->erase(sorted_erased);
                    std::lock_guard lock(tier.disk_mutex);
                    tier.disk_evicted.erase(
                        std::remove_if(tier.disk_evicted.begin(), tier.disk_evicted.end(),
                                       [&](const kvtier::Key& k) {
                                           return std::binary_search(sorted_erased.begin(),
                                                                     sorted_erased.end(), k, key_less);
                                       }),
                        tier.disk_evicted.end());
                }
            }

            if (!image || (!image->tier) ||
                (!image->tier->resident_in_ram && (evict_disk || !has_host_snapshot(*image)))) {
                if (auto it = control_sessions_map.find(session_id); it != control_sessions_map.end()) {
                    it->second.pinned_archive.reset();
                    it->second.weak_archive.reset();
                }
            }
        }
    }

    family::ControlProgramResult res;
    for (const auto& s : control_sessions()) {
        if (s.session_id == session_id) {
            res.session = s;
            break;
        }
    }
    return res;
}

family::ControlPrefixClearResult ProgramImplCore::control_clear_prefix_cache(
    family::ControlTierTarget tier_scope) {
    const host_tier_detail::ScopedCudaDeviceNoThrow dev_scope(device.device);
    poll_host_copies();
    try { drain_host_losses(); } catch (...) {}

    const bool clear_vram = (tier_scope == family::ControlTierTarget::Vram ||
                             tier_scope == family::ControlTierTarget::All);
    const bool clear_host = (tier_scope == family::ControlTierTarget::Host ||
                             tier_scope == family::ControlTierTarget::All);
    const bool clear_disk = (tier_scope == family::ControlTierTarget::Disk ||
                             tier_scope == family::ControlTierTarget::All);

    family::ControlPrefixClearResult res;
    if (!clear_vram && !clear_host && !clear_disk) {
        return {400, false, "tier must be 'vram', 'host', 'disk', or 'all'", "invalid_target",
                0, 0, 0, 0};
    }

    if (clear_vram) {
        const auto occ_before = decoder->text_kv.pool().occupancy().pages_in_use;
        // Release any anonymous retained lanes (never named session_id lanes).
        for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
            if (has_evictable_retained_lane(lane)) { evict_retained_lane(lane); }
        }
        const auto is_unborrowed = [](const SharedPrefix& entry) noexcept {
            const bool copy_idle = entry.async_copy_pins.load(std::memory_order_acquire) == 0;
            const bool text_idle = !entry.pages || entry.pages.use_count() <= 1;
            const bool back_idle = !entry.backend_pages || entry.backend_pages.use_count() <= 1;
            return copy_idle && text_idle && back_idle;
        };
        bool erased_any = false;
        for (;;) {
            bool erased_pass = false;
            for (auto it = shared_prefixes.begin(); it != shared_prefixes.end();) {
                if (it->second && is_unborrowed(*it->second)) {
                    it          = shared_prefixes.erase(it);
                    erased_pass = true;
                    erased_any  = true;
                } else {
                    ++it;
                }
            }
            if (!erased_pass) { break; }
        }
        if (shared_prefixes.empty()) { shared_prefix_storage.reset(); }
        if (erased_any) { ++shared_prefix_revision; }
        shared_prefix_seen[0].clear();
        shared_prefix_seen[1].clear();
        // Keep lane 0 and execution scratch warm during active traffic (startup and sustained
        // idle cooldown reclaim them to 0 B); release any idle secondary lanes and settle KV.
        for (std::uint32_t lane = 1; lane < max_concurrency; ++lane) {
            if (requests[lane].lifecycle == Lifecycle::Empty && !has_retained_lane(lane) &&
                !sequences[lane].kv) {
                release_lane_slot_resources(
                    LinearStateSlots::current_state_slot(lane, max_concurrency));
            }
        }
        kv_settle();
        bool any_lane_active = (in_flight_.rows != 0 || mixed_in_flight_.valid);
        if (!any_lane_active) {
            for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
                const Lifecycle state = requests[lane].lifecycle;
                if (state == Lifecycle::Prefilling || state == Lifecycle::Active ||
                    state == Lifecycle::Pending) {
                    any_lane_active = true;
                    break;
                }
            }
        }
        if (!any_lane_active) {
            reclaim_idle_transient_vram();
            try { flush_lane_slot_releases(); } catch (...) {}
            kv_settle();
        }
        const auto occ_after = decoder->text_kv.pool().occupancy().pages_in_use;
        res.cleared_vram_pages =
            occ_before > occ_after ? static_cast<std::uint64_t>(occ_before - occ_after) : 0ULL;
        res.cleared_vram_tokens =
            res.cleared_vram_pages * static_cast<std::uint64_t>(kPagedKVPageSize);
    }

    std::unordered_set<const ArchivedSequence*> protected_archives;
    for (const auto& [unused_sid, rec] : control_sessions_map) {
        if (auto img = rec.pinned_archive ? rec.pinned_archive : rec.weak_archive.lock()) {
            protected_archives.insert(img.get());
        }
    }

    std::vector<kvtier::Key> candidate_disk_keys;
    if (clear_disk && host_tier_state && host_tier_state->disk_store) {
        auto& tier = *host_tier_state;
        // Finish in-flight anonymous host copies and disk puts before enumerating disk keys so
        // no concurrent disk write completes as an untracked orphan right after clear().
        for (const auto& c : tier.copies) {
            const auto c_img = c.archived.lock();
            if (c.done != nullptr && c_img && c_img->state.session_id.empty() &&
                !protected_archives.contains(c_img.get())) {
                if (cudaEventSynchronize(c.done) != cudaSuccess) { (void)cudaGetLastError(); }
            }
        }
        poll_host_copies();
        host_tier_detail::drain_disk_stage(tier);
        for (auto it = tier.disk_puts.begin(); it != tier.disk_puts.end();) {
            while (tier.disk_store->poll(it->ticket) == SINFER_KVTIER_PENDING) {
                std::this_thread::sleep_for(std::chrono::microseconds(100));
            }
            it = tier.disk_puts.erase(it);
        }
        (void)archived_prefixes.erase_if([&](const ArchivedSequence& val) {
            if (!val.state.session_id.empty() || protected_archives.contains(&val) || !val.tier) {
                return false;
            }
            for (const auto& obj : val.tier->disk_objects) {
                candidate_disk_keys.push_back(obj.key);
            }
            return false;
        });
        for (const std::string& hex : tier.disk_store->list_keys()) {
            kvtier::Key key;
            if (family::detail::FileKvStore::parse_key_hex(hex, key)) {
                candidate_disk_keys.push_back(key);
            }
        }
    }

    if (clear_host) {
        if (!host_tier_state) {
            res.cleared_host_entries = static_cast<std::uint64_t>(archived_prefixes.erase_if(
                [&](const ArchivedSequence& val) {
                    return val.state.session_id.empty() && !protected_archives.contains(&val);
                }));
        } else {
            auto& tier = *host_tier_state;
            for (const auto& c : tier.copies) {
                const auto c_img = c.archived.lock();
                if (c.done != nullptr && c_img && c_img->state.session_id.empty() &&
                    !protected_archives.contains(c_img.get())) {
                    if (cudaEventSynchronize(c.done) != cudaSuccess) { (void)cudaGetLastError(); }
                }
            }
            poll_host_copies();
            std::uint64_t erased = 0;
            (void)archived_prefixes.erase_if([&](const ArchivedSequence& val) {
                if (!val.state.session_id.empty() || protected_archives.contains(&val)) {
                    return false;
                }
                if (val.tier) {
                    if (val.tier->resident_in_ram && tier.pool) {
                        const auto old_entry      = val.tier->entry;
                        val.tier->resident_in_ram = false;
                        val.tier->entry           = 0;
                        val.tier->chunk_objects.clear();
                        val.tier->boundary   = 0;
                        val.tier->checkpoint = 0;
                        if (old_entry != 0) { tier.pool->drop_entry(old_entry); }
                    }
                    ++erased;
                    return clear_disk || !has_host_snapshot(val);
                }
                ++erased;
                return true;
            });
            if (tier.pool) { drain_host_losses(); }
            res.cleared_host_entries = erased;
        }
    }

    if (clear_disk && host_tier_state && host_tier_state->disk_store) {
        auto& tier = *host_tier_state;
        std::vector<kvtier::Key> protected_keys;
        auto collect_from = [&](const ArchivedSequence& other) {
            if (!other.tier) { return; }
            for (const auto& obj : other.tier->disk_objects) {
                protected_keys.push_back(obj.key);
            }
        };
        (void)archived_prefixes.erase_if([&](const ArchivedSequence& val) {
            if (!val.state.session_id.empty() || protected_archives.contains(&val)) {
                collect_from(val);
            }
            return false;
        });
        for (const auto& entry : control_sessions_map) {
            const auto& rec = entry.second;
            if (auto o = rec.pinned_archive ? rec.pinned_archive : rec.weak_archive.lock()) {
                collect_from(*o);
            }
        }
        for (const auto& copy : tier.copies) {
            if (const auto o = copy.archived.lock();
                o && (!o->state.session_id.empty() || protected_archives.contains(o.get()))) {
                collect_from(*o);
            }
        }
        for (const auto& dp : tier.disk_puts) {
            protected_keys.insert(protected_keys.end(), dp.keys.begin(), dp.keys.end());
        }
        for (const auto& k : tier.in_flight_disk_reads) {
            protected_keys.push_back(k);
        }
        const auto sorted_protected =
            host_tier_detail::disk_keys_less_sorted(std::move(protected_keys));
        const auto sorted_candidates =
            host_tier_detail::disk_keys_less_sorted(std::move(candidate_disk_keys));
        const auto key_less = [](const kvtier::Key& a, const kvtier::Key& b) {
            return std::memcmp(a.bytes.data(), b.bytes.data(), a.bytes.size()) < 0;
        };
        std::vector<kvtier::Key> to_erase;
        for (const auto& key : sorted_candidates) {
            if (!std::binary_search(sorted_protected.begin(), sorted_protected.end(), key,
                                    key_less)) {
                to_erase.push_back(key);
            }
        }
        if (!to_erase.empty()) {
            const auto sorted_erased =
                host_tier_detail::disk_keys_less_sorted(std::move(to_erase));
            tier.disk_store->erase(sorted_erased);
            res.cleared_disk_entries = static_cast<std::uint64_t>(sorted_erased.size());
            host_tier_detail::mark_disk_manifest_dirty(&tier);
            tier.pending_disk_erases.erase(
                std::remove_if(tier.pending_disk_erases.begin(), tier.pending_disk_erases.end(),
                               [&](const kvtier::Key& k) {
                                   return std::binary_search(sorted_erased.begin(),
                                                             sorted_erased.end(), k, key_less);
                               }),
                tier.pending_disk_erases.end());
            std::lock_guard lock(tier.disk_mutex);
            tier.disk_evicted.erase(
                std::remove_if(tier.disk_evicted.begin(), tier.disk_evicted.end(),
                               [&](const kvtier::Key& k) {
                                   return std::binary_search(sorted_erased.begin(),
                                                             sorted_erased.end(), k, key_less);
                               }),
                tier.disk_evicted.end());
        }
        if (!clear_host) {
            (void)archived_prefixes.erase_if([&](const ArchivedSequence& val) {
                if (!val.state.session_id.empty() || protected_archives.contains(&val) ||
                    !val.tier) {
                    return false;
                }
                val.tier->disk_objects.erase(
                    std::remove_if(val.tier->disk_objects.begin(), val.tier->disk_objects.end(),
                                   [&](const kvtier::ObjectRef& obj) {
                                       return !std::binary_search(sorted_protected.begin(),
                                                                  sorted_protected.end(), obj.key,
                                                                  key_less);
                                   }),
                    val.tier->disk_objects.end());
                return !val.tier->resident_in_ram && val.tier->disk_objects.empty();
            });
        }
    }

    if (clear_disk && host_tier_state && host_tier_state->disk_store) {
        host_tier_detail::save_disk_prefix_manifest(*this, *host_tier_state, true);
    }
    return res;
}

} // namespace sinfer::family::detail::SINFER_FAMILY_RUNTIME_NS
