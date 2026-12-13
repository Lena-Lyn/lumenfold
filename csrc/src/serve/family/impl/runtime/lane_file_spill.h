// Freeze one running lane to a directory and read it back. The objects are the
// host tier's: 1,024-token chunks (attention KV and, under MTP, the draft head's
// KV) and a boundary (tail pages, window pages, Gated DeltaNet recurrent and
// conv state, tail hidden, PLE and draft state). The bytes stage through one
// buffer per object and then the file store. No pinned prefix pool is allocated.
#include "family/impl/kv_tier/file_store.h"
#include "family/impl/kv_tier/keys.h"
#include "family/impl/archive_storage.h"

#include "api/ops/lora_store.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <thread>
#include <utility>

namespace sinfer::family::detail::SINFER_FAMILY_RUNTIME_NS {
namespace {

void append_u32(std::vector<std::uint8_t>& out, std::uint32_t value) {
    for (int i = 0; i < 4; ++i) { out.push_back(static_cast<std::uint8_t>(value >> (8 * i))); }
}

void append_u64(std::vector<std::uint8_t>& out, std::uint64_t value) {
    for (int i = 0; i < 8; ++i) { out.push_back(static_cast<std::uint8_t>(value >> (8 * i))); }
}

void append_pieces(std::vector<std::uint8_t>& out, const std::vector<LaneFilePiece>& pieces) {
    append_u32(out, static_cast<std::uint32_t>(pieces.size()));
    for (const LaneFilePiece& piece : pieces) {
        append_u64(out, piece.offset);
        append_u64(out, piece.bytes);
    }
}

[[nodiscard]] std::vector<std::uint8_t> encode_manifest(const LaneFileSpillState& state,
                                                       std::span<const std::int32_t> ledger) {
    std::vector<std::uint8_t> out;
    const char magic[] = {'S', 'G', 'S', 'P', 'I', 'L', 'L', '1'};
    out.insert(out.end(), magic, magic + 8);
    append_u32(out, 1);
    append_u32(out, state.frontier);
    append_u32(out, state.chunks);
    append_u32(out, state.text_pages);
    append_u32(out, state.backend_pages);
    append_u64(out, state.block_bytes);
    append_u64(out, state.bytes);
    append_u32(out, static_cast<std::uint32_t>(state.text_offset.size()));
    for (const std::size_t offset : state.text_offset) { append_u64(out, offset); }
    append_u32(out, static_cast<std::uint32_t>(state.backend_offset.size()));
    for (const std::size_t offset : state.backend_offset) { append_u64(out, offset); }
    append_pieces(out, state.tail_text);
    append_pieces(out, state.tail_backend);
    append_pieces(out, state.window);
    append_pieces(out, state.state_pieces);
    append_pieces(out, state.checkpoint_state);
    append_pieces(out, state.checkpoint_window);
    append_u32(out, static_cast<std::uint32_t>(state.window_logical.size()));
    for (const std::uint32_t page : state.window_logical) { append_u32(out, page); }
    append_u32(out, static_cast<std::uint32_t>(state.checkpoint_window_logical.size()));
    for (const std::uint32_t page : state.checkpoint_window_logical) { append_u32(out, page); }
    append_u32(out, state.has_checkpoint ? 1U : 0U);
    append_u32(out, state.checkpoint_frontier);
    append_u32(out, static_cast<std::uint32_t>(ledger.size()));
    for (const std::int32_t token : ledger) { append_u32(out, static_cast<std::uint32_t>(token)); }
    append_u32(out, static_cast<std::uint32_t>(state.objects.size()));
    for (const kvtier::ObjectRef& object : state.objects) {
        out.insert(out.end(), object.key.bytes.begin(), object.key.bytes.end());
        append_u32(out, static_cast<std::uint32_t>(object.kind));
        append_u32(out, object.first_token);
        append_u32(out, object.tokens);
        append_u64(out, object.bytes);
    }
    return out;
}

void write_manifest(const LaneFileSpillState& state, std::span<const std::int32_t> ledger) {
    const auto bytes = encode_manifest(state, ledger);
    const auto path  = std::filesystem::path(state.directory) / "manifest.bin";
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) { throw std::runtime_error("could not write the lane snapshot manifest"); }
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    out.flush();
    if (!out) { throw std::runtime_error("could not write the lane snapshot manifest"); }
}

void check_manifest(const LaneFileSpillState& state, std::span<const std::int32_t> ledger) {
    const auto expected = encode_manifest(state, ledger);
    const auto path     = std::filesystem::path(state.directory) / "manifest.bin";
    std::ifstream in(path, std::ios::binary);
    if (!in) { throw std::runtime_error("snapshot files are missing"); }
    std::vector<std::uint8_t> got(expected.size());
    in.read(reinterpret_cast<char*>(got.data()), static_cast<std::streamsize>(got.size()));
    if (!in || got != expected) { throw std::runtime_error("snapshot manifest does not match this lane"); }
    in.peek();
    if (!in.eof()) { throw std::runtime_error("snapshot manifest does not match this lane"); }
}

struct BlobPack {
    std::size_t cursor = 0;
    LaneFilePiece place(std::size_t bytes) {
        LaneFilePiece piece{cursor, bytes};
        if (bytes != 0) { cursor += archive_aligned(bytes); }
        return piece;
    }
};

[[nodiscard]] std::vector<kvtier::Span> spans_of(std::vector<std::vector<std::byte>>& staging) {
    std::vector<kvtier::Span> spans;
    spans.reserve(staging.size());
    for (auto& bytes : staging) { spans.push_back(kvtier::Span{bytes.data(), bytes.size()}); }
    return spans;
}

void wait_ticket(kvtier::Backend& store, kvtier::Ticket ticket) {
    for (int i = 0; i < 60000; ++i) {
        if (store.poll(ticket) != SINFER_KVTIER_PENDING) { return; }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

} // namespace

family::detail::LaneFileSpillState& ProgramImplCore::lane_spill(std::uint32_t lane) {
    if (lane_file_spills.size() != max_concurrency) { lane_file_spills.resize(max_concurrency); }
    if (lane >= lane_file_spills.size()) { throw std::out_of_range("request lane is out of range"); }
    return lane_file_spills[lane];
}

void ProgramImplCore::release_spilled_lane_pages(std::uint32_t lane) noexcept {
    try {
        if (host_tier_state && lane < host_tier_state->lane_snapshot.size()) {
            host_tier_state->lane_snapshot[lane].reset();
            if (lane < host_tier_state->lane_parent.size()) { host_tier_state->lane_parent[lane].reset(); }
        }
        const auto ledger = sequences[lane].ledger;
        std::vector<kvtier::Key> evicted_disk_keys;
        (void)archived_prefixes.erase_if([&](const ArchivedSequence& value) {
            if (value.state.ledger != ledger) { return false; }
            if (host_tier_state && host_tier_state->disk_store && value.tier &&
                !value.tier->disk_objects.empty()) {
                for (const auto& obj : value.tier->disk_objects) {
                    evicted_disk_keys.push_back(obj.key);
                }
            }
            return true;
        });
        if (host_tier_state && host_tier_state->disk_store && !evicted_disk_keys.empty()) {
            host_tier_state->pending_disk_erases.insert(
                host_tier_state->pending_disk_erases.end(),
                evicted_disk_keys.begin(), evicted_disk_keys.end());
            flush_pending_disk_erases();
        }
    } catch (...) {}
    sequences[lane].kv.reset();
}

void ProgramImplCore::capture_lane_files(std::uint32_t lane, const std::string& directory) {
    using host_tier_detail::copy_pages;
    using host_tier_detail::kChunkPages;
    using host_tier_detail::pages_for;
    auto& slot = lane_spill(lane);
    if (slot.phase != LaneFileSpillState::Phase::Empty) {
        throw std::runtime_error("lane already has a file snapshot");
    }
    if (directory.empty()) { throw std::runtime_error("lane snapshot directory is empty"); }
    SequenceState& sequence = sequences[lane];
    RequestControl& request = requests[lane];
    if (request.lifecycle != Lifecycle::Active || request.pending.kind != PendingKind::None ||
        !sequence.kv || !sequence.tail_hidden_valid) {
        throw std::runtime_error("lane is not between tokens");
    }
    const std::uint32_t frontier = reusable_append_frontier(sequence);
    if (frontier == 0 || frontier > sequence.ledger.size()) {
        throw std::runtime_error("lane is not between tokens");
    }
    fence_lane_copies(lane);
    const std::array<std::uint32_t, 1> one{lane};
    settle_deferred_folds(one);

    const auto& text_pool           = decoder->text_kv.pool();
    const bool draft_pages          = sequence.kv->backend.has_value();
    const PagedKVPool* backend_pool = draft_pages ? &backend_kv_cache()->pool() : nullptr;
    const auto text_ids             = sequence.kv->text.page_ids();
    const auto backend_ids          = draft_pages ? sequence.kv->backend->page_ids() : std::span<const std::int32_t>{};
    const std::uint32_t text_pages =
        std::min<std::uint32_t>(static_cast<std::uint32_t>(text_ids.size()), pages_for(frontier));
    const std::uint32_t draft_tokens  = draft_pages && frontier > 0 ? frontier - 1 : 0;
    const std::uint32_t backend_pages = draft_pages
        ? std::min<std::uint32_t>(static_cast<std::uint32_t>(backend_ids.size()), pages_for(draft_tokens)) : 0;
    if (text_pages < pages_for(frontier) || (draft_pages && backend_pages < pages_for(draft_tokens))) {
        throw std::runtime_error("lane KV pages are short of its frontier");
    }
    std::uint32_t chunks = (draft_pages ? draft_tokens : frontier) / kvtier::kChunkTokens;
    chunks = std::min({chunks, text_pages / kChunkPages, draft_pages ? backend_pages / kChunkPages : chunks});

    LaneFileSpillState built;
    built.frontier      = frontier;
    built.chunks        = chunks;
    built.text_pages    = text_pages;
    built.backend_pages = backend_pages;
    if (host_tier_state && host_tier_state->block_bytes != 0) {
        built.text_offset    = host_tier_state->text_offset;
        built.backend_offset = host_tier_state->backend_offset;
        built.block_bytes    = host_tier_state->block_bytes;
    } else {
        std::size_t offset = 0;
        for (std::size_t plane = 0; plane < text_pool.full_plane_count(); ++plane) {
            built.text_offset.push_back(offset);
            offset += archive_aligned(text_pool.image_plane_bytes(plane, kChunkPages));
        }
        for (std::size_t plane = 0; backend_pool && plane < backend_pool->plane_count(); ++plane) {
            built.backend_offset.push_back(offset);
            offset += archive_aligned(backend_pool->image_plane_bytes(plane, kChunkPages));
        }
        std::size_t largest = 0;
        for (const auto& tensor : prefix_state_tensors(sequence, false)) { largest = std::max(largest, tensor.bytes()); }
        built.block_bytes = (std::max(offset, largest) + 4095) / 4096 * 4096;
        if (built.block_bytes == 0) { built.block_bytes = 4096; }
    }
    if (chunks != 0 && (built.text_offset.size() != text_pool.full_plane_count() ||
                        (backend_pool && built.backend_offset.size() != backend_pool->plane_count()))) {
        throw std::runtime_error("lane snapshot plane layout does not match the KV pool");
    }

    std::vector<std::uint8_t> model;
    if (host_tier_state && !host_tier_state->model.empty()) {
        model = host_tier_state->model;
    } else {
        for (const std::uint64_t value :
             {spill_weights_identity_, static_cast<std::uint64_t>(cfg.layers), static_cast<std::uint64_t>(cfg.hidden),
              static_cast<std::uint64_t>(cfg.token_domain), static_cast<std::uint64_t>(kv_dtype),
              static_cast<std::uint64_t>(kv_quant_group), static_cast<std::uint64_t>(speculative_backend),
              static_cast<std::uint64_t>(draft_window), static_cast<std::uint64_t>(static_cast<std::uint32_t>(stage.first)),
              static_cast<std::uint64_t>(static_cast<std::uint32_t>(stage.last)),
              static_cast<std::uint64_t>(kPagedKVPageSize), static_cast<std::uint64_t>(text_pool.plane_count()),
              static_cast<std::uint64_t>(backend_pool ? backend_pool->plane_count() : 0)}) {
            append_u64(model, value);
        }
        for (std::size_t plane = 0; plane < text_pool.full_plane_count(); ++plane) {
            append_u64(model, text_pool.image_plane_bytes(plane, 1));
        }
        for (std::size_t plane = 0; backend_pool && plane < backend_pool->plane_count(); ++plane) {
            append_u64(model, backend_pool->image_plane_bytes(plane, 1));
        }
    }
    const std::int32_t lora_slot = sequence.prefix_identity.lora_slot();
    kvkeys::AdapterDigest adapter{};
    if (lora_slot >= 0) {
        adapter = ops::lora_store_for_current_device().slot_identity(lora_slot);
        if (adapter == kvkeys::AdapterDigest{}) {
            std::vector<std::uint8_t> bytes;
            append_u64(bytes, static_cast<std::uint64_t>(lora_slot));
            append_u64(bytes, sequence.prefix_identity.lora_generation());
            adapter = kvkeys::adapter_digest(bytes);
        }
    }
    const auto root   = kvkeys::namespace_root(model, adapter);
    const auto ledger = std::span<const std::int32_t>(sequence.ledger.data(), sequence.ledger.size());
    const auto chain  = kvkeys::chunk_chain(root, ledger, chunks);

    std::vector<std::int32_t> window_physical;
    std::vector<std::int32_t> checkpoint_window_physical;
    const bool checkpoint = sequence.rewrite_checkpoint.valid && decoder->has_checkpoint(lane) &&
                            sequence.rewrite_checkpoint.frontier != 0 &&
                            sequence.rewrite_checkpoint.frontier <= frontier;
    const std::uint32_t checkpoint_frontier = checkpoint ? sequence.rewrite_checkpoint.frontier : 0;
    if (window_paging()) {
        const auto slots = sequence.kv->text.window_slots();
        const auto collect = [&](std::uint32_t at, std::vector<std::uint32_t>& logical,
                                 std::vector<std::int32_t>& physical) {
            const std::uint32_t window = text_pool.window_tokens();
            for (std::uint32_t page = KvWindowPages::keep_first_page(at, window); page < KvWindowPages::pages_for(at);
                 ++page) {
                const auto it = std::lower_bound(slots.begin(), slots.end(), page,
                    [](const KvWindowSlot& window_slot, std::uint32_t value) { return window_slot.logical < value; });
                if (it == slots.end() || it->logical != page) { return false; }
                logical.push_back(page);
                physical.push_back(it->physical);
            }
            return true;
        };
        if (!collect(frontier, built.window_logical, window_physical)) {
            throw std::runtime_error("lane window is not restorable");
        }
        if (checkpoint && !collect(checkpoint_frontier, built.checkpoint_window_logical, checkpoint_window_physical)) {
            built.checkpoint_window_logical.clear();
            checkpoint_window_physical.clear();
        }
    }
    window_physical.swap(built.window_physical);
    // Physical ids are where the bytes are read from now. The manifest does not keep them;
    // resume maps fresh pages. Hold them in locals for the download below.
    const std::vector<std::int32_t> window_now = std::move(built.window_physical);
    const std::vector<std::int32_t> checkpoint_window_now = std::move(checkpoint_window_physical);
    built.window_physical.clear();

    const auto state_now = prefix_state_tensors(sequence, false);
    for (const auto& tensor : state_now) {
        if (!tensor.is_contiguous()) { throw std::runtime_error("lane recurrent state is not contiguous"); }
    }
    std::vector<Tensor> state_saved;
    bool keep_checkpoint = checkpoint && (checkpoint_window_now.size() == built.checkpoint_window_logical.size());
    if (keep_checkpoint) {
        state_saved = prefix_state_tensors(sequence, true);
        for (const auto& tensor : state_saved) {
            if (!tensor.is_contiguous()) { keep_checkpoint = false; }
        }
    }
    if (!keep_checkpoint) {
        built.checkpoint_window_logical.clear();
        state_saved.clear();
    }

    const std::uint32_t tail_first = chunks * kChunkPages;
    BlobPack boundary_pack;
    for (std::size_t plane = 0; plane < text_pool.full_plane_count(); ++plane) {
        const std::uint32_t tail_pages = text_pages > tail_first ? text_pages - tail_first : 0;
        built.tail_text.push_back(boundary_pack.place(text_pool.image_plane_bytes(plane, tail_pages)));
    }
    for (std::size_t plane = 0; !window_now.empty() && plane < text_pool.window_plane_count(); ++plane) {
        built.window.push_back(boundary_pack.place(text_pool.window_image_plane_bytes(plane, window_now.size())));
    }
    for (std::size_t plane = 0; backend_pool && plane < backend_pool->plane_count(); ++plane) {
        const std::uint32_t tail_pages = backend_pages > tail_first ? backend_pages - tail_first : 0;
        built.tail_backend.push_back(boundary_pack.place(backend_pool->image_plane_bytes(plane, tail_pages)));
    }
    for (const auto& tensor : state_now) { built.state_pieces.push_back(boundary_pack.place(tensor.bytes())); }
    if (boundary_pack.cursor == 0) { boundary_pack.cursor = 1; }

    BlobPack checkpoint_pack;
    if (keep_checkpoint) {
        for (const auto& tensor : state_saved) {
            built.checkpoint_state.push_back(checkpoint_pack.place(tensor.bytes()));
        }
        for (std::size_t plane = 0; !checkpoint_window_now.empty() && plane < text_pool.window_plane_count(); ++plane) {
            built.checkpoint_window.push_back(
                checkpoint_pack.place(text_pool.window_image_plane_bytes(plane, checkpoint_window_now.size())));
        }
        if (checkpoint_pack.cursor == 0) { checkpoint_pack.cursor = 1; }
        built.has_checkpoint      = true;
        built.checkpoint_frontier = checkpoint_frontier;
    }

    const std::uint32_t tail_tokens = chunks * kvtier::kChunkTokens;
    for (std::uint32_t c = 0; c < chunks; ++c) {
        kvtier::ObjectRef ref;
        if (draft_pages) {
            const std::size_t next = static_cast<std::size_t>(c + 1) * kvtier::kChunkTokens;
            if (next >= ledger.size()) { throw std::runtime_error("lane draft chunk is missing its next token"); }
            ref.key = kvkeys::chunk_key(chain[c], ledger[next]);
        } else {
            ref.key = kvkeys::chunk_key(chain[c], std::nullopt);
        }
        ref.kind        = kvtier::Kind::Chunk;
        ref.first_token = c * kvtier::kChunkTokens;
        ref.tokens      = kvtier::kChunkTokens;
        ref.bytes       = built.block_bytes;
        built.objects.push_back(ref);
    }
    {
        kvtier::ObjectRef ref;
        ref.key = kvkeys::boundary_key(chunks ? chain[chunks - 1] : root, ledger.subspan(tail_tokens, frontier - tail_tokens),
                                       kvkeys::BoundaryKind::AppendFrontier, frontier);
        ref.kind        = kvtier::Kind::Boundary;
        ref.first_token = tail_tokens;
        ref.tokens      = frontier - tail_tokens;
        ref.bytes       = boundary_pack.cursor;
        built.objects.push_back(ref);
    }
    if (built.has_checkpoint) {
        const std::uint32_t whole = checkpoint_frontier / kvtier::kChunkTokens;
        // The checkpoint can sit past the last chunk this snapshot stored (a draft head
        // drops the final partial chunk). Hash that prefix on its own; don't index `chain`.
        const kvkeys::Digest checkpoint_chain = whole == 0
            ? root
            : kvkeys::chunk_chain(root, ledger, whole)[whole - 1];
        kvtier::ObjectRef ref;
        ref.key = kvkeys::boundary_key(checkpoint_chain,
                                       ledger.subspan(whole * kvtier::kChunkTokens,
                                                      checkpoint_frontier - whole * kvtier::kChunkTokens),
                                       kvkeys::BoundaryKind::RewriteCheckpoint, checkpoint_frontier);
        ref.kind        = kvtier::Kind::Boundary;
        ref.first_token = whole * kvtier::kChunkTokens;
        ref.tokens      = checkpoint_frontier - ref.first_token;
        ref.bytes       = checkpoint_pack.cursor;
        built.objects.push_back(ref);
    }

    built.staging.resize(built.objects.size());
    for (std::uint32_t c = 0; c < chunks; ++c) { built.staging[c].assign(built.block_bytes, std::byte{0}); }
    built.staging[chunks].assign(boundary_pack.cursor, std::byte{0});
    if (built.has_checkpoint) { built.staging[chunks + 1].assign(checkpoint_pack.cursor, std::byte{0}); }

    bool created = false;
    try {
        for (std::uint32_t c = 0; c < chunks; ++c) {
            std::byte* block = built.staging[c].data();
            copy_pages(text_pool, text_ids, c * kChunkPages, (c + 1) * kChunkPages, c * kChunkPages, kChunkPages,
                       [&](std::size_t plane) { return block + built.text_offset[plane]; }, true, device.stream);
            if (backend_pool) {
                copy_pages(*backend_pool, backend_ids, c * kChunkPages, (c + 1) * kChunkPages, c * kChunkPages,
                           kChunkPages, [&](std::size_t plane) { return block + built.backend_offset[plane]; }, true,
                           device.stream);
            }
        }
        std::byte* boundary = built.staging[chunks].data();
        if (text_pages > tail_first) {
            copy_pages(text_pool, text_ids, tail_first, text_pages, tail_first, text_pages - tail_first,
                       [&](std::size_t plane) { return boundary + built.tail_text[plane].offset; }, true, device.stream);
        }
        if (backend_pool && backend_pages > tail_first) {
            copy_pages(*backend_pool, backend_ids, tail_first, backend_pages, tail_first, backend_pages - tail_first,
                       [&](std::size_t plane) { return boundary + built.tail_backend[plane].offset; }, true,
                       device.stream);
        }
        for (std::size_t i = 0; i < state_now.size(); ++i) {
            CUDA_CHECK(cudaMemcpyAsync(boundary + built.state_pieces[i].offset, state_now[i].data, state_now[i].bytes(),
                                       cudaMemcpyDeviceToHost, device.stream));
        }
        if (!window_now.empty()) {
            std::vector<std::byte*> planes;
            for (const LaneFilePiece& piece : built.window) { planes.push_back(boundary + piece.offset); }
            text_pool.download_window_pages_to(window_now, planes, device.stream);
        }
        if (built.has_checkpoint) {
            std::byte* saved = built.staging[chunks + 1].data();
            for (std::size_t i = 0; i < state_saved.size(); ++i) {
                CUDA_CHECK(cudaMemcpyAsync(saved + built.checkpoint_state[i].offset, state_saved[i].data,
                                           state_saved[i].bytes(), cudaMemcpyDeviceToHost, device.stream));
            }
            if (!checkpoint_window_now.empty()) {
                std::vector<std::byte*> planes;
                for (const LaneFilePiece& piece : built.checkpoint_window) { planes.push_back(saved + piece.offset); }
                text_pool.download_window_pages_to(checkpoint_window_now, planes, device.stream);
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
        built.bytes = 0;
        for (const auto& object : built.objects) { built.bytes += object.bytes; }
        FileKvStore::remove_tree(directory);
        built.directory = directory;
        built.store     = std::make_shared<FileKvStore>(directory);
        created         = true;
        write_manifest(built, ledger);
        const auto spans = spans_of(built.staging);
        built.ticket     = built.store->put(built.objects, spans);
        built.ticket_open = true;
        built.phase       = LaneFileSpillState::Phase::Capturing;
        slot              = std::move(built);
    } catch (...) {
        (void)cudaGetLastError();
        built.store.reset();
        if (created) { FileKvStore::remove_tree(directory); }
        throw;
    }
}

LaneFilePoll ProgramImplCore::poll_lane_file_capture(std::uint32_t lane) {
    auto& slot = lane_spill(lane);
    if (slot.phase == LaneFileSpillState::Phase::Frozen || slot.phase == LaneFileSpillState::Phase::Sealed) {
        return LaneFilePoll::Done;
    }
    if (slot.phase != LaneFileSpillState::Phase::Capturing || !slot.store || !slot.ticket_open) {
        return LaneFilePoll::Failed;
    }
    const int status = slot.store->poll(slot.ticket);
    if (status == SINFER_KVTIER_PENDING) { return LaneFilePoll::Pending; }
    slot.ticket_open = false;
    slot.staging.clear();
    slot.staging.shrink_to_fit();
    if (status != SINFER_KVTIER_DONE) {
        const std::string directory = slot.directory;
        slot = {};
        FileKvStore::remove_tree(directory);
        return LaneFilePoll::Failed;
    }
    // Sealed: the file is durable and the GPU pages are still held. commit releases them,
    // so a multi-stage snapshot can fail without freeing only some of the stages.
    slot.phase = LaneFileSpillState::Phase::Sealed;
    return LaneFilePoll::Done;
}

void ProgramImplCore::commit_lane_file_capture(std::uint32_t lane) {
    auto& slot = lane_spill(lane);
    if (slot.phase == LaneFileSpillState::Phase::Frozen) { return; }
    if (slot.phase != LaneFileSpillState::Phase::Sealed) {
        throw std::runtime_error("lane snapshot is not ready to free GPU pages");
    }
    release_spilled_lane_pages(lane);
    slot.phase = LaneFileSpillState::Phase::Frozen;
}

LaneSpillCapture ProgramImplCore::lane_file_report(std::uint32_t lane) const {
    LaneSpillCapture report;
    if (lane >= lane_file_spills.size()) { return report; }
    const LaneFileSpillState& slot = lane_file_spills[lane];
    report.frontier      = slot.frontier;
    report.chunks        = slot.chunks;
    report.text_pages    = slot.text_pages;
    report.backend_pages = slot.backend_pages;
    report.bytes         = slot.bytes;
    report.boundary      = std::any_of(slot.objects.begin(), slot.objects.end(), [](const kvtier::ObjectRef& object) {
        return object.kind == kvtier::Kind::Boundary;
    });
    return report;
}

LaneSpillFit ProgramImplCore::lane_files_fit(std::uint32_t lane) {
    LaneSpillFit fit;
    auto& slot = lane_spill(lane);
    if (slot.phase != LaneFileSpillState::Phase::Frozen || !slot.store || slot.text_pages == 0) {
        fit.missing = slot.phase == LaneFileSpillState::Phase::Frozen;
        return fit;
    }
    try {
        check_manifest(slot, std::span<const std::int32_t>(sequences[lane].ledger.data(), sequences[lane].ledger.size()));
    } catch (...) {
        fit.missing = true;
        return fit;
    }
    std::vector<std::uint8_t> present(slot.objects.size(), 0);
    slot.store->contains(slot.objects, present);
    if (std::any_of(present.begin(), present.end(), [](std::uint8_t bit) { return bit == 0; })) {
        fit.missing = true;
        return fit;
    }
    fit.text_pages      = slot.text_pages;
    fit.backend_pages   = slot.backend_pages;
    fit.free_text_pages = decoder->text_kv.pool().free_pages();
    if (slot.backend_pages != 0) {
        if (const family::PagedKVCache* backend = backend_kv_cache()) {
            fit.free_backend_pages = backend->pool().free_pages();
        }
    }
    fit.fits = fit.text_pages <= fit.free_text_pages &&
               (slot.backend_pages == 0 || (fit.backend_pages <= fit.free_backend_pages && backend_kv_cache() != nullptr));
    return fit;
}

void ProgramImplCore::begin_lane_file_restore(std::uint32_t lane) {
    auto& slot = lane_spill(lane);
    if (slot.phase != LaneFileSpillState::Phase::Frozen || !slot.store) {
        throw std::runtime_error("lane is not frozen");
    }
    SequenceState& sequence = sequences[lane];
    check_manifest(slot, std::span<const std::int32_t>(sequence.ledger.data(), sequence.ledger.size()));
    if (sequence.kv) { throw std::runtime_error("frozen lane still holds GPU pages"); }
    try {
        reserve_sequence_kv(sequence, slot.text_pages, slot.backend_pages);
        if (!slot.window_logical.empty() || !slot.checkpoint_window_logical.empty()) {
            std::vector<std::uint32_t> logical = slot.window_logical;
            const bool checkpoint_window = slot.has_checkpoint && !slot.checkpoint_window_logical.empty();
            if (checkpoint_window) {
                logical.insert(logical.end(), slot.checkpoint_window_logical.begin(), slot.checkpoint_window_logical.end());
                std::sort(logical.begin(), logical.end());
                logical.erase(std::unique(logical.begin(), logical.end()), logical.end());
            }
            const auto physical = sequence.kv->text.window_map_restored(logical, device.stream);
            const auto lookup   = [&](const std::vector<std::uint32_t>& wanted) {
                std::vector<std::int32_t> out;
                for (const std::uint32_t page : wanted) {
                    const auto at = std::lower_bound(logical.begin(), logical.end(), page) - logical.begin();
                    out.push_back(physical[static_cast<std::size_t>(at)]);
                }
                return out;
            };
            if (!slot.window_logical.empty()) { slot.window_physical = lookup(slot.window_logical); }
            if (checkpoint_window) { slot.checkpoint_window_physical = lookup(slot.checkpoint_window_logical); }
        }
        const std::uint32_t backend_tokens = speculative_backend == SpeculativeBackend::Mtp
            ? (slot.frontier > 0 ? slot.frontier - 1 : 0)
            : speculative_backend == SpeculativeBackend::DFlash ? slot.frontier : 0;
        materialize_sequence_kv(sequence, slot.frontier, backend_tokens);
        const auto text_ids = sequence.kv->text.page_ids();
        if (text_ids.size() < slot.text_pages) { throw std::runtime_error("snapshot does not fit in free GPU pages"); }
        slot.staging.resize(slot.objects.size());
        for (std::size_t i = 0; i < slot.objects.size(); ++i) { slot.staging[i].resize(slot.objects[i].bytes); }
        const auto spans = spans_of(slot.staging);
        slot.ticket      = slot.store->get(slot.objects, spans);
        slot.ticket_open = true;
        slot.phase       = LaneFileSpillState::Phase::Restoring;
    } catch (const std::bad_alloc&) {
        sequence.kv.reset();
        slot.staging.clear();
        slot.window_physical.clear();
        slot.checkpoint_window_physical.clear();
        slot.phase       = LaneFileSpillState::Phase::Frozen;
        slot.ticket_open = false;
        throw std::runtime_error("snapshot does not fit in free GPU pages");
    } catch (...) {
        sequence.kv.reset();
        slot.staging.clear();
        slot.window_physical.clear();
        slot.checkpoint_window_physical.clear();
        slot.phase       = LaneFileSpillState::Phase::Frozen;
        slot.ticket_open = false;
        throw;
    }
}

LaneFilePoll ProgramImplCore::poll_lane_file_restore(std::uint32_t lane) {
    using host_tier_detail::copy_pages;
    using host_tier_detail::kChunkPages;
    auto& slot = lane_spill(lane);
    if (slot.phase != LaneFileSpillState::Phase::Restoring || !slot.store || !slot.ticket_open) {
        return LaneFilePoll::Failed;
    }
    const int status = slot.store->poll(slot.ticket);
    if (status == SINFER_KVTIER_PENDING) { return LaneFilePoll::Pending; }
    slot.ticket_open = false;
    if (status != SINFER_KVTIER_DONE) {
        sequences[lane].kv.reset();
        slot.staging.clear();
        slot.window_physical.clear();
        slot.checkpoint_window_physical.clear();
        slot.phase = LaneFileSpillState::Phase::Frozen;
        return LaneFilePoll::Failed;
    }
    try {
        SequenceState& sequence         = sequences[lane];
        const auto text_ids             = sequence.kv->text.page_ids();
        const auto backend_ids          = sequence.kv->backend ? sequence.kv->backend->page_ids()
                                                               : std::span<const std::int32_t>{};
        const auto& text_pool           = decoder->text_kv.pool();
        const PagedKVPool* backend_pool = sequence.kv->backend ? &backend_kv_cache()->pool() : nullptr;
        const std::uint32_t tail_first  = slot.chunks * kChunkPages;
        const std::uint32_t text_need   = std::min<std::uint32_t>(slot.text_pages, static_cast<std::uint32_t>(text_ids.size()));
        const std::uint32_t backend_need =
            std::min<std::uint32_t>(slot.backend_pages, static_cast<std::uint32_t>(backend_ids.size()));
        for (std::uint32_t c = 0; c < slot.chunks && c * kChunkPages < text_need; ++c) {
            std::byte* block = slot.staging[c].data();
            copy_pages(text_pool, text_ids, c * kChunkPages, std::min(text_need, (c + 1) * kChunkPages), c * kChunkPages,
                       kChunkPages, [&](std::size_t plane) { return block + slot.text_offset[plane]; }, false,
                       device.stream);
            if (backend_pool && c * kChunkPages < backend_need) {
                copy_pages(*backend_pool, backend_ids, c * kChunkPages, std::min(backend_need, (c + 1) * kChunkPages),
                           c * kChunkPages, kChunkPages,
                           [&](std::size_t plane) { return block + slot.backend_offset[plane]; }, false, device.stream);
            }
        }
        std::byte* boundary = slot.staging.at(slot.chunks).data();
        if (text_need > tail_first) {
            copy_pages(text_pool, text_ids, tail_first, text_need, tail_first, slot.text_pages - tail_first,
                       [&](std::size_t plane) { return boundary + slot.tail_text.at(plane).offset; }, false,
                       device.stream);
        }
        if (backend_pool && backend_need > tail_first) {
            copy_pages(*backend_pool, backend_ids, tail_first, backend_need, tail_first, slot.backend_pages - tail_first,
                       [&](std::size_t plane) { return boundary + slot.tail_backend.at(plane).offset; }, false,
                       device.stream);
        }
        if (!slot.window_physical.empty()) {
            std::vector<const std::byte*> planes;
            for (const LaneFilePiece& piece : slot.window) { planes.push_back(boundary + piece.offset); }
            text_pool.upload_window_pages_from(planes, static_cast<std::uint32_t>(slot.window_physical.size()),
                                               slot.window_physical, device.stream);
        }
        const auto state_now = prefix_state_tensors(sequence, false);
        if (state_now.size() != slot.state_pieces.size()) { throw std::logic_error("prefix state layout changed"); }
        for (std::size_t i = 0; i < state_now.size(); ++i) {
            if (!state_now[i].is_contiguous() || state_now[i].bytes() != slot.state_pieces[i].bytes) {
                throw std::logic_error("prefix state geometry changed");
            }
            CUDA_CHECK(cudaMemcpyAsync(state_now[i].data, boundary + slot.state_pieces[i].offset, slot.state_pieces[i].bytes,
                                       cudaMemcpyHostToDevice, device.stream));
        }
        if (slot.has_checkpoint && sequence.rewrite_checkpoint.valid) {
            const auto saved = prefix_state_tensors(sequence, true);
            if (saved.size() == slot.checkpoint_state.size() && slot.staging.size() > slot.chunks + 1) {
                std::byte* checkpoint = slot.staging[slot.chunks + 1].data();
                for (std::size_t i = 0; i < saved.size(); ++i) {
                    if (!saved[i].is_contiguous() || saved[i].bytes() != slot.checkpoint_state[i].bytes) {
                        throw std::logic_error("prefix state geometry changed");
                    }
                    CUDA_CHECK(cudaMemcpyAsync(saved[i].data, checkpoint + slot.checkpoint_state[i].offset,
                                               slot.checkpoint_state[i].bytes, cudaMemcpyHostToDevice, device.stream));
                }
                if (!slot.checkpoint_window_physical.empty()) {
                    std::vector<const std::byte*> planes;
                    for (const LaneFilePiece& piece : slot.checkpoint_window) { planes.push_back(checkpoint + piece.offset); }
                    text_pool.upload_window_pages_from(planes,
                                                       static_cast<std::uint32_t>(slot.checkpoint_window_physical.size()),
                                                       slot.checkpoint_window_physical, device.stream);
                }
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
        // The pages were dropped on freeze and reserved again here. Decode will not
        // run until the new allocation is bound to this lane, and MTP refuses a row
        // whose draft cursor does not match the frontier.
        if (sequence.kv->text.bound_row() < 0) { bind_sequence_kv(sequence); }
        if (speculative_backend == SpeculativeBackend::Mtp) {
            sequence.mtp_kv_valid   = sequence.execution_frontier;
            sequence.mtp_draft_count = 0;
        }
    } catch (...) {
        (void)cudaGetLastError();
        sequences[lane].kv.reset();
        slot.staging.clear();
        slot.window_physical.clear();
        slot.checkpoint_window_physical.clear();
        slot.phase = LaneFileSpillState::Phase::Frozen;
        return LaneFilePoll::Failed;
    }
    slot.staging.clear();
    slot.staging.shrink_to_fit();
    slot.window_physical.clear();
    slot.checkpoint_window_physical.clear();
    slot.store.reset();
    slot.phase = LaneFileSpillState::Phase::Empty;
    return LaneFilePoll::Done;
}

void ProgramImplCore::abort_lane_file_restore(std::uint32_t lane) noexcept {
    if (lane >= lane_file_spills.size()) { return; }
    auto& slot = lane_file_spills[lane];
    if (slot.phase != LaneFileSpillState::Phase::Restoring) { return; }
    try {
        if (slot.store && slot.ticket_open) { wait_ticket(*slot.store, slot.ticket); }
    } catch (...) {}
    slot.ticket_open = false;
    sequences[lane].kv.reset();
    slot.staging.clear();
    slot.window_physical.clear();
    slot.checkpoint_window_physical.clear();
    slot.phase = LaneFileSpillState::Phase::Frozen;
}

void ProgramImplCore::discard_lane_files(std::uint32_t lane) noexcept {
    if (lane >= lane_file_spills.size()) { return; }
    auto& slot = lane_file_spills[lane];
    try {
        if (slot.store && slot.ticket_open) { wait_ticket(*slot.store, slot.ticket); }
    } catch (...) {}
    const std::string directory = slot.directory;
    slot = {};
    FileKvStore::remove_tree(directory);
}

std::string ProgramImplCore::lane_file_directory(std::uint32_t lane) const {
    if (lane >= lane_file_spills.size()) { return {}; }
    return lane_file_spills[lane].directory;
}

bool ProgramImplCore::lane_file_capturing(std::uint32_t lane) const noexcept {
    return lane < lane_file_spills.size() && lane_file_spills[lane].phase == LaneFileSpillState::Phase::Capturing;
}

bool ProgramImplCore::lane_file_restoring(std::uint32_t lane) const noexcept {
    return lane < lane_file_spills.size() && lane_file_spills[lane].phase == LaneFileSpillState::Phase::Restoring;
}

void ProgramImplCore::revert_lane_file_restore(std::uint32_t lane) noexcept {
    if (lane >= lane_file_spills.size()) { return; }
    auto& slot = lane_file_spills[lane];
    if (slot.phase == LaneFileSpillState::Phase::Restoring) {
        abort_lane_file_restore(lane);
        return;
    }
    if (slot.directory.empty()) { return; }
    sequences[lane].kv.reset();
    slot.staging.clear();
    slot.window_physical.clear();
    slot.checkpoint_window_physical.clear();
    slot.phase = LaneFileSpillState::Phase::Frozen;
}

} // namespace sinfer::family::detail::SINFER_FAMILY_RUNTIME_NS
