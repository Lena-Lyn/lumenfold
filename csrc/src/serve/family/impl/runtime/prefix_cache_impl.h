// Completed-prefix storage for the model-owned radix index. GPU execution slots remain
// fixed; snapshots use bounded host memory and restore into the admitted slot's pages.
#include "family/impl/runtime/target_support.h"
#include "family/impl/runtime/program.h"

namespace sinfer::family::detail::SINFER_FAMILY_RUNTIME_NS {

// ---- Window-bounded KV pages (window-bounded KV design)

bool ProgramImplCore::window_paging() const noexcept { return decoder->text_kv.pool().has_window_class(); }

std::vector<std::uint32_t> ProgramImplCore::window_pins(const SequenceState& sequence) const {
    std::vector<std::uint32_t> pins;
    if (sequence.rewrite_checkpoint.valid && sequence.rewrite_checkpoint.frontier != 0) {
        pins.push_back(sequence.rewrite_checkpoint.frontier);
    }
    if (sequence.lane < requests.size()) {
        const auto& prefill = requests[sequence.lane].prefill;
        if (prefill && prefill->rewrite_checkpoint_capture && prefill->rewrite_checkpoint_capture->frontier != 0) {
            pins.push_back(prefill->rewrite_checkpoint_capture->frontier);
        }
    }
    return pins;
}

void ProgramImplCore::prepare_window_kv(SequenceState& sequence, std::uint32_t main_tokens) {
    if (!window_paging() || !sequence.kv) { return; }
    // The forward's first query is the committed KV length. A lane not running a request yet
    // (admission maps the whole prompt for the full-context planes; restores map their prefix)
    // maps no window page ahead: each chunk maps its own when it runs, so admitting many long
    // prompts at once does not take a chunk's window pages for each.
    const std::uint32_t first = std::min(sequence.text_kv_valid, main_tokens);
    const bool running = requests[sequence.lane].lifecycle != Lifecycle::Empty;
    sequence.kv->text.window_prepare(first, running ? main_tokens : first, window_pins(sequence), device.stream);
}

void ProgramImplCore::settle_window_kv(SequenceState& sequence) {
    if (!window_paging() || !sequence.kv) { return; }
    sequence.kv->text.window_settle(sequence.text_kv_valid, window_pins(sequence), device.stream);
}

bool ProgramImplCore::window_reusable(const SequenceState& sequence, std::uint32_t base,
                                      bool archived) const noexcept {
    if (!window_paging() || base == 0) { return true; }
    if (!archived && sequence.kv) { return sequence.kv->text.window_covers(base); }
    // A saved state carries the window behind its frontier (one token of margin: the frontier and
    // the token before it) and behind its rewrite checkpoint when it kept one.
    const std::uint32_t frontier = sequence.text_kv_valid;
    if (base <= frontier && base + 1U >= frontier) { return true; }
    const auto& checkpoint = sequence.rewrite_checkpoint;
    return checkpoint.valid && base <= checkpoint.frontier && base + 1U >= checkpoint.frontier;
}

void ProgramImplCore::compact_window_kv() noexcept {
    PagedKVPool& pool = decoder->text_kv.pool();
    if (!pool.window_elastic()) { return; }
    try {
        // A pipeline may call this for every stage from one thread: the copies go to this stage's device.
        const ScopedDevice selected(device.device);
        // A host-tier copy reads a lane's window pages on the copy stream until its event: those
        // lanes' pages stay where they are this time (fence_lane_copies would stall compute).
        std::vector<const PagedKVAllocation*> pinned;
        for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
            const bool copying = host_tier_state && lane < host_tier_state->lane_copy.size() &&
                                 host_tier_state->lane_copy[lane] != nullptr;
            if (copying && sequences[lane].kv) { pinned.push_back(&sequences[lane].kv->text); }
        }
        (void)pool.compact_window_class(pinned, device.stream);
    } catch (...) {
        // Opportunistic: a failed move leaves the page where it was (the pool undoes its take).
    }
}

std::vector<Tensor> ProgramImplCore::prefix_state_tensors(const SequenceState& sequence,
                                                         bool checkpoint, bool draft,
                                                         bool with_hidden) const {
    const auto slot = checkpoint
        ? LinearStateSlots::rewrite_checkpoint_state_slot(sequence.lane, max_concurrency)
        : LinearStateSlots::current_state_slot(sequence.lane, max_concurrency);
    std::vector<Tensor> tensors;
    const int first = pipeline_stage() ? stage.first : 0;
    const int last = pipeline_stage() ? stage.last : cfg.layers;
    std::uint32_t linear = 0;
    for (int layer = 0; layer < cfg.layers; ++layer) {
        if (cfg.layer_attends(layer)) { continue; }
        if (layer >= first && layer < last) {
            tensors.push_back(decoder->linear_attention.conv_slot(linear, slot));
            if (decoder->linear_attention.spec.has_recurrent()) {
                tensors.push_back(decoder->linear_attention.recurrent_slot(linear, slot));
            }
        }
        ++linear;
    }
    if (linear == 0 && decoder->linear_attention.layer_count() != 0) {
        // Every served layer attends and still keeps a short-conv state of its own (Inkling: one
        // per visit in the linear-attention pool, target design notes, section 2): the state
        // layers are the served layers. No other target gets here: a hybrid stack has layers that
        // do not attend, a pure attention stack has no state layers.
        if (decoder->linear_attention.layer_count() != static_cast<std::uint32_t>(cfg.layers)) {
            throw std::logic_error("per-layer conv state does not match the served layers");
        }
        for (int layer = first; layer < last; ++layer) {
            tensors.push_back(decoder->linear_attention.conv_slot(static_cast<std::uint32_t>(layer), slot));
            if (decoder->linear_attention.spec.has_recurrent()) {
                tensors.push_back(decoder->linear_attention.recurrent_slot(static_cast<std::uint32_t>(layer), slot));
            }
        }
    }
    if (!decoder->ple.empty() && model.geometry.ple_layer >= first && model.geometry.ple_layer < last) {
        tensors.push_back(decoder->ple.history_slot(slot));
        tensors.push_back(decoder->ple.conv_slot(slot));
    }
    if (const std::uint32_t qsa_layers = decoder->text_kv.qsa_tail_layers();
        qsa_layers > 0 && (!checkpoint || decoder->has_checkpoint(sequence.lane))) {
        for (std::uint32_t layer = 0; layer < qsa_layers; ++layer) {
            tensors.push_back(checkpoint
                                  ? decoder->checkpoint_indexer_tail(sequence.lane, layer)
                                  : decoder->text_kv.indexer_tail_slot(
                                        layer, static_cast<std::int32_t>(sequence.lane)));
        }
    }
    const Tensor hidden = checkpoint ? sequence.rewrite_checkpoint_hidden : sequence.tail_hidden;
    if (hidden.data && with_hidden) { tensors.push_back(hidden); }
    if (dflash && draft) {
        auto& local = checkpoint ? decoder->checkpoint_dflash(sequence.lane) : dflash->local;
        for (std::uint32_t layer = 0; layer < local.layer_count(); ++layer) {
            const auto view = local.layer_view(layer);
            const auto lane = checkpoint ? 0 : static_cast<std::int32_t>(sequence.lane);
            tensors.push_back(view.k.slice(3, lane, 1));
            tensors.push_back(view.v.slice(3, lane, 1));
        }
        if (!checkpoint) {
            tensors.push_back(dflash->pending_features.slice(2, sequence.lane, 1));
        }
    }
    return tensors;
}

namespace {
std::size_t tensor_image_bytes(std::span<const Tensor> tensors) {
    std::size_t bytes = 0;
    for (const auto& t : tensors) { bytes += t.bytes(); }
    return bytes;
}

void upload_prefix_state(std::span<const std::span<std::byte>> image,
                         std::span<const Tensor> tensors, cudaStream_t stream) {
    if (image.size() != tensors.size()) { throw std::logic_error("prefix state layout changed"); }
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        if (!tensors[i].is_contiguous() || image[i].size() != tensors[i].bytes()) {
            throw std::logic_error("prefix state geometry changed");
        }
    }
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        CUDA_CHECK(cudaMemcpyAsync(tensors[i].data, image[i].data(), image[i].size(),
                                   cudaMemcpyHostToDevice, stream));
    }
}
} // namespace

void ProgramImplCore::archive_sequence(const SequenceState& sequence) {
    archive_sequence_impl(sequence, false, nullptr);
}

void ProgramImplCore::archive_sequence_impl(const SequenceState& sequence, bool control_force,
                                            std::shared_ptr<ArchivedSequence>* created_out) {
    if (created_out != nullptr) { created_out->reset(); }
    if (sequence.target_only || (!control_force && (!sequence.retained || !sequence.cacheable)) ||
        !sequence.kv || sequence.ledger.empty()) {
        return;
    }
    // Computed under adapter bytes its slot no longer holds: nothing may reuse it.
    if (!adapter_kv_current(sequence.prefix_identity)) { return; }
    if (host_tier) {
        poll_host_copies();
        drain_host_losses();
        // The host tier may hold it already (a background copy of the finished turn).
        if (!lane_has_current_snapshot(sequence.lane)) {
            const int reason = control_force ? HostTier::kCopyControlHost : 2;
            if (!snapshot_lane(sequence.lane, reason, /*skip_disk=*/control_force,
                               /*control_force=*/control_force)) {
                return;
            }
        }
        if (created_out != nullptr && host_tier_state &&
            sequence.lane < host_tier_state->lane_snapshot.size()) {
            *created_out = std::const_pointer_cast<ArchivedSequence>(
                host_tier_state->lane_snapshot[sequence.lane].lock());
        }
        return;
    }
    try {
        std::vector<std::uint32_t> boundaries;
        const auto append = reusable_append_frontier(sequence);
        // Window-bounded KV: only frontiers whose window the lane still holds are offered.
        if (append && window_reusable(sequence, append, false)) { boundaries.push_back(append); }
        const bool checkpoint = sequence.rewrite_checkpoint.valid && decoder->has_checkpoint(sequence.lane) &&
                                window_reusable(sequence, sequence.rewrite_checkpoint.frontier, false);
        if (checkpoint && sequence.rewrite_checkpoint.frontier) {
            boundaries.push_back(sequence.rewrite_checkpoint.frontier);
        }
        if (boundaries.empty()) { return; }
        const std::uint32_t archive_lane = sequence.lane;
        settle_deferred_folds(std::span<const std::uint32_t>(&archive_lane, 1));
        const auto current = prefix_state_tensors(sequence, false);
        const auto saved = checkpoint ? prefix_state_tensors(sequence, true) : std::vector<Tensor>{};
        std::size_t bytes = tensor_image_bytes(current) + tensor_image_bytes(saved) + sizeof(ArchivedSequence);
        bytes += sequence.kv->text.mapped_page_count() * decoder->text_kv.pool().occupancy().page_bytes;
        if (sequence.kv->backend) {
            bytes += sequence.kv->backend->mapped_page_count() * backend_kv_cache()->pool().occupancy().page_bytes;
        }
        const auto window_slots = sequence.kv->text.window_slots();
        bytes += window_slots.size() * decoder->text_kv.pool().window_occupancy().page_bytes;
        // Ledger, three position axes, token types, radix keys at both boundaries, and scores.
        bytes += sequence.ledger.size() * (9 * sizeof(TokenId) + 1);
        bytes += sequence.cached_scores.size() * sizeof(TokenScore);
        for (const auto& score : sequence.cached_scores) { bytes += score.top.size() * sizeof(TokenLogprob); }

        // One block holds the whole image: every state tensor and KV plane at an aligned offset.
        const auto& text_pool = decoder->text_kv.pool();
        const auto text_ids = sequence.kv->text.page_ids();
        const PagedKVPool* backend_pool = sequence.kv->backend ? &backend_kv_cache()->pool() : nullptr;
        const auto backend_ids = sequence.kv->backend ? sequence.kv->backend->page_ids()
                                                      : std::span<const std::int32_t>{};
        std::size_t payload = 0;
        for (const auto& tensor : current) { payload += family::detail::archive_aligned(tensor.bytes()); }
        for (const auto& tensor : saved) { payload += family::detail::archive_aligned(tensor.bytes()); }
        for (std::size_t plane = 0; plane < text_pool.full_plane_count(); ++plane) {
            payload += family::detail::archive_aligned(text_pool.image_plane_bytes(plane, text_ids.size()));
        }
        for (std::size_t plane = 0; plane < text_pool.window_plane_count(); ++plane) {
            payload += family::detail::archive_aligned(text_pool.window_image_plane_bytes(plane, window_slots.size()));
        }
        for (std::size_t plane = 0; backend_pool && plane < backend_pool->plane_count(); ++plane) {
            payload += family::detail::archive_aligned(backend_pool->image_plane_bytes(plane, backend_ids.size()));
        }
        auto step_started = std::chrono::steady_clock::now();
        if (!archived_prefixes.reserve(bytes)) {
            ++host_refused;
            return;
        }
        admit_trace_step("archive: make room", sequence.lane, step_started);

        // Evicting above may have returned the range this image fits in.
        step_started = std::chrono::steady_clock::now();
        if (!archive_arena && !archive_arena_refused) {
            archive_arena = family::detail::PinnedArchiveArena::create(kArchivedPrefixBytes + (16ULL << 20));
            archive_arena_refused = !archive_arena;
        }
        admit_trace_step("archive: create page-locked arena", sequence.lane, step_started);
        step_started = std::chrono::steady_clock::now();
        std::optional<family::detail::ArchiveBlock> pinned;
        if (archive_arena) { pinned = archive_arena->allocate(payload); }
        // The budget can have room while no single free range does: images differ in size, and
        // the one evicted to make room may be smaller than this one. Evict further, oldest
        // first, until a range fits. A heap image costs far more than the prefixes dropped:
        // pageable copies of a Qwen3.8-27B lane's ~180 MB took 1.4 s on a DGX Spark, with every
        // decoding lane waiting.
        while (archive_arena && !pinned && archived_prefixes.evict_oldest()) {
            pinned = archive_arena->allocate(payload);
        }
        auto image = std::make_shared<ArchivedSequence>();
        image->storage = pinned ? std::move(*pinned) : family::detail::heap_archive_block(payload);
        if (!image->storage.pinned) {
            static std::atomic<std::uint64_t> heap_fallbacks{0};
            const std::uint64_t count = heap_fallbacks.fetch_add(1, std::memory_order_relaxed) + 1;
            if (admit_trace_enabled() || count <= 4 || (count & (count - 1)) == 0) {
                std::fprintf(stderr,
                             "archive: lane %u image (%zu bytes) fell back to pageable heap (#%llu)\n",
                             sequence.lane, payload, static_cast<unsigned long long>(count));
            }
        }
        admit_trace_step("archive: allocate image", sequence.lane, step_started);
        step_started = std::chrono::steady_clock::now();
        image->state.copy_metadata(sequence);
        if (control_force && image->state.ledger.size() > image->state.execution_frontier) {
            image->state.ledger.resize(image->state.execution_frontier);
            image->state.ledger_frontier = image->state.execution_frontier;
        }
        if (!checkpoint) { image->state.rewrite_checkpoint = {}; }
        std::byte* cursor = image->storage.data;
        const auto take = [&](std::size_t size) {
            std::byte* at = cursor;
            cursor += family::detail::archive_aligned(size);
            return std::span<std::byte>(at, size);
        };
        const auto download = [&](std::span<const Tensor> tensors, std::vector<std::span<std::byte>>& out) {
            out.reserve(tensors.size());
            for (const auto& tensor : tensors) {
                if (!tensor.is_contiguous()) { throw std::logic_error("noncontiguous prefix state"); }
                out.push_back(take(tensor.bytes()));
                CUDA_CHECK(cudaMemcpyAsync(out.back().data(), tensor.data, tensor.bytes(),
                                           cudaMemcpyDeviceToHost, device.stream));
            }
        };
        download(current, image->current);
        if (checkpoint) { download(saved, image->checkpoint); }
        image->text_pages = static_cast<std::uint32_t>(text_ids.size());
        for (std::size_t plane = 0; plane < text_pool.full_plane_count(); ++plane) {
            image->text.push_back(take(text_pool.image_plane_bytes(plane, text_ids.size())).data());
        }
        text_pool.download_pages_to(text_ids, image->text, device.stream);
        if (!window_slots.empty()) {
            std::vector<std::int32_t> physical;
            for (const KvWindowSlot& slot : window_slots) {
                image->window_logical.push_back(slot.logical);
                physical.push_back(slot.physical);
            }
            for (std::size_t plane = 0; plane < text_pool.window_plane_count(); ++plane) {
                image->window.push_back(take(text_pool.window_image_plane_bytes(plane, physical.size())).data());
            }
            text_pool.download_window_pages_to(physical, image->window, device.stream);
        }
        if (backend_pool) {
            image->backend_pages = static_cast<std::uint32_t>(backend_ids.size());
            for (std::size_t plane = 0; plane < backend_pool->plane_count(); ++plane) {
                image->backend.push_back(take(backend_pool->image_plane_bytes(plane, backend_ids.size())).data());
            }
            backend_pool->download_pages_to(backend_ids, image->backend, device.stream);
        }
        // A page-locked image needs no wait: the stream orders its copies before the lane's next
        // round overwrites the state, and before any restore reads them. A heap image has been
        // copied by now; the fence makes sure of it before the block can be freed. Explicit control
        // park always waits so VRAM can be reclaimed immediately on the CPU side.
        if (!image->storage.pinned || control_force) {
            CUDA_CHECK(cudaStreamSynchronize(device.stream));
        }
        admit_trace_step("archive: copy image", sequence.lane, step_started);
        step_started = std::chrono::steady_clock::now();
        if (archived_prefixes.insert(image->state.ledger, boundaries, image, bytes)) {
            ++host_archived;
            record_control_archive(image, control_force);
            if (created_out != nullptr) { *created_out = image; }
        } else {
            ++host_refused;
        }
        admit_trace_step("archive: index image", sequence.lane, step_started);
    } catch (const std::bad_alloc&) {
        // Retention is opportunistic. An unavailable host allocation must not
        // take down a healthy engine; the next request can prefill normally.
    }
}

void ProgramImplCore::restore_archived_sequence(SequenceState& sequence, const RequestPlanImpl& plan) {
    if (plan.archived->tier) {
        restore_host_snapshot(sequence, plan);
        return;
    }
    const auto& image = *plan.archived;
    clear_lane(sequence, requests[sequence.lane]);
    ensure_lane_state(sequence.lane);
    sequence.copy_metadata(image.state);
    reserve_sequence_kv(sequence, plan.text_kv_page_entitlement, plan.backend_kv_page_entitlement);
    const auto planes = [](const std::vector<std::byte*>& views) {
        return std::vector<const std::byte*>(views.begin(), views.end());
    };
    if (!image.window_logical.empty()) {
        // The window pages first: materializing checks that the reuse point's window is there.
        const auto physical = sequence.kv->text.window_map_restored(image.window_logical, device.stream);
        decoder->text_kv.pool().upload_window_pages_from(planes(image.window),
            static_cast<std::uint32_t>(image.window_logical.size()), physical, device.stream);
    }
    const auto backend_tokens = speculative_backend == SpeculativeBackend::Mtp
        ? plan.reuse_base - 1 : speculative_backend == SpeculativeBackend::DFlash ? plan.reuse_base : 0;
    materialize_sequence_kv(sequence, plan.reuse_base, backend_tokens);
    decoder->text_kv.pool().upload_pages_from(planes(image.text), image.text_pages,
                                             sequence.kv->text.page_ids(), device.stream);
    if (sequence.kv->backend) {
        backend_kv_cache()->pool().upload_pages_from(planes(image.backend), image.backend_pages,
                                                    sequence.kv->backend->page_ids(), device.stream);
    }
    upload_prefix_state(image.current, prefix_state_tensors(sequence, false), device.stream);
    if (sequence.rewrite_checkpoint.valid) {
        if (acquire_rewrite_checkpoint(sequence)) {
            upload_prefix_state(image.checkpoint, prefix_state_tensors(sequence, true), device.stream);
        } else {
            sequence.rewrite_checkpoint = {};
            if (is_rewrite_checkpoint_restore(plan.reuse)) {
                throw std::logic_error("admitted prefix checkpoint lost its state slot");
            }
        }
    }
    device.synchronize();
    ++checkpoint_revisions[sequence.lane];
}


void ProgramImplCore::prune_gpu_prefixes() {
    // All mutation and destruction happens on the engine worker, between rounds.
    for (auto it = gpu_prefixes.begin(); it != gpu_prefixes.end();) {
        if (it->second->key.expired()) it = gpu_prefixes.erase(it);
        else ++it;
    }
}

void ProgramImplCore::capture_gpu_prefix(SequenceState& sequence,
                                        const std::shared_ptr<const GpuPrefixKey>& key,
                                        const std::shared_ptr<GpuPrefixStorage>& storage) {
    if (!key || !sequence.kv || !sequence.tail_hidden_valid) {
        throw std::logic_error("GPU prefix capture has no completed frontier");
    }
    if (window_paging()) {
        // Refused at planning (request_plan_impl.h): an image count up to 1,025 cannot hold
        // window pages from a class of fixed size.
        throw std::logic_error("GPU prefix images are not supported with window-bounded KV");
    }
    if (gpu_prefixes.contains(key.get())) { throw std::invalid_argument("GPU prefix key was already captured"); }
    auto image = std::make_shared<GpuPrefix>();
    image->key = key;
    image->state.copy_metadata(sequence);
    image->state.rewrite_checkpoint = {};
    const std::uint32_t capture_lane = sequence.lane;
    settle_deferred_folds(std::span<const std::uint32_t>(&capture_lane, 1));
    const auto tensors = prefix_state_tensors(sequence, false, false);
    if (!storage) throw std::logic_error("unreserved GPU prefix state");
    const auto slot = storage->try_acquire_slot(/*min_free_headroom_bytes=*/0);
    if (!slot) {
        if (!storage->has_free_slot()) throw std::logic_error("unreserved GPU prefix state");
        throw DeviceOutOfMemory("not enough GPU memory for GPU prefix state");
    }
    image->slot = *slot;
    image->storage = storage;
    void* slot_ptr = storage->slot_base(image->slot);
    if (!slot_ptr) throw std::logic_error("GPU prefix slot backing missing");
    DeviceArena frame(DeviceSpan{slot_ptr, storage->stride});
    for (const auto& tensor : tensors) {
        if (!tensor.is_contiguous()) throw std::logic_error("noncontiguous GPU prefix state");
        auto memory = frame.alloc_bytes(tensor.bytes());
        auto copy = tensor;
        copy.data = memory.data;
        image->current.push_back(copy);
        CUDA_CHECK(cudaMemcpyAsync(copy.data, tensor.data, tensor.bytes(), cudaMemcpyDeviceToDevice, device.stream));
    }
    device.synchronize();
    image->pages = std::make_shared<SequenceKVBundle>(std::move(*sequence.kv));
    if (take_injected_fault(InjectedFault::PoisonGpuPrefix)) {
        // Test fault: bf16 0xFFFF is NaN, so every question read on this prefix is non-finite.
        // Only the pages this prefix owns: pages it borrowed from a parent prefix are read by
        // that parent's other forks too.
        const auto& text = image->pages->text;
        const auto pages = text.page_ids().subspan(text.borrowed_pages());
        if (!pages.empty()) { decoder->text_kv.pool().zero_pages(pages, device.stream, 0xFF); }
    }
    sequence.kv.reset();
    sequence.retained = false;
    gpu_prefixes.emplace(key.get(), std::move(image));
}

void ProgramImplCore::restore_gpu_prefix(SequenceState& sequence, const RequestPlanImpl& plan) {
    const auto image = plan.device_prefix;
    clear_lane(sequence, requests[sequence.lane]);
    ensure_lane_state(sequence.lane);
    sequence.copy_metadata(image->state);
    SequenceKVBundle bundle;
    auto owner = std::shared_ptr<const PagedKVAllocation>(image->pages, &image->pages->text);
    bundle.text = decoder->text_kv.pool().fork_prefix(std::move(owner), plan.reuse_base,
                                                     plan.text_kv_page_entitlement, device.stream);
    sequence.kv.emplace(std::move(bundle));
    const auto tensors = prefix_state_tensors(sequence, false, false);
    if (tensors.size() != image->current.size()) throw std::logic_error("GPU prefix state layout changed");
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        if (!tensors[i].is_contiguous() || tensors[i].bytes() != image->current[i].bytes())
            throw std::logic_error("GPU prefix state geometry changed");
        CUDA_CHECK(cudaMemcpyAsync(tensors[i].data, image->current[i].data, tensors[i].bytes(),
                                   cudaMemcpyDeviceToDevice, device.stream));
    }
    ++checkpoint_revisions[sequence.lane];
}

std::shared_ptr<const std::vector<std::uint64_t>>
ProgramImplCore::shared_prefix_hashes(const PreparedPromptData& prompt, std::int32_t lora_slot) const {
    constexpr auto page = static_cast<std::size_t>(kPagedKVPageSize);
    // Whole pages before the prompt's last token: a fork must leave at least one token to
    // prefill, whose hidden the request samples from.
    const std::size_t pages = (prompt.token_ids.size() - 1) / page;
    if (pages == 0) { return nullptr; }
    auto hashes = std::make_shared<std::vector<std::uint64_t>>();
    hashes->reserve(pages);
    // Chained, so a page's hash names the whole prefix through it; seeded by the adapter,
    // whose KV is its own. A collision costs at most a capture: lookups compare the tokens.
    const bool has_media = prompt.has_media();
    const std::size_t total_tokens = prompt.token_ids.size();
    const auto mix_u64 = [](std::uint64_t& state, std::uint64_t value) noexcept {
        state ^= value;
        state *= 0x100000001b3ULL;
    };
    std::uint64_t h = 0xcbf29ce484222325ULL ^ (static_cast<std::uint64_t>(lora_slot + 2) << 32);
    for (std::size_t p = 0; p < pages; ++p) {
        const std::size_t p_begin = p * page;
        const std::size_t p_end   = p_begin + page;
        for (std::size_t i = 0; i < page; ++i) {
            const std::size_t idx = p_begin + i;
            h ^= static_cast<std::uint32_t>(prompt.token_ids[idx]);
            h *= 0x100000001b3ULL;
            if (has_media) {
                mix_u64(h, static_cast<std::uint64_t>(prompt.token_types[idx]));
                mix_u64(h, static_cast<std::uint32_t>(prompt.positions[idx]));
                mix_u64(h, static_cast<std::uint32_t>(prompt.positions[total_tokens + idx]));
                mix_u64(h, static_cast<std::uint32_t>(prompt.positions[2 * total_tokens + idx]));
            }
        }
        if (has_media) {
            for (const auto& item : prompt.vision_items) {
                const bool overlaps = item.token_spans.empty()
                                          ? (p == 0)
                                          : (item.token_spans.back().begin + item.token_spans.back().count > p_begin &&
                                             item.token_spans.front().begin < p_end);
                if (!overlaps) { continue; }
                mix_u64(h, 0x9e3779b185ebca87ULL);
                mix_u64(h, static_cast<std::uint64_t>(item.modality));
                mix_u64(h, static_cast<std::uint32_t>(item.grid.temporal));
                mix_u64(h, static_cast<std::uint32_t>(item.grid.height));
                mix_u64(h, static_cast<std::uint32_t>(item.grid.width));
                mix_u64(h, static_cast<std::uint64_t>(item.patch_begin));
                mix_u64(h, static_cast<std::uint64_t>(item.patch_count));
                for (std::size_t d = 0; d < 4; ++d) {
                    std::uint64_t word = 0;
                    std::memcpy(&word, item.content_digest.data() + d * 8, sizeof(word));
                    mix_u64(h, word);
                }
                for (const auto& sp : item.token_spans) {
                    mix_u64(h, static_cast<std::uint64_t>(sp.begin));
                    mix_u64(h, static_cast<std::uint64_t>(sp.count));
                }
            }
        }
        h ^= h >> 31;
        h *= 0x9e3779b97f4a7c15ULL;
        hashes->push_back(h);
    }
    return hashes;
}

std::shared_ptr<SharedPrefix> ProgramImplCore::find_shared_prefix(const PreparedPromptData& prompt,
    const std::vector<std::uint64_t>& hashes, std::int32_t lora_slot) const {
    std::shared_ptr<SharedPrefix> best;
    const std::uint64_t lora_generation = adapter_kv_generation(lora_slot);
    for (const auto& [hash, entry] : shared_prefixes) {
        const std::size_t pages = entry->tokens / kPagedKVPageSize;
        if (pages == 0 || pages > hashes.size() || hashes[pages - 1] != hash ||
            (best && best->tokens >= entry->tokens) ||
            !family::detail::prefix_matches(prompt, entry->state.ledger, entry->state.prefix_identity,
                                            entry->tokens, lora_slot, lora_generation)) {
            continue;
        }
        best = entry;
    }
    return best;
}

std::uint32_t ProgramImplCore::shared_prefix_min_tokens() const noexcept {
    if (shared_prefix_slots == 0) { return 0U; }
    static const std::uint32_t min_tokens = [] {
        const char* raw = std::getenv("LUMENFOLD_SHARED_PREFIX_MIN_TOKENS");
        return raw ? static_cast<std::uint32_t>(std::strtoul(raw, nullptr, 10)) : 1024U;
    }();
    return std::max<std::uint32_t>(min_tokens, kPagedKVPageSize);
}

void ProgramImplCore::plan_shared_prefix_capture(RequestControl::Prefill& staged,
                                                 const std::vector<std::uint64_t>& hashes) {
    const std::uint32_t threshold = shared_prefix_min_tokens();
    if (threshold == 0) { return; }
    static const bool eager = [] {
        const char* raw = std::getenv("LUMENFOLD_SHARED_PREFIX_EAGER");
        return raw == nullptr || std::strcmp(raw, "0") != 0;
    }();
    static const std::uint32_t eager_min_advance = [] {
        const char* raw = std::getenv("LUMENFOLD_SHARED_PREFIX_MIN_ADVANCE");
        const std::uint32_t v =
            raw ? static_cast<std::uint32_t>(std::strtoul(raw, nullptr, 10)) : 256U;
        return std::max<std::uint32_t>(v, static_cast<std::uint32_t>(kPagedKVPageSize));
    }();
    // The deepest page an earlier request carried too: the prefix they have in common.
    std::size_t seen = 0;
    for (std::size_t k = hashes.size(); k > 0 && seen == 0; --k) {
        if (shared_prefix_seen[0].contains(hashes[k - 1]) || shared_prefix_seen[1].contains(hashes[k - 1])) {
            seen = k;
        }
    }
    const std::size_t seen_limit = std::max<std::size_t>(
        std::size_t{1} << 16,
        static_cast<std::size_t>(decoder->text_kv.pool().capacity_pages()) * 4U);
    if (shared_prefix_seen[0].size() + hashes.size() > seen_limit) {
        shared_prefix_seen[1] = std::move(shared_prefix_seen[0]);
        shared_prefix_seen[0].clear();
    }
    shared_prefix_seen[0].insert(hashes.begin(), hashes.end());

    const auto can_schedule = [&](std::uint32_t tok, std::uint64_t h) noexcept {
        if (tok < threshold || tok <= staged.cursor || tok >= staged.prompt_tokens ||
            !family::detail::vision_boundary_valid(staged.prompt.vision_items, tok) ||
            shared_prefixes.contains(h)) {
            return false;
        }
        const std::uint32_t pages = tok / static_cast<std::uint32_t>(kPagedKVPageSize);
        const std::uint32_t borrowed = staged.shared_restore
            ? (staged.base / static_cast<std::uint32_t>(kPagedKVPageSize))
            : 0U;
        if (pages <= borrowed) { return false; }
        return (pages - borrowed) <= shared_prefix_page_budget;
    };
    const auto enqueue = [&](std::uint32_t tok, std::uint64_t h) {
        if (!staged.shared_capture) {
            staged.shared_capture = tok;
            staged.shared_capture_hash = h;
            return;
        }
        if (*staged.shared_capture == tok) { return; }
        for (const auto& existing : staged.pending_shared_captures) {
            if (existing.first == tok) { return; }
        }
        if (tok < *staged.shared_capture) {
            staged.pending_shared_captures.emplace_back(*staged.shared_capture, staged.shared_capture_hash);
            staged.shared_capture = tok;
            staged.shared_capture_hash = h;
        } else {
            staged.pending_shared_captures.emplace_back(tok, h);
        }
        std::sort(staged.pending_shared_captures.begin(), staged.pending_shared_captures.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
    };

    const std::uint32_t branch_tokens =
        static_cast<std::uint32_t>(seen * static_cast<std::size_t>(kPagedKVPageSize));
    std::uint32_t captured_branch = 0;
    if (seen > 0 && can_schedule(branch_tokens, hashes[seen - 1])) {
        enqueue(branch_tokens, hashes[seen - 1]);
        captured_branch = branch_tokens;
    }
    if (eager && !hashes.empty()) {
        std::uint32_t full_tokens =
            static_cast<std::uint32_t>(hashes.size() * static_cast<std::size_t>(kPagedKVPageSize));
        // If the final page splits a VisionItem, step down to the highest page boundary at or
        // before that item so multimodal prompts still eagerly capture prior images & turns.
        for (bool adjusted = true; adjusted && full_tokens >= kPagedKVPageSize;) {
            adjusted = false;
            for (const auto& item : staged.prompt.vision_items) {
                if (item.token_spans.empty()) {
                    full_tokens = 0;
                    break;
                }
                const std::size_t ibegin = item.token_spans.front().begin;
                const std::size_t iend   = item.token_spans.back().begin + item.token_spans.back().count;
                if (ibegin < full_tokens && iend > full_tokens) {
                    full_tokens = static_cast<std::uint32_t>((ibegin / kPagedKVPageSize) * kPagedKVPageSize);
                    adjusted = true;
                    break;
                }
            }
        }
        if (full_tokens >= kPagedKVPageSize) {
            const std::size_t page_idx = full_tokens / kPagedKVPageSize;
            const std::uint32_t base_frontier = std::max(staged.cursor, captured_branch);
            if ((base_frontier == 0 ||
                 (full_tokens > base_frontier && full_tokens - base_frontier >= eager_min_advance)) &&
                can_schedule(full_tokens, hashes[page_idx - 1])) {
                enqueue(full_tokens, hashes[page_idx - 1]);
            }
        }
    }
}

std::optional<family::InFlightPrefillPrefix>
ProgramImplCore::prefill_prefix_state(std::uint32_t lane) const noexcept {
    if (shared_prefix_slots == 0 || lane >= max_concurrency) { return std::nullopt; }
    const RequestControl& request = requests[lane];
    if (request.lifecycle != Lifecycle::Prefilling || !request.prefill || request.target_only) {
        return std::nullopt;
    }
    const RequestControl::Prefill& staged = *request.prefill;
    if (!staged.page_hashes || staged.page_hashes->empty()) {
        return std::nullopt;
    }
    const SequenceState& sequence = sequences[lane];
    if (!adapter_kv_current(sequence.prefix_identity)) {
        return std::nullopt;
    }
    return family::InFlightPrefillPrefix{
        .cursor          = staged.cursor,
        .prompt_tokens   = staged.prompt_tokens,
        .shared_capture  = staged.shared_capture.value_or(0U),
        .min_tokens      = shared_prefix_min_tokens(),
        .page_tokens     = static_cast<std::uint32_t>(kPagedKVPageSize),
        .lora_slot       = sequence.prefix_identity.lora_slot(),
        .lora_generation = sequence.prefix_identity.lora_generation(),
        .tokens          = std::span<const TokenId>(staged.prompt.token_ids),
        .page_hashes     = std::span<const std::uint64_t>(*staged.page_hashes),
    };
}

bool ProgramImplCore::promote_shared_prefix_capture(std::uint32_t lane, std::uint32_t boundary_tokens,
                                                    std::uint64_t boundary_hash) noexcept {
    const std::uint32_t threshold = shared_prefix_min_tokens();
    if (threshold == 0 || lane >= max_concurrency) { return false; }
    RequestControl& request = requests[lane];
    if (request.lifecycle != Lifecycle::Prefilling || !request.prefill || request.target_only) {
        return false;
    }
    RequestControl::Prefill& staged = *request.prefill;
    if (!staged.page_hashes || !adapter_kv_current(sequences[lane].prefix_identity) ||
        !family::detail::vision_boundary_valid(staged.prompt.vision_items, boundary_tokens)) {
        return false;
    }
    if (boundary_tokens < threshold || (boundary_tokens % static_cast<std::uint32_t>(kPagedKVPageSize)) != 0 ||
        boundary_tokens <= staged.cursor || boundary_tokens >= staged.prompt_tokens ||
        shared_prefixes.contains(boundary_hash)) {
        return false;
    }
    const std::size_t page_idx = boundary_tokens / static_cast<std::uint32_t>(kPagedKVPageSize);
    if (page_idx == 0 || page_idx > staged.page_hashes->size() ||
        (*staged.page_hashes)[page_idx - 1] != boundary_hash) {
        return false;
    }
    try {
        const auto add_pending = [&](std::uint32_t tok, std::uint64_t h) {
            for (const auto& existing : staged.pending_shared_captures) {
                if (existing.first == tok) { return; }
            }
            staged.pending_shared_captures.emplace_back(tok, h);
            std::sort(staged.pending_shared_captures.begin(), staged.pending_shared_captures.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
        };
        if (!staged.shared_capture || *staged.shared_capture <= staged.cursor) {
            staged.shared_capture = boundary_tokens;
            staged.shared_capture_hash = boundary_hash;
            return true;
        }
        if (*staged.shared_capture == boundary_tokens) { return true; }
        if (boundary_tokens < *staged.shared_capture) {
            add_pending(*staged.shared_capture, staged.shared_capture_hash);
            staged.shared_capture = boundary_tokens;
            staged.shared_capture_hash = boundary_hash;
        } else {
            add_pending(boundary_tokens, boundary_hash);
        }
        return true;
    } catch (...) {
        return false;
    }
}

std::vector<std::span<const TokenId>> ProgramImplCore::non_lane_prefix_tokens() {
    std::vector<std::span<const TokenId>> out;
    out.reserve(shared_prefixes.size() + archived_prefixes.size() * 2U + max_concurrency);
    for (const auto& [unused, entry] : shared_prefixes) {
        if (!entry || !entry->state.prefix_identity.text_only() ||
            !adapter_kv_current(entry->state.prefix_identity) ||
            entry->tokens == 0 || entry->state.ledger.size() < entry->tokens) {
            continue;
        }
        out.emplace_back(entry->state.ledger.data(), entry->tokens);
    }
    for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
        const SequenceState& seq = sequences[lane];
        if (!seq.retained || !seq.rewrite_checkpoint.valid || !seq.prefix_identity.text_only() ||
            !adapter_kv_current(seq.prefix_identity)) {
            continue;
        }
        const std::uint32_t ckpt = seq.rewrite_checkpoint.frontier;
        if (ckpt != 0 && ckpt <= seq.ledger.size()) {
            out.emplace_back(seq.ledger.data(), ckpt);
        }
    }
    try {
        (void)archived_prefixes.erase_if([&](const ArchivedSequence& value) {
            if (!value.state.prefix_identity.text_only() ||
                !adapter_kv_current(value.state.prefix_identity)) {
                return false;
            }
            const std::uint32_t append = reusable_append_frontier(value.state);
            if (append != 0 && append <= value.state.ledger.size() &&
                window_reusable(value.state, append, true)) {
                out.emplace_back(value.state.ledger.data(), append);
            }
            if (value.state.rewrite_checkpoint.valid) {
                const std::uint32_t ckpt = value.state.rewrite_checkpoint.frontier;
                if (ckpt != 0 && ckpt <= value.state.ledger.size() && ckpt != append &&
                    window_reusable(value.state, ckpt, true)) {
                    out.emplace_back(value.state.ledger.data(), ckpt);
                }
            }
            return false;
        });
    } catch (...) {}
    return out;
}

std::uint32_t ProgramImplCore::shared_prefix_pages() const noexcept {
    std::unordered_set<const PagedKVAllocation*> counted;
    std::uint32_t pages = 0;
    for (const auto& [unused, item] : shared_prefixes) {
        if (!item) { continue; }
        for (const PagedKVAllocation* cur = item->pages.get(); cur != nullptr; cur = cur->prefix()) {
            if (counted.insert(cur).second) {
                pages += cur->owned_entitlement();
            }
        }
    }
    return pages;
}

void ProgramImplCore::drop_stale_adapter_prefixes() noexcept {
    const std::uint64_t clock = ::sinfer::ops::lora_kv_generation_clock();
    if (clock == adapter_kv_clock_seen) { return; }
    adapter_kv_clock_seen = clock;
    try {
        std::vector<kvtier::Key> evicted_disk_keys;
        // As evict_archived_prefixes does for all of them: a host-tier entry leaves the pool now,
        // not when the last plan holding it lets go.
        (void)archived_prefixes.erase_if([&](const ArchivedSequence& value) {
            if (adapter_kv_current(value.state.prefix_identity)) { return false; }
            if (value.tier) {
                if (host_tier_state && host_tier_state->disk_store &&
                    !value.tier->disk_objects.empty()) {
                    for (const auto& obj : value.tier->disk_objects) {
                        evicted_disk_keys.push_back(obj.key);
                    }
                }
                if (value.tier->pool) {
                    const auto old_entry      = value.tier->entry;
                    value.tier->resident_in_ram = false;
                    value.tier->entry           = 0;
                    value.tier->chunk_objects.clear();
                    value.tier->boundary   = 0;
                    value.tier->checkpoint = 0;
                    if (old_entry != 0) { value.tier->pool->drop_entry(old_entry); }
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
    // Pages a running or retained fork still borrows stay with it until it lets them go.
    for (auto it = shared_prefixes.begin(); it != shared_prefixes.end();) {
        if (adapter_kv_current(it->second->state.prefix_identity)) {
            ++it;
        } else {
            it = shared_prefixes.erase(it);
            ++shared_prefix_revision;
        }
    }
}

bool ProgramImplCore::drop_oldest_shared_prefix() noexcept {
    return drop_oldest_shared_prefix_impl(/*allow_borrowed_pages=*/false);
}

bool ProgramImplCore::drop_oldest_shared_prefix_impl(bool allow_borrowed_pages) noexcept {
    if (shared_prefixes.empty()) { return false; }
    const auto is_slot_reclaimable = [](const std::shared_ptr<SharedPrefix>& entry) noexcept {
        return entry && entry.use_count() == 1 &&
               entry->async_copy_pins.load(std::memory_order_acquire) == 0;
    };
    const auto is_unborrowed = [&](const std::shared_ptr<SharedPrefix>& entry) noexcept {
        if (!is_slot_reclaimable(entry)) { return false; }
        const bool text_idle = !entry->pages || entry->pages.use_count() <= 1;
        const bool back_idle = !entry->backend_pages || entry->backend_pages.use_count() <= 1;
        return text_idle && back_idle;
    };
    auto victim = shared_prefixes.end();
    for (auto it = shared_prefixes.begin(); it != shared_prefixes.end(); ++it) {
        if (!is_unborrowed(it->second)) { continue; }
        if (victim == shared_prefixes.end()) {
            victim = it;
            continue;
        }
        const bool cold        = it->second->hits == 0;
        const bool victim_cold = victim->second->hits == 0;
        if (cold != victim_cold ? cold : it->second->last_use < victim->second->last_use) {
            victim = it;
        }
    }
    if (victim == shared_prefixes.end() && allow_borrowed_pages) {
        // Retire stale intermediate checkpoints while protecting shared roots, frequently hit
        // entries, and high-fan-out prefixes even when all slots are chained.
        auto victim_fanout = std::size_t{0};
        for (auto it = shared_prefixes.begin(); it != shared_prefixes.end(); ++it) {
            if (!is_slot_reclaimable(it->second)) { continue; }
            const std::size_t fanout =
                (it->second->pages ? static_cast<std::size_t>(it->second->pages.use_count()) : 0U) +
                (it->second->backend_pages
                     ? static_cast<std::size_t>(it->second->backend_pages.use_count())
                     : 0U);
            if (victim == shared_prefixes.end()) {
                victim        = it;
                victim_fanout = fanout;
                continue;
            }
            const bool cold        = it->second->hits == 0;
            const bool victim_cold = victim->second->hits == 0;
            const bool better =
                (cold != victim_cold)
                    ? cold
                    : (fanout != victim_fanout
                           ? fanout < victim_fanout
                           : (it->second->hits != victim->second->hits
                                  ? it->second->hits < victim->second->hits
                                  : it->second->last_use < victim->second->last_use));
            if (better) {
                victim        = it;
                victim_fanout = fanout;
            }
        }
    }
    if (victim == shared_prefixes.end()) { return false; }
    shared_prefixes.erase(victim);
    ++shared_prefix_revision;
    return true;
}

void ProgramImplCore::drop_shared_prefixes() noexcept {
    if (shared_prefixes.empty()) { shared_prefix_storage.reset(); return; }
    // Pages a running or retained fork still borrows stay with it until it lets them go.
    shared_prefixes.clear();
    shared_prefix_storage.reset(); // its memory goes back once no plan holds an entry
    ++shared_prefix_revision;
}

void ProgramImplCore::capture_shared_prefix(SequenceState& sequence, RequestControl::Prefill& staged,
                                            const Tensor& boundary_hidden) {
    const std::uint32_t tokens = *staged.shared_capture;
    const std::uint64_t hash = staged.shared_capture_hash;
    staged.shared_capture.reset();
    while (!staged.pending_shared_captures.empty() &&
           staged.pending_shared_captures.front().first <= staged.cursor) {
        staged.pending_shared_captures.erase(staged.pending_shared_captures.begin());
    }
    if (!staged.pending_shared_captures.empty()) {
        staged.shared_capture = staged.pending_shared_captures.front().first;
        staged.shared_capture_hash = staged.pending_shared_captures.front().second;
        staged.pending_shared_captures.erase(staged.pending_shared_captures.begin());
    }
    if (shared_prefix_slots == 0) { return; }
    // A prefill an in-place adapter swap overtook: its KV mixes the old and the new bytes.
    if (!adapter_kv_current(sequence.prefix_identity)) { return; }
    if (!family::detail::vision_boundary_valid(sequence.prefix_identity.vision_items(), tokens)) { return; }
    const auto pages = tokens / static_cast<std::uint32_t>(kPagedKVPageSize);
    const bool mtp = speculative_backend == SpeculativeBackend::Mtp;
    if (!sequence.kv || sequence.kv->backend.has_value() != mtp || sequence.text_kv_valid != tokens ||
        tokens % kPagedKVPageSize != 0 || pages <= sequence.kv->text.borrowed_pages() ||
        pages > sequence.kv->text.mapped_page_count() || shared_prefixes.contains(hash)) {
        return;
    }
    const bool save_hidden =
        boundary_hidden.data != nullptr && boundary_hidden.dtype == DType::BF16 &&
        boundary_hidden.ne[0] == tail_hidden_store.ne[0] && boundary_hidden.ne[1] == 1 &&
        boundary_hidden.is_contiguous();
    // The head's KV through the boundary's last column (its pairing is the capturing prompt's,
    // which a fork replaces), and that column's hidden for the fork's bridge.
    if (mtp && (sequence.mtp_kv_valid < tokens || pages <= sequence.kv->backend->borrowed_pages() ||
                pages > sequence.kv->backend->mapped_page_count() || !save_hidden)) {
        return;
    }
    const std::uint32_t owned = pages - sequence.kv->text.borrowed_pages();
    while (!shared_prefixes.empty() && shared_prefix_pages() + owned > shared_prefix_page_budget) {
        if (!drop_oldest_shared_prefix_impl(/*allow_borrowed_pages=*/false)) { break; }
    }
    if (shared_prefix_pages() + owned > shared_prefix_page_budget) { return; }
    // Recycle stale slots first; allow retiring borrowed intermediate checkpoints by LRU when all
    // slots are chained.
    while (!shared_prefixes.empty() &&
           (shared_prefixes.size() >= shared_prefix_slots ||
            (shared_prefix_storage && !shared_prefix_storage->has_free_slot()))) {
        if (!drop_oldest_shared_prefix_impl(/*allow_borrowed_pages=*/true)) { break; }
    }
    const bool dflash_local =
        speculative_backend == SpeculativeBackend::DFlash && dflash && !dflash->full;
    const auto tensors = prefix_state_tensors(sequence, false, dflash_local, false);
    if (!shared_prefix_storage) {
        std::size_t bytes = 0;
        for (const auto& t : tensors) { bytes = (bytes + 255) / 256 * 256 + t.bytes(); }
        if (tail_hidden_store.data != nullptr && tail_hidden_store.ne[1] > 0) {
            bytes = (bytes + 255) / 256 * 256 + tail_hidden_store.slice(1, 0, 1).bytes();
        }
        bytes = (bytes + 255) / 256 * 256;
        if (bytes == 0) { return; }
        // Zero-floor lazy storage: allocates 0 B upfront and grows one slot at a time under headroom.
        shared_prefix_storage = std::make_shared<GpuPrefixStorage>(bytes, shared_prefix_slots);
    }
    // A plan that still holds an evicted entry keeps its slot until the plan is dropped.
    if (!shared_prefix_storage->has_free_slot()) { return; }
    // Window-bounded KV: a copy of the window behind the boundary, which forks copy back.
    // Evict LRU shared prefixes when the window image region or ledger is full so new prefixes
    // do not permanently starve once image_windows slots fill up.
    std::shared_ptr<const PagedKVWindowImage> window_image;
    if (window_paging()) {
        window_image = decoder->text_kv.pool().capture_window_image(sequence.kv->text, tokens, device.stream);
        while (!window_image && !shared_prefixes.empty()) {
            if (!drop_oldest_shared_prefix_impl(/*allow_borrowed_pages=*/false)) { break; }
            window_image = decoder->text_kv.pool().capture_window_image(sequence.kv->text, tokens, device.stream);
        }
        while (!window_image && !shared_prefixes.empty()) {
            if (!drop_oldest_shared_prefix_impl(/*allow_borrowed_pages=*/true)) { break; }
            window_image = decoder->text_kv.pool().capture_window_image(sequence.kv->text, tokens, device.stream);
        }
        if (!window_image) { return; }
    }
    auto entry = std::make_shared<SharedPrefix>();
    entry->window = std::move(window_image);
    entry->hash = hash;
    entry->tokens = tokens;
    entry->state.copy_metadata(sequence);
    entry->state.ledger.resize(tokens);
    entry->state.prefix_identity.truncate(tokens);
    entry->state.cached_scores.clear();
    entry->state.execution_frontier = tokens;
    entry->state.ledger_frontier = tokens;
    entry->state.text_kv_valid = tokens;
    entry->state.mtp_kv_valid = mtp ? tokens - 1 : 0;
    entry->state.dflash_context_frontier = dflash_local ? tokens : 0;
    entry->state.mtp_draft_count = 0;
    // Without MTP no hidden is kept: a fork always has prompt left to prefill past the
    // boundary, so the append path never samples from it, but it needs the frontier marked
    // complete. Under MTP the bridge reads it; `hidden` below holds it.
    entry->state.tail_hidden_valid = true;
    entry->state.retained = true;
    entry->state.cacheable = true;
    entry->state.target_only = false;
    entry->state.rewrite_checkpoint = {};
    const std::uint32_t target_rows = std::min<std::uint32_t>(
        std::max<std::uint32_t>(1U, count_held_slot_lanes() + 1U), batch_capacity);
    const std::size_t admission_margin =
        required_admission_headroom_bytes(target_rows, /*include_round_buffers=*/true);
    const std::size_t doubled_state_margin =
        slot_headroom_bytes_ > (std::numeric_limits<std::size_t>::max() / 2U)
            ? std::numeric_limits<std::size_t>::max()
            : (2ULL * slot_headroom_bytes_);
    const std::size_t min_free_headroom_bytes = std::max<std::size_t>(
        std::size_t{1} << 30, std::max(admission_margin, doubled_state_margin));
    auto acquired_slot = shared_prefix_storage->try_acquire_slot(min_free_headroom_bytes);
    // Before giving up on headroom, evict coldest unborrowed prefix and reuse its allocated slot.
    while (!acquired_slot && !shared_prefixes.empty()) {
        if (!drop_oldest_shared_prefix_impl(/*allow_borrowed_pages=*/false)) { break; }
        acquired_slot = shared_prefix_storage->try_acquire_slot(min_free_headroom_bytes);
    }
    if (!acquired_slot) {
        static std::mutex log_mu;
        static std::unordered_map<const ProgramImplCore*, std::chrono::steady_clock::time_point>
            next_log;
        const auto now  = std::chrono::steady_clock::now();
        bool should_log = false;
        {
            std::lock_guard lock(log_mu);
            auto& deadline = next_log[this];
            if (deadline == std::chrono::steady_clock::time_point{} || now >= deadline) {
                deadline   = now + std::chrono::seconds(5);
                should_log = true;
            }
        }
        if (should_log) {
            const std::size_t raw_free = device_budget_free_bytes(device.device);
            const std::size_t unmapped = elastic_kv_unmapped_commitment(device.device);
            std::fprintf(stderr,
                         "shared-prefix: skipping capture (stride=%zu B, allocated=%zu B, "
                         "raw_free=%zu B, unmapped_kv=%zu B, min_headroom=%zu B, entries=%zu/%u)\n",
                         shared_prefix_storage->stride, shared_prefix_storage->allocated_bytes(),
                         raw_free, unmapped, min_free_headroom_bytes, shared_prefixes.size(),
                         shared_prefix_storage->capacity);
        }
        return;
    }
    entry->slot    = *acquired_slot;
    entry->storage = shared_prefix_storage;
    void* slot_ptr = shared_prefix_storage->slot_base(entry->slot);
    if (!slot_ptr) { throw std::logic_error("shared prefix slot backing missing"); }
    DeviceArena frame(DeviceSpan{slot_ptr, shared_prefix_storage->stride});
    for (const auto& tensor : tensors) {
        if (!tensor.is_contiguous()) { throw std::logic_error("noncontiguous shared prefix state"); }
        auto memory = frame.alloc_bytes(tensor.bytes());
        auto copy = tensor;
        copy.data = memory.data;
        entry->current.push_back(copy);
        CUDA_CHECK(cudaMemcpyAsync(copy.data, tensor.data, tensor.bytes(), cudaMemcpyDeviceToDevice,
                                   device.stream));
    }
    if (save_hidden) {
        entry->hidden = boundary_hidden;
        entry->hidden.data = frame.alloc_bytes(boundary_hidden.bytes()).data;
        CUDA_CHECK(cudaMemcpyAsync(entry->hidden.data, boundary_hidden.data, boundary_hidden.bytes(),
                                   cudaMemcpyDeviceToDevice, device.stream));
    }
    if (mtp) {
        // Every whole page through the boundary: the last one holds column `tokens - 1`, which
        // forks copy rather than borrow.
        entry->backend_pages = backend_kv_cache()->pool().share_prefix(*sequence.kv->backend, pages);
    }
    entry->pages = decoder->text_kv.pool().share_prefix(sequence.kv->text, pages);
    entry->last_use = ++shared_prefix_clock;
    static const bool trace = std::getenv("LUMENFOLD_SHARED_PREFIX_TRACE") != nullptr;
    if (trace) {
        std::fprintf(stderr, "shared-prefix: captured %u tokens on lane %u (%zu entries, %u pages)\n",
                     tokens, sequence.lane, shared_prefixes.size() + 1, shared_prefix_pages() + owned);
    }
    shared_prefixes.emplace(hash, std::move(entry));
    ++shared_prefix_revision;
}

void ProgramImplCore::restore_shared_prefix(SequenceState& sequence, const RequestPlanImpl& plan) {
    SharedPrefix& entry = *plan.shared_prefix;
    clear_lane(sequence, requests[sequence.lane]);
    ensure_lane_state(sequence.lane);
    sequence.copy_metadata(entry.state);
    SequenceKVBundle bundle;
    bundle.text = decoder->text_kv.pool().fork_prefix(entry.pages, entry.tokens,
                                                     plan.text_kv_page_entitlement, device.stream);
    if (window_paging()) {
        if (!entry.window) { throw std::logic_error("shared prefix has no window pages to fork"); }
        bundle.text.window_restore_from_image(*entry.window, device.stream);
    }
    if (entry.backend_pages) {
        // Through `tokens - 1`: the boundary page becomes the fork's own copy, where its
        // bridge rewrites the last column.
        bundle.backend.emplace(backend_kv_cache()->pool().fork_prefix(
            entry.backend_pages, entry.tokens - 1, plan.backend_kv_page_entitlement, device.stream));
    }
    sequence.kv.emplace(std::move(bundle));
    const bool dflash_local =
        speculative_backend == SpeculativeBackend::DFlash && dflash && !dflash->full;
    const auto tensors = prefix_state_tensors(sequence, false, dflash_local, false);
    if (tensors.size() != entry.current.size()) { throw std::logic_error("shared prefix state layout changed"); }
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        if (!tensors[i].is_contiguous() || tensors[i].bytes() != entry.current[i].bytes()) {
            throw std::logic_error("shared prefix state geometry changed");
        }
        CUDA_CHECK(cudaMemcpyAsync(tensors[i].data, entry.current[i].data, tensors[i].bytes(),
                                   cudaMemcpyDeviceToDevice, device.stream));
    }
    if (entry.hidden.data) { copy_tail(sequence, entry.hidden); }
    entry.last_use = ++shared_prefix_clock;
    ++entry.hits;
    ++checkpoint_revisions[sequence.lane];
}

} // namespace sinfer::family::detail::SINFER_FAMILY_RUNTIME_NS
