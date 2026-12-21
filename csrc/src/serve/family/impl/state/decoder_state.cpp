#include <api/family/decoder_state.h>
#include "api/ops/qsa_indexer.h"
#include "core/device.h"
#include "core/device_memory_error.h"
#include "core/elastic_kv_region.h"

#include <cstdio>
#include <algorithm>
#include <cstdlib>
#include <limits>
#include <stdexcept>

namespace sinfer::family {
namespace {

std::uint32_t page_count(std::uint32_t capacity) {
    if (capacity == 0) { throw std::invalid_argument("Paged KV capacity must be positive"); }
    return 1U + (capacity - 1U) / static_cast<std::uint32_t>(kPagedKVPageSize);
}

PagedKVCacheLayout plan_cache(LayoutBuilder& builder, std::uint32_t layers, std::uint32_t capacity,
                              std::int32_t kv_heads, std::int32_t head_dim, DType dtype,
                              std::int32_t quant_group, std::int32_t table_rows,
                              std::uint32_t physical_page_groups,
                              const std::vector<std::uint32_t>& skip_layers,
                              std::int32_t indexer_head_dim, bool elastic = false,
                              std::uint32_t physical_page_cap = 0, bool overcommit = false,
                              std::int32_t global_kv_heads = 0,
                              std::int32_t global_head_dim = 0,
                              const std::vector<std::uint32_t>& global_layers = {},
                              DType indexer_dtype = DType::BF16,
                              std::optional<KvLayerRange> owned_layers = std::nullopt,
                              const std::vector<std::int32_t>& layer_windows = {},
                              KvWindowClassSize window_class = {},
                              std::int32_t qsa_tail_head_dim = 0) {
    if (layers == 0 ||
        layers > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) ||
        kv_heads <= 0 || head_dim <= 0 || table_rows <= 0) {
        throw std::invalid_argument("Paged KV cache geometry is invalid");
    }
    const auto owned = owned_layers.value_or(KvLayerRange{0, layers});
    if (owned.first > owned.last || owned.last > layers) {
        throw std::invalid_argument("Paged KV stage layer range is invalid");
    }
    // I8 carries a per-group scale plane pair; FP8_E4M3FN stores raw e4m3 codes
    // with no side planes, so it has the same plane count as BF16 and can be
    // mixed with it layer by layer.
    const bool grouped = dtype == DType::I8;
    const bool codes   = dtype == DType::FP8_E4M3FN;
    const bool nvfp4   = dtype == DType::NVFP4;
    const bool scaled  = grouped || nvfp4;
    if (nvfp4) {
        if (quant_group != 16 || head_dim % 16 != 0) {
            throw std::invalid_argument(
                "NVFP4 KV cache requires quant_group 16 and a head dim divisible by 16");
        }
        if (!skip_layers.empty()) {
            throw std::invalid_argument(
                "kv-cache-dtype-skip-layers is not supported with nvfp4 "
                "(every full-attention KV plane is NVFP4)");
        }
    } else if ((!grouped && !codes && (dtype != DType::BF16 || quant_group != 0)) ||
               (codes && quant_group != 0) ||
               (grouped && (quant_group != kKvQuantGroup || head_dim % quant_group != 0))) {
        throw std::invalid_argument("Paged KV cache dtype or quantization is invalid");
    }
    if (grouped && !skip_layers.empty()) {
        // The int8 pool is homogeneous: its layers own four planes each, so a
        // skipped layer would change the plane stride the views index with.
        throw std::invalid_argument(
            "kv-cache-dtype-skip-layers requires an fp8 cache (int8 is all-or-nothing)");
    }
    for (const std::uint32_t skipped : skip_layers) {
        if (skipped >= layers) {
            throw std::invalid_argument("kv-cache-dtype-skip-layers names layer " +
                                        std::to_string(skipped) + ", but the model has " +
                                        std::to_string(layers) + " full-attention layers");
        }
    }

    const std::uint32_t logical_pages = page_count(capacity);
    if (physical_page_groups < logical_pages) {
        throw std::invalid_argument("Paged KV physical pages are below logical capacity");
    }

    PagedKVPoolSpec pool_spec;
    pool_spec.page_group_count      = physical_page_groups;
    pool_spec.logical_page_capacity = logical_pages;
    pool_spec.table_rows            = table_rows;
    pool_spec.elastic               = elastic;
    pool_spec.physical_page_cap     = elastic ? physical_page_cap : 0;
    pool_spec.overcommit            = elastic && overcommit;
    const std::size_t planes_per_layer =
        (scaled ? 4ULL : 2ULL) + (indexer_head_dim > 0 ? 1ULL : 0ULL);
    pool_spec.planes.reserve(static_cast<std::size_t>(owned.last - owned.first) * planes_per_layer);
    std::vector<DType> layer_dtypes(layers, dtype);
    for (const std::uint32_t skipped : skip_layers) { layer_dtypes[skipped] = DType::BF16; }
    // A second attention geometry sizes the planes of the layers that use it. The plane
    // *count* per layer is unchanged, so the stride the views index with is untouched --
    // only the extent of each plane differs, which is what makes this a contained change.
    std::vector<std::int32_t> layer_kv_heads(layers, kv_heads);
    std::vector<std::int32_t> layer_head_dim(layers, head_dim);
    const bool second_geometry = global_kv_heads > 0 && global_head_dim > 0;
    for (const std::uint32_t global : global_layers) {
        if (global >= layers) {
            throw std::invalid_argument("the global attention geometry names layer " +
                                        std::to_string(global) + ", but the model has " +
                                        std::to_string(layers) + " full-attention layers");
        }
        if (!second_geometry) {
            throw std::invalid_argument(
                "layers are named as using the global attention geometry, but none is stated");
        }
        if (grouped && global_head_dim % quant_group != 0) {
            throw std::invalid_argument(
                "the global attention geometry's head dim is not a multiple of the KV quant group");
        }
        if (nvfp4 && global_head_dim % 16 != 0) {
            throw std::invalid_argument(
                "the global attention geometry's head dim is not a multiple of the NVFP4 group");
        }
        layer_kv_heads[global] = global_kv_heads;
        layer_head_dim[global] = global_head_dim;
    }
    if (!layer_windows.empty() && layer_windows.size() != layers) {
        throw std::invalid_argument("Paged KV layer windows do not cover every full-attention layer");
    }
    bool any_window = false;
    for (std::uint32_t layer = owned.first; layer < owned.last; ++layer) {
        const DType layer_dtype = layer_dtypes[layer];
        const std::int32_t heads = layer_kv_heads[layer];
        const std::int32_t width = layer_head_dim[layer];
        // Every plane of a windowed layer (scales and indexer included) shares its window class
        // pages: the layer's views read them through one block table.
        const std::int32_t window = layer_windows.empty() ? 0 : layer_windows[layer];
        if (window < 0) { throw std::invalid_argument("Paged KV layer window must not be negative"); }
        any_window = any_window || window > 0;
        if (nvfp4 && window == 0) {
            // Two E2M1 codes per byte, plus one E4M3 scale per group of 16. The indexer plane
            // below stays on indexer_dtype.
            pool_spec.planes.push_back({DType::NVFP4, width / 2, heads, 256, window});
            pool_spec.planes.push_back({DType::NVFP4, width / 2, heads, 256, window});
            pool_spec.planes.push_back({DType::FP8_E4M3FN, width / 16, heads, 256, window});
            pool_spec.planes.push_back({DType::FP8_E4M3FN, width / 16, heads, 256, window});
        } else if (nvfp4 && window > 0) {
            // Hybrid SWA+global NVFP4 KV keeps sliding-window rings in FP8 E4M3FN
            // (matches Meta QAT spec and avoids 2048-page scale granules in M3-C).
            layer_dtypes[layer] = DType::FP8_E4M3FN;
            pool_spec.planes.push_back({DType::FP8_E4M3FN, width, heads, 256, window});
            pool_spec.planes.push_back({DType::FP8_E4M3FN, width, heads, 256, window});
        } else {
            pool_spec.planes.push_back({layer_dtype, width, heads, 256, window});
            pool_spec.planes.push_back({layer_dtype, width, heads, 256, window});
            if (grouped) {
                pool_spec.planes.push_back({DType::FP16, width / quant_group, heads, 256, window});
                pool_spec.planes.push_back({DType::FP16, width / quant_group, heads, 256, window});
            }
        }
        // Indexer precision is independent of K/V quantization: rounding selection
        // controls can change which tokens the model attends to.
        if (indexer_head_dim > 0) {
            pool_spec.planes.push_back({indexer_dtype, indexer_head_dim, 1, 256, window});
        }
    }
    if (any_window) {
        pool_spec.window_lane_pages     = window_class.lane_pages;
        pool_spec.window_image_pages    = window_class.image_pages;
        pool_spec.window_forward_tokens = window_class.forward_tokens;
        // M3-C: the pool rounds the transient to its granules and adds one (plan_paged_kv_pool).
        pool_spec.window_elastic        = window_class.elastic;
        pool_spec.window_floor_pages    = window_class.transient_pages;
        pool_spec.window_lane_charge    = window_class.lane_charge;
    }
    const auto pool_layout = plan_paged_kv_pool(builder, pool_spec);
    std::vector<TensorRegion> indexer_tails;
    std::size_t qsa_tail_slot_stride_bytes = 0;
    if (qsa_tail_head_dim > 0) {
        const std::int32_t row_elems = ops::qsa_indexer_tail_row_bf16_elems(qsa_tail_head_dim);
        indexer_tails.reserve(owned.last - owned.first);
        if (elastic) {
            LayoutBuilder tail_slot_builder;
            for (std::uint32_t layer = owned.first; layer < owned.last; ++layer) {
                indexer_tails.push_back(tail_slot_builder.add_tensor(
                    DType::BF16, {row_elems, ops::kQsaIndexerTailRingTokens, 1}, 256,
                    "QSA indexer tail slot"));
            }
            qsa_tail_slot_stride_bytes =
                tail_slot_builder.finish(kElasticKvGranuleBytes, "elastic QSA indexer tail slot");
        } else {
            for (std::uint32_t layer = owned.first; layer < owned.last; ++layer) {
                indexer_tails.push_back(builder.add_tensor(
                    DType::BF16, {row_elems, ops::kQsaIndexerTailRingTokens, table_rows}, 256,
                    "QSA indexer tail"));
            }
        }
    }
    return PagedKVCacheLayout{
        .pool        = pool_layout,
        .first_layer = owned.first,
        .layers      = owned.last - owned.first,
        .max_context = capacity,
        .kv_heads    = kv_heads,
        .head_dim    = head_dim,
        .dtype        = dtype,
        .quant_group  = quant_group,
        .indexer_head_dim          = indexer_head_dim,
        .qsa_tail_head_dim         = qsa_tail_head_dim,
        .qsa_tail_slot_stride_bytes = qsa_tail_slot_stride_bytes,
        .indexer_tails             = std::move(indexer_tails),
        .layer_dtypes = {layer_dtypes.begin() + owned.first, layer_dtypes.begin() + owned.last},
        .layer_kv_heads = second_geometry ? std::vector<std::int32_t>{
                                              layer_kv_heads.begin() + owned.first,
                                              layer_kv_heads.begin() + owned.last}
                                          : std::vector<std::int32_t>{},
        .layer_head_dim = second_geometry ? std::vector<std::int32_t>{
                                              layer_head_dim.begin() + owned.first,
                                              layer_head_dim.begin() + owned.last}
                                          : std::vector<std::int32_t>{},
        .layer_windows = any_window ? std::vector<std::int32_t>{layer_windows.begin() + owned.first,
                                                                layer_windows.begin() + owned.last}
                                    : std::vector<std::int32_t>{},
    };
}

} // namespace

class DecoderCheckpointStore {
public:
    struct Slot {
        std::uint32_t page;
        LinearAttentionStatePool linear;
        NgramPleStatePool ple;
        std::unique_ptr<CyclicKVCache> dflash;
        std::vector<Tensor> indexer_tails;

        Slot(std::uint32_t page_id, DeviceSpan backing, const DecoderCheckpointLayout& layout)
            : page(page_id), linear(backing, layout.linear_attention) {
            if (layout.ple) { ple = NgramPleStatePool(backing, *layout.ple); }
            if (layout.dflash) { dflash = std::make_unique<CyclicKVCache>(backing, *layout.dflash); }
            indexer_tails.reserve(layout.qsa_indexer_tails.size());
            for (const TensorRegion& r : layout.qsa_indexer_tails) {
                indexer_tails.push_back(r.bind(backing));
            }
        }
    };

    DecoderCheckpointLayout layout;
    std::unique_ptr<ElasticKvRegion> region;
    std::vector<std::unique_ptr<Slot>> slots;
    std::vector<std::uint32_t> free;
    std::size_t peak_bytes = 0;
    std::uint64_t revision = 0;

    DecoderCheckpointStore(const DecoderCheckpointLayout& plan, const PagedKVElasticOptions& options)
        : layout(plan), slots(plan.lanes) {
        if (plan.capacity == 0 || plan.capacity > plan.lanes) {
            throw std::invalid_argument("Invalid conversation checkpoint capacity");
        }
        const std::uint32_t floor_cap = plan.reserved_capacity();
        if (plan.slot_bytes) {
            static const std::size_t ckpt_min_headroom = []() -> std::size_t {
                const char* raw = std::getenv("LUMENFOLD_CHECKPOINT_VRAM_HEADROOM_MIB");
                if (raw != nullptr && *raw != '\0') {
                    char* end        = nullptr;
                    const long value = std::strtol(raw, &end, 10);
                    if (end != raw && *end == '\0' && value >= 0 && value <= 32768) {
                        return static_cast<std::size_t>(value) << 20;
                    }
                }
                return std::size_t{1536} << 20;
            }();
            const std::size_t base_headroom = options.state_headroom_bytes != 0
                                                  ? options.state_headroom_bytes
                                                  : options.headroom_bytes;
            const std::size_t effective_headroom = std::max(base_headroom, ckpt_min_headroom);
            region = std::make_unique<ElasticKvRegion>(ElasticKvRegionSpec{
                .device = options.device, .fence_stream = options.fence_stream,
                .bytes = plan.slot_bytes * plan.capacity, .page_count = plan.capacity,
                .granule_pages = 1, .reserve_granules = 0, .cap_pages = floor_cap,
                .zero_floor = plan.zero_floor && floor_cap == 0,
                .overcommit = plan.overcommit && floor_cap < plan.capacity,
                .headroom_bytes = effective_headroom,
                .free_bytes_probe = options.free_bytes_probe,
                .engine_scope = options.engine_scope,
                .planes = {{.offset = 0, .page_bytes = plan.slot_bytes}}});
        }
        for (auto page = plan.capacity; page > 0; --page) { free.push_back(page - 1); }
    }
};

class DecoderStateSlotStore {
public:
    DecoderStateLayout layout;
    ElasticSlotPool pool;

    DecoderStateSlotStore(const DecoderStateLayout& plan, const PagedKVElasticOptions& options)
        : layout(plan), pool(ElasticSlotPoolSpec{
                            .device           = options.device,
                            .fence_stream     = options.fence_stream,
                            .slot_count       = plan.state_slots,
                            .slot_bytes       = plan.state_slot_bytes,
                            .floor_slots      = plan.state_reserved_slots(),
                            .zero_floor       = plan.state_zero_floor,
                            .overcommit       = plan.state_overcommit,
                            .headroom_bytes   = options.state_headroom_bytes != 0
                                                    ? options.state_headroom_bytes
                                                    : options.headroom_bytes,
                            .free_bytes_probe = options.free_bytes_probe,
                            .engine_scope     = options.engine_scope,
                        }) {}
};

DecoderStateLayout plan_decoder_state(LayoutBuilder& builder, const DecoderStateSpec& spec) {
    DecoderStateLayout layout;
    layout.text_kv = plan_cache(builder, spec.full_attention_layers, spec.capacity, spec.kv_heads,
                                spec.attention_head_dim, spec.kv_dtype, spec.kv_quant_group,
                                spec.kv_table_rows, spec.text_physical_page_groups,
                                spec.kv_skip_layers, spec.indexer_head_dim, spec.elastic_kv,
                                spec.text_physical_page_cap, spec.elastic_kv_overcommit,
                                spec.global_kv_heads, spec.global_attention_head_dim,
                                spec.global_geometry_layers, spec.indexer_dtype, spec.text_kv_layers,
                                spec.layer_windows, spec.window_class, spec.qsa_tail_head_dim);
    if (spec.enable_mtp) {
        layout.mtp_kv = plan_cache(builder, spec.mtp_layers, spec.capacity, spec.kv_heads,
                                   spec.attention_head_dim, spec.kv_dtype, spec.kv_quant_group,
                                   spec.kv_table_rows, spec.mtp_physical_page_groups,
                                   {}, spec.mtp_indexer ? spec.indexer_head_dim : 0,
                                   spec.elastic_kv, spec.mtp_physical_page_cap, spec.elastic_kv_overcommit,
                                   0, 0, {}, spec.indexer_dtype);
    }
    const bool has_linear =
        spec.linear_attention.layers > 0 && spec.linear_attention.slot_count > 0;
    const std::int32_t target_slots =
        has_linear ? spec.linear_attention.slot_count : (spec.ple ? spec.ple->slot_count : 0);
    const bool elastic_state =
        spec.elastic_kv && (has_linear || (spec.ple && spec.ple->slot_count > 0)) &&
        target_slots > 0 &&
        (spec.linear_state_zero_floor ||
         (spec.linear_state_floor_slots > 0 &&
          target_slots > static_cast<std::int32_t>(spec.linear_state_floor_slots)));
    if (elastic_state) {
        LayoutBuilder slot_builder;
        layout.linear_attention = plan_slot_major_state_pool(slot_builder, spec.linear_attention);
        const bool pack_ple     = spec.ple && (!has_linear || spec.ple->slot_count == target_slots);
        if (pack_ple) {
            layout.ple = plan_slot_major_ngram_ple_state_pool(slot_builder, *spec.ple);
        }
        const std::size_t slot_bytes =
            slot_builder.finish(kElasticKvGranuleBytes, "elastic linear state slot");
        layout.state_slot_bytes                   = slot_bytes;
        layout.state_slots                        = static_cast<std::uint32_t>(target_slots);
        layout.state_zero_floor                   = spec.linear_state_zero_floor && spec.linear_state_floor_slots == 0;
        layout.state_floor_slots                  = std::min(spec.linear_state_floor_slots, layout.state_slots);
        layout.state_overcommit                   = layout.state_floor_slots < layout.state_slots;
        if (has_linear) {
            layout.linear_attention.conv_slot_stride_bytes = slot_bytes;
            if (spec.linear_attention.has_recurrent()) {
                layout.linear_attention.recurrent_slot_stride_bytes = slot_bytes;
            }
        }
        if (pack_ple) { layout.ple->slot_stride_bytes = slot_bytes; }
        if (spec.ple && !pack_ple) { layout.ple = plan_ngram_ple_state_pool(builder, *spec.ple); }
    } else {
        layout.linear_attention = plan_linear_attention_state_pool(builder, spec.linear_attention);
        if (spec.ple) { layout.ple = plan_ngram_ple_state_pool(builder, *spec.ple); }
    }
    return layout;
}

PagedKVCache::PagedKVCache(DeviceSpan backing, const PagedKVCacheLayout& layout,
                           const PagedKVElasticOptions* elastic)
    : pool_(backing, layout.pool, elastic), first_layer_(layout.first_layer),
      layers_(layout.layers), max_context_(layout.max_context),
      kv_heads_(layout.kv_heads), head_dim_(layout.head_dim), dtype_(layout.dtype),
      quant_group_(layout.quant_group), indexer_head_dim_(layout.indexer_head_dim),
      layer_dtypes_(layout.layer_dtypes), layer_kv_heads_(layout.layer_kv_heads),
      layer_head_dim_(layout.layer_head_dim), layer_windows_(layout.layer_windows) {
    indexer_tails_.reserve(layout.indexer_tails.size());
    if (layout.qsa_tail_slot_stride_bytes != 0) {
        if (elastic == nullptr) {
            throw std::invalid_argument(
                "Elastic QSA indexer tail requires PagedKVElasticOptions");
        }
        qsa_tail_pool_ = std::make_unique<ElasticSlotPool>(ElasticSlotPoolSpec{
            .device           = elastic->device,
            .fence_stream     = elastic->fence_stream,
            .slot_count       = static_cast<std::uint32_t>(layout.pool.spec.table_rows),
            .slot_bytes       = layout.qsa_tail_slot_stride_bytes,
            .floor_slots      = 0U,
            .zero_floor       = true,
            .overcommit       = true,
            .headroom_bytes   = elastic->state_headroom_bytes != 0 ? elastic->state_headroom_bytes
                                                                   : elastic->headroom_bytes,
            .free_bytes_probe = elastic->free_bytes_probe,
            .engine_scope     = elastic->engine_scope,
        });
        const DeviceSpan tail_backing{static_cast<std::byte*>(qsa_tail_pool_->base()),
                                      qsa_tail_pool_->bytes()};
        const std::int32_t slots = layout.pool.spec.table_rows;
        for (const TensorRegion& region : layout.indexer_tails) {
            Tensor bound = region.bind(tail_backing);
            bound.ne[2]  = slots;
            bound.nb[2]  = static_cast<std::int64_t>(layout.qsa_tail_slot_stride_bytes);
            bound.nb[3]  = bound.nb[2] * static_cast<std::int64_t>(slots);
            indexer_tails_.push_back(bound);
        }
    } else {
        for (const TensorRegion& region : layout.indexer_tails) {
            indexer_tails_.push_back(region.bind(backing));
        }
    }
}

PagedKVCache::~PagedKVCache() = default;

bool PagedKVCache::has_qsa_tail_slot(std::uint32_t slot) const noexcept {
    if (!qsa_tail_pool_ || slot >= qsa_tail_pool_->slot_count()) { return true; }
    return qsa_tail_pool_->has_slot(slot);
}

bool PagedKVCache::can_acquire_qsa_tail_slot(std::uint32_t slot) const noexcept {
    if (!qsa_tail_pool_ || slot >= qsa_tail_pool_->slot_count()) { return true; }
    return qsa_tail_pool_->can_acquire(slot);
}

bool PagedKVCache::try_acquire_qsa_tail_slot(std::uint32_t slot) {
    if (!qsa_tail_pool_ || slot >= qsa_tail_pool_->slot_count()) { return true; }
    return qsa_tail_pool_->try_acquire(slot);
}

void PagedKVCache::release_qsa_tail_slot(std::uint32_t slot) noexcept {
    if (qsa_tail_pool_ && slot < qsa_tail_pool_->slot_count()) { qsa_tail_pool_->release(slot); }
}

void PagedKVCache::flush_qsa_tail_releases() {
    if (qsa_tail_pool_) { qsa_tail_pool_->flush_releases(); }
}

std::size_t PagedKVCache::qsa_tail_mapped_bytes() const noexcept {
    return qsa_tail_pool_ ? qsa_tail_pool_->mapped_bytes() : 0;
}

std::size_t PagedKVCache::qsa_tail_peak_bytes() const noexcept {
    return qsa_tail_pool_ ? qsa_tail_pool_->peak_bytes() : 0;
}

PagedKVCacheView::PagedKVCacheView(const PagedKVCache& cache, Tensor block_table,
                                   Tensor window_block_table) noexcept
    : cache_(&cache), block_table_(block_table), window_block_table_(window_block_table) {}

std::uint32_t PagedKVCacheView::max_context() const noexcept {
    return cache_ == nullptr ? 0 : cache_->max_context();
}

PagedKVLayerView PagedKVCacheView::layer_view(std::uint32_t layer) const {
    if (cache_ == nullptr) { throw std::logic_error("Paged KV execution view is empty"); }
    return cache_->layer_view(layer, block_table_, window_block_table_);
}

PagedKVCacheView PagedKVCache::execution_view(const PagedKVAllocation& allocation) const {
    if (!allocation.belongs_to(pool_)) {
        throw std::invalid_argument("Paged KV allocation belongs to another cache pool");
    }
    return PagedKVCacheView(*this, allocation.block_table(),
                            pool_.has_window_class() ? allocation.window_block_table() : Tensor());
}

PagedKVLayerView PagedKVCache::layer_view(std::uint32_t layer, Tensor block_table,
                                          Tensor window_block_table) const {
    if (layer < first_layer_ || layer - first_layer_ >= layers_) {
        throw std::out_of_range("Paged KV layer is outside this stage");
    }
    // A windowed layer's planes are addressed through the window class's table.
    if (layer_windowed(layer)) { block_table = window_block_table; }
    layer -= first_layer_;
    // Only the int8 cache adds scale planes, so it alone widens the stride; an
    // fp8 layer occupies the same two planes a bf16 layer does, which is what
    // lets the two be mixed within one pool.
    const DType this_dtype = layer_dtype(layer);
    const bool scaled      = this_dtype == DType::I8 || this_dtype == DType::NVFP4;
    std::size_t base       = 0;
    for (std::uint32_t earlier = 0; earlier < layer; ++earlier) {
        const DType ed = layer_dtype(earlier);
        const bool es  = ed == DType::I8 || ed == DType::NVFP4;
        base += (es ? 4ULL : 2ULL) + (indexer_head_dim_ > 0 ? 1ULL : 0ULL);
    }
    return PagedKVLayerView{
        .k_pages       = pool_.plane(base),
        .v_pages       = pool_.plane(base + 1),
        .k_scale_pages = scaled ? pool_.plane(base + 2) : Tensor(),
        .v_scale_pages = scaled ? pool_.plane(base + 3) : Tensor(),
        .indexer_pages = indexer_head_dim_ > 0 ? pool_.plane(base + (scaled ? 4ULL : 2ULL)) : Tensor(),
        .indexer_tail  = (layer < indexer_tails_.size() && indexer_tails_[layer].ne[2] == 1)
                             ? indexer_tails_[layer]
                             : Tensor(),
        .block_table   = block_table,
        .head_dim      = layer_head_dim(layer),
        .num_kv_heads  = layer_kv_heads(layer),
        .dtype         = layer_dtype(layer),
        .quant_group   = scaled ? quant_group_ : 0,
    };
}

PagedKVBatchLayerView PagedKVCache::batch_layer_view(std::uint32_t layer) const {
    if (layer < first_layer_ || layer - first_layer_ >= layers_) {
        throw std::out_of_range("Paged KV layer is outside this stage");
    }
    const bool windowed = layer_windowed(layer);
    layer -= first_layer_;
    // Only the int8 cache adds scale planes, so it alone widens the stride; an
    // fp8 layer occupies the same two planes a bf16 layer does, which is what
    // lets the two be mixed within one pool.
    const DType this_dtype = layer_dtype(layer);
    const bool scaled      = this_dtype == DType::I8 || this_dtype == DType::NVFP4;
    std::size_t base       = 0;
    for (std::uint32_t earlier = 0; earlier < layer; ++earlier) {
        const DType ed = layer_dtype(earlier);
        const bool es  = ed == DType::I8 || ed == DType::NVFP4;
        base += (es ? 4ULL : 2ULL) + (indexer_head_dim_ > 0 ? 1ULL : 0ULL);
    }
    return PagedKVBatchLayerView{
        .k_pages       = pool_.plane(base),
        .v_pages       = pool_.plane(base + 1),
        .k_scale_pages = scaled ? pool_.plane(base + 2) : Tensor(),
        .v_scale_pages = scaled ? pool_.plane(base + 3) : Tensor(),
        .indexer_pages = indexer_head_dim_ > 0 ? pool_.plane(base + (scaled ? 4ULL : 2ULL)) : Tensor(),
        .indexer_tail  = layer < indexer_tails_.size() ? indexer_tails_[layer] : Tensor(),
        .block_tables  = windowed ? pool_.window_block_tables() : pool_.block_tables(),
        .head_dim      = layer_head_dim(layer),
        .num_kv_heads  = layer_kv_heads(layer),
        .dtype         = layer_dtype(layer),
        .quant_group   = scaled ? quant_group_ : 0,
    };
}

Tensor PagedKVCache::indexer_tail_slot(std::uint32_t layer, std::int32_t slot) const {
    if (layer >= indexer_tails_.size()) {
        throw std::out_of_range("QSA indexer tail layer is out of range");
    }
    const Tensor& tail = indexer_tails_[layer];
    if (slot < 0 || slot >= tail.ne[2]) {
        throw std::out_of_range("QSA indexer tail slot is out of range");
    }
    return tail.slice(2, slot, 1);
}

std::size_t DecoderStateLayout::kv_payload_bytes() const noexcept {
    return text_kv.payload_bytes() + (mtp_kv ? mtp_kv->payload_bytes() : 0);
}

DecoderState::DecoderState(DeviceSpan backing, const DecoderStateLayout& layout,
                           const PagedKVElasticOptions* elastic)
    : text_kv(backing, layout.text_kv, elastic) {
    if (layout.state_slot_bytes != 0) {
        if (elastic == nullptr) {
            throw std::invalid_argument("Elastic decoder state requires PagedKVElasticOptions");
        }
        state_slots_ = std::make_unique<DecoderStateSlotStore>(layout, *elastic);
        const DeviceSpan slot_backing{
            static_cast<std::byte*>(state_slots_->pool.base()),
            state_slots_->pool.bytes()};
        const DeviceSpan conv_backing =
            layout.linear_attention.conv_slot_stride_bytes != 0 ? slot_backing : backing;
        linear_attention =
            LinearAttentionStatePool(conv_backing, slot_backing, layout.linear_attention);
    } else {
        linear_attention = LinearAttentionStatePool(backing, layout.linear_attention);
    }
    if (layout.ple) {
        const DeviceSpan ple_backing =
            layout.ple->is_slot_major() && state_slots_
                ? DeviceSpan{static_cast<std::byte*>(state_slots_->pool.base()),
                             state_slots_->pool.bytes()}
                : backing;
        ple = NgramPleStatePool(ple_backing, *layout.ple);
    }
    if (layout.mtp_kv) {
        if (elastic != nullptr && layout.mtp_kv->pool.spec.elastic) {
            PagedKVElasticOptions mtp_elastic = *elastic;
            mtp_elastic.reserve_granules      = 0U;
            mtp_kv.emplace(backing, *layout.mtp_kv, &mtp_elastic);
        } else {
            mtp_kv.emplace(backing, *layout.mtp_kv, nullptr);
        }
    }
}

DecoderState::~DecoderState() = default;

void DecoderState::configure_checkpoints(const DecoderCheckpointLayout& layout,
                                         const PagedKVElasticOptions& options) {
    if (checkpoints_) { throw std::logic_error("Conversation checkpoints already configured"); }
    checkpoints_ = std::make_unique<DecoderCheckpointStore>(layout, options);
    linear_attention.checkpoint_slots.resize(layout.lanes);
    if (!ple.empty()) { ple.checkpoint_slots.resize(layout.lanes); }
}

bool DecoderState::has_checkpoint(std::uint32_t lane) const noexcept {
    return checkpoints_ && lane < checkpoints_->slots.size() && checkpoints_->slots[lane];
}

bool DecoderState::try_acquire_checkpoint(std::uint32_t lane) {
    if (!checkpoints_ || lane >= checkpoints_->slots.size()) {
        throw std::out_of_range("Conversation checkpoint lane is out of range");
    }
    auto& store = *checkpoints_;
    if (store.slots[lane]) { return true; }
    if (store.free.empty()) { return false; }
    const auto page = store.free.back();
    const std::uint32_t needed_pages =
        store.layout.capacity - static_cast<std::uint32_t>(store.free.size()) + 1U;
    if (store.region && store.layout.overcommit && !store.region->try_entitle(needed_pages)) {
        return false;
    }
    DeviceSpan backing;
    try {
        if (store.region) {
            store.region->acquire_page(static_cast<std::int32_t>(page));
            store.peak_bytes = std::max(store.peak_bytes, store.region->mapped_bytes());
            backing = {static_cast<std::byte*>(store.region->base()) + page * store.layout.slot_bytes,
                       store.layout.slot_bytes};
        }
        store.slots[lane] = std::make_unique<DecoderCheckpointStore::Slot>(page, backing, store.layout);
    } catch (const DeviceOutOfMemory&) {
        store.slots[lane].reset();
        if (store.region) {
            store.region->release_page(static_cast<std::int32_t>(page));
            if (store.layout.overcommit) {
                store.region->set_entitled_pages(needed_pages - 1U);
                store.region->release_above_limit();
            }
        }
        return false;
    } catch (...) {
        store.slots[lane].reset();
        if (store.region) {
            store.region->release_page(static_cast<std::int32_t>(page));
            if (store.layout.overcommit) {
                store.region->set_entitled_pages(needed_pages - 1U);
                store.region->release_above_limit();
            }
        }
        throw;
    }
    store.free.pop_back();
    ++store.revision;
    linear_attention.checkpoint_slots[lane] = &store.slots[lane]->linear;
    if (!ple.empty()) { ple.checkpoint_slots[lane] = &store.slots[lane]->ple; }
    return true;
}

bool DecoderState::can_acquire_checkpoint(std::uint32_t lane) const noexcept {
    if (!checkpoints_ || lane >= checkpoints_->slots.size()) { return false; }
    if (checkpoints_->slots[lane]) { return true; }
    if (checkpoints_->free.empty()) { return false; }
    if (checkpoints_->region && checkpoints_->layout.overcommit) {
        const std::uint32_t needed_pages =
            checkpoints_->layout.capacity - static_cast<std::uint32_t>(checkpoints_->free.size()) + 1U;
        return checkpoints_->region->can_entitle(needed_pages);
    }
    return true;
}

std::uint64_t DecoderState::checkpoint_revision() const noexcept {
    return checkpoints_ ? checkpoints_->revision : 0;
}

void DecoderState::release_checkpoint(std::uint32_t lane) noexcept {
    if (!has_checkpoint(lane)) { return; }
    auto& store = *checkpoints_;
    const auto page = store.slots[lane]->page;
    linear_attention.checkpoint_slots[lane] = nullptr;
    if (!ple.empty()) { ple.checkpoint_slots[lane] = nullptr; }
    store.slots[lane].reset();
    if (store.region) { store.region->release_page(static_cast<std::int32_t>(page)); }
    store.free.push_back(page);
    if (store.region && store.layout.overcommit) {
        const std::uint32_t active_pages =
            store.layout.capacity - static_cast<std::uint32_t>(store.free.size());
        store.region->set_entitled_pages(active_pages);
        store.region->release_above_limit();
    }
    ++store.revision;
}

CyclicKVCache& DecoderState::checkpoint_dflash(std::uint32_t lane) {
    if (!has_checkpoint(lane) || !checkpoints_->slots[lane]->dflash) {
        throw std::logic_error("DFlash conversation checkpoint is not allocated");
    }
    return *checkpoints_->slots[lane]->dflash;
}

Tensor DecoderState::checkpoint_indexer_tail(std::uint32_t lane, std::uint32_t layer) const {
    if (!has_checkpoint(lane) || layer >= checkpoints_->slots[lane]->indexer_tails.size()) {
        throw std::logic_error("QSA indexer tail checkpoint is not allocated");
    }
    return checkpoints_->slots[lane]->indexer_tails[layer];
}

std::size_t DecoderState::checkpoint_mapped_bytes() const noexcept {
    return checkpoints_ && checkpoints_->region ? checkpoints_->region->mapped_bytes() : 0;
}

std::size_t DecoderState::checkpoint_reservation_bytes() const noexcept {
    return checkpoints_ ? checkpoints_->layout.reservation_bytes() : 0;
}

std::uint32_t DecoderState::checkpoint_capacity() const noexcept {
    return checkpoints_ && checkpoints_->layout.slot_bytes ? checkpoints_->layout.capacity : 0;
}

std::size_t DecoderState::checkpoint_peak_bytes() const noexcept {
    return checkpoints_ ? std::max(checkpoints_->peak_bytes, checkpoint_mapped_bytes()) : 0;
}

void DecoderState::reset_checkpoint_peak() noexcept {
    if (checkpoints_) { checkpoints_->peak_bytes = checkpoint_mapped_bytes(); }
}

void DecoderState::flush_checkpoint_releases() {
    if (checkpoints_ && checkpoints_->region) {
        checkpoints_->region->flush_reserve_release();
        checkpoints_->region->wait_idle();
    }
}

bool DecoderState::has_elastic_state() const noexcept {
    return state_slots_ != nullptr || text_kv.has_elastic_qsa_tail();
}

bool DecoderState::has_lane_state(std::uint32_t slot) const noexcept {
    if (state_slots_ && !state_slots_->pool.has_slot(slot)) { return false; }
    if (text_kv.has_elastic_qsa_tail() && !text_kv.has_qsa_tail_slot(slot)) { return false; }
    return true;
}

bool DecoderState::can_acquire_lane_state(std::uint32_t slot) const noexcept {
    if (state_slots_ && !state_slots_->pool.can_acquire(slot)) { return false; }
    if (text_kv.has_elastic_qsa_tail() && !text_kv.can_acquire_qsa_tail_slot(slot)) {
        return false;
    }
    return true;
}

bool DecoderState::try_acquire_lane_state(std::uint32_t slot) {
    const bool had_state = state_slots_ ? state_slots_->pool.has_slot(slot) : true;
    if (state_slots_ && !state_slots_->pool.try_acquire(slot)) { return false; }
    if (text_kv.has_elastic_qsa_tail() && !text_kv.try_acquire_qsa_tail_slot(slot)) {
        if (state_slots_ && !had_state) { state_slots_->pool.release(slot); }
        return false;
    }
    return true;
}

void DecoderState::release_lane_state(std::uint32_t slot) noexcept {
    if (state_slots_) { state_slots_->pool.release(slot); }
    text_kv.release_qsa_tail_slot(slot);
}

std::size_t DecoderState::state_mapped_bytes() const noexcept {
    return (state_slots_ ? state_slots_->pool.mapped_bytes() : 0) +
           text_kv.qsa_tail_mapped_bytes();
}

std::size_t DecoderState::state_peak_bytes() const noexcept {
    return (state_slots_ ? state_slots_->pool.peak_bytes() : 0) + text_kv.qsa_tail_peak_bytes();
}

std::size_t DecoderState::state_reservation_bytes() const noexcept {
    return state_slots_ ? state_slots_->layout.state_reservation_bytes() : 0;
}

void DecoderState::flush_state_releases() {
    if (state_slots_) { state_slots_->pool.flush_releases(); }
    text_kv.flush_qsa_tail_releases();
}

void DecoderState::zero_active_state_slots(cudaStream_t stream) {
    if (!state_slots_) {
        for (Tensor& tensor : linear_attention.conv) {
            CUDA_CHECK(cudaMemsetAsync(tensor.data, 0, tensor.bytes(), stream));
        }
        for (Tensor& tensor : linear_attention.recurrent) {
            CUDA_CHECK(cudaMemsetAsync(tensor.data, 0, tensor.bytes(), stream));
        }
        return;
    }
    if (state_slots_->layout.linear_attention.conv_slot_stride_bytes == 0) {
        for (Tensor& tensor : linear_attention.conv) {
            CUDA_CHECK(cudaMemsetAsync(tensor.data, 0, tensor.bytes(), stream));
        }
    }
    for (std::uint32_t slot = 0; slot < state_slots_->pool.slot_count(); ++slot) {
        if (!state_slots_->pool.has_slot(slot)) { continue; }
        for (std::uint32_t layer = 0; layer < linear_attention.layer_count(); ++layer) {
            if (state_slots_->layout.linear_attention.conv_slot_stride_bytes != 0) {
                const Tensor conv_s =
                    linear_attention.conv_slot(layer, static_cast<std::int32_t>(slot));
                CUDA_CHECK(cudaMemsetAsync(conv_s.data, 0, conv_s.bytes(), stream));
            }
            if (linear_attention.spec.has_recurrent()) {
                const Tensor rec =
                    linear_attention.recurrent_slot(layer, static_cast<std::int32_t>(slot));
                CUDA_CHECK(cudaMemsetAsync(rec.data, 0, rec.bytes(), stream));
            }
        }
        if (!ple.empty() && state_slots_->layout.ple && state_slots_->layout.ple->is_slot_major()) {
            ple.reset_slot(static_cast<std::int32_t>(slot), stream);
        }
    }
}

void DecoderState::copy_state_slot(std::int32_t src, std::int32_t dst, cudaStream_t stream) {
    static const bool trace = std::getenv("LUMENFOLD_ROUND_TRACE") != nullptr;
    if (trace) { std::fprintf(stderr, "round-trace: copy_state_slot %d -> %d\n", src, dst); }
    linear_attention.copy_slot(src, dst, stream);
    if (!ple.empty()) { ple.copy_slot(src, dst, stream); }
    const std::uint32_t qsa_layers = text_kv.qsa_tail_layers();
    if (qsa_layers > 0 && src != dst) {
        const std::int32_t live_rows = text_kv.qsa_tail_slots();
        const auto slot_tensor = [&](std::int32_t slot, std::uint32_t layer) -> Tensor {
            if (slot >= 0 && slot < live_rows) { return text_kv.indexer_tail_slot(layer, slot); }
            if (slot > live_rows) {
                return checkpoint_indexer_tail(static_cast<std::uint32_t>(slot - (live_rows + 1)),
                                               layer);
            }
            return {};
        };
        for (std::uint32_t layer = 0; layer < qsa_layers; ++layer) {
            const Tensor src_t = slot_tensor(src, layer);
            const Tensor dst_t = slot_tensor(dst, layer);
            if (src_t.data != nullptr && dst_t.data != nullptr) {
                CUDA_CHECK(cudaMemcpyAsync(dst_t.data, src_t.data, dst_t.bytes(),
                                           cudaMemcpyDeviceToDevice, stream));
            }
        }
    }
}

void DecoderState::reset_state_slot(std::int32_t slot, cudaStream_t stream) {
    static const bool trace = std::getenv("LUMENFOLD_ROUND_TRACE") != nullptr;
    if (trace) { std::fprintf(stderr, "round-trace: reset_state_slot %d\n", slot); }
    linear_attention.zero_slot(slot, stream);
    if (!ple.empty()) { ple.reset_slot(slot, stream); }
    const std::uint32_t qsa_layers = text_kv.qsa_tail_layers();
    if (qsa_layers > 0) {
        const std::int32_t live_rows = text_kv.qsa_tail_slots();
        if (slot >= 0 && slot < live_rows) {
            if (!text_kv.has_elastic_qsa_tail() ||
                text_kv.has_qsa_tail_slot(static_cast<std::uint32_t>(slot))) {
                for (std::uint32_t layer = 0; layer < qsa_layers; ++layer) {
                    const Tensor t = text_kv.indexer_tail_slot(layer, slot);
                    CUDA_CHECK(cudaMemsetAsync(t.data, 0, t.bytes(), stream));
                }
            }
        } else if (slot > live_rows) {
            const auto lane = static_cast<std::uint32_t>(slot - (live_rows + 1));
            for (std::uint32_t layer = 0; layer < qsa_layers; ++layer) {
                const Tensor t = checkpoint_indexer_tail(lane, layer);
                CUDA_CHECK(cudaMemsetAsync(t.data, 0, t.bytes(), stream));
            }
        }
    }
}

PagedKVCache* DecoderState::mtp_cache() noexcept { return mtp_kv ? &*mtp_kv : nullptr; }

const PagedKVCache* DecoderState::mtp_cache() const noexcept { return mtp_kv ? &*mtp_kv : nullptr; }

} // namespace sinfer::family
