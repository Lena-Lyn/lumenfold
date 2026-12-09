#include "family/impl/runtime/instance.h"
#include "family/impl/runtime/schedule.h"
#include "api/ops/sampled_logprob.h"
#include "family/impl/runtime/workspace_recipe.h"
#include "family/impl/runtime/dspark_round.h"

#include "api/ops/argmax.h"
#include "api/ops/attn_input_proj.h"
#include "api/ops/bidirectional_gqa_attention.h"
#include "api/ops/dflash2.h"
#include "api/ops/embedding.h"
#include "api/ops/kv_cache_append_prefix.h"
#include "api/ops/linear.h"
#include "api/ops/lora_store.h"
#include "api/ops/linear_add.h"
#include "api/ops/linear_pair.h"
#include "api/ops/linear_swiglu.h"
#include "ops/linear/w8/cert_w8_head.h"
#include "ops/linear/w8/w8_q4.h"
#include "family/impl/runtime/suffix_proposer.h"
#include "api/ops/prepare_masked_block.h"
#include "api/ops/prepare_ragged_prefix.h"
#include "api/ops/rmsnorm.h"
#include "api/ops/rope.h"
#include "api/ops/scatter.h"
#include "api/ops/scalar.h"
#include "api/ops/speculative_round.h"
#include "api/ops/swa.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstddef>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace sinfer::ops::detail {

void dflash_apply_suffix_overrides_launch(std::int32_t* drafts, float* draft_chosen_prob,
                                          const std::int32_t* override_tokens,
                                          const std::uint8_t* override_valid,
                                          std::int32_t draft_stride, std::int32_t k,
                                          std::int32_t batch_size, cudaStream_t stream);

} // namespace sinfer::ops::detail

namespace sinfer::family::detail::SINFER_FAMILY_RUNTIME_NS::schedule {
namespace {

/// Whether the drafter's local layers attend causally inside the draft block. A target states it
/// (`Variant::dflash_causal_local`) because it is a property of how that target's published
/// drafters were trained: z-lab's Gemma 4 drafters are causal in their sliding layers, the
/// Qwen 3.5 ones were served symmetric. `LUMENFOLD_DFLASH_CAUSAL_LOCAL=0|1` overrides it, so
/// acceptance can be measured both ways; anything else leaves the target's choice.
template <class V>
bool dflash_causal_local() {
    static const bool value = [] {
        bool causal = false;
        if constexpr (requires { V::dflash_causal_local; }) { causal = V::dflash_causal_local; }
        const char* raw = std::getenv("LUMENFOLD_DFLASH_CAUSAL_LOCAL");
        if (raw != nullptr && raw[0] == '0' && raw[1] == '\0') { causal = false; }
        if (raw != nullptr && raw[0] == '1' && raw[1] == '\0') { causal = true; }
        return causal;
    }();
    return value;
}

/// A DFlash 2 drafter's candidate selector. `LUMENFOLD_DFLASH_SELECTOR=0` takes each
/// position's argmax instead, so the selector's share of acceptance can be measured.
bool dflash_selector_enabled() {
    static const bool value = [] {
        const char* raw = std::getenv("LUMENFOLD_DFLASH_SELECTOR");
        return !(raw != nullptr && raw[0] == '0' && raw[1] == '\0');
    }();
    return value;
}

/// Stochastic top-K draft sampling in DFlash selector walk (with exact residual verification on target).
/// Enabled by default; `LUMENFOLD_DFLASH_SAMPLED_DRAFTS=0` reverts to legacy greedy draft selection.
bool dflash_sampled_drafts_enabled() {
    static const bool value = [] {
        const char* raw = std::getenv("LUMENFOLD_DFLASH_SAMPLED_DRAFTS");
        return !(raw != nullptr && raw[0] == '0' && raw[1] == '\0');
    }();
    return value;
}

struct DraftDistSlab {
    int device_id          = -1;
    const void* key        = nullptr;
    void* base             = nullptr;
    std::size_t cap_bytes  = 0;
    std::size_t probs_off  = 0;
    std::size_t chosen_off = 0;
};

struct DraftDistRegistry {
    std::mutex mu;
    std::vector<DraftDistSlab> entries;
    ~DraftDistRegistry() {
        for (const auto& entry : entries) {
            if (entry.base == nullptr) { continue; }
            int cur = -1;
            if (cudaGetDevice(&cur) != cudaSuccess) { return; }
            if (cur != entry.device_id && cudaSetDevice(entry.device_id) != cudaSuccess) { continue; }
            (void)cudaFree(entry.base);
            if (cur != entry.device_id) { (void)cudaSetDevice(cur); }
        }
    }
};

DraftDistRegistry& draft_dist_registry() {
    static DraftDistRegistry* registry = new DraftDistRegistry();
    return *registry;
}

inline constexpr std::size_t align_dist_256(std::size_t n) {
    return (n + 255u) & ~std::size_t(255u);
}

struct DraftDistViews {
    Tensor ids;
    Tensor probs;
    Tensor chosen;
    bool valid() const {
        return ids.data != nullptr && probs.data != nullptr && chosen.data != nullptr;
    }
};

DraftDistViews acquire_draft_dist_views(const DFlashPersistentState* key, std::int32_t top_k,
                                        std::int32_t k, std::int32_t batch_size,
                                        std::int32_t max_k, std::int32_t max_batch,
                                        bool allocate_ok) {
    if (key == nullptr || top_k <= 0 || k <= 0 || batch_size <= 0 || max_k < k || max_batch < batch_size) {
        return {};
    }
    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess) { return {}; }
    const std::size_t cap_slots  = static_cast<std::size_t>(max_k) * static_cast<std::size_t>(max_batch);
    const std::size_t dist_elems = static_cast<std::size_t>(top_k) * cap_slots;
    const std::size_t probs_off  = align_dist_256(dist_elems * sizeof(std::int32_t));
    const std::size_t chosen_off = probs_off + align_dist_256(dist_elems * sizeof(float));
    const std::size_t need_bytes = chosen_off + align_dist_256(cap_slots * sizeof(float));

    auto& reg = draft_dist_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    DraftDistSlab* found = nullptr;
    for (auto& entry : reg.entries) {
        if (entry.device_id == dev_id && entry.key == key) {
            found = &entry;
            break;
        }
    }
    if (found == nullptr || found->cap_bytes < need_bytes) {
        if (!allocate_ok) { return {}; }
        void* ptr = nullptr;
        CUDA_CHECK(cudaMalloc(&ptr, need_bytes));
        if (found != nullptr) {
            if (found->base != nullptr) { (void)cudaFree(found->base); }
            found->base       = ptr;
            found->cap_bytes  = need_bytes;
            found->probs_off  = probs_off;
            found->chosen_off = chosen_off;
        } else {
            reg.entries.push_back(DraftDistSlab{dev_id, key, ptr, need_bytes, probs_off, chosen_off});
            found = &reg.entries.back();
        }
    }
    auto* base_bytes = static_cast<std::byte*>(found->base);
    return DraftDistViews{
        Tensor(base_bytes, DType::I32, {top_k, k, batch_size}),
        Tensor(base_bytes + found->probs_off, DType::FP32, {top_k, k, batch_size}),
        Tensor(base_bytes + found->chosen_off, DType::FP32, {k, batch_size}),
    };
}

struct SuffixRuntimeSlab {
    static constexpr std::size_t kMaxSlots =
        static_cast<std::size_t>(kDFlashDecodeMaximumDrafts) * kMaximumBatchColumns;

    int device_id          = -1;
    const void* key        = nullptr;
    std::int32_t* d_tokens = nullptr;
    std::uint8_t* d_valid  = nullptr;
    std::int32_t* h_tokens = nullptr;
    std::uint8_t* h_valid  = nullptr;
    cudaEvent_t done_event      = nullptr;
    bool has_event              = false;
    std::size_t gpu_dirty_bytes = 0;
    std::mutex step_mu;
    family::detail::SuffixBatchTracker<static_cast<std::int32_t>(kMaximumBatchColumns),
                                       static_cast<std::int32_t>(kDFlashDecodeMaximumDrafts)>
        tracker;
};

struct SuffixRuntimeRegistry {
    std::mutex mu;
    std::vector<std::unique_ptr<SuffixRuntimeSlab>> entries;
    ~SuffixRuntimeRegistry() {
        for (const auto& entry : entries) {
            if (!entry) { continue; }
            int cur = -1;
            if (cudaGetDevice(&cur) != cudaSuccess) { return; }
            if (cur != entry->device_id && cudaSetDevice(entry->device_id) != cudaSuccess) { continue; }
            if (entry->done_event != nullptr) { (void)cudaEventDestroy(entry->done_event); }
            if (entry->d_tokens != nullptr) { (void)cudaFree(entry->d_tokens); }
            if (entry->d_valid != nullptr) { (void)cudaFree(entry->d_valid); }
            if (entry->h_tokens != nullptr) { (void)cudaFreeHost(entry->h_tokens); }
            if (entry->h_valid != nullptr) { (void)cudaFreeHost(entry->h_valid); }
            if (cur != entry->device_id) { (void)cudaSetDevice(cur); }
        }
    }
};

SuffixRuntimeRegistry& suffix_runtime_registry() {
    // Heap-allocated intentionally so process-exit CUDA teardown cannot race ~SuffixRuntimeRegistry.
    static SuffixRuntimeRegistry* r = new SuffixRuntimeRegistry();
    return *r;
}

SuffixRuntimeSlab* ensure_suffix_slab(DFlashBatchContext& state, bool allocate_ok) {
    int dev_id = 0;
    CUDA_CHECK(cudaGetDevice(&dev_id));
    const void* key = &state.frame;
    auto& reg       = suffix_runtime_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    for (const auto& entry : reg.entries) {
        if (entry && entry->device_id == dev_id && entry->key == key) { return entry.get(); }
    }
    if (!allocate_ok) { return nullptr; }
    auto slab       = std::make_unique<SuffixRuntimeSlab>();
    slab->device_id = dev_id;
    slab->key       = key;
    void* d_tok_raw = nullptr;
    void* d_val_raw = nullptr;
    void* h_tok_raw = nullptr;
    void* h_val_raw = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tok_raw,
                          SuffixRuntimeSlab::kMaxSlots * sizeof(std::int32_t)));
    CUDA_CHECK(cudaMalloc(&d_val_raw,
                          SuffixRuntimeSlab::kMaxSlots * sizeof(std::uint8_t)));
    slab->d_tokens = static_cast<std::int32_t*>(d_tok_raw);
    slab->d_valid  = static_cast<std::uint8_t*>(d_val_raw);
    CUDA_CHECK(cudaMemsetAsync(slab->d_valid, 0, SuffixRuntimeSlab::kMaxSlots,
                               state.execution.device.stream));
    CUDA_CHECK(cudaHostAlloc(&h_tok_raw,
                             SuffixRuntimeSlab::kMaxSlots * sizeof(std::int32_t),
                             cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_val_raw,
                             SuffixRuntimeSlab::kMaxSlots * sizeof(std::uint8_t),
                             cudaHostAllocDefault));
    slab->h_tokens = static_cast<std::int32_t*>(h_tok_raw);
    slab->h_valid  = static_cast<std::uint8_t*>(h_val_raw);
    CUDA_CHECK(cudaEventCreateWithFlags(&slab->done_event, cudaEventDisableTiming));
    SuffixRuntimeSlab* raw = slab.get();
    reg.entries.push_back(std::move(slab));
    return raw;
}

inline void dflash_q4_linear(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    if (!ops::lora_active() && ops::detail::w8_q4_launch(x, w, out, stream)) { return; }
    ops::linear(x, w, out, stream);
}

inline void dflash_q4_linear_add(const Tensor& x, const Weight& w, Tensor& out,
                                 WorkspaceArena& work, cudaStream_t stream) {
    if (!ops::lora_active() && ops::detail::w8_q4_add_launch(x, w, out, stream)) { return; }
    ops::linear_add(x, w, out, work, stream);
}

inline void dflash_q4_swiglu(const Tensor& x, const Weight& w, Tensor& out, WorkspaceArena& work,
                             cudaStream_t stream) {
    if (!ops::lora_active() && ops::detail::w8_q4_swiglu_launch(x, w, out, stream)) { return; }
    ops::linear_swiglu(x, w, out, work, stream);
}

inline void dflash_q4_qkv(const Tensor& x, const Weight& w, Tensor& q, Tensor& k, Tensor& v,
                          cudaStream_t stream) {
    if (!ops::lora_active() && ops::detail::w8_q4_qkv_launch(x, w, q, k, v, stream)) { return; }
    ops::attn_input_proj(x, w, q, k, v, stream);
}

template <class V>
void ensure_draft_dist_buffers(DFlashBatchContext& state) {
    if constexpr (V::supports_dflash) {
        if (family::detail::dflash_suffix_spec_enabled()) { (void)ensure_suffix_slab(state, true); }
        const auto& cfg = state.execution.model.geometry.dflash;
        if (!cfg.has_selector() || !dflash_selector_enabled() || !dflash_sampled_drafts_enabled() ||
            cfg.selector_top_k <= 0) {
            return;
        }
        const std::int32_t max_k     = state.frame.draft_tokens.ne[0];
        const std::int32_t max_batch = state.frame.draft_tokens.ne[1];
        (void)acquire_draft_dist_views(&state.dflash, cfg.selector_top_k, max_k, max_batch, max_k, max_batch, true);
    }
}

void require_dflash_state(const PrefillContext& state) {
    if (state.dflash == nullptr || !state.execution.model.dflash.has_value()) {
        throw std::logic_error("DFlash schedule requires DFlash weights and state");
    }
}

DFlashPersistentState& dflash_state(PrefillContext& state) {
    require_dflash_state(state);
    return *state.dflash;
}

DFlashPersistentState& dflash_state(DFlashBatchContext& state) { return state.dflash; }

DFlashPersistentState& dflash_state(DFlashAppendContext& state) { return state.dflash; }

/// A DSpark target's leaves get the text pool (its draft planes), the per-lane f_rnn and the round's workspace.
template <class Context>
family::DSparkRuntime dspark_runtime(Context& state) {
    DFlashPersistentState& d = dflash_state(state);
    return family::DSparkRuntime{&d.decoder.text_kv, d.dspark_f_rnn, &state.execution.work,
                                 state.execution.device.stream};
}

template <class V>
DFlashFeatureSink prefill_feature_sink_impl(PrefillContext& state,
                                            DFlashFeatureSink::PrefillConsumer consume_prefill) {
    if constexpr (!V::supports_dflash) {
        throw std::logic_error("DFlash feature capture is unavailable for this target");
    } else {
        require_dflash_state(state);
        const auto& config = state.execution.model.geometry.dflash;
        return DFlashFeatureSink{
            .features        = &dflash_state(state).prefill_features,
            .positions       = &dflash_state(state).prefill_positions,
            .layers          = config.target_layers(),
            .consume_prefill = std::move(consume_prefill),
            .stage = state.execution.stage,
            .stream = state.execution.device.stream,
        };
    }
}

template <class V>
DFlashFeatureSink batch_feature_sink_impl(DFlashBatchContext& state, const Tensor& lanes,
                                          const Tensor& valid_columns, std::int32_t width,
                                          std::int32_t batch_size) {
    if constexpr (!V::supports_dflash) {
        throw std::logic_error("DFlash feature capture is unavailable for this target");
    } else {
        const auto& config = state.execution.model.geometry.dflash;
        return DFlashFeatureSink{
            .batch_features      = &dflash_state(state).pending_features,
            .batch_lanes         = &lanes,
            .batch_valid_columns = &valid_columns,
            .batch_width         = width,
            .batch_size          = batch_size,
            .layers              = config.target_layers(),
            .stage = state.execution.stage,
            .stream = state.execution.device.stream,
        };
    }
}

template <class V, class Context>
void append_context_impl(Context& state, const Tensor& features, const Tensor& positions,
                         const Tensor& commit_counts, const Tensor& lanes, const Tensor& table_rows,
                         ops::KVCacheAppendPrefixExecutionEnvelope envelope) {
    if constexpr (!V::supports_dflash) {
        throw std::logic_error("DFlash context append is unavailable for this target");
    } else {
        if (family::dspark_drafter<V>(state.execution.model.geometry)) {
            // DSpark (dspark_round.h): the target's own context append into its draft planes.
            family::dspark_append_if<V>(
                state.execution.model, dspark_runtime(state),
                family::DSparkAppendArgs{features, positions, commit_counts, lanes, table_rows,
                                         envelope.min_count == static_cast<std::uint32_t>(features.ne[1])});
            return;
        }
        const auto& config = state.execution.model.geometry.dflash;
        const std::int32_t width   = features.ne[1];
        const std::int32_t batch   = features.ne[2];
        const std::int32_t columns = width * batch;
        if (width <= 0 || batch <= 0 || features.dtype != DType::BF16 ||
            features.ne[0] != config.feature_rows || features.ne[3] != 1 ||
            positions.dtype != DType::I32 || positions.ne[0] != width || positions.ne[1] != batch ||
            commit_counts.dtype != DType::I32 || commit_counts.ne[0] != batch ||
            lanes.dtype != DType::I32 || lanes.ne[0] != batch || table_rows.dtype != DType::I32 ||
            table_rows.ne[0] != batch) {
            throw std::invalid_argument("DFlash context append inputs are invalid");
        }
        const bool replace_local_window = batch == 1 && width > config.local_capacity;
        if (replace_local_window && (envelope.min_count != static_cast<std::uint32_t>(width) ||
                                     envelope.max_count != static_cast<std::uint32_t>(width))) {
            throw std::invalid_argument(
                "DFlash oversized local append requires an exact full-prefix commit");
        }
        const int local_offset = replace_local_window ? width - config.local_capacity : 0;
        const int local_width  = replace_local_window ? config.local_capacity : width;
        const ops::KVCacheAppendPrefixExecutionEnvelope local_envelope{
            replace_local_window ? static_cast<std::uint32_t>(config.local_capacity)
                                 : envelope.min_count,
            replace_local_window ? static_cast<std::uint32_t>(config.local_capacity)
                                 : envelope.max_count,
        };
        Tensor local_counts = commit_counts;
        if (replace_local_window) {
            if (!state.execution.io.dflash_prefill) {
                throw std::logic_error("DFlash prefill count storage is unavailable");
            }
            local_counts = state.execution.io.dflash_prefill->produced_count;
            ops::set_i32_scalar(local_counts, config.local_capacity,
                                state.execution.device.stream);
        }

        const auto context_roots =
            workspace_recipe::dflash_context(state.execution.work, columns, config);
        Tensor projected = context_roots.projected;
        dflash_q4_linear(features.view({config.feature_rows, columns}),
                         state.execution.model.dflash->feature_projection, projected,
                         state.execution.device.stream);
        Tensor context = context_roots.normalized;
        ops::rmsnorm(projected, state.execution.model.dflash->context_norm, config.rms_epsilon,
                     false, context, state.execution.device.stream);

        for (int layer = 0; layer < config.layers; ++layer) {
            auto layer_scope = state.execution.work.scope();
            const auto& weight =
                state.execution.model.dflash->layers.at(static_cast<std::size_t>(layer));
            const bool local_layer  = layer < config.local_layers;
            const int layer_width   = local_layer ? local_width : width;
            const int layer_columns = layer_width * batch;
            Tensor layer_context    = local_layer && replace_local_window
                                          ? context.slice(1, local_offset, local_width)
                                          : context;
            Tensor layer_positions  = local_layer && replace_local_window
                                          ? positions.slice(0, local_offset, local_width)
                                          : positions;
            auto layer_roots =
                workspace_recipe::dflash_context_layer(state.execution.work, layer_columns, config);
            Tensor key_raw =
                layer_roots.key_raw.view({config.head_dim, config.kv_heads, layer_columns});
            Tensor value =
                layer_roots.value.view({config.head_dim, config.kv_heads, layer_columns});
            Tensor key_flat   = key_raw.view({config.kv_size(), layer_columns});
            Tensor value_flat = value.view({config.kv_size(), layer_columns});
            if (ops::lora_active() ||
                !ops::detail::w8_q4_pair_launch(layer_context, weight.context_key,
                                                weight.context_value, key_flat, value_flat,
                                                state.execution.device.stream)) {
                if (config.kv_size() == 1024 && (config.hidden == 5120 ||
                    (config.hidden == 2048 && config.query_size() == 4096))) {
                    ops::linear_pair(layer_context, weight.context_key, weight.context_value, key_flat,
                                     value_flat, state.execution.device.stream);
                } else {
                    ops::linear_projections(layer_context, {{weight.context_key, key_flat},
                                                            {weight.context_value, value_flat}},
                                            nullptr, state.execution.device.stream);
                }
            }
            Tensor key = layer_roots.key.view({config.head_dim, config.kv_heads, layer_columns});
            ops::rmsnorm(key_raw, weight.key_norm, config.rms_epsilon, false, key,
                         state.execution.device.stream);
            ops::rope(layer_positions.view({layer_columns}), config.head_dim, config.rope_theta,
                      key, state.execution.device.stream);
            Tensor key_batch = key.view({config.head_dim, config.kv_heads, layer_width, batch});
            Tensor value_batch =
                value.view({config.head_dim, config.kv_heads, layer_width, batch});
            Tensor position_batch = layer_positions.view({layer_width, batch});
            if (local_layer) {
                ops::kv_cache_append_prefix(
                    key_batch, value_batch, position_batch, local_counts, lanes, local_envelope,
                    dflash_state(state).local_layer(static_cast<std::uint32_t>(layer)),
                    state.execution.device.stream);
            } else {
                ops::kv_cache_append_prefix(
                    key_batch, value_batch, position_batch, commit_counts, table_rows, envelope,
                    dflash_state(state).full_batch_layer(0), state.execution.device.stream);
            }
        }
    }
}

template <class V>
bool propose_batch_impl(DFlashBatchContext& state, family::DFlashDecodeState& frame,
                        std::int32_t batch_size, std::uint32_t k, DFlashEnvelopes envelopes,
                        Tensor* out_dist_ids = nullptr, Tensor* out_dist_probs = nullptr,
                        Tensor* out_chosen_prob = nullptr) {
    if constexpr (!V::supports_dflash) {
        throw std::logic_error("DFlash proposal is unavailable for this target");
    } else {
        const auto& config = state.execution.model.geometry.dflash;
        if (k == 0 || k >= static_cast<std::uint32_t>(config.block_size)) {
            throw std::invalid_argument("DFlash draft extent exceeds checkpoint block_size");
        }
        const std::int32_t width   = static_cast<std::int32_t>(k) + 1;
        const std::int32_t columns = width * batch_size;
        Tensor anchors             = frame.anchors.slice(0, 0, batch_size);
        Tensor frontiers           = frame.execution_frontiers.slice(0, 0, batch_size);
        Tensor valid_columns       = frame.target_valid_columns.slice(0, 0, batch_size);
        Tensor lanes               = frame.lanes.slice(0, 0, batch_size);
        Tensor full_rows           = frame.dflash_kv_table_rows.slice(0, 0, batch_size);
        Tensor ids                 = frame.proposal_ids.slice(1, 0, batch_size);
        Tensor positions           = frame.proposal_positions.slice(1, 0, batch_size);
        Tensor drafts              = frame.draft_tokens.slice(1, 0, batch_size);

        state.execution.work.reset();
        ops::prepare_masked_block(anchors, frontiers, valid_columns, config.mask_token, ids,
                                  positions, state.execution.device.stream);
        if (family::dspark_drafter<V>(state.execution.model.geometry)) {
            // DSpark (dspark_round.h): the block's positions above are the verify's cache positions; the target's
            // own drafter runs from the anchor at its frontier and writes k drafts.
            family::dspark_propose_if<V>(state.execution.model, dspark_runtime(state),
                                         family::DSparkProposeArgs{anchors, frontiers, lanes, full_rows, drafts,
                                                                   batch_size, static_cast<std::int32_t>(k),
                                                                   frame.sampling});
            return false;
        }
        bool produced_draft_dist = false;
        Tensor residual = state.execution.work.alloc(DType::BF16, {config.hidden, columns});
        if constexpr (requires { &V::dflash_block_embedding; }) {
            // A target whose drafter reads its block through the target's own input embedding (inkling2).
            V::dflash_block_embedding(state.execution.model, ids.view({columns}), residual,
                                      state.execution.device.stream);
        } else {
            ops::embedding(ids.view({columns}), state.execution.model.token_embedding, residual,
                           state.execution.device.stream);
        }

        for (int layer = 0; layer < config.layers; ++layer) {
            const auto& weight =
                state.execution.model.dflash->layers.at(static_cast<std::size_t>(layer));
            {
                auto attention_scope = state.execution.work.scope();
                auto roots =
                    workspace_recipe::dflash_attention(state.execution.work, columns, config);
                auto conv = workspace_recipe::dflash_conv(state.execution.work, columns, config);
                ops::rmsnorm(residual, weight.input_norm, config.rms_epsilon, false, roots.hidden,
                             state.execution.device.stream);
                // DFlash 2: the projections read the normed rows through the block's dynamic
                // convolution, its weights made from those same normed rows.
                Tensor attention_input = roots.hidden;
                if (config.has_conv()) {
                    dflash_q4_linear(roots.hidden, weight.attention_conv_projection, conv.dynamic,
                                     state.execution.device.stream);
                    ops::dflash_conv(roots.hidden, conv.dynamic, weight.attention_conv_base, 0,
                                     width, nullptr, conv.convolved,
                                     state.execution.device.stream);
                    attention_input = conv.convolved;
                }
                Tensor query_raw =
                    roots.query_raw.view({config.head_dim, config.query_heads, columns});
                Tensor key_raw = roots.key_raw.view({config.head_dim, config.kv_heads, columns});
                Tensor value   = roots.value.view({config.head_dim, config.kv_heads, columns});
                Tensor query_flat = query_raw.view({config.query_size(), columns});
                Tensor key_flat   = key_raw.view({config.kv_size(), columns});
                Tensor value_flat = value.view({config.kv_size(), columns});
                dflash_q4_qkv(attention_input, weight.query_key_value, query_flat, key_flat,
                              value_flat, state.execution.device.stream);
                Tensor query = roots.query.view({config.head_dim, config.query_heads, columns});
                Tensor key   = roots.key.view({config.head_dim, config.kv_heads, columns});
                ops::rmsnorm(query_raw, weight.query_norm, config.rms_epsilon, false, query,
                             state.execution.device.stream);
                ops::rmsnorm(key_raw, weight.key_norm, config.rms_epsilon, false, key,
                             state.execution.device.stream);
                ops::rope(positions.view({columns}), config.head_dim, config.rope_theta, query,
                          key, state.execution.device.stream);
                Tensor query_batch =
                    query.view({config.head_dim, config.query_heads, width, batch_size});
                Tensor key_batch =
                    key.view({config.head_dim, config.kv_heads, width, batch_size});
                Tensor value_batch =
                    value.view({config.head_dim, config.kv_heads, width, batch_size});
                Tensor attention_batch = roots.attention.view(
                    {config.head_dim, config.query_heads, width, batch_size});
                if (layer < config.local_layers) {
                    ops::swa(query_batch, key_batch, value_batch, positions, valid_columns, lanes,
                             config.attention_scale,
                             dflash_state(state).local_layer(static_cast<std::uint32_t>(layer)),
                             envelopes.local, state.execution.work, attention_batch,
                             state.execution.device.stream, dflash_causal_local<V>());
                } else {
                    ops::bidirectional_gqa_attention(
                        query_batch, key_batch, value_batch, frontiers, valid_columns, full_rows,
                        config.attention_scale, dflash_state(state).full_batch_layer(0),
                        envelopes.full, state.execution.work, attention_batch,
                        state.execution.device.stream);
                }
                if (config.has_conv()) {
                    // The sublayer's output reaches the residual stream through the same
                    // convolution's second stage.
                    dflash_q4_linear(roots.attention.view({config.query_size(), columns}),
                                     weight.attention_output, conv.projected,
                                     state.execution.device.stream);
                    ops::dflash_conv(conv.projected, conv.dynamic, weight.attention_conv_base, 1,
                                     width, &residual, residual, state.execution.device.stream);
                } else {
                    dflash_q4_linear_add(roots.attention.view({config.query_size(), columns}),
                                         weight.attention_output, residual, state.execution.work,
                                         state.execution.device.stream);
                }
            }
            {
                auto mlp_scope = state.execution.work.scope();
                auto roots = workspace_recipe::dflash_mlp(state.execution.work, columns, config);
                auto conv  = workspace_recipe::dflash_conv(state.execution.work, columns, config);
                ops::rmsnorm(residual, weight.post_attention_norm, config.rms_epsilon, false,
                             roots.hidden, state.execution.device.stream);
                if (config.has_conv()) {
                    dflash_q4_linear(roots.hidden, weight.mlp_conv_projection, conv.dynamic,
                                     state.execution.device.stream);
                    ops::dflash_conv(roots.hidden, conv.dynamic, weight.mlp_conv_base, 0, width,
                                     nullptr, conv.convolved, state.execution.device.stream);
                    dflash_q4_swiglu(conv.convolved, weight.gate_up, roots.intermediate,
                                     state.execution.work, state.execution.device.stream);
                    dflash_q4_linear(roots.intermediate, weight.down, conv.projected,
                                     state.execution.device.stream);
                    ops::dflash_conv(conv.projected, conv.dynamic, weight.mlp_conv_base, 1, width,
                                     &residual, residual, state.execution.device.stream);
                } else {
                    dflash_q4_swiglu(roots.hidden, weight.gate_up, roots.intermediate,
                                     state.execution.work, state.execution.device.stream);
                    dflash_q4_linear_add(roots.intermediate, weight.down, residual,
                                         state.execution.work, state.execution.device.stream);
                }
            }
        }

        Tensor packed = state.execution.work.alloc(
            DType::BF16, {config.hidden, static_cast<std::int32_t>(k) * batch_size});
        const std::size_t element_bytes = dtype_size(DType::BF16);
        const std::size_t row_bytes =
            static_cast<std::size_t>(config.hidden) * static_cast<std::size_t>(k) * element_bytes;
        const std::size_t source_pitch =
            static_cast<std::size_t>(config.hidden) * width * element_bytes;
        const auto* source = static_cast<const std::byte*>(residual.data) +
                             static_cast<std::size_t>(config.hidden) * element_bytes;
        CUDA_CHECK(cudaMemcpy2DAsync(packed.data, row_bytes, source, source_pitch, row_bytes,
                                     static_cast<std::size_t>(batch_size), cudaMemcpyDeviceToDevice,
                                     state.execution.device.stream));
        Tensor proposal_hidden = state.execution.work.alloc(
            DType::BF16, {config.hidden, static_cast<std::int32_t>(k) * batch_size});
        ops::rmsnorm(packed, state.execution.model.dflash->final_norm, config.rms_epsilon, false,
                     proposal_hidden, state.execution.device.stream);
        Tensor flat_drafts = drafts.view({static_cast<std::int32_t>(k) * batch_size});
        if (config.has_selector() && dflash_selector_enabled()) {
            // DFlash 2: each position's best `selector_top_k` draft logits, walked left to right
            // with a pair score through the selector's codebooks.
            const auto proposals = static_cast<std::int32_t>(k) * batch_size;
            const bool full      = state.execution.proposal_head == ProposalHead::Full;
            if (!full && !state.execution.model.optimized_proposal.has_value()) {
                throw std::logic_error("optimized DFlash proposal head is unavailable");
            }
            const auto rows   = full ? state.execution.model.geometry.output_rows
                                     : state.execution.model.geometry.draft_vocab;
            const auto domain = full ? state.execution.model.geometry.token_domain
                                     : state.execution.model.geometry.draft_vocab;
            Tensor logits = state.execution.work.alloc(DType::BF16, {rows, proposals});
            ops::linear(proposal_hidden,
                        full ? state.execution.model.output_head
                             : state.execution.model.optimized_proposal->head,
                        logits, state.execution.device.stream);
            auto selector = workspace_recipe::dflash_selector(state.execution.work, proposals, config);
            ops::dflash_select_top_k(logits, domain, selector.ids, selector.values,
                                     state.execution.device.stream);
            if (!full) {
                Tensor candidates = selector.ids.view({config.selector_top_k * proposals});
                ops::proposal_remap_token_ids(
                    candidates,
                    static_cast<const std::int32_t*>(
                        state.execution.model.optimized_proposal->token_ids.data),
                    state.execution.model.geometry.draft_vocab, state.execution.device.stream);
            }
            dflash_q4_linear(proposal_hidden, state.execution.model.dflash->selector_projection,
                             selector.hidden, state.execution.device.stream);
            DraftDistViews dist{};
            if (dflash_sampled_drafts_enabled() && out_dist_ids != nullptr && out_dist_probs != nullptr &&
                out_chosen_prob != nullptr && frame.sampling != nullptr) {
                dist = acquire_draft_dist_views(&state.dflash, config.selector_top_k,
                                                static_cast<std::int32_t>(k), batch_size,
                                                frame.draft_tokens.ne[0], frame.draft_tokens.ne[1], false);
            }
            if (dist.valid()) {
                ops::dflash_select_walk(anchors, selector.ids, selector.values, selector.hidden,
                                        state.execution.model.dflash->predecessor_codebook,
                                        state.execution.model.dflash->successor_codebook,
                                        static_cast<std::int32_t>(k), flat_drafts,
                                        state.execution.device.stream, &frontiers, frame.sampling,
                                        &dist.ids, &dist.probs, &dist.chosen);
                *out_dist_ids       = dist.ids;
                *out_dist_probs     = dist.probs;
                *out_chosen_prob    = dist.chosen;
                produced_draft_dist = true;
            } else {
                ops::dflash_select_walk(anchors, selector.ids, selector.values, selector.hidden,
                                        state.execution.model.dflash->predecessor_codebook,
                                        state.execution.model.dflash->successor_codebook,
                                        static_cast<std::int32_t>(k), flat_drafts,
                                        state.execution.device.stream);
            }
        } else if (state.execution.proposal_head == ProposalHead::Full) {
            Tensor logits = state.execution.work.alloc(
                DType::BF16, {state.execution.model.geometry.output_rows,
                              static_cast<std::int32_t>(k) * batch_size});
            ops::ScopedCertW8Head cert_head(
                nullptr, state.execution.model.geometry.token_domain, batch_size,
                static_cast<std::int32_t>(k), true);
            ops::linear(proposal_hidden, state.execution.model.output_head, logits,
                        state.execution.device.stream);
            ops::argmax(logits, flat_drafts, state.execution.model.geometry.token_domain,
                        state.execution.device.stream);
        } else {
            if (!state.execution.model.optimized_proposal.has_value()) {
                throw std::logic_error("optimized DFlash proposal head is unavailable");
            }
            const auto& proposal = *state.execution.model.optimized_proposal;
            Tensor logits        = state.execution.work.alloc(
                DType::BF16, {state.execution.model.geometry.draft_vocab, static_cast<std::int32_t>(k) * batch_size});
            ops::linear(proposal_hidden, proposal.head, logits, state.execution.device.stream);
            ops::argmax(logits, flat_drafts, state.execution.model.geometry.draft_vocab, state.execution.device.stream);
            ops::proposal_remap_token_ids(flat_drafts,
                                          static_cast<const std::int32_t*>(proposal.token_ids.data),
                                          state.execution.model.geometry.draft_vocab, state.execution.device.stream);
        }
        state.execution.work.reset();
        return produced_draft_dist;
    }
}

auto dflash_decode_batch_body(DFlashBatchContext& state, std::int32_t batch_size, std::uint32_t k,
                              DFlashEnvelopes envelopes,
                              ops::GqaExecutionEnvelope target_envelope) {
    return [&state, batch_size, k, envelopes, target_envelope] {
        if (batch_size <= 0 || batch_size > static_cast<std::int32_t>(kMaximumBatchColumns) ||
            k > kDFlashDecodeMaximumDrafts) {
            throw std::logic_error("DFlash decode batch state is incomplete");
        }
        family::DFlashDecodeState& frame = state.frame;
        const std::int32_t width          = static_cast<std::int32_t>(k) + 1;
        CUDA_CHECK(cudaMemcpyAsync(frame.ingress.data, &state.host_ingress,
                                   sizeof(family::DFlashDecodeIngress), cudaMemcpyHostToDevice,
                                   state.execution.device.stream));

        Tensor anchors          = frame.anchors.slice(0, 0, batch_size);
        Tensor frontiers        = frame.execution_frontiers.slice(0, 0, batch_size);
        Tensor context_starts   = frame.context_frontiers.slice(0, 0, batch_size);
        Tensor extents          = frame.proposal_extents.slice(0, 0, batch_size);
        Tensor valid_columns    = frame.target_valid_columns.slice(0, 0, batch_size);
        Tensor text_rows        = frame.text_kv_table_rows.slice(0, 0, batch_size);
        Tensor dflash_rows      = frame.dflash_kv_table_rows.slice(0, 0, batch_size);
        Tensor lanes            = frame.lanes.slice(0, 0, batch_size);
        Tensor append_positions = frame.append_positions.slice(1, 0, batch_size);
        Tensor append_counts    = frame.append_counts.slice(0, 0, batch_size);
        Tensor drafts           = frame.draft_tokens.slice(1, 0, batch_size);
        Tensor verify_ids       = frame.verify_ids.slice(1, 0, batch_size);
        Tensor target_positions = frame.proposal_positions.slice(1, 0, batch_size);
        Tensor target_rope      = frame.target_rope_positions.slice(1, 0, batch_size);
        Tensor target_tokens    = frame.target_argmax.slice(1, 0, batch_size);
        Tensor target_logits    = frame.target_logits.slice(2, 0, batch_size);
        Tensor target_hidden    = frame.target_hidden.slice(2, 0, batch_size);
        Tensor selected_hidden  = frame.target_continuation_hidden.slice(1, 0, batch_size);
        Tensor licensed_tokens  = frame.licensed_tokens.slice(1, 0, batch_size);
        Tensor licensed_counts  = frame.licensed_counts.slice(0, 0, batch_size);
        Tensor accepted         = frame.accepted_drafts.slice(0, 0, batch_size);

        state.execution.work.reset();
        const auto& stage = state.execution.stage;
        // DSpark on a pipeline (dspark_round.h): the drafter stage appended this round's context and proposed its
        // drafts before the first stage launched (dflash_pipeline_propose); no stage appends here. Every other
        // target (and DSpark on one card) appends as before.
        const bool dspark_split =
            family::dspark_drafter<Variant>(state.execution.model.geometry) && stage.features != nullptr;
        if (!dspark_split) {
            Tensor compact_features = state.execution.work.alloc(
                DType::BF16, {state.execution.model.geometry.dflash.feature_rows,
                              frame.append_positions.ne[0], batch_size});
            ops::prepare_ragged_prefix(dflash_state(state).pending_features, lanes, context_starts,
                                       frontiers, compact_features, append_positions, append_counts,
                                       state.execution.device.stream);
            append_context_impl<Variant>(state, compact_features, append_positions, append_counts,
                                         lanes, dflash_rows,
                                         {0, static_cast<std::uint32_t>(frame.append_positions.ne[0])});
        }

        const auto metadata = stage.residual_bytes +
            static_cast<std::size_t>(state.execution.model.geometry.dflash.feature_rows) * sizeof(std::uint16_t);
        const auto stream = state.execution.device.stream;
        Tensor draft_dist_ids;
        Tensor draft_dist_probs;
        Tensor draft_chosen_prob;
        if (stage.features && stage.first > 0) {
            const auto* packet = static_cast<const std::byte*>(stage.import_pinned);
            CUDA_CHECK(cudaMemcpy2DAsync(verify_ids.data, sizeof(std::int32_t), packet + metadata,
                stage.column_bytes, sizeof(std::int32_t), width * batch_size, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpy2DAsync(target_positions.data, sizeof(std::int32_t),
                packet + metadata + sizeof(std::int32_t), stage.column_bytes, sizeof(std::int32_t),
                width * batch_size, cudaMemcpyHostToDevice, stream));
            if (k > 0) {
                CUDA_CHECK(cudaMemcpy2DAsync(drafts.data, drafts.nb[1],
                                             static_cast<const std::int32_t*>(verify_ids.data) + 1,
                                             verify_ids.nb[1], k * sizeof(std::int32_t), batch_size,
                                             cudaMemcpyDeviceToDevice, stream));
            }
        } else if (k == 0) {
            CUDA_CHECK(cudaMemcpyAsync(verify_ids.data, anchors.data, anchors.bytes(),
                                       cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(target_positions.data, frontiers.data, frontiers.bytes(),
                                       cudaMemcpyDeviceToDevice, stream));
        } else if (dspark_split) {
            // The first stage of a DSpark pipeline: the drafter stage's verify ids and positions (the fields the
            // boundary packet carries to the later stages), from the pinned draft import the driver filled.
            if (stage.draft_import_pinned == nullptr) {
                throw std::logic_error("DSpark pipeline stage has no draft import");
            }
            const auto* imported = static_cast<const std::int32_t*>(stage.draft_import_pinned);
            const auto count     = static_cast<std::size_t>(width) * static_cast<std::size_t>(batch_size);
            CUDA_CHECK(cudaMemcpyAsync(verify_ids.data, imported, count * sizeof(std::int32_t),
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(target_positions.data, imported + kDSparkDraftImportStride,
                                       count * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpy2DAsync(drafts.data, drafts.nb[1],
                                         static_cast<const std::int32_t*>(verify_ids.data) + 1,
                                         verify_ids.nb[1], k * sizeof(std::int32_t), batch_size,
                                         cudaMemcpyDeviceToDevice, stream));
        } else {
            if (!propose_batch_impl<Variant>(state, frame, batch_size, k, envelopes,
                                             &draft_dist_ids, &draft_dist_probs, &draft_chosen_prob)) {
                draft_dist_ids    = Tensor{};
                draft_dist_probs  = Tensor{};
                draft_chosen_prob = Tensor{};
            }
            if (k > 0 && family::detail::dflash_suffix_spec_enabled()) {
                if (const SuffixRuntimeSlab* suffix = ensure_suffix_slab(state, false)) {
                    ops::detail::dflash_apply_suffix_overrides_launch(
                        static_cast<std::int32_t*>(drafts.data),
                        draft_chosen_prob.data != nullptr
                            ? static_cast<float*>(draft_chosen_prob.data)
                            : nullptr,
                        suffix->d_tokens, suffix->d_valid,
                        static_cast<std::int32_t>(drafts.nb[1] / sizeof(std::int32_t)),
                        static_cast<std::int32_t>(k), batch_size, stream);
                }
            }
            // frame.sampling: the reply-phase draft cut (speculative_prepare_verify_ids).
            ops::speculative_prepare_verify_ids(anchors, drafts, extents, verify_ids, stream, frame.sampling);
        }

        TextContext card(state.execution.device, state.execution.model, state.execution.work, {},
                         state.execution.linear_attention, state.execution.io,
                         state.execution.prefill_hidden, state.execution.prefill_chunk, 0, {},
                         &state.text_cache);
        card.set_ple_state(state.execution.ple);
        card.set_stage(state.execution.stage);
        DFlashFeatureSink sink =
            batch_feature_sink_impl<Variant>(state, lanes, valid_columns, width, batch_size);
        Tensor adapter_columns = ops::speculative_lora_columns(frame.lora_slots, frame.lora_columns,
            width, batch_size, stream);
        target_verify_accept(state.execution, state.continuation_hidden_store, card,
                             TargetVerifyFrameView{
                                 .ids             = verify_ids,
                                 .cache_positions = target_positions,
                                 .rope_positions  = target_rope,
                                 .valid_columns   = valid_columns,
                                 .kv_table_rows   = text_rows,
                                 .lanes           = lanes,
                                 .target_hidden   = target_hidden,
                                 .target_logits   = target_logits,
                                 .target_tokens   = target_tokens,
                                 .drafts          = drafts,
                                 .current_extents = extents,
                                 .frontiers       = frontiers,
                                 .anchors         = anchors,
                                 .licensed_tokens = licensed_tokens,
                                 .licensed_counts = licensed_counts,
                                 .accepted_drafts = accepted,
                                 .selected_hidden = selected_hidden,
                                 .replay_records  = state.execution.replay_records,
                                 .sampling        = frame.sampling,
                                 .feature_sink      = &sink,
                                 .lora_columns      = adapter_columns,
                                 .draft_dist_ids    = draft_dist_ids,
                                 .draft_dist_probs  = draft_dist_probs,
                                 .draft_chosen_prob = draft_chosen_prob,
                             },
                             target_envelope, state.mixed_target);
        if (stage.features) {
            auto* packet = static_cast<std::byte*>(stage.export_pinned);
            CUDA_CHECK(cudaMemcpy2DAsync(packet + metadata, stage.column_bytes,
                verify_ids.data, sizeof(std::int32_t), sizeof(std::int32_t), width * batch_size,
                cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpy2DAsync(packet + metadata + sizeof(std::int32_t), stage.column_bytes,
                target_positions.data, sizeof(std::int32_t), sizeof(std::int32_t), width * batch_size,
                cudaMemcpyDeviceToHost, stream));
        }
        auto* scores = reinterpret_cast<RawTokenScores*>(static_cast<std::byte*>(frame.egress.data) +
            offsetof(family::DFlashDecodeEgress, scores));
        ops::score_logprobs_device(target_logits, licensed_tokens, state.execution.model.geometry.token_domain,
            frame.sampling, scores, state.execution.device.stream, width, static_cast<const int*>(licensed_counts.data));
        CUDA_CHECK(cudaMemcpyAsync(&state.host_egress, frame.egress.data,
                                   offsetof(family::DFlashDecodeEgress, scores) + batch_size * width * sizeof(RawTokenScores), cudaMemcpyDeviceToHost,
                                   state.execution.device.stream));
    };
}

} // namespace

DFlashFeatureSink dflash_feature_sink(PrefillContext& state,
                                      DFlashFeatureSink::PrefillConsumer consume_prefill) {
    return prefill_feature_sink_impl<Variant>(state, std::move(consume_prefill));
}

void dflash_append_context(DFlashAppendContext& state, const Tensor& features,
                           const Tensor& positions, const Tensor& commit_counts,
                           const Tensor& lanes, const Tensor& table_rows,
                           ops::KVCacheAppendPrefixExecutionEnvelope envelope) {
    append_context_impl<Variant>(state, features, positions, commit_counts, lanes, table_rows,
                                 envelope);
}

void dflash_append_context(PrefillContext& state, const Tensor& features, const Tensor& positions,
                           const Tensor& commit_counts, const Tensor& lanes,
                           const Tensor& table_rows,
                           ops::KVCacheAppendPrefixExecutionEnvelope envelope) {
    append_context_impl<Variant>(state, features, positions, commit_counts, lanes, table_rows,
                                 envelope);
}

void capture_dflash_decode_batch(DFlashBatchContext& state, std::int32_t batch_size,
                                 std::uint32_t k, DFlashEnvelopes envelopes,
                                 ops::GqaExecutionEnvelope target_envelope,
                                 DecodeGraphDefinition& definition) {
    ensure_draft_dist_buffers<Variant>(state);
    auto body = dflash_decode_batch_body(state, batch_size, k, envelopes, target_envelope);
    capture_graph(state, definition, body);
}

void dflash_decode_batch(DFlashBatchContext& state, std::int32_t batch_size, std::uint32_t k,
                         DFlashEnvelopes envelopes, ops::GqaExecutionEnvelope target_envelope,
                         DecodeGraphExecutable* executable) {
    ensure_draft_dist_buffers<Variant>(state);
    const auto& stage        = state.execution.stage;
    const bool primary_stage = !stage.features || stage.first == 0;
    SuffixRuntimeSlab* suffix =
        (primary_stage && family::detail::dflash_suffix_spec_enabled())
            ? ensure_suffix_slab(state, true)
            : nullptr;
    if (suffix != nullptr && batch_size > 0 &&
        batch_size <= static_cast<std::int32_t>(kMaximumBatchColumns) &&
        k <= kDFlashDecodeMaximumDrafts) {
        std::lock_guard<std::mutex> slab_lock(suffix->step_mu);
        bool host_idle = true;
        if (suffix->has_event) {
            const cudaError_t q = cudaEventQuery(suffix->done_event);
            if (q == cudaSuccess) {
                suffix->has_event = false;
                suffix->tracker.commit_previous_egress(
                    state.host_egress.licensed_counts.data(),
                    state.host_egress.licensed_tokens.data());
            } else {
                if (q != cudaErrorNotReady) {
                    (void)cudaGetLastError();
                    suffix->has_event = false;
                }
                host_idle = false;
                suffix->tracker.cancel_pending();
                if (suffix->gpu_dirty_bytes > 0) {
                    CUDA_CHECK(cudaMemsetAsync(suffix->d_valid, 0, suffix->gpu_dirty_bytes,
                                               state.execution.device.stream));
                    suffix->gpu_dirty_bytes = 0;
                }
            }
        }
        if (host_idle) {
            bool any_real_row = false;
            for (std::int32_t r = 0; r < batch_size; ++r) {
                if (state.host_ingress.execution_frontiers[static_cast<std::size_t>(r)] > 0) {
                    any_real_row = true;
                    break;
                }
            }
            if (any_real_row) {
                const auto& sampling     = state.host_ingress.sampling;
                const auto is_suppressed = [&](std::int32_t row, std::int32_t /*col*/,
                                               std::int32_t tok) -> bool {
                    const ops::SamplingConfig& cfg = sampling[static_cast<std::size_t>(row)];
                    const int nsup                 = std::max(
                        0, std::min<int>(cfg.suppressed_count, ops::SamplingConfig::kMaxSuppressed));
                    for (int s = 0; s < nsup; ++s) {
                        if (cfg.suppressed[s] == tok) { return true; }
                    }
                    return false;
                };
                const bool any_override = suffix->tracker.prepare_round(
                    batch_size, static_cast<std::int32_t>(k), state.host_ingress.lanes.data(),
                    state.host_ingress.execution_frontiers.data(),
                    state.host_ingress.context_frontiers.data(),
                    state.host_ingress.anchors.data(), state.host_ingress.proposal_extents.data(),
                    family::detail::dflash_suffix_min_match(), is_suppressed, suffix->h_tokens,
                    suffix->h_valid);
                if (k > 0) {
                    const std::size_t count =
                        static_cast<std::size_t>(k) * static_cast<std::size_t>(batch_size);
                    if (any_override) {
                        CUDA_CHECK(cudaMemcpyAsync(suffix->d_tokens, suffix->h_tokens,
                                                   count * sizeof(std::int32_t),
                                                   cudaMemcpyHostToDevice,
                                                   state.execution.device.stream));
                        CUDA_CHECK(cudaMemcpyAsync(suffix->d_valid, suffix->h_valid,
                                                   count * sizeof(std::uint8_t),
                                                   cudaMemcpyHostToDevice,
                                                   state.execution.device.stream));
                        if (suffix->gpu_dirty_bytes > count) {
                            CUDA_CHECK(cudaMemsetAsync(suffix->d_valid + count, 0,
                                                       suffix->gpu_dirty_bytes - count,
                                                       state.execution.device.stream));
                        }
                        suffix->gpu_dirty_bytes = count;
                    } else if (suffix->gpu_dirty_bytes > 0) {
                        CUDA_CHECK(cudaMemsetAsync(suffix->d_valid, 0, suffix->gpu_dirty_bytes,
                                                   state.execution.device.stream));
                        suffix->gpu_dirty_bytes = 0;
                    }
                } else if (suffix->gpu_dirty_bytes > 0) {
                    CUDA_CHECK(cudaMemsetAsync(suffix->d_valid, 0, suffix->gpu_dirty_bytes,
                                               state.execution.device.stream));
                    suffix->gpu_dirty_bytes = 0;
                }
            } else {
                suffix->tracker.cancel_pending();
                if (suffix->gpu_dirty_bytes > 0) {
                    CUDA_CHECK(cudaMemsetAsync(suffix->d_valid, 0, suffix->gpu_dirty_bytes,
                                               state.execution.device.stream));
                    suffix->gpu_dirty_bytes = 0;
                }
            }
        }
    }
    auto body = dflash_decode_batch_body(state, batch_size, k, envelopes, target_envelope);
    run_prepared(state, executable, body);
    if (suffix != nullptr && batch_size > 0 &&
        batch_size <= static_cast<std::int32_t>(kMaximumBatchColumns) &&
        k <= kDFlashDecodeMaximumDrafts) {
        std::lock_guard<std::mutex> slab_lock(suffix->step_mu);
        bool any_real_row = false;
        for (std::int32_t r = 0; r < batch_size; ++r) {
            if (state.host_ingress.execution_frontiers[static_cast<std::size_t>(r)] > 0) {
                any_real_row = true;
                break;
            }
        }
        if (any_real_row) {
            CUDA_CHECK(cudaEventRecord(suffix->done_event, state.execution.device.stream));
            suffix->has_event = true;
        }
    }
}

void dflash_pipeline_propose(DFlashBatchContext& state, std::int32_t batch_size, std::uint32_t k,
                             DFlashEnvelopes envelopes, void* draft_export) {
    if constexpr (!family::dspark_capable<Variant>()) {
        (void)state; (void)batch_size; (void)k; (void)envelopes; (void)draft_export;
        throw std::logic_error("only a DSpark target proposes ahead of a pipeline round");
    } else {
        if (!family::dspark_drafter<Variant>(state.execution.model.geometry)) {
            throw std::logic_error("only a DSpark drafter proposes ahead of a pipeline round");
        }
        // The first half of dflash_decode_batch_body, run eagerly on the drafter stage before the round's first stage
        // launches: the ingress, the context append of the lanes' pending columns, the proposal and the verify ids.
        // The same ops on the same inputs as the single-card body; the verify half then skips them (dspark_split).
        if (batch_size <= 0 || batch_size > static_cast<std::int32_t>(kMaximumBatchColumns) ||
            k > kDFlashDecodeMaximumDrafts || draft_export == nullptr) {
            throw std::logic_error("DSpark pipeline proposal state is incomplete");
        }
        family::DFlashDecodeState& frame = state.frame;
        const std::int32_t width          = static_cast<std::int32_t>(k) + 1;
        const auto stream                 = state.execution.device.stream;
        CUDA_CHECK(cudaMemcpyAsync(frame.ingress.data, &state.host_ingress, sizeof(family::DFlashDecodeIngress),
                                   cudaMemcpyHostToDevice, stream));
        Tensor anchors          = frame.anchors.slice(0, 0, batch_size);
        Tensor frontiers        = frame.execution_frontiers.slice(0, 0, batch_size);
        Tensor context_starts   = frame.context_frontiers.slice(0, 0, batch_size);
        Tensor extents          = frame.proposal_extents.slice(0, 0, batch_size);
        Tensor dflash_rows      = frame.dflash_kv_table_rows.slice(0, 0, batch_size);
        Tensor lanes            = frame.lanes.slice(0, 0, batch_size);
        Tensor append_positions = frame.append_positions.slice(1, 0, batch_size);
        Tensor append_counts    = frame.append_counts.slice(0, 0, batch_size);
        Tensor drafts           = frame.draft_tokens.slice(1, 0, batch_size);
        Tensor verify_ids       = frame.verify_ids.slice(1, 0, batch_size);
        Tensor target_positions = frame.proposal_positions.slice(1, 0, batch_size);

        state.execution.work.reset();
        Tensor compact_features = state.execution.work.alloc(
            DType::BF16, {state.execution.model.geometry.dflash.feature_rows, frame.append_positions.ne[0], batch_size});
        ops::prepare_ragged_prefix(dflash_state(state).pending_features, lanes, context_starts, frontiers,
                                   compact_features, append_positions, append_counts, stream);
        append_context_impl<Variant>(state, compact_features, append_positions, append_counts, lanes, dflash_rows,
                                     {0, static_cast<std::uint32_t>(frame.append_positions.ne[0])});
        if (k == 0) { return; } // nothing proposed: every stage verifies the anchor at its frontier
        propose_batch_impl<Variant>(state, frame, batch_size, k, envelopes);
        // The exported verify ids carry the reply-phase draft cut to the verifying stage: past the cut it verifies
        // the anchor, so a drafted close never reaches its accept as a draft.
        ops::speculative_prepare_verify_ids(anchors, drafts, extents, verify_ids, stream, frame.sampling);
        const auto count = static_cast<std::size_t>(width) * static_cast<std::size_t>(batch_size);
        auto* out        = static_cast<std::int32_t*>(draft_export);
        CUDA_CHECK(cudaMemcpyAsync(out, verify_ids.data, count * sizeof(std::int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(out + kDSparkDraftImportStride, target_positions.data, count * sizeof(std::int32_t),
                                   cudaMemcpyDeviceToHost, stream));
    }
}

} // namespace sinfer::family::detail::SINFER_FAMILY_RUNTIME_NS::schedule
