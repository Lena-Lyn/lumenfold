#include "family/impl/runtime/instance.h"
#include "family/impl/runtime/schedule.h"
#include "family/impl/adaptive_dflash.h"
#include "family/impl/dflash_profiles.h"
#include "api/ops/sampled_logprob.h"
#include "family/impl/runtime/workspace_recipe.h"
#include "family/impl/runtime/dspark_round.h"

#include "api/ops/argmax.h"
#include "api/ops/attn_input_proj.h"
#include "api/ops/bidirectional_gqa_attention.h"
#include "api/ops/dflash2.h"
#include "api/ops/directional_ablate.h"
#include "ops/launcher/dflash2.h"
#include "api/ops/embedding.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <thread>
#if defined(__x86_64__)
#include <immintrin.h>
#endif
#include "api/ops/kv_cache_append_prefix.h"
#include "api/ops/qsa_indexer.h"
#include "core/gdn_replay_records.h"
#include "api/ops/linear.h"
#include "api/ops/lora_store.h"
#include "api/ops/linear_add.h"
#include "api/ops/linear_pair.h"
#include "api/ops/linear_swiglu.h"
#include "core/decode_graph.h"
#include "core/elastic_kv_region.h"
#include "ops/common/sampling_workspace.h"
#include "ops/linear/bf16/bf16_cublaslt.h"
#include "ops/linear/fp8/fp8_cublaslt.h"
#include "ops/linear/nvfp4/nvfp4_cublaslt.h"
#include "ops/linear/nvfp4/nvfp4_dispatch.h"
#include "ops/linear/nvfp4/nvfp4_window_gemm.h"
#include "ops/launcher/dflash_io.h"
#include "ops/linear/marlin/marlin_plane.h"
#include "ops/linear/w8/cert_w8_head.h"
#include "ops/linear/w8/w8_dispatch.h"
#include "ops/linear/w8/w8_q4.h"
#include "family/impl/runtime/suffix_proposer.h"
#include "api/ops/prepare_masked_block.h"
#include "api/ops/prepare_ragged_prefix.h"
#include "api/ops/qk_norm_rope.h"
#include "api/ops/residual_add.h"
#include "api/ops/rmsnorm.h"
#include "api/ops/rope.h"
#include "api/ops/scatter.h"
#include "api/ops/scalar.h"
#include "api/ops/silu_mul.h"
#include "api/ops/speculative_round.h"
#include "api/ops/swa.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace sinfer::ops::detail {

void dflash_conv_rmsnorm_launch(const Tensor& input, const Tensor& dynamic, const Tensor& base,
                                const Tensor& norm_weight, float rms_eps, std::int32_t stage,
                                std::int32_t width, Tensor& residual, Tensor& norm_out,
                                std::int32_t groups, cudaStream_t stream);

void dflash_conv_rmsnorm_launch(const Tensor& input, const Tensor& dynamic, const Tensor& base,
                                const Tensor& norm_weight, float rms_eps, std::int32_t stage,
                                std::int32_t width, Tensor& residual, Tensor& norm_out,
                                std::int32_t groups, cudaStream_t stream,
                                const Tensor* abl_vec, float abl_strength);

void dflash_apply_suffix_overrides_launch(std::int32_t* drafts, float* draft_chosen_prob,
                                          const std::int32_t* override_tokens,
                                          const std::uint8_t* override_valid,
                                          std::int32_t draft_stride, std::int32_t k,
                                          std::int32_t batch_size, cudaStream_t stream);

void speculative_round_set_tier_hint(int tier) noexcept;
int speculative_round_get_tier_hint() noexcept;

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
inline int dflash_ablation_align_mode() noexcept {
    static const int mode = [] {
        const char* raw = std::getenv("LUMENFOLD_DFLASH_ABLATION_ALIGN");
        if (raw == nullptr || *raw == '\0') { return 1; }
        return std::atoi(raw);
    }();
    return mode;
}

template <class ModelT>
inline const Tensor* dflash_target_ablation_vec(const ModelT& model, std::size_t layer_idx,
                                                float& out_strength) noexcept {
    out_strength = 0.0F;
    if constexpr (requires {
                      model.full_layers.back().post_mixer.ablation_vector;
                      model.full_layers.back().post_mixer.ablation_strength;
                  }) {
        if (model.full_layers.empty()) { return nullptr; }
        const std::size_t idx = std::min(layer_idx, model.full_layers.size() - 1);
        const auto& pm        = model.full_layers[idx].post_mixer;
        if (pm.ablation_vector.data != nullptr && pm.ablation_strength != 0.0F) {
            out_strength = pm.ablation_strength;
            return &pm.ablation_vector;
        }
    }
    return nullptr;
}

bool dflash_selector_enabled() {
    static const bool value = [] {
        const char* raw = std::getenv("LUMENFOLD_DFLASH_SELECTOR");
        return !(raw != nullptr && raw[0] == '0' && raw[1] == '\0');
    }();
    return value;
}

/// Stochastic top-K draft sampling in DFlash selector walk (with exact residual verification on target).
/// Enabled by default; `LUMENFOLD_DFLASH_SAMPLED_DRAFTS=0` reverts to legacy greedy draft selection.
inline std::atomic<std::uint64_t>& dflash_eager_fallback_count() noexcept {
    static std::atomic<std::uint64_t> counter{0};
    return counter;
}
inline std::atomic<std::uint64_t>& dflash_graph_eviction_count() noexcept {
    static std::atomic<std::uint64_t> counter{0};
    return counter;
}
bool dflash_sampled_drafts_enabled() {
    static const bool value = [] {
        const char* raw = std::getenv("LUMENFOLD_DFLASH_SAMPLED_DRAFTS");
        return !(raw != nullptr && raw[0] == '0' && raw[1] == '\0');
    }();
    return value;
}

float dflash_runtime_draw_temp_scale() noexcept {
    static const float scale = [] {
        const float def = dflash_sampled_drafts_enabled() ? 1.0F : 0.0F;
        const char* raw = std::getenv("LUMENFOLD_DFLASH_DRAW_TEMP_SCALE");
        if (raw == nullptr || raw[0] == '\0') { return def; }
        char* end          = nullptr;
        const float parsed = std::strtof(raw, &end);
        if (end == raw || !std::isfinite(parsed) || parsed < 0.0F) { return def; }
        return parsed;
    }();
    return scale;
}

/// Online GPU-timing-driven solo verify window adaptation (`SoloDraftPolicy`).
/// Enabled by default; `LUMENFOLD_DFLASH_SOLO_ADAPTIVE=0` holds the verify width fixed at `k + 1`
/// for bit-exact repeatability across turns in equivalence tests.
bool dflash_solo_adaptive_enabled() {
    static const bool value = [] {
        const char* raw = std::getenv("LUMENFOLD_DFLASH_SOLO_ADAPTIVE");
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

struct DraftDistRetired {
    int device_id = -1;
    void* base    = nullptr;
};

struct DraftDistRegistry {
    std::mutex mu;
    std::vector<DraftDistSlab> entries;
    std::vector<DraftDistRetired> retired;
    ~DraftDistRegistry() {
        int cur = -1;
        if (cudaGetDevice(&cur) != cudaSuccess) { return; }
        for (const auto& entry : entries) {
            if (entry.base == nullptr) { continue; }
            if (cur != entry.device_id && cudaSetDevice(entry.device_id) != cudaSuccess) { continue; }
            (void)cudaFree(entry.base);
            if (cur != entry.device_id) { (void)cudaSetDevice(cur); }
        }
        for (const auto& item : retired) {
            if (item.base == nullptr) { continue; }
            if (cur != item.device_id && cudaSetDevice(item.device_id) != cudaSuccess) { continue; }
            (void)cudaFree(item.base);
            if (cur != item.device_id) { (void)cudaSetDevice(cur); }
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
            // Earlier captured CUDA graphs hold the prior pointer by value; keep it valid until engine exit.
            if (found->base != nullptr) { reg.retired.push_back(DraftDistRetired{found->device_id, found->base}); }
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

    int device_id           = -1;
    const void* key         = nullptr;
    std::int32_t* d_tokens  = nullptr;
    std::uint8_t* d_valid   = nullptr;
    std::int32_t* h_tokens  = nullptr;
    std::uint8_t* h_valid   = nullptr;
    cudaEvent_t egress_done = nullptr;
    bool egress_recorded    = false;
    bool host_valid_dirty   = false;
    family::detail::SuffixRowResult row0_result{};
    std::array<std::int32_t, kDFlashDecodeMaximumDrafts> staged_row0_tokens{};
    std::mutex step_mu;
    family::detail::SuffixBatchTracker<static_cast<std::int32_t>(kMaximumBatchColumns),
                                       static_cast<std::int32_t>(kDFlashDecodeMaximumDrafts)>
        tracker;
};

struct SuffixStagedLedgers {
    const void* frame_key           = nullptr;
    std::int32_t count              = 0;
    std::array<std::pair<const std::int32_t*, std::size_t>, kMaximumBatchColumns> ledgers{};
};

struct SuffixRuntimeRegistry {
    std::mutex mu;
    std::vector<std::unique_ptr<SuffixRuntimeSlab>> entries;
    std::vector<SuffixStagedLedgers> staged;
    ~SuffixRuntimeRegistry() {
        for (const auto& entry : entries) {
            if (!entry) { continue; }
            int cur = -1;
            if (cudaGetDevice(&cur) != cudaSuccess) { return; }
            if (cur != entry->device_id && cudaSetDevice(entry->device_id) != cudaSuccess) { continue; }
            if (entry->egress_done != nullptr) { (void)cudaEventDestroy(entry->egress_done); }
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

inline SuffixRuntimeSlab* lookup_suffix_slab_by_frame(
    const family::DFlashDecodeState* frame_key) noexcept {
    if (frame_key == nullptr) { return nullptr; }
    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    auto& reg = suffix_runtime_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    for (const auto& entry : reg.entries) {
        if (entry && entry->device_id == dev_id && entry->key == frame_key) { return entry.get(); }
    }
    return nullptr;
}

inline SuffixStagedLedgers take_staged_ledgers(const family::DFlashDecodeState* frame_key) noexcept {
    SuffixStagedLedgers out{};
    if (frame_key == nullptr) { return out; }
    auto& reg = suffix_runtime_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    for (auto& s : reg.staged) {
        if (s.frame_key == frame_key) {
            out     = s;
            s.count = 0;
            return out;
        }
    }
    return out;
}

SuffixRuntimeSlab* ensure_suffix_slab(DFlashBatchContext& state, bool allocate_ok) {
    int dev_id = 0;
    CUDA_CHECK(cudaGetDevice(&dev_id));
    const void* key = &state.frame;
    struct TlsSuffixCache {
        int dev_id              = -1;
        const void* key         = nullptr;
        SuffixRuntimeSlab* slab = nullptr;
    };
    thread_local TlsSuffixCache tls_suffix{};
    if (tls_suffix.dev_id == dev_id && tls_suffix.key == key && tls_suffix.slab != nullptr) {
        return tls_suffix.slab;
    }
    auto& reg       = suffix_runtime_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    for (const auto& entry : reg.entries) {
        if (entry && entry->device_id == dev_id && entry->key == key) {
            tls_suffix = {dev_id, key, entry.get()};
            return entry.get();
        }
    }
    if (!allocate_ok) { return nullptr; }
    auto slab       = std::make_unique<SuffixRuntimeSlab>();
    slab->device_id = dev_id;
    slab->key       = key;
    void* d_tok_raw = nullptr;
    void* d_val_raw = nullptr;
    void* h_tok_raw = nullptr;
    void* h_val_raw = nullptr;
    CUDA_CHECK(cudaEventCreateWithFlags(&slab->egress_done, cudaEventDisableTiming));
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
    std::memset(slab->h_valid, 0, SuffixRuntimeSlab::kMaxSlots * sizeof(std::uint8_t));
    SuffixRuntimeSlab* raw = slab.get();
    reg.entries.push_back(std::move(slab));
    tls_suffix = {dev_id, key, raw};
    return raw;
}

inline bool dflash_is_direct_nvfp4(const Weight& w) noexcept {
    return w.qtype == QType::NVFP4 ||
           (w.qtype == QType::NVFP4_A16 && w.layout == QuantLayout::BlockScaleK16M128x4);
}

inline void dflash_nvfp4_mlp_down(const Tensor& x, const Weight& gate, const Weight& up,
                                  const Weight& down, Tensor& intermediate, Tensor& out,
                                  std::int32_t columns, WorkspaceArena& work,
                                  cudaStream_t stream) {
    if (!ops::lora_active() && ops::detail::nvfp4_window_swiglu_admits(gate, up, columns) &&
        !ops::detail::nvfp4_swiglu_down_admits(down, columns)) {
        ops::detail::launch_nvfp4_window_swiglu(x, gate, up, intermediate, stream);
        ops::linear(intermediate, down, out, ops::LinearPolicy::A16Only, work, stream);
        return;
    }
    auto gu_scope = work.scope();
    Tensor g_out  = work.alloc(DType::BF16, {gate.n, columns});
    Tensor u_out  = work.alloc(DType::BF16, {up.n, columns});
    WorkspaceArena* gu_work =
        (gate.qtype == QType::NVFP4_A16 && up.qtype == QType::NVFP4_A16) ? nullptr : &work;
    ops::linear_projections(x, {{gate, g_out}, {up, u_out}}, gu_work, stream);
    if (!ops::lora_active() && ops::detail::nvfp4_swiglu_down_admits(down, columns)) {
        WorkspaceArena* down_work = down.qtype == QType::NVFP4_A16 ? nullptr : &work;
        ops::detail::nvfp4_swiglu_down(g_out, u_out, down, out, down_work, stream);
    } else {
        ops::silu_mul(g_out, u_out, intermediate, stream);
        ops::linear(intermediate, down, out, ops::LinearPolicy::A16Only, work, stream);
    }
}

inline void dflash_q4_linear(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    if (w.qtype == QType::W8G32_F16S && !ops::lora_active() &&
        ops::detail::w8_q4_launch(x, w, out, stream)) {
        return;
    }
    ops::linear(x, w, out, stream);
}

inline void dflash_q4_linear_add(const Tensor& x, const Weight& w, Tensor& out,
                                 WorkspaceArena& work, cudaStream_t stream) {
    if (w.qtype == QType::W8G32_F16S && !ops::lora_active() &&
        ops::detail::w8_q4_add_launch(x, w, out, stream)) {
        return;
    }
    if (w.qtype == QType::FP8_E4M3FN_ROW_BF16S || w.qtype == QType::NVFP4_A16 ||
        w.qtype == QType::NVFP4) {
        auto scope = work.scope();
        Tensor tmp = work.alloc(out.dtype, {out.ne[0], out.ne[1]});
        if (w.qtype == QType::FP8_E4M3FN_ROW_BF16S && x.ne[1] > 16) {
            ops::linear(x, w, tmp, ops::LinearPolicy::AllowA8, work, stream);
        } else if (w.qtype == QType::NVFP4) {
            ops::linear(x, w, tmp, ops::LinearPolicy::AllowA4, work, stream);
        } else {
            ops::linear(x, w, tmp, stream);
        }
        ops::residual_add(tmp, out, stream);
        return;
    }
    ops::linear_add(x, w, out, work, stream);
}

inline void dflash_q4_swiglu(const Tensor& x, const Weight& w, Tensor& out, WorkspaceArena& work,
                             cudaStream_t stream) {
    if (w.qtype == QType::W8G32_F16S && !ops::lora_active() &&
        ops::detail::w8_q4_swiglu_launch(x, w, out, stream)) {
        return;
    }
    if (w.qtype == QType::FP8_E4M3FN_ROW_BF16S || w.qtype == QType::NVFP4_A16 ||
        w.qtype == QType::NVFP4) {
        auto scope    = work.scope();
        Tensor packed = work.alloc(DType::BF16, {w.n, x.ne[1]});
        if (w.qtype == QType::FP8_E4M3FN_ROW_BF16S && x.ne[1] > 16) {
            ops::linear(x, w, packed, ops::LinearPolicy::AllowA8, work, stream);
        } else if (w.qtype == QType::NVFP4) {
            ops::linear(x, w, packed, ops::LinearPolicy::AllowA4, work, stream);
        } else {
            ops::linear(x, w, packed, stream);
        }
        const std::int32_t rows = w.n / 2;
        const Tensor gate       = packed.slice(0, 0, rows);
        const Tensor up         = packed.slice(0, rows, rows);
        ops::silu_mul(gate, up, out, stream);
        return;
    }
    ops::linear_swiglu(x, w, out, work, stream);
}

inline void dflash_q4_qkv(const Tensor& x, const Weight& w, Tensor& q, Tensor& k, Tensor& v,
                          WorkspaceArena& work, cudaStream_t stream) {
    if (w.qtype == QType::W8G32_F16S && !ops::lora_active() &&
        ops::detail::w8_q4_qkv_launch(x, w, q, k, v, stream)) {
        return;
    }
    if (w.qtype == QType::FP8_E4M3FN_ROW_BF16S || w.qtype == QType::NVFP4_A16 ||
        w.qtype == QType::NVFP4) {
        auto scope              = work.scope();
        const std::int32_t cols = x.ne[1];
        Tensor packed           = work.alloc(DType::BF16, {w.n, cols});
        if (w.qtype == QType::FP8_E4M3FN_ROW_BF16S && cols > 16) {
            ops::linear(x, w, packed, ops::LinearPolicy::AllowA8, work, stream);
        } else if (w.qtype == QType::NVFP4) {
            ops::linear(x, w, packed, ops::LinearPolicy::AllowA4, work, stream);
        } else {
            ops::linear(x, w, packed, stream);
        }
        ops::detail::dflash_split_qkv_rows_launch(packed.data, q.data, k.data, v.data, q.ne[0],
                                                  k.ne[0], v.ne[0], cols, stream);
        return;
    }
    ops::attn_input_proj(x, w, q, k, v, stream);
}

inline void dflash_q4_pair(const Tensor& x, const Weight& w0, const Weight& w1, Tensor& out0,
                           Tensor& out1, cudaStream_t stream) {
    if (w0.qtype == QType::W8G32_F16S && w1.qtype == QType::W8G32_F16S && !ops::lora_active() &&
        ops::detail::w8_q4_pair_launch(x, w0, w1, out0, out1, stream)) {
        return;
    }
    ops::linear_pair(x, w0, w1, out0, out1, stream);
}

template <class V>
void ensure_draft_dist_buffers(DFlashBatchContext& state, std::int32_t batch_size) {
    if constexpr (V::supports_dflash) {
        if (family::detail::dflash_suffix_spec_enabled()) { (void)ensure_suffix_slab(state, true); }
        const auto& cfg = state.execution.model.geometry.dflash;
        if (!cfg.has_selector() || !dflash_selector_enabled() || !dflash_sampled_drafts_enabled() ||
            cfg.selector_top_k <= 0) {
            return;
        }
        const std::int32_t max_k = std::max<std::int32_t>(
            {std::int32_t{1}, state.frame.append_positions.ne[0] - 1,
             state.frame.draft_tokens.ne[0]});
        const std::int32_t max_batch = std::max<std::int32_t>(1, batch_size);
        struct TlsDistCap {
            const void* key        = nullptr;
            std::int32_t top_k     = 0;
            std::int32_t max_k     = 0;
            std::int32_t max_batch = 0;
        };
        thread_local TlsDistCap tls_dist{};
        if (tls_dist.key == &state.dflash && tls_dist.top_k == cfg.selector_top_k &&
            tls_dist.max_k == max_k && tls_dist.max_batch >= max_batch) {
            return;
        }
        (void)acquire_draft_dist_views(&state.dflash, cfg.selector_top_k, max_k, max_batch, max_k,
                                       max_batch, true);
        tls_dist = {&state.dflash, cfg.selector_top_k, max_k, max_batch};
    }
}

template <class ModelT>
inline const Tensor* dflash_shortlist_base_ids(ProposalHead proposal_head,
                                               const ModelT& model) noexcept {
    return (proposal_head == ProposalHead::Optimized && model.optimized_proposal.has_value())
               ? &model.optimized_proposal->token_ids
               : nullptr;
}

template <class ModelT>
inline bool dflash_shortlist_eligible(ProposalHead proposal_head, const ModelT& model) noexcept {
    return ops::detail::dflash_shortlist_active(
        model.output_head, dflash_shortlist_base_ids(proposal_head, model));
}

template <class V>
void ensure_dflash_shortlist(const ExecutionCore& exec, std::int32_t max_k,
                             std::int32_t max_batch) {
    if constexpr (V::supports_dflash) {
        const auto& cfg = exec.model.geometry.dflash;
        if (!cfg.has_selector() || !dflash_selector_enabled()) { return; }
        const std::int32_t cols =
            std::max<std::int32_t>(1, max_k) * std::max<std::int32_t>(1, max_batch);
        const Tensor* base_ids =
            (exec.proposal_head == ProposalHead::Optimized &&
             exec.model.optimized_proposal.has_value())
                ? &exec.model.optimized_proposal->token_ids
                : nullptr;
        if (base_ids != nullptr) {
            ops::detail::dflash_shortlist_register_q4_head(
                exec.model.output_head, base_ids, exec.model.optimized_proposal->head);
        }
        (void)ops::detail::dflash_shortlist_prepare(
            exec.model.output_head, base_ids, exec.model.geometry.token_domain, cols,
            cfg.selector_top_k);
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

struct DFlashCommitDevice {
    int device_id                    = 0;
    const void* key                  = nullptr;
    cudaStream_t stream              = nullptr;
    cudaEvent_t taps_ready           = nullptr;
    cudaEvent_t accept_done          = nullptr;
    cudaEvent_t commit_done          = nullptr;
    std::mutex pool_mu;
    std::atomic<std::size_t> mapped_high_water{0};
    std::unique_ptr<ElasticPrefixPool> prefix_pool;
    std::unique_ptr<DeviceArena> arena;
    void* pre_frontiers            = nullptr;
    std::int32_t pre_frontiers_cap = 0;
    std::atomic<bool> nvfp4_side_prewarmed{false};
};

struct DFlashCommitRegistry {
    std::mutex mu;
    std::vector<std::unique_ptr<DFlashCommitDevice>> entries;
    ~DFlashCommitRegistry() {
        for (const auto& entry : entries) {
            if (!entry) { continue; }
            int cur = -1;
            if (cudaGetDevice(&cur) != cudaSuccess) { return; }
            if (cur != entry->device_id && cudaSetDevice(entry->device_id) != cudaSuccess) {
                continue;
            }
            if (entry->taps_ready != nullptr) { (void)cudaEventDestroy(entry->taps_ready); }
            if (entry->accept_done != nullptr) { (void)cudaEventDestroy(entry->accept_done); }
            if (entry->commit_done != nullptr) { (void)cudaEventDestroy(entry->commit_done); }
            if (entry->stream != nullptr) { (void)cudaStreamDestroy(entry->stream); }
            if (entry->pre_frontiers != nullptr) { (void)cudaFree(entry->pre_frontiers); }
            entry->arena.reset();
            entry->prefix_pool.reset();
            if (cur != entry->device_id) { (void)cudaSetDevice(cur); }
        }
    }
};

inline DFlashCommitRegistry& dflash_commit_registry() {
    static DFlashCommitRegistry* r = new DFlashCommitRegistry();
    return *r;
}

template <class V>
DFlashCommitDevice* ensure_dflash_commit_device(DFlashBatchContext& state,
                                                std::int32_t batch_size = 1,
                                                bool ensure_elastic_now = true) {
    if constexpr (!V::supports_dflash) {
        return nullptr;
    } else {
        if (!state.execution.model.dflash.has_value()) { return nullptr; }
        int dev_id = 0;
        CUDA_CHECK(cudaGetDevice(&dev_id));
        const void* key = &state.dflash;
        struct TlsCommitCache {
            int dev_id              = -1;
            const void* key         = nullptr;
            DFlashCommitDevice* dev = nullptr;
        };
        thread_local TlsCommitCache tls_commit{};
        DFlashCommitDevice* dev = nullptr;
        if (tls_commit.dev_id == dev_id && tls_commit.key == key && tls_commit.dev != nullptr) {
            dev = tls_commit.dev;
        }
        const auto& cfg            = state.execution.model.geometry.dflash;
        const std::int32_t max_b   = std::max<std::int32_t>(1, state.frame.anchors.ne[0]);
        const std::int32_t max_w   = std::max<std::int32_t>(
            {ops::kSpeculativeTreeMaxNodes, state.frame.append_positions.ne[0], state.frame.draft_tokens.ne[0] + 1});
        const auto align256        = [](std::size_t bytes) {
            return (bytes + 255U) & ~std::size_t{255};
        };
        const auto commit_bytes_for = [&](std::int32_t b_cols) -> std::size_t {
            const std::size_t cols =
                static_cast<std::size_t>(b_cols) * static_cast<std::size_t>(max_w);
            return align256(static_cast<std::size_t>(cfg.feature_rows) * cols * sizeof(std::uint16_t)) +
                   align256(cols * sizeof(std::int32_t)) +
                   2U * align256(static_cast<std::size_t>(b_cols) * sizeof(std::int32_t)) +
                   2U * align256(static_cast<std::size_t>(cfg.hidden) * cols * sizeof(std::uint16_t)) +
                   (1U + 2U * static_cast<std::size_t>(cfg.layers)) *
                       align256(static_cast<std::size_t>(cfg.kv_size()) * cols *
                                sizeof(std::uint16_t)) +
                   65536U;
        };
        if (dev == nullptr) {
            auto& reg = dflash_commit_registry();
            std::lock_guard<std::mutex> lock(reg.mu);
            for (const auto& entry : reg.entries) {
                if (entry && entry->device_id == dev_id && entry->key == key) {
                    dev        = entry.get();
                    tls_commit = {dev_id, key, dev};
                    break;
                }
            }
            if (dev == nullptr) {
                if (!ensure_elastic_now) { return nullptr; }
                const std::size_t max_bytes = commit_bytes_for(max_b);
                auto built                  = std::make_unique<DFlashCommitDevice>();
                built->device_id            = dev_id;
                built->key                  = key;
                {
                    int prio_lo = 0, prio_hi = 0;
                    const bool has_prio =
                        (cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi) == cudaSuccess) &&
                        (prio_lo != prio_hi);
                    if (!has_prio) { (void)cudaGetLastError(); }
                    CUDA_CHECK(has_prio
                                   ? cudaStreamCreateWithPriority(&built->stream, cudaStreamNonBlocking, prio_hi)
                                   : cudaStreamCreateWithFlags(&built->stream, cudaStreamNonBlocking));
                }
                CUDA_CHECK(cudaEventCreateWithFlags(&built->taps_ready, cudaEventDisableTiming));
                CUDA_CHECK(cudaEventCreateWithFlags(&built->accept_done, cudaEventDisableTiming));
                CUDA_CHECK(cudaEventCreateWithFlags(&built->commit_done, cudaEventDisableTiming));
                if (ElasticKvRegion* kv_region =
                        const_cast<PagedKVPool&>(state.text_cache.pool()).elastic_region();
                    kv_region != nullptr) {
                    built->prefix_pool = std::make_unique<ElasticPrefixPool>(ElasticPrefixPoolSpec{
                        .device         = dev_id,
                        .fence_stream   = state.execution.device.stream,
                        .bytes          = max_bytes,
                        .granule_bytes  = kElasticKvGranuleBytes,
                        .headroom_bytes = 0,
                        .engine_scope   = kv_region->engine_scope(),
                    });
                    built->arena = std::make_unique<DeviceArena>(
                        DeviceSpan{built->prefix_pool->base(), built->prefix_pool->bytes()});
                } else {
                    built->arena = std::make_unique<DeviceArena>(max_bytes);
                }
                built->pre_frontiers_cap = max_b;
                CUDA_CHECK(cudaMalloc(&built->pre_frontiers,
                                      static_cast<std::size_t>(max_b) * sizeof(std::int32_t)));
                dev = built.get();
                reg.entries.push_back(std::move(built));
                tls_commit = {dev_id, key, dev};
            }
        }
        if (ensure_elastic_now && dev != nullptr && dev->prefix_pool) {
            const std::int32_t clamped_b = std::clamp<std::int32_t>(batch_size, 1, max_b);
            const std::size_t need =
                std::min(commit_bytes_for(clamped_b), dev->prefix_pool->bytes());
            if (need > dev->mapped_high_water.load(std::memory_order_acquire)) {
                const std::lock_guard<std::mutex> pool_lock(dev->pool_mu);
                if (need > dev->mapped_high_water.load(std::memory_order_relaxed)) {
                    if (!dev->prefix_pool->try_ensure_range(0, need)) {
                        dev->prefix_pool->flush_releases();
                        if (ElasticKvRegion* kv_region =
                                const_cast<PagedKVPool&>(state.text_cache.pool()).elastic_region();
                            kv_region != nullptr) {
                            kv_region->flush_reserve_release();
                        }
                        if (ElasticKvRegion* w_region =
                                const_cast<PagedKVPool&>(state.text_cache.pool())
                                    .window_elastic_region();
                            w_region != nullptr) {
                            w_region->flush_reserve_release();
                        }
                        if (!dev->prefix_pool->try_ensure_range(0, need)) {
                            throw std::bad_alloc();
                        }
                    }
                    const std::size_t mapped = dev->prefix_pool->mapped_bytes();
                    const std::size_t prev   = dev->mapped_high_water.load(std::memory_order_relaxed);
                    dev->mapped_high_water.store(std::max(prev, mapped), std::memory_order_release);
                }
            }
        }
        if (ensure_elastic_now && dev != nullptr &&
            !dev->nvfp4_side_prewarmed.load(std::memory_order_acquire)) {
            const std::lock_guard<std::mutex> prewarm_lock(dev->pool_mu);
            if (!dev->nvfp4_side_prewarmed.load(std::memory_order_relaxed)) {
                const auto& df_model = *state.execution.model.dflash;
                if (df_model.feature_projection.qtype == QType::NVFP4_A16 ||
                    df_model.feature_projection.qtype == QType::NVFP4) {
                    cudaStreamCaptureStatus cap      = cudaStreamCaptureStatusNone;
                    cudaStreamCaptureStatus side_cap = cudaStreamCaptureStatusNone;
                    if (cudaStreamIsCapturing(state.execution.device.stream, &cap) == cudaSuccess &&
                        cap == cudaStreamCaptureStatusNone &&
                        cudaStreamIsCapturing(dev->stream, &side_cap) == cudaSuccess &&
                        side_cap == cudaStreamCaptureStatusNone) {
                        ops::detail::nvfp4_a16_direct_prewarm_slot(1, dev->stream);
                        // Pre-tune nvfp4_cublaslt bucket T=32 on slot=1 (commit_dev->stream)
                        // outside CUDA graph capture so overlapped B=2 (T=32) batches never
                        // trigger synchronous cudaEventSynchronize stalls on live requests.
                        CUDA_CHECK(cudaStreamSynchronize(state.execution.device.stream));
                        for (const std::int32_t side_t : {std::int32_t{32}, std::int32_t{64}}) {
                            const std::size_t avail_ws =
                                state.execution.work.capacity() > state.execution.work.used()
                                    ? (state.execution.work.capacity() - state.execution.work.used())
                                    : 0U;
                            const std::size_t need_ws =
                                static_cast<std::size_t>(cfg.feature_rows + cfg.hidden * 2 +
                                                         cfg.kv_size() * 2) *
                                    static_cast<std::size_t>(side_t) * sizeof(std::uint16_t) +
                                (std::size_t{4} << 20);
                            if (avail_ws < need_ws) { continue; }
                            ops::detail::ScopedNvfp4StreamSlot slot_guard(1);
                            auto ws_scope = state.execution.work.scope();
                            Tensor x_feat = state.execution.work.alloc(
                                DType::BF16, {cfg.feature_rows, side_t});
                            Tensor y_feat = state.execution.work.alloc(
                                DType::BF16, {cfg.hidden, side_t});
                            CUDA_CHECK(cudaMemsetAsync(x_feat.data, 0, x_feat.bytes(), dev->stream));
                            if (df_model.feature_projection.qtype == QType::NVFP4) {
                                ops::linear(x_feat, df_model.feature_projection, y_feat,
                                            ops::LinearPolicy::AllowA4, state.execution.work,
                                            dev->stream);
                            } else {
                                ops::linear(x_feat, df_model.feature_projection, y_feat,
                                            dev->stream);
                            }
                            if (side_t == 32) {
                                for (const auto& dl : df_model.layers) {
                                    if ((dl.context_key.qtype == QType::NVFP4_A16 ||
                                         dl.context_key.qtype == QType::NVFP4) &&
                                        (dl.context_value.qtype == QType::NVFP4_A16 ||
                                         dl.context_value.qtype == QType::NVFP4)) {
                                        const Weight ckcv[2] = {dl.context_key, dl.context_value};
                                        ops::detail::nvfp4_prewarm_fused_projections(
                                            ckcv, dev->stream);
                                    }
                                }
                            }
                            if (!df_model.layers.empty()) {
                                const auto& l0 = df_model.layers[0];
                                if ((l0.context_key.qtype == QType::NVFP4_A16 ||
                                     l0.context_key.qtype == QType::NVFP4) &&
                                    (l0.context_value.qtype == QType::NVFP4_A16 ||
                                     l0.context_value.qtype == QType::NVFP4)) {
                                    Tensor x_ctx = state.execution.work.alloc(
                                        DType::BF16, {cfg.hidden, side_t});
                                    Tensor y_k = state.execution.work.alloc(
                                        DType::BF16, {cfg.kv_size(), side_t});
                                    Tensor y_v = state.execution.work.alloc(
                                        DType::BF16, {cfg.kv_size(), side_t});
                                    CUDA_CHECK(
                                        cudaMemsetAsync(x_ctx.data, 0, x_ctx.bytes(), dev->stream));
                                    WorkspaceArena* proj_ws =
                                        (l0.context_key.qtype == QType::NVFP4 ||
                                         l0.context_value.qtype == QType::NVFP4)
                                            ? &state.execution.work
                                            : nullptr;
                                    ops::linear_projections(
                                        x_ctx,
                                        {{l0.context_key, y_k}, {l0.context_value, y_v}}, proj_ws,
                                        dev->stream);
                                }
                            }
                        }
                        CUDA_CHECK(cudaStreamSynchronize(dev->stream));
                        dev->nvfp4_side_prewarmed.store(true, std::memory_order_release);
                    } else {
                        (void)cudaGetLastError();
                    }
                } else {
                    dev->nvfp4_side_prewarmed.store(true, std::memory_order_release);
                }
            }
        }
        return dev;
    }
}

struct DFlashSideCommitPlan {
    DFlashBatchContext* state     = nullptr;
    DFlashCommitDevice* dev       = nullptr;
    Tensor lanes;
    Tensor frontiers;
    Tensor valid_columns;
    Tensor dflash_rows;
    Tensor tree_pending_features;
    Tensor tree_rope_positions;
    std::int32_t width            = 0;
    std::int32_t batch_size       = 0;
    bool started                  = false;
    Tensor raw_counts;
    Tensor committed_counts;
    Tensor position_batch;
    std::vector<Tensor> key_batches;
    std::vector<Tensor> value_batches;
};

inline void dflash_side_linear(const Tensor& x, const Weight& w, Tensor& out,
                               cudaStream_t stream) {
    if (w.qtype == QType::W8G32_F16S && !ops::lora_active() &&
        ops::detail::w8_q4_launch(x, w, out, stream)) {
        return;
    }
    if (w.qtype == QType::W8G32_F16S && w.layout == QuantLayout::RowSplit) {
        ops::detail::w8_dispatch(x, w, out, ops::LinearPolicy::A16Only, stream);
        return;
    }
    ops::linear(x, w, out, stream);
}

inline bool dflash_overlap_nvfp4_enabled() noexcept {
    static const bool enabled = [] {
        const char* raw = std::getenv("LUMENFOLD_DFLASH_OVERLAP_NVFP4");
        return !(raw != nullptr && *raw != '\0' && std::atoi(raw) == 0);
    }();
    return enabled;
}

template <class V>
[[nodiscard]] bool can_overlap_dflash_commit_with_head(const DFlashBatchContext& state,
                                                       std::int32_t cols) noexcept {
    if (ops::lora_active() || family::logits_fp32<V>() ||
        !state.execution.model.dflash.has_value()) {
        return false;
    }
    const Weight& head = state.execution.model.output_head;
    const bool nvfp4_ov =
        dflash_overlap_nvfp4_enabled() && ops::detail::nvfp4_head_supports_side_overlap(head, cols);
    const bool head_stateless =
        (head.qtype == QType::W8G32_F16S &&
         !(cols >= ops::detail::marlin_min_band_tokens() &&
           ops::detail::w8_marlin_eligible(head.n, head.k))) ||
        (head.qtype == QType::FP8_E4M3FN_ROW_BF16S && head.layout == QuantLayout::RowScale) ||
        nvfp4_ov;
    if (!head_stateless) { return false; }
    const auto is_stateless_weight = [nvfp4_ov](const Weight& w) noexcept {
        return (w.qtype == QType::W8G32_F16S && w.layout == QuantLayout::RowSplit) ||
               (w.qtype == QType::FP8_E4M3FN_ROW_BF16S && w.layout == QuantLayout::RowScale) ||
               (nvfp4_ov && w.qtype == QType::NVFP4_A16 &&
                w.layout == QuantLayout::BlockScaleK16M128x4);
    };
    const auto& df = *state.execution.model.dflash;
    if (!is_stateless_weight(df.feature_projection)) { return false; }
    for (const auto& layer : df.layers) {
        if (!is_stateless_weight(layer.context_key) || !is_stateless_weight(layer.context_value)) {
            return false;
        }
    }
    return true;
}

template <class V>
void launch_dflash_side_stream_commit(void* raw_ctx, cudaStream_t main_stream) {
    auto* plan = static_cast<DFlashSideCommitPlan*>(raw_ctx);
    if (plan == nullptr || plan->state == nullptr || plan->dev == nullptr) { return; }
    DFlashBatchContext& state = *plan->state;
    DFlashCommitDevice& dev   = *plan->dev;
    // Isolate side-stream NVFP4 cuBLASLt workspace/handle, DirectScratchState, and FusedProjPlane
    // tmp_out from concurrent main_stream target layers (e.g. layers 50-51 behind tap layer 49).
    ops::detail::ScopedNvfp4StreamSlot nvfp4_slot_guard(1);
    const auto& config        = state.execution.model.geometry.dflash;
    const std::int32_t cols   = plan->width * plan->batch_size;

    CUDA_CHECK(cudaEventRecord(dev.taps_ready, main_stream));
    CUDA_CHECK(cudaStreamWaitEvent(dev.stream, dev.taps_ready, 0));

    dev.arena->reset();
    Tensor compact_features =
        dev.arena->alloc(DType::BF16, {config.feature_rows, plan->width, plan->batch_size});
    Tensor positions = dev.arena->alloc(DType::I32, {plan->width, plan->batch_size});
    plan->raw_counts = dev.arena->alloc(DType::I32, {plan->batch_size});
    plan->committed_counts = dev.arena->alloc(DType::I32, {plan->batch_size});
    plan->position_batch   = positions;

    const Tensor& src_pending =
        plan->tree_pending_features.data != nullptr ? plan->tree_pending_features
                                                    : dflash_state(state).pending_features;
    ops::detail::dflash_prepare_commit_launch(
        src_pending, plan->lanes, plan->frontiers, plan->valid_columns,
        compact_features, positions, plan->raw_counts, dev.stream);

    Tensor projected = dev.arena->alloc(DType::BF16, {config.hidden, cols});
    dflash_side_linear(compact_features.view({config.feature_rows, cols}),
                       state.execution.model.dflash->feature_projection, projected, dev.stream);
    Tensor context = dev.arena->alloc(DType::BF16, {config.hidden, cols});
    ops::rmsnorm(projected, state.execution.model.dflash->context_norm, config.rms_epsilon, false,
                 context, dev.stream);

    Tensor key_raw_buf = dev.arena->alloc(DType::BF16, {config.kv_size(), cols});
    Tensor key_raw     = key_raw_buf.view({config.head_dim, config.kv_heads, cols});
    plan->key_batches.resize(static_cast<std::size_t>(config.layers));
    plan->value_batches.resize(static_cast<std::size_t>(config.layers));

    for (int layer = 0; layer < config.layers; ++layer) {
        const auto& weight =
            state.execution.model.dflash->layers.at(static_cast<std::size_t>(layer));
        Tensor value_flat = dev.arena->alloc(DType::BF16, {config.kv_size(), cols});
        Tensor key_flat   = dev.arena->alloc(DType::BF16, {config.kv_size(), cols});
        const bool pair_w8 = weight.context_key.qtype == QType::W8G32_F16S &&
                             weight.context_key.layout == QuantLayout::RowSplit &&
                             weight.context_value.qtype == QType::W8G32_F16S &&
                             weight.context_value.layout == QuantLayout::RowSplit;
        const bool pair_fp8 = weight.context_key.qtype == QType::FP8_E4M3FN_ROW_BF16S &&
                              weight.context_value.qtype == QType::FP8_E4M3FN_ROW_BF16S;
        if (pair_w8 && config.kv_size() == 1024 &&
            (config.hidden == 5120 || (config.hidden == 2048 && config.query_size() == 4096))) {
            dflash_q4_pair(context, weight.context_key, weight.context_value, key_raw_buf,
                           value_flat, dev.stream);
        } else if (pair_w8 || pair_fp8) {
            dflash_side_linear(context, weight.context_key, key_raw_buf, dev.stream);
            dflash_side_linear(context, weight.context_value, value_flat, dev.stream);
        } else {
            ops::linear_projections(context, {{weight.context_key, key_raw_buf},
                                              {weight.context_value, value_flat}},
                                    nullptr, dev.stream);
        }
        Tensor key = key_flat.view({config.head_dim, config.kv_heads, cols});
        ops::rmsnorm(key_raw, weight.key_norm, config.rms_epsilon, false, key, dev.stream);
        const Tensor rope_pos_view =
            plan->tree_rope_positions.data != nullptr ? plan->tree_rope_positions.view({cols})
                                                      : positions.view({cols});
        ops::rope(rope_pos_view, config.head_dim, config.rope_theta, key, dev.stream);
        plan->key_batches[static_cast<std::size_t>(layer)] =
            key.view({config.head_dim, config.kv_heads, plan->width, plan->batch_size});
        plan->value_batches[static_cast<std::size_t>(layer)] =
            value_flat.view({config.head_dim, config.kv_heads, plan->width, plan->batch_size});
    }
    plan->started = true;
}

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
        const auto& d = state.execution.io.dflash_decode;
        const std::int32_t max_k =
            d ? std::max<std::int32_t>({std::int32_t{1}, d->append_positions.ne[0] - 1,
                                        d->draft_tokens.ne[0]})
              : static_cast<std::int32_t>(kDFlashDecodeMaximumDrafts);
        ensure_dflash_shortlist<V>(state.execution, max_k, std::int32_t{1});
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
        const Weight& fp_w = state.execution.model.dflash->feature_projection;
        if (columns > 16 && fp_w.qtype == QType::FP8_E4M3FN_ROW_BF16S) {
            ops::linear(features.view({config.feature_rows, columns}), fp_w, projected,
                        ops::LinearPolicy::AllowA8, state.execution.work,
                        state.execution.device.stream);
        } else {
            dflash_q4_linear(features.view({config.feature_rows, columns}), fp_w, projected,
                             state.execution.device.stream);
        }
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
            const bool pair_w8 = weight.context_key.qtype == QType::W8G32_F16S &&
                                 weight.context_key.layout == QuantLayout::RowSplit &&
                                 weight.context_value.qtype == QType::W8G32_F16S &&
                                 weight.context_value.layout == QuantLayout::RowSplit;
            if (pair_w8 && config.kv_size() == 1024 &&
                (config.hidden == 5120 ||
                 (config.hidden == 2048 && config.query_size() == 4096))) {
                dflash_q4_pair(layer_context, weight.context_key, weight.context_value, key_flat,
                               value_flat, state.execution.device.stream);
            } else if (layer_columns > 16 &&
                       weight.context_key.qtype == QType::FP8_E4M3FN_ROW_BF16S &&
                       weight.context_value.qtype == QType::FP8_E4M3FN_ROW_BF16S) {
                ops::linear(layer_context, weight.context_key, key_flat, ops::LinearPolicy::AllowA8,
                            state.execution.work, state.execution.device.stream);
                ops::linear(layer_context, weight.context_value, value_flat,
                            ops::LinearPolicy::AllowA8, state.execution.work,
                            state.execution.device.stream);
            } else if (dflash_is_direct_nvfp4(weight.context_key) &&
                       dflash_is_direct_nvfp4(weight.context_value)) {
                WorkspaceArena* kv_work = (weight.context_key.qtype == QType::NVFP4_A16 &&
                                           weight.context_value.qtype == QType::NVFP4_A16)
                                              ? nullptr
                                              : &state.execution.work;
                ops::linear_projections(layer_context,
                                        {{weight.context_key, key_flat},
                                         {weight.context_value, value_flat}},
                                        kv_work, state.execution.device.stream);
            } else {
                dflash_q4_linear(layer_context, weight.context_key, key_flat,
                                 state.execution.device.stream);
                dflash_q4_linear(layer_context, weight.context_value, value_flat,
                                 state.execution.device.stream);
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
                        Tensor* out_chosen_prob = nullptr, Tensor* out_draft_conf = nullptr,
                        const ops::detail::DFlashTreeLaunchArgs* tree_args = nullptr) {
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
        Tensor draft_valid     = valid_columns;
        Tensor draft_positions = positions;
        if (!family::dspark_drafter<V>(state.execution.model.geometry) &&
            !dflash_causal_local<V>()) {
            // Non-causal block drafters (e.g. Muse-Glimmer DFlash-2) attend across all `width`
            // proposal columns. Fill ids, verify positions, unclamped draft positions, and
            // draft_valid in one SM launch (no duplicate prepare_masked_block and no H2D copy).
            draft_valid     = state.execution.work.alloc(DType::I32, {batch_size});
            draft_positions = state.execution.work.alloc(DType::I32, {width, batch_size});
            ops::prepare_masked_block_dual(anchors, frontiers, valid_columns, config.mask_token,
                                           ids, positions, draft_positions, draft_valid,
                                           state.execution.device.stream);
        } else {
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

        const std::int32_t conv_groups =
            (config.has_conv() && config.conv_group > 0 && (config.hidden % config.conv_group) == 0)
                ? (config.hidden / config.conv_group)
                : 0;
        float final_abl_strength   = 0.0F;
        const Tensor* final_abl_vec = dflash_target_ablation_vec(
            state.execution.model, state.execution.model.full_layers.size(), final_abl_strength);
        const int abl_align_mode =
            (final_abl_vec != nullptr && final_abl_vec->ne[0] == config.hidden)
                ? dflash_ablation_align_mode()
                : 0;
        const bool use_fused_conv_norm =
            config.has_conv() && (config.hidden & 7) == 0 && conv_groups > 0 &&
            (config.conv_group & 7) == 0 && abl_align_mode != 2;
        Tensor conv_layer_hidden;
        if (use_fused_conv_norm) {
            conv_layer_hidden = state.execution.work.alloc(DType::BF16, {config.hidden, columns});
            ops::rmsnorm(residual, state.execution.model.dflash->layers.at(0).input_norm,
                         config.rms_epsilon, false, conv_layer_hidden,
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
                const Tensor& attn_norm_hidden = use_fused_conv_norm ? conv_layer_hidden : roots.hidden;
                if (!use_fused_conv_norm) {
                    ops::rmsnorm(residual, weight.input_norm, config.rms_epsilon, false, roots.hidden,
                                 state.execution.device.stream);
                }
                // DFlash 2: the projections read the normed rows through the block's dynamic
                // convolution, its weights made from those same normed rows.
                Tensor attention_input = attn_norm_hidden;
                if (config.has_conv()) {
                    dflash_q4_linear(attn_norm_hidden, weight.attention_conv_projection, conv.dynamic,
                                     state.execution.device.stream);
                    ops::dflash_conv(attn_norm_hidden, conv.dynamic, weight.attention_conv_base, 0,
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
                if (weight.query.qdata != nullptr) {
                    if (dflash_is_direct_nvfp4(weight.query) &&
                        dflash_is_direct_nvfp4(weight.key) &&
                        dflash_is_direct_nvfp4(weight.value)) {
                        WorkspaceArena* qkv_work = (weight.query.qtype == QType::NVFP4_A16 &&
                                                    weight.key.qtype == QType::NVFP4_A16 &&
                                                    weight.value.qtype == QType::NVFP4_A16)
                                                       ? nullptr
                                                       : &state.execution.work;
                        ops::linear_projections(attention_input,
                                                {{weight.query, query_flat},
                                                 {weight.key, key_flat},
                                                 {weight.value, value_flat}},
                                                qkv_work, state.execution.device.stream);
                    } else {
                        dflash_q4_linear(attention_input, weight.query, query_flat,
                                         state.execution.device.stream);
                        dflash_q4_linear(attention_input, weight.key, key_flat,
                                         state.execution.device.stream);
                        dflash_q4_linear(attention_input, weight.value, value_flat,
                                         state.execution.device.stream);
                    }
                } else {
                    dflash_q4_qkv(attention_input, weight.query_key_value, query_flat, key_flat,
                                  value_flat, state.execution.work, state.execution.device.stream);
                }
                Tensor query = roots.query.view({config.head_dim, config.query_heads, columns});
                Tensor key   = roots.key.view({config.head_dim, config.kv_heads, columns});
                Tensor pos   = draft_positions.view({columns});
                ops::QkNormRope fused_qk;
                fused_qk.q            = &query_raw;
                fused_qk.q_norm       = &weight.query_norm;
                fused_qk.q_out        = &query;
                fused_qk.k            = &key_raw;
                fused_qk.k_norm       = &weight.key_norm;
                fused_qk.k_out        = &key;
                fused_qk.k_heads      = config.kv_heads;
                fused_qk.eps          = config.rms_epsilon;
                fused_qk.unit_offset  = false;
                fused_qk.positions    = &pos;
                fused_qk.rotary_dim   = config.head_dim;
                fused_qk.active_pairs = config.head_dim / 2;
                fused_qk.theta        = config.rope_theta;
                if (!ops::qk_norm_rope(fused_qk, state.execution.device.stream)) {
                    ops::rmsnorm(query_raw, weight.query_norm, config.rms_epsilon, false, query,
                                 state.execution.device.stream);
                    ops::rmsnorm(key_raw, weight.key_norm, config.rms_epsilon, false, key,
                                 state.execution.device.stream);
                    ops::rope(pos, config.head_dim, config.rope_theta, query,
                              key, state.execution.device.stream);
                }
                Tensor query_batch =
                    query.view({config.head_dim, config.query_heads, width, batch_size});
                Tensor key_batch =
                    key.view({config.head_dim, config.kv_heads, width, batch_size});
                Tensor value_batch =
                    value.view({config.head_dim, config.kv_heads, width, batch_size});
                Tensor attention_batch = roots.attention.view(
                    {config.head_dim, config.query_heads, width, batch_size});
                if (layer < config.local_layers) {
                    ops::swa(query_batch, key_batch, value_batch, draft_positions, draft_valid,
                             lanes, config.attention_scale,
                             dflash_state(state).local_layer(static_cast<std::uint32_t>(layer)),
                             envelopes.local, state.execution.work, attention_batch,
                             state.execution.device.stream, dflash_causal_local<V>());
                } else {
                    ops::bidirectional_gqa_attention(
                        query_batch, key_batch, value_batch, frontiers, draft_valid, full_rows,
                        config.attention_scale, dflash_state(state).full_batch_layer(0),
                        envelopes.full, state.execution.work, attention_batch,
                        state.execution.device.stream);
                }
                if (use_fused_conv_norm) {
                    dflash_q4_linear(roots.attention.view({config.query_size(), columns}),
                                     weight.attention_output, conv.projected,
                                     state.execution.device.stream);
                    ops::detail::dflash_conv_rmsnorm_launch(
                        conv.projected, conv.dynamic, weight.attention_conv_base,
                        weight.post_attention_norm, config.rms_epsilon, 1, width, residual,
                        conv_layer_hidden, conv_groups, state.execution.device.stream);
                } else if (config.has_conv()) {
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
                const Tensor& mlp_norm_hidden = use_fused_conv_norm ? conv_layer_hidden : roots.hidden;
                if (!use_fused_conv_norm) {
                    ops::rmsnorm(residual, weight.post_attention_norm, config.rms_epsilon, false,
                                 roots.hidden, state.execution.device.stream);
                }
                if (use_fused_conv_norm) {
                    dflash_q4_linear(mlp_norm_hidden, weight.mlp_conv_projection, conv.dynamic,
                                     state.execution.device.stream);
                    ops::dflash_conv(mlp_norm_hidden, conv.dynamic, weight.mlp_conv_base, 0, width,
                                     nullptr, conv.convolved, state.execution.device.stream);
                    if (weight.gate.qdata != nullptr && dflash_is_direct_nvfp4(weight.gate) &&
                        dflash_is_direct_nvfp4(weight.up) && dflash_is_direct_nvfp4(weight.down)) {
                        dflash_nvfp4_mlp_down(conv.convolved, weight.gate, weight.up, weight.down,
                                              roots.intermediate, conv.projected, columns,
                                              state.execution.work, state.execution.device.stream);
                    } else {
                        if (weight.gate.qdata != nullptr) {
                            auto gu_scope = state.execution.work.scope();
                            Tensor g_out = state.execution.work.alloc(DType::BF16, {weight.gate.n, columns});
                            Tensor u_out = state.execution.work.alloc(DType::BF16, {weight.up.n, columns});
                            dflash_q4_linear(conv.convolved, weight.gate, g_out, state.execution.device.stream);
                            dflash_q4_linear(conv.convolved, weight.up, u_out, state.execution.device.stream);
                            ops::silu_mul(g_out, u_out, roots.intermediate, state.execution.device.stream);
                        } else {
                            dflash_q4_swiglu(conv.convolved, weight.gate_up, roots.intermediate,
                                             state.execution.work, state.execution.device.stream);
                        }
                        dflash_q4_linear(roots.intermediate, weight.down, conv.projected,
                                         state.execution.device.stream);
                    }
                    if (layer + 1 < config.layers || abl_align_mode == 0 || abl_align_mode == 1) {
                        const bool fuse_final_abl =
                            (layer + 1 == config.layers && abl_align_mode == 1 &&
                             final_abl_vec != nullptr);
                        const Tensor& next_norm =
                            (layer + 1 < config.layers)
                                ? state.execution.model.dflash->layers
                                      .at(static_cast<std::size_t>(layer + 1))
                                      .input_norm
                                : state.execution.model.dflash->final_norm;
                        ops::detail::dflash_conv_rmsnorm_launch(
                            conv.projected, conv.dynamic, weight.mlp_conv_base, next_norm,
                            config.rms_epsilon, 1, width, residual, conv_layer_hidden,
                            conv_groups, state.execution.device.stream,
                            fuse_final_abl ? final_abl_vec : nullptr,
                            fuse_final_abl ? final_abl_strength : 0.0F);
                    } else {
                        ops::dflash_conv(conv.projected, conv.dynamic, weight.mlp_conv_base, 1,
                                         width, &residual, residual, state.execution.device.stream);
                    }
                } else if (config.has_conv()) {
                    dflash_q4_linear(roots.hidden, weight.mlp_conv_projection, conv.dynamic,
                                     state.execution.device.stream);
                    ops::dflash_conv(roots.hidden, conv.dynamic, weight.mlp_conv_base, 0, width,
                                     nullptr, conv.convolved, state.execution.device.stream);
                    if (weight.gate.qdata != nullptr && dflash_is_direct_nvfp4(weight.gate) &&
                        dflash_is_direct_nvfp4(weight.up) && dflash_is_direct_nvfp4(weight.down)) {
                        dflash_nvfp4_mlp_down(conv.convolved, weight.gate, weight.up, weight.down,
                                              roots.intermediate, conv.projected, columns,
                                              state.execution.work, state.execution.device.stream);
                    } else {
                        if (weight.gate.qdata != nullptr) {
                            auto gu_scope = state.execution.work.scope();
                            Tensor g_out = state.execution.work.alloc(DType::BF16, {weight.gate.n, columns});
                            Tensor u_out = state.execution.work.alloc(DType::BF16, {weight.up.n, columns});
                            dflash_q4_linear(conv.convolved, weight.gate, g_out, state.execution.device.stream);
                            dflash_q4_linear(conv.convolved, weight.up, u_out, state.execution.device.stream);
                            ops::silu_mul(g_out, u_out, roots.intermediate, state.execution.device.stream);
                        } else {
                            dflash_q4_swiglu(conv.convolved, weight.gate_up, roots.intermediate,
                                             state.execution.work, state.execution.device.stream);
                        }
                        dflash_q4_linear(roots.intermediate, weight.down, conv.projected,
                                         state.execution.device.stream);
                    }
                    ops::dflash_conv(conv.projected, conv.dynamic, weight.mlp_conv_base, 1, width,
                                     &residual, residual, state.execution.device.stream);
                    if (abl_align_mode == 2) {
                        float layer_abl_str = 0.0F;
                        std::size_t tgt_idx = state.execution.model.full_layers.size();
                        if (layer < static_cast<int>(config.target_layers().size()) &&
                            config.target_layers()[static_cast<std::size_t>(layer)] >= 0) {
                            tgt_idx = static_cast<std::size_t>(
                                config.target_layers()[static_cast<std::size_t>(layer)]);
                        }
                        const Tensor* layer_abl_vec =
                            dflash_target_ablation_vec(state.execution.model, tgt_idx, layer_abl_str);
                        if (layer_abl_vec == nullptr || layer_abl_vec->ne[0] != config.hidden) {
                            layer_abl_vec = final_abl_vec;
                            layer_abl_str = final_abl_strength;
                        }
                        if (layer_abl_vec != nullptr) {
                            ops::directional_ablate_inplace(residual, *layer_abl_vec, layer_abl_str,
                                                            state.execution.device.stream);
                        }
                    }
                } else {
                    if (weight.gate.qdata != nullptr) {
                        auto gu_scope = state.execution.work.scope();
                        Tensor g_out = state.execution.work.alloc(DType::BF16, {weight.gate.n, columns});
                        Tensor u_out = state.execution.work.alloc(DType::BF16, {weight.up.n, columns});
                        dflash_q4_linear(roots.hidden, weight.gate, g_out, state.execution.device.stream);
                        dflash_q4_linear(roots.hidden, weight.up, u_out, state.execution.device.stream);
                        ops::silu_mul(g_out, u_out, roots.intermediate, state.execution.device.stream);
                    } else {
                        dflash_q4_swiglu(roots.hidden, weight.gate_up, roots.intermediate,
                                         state.execution.work, state.execution.device.stream);
                    }
                    dflash_q4_linear_add(roots.intermediate, weight.down, residual,
                                         state.execution.work, state.execution.device.stream);
                }
            }
        }

        Tensor proposal_hidden;
        if (use_fused_conv_norm && (abl_align_mode == 0 || abl_align_mode == 1)) {
            if (batch_size == 1 && (config.hidden & 7) == 0) {
                proposal_hidden = conv_layer_hidden.view({config.hidden, width})
                                      .slice(1, 1, static_cast<std::int32_t>(k));
            } else {
                proposal_hidden = state.execution.work.alloc(
                    DType::BF16, {config.hidden, static_cast<std::int32_t>(k) * batch_size});
                ops::detail::dflash_pack_proposal_cols_launch(
                    proposal_hidden.data, conv_layer_hidden.data, config.hidden,
                    static_cast<std::int32_t>(k), batch_size, state.execution.device.stream);
            }
        } else {
            Tensor packed =
                (batch_size == 1 && (config.hidden & 7) == 0)
                    ? residual.view({config.hidden, width}).slice(1, 1, static_cast<std::int32_t>(k))
                    : state.execution.work.alloc(
                          DType::BF16, {config.hidden, static_cast<std::int32_t>(k) * batch_size});
            if (batch_size > 1 || (config.hidden & 7) != 0) {
                ops::detail::dflash_pack_proposal_cols_launch(
                    packed.data, residual.data, config.hidden, static_cast<std::int32_t>(k),
                    batch_size, state.execution.device.stream);
            }
            if (abl_align_mode == 1 && final_abl_vec != nullptr) {
                ops::directional_ablate_inplace(packed, *final_abl_vec, final_abl_strength,
                                                state.execution.device.stream);
            }
            proposal_hidden = state.execution.work.alloc(
                DType::BF16, {config.hidden, static_cast<std::int32_t>(k) * batch_size});
            ops::rmsnorm(packed, state.execution.model.dflash->final_norm, config.rms_epsilon, false,
                         proposal_hidden, state.execution.device.stream);
        }
        Tensor flat_drafts = drafts.view({static_cast<std::int32_t>(k) * batch_size});
        if (config.has_selector() && dflash_selector_enabled()) {
            // DFlash 2: each position's best `selector_top_k` draft logits, walked left to right
            // with a pair score through the selector's codebooks.
            const auto proposals = static_cast<std::int32_t>(k) * batch_size;
            const bool full      = state.execution.proposal_head == ProposalHead::Full;
            if (!full && !state.execution.model.optimized_proposal.has_value()) {
                throw std::logic_error("optimized DFlash proposal head is unavailable");
            }
            auto selector = workspace_recipe::dflash_selector(state.execution.work, proposals, config);
            const Tensor* base_ids =
                full ? nullptr : &state.execution.model.optimized_proposal->token_ids;
            const Tensor* row_ids      = nullptr;
            const Tensor* scratch      = nullptr;
            std::int32_t scored_domain = 0;
            if (ops::detail::dflash_fused_head_supported(state.execution.model.output_head,
                                                         config.selector_top_k, proposals) &&
                ops::detail::dflash_shortlist_views(state.execution.model.output_head, base_ids,
                                                    row_ids, scratch, scored_domain)) {
                ops::dflash_select_top_k_fused(proposal_hidden, state.execution.model.output_head,
                                               row_ids, scored_domain, selector.ids, selector.values,
                                               *scratch, state.execution.device.stream);
            } else {
                const auto rows   = full ? state.execution.model.geometry.output_rows
                                         : state.execution.model.geometry.draft_vocab;
                const auto domain = full ? state.execution.model.geometry.token_domain
                                         : state.execution.model.geometry.draft_vocab;
                Tensor logits = state.execution.work.alloc(DType::BF16, {rows, proposals});
                ops::linear(proposal_hidden,
                            full ? state.execution.model.output_head
                                 : state.execution.model.optimized_proposal->head,
                            logits, state.execution.device.stream);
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
            }
            dflash_q4_linear(proposal_hidden, state.execution.model.dflash->selector_projection,
                             selector.hidden, state.execution.device.stream);
            DraftDistViews dist{};
            if (dflash_sampled_drafts_enabled() && out_dist_ids != nullptr && out_dist_probs != nullptr &&
                out_chosen_prob != nullptr && frame.sampling != nullptr) {
                dist = acquire_draft_dist_views(&state.dflash, config.selector_top_k,
                                                static_cast<std::int32_t>(k), batch_size,
                                                frame.draft_tokens.ne[0], batch_size, false);
            }
            const bool have_conf =
                out_draft_conf != nullptr && out_draft_conf->data != nullptr;
            if (dist.valid()) {
                ops::detail::dflash_select_walk_launch(
                    anchors, selector.ids, selector.values, selector.hidden,
                    state.execution.model.dflash->predecessor_codebook,
                    state.execution.model.dflash->successor_codebook,
                    static_cast<std::int32_t>(k), flat_drafts, state.execution.device.stream,
                    &frontiers, frame.sampling, &dist.ids, &dist.probs, &dist.chosen,
                    dflash_runtime_draw_temp_scale(), have_conf ? out_draft_conf : nullptr,
                    tree_args);
                *out_dist_ids       = dist.ids;
                *out_dist_probs     = dist.probs;
                *out_chosen_prob    = dist.chosen;
                produced_draft_dist = true;
            } else if (have_conf || tree_args != nullptr) {
                ops::detail::dflash_select_walk_launch(
                    anchors, selector.ids, selector.values, selector.hidden,
                    state.execution.model.dflash->predecessor_codebook,
                    state.execution.model.dflash->successor_codebook, static_cast<std::int32_t>(k),
                    flat_drafts, state.execution.device.stream, nullptr, nullptr, nullptr,
                    nullptr, nullptr, -1.0F, have_conf ? out_draft_conf : nullptr, tree_args);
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

struct ScopedSpeculativeTierHint {
    int previous = ops::detail::speculative_round_get_tier_hint();
    explicit ScopedSpeculativeTierHint(int tier) noexcept {
        ops::detail::speculative_round_set_tier_hint(tier);
    }
    ~ScopedSpeculativeTierHint() { ops::detail::speculative_round_set_tier_hint(previous); }
};



struct DFlashVariantGraphEntry {
    int device_id                = -1;
    const void* base_exec        = nullptr;
    const void* egress_ptr       = nullptr;
    const void* ingress_ptr      = nullptr;
    const void* host_egress_ptr  = nullptr;
    const void* host_ingress_ptr = nullptr;
    const void* dflash_ptr       = nullptr;
    const void* work_ptr         = nullptr;
    const void* constraints_ptr  = nullptr;
    const void* replay_ptr       = nullptr;
    const void* head_qdata       = nullptr;
    int lora_active              = 0;
    int variant_key              = 0;
    std::int32_t batch_size      = 0;
    std::uint32_t k              = 0;
    std::uint32_t local_min      = 0;
    std::uint32_t local_max      = 0;
    std::uint32_t full_min       = 0;
    std::uint32_t full_max       = 0;
    std::uint32_t target_min     = 0;
    std::uint32_t target_max     = 0;
    std::uint64_t last_use       = 0;
    DecodeGraphDefinition def;
    DecodeGraphExecutable exec;
};

struct DFlashVariantGraphRegistry {
    std::mutex mu;
    std::atomic<std::uint64_t> epoch{1};
    std::uint64_t use_seq = 0;
    std::vector<std::shared_ptr<DFlashVariantGraphEntry>> entries;
};

inline DFlashVariantGraphRegistry& dflash_variant_graph_registry() {
    static DFlashVariantGraphRegistry* r = new DFlashVariantGraphRegistry();
    return *r;
}

inline std::size_t dflash_available_device_bytes(int dev_id) {
    (void)dev_id;
    std::size_t free_bytes  = 0;
    std::size_t total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    return free_bytes;
}

struct DFlashTlsVariantCache {
    std::uint64_t epoch          = 0;
    int dev_id                   = -1;
    const void* base_exec        = nullptr;
    const void* egress_ptr       = nullptr;
    const void* ingress_ptr      = nullptr;
    const void* host_egress_ptr  = nullptr;
    const void* host_ingress_ptr = nullptr;
    const void* dflash_ptr       = nullptr;
    const void* work_ptr         = nullptr;
    const void* constraints_ptr  = nullptr;
    const void* replay_ptr       = nullptr;
    const void* head_qdata       = nullptr;
    int lora_active              = 0;
    int variant_key              = 0;
    std::int32_t batch_size      = 0;
    std::uint32_t k              = 0;
    std::uint32_t local_min      = 0;
    std::uint32_t local_max      = 0;
    std::uint32_t full_min       = 0;
    std::uint32_t full_max       = 0;
    std::uint32_t target_min     = 0;
    std::uint32_t target_max     = 0;
    std::shared_ptr<DFlashVariantGraphEntry> item;
};

inline DFlashTlsVariantCache& dflash_tls_variant_cache() {
    thread_local DFlashTlsVariantCache cache{};
    return cache;
}

inline void invalidate_dflash_solo_caches(int dev_id, const DFlashBatchContext& state);

inline void invalidate_dflash_variant_graphs(const DFlashBatchContext& state) {
    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess) {
        (void)cudaGetLastError();
        return;
    }
    const void* egress_ptr       = state.frame.egress.data;
    const void* dflash_ptr       = &state.dflash;
    const void* host_egress_ptr  = &state.host_egress;
    const void* host_ingress_ptr = &state.host_ingress;
    auto& reg                    = dflash_variant_graph_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    const std::size_t before = reg.entries.size();
    reg.entries.erase(
        std::remove_if(reg.entries.begin(), reg.entries.end(),
                       [&](const std::shared_ptr<DFlashVariantGraphEntry>& entry) {
                           return entry && entry->device_id == dev_id &&
                                  (entry->egress_ptr == egress_ptr ||
                                   entry->dflash_ptr == dflash_ptr ||
                                   entry->host_egress_ptr == host_egress_ptr ||
                                   entry->host_ingress_ptr == host_ingress_ptr);
                       }),
        reg.entries.end());
    if (reg.entries.size() != before) {
        reg.epoch.fetch_add(1, std::memory_order_acq_rel);
    }
    invalidate_dflash_solo_caches(dev_id, state);
}

inline bool& dflash_round_cold_flag() noexcept {
    thread_local bool cold = false;
    return cold;
}

template <class Body>
void run_dflash_variant_graph(DFlashBatchContext& state, DecodeGraphExecutable* base_exec,
                              int variant_key, std::int32_t batch_size, std::uint32_t k,
                              DFlashEnvelopes envelopes, ops::GqaExecutionEnvelope target_envelope,
                              Body&& body) {
    if (base_exec == nullptr) {
        dflash_round_cold_flag() = true;
        body();
        return;
    }
    const cudaStream_t stream = state.execution.device.stream;
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) != cudaSuccess ||
        cap_status != cudaStreamCaptureStatusNone) {
        body();
        return;
    }
    int dev_id = 0;
    CUDA_CHECK(cudaGetDevice(&dev_id));
    const void* egress_ptr       = state.frame.egress.data;
    const void* ingress_ptr      = state.frame.ingress.data;
    const void* host_egress_ptr  = &state.host_egress;
    const void* host_ingress_ptr = &state.host_ingress;
    const void* dflash_ptr       = &state.dflash;
    const void* work_ptr         = &state.execution.work;
    const void* constraints_ptr  = state.execution.constraints;
    const void* replay_ptr       = state.execution.replay_records;
    const void* head_qdata       = state.execution.model.output_head.qdata;
    const int lora_flag          = ops::lora_active() ? 1 : 0;

    auto& reg                    = dflash_variant_graph_registry();
    const std::uint64_t cur_epoch = reg.epoch.load(std::memory_order_acquire);
    DFlashTlsVariantCache& tls_var = dflash_tls_variant_cache();
    if (tls_var.item != nullptr && tls_var.epoch == cur_epoch && tls_var.dev_id == dev_id &&
        tls_var.base_exec == base_exec && tls_var.egress_ptr == egress_ptr &&
        tls_var.ingress_ptr == ingress_ptr && tls_var.host_egress_ptr == host_egress_ptr &&
        tls_var.host_ingress_ptr == host_ingress_ptr && tls_var.dflash_ptr == dflash_ptr &&
        tls_var.work_ptr == work_ptr && tls_var.constraints_ptr == constraints_ptr &&
        tls_var.replay_ptr == replay_ptr && tls_var.head_qdata == head_qdata &&
        tls_var.lora_active == lora_flag && tls_var.variant_key == variant_key &&
        tls_var.batch_size == batch_size && tls_var.k == k &&
        tls_var.local_min == envelopes.local.min_context &&
        tls_var.local_max == envelopes.local.max_context &&
        tls_var.full_min == envelopes.full.min_context &&
        tls_var.full_max == envelopes.full.max_context &&
        tls_var.target_min == target_envelope.min_visible_keys &&
        tls_var.target_max == target_envelope.max_visible_keys && tls_var.item->exec.ready()) {
        tls_var.item->exec.launch(stream);
        return;
    }

    std::lock_guard<std::mutex> lock(reg.mu);
    const std::uint64_t locked_epoch = reg.epoch.load(std::memory_order_acquire);
    const auto same_static_identity = [&](const DFlashVariantGraphEntry& entry) {
        return entry.device_id == dev_id && entry.base_exec == base_exec &&
               entry.egress_ptr == egress_ptr && entry.ingress_ptr == ingress_ptr &&
               entry.host_egress_ptr == host_egress_ptr &&
               entry.host_ingress_ptr == host_ingress_ptr && entry.dflash_ptr == dflash_ptr &&
               entry.work_ptr == work_ptr && entry.constraints_ptr == constraints_ptr &&
               entry.replay_ptr == replay_ptr && entry.head_qdata == head_qdata &&
               entry.lora_active == lora_flag && entry.variant_key == variant_key &&
               entry.batch_size == batch_size && entry.k == k;
    };
    std::shared_ptr<DFlashVariantGraphEntry> same_topo_fallback;
    std::size_t same_identity_buckets = 0;
    for (const auto& entry : reg.entries) {
        if (!entry || !same_static_identity(*entry) || !entry->exec.ready()) { continue; }
        ++same_identity_buckets;
        if (entry->local_min == envelopes.local.min_context &&
            entry->local_max == envelopes.local.max_context &&
            entry->full_min == envelopes.full.min_context &&
            entry->full_max == envelopes.full.max_context &&
            entry->target_min == target_envelope.min_visible_keys &&
            entry->target_max == target_envelope.max_visible_keys) {
            entry->last_use = ++reg.use_seq;
            tls_var = {locked_epoch,
                       dev_id,
                       base_exec,
                       egress_ptr,
                       ingress_ptr,
                       host_egress_ptr,
                       host_ingress_ptr,
                       dflash_ptr,
                       work_ptr,
                       constraints_ptr,
                       replay_ptr,
                       head_qdata,
                       lora_flag,
                       variant_key,
                       batch_size,
                       k,
                       envelopes.local.min_context,
                       envelopes.local.max_context,
                       envelopes.full.min_context,
                       envelopes.full.max_context,
                       target_envelope.min_visible_keys,
                       target_envelope.max_visible_keys,
                       entry};
            entry->exec.launch(stream);
            return;
        }
        if (same_topo_fallback == nullptr || entry->last_use < same_topo_fallback->last_use) {
            same_topo_fallback = entry;
        }
    }
    constexpr std::size_t kVariantGraphBucketCacheFloorBytes = 512ULL * 1024ULL * 1024ULL;
    constexpr std::size_t kMaxVariantBucketsPerKey           = 8;
    const std::size_t kVariantGraphSoftFloorBytes =
        (batch_size <= 2 ? 128ULL : 192ULL) * 1024ULL * 1024ULL;
    const std::size_t kVariantGraphHardFloorBytes =
        (batch_size <= 2 ? 64ULL : 192ULL) * 1024ULL * 1024ULL;
    std::size_t avail_bytes = dflash_available_device_bytes(dev_id);
    if (same_topo_fallback != nullptr &&
        (avail_bytes < kVariantGraphBucketCacheFloorBytes ||
         same_identity_buckets >= kMaxVariantBucketsPerKey)) {
        same_topo_fallback->last_use = ++reg.use_seq;
        state.execution.work.reset();
        same_topo_fallback->def.capture(stream, body);
        state.execution.work.reset();
        if (same_topo_fallback->exec.update(same_topo_fallback->def)) {
            same_topo_fallback->exec.upload(stream);
        }
        same_topo_fallback->local_min  = envelopes.local.min_context;
        same_topo_fallback->local_max  = envelopes.local.max_context;
        same_topo_fallback->full_min   = envelopes.full.min_context;
        same_topo_fallback->full_max   = envelopes.full.max_context;
        same_topo_fallback->target_min = target_envelope.min_visible_keys;
        same_topo_fallback->target_max = target_envelope.max_visible_keys;
        tls_var = {locked_epoch,
                   dev_id,
                   base_exec,
                   egress_ptr,
                   ingress_ptr,
                   host_egress_ptr,
                   host_ingress_ptr,
                   dflash_ptr,
                   work_ptr,
                   constraints_ptr,
                   replay_ptr,
                   head_qdata,
                   lora_flag,
                   variant_key,
                   batch_size,
                   k,
                   envelopes.local.min_context,
                   envelopes.local.max_context,
                   envelopes.full.min_context,
                   envelopes.full.max_context,
                   target_envelope.min_visible_keys,
                   target_envelope.max_visible_keys,
                   same_topo_fallback};
        same_topo_fallback->exec.launch(stream);
        return;
    }
    while (avail_bytes < kVariantGraphSoftFloorBytes) {
        auto victim = reg.entries.end();
        for (int pass = 0; pass < 2 && victim == reg.entries.end(); ++pass) {
            for (auto it = reg.entries.begin(); it != reg.entries.end(); ++it) {
                const auto& cand = *it;
                if (!cand || cand->device_id != dev_id) { continue; }
                if (pass == 0 && cand->batch_size <= 2) { continue; }
                if (pass == 1 && cand->last_use + 4 >= reg.use_seq &&
                    avail_bytes >= (64ULL << 20)) {
                    continue;
                }
                if (victim == reg.entries.end() || cand->last_use < (*victim)->last_use) {
                    victim = it;
                }
            }
        }
        if (victim == reg.entries.end()) { break; }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (tls_var.item.get() == victim->get()) { tls_var = {}; }
        (*victim)->exec = DecodeGraphExecutable{};
        reg.entries.erase(victim);
        reg.epoch.fetch_add(1, std::memory_order_acq_rel);
        const auto ev = dflash_graph_eviction_count().fetch_add(1, std::memory_order_relaxed) + 1;
        avail_bytes = dflash_available_device_bytes(dev_id);
        if (ev == 1 || (ev % 16 == 0)) {
            std::fprintf(stderr, "dflash: evicted variant graph (total=%llu, avail=%.1f MiB)\n",
                         static_cast<unsigned long long>(ev), static_cast<double>(avail_bytes) / (1024.0 * 1024.0));
        }
    }
    if (avail_bytes < kVariantGraphHardFloorBytes) {
        const auto fb = dflash_eager_fallback_count().fetch_add(1, std::memory_order_relaxed) + 1;
        if (fb == 1 || (fb % 32 == 0)) {
            std::fprintf(stderr, "dflash: variant graph eager fallback #%llu (batch=%d, avail=%.1f MiB < floor=%.1f MiB)\n",
                         static_cast<unsigned long long>(fb), batch_size,
                         static_cast<double>(avail_bytes) / (1024.0 * 1024.0),
                         static_cast<double>(kVariantGraphHardFloorBytes) / (1024.0 * 1024.0));
        }
        state.execution.work.reset();
        body();
        state.execution.work.reset();
        return;
    }

    ops::detail::bf16_cublaslt_prewarm();
    ops::detail::fp8_cublaslt_prewarm();
    ops::detail::nvfp4_cublaslt_prewarm();
    auto built              = std::make_shared<DFlashVariantGraphEntry>();
    built->last_use         = ++reg.use_seq;
    built->device_id        = dev_id;
    built->base_exec        = base_exec;
    built->egress_ptr       = egress_ptr;
    built->ingress_ptr      = ingress_ptr;
    built->host_egress_ptr  = host_egress_ptr;
    built->host_ingress_ptr = host_ingress_ptr;
    built->dflash_ptr       = dflash_ptr;
    built->work_ptr         = work_ptr;
    built->constraints_ptr  = constraints_ptr;
    built->replay_ptr       = replay_ptr;
    built->head_qdata       = head_qdata;
    built->lora_active      = lora_flag;
    built->variant_key      = variant_key;
    built->batch_size       = batch_size;
    built->k                = k;
    built->local_min        = envelopes.local.min_context;
    built->local_max        = envelopes.local.max_context;
    built->full_min         = envelopes.full.min_context;
    built->full_max         = envelopes.full.max_context;
    built->target_min       = target_envelope.min_visible_keys;
    built->target_max       = target_envelope.max_visible_keys;
    state.execution.work.reset();
    dflash_round_cold_flag() = true;
    built->def.capture(stream, body);
    built->exec.instantiate(built->def);
    built->exec.upload(stream);
    built->exec.launch(stream);
    reg.entries.push_back(built);
    tls_var = {locked_epoch,
               dev_id,
               base_exec,
               egress_ptr,
               ingress_ptr,
               host_egress_ptr,
               host_ingress_ptr,
               dflash_ptr,
               work_ptr,
               constraints_ptr,
               replay_ptr,
               head_qdata,
               lora_flag,
               variant_key,
               batch_size,
               k,
               envelopes.local.min_context,
               envelopes.local.max_context,
               envelopes.full.min_context,
               envelopes.full.max_context,
               target_envelope.min_visible_keys,
               target_envelope.max_visible_keys,
               std::move(built)};
}

inline int parse_strict_bool_env(const char* name) noexcept {
    const char* raw = std::getenv(name);
    if (raw == nullptr || *raw == '\0') { return -1; }
    if (std::strcmp(raw, "0") == 0 || std::strcmp(raw, "false") == 0) { return 0; }
    if (std::strcmp(raw, "1") == 0 || std::strcmp(raw, "true") == 0) { return 1; }
    std::fprintf(stderr, "dflash: invalid %s='%s' (expected 0|1|true|false); using default\n", name, raw);
    return -1;
}
inline float parse_strict_float_env(const char* name, float lo_excl, float hi_incl, float fallback) noexcept {
    const char* raw = std::getenv(name);
    if (raw == nullptr || *raw == '\0') { return fallback; }
    errno = 0;
    char* end = nullptr;
    const float value = std::strtof(raw, &end);
    if (end != raw && *end == '\0' && errno == 0 && std::isfinite(value) &&
        value > lo_excl && value <= hi_incl) {
        return value;
    }
    std::fprintf(stderr, "dflash: invalid %s='%s' (expected (%.2f, %.2f]); using %.2f\n",
                 name, raw, static_cast<double>(lo_excl), static_cast<double>(hi_incl),
                 static_cast<double>(fallback));
    return fallback;
}

inline bool dflash_tree_verify_enabled(bool default_enabled = true) noexcept {
    static const int env_override = parse_strict_bool_env("LUMENFOLD_DFLASH_TREE_VERIFY");
    return (env_override >= 0) ? (env_override != 0) : default_enabled;
}

inline std::int32_t dflash_tree_verify_max_nodes_override() noexcept {
    static const std::int32_t max_n = []() -> std::int32_t {
        const char* raw = std::getenv("LUMENFOLD_DFLASH_TREE_M");
        if (raw != nullptr && *raw != '\0') {
            errno = 0;
            char* end        = nullptr;
            const long value = std::strtol(raw, &end, 10);
            if (end != raw && *end == '\0' && errno == 0 && value >= 4 && value <= ops::kSpeculativeTreeMaxNodes) {
                return static_cast<std::int32_t>(value);
            }
            std::fprintf(stderr, "dflash: invalid LUMENFOLD_DFLASH_TREE_M='%s' (expected [4, %d]); using default\n",
                         raw, static_cast<int>(ops::kSpeculativeTreeMaxNodes));
        }
        return -1;
    }();
    return max_n;
}

inline std::int32_t dflash_tree_verify_max_nodes() noexcept {
    const std::int32_t ov = dflash_tree_verify_max_nodes_override();
    return (ov >= 4) ? ov : std::int32_t{16};
}

inline bool dflash_batch_tree_enabled() noexcept {
    static const int ov = parse_strict_bool_env("LUMENFOLD_DFLASH_BATCH_TREE");
    return ov < 0 ? true : (ov != 0);
}

inline std::int32_t dflash_tree_verify_long_ctx_max_nodes(std::uint32_t max_visible_keys,
                                                          std::int32_t base_m,
                                                          bool is_dense_global_kv = false) noexcept {
    static const std::uint32_t threshold = [] {
        const char* raw = std::getenv("LUMENFOLD_DFLASH_TREE_LONG_CTX_THRESHOLD");
        if (raw != nullptr && *raw != '\0') {
            char* end             = nullptr;
            const unsigned long v = std::strtoul(raw, &end, 10);
            if (end != raw && *end == '\0') { return static_cast<std::uint32_t>(v); }
        }
        return std::uint32_t{49152U}; // 48K
    }();
    static const std::int32_t long_m_override = []() -> std::int32_t {
        const char* raw = std::getenv("LUMENFOLD_DFLASH_TREE_LONG_CTX_MAX_NODES");
        if (raw != nullptr && *raw != '\0') {
            char* end    = nullptr;
            const long v = std::strtol(raw, &end, 10);
            if (end != raw && *end == '\0' && v >= 4 && v <= ops::kSpeculativeTreeMaxNodes) {
                return static_cast<std::int32_t>(v);
            }
        }
        return -1;
    }();
    if (threshold > 0U && max_visible_keys >= threshold) {
        if (long_m_override >= 4) { return std::clamp<std::int32_t>(long_m_override, 4, base_m); }
        return is_dense_global_kv ? base_m : std::clamp<std::int32_t>(8, 4, base_m);
    }
    return base_m;
}

inline std::uint32_t dflash_tree_verify_max_ctx(bool is_dense_global_kv) noexcept {
    (void)is_dense_global_kv;
    static const std::int64_t env_override = []() -> std::int64_t {
        const char* raw = std::getenv("LUMENFOLD_DFLASH_TREE_MAX_CTX");
        if (raw != nullptr && *raw != '\0') {
            char* end             = nullptr;
            const unsigned long v = std::strtoul(raw, &end, 10);
            if (end != raw && *end == '\0') { return static_cast<std::int64_t>(v); }
        }
        return -1;
    }();
    if (env_override >= 0) { return static_cast<std::uint32_t>(env_override); }
    // No hardcoded 48K cliff: SoloRoutePolicy selects SoloCond vs PackedTree Mode A vs Sequoia
    // online per context band and sampling class using live accepted-tokens / GPU-ms utility.
    return std::uint32_t{0U};
}

inline bool dflash_doorbell_enabled() noexcept {
    static const int ov = parse_strict_bool_env("LUMENFOLD_DFLASH_DOORBELL");
    return ov < 0 ? true : (ov != 0);
}

inline float dflash_tree_verify_p1_threshold() noexcept {
    static const float thresh = parse_strict_float_env("LUMENFOLD_DFLASH_TREE_P1", 0.0F, 1.0F, 0.82F);
    return thresh;
}

inline bool dflash_tree_verify_force() noexcept {
    static const int ov = parse_strict_bool_env("LUMENFOLD_DFLASH_TREE_FORCE");
    return ov > 0;
}

inline float dflash_tree_edge_scale() noexcept {
    static const float scale = parse_strict_float_env("LUMENFOLD_DFLASH_TREE_SCALE", 0.05F, 2.0F, 0.60F);
    return scale;
}

inline bool dflash_tree_use_sequoia() noexcept {
    static const int ov = parse_strict_bool_env("LUMENFOLD_DFLASH_TREE_SEQUOIA");
    return ov > 0;
}

inline bool dflash_tree_allow_uncoupled_t() noexcept {
    static const int ov = parse_strict_bool_env("LUMENFOLD_DFLASH_TREE_ALLOW_UNCOUPLED_T");
    return ov < 0 ? true : (ov != 0);
}

inline float dflash_tree_verify_conf_threshold() noexcept {
    static const float thresh = parse_strict_float_env("LUMENFOLD_DFLASH_TREE_CONF", 0.0F, 1.0F, 0.88F);
    return thresh;
}

struct DFlashTreeVerifySlab {
    int device_id                      = -1;
    std::int32_t alloc_max_nodes       = 0;
    std::int32_t alloc_batch           = 0;
    std::int32_t max_nodes             = 0;
    std::int32_t batch_size            = 1;
    std::int32_t output_rows           = 0;
    std::int32_t hidden_rows           = 0;
    std::int32_t feature_rows          = 0;
    std::int32_t indexer_head_dim      = 0;
    std::int32_t full_layers           = 0;
    std::int32_t q_top_k               = 0;
    DType logits_dtype                 = DType::BF16;

    void* backing                      = nullptr;
    std::size_t backing_bytes          = 0;
    void* replay_backing               = nullptr;
    std::size_t replay_backing_bytes   = 0;
    std::unique_ptr<DeviceBuffer> extra_work_buf;
    std::unique_ptr<WorkspaceArena> extra_work_arena;

    Tensor verify_ids;
    Tensor drafts;
    Tensor parents;
    Tensor depths;
    Tensor zero_depths;
    Tensor ancestor_masks;
    Tensor active;
    Tensor width_out;
    Tensor policy_extents;
    Tensor policy_valid_cols;
    Tensor node_cap;
    Tensor lane_zero;
    Tensor lane_ids;
    Tensor base_rope;
    Tensor winning_nodes;
    Tensor winning_leaf;
    Tensor cache_positions;
    Tensor rope_positions;
    Tensor compact_rope_positions;
    Tensor dflash_rope_positions;
    Tensor qsa_select_positions;
    Tensor qsa_dummy_pos;
    Tensor target_tokens;
    Tensor licensed_tokens;
    Tensor target_logits;
    Tensor target_hidden;
    Tensor pending_features;
    Tensor qsa_raw_keys;
    Tensor tree_q_ids;
    Tensor tree_q_probs;
    Tensor suffix_branch_tokens;
    Tensor suffix_branch_len;

    bool has_replay = false;
    GdnReplayRecords replay_records;
    std::vector<TextTreeVerifyContext::QsaLayerCapture> qsa_captures;
    std::int32_t num_qsa_captures = 0;

    ~DFlashTreeVerifySlab() { release(); }

    void release() noexcept {
        int cur = -1;
        bool switched = false;
        if (device_id >= 0 && cudaGetDevice(&cur) == cudaSuccess && cur != device_id) {
            switched = (cudaSetDevice(device_id) == cudaSuccess);
        }
        extra_work_arena.reset();
        extra_work_buf.reset();
        if (replay_backing != nullptr) {
            (void)cudaFree(replay_backing);
            replay_backing       = nullptr;
            replay_backing_bytes = 0;
        }
        if (backing != nullptr) {
            (void)cudaFree(backing);
            backing       = nullptr;
            backing_bytes = 0;
        }
        if (switched) { (void)cudaSetDevice(cur); }
    }

    void ensure(const DFlashBatchContext& state, std::int32_t M, std::int32_t B = 1) {
        int dev = 0;
        CUDA_CHECK(cudaGetDevice(&dev));
        const auto& g            = state.execution.model.geometry;
        const std::int32_t o_r   = state.frame.target_logits.ne[0];
        const std::int32_t h_r   = state.frame.target_hidden.ne[0];
        const std::int32_t f_r   = g.dflash.feature_rows;
        const std::int32_t iq_d  = std::max<std::int32_t>(0, g.indexer_head_dim);
        const std::int32_t n_fl =
            std::max<std::int32_t>(1, static_cast<std::int32_t>(state.text_cache.layers()));
        const std::int32_t q_k   = std::max<std::int32_t>(0, g.dflash.selector_top_k);
        const DType l_dt         = state.frame.target_logits.dtype;
        const bool want_replay   = (B == 1) && (state.execution.replay_records != nullptr);

        const bool shape_matches =
            backing != nullptr && device_id == dev && alloc_max_nodes >= M && alloc_batch >= B &&
            output_rows == o_r && hidden_rows == h_r && feature_rows == f_r &&
            indexer_head_dim == iq_d && full_layers == n_fl && q_top_k == q_k &&
            logits_dtype == l_dt && has_replay == want_replay;
        if (shape_matches && max_nodes == M && batch_size == B) {
            return;
        }

        // Allocate once for the full range used by this slab so B=1 mode switches (8/16/32)
        // and B=2..8 batch changes (8/16) never reallocate or invalidate captured graph pointers.
        const std::int32_t cap_M =
            shape_matches
                ? alloc_max_nodes
                : ((B > 1)
                       ? std::max<std::int32_t>({alloc_max_nodes, M, std::int32_t{16}})
                       : std::max<std::int32_t>(
                             {alloc_max_nodes, M, ops::kSpeculativeTreeMaxNodes}));
        const std::int32_t cap_B =
            shape_matches
                ? alloc_batch
                : ((B > 1) ? std::max<std::int32_t>(alloc_batch, std::int32_t{8})
                           : std::int32_t{1});
        const std::size_t cap_cols =
            static_cast<std::size_t>(cap_M) * static_cast<std::size_t>(cap_B);
        const std::size_t cap_b_u = static_cast<std::size_t>(cap_B);

        const auto align256 = [](std::size_t n) -> std::size_t {
            return (n + 255U) & ~std::size_t{255U};
        };
        std::size_t total = 0;
        const auto reserve = [&](std::size_t bytes) -> std::size_t {
            const std::size_t off = total;
            total += align256(std::max<std::size_t>(bytes, 16U));
            return off;
        };

        const std::size_t off_logits =
            reserve(static_cast<std::size_t>(o_r) * cap_cols * dtype_size(l_dt));
        const std::size_t off_hidden =
            reserve(static_cast<std::size_t>(h_r) * cap_cols * sizeof(std::uint16_t));
        const std::size_t off_pending =
            reserve(static_cast<std::size_t>(f_r) * cap_cols * sizeof(std::uint16_t));
        const std::size_t off_qsa =
            iq_d > 0 ? reserve(static_cast<std::size_t>(iq_d) * cap_cols *
                               static_cast<std::size_t>(n_fl) * sizeof(std::uint16_t))
                     : 0U;
        const std::size_t off_vids   = reserve(cap_cols * sizeof(std::int32_t));
        const std::size_t off_drafts = reserve(cap_cols * sizeof(std::int32_t));
        const std::size_t off_par    = reserve(cap_cols * sizeof(std::int8_t));
        const std::size_t off_dep    = reserve(cap_cols * sizeof(std::int8_t));
        const std::size_t off_zdep   = reserve(cap_cols * sizeof(std::int8_t));
        const std::size_t off_msk    = reserve(cap_cols * sizeof(std::uint32_t));
        const std::size_t off_act    = reserve(cap_b_u * sizeof(std::int32_t));
        const std::size_t off_wout   = reserve(cap_b_u * sizeof(std::int32_t));
        const std::size_t off_ext    = reserve(cap_b_u * sizeof(std::int32_t));
        const std::size_t off_vcols  = reserve(cap_b_u * sizeof(std::int32_t));
        const std::size_t off_ncap   = reserve(cap_b_u * sizeof(std::int32_t));
        const std::size_t off_lids   = reserve(cap_b_u * sizeof(std::int32_t));
        const std::size_t off_brope  = reserve(cap_b_u * sizeof(std::int32_t));
        const std::size_t off_wnodes = reserve(cap_cols * sizeof(std::int32_t));
        const std::size_t off_wleaf  = reserve(cap_b_u * sizeof(std::int32_t));
        const std::size_t off_cpos   = reserve(cap_cols * sizeof(std::int32_t));
        const std::size_t off_rpos   = reserve(cap_cols * sizeof(std::int32_t));
        const std::size_t off_crpos  = reserve(cap_cols * sizeof(std::int32_t));
        const std::size_t off_dfrpos = reserve(cap_cols * sizeof(std::int32_t));
        const std::size_t off_qsapos = reserve(cap_cols * sizeof(std::int32_t));
        const std::size_t off_qsadum = reserve(cap_cols * sizeof(std::int32_t));
        const std::size_t off_ttok   = reserve(cap_cols * sizeof(std::int32_t));
        const std::size_t off_ltok   = reserve(cap_cols * sizeof(std::int32_t));
        const std::size_t q_elems =
            cap_cols * static_cast<std::size_t>(std::max<std::int32_t>(1, q_k));
        const std::size_t off_qids    = reserve(q_elems * sizeof(std::int32_t));
        const std::size_t off_qprobs  = reserve(q_elems * sizeof(float));
        const std::size_t off_sfx_tok = reserve(cap_cols * sizeof(std::int32_t));
        const std::size_t off_sfx_len = reserve(cap_b_u * sizeof(std::int32_t));

        if (!shape_matches) {
            release();
            device_id        = dev;
            alloc_max_nodes  = cap_M;
            alloc_batch      = cap_B;
            output_rows      = o_r;
            hidden_rows      = h_r;
            feature_rows     = f_r;
            indexer_head_dim = iq_d;
            full_layers      = n_fl;
            q_top_k          = q_k;
            logits_dtype     = l_dt;
            has_replay       = want_replay;

            CUDA_CHECK(cudaMalloc(&backing, total));
            backing_bytes = total;
            CUDA_CHECK(cudaMemset(backing, 0, total));

            std::vector<std::int32_t> h_lids(cap_b_u, 0);
            for (std::size_t r = 0; r < cap_b_u; ++r) {
                h_lids[r] = static_cast<std::int32_t>(r);
            }
            CUDA_CHECK(cudaMemcpy(static_cast<std::byte*>(backing) + off_lids, h_lids.data(),
                                  cap_b_u * sizeof(std::int32_t), cudaMemcpyHostToDevice));

            qsa_captures.resize(static_cast<std::size_t>(n_fl));
            num_qsa_captures = 0;

            if (want_replay) {
                GdnReplayRecordSpec rspec = state.execution.replay_records->spec;
                rspec.record_capacity     = 1;
                rspec.width               = cap_M;
                rspec.pending_slots       = 0;
                LayoutBuilder builder;
                const GdnReplayRecordLayout rlayout = plan_gdn_replay_records(builder, rspec);
                replay_backing_bytes                = rlayout.payload_bytes();
                CUDA_CHECK(cudaMalloc(&replay_backing, replay_backing_bytes));
                replay_records = GdnReplayRecords(
                    DeviceSpan{replay_backing, replay_backing_bytes}, rlayout);
            }

            const std::size_t accept_bytes =
                ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(
                    g.token_domain, cap_M - 1, cap_M - 1, cap_B, cap_B,
                    family::dspark_drafter<Variant>(g));
            const std::size_t wanted_work = accept_bytes + (64ULL << 20);
            if (state.execution.work.capacity() < wanted_work) {
                extra_work_buf   = std::make_unique<DeviceBuffer>(wanted_work);
                extra_work_arena = std::make_unique<WorkspaceArena>(
                    DeviceSpan{extra_work_buf->p, extra_work_buf->bytes});
            }
        }

        max_nodes  = M;
        batch_size = B;
        auto* base = static_cast<std::byte*>(backing);
        target_logits         = Tensor(base + off_logits, l_dt, {o_r, M, B});
        target_hidden         = Tensor(base + off_hidden, DType::BF16, {h_r, M, B});
        pending_features      = Tensor(base + off_pending, DType::BF16, {f_r, M, B});
        qsa_raw_keys          = iq_d > 0 ? Tensor(base + off_qsa, DType::BF16, {iq_d, M, n_fl}) : Tensor{};
        verify_ids            = Tensor(base + off_vids, DType::I32, {M, B});
        drafts                = Tensor(base + off_drafts, DType::I32, {M - 1, B});
        parents               = Tensor(base + off_par, DType::I8, {M, B});
        depths                = Tensor(base + off_dep, DType::I8, {M, B});
        zero_depths           = Tensor(base + off_zdep, DType::I8, {M, B});
        ancestor_masks        = Tensor(base + off_msk, DType::I32, {M, B}); // U32 backing
        active                = Tensor(base + off_act, DType::I32, {B});
        width_out             = Tensor(base + off_wout, DType::I32, {B});
        policy_extents        = Tensor(base + off_ext, DType::I32, {B});
        policy_valid_cols     = Tensor(base + off_vcols, DType::I32, {B});
        node_cap              = Tensor(base + off_ncap, DType::I32, {B});
        lane_ids              = Tensor(base + off_lids, DType::I32, {B});
        lane_zero             = lane_ids.slice(0, 0, 1);
        base_rope             = Tensor(base + off_brope, DType::I32, {B});
        winning_nodes         = Tensor(base + off_wnodes, DType::I32, {M, B});
        winning_leaf          = Tensor(base + off_wleaf, DType::I32, {B});
        cache_positions        = Tensor(base + off_cpos, DType::I32, {M, B});
        rope_positions         = Tensor(base + off_rpos, DType::I32, {M, B});
        compact_rope_positions = Tensor(base + off_crpos, DType::I32, {M, B});
        dflash_rope_positions  = Tensor(base + off_dfrpos, DType::I32, {M, B});
        qsa_select_positions  = Tensor(base + off_qsapos, DType::I32, {M, B});
        qsa_dummy_pos         = Tensor(base + off_qsadum, DType::I32, {M, B});
        target_tokens         = Tensor(base + off_ttok, DType::I32, {M, B});
        licensed_tokens       = Tensor(base + off_ltok, DType::I32, {M, B});
        tree_q_ids            = q_k > 0 ? Tensor(base + off_qids, DType::I32, {q_k, M, B}) : Tensor{};
        tree_q_probs          = q_k > 0 ? Tensor(base + off_qprobs, DType::FP32, {q_k, M, B}) : Tensor{};
        suffix_branch_tokens  = Tensor(base + off_sfx_tok, DType::I32, {M, B});
        suffix_branch_len     = Tensor(base + off_sfx_len, DType::I32, {B});
    }
};

struct DFlashBatchTreeState {
    static constexpr std::int32_t kMaxBatch = 8;
    int device_id                           = -1;
    const void* key                         = nullptr;
    std::int32_t* h_node_caps               = nullptr;
    std::int32_t* h_node_caps_dev           = nullptr;
    std::int32_t* h_base_rope               = nullptr;
    std::int32_t* h_base_rope_dev           = nullptr;
    std::unique_ptr<DFlashTreeVerifySlab> tree_slab;
};

struct DFlashBatchTreeRegistry {
    std::mutex mu;
    std::vector<std::unique_ptr<DFlashBatchTreeState>> entries;
    ~DFlashBatchTreeRegistry() {
        int cur = -1;
        if (cudaGetDevice(&cur) != cudaSuccess) { return; }
        for (const auto& entry : entries) {
            if (!entry) { continue; }
            if (cur != entry->device_id && cudaSetDevice(entry->device_id) != cudaSuccess) {
                continue;
            }
            if (entry->h_node_caps != nullptr) { (void)cudaFreeHost(entry->h_node_caps); }
            if (entry->h_base_rope != nullptr) { (void)cudaFreeHost(entry->h_base_rope); }
            entry->tree_slab.reset();
            if (cur != entry->device_id) { (void)cudaSetDevice(cur); }
        }
    }
};

inline DFlashBatchTreeRegistry& dflash_batch_tree_registry() {
    static DFlashBatchTreeRegistry* r = new DFlashBatchTreeRegistry();
    return *r;
}

inline DFlashBatchTreeState* acquire_dflash_batch_tree_state(const DFlashBatchContext& state) {
    int dev_id = 0;
    CUDA_CHECK(cudaGetDevice(&dev_id));
    const void* key = &state.dflash;
    auto& reg       = dflash_batch_tree_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    for (const auto& entry : reg.entries) {
        if (entry && entry->device_id == dev_id && entry->key == key) {
            return entry.get();
        }
    }
    auto entry       = std::make_unique<DFlashBatchTreeState>();
    entry->device_id = dev_id;
    entry->key       = key;
    constexpr unsigned int kMapFlags = cudaHostAllocMapped | cudaHostAllocPortable;
    CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&entry->h_node_caps),
                             static_cast<std::size_t>(DFlashBatchTreeState::kMaxBatch) *
                                 sizeof(std::int32_t),
                             kMapFlags));
    CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&entry->h_node_caps_dev),
                                        entry->h_node_caps, 0));
    CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&entry->h_base_rope),
                             static_cast<std::size_t>(DFlashBatchTreeState::kMaxBatch) *
                                 sizeof(std::int32_t),
                             kMapFlags));
    CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&entry->h_base_rope_dev),
                                        entry->h_base_rope, 0));
    std::memset(entry->h_node_caps, 0,
                static_cast<std::size_t>(DFlashBatchTreeState::kMaxBatch) * sizeof(std::int32_t));
    std::memset(entry->h_base_rope, 0,
                static_cast<std::size_t>(DFlashBatchTreeState::kMaxBatch) * sizeof(std::int32_t));
    entry->tree_slab        = std::make_unique<DFlashTreeVerifySlab>();
    DFlashBatchTreeState* p = entry.get();
    reg.entries.push_back(std::move(entry));
    return p;
}

struct DFlashSoloState {
    static constexpr std::size_t kMaxDrafts = kDFlashDecodeMaximumDrafts;
    int device_id                           = -1;
    const void* key                         = nullptr;
    float* d_conf                           = nullptr;
    float* h_conf                           = nullptr;
    float* h_conf_mapped_dev                = nullptr;
    ops::detail::DFlashSoloPolicyParams* d_policy     = nullptr;
    ops::detail::DFlashSoloPolicyParams* h_policy     = nullptr;
    ops::detail::DFlashSoloPolicyParams* h_policy_dev = nullptr;
    std::int32_t* d_chosen_t                = nullptr;
    std::int32_t* h_chosen_t                = nullptr;
    std::int32_t* h_chosen_t_mapped_dev     = nullptr;
    std::int32_t* h_tree_cap_dev            = nullptr;
    cudaEvent_t ev_round_start              = nullptr;
    cudaEvent_t ev_round_end                = nullptr;
    family::SoloDraftPolicy policy;
    family::SoloRoutePolicy route_policy;
    bool prev_route_valid                             = false;
    std::size_t prev_route_band                       = 0;
    std::size_t prev_route_sclass                     = 0;
    family::SoloRouteArm prev_route_arm               = family::SoloRouteArm::TreeModeA;
    family::DFlashDecodeIngress* h_verify_ingress     = nullptr;
    void* d_verify_ingress_mapped                     = nullptr;
    std::array<float, ops::detail::kDFlashSoloPolicyBins> gpu_c_ok{};
    std::array<float, ops::detail::kDFlashSoloPolicyBins> gpu_c_n{};
    bool has_pending_obs                    = false;
    bool prev_timing_valid                  = false;
    bool prev_was_fused                     = false;
    bool prev_was_fused_block               = false;
    bool prev_was_cond                      = false;
    bool cond_disabled                      = false;
    std::uint32_t cond_fail_count           = 0;
    std::chrono::steady_clock::time_point cond_retry_after{};
    std::uint32_t db_fail_count             = 0;
    std::chrono::steady_clock::time_point db_retry_after{};
    bool last_round_valid                   = false;
    bool prev_was_tree                      = false;
    bool tree_mode_active                   = false;
    int tree_exit_streak                    = 0;
    const void* frame_key                   = nullptr;
    int full_accept_streak                  = 0;
    std::int32_t prev_lane                  = -1;
    std::int32_t prev_frontier              = -1;
    std::int32_t last_round_frontier        = -1;
    std::uint32_t prev_k                    = 0;
    std::uint32_t last_round_eff_extent     = 0;
    int prev_eff_k                          = 0;
    int prev_t                              = 0;
    std::int32_t* h_tree_cap                = nullptr;
    std::int32_t* d_tree_active             = nullptr;
    std::int32_t* h_tree_active             = nullptr;
    std::int32_t* h_sfx_branch_tokens       = nullptr;
    std::int32_t* h_sfx_branch_tokens_dev   = nullptr;
    std::int32_t* h_sfx_branch_len          = nullptr;
    std::int32_t* h_sfx_branch_len_dev      = nullptr;
    // Persistent While doorbell (eliminates per-round cudaGraphLaunch / event overhead on B=1).
    struct DoorbellKey {
        int dev_id                   = -1;
        const void* base_exec        = nullptr;
        const void* egress_ptr       = nullptr;
        const void* ingress_ptr      = nullptr;
        const void* host_egress_ptr  = nullptr;
        const void* host_ingress_ptr = nullptr;
        const void* dflash_ptr       = nullptr;
        const void* work_ptr         = nullptr;
        const void* constraints_ptr  = nullptr;
        const void* replay_ptr       = nullptr;
        const void* head_qdata       = nullptr;
        int lora_active              = 0;
        ProposalHead prop_head       = ProposalHead::Full;
        int variant_key              = 0;
        std::uint32_t k_eff          = 0;
        std::uint32_t k_max          = 0;
        std::uint32_t topo           = 0;
        std::uint32_t local_min      = 0;
        std::uint32_t local_max      = 0;
        std::uint32_t full_min       = 0;
        std::uint32_t full_max       = 0;
        std::uint32_t target_min     = 0;
        std::uint32_t target_max     = 0;

        [[nodiscard]] bool operator==(const DoorbellKey&) const noexcept = default;
    };
    struct DoorbellCacheEntry {
        DoorbellKey key{};
        cudaGraphExec_t exec   = nullptr;
        std::uint64_t last_use = 0;
    };
    static constexpr std::size_t kMaxDoorbellCacheEntries = 6U;

    std::uint64_t* h_db_cmd                 = nullptr;
    std::uint64_t* h_db_cmd_dev             = nullptr;
    std::uint64_t* h_db_ack                 = nullptr;
    std::uint64_t* h_db_ack_dev             = nullptr;
    std::uint64_t* h_db_exited              = nullptr;
    std::uint64_t* h_db_exited_dev          = nullptr;
    std::uint64_t* d_db_expected_seq        = nullptr;
    std::uint64_t db_seq                    = 0;
    bool db_active                          = false;
    bool db_failed                          = false;
    bool db_logged                          = false;
    cudaStream_t db_stream                  = nullptr;
    cudaGraphExec_t db_active_exec          = nullptr;
    DoorbellKey db_active_key{};
    std::int32_t db_active_lane             = -1;
    std::uint64_t db_cache_use_seq          = 0;
    std::vector<DoorbellCacheEntry> db_cache;
    std::unique_ptr<DFlashTreeVerifySlab> tree_slab;
    std::array<float, kMaxDrafts> prev_conf{};

    void observe_chance_bins(int t, int n_accept, const float* conf, int k) noexcept {
        if (n_accept >= 0 && t >= family::SoloDraftPolicy::kMinWindow && conf != nullptr && k > 0) {
            const int checked = std::min({n_accept + 1, t - 1, k});
            for (int i = 0; i < checked; ++i) {
                const std::size_t b =
                    static_cast<std::size_t>(family::SoloDraftPolicy::bin_of(conf[i]));
                const float ok = (i < n_accept) ? 1.0f : 0.0f;
                gpu_c_ok[b]    = gpu_c_ok[b] * family::SoloDraftPolicy::kChanceDecay + ok;
                gpu_c_n[b]     = gpu_c_n[b] * family::SoloDraftPolicy::kChanceDecay + 1.0f;
            }
        }
    }
};

inline std::atomic<std::int32_t>& dflash_active_doorbell_count() noexcept {
    static std::atomic<std::int32_t> count{0};
    return count;
}

inline bool dflash_doorbell_trace_enabled() noexcept {
    static const bool enabled = (std::getenv("LUMENFOLD_DFLASH_GAP_TRACE") != nullptr);
    return enabled;
}

inline void dflash_solo_disarm_doorbell(DFlashSoloState* solo, cudaStream_t stream = nullptr,
                                        const char* reason = "unspecified") noexcept {
    if (solo == nullptr || !solo->db_active) { return; }
    const auto t0 = std::chrono::steady_clock::now();
    if (solo->h_db_cmd != nullptr) {
        __atomic_store_n(solo->h_db_cmd, 0ULL, __ATOMIC_SEQ_CST);
    }
    bool timed_out = false;
    if (solo->h_db_exited != nullptr) {
        const auto deadline = t0 + std::chrono::milliseconds(1000);
        while (__atomic_load_n(solo->h_db_exited, __ATOMIC_ACQUIRE) == 0ULL) {
            if (std::chrono::steady_clock::now() >= deadline) { timed_out = true; break; }
#if defined(__x86_64__)
            _mm_pause();
#else
            std::this_thread::yield();
#endif
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    cudaStream_t sync_stream = (stream != nullptr) ? stream : solo->db_stream;
    if (sync_stream != nullptr) {
        (void)cudaStreamSynchronize(sync_stream);
    }
    const auto t2 = std::chrono::steady_clock::now();
    if (dflash_doorbell_trace_enabled()) {
        static int n_log = 0;
        if (n_log < 32 || timed_out) {
            ++n_log;
            const double wait_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            const double sync_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
            const unsigned long long ev =
                solo->h_db_exited != nullptr
                    ? static_cast<unsigned long long>(__atomic_load_n(solo->h_db_exited, __ATOMIC_ACQUIRE))
                    : 0ULL;
            std::fprintf(stderr, "dflash-doorbell: disarm(%s) wait=%.2fms sync=%.2fms timeout=%d exited=%llu seq=%llu\n",
                         reason, wait_ms, sync_ms, timed_out ? 1 : 0, ev,
                         static_cast<unsigned long long>(solo->db_seq));
        }
    }
    solo->db_active      = false;
    solo->db_stream      = nullptr;
    solo->db_active_exec = nullptr;
    solo->db_active_lane = -1;
    dflash_active_doorbell_count().fetch_sub(1, std::memory_order_acq_rel);
}

inline void dflash_solo_destroy_doorbell(DFlashSoloState* solo, cudaStream_t stream = nullptr) noexcept {
    if (solo == nullptr) { return; }
    dflash_solo_disarm_doorbell(solo, stream, "destroy");
    if (!solo->db_cache.empty()) {
        int cur = -1;
        bool switched = false;
        if (solo->device_id >= 0 && cudaGetDevice(&cur) == cudaSuccess && cur != solo->device_id) {
            switched = (cudaSetDevice(solo->device_id) == cudaSuccess);
        }
        for (auto& item : solo->db_cache) {
            if (item.exec != nullptr) {
                (void)cudaGraphExecDestroy(item.exec);
                item.exec = nullptr;
            }
        }
        solo->db_cache.clear();
        if (switched) { (void)cudaSetDevice(cur); }
    }
}

struct DFlashSoloRegistry {
    std::mutex mu;
    std::atomic<std::uint64_t> epoch{1};
    std::uint64_t use_seq = 0;
    std::vector<std::unique_ptr<DFlashSoloState>> entries;
    ~DFlashSoloRegistry() {
        int cur = -1;
        if (cudaGetDevice(&cur) != cudaSuccess) { return; }
        for (const auto& entry : entries) {
            if (!entry) { continue; }
            if (cur != entry->device_id && cudaSetDevice(entry->device_id) != cudaSuccess) {
                continue;
            }
            dflash_solo_destroy_doorbell(entry.get(), nullptr);
            if (entry->ev_round_start != nullptr) { (void)cudaEventDestroy(entry->ev_round_start); }
            if (entry->ev_round_end != nullptr) { (void)cudaEventDestroy(entry->ev_round_end); }
            if (entry->d_conf != nullptr) { (void)cudaFree(entry->d_conf); }
            if (entry->h_conf != nullptr) { (void)cudaFreeHost(entry->h_conf); }
            if (entry->d_policy != nullptr) { (void)cudaFree(entry->d_policy); }
            if (entry->h_policy != nullptr) { (void)cudaFreeHost(entry->h_policy); }
            if (entry->d_chosen_t != nullptr) { (void)cudaFree(entry->d_chosen_t); }
            if (entry->h_chosen_t != nullptr) { (void)cudaFreeHost(entry->h_chosen_t); }
            if (entry->h_tree_cap != nullptr) { (void)cudaFreeHost(entry->h_tree_cap); }
            if (entry->h_verify_ingress != nullptr) { (void)cudaFreeHost(entry->h_verify_ingress); }
            if (entry->h_sfx_branch_tokens != nullptr) { (void)cudaFreeHost(entry->h_sfx_branch_tokens); }
            if (entry->h_sfx_branch_len != nullptr) { (void)cudaFreeHost(entry->h_sfx_branch_len); }
            if (entry->h_db_cmd != nullptr) { (void)cudaFreeHost(entry->h_db_cmd); }
            if (entry->h_db_ack != nullptr) { (void)cudaFreeHost(entry->h_db_ack); }
            if (entry->h_db_exited != nullptr) { (void)cudaFreeHost(entry->h_db_exited); }
            if (entry->d_db_expected_seq != nullptr) { (void)cudaFree(entry->d_db_expected_seq); }
            if (entry->d_tree_active != nullptr) { (void)cudaFree(entry->d_tree_active); }
            if (entry->h_tree_active != nullptr) { (void)cudaFreeHost(entry->h_tree_active); }
            entry->tree_slab.reset();
            if (cur != entry->device_id) { (void)cudaSetDevice(cur); }
        }
    }
};

inline DFlashSoloRegistry& dflash_solo_registry() {
    static DFlashSoloRegistry* r = new DFlashSoloRegistry();
    return *r;
}

inline DFlashSoloState* acquire_dflash_solo_state(const DFlashBatchContext& state) {
    int dev_id = 0;
    CUDA_CHECK(cudaGetDevice(&dev_id));
    const void* key = &state.dflash;
    auto& reg       = dflash_solo_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    for (const auto& entry : reg.entries) {
        if (entry && entry->device_id == dev_id && entry->key == key) {
            entry->frame_key = &state.frame;
            return entry.get();
        }
    }
    auto entry       = std::make_unique<DFlashSoloState>();
    entry->device_id = dev_id;
    entry->key       = key;
    entry->frame_key = &state.frame;
    constexpr unsigned int kMapFlags = cudaHostAllocMapped | cudaHostAllocPortable;
    CUDA_CHECK(cudaMalloc(&entry->d_conf, DFlashSoloState::kMaxDrafts * sizeof(float)));
    CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&entry->h_conf),
                             DFlashSoloState::kMaxDrafts * sizeof(float), kMapFlags));
    CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&entry->h_conf_mapped_dev),
                                        entry->h_conf, 0));
    CUDA_CHECK(cudaMalloc(&entry->d_policy, sizeof(ops::detail::DFlashSoloPolicyParams)));
    CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&entry->h_policy),
                             sizeof(ops::detail::DFlashSoloPolicyParams), kMapFlags));
    CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&entry->h_policy_dev),
                                        entry->h_policy, 0));
    CUDA_CHECK(cudaMalloc(&entry->d_chosen_t, sizeof(std::int32_t)));
    CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&entry->h_chosen_t), sizeof(std::int32_t),
                             kMapFlags));
    CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&entry->h_chosen_t_mapped_dev),
                                        entry->h_chosen_t, 0));
    CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&entry->h_tree_cap), sizeof(std::int32_t),
                             kMapFlags));
    CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&entry->h_tree_cap_dev),
                                        entry->h_tree_cap, 0));
    CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&entry->h_verify_ingress),
                             sizeof(family::DFlashDecodeIngress), kMapFlags));
    std::memset(entry->h_verify_ingress, 0, sizeof(family::DFlashDecodeIngress));
    CUDA_CHECK(cudaHostGetDevicePointer(&entry->d_verify_ingress_mapped, entry->h_verify_ingress, 0));
    CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&entry->h_sfx_branch_tokens),
                             static_cast<std::size_t>(ops::kSpeculativeTreeMaxNodes) *
                                 sizeof(std::int32_t),
                             kMapFlags));
    std::memset(entry->h_sfx_branch_tokens, 0,
                static_cast<std::size_t>(ops::kSpeculativeTreeMaxNodes) * sizeof(std::int32_t));
    CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&entry->h_sfx_branch_tokens_dev),
                                        entry->h_sfx_branch_tokens, 0));
    CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&entry->h_sfx_branch_len),
                             sizeof(std::int32_t), kMapFlags));
    CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&entry->h_sfx_branch_len_dev),
                                        entry->h_sfx_branch_len, 0));
    *entry->h_sfx_branch_len = 0;
    CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&entry->h_db_cmd), sizeof(std::uint64_t),
                             kMapFlags));
    CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&entry->h_db_cmd_dev),
                                        entry->h_db_cmd, 0));
    CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&entry->h_db_ack), sizeof(std::uint64_t),
                             kMapFlags));
    CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&entry->h_db_ack_dev),
                                        entry->h_db_ack, 0));
    CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&entry->h_db_exited), sizeof(std::uint64_t),
                             kMapFlags));
    CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&entry->h_db_exited_dev),
                                        entry->h_db_exited, 0));
    CUDA_CHECK(cudaMalloc(&entry->d_db_expected_seq, sizeof(std::uint64_t)));
    CUDA_CHECK(cudaMemset(entry->d_db_expected_seq, 0, sizeof(std::uint64_t)));
    *entry->h_db_cmd    = 0ULL;
    *entry->h_db_ack    = 0ULL;
    *entry->h_db_exited = 1ULL;
    CUDA_CHECK(cudaMalloc(&entry->d_tree_active, sizeof(std::int32_t)));
    CUDA_CHECK(cudaMallocHost(&entry->h_tree_active, sizeof(std::int32_t)));
    *entry->h_chosen_t    = 0;
    *entry->h_tree_cap    = 0;
    *entry->h_tree_active = 0;
    *entry->h_policy      = ops::detail::DFlashSoloPolicyParams{};
    CUDA_CHECK(cudaEventCreate(&entry->ev_round_start));
    CUDA_CHECK(cudaEventCreate(&entry->ev_round_end));
    DFlashSoloState* raw = entry.get();
    reg.entries.push_back(std::move(entry));
    return raw;
}

inline void clear_dflash_solo_pending(const DFlashBatchContext& state) noexcept {
    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess) {
        (void)cudaGetLastError();
        return;
    }
    const void* key = &state.dflash;
    std::vector<DFlashSoloState*> to_disarm;
    {
        auto& reg = dflash_solo_registry();
        std::lock_guard<std::mutex> lock(reg.mu);
        for (const auto& entry : reg.entries) {
            if (entry && entry->device_id == dev_id && entry->key == key) {
                entry->has_pending_obs      = false;
                entry->prev_route_valid     = false;
                entry->prev_timing_valid    = false;
                entry->prev_was_fused       = false;
                entry->prev_was_fused_block = false;
                entry->prev_was_cond        = false;
                entry->last_round_valid     = false;
                entry->prev_was_tree        = false;
                entry->tree_mode_active     = false;
                entry->tree_exit_streak     = 0;
                entry->full_accept_streak   = 0;
                if (entry->db_active) { to_disarm.push_back(entry.get()); }
            }
        }
    }
    for (DFlashSoloState* solo : to_disarm) {
        dflash_solo_disarm_doorbell(solo, state.execution.device.stream);
    }
}

enum class DFlashSoloStage : std::uint8_t { Draft = 0, Verify = 1, FusedBlock = 2 };

struct DFlashSoloGraphEntry {
    int device_id                = -1;
    const void* base_exec        = nullptr;
    const void* egress_ptr       = nullptr;
    const void* ingress_ptr      = nullptr;
    const void* host_egress_ptr  = nullptr;
    const void* host_ingress_ptr = nullptr;
    const void* dflash_ptr       = nullptr;
    const void* work_ptr         = nullptr;
    const void* constraints_ptr  = nullptr;
    const void* replay_ptr       = nullptr;
    const void* head_qdata       = nullptr;
    int lora_active              = 0;
    ProposalHead proposal_head   = ProposalHead::Full;
    DFlashSoloStage solo_stage   = DFlashSoloStage::Draft;
    int variant_key              = 0;
    std::uint32_t k              = 0;
    std::uint32_t topology_class = 0;
    std::uint32_t local_min      = 0;
    std::uint32_t local_max      = 0;
    std::uint32_t full_min       = 0;
    std::uint32_t full_max       = 0;
    std::uint32_t target_min     = 0;
    std::uint32_t target_max     = 0;
    std::uint64_t last_use       = 0;
    DecodeGraphDefinition def;
    DecodeGraphExecutable exec;
};

struct DFlashSoloGraphRegistry {
    std::mutex mu;
    std::atomic<std::uint64_t> epoch{1};
    std::uint64_t use_seq = 0;
    std::vector<std::shared_ptr<DFlashSoloGraphEntry>> entries;
};

inline DFlashSoloGraphRegistry& dflash_solo_graph_registry() {
    static DFlashSoloGraphRegistry* r = new DFlashSoloGraphRegistry();
    return *r;
}

struct DFlashTlsSoloCache {
    std::uint64_t epoch          = 0;
    int device_id                = -1;
    const void* base_exec        = nullptr;
    const void* egress_ptr       = nullptr;
    const void* ingress_ptr      = nullptr;
    const void* host_egress_ptr  = nullptr;
    const void* host_ingress_ptr = nullptr;
    const void* dflash_ptr       = nullptr;
    const void* work_ptr         = nullptr;
    const void* constraints_ptr  = nullptr;
    const void* replay_ptr       = nullptr;
    const void* head_qdata       = nullptr;
    int lora_active              = 0;
    ProposalHead proposal_head   = ProposalHead::Full;
    DFlashSoloStage solo_stage   = DFlashSoloStage::Draft;
    int variant_key              = 0;
    std::uint32_t k              = 0;
    std::uint32_t topology_class = 0;
    std::uint32_t local_min      = 0;
    std::uint32_t local_max      = 0;
    std::uint32_t full_min       = 0;
    std::uint32_t full_max       = 0;
    std::uint32_t target_min     = 0;
    std::uint32_t target_max     = 0;
    std::shared_ptr<DFlashSoloGraphEntry> item;
};

inline std::array<DFlashTlsSoloCache, 3>& dflash_tls_solo_cache() {
    thread_local std::array<DFlashTlsSoloCache, 3> tls_solo{};
    return tls_solo;
}

inline void destroy_solo_cond_exec(int dev_id, cudaGraphExec_t& exec) noexcept {
    if (exec == nullptr) { return; }
    int cur = -1;
    if (cudaGetDevice(&cur) == cudaSuccess) {
        if (cur != dev_id) { (void)cudaSetDevice(dev_id); }
        (void)cudaGraphExecDestroy(exec);
        exec = nullptr;
        if (cur != dev_id) { (void)cudaSetDevice(cur); }
    } else {
        (void)cudaGetLastError();
        exec = nullptr;
    }
}

struct DFlashSoloCondGraphEntry {
    int device_id                = -1;
    const void* base_exec        = nullptr;
    const void* egress_ptr       = nullptr;
    const void* ingress_ptr      = nullptr;
    const void* host_egress_ptr  = nullptr;
    const void* host_ingress_ptr = nullptr;
    const void* dflash_ptr       = nullptr;
    const void* work_ptr         = nullptr;
    const void* constraints_ptr  = nullptr;
    const void* replay_ptr       = nullptr;
    const void* head_qdata       = nullptr;
    int lora_active              = 0;
    ProposalHead proposal_head   = ProposalHead::Full;
    int draft_variant_key        = 0;
    int verify_variant_key       = 0;
    std::uint32_t k              = 0;
    std::uint32_t draft_topo     = 0;
    std::uint32_t local_min      = 0;
    std::uint32_t local_max      = 0;
    std::uint32_t full_min       = 0;
    std::uint32_t full_max       = 0;
    std::uint32_t target_min     = 0;
    std::uint32_t target_max     = 0;
    int num_arms                 = 0;
    std::array<std::uint32_t, ops::detail::kDFlashSoloCondMaxArms> arm_k{};
    std::array<unsigned long long, ops::detail::kDFlashSoloCondMaxArms> cond_handles{};
    cudaGraphExec_t exec         = nullptr;
    std::uint64_t last_use       = 0;

    ~DFlashSoloCondGraphEntry() { destroy_solo_cond_exec(device_id, exec); }
};

struct DFlashSoloCondRegistry {
    std::mutex mu;
    std::atomic<std::uint64_t> epoch{1};
    std::uint64_t use_seq = 0;
    std::vector<std::shared_ptr<DFlashSoloCondGraphEntry>> entries;
};

inline DFlashSoloCondRegistry& dflash_solo_cond_graph_registry() {
    static DFlashSoloCondRegistry* r = new DFlashSoloCondRegistry();
    return *r;
}

struct DFlashTlsSoloCondCache {
    std::uint64_t epoch          = 0;
    int device_id                = -1;
    const void* base_exec        = nullptr;
    const void* egress_ptr       = nullptr;
    const void* ingress_ptr      = nullptr;
    const void* host_egress_ptr  = nullptr;
    const void* host_ingress_ptr = nullptr;
    const void* dflash_ptr       = nullptr;
    const void* work_ptr         = nullptr;
    const void* constraints_ptr  = nullptr;
    const void* replay_ptr       = nullptr;
    const void* head_qdata       = nullptr;
    int lora_active              = 0;
    ProposalHead proposal_head   = ProposalHead::Full;
    int draft_variant_key        = 0;
    int verify_variant_key       = 0;
    std::uint32_t k              = 0;
    std::uint32_t draft_topo     = 0;
    std::uint32_t local_min      = 0;
    std::uint32_t local_max      = 0;
    std::uint32_t full_min       = 0;
    std::uint32_t full_max       = 0;
    std::uint32_t target_min     = 0;
    std::uint32_t target_max     = 0;
    std::shared_ptr<DFlashSoloCondGraphEntry> item;
};

inline DFlashTlsSoloCondCache& dflash_tls_solo_cond_cache() {
    thread_local DFlashTlsSoloCondCache tls_cond{};
    return tls_cond;
}

inline bool dflash_fusedblock_enabled() noexcept {
    static const bool enabled = [] {
        const char* raw = std::getenv("LUMENFOLD_DFLASH_FUSEDBLOCK");
        return raw != nullptr && std::atoi(raw) != 0;
    }();
    return enabled;
}

inline bool dflash_solo_cond_enabled() noexcept {
    static const bool enabled = [] {
        const char* raw = std::getenv("LUMENFOLD_DFLASH_SOLO_COND");
        return !(raw != nullptr && std::atoi(raw) == 0);
    }();
    return enabled;
}

inline bool dflash_mapped_ingress_enabled() noexcept {
    static const bool enabled = [] {
        const char* raw = std::getenv("LUMENFOLD_DFLASH_MAPPED_INGRESS");
        return !(raw != nullptr && std::atoi(raw) == 0);
    }();
    return enabled;
}

inline bool dflash_mapped_egress_enabled() noexcept {
    static const bool enabled = [] {
        const char* raw = std::getenv("LUMENFOLD_DFLASH_MAPPED_EGRESS");
        return !(raw != nullptr && std::atoi(raw) == 0);
    }();
    return enabled;
}

inline ops::detail::DFlashIngressCopyLayout dflash_ingress_copy_layout() noexcept {
    static_assert((sizeof(ops::SamplingConfig) & 3U) == 0U, "SamplingConfig must be 4B-aligned");
    return ops::detail::DFlashIngressCopyLayout{
        .anchors_off           = static_cast<std::uint32_t>(offsetof(family::DFlashDecodeIngress, anchors)),
        .exec_frontiers_off    = static_cast<std::uint32_t>(offsetof(family::DFlashDecodeIngress, execution_frontiers)),
        .ctx_frontiers_off     = static_cast<std::uint32_t>(offsetof(family::DFlashDecodeIngress, context_frontiers)),
        .proposal_extents_off  = static_cast<std::uint32_t>(offsetof(family::DFlashDecodeIngress, proposal_extents)),
        .target_valid_cols_off = static_cast<std::uint32_t>(offsetof(family::DFlashDecodeIngress, target_valid_columns)),
        .target_rope_off       = static_cast<std::uint32_t>(offsetof(family::DFlashDecodeIngress, target_rope_positions)),
        .text_kv_rows_off      = static_cast<std::uint32_t>(offsetof(family::DFlashDecodeIngress, text_kv_table_rows)),
        .dflash_kv_rows_off    = static_cast<std::uint32_t>(offsetof(family::DFlashDecodeIngress, dflash_kv_table_rows)),
        .lanes_off             = static_cast<std::uint32_t>(offsetof(family::DFlashDecodeIngress, lanes)),
        .lora_slots_off        = static_cast<std::uint32_t>(offsetof(family::DFlashDecodeIngress, lora_slots)),
        .sampling_off          = static_cast<std::uint32_t>(offsetof(family::DFlashDecodeIngress, sampling)),
        .sampling_bytes        = static_cast<std::uint32_t>(sizeof(ops::SamplingConfig)),
    };
}

inline ops::detail::DFlashEgressCopyLayout dflash_egress_copy_layout() noexcept {
    static_assert((sizeof(RawTokenScores) & 3U) == 0U, "RawTokenScores must be 4B-aligned");
    return ops::detail::DFlashEgressCopyLayout{
        .licensed_tokens_off = static_cast<std::uint32_t>(offsetof(family::DFlashDecodeEgress, licensed_tokens)),
        .licensed_counts_off = static_cast<std::uint32_t>(offsetof(family::DFlashDecodeEgress, licensed_counts)),
        .accepted_drafts_off = static_cast<std::uint32_t>(offsetof(family::DFlashDecodeEgress, accepted_drafts)),
        .scores_off          = static_cast<std::uint32_t>(offsetof(family::DFlashDecodeEgress, scores)),
        .score_bytes         = static_cast<std::uint32_t>(sizeof(RawTokenScores)),
    };
}

inline void upload_dflash_ingress(family::DFlashDecodeState& frame,
                                  const family::DFlashDecodeIngress& host_src,
                                  const void* mapped_src_dev, std::int32_t batch_size,
                                  std::int32_t width, cudaStream_t stream) {
    if (mapped_src_dev != nullptr && dflash_mapped_ingress_enabled()) {
        std::atomic_thread_fence(std::memory_order_release);
        ops::detail::dflash_copy_ingress_mapped_launch(frame.ingress.data, mapped_src_dev,
                                                       dflash_ingress_copy_layout(), batch_size,
                                                       width, stream);
        return;
    }
    CUDA_CHECK(cudaMemcpyAsync(frame.ingress.data, &host_src, sizeof(family::DFlashDecodeIngress),
                               cudaMemcpyHostToDevice, stream));
}

inline void copy_active_dflash_ingress_row0(family::DFlashDecodeIngress& dst,
                                            const family::DFlashDecodeIngress& src,
                                            std::int32_t width) noexcept {
    dst.anchors[0]              = src.anchors[0];
    dst.execution_frontiers[0]  = src.execution_frontiers[0];
    dst.context_frontiers[0]    = src.context_frontiers[0];
    dst.proposal_extents[0]     = src.proposal_extents[0];
    dst.target_valid_columns[0] = src.target_valid_columns[0];
    for (std::int32_t j = 0; j < width; ++j) {
        dst.target_rope_positions[static_cast<std::size_t>(j)] =
            src.target_rope_positions[static_cast<std::size_t>(j)];
    }
    dst.text_kv_table_rows[0]   = src.text_kv_table_rows[0];
    dst.dflash_kv_table_rows[0] = src.dflash_kv_table_rows[0];
    dst.lanes[0]                = src.lanes[0];
    dst.lora_slots[0]           = src.lora_slots[0];
    dst.sampling[0]             = src.sampling[0];
}

inline int build_solo_cond_arms(
    std::uint32_t k, std::array<std::uint32_t, ops::detail::kDFlashSoloCondMaxArms>& arms) noexcept {
    arms.fill(0U);
    if (k <= 3U) {
        arms[0] = 1U;
        if (k <= 1U) { return 1; }
        arms[1] = k;
        return 2;
    }
    if (k <= 5U) {
        arms[0] = 1U;
        arms[1] = 3U;
        arms[2] = k;
        return 3;
    }
    if (k <= 7U) {
        arms[0] = 1U;
        arms[1] = 3U;
        arms[2] = 5U;
        arms[3] = k;
        return 4;
    }
    arms[0] = 1U;
    arms[1] = 3U;
    arms[2] = 5U;
    arms[3] = 7U;
    arms[4] = k;
    return 5;
}

inline void invalidate_dflash_solo_caches(int dev_id, const DFlashBatchContext& state) {
    const void* egress_ptr       = state.frame.egress.data;
    const void* dflash_ptr       = &state.dflash;
    const void* host_egress_ptr  = &state.host_egress;
    const void* host_ingress_ptr = &state.host_ingress;
    {
        std::vector<DFlashSoloState*> to_destroy;
        {
            auto& sreg = dflash_solo_registry();
            std::lock_guard<std::mutex> lock(sreg.mu);
            for (const auto& entry : sreg.entries) {
                if (entry && entry->device_id == dev_id && entry->key == dflash_ptr) {
                    entry->has_pending_obs      = false;
                    entry->prev_timing_valid    = false;
                    entry->prev_was_fused       = false;
                    entry->prev_was_fused_block = false;
                    entry->prev_was_cond        = false;
                    entry->last_round_valid     = false;
                    entry->prev_was_tree        = false;
                    entry->tree_mode_active     = false;
                    entry->tree_exit_streak     = 0;
                    entry->full_accept_streak   = 0;
                    entry->gpu_c_ok.fill(0.0f);
                    entry->gpu_c_n.fill(0.0f);
                    entry->policy.reset();
                    if (entry->db_active || !entry->db_cache.empty()) {
                        to_destroy.push_back(entry.get());
                    }
                }
            }
        }
        for (DFlashSoloState* solo : to_destroy) {
            dflash_solo_destroy_doorbell(solo, nullptr);
        }
    }
    {
        auto& cond_tls = dflash_tls_solo_cond_cache();
        cond_tls       = {};
        auto& creg     = dflash_solo_cond_graph_registry();
        std::lock_guard<std::mutex> lock(creg.mu);
        const std::size_t before_cond = creg.entries.size();
        creg.entries.erase(
            std::remove_if(creg.entries.begin(), creg.entries.end(),
                           [&](const std::shared_ptr<DFlashSoloCondGraphEntry>& entry) {
                               if (entry && entry->device_id == dev_id &&
                                   (entry->egress_ptr == egress_ptr ||
                                    entry->dflash_ptr == dflash_ptr ||
                                    entry->host_egress_ptr == host_egress_ptr ||
                                    entry->host_ingress_ptr == host_ingress_ptr)) {
                                   destroy_solo_cond_exec(entry->device_id, entry->exec);
                                   return true;
                               }
                               return false;
                           }),
            creg.entries.end());
        if (creg.entries.size() != before_cond) {
            creg.epoch.fetch_add(1, std::memory_order_acq_rel);
        }
    }
    auto& reg = dflash_solo_graph_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    const std::size_t before = reg.entries.size();
    reg.entries.erase(
        std::remove_if(reg.entries.begin(), reg.entries.end(),
                       [&](const std::shared_ptr<DFlashSoloGraphEntry>& entry) {
                           return entry && entry->device_id == dev_id &&
                                  (entry->egress_ptr == egress_ptr ||
                                   entry->dflash_ptr == dflash_ptr ||
                                   entry->host_egress_ptr == host_egress_ptr ||
                                   entry->host_ingress_ptr == host_ingress_ptr);
                       }),
        reg.entries.end());
    if (reg.entries.size() != before) {
        reg.epoch.fetch_add(1, std::memory_order_acq_rel);
    }
}

/// Captures, updates in place within the same topology class, or replays a cached solo Draft / Verify
/// CUDA graph. Returns `true` only when a previously instantiated executable replayed without
/// capture/update overhead (used to keep cold capture latency out of `SoloDraftPolicy` timing).
template <class Body>
bool launch_or_update_solo_graph(DFlashBatchContext& state, DecodeGraphExecutable* base_exec,
                                 DFlashSoloStage solo_stage, int variant_key, std::uint32_t k,
                                 std::uint32_t k_max, std::uint32_t topology_class,
                                 DFlashEnvelopes envelopes, ops::GqaExecutionEnvelope target_envelope,
                                 std::int32_t capture_width, Body&& body) {
    const auto run_with_frame_width = [&](auto&& fn) {
        struct RestoreWidth {
            family::DFlashDecodeState& frame;
            std::int32_t restore;
            bool active;
            ~RestoreWidth() {
                if (active) { frame.set_width(static_cast<std::uint32_t>(restore)); }
            }
        };
        const std::int32_t restore_width = static_cast<std::int32_t>(k_max) + 1;
        const bool need_width =
            capture_width > 0 && state.frame.verify_ids.ne[0] != capture_width;
        if (need_width) { state.frame.set_width(static_cast<std::uint32_t>(capture_width)); }
        RestoreWidth guard{state.frame, restore_width, need_width};
        fn();
    };
    const cudaStream_t stream = state.execution.device.stream;
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (base_exec == nullptr ||
        cudaStreamIsCapturing(stream, &cap_status) != cudaSuccess ||
        cap_status != cudaStreamCaptureStatusNone) {
        run_with_frame_width(body);
        return false;
    }

    int dev_id = 0;
    CUDA_CHECK(cudaGetDevice(&dev_id));
    const void* egress_ptr       = state.frame.egress.data;
    const void* ingress_ptr      = state.frame.ingress.data;
    const void* host_egress_ptr  = &state.host_egress;
    const void* host_ingress_ptr = &state.host_ingress;
    const void* dflash_ptr       = &state.dflash;
    const void* work_ptr         = &state.execution.work;
    const void* constraints_ptr  = state.execution.constraints;
    const void* replay_ptr       = state.execution.replay_records;
    const void* head_qdata       = state.execution.model.output_head.qdata;
    const int lora_flag          = ops::lora_active() ? 1 : 0;
    const ProposalHead prop_head = state.execution.proposal_head;

    const auto same_static_identity = [&](const auto& c) noexcept {
        return c.device_id == dev_id && c.base_exec == base_exec && c.egress_ptr == egress_ptr &&
               c.ingress_ptr == ingress_ptr && c.host_egress_ptr == host_egress_ptr &&
               c.host_ingress_ptr == host_ingress_ptr && c.dflash_ptr == dflash_ptr &&
               c.work_ptr == work_ptr && c.constraints_ptr == constraints_ptr &&
               c.replay_ptr == replay_ptr && c.head_qdata == head_qdata &&
               c.lora_active == lora_flag && c.proposal_head == prop_head &&
               c.solo_stage == solo_stage && c.variant_key == variant_key && c.k == k &&
               c.topology_class == topology_class;
    };

    auto& reg                     = dflash_solo_graph_registry();
    const std::uint64_t cur_epoch = reg.epoch.load(std::memory_order_acquire);
    auto& tls_solo                = dflash_tls_solo_cache();
    DFlashTlsSoloCache& tls       = tls_solo[static_cast<std::size_t>(solo_stage)];
    if (tls.item != nullptr && tls.epoch == cur_epoch && same_static_identity(tls) &&
        tls.local_min == envelopes.local.min_context &&
        tls.local_max == envelopes.local.max_context &&
        tls.full_min == envelopes.full.min_context &&
        tls.full_max == envelopes.full.max_context &&
        tls.target_min == target_envelope.min_visible_keys &&
        tls.target_max == target_envelope.max_visible_keys && tls.item->exec.ready()) {
        tls.item->exec.launch(stream);
        return true;
    }

    const auto capture_body_with_width = [&](DecodeGraphDefinition& def) {
        run_with_frame_width([&] {
            state.execution.work.reset();
            def.capture(stream, body);
            state.execution.work.reset();
        });
    };

    const auto fill_tls = [&](std::uint64_t epoch_val, const std::shared_ptr<DFlashSoloGraphEntry>& e) {
        tls = {epoch_val,
               dev_id,
               base_exec,
               egress_ptr,
               ingress_ptr,
               host_egress_ptr,
               host_ingress_ptr,
               dflash_ptr,
               work_ptr,
               constraints_ptr,
               replay_ptr,
               head_qdata,
               lora_flag,
               prop_head,
               solo_stage,
               variant_key,
               k,
               topology_class,
               envelopes.local.min_context,
               envelopes.local.max_context,
               envelopes.full.min_context,
               envelopes.full.max_context,
               target_envelope.min_visible_keys,
               target_envelope.max_visible_keys,
               e};
    };

    std::lock_guard<std::mutex> lock(reg.mu);
    const std::uint64_t locked_epoch = reg.epoch.load(std::memory_order_acquire);
    std::shared_ptr<DFlashSoloGraphEntry> same_topo_fallback;
    std::size_t same_identity_buckets = 0;
    std::size_t fused_slots_for_base  = 0;
    for (const auto& entry : reg.entries) {
        if (!entry || !entry->exec.ready()) { continue; }
        if (solo_stage == DFlashSoloStage::FusedBlock && entry->device_id == dev_id &&
            entry->base_exec == base_exec && entry->dflash_ptr == dflash_ptr &&
            entry->solo_stage == DFlashSoloStage::FusedBlock) {
            ++fused_slots_for_base;
        }
        if (!same_static_identity(*entry)) { continue; }
        ++same_identity_buckets;
        if (entry->local_min == envelopes.local.min_context &&
            entry->local_max == envelopes.local.max_context &&
            entry->full_min == envelopes.full.min_context &&
            entry->full_max == envelopes.full.max_context &&
            entry->target_min == target_envelope.min_visible_keys &&
            entry->target_max == target_envelope.max_visible_keys) {
            entry->last_use = ++reg.use_seq;
            fill_tls(locked_epoch, entry);
            entry->exec.launch(stream);
            return true;
        }
        if (same_topo_fallback == nullptr || entry->last_use < same_topo_fallback->last_use) {
            same_topo_fallback = entry;
        }
    }

    constexpr std::size_t kSoloGraphBucketCacheFloorBytes = 512ULL * 1024ULL * 1024ULL;
    constexpr std::size_t kSoloGraphSoftFloorBytes        = 192ULL * 1024ULL * 1024ULL;
    constexpr std::size_t kSoloGraphHardFloorBytes        = 64ULL * 1024ULL * 1024ULL;
    const std::size_t max_buckets_per_width =
        (solo_stage == DFlashSoloStage::FusedBlock) ? 1U : 12U;
    std::size_t free_bytes = dflash_available_device_bytes(dev_id);

    if (same_topo_fallback != nullptr &&
        (free_bytes < kSoloGraphBucketCacheFloorBytes ||
         same_identity_buckets >= max_buckets_per_width)) {
        // Under tight VRAM (<512 MiB, e.g. 1M longctx), high bucket churn, or FusedBlock
        // single-slot-per-(k_eff, topo) updates, patch the graph executable in place.
        same_topo_fallback->last_use = ++reg.use_seq;
        capture_body_with_width(same_topo_fallback->def);
        if (same_topo_fallback->exec.update(same_topo_fallback->def)) {
            same_topo_fallback->exec.upload(stream);
        }
        same_topo_fallback->local_min  = envelopes.local.min_context;
        same_topo_fallback->local_max  = envelopes.local.max_context;
        same_topo_fallback->full_min   = envelopes.full.min_context;
        same_topo_fallback->full_max   = envelopes.full.max_context;
        same_topo_fallback->target_min = target_envelope.min_visible_keys;
        same_topo_fallback->target_max = target_envelope.max_visible_keys;
        fill_tls(locked_epoch, same_topo_fallback);
        same_topo_fallback->exec.launch(stream);
        return false;
    }

    if (solo_stage == DFlashSoloStage::FusedBlock) {
        // Strict 2-slot LRU cap so adaptive k_eff switching bounds FusedBlock VRAM.
        constexpr std::size_t kMaxFusedBlockSlots = 6U;
        while (fused_slots_for_base >= kMaxFusedBlockSlots) {
            auto victim = reg.entries.end();
            for (auto it = reg.entries.begin(); it != reg.entries.end(); ++it) {
                const auto& cand = *it;
                if (!cand || cand->device_id != dev_id || cand->base_exec != base_exec ||
                    cand->dflash_ptr != dflash_ptr ||
                    cand->solo_stage != DFlashSoloStage::FusedBlock) {
                    continue;
                }
                if (victim == reg.entries.end() || cand->last_use < (*victim)->last_use) {
                    victim = it;
                }
            }
            if (victim == reg.entries.end()) { break; }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            for (auto& slot : tls_solo) {
                if (slot.item.get() == victim->get()) { slot = {}; }
            }
            (*victim)->exec = DecodeGraphExecutable{};
            reg.entries.erase(victim);
            reg.epoch.fetch_add(1, std::memory_order_acq_rel);
            --fused_slots_for_base;
        }
        free_bytes = dflash_available_device_bytes(dev_id);
    }

    while (free_bytes < kSoloGraphSoftFloorBytes) {
        auto victim = reg.entries.end();
        for (auto it = reg.entries.begin(); it != reg.entries.end(); ++it) {
            const auto& cand = *it;
            if (!cand || cand->device_id != dev_id ||
                cand->last_use + 4 >= reg.use_seq ||
                (cand->solo_stage == DFlashSoloStage::Verify &&
                 (cand->k == k_max || cand->k == k) &&
                 cand->local_max == envelopes.local.max_context)) {
                continue;
            }
            if (victim == reg.entries.end() || cand->last_use < (*victim)->last_use) {
                victim = it;
            }
        }
        if (victim == reg.entries.end()) { break; }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        for (auto& slot : tls_solo) {
            if (slot.item.get() == victim->get()) { slot = {}; }
        }
        (*victim)->exec = DecodeGraphExecutable{};
        reg.entries.erase(victim);
        reg.epoch.fetch_add(1, std::memory_order_acq_rel);
        free_bytes = dflash_available_device_bytes(dev_id);
    }
    if (free_bytes < kSoloGraphHardFloorBytes) {
        const auto fb = dflash_eager_fallback_count().fetch_add(1, std::memory_order_relaxed) + 1;
        if (fb == 1 || (fb % 32 == 0)) {
            std::fprintf(stderr, "dflash: solo graph eager fallback #%llu (avail=%.1f MiB < floor=%.1f MiB)\n",
                         static_cast<unsigned long long>(fb),
                         static_cast<double>(free_bytes) / (1024.0 * 1024.0),
                         static_cast<double>(kSoloGraphHardFloorBytes) / (1024.0 * 1024.0));
        }
        run_with_frame_width([&] {
            state.execution.work.reset();
            body();
            state.execution.work.reset();
        });
        return false;
    }

    ops::detail::bf16_cublaslt_prewarm();
    ops::detail::fp8_cublaslt_prewarm();
    ops::detail::nvfp4_cublaslt_prewarm();
    auto built              = std::make_shared<DFlashSoloGraphEntry>();
    built->device_id        = dev_id;
    built->base_exec        = base_exec;
    built->egress_ptr       = egress_ptr;
    built->ingress_ptr      = ingress_ptr;
    built->host_egress_ptr  = host_egress_ptr;
    built->host_ingress_ptr = host_ingress_ptr;
    built->dflash_ptr       = dflash_ptr;
    built->work_ptr         = work_ptr;
    built->constraints_ptr  = constraints_ptr;
    built->replay_ptr       = replay_ptr;
    built->head_qdata       = head_qdata;
    built->lora_active      = lora_flag;
    built->proposal_head    = prop_head;
    built->solo_stage       = solo_stage;
    built->variant_key      = variant_key;
    built->k                = k;
    built->topology_class   = topology_class;
    built->local_min        = envelopes.local.min_context;
    built->local_max        = envelopes.local.max_context;
    built->full_min         = envelopes.full.min_context;
    built->full_max         = envelopes.full.max_context;
    built->target_min       = target_envelope.min_visible_keys;
    built->target_max       = target_envelope.max_visible_keys;
    built->last_use         = ++reg.use_seq;
    capture_body_with_width(built->def);
    built->exec.instantiate(built->def);
    built->exec.upload(stream);
    built->exec.launch(stream);
    const std::uint64_t final_epoch = reg.epoch.load(std::memory_order_acquire);
    reg.entries.push_back(built);
    fill_tls(final_epoch, std::move(built));
    return false;
}

template <class V>
void execute_dflash_verify_and_commit(
    DFlashBatchContext& state, const Tensor& anchors, const Tensor& frontiers,
    const Tensor& valid_columns, const Tensor& text_rows, const Tensor& dflash_rows,
    const Tensor& lanes, const Tensor& extents, const Tensor& drafts, const Tensor& verify_ids,
    const Tensor& target_positions, const Tensor& target_rope, const Tensor& target_tokens,
    const Tensor& target_logits, const Tensor& target_hidden, const Tensor& selected_hidden,
    const Tensor& licensed_tokens, const Tensor& licensed_counts, const Tensor& accepted,
    const Tensor& draft_dist_ids, const Tensor& draft_dist_probs, const Tensor& draft_chosen_prob,
    DFlashCommitDevice* commit_dev, std::int32_t batch_size, std::uint32_t k,
    std::uint32_t constraints_k, ops::GqaExecutionEnvelope target_envelope, int speculative_tier,
    bool include_logprobs, DFlashTreeVerifySlab* tree_slab = nullptr,
    const Tensor* frame_licensed_tokens = nullptr, std::uint32_t frame_commit_width = 0U,
    const float* solo_d_conf = nullptr, float* solo_h_conf_mapped_dev = nullptr,
    std::int32_t solo_k_eff = 0, int tree_sequoia_override = -1) {
    family::DFlashDecodeState& frame = state.frame;
    const auto& stage                = state.execution.stage;
    const auto stream                = state.execution.device.stream;
    const std::int32_t width         = static_cast<std::int32_t>(k) + 1;
    const bool primary_stage         = !stage.features || stage.first == 0;
    const bool dspark_split =
        family::dspark_drafter<V>(state.execution.model.geometry) && stage.features != nullptr;
    const auto metadata = stage.residual_bytes +
                          static_cast<std::size_t>(state.execution.model.geometry.dflash.feature_rows) *
                              sizeof(std::uint16_t);

    ExecutionCore verify_exec = [&]() -> ExecutionCore {
        if (tree_slab != nullptr && tree_slab->extra_work_arena != nullptr) {
            return ExecutionCore{
                state.execution.device,
                state.execution.model,
                *tree_slab->extra_work_arena,
                state.execution.linear_attention,
                state.execution.replay_records,
                state.execution.io,
                state.execution.prefill_hidden,
                state.execution.prefill_chunk,
                state.execution.proposal_head,
                state.execution.ple,
                state.execution.stage,
                state.execution.constraints,
            };
        }
        return state.execution;
    }();
    verify_exec.work.reset();

    TextContext card(verify_exec.device, verify_exec.model, verify_exec.work, {},
                     verify_exec.linear_attention, verify_exec.io,
                     verify_exec.prefill_hidden, verify_exec.prefill_chunk, 0, {},
                     &state.text_cache);
    card.set_ple_state(verify_exec.ple);
    card.set_stage(verify_exec.stage);
    DFlashFeatureSink sink =
        tree_slab != nullptr
            ? DFlashFeatureSink{
                  .batch_features      = &tree_slab->pending_features,
                  .batch_lanes         = (batch_size == 1 ? &tree_slab->lane_zero : &tree_slab->lane_ids),
                  .batch_valid_columns = &valid_columns,
                  .batch_width         = tree_slab->max_nodes,
                  .batch_size          = batch_size,
                  .layers              = state.execution.model.geometry.dflash.target_layers(),
                  .stage               = state.execution.stage,
                  .stream              = stream,
              }
            : batch_feature_sink_impl<V>(state, lanes, valid_columns, width, batch_size);
    Tensor adapter_columns =
        ops::speculative_lora_columns(frame.lora_slots, frame.lora_columns, width, batch_size, stream);
    // Multi-lane packed tree (batch_size > 1) compacts features per lane first, then runs
    // non-overlapped side-stream KV commit because kv_cache_append_prefix is 1D in winning_nodes.
    const std::int32_t commit_check_cols =
        (tree_slab != nullptr ? tree_slab->max_nodes : width) * batch_size;
    const bool will_overlap_commit =
        commit_dev != nullptr && !(tree_slab != nullptr && batch_size > 1) &&
        can_overlap_dflash_commit_with_head<V>(state, commit_check_cols);
    DFlashSideCommitPlan side_commit{};
    if (commit_dev != nullptr) {
        // Always snapshot pre-verify frontiers: speculative_accept_greedy_drafts_kernel mutates
        // execution_frontiers in place on main_stream while dflash_prepare_commit_kernel reads them
        // on commit_dev->stream when will_overlap_commit is true.
        if (commit_dev->pre_frontiers == nullptr ||
            commit_dev->pre_frontiers_cap < batch_size) {
            throw std::logic_error("DFlash commit pre-verify frontiers buffer is unavailable");
        }
        CUDA_CHECK(cudaMemcpyAsync(
            commit_dev->pre_frontiers, frontiers.data,
            static_cast<std::size_t>(batch_size) * sizeof(std::int32_t),
            cudaMemcpyDeviceToDevice, stream));
        Tensor commit_frontiers(commit_dev->pre_frontiers, DType::I32, {batch_size});
        side_commit.state         = &state;
        side_commit.dev           = commit_dev;
        const bool tree_overlapped = (tree_slab != nullptr && will_overlap_commit);
        side_commit.lanes          = tree_overlapped ? tree_slab->lane_zero : lanes;
        side_commit.frontiers      = commit_frontiers;
        side_commit.valid_columns  = (tree_slab != nullptr && !tree_overlapped) ? licensed_counts : valid_columns;
        side_commit.dflash_rows    = dflash_rows;
        if (tree_overlapped) {
            side_commit.tree_pending_features = Tensor(
                tree_slab->pending_features.data, DType::BF16,
                {tree_slab->feature_rows, tree_slab->max_nodes, 1});
            side_commit.tree_rope_positions = tree_slab->dflash_rope_positions;
            side_commit.width               = tree_slab->max_nodes;
        } else {
            side_commit.width =
                (tree_slab != nullptr && frame_commit_width > 0U)
                    ? static_cast<std::int32_t>(frame_commit_width)
                    : width;
        }
        side_commit.batch_size = batch_size;
    }
    {
        ScopedSpeculativeTierHint tier_scope(speculative_tier);
        std::optional<ScopedDFlashTapsReadyHook> taps_ready_scope;
        if (will_overlap_commit) {
            taps_ready_scope.emplace(&launch_dflash_side_stream_commit<V>, &side_commit);
        }
        ops::SpeculativeTreeSpec tree_spec{};
        GdnReplayRecords live_tree_replay{};
        TextTreeVerifyContext text_tree_ctx{};
        if (tree_slab != nullptr) {
            tree_spec.tree_ids      = static_cast<const std::int32_t*>(verify_ids.data);
            tree_spec.tree_parents  = static_cast<const std::int8_t*>(tree_slab->parents.data);
            tree_spec.tree_depths   = static_cast<const std::int8_t*>(tree_slab->depths.data);
            tree_spec.tree_count    = static_cast<const std::int32_t*>(tree_slab->width_out.data);
            tree_spec.max_nodes     = tree_slab->max_nodes;
            tree_spec.winning_nodes = static_cast<std::int32_t*>(tree_slab->winning_nodes.data);
            tree_spec.winning_leaf  = static_cast<std::int32_t*>(tree_slab->winning_leaf.data);
            const bool want_seq     = (tree_sequoia_override >= 0)
                                          ? (tree_sequoia_override != 0)
                                          : dflash_tree_use_sequoia();
            tree_spec.tree_q_ids    = want_seq ? static_cast<const std::int32_t*>(tree_slab->tree_q_ids.data) : nullptr;
            tree_spec.tree_q_probs  = want_seq ? static_cast<const float*>(tree_slab->tree_q_probs.data) : nullptr;
            tree_spec.tree_q_top_k  = want_seq ? tree_slab->q_top_k : 0;

            const GdnReplayRecords* tree_replay_ptr = nullptr;
            if (tree_slab->has_replay && state.execution.replay_records != nullptr) {
                live_tree_replay                              = tree_slab->replay_records;
                const auto& live                              = *state.execution.replay_records;
                live_tree_replay.pending_key                  = live.pending_key;
                live_tree_replay.pending_value                = live.pending_value;
                live_tree_replay.pending_gate                 = live.pending_gate;
                live_tree_replay.pending_columns              = live.pending_columns;
                live_tree_replay.pending_key_layer_stride_bytes = live.pending_key_layer_stride_bytes;
                live_tree_replay.pending_value_layer_stride_bytes =
                    live.pending_value_layer_stride_bytes;
                live_tree_replay.pending_gate_layer_stride_bytes =
                    live.pending_gate_layer_stride_bytes;
                live_tree_replay.spec.pending_slots = live.spec.pending_slots;
                tree_replay_ptr                     = &live_tree_replay;
            }
            text_tree_ctx.active        = true;
            text_tree_ctx.tree_parents  = static_cast<const std::int8_t*>(tree_slab->parents.data);
            text_tree_ctx.tree_depths   = static_cast<const std::int8_t*>(tree_slab->depths.data);
            text_tree_ctx.ancestor_mask =
                static_cast<const std::uint32_t*>(tree_slab->ancestor_masks.data);
            text_tree_ctx.max_nodes            = tree_slab->max_nodes;
            text_tree_ctx.tree_replay          = tree_replay_ptr;
            text_tree_ctx.qsa_select_positions = &tree_slab->qsa_select_positions;
            text_tree_ctx.qsa_raw_keys =
                tree_slab->qsa_raw_keys.data != nullptr ? &tree_slab->qsa_raw_keys : nullptr;
            text_tree_ctx.qsa_captures     = tree_slab->qsa_captures.data();
            text_tree_ctx.max_qsa_captures =
                static_cast<std::int32_t>(tree_slab->qsa_captures.size());
            text_tree_ctx.num_qsa_captures = &tree_slab->num_qsa_captures;
        }
        ScopedTextTreeVerifyContext text_tree_guard(text_tree_ctx);
        ops::ScopedSpeculativeTreeContext spec_tree_guard(
            tree_slab != nullptr ? &tree_spec : nullptr,
            tree_slab != nullptr ? target_hidden.data : nullptr,
            tree_slab != nullptr ? accepted.data : nullptr);

        const bool pre_enqueue_constraints =
            ops::cert_w8_head_enabled() && !include_logprobs &&
            verify_exec.constraints != nullptr &&
            (stage.last < 0 || stage.last >= state.execution.model.geometry.layers);
        auto* const saved_constraints = verify_exec.constraints;
        if (pre_enqueue_constraints) {
            Tensor constraint_drafts =
                (constraints_k != k && drafts.data != nullptr)
                    ? Tensor(drafts.data, DType::I32,
                             {static_cast<std::int32_t>(constraints_k), batch_size})
                    : drafts;
            verify_exec.constraints->enqueue(constraint_drafts, stream);
            verify_exec.constraints = nullptr;
        }
        struct RestoreConstraints {
            ExecutionCore& exec;
            family::detail::SpeculativeConstraintRound* saved;
            ~RestoreConstraints() { exec.constraints = saved; }
        } restore_constraints{verify_exec, saved_constraints};
        target_verify_accept(verify_exec, state.continuation_hidden_store, card,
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
                                 .replay_records  = verify_exec.replay_records,
                                 .sampling        = frame.sampling,
                                 .feature_sink      = &sink,
                                 .lora_columns      = adapter_columns,
                                 .draft_dist_ids    = draft_dist_ids,
                                 .draft_dist_probs  = draft_dist_probs,
                                 .draft_chosen_prob = draft_chosen_prob,
                             },
                             target_envelope, state.mixed_target);
    }
    if (tree_slab != nullptr) {
        std::vector<ops::SpeculativeTreeKvLayerCompaction> kv_compacts;
        const std::int32_t n_full = static_cast<std::int32_t>(state.text_cache.layers());
        kv_compacts.reserve(static_cast<std::size_t>(n_full));
        for (std::int32_t fidx = 0; fidx < n_full; ++fidx) {
            const auto kv = state.text_cache.batch_layer_view(static_cast<std::uint32_t>(fidx));
            if (kv.k_pages.data == nullptr || kv.v_pages.data == nullptr) { continue; }
            const bool seen = std::any_of(kv_compacts.begin(), kv_compacts.end(),
                                          [&](const auto& item) { return item.k_pages == kv.k_pages.data; });
            if (seen) { continue; }
            ops::SpeculativeTreeKvLayerCompaction entry{};
            entry.k_pages      = kv.k_pages.data;
            entry.v_pages      = kv.v_pages.data;
            entry.k_scales     = kv.k_scale_pages.data;
            entry.v_scales     = kv.v_scale_pages.data;
            entry.block_tables = static_cast<const std::int32_t*>(kv.block_tables.data);
            entry.table_stride = static_cast<std::int32_t>(kv.block_tables.ne[0]);
            entry.kv_heads     = kv.num_kv_heads;
            entry.head_dim     = kv.head_dim;
            if (kv.dtype == DType::NVFP4) {
                entry.code_bytes_per_cell  = kv.head_dim / 2;
                entry.scale_bytes_per_cell = kv.head_dim / 16;
            } else if (kv.dtype == DType::BF16) {
                entry.code_bytes_per_cell  = kv.head_dim * 2;
                entry.scale_bytes_per_cell = 0;
            } else if (kv.dtype == DType::I8) {
                entry.code_bytes_per_cell  = kv.head_dim;
                entry.scale_bytes_per_cell = (kv.head_dim / 64) * 2;
            } else {
                entry.code_bytes_per_cell  = kv.head_dim;
                entry.scale_bytes_per_cell = 0;
            }
            kv_compacts.push_back(entry);
        }

        ops::SpeculativeTreeGdnCompaction gdn_compact{};
        const ops::SpeculativeTreeGdnCompaction* gdn_ptr = nullptr;
        if (tree_slab->has_replay && state.execution.replay_records != nullptr) {
            const auto& src_r = tree_slab->replay_records;
            const auto& dst_r = *state.execution.replay_records;
            const auto layer_stride_of = [](const auto& r, auto getter) -> std::size_t {
                if (r.spec.layers <= 1) { return 0; }
                const Tensor l0 = getter(r.layer(0, 1));
                const Tensor l1 = getter(r.layer(1, 1));
                if (l0.data == nullptr || l1.data == nullptr) { return 0; }
                return static_cast<std::size_t>(
                    reinterpret_cast<const std::byte*>(l1.data) -
                    reinterpret_cast<const std::byte*>(l0.data));
            };
            const GdnReplayRecordLayer s0 = src_r.layer(0, 1);
            const GdnReplayRecordLayer d0 = dst_r.layer(0, 1);
            gdn_compact.layers            = src_r.spec.layers;
            gdn_compact.src_conv          = s0.conv.data;
            gdn_compact.dst_conv          = d0.conv.data;
            gdn_compact.src_conv_layer_stride =
                layer_stride_of(src_r, [](const GdnReplayRecordLayer& l) { return l.conv; });
            gdn_compact.dst_conv_layer_stride =
                layer_stride_of(dst_r, [](const GdnReplayRecordLayer& l) { return l.conv; });
            gdn_compact.conv_col_bytes =
                static_cast<std::size_t>(s0.conv.ne[0]) * dtype_size(s0.conv.dtype);

            gdn_compact.src_key = s0.key.data;
            gdn_compact.dst_key = d0.key.data;
            gdn_compact.src_key_layer_stride =
                layer_stride_of(src_r, [](const GdnReplayRecordLayer& l) { return l.key; });
            gdn_compact.dst_key_layer_stride =
                layer_stride_of(dst_r, [](const GdnReplayRecordLayer& l) { return l.key; });
            gdn_compact.key_col_bytes = static_cast<std::size_t>(s0.key.ne[0]) *
                                        static_cast<std::size_t>(s0.key.ne[1]) *
                                        dtype_size(s0.key.dtype);

            gdn_compact.src_value = s0.value.data;
            gdn_compact.dst_value = d0.value.data;
            gdn_compact.src_value_layer_stride =
                layer_stride_of(src_r, [](const GdnReplayRecordLayer& l) { return l.value; });
            gdn_compact.dst_value_layer_stride =
                layer_stride_of(dst_r, [](const GdnReplayRecordLayer& l) { return l.value; });
            gdn_compact.value_col_bytes = static_cast<std::size_t>(s0.value.ne[0]) *
                                          static_cast<std::size_t>(s0.value.ne[1]) *
                                          dtype_size(s0.value.dtype);

            gdn_compact.src_gate = s0.gate.data;
            gdn_compact.dst_gate = d0.gate.data;
            gdn_compact.src_gate_layer_stride =
                layer_stride_of(src_r, [](const GdnReplayRecordLayer& l) { return l.gate; });
            gdn_compact.dst_gate_layer_stride =
                layer_stride_of(dst_r, [](const GdnReplayRecordLayer& l) { return l.gate; });
            gdn_compact.gate_col_bytes = static_cast<std::size_t>(s0.gate.ne[0]) *
                                         static_cast<std::size_t>(s0.gate.ne[1]) *
                                         dtype_size(s0.gate.dtype);

            gdn_compact.src_beta = s0.beta.data;
            gdn_compact.dst_beta = d0.beta.data;
            if (s0.beta.data != nullptr && d0.beta.data != nullptr) {
                gdn_compact.src_beta_layer_stride =
                    layer_stride_of(src_r, [](const GdnReplayRecordLayer& l) { return l.beta; });
                gdn_compact.dst_beta_layer_stride =
                    layer_stride_of(dst_r, [](const GdnReplayRecordLayer& l) { return l.beta; });
                gdn_compact.beta_col_bytes =
                    static_cast<std::size_t>(s0.beta.ne[0]) * dtype_size(s0.beta.dtype);
            }
            gdn_ptr = &gdn_compact;
        }

        const ops::SpeculativeTreeDFlashFeatureCompaction dflash_compact{
            .src_features = tree_slab->pending_features.data,
            .dst_features = dflash_state(state).pending_features.data,
            .feature_rows = tree_slab->feature_rows,
            .src_width    = tree_slab->max_nodes,
            .dst_width    = dflash_state(state).pending_features.ne[1],
            .dst_lane     = static_cast<const std::int32_t*>(lanes.data),
        };
        const ops::SpeculativeTreeQsaRawKeysCompaction qsa_compact{
            .raw_keys     = tree_slab->qsa_raw_keys.data,
            .qsa_head_dim = tree_slab->qsa_raw_keys.ne[0],
            .width        = tree_slab->max_nodes,
            .num_layers   = tree_slab->num_qsa_captures,
        };
        ops::speculative_compact_tree_state(
            static_cast<const std::int32_t*>(tree_slab->winning_nodes.data),
            static_cast<const std::int32_t*>(accepted.data),
            static_cast<const std::int32_t*>(tree_slab->cache_positions.data),
            static_cast<const std::int32_t*>(text_rows.data),
            kv_compacts.empty() ? nullptr : kv_compacts.data(),
            static_cast<std::int32_t>(kv_compacts.size()), gdn_ptr,
            will_overlap_commit ? nullptr : &dflash_compact,
            tree_slab->num_qsa_captures > 0 ? &qsa_compact : nullptr,
            static_cast<const std::int32_t*>(licensed_tokens.data),
            frame_licensed_tokens != nullptr
                ? static_cast<std::int32_t*>(frame_licensed_tokens->data)
                : nullptr,
            frame_licensed_tokens != nullptr ? frame_licensed_tokens->ne[0] : 0, stream,
            batch_size, tree_slab->max_nodes);

        if (commit_dev != nullptr && !side_commit.started) {
            launch_dflash_side_stream_commit<V>(&side_commit, stream);
        }
        if (side_commit.started) {
            CUDA_CHECK(cudaEventRecord(commit_dev->accept_done, stream));
            CUDA_CHECK(cudaStreamWaitEvent(commit_dev->stream, commit_dev->accept_done, 0));
            ops::detail::dflash_clamp_committed_counts_launch(
                side_commit.raw_counts, accepted, side_commit.committed_counts, commit_dev->stream);
            const auto& cfg = state.execution.model.geometry.dflash;
            const ops::KVCacheAppendPrefixExecutionEnvelope commit_env{
                0U, static_cast<std::uint32_t>(side_commit.width)};
            const std::int32_t* tree_win_ptr =
                will_overlap_commit
                    ? static_cast<const std::int32_t*>(tree_slab->winning_nodes.data)
                    : nullptr;
            for (int layer = 0; layer < cfg.layers; ++layer) {
                const bool local_layer = layer < cfg.local_layers;
                if (local_layer) {
                    ops::kv_cache_append_prefix(
                        side_commit.key_batches[static_cast<std::size_t>(layer)],
                        side_commit.value_batches[static_cast<std::size_t>(layer)],
                        side_commit.position_batch, side_commit.committed_counts, lanes, commit_env,
                        dflash_state(state).local_layer(static_cast<std::uint32_t>(layer)),
                        commit_dev->stream, tree_win_ptr);
                } else {
                    ops::kv_cache_append_prefix(
                        side_commit.key_batches[static_cast<std::size_t>(layer)],
                        side_commit.value_batches[static_cast<std::size_t>(layer)],
                        side_commit.position_batch, side_commit.committed_counts, dflash_rows,
                        commit_env, dflash_state(state).full_batch_layer(0), commit_dev->stream,
                        tree_win_ptr);
                }
            }
            CUDA_CHECK(cudaEventRecord(commit_dev->commit_done, commit_dev->stream));
        }

        if (tree_slab->num_qsa_captures > 0) {
            const std::int32_t M = tree_slab->max_nodes;
            Tensor cache_pos_vec = tree_slab->cache_positions.view({M});
            Tensor rope_pos_vec  = tree_slab->compact_rope_positions.view({M});
            for (std::int32_t qi = 0; qi < tree_slab->num_qsa_captures; ++qi) {
                const auto& cap = tree_slab->qsa_captures[static_cast<std::size_t>(qi)];
                Tensor layer_keys = tree_slab->qsa_raw_keys.slice(2, qi, 1).view(
                    {cap.geometry.head_dim, M});
                ops::qsa_indexer_append(layer_keys, cache_pos_vec, text_rows, M, *cap.key_norm,
                                        cap.geometry, cap.cache, stream, rope_pos_vec,
                                        licensed_counts);
            }
        }
    }
    if (commit_dev != nullptr && !side_commit.started) {
        launch_dflash_side_stream_commit<V>(&side_commit, stream);
    }
    if (side_commit.started && tree_slab == nullptr) {
        CUDA_CHECK(cudaEventRecord(commit_dev->accept_done, stream));
        CUDA_CHECK(cudaStreamWaitEvent(commit_dev->stream, commit_dev->accept_done, 0));
        ops::detail::dflash_clamp_committed_counts_launch(
            side_commit.raw_counts, accepted, side_commit.committed_counts, commit_dev->stream);
        const auto& cfg = state.execution.model.geometry.dflash;
        const ops::KVCacheAppendPrefixExecutionEnvelope commit_env{
            0U, static_cast<std::uint32_t>(side_commit.width)};
        for (int layer = 0; layer < cfg.layers; ++layer) {
            const bool local_layer = layer < cfg.local_layers;
            if (local_layer) {
                ops::kv_cache_append_prefix(
                    side_commit.key_batches[static_cast<std::size_t>(layer)],
                    side_commit.value_batches[static_cast<std::size_t>(layer)],
                    side_commit.position_batch, side_commit.committed_counts, lanes, commit_env,
                    dflash_state(state).local_layer(static_cast<std::uint32_t>(layer)),
                    commit_dev->stream);
            } else {
                ops::kv_cache_append_prefix(
                    side_commit.key_batches[static_cast<std::size_t>(layer)],
                    side_commit.value_batches[static_cast<std::size_t>(layer)],
                    side_commit.position_batch, side_commit.committed_counts, dflash_rows,
                    commit_env, dflash_state(state).full_batch_layer(0), commit_dev->stream);
            }
        }
        CUDA_CHECK(cudaEventRecord(commit_dev->commit_done, commit_dev->stream));
    }
    if (stage.features) {
        auto* packet = static_cast<std::byte*>(stage.export_pinned);
        CUDA_CHECK(cudaMemcpy2DAsync(packet + metadata, stage.column_bytes, verify_ids.data,
                                     sizeof(std::int32_t), sizeof(std::int32_t),
                                     width * batch_size, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpy2DAsync(packet + metadata + sizeof(std::int32_t), stage.column_bytes,
                                     target_positions.data, sizeof(std::int32_t),
                                     sizeof(std::int32_t), width * batch_size,
                                     cudaMemcpyDeviceToHost, stream));
    }
    if (include_logprobs) {
        auto* scores = reinterpret_cast<RawTokenScores*>(
            static_cast<std::byte*>(frame.egress.data) +
            offsetof(family::DFlashDecodeEgress, scores));
        ops::score_logprobs_device(target_logits, licensed_tokens,
                                   state.execution.model.geometry.token_domain, frame.sampling,
                                   scores, state.execution.device.stream, width,
                                   static_cast<const int*>(licensed_counts.data));
    }
    const std::size_t egress_bytes = include_logprobs
        ? offsetof(family::DFlashDecodeEgress, scores) +
              static_cast<std::size_t>(batch_size) * width * sizeof(RawTokenScores)
        : offsetof(family::DFlashDecodeEgress, scores);
    if (primary_stage && !dspark_split && k > 0 &&
        dflash_shortlist_eligible(state.execution.proposal_head, state.execution.model)) {
        const Tensor& shortlist_tokens =
            frame_licensed_tokens != nullptr ? *frame_licensed_tokens : licensed_tokens;
        ops::detail::dflash_shortlist_record_decode(
            state.execution.model.output_head,
            dflash_shortlist_base_ids(state.execution.proposal_head, state.execution.model),
            shortlist_tokens, &licensed_counts, stream);
    }
    // Ensure overlapped side-stream DFlash KV append finishes before publishing host egress/epoch
    // so host wakeup on mapped egress observes full round completion (main + side stream) with
    // zero cross-round race under both regular graphs and persistent While doorbell.
    if (side_commit.started) {
        CUDA_CHECK(cudaStreamWaitEvent(stream, commit_dev->commit_done, 0));
    }
    const bool use_mapped_egress =
        state.mapped_egress_dev != nullptr && !stage.features && !dspark_split &&
        dflash_mapped_egress_enabled();
    if (use_mapped_egress) {
        const std::int32_t egress_width =
            (tree_slab != nullptr && frame_commit_width > 0U)
                ? static_cast<std::int32_t>(frame_commit_width)
                : width;
        ops::detail::dflash_store_egress_mapped_launch(
            state.mapped_egress_dev, frame.egress.data, dflash_egress_copy_layout(), batch_size,
            egress_width, include_logprobs, solo_d_conf, solo_h_conf_mapped_dev, solo_k_eff,
            state.egress_dev_epoch, state.egress_host_epoch_dev, stream);
        if (state.used_mapped_egress != nullptr) { *state.used_mapped_egress = true; }
    } else {
        CUDA_CHECK(cudaMemcpyAsync(&state.host_egress, frame.egress.data, egress_bytes,
                                   cudaMemcpyDeviceToHost, stream));
    }
}

auto dflash_decode_batch_body(DFlashBatchContext& state, std::int32_t batch_size, std::uint32_t k,
                              DFlashEnvelopes envelopes,
                              ops::GqaExecutionEnvelope target_envelope,
                              int speculative_tier, bool include_logprobs,
                              DFlashBatchTreeState* batch_tree = nullptr,
                              bool batch_tree_sequoia          = false) {
    return [&state, batch_size, k, envelopes, target_envelope, speculative_tier,
            include_logprobs, batch_tree, batch_tree_sequoia] {
        if (batch_size <= 0 || batch_size > static_cast<std::int32_t>(kMaximumBatchColumns) ||
            k > kDFlashDecodeMaximumDrafts) {
            throw std::logic_error("DFlash decode batch state is incomplete");
        }
        family::DFlashDecodeState& frame = state.frame;
        const std::int32_t width         = static_cast<std::int32_t>(k) + 1;
        upload_dflash_ingress(frame, state.host_ingress, state.mapped_ingress_dev, batch_size,
                              width, state.execution.device.stream);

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
        const auto stream = state.execution.device.stream;
        // DSpark on a pipeline (dspark_round.h): the drafter stage appended this round's context and proposed its
        // drafts before the first stage launched (dflash_pipeline_propose); no stage appends here. Every other
        // target (and DSpark on one card) appends as before.
        const bool primary_stage = !stage.features || stage.first == 0;
        const bool dspark_split =
            family::dspark_drafter<Variant>(state.execution.model.geometry) && stage.features != nullptr;
        const bool overlap_commit =
            !dspark_split && !stage.features &&
            !family::dspark_drafter<Variant>(state.execution.model.geometry) &&
            state.execution.model.dflash.has_value() &&
            width <= state.execution.model.geometry.dflash.local_capacity;
        DFlashCommitDevice* commit_dev =
            overlap_commit
                ? ensure_dflash_commit_device<Variant>(state, batch_size, /*ensure_elastic_now=*/false)
                : nullptr;
        if (!dspark_split && commit_dev == nullptr) {
            Tensor compact_features = state.execution.work.alloc(
                DType::BF16, {state.execution.model.geometry.dflash.feature_rows,
                              frame.append_positions.ne[0], batch_size});
            ops::prepare_ragged_prefix(dflash_state(state).pending_features, lanes, context_starts,
                                       frontiers, compact_features, append_positions, append_counts,
                                       stream);
            append_context_impl<Variant>(state, compact_features, append_positions, append_counts,
                                         lanes, dflash_rows,
                                         {0, static_cast<std::uint32_t>(frame.append_positions.ne[0])});
        }

        const auto metadata = stage.residual_bytes +
            static_cast<std::size_t>(state.execution.model.geometry.dflash.feature_rows) * sizeof(std::uint16_t);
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
            if (primary_stage && !dspark_split && k > 0 &&
                dflash_shortlist_eligible(state.execution.proposal_head, state.execution.model)) {
                ops::detail::dflash_shortlist_record_decode(
                    state.execution.model.output_head,
                    dflash_shortlist_base_ids(state.execution.proposal_head, state.execution.model),
                    anchors, nullptr, stream);
            }
            DFlashTreeVerifySlab* const tree_slab =
                batch_tree != nullptr ? batch_tree->tree_slab.get() : nullptr;
            ops::detail::DFlashTreeLaunchArgs tree_args{};
            if (tree_slab != nullptr) {
                const std::size_t b_bytes =
                    static_cast<std::size_t>(batch_size) * sizeof(std::int32_t);
                if (batch_tree->h_node_caps_dev != nullptr && dflash_mapped_ingress_enabled()) {
                    std::atomic_thread_fence(std::memory_order_release);
                    ops::detail::dflash_copy_bytes_mapped_launch(
                        tree_slab->node_cap.data, batch_tree->h_node_caps_dev, b_bytes, stream);
                    ops::detail::dflash_copy_bytes_mapped_launch(
                        tree_slab->base_rope.data, batch_tree->h_base_rope_dev, b_bytes, stream);
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(tree_slab->node_cap.data, batch_tree->h_node_caps,
                                               b_bytes, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(tree_slab->base_rope.data, batch_tree->h_base_rope,
                                               b_bytes, cudaMemcpyHostToDevice, stream));
                }
                tree_args.verify_ids     = static_cast<std::int32_t*>(tree_slab->verify_ids.data);
                tree_args.parents        = static_cast<std::int8_t*>(tree_slab->parents.data);
                tree_args.depths         = static_cast<std::int8_t*>(tree_slab->depths.data);
                tree_args.ancestor_masks = static_cast<std::uint32_t*>(tree_slab->ancestor_masks.data);
                tree_args.active         = static_cast<std::int32_t*>(tree_slab->active.data);
                tree_args.width_out      = static_cast<std::int32_t*>(tree_slab->width_out.data);
                tree_args.policy_extents = static_cast<std::int32_t*>(tree_slab->policy_extents.data);
                tree_args.policy_valid_cols =
                    static_cast<std::int32_t*>(tree_slab->policy_valid_cols.data);
                tree_args.node_cap       = static_cast<const std::int32_t*>(tree_slab->node_cap.data);
                tree_args.q_ids =
                    batch_tree_sequoia ? static_cast<std::int32_t*>(tree_slab->tree_q_ids.data)
                                       : nullptr;
                tree_args.q_probs =
                    batch_tree_sequoia ? static_cast<float*>(tree_slab->tree_q_probs.data)
                                       : nullptr;
                tree_args.q_top_k              = batch_tree_sequoia ? tree_slab->q_top_k : 0;
                tree_args.max_nodes            = tree_slab->max_nodes;
                tree_args.conf_threshold       = dflash_tree_verify_conf_threshold();
                tree_args.edge_scale           = dflash_tree_edge_scale();
                tree_args.suffix_branch_tokens = nullptr;
                tree_args.suffix_branch_len    = nullptr;
                tree_args.force_tree           = false;
            }
            if (!propose_batch_impl<Variant>(
                    state, frame, batch_size, k, envelopes, &draft_dist_ids, &draft_dist_probs,
                    &draft_chosen_prob, nullptr, tree_slab != nullptr ? &tree_args : nullptr)) {
                draft_dist_ids    = Tensor{};
                draft_dist_probs  = Tensor{};
                draft_chosen_prob = Tensor{};
            }
            if (tree_slab != nullptr) {
                ops::speculative_prepare_tree_positions(
                    tree_slab->depths, frontiers, tree_slab->cache_positions,
                    tree_slab->rope_positions, stream, &tree_slab->base_rope,
                    &tree_slab->compact_rope_positions, &tree_slab->width_out,
                    &tree_slab->dflash_rope_positions);
                execute_dflash_verify_and_commit<Variant>(
                    state, anchors, frontiers, tree_slab->policy_valid_cols, text_rows, dflash_rows,
                    lanes, tree_slab->policy_extents, tree_slab->drafts, tree_slab->verify_ids,
                    tree_slab->cache_positions, tree_slab->rope_positions, tree_slab->target_tokens,
                    tree_slab->target_logits, tree_slab->target_hidden, selected_hidden,
                    tree_slab->licensed_tokens, licensed_counts, accepted, Tensor{}, Tensor{},
                    Tensor{}, commit_dev, batch_size,
                    static_cast<std::uint32_t>(tree_slab->max_nodes - 1), k, target_envelope,
                    speculative_tier, include_logprobs, tree_slab, &licensed_tokens, k + 1U,
                    nullptr, nullptr, 0, batch_tree_sequoia ? 1 : 0);
                return;
            }
            if (k > 0 && family::detail::dflash_suffix_spec_enabled() &&
                family::detail::dflash_suffix_override_enabled()) {
                if (const SuffixRuntimeSlab* suffix = ensure_suffix_slab(state, false)) {
                    const std::size_t count =
                        static_cast<std::size_t>(k) * static_cast<std::size_t>(batch_size);
                    CUDA_CHECK(cudaMemcpyAsync(suffix->d_valid, suffix->h_valid,
                                               count * sizeof(std::uint8_t), cudaMemcpyHostToDevice,
                                               stream));
                    CUDA_CHECK(cudaMemcpyAsync(suffix->d_tokens, suffix->h_tokens,
                                               count * sizeof(std::int32_t), cudaMemcpyHostToDevice,
                                               stream));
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

        execute_dflash_verify_and_commit<Variant>(
            state, anchors, frontiers, valid_columns, text_rows, dflash_rows, lanes, extents,
            drafts, verify_ids, target_positions, target_rope, target_tokens, target_logits,
            target_hidden, selected_hidden, licensed_tokens, licensed_counts, accepted,
            draft_dist_ids, draft_dist_probs, draft_chosen_prob, commit_dev, batch_size, k, k,
            target_envelope, speculative_tier, include_logprobs);
    };
}

bool run_dflash_solo_adaptive(DFlashBatchContext& state, std::uint32_t k,
                              DFlashEnvelopes envelopes, ops::GqaExecutionEnvelope target_envelope,
                              DecodeGraphExecutable* executable, bool primary_stage,
                              bool overlap_commit, bool use_suffix, int speculative_tier,
                              bool include_logprobs) {
    DFlashSoloState* solo = acquire_dflash_solo_state(state);
    const auto stream     = state.execution.device.stream;

    // Step 0: settle previous solo round observation if any (device has synced in consume_dflash_round).
    bool can_adapt_inter_round      = false;
    std::int32_t prev_round_accept  = -1;
    if (solo->has_pending_obs) {
        solo->has_pending_obs = false;
        const bool was_fused_block   = solo->prev_was_fused_block;
        const bool was_tree          = solo->prev_was_tree;
        const bool had_route         = solo->prev_route_valid;
        const std::size_t obs_band   = solo->prev_route_band;
        const std::size_t obs_sclass = solo->prev_route_sclass;
        const family::SoloRouteArm obs_arm = solo->prev_route_arm;
        solo->prev_was_fused_block   = false;
        solo->prev_was_tree          = false;
        solo->prev_route_valid       = false;
        if (solo->prev_was_cond) {
            solo->prev_was_cond = false;
            if (*solo->h_chosen_t >= 2 &&
                *solo->h_chosen_t <= static_cast<int>(solo->prev_k) + 1) {
                solo->prev_t = *solo->h_chosen_t;
            }
            std::copy_n(solo->h_conf, static_cast<std::size_t>(solo->prev_k),
                        solo->prev_conf.data());
        }
        const std::int32_t accepted = state.host_egress.accepted_drafts[0];
        const bool same_sequence =
            state.host_ingress.lanes[0] == solo->prev_lane && solo->prev_k == k &&
            accepted >= 0 && accepted < solo->prev_t &&
            state.host_ingress.execution_frontiers[0] == solo->prev_frontier + accepted + 1;
        if (!solo->prev_was_fused) {
            double elapsed_ms = 0.0;
            if (solo->prev_timing_valid) {
                cudaError_t ev_q = cudaEventQuery(solo->ev_round_end);
                if (ev_q == cudaErrorNotReady) { ev_q = cudaEventSynchronize(solo->ev_round_end); }
                if (ev_q == cudaSuccess) {
                    float gpu_ms = 0.0F;
                    if (cudaEventElapsedTime(&gpu_ms, solo->ev_round_start, solo->ev_round_end) ==
                        cudaSuccess) {
                        elapsed_ms = static_cast<double>(gpu_ms);
                    } else {
                        (void)cudaGetLastError();
                    }
                } else {
                    (void)cudaGetLastError();
                }
            }
            const float* obs_conf = nullptr;
            int obs_k             = static_cast<int>(solo->prev_k);
            if (same_sequence) {
                obs_conf = was_fused_block ? solo->h_conf : solo->prev_conf.data();
                if (was_fused_block && solo->prev_eff_k > 0) {
                    obs_k = std::min<int>(solo->prev_eff_k, static_cast<int>(solo->prev_k));
                }
            }
            if (!same_sequence) {
                solo->route_policy.clear_sequence();
            } else if (had_route) {
                solo->route_policy.observe(obs_band, obs_sclass, obs_arm, accepted, elapsed_ms,
                                           solo->prev_timing_valid && elapsed_ms > 0.0);
            }
            if (!was_tree) {
                if (solo->prev_timing_valid && elapsed_ms > 0.0) {
                    solo->policy.observe_window(solo->prev_t, same_sequence ? accepted : -1, obs_conf,
                                                obs_k, elapsed_ms);
                }
                if (same_sequence) {
                    solo->observe_chance_bins(solo->prev_t, accepted, obs_conf, obs_k);
                }
            }
        }
        can_adapt_inter_round = same_sequence && was_fused_block && solo->prev_eff_k > 0;
        prev_round_accept     = accepted;
        const int full_threshold = std::max(1, static_cast<int>(k) - 1);
        if (same_sequence && solo->prev_t == static_cast<int>(k) + 1 &&
            accepted >= full_threshold) {
            solo->full_accept_streak = std::min(solo->full_accept_streak + 1, 8);
        } else {
            solo->full_accept_streak = 0;
        }
    }

    DFlashCommitDevice* draft_commit_dev =
        overlap_commit ? ensure_dflash_commit_device<Variant>(state, 1, /*ensure_elastic_now=*/false)
                       : nullptr;
    const bool draft_needs_append = (draft_commit_dev == nullptr);
    const bool draft_shortlist =
        primary_stage &&
        dflash_shortlist_eligible(state.execution.proposal_head, state.execution.model);
    const bool allow_suffix_override =
        use_suffix && family::detail::dflash_suffix_override_enabled();
    const int draft_variant_key =
        (allow_suffix_override ? 1 : 0) | (draft_needs_append ? 2 : 0) | (draft_shortlist ? 4 : 0);
    const std::uint32_t draft_topo =
        (envelopes.local.max_context > 96U ? 1U : 0U) |
        (envelopes.full.max_context == 0U ? 2U : 0U) |
        ((k + 1U > 8U && envelopes.full.max_context > 65536U) ? 4U : 0U);

    const std::uint32_t frontier_u =
        static_cast<std::uint32_t>(std::max<std::int32_t>(0, state.host_ingress.execution_frontiers[0]));
    // Compare against live sequence frontier (not target_envelope.max_visible_keys, whose
    // coarse profile ceiling jumps 32768 -> 65551 at 32753t and prematurely disabled M=16
    // PackedTree on 32K..48K prompts; fused_variant_key encodes both use_tree_verify and M).
    const auto& scfg = state.host_ingress.sampling[0];
    const bool tree_is_greedy = (scfg.temperature == 0.0F || scfg.top_k == 1);
    const auto& model_geom = state.execution.model.geometry;
    const bool is_dense_global_kv =
        (model_geom.indexer_head_dim <= 0) && state.execution.model.gdn_layers.empty() &&
        !state.execution.model.full_layers.empty();
    const std::int32_t tree_max_nodes_cfg = dflash_tree_verify_long_ctx_max_nodes(
        frontier_u, dflash_tree_verify_max_nodes(), is_dense_global_kv);
    const std::uint32_t orig_ext_u =
        static_cast<std::uint32_t>(std::max<std::int32_t>(0, state.host_ingress.proposal_extents[0]));
    const std::uint32_t mapped_end_inc = (frontier_u + orig_ext_u) | 63U;
    const std::uint32_t mapped_room_u =
        mapped_end_inc >= frontier_u ? (mapped_end_inc - frontier_u + 1U) : 1U;
    const std::uint32_t tree_max_ctx = dflash_tree_verify_max_ctx(is_dense_global_kv);
    const bool tree_ctx_ok = (tree_max_ctx == 0U || frontier_u < tree_max_ctx);
    const bool is_gdn_small_block =
        !state.execution.model.gdn_layers.empty() && model_geom.dflash.block_size <= 8;
    // Guard against PLE n-gram models (e.g. Qwen4): ngram_ple.cu has no tree_parents / winning-path
    // compaction yet, so forcing TREE_VERIFY=1 on ple_ngram > 0 would silently corrupt Layer 1 PLE.
    const bool tree_base_ok =
        model_geom.ple_ngram == 0 &&
        dflash_tree_verify_enabled(!is_gdn_small_block) && tree_ctx_ok &&
        state.execution.model.geometry.dflash.selector_top_k > 0 &&
        tree_max_nodes_cfg >= 4 && tree_max_nodes_cfg <= ops::kSpeculativeTreeMaxNodes &&
        k >= 2U && orig_ext_u >= 2U &&
        scfg.speculative_coupled == 0 &&
        scfg.phase_switch_armed == 0 && scfg.repetition_penalty == 1.0F &&
        scfg.frequency_penalty == 0.0F && scfg.presence_penalty == 0.0F &&
        scfg.logit_bias == nullptr && !include_logprobs &&
        !state.execution.stage.features && state.execution.constraints == nullptr &&
        executable != nullptr &&
        target_envelope.max_visible_keys + static_cast<std::uint32_t>(tree_max_nodes_cfg) <=
            ops::kGqaAttentionMaximumVisibleKeys;
    const bool mode_a_ok =
        tree_base_ok &&
        (tree_is_greedy || !dflash_sampled_drafts_enabled() || dflash_tree_allow_uncoupled_t());
    const bool sequoia_ok =
        tree_base_ok && !tree_is_greedy && dflash_sampled_drafts_enabled() &&
        dflash_runtime_draw_temp_scale() > 0.0F;

    family::detail::SuffixRowResult sfx_r0{};
    if (use_suffix) {
        if (const SuffixRuntimeSlab* suffix = ensure_suffix_slab(state, false)) {
            sfx_r0 = suffix->row0_result;
        }
    }
    const std::int32_t full_k_req =
        static_cast<std::int32_t>(std::min<std::uint32_t>(k, orig_ext_u));
    const bool non_tree_small_k = (!mode_a_ok && !sequoia_ok && k <= 8U);
    const std::int32_t eff_skip_min_match =
        non_tree_small_k
            ? std::min<std::int32_t>(family::detail::dflash_suffix_skip_min_match(), 10)
            : family::detail::dflash_suffix_skip_min_match();
    const std::int32_t eff_first_hit_match = non_tree_small_k ? 16 : 20;
    const bool suffix_skip_trusted =
        (sfx_r0.empirical_obs >= 1.0F && sfx_r0.empirical_accept_rate >= 0.92F) ||
        (sfx_r0.match_len >= eff_first_hit_match && sfx_r0.empirical_obs < 1.0F);
    static const bool keep_tree_on_diverge = [] {
        const char* raw = std::getenv("LUMENFOLD_DFLASH_KEEP_TREE_ON_DIVERGE");
        return !(raw != nullptr && raw[0] == '0' && raw[1] == '\0');
    }();
    const bool keep_winning_tree =
        keep_tree_on_diverge && mode_a_ok && solo->full_accept_streak >= 1 &&
        sfx_r0.empirical_accept_rate < 0.96F;
    const bool suffix_skip_drafter =
        use_suffix && family::detail::dflash_suffix_skip_enabled() &&
        !keep_winning_tree &&
        sfx_r0.match_len >= eff_skip_min_match &&
        full_k_req >= 1 && sfx_r0.proposed_count >= full_k_req &&
        suffix_skip_trusted &&
        !state.execution.stage.features && state.execution.constraints == nullptr &&
        scfg.token_bitmask == nullptr && scfg.speculative_coupled == 0 &&
        executable != nullptr;

    const std::size_t route_band   = family::SoloRoutePolicy::ctx_band(frontier_u);
    const std::size_t route_sclass = family::SoloRoutePolicy::sampling_class(scfg.temperature, scfg.top_k);
    const std::int32_t tree_m_override = dflash_tree_verify_max_nodes_override();
    const std::int32_t m24_cap =
        (tree_m_override >= 4) ? tree_m_override : std::int32_t{24};
    const std::int32_t m32_cap =
        (tree_m_override >= 4) ? tree_m_override : std::int32_t{32};
    // Do NOT gate on `mapped_room_u >= 17U`: at `frontier % 64 == 48` (every 64 tokens),
    // `mapped_room_u == 16` caused TreeModeA24 (M=24) to be evicted from `route_mask`, resetting
    // SoloRoutePolicy dwell and thrashing back to M=16. `h_tree_cap` dynamically clamps emitted
    // tree nodes to `mapped_room_u` inside the same M=24/32 graph with zero OOB KV writes.
    const bool tree24_geom_ok =
        is_dense_global_kv && model_geom.head_dim == 128 && model_geom.query_heads == 32 &&
        model_geom.kv_heads == 2 && m24_cap >= 24 && m24_cap > tree_max_nodes_cfg &&
        frontier_u < 49152U &&
        target_envelope.max_visible_keys + static_cast<std::uint32_t>(m24_cap) <=
            ops::kGqaAttentionMaximumVisibleKeys;
    const bool tree32_geom_ok =
        is_dense_global_kv && model_geom.head_dim == 128 && model_geom.query_heads == 32 &&
        model_geom.kv_heads == 2 && m32_cap > m24_cap &&
        m32_cap <= ops::kSpeculativeTreeMaxNodes && frontier_u < 49152U &&
        target_envelope.max_visible_keys + static_cast<std::uint32_t>(m32_cap) <=
            ops::kGqaAttentionMaximumVisibleKeys;
    const bool mode_a8_ok =
        mode_a_ok && is_dense_global_kv && frontier_u >= 49152U && tree_max_nodes_cfg >= 8;
    const bool mode_a24_ok  = mode_a_ok && tree24_geom_ok;
    const bool mode_a32_ok  = mode_a_ok && tree32_geom_ok;
    const bool sequoia32_ok = sequoia_ok && tree24_geom_ok;
    std::uint32_t route_mask       = family::SoloRoutePolicy::arm_bit(family::SoloRouteArm::SoloCond);
    if (mode_a_ok)    { route_mask |= family::SoloRoutePolicy::arm_bit(family::SoloRouteArm::TreeModeA); }
    if (mode_a8_ok)   { route_mask |= family::SoloRoutePolicy::arm_bit(family::SoloRouteArm::TreeModeA8); }
    if (mode_a24_ok)  { route_mask |= family::SoloRoutePolicy::arm_bit(family::SoloRouteArm::TreeModeA24); }
    if (sequoia_ok)   { route_mask |= family::SoloRoutePolicy::arm_bit(family::SoloRouteArm::TreeSequoia); }
    if (mode_a32_ok)  { route_mask |= family::SoloRoutePolicy::arm_bit(family::SoloRouteArm::TreeModeA32); }
    if (sequoia32_ok) { route_mask |= family::SoloRoutePolicy::arm_bit(family::SoloRouteArm::TreeSequoia32); }
    const family::SoloRouteArm forced_seq_arm =
        (sequoia32_ok && (tree_m_override < 0 || tree_m_override >= 24))
            ? family::SoloRouteArm::TreeSequoia32
            : family::SoloRouteArm::TreeSequoia;
    const family::SoloRouteArm route_arm =
        (dflash_tree_use_sequoia() && sequoia_ok)
            ? forced_seq_arm
            : solo->route_policy.select(route_band, route_sclass, route_mask,
                                        /*can_probe_unwarm=*/!suffix_skip_drafter,
                                        is_dense_global_kv, frontier_u);
    const bool use_tree_verify  = (route_arm != family::SoloRouteArm::SoloCond) && !suffix_skip_drafter;
    const bool use_tree_sequoia = use_tree_verify &&
        (route_arm == family::SoloRouteArm::TreeSequoia ||
         route_arm == family::SoloRouteArm::TreeSequoia32);
    const std::int32_t eff_tree_m =
        (route_arm == family::SoloRouteArm::TreeModeA8)
            ? std::min<std::int32_t>(8, tree_max_nodes_cfg)
            : (route_arm == family::SoloRouteArm::TreeModeA32
                   ? m32_cap
                   : ((route_arm == family::SoloRouteArm::TreeModeA24 ||
                       route_arm == family::SoloRouteArm::TreeSequoia32)
                          ? m24_cap
                          : tree_max_nodes_cfg));
    const std::int32_t eff_tree_cap_arm =
        std::min<std::int32_t>(eff_tree_m, static_cast<std::int32_t>(mapped_room_u));
    solo->tree_mode_active = use_tree_verify;
    solo->tree_exit_streak = 0;
    if (use_tree_verify) {
        const bool want_tree_replay = (state.execution.replay_records != nullptr);
        if (solo->db_active &&
            (!solo->tree_slab || solo->tree_slab->backing == nullptr ||
             solo->tree_slab->alloc_max_nodes < eff_tree_m ||
             solo->tree_slab->has_replay != want_tree_replay)) {
            dflash_solo_disarm_doorbell(solo, stream, "tree_slab_alloc");
        }
        if (!solo->tree_slab) { solo->tree_slab = std::make_unique<DFlashTreeVerifySlab>(); }
        solo->tree_slab->ensure(state, eff_tree_m, 1);
        *solo->h_tree_cap = std::max<std::int32_t>(2, eff_tree_cap_arm);
        std::int32_t sfx_packed = 0;
        if (use_suffix && sfx_r0.match_len >= family::detail::dflash_suffix_min_match() &&
            sfx_r0.proposed_count >= 2 && eff_tree_cap_arm >= 3 &&
            solo->h_sfx_branch_tokens != nullptr) {
            if (const SuffixRuntimeSlab* suffix = ensure_suffix_slab(state, false)) {
                const std::int32_t max_sfx =
                    std::min<std::int32_t>(solo->tree_slab->max_nodes, eff_tree_cap_arm) - 1;
                const std::int32_t sfx_n =
                    std::min<std::int32_t>(sfx_r0.proposed_count, std::max<std::int32_t>(0, max_sfx));
                if (sfx_n >= 2) {
                    const std::int32_t* src_tok =
                        allow_suffix_override ? suffix->h_tokens : suffix->staged_row0_tokens.data();
                    std::memcpy(solo->h_sfx_branch_tokens, src_tok,
                                static_cast<std::size_t>(sfx_n) * sizeof(std::int32_t));
                    // Continuous Bayesian posterior + 3-way agreement posteriors (packed into unused
                    // tail slot max_nodes - 1 of h_sfx_branch_tokens so ABI stays unchanged).
                    const float prior =
                        std::clamp(static_cast<float>(sfx_r0.match_len) / 12.0F, 0.20F, 0.85F);
                    const float obs  = std::max(0.0F, sfx_r0.empirical_obs);
                    const float emp  = std::clamp(sfx_r0.empirical_accept_rate, 0.0F, 1.0F);
                    const float post = std::clamp((obs * emp + 2.0F * prior) / (obs + 2.0F), 0.05F, 0.98F);
                    const std::int32_t post_q10 = std::clamp<std::int32_t>(
                        static_cast<std::int32_t>(std::lround(post * 1024.0F)), 1, 1024);
                    const auto q10_u = [](float p) -> std::uint32_t {
                        return static_cast<std::uint32_t>(
                            std::clamp<long>(std::lround(std::clamp(p, 0.02F, 0.99F) * 1023.0F), 1L, 1023L));
                    };
                    const float p_ag0 = (sfx_r0.accept_ag0 > 0.0F) ? sfx_r0.accept_ag0
                                                                 : std::clamp(0.65F + 0.30F * post, 0.70F, 0.96F);
                    const float p_ag1 = (sfx_r0.accept_ag1 > 0.0F) ? sfx_r0.accept_ag1
                                                                 : std::clamp(0.30F + 0.50F * post, 0.35F, 0.88F);
                    const float p_ag2 = (sfx_r0.accept_ag2 > 0.0F) ? sfx_r0.accept_ag2 : post;
                    if (solo->tree_slab->max_nodes >= 2) {
                        const std::uint32_t ag_pack =
                            (1U << 30) | q10_u(p_ag0) | (q10_u(p_ag1) << 10) | (q10_u(p_ag2) << 20);
                        solo->h_sfx_branch_tokens[solo->tree_slab->max_nodes - 1] =
                            static_cast<std::int32_t>(ag_pack);
                    }
                    sfx_packed = (post_q10 << 16) | sfx_n;
                }
            }
        }
        if (solo->h_sfx_branch_len != nullptr) { *solo->h_sfx_branch_len = sfx_packed; }
    }
    DFlashTreeVerifySlab* const tree_slab = use_tree_verify ? solo->tree_slab.get() : nullptr;

    if (dflash_fusedblock_enabled() || use_tree_verify || suffix_skip_drafter) {
        const std::int32_t orig_extent = state.host_ingress.proposal_extents[0];
        const int extent_cap           = std::clamp<int>(orig_extent, 1, static_cast<int>(k));
        int chosen_t                   = extent_cap + 1;
        if (can_adapt_inter_round && !use_tree_verify && !suffix_skip_drafter &&
            scfg.temperature > 0.0F && scfg.top_k != 1) {
            const int prev_eff = std::clamp<int>(solo->prev_eff_k, 1, static_cast<int>(k));
            for (int idx = 0; idx < prev_eff; ++idx) {
                float c = solo->h_conf[static_cast<std::size_t>(idx)];
                if (c >= 2.0F && c < 8.0F) { c -= 2.0F * std::floor(c * 0.5F); }
                solo->prev_conf[static_cast<std::size_t>(idx)] = std::clamp(c, 0.0F, 1.0F);
            }
            if (prev_eff < extent_cap) {
                const bool full_or_near = (prev_round_accept >= prev_eff - 1);
                const float tail_base   = solo->prev_conf[static_cast<std::size_t>(prev_eff - 1)];
                const float tail_conf   = full_or_near
                                              ? std::max(0.88f, tail_base)
                                              : std::clamp(tail_base * 0.85f, 0.10f, 0.80f);
                for (int idx = prev_eff; idx < extent_cap; ++idx) {
                    solo->prev_conf[static_cast<std::size_t>(idx)] = tail_conf;
                }
            }
            chosen_t = solo->policy.window(solo->prev_conf.data(), extent_cap);
        }
        const std::uint32_t k_eff =
            (use_tree_verify || suffix_skip_drafter)
                ? std::min<std::uint32_t>(k, orig_ext_u)
                : static_cast<std::uint32_t>(std::clamp(chosen_t - 1, 1, extent_cap));
        const std::int32_t width_eff  = static_cast<std::int32_t>(k_eff) + 1;
        const std::int32_t eff_extent =
            std::min<std::int32_t>(orig_extent, static_cast<std::int32_t>(k_eff));
        if (suffix_skip_drafter) {
            if (SuffixRuntimeSlab* suffix = ensure_suffix_slab(state, false)) {
                std::lock_guard<std::mutex> slab_lock(suffix->step_mu);
                if (suffix->host_valid_dirty && suffix->egress_recorded &&
                    suffix->egress_done != nullptr) {
                    if (cudaEventQuery(suffix->egress_done) != cudaSuccess) {
                        CUDA_CHECK(cudaEventSynchronize(suffix->egress_done));
                    }
                    suffix->egress_recorded = false;
                }
                if (!allow_suffix_override) {
                    std::memcpy(suffix->h_tokens, suffix->staged_row0_tokens.data(),
                                static_cast<std::size_t>(k_eff) * sizeof(std::int32_t));
                }
                suffix->host_valid_dirty = true;
            }
        }
        copy_active_dflash_ingress_row0(*solo->h_verify_ingress, state.host_ingress, width_eff);
        solo->h_verify_ingress->proposal_extents[0]     = eff_extent;
        solo->h_verify_ingress->target_valid_columns[0] = eff_extent + 1;

        const std::int32_t commit_slot_w = std::max<std::int32_t>(
            {ops::kSpeculativeTreeMaxNodes, state.frame.append_positions.ne[0],
             static_cast<std::int32_t>(k) + 1});
        const std::int32_t commit_b_cols = use_tree_verify
            ? std::max<std::int32_t>(1, (tree_slab->max_nodes + commit_slot_w - 1) / commit_slot_w)
            : 1;
        const std::int32_t commit_width_eff = use_tree_verify ? tree_slab->max_nodes : width_eff;
        DFlashCommitDevice* verify_commit_dev =
            (overlap_commit && commit_width_eff <= state.execution.model.geometry.dflash.local_capacity)
                ? ensure_dflash_commit_device<Variant>(state, commit_b_cols, /*ensure_elastic_now=*/use_tree_verify)
                : nullptr;
        const bool verify_overlap =
            verify_commit_dev != nullptr &&
            can_overlap_dflash_commit_with_head<Variant>(state, commit_width_eff);
        const std::uint32_t draft_topo_eff =
            (envelopes.local.max_context > 96U ? 1U : 0U) |
            (envelopes.full.max_context == 0U ? 2U : 0U) |
            ((static_cast<std::uint32_t>(width_eff) > 8U && envelopes.full.max_context > 65536U)
                 ? 4U
                 : 0U);
        const std::int32_t verify_topo_width =
            use_tree_verify ? tree_slab->max_nodes : width_eff;
        const ops::GqaExecutionEnvelope graph_target_env =
            use_tree_verify
                ? ops::GqaExecutionEnvelope{
                      target_envelope.min_visible_keys,
                      target_envelope.max_visible_keys +
                          static_cast<std::uint32_t>(tree_slab->max_nodes),
                      target_envelope.sliding_window}
                : target_envelope;
        const std::uint32_t verify_topo = family::dflash_verify_topology_class(
            envelopes.local.max_context, graph_target_env.max_visible_keys,
            static_cast<std::uint32_t>(verify_topo_width), 1U);
        const std::uint32_t fused_topo = verify_topo | (draft_topo_eff << 16U);
        const bool eff_suffix          = allow_suffix_override && !use_tree_verify && !suffix_skip_drafter;
        const int eff_draft_vkey =
            (eff_suffix ? 1 : 0) | (draft_needs_append ? 2 : 0) | (draft_shortlist ? 4 : 0);
        const int fused_variant_key = eff_draft_vkey | (speculative_tier << 3) |
                                      (include_logprobs ? 64 : 0) |
                                      (verify_overlap ? 128 : 0) |
                                      (use_tree_verify ? (256 | (tree_slab->max_nodes << 9)) : 0) |
                                      (suffix_skip_drafter ? (1 << 16) : 0) |
                                      (use_tree_sequoia ? (1 << 17) : 0);

        auto fused_body = [&state, solo, tree_slab, k, k_eff, envelopes, graph_target_env,
                           draft_needs_append, draft_shortlist, eff_suffix, suffix_skip_drafter,
                           use_tree_sequoia, verify_commit_dev, speculative_tier, include_logprobs,
                           d_conf = solo->d_conf, h_conf = solo->h_conf] {
            family::DFlashDecodeState& frame = state.frame;
            const auto s                     = state.execution.device.stream;
            state.execution.work.reset();
            upload_dflash_ingress(frame, *solo->h_verify_ingress, solo->d_verify_ingress_mapped, 1,
                                  static_cast<std::int32_t>(k_eff) + 1, s);
            if (tree_slab != nullptr) {
                if (solo->h_tree_cap_dev != nullptr && dflash_mapped_ingress_enabled()) {
                    std::atomic_thread_fence(std::memory_order_release);
                    ops::detail::dflash_copy_bytes_mapped_launch(
                        tree_slab->node_cap.data, solo->h_tree_cap_dev, sizeof(std::int32_t), s);
                    if (solo->h_sfx_branch_tokens_dev != nullptr &&
                        solo->h_sfx_branch_len_dev != nullptr) {
                        ops::detail::dflash_copy_bytes_mapped_launch(
                            tree_slab->suffix_branch_tokens.data, solo->h_sfx_branch_tokens_dev,
                            static_cast<std::size_t>(tree_slab->max_nodes) * sizeof(std::int32_t), s);
                        ops::detail::dflash_copy_bytes_mapped_launch(
                            tree_slab->suffix_branch_len.data, solo->h_sfx_branch_len_dev,
                            sizeof(std::int32_t), s);
                    }
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(tree_slab->node_cap.data, solo->h_tree_cap,
                                               sizeof(std::int32_t), cudaMemcpyHostToDevice, s));
                    if (solo->h_sfx_branch_tokens != nullptr && solo->h_sfx_branch_len != nullptr) {
                        CUDA_CHECK(cudaMemcpyAsync(
                            tree_slab->suffix_branch_tokens.data, solo->h_sfx_branch_tokens,
                            static_cast<std::size_t>(tree_slab->max_nodes) * sizeof(std::int32_t),
                            cudaMemcpyHostToDevice, s));
                        CUDA_CHECK(cudaMemcpyAsync(
                            tree_slab->suffix_branch_len.data, solo->h_sfx_branch_len,
                            sizeof(std::int32_t), cudaMemcpyHostToDevice, s));
                    }
                }
            }
            Tensor anchors          = frame.anchors.slice(0, 0, 1);
            Tensor frontiers        = frame.execution_frontiers.slice(0, 0, 1);
            Tensor context_starts   = frame.context_frontiers.slice(0, 0, 1);
            Tensor extents          = frame.proposal_extents.slice(0, 0, 1);
            Tensor valid_columns    = frame.target_valid_columns.slice(0, 0, 1);
            Tensor text_rows        = frame.text_kv_table_rows.slice(0, 0, 1);
            Tensor dflash_rows      = frame.dflash_kv_table_rows.slice(0, 0, 1);
            Tensor lanes            = frame.lanes.slice(0, 0, 1);
            Tensor append_positions = frame.append_positions.slice(1, 0, 1);
            Tensor append_counts    = frame.append_counts.slice(0, 0, 1);
            Tensor drafts           = frame.draft_tokens.slice(1, 0, 1);
            Tensor verify_ids       = frame.verify_ids.slice(1, 0, 1);
            Tensor target_positions = frame.proposal_positions.slice(1, 0, 1);
            Tensor target_rope      = frame.target_rope_positions.slice(1, 0, 1);
            Tensor target_tokens    = frame.target_argmax.slice(1, 0, 1);
            Tensor target_logits    = frame.target_logits.slice(2, 0, 1);
            Tensor target_hidden    = frame.target_hidden.slice(2, 0, 1);
            Tensor selected_hidden  = frame.target_continuation_hidden.slice(1, 0, 1);
            Tensor licensed_tokens  = frame.licensed_tokens.slice(1, 0, 1);
            Tensor licensed_counts  = frame.licensed_counts.slice(0, 0, 1);
            Tensor accepted         = frame.accepted_drafts.slice(0, 0, 1);

            if (draft_needs_append) {
                Tensor compact_features = state.execution.work.alloc(
                    DType::BF16, {state.execution.model.geometry.dflash.feature_rows,
                                  frame.append_positions.ne[0], 1});
                ops::prepare_ragged_prefix(dflash_state(state).pending_features, lanes,
                                           context_starts, frontiers, compact_features,
                                           append_positions, append_counts, s);
                append_context_impl<Variant>(
                    state, compact_features, append_positions, append_counts, lanes, dflash_rows,
                    {0, static_cast<std::uint32_t>(frame.append_positions.ne[0])});
            }
            if (draft_shortlist) {
                ops::detail::dflash_shortlist_record_decode(
                    state.execution.model.output_head,
                    dflash_shortlist_base_ids(state.execution.proposal_head, state.execution.model),
                    anchors, nullptr, s);
            }
            Tensor dist_ids;
            Tensor dist_probs;
            Tensor chosen_prob;
            if (suffix_skip_drafter) {
                Tensor ids = frame.proposal_ids.slice(1, 0, 1);
                ops::prepare_masked_block(
                    anchors, frontiers, valid_columns,
                    std::max<std::int32_t>(0, state.execution.model.geometry.dflash.mask_token), ids,
                    target_positions, s);
                if (const SuffixRuntimeSlab* suffix = ensure_suffix_slab(state, false)) {
                    CUDA_CHECK(cudaMemcpyAsync(drafts.data, suffix->h_tokens,
                                               static_cast<std::size_t>(k_eff) * sizeof(std::int32_t),
                                               cudaMemcpyHostToDevice, s));
                }
            } else {
                Tensor conf_tensor(d_conf, DType::FP32, {static_cast<std::int32_t>(k_eff), 1});
                ops::detail::DFlashTreeLaunchArgs tree_args{};
                if (tree_slab != nullptr) {
                    tree_args.verify_ids     = static_cast<std::int32_t*>(tree_slab->verify_ids.data);
                    tree_args.parents        = static_cast<std::int8_t*>(tree_slab->parents.data);
                    tree_args.depths         = static_cast<std::int8_t*>(tree_slab->depths.data);
                    tree_args.ancestor_masks = static_cast<std::uint32_t*>(tree_slab->ancestor_masks.data);
                    tree_args.active         = static_cast<std::int32_t*>(tree_slab->active.data);
                    tree_args.width_out      = static_cast<std::int32_t*>(tree_slab->width_out.data);
                    tree_args.policy_extents = static_cast<std::int32_t*>(tree_slab->policy_extents.data);
                    tree_args.policy_valid_cols =
                        static_cast<std::int32_t*>(tree_slab->policy_valid_cols.data);
                    tree_args.node_cap       = static_cast<const std::int32_t*>(tree_slab->node_cap.data);
                    const bool want_seq            = use_tree_sequoia;
                    tree_args.q_ids                = want_seq ? static_cast<std::int32_t*>(tree_slab->tree_q_ids.data) : nullptr;
                    tree_args.q_probs              = want_seq ? static_cast<float*>(tree_slab->tree_q_probs.data) : nullptr;
                    tree_args.q_top_k              = want_seq ? tree_slab->q_top_k : 0;
                    tree_args.max_nodes            = tree_slab->max_nodes;
                    tree_args.conf_threshold       = dflash_tree_verify_conf_threshold();
                    tree_args.edge_scale           = dflash_tree_edge_scale();
                    tree_args.suffix_branch_tokens =
                        static_cast<const std::int32_t*>(tree_slab->suffix_branch_tokens.data);
                    tree_args.suffix_branch_len    =
                        static_cast<const std::int32_t*>(tree_slab->suffix_branch_len.data);
                    tree_args.force_tree           = false;
                }
                if (!propose_batch_impl<Variant>(state, frame, 1, k_eff, envelopes, &dist_ids,
                                                 &dist_probs, &chosen_prob, &conf_tensor,
                                                 tree_slab != nullptr ? &tree_args : nullptr)) {
                    dist_ids    = Tensor{};
                    dist_probs  = Tensor{};
                    chosen_prob = Tensor{};
                }
                if (eff_suffix && tree_slab == nullptr) {
                    if (const SuffixRuntimeSlab* suffix = ensure_suffix_slab(state, false)) {
                        const std::size_t count = static_cast<std::size_t>(k_eff);
                        CUDA_CHECK(cudaMemcpyAsync(suffix->d_valid, suffix->h_valid,
                                                   count * sizeof(std::uint8_t),
                                                   cudaMemcpyHostToDevice, s));
                        CUDA_CHECK(cudaMemcpyAsync(suffix->d_tokens, suffix->h_tokens,
                                                   count * sizeof(std::int32_t),
                                                   cudaMemcpyHostToDevice, s));
                        ops::detail::dflash_apply_suffix_overrides_launch(
                            static_cast<std::int32_t*>(drafts.data),
                            chosen_prob.data != nullptr ? static_cast<float*>(chosen_prob.data)
                                                      : nullptr,
                            suffix->d_tokens, suffix->d_valid,
                            static_cast<std::int32_t>(drafts.nb[1] / sizeof(std::int32_t)),
                            static_cast<std::int32_t>(k_eff), 1, s);
                    }
                }
            }
            if (tree_slab != nullptr) {
                const Tensor base_rope(target_rope.data, DType::I32, {1});
                ops::speculative_prepare_tree_positions(
                    tree_slab->depths, frontiers, tree_slab->cache_positions,
                    tree_slab->rope_positions, s, &base_rope, &tree_slab->compact_rope_positions,
                    &tree_slab->width_out, &tree_slab->dflash_rope_positions);
                if (tree_slab->qsa_raw_keys.data != nullptr) {
                    ops::speculative_prepare_tree_positions(
                        tree_slab->zero_depths, frontiers, tree_slab->qsa_dummy_pos,
                        tree_slab->qsa_select_positions, s, nullptr, nullptr,
                        &tree_slab->width_out, nullptr);
                }
                const bool mapped_eg =
                    state.mapped_egress_dev != nullptr && !state.execution.stage.features &&
                    dflash_mapped_egress_enabled();
                execute_dflash_verify_and_commit<Variant>(
                    state, anchors, frontiers, tree_slab->policy_valid_cols, text_rows, dflash_rows,
                    lanes, tree_slab->policy_extents, tree_slab->drafts, tree_slab->verify_ids,
                    tree_slab->cache_positions, tree_slab->rope_positions, tree_slab->target_tokens,
                    tree_slab->target_logits, tree_slab->target_hidden, selected_hidden,
                    tree_slab->licensed_tokens, licensed_counts, accepted, Tensor{}, Tensor{},
                    Tensor{}, verify_commit_dev, 1,
                    static_cast<std::uint32_t>(tree_slab->max_nodes - 1), k_eff, graph_target_env,
                    speculative_tier, include_logprobs, tree_slab, &licensed_tokens, k + 1U,
                    mapped_eg ? d_conf : nullptr,
                    mapped_eg ? solo->h_conf_mapped_dev : nullptr,
                    mapped_eg ? static_cast<std::int32_t>(k_eff) : 0,
                    use_tree_sequoia ? 1 : 0);
            } else {
                const bool mapped_eg =
                    state.mapped_egress_dev != nullptr && !state.execution.stage.features &&
                    dflash_mapped_egress_enabled();
                const bool send_conf = mapped_eg && !suffix_skip_drafter;
                ops::speculative_prepare_verify_ids(anchors, drafts, extents, verify_ids, s,
                                                    frame.sampling);
                execute_dflash_verify_and_commit<Variant>(
                    state, anchors, frontiers, valid_columns, text_rows, dflash_rows, lanes,
                    extents, drafts, verify_ids, target_positions, target_rope, target_tokens,
                    target_logits, target_hidden, selected_hidden, licensed_tokens, licensed_counts,
                    accepted, dist_ids, dist_probs, chosen_prob, verify_commit_dev, 1, k_eff, k_eff,
                    graph_target_env, speculative_tier, include_logprobs, nullptr, nullptr, 0U,
                    send_conf ? d_conf : nullptr,
                    send_conf ? solo->h_conf_mapped_dev : nullptr,
                    send_conf ? static_cast<std::int32_t>(k_eff) : 0);
            }
            if (!suffix_skip_drafter &&
                !(state.mapped_egress_dev != nullptr && !state.execution.stage.features &&
                  dflash_mapped_egress_enabled())) {
                CUDA_CHECK(cudaMemcpyAsync(h_conf, d_conf,
                                           static_cast<std::size_t>(k_eff) * sizeof(float),
                                           cudaMemcpyDeviceToHost, s));
            }
            state.execution.work.reset();
        };

        const bool want_timing = solo->route_policy.needs_timing(
            route_band, route_sclass, route_arm, use_tree_verify, solo->db_active);
        const bool can_doorbell =
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
            dflash_doorbell_enabled() && (!solo->db_failed || std::chrono::steady_clock::now() >= solo->db_retry_after) && !suffix_skip_drafter &&
            !eff_suffix && !want_timing && k_eff == k && executable != nullptr &&
            state.mapped_egress_dev != nullptr && !state.execution.stage.features &&
            dflash_mapped_egress_enabled() && dflash_mapped_ingress_enabled() &&
            solo->h_db_cmd != nullptr && solo->h_db_ack != nullptr &&
            solo->h_db_exited != nullptr && solo->d_db_expected_seq != nullptr;
#else
            false;
#endif
        int db_dev_id = 0;
        cudaStreamCaptureStatus db_cap_st = cudaStreamCaptureStatusNone;
        const bool db_stream_idle =
            can_doorbell && cudaGetDevice(&db_dev_id) == cudaSuccess &&
            cudaStreamIsCapturing(stream, &db_cap_st) == cudaSuccess &&
            db_cap_st == cudaStreamCaptureStatusNone;
        const int lora_flag          = ops::lora_active() ? 1 : 0;
        const ProposalHead prop_head = state.execution.proposal_head;
        const std::int32_t lane0     = state.host_ingress.lanes[0];
        const DFlashSoloState::DoorbellKey cur_db_key{
            .dev_id           = db_dev_id,
            .base_exec        = executable,
            .egress_ptr       = state.frame.egress.data,
            .ingress_ptr      = state.frame.ingress.data,
            .host_egress_ptr  = &state.host_egress,
            .host_ingress_ptr = &state.host_ingress,
            .dflash_ptr       = &state.dflash,
            .work_ptr         = &state.execution.work,
            .constraints_ptr  = state.execution.constraints,
            .replay_ptr       = state.execution.replay_records,
            .head_qdata       = state.execution.model.output_head.qdata,
            .lora_active      = lora_flag,
            .prop_head        = prop_head,
            .variant_key      = fused_variant_key,
            .k_eff            = k_eff,
            .k_max            = k,
            .topo             = fused_topo,
            .local_min        = envelopes.local.min_context,
            .local_max        = envelopes.local.max_context,
            .full_min         = envelopes.full.min_context,
            .full_max         = envelopes.full.max_context,
            .target_min       = graph_target_env.min_visible_keys,
            .target_max       = graph_target_env.max_visible_keys,
        };
        const bool db_exited_now =
            solo->h_db_exited != nullptr &&
            __atomic_load_n(solo->h_db_exited, __ATOMIC_ACQUIRE) != 0ULL;
        const bool same_db_running =
            db_stream_idle && solo->db_active && !db_exited_now &&
            solo->db_stream == stream && solo->db_active_exec != nullptr &&
            solo->db_active_key == cur_db_key && solo->db_active_lane == lane0;

        bool warm_fused_hit = false;
        bool doorbell_ran   = false;
        if (same_db_running) {
            const std::uint64_t next_s = ++solo->db_seq;
            std::atomic_thread_fence(std::memory_order_release);
            __atomic_store_n(solo->h_db_cmd, next_s, __ATOMIC_SEQ_CST);
            // Wait for GPU Ack (cmd accepted) or Exited (timeout TOCTOU) so we never consume
            // stale egress if the GPU timed out in the exact window before seeing `next_s`.
            bool acked = false;
            const auto ack_deadline =
                std::chrono::steady_clock::now() + std::chrono::milliseconds(1000);
            while (true) {
                if (__atomic_load_n(solo->h_db_ack, __ATOMIC_ACQUIRE) >= next_s) {
                    acked = true;
                    break;
                }
                if (__atomic_load_n(solo->h_db_exited, __ATOMIC_ACQUIRE) != 0ULL) {
                    acked = (__atomic_load_n(solo->h_db_ack, __ATOMIC_ACQUIRE) >= next_s);
                    break;
                }
                if (std::chrono::steady_clock::now() >= ack_deadline) { break; }
#if defined(__x86_64__)
                _mm_pause();
#else
                std::this_thread::yield();
#endif
            }
            if (acked) {
                if (dflash_doorbell_trace_enabled() && next_s <= 6ULL) {
                    std::fprintf(stderr, "dflash-doorbell: RING seq=%llu\n",
                                 static_cast<unsigned long long>(next_s));
                }
                warm_fused_hit = true;
                doorbell_ran   = true;
            } else {
                dflash_solo_disarm_doorbell(solo, stream, "ack_missed");
            }
        }
        if (!doorbell_ran) {
            if (solo->db_active) {
                const char* why = db_exited_now ? "exited_now"
                                  : (!can_doorbell ? (want_timing ? "want_timing" : "cannot_db")
                                                   : (solo->db_active_key.variant_key != fused_variant_key ? "vkey"
                                                      : (solo->db_active_key.k_eff != k_eff ? "k_eff"
                                                         : (solo->db_active_key.topo != fused_topo ? "topo"
                                                            : (solo->db_active_lane != lane0 ? "lane"
                                                               : "env_or_ptr")))));
                dflash_solo_disarm_doorbell(solo, stream, why);
            }
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
            if (db_stream_idle) {
                const auto launch_cached_doorbell = [&](DFlashSoloState::DoorbellCacheEntry& ent,
                                                        bool was_warm) {
                    static const std::uint64_t init_expected = 2ULL;
                    CUDA_CHECK(cudaMemcpyAsync(solo->d_db_expected_seq, &init_expected,
                                               sizeof(std::uint64_t), cudaMemcpyHostToDevice,
                                               stream));
                    __atomic_store_n(solo->h_db_ack, 1ULL, __ATOMIC_SEQ_CST);
                    __atomic_store_n(solo->h_db_exited, 0ULL, __ATOMIC_SEQ_CST);
                    solo->db_seq = 1ULL;
                    std::atomic_thread_fence(std::memory_order_release);
                    __atomic_store_n(solo->h_db_cmd, 1ULL, __ATOMIC_SEQ_CST);
                    CUDA_CHECK(cudaGraphLaunch(ent.exec, stream));
                    ent.last_use         = ++solo->db_cache_use_seq;
                    solo->db_active      = true;
                    solo->db_stream      = stream;
                    solo->db_active_exec = ent.exec;
                    solo->db_active_key  = ent.key;
                    solo->db_active_lane = lane0;
                    dflash_active_doorbell_count().fetch_add(1, std::memory_order_release);
                    warm_fused_hit = was_warm;
                    doorbell_ran   = true;
                    if (dflash_doorbell_trace_enabled()) {
                        static int n_launch = 0;
                        if (n_launch < 16) {
                            ++n_launch;
                            const double ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now().time_since_epoch()).count();
                            std::fprintf(stderr, "dflash-doorbell: %s t=%.1fms seq=1 M=%d cache=%zu\n",
                                         was_warm ? "RELAUNCH" : "CAPTURE+LAUNCH", ms,
                                         tree_slab != nullptr ? tree_slab->max_nodes : width_eff,
                                         solo->db_cache.size());
                        }
                    }
                    if (!solo->db_logged) {
                        solo->db_logged = true;
                        std::fprintf(stderr,
                                     "dflash-doorbell: While graph active (M=%d, vkey=0x%x)\n",
                                     tree_slab != nullptr ? tree_slab->max_nodes : width_eff,
                                     fused_variant_key);
                    }
                };

                // Fast path: reuse an already-instantiated While graph (zero re-capture after
                // KV page-boundary disarm, SoloRoutePolicy probe, or across requests!).
                DFlashSoloState::DoorbellCacheEntry* cached_hit = nullptr;
                for (auto& ent : solo->db_cache) {
                    if (ent.exec != nullptr && ent.key == cur_db_key) {
                        cached_hit = &ent;
                        break;
                    }
                }
                if (cached_hit != nullptr) {
                    launch_cached_doorbell(*cached_hit, /*was_warm=*/true);
                } else {
                    constexpr std::size_t kDoorbellMinFreeBytes = 192ULL * 1024ULL * 1024ULL;
                    if (solo->db_cache.size() >= DFlashSoloState::kMaxDoorbellCacheEntries) {
                        auto victim = solo->db_cache.begin();
                        for (auto it = solo->db_cache.begin(); it != solo->db_cache.end(); ++it) {
                            if (it->last_use < victim->last_use) { victim = it; }
                        }
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        if (victim->exec != nullptr) { (void)cudaGraphExecDestroy(victim->exec); }
                        solo->db_cache.erase(victim);
                    }
                    if (dflash_available_device_bytes(db_dev_id) >= kDoorbellMinFreeBytes) {
                        cudaGraph_t db_top    = nullptr;
                        cudaGraphExec_t db_ex = nullptr;
                        cudaError_t db_err    = cudaSuccess;
                        const auto fail_db = [&](const char* stage_name, cudaError_t err) {
                            if (err != cudaSuccess) {
                                std::fprintf(stderr, "dflash-doorbell: %s failed: %s (%s); falling back\n",
                                             stage_name, cudaGetErrorName(err), cudaGetErrorString(err));
                            }
                            (void)cudaGetLastError();
                            cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
                            if (cudaStreamIsCapturing(stream, &cs) == cudaSuccess &&
                                cs != cudaStreamCaptureStatusNone) {
                                cudaGraph_t tmp = nullptr;
                                (void)cudaStreamEndCapture(stream, &tmp);
                                if (tmp != nullptr) { (void)cudaGraphDestroy(tmp); }
                            }
                            if (db_ex != nullptr) { (void)cudaGraphExecDestroy(db_ex); }
                            if (db_top != nullptr) { (void)cudaGraphDestroy(db_top); }
                            const bool fatal_err = (err == cudaErrorNotSupported || err == cudaErrorInvalidDeviceFunction);
                            ++solo->db_fail_count;
                            if (fatal_err) {
                                solo->db_failed = true;
                                solo->db_retry_after = std::chrono::steady_clock::time_point::max();
                                std::fprintf(stderr, "dflash-doorbell: %s unsupported (%s); permanently disabled\n",
                                             stage_name, cudaGetErrorName(err));
                            } else {
                                const int shift = std::min<int>(static_cast<int>(solo->db_fail_count), 6);
                                solo->db_failed = true;
                                solo->db_retry_after = std::chrono::steady_clock::now() + std::chrono::seconds(1 << shift);
                                std::fprintf(stderr, "dflash-doorbell: %s failed (#%u, avail=%.1f MiB); retrying in %ds\n",
                                             stage_name, solo->db_fail_count,
                                             static_cast<double>(dflash_available_device_bytes(db_dev_id)) / (1024.0 * 1024.0),
                                             1 << shift);
                            }
                        };
                        if ((db_err = cudaGraphCreate(&db_top, 0)) != cudaSuccess) {
                            fail_db("cudaGraphCreate", db_err);
                        } else {
                            cudaGraphConditionalHandle db_h{};
                            if ((db_err = cudaGraphConditionalHandleCreate(
                                     &db_h, db_top, 1U, cudaGraphCondAssignDefault)) != cudaSuccess) {
                                fail_db("cudaGraphConditionalHandleCreate", db_err);
                            } else {
                                cudaGraphNodeParams np{};
                                np.type               = cudaGraphNodeTypeConditional;
                                np.conditional.handle = db_h;
                                np.conditional.type   = cudaGraphCondTypeWhile;
                                np.conditional.size   = 1;
                                cudaGraphNode_t wnode = nullptr;
                                if ((db_err = cudaGraphAddNode(&wnode, db_top, nullptr, nullptr, 0, &np)) !=
                                    cudaSuccess) {
                                    fail_db("cudaGraphAddNode(While)", db_err);
                                } else {
                                    cudaGraph_t body_g = np.conditional.phGraph_out[0];
                                    const std::int32_t restore_w = static_cast<std::int32_t>(k) + 1;
                                    const bool need_w = width_eff > 0 && state.frame.verify_ids.ne[0] != width_eff;
                                    if (need_w) { state.frame.set_width(static_cast<std::uint32_t>(width_eff)); }
                                    bool cap_ok = false;
                                    if ((db_err = cudaStreamBeginCaptureToGraph(
                                             stream, body_g, nullptr, nullptr, 0,
                                             cudaStreamCaptureModeThreadLocal)) != cudaSuccess) {
                                        if (need_w) { state.frame.set_width(static_cast<std::uint32_t>(restore_w)); }
                                        fail_db("cudaStreamBeginCaptureToGraph", db_err);
                                    } else {
                                        try {
                                            state.execution.work.reset();
                                            fused_body();
                                            ops::detail::dflash_doorbell_set_cond_launch(
                                                solo->h_db_cmd_dev, solo->h_db_ack_dev,
                                                solo->h_db_exited_dev, solo->d_db_expected_seq,
                                                static_cast<unsigned long long>(db_h), stream);
                                            state.execution.work.reset();
                                            cap_ok = true;
                                        } catch (const std::exception& ex) {
                                            std::fprintf(stderr, "dflash-doorbell: capture threw: %s\n", ex.what());
                                            cap_ok = false;
                                        }
                                        if (need_w) { state.frame.set_width(static_cast<std::uint32_t>(restore_w)); }
                                        cudaGraph_t out_g = nullptr;
                                        const cudaError_t end_err = cudaStreamEndCapture(stream, &out_g);
                                        if (!cap_ok || end_err != cudaSuccess) {
                                            fail_db("cudaStreamEndCapture", end_err);
                                        } else if ((db_err = cudaGraphInstantiate(&db_ex, db_top, 0)) !=
                                                   cudaSuccess) {
                                            fail_db("cudaGraphInstantiate", db_err);
                                        } else {
                                            (void)cudaGraphDestroy(db_top);
                                            db_top = nullptr;
                                            (void)cudaGraphUpload(db_ex, stream);
                                            solo->db_cache.push_back(DFlashSoloState::DoorbellCacheEntry{
                                                .key      = cur_db_key,
                                                .exec     = db_ex,
                                                .last_use = 0,
                                            });
                                            launch_cached_doorbell(solo->db_cache.back(), /*was_warm=*/false);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
#endif
            if (!doorbell_ran) {
                if (want_timing) { CUDA_CHECK(cudaEventRecord(solo->ev_round_start, stream)); }
                warm_fused_hit = launch_or_update_solo_graph(
                    state, executable, DFlashSoloStage::FusedBlock, fused_variant_key, k_eff, k,
                    fused_topo, envelopes, graph_target_env, width_eff, fused_body);
                if (want_timing) { CUDA_CHECK(cudaEventRecord(solo->ev_round_end, stream)); }
            }
        }

        solo->has_pending_obs       = !suffix_skip_drafter;
        solo->prev_route_valid      = !suffix_skip_drafter;
        solo->prev_route_band       = route_band;
        solo->prev_route_sclass     = route_sclass;
        solo->prev_route_arm        = route_arm;
        solo->prev_was_fused        = false;
        solo->prev_was_fused_block  = true;
        solo->prev_was_tree         = use_tree_verify;
        solo->prev_was_cond         = false;
        solo->prev_timing_valid     = !doorbell_ran && want_timing && warm_fused_hit && !suffix_skip_drafter;
        solo->prev_lane             = state.host_ingress.lanes[0];
        solo->prev_frontier         = state.host_ingress.execution_frontiers[0];
        solo->prev_k                = k;
        solo->prev_eff_k            = static_cast<int>(k_eff);
        solo->prev_t                = static_cast<int>(k_eff) + 1;
        solo->last_round_valid      = true;
        solo->last_round_frontier   = state.host_ingress.execution_frontiers[0];
        solo->last_round_eff_extent =
            use_tree_verify
                ? static_cast<std::uint32_t>(std::max<std::int32_t>(1, tree_slab->max_nodes - 1))
                : static_cast<std::uint32_t>(eff_extent);
        return true;
    }

    // Legacy 2-graph / SoloCond fallback when LUMENFOLD_DFLASH_FUSEDBLOCK=0:
    if (solo->full_accept_streak >= 2 &&
        state.host_ingress.proposal_extents[0] >= static_cast<std::int32_t>(k) - 1) {
        solo->has_pending_obs       = true;
        solo->prev_was_fused        = true;
        solo->prev_was_fused_block  = false;
        solo->prev_was_cond         = false;
        solo->prev_timing_valid     = false;
        solo->last_round_valid      = true;
        solo->last_round_frontier   = state.host_ingress.execution_frontiers[0];
        solo->last_round_eff_extent = static_cast<std::uint32_t>(
            std::max<std::int32_t>(0, state.host_ingress.proposal_extents[0]));
        solo->prev_lane             = state.host_ingress.lanes[0];
        solo->prev_frontier         = state.host_ingress.execution_frontiers[0];
        solo->prev_k                = k;
        solo->prev_t                = static_cast<int>(k) + 1;
        return false;
    }

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    if (dflash_solo_cond_enabled() && (!solo->cond_disabled || std::chrono::steady_clock::now() >= solo->cond_retry_after) && executable != nullptr && k >= 2U &&
        state.host_ingress.proposal_extents[0] >= 1) {
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
            cap_status == cudaStreamCaptureStatusNone) {
            std::array<std::uint32_t, ops::detail::kDFlashSoloCondMaxArms> arms{};
            const int num_arms = build_solo_cond_arms(k, arms);
            const std::int32_t orig_ext =
                std::clamp<std::int32_t>(state.host_ingress.proposal_extents[0], 1,
                                         static_cast<std::int32_t>(k));
            const int verify_base_key = speculative_tier | (include_logprobs ? 8 : 0);

            int dev_id = 0;
            CUDA_CHECK(cudaGetDevice(&dev_id));
            const void* egress_ptr       = state.frame.egress.data;
            const void* ingress_ptr      = state.frame.ingress.data;
            const void* host_egress_ptr  = &state.host_egress;
            const void* host_ingress_ptr = &state.host_ingress;
            const void* dflash_ptr       = &state.dflash;
            const void* work_ptr         = &state.execution.work;
            const void* constraints_ptr  = state.execution.constraints;
            const void* replay_ptr       = state.execution.replay_records;
            const void* head_qdata       = state.execution.model.output_head.qdata;
            const int lora_flag          = ops::lora_active() ? 1 : 0;
            const ProposalHead prop_head = state.execution.proposal_head;

            const auto same_cond_id = [&](const auto& c) noexcept {
                return c.device_id == dev_id && c.base_exec == executable &&
                       c.egress_ptr == egress_ptr && c.ingress_ptr == ingress_ptr &&
                       c.host_egress_ptr == host_egress_ptr &&
                       c.host_ingress_ptr == host_ingress_ptr && c.dflash_ptr == dflash_ptr &&
                       c.work_ptr == work_ptr && c.constraints_ptr == constraints_ptr &&
                       c.replay_ptr == replay_ptr && c.head_qdata == head_qdata &&
                       c.lora_active == lora_flag && c.proposal_head == prop_head &&
                       c.draft_variant_key == draft_variant_key &&
                       c.verify_variant_key == verify_base_key && c.k == k &&
                       c.draft_topo == draft_topo;
            };

            const auto prepare_host_policy = [&](const DFlashSoloCondGraphEntry& entry) {
                ops::detail::DFlashSoloPolicyParams& hp = *solo->h_policy;
                hp                                       = ops::detail::DFlashSoloPolicyParams{};
                hp.orig_extent                           = orig_ext;
                hp.k_max                                 = static_cast<std::int32_t>(k);
                hp.num_arms                              = entry.num_arms;
                hp.force_arm                             = -1;
                for (int a = 0; a < entry.num_arms; ++a) {
                    const std::int32_t ak = static_cast<std::int32_t>(entry.arm_k[a]);
                    const int t_a         = std::clamp(ak + 1, 2, 16);
                    hp.arm_k[a]           = ak;
                    hp.arm_cost_ms[a]     = static_cast<float>(solo->policy.cost_ms(t_a));
                    hp.cond_handles[a]    = entry.cond_handles[a];
                    if (hp.force_arm < 0 && ak <= orig_ext && solo->policy.probes_for(t_a) == 0 &&
                        entry.num_arms > 1 && a != entry.num_arms - 1) {
                        hp.force_arm = a;
                    }
                }
                for (int b = 0; b < ops::detail::kDFlashSoloPolicyBins; ++b) {
                    hp.c_ok[b] = solo->gpu_c_ok[static_cast<std::size_t>(b)];
                    hp.c_n[b]  = solo->gpu_c_n[static_cast<std::size_t>(b)];
                }
            };

            auto& creg                     = dflash_solo_cond_graph_registry();
            const std::uint64_t cur_epoch  = creg.epoch.load(std::memory_order_acquire);
            auto& cond_tls                 = dflash_tls_solo_cond_cache();
            std::shared_ptr<DFlashSoloCondGraphEntry> hit;
            if (cond_tls.item != nullptr && cond_tls.epoch == cur_epoch && same_cond_id(cond_tls) &&
                cond_tls.local_min == envelopes.local.min_context &&
                cond_tls.local_max == envelopes.local.max_context &&
                cond_tls.full_min == envelopes.full.min_context &&
                cond_tls.full_max == envelopes.full.max_context &&
                cond_tls.target_min == target_envelope.min_visible_keys &&
                cond_tls.target_max == target_envelope.max_visible_keys &&
                cond_tls.item->exec != nullptr) {
                hit = cond_tls.item;
            }
            if (!hit) {
                std::lock_guard<std::mutex> lock(creg.mu);
                for (const auto& entry : creg.entries) {
                    if (!entry || !same_cond_id(*entry) || entry->exec == nullptr) { continue; }
                    if (entry->local_min == envelopes.local.min_context &&
                        entry->local_max == envelopes.local.max_context &&
                        entry->full_min == envelopes.full.min_context &&
                        entry->full_max == envelopes.full.max_context &&
                        entry->target_min == target_envelope.min_visible_keys &&
                        entry->target_max == target_envelope.max_visible_keys) {
                        entry->last_use = ++creg.use_seq;
                        hit             = entry;
                        break;
                    }
                }
            }

            if (hit) {
                cond_tls = {cur_epoch, dev_id, executable, egress_ptr, ingress_ptr, host_egress_ptr,
                            host_ingress_ptr, dflash_ptr, work_ptr, constraints_ptr, replay_ptr,
                            head_qdata, lora_flag, prop_head, draft_variant_key, verify_base_key,
                            k, draft_topo, envelopes.local.min_context, envelopes.local.max_context,
                            envelopes.full.min_context, envelopes.full.max_context,
                            target_envelope.min_visible_keys, target_envelope.max_visible_keys,
                            hit};
                prepare_host_policy(*hit);
                std::atomic_thread_fence(std::memory_order_release);
                CUDA_CHECK(cudaEventRecord(solo->ev_round_start, stream));
                CUDA_CHECK(cudaGraphLaunch(hit->exec, stream));
                CUDA_CHECK(cudaEventRecord(solo->ev_round_end, stream));
                    solo->has_pending_obs       = true;
                    solo->prev_was_fused        = false;
                    solo->prev_was_fused_block  = false;
                    solo->prev_was_cond         = true;
                    solo->last_round_valid      = true;
                    solo->last_round_frontier   = state.host_ingress.execution_frontiers[0];
                    solo->last_round_eff_extent = static_cast<std::uint32_t>(orig_ext);
                    solo->prev_timing_valid     = true;
                    solo->prev_lane             = state.host_ingress.lanes[0];
                solo->prev_frontier     = state.host_ingress.execution_frontiers[0];
                solo->prev_k            = k;
                solo->prev_t            = static_cast<int>(k) + 1;
                return true;
            }

            constexpr std::size_t kCondSoftFloorBytes = 192ULL * 1024ULL * 1024ULL;
            if (dflash_available_device_bytes(dev_id) >= kCondSoftFloorBytes) {
                ops::detail::bf16_cublaslt_prewarm();
                ops::detail::fp8_cublaslt_prewarm();
                ops::detail::nvfp4_cublaslt_prewarm();

                auto built              = std::make_shared<DFlashSoloCondGraphEntry>();
                built->device_id        = dev_id;
                built->base_exec        = executable;
                built->egress_ptr       = egress_ptr;
                built->ingress_ptr      = ingress_ptr;
                built->host_egress_ptr  = host_egress_ptr;
                built->host_ingress_ptr = host_ingress_ptr;
                built->dflash_ptr       = dflash_ptr;
                built->work_ptr         = work_ptr;
                built->constraints_ptr  = constraints_ptr;
                built->replay_ptr       = replay_ptr;
                built->head_qdata       = head_qdata;
                built->lora_active      = lora_flag;
                built->proposal_head    = prop_head;
                built->draft_variant_key  = draft_variant_key;
                built->verify_variant_key = verify_base_key;
                built->k                = k;
                built->draft_topo       = draft_topo;
                built->local_min        = envelopes.local.min_context;
                built->local_max        = envelopes.local.max_context;
                built->full_min         = envelopes.full.min_context;
                built->full_max         = envelopes.full.max_context;
                built->target_min       = target_envelope.min_visible_keys;
                built->target_max       = target_envelope.max_visible_keys;
                built->num_arms         = num_arms;
                built->arm_k            = arms;

                cudaGraph_t top = nullptr;
                std::array<cudaGraphConditionalHandle, ops::detail::kDFlashSoloCondMaxArms> h{};
                bool ok = (cudaGraphCreate(&top, 0) == cudaSuccess);
                for (int a = 0; ok && a < num_arms; ++a) {
                    ok = (cudaGraphConditionalHandleCreate(
                              &h[a], top, 0U, cudaGraphCondAssignDefault) == cudaSuccess);
                    if (ok) { built->cond_handles[a] = static_cast<unsigned long long>(h[a]); }
                }

                const auto abort_capture_if_active = [&]() noexcept {
                    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
                    if (cudaStreamIsCapturing(stream, &st) == cudaSuccess &&
                        st != cudaStreamCaptureStatusNone) {
                        cudaGraph_t orphan = nullptr;
                        (void)cudaStreamEndCapture(stream, &orphan);
                        if (orphan != nullptr) { (void)cudaGraphDestroy(orphan); }
                    }
                    (void)cudaGetLastError();
                };

                cudaGraphNode_t prev = nullptr;
                if (ok) {
                    ok = (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) ==
                          cudaSuccess);
                    if (ok) {
                        try {
                            family::DFlashDecodeState& frame = state.frame;
                            state.execution.work.reset();
                            upload_dflash_ingress(frame, state.host_ingress,
                                                  state.mapped_ingress_dev, 1,
                                                  static_cast<std::int32_t>(k) + 1, stream);
                            if (solo->h_policy_dev != nullptr && dflash_mapped_ingress_enabled()) {
                                ops::detail::dflash_copy_bytes_mapped_launch(
                                    solo->d_policy, solo->h_policy_dev,
                                    sizeof(ops::detail::DFlashSoloPolicyParams), stream);
                            } else {
                                CUDA_CHECK(cudaMemcpyAsync(
                                    solo->d_policy, solo->h_policy,
                                    sizeof(ops::detail::DFlashSoloPolicyParams),
                                    cudaMemcpyHostToDevice, stream));
                            }
                            Tensor anchors          = frame.anchors.slice(0, 0, 1);
                            Tensor frontiers        = frame.execution_frontiers.slice(0, 0, 1);
                            Tensor context_starts   = frame.context_frontiers.slice(0, 0, 1);
                            Tensor dflash_rows      = frame.dflash_kv_table_rows.slice(0, 0, 1);
                            Tensor lanes            = frame.lanes.slice(0, 0, 1);
                            Tensor append_positions = frame.append_positions.slice(1, 0, 1);
                            Tensor append_counts    = frame.append_counts.slice(0, 0, 1);
                            Tensor drafts           = frame.draft_tokens.slice(1, 0, 1);
                            if (draft_needs_append) {
                                Tensor compact_features = state.execution.work.alloc(
                                    DType::BF16,
                                    {state.execution.model.geometry.dflash.feature_rows,
                                     frame.append_positions.ne[0], 1});
                                ops::prepare_ragged_prefix(
                                    dflash_state(state).pending_features, lanes, context_starts,
                                    frontiers, compact_features, append_positions, append_counts,
                                    stream);
                                append_context_impl<Variant>(
                                    state, compact_features, append_positions, append_counts, lanes,
                                    dflash_rows,
                                    {0, static_cast<std::uint32_t>(frame.append_positions.ne[0])});
                            }
                            if (draft_shortlist) {
                                ops::detail::dflash_shortlist_record_decode(
                                    state.execution.model.output_head,
                                    dflash_shortlist_base_ids(state.execution.proposal_head,
                                                              state.execution.model),
                                    anchors, nullptr, stream);
                            }
                            Tensor conf_tensor(solo->d_conf, DType::FP32,
                                               {static_cast<std::int32_t>(k), 1});
                            Tensor dist_ids;
                            Tensor dist_probs;
                            Tensor chosen_prob;
                            (void)propose_batch_impl<Variant>(state, frame, 1, k, envelopes,
                                                              &dist_ids, &dist_probs, &chosen_prob,
                                                              &conf_tensor);
                            if (allow_suffix_override) {
                                if (const SuffixRuntimeSlab* suffix =
                                        ensure_suffix_slab(state, false)) {
                                    const std::size_t count = static_cast<std::size_t>(k);
                                    CUDA_CHECK(cudaMemcpyAsync(suffix->d_valid, suffix->h_valid,
                                                               count * sizeof(std::uint8_t),
                                                               cudaMemcpyHostToDevice, stream));
                                    CUDA_CHECK(cudaMemcpyAsync(suffix->d_tokens, suffix->h_tokens,
                                                               count * sizeof(std::int32_t),
                                                               cudaMemcpyHostToDevice, stream));
                                    ops::detail::dflash_apply_suffix_overrides_launch(
                                        static_cast<std::int32_t*>(drafts.data),
                                        chosen_prob.data != nullptr
                                            ? static_cast<float*>(chosen_prob.data)
                                            : nullptr,
                                        suffix->d_tokens, suffix->d_valid,
                                        static_cast<std::int32_t>(drafts.nb[1] /
                                                                  sizeof(std::int32_t)),
                                        static_cast<std::int32_t>(k), 1, stream);
                                }
                            }
                            ops::detail::dflash_solo_policy_select_launch(
                                solo->d_policy, solo->d_conf,
                                static_cast<std::int32_t*>(frame.proposal_extents.data),
                                static_cast<std::int32_t*>(frame.target_valid_columns.data),
                                solo->d_chosen_t, stream);
                            if (solo->h_conf_mapped_dev != nullptr &&
                                solo->h_chosen_t_mapped_dev != nullptr &&
                                dflash_mapped_egress_enabled()) {
                                ops::detail::dflash_store_mapped_bytes_launch(
                                    solo->h_conf_mapped_dev, solo->d_conf,
                                    static_cast<std::size_t>(k) * sizeof(float), stream);
                                ops::detail::dflash_store_mapped_bytes_launch(
                                    solo->h_chosen_t_mapped_dev, solo->d_chosen_t,
                                    sizeof(std::int32_t), stream);
                            } else {
                                CUDA_CHECK(cudaMemcpyAsync(
                                    solo->h_conf, solo->d_conf,
                                    static_cast<std::size_t>(k) * sizeof(float),
                                    cudaMemcpyDeviceToHost, stream));
                                CUDA_CHECK(cudaMemcpyAsync(solo->h_chosen_t, solo->d_chosen_t,
                                                           sizeof(std::int32_t),
                                                           cudaMemcpyDeviceToHost, stream));
                            }
                            state.execution.work.reset();
                        } catch (...) {
                            abort_capture_if_active();
                            ok = false;
                        }
                        if (ok) {
                            cudaGraph_t draft_g = nullptr;
                            const bool ended = (cudaStreamEndCapture(stream, &draft_g) == cudaSuccess);
                            ok = ended && draft_g != nullptr &&
                                 (cudaGraphAddChildGraphNode(&prev, top, nullptr, 0, draft_g) ==
                                  cudaSuccess);
                            if (draft_g != nullptr) { (void)cudaGraphDestroy(draft_g); }
                        }
                    }
                }

                for (int a = 0; ok && a < num_arms; ++a) {
                    cudaGraphNodeParams np{};
                    np.type               = cudaGraphNodeTypeConditional;
                    np.conditional.handle = h[a];
                    np.conditional.type   = cudaGraphCondTypeIf;
                    np.conditional.size   = 1;
                    cudaGraphNode_t cond_node = nullptr;
                    ok = (cudaGraphAddNode(&cond_node, top, &prev, nullptr, 1, &np) == cudaSuccess);
                    if (!ok) { break; }
                    cudaGraph_t body = np.conditional.phGraph_out[0];
                    ok               = (cudaStreamBeginCaptureToGraph(
                              stream, body, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal) ==
                          cudaSuccess);
                    if (!ok) { break; }
                    const std::uint32_t arm_k     = arms[static_cast<std::size_t>(a)];
                    const std::int32_t arm_width  = static_cast<std::int32_t>(arm_k) + 1;
                    const bool restore_width      = (state.frame.verify_ids.ne[0] != arm_width);
                    try {
                        if (restore_width) { state.frame.set_width(static_cast<std::uint32_t>(arm_width)); }
                        state.execution.work.reset();
                        family::DFlashDecodeState& frame = state.frame;
                        Tensor anchors          = frame.anchors.slice(0, 0, 1);
                        Tensor frontiers        = frame.execution_frontiers.slice(0, 0, 1);
                        Tensor extents          = frame.proposal_extents.slice(0, 0, 1);
                        Tensor valid_columns    = frame.target_valid_columns.slice(0, 0, 1);
                        Tensor text_rows        = frame.text_kv_table_rows.slice(0, 0, 1);
                        Tensor dflash_rows      = frame.dflash_kv_table_rows.slice(0, 0, 1);
                        Tensor lanes            = frame.lanes.slice(0, 0, 1);
                        Tensor drafts           = frame.draft_tokens.slice(1, 0, 1);
                        Tensor verify_ids       = frame.verify_ids.slice(1, 0, 1);
                        Tensor target_positions = frame.proposal_positions.slice(1, 0, 1);
                        Tensor target_rope      = frame.target_rope_positions.slice(1, 0, 1);
                        Tensor target_tokens    = frame.target_argmax.slice(1, 0, 1);
                        Tensor target_logits    = frame.target_logits.slice(2, 0, 1);
                        Tensor target_hidden    = frame.target_hidden.slice(2, 0, 1);
                        Tensor selected_hidden  = frame.target_continuation_hidden.slice(1, 0, 1);
                        Tensor licensed_tokens  = frame.licensed_tokens.slice(1, 0, 1);
                        Tensor licensed_counts  = frame.licensed_counts.slice(0, 0, 1);
                        Tensor accepted         = frame.accepted_drafts.slice(0, 0, 1);

                        ops::speculative_prepare_verify_ids(anchors, drafts, extents, verify_ids,
                                                            stream, frame.sampling);
                        Tensor draft_dist_ids;
                        Tensor draft_dist_probs;
                        Tensor draft_chosen_prob;
                        if (dflash_sampled_drafts_enabled() && frame.sampling != nullptr &&
                            state.execution.model.geometry.dflash.has_selector() &&
                            dflash_selector_enabled()) {
                            DraftDistViews dist = acquire_draft_dist_views(
                                &state.dflash,
                                state.execution.model.geometry.dflash.selector_top_k,
                                static_cast<std::int32_t>(arm_k), 1, static_cast<std::int32_t>(k),
                                1, false);
                            if (dist.valid()) {
                                draft_dist_ids    = dist.ids;
                                draft_dist_probs  = dist.probs;
                                draft_chosen_prob = dist.chosen;
                            }
                        }
                        execute_dflash_verify_and_commit<Variant>(
                            state, anchors, frontiers, valid_columns, text_rows, dflash_rows, lanes,
                            extents, drafts, verify_ids, target_positions, target_rope,
                            target_tokens, target_logits, target_hidden, selected_hidden,
                            licensed_tokens, licensed_counts, accepted, draft_dist_ids,
                            draft_dist_probs, draft_chosen_prob, draft_commit_dev, 1, arm_k, k,
                            target_envelope, speculative_tier, include_logprobs);
                        state.execution.work.reset();
                    } catch (...) {
                        if (restore_width) { state.frame.set_width(k + 1U); }
                        abort_capture_if_active();
                        ok = false;
                    }
                    if (ok) {
                        cudaGraph_t cap_body = nullptr;
                        ok                   = (cudaStreamEndCapture(stream, &cap_body) == cudaSuccess);
                        if (restore_width) { state.frame.set_width(k + 1U); }
                        prev = cond_node;
                    }
                }

                if (ok) { ok = (cudaGraphInstantiate(&built->exec, top, 0) == cudaSuccess); }
                if (top != nullptr) { (void)cudaGraphDestroy(top); top = nullptr; }
                if (ok) {
                    (void)cudaGraphUpload(built->exec, stream);
                    prepare_host_policy(*built);
                    std::lock_guard<std::mutex> lock(creg.mu);
                    built->last_use = ++creg.use_seq;
                    creg.entries.push_back(built);
                    const std::uint64_t f_epoch = creg.epoch.load(std::memory_order_acquire);
                    cond_tls = {f_epoch, dev_id, executable, egress_ptr, ingress_ptr,
                                host_egress_ptr, host_ingress_ptr, dflash_ptr, work_ptr,
                                constraints_ptr, replay_ptr, head_qdata, lora_flag, prop_head,
                                draft_variant_key, verify_base_key, k, draft_topo,
                                envelopes.local.min_context, envelopes.local.max_context,
                                envelopes.full.min_context, envelopes.full.max_context,
                                target_envelope.min_visible_keys, target_envelope.max_visible_keys,
                                built};
                    CUDA_CHECK(cudaEventRecord(solo->ev_round_start, stream));
                    CUDA_CHECK(cudaGraphLaunch(built->exec, stream));
                    CUDA_CHECK(cudaEventRecord(solo->ev_round_end, stream));
                    solo->has_pending_obs       = true;
                    solo->prev_was_fused        = false;
                    solo->prev_was_fused_block  = false;
                    solo->prev_was_cond         = true;
                    solo->last_round_valid      = true;
                    solo->last_round_frontier   = state.host_ingress.execution_frontiers[0];
                    solo->last_round_eff_extent = static_cast<std::uint32_t>(orig_ext);
                    solo->prev_timing_valid     = false;
                    solo->prev_lane             = state.host_ingress.lanes[0];
                    solo->prev_frontier     = state.host_ingress.execution_frontiers[0];
                    solo->prev_k            = k;
                    solo->prev_t            = static_cast<int>(k) + 1;
                    return true;
                }
                const cudaError_t last_err = cudaPeekAtLastError();
                if (built->exec != nullptr) {
                    destroy_solo_cond_exec(dev_id, built->exec);
                }
                abort_capture_if_active();
                const bool fatal_err = (last_err == cudaErrorNotSupported || last_err == cudaErrorInvalidDeviceFunction);
                ++solo->cond_fail_count;
                solo->cond_disabled = true;
                if (fatal_err) {
                    solo->cond_retry_after = std::chrono::steady_clock::time_point::max();
                    std::fprintf(stderr, "dflash: SoloCond unsupported (%s: %s); permanently disabled\n",
                                 cudaGetErrorName(last_err), cudaGetErrorString(last_err));
                } else {
                    const int shift = std::min<int>(static_cast<int>(solo->cond_fail_count), 6);
                    solo->cond_retry_after = std::chrono::steady_clock::now() + std::chrono::seconds(1 << shift);
                    std::fprintf(stderr, "dflash: SoloCond capture failed (#%u, err=%s: %s, avail=%.1f MiB); retrying in %ds\n",
                                 solo->cond_fail_count, cudaGetErrorName(last_err), cudaGetErrorString(last_err),
                                 static_cast<double>(dflash_available_device_bytes(dev_id)) / (1024.0 * 1024.0),
                                 1 << shift);
                }
                state.execution.work.reset();
            }
        }
    }
#endif

    auto draft_body = [&state, k, envelopes, draft_needs_append, draft_shortlist, allow_suffix_override,
                       d_conf = solo->d_conf, h_conf = solo->h_conf] {
        family::DFlashDecodeState& frame = state.frame;
        const auto s                     = state.execution.device.stream;
        state.execution.work.reset();
        upload_dflash_ingress(frame, state.host_ingress, state.mapped_ingress_dev, 1,
                              static_cast<std::int32_t>(k) + 1, s);
        Tensor anchors          = frame.anchors.slice(0, 0, 1);
        Tensor frontiers        = frame.execution_frontiers.slice(0, 0, 1);
        Tensor context_starts   = frame.context_frontiers.slice(0, 0, 1);
        Tensor dflash_rows      = frame.dflash_kv_table_rows.slice(0, 0, 1);
        Tensor lanes            = frame.lanes.slice(0, 0, 1);
        Tensor append_positions = frame.append_positions.slice(1, 0, 1);
        Tensor append_counts    = frame.append_counts.slice(0, 0, 1);
        Tensor drafts           = frame.draft_tokens.slice(1, 0, 1);
        if (draft_needs_append) {
            Tensor compact_features = state.execution.work.alloc(
                DType::BF16, {state.execution.model.geometry.dflash.feature_rows,
                              frame.append_positions.ne[0], 1});
            ops::prepare_ragged_prefix(dflash_state(state).pending_features, lanes, context_starts,
                                       frontiers, compact_features, append_positions, append_counts,
                                       s);
            append_context_impl<Variant>(state, compact_features, append_positions, append_counts,
                                         lanes, dflash_rows,
                                         {0, static_cast<std::uint32_t>(frame.append_positions.ne[0])});
        }
        if (draft_shortlist) {
            ops::detail::dflash_shortlist_record_decode(
                state.execution.model.output_head,
                dflash_shortlist_base_ids(state.execution.proposal_head, state.execution.model),
                anchors, nullptr, s);
        }
        Tensor conf_tensor(d_conf, DType::FP32, {static_cast<std::int32_t>(k), 1});
        Tensor dist_ids;
        Tensor dist_probs;
        Tensor chosen_prob;
        (void)propose_batch_impl<Variant>(state, frame, 1, k, envelopes, &dist_ids, &dist_probs,
                                          &chosen_prob, &conf_tensor);
        if (allow_suffix_override) {
            if (const SuffixRuntimeSlab* suffix = ensure_suffix_slab(state, false)) {
                const std::size_t count = static_cast<std::size_t>(k);
                CUDA_CHECK(cudaMemcpyAsync(suffix->d_valid, suffix->h_valid,
                                           count * sizeof(std::uint8_t), cudaMemcpyHostToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(suffix->d_tokens, suffix->h_tokens,
                                           count * sizeof(std::int32_t), cudaMemcpyHostToDevice, s));
                ops::detail::dflash_apply_suffix_overrides_launch(
                    static_cast<std::int32_t*>(drafts.data),
                    chosen_prob.data != nullptr ? static_cast<float*>(chosen_prob.data) : nullptr,
                    suffix->d_tokens, suffix->d_valid,
                    static_cast<std::int32_t>(drafts.nb[1] / sizeof(std::int32_t)),
                    static_cast<std::int32_t>(k), 1, s);
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(h_conf, d_conf, static_cast<std::size_t>(k) * sizeof(float),
                                   cudaMemcpyDeviceToHost, s));
        state.execution.work.reset();
    };

    CUDA_CHECK(cudaEventRecord(solo->ev_round_start, stream));
    const bool warm_draft_hit = launch_or_update_solo_graph(
        state, executable, DFlashSoloStage::Draft, draft_variant_key, k, k, draft_topo, envelopes,
        ops::GqaExecutionEnvelope{}, static_cast<std::int32_t>(k) + 1, draft_body);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const std::int32_t orig_extent = state.host_ingress.proposal_extents[0];
    const int extent_cap           = std::clamp<int>(orig_extent, 1, static_cast<int>(k));
    const auto& split_scfg         = state.host_ingress.sampling[0];
    const int chosen_t             = (split_scfg.temperature > 0.0F && split_scfg.top_k != 1)
                                         ? solo->policy.window(solo->h_conf, extent_cap)
                                         : (extent_cap + 1);
    const std::uint32_t k_eff =
        static_cast<std::uint32_t>(std::clamp(chosen_t - 1, 1, extent_cap));
    const std::int32_t width_eff  = static_cast<std::int32_t>(k_eff) + 1;
    const std::int32_t eff_extent = std::min<std::int32_t>(orig_extent, static_cast<std::int32_t>(k_eff));
    copy_active_dflash_ingress_row0(*solo->h_verify_ingress, state.host_ingress, width_eff);
    solo->h_verify_ingress->proposal_extents[0]     = eff_extent;
    solo->h_verify_ingress->target_valid_columns[0] = eff_extent + 1;

    DFlashCommitDevice* verify_commit_dev =
        (overlap_commit && width_eff <= state.execution.model.geometry.dflash.local_capacity)
            ? ensure_dflash_commit_device<Variant>(state, 1, /*ensure_elastic_now=*/false)
            : nullptr;
    const bool verify_overlap =
        verify_commit_dev != nullptr &&
        can_overlap_dflash_commit_with_head<Variant>(state, width_eff);
    const int verify_variant_key =
        speculative_tier | (include_logprobs ? 8 : 0) | (verify_overlap ? 16 : 0);
    const std::uint32_t verify_topo = family::dflash_verify_topology_class(
        envelopes.local.max_context, target_envelope.max_visible_keys,
        static_cast<std::uint32_t>(width_eff), 1U);

    auto verify_body = [&state, solo, k, k_eff, target_envelope, speculative_tier, include_logprobs,
                        verify_commit_dev] {
        family::DFlashDecodeState& frame = state.frame;
        const auto s                     = state.execution.device.stream;
        state.execution.work.reset();
        upload_dflash_ingress(frame, *solo->h_verify_ingress, solo->d_verify_ingress_mapped, 1,
                              static_cast<std::int32_t>(k_eff) + 1, s);
        Tensor anchors          = frame.anchors.slice(0, 0, 1);
        Tensor frontiers        = frame.execution_frontiers.slice(0, 0, 1);
        Tensor extents          = frame.proposal_extents.slice(0, 0, 1);
        Tensor valid_columns    = frame.target_valid_columns.slice(0, 0, 1);
        Tensor text_rows        = frame.text_kv_table_rows.slice(0, 0, 1);
        Tensor dflash_rows      = frame.dflash_kv_table_rows.slice(0, 0, 1);
        Tensor lanes            = frame.lanes.slice(0, 0, 1);
        Tensor drafts           = frame.draft_tokens.slice(1, 0, 1);
        Tensor verify_ids       = frame.verify_ids.slice(1, 0, 1);
        Tensor target_positions = frame.proposal_positions.slice(1, 0, 1);
        Tensor target_rope      = frame.target_rope_positions.slice(1, 0, 1);
        Tensor target_tokens    = frame.target_argmax.slice(1, 0, 1);
        Tensor target_logits    = frame.target_logits.slice(2, 0, 1);
        Tensor target_hidden    = frame.target_hidden.slice(2, 0, 1);
        Tensor selected_hidden  = frame.target_continuation_hidden.slice(1, 0, 1);
        Tensor licensed_tokens  = frame.licensed_tokens.slice(1, 0, 1);
        Tensor licensed_counts  = frame.licensed_counts.slice(0, 0, 1);
        Tensor accepted         = frame.accepted_drafts.slice(0, 0, 1);

        ops::speculative_prepare_verify_ids(anchors, drafts, extents, verify_ids, s, frame.sampling);
        Tensor draft_dist_ids;
        Tensor draft_dist_probs;
        Tensor draft_chosen_prob;
        if (dflash_sampled_drafts_enabled() && frame.sampling != nullptr &&
            state.execution.model.geometry.dflash.has_selector() && dflash_selector_enabled()) {
            DraftDistViews dist = acquire_draft_dist_views(
                &state.dflash, state.execution.model.geometry.dflash.selector_top_k,
                static_cast<std::int32_t>(k_eff), 1, static_cast<std::int32_t>(k), 1, false);
            if (dist.valid()) {
                draft_dist_ids    = dist.ids;
                draft_dist_probs  = dist.probs;
                draft_chosen_prob = dist.chosen;
            }
        }
        execute_dflash_verify_and_commit<Variant>(
            state, anchors, frontiers, valid_columns, text_rows, dflash_rows, lanes, extents,
            drafts, verify_ids, target_positions, target_rope, target_tokens, target_logits,
            target_hidden, selected_hidden, licensed_tokens, licensed_counts, accepted,
            draft_dist_ids, draft_dist_probs, draft_chosen_prob, verify_commit_dev, 1, k_eff, k,
            target_envelope, speculative_tier, include_logprobs);
    };

    const bool warm_verify_hit = launch_or_update_solo_graph(
        state, executable, DFlashSoloStage::Verify, verify_variant_key, k_eff, k, verify_topo,
        envelopes, target_envelope, width_eff, verify_body);
    CUDA_CHECK(cudaEventRecord(solo->ev_round_end, stream));

    solo->has_pending_obs       = true;
    solo->prev_was_fused        = false;
    solo->prev_was_fused_block  = false;
    solo->prev_was_cond         = false;
    solo->last_round_valid      = true;
    solo->last_round_frontier   = state.host_ingress.execution_frontiers[0];
    solo->last_round_eff_extent = static_cast<std::uint32_t>(eff_extent);
    solo->prev_timing_valid     = warm_draft_hit && warm_verify_hit;
    solo->prev_lane             = state.host_ingress.lanes[0];
    solo->prev_frontier     = state.host_ingress.execution_frontiers[0];
    solo->prev_k            = k;
    solo->prev_t            = chosen_t;
    std::copy_n(solo->h_conf, static_cast<std::size_t>(k), solo->prev_conf.data());
    return true;
}

} // namespace

inline void dflash_disarm_doorbell_for_frame(const family::DFlashDecodeState& frame,
                                             const char* reason = "frame") noexcept;

inline bool consume_dflash_round_cold() noexcept {
    bool& cold = dflash_round_cold_flag();
    const bool was_cold = cold;
    cold = false;
    return was_cold;
}

inline int classify_dflash_speculative_tier(const family::DFlashDecodeIngress& ingress,
                                            std::int32_t batch_size) noexcept {
    bool any_temp_pos      = false;
    bool any_narrow        = false;
    bool any_untruncated   = false;
    bool any_filtered_wide = false;
    for (std::int32_t r = 0; r < batch_size; ++r) {
        const ops::SamplingConfig& c = ingress.sampling[static_cast<std::size_t>(r)];
        if (!(c.temperature > 0.0F)) { continue; }
        any_temp_pos = true;
        if (c.top_k > 0 && c.top_k <= ops::kSamplerFastCandidates) {
            any_narrow = true;
        } else if (c.top_k <= 0 && c.top_p >= 1.0F) {
            any_untruncated = true;
        } else {
            any_filtered_wide = true;
        }
    }
    if (!any_temp_pos) { return 1; }                          // GreedyOnly
    if (!any_untruncated && !any_filtered_wide) { return 2; } // NarrowTopK (+ greedy)
    if (!any_filtered_wide && !any_narrow) { return 3; }      // UntruncatedWide (+ greedy)
    return 0;                                                 // Full (mixed / filtered wide)
}

inline bool any_dflash_want_logprobs(const family::DFlashDecodeIngress& ingress,
                                     std::int32_t batch_size) noexcept {
    for (std::int32_t r = 0; r < batch_size; ++r) {
        if (ingress.sampling[static_cast<std::size_t>(r)].top_logprobs >= 0) { return true; }
    }
    return false;
}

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
                                 DecodeGraphDefinition& definition, bool runtime_lazy) {
    if (!runtime_lazy) { invalidate_dflash_variant_graphs(state); }
    ensure_draft_dist_buffers<Variant>(state, std::max<std::int32_t>(1, batch_size));
    if (!runtime_lazy && family::detail::dflash_suffix_spec_enabled()) {
        if (SuffixRuntimeSlab* suffix = ensure_suffix_slab(state, true)) {
            std::lock_guard<std::mutex> slab_lock(suffix->step_mu);
            suffix->tracker.cancel_pending();
            suffix->row0_result = {};
            if (suffix->host_valid_dirty) {
                std::memset(suffix->h_valid, 0,
                            SuffixRuntimeSlab::kMaxSlots * sizeof(std::uint8_t));
                suffix->host_valid_dirty = false;
            }
        }
    }
    const std::int32_t max_shortlist_k = std::max<std::int32_t>(
        {std::int32_t{1}, state.frame.append_positions.ne[0] - 1, state.frame.draft_tokens.ne[0]});
    ensure_dflash_shortlist<Variant>(state.execution, max_shortlist_k,
                                     std::max<std::int32_t>(1, batch_size));
    (void)ensure_dflash_commit_device<Variant>(state, std::max<std::int32_t>(1, batch_size),
                                               /*ensure_elastic_now=*/true);
    auto body = dflash_decode_batch_body(state, batch_size, k, envelopes, target_envelope, 1, false);
    capture_graph(state, definition, body);
}

void dflash_decode_batch(DFlashBatchContext& state, std::int32_t batch_size, std::uint32_t k,
                         DFlashEnvelopes envelopes, ops::GqaExecutionEnvelope target_envelope,
                         DecodeGraphExecutable* executable) {
    dflash_round_cold_flag() = (executable == nullptr);
    ensure_draft_dist_buffers<Variant>(state, std::max<std::int32_t>(1, batch_size));
    const std::int32_t max_shortlist_k = std::max<std::int32_t>(
        {std::int32_t{1}, state.frame.append_positions.ne[0] - 1, state.frame.draft_tokens.ne[0]});
    ensure_dflash_shortlist<Variant>(state.execution, max_shortlist_k,
                                     std::max<std::int32_t>(1, batch_size));
    const auto& stage        = state.execution.stage;
    const bool primary_stage = !stage.features || stage.first == 0;
    const bool dspark_split =
        family::dspark_drafter<Variant>(state.execution.model.geometry) && stage.features != nullptr;
    const std::int32_t width = static_cast<std::int32_t>(k) + 1;
    const bool overlap_commit =
        !dspark_split && !stage.features &&
        !family::dspark_drafter<Variant>(state.execution.model.geometry) &&
        state.execution.model.dflash.has_value() &&
        width <= state.execution.model.geometry.dflash.local_capacity;
    if (overlap_commit ||
        (!dspark_split && !stage.features &&
         !family::dspark_drafter<Variant>(state.execution.model.geometry) &&
         state.execution.model.dflash.has_value() && batch_size == 1 &&
         state.execution.model.geometry.dflash.local_capacity > 0)) {
        (void)ensure_dflash_commit_device<Variant>(state, std::max<std::int32_t>(1, batch_size),
                                                   /*ensure_elastic_now=*/true);
    }
    SuffixRuntimeSlab* suffix =
        (primary_stage && family::detail::dflash_suffix_spec_enabled())
            ? ensure_suffix_slab(state, true)
            : nullptr;
    const SuffixStagedLedgers staged_ledgers =
        suffix != nullptr ? take_staged_ledgers(&state.frame) : SuffixStagedLedgers{};
    const auto is_frame_doorbell_active = [&]() noexcept -> bool {
        int dev_id = 0;
        if (cudaGetDevice(&dev_id) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        auto& sreg = dflash_solo_registry();
        std::lock_guard<std::mutex> lock(sreg.mu);
        for (const auto& entry : sreg.entries) {
            if (entry && entry->device_id == dev_id && entry->frame_key == &state.frame &&
                entry->db_active) {
                return true;
            }
        }
        return false;
    };
    struct SuffixRoundExitGuard {
        SuffixRuntimeSlab* slab = nullptr;
        cudaStream_t stream     = nullptr;
        const family::DFlashDecodeState* frame = nullptr;
        bool record             = false;
        ~SuffixRoundExitGuard() {
            if (slab == nullptr || !record || slab->egress_done == nullptr) { return; }
            bool db_live = false;
            int dev_id   = 0;
            if (frame != nullptr && cudaGetDevice(&dev_id) == cudaSuccess) {
                auto& sreg = dflash_solo_registry();
                std::lock_guard<std::mutex> lock(sreg.mu);
                for (const auto& entry : sreg.entries) {
                    if (entry && entry->device_id == dev_id && entry->frame_key == frame &&
                        entry->db_active) {
                        db_live = true;
                        break;
                    }
                }
            }
            if (db_live) { return; }
            std::lock_guard<std::mutex> slab_lock(slab->step_mu);
            if (cudaEventRecord(slab->egress_done, stream) == cudaSuccess) {
                slab->egress_recorded = true;
            } else {
                (void)cudaGetLastError();
                slab->egress_recorded = false;
            }
        }
    } suffix_exit_guard{suffix, state.execution.device.stream, &state.frame, false};
    (void)is_frame_doorbell_active;
    if (suffix != nullptr && batch_size > 0 &&
        batch_size <= static_cast<std::int32_t>(kMaximumBatchColumns) &&
        k <= kDFlashDecodeMaximumDrafts) {
        std::lock_guard<std::mutex> slab_lock(suffix->step_mu);
        const bool override_enabled = family::detail::dflash_suffix_override_enabled();
        bool host_idle              = true;
        if (suffix->egress_recorded && suffix->egress_done != nullptr) {
            const cudaError_t q = cudaEventQuery(suffix->egress_done);
            if (q == cudaSuccess) {
                suffix->host_valid_dirty = false;
                suffix->egress_recorded  = false;
            } else if (q == cudaErrorNotReady) {
                if (override_enabled) {
                    // Override mode writes GPU-visible pinned h_tokens/h_valid below; wait for
                    // the previous stream's H2D copy to complete before overwriting them.
                    CUDA_CHECK(cudaEventSynchronize(suffix->egress_done));
                    suffix->host_valid_dirty = false;
                    suffix->egress_recorded  = false;
                }
                // In default (!override_enabled) mode we only mutate CPU-private staged_row0_tokens
                // here. Under mapped egress (WSL2 WDDM2), host_egress is already acquire-visible
                // even while cudaEventQuery(egress_done) reports NotReady; never cancel_pending()
                // or wipe row0_result! suffix_skip_drafter synchronizes egress_done before writing
                // pinned h_tokens if host_valid_dirty is still set.
            } else {
                (void)cudaGetLastError();
                suffix->egress_recorded = false;
                if (override_enabled) {
                    host_idle = false;
                    suffix->tracker.cancel_pending();
                    suffix->row0_result = {};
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
                std::array<std::int8_t, kDFlashDecodeMaximumDrafts> prev_ag{};
                std::int32_t prev_ag_count = 0;
                if (batch_size == 1) {
                    int dev_id = 0;
                    if (cudaGetDevice(&dev_id) == cudaSuccess) {
                        auto& sreg = dflash_solo_registry();
                        std::lock_guard<std::mutex> slock(sreg.mu);
                        for (const auto& entry : sreg.entries) {
                            if (entry && entry->device_id == dev_id &&
                                entry->frame_key == &state.frame && entry->tree_mode_active &&
                                entry->h_conf != nullptr) {
                                const std::int32_t n = std::min<std::int32_t>(
                                    static_cast<std::int32_t>(kDFlashDecodeMaximumDrafts),
                                    entry->prev_eff_k > 0 ? entry->prev_eff_k
                                                          : static_cast<std::int32_t>(k));
                                for (std::int32_t c = 0; c < n; ++c) {
                                    const float v = entry->h_conf[static_cast<std::size_t>(c)];
                                    if (v >= 2.0F && v < 8.0F) {
                                        const int tag = static_cast<int>(std::floor(v * 0.5F)) - 1;
                                        prev_ag[static_cast<std::size_t>(c)] =
                                            (tag >= 0 && tag <= 2) ? static_cast<std::int8_t>(tag)
                                                                   : std::int8_t{-1};
                                    } else {
                                        prev_ag[static_cast<std::size_t>(c)] = -1;
                                    }
                                }
                                prev_ag_count = n;
                                break;
                            }
                        }
                    } else {
                        (void)cudaGetLastError();
                    }
                }
                suffix->tracker.commit_previous_egress(
                    state.host_egress.licensed_counts.data(),
                    state.host_egress.licensed_tokens.data(),
                    prev_ag_count > 0 ? prev_ag.data() : nullptr, prev_ag_count);
                const std::int32_t active_rows =
                    (staged_ledgers.count > 0 && staged_ledgers.count <= batch_size)
                        ? staged_ledgers.count
                        : batch_size;
                if (staged_ledgers.count > 0 && staged_ledgers.count <= batch_size) {
                    for (std::int32_t r = 0; r < active_rows; ++r) {
                        const auto& staged =
                            staged_ledgers.ledgers[static_cast<std::size_t>(r)];
                        suffix->tracker.seed_lane_if_needed(
                            state.host_ingress.lanes[static_cast<std::size_t>(r)],
                            state.host_ingress.execution_frontiers[static_cast<std::size_t>(r)],
                            state.host_ingress.anchors[static_cast<std::size_t>(r)],
                            staged.first, staged.second);
                    }
                }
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
                std::array<std::uint8_t, kMaximumBatchColumns> row_samp_modes{};
                for (std::int32_t r = 0; r < batch_size; ++r) {
                    const ops::SamplingConfig& rcfg = sampling[static_cast<std::size_t>(r)];
                    row_samp_modes[static_cast<std::size_t>(r)] =
                        (rcfg.temperature > 0.0F && rcfg.top_k != 1) ? 1U : 0U;
                }
                std::array<family::detail::SuffixRowResult, kMaximumBatchColumns> row_results{};
                if (override_enabled) {
                    if (suffix->host_valid_dirty) {
                        std::memset(suffix->h_valid, 0,
                                    SuffixRuntimeSlab::kMaxSlots * sizeof(std::uint8_t));
                    }
                    const bool any_override = suffix->tracker.prepare_round(
                        batch_size, static_cast<std::int32_t>(k), state.host_ingress.lanes.data(),
                        state.host_ingress.execution_frontiers.data(),
                        state.host_ingress.context_frontiers.data(),
                        state.host_ingress.anchors.data(),
                        state.host_ingress.proposal_extents.data(),
                        family::detail::dflash_suffix_min_match(), is_suppressed, suffix->h_tokens,
                        suffix->h_valid, row_results.data(), active_rows, nullptr, 0U,
                        row_samp_modes.data());
                    suffix->row0_result      = row_results[0];
                    suffix->host_valid_dirty = any_override;
                } else {
                    // Default skip-only mode: write into CPU-only staged_row0_tokens so h_tokens/
                    // h_valid are untouched and host_valid_dirty stays false on all normal rounds.
                    std::int32_t* tok_dst =
                        (batch_size == 1) ? suffix->staged_row0_tokens.data() : nullptr;
                    const std::int32_t skip_min_match = std::min<std::int32_t>(
                        family::detail::dflash_suffix_min_match(),
                        family::detail::dflash_suffix_skip_min_match());
                    const std::int32_t* row0_ledger_ptr =
                        (batch_size == 1 && staged_ledgers.count >= 1)
                            ? staged_ledgers.ledgers[0].first
                            : nullptr;
                    const std::size_t row0_ledger_cnt =
                        (batch_size == 1 && staged_ledgers.count >= 1)
                            ? staged_ledgers.ledgers[0].second
                            : 0U;
                    (void)suffix->tracker.prepare_round(
                        batch_size, static_cast<std::int32_t>(k), state.host_ingress.lanes.data(),
                        state.host_ingress.execution_frontiers.data(),
                        state.host_ingress.context_frontiers.data(),
                        state.host_ingress.anchors.data(),
                        state.host_ingress.proposal_extents.data(),
                        skip_min_match, is_suppressed, tok_dst, nullptr, row_results.data(),
                        active_rows, row0_ledger_ptr, row0_ledger_cnt, row_samp_modes.data());
                    suffix->row0_result = row_results[0];
                }
            } else {
                suffix->tracker.cancel_pending();
                suffix->row0_result = {};
                if (override_enabled && suffix->host_valid_dirty) {
                    std::memset(suffix->h_valid, 0,
                                SuffixRuntimeSlab::kMaxSlots * sizeof(std::uint8_t));
                    suffix->host_valid_dirty = false;
                }
            }
        }
    }
    if (overlap_commit && batch_size > 0 &&
        batch_size <= static_cast<std::int32_t>(kMaximumBatchColumns) &&
        k <= kDFlashDecodeMaximumDrafts) {
        bool has_pending_context = false;
        for (std::int32_t r = 0; r < batch_size; ++r) {
            if (state.host_ingress.context_frontiers[static_cast<std::size_t>(r)] <
                state.host_ingress.execution_frontiers[static_cast<std::size_t>(r)]) {
                has_pending_context = true;
                break;
            }
        }
        if (has_pending_context) {
            dflash_disarm_doorbell_for_frame(state.frame, "pending_ctx");
            family::DFlashDecodeState& frame = state.frame;
            upload_dflash_ingress(frame, state.host_ingress, state.mapped_ingress_dev,
                                  batch_size, static_cast<std::int32_t>(k) + 1,
                                  state.execution.device.stream);
            Tensor frontiers        = frame.execution_frontiers.slice(0, 0, batch_size);
            Tensor context_starts   = frame.context_frontiers.slice(0, 0, batch_size);
            Tensor dflash_rows      = frame.dflash_kv_table_rows.slice(0, 0, batch_size);
            Tensor lanes            = frame.lanes.slice(0, 0, batch_size);
            Tensor append_positions = frame.append_positions.slice(1, 0, batch_size);
            Tensor append_counts    = frame.append_counts.slice(0, 0, batch_size);
            state.execution.work.reset();
            Tensor compact_features = state.execution.work.alloc(
                DType::BF16, {state.execution.model.geometry.dflash.feature_rows,
                              frame.append_positions.ne[0], batch_size});
            ops::prepare_ragged_prefix(dflash_state(state).pending_features, lanes, context_starts,
                                       frontiers, compact_features, append_positions, append_counts,
                                       state.execution.device.stream);
            append_context_impl<Variant>(
                state, compact_features, append_positions, append_counts, lanes, dflash_rows,
                {0, static_cast<std::uint32_t>(frame.append_positions.ne[0])});
            state.execution.work.reset();
        }
    }
    if (primary_stage && !dspark_split && batch_size > 0 &&
        batch_size <= static_cast<std::int32_t>(kMaximumBatchColumns) &&
        k <= kDFlashDecodeMaximumDrafts &&
        dflash_shortlist_eligible(state.execution.proposal_head, state.execution.model)) {
        ops::detail::dflash_shortlist_sync_and_upload(state.execution.model.output_head, nullptr, 0,
                                                     state.execution.device.stream);
    }
    const int tier               = classify_dflash_speculative_tier(state.host_ingress, batch_size);
    const bool include_logprobs  = any_dflash_want_logprobs(state.host_ingress, batch_size);
    const bool has_constraints   = state.execution.constraints != nullptr;
    const int variant_key        = tier | (include_logprobs ? 8 : 0) | (has_constraints ? 16 : 0);
    const bool has_token_bitmask =
        batch_size == 1 && state.host_ingress.sampling[0].token_bitmask != nullptr;
    const bool solo_constraints_ok = !has_token_bitmask && !has_constraints;
    const bool can_use_mapped_egress =
        state.mapped_egress_dev != nullptr && state.egress_dev_epoch != nullptr &&
        state.egress_host_epoch_dev != nullptr && !stage.features && !dspark_split &&
        dflash_mapped_egress_enabled();
    if (state.used_mapped_egress != nullptr) { *state.used_mapped_egress = false; }
    const bool use_solo_policy =
        Variant::supports_dflash && executable != nullptr && batch_size == 1 && !dspark_split &&
        !stage.features && !family::dspark_drafter<Variant>(state.execution.model.geometry) &&
        state.execution.model.dflash.has_value() &&
        state.execution.model.geometry.dflash.has_selector() && dflash_selector_enabled() &&
        dflash_solo_adaptive_enabled() &&
        k >= 2 && k <= kDFlashDecodeMaximumDrafts && !state.mixed_target &&
        state.host_ingress.proposal_extents[0] >= 1 && solo_constraints_ok;
    if (use_solo_policy) {
        const bool use_suffix =
            primary_stage && family::detail::dflash_suffix_spec_enabled() && suffix != nullptr;
        if (run_dflash_solo_adaptive(state, k, envelopes, target_envelope, executable, primary_stage,
                                     overlap_commit, use_suffix, tier, include_logprobs)) {
            if (state.used_mapped_egress != nullptr && can_use_mapped_egress) {
                *state.used_mapped_egress = true;
            }
            suffix_exit_guard.record = true;
            return;
        }
    } else {
        clear_dflash_solo_pending(state);
    }
    DFlashBatchTreeState* batch_tree      = nullptr;
    bool batch_tree_sequoia               = false;
    ops::GqaExecutionEnvelope graph_t_env = target_envelope;
    int eff_variant_key                   = variant_key;

    const auto& batch_geom = state.execution.model.geometry;
    const bool batch_dense_global_kv =
        batch_geom.indexer_head_dim <= 0 && state.execution.model.gdn_layers.empty() &&
        !state.execution.model.full_layers.empty();
    if (!use_solo_policy && Variant::supports_dflash && executable != nullptr &&
        batch_size >= 2 && batch_size <= DFlashBatchTreeState::kMaxBatch &&
        !dspark_split && !stage.features &&
        !family::dspark_drafter<Variant>(batch_geom) &&
        state.execution.model.dflash.has_value() &&
        batch_geom.dflash.has_selector() && dflash_selector_enabled() &&
        dflash_tree_verify_enabled(true) && dflash_batch_tree_enabled() &&
        state.execution.replay_records == nullptr && batch_dense_global_kv &&
        batch_geom.head_dim == 128 && batch_geom.query_heads == 32 &&
        batch_geom.kv_heads == 2 && !include_logprobs && !has_constraints &&
        !state.mixed_target && k >= 7U && k <= kDFlashDecodeMaximumDrafts) {
        bool rows_eligible  = true;
        bool any_stochastic = false;
        for (std::int32_t r = 0; r < batch_size; ++r) {
            const auto& rcfg = state.host_ingress.sampling[static_cast<std::size_t>(r)];
            const std::int32_t rext =
                state.host_ingress.proposal_extents[static_cast<std::size_t>(r)];
            const std::int32_t rf =
                state.host_ingress.execution_frontiers[static_cast<std::size_t>(r)];
            if (rf <= 0 || rext < 2 || rcfg.speculative_coupled != 0 ||
                rcfg.phase_switch_armed != 0 || rcfg.repetition_penalty != 1.0F ||
                rcfg.frequency_penalty != 0.0F || rcfg.presence_penalty != 0.0F ||
                rcfg.logit_bias != nullptr || rcfg.token_bitmask != nullptr) {
                rows_eligible = false;
                break;
            }
            if (rcfg.temperature > 0.0F && rcfg.top_k != 1) { any_stochastic = true; }
        }
        if (rows_eligible && any_stochastic && !dflash_sampled_drafts_enabled() &&
            !dflash_tree_allow_uncoupled_t()) {
            rows_eligible = false;
        }
        std::int32_t batch_tree_m =
            (batch_size == 2)
                ? 16
                : ((batch_size <= 4 && target_envelope.max_visible_keys < 16384U) ? 16 : 8);
        if (const std::int32_t m_ov = dflash_tree_verify_max_nodes_override(); m_ov >= 4) {
            batch_tree_m = std::min<std::int32_t>(batch_tree_m, m_ov);
        }
        batch_tree_m =
            std::min<std::int32_t>({batch_tree_m, std::int32_t{16}, static_cast<std::int32_t>(k) + 1});
        if (rows_eligible && batch_tree_m >= 4 &&
            target_envelope.max_visible_keys + static_cast<std::uint32_t>(batch_tree_m) <=
                ops::kGqaAttentionMaximumVisibleKeys) {
            batch_tree = acquire_dflash_batch_tree_state(state);
            batch_tree->tree_slab->ensure(state, batch_tree_m, batch_size);
            batch_tree_sequoia =
                any_stochastic && dflash_sampled_drafts_enabled() &&
                dflash_runtime_draw_temp_scale() > 0.0F && dflash_tree_use_sequoia();
            const std::int32_t stride_w = static_cast<std::int32_t>(k) + 1;
            for (std::int32_t r = 0; r < batch_size; ++r) {
                const std::uint32_t rf = static_cast<std::uint32_t>(
                    std::max<std::int32_t>(0, state.host_ingress.execution_frontiers[r]));
                const std::uint32_t re = static_cast<std::uint32_t>(
                    std::max<std::int32_t>(0, state.host_ingress.proposal_extents[r]));
                const std::uint32_t mapped_end        = (rf + re) | 63U;
                const std::uint32_t mapped_room       = mapped_end >= rf ? (mapped_end - rf + 1U) : 1U;
                const std::uint32_t max_nodes_for_ext = std::min<std::uint32_t>(mapped_room, re + 1U);
                batch_tree->h_node_caps[r] = std::clamp<std::int32_t>(
                    static_cast<std::int32_t>(max_nodes_for_ext), 2, batch_tree_m);
                batch_tree->h_base_rope[r] =
                    state.host_ingress.target_rope_positions[r * stride_w];
            }
            graph_t_env = ops::GqaExecutionEnvelope{
                target_envelope.min_visible_keys,
                target_envelope.max_visible_keys + static_cast<std::uint32_t>(batch_tree_m),
                target_envelope.sliding_window};
            eff_variant_key = variant_key | (1 << 8) | (batch_tree_m << 9) |
                              (batch_tree_sequoia ? (1 << 15) : 0);
        }
    }

    auto body = dflash_decode_batch_body(state, batch_size, k, envelopes, graph_t_env, tier,
                                         include_logprobs, batch_tree, batch_tree_sequoia);
    if (executable != nullptr && eff_variant_key != 1) {
        run_dflash_variant_graph(state, executable, eff_variant_key, batch_size, k, envelopes,
                                 graph_t_env, body);
    } else {
        run_prepared(state, executable, body);
    }
    if (state.used_mapped_egress != nullptr && can_use_mapped_egress) {
        *state.used_mapped_egress = true;
    }
    suffix_exit_guard.record = true;
}

void invalidate_dflash_graphs_for_base_exec(const void* base_exec) {
    if (base_exec == nullptr) { return; }
    {
        std::vector<DFlashSoloState*> to_destroy;
        {
            auto& sreg = dflash_solo_registry();
            std::lock_guard<std::mutex> lock(sreg.mu);
            for (const auto& entry : sreg.entries) {
                if (!entry) { continue; }
                bool hit = (entry->db_active && entry->db_active_key.base_exec == base_exec);
                if (!hit) {
                    for (const auto& c : entry->db_cache) {
                        if (c.key.base_exec == base_exec) {
                            hit = true;
                            break;
                        }
                    }
                }
                if (hit) { to_destroy.push_back(entry.get()); }
            }
        }
        for (DFlashSoloState* solo : to_destroy) {
            if (solo->db_active && solo->db_active_key.base_exec == base_exec) {
                dflash_solo_disarm_doorbell(solo, nullptr, "invalidate_base_exec");
            }
            int cur = -1;
            bool switched = false;
            if (solo->device_id >= 0 && cudaGetDevice(&cur) == cudaSuccess && cur != solo->device_id) {
                switched = (cudaSetDevice(solo->device_id) == cudaSuccess);
            }
            solo->db_cache.erase(
                std::remove_if(solo->db_cache.begin(), solo->db_cache.end(),
                               [&](DFlashSoloState::DoorbellCacheEntry& c) {
                                   if (c.key.base_exec == base_exec) {
                                       if (c.exec != nullptr) { (void)cudaGraphExecDestroy(c.exec); }
                                       return true;
                                   }
                                   return false;
                               }),
                solo->db_cache.end());
            if (switched) { (void)cudaSetDevice(cur); }
        }
    }
    {
        auto& tls_var = dflash_tls_variant_cache();
        if (tls_var.base_exec == base_exec) { tls_var = {}; }
        auto& reg = dflash_variant_graph_registry();
        std::lock_guard<std::mutex> lock(reg.mu);
        bool erased = false;
        reg.entries.erase(
            std::remove_if(reg.entries.begin(), reg.entries.end(),
                           [&](const std::shared_ptr<DFlashVariantGraphEntry>& entry) {
                               if (entry && entry->base_exec == base_exec) {
                                   entry->exec = DecodeGraphExecutable{};
                                   erased      = true;
                                   return true;
                               }
                               return false;
                           }),
            reg.entries.end());
        if (erased) { reg.epoch.fetch_add(1, std::memory_order_acq_rel); }
    }
    {
        for (auto& slot : dflash_tls_solo_cache()) {
            if (slot.base_exec == base_exec) { slot = {}; }
        }
        auto& reg = dflash_solo_graph_registry();
        std::lock_guard<std::mutex> lock(reg.mu);
        bool erased = false;
        reg.entries.erase(
            std::remove_if(reg.entries.begin(), reg.entries.end(),
                           [&](const std::shared_ptr<DFlashSoloGraphEntry>& entry) {
                               if (entry && entry->base_exec == base_exec) {
                                   entry->exec = DecodeGraphExecutable{};
                                   erased      = true;
                                   return true;
                               }
                               return false;
                           }),
            reg.entries.end());
        if (erased) { reg.epoch.fetch_add(1, std::memory_order_acq_rel); }
    }
    {
        auto& cond_tls = dflash_tls_solo_cond_cache();
        if (cond_tls.base_exec == base_exec) { cond_tls = {}; }
        auto& creg = dflash_solo_cond_graph_registry();
        std::lock_guard<std::mutex> lock(creg.mu);
        bool erased = false;
        creg.entries.erase(
            std::remove_if(creg.entries.begin(), creg.entries.end(),
                           [&](const std::shared_ptr<DFlashSoloCondGraphEntry>& entry) {
                               if (entry && entry->base_exec == base_exec) {
                                   destroy_solo_cond_exec(entry->device_id, entry->exec);
                                   erased = true;
                                   return true;
                               }
                               return false;
                           }),
            creg.entries.end());
        if (erased) { creg.epoch.fetch_add(1, std::memory_order_acq_rel); }
    }
}

void evict_dflash_graphs_under_pressure(int dev_id, std::size_t target_headroom_bytes) {
    constexpr std::size_t kWarmGraphHardFloorBytes = 64ULL * 1024ULL * 1024ULL;
    const auto evict_variant = [&](bool only_wide, bool cold_only) {
        auto& reg = dflash_variant_graph_registry();
        std::lock_guard<std::mutex> lock(reg.mu);
        auto victim = reg.entries.end();
        for (auto it = reg.entries.begin(); it != reg.entries.end(); ++it) {
            const auto& cand = *it;
            if (!cand || cand->device_id != dev_id) { continue; }
            if (only_wide && cand->batch_size <= 2) { continue; }
            if (cold_only && cand->last_use + 4 >= reg.use_seq) { continue; }
            if (victim == reg.entries.end() || cand->last_use < (*victim)->last_use) {
                victim = it;
            }
        }
        if (victim == reg.entries.end()) { return false; }
        auto& tls_var = dflash_tls_variant_cache();
        if (tls_var.item.get() == victim->get()) { tls_var = {}; }
        (*victim)->exec = DecodeGraphExecutable{};
        reg.entries.erase(victim);
        reg.epoch.fetch_add(1, std::memory_order_acq_rel);
        return true;
    };
    const auto evict_solo = [&](bool cold_only) {
        auto& reg = dflash_solo_graph_registry();
        std::lock_guard<std::mutex> lock(reg.mu);
        auto victim = reg.entries.end();
        for (auto it = reg.entries.begin(); it != reg.entries.end(); ++it) {
            const auto& cand = *it;
            if (!cand || cand->device_id != dev_id) { continue; }
            if (cold_only && cand->last_use + 4 >= reg.use_seq) { continue; }
            if (victim == reg.entries.end() || cand->last_use < (*victim)->last_use) {
                victim = it;
            }
        }
        if (victim == reg.entries.end()) { return false; }
        for (auto& slot : dflash_tls_solo_cache()) {
            if (slot.item.get() == victim->get()) { slot = {}; }
        }
        (*victim)->exec = DecodeGraphExecutable{};
        reg.entries.erase(victim);
        reg.epoch.fetch_add(1, std::memory_order_acq_rel);
        return true;
    };
    const auto evict_cond = [&](bool cold_only) {
        auto& creg = dflash_solo_cond_graph_registry();
        std::lock_guard<std::mutex> lock(creg.mu);
        auto victim = creg.entries.end();
        for (auto it = creg.entries.begin(); it != creg.entries.end(); ++it) {
            const auto& cand = *it;
            if (!cand || cand->device_id != dev_id) { continue; }
            if (cold_only && cand->last_use + 4 >= creg.use_seq) { continue; }
            if (victim == creg.entries.end() || cand->last_use < (*victim)->last_use) {
                victim = it;
            }
        }
        if (victim == creg.entries.end()) { return false; }
        auto& cond_tls = dflash_tls_solo_cond_cache();
        if (cond_tls.item.get() == victim->get()) { cond_tls = {}; }
        destroy_solo_cond_exec((*victim)->device_id, (*victim)->exec);
        creg.entries.erase(victim);
        creg.epoch.fetch_add(1, std::memory_order_acq_rel);
        return true;
    };
    const auto evict_doorbell_idle = [&]() {
        auto& sreg = dflash_solo_registry();
        std::lock_guard<std::mutex> lock(sreg.mu);
        for (const auto& entry : sreg.entries) {
            if (!entry || entry->device_id != dev_id || entry->db_cache.empty()) { continue; }
            auto victim = entry->db_cache.end();
            for (auto it = entry->db_cache.begin(); it != entry->db_cache.end(); ++it) {
                if (entry->db_active && it->exec == entry->db_active_exec) { continue; }
                if (victim == entry->db_cache.end() || it->last_use < victim->last_use) {
                    victim = it;
                }
            }
            if (victim != entry->db_cache.end()) {
                if (victim->exec != nullptr) { (void)cudaGraphExecDestroy(victim->exec); }
                entry->db_cache.erase(victim);
                return true;
            }
        }
        return false;
    };
    while (dflash_available_device_bytes(dev_id) < target_headroom_bytes) {
        bool evicted = evict_variant(/*only_wide=*/true, /*cold_only=*/false);
        if (!evicted) { evicted = evict_doorbell_idle(); }
        if (!evicted) { evicted = evict_cond(/*cold_only=*/true); }
        if (!evicted) { evicted = evict_solo(/*cold_only=*/true); }
        if (!evicted) { evicted = evict_variant(/*only_wide=*/false, /*cold_only=*/true); }
        if (!evicted && dflash_available_device_bytes(dev_id) < kWarmGraphHardFloorBytes) {
            evicted = evict_cond(/*cold_only=*/false);
            if (!evicted) { evicted = evict_solo(/*cold_only=*/false); }
            if (!evicted) { evicted = evict_variant(/*only_wide=*/false, /*cold_only=*/false); }
        }
        if (!evicted) { break; }
    }
}

bool has_wide_dflash_graphs(int dev_id, std::uint32_t max_keep_batch) noexcept {
    auto& reg = dflash_variant_graph_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    for (const auto& cand : reg.entries) {
        if (cand && cand->device_id == dev_id &&
            cand->batch_size > static_cast<std::int32_t>(max_keep_batch)) {
            return true;
        }
    }
    return false;
}

bool evict_wide_dflash_graphs(int dev_id, std::uint32_t max_keep_batch) noexcept {
    auto& reg = dflash_variant_graph_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    bool evicted = false;
    auto& tls_var = dflash_tls_variant_cache();
    for (auto it = reg.entries.begin(); it != reg.entries.end();) {
        const auto& cand = *it;
        if (cand && cand->device_id == dev_id &&
            cand->batch_size > static_cast<std::int32_t>(max_keep_batch)) {
            if (tls_var.item.get() == cand.get()) { tls_var = {}; }
            cand->exec = DecodeGraphExecutable{};
            it         = reg.entries.erase(it);
            evicted    = true;
        } else {
            ++it;
        }
    }
    if (evicted) { reg.epoch.fetch_add(1, std::memory_order_acq_rel); }
    return evicted;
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

std::size_t dflash_commit_mapped_bytes(const void* dflash_key) noexcept {
    if (dflash_key == nullptr) { return 0ULL; }
    auto& reg = dflash_commit_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    std::size_t bytes = 0;
    for (const auto& entry : reg.entries) {
        if (entry && entry->key == dflash_key && entry->prefix_pool) {
            bytes += entry->prefix_pool->mapped_bytes();
        }
    }
    return bytes;
}

void release_dflash_commit_elastic_pool(const void* dflash_key) noexcept {
    if (dflash_key == nullptr) { return; }
    auto& reg = dflash_commit_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    for (const auto& entry : reg.entries) {
        if (entry && entry->key == dflash_key && entry->prefix_pool) {
            const std::lock_guard<std::mutex> pool_lock(entry->pool_mu);
            entry->prefix_pool->release_all();
            entry->mapped_high_water.store(0, std::memory_order_release);
        }
    }
}

void flush_dflash_commit_elastic_pool(const void* dflash_key) noexcept {
    if (dflash_key == nullptr) { return; }
    auto& reg = dflash_commit_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    for (const auto& entry : reg.entries) {
        if (entry && entry->key == dflash_key && entry->prefix_pool) {
            const std::lock_guard<std::mutex> pool_lock(entry->pool_mu);
            try { entry->prefix_pool->flush_releases(); } catch (...) {}
        }
    }
}

inline void dflash_stage_suffix_ledger(const family::DFlashDecodeState& frame, std::int32_t row,
                                       std::int32_t batch_size, const std::int32_t* tokens,
                                       std::size_t count) noexcept {
    if (!family::detail::dflash_suffix_spec_enabled() || row < 0 ||
        row >= static_cast<std::int32_t>(kMaximumBatchColumns) ||
        batch_size <= 0 || batch_size > static_cast<std::int32_t>(kMaximumBatchColumns)) {
        return;
    }
    auto& reg = suffix_runtime_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    SuffixStagedLedgers* target = nullptr;
    for (auto& s : reg.staged) {
        if (s.frame_key == &frame) {
            target = &s;
            break;
        }
    }
    if (target == nullptr) {
        reg.staged.push_back(SuffixStagedLedgers{&frame, 0, {}});
        target = &reg.staged.back();
    }
    target->ledgers[static_cast<std::size_t>(row)] = {tokens, count};
    target->count                                  = batch_size;
}

inline void dflash_disarm_doorbell_for_frame(const family::DFlashDecodeState& frame,
                                             const char* reason) noexcept {
    if (dflash_active_doorbell_count().load(std::memory_order_acquire) <= 0) { return; }
    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess) {
        (void)cudaGetLastError();
        return;
    }
    std::vector<DFlashSoloState*> to_disarm;
    {
        auto& sreg = dflash_solo_registry();
        std::lock_guard<std::mutex> lock(sreg.mu);
        for (const auto& entry : sreg.entries) {
            if (entry && entry->device_id == dev_id && entry->frame_key == &frame &&
                entry->db_active) {
                to_disarm.push_back(entry.get());
            }
        }
    }
    for (DFlashSoloState* solo : to_disarm) {
        dflash_solo_disarm_doorbell(solo, nullptr, reason);
    }
}

inline void dflash_reset_suffix_lane(const family::DFlashDecodeState& frame,
                                     std::int32_t lane) noexcept {
    dflash_disarm_doorbell_for_frame(frame);
    if (SuffixRuntimeSlab* slab = lookup_suffix_slab_by_frame(&frame)) {
        std::lock_guard<std::mutex> slab_lock(slab->step_mu);
        slab->tracker.reset_lane(lane);
        slab->row0_result = {};
        slab->staged_row0_tokens.fill(0);
    }
}

inline void dflash_invalidate_suffix_lane(const family::DFlashDecodeState& frame,
                                          std::uint32_t lane) noexcept {
    dflash_reset_suffix_lane(frame, static_cast<std::int32_t>(lane));
    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess) {
        (void)cudaGetLastError();
        return;
    }
    auto& sreg = dflash_solo_registry();
    std::lock_guard<std::mutex> lock(sreg.mu);
    for (const auto& entry : sreg.entries) {
        if (entry && entry->device_id == dev_id && entry->frame_key == &frame &&
            entry->prev_lane == static_cast<std::int32_t>(lane)) {
            entry->has_pending_obs      = false;
            entry->prev_route_valid     = false;
            entry->prev_timing_valid    = false;
            entry->prev_was_fused       = false;
            entry->prev_was_fused_block = false;
            entry->prev_was_cond        = false;
            entry->last_round_valid     = false;
            entry->full_accept_streak   = 0;
            entry->route_policy.clear_sequence();
        }
    }
}

[[nodiscard]] inline std::uint32_t dflash_effective_solo_extent(
    const family::DFlashDecodeState& frame, std::uint32_t expected_frontier,
    std::uint32_t max_extent) noexcept {
    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess) {
        (void)cudaGetLastError();
        return max_extent;
    }
    auto& sreg = dflash_solo_registry();
    std::lock_guard<std::mutex> lock(sreg.mu);
    for (const auto& entry : sreg.entries) {
        if (!entry || entry->device_id != dev_id || entry->frame_key != &frame ||
            !entry->last_round_valid) {
            continue;
        }
        if (static_cast<std::int64_t>(entry->last_round_frontier) !=
            static_cast<std::int64_t>(expected_frontier)) {
            return max_extent;
        }
        if (entry->prev_was_cond && entry->h_chosen_t != nullptr && *entry->h_chosen_t >= 2) {
            return std::min<std::uint32_t>(max_extent,
                                           static_cast<std::uint32_t>(*entry->h_chosen_t - 1));
        }
        if (entry->last_round_eff_extent > 0) {
            return std::min<std::uint32_t>(max_extent, entry->last_round_eff_extent);
        }
        return max_extent;
    }
    return max_extent;
}

} // namespace sinfer::family::detail::SINFER_FAMILY_RUNTIME_NS::schedule
