#include "family/impl/lora_gdn.h"
#include "targets/qwen4exp/impl/variant.h"

#include "family/impl/lora_hook.h"
#include "family/impl/dflash_profiles.h"
#include "family/impl/storage_workspace.h"
#include "ops/sparse_moe/shared.h"
#include "family/impl/moe/expert_cache.h"
#include "family/impl/moe/moe_routing.h"
#include "api/ops/attn_input_proj.h"
#include "api/ops/causal_conv1d_silu.h"
#include "api/ops/dflash2.h"
#include "api/ops/directional_ablate.h"
#include "api/ops/embedding.h"
#include "api/ops/gdn_gating.h"
#include "api/ops/gdn_gating_proj.h"
#include "api/ops/gdn_input_proj.h"
#include "api/ops/hyper_connection.h"
#include "ops/gdn_input_proj/gdn_projected_conv.h"
#include "api/ops/linear.h"
#include "api/ops/ngram_ple.h"
#include "api/ops/scatter.h"
#include "api/ops/sparse_moe.h"
#include "core/device.h"
#include "core/engine_context.h"
#include "ops/linear/bf16/bf16_cublaslt.h"
#include "ops/linear/fp8/w8_to_fp8_inplace.h"
#include "ops/linear/w8a8/w4fp4_plane.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <memory>
#include <string>
#include <string_view>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace sinfer::ops::detail {
void hyper_connection_combine_and_mix(const Tensor& block_output, const float* extra,
                                      const Tensor& combine_inject, Tensor& residual,
                                      const HyperConnectionWeights& weights, std::int32_t streams,
                                      float eps, Tensor& mixed, Tensor* inject_out,
                                      WorkspaceArena& workspace, cudaStream_t stream);
} // namespace sinfer::ops::detail

#define SINFER_FAMILY_VARIANT    ::sinfer::targets::qwen4exp::detail::Variant
#define SINFER_FAMILY_RUNTIME_NS qwen4exp_runtime
#include "family/impl/runtime/instantiate.h"

namespace sinfer::targets::qwen4exp::detail {
ops::SparseMoeGeometry moe_geometry(const family::TextGeometry& g) {
    return {.hidden = g.hidden, .experts = g.experts, .experts_per_token = g.experts_per_token,
            .intermediate = g.intermediate, .gating = ops::SparseMoeGating::SoftmaxTopK,
            .routed_scale = g.routed_scale, .shared_gated = true,
            .shared_intermediate = g.shared_intermediate};
}

namespace {

[[nodiscard]] bool prefill_a16_forced() noexcept {
    static const bool forced = [] {
        const char* raw = std::getenv("LUMENFOLD_QWEN4_PREFILL_A16");
        return raw != nullptr && raw[0] != '\0' && std::strcmp(raw, "0") != 0;
    }();
    return forced;
}

[[nodiscard]] bool decode_a8_enabled() noexcept {
    static const bool enabled = [] {
        const char* raw = std::getenv("LUMENFOLD_QWEN4_DECODE_A8");
        return raw != nullptr && raw[0] != '\0' && std::strcmp(raw, "0") != 0;
    }();
    return enabled;
}

[[nodiscard]] bool decode_w8a8_enabled() noexcept {
    static const bool enabled = [] {
        const char* raw = std::getenv("LUMENFOLD_QWEN4_DECODE_W8A8");
        return raw == nullptr || raw[0] == '\0' || std::strcmp(raw, "0") != 0;
    }();
    return enabled;
}

[[nodiscard]] ops::LinearPolicy w8_policy(family::TextPhase phase,
                                          std::int32_t tokens = -1) noexcept {
    if (phase == family::TextPhase::Prefill) {
        return prefill_a16_forced() ? ops::LinearPolicy::A16Only : ops::LinearPolicy::AllowA8;
    }
    if (tokens >= 32) {
        return decode_w8a8_enabled() ? ops::LinearPolicy::AllowA8 : ops::LinearPolicy::A16Only;
    }
    if (tokens < 0 && decode_w8a8_enabled()) {
        return ops::LinearPolicy::AllowA8;
    }
    if (decode_a8_enabled() ||
        ops::detail::w8_prefill_quant_mode() == ops::detail::PrefillQuantMode::Fp4) {
        return ops::LinearPolicy::AllowA8;
    }
    return ops::LinearPolicy::A16Only;
}

[[nodiscard]] ops::LinearPolicy linear_policy(QType format, family::TextPhase phase,
                                              std::int32_t tokens = -1) noexcept {
    switch (format) {
    case QType::W8G32_F16S:
        return w8_policy(phase, tokens);
    case QType::FP8_E4M3FN_ROW_BF16S:
        return prefill_a16_forced() ? ops::LinearPolicy::A16Only : ops::LinearPolicy::AllowA8;
    case QType::FP8_E4M3FN_BLK128_F32S:
    case QType::FP8_E4M3FN_ROW_F32S:
        if (phase == family::TextPhase::Prefill) { return ops::LinearPolicy::AllowA8; }
        return (decode_w8a8_enabled() && (tokens < 0 || tokens >= 32))
                   ? ops::LinearPolicy::AllowA8
                   : ops::LinearPolicy::A16Only;
    case QType::NVFP4:
        return ops::LinearPolicy::AllowA4;
    default:
        return ops::LinearPolicy::A16Only;
    }
}

template <class Fn>
std::size_t w8_safe_capacity(QType format, family::TextPhase phase, bool check_fp8, Fn&& fn) {
    const ops::LinearPolicy runtime = linear_policy(format, phase);
    std::size_t bytes               = fn(format, runtime);
    if (format == QType::W8G32_F16S) {
        if (runtime != ops::LinearPolicy::AllowA8) {
            bytes = std::max(bytes, fn(format, ops::LinearPolicy::AllowA8));
        }
        if (check_fp8 && ops::detail::inplace_fp8_enabled()) {
            bytes = std::max(bytes, fn(QType::FP8_E4M3FN_ROW_BF16S, ops::LinearPolicy::A16Only));
            bytes = std::max(bytes, fn(QType::FP8_E4M3FN_ROW_BF16S, ops::LinearPolicy::AllowA8));
        }
    }
    return bytes;
}

// The mix hook of a block computes the inject gates its output projection scatters with. The
// family plans the hooks' scratch as transient, so the gates cannot live in the arena between
// the two calls; they use a small device buffer created before any graph capture, and travel
// through a thread-local handle rather than a family-visible parameter.
constexpr std::size_t kInjectScratchTokens  = 65536;
constexpr std::int32_t kCombineFuseMaxTokens = 256;
thread_local Tensor t_inject;
thread_local family::TextGeometry t_inject_geometry;
// The inject gates are handed from the mixer to the combine through this thread (the host
// partial through the device's expert cache), while the buffers they name belong to a device. One thread drives every stage of a
// pipeline, so a hand-off that crosses a stage boundary would add one device's expert output
// into another's residual. LUMENFOLD_CPU_MOE_VERIFY=1 checks that it never does.
thread_local int t_inject_device = -1;

struct PendingResidualCombine {
    bool active          = false;
    const void* residual = nullptr;
    std::int32_t tokens  = 0;
    Tensor block_output;
    Tensor inject;
};
thread_local PendingResidualCombine t_pending_combine;

[[nodiscard]] inline bool cpu_moe_verify() {
    static const bool on = std::getenv("LUMENFOLD_CPU_MOE_VERIFY") != nullptr;
    return on;
}

inline void check_device_handoff(const char* what, int produced_on) {
    if (!cpu_moe_verify() || produced_on < 0) { return; }
    int current = -1;
    cudaGetDevice(&current);
    if (current != produced_on) {
        std::fprintf(stderr,
                     "qwen4exp: %s was produced on device %d and is being consumed on device "
                     "%d\n",
                     what, produced_on, current);
    }
}

struct InjectScratch {
    std::unique_ptr<DeviceArena> storage;
    void* data                  = nullptr;
    std::size_t bytes           = 0;
    void* alt_inject            = nullptr;
    std::size_t alt_inject_bytes = 0;
    void* combine_data          = nullptr;
    std::int32_t combine_hidden = 0;
};

struct InjectRegistry {
    std::mutex mutex;
    std::unordered_map<std::uint64_t, InjectScratch> buffers;
};

InjectScratch& inject_scratch_for_current_device(std::int32_t streams) {
    auto& registry = ops::engine_slot<InjectRegistry>();
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    const std::lock_guard<std::mutex> lock(registry.mutex);
    return registry.buffers[(std::uint64_t(device) << 32U) | std::uint32_t(streams)];
}

// Asynchronous Layer-0 PLE prefetch buffer + non-blocking side stream per device. Created once at
// prewarm (before CUDA graph capture) so addresses stay stable for graph capture and replay.
constexpr std::int32_t kPlePrewarmTokens = 4096;

struct PlePrefetchDevice {
    std::mutex mutex;
    std::unique_ptr<DeviceArena> storage;
    void* rows_base              = nullptr;
    void* embedding_base         = nullptr;
    std::int32_t capacity_tokens = 0;
    std::int32_t heads           = 0;
    std::int32_t head_dim        = 0;
    cudaStream_t stream          = nullptr;
    cudaEvent_t fork_event       = nullptr;
    cudaEvent_t join_event       = nullptr;
    bool initialized             = false;

    ~PlePrefetchDevice() {
        if (join_event != nullptr) { (void)cudaEventDestroy(join_event); }
        if (fork_event != nullptr) { (void)cudaEventDestroy(fork_event); }
        if (stream != nullptr) { (void)cudaStreamDestroy(stream); }
    }
};

struct PlePrefetchRegistry {
    std::mutex mutex;
    std::unordered_map<int, std::unique_ptr<PlePrefetchDevice>> devices;
};

bool qwen4_l2_preload_enabled() noexcept {
    static const bool enabled = [] {
        const char* raw = std::getenv("LUMENFOLD_QWEN4_L2_PRELOAD");
        return raw != nullptr && raw[0] == '1' && raw[1] == '\0';
    }();
    return enabled;
}

struct MoeL2PreloadDevice {
    std::mutex mutex;
    cudaStream_t stream    = nullptr;
    cudaEvent_t fork_event = nullptr;
    cudaEvent_t join_event = nullptr;
    bool initialized       = false;

    ~MoeL2PreloadDevice() {
        if (join_event != nullptr) { (void)cudaEventDestroy(join_event); }
        if (fork_event != nullptr) { (void)cudaEventDestroy(fork_event); }
        if (stream != nullptr) { (void)cudaStreamDestroy(stream); }
    }
};

MoeL2PreloadDevice& moe_l2_preload_device() {
    static std::mutex reg_mutex;
    static std::unordered_map<int, std::unique_ptr<MoeL2PreloadDevice>> devices;
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    const std::lock_guard<std::mutex> lock(reg_mutex);
    auto& slot = devices[dev];
    if (!slot) { slot = std::make_unique<MoeL2PreloadDevice>(); }
    return *slot;
}

void ensure_moe_l2_preload_device(MoeL2PreloadDevice& dev) {
    const std::lock_guard<std::mutex> lock(dev.mutex);
    if (dev.initialized) { return; }
    int prio_lo = 0, prio_hi = 0;
    const bool has_prio =
        (cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi) == cudaSuccess) &&
        (prio_lo != prio_hi);
    if (!has_prio) { (void)cudaGetLastError(); }
    CUDA_CHECK(has_prio
                   ? cudaStreamCreateWithPriority(&dev.stream, cudaStreamNonBlocking, prio_hi)
                   : cudaStreamCreateWithFlags(&dev.stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&dev.fork_event, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&dev.join_event, cudaEventDisableTiming));
    dev.initialized = true;
}

struct PlePrefetchFlight {
    int device             = -1;
    std::int32_t tokens    = 0;
    std::int32_t heads     = 0;
    std::int32_t head_dim  = 0;
    void* embedding_base   = nullptr;
    cudaEvent_t join_event = nullptr;
    bool active            = false;
};
thread_local PlePrefetchFlight t_ple_flight;

std::size_t align_ple_bytes(std::size_t bytes) {
    return (bytes + 255) / 256 * 256;
}

PlePrefetchDevice& ple_prefetch_for_device(int device) {
    auto& registry = ops::engine_slot<PlePrefetchRegistry>();
    const std::lock_guard<std::mutex> lock(registry.mutex);
    auto& slot = registry.devices[device];
    if (!slot) { slot = std::make_unique<PlePrefetchDevice>(); }
    return *slot;
}

void ensure_ple_prefetch_device(PlePrefetchDevice& dev, std::int32_t heads, std::int32_t head_dim) {
    const std::lock_guard<std::mutex> lock(dev.mutex);
    if (dev.initialized) { return; }
    const std::size_t rows_bytes =
        align_ple_bytes(static_cast<std::size_t>(heads) * kPlePrewarmTokens * sizeof(std::int32_t));
    const std::size_t embed_bytes =
        align_ple_bytes(static_cast<std::size_t>(heads) * head_dim * kPlePrewarmTokens * 2);
    dev.storage = std::make_unique<DeviceArena>(rows_bytes + embed_bytes);
    auto* base  = static_cast<std::byte*>(dev.storage->base());
    dev.rows_base       = base;
    dev.embedding_base  = base + rows_bytes;
    dev.capacity_tokens = kPlePrewarmTokens;
    dev.heads           = heads;
    dev.head_dim        = head_dim;
    {
        int prio_lo = 0, prio_hi = 0;
        const bool has_prio =
            (cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi) == cudaSuccess) &&
            (prio_lo != prio_hi);
        if (!has_prio) { (void)cudaGetLastError(); }
        CUDA_CHECK(has_prio
                       ? cudaStreamCreateWithPriority(&dev.stream, cudaStreamNonBlocking, prio_hi)
                       : cudaStreamCreateWithFlags(&dev.stream, cudaStreamNonBlocking));
    }
    CUDA_CHECK(cudaEventCreateWithFlags(&dev.fork_event, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&dev.join_event, cudaEventDisableTiming));
    dev.initialized = true;
}

std::vector<GraphExecutionProfile>
graph_profiles_through(std::uint32_t max_frontier, const std::vector<std::uint32_t>& ends) {
    std::vector<GraphExecutionProfile> out;
    std::uint32_t begin = 0;
    for (const std::uint32_t preferred_end : ends) {
        if (begin > max_frontier) { break; }
        const std::uint32_t end = std::min(preferred_end, max_frontier);
        out.push_back({begin, end});
        if (end == max_frontier) { return out; }
        begin = end + 1;
    }
    if (begin <= max_frontier) { out.push_back({begin, max_frontier}); }
    return out;
}

std::size_t round_up(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

// Debug parity dumps: LUMENFOLD_DUMP_RESIDUAL=<dir> writes the residual streams before
// every layer and the final mixed hidden state of the first forwards with at most 64 columns,
// as raw BF16 with a 16-byte header {magic, rows, columns, forward}. Synchronises the stream.
struct ResidualDump {
    std::string dir;
    int forward = 0;
    int limit   = 0;
};

ResidualDump& residual_dump() {
    static ResidualDump dump = [] {
        ResidualDump out;
        if (const char* raw = std::getenv("LUMENFOLD_DUMP_RESIDUAL"); raw != nullptr && *raw) {
            out.dir   = raw;
            out.limit = 2;
        }
        return out;
    }();
    return dump;
}

void dump_tensor(const Tensor& tensor, const std::string& name, int forward, cudaStream_t stream) {
    const std::size_t bytes = tensor.bytes();
    std::vector<std::byte> host(bytes);
    CUDA_CHECK(cudaMemcpyAsync(host.data(), tensor.data, bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const std::string path = residual_dump().dir + "/" + name + ".bin";
    FILE* file             = std::fopen(path.c_str(), "wb");
    if (file == nullptr) { return; }
    const std::int32_t header[4] = {0x52455344, tensor.ne[0], tensor.ne[1], forward};
    std::fwrite(header, sizeof(header), 1, file);
    std::fwrite(host.data(), 1, bytes, file);
    std::fclose(file);
}

// Layer 0's prologue marks the start of a forward; the layer index is kept for the
// per-block intermediate dumps of the first two layers.
int g_dump_layer = -1;
int g_dump_block = 0; // mixes seen in the current layer: 0 = mixer block, 1 = MLP block

void maybe_dump_layer(int layer, const Tensor& residual, cudaStream_t stream) {
    ResidualDump& dump = residual_dump();
    if (dump.dir.empty() || residual.ne[1] > 64) { return; }
    if (layer == 0) { dump.forward += 1; }
    g_dump_layer = layer;
    g_dump_block = 0;
    if (dump.forward > dump.limit) { return; }
    dump_tensor(residual, "f" + std::to_string(dump.forward) + "_layer" + std::to_string(layer),
                dump.forward, stream);
}

void maybe_dump_block(const char* tag, const Tensor& tensor, cudaStream_t stream) {
    ResidualDump& dump = residual_dump();
    if (dump.dir.empty() || tensor.ne[1] > 64 || dump.forward > dump.limit || g_dump_layer < 0 ||
        g_dump_layer > 1) {
        return;
    }
    dump_tensor(tensor,
                "f" + std::to_string(dump.forward) + "_L" + std::to_string(g_dump_layer) +
                    (g_dump_block == 0 ? "_mixer_" : "_mlp_") + tag,
                dump.forward, stream);
}

void maybe_dump_final(const Tensor& hidden, cudaStream_t stream) {
    ResidualDump& dump = residual_dump();
    if (dump.dir.empty() || hidden.ne[1] > 64 || dump.forward > dump.limit) { return; }
    dump_tensor(hidden, "f" + std::to_string(dump.forward) + "_final", dump.forward, stream);
}

std::size_t plane_bytes(std::int32_t rows, std::int32_t tokens, DType dtype) {
    return round_up(static_cast<std::size_t>(rows) * static_cast<std::size_t>(tokens) *
                    dtype_size(dtype));
}

std::size_t mix_capacity(const family::TextGeometry& g, std::int32_t first, std::int32_t last) {
    return ops::hyper_connection_mix_workspace_capacity_bytes(g.hc_streams, g.hidden, g.hc_low_rank, first,
                                                              last);
}

std::size_t projection_capacity(const family::TextGeometry& g, const std::string& name,
                                family::TextPhase phase, std::int32_t first,
                                std::int32_t last) {
    const auto& matrix = family::require_linear_storage(g, name);
    std::size_t peak = family::matrix_workspace(g, name, [&](QType format, int rows, int columns) {
        const bool check_fp8 = g.hidden == 2048;
        return w8_safe_capacity(format, phase, check_fp8, [&](QType qtype, ops::LinearPolicy policy) {
            return ops::linear_workspace_capacity_bytes(qtype, rows, columns, policy, first, last);
        });
    });
    // GGUF's GDN output columns are un-tiled by permuting the input on device.
    if (name.ends_with("gdn/output") && matrix.formats.front() != QType::W8G32_F16S) {
        peak += plane_bytes(matrix.columns, last, DType::BF16);
    }
    return peak;
}

std::size_t layer_projection_capacity(const family::TextGeometry& g, const char* suffix,
                                      family::WorkspaceLayers layers, family::TextPhase phase,
                                      int first, int last, bool fused = false) {
    const auto capacity = [&](const std::string& prefix) {
        const auto name = prefix + suffix;
        const auto& matrix = family::require_linear_storage(g, name);
        const auto temporary = fused && matrix.formats.front() == QType::W8G32_F16S
            ? plane_bytes(matrix.rows, last, DType::BF16) : 0;
        return temporary + projection_capacity(g, name, phase, first, last);
    };
    auto peak = family::text_layers_workspace(g, layers, capacity);
    if (g.mtp_layers && layers == family::WorkspaceLayers::Attention) {
        peak = std::max(peak, capacity("mtp/layer/"));
    }
    return peak;
}

// Mixes the residual streams into `hidden` and keeps the inject gates for the combine.
void flush_pending_combine(Tensor& residual, cudaStream_t stream) {
    if (!t_pending_combine.active) { return; }
    if (residual.data != t_pending_combine.residual || residual.ne[1] != t_pending_combine.tokens) {
        throw std::logic_error("qwen4exp: pending residual combine mismatched residual tensor");
    }
    ops::hyper_connection_combine(t_pending_combine.block_output, t_pending_combine.inject, residual,
                                  stream);
    t_pending_combine = {};
}

bool can_defer_combine_output(const family::TextGeometry& g, std::int32_t tokens) noexcept {
    if (tokens <= 0 || tokens > kCombineFuseMaxTokens || !residual_dump().dir.empty() ||
        cpu_moe_verify() || family::ExpertCache::pool_floor() != 0 || t_pending_combine.active ||
        t_inject.data == nullptr || t_inject.ne[1] != tokens) {
        return false;
    }
    const InjectScratch& scratch = inject_scratch_for_current_device(g.hc_streams);
    return scratch.combine_data != nullptr && scratch.alt_inject != nullptr &&
           scratch.combine_hidden == g.hidden;
}

Tensor alloc_combine_output(const family::TextGeometry& g, std::int32_t rows, std::int32_t tokens,
                            WorkspaceArena& workspace, bool& deferred) {
    deferred = rows == g.hidden && can_defer_combine_output(g, tokens);
    if (!deferred) { return workspace.alloc(DType::BF16, {rows, tokens}); }
    const InjectScratch& scratch = inject_scratch_for_current_device(g.hc_streams);
    return Tensor(scratch.combine_data, DType::BF16, {rows, tokens});
}

void mix_into(const family::TextGeometry& g, const Tensor& residual, const ops::HyperConnectionWeights& weights, Tensor& hidden,
              WorkspaceArena& workspace, cudaStream_t stream) {
    const std::int32_t tokens = residual.ne[1];
    const InjectScratch& scratch = inject_scratch_for_current_device(g.hc_streams);
    const std::size_t needed =
        static_cast<std::size_t>(g.hc_streams) * static_cast<std::size_t>(tokens) * sizeof(float);
    if (scratch.data == nullptr || needed > scratch.bytes) {
        throw std::logic_error("qwen4exp: inject scratch is missing or too small for this forward");
    }
    void* inject_ptr = scratch.data;
    if (t_pending_combine.active && t_pending_combine.inject.data == scratch.data &&
        scratch.alt_inject != nullptr && needed <= scratch.alt_inject_bytes) {
        inject_ptr = scratch.alt_inject;
    }
    Tensor inject(inject_ptr, DType::FP32, {g.hc_streams, tokens});
    if (t_pending_combine.active) {
        if (residual.data == t_pending_combine.residual && tokens == t_pending_combine.tokens) {
            ops::detail::hyper_connection_combine_and_mix(
                t_pending_combine.block_output, nullptr, t_pending_combine.inject,
                const_cast<Tensor&>(residual), weights, g.hc_streams, g.rms_epsilon, hidden,
                &inject, workspace, stream);
            t_pending_combine = {};
        } else {
            Tensor prev_residual(const_cast<void*>(t_pending_combine.residual), DType::BF16,
                                 {g.residual, t_pending_combine.tokens});
            ops::hyper_connection_combine(t_pending_combine.block_output, t_pending_combine.inject,
                                          prev_residual, stream);
            t_pending_combine = {};
            ops::hyper_connection_mix(residual, weights, g.hc_streams, g.rms_epsilon, hidden,
                                      &inject, workspace, stream);
        }
    } else {
        ops::hyper_connection_mix(residual, weights, g.hc_streams, g.rms_epsilon, hidden, &inject,
                                  workspace, stream);
    }
    t_inject = inject;
    t_inject_geometry = g;
    if (cpu_moe_verify()) { CUDA_CHECK(cudaGetDevice(&t_inject_device)); }
    maybe_dump_block("mixed", hidden, stream);
    maybe_dump_block("inject", inject, stream);
}

// Scatters a block output into the residual streams with the gates the mix kept.
void combine_into(const Tensor& block_output, Tensor& residual, cudaStream_t stream,
                  bool deferred = false) {
    const auto& g = t_inject_geometry;
    if (t_inject.data == nullptr || t_inject.ne[1] != residual.ne[1]) {
        throw std::logic_error("qwen4exp: combine without a matching mix");
    }
    if (deferred) {
        t_pending_combine = PendingResidualCombine{
            .active       = true,
            .residual     = residual.data,
            .tokens       = residual.ne[1],
            .block_output = block_output,
            .inject       = t_inject,
        };
        t_inject_device = -1;
        t_inject        = Tensor{};
        return;
    }
    if (family::ExpertCache::pool_floor() == 0) {
        ops::hyper_connection_combine(block_output, t_inject, residual, stream);
        g_dump_block += 1;
        check_device_handoff("the inject gates", t_inject_device);
        t_inject_device = -1;
        t_inject = Tensor{};
        return;
    }
    family::ExpertCache& cache = family::ExpertCache::for_current_device(
        moe_geometry(g), (g.layers + g.mtp_layers));
    cache.tick_combine();
    maybe_dump_block("blockout", block_output, stream);
    if (cache.has_pending_partial()) {
        // The host round's partial is added in the same pass that recombines the streams: the
        // cache joins the round (its done flag or the side stream's event) before the kernel.
        const float* partial = cache.wait_pending_partial(stream);
        ops::hyper_connection_combine(block_output, partial, t_inject, residual, stream);
        cache.finish_pending_partial(block_output, stream);
    } else {
        ops::hyper_connection_combine(block_output, t_inject, residual, stream);
    }
    maybe_dump_block("combined", residual, stream);
    g_dump_block += 1;
    check_device_handoff("the inject gates", t_inject_device);
    t_inject_device = -1;
    t_inject = Tensor{};
}

Tensor rows_of(const Tensor& fused, std::int32_t begin, std::int32_t count, WorkspaceArena& work,
               cudaStream_t stream) {
    Tensor out = work.alloc(DType::BF16, {count, fused.ne[1]});
    ops::extract_bf16_columns(fused, begin, out, stream);
    return out;
}

} // namespace

std::vector<GraphExecutionProfile> Variant::ordinary_graph_profiles(std::uint32_t capacity) {
    return graph_profiles_through(capacity - 1, {127, 511, 2047});
}

std::vector<GraphExecutionProfile> Variant::mtp_graph_profiles(std::uint32_t capacity,
                                                               std::uint32_t draft_window) {
    // The draft head's rounds are captured over the same visible-key bands the trunk uses,
    // shifted by the draft window: a verify round writes the window's keys before the head
    // reads them, so the head's envelope trails the trunk's by that much.
    if (draft_window == 0 || capacity == 0) { return {}; }
    std::vector<std::uint32_t> ends;
    for (const std::uint32_t visible_end : {128U, 512U, 2048U, 4096U, 8198U, 16390U, 32768U}) {
        if (visible_end >= 2 * draft_window) { ends.push_back(visible_end - 2 * draft_window); }
    }
    std::sort(ends.begin(), ends.end());
    ends.erase(std::unique(ends.begin(), ends.end()), ends.end());
    return graph_profiles_through(capacity - 1, ends);
}

std::vector<GraphExecutionProfile> Variant::dflash_graph_profiles(std::uint32_t capacity,
                                                                  std::uint32_t draft_window,
                                                                  std::uint32_t batch_size) {
    return family::dflash_graph_profiles(capacity, draft_window, batch_size);
}

namespace {

enum class DFlashTapMode : std::uint8_t { Mean, NormMean, NextMix, OutputHc, Stream0 };

DFlashTapMode qwen4exp_dflash_tap_mode() noexcept {
    static const DFlashTapMode tap_mode = [] {
        const char* raw = std::getenv("LUMENFOLD_QWEN4_DFLASH_TAP");
        if (raw == nullptr || raw[0] == '\0' || std::string_view(raw) == "next") {
            return DFlashTapMode::NextMix;
        }
        const std::string_view mode(raw);
        if (mode == "mean") { return DFlashTapMode::Mean; }
        if (mode == "norm_mean") { return DFlashTapMode::NormMean; }
        if (mode == "output_hc") { return DFlashTapMode::OutputHc; }
        if (mode == "stream0") { return DFlashTapMode::Stream0; }
        return DFlashTapMode::NextMix;
    }();
    return tap_mode;
}

} // namespace

bool Variant::dflash_tap_reuses_next_mix(const ModelView& model, int next_layer) noexcept {
    if (qwen4exp_dflash_tap_mode() != DFlashTapMode::NextMix) { return false; }
    const auto& g = model.geometry;
    if (next_layer <= 0 || next_layer >= g.layers) { return false; }
    // If PLE modifies residual in layer_prologue(next_layer) before mix_into, keep explicit tap.
    return !(g.ple_ngram > 0 && model.ple.layer == next_layer);
}

bool Variant::dflash_tap_reuses_output_mix(const ModelView& model) noexcept {
    (void)model;
    const DFlashTapMode mode = qwen4exp_dflash_tap_mode();
    return mode == DFlashTapMode::NextMix || mode == DFlashTapMode::OutputHc;
}

void Variant::dflash_feature(const ModelView& model, int layer, const Tensor& residual,
                             Tensor& hidden, WorkspaceArena& workspace, cudaStream_t stream) {
    flush_pending_combine(const_cast<Tensor&>(residual), stream);
    const auto& g               = model.geometry;
    const DFlashTapMode tap_mode = qwen4exp_dflash_tap_mode();
    if (tap_mode == DFlashTapMode::Mean) {
        ops::dflash_hc_mean_streams(residual, g.hc_streams, hidden, stream);
        return;
    }
    if (tap_mode == DFlashTapMode::Stream0) {
        const std::size_t row_bytes = static_cast<std::size_t>(g.hidden) * dtype_size(DType::BF16);
        CUDA_CHECK(cudaMemcpy2DAsync(hidden.data, hidden.nb[1], residual.data, residual.nb[1],
                                     row_bytes, static_cast<std::size_t>(residual.ne[1]),
                                     cudaMemcpyDeviceToDevice, stream));
        return;
    }
    const ops::HyperConnectionWeights* mix = &model.output_mix;
    const int next = layer + 1;
    if (tap_mode != DFlashTapMode::OutputHc && next >= 0 && next < g.layers) {
        const bool next_full = g.layer_attends(next);
        std::size_t idx = 0;
        for (int i = 0; i < next; ++i) {
            if (g.layer_attends(i) == next_full) { ++idx; }
        }
        mix = next_full ? &model.full_layers.at(idx).projection.mix
                        : &model.gdn_layers.at(idx).projection.mix;
    }
    if (tap_mode == DFlashTapMode::NormMean) {
        auto scope    = workspace.scope();
        Tensor normed = workspace.alloc(DType::BF16, {g.residual, residual.ne[1]});
        ops::hyper_connection_norm(residual, mix->norm, g.hc_streams, g.rms_epsilon, normed, stream);
        ops::dflash_hc_mean_streams(normed, g.hc_streams, hidden, stream);
        return;
    }
    ops::hyper_connection_mix(residual, *mix, g.hc_streams, g.rms_epsilon, hidden, nullptr,
                              workspace, stream);
}

// --- residual hooks ---------------------------------------------------------------------------

void Variant::embed_residual(const ModelView& model, const Tensor& ids, Tensor& residual,
                             WorkspaceArena& workspace, cudaStream_t stream) {
    const auto& g = model.geometry;
    // Transient: the broadcast consumes the embedding before anything else runs.
    auto scope                = workspace.scope();
    const std::int32_t tokens = residual.ne[1];
    Tensor embedded           = workspace.alloc(DType::BF16, {g.hidden, tokens});
    ops::embedding(ids, model.token_embedding, embedded, stream);
    ops::broadcast_streams(embedded, g.hc_streams, residual, stream);
}

void Variant::prepare_expert_split(const ModelView& model) {
    if (family::ExpertCache::pool_floor() == 0) { return; }
    const auto& g = model.geometry;
    family::ExpertCache& cache = family::ExpertCache::for_current_device(
        moe_geometry(g), (g.layers + g.mtp_layers));
    const auto prepare = [&](const auto& layers) {
        for (const auto& layer : layers) {
            const auto& payload = layer.post_mixer;
            if (payload.layer < 0 || payload.host_gate_up == nullptr) { continue; }
            cache.prepare_split(family::BankedMixture{payload.layer, g.layers + g.mtp_layers,
                &payload.op, payload.gate_up_planes, payload.down_planes,
                payload.host_gate_up, payload.host_down});
            return true;
        }
        return false;
    };
    if (!prepare(model.gdn_layers)) { (void)prepare(model.full_layers); }

}

void Variant::scatter_visual(const ModelView& model, const Tensor& visual, const Tensor& indices,
                             Tensor& residual, cudaStream_t stream) {
    ops::scatter_broadcast(visual, indices, residual, model.geometry.hc_streams, stream);
}

void Variant::flush_pending_residual_combine(Tensor& residual, cudaStream_t stream) {
    flush_pending_combine(residual, stream);
}

void Variant::clear_pending_residual_combine() noexcept {
    t_pending_combine = {};
    t_inject          = Tensor{};
    t_inject_device   = -1;
}

void Variant::prewarm_device_scratch(const family::TextGeometry& g) {
    InjectScratch& scratch = inject_scratch_for_current_device(g.hc_streams);
    if (scratch.data == nullptr) {
        const std::size_t inject_bytes = round_up(kInjectScratchTokens * g.hc_streams * sizeof(float));
        const std::size_t alt_bytes    = round_up(static_cast<std::size_t>(kCombineFuseMaxTokens) * g.hc_streams * sizeof(float));
        const std::size_t combine_bytes = round_up(static_cast<std::size_t>(kCombineFuseMaxTokens) * g.hidden * sizeof(std::uint16_t));
        scratch.bytes            = kInjectScratchTokens * g.hc_streams * sizeof(float);
        scratch.alt_inject_bytes = static_cast<std::size_t>(kCombineFuseMaxTokens) * g.hc_streams * sizeof(float);
        scratch.combine_hidden   = g.hidden;
        scratch.storage          = std::make_unique<DeviceArena>(inject_bytes + alt_bytes + combine_bytes);
        auto* base               = static_cast<std::byte*>(scratch.storage->base());
        scratch.data             = base;
        scratch.alt_inject       = base + inject_bytes;
        scratch.combine_data     = base + inject_bytes + alt_bytes;
    }
    if (g.ple_ngram > 0 && g.ple_heads() > 0 && g.ple_head_dim > 0) {
        int device = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        PlePrefetchDevice& dev = ple_prefetch_for_device(device);
        ensure_ple_prefetch_device(dev, g.ple_heads(), g.ple_head_dim);
    }
    if (qwen4_l2_preload_enabled()) {
        ensure_moe_l2_preload_device(moe_l2_preload_device());
    }
    if (family::ExpertCache::pool_floor() != 0) {
        (void)family::ExpertCache::for_current_device(moe_geometry(g), g.layers + g.mtp_layers);
    }
}

void Variant::final_residual_mix(const ModelView& model, const Tensor& residual, Tensor& hidden,
                                 WorkspaceArena& workspace, cudaStream_t stream) {
    const auto& g = model.geometry;
    if (t_pending_combine.active) {
        if (residual.data == t_pending_combine.residual && residual.ne[1] == t_pending_combine.tokens) {
            ops::detail::hyper_connection_combine_and_mix(
                t_pending_combine.block_output, nullptr, t_pending_combine.inject,
                const_cast<Tensor&>(residual), model.output_mix, g.hc_streams, g.rms_epsilon,
                hidden, nullptr, workspace, stream);
            t_pending_combine = {};
            maybe_dump_final(hidden, stream);
            return;
        }
        Tensor prev_residual(const_cast<void*>(t_pending_combine.residual), DType::BF16,
                             {g.residual, t_pending_combine.tokens});
        ops::hyper_connection_combine(t_pending_combine.block_output, t_pending_combine.inject,
                                      prev_residual, stream);
        t_pending_combine = {};
    }
    ops::hyper_connection_mix(residual, model.output_mix, g.hc_streams, g.rms_epsilon, hidden, nullptr,
                              workspace, stream);
    maybe_dump_final(hidden, stream);
}

void Variant::attention_norm(const Tensor& residual, const FullAttentionProjectionWeights& weights,
                             Tensor& hidden, WorkspaceArena& workspace, cudaStream_t stream) {
    const auto& g = weights.geometry;
    mix_into(g, residual, weights.mix, hidden, workspace, stream);
}

void Variant::post_mixer_norm(const Tensor& residual, const PostMixerWeights& weights,
                              Tensor& hidden, WorkspaceArena& workspace, cudaStream_t stream) {
    const auto& g = weights.geometry;
    mix_into(g, residual, weights.mix, hidden, workspace, stream);
}

void Variant::layer_prologue(const ModelView& model, int layer, Tensor& residual,
                             const family::detail::PrologueColumns& columns,
                             NgramPleStatePool* ple_state, WorkspaceArena& workspace,
                             cudaStream_t stream) {
    const auto& g = model.geometry;
    if (t_pending_combine.active &&
        (!residual_dump().dir.empty() || (g.ple_ngram > 0 && layer == model.ple.layer))) {
        flush_pending_combine(residual, stream);
    }
    maybe_dump_layer(layer, residual, stream);
    if (layer == 0) {
        t_ple_flight = {};
        if (g.ple_ngram > 0 && model.ple.layer > 0 && model.ple.op.key.qdata != nullptr &&
            model.ple.table.rows != nullptr && ple_state != nullptr && !ple_state->empty() &&
            residual_dump().dir.empty() && residual.ne[1] > 0) {
            int device = 0;
            CUDA_CHECK(cudaGetDevice(&device));
            cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
            CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
            PlePrefetchDevice& dev = ple_prefetch_for_device(device);
            if (!dev.initialized && capture == cudaStreamCaptureStatusNone) {
                ensure_ple_prefetch_device(dev, model.ple.hash.heads, model.ple.table.head_dim);
            }
            if (dev.initialized && dev.heads == model.ple.hash.heads &&
                dev.head_dim == model.ple.table.head_dim &&
                residual.ne[1] <= dev.capacity_tokens) {
                const std::int32_t tokens = residual.ne[1];
                ops::NgramPleColumns ple_columns{columns.ids, columns.segment_begin, columns.slots,
                                                 columns.segment_last};
                ops::NgramPleState state{ple_state->history, ple_state->conv_state,
                                         ple_state->history_snapshots, ple_state->conv_snapshots};
                Tensor rows(dev.rows_base, DType::I32, {model.ple.hash.heads, tokens});
                Tensor embedding(dev.embedding_base, DType::BF16,
                                 {model.ple.hash.heads * model.ple.table.head_dim, tokens});
                CUDA_CHECK(cudaEventRecord(dev.fork_event, stream));
                CUDA_CHECK(cudaStreamWaitEvent(dev.stream, dev.fork_event, 0));
                ops::ngram_ple_prefetch(ple_columns, model.ple.hash, model.ple.table, state, rows,
                                        embedding, dev.stream);
                CUDA_CHECK(cudaEventRecord(dev.join_event, dev.stream));
                t_ple_flight = PlePrefetchFlight{.device         = device,
                                                 .tokens         = tokens,
                                                 .heads          = model.ple.hash.heads,
                                                 .head_dim       = model.ple.table.head_dim,
                                                 .embedding_base = dev.embedding_base,
                                                 .join_event     = dev.join_event,
                                                 .active         = true};
            }
        }
        return;
    }
    if (layer != model.ple.layer) { return; }
    const PlePrefetchFlight flight = t_ple_flight;
    t_ple_flight = {};
    if (ple_state == nullptr || ple_state->empty()) {
        throw std::logic_error("qwen4exp: the PLE layer needs its state pool");
    }
    ops::NgramPleColumns ple_columns{columns.ids, columns.segment_begin, columns.slots,
                                     columns.segment_last};
    ops::NgramPleState state{ple_state->history, ple_state->conv_state,
                             ple_state->history_snapshots, ple_state->conv_snapshots};
    maybe_dump_block("ple_in", residual, stream);
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    if (flight.active && flight.device == device && flight.tokens == residual.ne[1] &&
        flight.heads == model.ple.hash.heads && flight.head_dim == model.ple.table.head_dim) {
        CUDA_CHECK(cudaStreamWaitEvent(stream, flight.join_event, 0));
        Tensor prefetched(flight.embedding_base, DType::BF16,
                          {model.ple.hash.heads * model.ple.table.head_dim, residual.ne[1]});
        ops::ngram_ple_forward_prefetched(residual, ple_columns, model.ple.hash, model.ple.table,
                                          model.ple.op, state, prefetched, g.hc_streams,
                                          g.ple_conv_kernel, g.ple_ngram, g.rms_epsilon, workspace,
                                          stream);
    } else {
        ops::ngram_ple_forward(residual, ple_columns, model.ple.hash, model.ple.table,
                               model.ple.op, state, g.hc_streams, g.ple_conv_kernel, g.ple_ngram,
                               g.rms_epsilon, workspace, stream);
    }
    maybe_dump_block("ple_out", residual, stream);
}

void Variant::debug_probe(const char* tag, const Tensor& tensor, std::int32_t /*layer_count*/, cudaStream_t stream) {
    ResidualDump& dump = residual_dump();
    if (dump.dir.empty() || dump.forward > dump.limit || g_dump_layer < 0 || g_dump_layer > 1) {
        return;
    }
    // Flatten to [ne0, rest] so the dump header describes the payload.
    const std::int64_t rest = tensor.numel() / tensor.ne[0];
    if (rest > 8192) { return; }
    Tensor flat = tensor.view({tensor.ne[0], static_cast<std::int32_t>(rest)});
    dump_tensor(flat,
                "f" + std::to_string(dump.forward) + "_L" + std::to_string(g_dump_layer) +
                    (g_dump_block == 0 ? "_mixer_" : "_mlp_") + tag,
                dump.forward, stream);
}

NgramPleStatePoolSpec Variant::ple_state_spec(const family::TextGeometry& g, std::int32_t slot_count) {
    return NgramPleStatePoolSpec{
        .history_tokens = g.ple_ngram - 1,
        .conv_history   = g.ple_conv_history(),
        .channels       = g.residual,
        .slot_count     = slot_count,
        .eos_token      = g.ple_eos_token,
    };
}

std::size_t Variant::layer_prologue_workspace_capacity_bytes(const family::TextGeometry& g, std::int32_t first,
                                                             std::int32_t last) {
    // The PLE forward and the transient embedding never overlap; reserve the larger.
    return std::max(g.ple_ngram ? ops::ngram_ple_workspace_capacity_bytes(g.hc_streams, g.hidden,
                                                            g.ple_embed(),
                                                            g.ple_heads(), first, last) : std::size_t{0},
                    plane_bytes(g.hidden, last, DType::BF16));
}

// --- projections -------------------------------------------------------------------------------

void Variant::attention_projection(const Tensor& hidden,
                                   const FullAttentionProjectionWeights& weights, Tensor& query,
                                   Tensor& gate, Tensor& key, Tensor& value,
                                   family::TextPhase phase, WorkspaceArena& workspace,
                                   cudaStream_t stream) {
    ops::attn_input_proj(hidden, weights.query_key_gate_value, query, gate, key, value,
                         linear_policy(weights.query_key_gate_value.qtype, phase, hidden.ne[1]),
                         workspace, stream);
    family::apply_lora_qkv(weights.query_key_gate_value, hidden, query, key, value, stream);
    family::apply_lora(weights.query_key_gate_value, family::kAttentionGatePort, hidden, gate, stream);
}

void Variant::attention_output_projection(const Tensor& attention, const Weight& weight,
                                          Tensor& residual, family::TextPhase phase,
                                          WorkspaceArena& workspace, cudaStream_t stream) {
    auto scope     = workspace.scope();
    bool deferred  = false;
    Tensor output  = alloc_combine_output(t_inject_geometry, weight.n, attention.ne[1], workspace, deferred);
    ops::linear(attention, weight, output, linear_policy(weight.qtype, phase, attention.ne[1]),
                workspace, stream);
    // Before the hyper-connection combine: the delta belongs to o_proj's output,
    // and the combine is what distributes it across the residual streams.
    family::apply_lora(weight, 3, attention, output, stream);
    combine_into(output, residual, stream, deferred);
}

// ---------------------------------------------------------------------------------------------
// NextN draft head
//
// The head folds the next token's embedding into the trunk's wide residual, runs one trunk
// block over it, and collapses the result with its own mixer before reusing the trunk's LM
// head. The block is the family's business -- it is an ordinary layer and the family runs it
// with the trunk's own mixer. These two are what is the head's own.
// ---------------------------------------------------------------------------------------------

const FullAttentionWeights& Variant::mtp_block(const ModelView& model) {
    if (!model.mtp_head.present) {
        throw std::logic_error("qwen4exp: the draft head's block is not resident");
    }
    return model.mtp_block;
}

void Variant::mtp_fold(const ModelView& model, const Tensor& embedding, const Tensor& hidden,
                       Tensor& residual, WorkspaceArena& workspace, cudaStream_t stream) {
    const auto& g = model.geometry;
    const MtpHeadWeights& head = model.mtp_head;
    if (!head.present) { throw std::logic_error("qwen4exp: the draft head is not resident"); }
    const std::int32_t tokens = embedding.ne[1];
    auto scope = workspace.scope();

    // The two inputs, each under its own norm. `hidden` is the wide residual, so its norm is
    // per stream -- the same first line the layer mixers run.
    Tensor e = workspace.alloc(DType::BF16, {g.hidden, tokens});
    Tensor h = workspace.alloc(DType::BF16, {g.residual, tokens});
    ops::rmsnorm(embedding, head.embedding_norm, g.rms_epsilon, false, e, stream);
    ops::hyper_connection_norm(hidden, head.hidden_norm, g.hc_streams, g.rms_epsilon, h, stream);

    // One matmul over [e; h_s] per stream. The pack puts the stream fastest, so the result
    // read as [kHcWidth, tokens] is already stream-major within each column.
    Tensor packed = workspace.alloc(DType::BF16, {2 * g.hidden, g.hc_streams * tokens});
    ops::mtp_pack_fc_input_streams(e, h, g.hc_streams, packed, stream);
    Tensor folded = residual.view({g.hidden, g.hc_streams * tokens});
    const std::int32_t fold_cols = g.hc_streams * tokens;
    const auto fold_phase =
        fold_cols >= 32 ? family::TextPhase::Prefill : family::TextPhase::Verify;
    ops::linear(packed, head.input_projection, folded,
                linear_policy(head.input_projection.qtype, fold_phase, fold_cols), workspace,
                stream);
}

void Variant::mtp_collapse(const ModelView& model, const Tensor& residual, Tensor& hidden,
                           WorkspaceArena& workspace, cudaStream_t stream) {
    const auto& g = model.geometry;
    const MtpHeadWeights& head = model.mtp_head;
    if (!head.present) { throw std::logic_error("qwen4exp: the draft head is not resident"); }
    ops::hyper_connection_mix(residual, head.head_mix, g.hc_streams, g.rms_epsilon, hidden, nullptr, workspace,
                              stream);
}

void Variant::mtp_select_attention_column(std::int32_t column) {
    t_inject = t_inject.slice(1, column, 1);
}

std::size_t Variant::mtp_fold_workspace_capacity_bytes(const family::TextGeometry& g,
                                                       std::int32_t first, std::int32_t last) {
    if (first <= 0 || last < first) {
        throw std::invalid_argument("qwen4exp: draft-head token interval is empty");
    }
    const auto plane = [&](std::int32_t rows, std::int32_t columns) {
        return plane_bytes(rows, columns, DType::BF16);
    };
    return plane(g.hidden, last) + plane(g.residual, last) + plane(2 * g.hidden, g.hc_streams * last) +
           projection_capacity(g, "mtp/input_projection", family::TextPhase::Prefill,
                               g.hc_streams * first, g.hc_streams * last);
}

std::size_t Variant::mtp_collapse_workspace_capacity_bytes(const family::TextGeometry& g,
                                                           std::int32_t first, std::int32_t last) {
    return mix_capacity(g, first, last);
}

void Variant::mtp_attention_projection(const Tensor&, const MtpAttentionProjectionWeights&,
                                       Tensor&, Tensor&, Tensor&, Tensor&, WorkspaceArena&,
                                       cudaStream_t) {
    // The head's block is a trunk block; the family runs it through the trunk's own mixer, so
    // the fixed draft-tail projections are never reached. See `mtp_block_is_trunk_layer`.
    throw std::logic_error("qwen4exp: the draft head runs the trunk's block, not this path");
}

void Variant::mtp_kv_projection(const Tensor&, const MtpAttentionProjectionWeights&, Tensor&,
                                Tensor&, WorkspaceArena&, cudaStream_t) {
    throw std::logic_error("qwen4exp: MTP is not served");
}

void Variant::mtp_q_gate_projection(const Tensor&, const MtpAttentionProjectionWeights&, Tensor&,
                                    Tensor&, WorkspaceArena&, cudaStream_t) {
    throw std::logic_error("qwen4exp: MTP is not served");
}

void Variant::gdn_input_projection(const Tensor& hidden, const GdnProjectionWeights& weights,
                                   Tensor& qkv, Tensor& output_gate, family::TextPhase phase,
                                   WorkspaceArena& workspace, cudaStream_t stream) {
    const auto& g = weights.geometry;
    const std::int32_t tokens = static_cast<std::int32_t>(hidden.ne[1] * hidden.ne[2]);
    Tensor flat_hidden        = hidden.view({g.hidden, tokens});
    Tensor qkv_flat           = qkv.view({g.convolution_dim(), tokens});
    Tensor gate_flat          = output_gate.view({g.value_dim(), tokens});
    const ops::LinearPolicy policy = linear_policy(weights.query_key_value_z.qtype, phase, tokens);
    if (residual_dump().dir.empty()) {
        ops::gdn_input_proj(flat_hidden, weights.query_key_value_z, qkv_flat, gate_flat, policy,
                            workspace, stream);
    } else if (weights.query_key_value_z.layout == QuantLayout::GgmlBlocks) {
        auto scope = workspace.scope();
        ops::linear_projections(flat_hidden, {
            {weights.query_key_value_z, qkv_flat, policy, 0},
            {weights.query_key_value_z, gate_flat, policy, g.convolution_dim()},
        }, &workspace, stream);
    } else {
        auto scope = workspace.scope();
        Tensor fused = workspace.alloc(DType::BF16, {(g.convolution_dim() + g.value_dim()), tokens});
        ops::linear(flat_hidden, weights.query_key_value_z, fused, policy, workspace, stream);
        maybe_dump_block("gdn_fused", fused, stream);
        ops::extract_bf16_columns(fused, 0, qkv_flat, stream);
        ops::extract_bf16_columns(fused, g.convolution_dim(), gate_flat, stream);
    }
    family::apply_lora_gdn_input(weights, flat_hidden, qkv_flat, gate_flat, stream);
}

void Variant::gdn_input_projection_snapshot(
    const Tensor& hidden, const GdnProjectionWeights& weights, const Tensor& conv_weight,
    Tensor& conv_states, const Tensor& valid_columns, const Tensor& initial_slot,
    const Tensor& snapshot_base_slot, Tensor& query, Tensor& key, Tensor& value,
    Tensor& output_gate, family::TextPhase phase, WorkspaceArena& workspace,
    cudaStream_t stream) {
    const auto& g = weights.geometry;
    const std::int32_t width = hidden.ne[1];
    const std::int32_t batch = hidden.ne[2];
    if (!family::gdn_lora_input_bound(weights) && residual_dump().dir.empty() && batch > 0 &&
        batch <= kMaximumBatchColumns && (batch == 1 || width <= 16)) {
        const ops::LinearPolicy policy =
            linear_policy(weights.query_key_value_z.qtype, phase, width * batch);
        auto leaf_scope = workspace.scope();
        const std::size_t leaf_bytes = ops::gdn_input_proj_conv_snapshot_workspace_capacity_bytes(
            weights.query_key_value_z.qtype, weights.query_key_value_z.n,
            weights.query_key_value_z.k, policy, batch, width, width);
        WorkspaceArena leaf_workspace(leaf_bytes > 0 ? workspace.alloc_bytes(leaf_bytes) : DeviceSpan{});
        Tensor output_gate_view = output_gate.view({g.value_dim(), width, batch});
        ops::gdn_input_proj_conv_snapshot(
            hidden, weights.query_key_value_z, conv_weight, conv_states, valid_columns,
            initial_slot, snapshot_base_slot, query, key, value, output_gate_view, policy,
            leaf_workspace, stream);
        return;
    }
    auto scope               = workspace.scope();
    const std::int32_t tokens = width * batch;
    Tensor projected = workspace.alloc(DType::BF16, {g.convolution_dim(), width, batch});
    gdn_input_projection(hidden, weights, projected, output_gate, phase, workspace, stream);
    Tensor convolved = workspace.alloc(DType::BF16, {g.convolution_dim(), width, batch});
    ops::causal_conv1d_silu_snapshot(projected, conv_weight, conv_states, valid_columns,
                                     initial_slot, snapshot_base_slot, convolved, stream);
    Tensor convolved_flat = convolved.view({g.convolution_dim(), tokens});
    maybe_dump_block("gdn_conv", convolved_flat, stream);
    Tensor query_flat     = query.view({g.key_dim(), tokens});
    Tensor key_flat       = key.view({g.key_dim(), tokens});
    Tensor value_flat     = value.view({g.value_dim(), tokens});
    ops::extract_bf16_columns(convolved_flat, 0, query_flat, stream);
    ops::extract_bf16_columns(convolved_flat, g.key_dim(), key_flat, stream);
    ops::extract_bf16_columns(convolved_flat, 2 * g.key_dim(), value_flat, stream);
}

void Variant::gdn_input_projection_record(const Tensor& hidden,
                                          const GdnProjectionWeights& weights,
                                          const Tensor& conv_weight, const Tensor& conv_states,
                                          const Tensor& valid_columns, const Tensor& initial_slots,
                                          Tensor& conv_record, Tensor& query, Tensor& key,
                                          Tensor& value, Tensor& output_gate,
                                          family::TextPhase phase, WorkspaceArena& workspace,
                                          cudaStream_t stream) {
    const auto& g = weights.geometry;
    const std::int32_t width = hidden.ne[1];
    const std::int32_t batch = hidden.ne[2];
    if (!family::gdn_lora_input_bound(weights) && residual_dump().dir.empty() && batch > 0 &&
        batch <= kMaximumBatchColumns && width >= 2 && width <= 16) {
        const ops::LinearPolicy policy =
            linear_policy(weights.query_key_value_z.qtype, phase, width * batch);
        auto leaf_scope = workspace.scope();
        const std::size_t leaf_bytes = ops::gdn_input_proj_conv_record_workspace_capacity_bytes(
            weights.query_key_value_z.qtype, weights.query_key_value_z.n,
            weights.query_key_value_z.k, policy, batch, width, width,
            /*strided_conv_record=*/!conv_record.is_contiguous());
        WorkspaceArena leaf_workspace(leaf_bytes > 0 ? workspace.alloc_bytes(leaf_bytes) : DeviceSpan{});
        Tensor output_gate_view = output_gate.view({g.value_dim(), width, batch});
        ops::gdn_input_proj_conv_record(
            hidden, weights.query_key_value_z, conv_weight, conv_states, valid_columns,
            initial_slots, conv_record, query, key, value, output_gate_view, policy, leaf_workspace,
            stream);
        return;
    }
    // A speculative round records the pre-convolution projection instead of advancing the
    // convolution state: a rejected draft replays the scan from the record, so the recurrent
    // state is never rolled back, only re-derived. The projection is the layer's own; the
    // convolution tail is the family's, the same one the fused profiles compose with.
    if (!conv_record.is_contiguous()) {
        auto scope = workspace.scope();
        Tensor projected =
            workspace.alloc(DType::BF16, {conv_record.ne[0], hidden.ne[1], hidden.ne[2]});
        gdn_input_projection(hidden, weights, projected, output_gate, phase, workspace, stream);
        ops::detail::gdn_projected_conv_record_scatter_launch(
            projected, conv_record, conv_weight, conv_states, valid_columns, initial_slots, query,
            key, value, stream);
        return;
    }
    gdn_input_projection(hidden, weights, conv_record, output_gate, phase, workspace, stream);
    ops::detail::gdn_projected_conv_record_launch(conv_record, conv_weight, conv_states,
                                                  valid_columns, initial_slots, query, key, value,
                                                  stream);
}

void Variant::gdn_output_projection(const Tensor& hidden, const Weight& weight, Tensor& residual,
                                    family::TextPhase phase, WorkspaceArena& workspace,
                                    cudaStream_t stream) {
    auto scope    = workspace.scope();
    bool deferred = false;
    Tensor output = alloc_combine_output(t_inject_geometry, weight.n, hidden.ne[1], workspace, deferred);
    maybe_dump_block("gdn_final", hidden, stream);
    ops::linear(hidden, weight, output, linear_policy(weight.qtype, phase, hidden.ne[1]),
                workspace, stream);
    maybe_dump_block("gdn_out", output, stream);
    family::apply_lora(weight, family::kGdnOutputPort, hidden, output, stream);
    combine_into(output, residual, stream, deferred);
}

void Variant::gdn_norm_control_projection(const Tensor& residual, const Tensor&, float,
                                          const GdnProjectionWeights& weights, Tensor& hidden,
                                          Tensor& gates, Tensor& beta, WorkspaceArena& workspace,
                                          cudaStream_t stream) {
    const auto& g = weights.geometry;
    mix_into(g, residual, weights.mix, hidden, workspace, stream);
    if (!family::lora_bound(weights.a_b_projection, family::kGdnAPort) &&
        !family::lora_bound(weights.a_b_projection, family::kGdnBPort) &&
        !ops::lora_active() && residual_dump().dir.empty()) {
        // BF16_CTRL uses the fused `gdn_control_gating` kernel by default for decode/verify
        // (`hidden.ne[1] <= 127`) to eliminate 30 tiny launches per layer; `LUMENFOLD_GDN_CTRL_FUSED=0`
        // restores the unfused split-K `gdn_gating_proj` dispatch.
        static const bool force_fused_ctrl = [] {
            const char* raw = std::getenv("LUMENFOLD_GDN_CTRL_FUSED");
            return raw == nullptr || *raw == '\0' || std::atoi(raw) != 0;
        }();
        if (weights.a_b_projection.qtype == QType::W8G32_F16S ||
            (force_fused_ctrl && hidden.ne[1] <= 127)) {
            ops::gdn_control_gating(hidden, weights.a_b_projection, weights.a_log, weights.dt_bias,
                                    gates, beta, stream);
        } else {
            ops::gdn_gating_proj(hidden, weights.a_b_projection, weights.a_log, weights.dt_bias,
                                 workspace, gates, beta, stream);
        }
        return;
    }
    auto scope                = workspace.scope();
    const std::int32_t tokens = hidden.ne[1];
    const std::int32_t heads  = g.gdn_value_heads;
    Tensor ab                 = workspace.alloc(DType::BF16, {2 * heads, tokens});
    ops::detail::bf16_cublaslt_gemm(weights.a_b_projection, hidden, ab, stream);
    Tensor a = rows_of(ab, 0, heads, workspace, stream);
    Tensor b = rows_of(ab, heads, heads, workspace, stream);
    family::apply_lora(weights.a_b_projection, family::kGdnAPort, hidden, a, stream);
    family::apply_lora(weights.a_b_projection, family::kGdnBPort, hidden, b, stream);
    ops::lora_auto_bias(weights.dt_bias, a, stream);
    ops::gdn_gating(a, b, weights.a_log, weights.dt_bias, gates, beta, stream);
    maybe_dump_block("gdn_ab", ab, stream);
    maybe_dump_block("gdn_g", gates, stream);
    maybe_dump_block("gdn_beta", beta, stream);
}


const char* cvec_dump_dir() noexcept {
    static const char* const dir = []() -> const char* {
        const char* raw = std::getenv("LUMENFOLD_QWEN4_CVEC_DUMP_DIR");
        return (raw != nullptr && raw[0] != '\0') ? raw : nullptr;
    }();
    return dir;
}

void maybe_dump_cvec_residual(int layer, int hc_streams, int hidden, const Tensor& residual,
                              cudaStream_t stream) {
    const char* dir = cvec_dump_dir();
    if (dir == nullptr || layer < 0 || layer >= 40 || residual.ne[1] <= 1) { return; }
    static std::mutex dump_mutex;
    static int req_idx = -1;
    static int last_layer = 999999;
    std::lock_guard<std::mutex> lock(dump_mutex);
    if (layer <= last_layer) { ++req_idx; }
    last_layer = layer;
    const std::int32_t tokens = residual.ne[1];
    const std::size_t col_elems = static_cast<std::size_t>(hc_streams) * static_cast<std::size_t>(hidden);
    const std::size_t col_bytes = col_elems * sizeof(std::uint16_t);
    std::vector<std::uint16_t> host_bf16(col_elems);
    const std::byte* src = static_cast<const std::byte*>(residual.data) +
                           static_cast<std::size_t>(tokens - 1) * static_cast<std::size_t>(residual.nb[1]);
    CUDA_CHECK(cudaMemcpyAsync(host_bf16.data(), src, col_bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<float> avg(static_cast<std::size_t>(hidden), 0.0F);
    const float inv_hc = 1.0F / static_cast<float>(hc_streams);
    for (int s = 0; s < hc_streams; ++s) {
        for (int j = 0; j < hidden; ++j) {
            const std::uint32_t bits = static_cast<std::uint32_t>(
                host_bf16[static_cast<std::size_t>(s) * static_cast<std::size_t>(hidden) + static_cast<std::size_t>(j)]) << 16U;
            float val = 0.0F;
            std::memcpy(&val, &bits, sizeof(val));
            avg[static_cast<std::size_t>(j)] += val;
        }
    }
    for (float& x : avg) { x *= inv_hc; }
    char fn[512];
    std::snprintf(fn, sizeof(fn), "%s/req_%04d.f32", dir, req_idx);
    std::FILE* fp = std::fopen(fn, layer == 0 ? "wb" : "r+b");
    if (fp != nullptr) {
        std::fseek(fp, static_cast<long>(static_cast<std::size_t>(layer) * static_cast<std::size_t>(hidden) * sizeof(float)), SEEK_SET);
        std::fwrite(avg.data(), sizeof(float), static_cast<std::size_t>(hidden), fp);
        std::fclose(fp);
    }
}

void Variant::post_mixer(const Tensor& hidden, const PostMixerWeights& weights, Tensor& residual,
                         family::TextPhase phase, WorkspaceArena& workspace, cudaStream_t stream) {
    const auto& g = weights.geometry;
    auto scope                = workspace.scope();
    const std::int32_t tokens = hidden.ne[1];
    // Device-resident MoE overwrites `output` via SparseMoeEpilogue::Overwrite; only offloaded
    // ExpertCache still accumulates into a zeroed scratch buffer.
    const bool has_ablation =
        (weights.ablation_vector.data != nullptr && weights.ablation_strength != 0.0F);
    const bool want_cvec_dump = (cvec_dump_dir() != nullptr && phase == family::TextPhase::Prefill && tokens > 1);
    bool deferred = false;
    Tensor output = (weights.host_gate_up != nullptr || has_ablation || want_cvec_dump)
                        ? workspace.alloc(DType::BF16, {g.hidden, tokens})
                        : alloc_combine_output(g, g.hidden, tokens, workspace, deferred);
    if (weights.host_gate_up != nullptr) {
        CUDA_CHECK(cudaMemsetAsync(output.data, 0, output.bytes(), stream));
        auto& cache = family::ExpertCache::for_current_device(moe_geometry(g), g.layers + g.mtp_layers);
        // Routed experts come from the device slot pool, and the misses the split hands the
        // host come back as a partial the combine adds (family/impl/moe/expert_cache.h).
        cache.run(family::BankedMixture{weights.layer, (g.layers + g.mtp_layers), &weights.op,
                                        weights.gate_up_planes, weights.down_planes,
                                        weights.host_gate_up, weights.host_down},
                  hidden, output, workspace, stream);
    } else {
        const ops::SparseMoeRouting routing = family::moe_routing(phase);
        const DeviceSpan storage = workspace.alloc_bytes(ops::sparse_moe_workspace_capacity_bytes(
            ops::sparse_moe_geometry(weights.op), weights.op.routed_gate_up.qtype,
            weights.op.routed_down.qtype, tokens, tokens, routing, ops::detail::native_shared(weights.op)));
        WorkspaceArena leaf(storage);
        bool preload_forked          = false;
        MoeL2PreloadDevice* l2_dev   = nullptr;
        if (qwen4_l2_preload_enabled() && tokens <= 8 &&
            weights.next_preload_ptr != nullptr && weights.next_preload_bytes >= 65536U) {
            MoeL2PreloadDevice& cand = moe_l2_preload_device();
            if (cand.initialized) {
                l2_dev = &cand;
                CUDA_CHECK(cudaEventRecord(l2_dev->fork_event, stream));
                CUDA_CHECK(cudaStreamWaitEvent(l2_dev->stream, l2_dev->fork_event, 0));
                ops::detail::l2_preload_launch(weights.next_preload_ptr, weights.next_preload_bytes,
                                               8, l2_dev->stream);
                preload_forked = true;
            }
        }
        try {
            ops::sparse_moe(hidden, weights.op, ops::SparseMoeEpilogue::Overwrite, output, leaf,
                            stream, ops::SparseMoeRoundHook{}, routing);
        } catch (...) {
            if (preload_forked && l2_dev != nullptr) {
                (void)cudaEventRecord(l2_dev->join_event, l2_dev->stream);
                (void)cudaStreamWaitEvent(stream, l2_dev->join_event, 0);
            }
            throw;
        }
        if (preload_forked && l2_dev != nullptr) {
            CUDA_CHECK(cudaEventRecord(l2_dev->join_event, l2_dev->stream));
            CUDA_CHECK(cudaStreamWaitEvent(stream, l2_dev->join_event, 0));
        }
    }
    combine_into(output, residual, stream, deferred);
    if (want_cvec_dump) {
        maybe_dump_cvec_residual(weights.layer, g.hc_streams, g.hidden, residual, stream);
    }
    if (has_ablation) {
        Tensor flat_res = residual.view({g.hidden, g.hc_streams * tokens});
        ops::directional_ablate_inplace(flat_res, weights.ablation_vector,
                                        weights.ablation_strength, stream);
    }
}

void Variant::mtp_post_mixer(const Tensor&, const MtpPostMixerWeights&, Tensor&, WorkspaceArena&,
                             cudaStream_t) {
    throw std::logic_error("qwen4exp: MTP is not served");
}

// --- workspace capacities ----------------------------------------------------------------------

std::size_t Variant::mtp_attention_projection_workspace_capacity_bytes(const family::TextGeometry&, std::int32_t, std::int32_t) {
    return 0;
}

std::size_t Variant::mtp_kv_projection_workspace_capacity_bytes(const family::TextGeometry&, std::int32_t, std::int32_t) {
    return 0;
}

std::size_t Variant::mtp_q_gate_projection_workspace_capacity_bytes(const family::TextGeometry&, std::int32_t, std::int32_t) {
    return 0;
}

std::size_t Variant::attention_projection_workspace_capacity_bytes(const family::TextGeometry& g, WeightsProfile,
                                                                   family::TextPhase phase,
                                                                   std::int32_t first,
                                                                   std::int32_t last) {
    const auto cap = [&](const std::string& prefix) {
        return family::matrix_workspace(
            g, prefix + "attention/query_key_gate_value", [&](QType format, int rows, int columns) {
                const bool check_fp8 = g.hidden == 2048 &&
                                       ((rows == 9216 && columns == 2048) ||
                                        (rows == 14336 && columns == 5120));
                return w8_safe_capacity(
                    format, phase, check_fp8, [&](QType qtype, ops::LinearPolicy policy) {
                        return ops::attn_input_proj_workspace_capacity_bytes(qtype, rows, columns,
                                                                             policy, first, last);
                    });
            });
    };
    std::size_t peak = family::text_layers_workspace(g, family::WorkspaceLayers::Attention, cap);
    if (g.mtp_layers) { peak = std::max(peak, cap("mtp/layer/")); }
    // The mix hook's planes live in the same mixer scope as the projection.
    return mix_capacity(g, first, last) + peak;
}

std::size_t Variant::attention_output_projection_workspace_capacity_bytes(const family::TextGeometry& g, WeightsProfile,
                                                                          family::TextPhase phase,
                                                                          std::int32_t first,
                                                                          std::int32_t last) {
    return plane_bytes(g.hidden, last, DType::BF16) +
           layer_projection_capacity(g, "attention/output", family::WorkspaceLayers::Attention,
                                     phase, first, last);
}

std::size_t Variant::gdn_input_projection_workspace_capacity_bytes(const family::TextGeometry& g, WeightsProfile,
                                                                   family::TextPhase phase,
                                                                   std::int32_t first,
                                                                   std::int32_t last) {
    const std::size_t fused_peak = family::text_layers_workspace(
        g, family::WorkspaceLayers::Linear, [&](const std::string& prefix) {
            return family::matrix_workspace(
                g, prefix + "gdn/query_key_value_z", [&](QType format, int rows, int columns) {
                    const bool check_fp8 = g.hidden == 2048 &&
                                           ((rows == 12288 && columns == 2048) ||
                                            (rows == 16384 && columns == 5120));
                    return w8_safe_capacity(
                        format, phase, check_fp8, [&](QType qtype, ops::LinearPolicy policy) {
                            return ops::gdn_input_proj_workspace_capacity_bytes(qtype, rows, columns,
                                                                                policy, first, last);
                        });
                });
        });
    if (residual_dump().dir.empty()) { return fused_peak; }
    return std::max(
        fused_peak,
        layer_projection_capacity(g, "gdn/query_key_value_z", family::WorkspaceLayers::Linear,
                                  phase, first, last, true));
}

std::size_t Variant::gdn_input_projection_snapshot_workspace_capacity_bytes(const family::TextGeometry& g, WeightsProfile profile, family::TextPhase phase, std::int32_t batch_size,
    std::int32_t min_width, std::int32_t max_width) {
    const std::int32_t tokens = batch_size * max_width;
    std::size_t peak = 2 * plane_bytes(g.convolution_dim(), tokens, DType::BF16) +
                       gdn_input_projection_workspace_capacity_bytes(
                           g, profile, phase, batch_size * min_width, tokens);
    if (batch_size > 0 && batch_size <= kMaximumBatchColumns &&
        (batch_size == 1 || max_width <= 16)) {
        const std::size_t fused = family::text_layers_workspace(
            g, family::WorkspaceLayers::Linear, [&](const std::string& prefix) {
                return family::matrix_workspace(
                    g, prefix + "gdn/query_key_value_z", [&](QType format, int rows, int columns) {
                        const bool check_fp8 = g.hidden == 2048 &&
                                               ((rows == 12288 && columns == 2048) ||
                                                (rows == 16384 && columns == 5120));
                        return w8_safe_capacity(
                            format, phase, check_fp8, [&](QType qtype, ops::LinearPolicy policy) {
                                return ops::gdn_input_proj_conv_snapshot_workspace_capacity_bytes(
                                    qtype, rows, columns, policy, batch_size, min_width, max_width);
                            });
                    });
            });
        peak = std::max(peak, fused);
    }
    return peak;
}

std::size_t Variant::gdn_input_projection_record_workspace_capacity_bytes(
    const family::TextGeometry& g, WeightsProfile profile, family::TextPhase phase,
    std::int32_t batch, std::int32_t first, std::int32_t last) {
    std::size_t peak =
        (batch > 1 ? plane_bytes(g.convolution_dim(), batch * last, DType::BF16) : 0) +
        gdn_input_projection_workspace_capacity_bytes(g, profile, phase, batch * first, batch * last);
    const std::int32_t rec_first = std::max<std::int32_t>(2, first);
    const std::int32_t rec_last  = std::min<std::int32_t>(16, last);
    if (batch > 0 && batch <= kMaximumBatchColumns && rec_first <= rec_last) {
        const std::size_t fused = family::text_layers_workspace(
            g, family::WorkspaceLayers::Linear, [&](const std::string& prefix) {
                return family::matrix_workspace(
                    g, prefix + "gdn/query_key_value_z", [&](QType format, int rows, int columns) {
                        const bool check_fp8 = g.hidden == 2048 &&
                                               ((rows == 12288 && columns == 2048) ||
                                                (rows == 16384 && columns == 5120));
                        return w8_safe_capacity(
                            format, phase, check_fp8, [&](QType qtype, ops::LinearPolicy policy) {
                                return ops::gdn_input_proj_conv_record_workspace_capacity_bytes(
                                    qtype, rows, columns, policy, batch, rec_first, rec_last,
                                    /*strided_conv_record=*/true);
                            });
                    });
            });
        peak = std::max(peak, fused);
    }
    return peak;
}

std::size_t Variant::gdn_output_projection_workspace_capacity_bytes(const family::TextGeometry& g, WeightsProfile,
                                                                    family::TextPhase phase,
                                                                    std::int32_t first,
                                                                    std::int32_t last) {
    return plane_bytes(g.hidden, last, DType::BF16) +
           layer_projection_capacity(g, "gdn/output", family::WorkspaceLayers::Linear, phase,
                                     first, last);
}

std::size_t Variant::gdn_norm_control_projection_workspace_capacity_bytes(const family::TextGeometry& g, std::int32_t first,
                                                                          std::int32_t last) {
    const std::int32_t heads = g.gdn_value_heads;
    const std::size_t fallback =
        plane_bytes(2 * heads, last, DType::BF16) + 2 * plane_bytes(heads, last, DType::BF16);
    const std::size_t fused =
        ops::gdn_gating_proj_workspace_capacity_bytes(heads, g.hidden, first, last);
    return mix_capacity(g, first, last) + std::max(fallback, fused);
}

std::size_t Variant::post_mixer_workspace_capacity_bytes(const family::TextGeometry& g, WeightsProfile, family::TextPhase phase,
                                                         std::int32_t first, std::int32_t last) {
    const auto geometry = moe_geometry(g);
    const auto capacity = [&](const std::string& prefix) {
        const auto& gate = family::require_linear_storage(g, prefix + "mlp/routed_gate_up");
        const auto& down = family::require_linear_storage(g, prefix + "mlp/routed_down");
        const bool on_disk_native_shared =
            family::require_linear_storage(g, prefix + "mlp/shared_gate_up").formats.front() != QType::W8G32_F16S ||
            family::require_linear_storage(g, prefix + "mlp/shared_down").formats.front() != QType::W8G32_F16S;
        const auto bytes = [&](QType a, QType b, bool native_shared) {
            return ops::sparse_moe_workspace_capacity_bytes(geometry, a, b, first, last,
                                                           family::moe_routing(phase), native_shared);
        };
        // Offloaded experts may use the W8 slot pool; device-resident ones keep their formats.
        std::size_t out = std::max(bytes(gate.formats.front(), down.formats.front(), on_disk_native_shared),
                                   bytes(QType::W8G32_F16S, QType::W8G32_F16S, on_disk_native_shared));
        if (g.hidden == 2048 && ops::detail::inplace_fp8_enabled() && !on_disk_native_shared) {
            std::size_t fp8_shared_extra = 0;
            if (g.shared_intermediate > 0 && (g.hidden % 32) == 0 &&
                (g.shared_intermediate % 32) == 0) {
                fp8_shared_extra =
                    plane_bytes(2 * g.shared_intermediate, last, DType::BF16) +
                    std::max(ops::linear_workspace_capacity_bytes(
                                 QType::FP8_E4M3FN_ROW_BF16S, 2 * g.shared_intermediate, g.hidden,
                                 ops::LinearPolicy::AllowA8, first, last),
                             ops::linear_workspace_capacity_bytes(
                                 QType::FP8_E4M3FN_ROW_BF16S, g.hidden, g.shared_intermediate,
                                 ops::LinearPolicy::AllowA8, first, last));
            }
            out = std::max(out, bytes(gate.formats.front(), down.formats.front(), true) +
                                    fp8_shared_extra);
            out = std::max(out, bytes(QType::W8G32_F16S, QType::W8G32_F16S, true) +
                                    fp8_shared_extra);
        }
        return out;
    };
    auto peak = family::text_layers_workspace(g, family::WorkspaceLayers::All, capacity);
    if (g.mtp_layers) { peak = std::max(peak, capacity("mtp/layer/")); }
    return mix_capacity(g, first, last) + plane_bytes(g.hidden, last, DType::BF16) + round_up(peak);
}

std::size_t Variant::mtp_post_mixer_workspace_capacity_bytes(const family::TextGeometry&, std::int32_t, std::int32_t) {
    return 0;
}


// This family's non-attending layers run a gated delta net, not a short convolution. The leaf
// is declared because the runtime is a template over the whole Variant interface, and it
// refuses rather than returning quietly: a mixer that contributed nothing to the residual reads
// as a model that merely answers badly.
void Variant::short_conv_projection(const Tensor&, const Tensor&, float,
                                    const GdnProjectionWeights&, Tensor&, family::TextPhase,
                                    WorkspaceArena&, cudaStream_t) {
    throw std::logic_error("short_conv_projection: this target's linear mixer is a gated delta net");
}

std::size_t Variant::short_conv_projection_workspace_capacity_bytes(const family::TextGeometry&,
                                                                    WeightsProfile,
                                                                    family::TextPhase,
                                                                    std::int32_t, std::int32_t) {
    return 0;
}

} // namespace sinfer::targets::qwen4exp::detail
