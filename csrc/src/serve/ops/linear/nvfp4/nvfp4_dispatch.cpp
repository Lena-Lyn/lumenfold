#include "ops/linear/nvfp4/nvfp4_dispatch.h"

#include "core/device.h"
#include "core/engine_context.h"
#include "ops/linear/nvfp4/nvfp4_config.h"
#include "ops/linear/nvfp4/nvfp4_cublaslt.h"
#include "ops/linear/nvfp4/nvfp4_format.h"
#include "ops/linear/nvfp4/nvfp4_launch.h"
#include "ops/linear/nvfp4/nvfp4_w4a4_plan.h"
#include "ops/linear/nvfp4/nvfp4_window_gemm.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace sinfer::ops::detail {
namespace {

/// Read once: the route a shape takes at one token is part of the workspace plan, so the plan and
/// every later dispatch must agree on it.
bool generic_gemv_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("LUMENFOLD_NVFP4_GENERIC_GEMV");
        return value == nullptr || value[0] != '0';
    }();
    return enabled;
}

std::int32_t env_int_default(const char* name, std::int32_t fallback) {
    const char* raw = std::getenv(name);
    if (raw == nullptr || *raw == '\0') { return fallback; }
    char* end = nullptr;
    const long parsed = std::strtol(raw, &end, 10);
    return (end != raw && parsed > 0) ? static_cast<std::int32_t>(parsed) : fallback;
}

std::int32_t a16_direct_w4a4_min_t(std::int32_t output_rows, std::int32_t input_rows) {
    static const std::int32_t kOverride = env_int_default("LUMENFOLD_NVFP4_A16_W4A4_MIN_T", 0);
    static const std::int32_t kWideKMinT =
        env_int_default("LUMENFOLD_NVFP4_WIDE_K_W4A4_MIN_T", 33);
    static const std::int32_t kHeadMinT = [] {
        const std::int32_t v = env_int_default("LUMENFOLD_NVFP4_HEAD_MIN_T", 0);
        if (v > 0) { return v; }
        const std::int32_t v2 = env_int_default("LUMENFOLD_NVFP4_A16_HEAD_W4A4_MIN_T", 0);
        if (v2 > 0) { return v2; }
        return (nvfp4_window_gemm_enabled() && nvfp4_window_head_enabled())
                   ? (nvfp4_window_head_max_t() + 1)
                   : std::int32_t{17};
    }();
    if (output_rows >= 100000) { return kHeadMinT; }
    if (kOverride > 0) { return kOverride; }
    // RTX 5090 cold-L2: at T=2..32, WindowGEMM (+ fused ablate+reduce, exact 24-col NT=1/CS=3
    // for T=17..24) avoids W4A4 quantize overhead on K=4096 (attn_o), K=6656 (output_rows<=16384),
    // and wide-K down/df_fc (K=19968/33280, kWideKMinT=33), while unfused gate/up [19968, 6656]
    // stays on W4A4 from T>=17 (SwiGLU runs via launch_nvfp4_window_swiglu directly).
    if (nvfp4_window_gemm_enabled() && output_rows <= 16384 &&
        (input_rows == 4096 || input_rows == 6656)) {
        return nvfp4_window_gemm_max_t() + 1;
    }
    if (input_rows == 6656 || input_rows == 4096) { return 17; }
    if (nvfp4_window_gemm_enabled() && (input_rows == 19968 || input_rows == 33280)) {
        return kWideKMinT;
    }
    return 16;
}

// Preallocated per-engine/per-device scratch for direct BlockScaleK16M128x4 NVFP4_A16 callers
// that pass workspace == nullptr (e.g. dflash_impl.h). Allocated once at load time so CUDA graph
// capture never invokes cudaMalloc.
thread_local int g_nvfp4_stream_slot = 0;

constexpr std::size_t kDirectCodeBytes      = std::size_t{48} << 20;
constexpr std::size_t kDirectScaleBytes     = std::size_t{6} << 20;
constexpr std::size_t kDirectSideCodeBytes  = std::size_t{4} << 20;
constexpr std::size_t kDirectSideScaleBytes = std::size_t{512} << 10;

std::uint64_t device_slot_key(int device, int stream_slot) noexcept {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(stream_slot)) << 32) |
           static_cast<std::uint32_t>(device);
}

struct DirectScratchState {
    void* codes             = nullptr;
    void* scales            = nullptr;
    std::size_t code_bytes  = 0;
    std::size_t scale_bytes = 0;
};

struct DirectScratchPlane {
    std::mutex mutex;
    std::unordered_map<std::uint64_t, std::unique_ptr<DirectScratchState>> by_device;
    ~DirectScratchPlane() {
        for (auto& [key, st] : by_device) {
            (void)key;
            if (st->codes != nullptr) { (void)cudaFree(st->codes); }
            if (st->scales != nullptr) { (void)cudaFree(st->scales); }
        }
    }
};

DirectScratchState& direct_scratch_for_current_device(int stream_slot = g_nvfp4_stream_slot) {
    DirectScratchPlane& plane = engine_slot<DirectScratchPlane>();
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    const std::uint64_t key = device_slot_key(device, stream_slot);
    const std::lock_guard<std::mutex> lock(plane.mutex);
    auto& slot = plane.by_device[key];
    if (!slot) {
        auto st = std::make_unique<DirectScratchState>();
        st->code_bytes  = stream_slot == 0 ? kDirectCodeBytes : kDirectSideCodeBytes;
        st->scale_bytes = stream_slot == 0 ? kDirectScaleBytes : kDirectSideScaleBytes;
        CUDA_CHECK(cudaMalloc(&st->codes, st->code_bytes));
        CUDA_CHECK(cudaMalloc(&st->scales, st->scale_bytes));
        slot = std::move(st);
    }
    return *slot;
}

std::int32_t direct_scratch_max_tokens(const DirectScratchState& st, std::int32_t k) {
    const std::size_t c_per_t = static_cast<std::size_t>(k) / 2;
    const std::size_t s_per_t = static_cast<std::size_t>(k) / 16;
    const std::size_t max_c   = st.code_bytes / c_per_t;
    const std::size_t max_s   = (st.scale_bytes / s_per_t) / 128 * 128;
    const std::size_t cap     = std::min(max_c, max_s);
    if (cap >= 128) { return static_cast<std::int32_t>((cap / 128) * 128); }
    return static_cast<std::int32_t>(std::max<std::size_t>(1, cap));
}

Weight as_nvfp4_view(const Weight& weight) {
    Weight view = weight;
    view.qtype  = QType::NVFP4;
    if (view.input_scale_divisor <= 0.0F) { view.input_scale_divisor = 1.0F; }
    return view;
}

enum class Nvfp4LinearRoute : std::uint8_t {
    A16,
    W4A4,
};

Nvfp4LinearRoute resolve_route(std::int32_t output_rows, std::int32_t input_rows,
                               LinearPolicy policy, std::int32_t tokens) {
    if (tokens <= 0 || !is_nvfp4_linear_problem(output_rows, input_rows)) {
        throw std::invalid_argument("nvfp4 linear: unsupported shape");
    }
    if (policy != LinearPolicy::A16Only && policy != LinearPolicy::AllowA4) {
        throw std::invalid_argument("nvfp4 linear: unsupported policy");
    }
    if (tokens == 1 && is_nvfp4_gemv_only_problem(output_rows, input_rows)) {
        return Nvfp4LinearRoute::A16;
    }
    if (tokens == 1 && is_nvfp4_generic_problem(output_rows, input_rows) &&
        nvfp4_generic_gemv_k(input_rows) && generic_gemv_enabled()) {
        return Nvfp4LinearRoute::A16;
    }
    if (is_nvfp4_generic_problem(output_rows, input_rows)) {
        const bool wg_6k_or_4k = nvfp4_window_gemm_enabled() && output_rows <= 16384 &&
                                 (input_rows == 6656 || input_rows == 4096);
        const bool wg_wide_k = nvfp4_window_gemm_enabled() && output_rows <= 16384 &&
                               (input_rows == 19968 || input_rows == 33280);
        const std::int32_t wg_wide_max = std::min<std::int32_t>(
            32, std::max<std::int32_t>(1, a16_direct_w4a4_min_t(output_rows, input_rows) - 1));
        if (nvfp4_generic_sliced_k(input_rows) &&
            (tokens <= 8 || (tokens <= 16 && policy == LinearPolicy::A16Only) ||
             (wg_wide_k && tokens <= wg_wide_max) ||
             (wg_6k_or_4k && tokens <= nvfp4_window_gemm_max_t()))) {
            return Nvfp4LinearRoute::A16;
        }
        return Nvfp4LinearRoute::W4A4;
    }
    if (policy == LinearPolicy::A16Only) { return Nvfp4LinearRoute::A16; }

    switch (resolve_nvfp4_problem(output_rows, input_rows)) {
    case Nvfp4Problem::AttnInput:
        return tokens >= 4 ? Nvfp4LinearRoute::W4A4 : Nvfp4LinearRoute::A16;
    case Nvfp4Problem::GdnInput:
        return Nvfp4LinearRoute::W4A4;
    case Nvfp4Problem::MlpGateUp:
        return tokens >= 5 ? Nvfp4LinearRoute::W4A4 : Nvfp4LinearRoute::A16;
    case Nvfp4Problem::Residual6144:
    case Nvfp4Problem::Residual17408:
        return tokens >= 8 ? Nvfp4LinearRoute::W4A4 : Nvfp4LinearRoute::A16;
    }
    throw std::logic_error("unreachable NVFP4 linear problem");
}

void launch_a16(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    static const bool prefer_o_sliced_k = [] {
        const char* raw = std::getenv("LUMENFOLD_NVFP4_O_SLICED_K");
        return raw != nullptr && raw[0] != '\0' && raw[0] != '0';
    }();
    const bool use_o_sliced_k =
        prefer_o_sliced_k && weight.k == 4096 && x.ne[1] >= 2 && x.ne[1] <= 16 &&
        is_nvfp4_generic_problem(weight.n, weight.k) && nvfp4_generic_sliced_k(weight.k);
    const std::int32_t step =
        use_o_sliced_k
            ? 16
            : ((nvfp4_window_gemm_admits(weight, std::min<std::int32_t>(x.ne[1], 32)) ||
                nvfp4_window_head_admits(weight, std::min<std::int32_t>(x.ne[1], 32)))
                   ? 32
                   : (is_nvfp4_generic_problem(weight.n, weight.k) &&
                              nvfp4_generic_sliced_k(weight.k)
                          ? 16
                          : kNvfp4LastSmallT));
    for (std::int32_t token_begin = 0; token_begin < x.ne[1]; token_begin += step) {
        const std::int32_t active = std::min(step, x.ne[1] - token_begin);
        auto* input               = static_cast<std::uint8_t*>(x.data) +
                      static_cast<std::int64_t>(token_begin) * weight.k * sizeof(std::uint16_t);
        auto* output = static_cast<std::uint8_t*>(out.data) +
                       static_cast<std::int64_t>(token_begin) * weight.n * sizeof(std::uint16_t);
        Tensor input_chunk(input, DType::BF16, {weight.k, active});
        Tensor output_chunk(output, DType::BF16, {weight.n, active});
        if (active == 1) {
            launch_nvfp4_decode(input_chunk, weight, output_chunk, stream);
        } else if (use_o_sliced_k) {
            launch_nvfp4_generic_small_t(input_chunk, weight, output_chunk, stream);
        } else if (nvfp4_window_gemm_admits(weight, active)) {
            launch_nvfp4_window_gemm(input_chunk, weight, output_chunk, stream);
        } else if (nvfp4_window_head_admits(weight, active)) {
            launch_nvfp4_window_head_logits(input_chunk, weight, output_chunk, 1.0F, 0.0F, stream);
        } else if (is_nvfp4_generic_problem(weight.n, weight.k) &&
                   nvfp4_generic_sliced_k(weight.k) && active <= 16) {
            launch_nvfp4_generic_small_t(input_chunk, weight, output_chunk, stream);
        } else {
            launch_nvfp4_small_t(input_chunk, weight, output_chunk, stream);
        }
    }
}

void launch_w4a4_direct(const Tensor& x, const Weight& weight, Tensor& out,
                        WorkspaceArena* workspace, cudaStream_t stream) {
    const std::int32_t tokens = x.ne[1];
    if (workspace != nullptr) {
        auto scope                       = workspace->scope();
        const Nvfp4W4a4Workspace scratch = allocate_nvfp4_w4a4_workspace(*workspace, tokens, weight.k);
        launch_nvfp4_w4a4(x, weight, out, scratch, stream);
        return;
    }
    DirectScratchState& st = direct_scratch_for_current_device();
    const std::int32_t max_t = direct_scratch_max_tokens(st, weight.k);
    for (std::int32_t t0 = 0; t0 < tokens; t0 += max_t) {
        const std::int32_t active = std::min(max_t, tokens - t0);
        auto* in_ptr  = static_cast<std::uint8_t*>(x.data) +
                        static_cast<std::int64_t>(t0) * weight.k * sizeof(std::uint16_t);
        auto* out_ptr = static_cast<std::uint8_t*>(out.data) +
                        static_cast<std::int64_t>(t0) * weight.n * sizeof(std::uint16_t);
        Tensor xc(in_ptr, DType::BF16, {weight.k, active});
        Tensor oc(out_ptr, DType::BF16, {weight.n, active});
        Nvfp4W4a4Workspace scratch{static_cast<std::uint8_t*>(st.codes),
                                   static_cast<std::uint8_t*>(st.scales)};
        launch_nvfp4_w4a4_quantize(xc, weight, scratch, stream, Nvfp4ScaleLayout::Tiled);
        nvfp4_cublaslt_gemm(weight, 0, weight.n, scratch.codes, scratch.scales,
                            static_cast<__nv_bfloat16*>(oc.data), weight.n, active, 0.0F, stream);
    }
}

bool direct_uses_w4a4(std::int32_t output_rows, std::int32_t input_rows, std::int32_t tokens) {
    return tokens >= a16_direct_w4a4_min_t(output_rows, input_rows);
}

} // namespace

void launch_nvfp4_split_rows_bf16(const __nv_bfloat16* src, std::int32_t total_rows,
                                  std::int32_t tokens, __nv_bfloat16* const* ptrs,
                                  const std::int32_t* offsets, const std::int32_t* rows,
                                  std::int32_t count, cudaStream_t stream);

void launch_nvfp4_generic_small_t_epilogue(const Tensor& x, const Weight& weight, Tensor& out,
                                           float out_mult, float softcap, cudaStream_t stream);

namespace {
bool nvfp4_fuse_projs_enabled() {
    static const bool enabled = [] {
        const char* raw = std::getenv("LUMENFOLD_NVFP4_FUSE_PROJS");
        return raw == nullptr || raw[0] == '\0' || raw[0] != '0';
    }();
    return enabled;
}

struct FusedProjKey {
    std::uint64_t p[4] = {};
    std::int32_t count = 0;
    bool operator==(const FusedProjKey& o) const noexcept {
        return count == o.count && p[0] == o.p[0] && p[1] == o.p[1] && p[2] == o.p[2] && p[3] == o.p[3];
    }
};

struct FusedProjKeyHash {
    std::size_t operator()(const FusedProjKey& k) const noexcept {
        std::size_t h = static_cast<std::size_t>(k.count);
        for (int i = 0; i < k.count; ++i) {
            h ^= static_cast<std::size_t>(k.p[i]) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        }
        return h;
    }
};

struct FusedProjEntry {
    void* qdata  = nullptr;
    void* scales = nullptr;
    Weight weight{};
    std::int32_t offsets[4] = {};
    std::int32_t rows[4]    = {};
    std::int32_t total_n    = 0;
    std::int32_t count      = 0;
};

struct FusedProjTmpBuffer {
    __nv_bfloat16* ptr = nullptr;
    std::size_t bytes  = 0;
};

struct FusedProjDeviceState {
    std::unordered_map<FusedProjKey, FusedProjEntry, FusedProjKeyHash> entries;
    std::unordered_map<int, FusedProjTmpBuffer> tmp_by_slot;
};

struct FusedProjPlane {
    std::mutex mutex;
    std::unordered_map<int, std::unique_ptr<FusedProjDeviceState>> by_device;
    ~FusedProjPlane() {
        for (auto& [dev, st] : by_device) {
            (void)dev;
            for (auto& [slot, tmp] : st->tmp_by_slot) {
                (void)slot;
                if (tmp.ptr != nullptr) { (void)cudaFree(tmp.ptr); }
            }
            for (auto& [k, e] : st->entries) {
                (void)k;
                if (e.qdata != nullptr) { (void)cudaFree(e.qdata); }
                if (e.scales != nullptr) { (void)cudaFree(e.scales); }
            }
        }
    }
};

std::size_t fused_proj_tmp_bytes_for_slot(int slot) noexcept {
    const std::size_t cols = slot == 0 ? 1024U : 64U;
    return std::size_t{16384} * cols * sizeof(__nv_bfloat16);
}

FusedProjTmpBuffer ensure_fused_proj_tmp_locked(FusedProjDeviceState& st, int slot,
                                                cudaStream_t stream,
                                                std::size_t extra_reserve_bytes = 0) {
    auto it = st.tmp_by_slot.find(slot);
    if (it != st.tmp_by_slot.end() && it->second.ptr != nullptr) { return it->second; }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        (void)cudaGetLastError();
        return {};
    }
    const std::size_t tmp_need = fused_proj_tmp_bytes_for_slot(slot);
    std::size_t free_b = 0, tot_b = 0;
    if (cudaMemGetInfo(&free_b, &tot_b) != cudaSuccess ||
        free_b < extra_reserve_bytes + tmp_need + (2ULL << 30)) {
        (void)cudaGetLastError();
        return {};
    }
    FusedProjTmpBuffer buf{};
    if (cudaMalloc(&buf.ptr, tmp_need) != cudaSuccess) {
        (void)cudaGetLastError();
        return {};
    }
    buf.bytes = tmp_need;
    st.tmp_by_slot[slot] = buf;
    return buf;
}

const FusedProjEntry* ensure_fused_proj_entry(std::span<const Weight> weights,
                                              float shared_div, cudaStream_t stream,
                                              __nv_bfloat16** tmp_out_ptr,
                                              std::size_t* tmp_bytes_ptr = nullptr) {
    const std::size_t count = weights.size();
    if (!nvfp4_fuse_projs_enabled() || count < 2 || count > 4 || shared_div <= 0.0F) {
        return nullptr;
    }
    FusedProjKey key;
    key.count = static_cast<std::int32_t>(count);
    std::int32_t total_n = 0;
    float w_div = 0.0F;
    const std::int32_t k = weights[0].k;
    for (std::size_t i = 0; i < count; ++i) {
        if (weights[i].qdata == nullptr || weights[i].scales == nullptr ||
            (weights[i].qtype != QType::NVFP4 && weights[i].qtype != QType::NVFP4_A16) ||
            weights[i].layout != QuantLayout::BlockScaleK16M128x4 ||
            weights[i].k != k || (weights[i].n % 128) != 0) {
            return nullptr;
        }
        const Weight v = weights[i].qtype == QType::NVFP4_A16 ? as_nvfp4_view(weights[i]) : weights[i];
        if (i == 0) { w_div = v.weight_scale_divisor; }
        if (w_div <= 0.0F || v.weight_scale_divisor != w_div || v.input_scale_divisor != shared_div) {
            return nullptr;
        }
        key.p[i] = reinterpret_cast<std::uint64_t>(v.qdata);
        total_n += v.n;
    }
    if (total_n <= 0 || total_n > 16384 || (total_n % 128) != 0) { return nullptr; }

    FusedProjPlane& plane = engine_slot<FusedProjPlane>();
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    const std::lock_guard<std::mutex> lock(plane.mutex);
    auto& slot = plane.by_device[device];
    if (!slot) { slot = std::make_unique<FusedProjDeviceState>(); }
    FusedProjDeviceState& st = *slot;

    const int stream_slot = g_nvfp4_stream_slot;
    auto it = st.entries.find(key);
    if (it == st.entries.end()) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
            return nullptr;
        }
        const std::size_t code_bytes  = static_cast<std::size_t>(total_n) * (k / 2);
        const std::size_t scale_bytes = static_cast<std::size_t>(total_n) * (k / 16);
        const FusedProjTmpBuffer tmp =
            ensure_fused_proj_tmp_locked(st, stream_slot, stream, code_bytes + scale_bytes);
        if (tmp.ptr == nullptr) { return nullptr; }
        std::size_t free_b = 0, tot_b = 0;
        if (cudaMemGetInfo(&free_b, &tot_b) != cudaSuccess ||
            free_b < code_bytes + scale_bytes + (2ULL << 30)) {
            (void)cudaGetLastError();
            return nullptr;
        }
        FusedProjEntry entry;
        entry.total_n = total_n;
        entry.count   = static_cast<std::int32_t>(count);
        if (cudaMalloc(&entry.qdata, code_bytes) != cudaSuccess ||
            cudaMalloc(&entry.scales, scale_bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            if (entry.qdata != nullptr) { (void)cudaFree(entry.qdata); }
            if (entry.scales != nullptr) { (void)cudaFree(entry.scales); }
            return nullptr;
        }
        std::size_t c_off = 0, s_off = 0;
        std::int32_t row_off = 0;
        for (std::size_t i = 0; i < count; ++i) {
            const Weight v = weights[i].qtype == QType::NVFP4_A16
                                 ? as_nvfp4_view(weights[i])
                                 : weights[i];
            const std::size_t cb = static_cast<std::size_t>(v.n) * (k / 2);
            const std::size_t sb = static_cast<std::size_t>(v.n) * (k / 16);
            CUDA_CHECK(cudaMemcpyAsync(static_cast<std::uint8_t*>(entry.qdata) + c_off,
                                       v.qdata, cb, cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(static_cast<std::uint8_t*>(entry.scales) + s_off,
                                       v.scales, sb, cudaMemcpyDeviceToDevice, stream));
            entry.offsets[i] = row_off;
            entry.rows[i]    = v.n;
            c_off += cb;
            s_off += sb;
            row_off += v.n;
        }
        // One-time materialization sync so future callers on any stream see initialized weights.
        CUDA_CHECK(cudaStreamSynchronize(stream));
        entry.weight.qtype                = QType::NVFP4;
        entry.weight.layout               = QuantLayout::BlockScaleK16M128x4;
        entry.weight.n                    = total_n;
        entry.weight.k                    = k;
        entry.weight.qdata                = entry.qdata;
        entry.weight.scales               = entry.scales;
        entry.weight.weight_scale_divisor = w_div;
        entry.weight.input_scale_divisor  = shared_div;
        it = st.entries.emplace(key, entry).first;
    }
    if (tmp_out_ptr != nullptr) {
        const FusedProjTmpBuffer tmp = ensure_fused_proj_tmp_locked(st, stream_slot, stream);
        if (tmp.ptr == nullptr) { return nullptr; }
        *tmp_out_ptr = tmp.ptr;
        if (tmp_bytes_ptr != nullptr) { *tmp_bytes_ptr = tmp.bytes; }
    }
    return &it->second;
}

bool try_nvfp4_fused_sliced_k_projections(const Tensor& x,
                                          std::span<const LinearProjection> projections,
                                          std::int32_t tokens, float shared_div,
                                          cudaStream_t stream) {
    const std::size_t count    = projections.size();
    const std::int32_t max_t   = std::max<std::int32_t>(16, nvfp4_window_fused_split_max_t());
    if (!nvfp4_fuse_projs_enabled() || count < 2 || count > 4 || tokens < 2 || tokens > max_t) {
        return false;
    }
    Weight ws[4]{};
    for (std::size_t i = 0; i < count; ++i) {
        if (projections[i].row_begin >= 0) { return false; }
        ws[i] = projections[i].weight;
    }
    __nv_bfloat16* tmp_out = nullptr;
    std::size_t tmp_bytes  = 0;
    const FusedProjEntry* ep = ensure_fused_proj_entry(std::span<const Weight>(ws, count),
                                                       shared_div, stream, &tmp_out, &tmp_bytes);
    if (ep == nullptr) { return false; }
    const FusedProjEntry& e = *ep;
    __nv_bfloat16* ptrs[4]{};
    for (std::size_t i = 0; i < count; ++i) {
        ptrs[i] = static_cast<__nv_bfloat16*>(projections[i].out.data);
    }
    if (nvfp4_window_fused_split_admits(e.weight, tokens)) {
        launch_nvfp4_window_fused_split(x, e.weight, ptrs, e.offsets, e.rows, e.count, stream);
        return true;
    }
    if (tokens > 16 || tmp_out == nullptr ||
        static_cast<std::size_t>(e.total_n) * static_cast<std::size_t>(tokens) *
                sizeof(__nv_bfloat16) >
            tmp_bytes) {
        return false;
    }
    Tensor fused_out(tmp_out, DType::BF16, {e.total_n, tokens});
    launch_nvfp4_generic_small_t(x, e.weight, fused_out, stream);
    launch_nvfp4_split_rows_bf16(tmp_out, e.total_n, tokens, ptrs, e.offsets, e.rows, e.count,
                                 stream);
    return true;
}

bool try_nvfp4_fused_w4a4_projections(const Tensor& x,
                                      std::span<const LinearProjection> projections,
                                      std::int32_t tokens, float shared_div,
                                      cudaStream_t stream) {
    const std::size_t count = projections.size();
    if (!nvfp4_fuse_projs_enabled() || count < 2 || count > 4 || tokens < 16 || tokens > 1024) {
        return false;
    }
    Weight ws[4]{};
    for (std::size_t i = 0; i < count; ++i) {
        if (projections[i].row_begin >= 0) { return false; }
        ws[i] = projections[i].weight;
    }
    __nv_bfloat16* tmp_out = nullptr;
    std::size_t tmp_bytes  = 0;
    const FusedProjEntry* ep = ensure_fused_proj_entry(std::span<const Weight>(ws, count),
                                                       shared_div, stream, &tmp_out, &tmp_bytes);
    if (ep == nullptr || tmp_out == nullptr) { return false; }
    const FusedProjEntry& e = *ep;
    if (static_cast<std::size_t>(e.total_n) * static_cast<std::size_t>(tokens) *
            sizeof(__nv_bfloat16) >
        tmp_bytes) {
        return false;
    }
    DirectScratchState& ds = direct_scratch_for_current_device();
    Nvfp4W4a4Workspace scratch{static_cast<std::uint8_t*>(ds.codes),
                               static_cast<std::uint8_t*>(ds.scales)};
    launch_nvfp4_w4a4_quantize(x, e.weight, scratch, stream, Nvfp4ScaleLayout::Tiled);
    nvfp4_cublaslt_gemm(e.weight, 0, e.total_n, scratch.codes, scratch.scales, tmp_out,
                        e.total_n, tokens, 0.0F, stream);
    __nv_bfloat16* ptrs[4]{};
    for (std::size_t i = 0; i < count; ++i) {
        ptrs[i] = static_cast<__nv_bfloat16*>(projections[i].out.data);
    }
    launch_nvfp4_split_rows_bf16(tmp_out, e.total_n, tokens, ptrs, e.offsets, e.rows, e.count,
                                 stream);
    return true;
}
} // namespace

int nvfp4_current_stream_slot() noexcept { return g_nvfp4_stream_slot; }

ScopedNvfp4StreamSlot::ScopedNvfp4StreamSlot(int slot) noexcept : prev_(g_nvfp4_stream_slot) {
    g_nvfp4_stream_slot = slot;
}

ScopedNvfp4StreamSlot::~ScopedNvfp4StreamSlot() noexcept { g_nvfp4_stream_slot = prev_; }

void nvfp4_a16_direct_prewarm() { nvfp4_a16_direct_prewarm_slot(0, nullptr); }

void nvfp4_a16_direct_prewarm_slot(int slot, cudaStream_t stream) {
    (void)direct_scratch_for_current_device(slot);
    nvfp4_window_gemm_prewarm_slot(slot);
    nvfp4_cublaslt_prewarm_slot(slot);
    if (nvfp4_fuse_projs_enabled()) {
        FusedProjPlane& plane = engine_slot<FusedProjPlane>();
        int device = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        const std::lock_guard<std::mutex> lock(plane.mutex);
        auto& dev_slot = plane.by_device[device];
        if (!dev_slot) { dev_slot = std::make_unique<FusedProjDeviceState>(); }
        (void)ensure_fused_proj_tmp_locked(*dev_slot, slot, stream);
    }
}

void nvfp4_prewarm_fused_projections(std::span<const Weight> weights, cudaStream_t stream) {
    if (!nvfp4_fuse_projs_enabled() || weights.size() < 2 || weights.size() > 4) { return; }
    for (const auto& w : weights) {
        if (w.k != 6656 || (w.n % 128) != 0 || !is_nvfp4_generic_problem(w.n, w.k)) { return; }
    }
    const Weight first = weights[0].qtype == QType::NVFP4_A16 ? as_nvfp4_view(weights[0]) : weights[0];
    (void)ensure_fused_proj_entry(weights, first.input_scale_divisor, stream, nullptr);
}

const Weight* nvfp4_fused_projection_weight(std::span<const Weight> weights, cudaStream_t stream) {
    if (!nvfp4_fuse_projs_enabled() || weights.size() < 2 || weights.size() > 4) { return nullptr; }
    for (const auto& w : weights) {
        if (w.k != 6656 || (w.n % 128) != 0 || !is_nvfp4_generic_problem(w.n, w.k)) {
            return nullptr;
        }
    }
    const Weight first = weights[0].qtype == QType::NVFP4_A16 ? as_nvfp4_view(weights[0]) : weights[0];
    const FusedProjEntry* ep =
        ensure_fused_proj_entry(weights, first.input_scale_divisor, stream, nullptr);
    return ep != nullptr ? &ep->weight : nullptr;
}

std::size_t nvfp4_linear_workspace_capacity_bytes(std::int32_t output_rows, std::int32_t input_rows,
                                                  LinearPolicy policy, std::int32_t min_tokens,
                                                  std::int32_t max_tokens) {
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("nvfp4 linear workspace: invalid token interval");
    }
    (void)resolve_route(output_rows, input_rows, policy, min_tokens);
    return resolve_route(output_rows, input_rows, policy, max_tokens) == Nvfp4LinearRoute::W4A4
               ? nvfp4_w4a4_workspace_capacity_bytes(max_tokens, input_rows)
               : 0;
}

void nvfp4_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                    WorkspaceArena* workspace, cudaStream_t stream) {
    validate_nvfp4_weight(weight, "nvfp4 linear");
    if (!is_nvfp4_linear_problem(weight.n, weight.k) || x.ne[1] <= 0) {
        throw std::invalid_argument("nvfp4 linear: unsupported shape");
    }

    if (resolve_route(weight.n, weight.k, policy, x.ne[1]) == Nvfp4LinearRoute::A16) {
        launch_a16(x, weight, out, stream);
        return;
    }
    if (workspace == nullptr) {
        throw std::invalid_argument("nvfp4 W4A4 linear requires caller workspace");
    }
    auto scope                       = workspace->scope();
    const Nvfp4W4a4Workspace scratch = allocate_nvfp4_w4a4_workspace(*workspace, x.ne[1], weight.k);
    launch_nvfp4_w4a4(x, weight, out, scratch, stream);
}

void nvfp4_direct_a16_dispatch(const Tensor& x, const Weight& weight, Tensor& out,
                               WorkspaceArena* workspace, cudaStream_t stream) {
    const Weight view = as_nvfp4_view(weight);
    validate_nvfp4_weight(view, "nvfp4_a16 direct linear");
    const std::int32_t tokens = x.ne[1];
    if (tokens <= 0 || !is_nvfp4_generic_problem(view.n, view.k)) {
        throw std::invalid_argument("nvfp4_a16 direct linear: unsupported shape");
    }
    if (!direct_uses_w4a4(view.n, view.k, tokens)) {
        launch_a16(x, view, out, stream);
        return;
    }
    launch_w4a4_direct(x, view, out, workspace, stream);
}

void nvfp4_linear_projections(const Tensor& x, std::span<const LinearProjection> projections,
                              WorkspaceArena* workspace, cudaStream_t stream) {
    const std::int32_t tokens = x.ne[1];
    const std::size_t count   = projections.size();
    if (count == 0) { return; }

    bool all_k6656 = true;
    for (const auto& p : projections) {
        if (p.row_begin >= 0 || p.weight.k != 6656 || (p.weight.n % 128) != 0 ||
            !is_nvfp4_generic_problem(p.weight.n, p.weight.k)) {
            all_k6656 = false;
            break;
        }
    }

    // M=1 fused multi-matrix GEMV (eliminates 52 launches on gate+up and 156 on qkvg).
    if (tokens == 1 && all_k6656 && generic_gemv_enabled()) {
        if (count == 2 && projections[0].weight.n == projections[1].weight.n) {
            const Weight w0 = as_nvfp4_view(projections[0].weight);
            const Weight w1 = as_nvfp4_view(projections[1].weight);
            validate_nvfp4_weight(w0, "nvfp4 pair");
            validate_nvfp4_weight(w1, "nvfp4 pair");
            Tensor o0 = projections[0].out;
            Tensor o1 = projections[1].out;
            launch_nvfp4_generic_pair(x, w0, o0, w1, o1, stream);
            return;
        }
        if (count == 4) {
            const Weight w0 = as_nvfp4_view(projections[0].weight);
            const Weight w1 = as_nvfp4_view(projections[1].weight);
            const Weight w2 = as_nvfp4_view(projections[2].weight);
            const Weight w3 = as_nvfp4_view(projections[3].weight);
            validate_nvfp4_weight(w0, "nvfp4 multi4");
            validate_nvfp4_weight(w1, "nvfp4 multi4");
            validate_nvfp4_weight(w2, "nvfp4 multi4");
            validate_nvfp4_weight(w3, "nvfp4 multi4");
            Tensor o0 = projections[0].out;
            Tensor o1 = projections[1].out;
            Tensor o2 = projections[2].out;
            Tensor o3 = projections[3].out;
            launch_nvfp4_generic_multi4(x, w0, o0, w1, o1, w2, o2, w3, o3, stream);
            return;
        }
    }

    // T=2..fused_split_max_t (default 32) fused TMA window split / T=2..16 sliced-K A16 on the
    // prewarmed FusedProjPlane (qkvg/dflash qkv): eliminates 8-CTA k/v wave tail & W4A4 quantize.
    const std::int32_t fused_split_max_t =
        std::max<std::int32_t>(16, nvfp4_window_fused_split_max_t());
    if (tokens >= 2 && tokens <= fused_split_max_t && all_k6656 && count >= 2 && count <= 4 &&
        nvfp4_generic_sliced_k(6656)) {
        const Weight first = projections[0].weight.qtype == QType::NVFP4_A16
                                 ? as_nvfp4_view(projections[0].weight)
                                 : projections[0].weight;
        if (try_nvfp4_fused_sliced_k_projections(x, projections, tokens, first.input_scale_divisor,
                                                 stream)) {
            return;
        }
    }

    // W4A4 shared quantization: quantize activation vector ONCE across all projections that share
    // K and input_scale_divisor (cuts quantize launches 2x on mlp/gate+up and 4x on attn/qkvg).
    bool can_share_w4a4 = count >= 2 && all_k6656;
    float shared_div    = 0.0F;
    if (can_share_w4a4) {
        const Weight first = projections[0].weight.qtype == QType::NVFP4_A16
                                 ? as_nvfp4_view(projections[0].weight)
                                 : projections[0].weight;
        shared_div = first.input_scale_divisor;
        for (const auto& p : projections) {
            const bool is_direct = p.weight.qtype == QType::NVFP4_A16;
            const Weight v       = is_direct ? as_nvfp4_view(p.weight) : p.weight;
            const bool w4a4      = is_direct
                                       ? direct_uses_w4a4(v.n, v.k, tokens)
                                       : resolve_route(v.n, v.k, p.policy, tokens) == Nvfp4LinearRoute::W4A4;
            if (!w4a4 || v.input_scale_divisor != shared_div) {
                can_share_w4a4 = false;
                break;
            }
        }
    }
    if (can_share_w4a4) {
        if (try_nvfp4_fused_w4a4_projections(x, projections, tokens, shared_div, stream)) {
            return;
        }
        const Weight first_v = projections[0].weight.qtype == QType::NVFP4_A16
                                   ? as_nvfp4_view(projections[0].weight)
                                   : projections[0].weight;
        validate_nvfp4_weight(first_v, "nvfp4 proj");
        if (workspace != nullptr) {
            auto scope = workspace->scope();
            const Nvfp4W4a4Workspace scratch =
                allocate_nvfp4_w4a4_workspace(*workspace, tokens, first_v.k);
            launch_nvfp4_w4a4_quantize(x, first_v, scratch, stream, Nvfp4ScaleLayout::Tiled);
            for (const auto& p : projections) {
                const Weight v = p.weight.qtype == QType::NVFP4_A16 ? as_nvfp4_view(p.weight) : p.weight;
                validate_nvfp4_weight(v, "nvfp4 proj");
                nvfp4_cublaslt_gemm(v, 0, v.n, scratch.codes, scratch.scales,
                                    static_cast<__nv_bfloat16*>(p.out.data), v.n, tokens, 0.0F,
                                    stream);
            }
            return;
        }
        DirectScratchState& st = direct_scratch_for_current_device();
        const std::int32_t max_t = direct_scratch_max_tokens(st, first_v.k);
        for (std::int32_t t0 = 0; t0 < tokens; t0 += max_t) {
            const std::int32_t active = std::min(max_t, tokens - t0);
            auto* in_ptr = static_cast<std::uint8_t*>(x.data) +
                           static_cast<std::int64_t>(t0) * first_v.k * sizeof(std::uint16_t);
            Tensor xc(in_ptr, DType::BF16, {first_v.k, active});
            Nvfp4W4a4Workspace scratch{static_cast<std::uint8_t*>(st.codes),
                                       static_cast<std::uint8_t*>(st.scales)};
            launch_nvfp4_w4a4_quantize(xc, first_v, scratch, stream, Nvfp4ScaleLayout::Tiled);
            for (const auto& p : projections) {
                const Weight v = p.weight.qtype == QType::NVFP4_A16 ? as_nvfp4_view(p.weight) : p.weight;
                validate_nvfp4_weight(v, "nvfp4 proj");
                auto* out_ptr = static_cast<std::uint8_t*>(p.out.data) +
                                static_cast<std::int64_t>(t0) * v.n * sizeof(std::uint16_t);
                nvfp4_cublaslt_gemm(v, 0, v.n, scratch.codes, scratch.scales,
                                    reinterpret_cast<__nv_bfloat16*>(out_ptr), v.n, active, 0.0F,
                                    stream);
            }
        }
        return;
    }

    for (const auto& p : projections) {
        Tensor out = p.out;
        if (p.weight.qtype == QType::NVFP4_A16) {
            nvfp4_direct_a16_dispatch(x, p.weight, out, workspace, stream);
        } else {
            nvfp4_dispatch(x, p.weight, out, p.policy, workspace, stream);
        }
    }
}

bool nvfp4_head_uses_stateless_a16(const Weight& head, std::int32_t tokens) noexcept {
    return tokens > 0 && head.qtype == QType::NVFP4_A16 &&
           head.layout == QuantLayout::BlockScaleK16M128x4 &&
           is_nvfp4_generic_problem(head.n, head.k) && !direct_uses_w4a4(head.n, head.k, tokens);
}

bool nvfp4_head_supports_side_overlap(const Weight& head, std::int32_t cols) noexcept {
    return cols >= 1 && cols <= 64 && head.qtype == QType::NVFP4_A16 &&
           head.layout == QuantLayout::BlockScaleK16M128x4 &&
           is_nvfp4_generic_problem(head.n, head.k);
}

bool try_nvfp4_fused_head_logits(const Tensor& x, const Weight& weight, Tensor& out,
                                 float logit_scale, float logit_softcap, cudaStream_t stream) {
    static const bool enabled = [] {
        const char* raw = std::getenv("LUMENFOLD_NVFP4_FUSED_SOFTCAP");
        return raw == nullptr || raw[0] == '\0' || raw[0] != '0';
    }();
    if (!enabled) { return false; }
    if (weight.qtype != QType::NVFP4_A16 && weight.qtype != QType::NVFP4) { return false; }
    if (weight.layout != QuantLayout::BlockScaleK16M128x4) { return false; }
    if (x.dtype != DType::BF16 || out.dtype != DType::BF16 || x.data == nullptr ||
        out.data == nullptr || !x.is_contiguous() || !out.is_contiguous()) {
        return false;
    }
    if (((reinterpret_cast<std::uintptr_t>(x.data) | reinterpret_cast<std::uintptr_t>(out.data)) &
         15U) != 0U) {
        return false;
    }
    if (x.ne[2] != 1 || x.ne[3] != 1 || out.ne[2] != 1 || out.ne[3] != 1 ||
        x.ne[0] != weight.k || out.ne[0] != weight.n || out.ne[1] != x.ne[1]) {
        return false;
    }
    if (!std::isfinite(logit_scale) || !std::isfinite(logit_softcap) || logit_softcap < 0.0F) {
        return false;
    }
    const std::int32_t tokens = x.ne[1];
    if (tokens < 2 || tokens > 32) { return false; }
    const Weight view = weight.qtype == QType::NVFP4_A16 ? as_nvfp4_view(weight) : weight;
    if (view.n <= 0 || (view.n % 128) != 0 || view.k <= 0 ||
        !is_nvfp4_generic_problem(view.n, view.k) || !nvfp4_generic_sliced_k(view.k)) {
        return false;
    }
    if (direct_uses_w4a4(view.n, view.k, tokens)) { return false; }
    if (nvfp4_window_gemm_admits(view, std::min<std::int32_t>(tokens, 16))) { return false; }
    validate_nvfp4_weight(view, "nvfp4 fused head");

    if (nvfp4_window_head_admits(view, tokens)) {
        launch_nvfp4_window_head_logits(x, view, out, logit_scale, logit_softcap, stream);
        return true;
    }

    constexpr std::int32_t kStep = 16;
    for (std::int32_t token_begin = 0; token_begin < tokens; token_begin += kStep) {
        const std::int32_t active = std::min(kStep, tokens - token_begin);
        auto* input = static_cast<std::uint8_t*>(x.data) +
                      static_cast<std::int64_t>(token_begin) * view.k * sizeof(std::uint16_t);
        auto* output = static_cast<std::uint8_t*>(out.data) +
                       static_cast<std::int64_t>(token_begin) * view.n * sizeof(std::uint16_t);
        Tensor input_chunk(input, DType::BF16, {view.k, active});
        Tensor output_chunk(output, DType::BF16, {view.n, active});
        launch_nvfp4_generic_small_t_epilogue(input_chunk, view, output_chunk, logit_scale,
                                              logit_softcap, stream);
    }
    return true;
}

bool nvfp4_swiglu_down_admits(const Weight& down, std::int32_t tokens) {
    if (tokens <= 0 || down.layout != QuantLayout::BlockScaleK16M128x4 ||
        !is_nvfp4_generic_problem(down.n, down.k)) {
        return false;
    }
    if (down.qtype == QType::NVFP4) { return direct_uses_w4a4(down.n, down.k, tokens); }
    if (down.qtype == QType::NVFP4_A16) { return direct_uses_w4a4(down.n, down.k, tokens); }
    return false;
}

void nvfp4_swiglu_down(const Tensor& gate, const Tensor& up, const Weight& down, Tensor& out,
                       WorkspaceArena* workspace, cudaStream_t stream) {
    const Weight view = down.qtype == QType::NVFP4_A16 ? as_nvfp4_view(down) : down;
    validate_nvfp4_weight(view, "nvfp4 swiglu down");
    const std::int32_t tokens = gate.ne[1];
    // For NVFP4_A16, callers may size their arena under A16Only (0 W4A4 bytes), so always route
    // through the pre-warmed engine-scoped direct scratch plane.
    if (workspace != nullptr && down.qtype == QType::NVFP4) {
        auto scope                       = workspace->scope();
        const Nvfp4W4a4Workspace scratch = allocate_nvfp4_w4a4_workspace(*workspace, tokens, view.k);
        launch_nvfp4_w4a4_swiglu_quantize_pair(gate, up, view, scratch, 0.0F, stream,
                                               Nvfp4ScaleLayout::Tiled);
        nvfp4_cublaslt_gemm(view, 0, view.n, scratch.codes, scratch.scales,
                            static_cast<__nv_bfloat16*>(out.data), view.n, tokens, 0.0F, stream);
        return;
    }
    DirectScratchState& st   = direct_scratch_for_current_device();
    const std::int32_t max_t = direct_scratch_max_tokens(st, view.k);
    for (std::int32_t t0 = 0; t0 < tokens; t0 += max_t) {
        const std::int32_t active = std::min(max_t, tokens - t0);
        auto* g_ptr = static_cast<std::uint8_t*>(gate.data) +
                      static_cast<std::int64_t>(t0) * view.k * sizeof(std::uint16_t);
        auto* u_ptr = static_cast<std::uint8_t*>(up.data) +
                      static_cast<std::int64_t>(t0) * view.k * sizeof(std::uint16_t);
        auto* o_ptr = static_cast<std::uint8_t*>(out.data) +
                      static_cast<std::int64_t>(t0) * view.n * sizeof(std::uint16_t);
        Tensor gc(g_ptr, DType::BF16, {view.k, active});
        Tensor uc(u_ptr, DType::BF16, {view.k, active});
        Tensor oc(o_ptr, DType::BF16, {view.n, active});
        Nvfp4W4a4Workspace scratch{static_cast<std::uint8_t*>(st.codes),
                                   static_cast<std::uint8_t*>(st.scales)};
        launch_nvfp4_w4a4_swiglu_quantize_pair(gc, uc, view, scratch, 0.0F, stream,
                                               Nvfp4ScaleLayout::Tiled);
        nvfp4_cublaslt_gemm(view, 0, view.n, scratch.codes, scratch.scales,
                            static_cast<__nv_bfloat16*>(oc.data), view.n, active, 0.0F, stream);
    }
}

} // namespace sinfer::ops::detail
