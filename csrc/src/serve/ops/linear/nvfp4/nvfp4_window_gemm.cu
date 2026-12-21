#include "ops/linear/nvfp4/nvfp4_window_gemm.h"

#include "core/device.h"
#include "core/engine_context.h"
#include "ops/kernel/func_attribute.cuh"
#include "ops/linear/nvfp4/nvfp4_dispatch.h"
#include "ops/linear/nvfp4/nvfp4_window_gemm.cuh"

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace sinfer::ops::detail {
namespace {

constexpr int kWgMaxKs           = 6;
constexpr int kWgMaxT            = 32;
constexpr int kWgMaxOutRows      = 16384;
constexpr std::size_t kWgPartBytes =
    static_cast<std::size_t>(kWgMaxKs) * kWgMaxT * kWgMaxOutRows * sizeof(float); // 12 MiB/slot

struct WgMapKey {
    const void* ptr   = nullptr;
    std::int32_t rows = 0;
    std::int32_t k    = 0;
    std::int32_t rs   = 0;
    bool operator==(const WgMapKey& o) const noexcept {
        return ptr == o.ptr && rows == o.rows && k == o.k && rs == o.rs;
    }
};

struct WgMapKeyHash {
    std::size_t operator()(const WgMapKey& key) const noexcept {
        std::size_t h = reinterpret_cast<std::size_t>(key.ptr);
        h ^= static_cast<std::size_t>(key.rows) * 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= static_cast<std::size_t>(key.k) * 0xbf58476d1ce4e5b9ULL + (h << 6) + (h >> 2);
        h ^= static_cast<std::size_t>(key.rs) * 0x94d049bb133111ebULL + (h << 6) + (h >> 2);
        return h;
    }
};

Nvfp4WgMap get_code_map(const void* w_codes, std::int32_t rows, std::int32_t k, std::int32_t rs) {
    static std::mutex mu;
    static std::unordered_map<WgMapKey, Nvfp4WgMap, WgMapKeyHash> cache;
    const WgMapKey key{w_codes, rows, k, rs};
    const std::lock_guard<std::mutex> lock(mu);
    if (auto it = cache.find(key); it != cache.end()) { return it->second; }

    CUtensorMap map{};
    const cuuint64_t dim[2]    = {static_cast<cuuint64_t>(k / 2), static_cast<cuuint64_t>(rows)};
    const cuuint64_t stride[1] = {static_cast<cuuint64_t>(k / 2)};
    const cuuint32_t box[2]    = {128U, static_cast<cuuint32_t>(rs)};
    const cuuint32_t elem[2]   = {1U, 1U};
    const CUresult st = cuTensorMapEncodeTiled(
        &map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(w_codes), dim, stride, box, elem,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (st != CUDA_SUCCESS) {
        const char* name = nullptr;
        (void)cuGetErrorName(st, &name);
        throw std::runtime_error(std::string("nvfp4_window_gemm cuTensorMapEncodeTiled failed: ") +
                                 (name != nullptr ? name : "CUDA error"));
    }
    Nvfp4WgMap out{};
    std::memcpy(&out, &map, sizeof(out));
    return cache.emplace(key, out).first->second;
}

std::uint64_t wg_slot_key(int device, int slot) noexcept {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(slot)) << 32) |
           static_cast<std::uint32_t>(device);
}

struct WgPartialPlane {
    std::mutex mu;
    std::unordered_map<std::uint64_t, float*> by_dev_slot;
    ~WgPartialPlane() {
        for (auto& [k, ptr] : by_dev_slot) {
            (void)k;
            if (ptr != nullptr) { (void)cudaFree(ptr); }
        }
    }
};

float* get_wg_partials(int stream_slot = nvfp4_current_stream_slot()) {
    WgPartialPlane& plane = engine_slot<WgPartialPlane>();
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    const std::uint64_t key = wg_slot_key(device, stream_slot);
    const std::lock_guard<std::mutex> lock(plane.mu);
    if (auto it = plane.by_dev_slot.find(key); it != plane.by_dev_slot.end()) {
        return it->second;
    }
    float* ptr = nullptr;
    CUDA_CHECK(cudaMalloc(&ptr, kWgPartBytes));
    plane.by_dev_slot.emplace(key, ptr);
    return ptr;
}

template <class Kernel>
void ensure_smem(Kernel kernel, int smem_bytes) {
    CUDA_CHECK(::sinfer::ops::set_func_attribute_per_device(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
    CUDA_CHECK(::sinfer::ops::set_func_attribute_per_device(
        kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
}

bool valid_wg_weight(const Weight& w) noexcept {
    return (w.qtype == QType::NVFP4 || w.qtype == QType::NVFP4_A16) &&
           w.layout == QuantLayout::BlockScaleK16M128x4 &&
           w.qdata != nullptr && w.scales != nullptr &&
           w.n > 0 && (w.n % 128) == 0 && w.k > 0 && (w.k % 256) == 0 &&
           w.weight_scale_divisor > 0.0F;
}

bool nvfp4_wg_t16_tuned_enabled() noexcept {
    static const bool enabled = [] {
        const char* raw = std::getenv("LUMENFOLD_NVFP4_WG_T16_TUNED");
        return !(raw != nullptr && raw[0] == '0' && raw[1] == '\0');
    }();
    return enabled;
}

bool fused_ablate_reduce_ks_enabled() noexcept {
    static const bool enabled = [] {
        const char* raw = std::getenv("LUMENFOLD_FUSED_ABLATE_REDUCE_KS");
        return !(raw != nullptr && raw[0] == '0' && raw[1] == '\0');
    }();
    return enabled;
}

template <int RS, int KS, bool SplitOut, bool EmitReduce = true>
Nvfp4WindowPartials launch_splitk(const Tensor& x, const Weight& weight, __nv_bfloat16* out_ptr,
                                  const Nvfp4WgSplitDest4& dst, cudaStream_t stream) {
    const int T = x.ne[1];
    const Nvfp4WgMap map0 = get_code_map(weight.qdata, weight.n, weight.k, RS);
    const Nvfp4WgMap map1{};
    const float alpha = 1.0F / weight.weight_scale_divisor;
    float* const partials = get_wg_partials();
    const dim3 grid(static_cast<unsigned>(weight.n / RS), static_cast<unsigned>(KS));
    if (T <= 8) {
        using C = Nvfp4WgCfg<RS, 2, 2, 1, 1, false>;
        const auto k = nvfp4_window_gemm_tma_kernel<RS, 2, 2, 1, 1, false, KS, 2>;
        ensure_smem(k, C::kSmemBytes);
        CUDA_CHECK(sinfer::pdl::launch_dependent(
            {grid, dim3(C::kThreads), static_cast<std::size_t>(C::kSmemBytes), stream}, k,
            map0, map1, static_cast<const std::uint8_t*>(weight.scales),
            static_cast<const std::uint8_t*>(nullptr), alpha, 0.0F,
            static_cast<const __nv_bfloat16*>(x.data), weight.k, T, weight.n, out_ptr, partials));
    } else if (T <= 16) {
        if constexpr (RS == 64) {
            if (nvfp4_wg_t16_tuned_enabled()) {
                // CS=2, NT=1 doubles active warps/CTA (4 vs 2) sharing the same TMA weight tile,
                // halving activation registers and lifting o_proj/qkvg bandwidth toward peak.
                using C = Nvfp4WgCfg<RS, 2, 2, 1, 2, false>;
                const auto k = nvfp4_window_gemm_tma_kernel<RS, 2, 2, 1, 2, false, KS, 2>;
                ensure_smem(k, C::kSmemBytes);
                CUDA_CHECK(sinfer::pdl::launch_dependent(
                    {grid, dim3(C::kThreads), static_cast<std::size_t>(C::kSmemBytes), stream}, k,
                    map0, map1, static_cast<const std::uint8_t*>(weight.scales),
                    static_cast<const std::uint8_t*>(nullptr), alpha, 0.0F,
                    static_cast<const __nv_bfloat16*>(x.data), weight.k, T, weight.n, out_ptr,
                    partials));
            } else {
                using C = Nvfp4WgCfg<RS, 2, 2, 2, 1, false>;
                const auto k = nvfp4_window_gemm_tma_kernel<RS, 2, 2, 2, 1, false, KS, 2>;
                ensure_smem(k, C::kSmemBytes);
                CUDA_CHECK(sinfer::pdl::launch_dependent(
                    {grid, dim3(C::kThreads), static_cast<std::size_t>(C::kSmemBytes), stream}, k,
                    map0, map1, static_cast<const std::uint8_t*>(weight.scales),
                    static_cast<const std::uint8_t*>(nullptr), alpha, 0.0F,
                    static_cast<const __nv_bfloat16*>(x.data), weight.k, T, weight.n, out_ptr,
                    partials));
            }
        } else {
            using C = Nvfp4WgCfg<RS, 2, 2, 2, 1, false>;
            const auto k = nvfp4_window_gemm_tma_kernel<RS, 2, 2, 2, 1, false, KS, 2>;
            ensure_smem(k, C::kSmemBytes);
            CUDA_CHECK(sinfer::pdl::launch_dependent(
                {grid, dim3(C::kThreads), static_cast<std::size_t>(C::kSmemBytes), stream}, k,
                map0, map1, static_cast<const std::uint8_t*>(weight.scales),
                static_cast<const std::uint8_t*>(nullptr), alpha, 0.0F,
                static_cast<const __nv_bfloat16*>(x.data), weight.k, T, weight.n, out_ptr, partials));
        }
    } else {
        using C = Nvfp4WgCfg<RS, 2, 2, 2, 2, false>;
        // 1-block kAhead drops register count to <=128, enabling 2 CTAs/SM even for CS=2.
        constexpr int kMinBlk = (RS >= 128) ? 1 : 2;
        const auto k = nvfp4_window_gemm_tma_kernel<RS, 2, 2, 2, 2, false, KS, kMinBlk>;
        ensure_smem(k, C::kSmemBytes);
        CUDA_CHECK(sinfer::pdl::launch_dependent(
            {grid, dim3(C::kThreads), static_cast<std::size_t>(C::kSmemBytes), stream}, k,
            map0, map1, static_cast<const std::uint8_t*>(weight.scales),
            static_cast<const std::uint8_t*>(nullptr), alpha, 0.0F,
            static_cast<const __nv_bfloat16*>(x.data), weight.k, T, weight.n, out_ptr, partials));
    }
    if constexpr (EmitReduce) {
        const int total4 = (weight.n * T + 3) / 4;
        const int rgrid  = (total4 + 255) / 256;
        CUDA_CHECK(sinfer::pdl::launch_dependent(
            {dim3(static_cast<unsigned>(rgrid)), dim3(256), 0, stream},
            nvfp4_window_reduce_ks_kernel<KS, SplitOut>,
            partials, alpha, weight.n, T, out_ptr, dst));
    }
    CUDA_CHECK(cudaGetLastError());
    return {partials, alpha, KS};
}

} // namespace

bool nvfp4_window_gemm_enabled() noexcept {
    static const bool enabled = [] {
        const char* raw = std::getenv("LUMENFOLD_NVFP4_WINDOW_GEMM");
        return !(raw != nullptr && raw[0] == '0' && raw[1] == '\0');
    }();
    return enabled;
}

void nvfp4_window_gemm_prewarm_slot(int slot) {
    if (!nvfp4_window_gemm_enabled()) { return; }
    (void)get_wg_partials(slot);
}

std::int32_t nvfp4_window_gemm_max_t() noexcept {
    static const std::int32_t max_t = [] {
        const char* raw = std::getenv("LUMENFOLD_NVFP4_WINDOW_GEMM_MAX_T");
        if (raw != nullptr && *raw != '\0') {
            char* end        = nullptr;
            const long value = std::strtol(raw, &end, 10);
            if (end != raw && *end == '\0' && value >= 1 && value <= kWgMaxT) {
                return static_cast<std::int32_t>(value);
            }
        }
        return std::int32_t{16};
    }();
    return max_t;
}

std::int32_t nvfp4_window_fused_split_max_t() noexcept {
    static const std::int32_t max_t = [] {
        const char* raw = std::getenv("LUMENFOLD_NVFP4_WINDOW_FUSED_SPLIT_MAX_T");
        if (raw != nullptr && *raw != '\0') {
            char* end        = nullptr;
            const long value = std::strtol(raw, &end, 10);
            if (end != raw && *end == '\0' && value >= 1 && value <= kWgMaxT) {
                return static_cast<std::int32_t>(value);
            }
        }
        return std::int32_t{32};
    }();
    return max_t;
}

std::int32_t nvfp4_window_swiglu_max_t() noexcept {
    static const std::int32_t max_t = [] {
        const char* raw = std::getenv("LUMENFOLD_NVFP4_WINDOW_SWIGLU_MAX_T");
        if (raw != nullptr && *raw != '\0') {
            char* end        = nullptr;
            const long value = std::strtol(raw, &end, 10);
            if (end != raw && *end == '\0' && value >= 1 && value <= kWgMaxT) {
                return static_cast<std::int32_t>(value);
            }
        }
        return std::int32_t{32};
    }();
    return max_t;
}

bool nvfp4_window_gemm_admits(const Weight& weight, std::int32_t tokens) noexcept {
    return nvfp4_window_gemm_enabled() && tokens >= 2 && tokens <= nvfp4_window_gemm_max_t() &&
           valid_wg_weight(weight) && weight.n <= kWgMaxOutRows;
}

bool nvfp4_window_fused_split_admits(const Weight& fused_weight, std::int32_t tokens) noexcept {
    return nvfp4_window_gemm_enabled() && tokens >= 2 &&
           tokens <= nvfp4_window_fused_split_max_t() && valid_wg_weight(fused_weight) &&
           fused_weight.n <= kWgMaxOutRows;
}

bool nvfp4_window_swiglu_admits(const Weight& gate, const Weight& up,
                                std::int32_t tokens) noexcept {
    return nvfp4_window_gemm_enabled() && tokens >= 2 && tokens <= nvfp4_window_swiglu_max_t() &&
           valid_wg_weight(gate) && valid_wg_weight(up) &&
           gate.n == up.n && gate.k == up.k && gate.n < 100000;
}

bool nvfp4_window_gemm_partials_admits(const Weight& weight, std::int32_t tokens) noexcept {
    return fused_ablate_reduce_ks_enabled() && nvfp4_window_gemm_admits(weight, tokens);
}

void launch_nvfp4_window_gemm(const Tensor& x, const Weight& weight, Tensor& out,
                              cudaStream_t stream) {
    const Nvfp4WgSplitDest4 dst{};
    auto* const out_ptr = static_cast<__nv_bfloat16*>(out.data);
    if (weight.k >= 16384) {
        // down (6656x19968) & df_fc (6656x33280): RS=128, KS=6 -> 312 CTAs, ~1,360-1,460 GB/s cold-L2.
        (void)launch_splitk<128, 6, false, true>(x, weight, out_ptr, dst, stream);
    } else if (weight.n <= 4096) {
        // Narrow projections (e.g. dflash qkv 2048x6656): RS=64, KS=6 -> 192 CTAs.
        (void)launch_splitk<64, 6, false, true>(x, weight, out_ptr, dst, stream);
    } else if (nvfp4_wg_t16_tuned_enabled() && ((weight.k / 256) % 4) == 0) {
        // attn_o (6656x4096): 16 K-chunks / KS=4 = exact 4 chunks/slice (0 tail imbalance, 416 CTAs).
        (void)launch_splitk<64, 4, false, true>(x, weight, out_ptr, dst, stream);
    } else {
        // qkvg (6144x6656): RS=64, KS=3 -> 288 CTAs (26 chunks -> 9, 9, 8).
        (void)launch_splitk<64, 3, false, true>(x, weight, out_ptr, dst, stream);
    }
}

Nvfp4WindowPartials launch_nvfp4_window_gemm_partials(const Tensor& x, const Weight& weight,
                                                      cudaStream_t stream) {
    const Nvfp4WgSplitDest4 dst{};
    if (weight.k >= 16384) {
        return launch_splitk<128, 6, false, false>(x, weight, nullptr, dst, stream);
    }
    if (weight.n <= 4096) {
        return launch_splitk<64, 6, false, false>(x, weight, nullptr, dst, stream);
    }
    if (nvfp4_wg_t16_tuned_enabled() && ((weight.k / 256) % 4) == 0) {
        return launch_splitk<64, 4, false, false>(x, weight, nullptr, dst, stream);
    }
    return launch_splitk<64, 3, false, false>(x, weight, nullptr, dst, stream);
}

void launch_nvfp4_window_swiglu(const Tensor& x, const Weight& gate, const Weight& up,
                                Tensor& out, cudaStream_t stream) {
    const int T = x.ne[1];
    // RS=64, MW=2, ST=2, KS=1 (46 KiB SMEM -> 2 CTAs/SM, 312 CTAs for F=19968).
    // Full-chunk kAhead hits ~1,480-1,504 GB/s cold-L2 with zero partials & zero silu_and_mul launch.
    const Nvfp4WgMap map_g = get_code_map(gate.qdata, gate.n, gate.k, 64);
    const Nvfp4WgMap map_u = get_code_map(up.qdata, up.n, up.k, 64);
    const float alpha_g = 1.0F / gate.weight_scale_divisor;
    const float alpha_u = 1.0F / up.weight_scale_divisor;
    const dim3 grid(static_cast<unsigned>(gate.n / 64));
    if (T <= 8) {
        using C = Nvfp4WgCfg<64, 2, 2, 1, 1, true>;
        const auto k = nvfp4_window_gemm_tma_kernel<64, 2, 2, 1, 1, true, 1, 2>;
        ensure_smem(k, C::kSmemBytes);
        CUDA_CHECK(sinfer::pdl::launch_dependent(
            {grid, dim3(C::kThreads), static_cast<std::size_t>(C::kSmemBytes), stream}, k,
            map_g, map_u, static_cast<const std::uint8_t*>(gate.scales),
            static_cast<const std::uint8_t*>(up.scales), alpha_g, alpha_u,
            static_cast<const __nv_bfloat16*>(x.data), gate.k, T, gate.n,
            static_cast<__nv_bfloat16*>(out.data), static_cast<float*>(nullptr)));
    } else if (T <= 16) {
        using C = Nvfp4WgCfg<64, 2, 2, 2, 1, true>;
        const auto k = nvfp4_window_gemm_tma_kernel<64, 2, 2, 2, 1, true, 1, 2>;
        ensure_smem(k, C::kSmemBytes);
        CUDA_CHECK(sinfer::pdl::launch_dependent(
            {grid, dim3(C::kThreads), static_cast<std::size_t>(C::kSmemBytes), stream}, k,
            map_g, map_u, static_cast<const std::uint8_t*>(gate.scales),
            static_cast<const std::uint8_t*>(up.scales), alpha_g, alpha_u,
            static_cast<const __nv_bfloat16*>(x.data), gate.k, T, gate.n,
            static_cast<__nv_bfloat16*>(out.data), static_cast<float*>(nullptr)));
    } else {
        using C = Nvfp4WgCfg<64, 2, 2, 2, 2, true>;
        // Aliased xchg (41 KiB SMEM) + 1-block kAhead (<=128 regs) fit 2 CTAs/SM at T=17..32!
        const auto k = nvfp4_window_gemm_tma_kernel<64, 2, 2, 2, 2, true, 1, 2>;
        ensure_smem(k, C::kSmemBytes);
        CUDA_CHECK(sinfer::pdl::launch_dependent(
            {grid, dim3(C::kThreads), static_cast<std::size_t>(C::kSmemBytes), stream}, k,
            map_g, map_u, static_cast<const std::uint8_t*>(gate.scales),
            static_cast<const std::uint8_t*>(up.scales), alpha_g, alpha_u,
            static_cast<const __nv_bfloat16*>(x.data), gate.k, T, gate.n,
            static_cast<__nv_bfloat16*>(out.data), static_cast<float*>(nullptr)));
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_nvfp4_window_fused_split(const Tensor& x, const Weight& fused_weight,
                                     __nv_bfloat16* const* ptrs, const std::int32_t* offsets,
                                     const std::int32_t* rows, std::int32_t count,
                                     cudaStream_t stream) {
    Nvfp4WgSplitDest4 dst{};
    dst.count = count;
    for (int i = 0; i < count; ++i) {
        dst.ptr[i]    = ptrs[i];
        dst.offset[i] = offsets[i];
        dst.rows[i]   = rows[i];
    }
    if (fused_weight.n <= 4096) {
        (void)launch_splitk<64, 6, true, true>(x, fused_weight, nullptr, dst, stream);
    } else {
        (void)launch_splitk<64, 3, true, true>(x, fused_weight, nullptr, dst, stream);
    }
}

} // namespace sinfer::ops::detail
