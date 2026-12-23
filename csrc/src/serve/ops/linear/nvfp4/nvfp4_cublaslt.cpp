#include "ops/linear/nvfp4/nvfp4_cublaslt.h"
#include "ops/linear/nvfp4/nvfp4_dispatch.h"
#include "ops/linear/w8a8/w4fp4_cutlass_gemm.h"

#include "core/device.h"
#include "core/engine_context.h"

#include <cublasLt.h>

#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>

namespace sinfer::ops::detail {
namespace {

constexpr std::size_t kWorkspaceBytes = std::size_t{32} << 20;

void check(cublasStatus_t status, const char* what) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("nvfp4 cuBLASLt ") + what + ": status " +
                                 std::to_string(static_cast<int>(status)));
    }
}

std::int32_t env_int(const char* name, std::int32_t fallback) {
    const char* raw = std::getenv(name);
    if (raw == nullptr || *raw == '\0') { return fallback; }
    const long parsed = std::strtol(raw, nullptr, 10);
    return parsed > 0 ? static_cast<std::int32_t>(parsed) : fallback;
}

struct PlanKey {
    std::int32_t rows;
    std::int32_t k;
    std::int32_t tokens;
    std::int32_t out_ld;
    bool accumulate;

    bool operator==(const PlanKey& other) const {
        return rows == other.rows && k == other.k && tokens == other.tokens &&
               out_ld == other.out_ld && accumulate == other.accumulate;
    }
};

struct PlanKeyHash {
    std::size_t operator()(const PlanKey& key) const {
        std::size_t h = static_cast<std::size_t>(key.rows);
        h = h * 1315423911u + static_cast<std::size_t>(key.k);
        h = h * 1315423911u + static_cast<std::size_t>(key.tokens);
        h = h * 1315423911u + static_cast<std::size_t>(key.out_ld);
        return h * 1315423911u + static_cast<std::size_t>(key.accumulate);
    }
};

// One descriptor set per problem shape; the scale pointers are rebound per call because
// they follow the weight, not the shape.
struct Plan {
    cublasLtMatmulDesc_t op    = nullptr;
    cublasLtMatrixLayout_t a   = nullptr;
    cublasLtMatrixLayout_t b   = nullptr;
    cublasLtMatrixLayout_t c   = nullptr;
    cublasLtMatmulAlgo_t algo{};
};

struct TuneKey {
    std::int32_t rows   = 0;
    std::int32_t k      = 0;
    std::int32_t bucket = 0;
    bool packed         = true;
    bool operator==(const TuneKey& other) const noexcept {
        return rows == other.rows && k == other.k && bucket == other.bucket &&
               packed == other.packed;
    }
};

struct TuneKeyHash {
    std::size_t operator()(const TuneKey& key) const noexcept {
        std::size_t h = static_cast<std::size_t>(key.rows);
        h = h * 1315423911ULL ^ static_cast<std::size_t>(key.k);
        h = h * 1315423911ULL ^ static_cast<std::size_t>(key.bucket);
        return h * 1315423911ULL ^ static_cast<std::size_t>(key.packed);
    }
};

std::int32_t tune_token_bucket(std::int32_t tokens) noexcept {
    if (tokens <= 32) { return 32; }
    if (tokens <= 64) { return 64; }
    if (tokens <= 128) { return 128; }
    if (tokens <= 192) { return 192; }
    if (tokens <= 256) { return 256; }
    if (tokens <= 384) { return 384; }
    if (tokens <= 512) { return 512; }
    if (tokens <= 768) { return 768; }
    if (tokens <= 1024) { return 1024; }
    if (tokens <= 2048) { return 2048; }
    if (tokens <= 4096) { return 4096; }
    return 8192;
}

struct DeviceState {
    cublasLtHandle_t handle = nullptr;
    void* workspace         = nullptr;
    std::unordered_map<PlanKey, Plan, PlanKeyHash> plans;
    std::unordered_map<TuneKey, cublasLtMatmulAlgo_t, TuneKeyHash> tuned_algos;
    std::mutex mutex;
};

// Homed per engine (core/engine_context.h), not per process: two models in one process must
// not share a workspace. The mutex below only serializes the enqueue; the matmuls then run
// concurrently on the engines' own streams, and a stream-K algorithm keeps its cross-CTA
// barrier flags in the workspace, so one buffer for both wedged the device under multi-model
// load -- one engine's kernel spinning on a flag the other's had overwritten. Still keyed by
// device inside: pipeline stages on several devices each run this route.
struct PlaneState {
    std::mutex mutex;
    // Keyed by (stream_slot << 32) | device so concurrent side-stream commits (e.g. DFlash
    // commit_dev->stream overlapping target layers 50-51) never share a cuBLASLt workspace
    // (Stream-K cross-CTA barriers deadlock if two streams share one workspace) or mutate
    // plan.op scale-pointer attributes concurrently.
    std::unordered_map<std::uint64_t, std::unique_ptr<DeviceState>> by_device;
    ~PlaneState() {
        // The device buffers go back. The cuBLASLt objects are left to the library: destroying
        // a handle during static teardown of the process-default context races the driver's
        // own shutdown, and an engine's handful of descriptors is not worth that.
        for (auto& [key, state] : by_device) {
            (void)key;
            if (state->workspace != nullptr) { (void)cudaFree(state->workspace); }
        }
    }
};

DeviceState& state_for_current_device(int stream_slot = nvfp4_current_stream_slot()) {
    PlaneState& plane = engine_slot<PlaneState>();
    int device        = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    const std::uint64_t key =
        (static_cast<std::uint64_t>(static_cast<std::uint32_t>(stream_slot)) << 32) |
        static_cast<std::uint32_t>(device);
    const std::lock_guard<std::mutex> lock(plane.mutex);
    auto& slot = plane.by_device[key];
    if (!slot) {
        auto state = std::make_unique<DeviceState>();
        check(cublasLtCreate(&state->handle), "create");
        CUDA_CHECK(cudaMalloc(&state->workspace, kWorkspaceBytes));
        slot = std::move(state);
    }
    return *slot;
}

// The heuristic validates the whole descriptor, so the scale pointers must be bound before
// it runs; they are rebound per call anyway.
const Plan& plan_for(DeviceState& state, const PlanKey& key, const void* a_scale,
                     const void* b_scale, const void* weight_codes, const void* activation_codes,
                     void* out, float alpha, float beta, cudaStream_t stream) {
    const auto found = state.plans.find(key);
    if (found != state.plans.end()) { return found->second; }
    Plan plan;
    check(cublasLtMatmulDescCreate(&plan.op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "desc");
    const cublasOperation_t trans_a = CUBLAS_OP_T;
    const cublasOperation_t trans_b = CUBLAS_OP_N;
    check(cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a,
                                         sizeof(trans_a)),
          "transa");
    check(cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b,
                                         sizeof(trans_b)),
          "transb");
    const cublasLtMatmulMatrixScale_t mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    check(cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode,
                                         sizeof(mode)),
          "a scale mode");
    check(cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode,
                                         sizeof(mode)),
          "b scale mode");
    check(cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_scale,
                                         sizeof(a_scale)),
          "a scale pointer");
    check(cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_scale,
                                         sizeof(b_scale)),
          "b scale pointer");
    // A is the weight [rows x k] with k contiguous, read transposed; B the activation codes
    // [tokens x k] with k contiguous; C/D the token-major output.
    check(cublasLtMatrixLayoutCreate(&plan.a, CUDA_R_4F_E2M1, key.k, key.rows, key.k), "a");
    check(cublasLtMatrixLayoutCreate(&plan.b, CUDA_R_4F_E2M1, key.k, key.tokens, key.k), "b");
    check(cublasLtMatrixLayoutCreate(&plan.c, CUDA_R_16BF, key.rows, key.tokens, key.out_ld),
          "c");
    // One-time heuristic selection per coarse (rows, k, token_bucket, packed) bucket so batch
    // drain and cold decode widths (e.g. T=16/24/30 sharing the T<=32 bucket) reuse the cached
    // algorithm via cublasLtMatmulAlgoCheck without re-running cublasLtMatmulAlgoGetHeuristic or
    // GPU timing probes. Skipped during CUDA graph capture and for beta!=0 to avoid mutating
    // caller residual output.
    const TuneKey tkey{key.rows, key.k, tune_token_bucket(key.tokens), key.out_ld == key.rows};
    if (const auto tfound = state.tuned_algos.find(tkey); tfound != state.tuned_algos.end()) {
        cublasLtMatmulHeuristicResult_t check_res{};
        if (cublasLtMatmulAlgoCheck(state.handle, plan.op, plan.a, plan.b, plan.c, plan.c,
                                    &tfound->second, &check_res) == CUBLAS_STATUS_SUCCESS &&
            check_res.workspaceSize <= kWorkspaceBytes) {
            plan.algo = tfound->second;
            return state.plans.emplace(key, plan).first->second;
        }
    }
    cublasLtMatmulPreference_t preference = nullptr;
    check(cublasLtMatmulPreferenceCreate(&preference), "preference");
    const std::size_t workspace_bytes = kWorkspaceBytes;
    check(cublasLtMatmulPreferenceSetAttribute(preference,
                                               CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                               &workspace_bytes, sizeof(workspace_bytes)),
          "workspace");
    cublasLtMatmulHeuristicResult_t results[8]{};
    int found_count = 0;
    check(cublasLtMatmulAlgoGetHeuristic(state.handle, plan.op, plan.a, plan.b, plan.c, plan.c,
                                         preference, 8, results, &found_count),
          "heuristic");
    cublasLtMatmulPreferenceDestroy(preference);
    if (found_count == 0) {
        throw std::runtime_error("nvfp4 cuBLASLt: no algorithm for rows=" +
                                 std::to_string(key.rows) + " k=" + std::to_string(key.k) +
                                 " tokens=" + std::to_string(key.tokens));
    }
    plan.algo = results[0].algo;
    if (found_count == 1) {
        state.tuned_algos[tkey] = plan.algo;
        return state.plans.emplace(key, plan).first->second;
    }
    cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
    if (found_count > 1 && beta == 0.0F && out != nullptr && weight_codes != nullptr &&
        activation_codes != nullptr &&
        cudaStreamIsCapturing(stream, &capturing) == cudaSuccess &&
        capturing == cudaStreamCaptureStatusNone) {
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        if (cudaEventCreate(&ev0) == cudaSuccess && cudaEventCreate(&ev1) == cudaSuccess) {
            float best_ms = 1e30F;
            bool picked   = false;
            for (int i = 0; i < found_count; ++i) {
                if (cublasLtMatmul(state.handle, plan.op, &alpha, weight_codes, plan.a,
                                   activation_codes, plan.b, &beta, out, plan.c, out, plan.c,
                                   &results[i].algo, state.workspace, kWorkspaceBytes,
                                   stream) != CUBLAS_STATUS_SUCCESS) {
                    continue;
                }
                if (cudaEventRecord(ev0, stream) != cudaSuccess) { break; }
                bool ok = true;
                for (int rep = 0; rep < 3; ++rep) {
                    if (cublasLtMatmul(state.handle, plan.op, &alpha, weight_codes, plan.a,
                                       activation_codes, plan.b, &beta, out, plan.c, out, plan.c,
                                       &results[i].algo, state.workspace, kWorkspaceBytes,
                                       stream) != CUBLAS_STATUS_SUCCESS) {
                        ok = false;
                        break;
                    }
                }
                if (!ok || cudaEventRecord(ev1, stream) != cudaSuccess ||
                    cudaEventSynchronize(ev1) != cudaSuccess) {
                    continue;
                }
                float ms = 0.0F;
                if (cudaEventElapsedTime(&ms, ev0, ev1) == cudaSuccess && ms < best_ms) {
                    best_ms   = ms;
                    plan.algo = results[i].algo;
                    picked    = true;
                }
            }
            if (picked) { state.tuned_algos[tkey] = plan.algo; }
            (void)cudaGetLastError();
        }
        if (ev0 != nullptr) { (void)cudaEventDestroy(ev0); }
        if (ev1 != nullptr) { (void)cudaEventDestroy(ev1); }
    }
    return state.plans.emplace(key, plan).first->second;
}

} // namespace

void nvfp4_cublaslt_prewarm() { (void)state_for_current_device(0); }
void nvfp4_cublaslt_prewarm_slot(int slot) { (void)state_for_current_device(slot); }

bool nvfp4_cublaslt_route(std::int32_t tokens) {
    static const bool enabled = [] {
        const char* raw = std::getenv("LUMENFOLD_NVFP4_CUBLASLT");
        return raw == nullptr || *raw == '\0' || std::strcmp(raw, "0") != 0;
    }();
    static const std::int32_t min_tokens =
        env_int("LUMENFOLD_NVFP4_CUBLASLT_MIN_TOKENS", kNvfp4CublasLtDefaultMinTokens);
    return enabled && tokens >= min_tokens;
}

namespace {

constexpr int kCutlassPolicy = -2;
constexpr int kRowsPolicy    = -3; // the rows >= 4096 rule on every device, GB10 included

int cutlass_tile_setting() {
    static const int tile = [] {
        const char* raw = std::getenv("LUMENFOLD_NVFP4_CUTLASS");
        if (raw == nullptr || *raw == '\0') { return kCutlassPolicy; }
        const std::string_view value(raw);
        if (value == "off" || value == "0" || value == "cublaslt") { return -1; }
        if (value == "128") { return 0; }
        if (value == "256") { return 1; }
        if (value == "256sk") { return 2; }
        if (value == "128sk") { return 3; }
        if (value == "256swap") { return 4; }
        if (value == "128swap") { return 5; }
        if (value == "rows") { return kRowsPolicy; }
        return kCutlassPolicy;
    }();
    return tile;
}

bool device_is_gb10() noexcept {
    static const bool gb10 = [] {
        int device = 0, major = 0, minor = 0;
        if (cudaGetDevice(&device) != cudaSuccess ||
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        return major == 12 && minor == 1;
    }();
    return gb10;
}

// GB10 (sm_121). MEASURED (sinfer_nvfp4_route_bench, DGX Spark, the 13 NVFP4 projection shapes of
// Gemma 4 E2B, E4B, 12B and 31B, widths 2 to 2048): below 64 tokens the 256 tile the other
// policy takes averaged 1.9x cuBLASLt's time on rows >= 4096 (up to 2.3x, and 3.5x the best
// tile's), and the generic shapes run this route from two tokens up (one token takes the
// GEMV). cuBLASLt leads the small problems but collapses on the large ones (1.75 to 3.7 times
// the best tile on the MLP projections from about 4e10 multiply-adds). Summed over all 208
// cells this rule came within 3.5% of the best tile per cell, the other policy 28%:
//   - n*k*T >= 1e11: the 256 tile, never more than 1.15x the best tile there;
//   - n*k*T >= 3e10: the 128 swap tile, ahead of cuBLASLt's cliff (the earliest seen, at
//     4.4e10 on 43008 x 5376);
//   - below 64 tokens, mid-size weights (n >= 3840, n*k < 5.5e7): the 256 swap tile, up to
//     1.7x faster than cuBLASLt on the query/key/value and output projections, at worst 6%
//     slower;
//   - otherwise cuBLASLt.
int gb10_tile(std::int64_t rows, std::int64_t k, std::int64_t tokens) noexcept {
    const std::int64_t weight = rows * k;
    const std::int64_t work   = weight * tokens;
    if (work >= 100'000'000'000LL) { return 1; }
    if (work >= 30'000'000'000LL) { return 5; }
    if (tokens < 64 && rows >= 3840 && weight < 55'000'000LL) { return 4; }
    return -1;
}

} // namespace

int nvfp4_cutlass_tile_for(std::int32_t rows, std::int32_t k, std::int32_t tokens) {
    const int setting = cutlass_tile_setting();
    if (setting != kCutlassPolicy && setting != kRowsPolicy) { return setting; }
    if (setting == kCutlassPolicy && device_is_gb10()) { return gb10_tile(rows, k, tokens); }
    // RTX 5090 cold-L2 (256 MiB flush) measured winners across Muse-Glimmer-1.5 shapes
    // (qwen4exp K=2560/6144/17408 untouched).
    if (k == 6656) {
        if (rows >= 100000) { // lm_head [202112, 6656]
            if (tokens <= 192) { return 4; }
            if (tokens <= 384) { return -1; }
            return 4;
        }
        if (rows >= 16384) { // mlp gate/up [19968, 6656]
            if (tokens <= 48) { return 4; }
            if (tokens <= 160) { return -1; }
            if (tokens <= 320) { return 4; }
            return 1;
        }
        if (rows >= 8192) { // attn qkvg [8704, 6656]
            if (tokens <= 16) { return -1; }
            if (tokens <= 24) { return 3; }
            if (tokens <= 48) { return -1; }
            if (tokens <= 160) { return 0; }
            if (tokens <= 192) { return -1; }
            if (tokens <= 320) { return 1; }
            if (tokens <= 448) { return 3; }
            return 4;
        }
        if (rows >= 2048) { // attn q/gate [4096, 6656]
            if (tokens <= 384) { return -1; }
            if (tokens <= 2560) { return 1; }
            return 2;
        }
        return -1; // attn k/v, dflash k/v
    }
    if (k == 19968) { // mlp down [6656, 19968]
        if (tokens <= 288) { return -1; }
        if (tokens <= 640) { return 3; }
        if (tokens <= 2560) { return 2; }
        return 1;
    }
    if (k == 4096) { // attn o [6656, 4096]
        return tokens <= 384 ? -1 : 1;
    }
    if (k == 33280) { // dflash feature_projection [6656, 33280]
        return tokens <= 320 ? -1 : 3;
    }
    return rows >= 4096 ? 1 : -1;
}

void nvfp4_cublaslt_gemm(const Weight& weight, std::int32_t row_begin, std::int32_t rows,
                         const std::uint8_t* activation_codes,
                         const std::uint8_t* activation_tiled_scales, __nv_bfloat16* out,
                         std::int32_t out_ld, std::int32_t tokens, float beta,
                         cudaStream_t stream) {
    if (row_begin < 0 || rows <= 0 || (row_begin % 128) != 0 || (rows % 128) != 0 ||
        row_begin + rows > weight.n) {
        throw std::invalid_argument("nvfp4 cuBLASLt: row slice must be 128-aligned");
    }
    if (weight.k <= 0 || (weight.k % 64) != 0 || tokens <= 0 || out_ld < rows) {
        throw std::invalid_argument("nvfp4 cuBLASLt: invalid problem");
    }
    const auto* weight_codes = static_cast<const std::uint8_t*>(weight.qdata) +
                               static_cast<std::size_t>(row_begin) * (weight.k / 2);
    const auto* weight_scales = static_cast<const std::uint8_t*>(weight.scales) +
                                static_cast<std::size_t>(row_begin / 128) * (weight.k / 64) * 512;
    // The CUTLASS route first, where the policy takes it: the same operands and layouts, a
    // packed [rows, tokens] output (so only when the leading dimension is the slice's rows),
    // beta 1 as the residual variant. A launch it cannot configure falls through to cuBLASLt.
    if (const int tile = nvfp4_cutlass_tile_for(rows, weight.k, tokens); tile >= 0 && out_ld == rows &&
        (beta == 0.0F || beta == 1.0F)) {
        const float alpha = 1.0F / (weight.input_scale_divisor * weight.weight_scale_divisor);
        if (nvfp4_cutlass_gemm(activation_codes, activation_tiled_scales, weight_codes,
                               weight_scales, alpha, beta == 1.0F ? out : nullptr, out, tokens,
                               rows, weight.k, tile, stream)) {
            return;
        }
    }
    DeviceState& state = state_for_current_device();
    const std::lock_guard<std::mutex> lock(state.mutex);
    const void* a_scale = weight_scales;
    const void* b_scale = activation_tiled_scales;
    const float alpha_probe = 1.0F / (weight.input_scale_divisor * weight.weight_scale_divisor);
    const Plan& plan = plan_for(state, PlanKey{rows, weight.k, tokens, out_ld, beta != 0.0F},
                                a_scale, b_scale, weight_codes, activation_codes, out,
                                alpha_probe, beta, stream);
    check(cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_scale,
                                         sizeof(a_scale)),
          "a scale pointer");
    check(cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_scale,
                                         sizeof(b_scale)),
          "b scale pointer");
    const float alpha = 1.0F / (weight.input_scale_divisor * weight.weight_scale_divisor);
    check(cublasLtMatmul(state.handle, plan.op, &alpha, weight_codes, plan.a, activation_codes,
                         plan.b, &beta, out, plan.c, out, plan.c, &plan.algo, state.workspace,
                         kWorkspaceBytes, stream),
          "matmul");
}

} // namespace sinfer::ops::detail
