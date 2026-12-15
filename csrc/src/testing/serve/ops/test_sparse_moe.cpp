#include "ops/parallel_rows.h"
#include "ops/nvfp4_device.h"

#include "api/ops/sparse_moe.h"

#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <future>
#include <thread>
#include <utility>
#include <vector>

using namespace sinfer;
using namespace sinfer::test;

namespace {

// SparseMoe is the exact qwen3_6_35b_a3b post-mixer Op. qwen3_6_27b has a dense SwiGLU
// post-mixer and therefore contributes no second SparseMoe geometry.
/// Which codecs a run exercises. Independent of the mixture, so it is declared once and both
/// instantiations below take it.
inline std::int32_t effective_trtllm_min_tokens() noexcept {
    const char* raw = std::getenv("LUMENFOLD_MOE_TRTLLM_MIN");
    if (raw == nullptr || *raw == '\0') { return ops::kSparseMoeTrtllmMinTokens; }
    const long parsed = std::strtol(raw, nullptr, 10);
    return parsed > 0 ? static_cast<std::int32_t>(parsed) : ops::kSparseMoeTrtllmMinTokens;
}

inline bool tma_prefill_moe_enabled() noexcept {
    const char* raw = std::getenv("LUMENFOLD_SM120_TMA_PREFILL_MOE");
    return raw == nullptr || *raw == '\0' || std::strcmp(raw, "0") != 0;
}

struct CodecProfile {
    const char* name;
    QType routed_gate_up;
    QType routed_down;
    std::span<const std::int32_t> token_cases;
    bool verify_graph_replay;
    std::int32_t runner_min_tokens = effective_trtllm_min_tokens();
};

/// One registered mixture's constants, as the kernels' own instantiation blocks spell them.
/// `kSharedGateRows` is zero where the mixture has no always-on expert, and the fixture reads
/// that as "bind no shared weights" rather than "bind empty ones".
#define SINFER_MOE_TEST_GEOMETRY(Registered)                                                       \
    constexpr ops::SparseMoeGeometry kGeometry = (Registered);                                     \
    constexpr std::int32_t kHidden         = kGeometry.hidden;                                     \
    constexpr std::int32_t kExperts        = kGeometry.experts;                                    \
    constexpr std::int32_t kTopK           = kGeometry.experts_per_token;                          \
    constexpr std::int32_t kIntermediate   = kGeometry.intermediate;                               \
    constexpr std::int32_t kExpertGateRows = kGeometry.expert_rows();                              \
    constexpr std::int32_t kRoutedGateRows = kGeometry.routed_gate_rows();                         \
    constexpr std::int32_t kRoutedDownRows = kGeometry.routed_down_rows();                          \
    constexpr std::int32_t kSharedGateRows = kGeometry.shared_rows();                              \
    constexpr bool kHasShared              = kGeometry.has_shared();                                    \
    constexpr bool kSharedGated            = kGeometry.shared_gated;                               \
    constexpr bool kSigmoidRouter =                                                                \
        kGeometry.gating == ops::SparseMoeGating::SigmoidBiasTopK;                                 \
    constexpr float kRoutedScale           = kGeometry.routed_scale;                               \
    constexpr float kSwigluLimit           = kGeometry.swiglu_limit;                               \
    constexpr ops::GatedActivation kActivation = kGeometry.activation;                             \
    constexpr bool kPerExpertScaled        = kGeometry.per_expert_scaled;

namespace qwen36 {
SINFER_MOE_TEST_GEOMETRY(ops::kSparseMoeQwen36Geometry)
#include "ops/test_sparse_moe_body.inc"
} // namespace qwen36

namespace qwen35_122b {
SINFER_MOE_TEST_GEOMETRY(ops::kSparseMoeQwen35_122BGeometry)
#include "ops/test_sparse_moe_body.inc"
} // namespace qwen35_122b

namespace qwen3_moe {
SINFER_MOE_TEST_GEOMETRY(ops::kSparseMoeQwen3MoeGeometry)
#include "ops/test_sparse_moe_body.inc"
} // namespace qwen3_moe

namespace qwen3_moe_235b {
SINFER_MOE_TEST_GEOMETRY(ops::kSparseMoeQwen3Moe235BGeometry)
#include "ops/test_sparse_moe_body.inc"
} // namespace qwen3_moe_235b

namespace glm53 {
SINFER_MOE_TEST_GEOMETRY(ops::kSparseMoeGlm53Geometry)
#include "ops/test_sparse_moe_body.inc"
} // namespace glm53

// Gemma 4 26B-A4B: GELU-gated experts, a learned per-expert scale on the renormalised routing
// weights, and no always-on expert. The W8 profile is the served BF16 conversion's; the NVFP4 one
// is an NVFP4 export's, with the runner computing `gelu_tanh(gate) * up` between its GEMMs.
namespace gemma4 {
SINFER_MOE_TEST_GEOMETRY(ops::kSparseMoeGemma4Geometry)
#include "ops/test_sparse_moe_body.inc"
} // namespace gemma4

namespace lfm2_moe32 {
SINFER_MOE_TEST_GEOMETRY(ops::kSparseMoeLfm2Moe32Geometry)
#include "ops/test_sparse_moe_body.inc"
}

namespace lfm2_moe64 {
SINFER_MOE_TEST_GEOMETRY(ops::kSparseMoeLfm2Moe64Geometry)
#include "ops/test_sparse_moe_body.inc"
}

/// Block-FP8 routed experts are admitted on Hopper only: their wide rounds have no other kernel.
bool hopper_device(const char* what) {
    int device = 0, major = 0, minor = 0;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess) {
        return false;
    }
    if (major == 9 && minor == 0) { return true; }
    std::printf("SKIP %s: block-FP8 experts need an sm_90 device (this one is sm_%d%d)\n", what,
                major, minor);
    return false;
}

int run_lfm2() {
    constexpr std::array<std::int32_t, 5> tokens{{1, 4, 19, 20, 129}};
    const CodecProfile profile{"lfm2_moe w8+w8", QType::W8G32_F16S, QType::W8G32_F16S,
                               tokens, true};
    return lfm2_moe32::run_profile(profile) + lfm2_moe64::run_profile(profile);
}

int run_small_t_overwrite_and_replays() {
    using namespace qwen36;
    const std::vector<float> router         = make_router();
    const std::vector<std::uint16_t> r_bits = bf16_bits(router);
    DeviceBuffer device_router              = to_device(r_bits);
    DeviceRowSplit routed_gate(QType::NVFP4, kRoutedGateRows, kHidden);
    DeviceRowSplit routed_down(QType::NVFP4, kRoutedDownRows, kIntermediate);
    DeviceRowSplit shared_gate(QType::W8G32_F16S, kSharedGateRows, kHidden);
    DeviceRowSplit shared_down(QType::W8G32_F16S, kHidden, kIntermediate);

    std::vector<float> gu_scales(static_cast<std::size_t>(kExperts) * 2, 1.0f);
    std::vector<float> dn_scales(static_cast<std::size_t>(kExperts), 1.0f);
    std::vector<int> expert_ids;
    for (const RoutePattern& route : kRoutePatterns) {
        for (int expert : route.selected) {
            if (std::find(expert_ids.begin(), expert_ids.end(), expert) == expert_ids.end()) {
                expert_ids.push_back(expert);
            }
        }
    }
    std::sort(expert_ids.begin(), expert_ids.end());

    std::vector<HostExpert> experts;
    for (int expert : expert_ids) {
        const float factor = 0.8f + static_cast<float>((expert * 3) % 11) * 0.045f;
        const auto gu_src  = make_gate_up(kExpertGateRows, kHidden, 100U + expert, factor);
        const auto dn_src  = make_down(kHidden, kIntermediate, 300U + expert, factor);
        const float g_sc   = 0.55f + static_cast<float>((expert * 7) % 13) * 0.07f;
        const float d_sc   = 0.71f + static_cast<float>((expert * 3) % 17) * 0.05f;
        gu_scales[static_cast<std::size_t>(expert) * 2]     = g_sc;
        gu_scales[static_cast<std::size_t>(expert) * 2 + 1] = g_sc;
        dn_scales[static_cast<std::size_t>(expert)]         = d_sc;
        auto gu = swap_halves_of_dequant(
            pack_nvfp4(swap_halves(gu_src, kHidden), kExpertGateRows, kHidden, {g_sc, g_sc}),
            kHidden);
        auto dn = pack_nvfp4(dn_src, kHidden, kIntermediate, {d_sc});
        routed_gate.copy_rows(gu, expert * kExpertGateRows);
        routed_down.copy_rows(dn, expert * kHidden);
        experts.push_back({expert, std::move(gu), std::move(dn)});
    }
    const auto sg_host = quantized_weight::pack_w8g32_row_split(
        make_gate_up(kSharedGateRows, kHidden, 0x512U, 0.93f), kSharedGateRows, kHidden);
    const auto sd_host = quantized_weight::pack_w8g32_row_split(
        make_down(kHidden, kIntermediate, 0x731U, 0.87f), kHidden, kIntermediate);
    shared_gate.copy_rows(sg_host, 0);
    shared_down.copy_rows(sd_host, 0);

    DeviceBuffer gu_sc_dev = to_device(gu_scales);
    DeviceBuffer dn_sc_dev = to_device(dn_scales);
    DeviceBuffer unit_ones = to_device(std::vector<float>(kExperts, 1.0f));

    std::vector<std::vector<float>> inputs;
    std::vector<std::vector<double>> refs;
    const std::vector<float> zero_res(kHidden, 0.0f);
    for (int p = 0; p < static_cast<int>(kRoutePatterns.size()); ++p) {
        inputs.push_back(make_input(p));
        refs.push_back(sparse_moe_oracle(inputs.back(), zero_res, router, {}, experts, sg_host,
                                         sd_host, kRoutePatterns[p]));
    }

    ops::SparseMoeWeights weights{
        .router_shared_gate      = dense_bf16_weight(device_router.p, kGeometry.router_rows(),
                                                     kHidden),
        .routed_scale            = kRoutedScale,
        .shared_gated            = kSharedGated,
        .swiglu_limit            = kSwigluLimit,
        .activation              = kActivation,
        .routed_gate_up          = routed_gate.weight(),
        .routed_down             = routed_down.weight(),
        .shared_gate_up          = shared_gate.weight(),
        .shared_down             = shared_down.weight(),
        .experts_per_token       = kTopK,
        .routed_gate_up_scale    = static_cast<const float*>(gu_sc_dev.p),
        .routed_down_scale       = static_cast<const float*>(dn_sc_dev.p),
        .routed_gate_up_act_scale = static_cast<const float*>(unit_ones.p),
        .routed_gate_up_alpha     = static_cast<const float*>(unit_ones.p),
        .routed_down_act_scale    = static_cast<const float*>(unit_ones.p),
        .routed_down_alpha        = static_cast<const float*>(unit_ones.p),
    };

    int failures = 0;
    for (std::int32_t tokens = 2; tokens <= 8; ++tokens) {
        const std::size_t elems = static_cast<std::size_t>(kHidden) * tokens;
        std::vector<float> in_vals(elems);
        std::vector<double> ref(elems);
        for (std::int32_t t = 0; t < tokens; ++t) {
            const int pat = (tokens + t) % static_cast<int>(kRoutePatterns.size());
            std::copy(inputs[pat].begin(), inputs[pat].end(),
                      in_vals.begin() + static_cast<std::size_t>(t) * kHidden);
            std::copy(refs[pat].begin(), refs[pat].end(),
                      ref.begin() + static_cast<std::size_t>(t) * kHidden);
        }
        const auto in_bits     = bf16_bits(in_vals);
        DeviceBuffer dev_x     = to_device(in_bits);
        DeviceBuffer dev_rx    = to_device(in_bits); // Distinct allocation for router_x != x.
        DeviceBuffer poison1   = to_device(bf16_bits(std::vector<float>(elems, 3.75f)));
        DeviceBuffer poison2   = to_device(bf16_bits(std::vector<float>(elems, -11.25f)));
        GuardedBf16Output dst(elems);

        Tensor x(dev_x.p, DType::BF16, {kHidden, tokens});
        Tensor rx(dev_rx.p, DType::BF16, {kHidden, tokens});
        Tensor destination(dst.data(), DType::BF16, {kHidden, tokens});
        const std::size_t cap = ops::sparse_moe_workspace_capacity_bytes(
            kGeometry, QType::NVFP4, QType::NVFP4, tokens, tokens);
        WorkspaceArena workspace(cap);

        cudaStream_t stream  = nullptr;
        cudaGraph_t graph    = nullptr;
        cudaGraphExec_t exec = nullptr;
        cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                   "create small-t graph stream");
        cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
                   "begin small-t graph capture");
        ops::sparse_moe(x, rx, weights, ops::SparseMoeEpilogue::Overwrite, destination, workspace,
                        stream, ops::SparseMoeRoundHook{});
        cuda_check(cudaStreamEndCapture(stream, &graph), "end small-t graph capture");
        cuda_check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0),
                   "instantiate small-t graph");
        // Ensure setup H2D transfers on stream 0 finish before `cudaStreamNonBlocking` replays.
        cuda_synchronize();

        // Replay #1 from poison1.
        cuda_check(cudaMemcpyAsync(dst.data(), poison1.p, destination.bytes(),
                                   cudaMemcpyDeviceToDevice, stream),
                   "poison1 small-t dst");
        cuda_check(cudaGraphLaunch(exec, stream), "small-t graph replay 1");
        cuda_check(cudaStreamSynchronize(stream), "sync small-t graph replay 1");
        failures += compare_output("small-t overwrite replay1 T=" + std::to_string(tokens),
                                   dst.values(), ref, kSparseMoeA16Tolerance);

        // Re-poison and replay 3 more times back-to-back to verify graph-safe repeated execution.
        cuda_check(cudaMemcpyAsync(dst.data(), poison2.p, destination.bytes(),
                                   cudaMemcpyDeviceToDevice, stream),
                   "poison2 small-t dst");
        for (int r = 0; r < 3; ++r) {
            cuda_check(cudaGraphLaunch(exec, stream), "small-t graph replay multi");
        }
        cuda_check(cudaStreamSynchronize(stream), "sync small-t graph replay multi");
        const std::string tag = "small-t overwrite replay4 T=" + std::to_string(tokens);
        failures += compare_output(tag, dst.values(), ref, kSparseMoeA16Tolerance);
        failures += dst.verify_guards(tag);
        if (workspace.used() != 0 || workspace.peak_used() > cap) {
            std::cerr << tag << ": workspace usage out of bounds\n";
            ++failures;
        }
        cuda_check(cudaGraphExecDestroy(exec), "destroy small-t graph exec");
        cuda_check(cudaGraphDestroy(graph), "destroy small-t graph");
        cuda_check(cudaStreamDestroy(stream), "destroy small-t stream");
    }
    return failures;
}

int run_nvfp4_tma_determinism() {
    using namespace qwen36;
    const std::vector<float> router         = make_router();
    const std::vector<std::uint16_t> r_bits = bf16_bits(router);
    DeviceBuffer device_router              = to_device(r_bits);
    DeviceRowSplit routed_gate(QType::NVFP4, kRoutedGateRows, kHidden);
    DeviceRowSplit routed_down(QType::NVFP4, kRoutedDownRows, kIntermediate);
    DeviceRowSplit shared_gate(QType::W8G32_F16S, kSharedGateRows, kHidden);
    DeviceRowSplit shared_down(QType::W8G32_F16S, kHidden, kIntermediate);

    std::vector<float> gu_scales(static_cast<std::size_t>(kExperts) * 2, 1.0f);
    std::vector<float> dn_scales(static_cast<std::size_t>(kExperts), 1.0f);
    std::vector<int> expert_ids;
    for (const RoutePattern& route : kRoutePatterns) {
        for (int expert : route.selected) {
            if (std::find(expert_ids.begin(), expert_ids.end(), expert) == expert_ids.end()) {
                expert_ids.push_back(expert);
            }
        }
    }
    std::sort(expert_ids.begin(), expert_ids.end());

    std::vector<HostExpert> experts;
    for (int expert : expert_ids) {
        const float factor = 0.8f + static_cast<float>((expert * 3) % 11) * 0.045f;
        const auto gu_src  = make_gate_up(kExpertGateRows, kHidden, 100U + expert, factor);
        const auto dn_src  = make_down(kHidden, kIntermediate, 300U + expert, factor);
        const float g_sc   = 0.55f + static_cast<float>((expert * 7) % 13) * 0.07f;
        const float d_sc   = 0.71f + static_cast<float>((expert * 3) % 17) * 0.05f;
        gu_scales[static_cast<std::size_t>(expert) * 2]     = g_sc;
        gu_scales[static_cast<std::size_t>(expert) * 2 + 1] = g_sc;
        dn_scales[static_cast<std::size_t>(expert)]         = d_sc;
        auto gu = swap_halves_of_dequant(
            pack_nvfp4(swap_halves(gu_src, kHidden), kExpertGateRows, kHidden, {g_sc, g_sc}),
            kHidden);
        auto dn = pack_nvfp4(dn_src, kHidden, kIntermediate, {d_sc});
        routed_gate.copy_rows(gu, expert * kExpertGateRows);
        routed_down.copy_rows(dn, expert * kHidden);
        experts.push_back({expert, std::move(gu), std::move(dn)});
    }
    const auto sg_host = quantized_weight::pack_w8g32_row_split(
        make_gate_up(kSharedGateRows, kHidden, 0x512U, 0.93f), kSharedGateRows, kHidden);
    const auto sd_host = quantized_weight::pack_w8g32_row_split(
        make_down(kHidden, kIntermediate, 0x731U, 0.87f), kHidden, kIntermediate);
    shared_gate.copy_rows(sg_host, 0);
    shared_down.copy_rows(sd_host, 0);

    std::vector<std::vector<float>> inputs;
    std::vector<std::vector<float>> residuals;
    for (int p = 0; p < static_cast<int>(kRoutePatterns.size()); ++p) {
        inputs.push_back(make_input(p));
        residuals.push_back(make_residual(p));
    }

    constexpr float kFp4Max = 6.0f;
    constexpr float kFp8Max = 448.0f;
    double input_amax       = 0.0;
    for (const std::vector<float>& input : inputs) {
        for (float value : input) {
            input_amax = std::max(input_amax, static_cast<double>(std::fabs(value)));
        }
    }
    double activation_amax = 0.0;
    for (const std::vector<float>& input : inputs) {
        const std::vector<double> x(input.begin(), input.end());
        for (const HostExpert& expert : experts) {
            std::vector<double> row_max(kIntermediate, 0.0);
            sinfer::test::parallel_rows(kIntermediate, [&](std::int32_t row) {
                const double gate = dot_fp64(expert.gate_up.dequant, row, kHidden, x);
                const double up =
                    dot_fp64(expert.gate_up.dequant, kIntermediate + row, kHidden, x);
                row_max[static_cast<std::size_t>(row)] =
                    std::fabs((gate / (1.0 + std::exp(-gate))) * up);
            });
            for (double value : row_max) { activation_amax = std::max(activation_amax, value); }
        }
    }

    std::vector<float> gu_act_host(kExperts, 1.0f);
    std::vector<float> gu_alpha_host(kExperts, 1.0f);
    std::vector<float> dn_act_host(kExperts, 1.0f);
    std::vector<float> dn_alpha_host(kExperts, 1.0f);
    for (const HostExpert& expert : experts) {
        const auto slot   = static_cast<std::size_t>(expert.id);
        const float jitter = 0.85f + static_cast<float>((expert.id * 5) % 7) * 0.05f;
        const float g_act  = jitter * static_cast<float>(kFp8Max * kFp4Max / std::max(input_amax, 1e-6));
        const float d_act =
            jitter * static_cast<float>(kFp8Max * kFp4Max / std::max(activation_amax, 1e-6));
        gu_act_host[slot]   = g_act;
        dn_act_host[slot]   = d_act;
        gu_alpha_host[slot] = gu_scales[slot * 2] / g_act;
        dn_alpha_host[slot] = dn_scales[slot] / d_act;
    }

    DeviceBuffer gu_sc_dev    = to_device(gu_scales);
    DeviceBuffer dn_sc_dev    = to_device(dn_scales);
    DeviceBuffer gu_act_dev   = to_device(gu_act_host);
    DeviceBuffer gu_alpha_dev = to_device(gu_alpha_host);
    DeviceBuffer dn_act_dev   = to_device(dn_act_host);
    DeviceBuffer dn_alpha_dev = to_device(dn_alpha_host);

    const Nvfp4ActivationModel a4_model{&gu_act_host, &dn_act_host, true};
    const std::vector<float> zero_res(kHidden, 0.0f);
    std::vector<std::vector<double>> refs_add_a16, refs_add_a4, refs_ow_a16, refs_ow_a4;
    for (int p = 0; p < static_cast<int>(kRoutePatterns.size()); ++p) {
        refs_add_a16.push_back(sparse_moe_oracle(inputs[p], residuals[p], router, {}, experts,
                                                 sg_host, sd_host, kRoutePatterns[p]));
        refs_add_a4.push_back(sparse_moe_oracle(inputs[p], residuals[p], router, {}, experts,
                                                sg_host, sd_host, kRoutePatterns[p], {}, a4_model));
        refs_ow_a16.push_back(sparse_moe_oracle(inputs[p], zero_res, router, {}, experts, sg_host,
                                                sd_host, kRoutePatterns[p]));
        refs_ow_a4.push_back(sparse_moe_oracle(inputs[p], zero_res, router, {}, experts, sg_host,
                                               sd_host, kRoutePatterns[p], {}, a4_model));
    }

    ops::SparseMoeWeights weights{
        .router_shared_gate      = dense_bf16_weight(device_router.p, kGeometry.router_rows(),
                                                     kHidden),
        .routed_scale            = kRoutedScale,
        .shared_gated            = kSharedGated,
        .swiglu_limit            = kSwigluLimit,
        .activation              = kActivation,
        .routed_gate_up          = routed_gate.weight(),
        .routed_down             = routed_down.weight(),
        .shared_gate_up          = shared_gate.weight(),
        .shared_down             = shared_down.weight(),
        .experts_per_token       = kTopK,
        .routed_gate_up_scale    = static_cast<const float*>(gu_sc_dev.p),
        .routed_down_scale       = static_cast<const float*>(dn_sc_dev.p),
        .routed_gate_up_act_scale = static_cast<const float*>(gu_act_dev.p),
        .routed_gate_up_alpha     = static_cast<const float*>(gu_alpha_dev.p),
        .routed_down_act_scale    = static_cast<const float*>(dn_act_dev.p),
        .routed_down_alpha        = static_cast<const float*>(dn_alpha_dev.p),
    };

    const std::int32_t runner_min = effective_trtllm_min_tokens();
    int failures                  = 0;
    for (const std::int32_t tokens : {256, 512, 2048, 3072}) {
        const bool is_a4        = tokens >= runner_min;
        const std::size_t elems = static_cast<std::size_t>(kHidden) * tokens;
        std::vector<float> in_vals(elems);
        std::vector<float> res_vals(elems);
        std::vector<double> ref_add(elems);
        std::vector<double> ref_ow(elems);
        for (std::int32_t t = 0; t < tokens; ++t) {
            const int pat       = (tokens + t) % static_cast<int>(kRoutePatterns.size());
            const auto& r_add   = is_a4 ? refs_add_a4[pat] : refs_add_a16[pat];
            const auto& r_ow    = is_a4 ? refs_ow_a4[pat] : refs_ow_a16[pat];
            const auto off      = static_cast<std::size_t>(t) * kHidden;
            std::copy(inputs[pat].begin(), inputs[pat].end(), in_vals.begin() + off);
            std::copy(residuals[pat].begin(), residuals[pat].end(), res_vals.begin() + off);
            std::copy(r_add.begin(), r_add.end(), ref_add.begin() + off);
            std::copy(r_ow.begin(), r_ow.end(), ref_ow.begin() + off);
        }

        const auto in_bits     = bf16_bits(in_vals);
        DeviceBuffer dev_x     = to_device(in_bits);
        DeviceBuffer dev_res   = to_device(bf16_bits(res_vals));
        DeviceBuffer dev_pois  = to_device(bf16_bits(std::vector<float>(elems, -7.25f)));
        GuardedBf16Output dst(elems);
        Tensor x(dev_x.p, DType::BF16, {kHidden, tokens});
        Tensor destination(dst.data(), DType::BF16, {kHidden, tokens});
        const std::size_t cap = ops::sparse_moe_workspace_capacity_bytes(
            kGeometry, QType::NVFP4, QType::NVFP4, tokens, tokens);
        WorkspaceArena workspace(cap);
        const auto& tol = is_a4 ? kSparseMoeA4Tolerance : kSparseMoeA16Tolerance;

        for (const ops::SparseMoeEpilogue epilogue :
             {ops::SparseMoeEpilogue::AddResidual, ops::SparseMoeEpilogue::Overwrite}) {
            const bool overwrite  = (epilogue == ops::SparseMoeEpilogue::Overwrite);
            const DeviceBuffer& seed = overwrite ? dev_pois : dev_res;
            const auto& ref       = overwrite ? ref_ow : ref_add;
            const std::string tag =
                "nvfp4-tma-det " + std::string(overwrite ? "overwrite" : "add") + " T=" +
                std::to_string(tokens);

            std::vector<std::uint16_t> baseline;
            for (int rep = 0; rep < 3; ++rep) {
                cuda_check(cudaMemcpy(dst.data(), seed.p, destination.bytes(),
                                      cudaMemcpyDeviceToDevice),
                           "seed nvfp4 tma det destination");
                ops::sparse_moe(x, weights, epilogue, destination, workspace, nullptr);
                cuda_synchronize();

                std::vector<std::uint16_t> cur = from_device<std::uint16_t>(dst.data(), elems);
                if (rep == 0) {
                    failures += compare_output(tag, dst.values(), ref, tol);
                    baseline = std::move(cur);
                } else if (std::memcmp(baseline.data(), cur.data(),
                                       elems * sizeof(std::uint16_t)) != 0) {
                    failures += verify_exact((tag + " rep" + std::to_string(rep)).c_str(), cur,
                                             baseline);
                }
                failures += dst.verify_guards(tag);
                if (workspace.used() != 0 || workspace.peak_used() > cap) {
                    std::cerr << tag << ": workspace usage out of bounds\n";
                    ++failures;
                }
            }
        }
    }
    return failures;
}

} // namespace

int main(int argc, char** argv) {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    if (argc == 2 && std::string(argv[1]) == "--lfm2") { return run_lfm2() ? 1 : 0; }
    if (argc == 2 && std::string(argv[1]) == "--nvfp4-small-t") {
        if (!nvfp4_device("sparse_moe nvfp4 small-T")) { return 77; }
        constexpr std::array<std::int32_t, 12> tokens{{1, 2, 3, 4, 5, 6, 7, 8, 15, 16, 17, 31}};
        const CodecProfile profile{"nvfp4 small-T crossover", QType::NVFP4,
                                   QType::NVFP4, tokens, true};
        int failures = qwen36::run_profile(profile);
        const CodecProfile nvfp4{"nvfp4 small-t graph matrix", QType::NVFP4, QType::NVFP4, {}, true};
        qwen36::SparseMoeFixture fixture(nvfp4);
        for (std::int32_t t = 2; t <= 8; ++t) {
            failures += fixture.run(t, t % 3, true);
            failures += fixture.run_capture(t, t % 3, true);
        }
        failures += run_small_t_overwrite_and_replays();
        return failures ? 1 : 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--nvfp4-tma-determinism") {
        if (!nvfp4_device("sparse_moe nvfp4 tma determinism")) { return 77; }
        if (!tma_prefill_moe_enabled()) {
            std::printf(
                "SKIP sparse_moe nvfp4 tma determinism: LUMENFOLD_SM120_TMA_PREFILL_MOE=0\n");
            return 77;
        }
        const int failures = run_nvfp4_tma_determinism();
        std::cout << (failures == 0 ? "OK" : "FAIL") << " sparse_moe nvfp4 tma determinism\n";
        return failures == 0 ? 0 : 1;
    }
    if (argc == 2 && std::string(argv[1]) == "--prefill-warp-skew") {
        // The prefill route's scan and gather each replaced block-shared state (the scan's
        // prefix sums, the gather's tile ranks) that a slower warp of the same block had yet to
        // read, with no barrier in between. Such a lag is rare, and a round it hits feeds the
        // experts a stale workspace slice (a slightly wrong token, or a non-finite one) or
        // writes past the gather buffer.
        // LUMENFOLD_FAULT_MOE_WARP_SKEW_NS holds every warp but a block's first back
        // before its read, which makes the lag certain, so a missing barrier fails every
        // prefill width below. Both mixtures run the same kernels; the second has no shared
        // expert and a narrower router.
        setenv("LUMENFOLD_FAULT_MOE_WARP_SKEW_NS", "20000", 1);
        constexpr std::array<std::int32_t, 3> tokens{{20, 129, 768}};
        const CodecProfile profile{"w8+w8 prefill, lagging warps", QType::W8G32_F16S,
                                   QType::W8G32_F16S, tokens, false};
        const int failures = qwen36::run_profile(profile) + qwen3_moe::run_profile(profile);
        std::cout << (failures == 0 ? "OK" : "FAIL") << " sparse_moe prefill under warp skew\n";
        return failures == 0 ? 0 : 1;
    }
    if (argc == 2 && std::string(argv[1]) == "--capture") {
        // Routing capture (Rollout Routing Replay) on every width class: decode (1), small-T
        // (2..19), the wide prefill route (20+), and -- where the device runs NVFP4 -- the TRT-LLM
        // runner's widths. Output bits must not change and the captured ids must be each token's
        // selection; decode-sized rounds are also checked through a CUDA graph replay.
        int failures = 0;
        const CodecProfile w8{"w8+w8", QType::W8G32_F16S, QType::W8G32_F16S, {}, false};
        for (const std::int32_t tokens : {1, 2, 4, 15, 19, 20, 33, 129, 768}) {
            qwen36::SparseMoeFixture fixture(w8);
            failures += fixture.run_capture(tokens, tokens % 3, tokens <= 4);
        }
        if (nvfp4_device("sparse_moe capture nvfp4")) {
            const CodecProfile nvfp4{"nvfp4", QType::NVFP4, QType::NVFP4, {}, false};
            for (const std::int32_t tokens : {1, 2, 3, 4, 5, 6, 7, 8, 16, 17, 31, 768}) {
                qwen36::SparseMoeFixture fixture(nvfp4);
                failures += fixture.run_capture(tokens, tokens % 3, tokens <= 8);
            }
        }
        std::cout << (failures == 0 ? "OK" : "FAIL") << " sparse_moe routing capture\n";
        return failures == 0 ? 0 : 1;
    }
    if (argc == 2 && std::string(argv[1]) == "--width-dependence") {
        // Routing capture records the route each round took; whether the same prompt takes the same
        // route in two engines depends on how its prefill rounds ran. The --spec engine prefills a
        // prompt eagerly at its own width (24 and 33 tokens in the e2e prompts), a plain engine
        // through a graph padded to 128 columns. This isolates the mixture: the admitted W8 pair
        // under WidthInvariant must not move at all (the control); the rest is reported, layer by
        // layer (on GB10 nothing moves at these widths, NVFP4 included).
        int failures = 0;
        const CodecProfile w8{"w8+w8", QType::W8G32_F16S, QType::W8G32_F16S, {}, false};
        failures += qwen36::SparseMoeFixture(w8).run_width_dependence(24, 128, 8,
                                                                      ops::SparseMoeRouting::WidthInvariant, true);
        failures += qwen36::SparseMoeFixture(w8).run_width_dependence(24, 128, 8, ops::SparseMoeRouting::ByWidth,
                                                                      false);
        if (nvfp4_device("sparse_moe width dependence nvfp4")) {
            const CodecProfile nvfp4{"nvfp4", QType::NVFP4, QType::NVFP4, {}, false};
            for (const std::int32_t small : {24, 33}) {
                failures += qwen36::SparseMoeFixture(nvfp4).run_width_dependence(
                    small, 128, 8, ops::SparseMoeRouting::ByWidth, false);
            }
        }
        std::cout << (failures == 0 ? "OK" : "FAIL") << " sparse_moe width dependence\n";
        return failures == 0 ? 0 : 1;
    }
    if (argc == 2 && std::string(argv[1]) == "--width-invariance") {
        // SparseMoeRouting::WidthInvariant: every width from one token, against a wide round's columns.
        // 1..19 are the widths the W8 pair would otherwise send to the decode and small-T
        // kernels; 20, 33 and 47 are wide-route widths of their own (a partial 32/64 column tile).
        std::vector<std::int32_t> narrow;
        for (std::int32_t tokens = 1; tokens <= 20; ++tokens) { narrow.push_back(tokens); }
        narrow.push_back(33);
        narrow.push_back(47);
        const CodecProfile w8{"w8+w8", QType::W8G32_F16S, QType::W8G32_F16S, {}, false};
        const CodecProfile q4q5{"q4+q5 (not admitted)", QType::Q4G64_F16S, QType::Q5G64_F16S, {},
                                false};
        int failures = 0;
        failures += qwen36::SparseMoeFixture(w8).run_width_invariance(96, narrow);
        failures += qwen36::SparseMoeFixture(q4q5).run_width_invariance(96, narrow);
        failures += qwen3_moe::SparseMoeFixture(w8).run_width_invariance(96, narrow);
        failures += glm53::SparseMoeFixture(w8).run_width_invariance(96, narrow);
        failures += lfm2_moe32::SparseMoeFixture(w8).run_width_invariance(96, narrow);
        std::cout << (failures == 0 ? "OK" : "FAIL") << " sparse_moe width invariance\n";
        return failures == 0 ? 0 : 1;
    }
    if (argc == 2 && std::string(argv[1]) == "--gemma4") {
        if (!nvfp4_device("sparse_moe gemma4 nvfp4")) { return 77; }
        // The NVFP4 profile at every width class: the decode kernel (W4A16) at one token, the
        // runner's power-of-two and linear rungs, and the 4,096-row slice crossed. (The fixture
        // stores row-split codecs without the K padding a 704-wide expert needs, so the served
        // W8 profile is covered by the GGML prefill test's Gemma cases instead.)
        constexpr std::array<std::int32_t, 8> nvfp4{{1, 2, 19, 20, 47, 139, 768, 4097}};
        const CodecProfile profiles[] = {
            {"gemma4 nvfp4 w4a4", QType::NVFP4, QType::NVFP4, nvfp4, false},
        };
        int failures = 0;
        for (const CodecProfile& profile : profiles) { failures += gemma4::run_profile(profile); }
        std::cout << (failures == 0 ? "OK" : "FAIL") << " sparse_moe gemma4\n";
        return failures == 0 ? 0 : 1;
    }
    if (argc == 2 && std::string(argv[1]) == "--qwen35-122b") {
        // The weight-only NVFP4 export's MTP block keeps BF16 experts, which convert to W8.
        constexpr std::array<std::int32_t, 5> tokens{{1, 4, 19, 20, 128}};
        const CodecProfile profile{"qwen35_122b w8+w8", QType::W8G32_F16S,
                                   QType::W8G32_F16S, tokens, true};
        return qwen35_122b::run_profile(profile) ? 1 : 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--qwen3-vl-235b") {
        constexpr std::array<std::int32_t, 5> tokens{{1, 4, 19, 20, 128}};
        const CodecProfile profile{"qwen3_vl_235b w8+w8", QType::W8G32_F16S,
                                   QType::W8G32_F16S, tokens, true};
        return qwen3_moe_235b::run_profile(profile) ? 1 : 0;
    }


    // These are public-behavior cases, not route assertions. They exercise decode (T=1), the
    // Small-T supported-domain edges, each profile's first prefill T, the wide-prefill boundary,
    // and one call crossing the 4096-token internal slice without observing any private plan.
    constexpr std::array<std::int32_t, 6> kQ4Q5Tokens{{1, 2, 46, 47, 768, 4097}};
    constexpr std::array<std::int32_t, 5> kQ4Q6Tokens{{1, 2, 46, 47, 768}};
    constexpr std::array<std::int32_t, 5> kW8W8Tokens{{1, 2, 19, 20, 768}};
    // The NVFP4 routed profile runs on the vendored TRT-LLM runner at every width, so the cases
    // walk that runner's own tuning ladder: 1 and 2 are buckets of their own, 19/20 and 47 land
    // inside the power-of-two rungs, 139 and 768 inside the linear ones, and 4,097 crosses the
    // 4,096-row slice bound into a second call.
    constexpr std::array<std::int32_t, 8> kNvfp4Tokens{{1, 2, 19, 20, 47, 139, 768, 4097}};
    const std::array<CodecProfile, 4> profiles{{
        {"sparse_moe q4+q5 a16", QType::Q4G64_F16S, QType::Q5G64_F16S, kQ4Q5Tokens, true},
        {"sparse_moe q4+q6 a16", QType::Q4G64_F16S, QType::Q6G64_F16S, kQ4Q6Tokens, false},
        {"sparse_moe w8+w8 a16", QType::W8G32_F16S, QType::W8G32_F16S, kW8W8Tokens, false},
            // NVFP4 routed experts, served by the vendored TRT-LLM runner: e2m1 codes with an
            // e4m3 scale every 16 values in the dense BlockScaleK16M128x4 layout, an expert's
            // gate/up rows stored [up; gate], and the activations rounded to the same format by
            // the runner. Shapes line up — gate/up is 1,024 x 2,048 and down 2,048 x 512, so N
            // is a multiple of 128 and K of 64 for both.
        {"sparse_moe nvfp4 w4a4", QType::NVFP4, QType::NVFP4, kNvfp4Tokens, false},
    }};

    const bool nvfp4 = nvfp4_device("sparse_moe nvfp4 w4a4");
    int failures = run_lfm2();
    if (nvfp4 && tma_prefill_moe_enabled()) { failures += run_nvfp4_tma_determinism(); }
    for (const CodecProfile& profile : profiles) {
        if (profile.routed_gate_up == QType::NVFP4 && !nvfp4) { continue; }
        failures += qwen36::run_profile(profile);
    }

    // The second registered mixture routes every token and has no always-on expert, which is
    // the whole reason it is here: its router is one row narrower, a token sums one fewer path,
    // and the oracle says so rather than subtracting a shared contribution that was never
    // added. It runs the profiles its own width admits -- the Q5 and Q6 routed-down kernels are
    // baked for an intermediate of 512 and this mixture's is 768, which the op refuses by name
    // rather than approximating, so listing them here would test that refusal and nothing else.
    for (const CodecProfile& profile : profiles) {
        // Q5 and Q6 routed-down kernels are baked for an intermediate of 512 and this mixture's
        // is 768, which the op refuses by name rather than approximating.
        const bool baked_for_512 = profile.routed_down == QType::Q5G64_F16S ||
                                   profile.routed_down == QType::Q6G64_F16S;
        if (baked_for_512 || (profile.routed_gate_up == QType::NVFP4 && !nvfp4)) { continue; }
        failures += qwen3_moe::run_profile(profile);
    }
    // The third registered mixture is GLM-5.3's, and every axis of it is new: its router
    // ranks on a sigmoid plus a learned per-expert bias rather than on a logit, its always-on
    // expert is added with weight one instead of a router gate, its routed weights are scaled
    // by 2.5, and both halves of every SwiGLU are clamped. The fixture's bias promotes an
    // expert nothing else would select, so a router that ignored it would fail here rather
    // than merely be a little off.
    for (const CodecProfile& profile : profiles) {
        // The same width argument as above: this mixture's intermediate is 2,048, and the Q5
        // and Q6 routed-down kernels are baked for 512.
        const bool baked_for_512 = profile.routed_down == QType::Q5G64_F16S ||
                                   profile.routed_down == QType::Q6G64_F16S;
        if (baked_for_512 || (profile.routed_gate_up == QType::NVFP4 && !nvfp4)) { continue; }
        failures += glm53::run_profile(profile);
    }

    // Block-FP8 routed experts, as Qwen's FP8 export stores them. These widths stay below the
    // grouped GEMM's crossover, so the decode and small-T kernels read the codes against exact
    // BF16 activations and the A16 oracle holds; the grouped GEMM's own test
    // (test_sparse_moe_fp8_sm90) covers the wide rounds and their FP8 activations. T=2 runs
    // under graph capture.
    if (hopper_device("sparse_moe block fp8")) {
        constexpr std::array<std::int32_t, 6> kFp8Tokens{{1, 2, 3, 5, 16, 19}};
        const CodecProfile fp8{"sparse_moe fp8 block a16", QType::FP8_E4M3FN_BLK128_F32S,
                               QType::FP8_E4M3FN_BLK128_F32S, kFp8Tokens, true};
        failures += qwen36::run_profile(fp8);
        failures += qwen3_moe::run_profile(fp8);
        failures += glm53::run_profile(fp8);
    }

    std::cout << (failures == 0 ? "OK" : "FAIL") << " sparse_moe correctness\n";
    return failures == 0 ? 0 : 1;
}
