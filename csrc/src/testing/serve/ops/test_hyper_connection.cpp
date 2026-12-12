// Public-contract qualification for the low-rank hyper-connection mixer (Qwen3.8-Flash-Next).
//
// The oracle evaluates the documented math in FP64 from the represented BF16 inputs. It rounds
// where the contract stores BF16 -- the normalised projection operand, the low-rank activations
// and the gate logits -- because those roundings are part of what the op computes; everything
// else (the mixed input's n, the inject dot) is FP64, since the op keeps them in FP32.
//
// The mixer spreads a token over several blocks and sums the inject dot from per-stream shares,
// so beside the pointwise comparison it is asked to be bit-reproducible, to give the same mixed
// input whether or not the inject gates are requested, and to leave its inputs untouched.
//
// The low-rank projections may also be W8 row-split. Their oracle weights are then the BF16
// rounding of each dequantised value, the matrix every A16 W8 GEMM multiplies; the cases cover
// the narrow rounds the mixer's own W8 kernels serve and a wide one it hands to cuBLASLt.
#include "api/ops/hyper_connection.h"
#include "core/device.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>
#include <iostream>
#include <string>
#include <vector>

namespace sinfer::ops::detail {
void hyper_connection_combine_and_mix(const Tensor& block_output, const float* extra,
                                      const Tensor& combine_inject, Tensor& residual,
                                      const HyperConnectionWeights& weights, std::int32_t streams,
                                      float eps, Tensor& mixed, Tensor* inject_out,
                                      WorkspaceArena& workspace, cudaStream_t stream);
}

using namespace sinfer;
using namespace sinfer::test;

namespace {

constexpr PointwiseCriterion mixed_criterion() {
    return {/*absolute*/ 3.0e-3, /*relative*/ 1.0e-2};
}

constexpr PointwiseCriterion inject_criterion() {
    return {/*absolute*/ 2.0e-5, /*relative*/ 2.0e-5};
}

std::vector<std::uint16_t> encode_bf16(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) { bits[i] = f32_to_bf16(values[i]); }
    return bits;
}

double round_bf16(double value) { return bf16_to_f32(f32_to_bf16(static_cast<float>(value))); }

double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

Weight bf16_weight(void* data, std::size_t bytes, int n, int k) {
    Weight weight;
    weight.qtype           = QType::BF16_CTRL;
    weight.payload         = data;
    weight.qdata           = data;
    weight.payload_bytes   = bytes;
    weight.n               = n;
    weight.k               = k;
    weight.ndim            = 2;
    weight.shape[0]        = n;
    weight.shape[1]        = k;
    weight.padded_shape[0] = n;
    weight.padded_shape[1] = k;
    weight.layout          = QuantLayout::Contiguous;
    return weight;
}

struct Case {
    int streams;
    int hidden;
    int low_rank;
    int tokens;
    std::uint32_t seed;
    const char* label;
    bool w8 = false;
};

// A projection's device weight in the case's format, and the matrix the oracle multiplies.
struct Projection {
    std::vector<float> oracle;
    std::vector<std::uint8_t> bytes;
    quantized_weight::PackedWeight packed;
    bool w8 = false;
};

Projection make_projection(const std::vector<float>& source, int n, int k, bool w8) {
    Projection out;
    out.w8 = w8;
    if (!w8) {
        out.oracle = source;
        const auto bits = encode_bf16(source);
        out.bytes.resize(bits.size() * sizeof(std::uint16_t));
        std::memcpy(out.bytes.data(), bits.data(), out.bytes.size());
        return out;
    }
    out.packed = quantized_weight::pack_w8g32_row_split(source, n, k);
    out.bytes  = out.packed.payload;
    out.oracle = out.packed.dequant;
    round_to_bf16(out.oracle);
    return out;
}

Weight device_projection(const Projection& projection, GuardedDeviceBuffer& buffer, int n, int k) {
    return projection.w8 ? projection.packed.device_weight(buffer.data())
                         : bf16_weight(buffer.data(), buffer.bytes(), n, k);
}

int run_case(const Case& item) {
    const int streams = item.streams, hidden = item.hidden, rank = item.low_rank;
    const int width = streams * hidden, tokens = item.tokens;
    constexpr double kEps = 1.0e-6;

    std::vector<float> residual(static_cast<std::size_t>(width) * tokens), gamma(width);
    std::vector<float> down(static_cast<std::size_t>(rank) * width), up(static_cast<std::size_t>(width) * rank);
    std::vector<float> inject_w(static_cast<std::size_t>(streams) * width);
    fill_uniform(residual, item.seed, -3.0f, 3.0f);
    fill_uniform(gamma, item.seed + 1, 0.5f, 1.5f);
    // Small enough that the projections land where a checkpoint's do, not in saturated sigmoids.
    fill_uniform(down, item.seed + 2, -0.02f, 0.02f);
    fill_uniform(up, item.seed + 3, -0.05f, 0.05f);
    fill_uniform(inject_w, item.seed + 4, -0.02f, 0.02f);
    round_to_bf16(residual);
    round_to_bf16(down);
    round_to_bf16(up);
    round_to_bf16(inject_w);
    const Projection down_weight = make_projection(down, rank, width, item.w8);
    const Projection up_weight   = make_projection(up, width, rank, item.w8);
    down = down_weight.oracle;
    up   = up_weight.oracle;

    std::vector<double> expected_mixed(static_cast<std::size_t>(hidden) * tokens);
    std::vector<double> expected_inject(static_cast<std::size_t>(streams) * tokens);
    for (int t = 0; t < tokens; ++t) {
        const float* x = residual.data() + static_cast<std::size_t>(t) * width;
        std::vector<double> n(width), operand(width);
        for (int s = 0; s < streams; ++s) {
            double sum_sq = 0.0;
            for (int d = 0; d < hidden; ++d) { sum_sq += static_cast<double>(x[s * hidden + d]) * x[s * hidden + d]; }
            const double inv = 1.0 / std::sqrt(sum_sq / hidden + kEps);
            for (int d = 0; d < hidden; ++d) {
                const int i = s * hidden + d;
                n[i]        = x[i] * inv * gamma[i];
                operand[i]  = round_bf16(n[i]);
            }
        }
        std::vector<double> low(rank);
        for (int r = 0; r < rank; ++r) {
            double dot = 0.0;
            for (int i = 0; i < width; ++i) { dot += down[static_cast<std::size_t>(r) * width + i] * operand[i]; }
            const double v = round_bf16(dot) / streams;
            low[r]         = round_bf16(v / (1.0 + std::exp(-v)));
        }
        for (int d = 0; d < hidden; ++d) {
            double acc = 0.0;
            for (int s = 0; s < streams; ++s) {
                const int i  = s * hidden + d;
                double logit = 0.0;
                for (int r = 0; r < rank; ++r) { logit += up[static_cast<std::size_t>(i) * rank + r] * low[r]; }
                acc += sigmoid(round_bf16(logit)) * n[i];
            }
            expected_mixed[static_cast<std::size_t>(t) * hidden + d] = acc / streams;
        }
        for (int row = 0; row < streams; ++row) {
            double dot = 0.0;
            for (int i = 0; i < width; ++i) { dot += inject_w[static_cast<std::size_t>(row) * width + i] * n[i]; }
            expected_inject[static_cast<std::size_t>(t) * streams + row] = 2.0 * sigmoid(dot / streams);
        }
    }

    const auto residual_bits = encode_bf16(residual), inject_bits = encode_bf16(inject_w);
    GuardedDeviceBuffer device_residual(residual_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_gamma(gamma.size() * sizeof(float));
    GuardedDeviceBuffer device_down(down_weight.bytes.size());
    GuardedDeviceBuffer device_up(up_weight.bytes.size());
    GuardedDeviceBuffer device_inject_w(inject_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_mixed(expected_mixed.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_inject(expected_inject.size() * sizeof(float));
    device_residual.copy_from_host(residual_bits.data(), device_residual.bytes());
    device_gamma.copy_from_host(gamma.data(), device_gamma.bytes());
    device_down.copy_from_host(down_weight.bytes.data(), device_down.bytes());
    device_up.copy_from_host(up_weight.bytes.data(), device_up.bytes());
    device_inject_w.copy_from_host(inject_bits.data(), device_inject_w.bytes());

    ops::HyperConnectionWeights weights{
        Tensor(device_gamma.data(), DType::FP32, {width}),
        device_projection(down_weight, device_down, rank, width),
        device_projection(up_weight, device_up, width, rank),
        bf16_weight(device_inject_w.data(), device_inject_w.bytes(), streams, width)};
    Tensor residual_tensor(device_residual.data(), DType::BF16, {width, tokens});
    Tensor mixed(device_mixed.data(), DType::BF16, {hidden, tokens});
    Tensor inject(device_inject.data(), DType::FP32, {streams, tokens});
    WorkspaceArena arena(ops::hyper_connection_mix_workspace_capacity_bytes(streams, hidden, rank, 1, tokens));
    ops::hyper_connection_mix(residual_tensor, weights, streams, static_cast<float>(kEps), mixed, &inject,
                              arena, nullptr);
    cuda_synchronize();

    const std::string label(item.label);
    int failures = verify_pointwise((label + " mixed").c_str(),
                                    from_device_bf16(device_mixed.data(), expected_mixed.size()),
                                    expected_mixed, mixed_criterion());
    const std::vector<float> got_inject = from_device<float>(device_inject.data(), expected_inject.size());
    failures += verify_pointwise((label + " inject").c_str(),
                                 std::vector<double>(got_inject.begin(), got_inject.end()),
                                 expected_inject, inject_criterion());

    // The same input gives the same bits, and the mixed input does not depend on whether the
    // inject gates were asked for. Shorter rounds reuse the arena sized for the longest.
    const auto mixed_bits  = from_device<std::uint16_t>(device_mixed.data(), expected_mixed.size());
    const auto inject_bits_out = from_device<std::uint32_t>(device_inject.data(), expected_inject.size());
    for (const int prefix : {1, std::max(1, tokens / 2), tokens}) {
        Tensor prefix_residual(device_residual.data(), DType::BF16, {width, prefix});
        Tensor prefix_mixed(device_mixed.data(), DType::BF16, {hidden, prefix});
        Tensor prefix_inject(device_inject.data(), DType::FP32, {streams, prefix});
        ops::hyper_connection_mix(prefix_residual, weights, streams, static_cast<float>(kEps),
                                  prefix_mixed, &prefix_inject, arena, nullptr);
    }
    for (int repeat = 0; repeat < 8; ++repeat) {
        ops::hyper_connection_mix(residual_tensor, weights, streams, static_cast<float>(kEps), mixed,
                                  &inject, arena, nullptr);
        cuda_synchronize();
        if (mixed_bits != from_device<std::uint16_t>(device_mixed.data(), mixed_bits.size()) ||
            inject_bits_out != from_device<std::uint32_t>(device_inject.data(), inject_bits_out.size())) {
            std::cerr << label << ": the mixer was not bit-reproducible\n";
            ++failures;
            break;
        }
    }
    ops::hyper_connection_mix(residual_tensor, weights, streams, static_cast<float>(kEps), mixed, nullptr,
                              arena, nullptr);
    cuda_synchronize();
    failures += verify_exact((label + " mixed without inject").c_str(),
                             from_device<std::uint16_t>(device_mixed.data(), mixed_bits.size()), mixed_bits);
    failures += verify_exact((label + " residual unchanged").c_str(),
                             from_device<std::uint16_t>(device_residual.data(), residual_bits.size()),
                             residual_bits);
    failures += device_down.verify_guards("hc down");
    failures += device_up.verify_guards("hc up");
    failures += device_residual.verify_guards("hc residual");
    failures += device_mixed.verify_guards("hc mixed");
    failures += device_inject.verify_guards("hc inject");
    return failures;
}

int run_combine_and_mix_case(int streams, int hidden, int rank, int tokens, std::uint32_t seed,
                             const char* label, int steps = 1, bool with_extra = false) {
    const int width       = streams * hidden;
    constexpr double kEps = 1.0e-6;
    std::vector<float> residual(static_cast<std::size_t>(width) * tokens), gamma(width);
    std::vector<float> down(static_cast<std::size_t>(rank) * width),
        up(static_cast<std::size_t>(width) * rank);
    std::vector<float> inject_w(static_cast<std::size_t>(streams) * width);
    std::vector<float> block_out(static_cast<std::size_t>(hidden) * tokens);
    std::vector<float> combine_inj(static_cast<std::size_t>(streams) * tokens);
    std::vector<float> extra_vals;
    fill_uniform(residual, seed, -3.0f, 3.0f);
    fill_uniform(gamma, seed + 1, 0.5f, 1.5f);
    fill_uniform(down, seed + 2, -0.02f, 0.02f);
    fill_uniform(up, seed + 3, -0.05f, 0.05f);
    fill_uniform(inject_w, seed + 4, -0.02f, 0.02f);
    fill_uniform(block_out, seed + 5, -1.5f, 1.5f);
    fill_uniform(combine_inj, seed + 6, 0.1f, 1.9f);
    if (with_extra) {
        extra_vals.resize(static_cast<std::size_t>(hidden) * tokens);
        fill_uniform(extra_vals, seed + 7, -1.0f, 1.0f);
    }
    round_to_bf16(residual);
    round_to_bf16(down);
    round_to_bf16(up);
    round_to_bf16(inject_w);
    round_to_bf16(block_out);
    const Projection down_weight = make_projection(down, rank, width, true);
    const Projection up_weight   = make_projection(up, width, rank, true);

    const auto residual_bits  = encode_bf16(residual);
    const auto inject_bits    = encode_bf16(inject_w);
    const auto block_out_bits = encode_bf16(block_out);
    GuardedDeviceBuffer device_res_ref(residual_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_res_fused(residual_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_gamma(gamma.size() * sizeof(float));
    GuardedDeviceBuffer device_down(down_weight.bytes.size());
    GuardedDeviceBuffer device_up(up_weight.bytes.size());
    GuardedDeviceBuffer device_inject_w(inject_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_block_out_ref(block_out_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_block_out_fused(block_out_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_comb_inj(combine_inj.size() * sizeof(float));
    GuardedDeviceBuffer device_extra(with_extra ? extra_vals.size() * sizeof(float) : sizeof(float));
    GuardedDeviceBuffer device_mixed_ref(static_cast<std::size_t>(hidden) * tokens *
                                         sizeof(std::uint16_t));
    GuardedDeviceBuffer device_mixed_fused(static_cast<std::size_t>(hidden) * tokens *
                                           sizeof(std::uint16_t));
    const std::size_t inj_bytes = static_cast<std::size_t>(streams) * tokens * sizeof(float);
    GuardedDeviceBuffer device_inj_ref0(inj_bytes), device_inj_ref1(inj_bytes);
    GuardedDeviceBuffer device_inj_fused0(inj_bytes), device_inj_fused1(inj_bytes);

    device_res_ref.copy_from_host(residual_bits.data(), device_res_ref.bytes());
    device_res_fused.copy_from_host(residual_bits.data(), device_res_fused.bytes());
    device_gamma.copy_from_host(gamma.data(), device_gamma.bytes());
    device_down.copy_from_host(down_weight.bytes.data(), device_down.bytes());
    device_up.copy_from_host(up_weight.bytes.data(), device_up.bytes());
    device_inject_w.copy_from_host(inject_bits.data(), device_inject_w.bytes());
    device_block_out_ref.copy_from_host(block_out_bits.data(), device_block_out_ref.bytes());
    device_block_out_fused.copy_from_host(block_out_bits.data(), device_block_out_fused.bytes());
    device_comb_inj.copy_from_host(combine_inj.data(), device_comb_inj.bytes());
    if (with_extra) {
        device_extra.copy_from_host(extra_vals.data(), extra_vals.size() * sizeof(float));
    }
    const float* extra_ptr = with_extra ? static_cast<const float*>(device_extra.data()) : nullptr;

    ops::HyperConnectionWeights weights{Tensor(device_gamma.data(), DType::FP32, {width}),
                                        device_projection(down_weight, device_down, rank, width),
                                        device_projection(up_weight, device_up, width, rank),
                                        bf16_weight(device_inject_w.data(), device_inject_w.bytes(),
                                                    streams, width)};
    Tensor res_ref(device_res_ref.data(), DType::BF16, {width, tokens});
    Tensor res_fused(device_res_fused.data(), DType::BF16, {width, tokens});
    Tensor blk_ref(device_block_out_ref.data(), DType::BF16, {hidden, tokens});
    Tensor blk_fused(device_block_out_fused.data(), DType::BF16, {hidden, tokens});
    Tensor cinj_t(device_comb_inj.data(), DType::FP32, {streams, tokens});
    Tensor mixed_ref(device_mixed_ref.data(), DType::BF16, {hidden, tokens});
    Tensor mixed_fused(device_mixed_fused.data(), DType::BF16, {hidden, tokens});
    Tensor inj_ref[2]   = {Tensor(device_inj_ref0.data(), DType::FP32, {streams, tokens}),
                           Tensor(device_inj_ref1.data(), DType::FP32, {streams, tokens})};
    Tensor inj_fused[2] = {Tensor(device_inj_fused0.data(), DType::FP32, {streams, tokens}),
                           Tensor(device_inj_fused1.data(), DType::FP32, {streams, tokens})};
    WorkspaceArena arena(
        ops::hyper_connection_mix_workspace_capacity_bytes(streams, hidden, rank, 1, tokens));

    int final_inj_slot = 0;
    bool check_inject  = true;
    for (int step = 0; step < steps; ++step) {
        if (step > 0) {
            cuda_check(cudaMemcpy(device_block_out_ref.data(), device_mixed_ref.data(),
                                  device_block_out_ref.bytes(), cudaMemcpyDeviceToDevice),
                       "cudaMemcpy chained ref block_out");
            cuda_check(cudaMemcpy(device_block_out_fused.data(), device_mixed_fused.data(),
                                  device_block_out_fused.bytes(), cudaMemcpyDeviceToDevice),
                       "cudaMemcpy chained fused block_out");
        }
        const int prev_slot   = (step - 1) & 1;
        const int out_slot    = step & 1;
        const bool omit_inj   = steps > 1 && (step + 1 == steps);
        const Tensor& cinj_r  = step == 0 ? cinj_t : inj_ref[prev_slot];
        const Tensor& cinj_f  = step == 0 ? cinj_t : inj_fused[prev_slot];
        Tensor* inj_r_out     = omit_inj ? nullptr : &inj_ref[out_slot];
        Tensor* inj_f_out     = omit_inj ? nullptr : &inj_fused[out_slot];
        ops::hyper_connection_combine(blk_ref, extra_ptr, cinj_r, res_ref, nullptr);
        ops::hyper_connection_mix(res_ref, weights, streams, static_cast<float>(kEps), mixed_ref,
                                  inj_r_out, arena, nullptr);
        ops::detail::hyper_connection_combine_and_mix(
            blk_fused, extra_ptr, cinj_f, res_fused, weights, streams, static_cast<float>(kEps),
            mixed_fused, inj_f_out, arena, nullptr);
        if (!omit_inj) { final_inj_slot = out_slot; }
        else { check_inject = false; }
    }
    cuda_synchronize();

    int failures = verify_exact(
        (std::string(label) + " combine residual").c_str(),
        from_device<std::uint16_t>(device_res_fused.data(), residual_bits.size()),
        from_device<std::uint16_t>(device_res_ref.data(), residual_bits.size()));
    const auto ref_mixed =
        from_device_bf16(device_mixed_ref.data(), static_cast<std::size_t>(hidden) * tokens);
    const auto got_mixed =
        from_device_bf16(device_mixed_fused.data(), static_cast<std::size_t>(hidden) * tokens);
    failures += verify_pointwise((std::string(label) + " combined mixed").c_str(), got_mixed,
                                 ref_mixed, mixed_criterion());
    if (check_inject) {
        const auto& ref_buf = (final_inj_slot == 0) ? device_inj_ref0 : device_inj_ref1;
        const auto& got_buf = (final_inj_slot == 0) ? device_inj_fused0 : device_inj_fused1;
        const auto ref_inj =
            from_device<float>(ref_buf.data(), static_cast<std::size_t>(streams) * tokens);
        const auto got_inj =
            from_device<float>(got_buf.data(), static_cast<std::size_t>(streams) * tokens);
        failures += verify_pointwise((std::string(label) + " combined inject").c_str(),
                                     std::vector<double>(got_inj.begin(), got_inj.end()),
                                     std::vector<double>(ref_inj.begin(), ref_inj.end()),
                                     inject_criterion());
    }
    failures += device_res_fused.verify_guards("hc combine res_fused");
    failures += device_mixed_fused.verify_guards("hc combine mixed_fused");
    failures += device_inj_fused0.verify_guards("hc combine inj0");
    failures += device_inj_fused1.verify_guards("hc combine inj1");
    failures += device_extra.verify_guards("hc combine extra");
    return failures;
}

int run_graph_capture_case(int streams, int hidden, int rank, int tokens, std::uint32_t seed,
                           const char* label) {
    const int width       = streams * hidden;
    constexpr double kEps = 1.0e-6;
    std::vector<float> residual(static_cast<std::size_t>(width) * tokens), gamma(width);
    std::vector<float> down(static_cast<std::size_t>(rank) * width),
        up(static_cast<std::size_t>(width) * rank);
    std::vector<float> inject_w(static_cast<std::size_t>(streams) * width);
    std::vector<float> block_out(static_cast<std::size_t>(hidden) * tokens);
    std::vector<float> extra_vals(static_cast<std::size_t>(hidden) * tokens);
    std::vector<float> combine_inj(static_cast<std::size_t>(streams) * tokens);
    fill_uniform(residual, seed, -3.0f, 3.0f);
    fill_uniform(gamma, seed + 1, 0.5f, 1.5f);
    fill_uniform(down, seed + 2, -0.02f, 0.02f);
    fill_uniform(up, seed + 3, -0.05f, 0.05f);
    fill_uniform(inject_w, seed + 4, -0.02f, 0.02f);
    fill_uniform(block_out, seed + 5, -1.5f, 1.5f);
    fill_uniform(extra_vals, seed + 6, -1.0f, 1.0f);
    fill_uniform(combine_inj, seed + 7, 0.1f, 1.9f);
    round_to_bf16(residual);
    round_to_bf16(down);
    round_to_bf16(up);
    round_to_bf16(inject_w);
    round_to_bf16(block_out);
    const Projection down_weight = make_projection(down, rank, width, true);
    const Projection up_weight   = make_projection(up, width, rank, true);

    const auto residual_bits  = encode_bf16(residual);
    const auto inject_bits    = encode_bf16(inject_w);
    const auto block_out_bits = encode_bf16(block_out);
    const std::size_t mixed_elems = static_cast<std::size_t>(hidden) * tokens;
    const std::size_t inj_elems   = static_cast<std::size_t>(streams) * tokens;

    GuardedDeviceBuffer device_res_in(residual_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_res_comb(residual_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_gamma(gamma.size() * sizeof(float));
    GuardedDeviceBuffer device_down(down_weight.bytes.size());
    GuardedDeviceBuffer device_up(up_weight.bytes.size());
    GuardedDeviceBuffer device_inject_w(inject_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_block_out(block_out_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_extra(extra_vals.size() * sizeof(float));
    GuardedDeviceBuffer device_comb_inj(combine_inj.size() * sizeof(float));
    GuardedDeviceBuffer device_mixed_a(mixed_elems * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_mixed_b(mixed_elems * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_mixed_c(mixed_elems * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_inj_a(inj_elems * sizeof(float));
    GuardedDeviceBuffer device_inj_b(inj_elems * sizeof(float));

    device_res_in.copy_from_host(residual_bits.data(), device_res_in.bytes());
    device_res_comb.copy_from_host(residual_bits.data(), device_res_comb.bytes());
    device_gamma.copy_from_host(gamma.data(), device_gamma.bytes());
    device_down.copy_from_host(down_weight.bytes.data(), device_down.bytes());
    device_up.copy_from_host(up_weight.bytes.data(), device_up.bytes());
    device_inject_w.copy_from_host(inject_bits.data(), device_inject_w.bytes());
    device_block_out.copy_from_host(block_out_bits.data(), device_block_out.bytes());
    device_extra.copy_from_host(extra_vals.data(), device_extra.bytes());
    device_comb_inj.copy_from_host(combine_inj.data(), device_comb_inj.bytes());
    cuda_synchronize();

    ops::HyperConnectionWeights weights{
        Tensor(device_gamma.data(), DType::FP32, {width}),
        device_projection(down_weight, device_down, rank, width),
        device_projection(up_weight, device_up, width, rank),
        bf16_weight(device_inject_w.data(), device_inject_w.bytes(), streams, width)};
    Tensor res_in_t(device_res_in.data(), DType::BF16, {width, tokens});
    Tensor res_comb_t(device_res_comb.data(), DType::BF16, {width, tokens});
    Tensor blk_t(device_block_out.data(), DType::BF16, {hidden, tokens});
    Tensor cinj_t(device_comb_inj.data(), DType::FP32, {streams, tokens});
    Tensor mixed_a_t(device_mixed_a.data(), DType::BF16, {hidden, tokens});
    Tensor mixed_b_t(device_mixed_b.data(), DType::BF16, {hidden, tokens});
    Tensor mixed_c_t(device_mixed_c.data(), DType::BF16, {hidden, tokens});
    Tensor inj_a_t(device_inj_a.data(), DType::FP32, {streams, tokens});
    Tensor inj_b_t(device_inj_b.data(), DType::FP32, {streams, tokens});
    const float* extra_ptr = static_cast<const float*>(device_extra.data());

    WorkspaceArena arena(
        ops::hyper_connection_mix_workspace_capacity_bytes(streams, hidden, rank, 1, tokens));

    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
               "cudaStreamCreateWithFlags");

    // Baseline eager execution to record reference bit patterns.
    ops::hyper_connection_mix(res_in_t, weights, streams, static_cast<float>(kEps), mixed_a_t,
                              &inj_a_t, arena, stream);
    ops::detail::hyper_connection_combine_and_mix(blk_t, extra_ptr, cinj_t, res_comb_t, weights,
                                                  streams, static_cast<float>(kEps), mixed_b_t,
                                                  &inj_b_t, arena, stream);
    ops::hyper_connection_mix(res_comb_t, weights, streams, static_cast<float>(kEps), mixed_c_t,
                              nullptr, arena, stream);
    cuda_check(cudaStreamSynchronize(stream), "cudaStreamSynchronize eager");

    const auto expected_res_comb =
        from_device<std::uint16_t>(device_res_comb.data(), residual_bits.size());
    const auto expected_mixed_a = from_device<std::uint16_t>(device_mixed_a.data(), mixed_elems);
    const auto expected_mixed_b = from_device<std::uint16_t>(device_mixed_b.data(), mixed_elems);
    const auto expected_mixed_c = from_device<std::uint16_t>(device_mixed_c.data(), mixed_elems);
    const auto expected_inj_a   = from_device<std::uint32_t>(device_inj_a.data(), inj_elems);
    const auto expected_inj_b   = from_device<std::uint32_t>(device_inj_b.data(), inj_elems);

    cudaGraph_t graph     = nullptr;
    cudaGraphExec_t exec  = nullptr;
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
               "cudaStreamBeginCapture");
    ops::hyper_connection_mix(res_in_t, weights, streams, static_cast<float>(kEps), mixed_a_t,
                              &inj_a_t, arena, stream);
    ops::detail::hyper_connection_combine_and_mix(blk_t, extra_ptr, cinj_t, res_comb_t, weights,
                                                  streams, static_cast<float>(kEps), mixed_b_t,
                                                  &inj_b_t, arena, stream);
    ops::hyper_connection_mix(res_comb_t, weights, streams, static_cast<float>(kEps), mixed_c_t,
                              nullptr, arena, stream);
    cuda_check(cudaStreamEndCapture(stream, &graph), "cudaStreamEndCapture");
    cuda_check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "cudaGraphInstantiate");

    int failures = 0;
    for (int rep = 0; rep < 8; ++rep) {
        cuda_check(cudaMemcpyAsync(device_res_comb.data(), residual_bits.data(),
                                   device_res_comb.bytes(), cudaMemcpyHostToDevice, stream),
                   "cudaMemcpyAsync res_comb");
        cuda_check(cudaMemsetAsync(device_mixed_a.data(), 0, device_mixed_a.bytes(), stream),
                   "cudaMemsetAsync mixed_a");
        cuda_check(cudaMemsetAsync(device_mixed_b.data(), 0, device_mixed_b.bytes(), stream),
                   "cudaMemsetAsync mixed_b");
        cuda_check(cudaMemsetAsync(device_mixed_c.data(), 0, device_mixed_c.bytes(), stream),
                   "cudaMemsetAsync mixed_c");
        cuda_check(cudaMemsetAsync(device_inj_a.data(), 0, device_inj_a.bytes(), stream),
                   "cudaMemsetAsync inj_a");
        cuda_check(cudaMemsetAsync(device_inj_b.data(), 0, device_inj_b.bytes(), stream),
                   "cudaMemsetAsync inj_b");
        cuda_check(cudaGraphLaunch(exec, stream), "cudaGraphLaunch");
        cuda_check(cudaStreamSynchronize(stream), "cudaStreamSynchronize replay");

        const std::string rep_label = std::string(label) + " rep=" + std::to_string(rep);
        failures += verify_exact(
            (rep_label + " res_comb").c_str(),
            from_device<std::uint16_t>(device_res_comb.data(), residual_bits.size()),
            expected_res_comb);
        failures += verify_exact((rep_label + " mixed_a").c_str(),
                                 from_device<std::uint16_t>(device_mixed_a.data(), mixed_elems),
                                 expected_mixed_a);
        failures += verify_exact((rep_label + " mixed_b").c_str(),
                                 from_device<std::uint16_t>(device_mixed_b.data(), mixed_elems),
                                 expected_mixed_b);
        failures += verify_exact((rep_label + " mixed_c").c_str(),
                                 from_device<std::uint16_t>(device_mixed_c.data(), mixed_elems),
                                 expected_mixed_c);
        failures += verify_exact((rep_label + " inj_a").c_str(),
                                 from_device<std::uint32_t>(device_inj_a.data(), inj_elems),
                                 expected_inj_a);
        failures += verify_exact((rep_label + " inj_b").c_str(),
                                 from_device<std::uint32_t>(device_inj_b.data(), inj_elems),
                                 expected_inj_b);
        if (failures != 0) { break; }
    }

    cuda_check(cudaGraphExecDestroy(exec), "cudaGraphExecDestroy");
    cuda_check(cudaGraphDestroy(graph), "cudaGraphDestroy");
    cuda_check(cudaStreamDestroy(stream), "cudaStreamDestroy");
    failures += device_res_in.verify_guards("hc graph res_in");
    failures += device_res_comb.verify_guards("hc graph res_comb");
    failures += device_block_out.verify_guards("hc graph block_out");
    failures += device_extra.verify_guards("hc graph extra");
    failures += device_mixed_a.verify_guards("hc graph mixed_a");
    failures += device_mixed_b.verify_guards("hc graph mixed_b");
    failures += device_mixed_c.verify_guards("hc graph mixed_c");
    failures += device_inj_a.verify_guards("hc graph inj_a");
    failures += device_inj_b.verify_guards("hc graph inj_b");
    return failures;
}

int run_qwen4_multiscale_parity_case(int tokens, std::uint32_t seed, const char* label) {
    constexpr int kStreams     = 4;
    constexpr int kHidden      = 2048;
    constexpr int kRank        = 256;
    constexpr int kWidth       = kStreams * kHidden;
    constexpr double kEps      = 1.0e-6;
    constexpr float kScales[4] = {0.005f, 0.25f, 2.5f, 15.0f};

    std::vector<float> residual(static_cast<std::size_t>(kWidth) * tokens), gamma(kWidth);
    std::vector<float> down(static_cast<std::size_t>(kRank) * kWidth),
        up(static_cast<std::size_t>(kWidth) * kRank);
    std::vector<float> inject_w(static_cast<std::size_t>(kStreams) * kWidth);
    std::vector<float> block_out(static_cast<std::size_t>(kHidden) * tokens);
    std::vector<float> combine_inj(static_cast<std::size_t>(kStreams) * tokens);
    fill_uniform(residual, seed, -1.0f, 1.0f);
    for (int t = 0; t < tokens; ++t) {
        for (int s = 0; s < kStreams; ++s) {
            for (int d = 0; d < kHidden; ++d) {
                residual[static_cast<std::size_t>(t) * kWidth + s * kHidden + d] *= kScales[s];
            }
        }
    }
    fill_uniform(gamma, seed + 1, 0.2f, 4.0f);
    fill_uniform(down, seed + 2, -0.02f, 0.02f);
    fill_uniform(up, seed + 3, -0.05f, 0.05f);
    fill_uniform(inject_w, seed + 4, -0.02f, 0.02f);
    fill_uniform(block_out, seed + 5, -0.5f, 0.5f);
    fill_uniform(combine_inj, seed + 6, 0.1f, 1.9f);
    round_to_bf16(residual);
    round_to_bf16(down);
    round_to_bf16(up);
    round_to_bf16(inject_w);
    round_to_bf16(block_out);

    const Projection down_weight = make_projection(down, kRank, kWidth, true);
    const Projection up_weight   = make_projection(up, kWidth, kRank, true);

    const auto residual_bits   = encode_bf16(residual);
    const auto block_bits      = encode_bf16(block_out);
    const auto inject_w_bits   = encode_bf16(inject_w);
    const std::size_t mixed_el = static_cast<std::size_t>(kHidden) * tokens;
    const std::size_t inj_el   = static_cast<std::size_t>(kStreams) * tokens;

    GuardedDeviceBuffer dev_gamma(gamma.size() * sizeof(float));
    GuardedDeviceBuffer dev_down(down_weight.bytes.size());
    GuardedDeviceBuffer dev_up(up_weight.bytes.size());
    GuardedDeviceBuffer dev_inj_w(inject_w_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer dev_blk(block_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer dev_cinj(combine_inj.size() * sizeof(float));
    GuardedDeviceBuffer dev_res_fused(residual_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer dev_res_t1(residual_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer dev_mixed_fused(mixed_el * sizeof(std::uint16_t));
    GuardedDeviceBuffer dev_mixed_t1(mixed_el * sizeof(std::uint16_t));
    GuardedDeviceBuffer dev_inj_fused(inj_el * sizeof(float));
    GuardedDeviceBuffer dev_inj_t1(inj_el * sizeof(float));

    dev_gamma.copy_from_host(gamma.data(), dev_gamma.bytes());
    dev_down.copy_from_host(down_weight.bytes.data(), dev_down.bytes());
    dev_up.copy_from_host(up_weight.bytes.data(), dev_up.bytes());
    dev_inj_w.copy_from_host(inject_w_bits.data(), dev_inj_w.bytes());
    dev_blk.copy_from_host(block_bits.data(), dev_blk.bytes());
    dev_cinj.copy_from_host(combine_inj.data(), dev_cinj.bytes());
    dev_res_fused.copy_from_host(residual_bits.data(), dev_res_fused.bytes());
    dev_res_t1.copy_from_host(residual_bits.data(), dev_res_t1.bytes());

    ops::HyperConnectionWeights weights{
        Tensor(dev_gamma.data(), DType::FP32, {kWidth}),
        device_projection(down_weight, dev_down, kRank, kWidth),
        device_projection(up_weight, dev_up, kWidth, kRank),
        bf16_weight(dev_inj_w.data(), dev_inj_w.bytes(), kStreams, kWidth)};

    WorkspaceArena arena(
        ops::hyper_connection_mix_workspace_capacity_bytes(kStreams, kHidden, kRank, 1, tokens));

    Tensor blk_t(dev_blk.data(), DType::BF16, {kHidden, tokens});
    Tensor cinj_t(dev_cinj.data(), DType::FP32, {kStreams, tokens});
    Tensor res_fused_t(dev_res_fused.data(), DType::BF16, {kWidth, tokens});
    Tensor mixed_fused_t(dev_mixed_fused.data(), DType::BF16, {kHidden, tokens});
    Tensor inj_fused_t(dev_inj_fused.data(), DType::FP32, {kStreams, tokens});
    Tensor res_t1_all(dev_res_t1.data(), DType::BF16, {kWidth, tokens});
    Tensor mixed_t1_all(dev_mixed_t1.data(), DType::BF16, {kHidden, tokens});
    Tensor inj_t1_all(dev_inj_t1.data(), DType::FP32, {kStreams, tokens});

    int failures = 0;
    const auto check_outputs = [&](const char* tag) {
        failures += verify_pointwise((std::string(label) + " " + tag + " mixed vs T=1").c_str(),
                                     from_device_bf16(dev_mixed_fused.data(), mixed_el),
                                     from_device_bf16(dev_mixed_t1.data(), mixed_el),
                                     mixed_criterion());
        const auto got_inj = from_device<float>(dev_inj_fused.data(), inj_el);
        const auto ref_inj = from_device<float>(dev_inj_t1.data(), inj_el);
        failures += verify_pointwise((std::string(label) + " " + tag + " inject vs T=1").c_str(),
                                     std::vector<double>(got_inj.begin(), got_inj.end()),
                                     std::vector<double>(ref_inj.begin(), ref_inj.end()),
                                     inject_criterion());
    };
    const auto run_t1_pass = [&](bool with_combine) {
        for (int t = 0; t < tokens; ++t) {
            Tensor res_1 = res_t1_all.slice(1, t, 1);
            Tensor mix_1 = mixed_t1_all.slice(1, t, 1);
            Tensor inj_1 = inj_t1_all.slice(1, t, 1);
            if (with_combine) {
                Tensor blk_1  = blk_t.slice(1, t, 1);
                Tensor cinj_1 = cinj_t.slice(1, t, 1);
                ops::hyper_connection_combine(blk_1, nullptr, cinj_1, res_1, nullptr);
            }
            ops::hyper_connection_mix(res_1, weights, kStreams, static_cast<float>(kEps), mix_1,
                                      &inj_1, arena, nullptr);
        }
    };

    ops::hyper_connection_mix(res_fused_t, weights, kStreams, static_cast<float>(kEps),
                              mixed_fused_t, &inj_fused_t, arena, nullptr);
    run_t1_pass(false);
    cuda_synchronize();
    check_outputs("mix");

    ops::detail::hyper_connection_combine_and_mix(
        blk_t, nullptr, cinj_t, res_fused_t, weights, kStreams, static_cast<float>(kEps),
        mixed_fused_t, &inj_fused_t, arena, nullptr);
    run_t1_pass(true);
    cuda_synchronize();

    failures += verify_exact(
        (std::string(label) + " combine residual").c_str(),
        from_device<std::uint16_t>(dev_res_fused.data(), residual_bits.size()),
        from_device<std::uint16_t>(dev_res_t1.data(), residual_bits.size()));
    check_outputs("combine");
    failures += dev_res_fused.verify_guards("hc multiscale res_fused");
    failures += dev_mixed_fused.verify_guards("hc multiscale mixed_fused");
    failures += dev_inj_fused.verify_guards("hc multiscale inj_fused");
    return failures;
}

} // namespace

int main() {
    int failures = 0;
    const Case cases[] = {
        // Qwen3.8-Flash-Next: four streams over 2560 with a 320-wide low rank, at decode and in
        // a prefill round.
        {4, 2560, 320, 1, 31u, "hc decode, 4 streams x 2560"},
        {4, 2560, 320, 37, 37u, "hc prefill 37 tokens"},
        // Prompt widths on the fused up projection and finish (128 tokens and up), the last
        // token tile ragged.
        {4, 2560, 320, 130, 89u, "hc fused up/finish 130 tokens"},
        {4, 2560, 320, 300, 97u, "hc fused up/finish 300 tokens"},
        // A hidden width that is not a multiple of the block, and the geometry's other ends.
        {2, 1032, 64, 5, 41u, "hc two streams, ragged hidden"},
        {3, 768, 32, 3, 43u, "hc three streams"},
        {8, 512, 64, 2, 47u, "hc maximum streams"},
        {1, 256, 8, 4, 53u, "hc one stream"},
        // W8 projections: decode, a speculative verify round, a ragged multi-tile round on the
        // mixer's kernels, and a prefill-width round past them.
        {4, 2560, 320, 1, 59u, "hc W8 decode, 4 streams x 2560", true},
        {4, 2560, 320, 4, 61u, "hc W8 verify 4 tokens", true},
        {4, 2560, 320, 8, 62u, "hc W8 verify 8 tokens", true},
        {4, 2560, 320, 16, 63u, "hc W8 verify 16 tokens", true},
        {4, 2560, 320, 24, 65u, "hc W8 verify 24 tokens", true},
        {4, 2560, 320, 37, 67u, "hc W8 37 tokens", true},
        {4, 2560, 320, 100, 71u, "hc W8 prefill 100 tokens", true},
        {4, 2560, 320, 577, 72u, "hc W8 prefill 577 tokens", true},
        {4, 2048, 320, 1, 91u, "hc W8 decode 2048 T=1", true},
        {4, 2048, 320, 2, 92u, "hc W8 verify 2048 T=2", true},
        {4, 2048, 320, 3, 93u, "hc W8 verify 2048 T=3", true},
        {4, 2048, 320, 7, 94u, "hc W8 verify 2048 T=7", true},
        {4, 2048, 320, 8, 95u, "hc W8 verify 2048 T=8", true},
        {4, 2048, 32, 1, 101u, "hc W8 qwen4exp r=32 T=1", true},
        {4, 2048, 32, 4, 102u, "hc W8 qwen4exp r=32 T=4", true},
        {4, 2048, 32, 8, 103u, "hc W8 qwen4exp r=32 T=8", true},
        {4, 2048, 32, 32, 104u, "hc W8 qwen4exp r=32 T=32", true},
        {4, 2048, 32, 64, 105u, "hc W8 qwen4exp r=32 T=64", true},
        {4, 2048, 32, 128, 106u, "hc W8 qwen4exp r=32 T=128", true},
        {4, 2048, 32, 256, 107u, "hc W8 qwen4exp r=32 T=256", true},
        {4, 2048, 32, 513, 108u, "hc W8 qwen4exp r=32 T=513", true},
        {4, 2048, 32, 577, 112u, "hc W8 qwen4exp r=32 T=577", true},
        {2, 1024, 32, 560, 113u, "hc W8 non-4s r=32 T=560", true},
        {4, 2048, 256, 1, 114u, "hc W8 qwen4-35b r=256 T=1", true},
        {4, 2048, 256, 2, 127u, "hc W8 qwen4-35b r=256 T=2", true},
        {4, 2048, 256, 3, 128u, "hc W8 qwen4-35b r=256 T=3", true},
        {4, 2048, 256, 4, 129u, "hc W8 qwen4-35b r=256 T=4", true},
        {4, 2048, 256, 5, 130u, "hc W8 qwen4-35b r=256 T=5", true},
        {4, 2048, 256, 6, 131u, "hc W8 qwen4-35b r=256 T=6", true},
        {4, 2048, 256, 7, 132u, "hc W8 qwen4-35b r=256 T=7", true},
        {4, 2048, 256, 8, 115u, "hc W8 qwen4-35b r=256 T=8", true},
        {4, 2048, 256, 64, 116u, "hc W8 qwen4-35b r=256 T=64", true},
        {4, 2048, 256, 128, 117u, "hc W8 qwen4-35b r=256 T=128", true},
        {4, 2048, 256, 256, 118u, "hc W8 qwen4-35b r=256 T=256", true},
        {4, 2048, 256, 513, 119u, "hc W8 qwen4-35b r=256 T=513", true},
        {2, 1032, 64, 5, 73u, "hc W8 two streams, ragged hidden", true},
        {8, 512, 64, 2, 79u, "hc W8 maximum streams", true},
        {1, 256, 8, 3, 83u, "hc W8 one stream, low rank 8", true},
    };
    for (const Case& item : cases) { failures += run_case(item); }
    failures += run_combine_and_mix_case(4, 2048, 320, 1, 96u, "hc W8 combine_and_mix T=1");
    failures += run_combine_and_mix_case(4, 2048, 320, 3, 97u, "hc W8 combine_and_mix T=3");
    failures += run_combine_and_mix_case(4, 2048, 320, 8, 98u, "hc W8 combine_and_mix T=8");
    failures += run_combine_and_mix_case(4, 2048, 32, 1, 109u, "hc W8 qwen4exp combine T=1");
    failures += run_combine_and_mix_case(4, 2048, 32, 8, 110u, "hc W8 qwen4exp combine T=8");
    failures += run_combine_and_mix_case(4, 2048, 32, 128, 111u, "hc W8 qwen4exp combine T=128");
    failures += run_combine_and_mix_case(4, 2048, 256, 1, 120u, "hc W8 qwen4-35b combine T=1");
    failures += run_combine_and_mix_case(4, 2048, 256, 2, 133u, "hc W8 qwen4-35b combine T=2");
    failures += run_combine_and_mix_case(4, 2048, 256, 3, 134u, "hc W8 qwen4-35b combine T=3");
    failures += run_combine_and_mix_case(4, 2048, 256, 4, 135u, "hc W8 qwen4-35b combine T=4");
    failures += run_combine_and_mix_case(4, 2048, 256, 5, 136u, "hc W8 qwen4-35b combine T=5");
    failures += run_combine_and_mix_case(4, 2048, 256, 6, 137u, "hc W8 qwen4-35b combine T=6");
    failures += run_combine_and_mix_case(4, 2048, 256, 7, 138u, "hc W8 qwen4-35b combine T=7");
    failures += run_combine_and_mix_case(4, 2048, 256, 8, 121u, "hc W8 qwen4-35b combine T=8");
    failures += run_combine_and_mix_case(4, 2048, 256, 1, 139u, "hc W8 qwen4-35b combine+extra T=1",
                                         1, true);
    failures += run_combine_and_mix_case(4, 2048, 256, 4, 140u, "hc W8 qwen4-35b combine+extra T=4",
                                         1, true);
    failures += run_combine_and_mix_case(4, 2048, 256, 8, 141u, "hc W8 qwen4-35b combine+extra T=8",
                                         1, true);
    failures += run_combine_and_mix_case(4, 2048, 256, 128, 122u, "hc W8 qwen4-35b combine T=128");
    failures += run_combine_and_mix_case(4, 2048, 256, 1, 123u, "hc W8 qwen4-35b chained4 T=1", 4);
    failures += run_combine_and_mix_case(4, 2048, 256, 2, 142u, "hc W8 qwen4-35b chained4 T=2", 4);
    failures += run_combine_and_mix_case(4, 2048, 256, 3, 143u, "hc W8 qwen4-35b chained4 T=3", 4);
    failures += run_combine_and_mix_case(4, 2048, 256, 4, 144u, "hc W8 qwen4-35b chained4 T=4", 4);
    failures += run_combine_and_mix_case(4, 2048, 256, 5, 145u, "hc W8 qwen4-35b chained4 T=5", 4);
    failures += run_combine_and_mix_case(4, 2048, 256, 6, 146u, "hc W8 qwen4-35b chained4 T=6", 4);
    failures += run_combine_and_mix_case(4, 2048, 256, 7, 147u, "hc W8 qwen4-35b chained4 T=7", 4);
    failures += run_combine_and_mix_case(4, 2048, 256, 8, 124u, "hc W8 qwen4-35b chained4 T=8", 4);
    failures += run_combine_and_mix_case(4, 2048, 256, 4, 148u,
                                         "hc W8 qwen4-35b chained4+extra T=4", 4, true);
    failures += run_combine_and_mix_case(4, 2048, 256, 8, 149u,
                                         "hc W8 qwen4-35b chained4+extra T=8", 4, true);
    failures += run_combine_and_mix_case(4, 2048, 256, 38, 125u, "hc W8 qwen4-35b chained4 T=38", 4);
    failures += run_combine_and_mix_case(4, 2048, 256, 128, 126u, "hc W8 qwen4-35b chained4 T=128", 4);
    failures += run_graph_capture_case(4, 2048, 256, 1, 150u, "hc W8 qwen4-35b graph T=1");
    failures += run_graph_capture_case(4, 2048, 256, 4, 151u, "hc W8 qwen4-35b graph T=4");
    failures += run_graph_capture_case(4, 2048, 256, 8, 152u, "hc W8 qwen4-35b graph T=8");
    failures += run_qwen4_multiscale_parity_case(2, 160u, "hc W8 qwen4-35b multiscale T=2");
    failures += run_qwen4_multiscale_parity_case(4, 161u, "hc W8 qwen4-35b multiscale T=4");
    failures += run_qwen4_multiscale_parity_case(8, 162u, "hc W8 qwen4-35b multiscale T=8");
    if (failures != 0) {
        std::cerr << failures << " hyper_connection check(s) failed\n";
        return 1;
    }
    std::cout << "hyper_connection: PASS\n";
    return 0;
}
