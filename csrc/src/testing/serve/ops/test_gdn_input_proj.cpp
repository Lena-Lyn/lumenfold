#include "api/ops/gdn_input_proj.h"
#include "ops/linear/w8a8/w4fp4_plane.h"
#include "ops/linear/w8a8/w8fp8_plane.h"
#include "ops/nvfp4_device.h"

#include "ops/input_projection_test_common.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

using namespace sinfer;
using namespace sinfer::test;
using namespace sinfer::test::input_projection;

namespace {

// This criterion belongs to the complete A16 GDN-input-projection Op.
constexpr ReductionCriterion kGdnInputProjA16Tolerance{3.0e-3, 4.0e-3, 3.5e-3};
// The oracle now includes W8 weight materialization, so the family bound applies.
constexpr auto kGdnInputProjW8UlpTolerance = kGdnInputProjA16Tolerance;
constexpr ReductionCriterion kFp8GdnInputProjA16Tolerance{1.0 / 256.0, 1.0 / 256.0, 2.0 / 256.0};
constexpr ReductionCriterion kFp8GdnInputProjA8Tolerance{0.04, 1.0 / 256.0, 0.06};
constexpr ReductionCriterion kGdnInputProjA4Tolerance{0.16, 4.0e-3, 0.16};
constexpr std::int32_t kA8SampleRows = 31;

int verify_output_range(std::string_view label, const GuardedBf16Tensor& output,
                        std::int32_t full_rows, std::int32_t output_row_offset,
                        std::int32_t output_rows, const quantized_weight::PackedWeight& weight,
                        std::int32_t weight_row_offset, const std::vector<float>& activation,
                        std::int32_t hidden, std::int32_t tokens,
                        const ReductionCriterion& criterion = kGdnInputProjA16Tolerance) {
    const std::vector<double> actual =
        gather_rows(output.values(), full_rows, output_row_offset, output_rows, tokens);
    const std::vector<double> expected =
        projection_oracle(weight, weight_row_offset, output_rows, activation, hidden, tokens);
    return compare(label, actual, expected, criterion);
}

int run_q4_q5_case(DevicePackedWeight& query_key, DevicePackedWeight& value_z_weight,
                   std::int32_t tokens) {
    constexpr std::int32_t kHidden      = 5120;
    constexpr std::int32_t kQkRows      = 4096;
    constexpr std::int32_t kValueRows   = 6144;
    constexpr std::int32_t kZRows       = 6144;
    constexpr std::int32_t kRows        = kQkRows + kValueRows;
    const std::vector<float> activation = make_bf16_activation(kHidden, tokens, 401U + tokens);
    const std::vector<std::uint16_t> activation_bits = bf16_bits(activation);
    DeviceBuffer device_activation                   = to_device(activation_bits);
    GuardedBf16Tensor qkv(kRows, tokens);
    GuardedBf16Tensor z(kZRows, tokens);
    Tensor x(device_activation.p, DType::BF16, {kHidden, tokens});
    Tensor output   = qkv.tensor();
    Tensor z_output = z.tensor();
    ops::gdn_input_proj(x, query_key.view(), value_z_weight.view(), output, z_output, nullptr);
    cuda_synchronize();

    const std::string suffix = " Q4/Q5 A16 T=" + std::to_string(tokens);
    int failures             = qkv.verify_guards("gdn qkv" + suffix);
    failures += z.verify_guards("gdn z" + suffix);
    failures += qkv.verify_fully_written("gdn qkv" + suffix);
    failures += z.verify_fully_written("gdn z" + suffix);
    failures += verify_output_range("gdn qk" + suffix, qkv, kRows, 0, kQkRows, query_key.host, 0,
                                    activation, kHidden, tokens);
    failures += verify_output_range("gdn value" + suffix, qkv, kRows, kQkRows, kValueRows,
                                    value_z_weight.host, 0, activation, kHidden, tokens);
    failures += verify_output_range("gdn z" + suffix, z, kZRows, 0, kZRows, value_z_weight.host,
                                    kValueRows, activation, kHidden, tokens);
    failures += verify_preserved("gdn x" + suffix, device_activation, activation_bits);
    failures += query_key.verify_preserved("gdn query/key weight" + suffix);
    failures += value_z_weight.verify_preserved("gdn value/z weight" + suffix);
    return failures;
}

int run_q4_q5() {
    constexpr std::int32_t kHidden = 5120;
    DevicePackedWeight query_key(
        quantized_weight::make_patterned_weight(QType::Q4G64_F16S, 4096, kHidden, 409U));
    DevicePackedWeight value_z_weight(
        quantized_weight::make_patterned_weight(QType::Q5G64_F16S, 12288, kHidden, 419U));
    int failures = 0;
    for (const std::int32_t tokens : {1, 2, 16, 17}) {
        failures += run_q4_q5_case(query_key, value_z_weight, tokens);
    }
    return failures;
}

int run_w8_case(DevicePackedWeight& parent, std::int32_t tokens) {
    constexpr std::int32_t kHidden      = 2048;
    constexpr std::int32_t kQkvRows     = 8192;
    constexpr std::int32_t kZRows       = 4096;
    const std::vector<float> activation = make_bf16_activation(kHidden, tokens, 501U + tokens);
    const std::vector<std::uint16_t> activation_bits = bf16_bits(activation);
    DeviceBuffer device_activation                   = to_device(activation_bits);
    GuardedBf16Tensor qkv(kQkvRows, tokens);
    GuardedBf16Tensor z(kZRows, tokens);
    Tensor x(device_activation.p, DType::BF16, {kHidden, tokens});
    Tensor qkv_output = qkv.tensor();
    Tensor z_output   = z.tensor();
    ops::gdn_input_proj(x, parent.view(), qkv_output, z_output, nullptr);
    cuda_synchronize();

    const std::string suffix = " W8 A16 T=" + std::to_string(tokens);
    int failures             = qkv.verify_guards("gdn qkv" + suffix);
    failures += z.verify_guards("gdn z" + suffix);
    failures += qkv.verify_fully_written("gdn qkv" + suffix);
    failures += z.verify_fully_written("gdn z" + suffix);
    failures += verify_output_range("gdn qkv" + suffix, qkv, kQkvRows, 0, kQkvRows, parent.host, 0,
                                    activation, kHidden, tokens);
    failures += verify_output_range("gdn z" + suffix, z, kZRows, 0, kZRows, parent.host, kQkvRows,
                                    activation, kHidden, tokens);
    failures += verify_preserved("gdn x" + suffix, device_activation, activation_bits);
    failures += parent.verify_preserved("gdn parent weight" + suffix);
    return failures;
}

int run_w8() {
    constexpr std::int32_t kHidden = 2048;
    DevicePackedWeight parent(
        quantized_weight::make_patterned_weight(QType::W8G32_F16S, 12288, kHidden, 503U));
    int failures = 0;
    for (const std::int32_t tokens : {1, 2, 97}) { failures += run_w8_case(parent, tokens); }
    return failures;
}

// lumenfold vendor patch (PATCHES.md #13): qwen3.5-0.8b fused qkvz geometry.
int run_w8_q08_case(DevicePackedWeight& parent, std::int32_t tokens) {
    constexpr std::int32_t kHidden      = 1024;
    constexpr std::int32_t kQkvRows     = 6144;
    constexpr std::int32_t kZRows       = 2048;
    const std::vector<float> activation = make_bf16_activation(kHidden, tokens, 601U + tokens);
    const std::vector<std::uint16_t> activation_bits = bf16_bits(activation);
    DeviceBuffer device_activation                   = to_device(activation_bits);
    GuardedBf16Tensor qkv(kQkvRows, tokens);
    GuardedBf16Tensor z(kZRows, tokens);
    Tensor x(device_activation.p, DType::BF16, {kHidden, tokens});
    Tensor qkv_output = qkv.tensor();
    Tensor z_output   = z.tensor();
    ops::gdn_input_proj(x, parent.view(), qkv_output, z_output, nullptr);
    cuda_synchronize();

    const std::string suffix = " W8 q08 A16 T=" + std::to_string(tokens);
    int failures             = qkv.verify_guards("gdn qkv" + suffix);
    failures += z.verify_guards("gdn z" + suffix);
    failures += qkv.verify_fully_written("gdn qkv" + suffix);
    failures += z.verify_fully_written("gdn z" + suffix);
    failures += verify_output_range("gdn qkv" + suffix, qkv, kQkvRows, 0, kQkvRows, parent.host, 0,
                                    activation, kHidden, tokens, kGdnInputProjW8UlpTolerance);
    failures += verify_output_range("gdn z" + suffix, z, kZRows, 0, kZRows, parent.host, kQkvRows,
                                    activation, kHidden, tokens, kGdnInputProjW8UlpTolerance);
    failures += verify_preserved("gdn x" + suffix, device_activation, activation_bits);
    failures += parent.verify_preserved("gdn parent weight" + suffix);
    return failures;
}

int run_w8_q08() {
    constexpr std::int32_t kHidden = 1024;
    DevicePackedWeight parent(
        quantized_weight::make_patterned_weight(QType::W8G32_F16S, 8192, kHidden, 607U));
    int failures = 0;
    for (const std::int32_t tokens : {1, 2, 17, 97}) { failures += run_w8_q08_case(parent, tokens); }
    return failures;
}

// lumenfold vendor patch (PATCHES.md #16): qwen3.5-2b — same fused qkvz row
// structure at hidden 2048.
int run_w8_q2b_case(DevicePackedWeight& parent, std::int32_t tokens) {
    constexpr std::int32_t kHidden      = 2048;
    constexpr std::int32_t kQkvRows     = 6144;
    constexpr std::int32_t kZRows       = 2048;
    const std::vector<float> activation = make_bf16_activation(kHidden, tokens, 701U + tokens);
    const std::vector<std::uint16_t> activation_bits = bf16_bits(activation);
    DeviceBuffer device_activation                   = to_device(activation_bits);
    GuardedBf16Tensor qkv(kQkvRows, tokens);
    GuardedBf16Tensor z(kZRows, tokens);
    Tensor x(device_activation.p, DType::BF16, {kHidden, tokens});
    Tensor qkv_output = qkv.tensor();
    Tensor z_output   = z.tensor();
    ops::gdn_input_proj(x, parent.view(), qkv_output, z_output, nullptr);
    cuda_synchronize();

    const std::string suffix = " W8 q2b A16 T=" + std::to_string(tokens);
    int failures             = qkv.verify_guards("gdn qkv" + suffix);
    failures += z.verify_guards("gdn z" + suffix);
    failures += qkv.verify_fully_written("gdn qkv" + suffix);
    failures += z.verify_fully_written("gdn z" + suffix);
    failures += verify_output_range("gdn qkv" + suffix, qkv, kQkvRows, 0, kQkvRows, parent.host, 0,
                                    activation, kHidden, tokens, kGdnInputProjW8UlpTolerance);
    failures += verify_output_range("gdn z" + suffix, z, kZRows, 0, kZRows, parent.host, kQkvRows,
                                    activation, kHidden, tokens, kGdnInputProjW8UlpTolerance);
    failures += verify_preserved("gdn x" + suffix, device_activation, activation_bits);
    failures += parent.verify_preserved("gdn parent weight" + suffix);
    return failures;
}

int run_w8_q2b() {
    constexpr std::int32_t kHidden = 2048;
    DevicePackedWeight parent(
        quantized_weight::make_patterned_weight(QType::W8G32_F16S, 8192, kHidden, 709U));
    int failures = 0;
    for (const std::int32_t tokens : {1, 2, 97}) { failures += run_w8_q2b_case(parent, tokens); }
    return failures;
}

// A parent the fused W8 kernels are not registered for is projected by row range (#239): the
// 9B's [12288,4096]. Its workspace plan must not refuse the profile, and both public forms must
// write qkv and z.
int run_w8_generic_case(DevicePackedWeight& parent, std::int32_t qkv_rows, std::int32_t tokens,
                        bool with_workspace) {
    const std::int32_t hidden           = parent.host.weight.k;
    const std::int32_t z_rows           = parent.host.weight.n - qkv_rows;
    const std::vector<float> activation = make_bf16_activation(hidden, tokens, 801U + tokens);
    const std::vector<std::uint16_t> activation_bits = bf16_bits(activation);
    DeviceBuffer device_activation                   = to_device(activation_bits);
    GuardedBf16Tensor qkv(qkv_rows, tokens);
    GuardedBf16Tensor z(z_rows, tokens);
    Tensor x(device_activation.p, DType::BF16, {hidden, tokens});
    Tensor qkv_output = qkv.tensor();
    Tensor z_output   = z.tensor();
    if (with_workspace) {
        const std::size_t capacity = ops::gdn_input_proj_workspace_capacity_bytes(
            QType::W8G32_F16S, parent.host.weight.n, hidden, ops::LinearPolicy::A16Only, tokens,
            tokens);
        WorkspaceArena workspace(std::max<std::size_t>(capacity, 256));
        ops::gdn_input_proj(x, parent.view(), qkv_output, z_output, ops::LinearPolicy::A16Only,
                            workspace, nullptr);
    } else {
        ops::gdn_input_proj(x, parent.view(), qkv_output, z_output, nullptr);
    }
    cuda_synchronize();

    const std::string suffix = std::string(" W8 generic K=") + std::to_string(hidden) +
                               (with_workspace ? " workspace" : "") +
                               " A16 T=" + std::to_string(tokens);
    int failures = qkv.verify_guards("gdn qkv" + suffix);
    failures += z.verify_guards("gdn z" + suffix);
    failures += qkv.verify_fully_written("gdn qkv" + suffix);
    failures += z.verify_fully_written("gdn z" + suffix);
    failures += verify_output_range("gdn qkv" + suffix, qkv, qkv_rows, 0, qkv_rows, parent.host, 0,
                                    activation, hidden, tokens, kGdnInputProjW8UlpTolerance);
    failures += verify_output_range("gdn z" + suffix, z, z_rows, 0, z_rows, parent.host, qkv_rows,
                                    activation, hidden, tokens, kGdnInputProjW8UlpTolerance);
    failures += verify_preserved("gdn x" + suffix, device_activation, activation_bits);
    failures += parent.verify_preserved("gdn parent weight" + suffix);
    return failures;
}

int run_w8_generic() {
    // qwen3.5-9b: q 2048 | k 2048 | v 4096 | z 4096 over hidden 4096.
    DevicePackedWeight parent(
        quantized_weight::make_patterned_weight(QType::W8G32_F16S, 12288, 4096, 811U));
    int failures = 0;
    for (const std::int32_t tokens : {1, 2, 17, 97}) {
        failures += run_w8_generic_case(parent, 8192, tokens, false);
    }
    failures += run_w8_generic_case(parent, 8192, 33, true);
    return failures;
}

int verify_output_range_sampled(std::string_view label, const GuardedBf16Tensor& output,
                                std::int32_t full_rows, std::int32_t output_row_offset,
                                std::int32_t output_rows,
                                const quantized_weight::PackedWeight& weight,
                                std::int32_t weight_row_offset,
                                const std::vector<float>& activation, std::int32_t hidden,
                                std::int32_t tokens, const ReductionCriterion& criterion,
                                std::int32_t sample_count = 7) {
    const std::vector<double> values     = output.values();
    const std::vector<std::int32_t> rows = sampled_rows(output_rows, sample_count);
    std::vector<std::int32_t> selected_tokens;
    for (const std::int32_t token :
         {0, 1, tokens / 4, tokens / 2, (3 * tokens) / 4, tokens - 2, tokens - 1}) {
        if (token >= 0 && token < tokens &&
            std::find(selected_tokens.begin(), selected_tokens.end(), token) ==
                selected_tokens.end()) {
            selected_tokens.push_back(token);
        }
    }
    std::vector<double> actual;
    std::vector<double> expected;
    actual.reserve(rows.size() * selected_tokens.size());
    expected.reserve(rows.size() * selected_tokens.size());
    for (const std::int32_t local_row : rows) {
        const std::int32_t output_row = output_row_offset + local_row;
        const std::int32_t weight_row = weight_row_offset + local_row;
        for (const std::int32_t token : selected_tokens) {
            actual.push_back(values[static_cast<std::size_t>(token) * full_rows + output_row]);
            expected.push_back(quantized_weight::dot_fp64(
                weight, weight_row, activation.data() + static_cast<std::size_t>(token) * hidden,
                hidden));
        }
    }
    return compare(label, actual, expected, criterion);
}

int run_nvfp4_case(DevicePackedWeight& parent, std::int32_t tokens, ops::LinearPolicy policy) {
    constexpr std::int32_t kHidden      = 5120;
    constexpr std::int32_t kQkvRows     = 10240;
    constexpr std::int32_t kZRows       = 6144;
    constexpr std::int32_t kRows        = kQkvRows + kZRows;
    const std::vector<float> activation = make_bf16_activation(kHidden, tokens, 601U + tokens);
    const std::vector<std::uint16_t> activation_bits = bf16_bits(activation);
    DeviceBuffer device_activation                   = to_device(activation_bits);
    GuardedBf16Tensor qkv(kQkvRows, tokens);
    GuardedBf16Tensor z(kZRows, tokens);
    Tensor x                   = Tensor(device_activation.p, DType::BF16, {kHidden, tokens});
    Tensor qkv_output          = qkv.tensor();
    Tensor z_output            = z.tensor();
    const std::size_t capacity = ops::gdn_input_proj_workspace_capacity_bytes(
        QType::NVFP4, kRows, kHidden, policy, tokens, tokens);
    WorkspaceArena workspace(std::max<std::size_t>(capacity, 256));
    ops::gdn_input_proj(x, parent.view(), qkv_output, z_output, policy, workspace, nullptr);
    cuda_synchronize();

    const bool a4                       = policy == ops::LinearPolicy::AllowA4;
    const ReductionCriterion& criterion = a4 ? kGdnInputProjA4Tolerance : kGdnInputProjA16Tolerance;
    const std::string suffix =
        std::string(" NVFP4 ") + (a4 ? "A4" : "A16") + " T=" + std::to_string(tokens);
    int failures = qkv.verify_guards("gdn qkv" + suffix);
    failures += z.verify_guards("gdn z" + suffix);
    failures += qkv.verify_fully_written("gdn qkv" + suffix);
    failures += z.verify_fully_written("gdn z" + suffix);
    failures += verify_output_range_sampled("gdn query" + suffix, qkv, kQkvRows, 0, 2048,
                                            parent.host, 0, activation, kHidden, tokens, criterion);
    failures +=
        verify_output_range_sampled("gdn key" + suffix, qkv, kQkvRows, 2048, 2048, parent.host,
                                    2048, activation, kHidden, tokens, criterion);
    failures +=
        verify_output_range_sampled("gdn value" + suffix, qkv, kQkvRows, 4096, 6144, parent.host,
                                    4096, activation, kHidden, tokens, criterion);
    failures += verify_output_range_sampled("gdn z" + suffix, z, kZRows, 0, kZRows, parent.host,
                                            kQkvRows, activation, kHidden, tokens, criterion);
    if (workspace.peak_used() != capacity) {
        std::cerr << "gdn workspace" << suffix << ": query/execution high-water mismatch\n";
        ++failures;
    }
    failures += verify_preserved("gdn x" + suffix, device_activation, activation_bits);
    failures += parent.verify_preserved("gdn parent weight" + suffix);
    return failures;
}

int run_nvfp4() {
    constexpr std::int32_t kHidden = 5120;
    constexpr std::int32_t kRows   = 16384;
    quantized_weight::PatternedWeightOptions options;
    options.weight_scale_divisor = 0.125F;
    options.input_scale_divisor  = 3.5F;
    DevicePackedWeight parent(
        quantized_weight::make_patterned_weight(QType::NVFP4, kRows, kHidden, 607U, options));
    int failures = 0;
    failures += run_nvfp4_case(parent, 1, ops::LinearPolicy::A16Only);
    failures += run_nvfp4_case(parent, 4, ops::LinearPolicy::A16Only);
    failures += run_nvfp4_case(parent, 1, ops::LinearPolicy::AllowA4);
    failures += run_nvfp4_case(parent, 2, ops::LinearPolicy::AllowA4);
    failures += run_nvfp4_case(parent, 17, ops::LinearPolicy::AllowA4);
    failures += run_nvfp4_case(parent, 1024, ops::LinearPolicy::AllowA4);
    failures += run_nvfp4_case(parent, 300, ops::LinearPolicy::AllowA4);
    failures += run_nvfp4_case(parent, 1077, ops::LinearPolicy::AllowA4);
    failures += run_nvfp4_case(parent, 1300, ops::LinearPolicy::AllowA4);
    return failures;
}

int run_fp8_case(DevicePackedWeight& parent, std::int32_t tokens, ops::LinearPolicy policy,
                 bool convenience = false) {
    constexpr std::int32_t kHidden  = 5120;
    constexpr std::int32_t kQkvRows = 10240;
    constexpr std::int32_t kZRows   = 6144;
    constexpr std::int32_t kRows    = kQkvRows + kZRows;
    const std::vector<float> activation =
        make_bf16_activation(kHidden, tokens, 617U + static_cast<std::uint32_t>(tokens));
    const std::vector<std::uint16_t> activation_bits = bf16_bits(activation);
    DeviceBuffer device_activation                   = to_device(activation_bits);
    GuardedBf16Tensor qkv(kQkvRows, tokens);
    GuardedBf16Tensor z(kZRows, tokens);
    Tensor x                   = Tensor(device_activation.p, DType::BF16, {kHidden, tokens});
    Tensor qkv_output          = qkv.tensor();
    Tensor z_output            = z.tensor();
    const std::size_t capacity = ops::gdn_input_proj_workspace_capacity_bytes(
        QType::FP8_E4M3FN_ROW_BF16S, kRows, kHidden, policy, tokens, tokens);
    WorkspaceArena workspace(std::max<std::size_t>(capacity, 256));
    if (convenience) {
        ops::gdn_input_proj(x, parent.view(), qkv_output, z_output, nullptr);
    } else {
        ops::gdn_input_proj(x, parent.view(), qkv_output, z_output, policy, workspace, nullptr);
    }
    cuda_synchronize();

    const bool a8 = policy == ops::LinearPolicy::AllowA8 && tokens >= 8;
    const ReductionCriterion& criterion =
        a8 ? kFp8GdnInputProjA8Tolerance : kFp8GdnInputProjA16Tolerance;
    const std::int32_t sample_count = a8 ? kA8SampleRows : 7;
    const std::string suffix =
        std::string(" FP8 ") + (a8 ? "A8" : "A16") + " T=" + std::to_string(tokens);
    int failures = qkv.verify_guards("gdn qkv" + suffix);
    failures += z.verify_guards("gdn z" + suffix);
    failures += qkv.verify_fully_written("gdn qkv" + suffix);
    failures += z.verify_fully_written("gdn z" + suffix);
    failures +=
        verify_output_range_sampled("gdn query" + suffix, qkv, kQkvRows, 0, 2048, parent.host, 0,
                                    activation, kHidden, tokens, criterion, sample_count);
    failures +=
        verify_output_range_sampled("gdn key" + suffix, qkv, kQkvRows, 2048, 2048, parent.host,
                                    2048, activation, kHidden, tokens, criterion, sample_count);
    failures +=
        verify_output_range_sampled("gdn value" + suffix, qkv, kQkvRows, 4096, 6144, parent.host,
                                    4096, activation, kHidden, tokens, criterion, sample_count);
    failures +=
        verify_output_range_sampled("gdn z" + suffix, z, kZRows, 0, kZRows, parent.host, kQkvRows,
                                    activation, kHidden, tokens, criterion, sample_count);
    if (workspace.peak_used() != capacity) {
        std::cerr << "gdn workspace" << suffix << ": query/execution high-water mismatch\n";
        ++failures;
    }
    failures += verify_preserved("gdn x" + suffix, device_activation, activation_bits);
    failures += parent.verify_preserved("gdn parent weight" + suffix);
    return failures;
}

int run_fp8() {
    constexpr std::int32_t kHidden = 5120;
    constexpr std::int32_t kRows   = 16384;
    DevicePackedWeight parent(
        quantized_weight::make_patterned_weight(QType::FP8_E4M3FN_ROW_BF16S, kRows, kHidden, 613U));

    int failures          = 0;
    const std::size_t one = ops::gdn_input_proj_workspace_capacity_bytes(
        QType::FP8_E4M3FN_ROW_BF16S, kRows, kHidden, ops::LinearPolicy::AllowA8, 1, 1);
    const std::size_t seven = ops::gdn_input_proj_workspace_capacity_bytes(
        QType::FP8_E4M3FN_ROW_BF16S, kRows, kHidden, ops::LinearPolicy::AllowA8, 7, 7);
    const std::size_t eight = ops::gdn_input_proj_workspace_capacity_bytes(
        QType::FP8_E4M3FN_ROW_BF16S, kRows, kHidden, ops::LinearPolicy::AllowA8, 8, 8);
    const std::size_t forty_eight = ops::gdn_input_proj_workspace_capacity_bytes(
        QType::FP8_E4M3FN_ROW_BF16S, kRows, kHidden, ops::LinearPolicy::AllowA8, 48, 48);
    const std::size_t hot_interval = ops::gdn_input_proj_workspace_capacity_bytes(
        QType::FP8_E4M3FN_ROW_BF16S, kRows, kHidden, ops::LinearPolicy::AllowA8, 1, 48);
    const std::size_t exact_1024 = ops::gdn_input_proj_workspace_capacity_bytes(
        QType::FP8_E4M3FN_ROW_BF16S, kRows, kHidden, ops::LinearPolicy::AllowA8, 1024, 1024);
    const std::size_t a16 = ops::gdn_input_proj_workspace_capacity_bytes(
        QType::FP8_E4M3FN_ROW_BF16S, kRows, kHidden, ops::LinearPolicy::A16Only, 1, 2048);
    if (one != 0 || seven != 0 || eight == 0 || forty_eight <= eight ||
        hot_interval != forty_eight || exact_1024 <= forty_eight || a16 != 0) {
        std::cerr << "FP8 gdn input workspace interval contract mismatch\n";
        ++failures;
    }

    failures += run_fp8_case(parent, 1, ops::LinearPolicy::A16Only, true);
    failures += run_fp8_case(parent, 2, ops::LinearPolicy::A16Only);
    for (const std::int32_t tokens : {1, 2, 7, 8, 48, 65, 300, 1024, 1077}) {
        failures += run_fp8_case(parent, tokens, ops::LinearPolicy::AllowA8);
    }
    return failures;
}

int run_w8_q4exp_case(DevicePackedWeight& parent, std::int32_t tokens, ops::LinearPolicy policy,
                      bool with_workspace) {
    constexpr std::int32_t kParentRows = 16384;
    constexpr std::int32_t kHidden     = 2560;
    constexpr std::int32_t kQkvRows    = 10240;
    constexpr std::int32_t kZRows      = 6144;
    const std::string label = std::string("gdn_input_proj W8 q4exp ") +
                              (policy == ops::LinearPolicy::AllowA8 ? "AllowA8 " : "A16Only ") +
                              (with_workspace ? "ws " : "conv ") + "T=" + std::to_string(tokens);
    const std::vector<float> activation =
        make_bf16_activation(kHidden, tokens, 0x51b9f02U + static_cast<std::uint32_t>(tokens));
    const std::vector<std::uint16_t> activation_bits = bf16_bits(activation);
    DeviceBuffer device_x                            = to_device_bf16(activation);
    GuardedBf16Tensor qkv(kQkvRows, tokens);
    GuardedBf16Tensor z(kZRows, tokens);

    Tensor x_view(device_x.p, DType::BF16, {kHidden, tokens});
    Tensor qkv_view = qkv.tensor();
    Tensor z_view   = z.tensor();

    if (!with_workspace) {
        ops::gdn_input_proj(x_view, parent.view(), qkv_view, z_view, nullptr);
    } else {
        const std::size_t capacity = ops::gdn_input_proj_workspace_capacity_bytes(
            QType::W8G32_F16S, kParentRows, kHidden, policy, tokens, tokens);
        WorkspaceArena workspace(std::max<std::size_t>(capacity, 256));
        ops::gdn_input_proj(x_view, parent.view(), qkv_view, z_view, policy, workspace, nullptr);
    }
    cuda_synchronize();

    const bool fp4_active =
        ops::detail::w8fp8_plane_enabled() &&
        ops::detail::w8_prefill_quant_mode() == ops::detail::PrefillQuantMode::Fp4;
    const bool uses_low_prec =
        (policy == ops::LinearPolicy::AllowA8 &&
         (tokens >= 224 || (fp4_active && tokens >= 32)));
    const bool uses_w4fp4 =
        fp4_active && ((policy == ops::LinearPolicy::AllowA8 && tokens >= 32) || tokens <= 16);
    const std::int32_t sample_count = (uses_low_prec || uses_w4fp4) ? kA8SampleRows : 7;
    constexpr ReductionCriterion kW8A4Tolerance{0.22, 4.0e-3, 0.28};
    const ReductionCriterion criterion =
        uses_w4fp4 ? kW8A4Tolerance
                   : (uses_low_prec ? kFp8GdnInputProjA8Tolerance : kGdnInputProjW8UlpTolerance);

    int failures = 0;
    failures += qkv.verify_guards(label + " qkv");
    failures += z.verify_guards(label + " z");
    failures += qkv.verify_fully_written(label + " qkv");
    failures += z.verify_fully_written(label + " z");
    failures += compare(
        label + " qkv", gather_rows(qkv.values(), kQkvRows, 0, kQkvRows, tokens, sample_count),
        projection_oracle(parent.host, 0, kQkvRows, activation, kHidden, tokens, sample_count),
        criterion);
    failures += compare(
        label + " z", gather_rows(z.values(), kZRows, 0, kZRows, tokens, sample_count),
        projection_oracle(parent.host, kQkvRows, kZRows, activation, kHidden, tokens, sample_count),
        criterion);
    failures += verify_preserved(label, device_x, activation_bits);
    failures += parent.verify_preserved(label);
    return failures;
}

int run_w8_q4exp() {
    DevicePackedWeight parent(quantized_weight::make_patterned_weight(
        QType::W8G32_F16S, 16384, 2560, 0x51b9f02U,
        {quantized_weight::RowSplitScalePattern::Small,
         quantized_weight::RowSplitCodePattern::Hashed}));
    int failures = 0;
    for (const std::int32_t tokens : {1, 2, 8, 16, 32, 33, 38, 49, 65, 98, 128, 129}) {
        failures += run_w8_q4exp_case(parent, tokens, ops::LinearPolicy::A16Only, false);
    }
    failures += run_w8_q4exp_case(parent, 8, ops::LinearPolicy::A16Only, true);
    for (const std::int32_t tokens : {8, 224, 300}) {
        failures += run_w8_q4exp_case(parent, tokens, ops::LinearPolicy::AllowA8, true);
    }
    struct ScopedDerivedPlane {
        bool prev = ops::detail::w8fp8_plane_enabled();
        ~ScopedDerivedPlane() { ops::detail::w8fp8_plane_set_enabled(prev); }
    } derived_plane_guard;
    ops::detail::w8fp8_plane_set_enabled(true);
    DevicePackedWeight fp4_parent(quantized_weight::make_patterned_weight(
        QType::W8G32_F16S, 16384, 2560, 0x51b9f03U,
        {quantized_weight::RowSplitScalePattern::Small,
         quantized_weight::RowSplitCodePattern::Hashed}));
    for (const std::int32_t tokens : {1, 2, 3, 4, 8, 12, 16, 32, 64, 128, 224, 300}) {
        failures += run_w8_q4exp_case(fp4_parent, tokens, ops::LinearPolicy::AllowA8, true);
    }
    return failures;
}

int run_w8_fp4_fused_case(DevicePackedWeight& parent, std::int32_t hidden, std::int32_t qkv_rows,
                            std::int32_t z_rows, std::int32_t tokens, const char* name) {
    const std::vector<float> activation = make_bf16_activation(hidden, tokens, 821U + tokens);
    const std::vector<std::uint16_t> activation_bits = bf16_bits(activation);
    DeviceBuffer device_activation                   = to_device(activation_bits);
    GuardedBf16Tensor qkv(qkv_rows, tokens);
    GuardedBf16Tensor z(z_rows, tokens);
    Tensor x(device_activation.p, DType::BF16, {hidden, tokens});
    Tensor qkv_out = qkv.tensor();
    Tensor z_out   = z.tensor();
    ops::gdn_input_proj(x, parent.view(), qkv_out, z_out, nullptr);
    cuda_synchronize();

    constexpr ReductionCriterion kW8A4Tolerance{0.22, 4.0e-3, 0.28};
    const std::string suffix = std::string(" W8 FP4 ") + name + " T=" + std::to_string(tokens);
    int failures             = qkv.verify_guards("gdn qkv" + suffix);
    failures += z.verify_guards("gdn z" + suffix);
    failures += qkv.verify_fully_written("gdn qkv" + suffix);
    failures += z.verify_fully_written("gdn z" + suffix);
    failures += compare("gdn qkv" + suffix,
                        gather_rows(qkv.values(), qkv_rows, 0, qkv_rows, tokens, kA8SampleRows),
                        projection_oracle(parent.host, 0, qkv_rows, activation, hidden, tokens,
                                          kA8SampleRows),
                        kW8A4Tolerance);
    failures += compare("gdn z" + suffix,
                        gather_rows(z.values(), z_rows, 0, z_rows, tokens, kA8SampleRows),
                        projection_oracle(parent.host, qkv_rows, z_rows, activation, hidden, tokens,
                                          kA8SampleRows),
                        kW8A4Tolerance);
    failures += verify_preserved("gdn x" + suffix, device_activation, activation_bits);
    failures += parent.verify_preserved("gdn parent weight" + suffix);
    return failures;
}

int run_w8_fp4_conv_snapshot_case(DevicePackedWeight& parent, std::int32_t tokens) {
    constexpr std::int32_t kHidden    = 2048;
    constexpr std::int32_t kQRows     = 2048;
    constexpr std::int32_t kKRows     = 2048;
    constexpr std::int32_t kVRows     = 4096;
    constexpr std::int32_t kZRows     = 4096;
    constexpr std::int32_t kChannels  = kQRows + kKRows + kVRows;
    constexpr std::int32_t kInitSlot  = 0;
    constexpr std::int32_t kBaseSlot  = 1;
    const std::int32_t slots          = tokens + 2;

    const std::vector<float> activation = make_bf16_activation(kHidden, tokens, 831U + tokens);
    const std::vector<std::uint16_t> activation_bits = bf16_bits(activation);
    std::vector<float> conv_weight(static_cast<std::size_t>(kChannels) * 4);
    fill_uniform(conv_weight, 839U, -0.02F, 0.02F);
    round_to_bf16(conv_weight);
    const std::vector<std::uint16_t> conv_weight_bits = bf16_bits(conv_weight);
    const std::size_t state_slot_stride = static_cast<std::size_t>(kChannels) * 3;
    std::vector<std::uint16_t> state_before(state_slot_stride * slots, 0U);
    {
        std::vector<float> init_state(state_slot_stride);
        fill_uniform(init_state, 843U + tokens, -0.05F, 0.05F);
        round_to_bf16(init_state);
        const std::vector<std::uint16_t> init_bits = bf16_bits(init_state);
        std::copy(init_bits.begin(), init_bits.end(),
                  state_before.begin() + static_cast<std::size_t>(kInitSlot) * state_slot_stride);
    }
    const std::vector<std::int32_t> init_slot_v{kInitSlot};
    const std::vector<std::int32_t> base_slot_v{kBaseSlot};

    DeviceBuffer device_x(to_device(activation_bits));
    DeviceBuffer device_conv(to_device(conv_weight_bits));
    DeviceBuffer device_init(to_device(init_slot_v));
    DeviceBuffer device_base(to_device(base_slot_v));
    GuardedBf16Tensor state(kChannels * 3, slots);
    state.copy_from_bits(state_before);
    GuardedBf16Tensor query(kQRows, tokens);
    GuardedBf16Tensor key(kKRows, tokens);
    GuardedBf16Tensor value(kVRows, tokens);
    GuardedBf16Tensor z(kZRows, tokens);

    Tensor x(device_x.p, DType::BF16, {kHidden, tokens});
    Tensor conv(device_conv.p, DType::BF16, {kChannels, 4});
    Tensor conv_state(state.data(), DType::BF16, {kChannels, 3, slots});
    Tensor initial(device_init.p, DType::I32, {1});
    Tensor snapshot_base(device_base.p, DType::I32, {1});
    Tensor q_out = query.tensor(), k_out = key.tensor(), v_out = value.tensor(), z_out = z.tensor();
    const std::size_t ws_bytes = ops::gdn_input_proj_conv_snapshot_workspace_capacity_bytes(
        QType::W8G32_F16S, parent.host.weight.n, kHidden, ops::LinearPolicy::A16Only, 1, tokens,
        tokens);
    WorkspaceArena workspace(std::max<std::size_t>(1, ws_bytes));
    ops::gdn_input_proj_conv_snapshot(x, parent.view(), conv, conv_state, Tensor{}, initial,
                                      snapshot_base, q_out, k_out, v_out, z_out, workspace,
                                      nullptr);
    cuda_synchronize();

    constexpr ReductionCriterion kConvA4Tolerance{0.25, 4.0e-3, 0.30};
    const std::string suffix = " W8 FP4 conv_snapshot T=" + std::to_string(tokens);
    int failures             = 0;
    failures += query.verify_guards("q" + suffix);
    failures += key.verify_guards("k" + suffix);
    failures += value.verify_guards("v" + suffix);
    failures += z.verify_guards("z" + suffix);
    failures += state.verify_guards("state" + suffix);
    failures += query.verify_fully_written("q" + suffix);
    failures += key.verify_fully_written("k" + suffix);
    failures += value.verify_fully_written("v" + suffix);
    failures += z.verify_fully_written("z" + suffix);
    failures += compare(
        "z" + suffix, gather_rows(z.values(), kZRows, 0, kZRows, tokens, kA8SampleRows),
        projection_oracle(parent.host, kChannels, kZRows, activation, kHidden, tokens,
                          kA8SampleRows),
        kConvA4Tolerance);

    auto check_conv_seg = [&](const char* seg_name, const GuardedBf16Tensor& seg,
                              std::int32_t seg_offset, std::int32_t seg_rows) {
        const std::vector<double> actual =
            gather_rows(seg.values(), seg_rows, 0, seg_rows, tokens, kA8SampleRows);
        const std::vector<double> proj = projection_oracle(
            parent.host, seg_offset, seg_rows, activation, kHidden, tokens, kA8SampleRows);
        const std::vector<std::int32_t> selected = sampled_rows(seg_rows, kA8SampleRows);
        std::vector<double> expected;
        expected.reserve(selected.size() * static_cast<std::size_t>(tokens));
        for (std::size_t si = 0; si < selected.size(); ++si) {
            const std::int32_t g_row = seg_offset + selected[si];
            double s0 = bf16_to_f32(state_before[static_cast<std::size_t>(kInitSlot) * state_slot_stride + g_row]);
            double s1 = bf16_to_f32(state_before[static_cast<std::size_t>(kInitSlot) * state_slot_stride + kChannels + g_row]);
            double s2 = bf16_to_f32(state_before[static_cast<std::size_t>(kInitSlot) * state_slot_stride + 2 * kChannels + g_row]);
            const double w0 = conv_weight[g_row];
            const double w1 = conv_weight[kChannels + g_row];
            const double w2 = conv_weight[2 * kChannels + g_row];
            const double w3 = conv_weight[3 * kChannels + g_row];
            for (std::int32_t tok = 0; tok < tokens; ++tok) {
                const double p_val = proj[si * static_cast<std::size_t>(tokens) + tok];
                const double c_val = w0 * s0 + w1 * s1 + w2 * s2 + w3 * p_val;
                expected.push_back(c_val / (1.0 + std::exp(-c_val)));
                s0 = s1; s1 = s2; s2 = p_val;
            }
        }
        return compare(std::string(seg_name) + suffix, actual, expected, kConvA4Tolerance);
    };
    failures += check_conv_seg("q", query, 0, kQRows);
    failures += check_conv_seg("k", key, kQRows, kKRows);
    failures += check_conv_seg("v", value, kQRows + kKRows, kVRows);
    if (workspace.used() != 0 || workspace.peak_used() > ws_bytes) {
        std::cerr << "FAIL " << suffix << ": workspace peak overflow\n";
        ++failures;
    }
    return failures;
}

int run_w8_non128_split_t300_case(DevicePackedWeight& parent, bool fp4_enabled) {
    constexpr std::int32_t kHidden     = 3072;
    constexpr std::int32_t kQkvRows    = 2016; // % 32 == 0, % 128 != 0
    constexpr std::int32_t kZRows      = 1056; // % 32 == 0, % 128 != 0
    constexpr std::int32_t kParentRows = kQkvRows + kZRows;
    constexpr std::int32_t kTokens     = 300;
    const std::vector<float> activation = make_bf16_activation(kHidden, kTokens, 919U);
    const std::vector<std::uint16_t> activation_bits = bf16_bits(activation);
    DeviceBuffer device_x                            = to_device_bf16(activation);
    GuardedBf16Tensor qkv(kQkvRows, kTokens);
    GuardedBf16Tensor z(kZRows, kTokens);
    Tensor x_view(device_x.p, DType::BF16, {kHidden, kTokens});
    Tensor qkv_view = qkv.tensor();
    Tensor z_view   = z.tensor();

    const std::size_t capacity = ops::gdn_input_proj_workspace_capacity_bytes(
        QType::W8G32_F16S, kParentRows, kHidden, ops::LinearPolicy::AllowA8, kTokens, kTokens);
    WorkspaceArena workspace(std::max<std::size_t>(capacity, 256));
    ops::gdn_input_proj(x_view, parent.view(), qkv_view, z_view, ops::LinearPolicy::AllowA8,
                        workspace, nullptr);
    cuda_synchronize();

    const ReductionCriterion criterion =
        fp4_enabled ? kGdnInputProjW8UlpTolerance : kFp8GdnInputProjA8Tolerance;
    const std::int32_t samples = fp4_enabled ? 7 : kA8SampleRows;
    const std::string suffix =
        std::string("gdn_input_proj W8 non128 T=300 fp4=") + (fp4_enabled ? "1" : "0");
    int failures = qkv.verify_guards(suffix + " qkv");
    failures += z.verify_guards(suffix + " z");
    failures += qkv.verify_fully_written(suffix + " qkv");
    failures += z.verify_fully_written(suffix + " z");
    failures += compare(suffix + " qkv",
                        gather_rows(qkv.values(), kQkvRows, 0, kQkvRows, kTokens, samples),
                        projection_oracle(parent.host, 0, kQkvRows, activation, kHidden, kTokens,
                                          samples),
                        criterion);
    failures += compare(suffix + " z",
                        gather_rows(z.values(), kZRows, 0, kZRows, kTokens, samples),
                        projection_oracle(parent.host, kQkvRows, kZRows, activation, kHidden,
                                          kTokens, samples),
                        criterion);
    failures += verify_preserved(suffix, device_x, activation_bits);
    failures += parent.verify_preserved(suffix);
    return failures;
}

int run_w8_fp4_coverage() {
    int failures = 0;
    {
        DevicePackedWeight non128_parent(quantized_weight::make_patterned_weight(
            QType::W8G32_F16S, 3072, 3072, 0x7201U,
            {quantized_weight::RowSplitScalePattern::Small,
             quantized_weight::RowSplitCodePattern::Hashed}));
        failures += run_w8_non128_split_t300_case(non128_parent, false);
        struct ScopedDerivedPlane {
            bool prev_en   = ops::detail::w8fp8_plane_enabled();
            ops::detail::PrefillQuantMode prev_mode = ops::detail::w8_prefill_quant_mode();
            ~ScopedDerivedPlane() {
                ops::detail::w8_prefill_quant_set_mode(prev_mode);
                ops::detail::w8fp8_plane_set_enabled(prev_en);
            }
        } guard;
        ops::detail::w8_prefill_quant_set_mode(ops::detail::PrefillQuantMode::Fp4);
        ops::detail::w8fp8_plane_set_enabled(true);
        failures += run_w8_non128_split_t300_case(non128_parent, true);
    }

    struct ScopedDerivedPlane {
        bool prev_en   = ops::detail::w8fp8_plane_enabled();
        ops::detail::PrefillQuantMode prev_mode = ops::detail::w8_prefill_quant_mode();
        ~ScopedDerivedPlane() {
            ops::detail::w8_prefill_quant_set_mode(prev_mode);
            ops::detail::w8fp8_plane_set_enabled(prev_en);
        }
    } guard;
    ops::detail::w8_prefill_quant_set_mode(ops::detail::PrefillQuantMode::Fp4);
    ops::detail::w8fp8_plane_set_enabled(true);

    DevicePackedWeight q35b_parent(quantized_weight::make_patterned_weight(
        QType::W8G32_F16S, 12288, 2048, 0x8201U,
        {quantized_weight::RowSplitScalePattern::Small,
         quantized_weight::RowSplitCodePattern::Hashed}));
    DevicePackedWeight q2b_parent(quantized_weight::make_patterned_weight(
        QType::W8G32_F16S, 8192, 2048, 0x8202U,
        {quantized_weight::RowSplitScalePattern::Small,
         quantized_weight::RowSplitCodePattern::Hashed}));
    for (const std::int32_t tokens : {1, 2, 3, 4, 8, 12, 16}) {
        failures += run_w8_fp4_fused_case(q35b_parent, 2048, 8192, 4096, tokens, "q35b");
        failures += run_w8_fp4_fused_case(q2b_parent, 2048, 6144, 2048, tokens, "q2b");
        failures += run_w8_fp4_conv_snapshot_case(q35b_parent, tokens);
    }
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    int failures = 0;
    failures += run_q4_q5();
    failures += run_w8();
    failures += run_w8_q08();
    failures += run_w8_q2b();
    failures += run_w8_generic();
    failures += run_w8_q4exp();
    failures += run_w8_fp4_coverage();
    if (nvfp4_device("gdn_input_proj NVFP4")) { failures += run_nvfp4(); }
    failures += run_fp8();
    std::cout << (failures == 0 ? "OK" : "FAIL") << " gdn_input_proj\n";
    return failures == 0 ? 0 : 1;
}
