#include "api/ops/linear.h"
#include "api/ops/batch_invariant.h"
#include "api/ops/linear_add.h"
#include "api/ops/linear_pair.h"
#include "api/ops/gdn_input_proj.h"
#include "ops/linear/marlin/marlin_plane.h"
#include "ops/op_tester.h"
#include "core/device.h"
#include "ops/linear/w8a8/w4fp4_plane.h"
#include "ops/linear/w8a8/w8fp8_plane.h"
#include "ops/quantized_weight.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <utility>
#include <vector>

using namespace sinfer;
using namespace sinfer::test;

int verify_batch_invariance() {
    constexpr int n = 1024, k = 2560, columns = 129;
    auto packed = quantized_weight::make_patterned_weight(QType::W8G32_F16S, n, k, 123,
        {quantized_weight::RowSplitScalePattern::Small, quantized_weight::RowSplitCodePattern::Hashed});
    DeviceBuffer dw(packed.payload.size()), dx(std::size_t(k) * columns * 2), dy(std::size_t(n) * columns * 2);
    dw.copy_from_host(packed.payload.data(), dw.bytes);
    const Weight weight = packed.device_weight(dw.p);
    std::vector<float> input(std::size_t(k) * columns);
    fill_uniform(input, 987, -3.0F, 3.0F);
    std::vector<std::uint16_t> bits(input.size());
    for (std::size_t i = 0; i < input.size(); ++i) { bits[i] = f32_to_bf16(input[i]); }
    dx.copy_from_host(bits.data(), dx.bytes);
    ops::detail::marlin_plane_set_enabled(true);
    int failures = 0;
    // In default mode, the decode band (t <= 64) must remain bitwise invariant while prefill
    // widths (> 64) may switch K-split kernels within BF16 precision tolerances.
    std::vector<std::uint16_t> decode_ref;
    for (const int t : {64, 1, 4, 8, 16, 17, 32, 33}) {
        Tensor x(dx.p, DType::BF16, {k, t}), y(dy.p, DType::BF16, {n, t});
        ops::linear(x, weight, y, nullptr);
        cuda_synchronize();
        const auto actual = from_device<std::uint16_t>(y.data, y.numel());
        if (decode_ref.empty()) { decode_ref = actual; }
        else if (!std::equal(actual.begin(), actual.end(), decode_ref.begin())) {
            std::cerr << "Generic W8 decode reduction changed at batch width " << t << '\n';
            ++failures;
        }
    }
    for (const int t : {65, 128, 129}) {
        Tensor x(dx.p, DType::BF16, {k, t}), y(dy.p, DType::BF16, {n, t});
        ops::linear(x, weight, y, nullptr);
        cuda_synchronize();
        const auto actual = from_device<std::uint16_t>(y.data, y.numel());
        for (int col = 0; col < std::min(t, 64); ++col) {
            for (int row = 0; row < n; ++row) {
                const float ref_v = bf16_to_f32(decode_ref[static_cast<std::size_t>(col) * n + row]);
                const float act_v = bf16_to_f32(actual[static_cast<std::size_t>(col) * n + row]);
                if (std::abs(act_v - ref_v) > 2e-2F + 2e-2F * std::abs(ref_v)) {
                    std::cerr << "Generic W8 prefill accuracy drift at width " << t << " (" << act_v
                              << " vs " << ref_v << ")\n";
                    ++failures;
                    break;
                }
            }
        }
    }
    // Under explicit batch-invariant mode, every width (1..129) must remain bitwise identical.
    struct BatchInvariantGuard {
        bool previous = ops::batch_invariant();
        explicit BatchInvariantGuard(bool enabled) { ops::set_batch_invariant(enabled); }
        ~BatchInvariantGuard() { ops::set_batch_invariant(previous); }
    } invariant_guard(true);
    std::vector<std::uint16_t> reference;
    for (const int t : {columns, 1, 4, 8, 16, 17, 32, 33, 64, 65, 128}) {
        Tensor x(dx.p, DType::BF16, {k, t}), y(dy.p, DType::BF16, {n, t});
        ops::linear(x, weight, y, nullptr);
        cuda_synchronize();
        const auto actual = from_device<std::uint16_t>(y.data, y.numel());
        if (reference.empty()) { reference = actual; }
        else if (!std::equal(actual.begin(), actual.end(), reference.begin())) {
            std::cerr << "Generic W8 batch-invariant reduction changed at batch width " << t << '\n';
            ++failures;
        }
    }
    return failures;
}

int verify_gdn_batch_invariance() {
    int failures = 0;
    constexpr int columns = 257;
    for (const auto [n, k] : {std::pair{8192, 1024}, std::pair{8192, 2048},
                              std::pair{12288, 2048}, std::pair{12288, 2560}}) {
        const int qkv_rows = n == 8192 ? 6144 : 8192;
        const int z_rows = n - qkv_rows;
        auto packed = quantized_weight::make_patterned_weight(QType::W8G32_F16S, n, k, 127,
            {quantized_weight::RowSplitScalePattern::Small, quantized_weight::RowSplitCodePattern::Hashed});
        DeviceBuffer dw(packed.payload.size()), dx(std::size_t(k) * columns * 2),
                     dy(std::size_t(n) * columns * 2);
        dw.copy_from_host(packed.payload.data(), dw.bytes);
        const Weight weight = packed.device_weight(dw.p);
        std::vector<float> input(std::size_t(k) * columns);
        fill_uniform(input, 1991, -3.0F, 3.0F);
        std::vector<std::uint16_t> bits(input.size());
        for (std::size_t i = 0; i < input.size(); ++i) { bits[i] = f32_to_bf16(input[i]); }
        dx.copy_from_host(bits.data(), dx.bytes);
        std::vector<std::uint16_t> reference_qkv, reference_z;
        for (const int t : {columns, 2, 4, 8, 16, 17, 32, 33, 49, 64, 65, 128, 129, 256}) {
            Tensor x(dx.p, DType::BF16, {k, t});
            Tensor qkv(dy.p, DType::BF16, {qkv_rows, t});
            Tensor z(static_cast<std::uint16_t*>(dy.p) + qkv_rows * t, DType::BF16, {z_rows, t});
            ops::gdn_input_proj(x, weight, qkv, z, nullptr);
            cuda_synchronize();
            const auto actual_qkv = from_device<std::uint16_t>(qkv.data, qkv.numel());
            const auto actual_z = from_device<std::uint16_t>(z.data, z.numel());
            if (reference_qkv.empty()) {
                reference_qkv = actual_qkv;
                reference_z = actual_z;
            } else if (!std::equal(actual_qkv.begin(), actual_qkv.end(), reference_qkv.begin()) ||
                       !std::equal(actual_z.begin(), actual_z.end(), reference_z.begin())) {
                std::cerr << "GDN W8 batch reduction changed: " << n << 'x' << k << " T=" << t << '\n';
                ++failures;
            }
        }
    }
    return failures;
}

std::int64_t w4fp4_sf_atom_offset(int m, int kg, int kg_total) {
    return (static_cast<std::int64_t>(m / 128) * (kg_total / 4) + kg / 4) * 512 + (m % 32) * 16 +
           ((m / 32) & 3) * 4 + (kg & 3);
}

int verify_w4fp4_u4_decode_precision() {
    if (!fp4_tensor_cores(ops::detail::w8_device_compute_capability())) { return 0; }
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

    int failures = 0;
    std::vector<std::unique_ptr<DeviceBuffer>> held_weights;
    constexpr ReductionCriterion kW4A16Criterion{0.22, 1.0 / 256.0, 0.28};
    for (const auto& shape : {std::pair{2560, 2560}, std::pair{2560, 6144}, std::pair{2560, 9216},
                              std::pair{512, 2560}, std::pair{6144, 2560}}) {
        const std::int32_t n = shape.first;
        const std::int32_t k = shape.second;
        auto packed = quantized_weight::make_patterned_weight(
            QType::W8G32_F16S, n, k, static_cast<std::uint32_t>(300 + n + k),
            {quantized_weight::RowSplitScalePattern::Small,
             quantized_weight::RowSplitCodePattern::Hashed});
        held_weights.push_back(std::make_unique<DeviceBuffer>(to_device(packed.payload)));
        const Weight weight = packed.device_weight(held_weights.back()->p);

        constexpr std::int32_t kMaxT = 16;
        std::vector<float> host_x(static_cast<std::size_t>(k) * kMaxT);
        fill_uniform(host_x, 0x9100U + static_cast<std::uint32_t>(k), -0.02F, 0.02F);
        round_to_bf16(host_x);
        auto d_x = to_device_bf16(host_x);

        constexpr std::int32_t kSamples = 31;
        std::vector<std::int32_t> sample_rows;
        sample_rows.reserve(kSamples);
        for (std::int32_t s = 0; s < kSamples; ++s) {
            sample_rows.push_back(
                static_cast<std::int32_t>((static_cast<std::int64_t>(n - 1) * s) / (kSamples - 1)));
        }
        std::vector<double> t1_col0(sample_rows.size());
        std::vector<std::vector<double>> decoded_rows(sample_rows.size());
        for (std::size_t si = 0; si < sample_rows.size(); ++si) {
            decoded_rows[si] = quantized_weight::materialize_row_fp64(packed, sample_rows[si]);
        }

        for (const std::int32_t t : {1, 2, 3, 4, 8, 12, 16}) {
            GuardedDeviceBuffer d_y(static_cast<std::size_t>(n) * t * sizeof(std::uint16_t));
            d_y.fill(0x55);
            Tensor x(d_x.p, DType::BF16, {k, t});
            Tensor y(d_y.data(), DType::BF16, {n, t});
            ops::linear(x, weight, y, nullptr);
            cuda_synchronize();

            const std::string tag = "W4FP4 u4 N=" + std::to_string(n) + " K=" + std::to_string(k) +
                                    " T=" + std::to_string(t);
            failures += d_y.verify_guards(tag);
            const auto out = from_device_bf16(d_y.data(), static_cast<std::size_t>(n) * t);
            std::vector<double> actual, expected;
            actual.reserve(sample_rows.size() * t);
            expected.reserve(sample_rows.size() * t);
            for (std::size_t si = 0; si < sample_rows.size(); ++si) {
                const std::int32_t r = sample_rows[si];
                if (t == 1) { t1_col0[si] = out[r]; }
                for (std::int32_t col = 0; col < t; ++col) {
                    const double got = out[static_cast<std::size_t>(col) * n + r];
                    double acc       = 0.0;
                    const float* xcol = host_x.data() + static_cast<std::size_t>(col) * k;
                    for (std::int32_t j = 0; j < k; ++j) {
                        acc += decoded_rows[si][j] * static_cast<double>(xcol[j]);
                    }
                    actual.push_back(got);
                    expected.push_back(acc);
                    if (t > 1 && col == 0) {
                        const double scale = std::max({1.0e-3, std::fabs(t1_col0[si]), std::fabs(got)});
                        if (!std::isfinite(got) || std::fabs(got - t1_col0[si]) > 0.016 * scale) {
                            std::cerr << tag << " col0 drift row=" << r << " t1=" << t1_col0[si]
                                      << " batch=" << got << '\n';
                            ++failures;
                        }
                    }
                }
            }
            failures += verify_reduction(tag.c_str(), actual, expected, kW4A16Criterion);
        }
    }
    return failures;
}

int verify_w4fp4_act_quant_edge_cases() {
    if (!fp4_tensor_cores(ops::detail::w8_device_compute_capability())) { return 0; }
    int failures = 0;

    // 1. Non-128 token counts must zero all padded rows m in [tokens, padded_m) in sf_atom.
    constexpr std::int32_t kK  = 256;
    constexpr std::int32_t kKg = kK / 16;
    for (const std::int32_t tokens : {33, 64, 127, 130}) {
        const std::size_t ws_bytes =
            ops::detail::w4fp4_cutlass_workspace_bytes(128, kK, tokens, false);
        DeviceBuffer ws(ws_bytes);
        cuda_check(cudaMemset(ws.p, 0xA5, ws_bytes), "cudaMemset sentinel");

        std::vector<float> host_x(static_cast<std::size_t>(tokens) * kK, 0.0F);
        DeviceBuffer d_x = to_device_bf16(host_x);
        Tensor x(d_x.p, DType::BF16, {kK, tokens});
        const auto acts = ops::detail::w4fp4_act_quant_atom(x, ws.p, nullptr);
        cuda_synchronize();

        const auto codes = from_device<std::uint8_t>(
            acts.codes, static_cast<std::size_t>(tokens) * (kK / 2));
        for (std::size_t i = 0; i < codes.size(); ++i) {
            if (codes[i] != 0u) {
                std::cerr << "w4fp4_act_quant_atom zero-input code nonzero T=" << tokens
                          << " i=" << i << '\n';
                ++failures;
                break;
            }
        }
        const std::int32_t padded_m = ((tokens + 127) / 128) * 128;
        const std::size_t sf_bytes  = ops::detail::w4fp4_sf_atom_bytes(tokens, kK);
        const auto sf_atom          = from_device<std::uint8_t>(acts.sf_atom, sf_bytes);
        for (std::int32_t m = 0; m < padded_m; ++m) {
            for (std::int32_t kg = 0; kg < kKg; ++kg) {
                const std::uint8_t b = sf_atom[w4fp4_sf_atom_offset(m, kg, kKg)];
                if (m >= tokens && b != 0u) {
                    std::cerr << "w4fp4_act_quant_atom padded tail nonzero T=" << tokens
                              << " m=" << m << " kg=" << kg << " byte=" << int(b) << '\n';
                    ++failures;
                    m = padded_m;
                    break;
                }
                if (m < tokens && b != 0u) {
                    std::cerr << "w4fp4_act_quant_atom active zero-input SF nonzero T=" << tokens
                              << " m=" << m << " kg=" << kg << " byte=" << int(b) << '\n';
                    ++failures;
                    m = padded_m;
                    break;
                }
            }
        }
    }

    // 2. gmax > 2688 (6 * 448) must clamp UE4M3 scale to max finite 0x7E, never 0x7F NaN.
    {
        constexpr std::int32_t kTok = 32;
        std::vector<float> host_x(static_cast<std::size_t>(kTok) * kK);
        fill_uniform(host_x, 0x9999U, -12.0F, 12.0F);
        host_x[0 * kK + 0 * 16 + 3]  = 4000.0F;
        host_x[1 * kK + 1 * 16 + 15] = -65000.0F;
        round_to_bf16(host_x);
        const std::size_t ws_bytes =
            ops::detail::w4fp4_cutlass_workspace_bytes(128, kK, kTok, false);
        DeviceBuffer ws(ws_bytes);
        cuda_check(cudaMemset(ws.p, 0xA5, ws_bytes), "cudaMemset sentinel");
        DeviceBuffer d_x = to_device_bf16(host_x);
        Tensor x(d_x.p, DType::BF16, {kK, kTok});
        const auto acts = ops::detail::w4fp4_act_quant_atom(x, ws.p, nullptr);
        cuda_synchronize();

        const std::size_t sf_bytes = ops::detail::w4fp4_sf_atom_bytes(kTok, kK);
        const auto sf_atom         = from_device<std::uint8_t>(acts.sf_atom, sf_bytes);
        const std::int32_t padded_m = 128;
        for (std::int32_t m = 0; m < padded_m; ++m) {
            for (std::int32_t kg = 0; kg < kKg; ++kg) {
                const std::uint8_t b = sf_atom[w4fp4_sf_atom_offset(m, kg, kKg)];
                if (m >= kTok && b != 0u) {
                    std::cerr << "w4fp4_act_quant_atom extreme tail nonzero m=" << m << '\n';
                    ++failures;
                    m = padded_m;
                    break;
                }
                if (m < kTok && b == 0x7Fu) {
                    std::cerr << "w4fp4_act_quant_atom emitted 0x7F NaN at m=" << m
                              << " kg=" << kg << '\n';
                    ++failures;
                }
            }
        }
        if (sf_atom[w4fp4_sf_atom_offset(0, 0, kKg)] != 0x7Eu ||
            sf_atom[w4fp4_sf_atom_offset(1, 1, kKg)] != 0x7Eu) {
            std::cerr << "w4fp4_act_quant_atom gmax>2688 did not clamp to 0x7E: got "
                      << int(sf_atom[w4fp4_sf_atom_offset(0, 0, kKg)]) << " and "
                      << int(sf_atom[w4fp4_sf_atom_offset(1, 1, kKg)]) << '\n';
            ++failures;
        }
    }
    return failures;
}

int main() {
    if (cuda_unavailable()) { return 77; }
    // Two nonzero activations remove reduction-order ambiguity. Their weights
    // use FP16 scales outside the BF16 grid, and their difference exposes both
    // early scale rounding and missing per-weight rounding before the GEMM.
    std::vector<std::unique_ptr<DeviceBuffer>> weights;
    int failures = verify_batch_invariance() + verify_gdn_batch_invariance() +
                   verify_w4fp4_u4_decode_precision() + verify_w4fp4_act_quant_edge_cases();
    ops::detail::marlin_set_fixed_m(64);
    for (const auto [n, k, padding] : {std::array{1024, 2560, 0}, std::array{768, 1152, 0},
                                      std::array{2048, 16384, 0}, std::array{5120, 10240, 0},
                                      std::array{2560, 5120, 0}, std::array{2560, 6144, 0},
                                      std::array{13312, 2560, 0}, std::array{16384, 2560, 0},
                                      std::array{1024, 2560, 256}, std::array{12288, 2048, 0},
                                      std::array{2048, 6144, 0}, std::array{6144, 2048, 0}}) {
        const int padded_k = k + padding;
        auto packed = quantized_weight::make_patterned_weight(QType::W8G32_F16S, n, padded_k, 91);
        const int groups = padded_k / 32;
        std::fill_n(packed.payload.begin(), packed.code_plane_bytes, 0);
        std::vector<std::uint16_t> reference(n);
        std::vector<std::uint16_t> residual_reference(n);
        for (int row = 0; row < n; ++row) {
            const auto scale0 = std::uint16_t(0x2c41 + row % 31);
            const auto scale1 = std::uint16_t(0x2c83 + row % 29);
            const auto code0 = std::int8_t(91 + row % 31);
            const auto code1 = std::int8_t(73 + row % 37);
            packed.payload[std::size_t(row) * padded_k] = std::uint8_t(code0);
            packed.payload[std::size_t(row) * padded_k + k - 32] = std::uint8_t(code1);
            quantized_weight::detail::store_u16_le(packed.payload,
                packed.scale_plane_offset + std::size_t(row) * groups * 2, scale0);
            quantized_weight::detail::store_u16_le(packed.payload,
                packed.scale_plane_offset + (std::size_t(row) * groups + k / 32 - 1) * 2, scale1);
            const float w0 = bf16_to_f32(f32_to_bf16(float(code0) * quantized_weight::detail::f16_to_f32(scale0)));
            const float w1 = bf16_to_f32(f32_to_bf16(float(code1) * quantized_weight::detail::f16_to_f32(scale1)));
            reference[row] = f32_to_bf16(w0 - w1);
            residual_reference[row] = f32_to_bf16(w0 - w1 + 0.25F);
        }
        // The derived-plane registry keys weights by address; retain allocations
        // until every case has finished so a different matrix cannot reuse one.
        weights.push_back(std::make_unique<DeviceBuffer>(packed.payload.size()));
        auto& dw = *weights.back();
        dw.copy_from_host(packed.payload.data(), dw.bytes);
        Weight weight = packed.device_weight(dw.p);
        weight.k = weight.shape[1] = k;
        constexpr int max_t = 129;
        std::vector<std::uint16_t> input(std::size_t(k) * max_t, 0);
        for (int col = 0; col < max_t; ++col) {
            input[std::size_t(col) * k] = f32_to_bf16(1.0F);
            input[std::size_t(col) * k + k - 32] = f32_to_bf16(-1.0F);
        }
        DeviceBuffer dx(input.size() * 2), dy(std::size_t(n) * max_t * 2);
        dx.copy_from_host(input.data(), dx.bytes);
        for (bool marlin : {false, true}) {
            ops::detail::marlin_plane_set_enabled(marlin);
            for (const int t : {1, 4, 8, 16, 17, 32, 33, 38, 49, 64, 128, 129}) {
                Tensor x(dx.p, DType::BF16, {k, t}), y(dy.p, DType::BF16, {n, t});
                ops::linear(x, weight, y, nullptr);
                cuda_synchronize();
                const auto actual = from_device<std::uint16_t>(y.data, y.numel());
                std::size_t mismatches = 0;
                for (std::size_t i = 0; i < actual.size(); ++i) {
                    mismatches += actual[i] != reference[i % n];
                }
                if (n == 12288 || (n == 16384 && k == 2560)) {
                    const int qkv_rows = n == 16384 ? 10240 : 8192;
                    const int z_rows = n - qkv_rows;
                    Tensor qkv(dy.p, DType::BF16, {qkv_rows, t});
                    Tensor z(static_cast<std::uint16_t*>(dy.p) + qkv_rows * t, DType::BF16, {z_rows, t});
                    ops::gdn_input_proj(x, weight, qkv, z, nullptr);
                    cuda_synchronize();
                    const auto projected = from_device<std::uint16_t>(dy.p, std::size_t(n) * t);
                    for (int col = 0; col < t; ++col) {
                        for (int row = 0; row < qkv_rows; ++row) {
                            mismatches += projected[col * qkv_rows + row] != reference[row];
                        }
                        for (int row = 0; row < z_rows; ++row) {
                            mismatches += projected[qkv_rows * t + col * z_rows + row] !=
                                          reference[qkv_rows + row];
                        }
                    }
                }
                if ((n == 2048 || n == 2560) && k == 6144) {
                    std::vector<std::uint16_t> residual(std::size_t(n) * t, f32_to_bf16(0.25F));
                    dy.copy_from_host(residual.data(), residual.size() * 2);
                    const std::size_t add_ws_bytes =
                        ops::linear_add_workspace_capacity_bytes(weight.qtype, n, k, t, t);
                    WorkspaceArena workspace(std::max<std::size_t>(add_ws_bytes, 256));
                    ops::linear_add(x, weight, y, workspace, nullptr);
                    cuda_synchronize();
                    const auto updated = from_device<std::uint16_t>(y.data, y.numel());
                    for (std::size_t i = 0; i < updated.size(); ++i) {
                        mismatches += updated[i] != residual_reference[i % n];
                    }
                }
                if (n == 6144 && k == 2048) {
                    const Weight key = packed.device_row_view(dw.p, 4096, 1024);
                    const Weight value = packed.device_row_view(dw.p, 5120, 1024);
                    Tensor keys(dy.p, DType::BF16, {1024, t});
                    Tensor values(static_cast<std::uint16_t*>(dy.p) + 1024 * t,
                                  DType::BF16, {1024, t});
                    ops::linear_pair(x, key, value, keys, values, nullptr);
                    cuda_synchronize();
                    const auto projected = from_device<std::uint16_t>(dy.p, std::size_t(2048) * t);
                    for (int col = 0; col < t; ++col) {
                        for (int row = 0; row < 1024; ++row) {
                            mismatches += projected[col * 1024 + row] != reference[4096 + row];
                            mismatches += projected[1024 * t + col * 1024 + row] != reference[5120 + row];
                        }
                    }
                }
                if (mismatches) {
                    std::cerr << "W8 precision " << n << 'x' << k << " T=" << t
                              << " padding=" << padding << " Marlin=" << marlin << ": " << mismatches << " mismatches\n";
                    ++failures;
                }
            }
        }
    }
    if (!failures) { std::cout << "W8 weights agree across scalar, tensor-core and Marlin batches\n"; }
    return failures ? 1 : 0;
}
