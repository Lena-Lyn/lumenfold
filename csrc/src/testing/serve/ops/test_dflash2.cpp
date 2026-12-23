#include "api/ops/dflash2.h"
#include "api/ops/rmsnorm.h"
#include "core/device.h"
#include "ops/launcher/dflash2.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

using namespace sinfer;
using namespace sinfer::test;

namespace {

std::vector<float> bf16_values(std::size_t count, std::uint32_t seed, float lo, float hi) {
    std::vector<float> values(count);
    fill_uniform(values, seed, lo, hi);
    round_to_bf16(values);
    return values;
}

// One BF16 rounding of an fp32 result: the kernel may contract its products into FMAs, so the
// two sides can round the fp32 value differently by an ulp before that.
int verify_bf16(const std::string& label, const std::vector<double>& got, const std::vector<double>& expected) {
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double limit = std::ldexp(std::abs(expected[i]), -7) + 1e-6;
        if (!(std::abs(got[i] - expected[i]) <= limit)) {
            std::cerr << label << ": mismatch at " << i << " got " << got[i] << " expected " << expected[i] << '\n';
            return 1;
        }
    }
    return 0;
}

int run_conv(int stage, bool residual) {
    constexpr int hidden = 128, groups = 8, width = 8, batch = 3, columns = width * batch;
    const auto input   = bf16_values(static_cast<std::size_t>(hidden) * columns, 11 + stage, -2.f, 2.f);
    const auto dynamic = bf16_values(static_cast<std::size_t>(4 * groups) * columns, 23 + stage, -.5f, .5f);
    const auto base    = bf16_values(static_cast<std::size_t>(4) * hidden, 31, -1.f, 1.f);
    const auto stream  = bf16_values(static_cast<std::size_t>(hidden) * columns, 47, -3.f, 3.f);

    std::vector<double> expected(static_cast<std::size_t>(hidden) * columns);
    for (int column = 0; column < columns; ++column) {
        const int row = column % width;
        for (int c = 0; c < hidden; ++c) {
            const int g = c / (hidden / groups);
            const float w0 = base[(stage * 2) * hidden + c] + dynamic[column * 4 * groups + (stage * 2) * groups + g];
            const float w1 = base[(stage * 2 + 1) * hidden + c] + dynamic[column * 4 * groups + (stage * 2 + 1) * groups + g];
            float value = input[column * hidden + c] * w0;
            if (row > 0) value += input[(column - 1) * hidden + c] * w1;
            if (residual) value += stream[column * hidden + c];
            expected[static_cast<std::size_t>(column) * hidden + c] = bf16_to_f32(f32_to_bf16(value));
        }
    }

    DeviceBuffer input_d = to_device_bf16(input), dynamic_d = to_device_bf16(dynamic), base_d = to_device_bf16(base);
    DeviceBuffer out_d   = to_device_bf16(stream);
    Tensor input_t(input_d.p, DType::BF16, {hidden, columns});
    Tensor dynamic_t(dynamic_d.p, DType::BF16, {4 * groups, columns});
    Tensor base_t(base_d.p, DType::BF16, {hidden, 2, 2});
    Tensor out_t(out_d.p, DType::BF16, {hidden, columns});
    // With a residual the stage adds into the stream in place, as the draft forward runs it.
    ops::dflash_conv(input_t, dynamic_t, base_t, stage, width, residual ? &out_t : nullptr, out_t, nullptr);
    cuda_synchronize();
    return verify_bf16("dflash_conv stage=" + std::to_string(stage) + (residual ? " residual" : ""),
                       from_device_bf16(out_d, expected.size()), expected);
}

int run_conv_rmsnorm(int stage) {
    // Exercise hidden=2048 with ch_per_group=128 (groups=16 != ch_per_group) to verify group indexing.
    constexpr int hidden = 2048, groups = 16, width = 8, batch = 2, columns = width * batch;
    constexpr float eps = 1e-6f;
    const auto input   = bf16_values(static_cast<std::size_t>(hidden) * columns, 111 + stage, -1.5f, 1.5f);
    const auto dynamic = bf16_values(static_cast<std::size_t>(4 * groups) * columns, 123 + stage, -.5f, .5f);
    const auto base    = bf16_values(static_cast<std::size_t>(4) * hidden, 131, -1.f, 1.f);
    const auto stream  = bf16_values(static_cast<std::size_t>(hidden) * columns, 147, -2.f, 2.f);
    const auto norm_w  = bf16_values(static_cast<std::size_t>(hidden), 159, 0.5f, 1.5f);

    DeviceBuffer input_d = to_device_bf16(input), dynamic_d = to_device_bf16(dynamic), base_d = to_device_bf16(base);
    DeviceBuffer norm_w_d = to_device_bf16(norm_w);
    DeviceBuffer ref_res_d = to_device_bf16(stream), fused_res_d = to_device_bf16(stream);
    DeviceBuffer ref_norm_d(static_cast<std::size_t>(hidden) * columns * sizeof(std::uint16_t));
    DeviceBuffer fused_norm_d(static_cast<std::size_t>(hidden) * columns * sizeof(std::uint16_t));

    Tensor input_t(input_d.p, DType::BF16, {hidden, columns});
    Tensor dynamic_t(dynamic_d.p, DType::BF16, {4 * groups, columns});
    Tensor base_t(base_d.p, DType::BF16, {hidden, 2, 2});
    Tensor norm_w_t(norm_w_d.p, DType::BF16, {hidden});
    Tensor ref_res_t(ref_res_d.p, DType::BF16, {hidden, columns});
    Tensor ref_norm_t(ref_norm_d.p, DType::BF16, {hidden, columns});
    Tensor fused_res_t(fused_res_d.p, DType::BF16, {hidden, columns});
    Tensor fused_norm_t(fused_norm_d.p, DType::BF16, {hidden, columns});

    ops::dflash_conv(input_t, dynamic_t, base_t, stage, width, &ref_res_t, ref_res_t, nullptr);
    ops::rmsnorm(ref_res_t, norm_w_t, eps, false, ref_norm_t, nullptr);
    ops::detail::dflash_conv_rmsnorm_launch(input_t, dynamic_t, base_t, norm_w_t, eps, stage, width,
                                            fused_res_t, fused_norm_t, groups, nullptr);
    cuda_synchronize();

    const std::size_t elems = static_cast<std::size_t>(hidden) * columns;
    int failures = verify_bf16("dflash_conv_rmsnorm residual stage=" + std::to_string(stage),
                               from_device_bf16(fused_res_d, elems),
                               from_device_bf16(ref_res_d, elems));
    failures += verify_bf16("dflash_conv_rmsnorm norm_out stage=" + std::to_string(stage),
                            from_device_bf16(fused_norm_d, elems),
                            from_device_bf16(ref_norm_d, elems));
    return failures;
}

int run_top_k(int rows, int domain, int k, std::uint32_t seed) {
    constexpr int columns = 5;
    // A narrow range on the BF16 grid gives plenty of exact ties for the id order to settle.
    auto logits = bf16_values(static_cast<std::size_t>(rows) * columns, seed, -4.f, 4.f);
    for (int column = 0; column < columns; ++column) {
        logits[static_cast<std::size_t>(column) * rows + (7 * column + 3) % domain] = std::numeric_limits<float>::quiet_NaN();
    }
    std::vector<int> expected_ids;
    std::vector<float> expected_values;
    for (int column = 0; column < columns; ++column) {
        std::vector<int> order(static_cast<std::size_t>(domain));
        std::iota(order.begin(), order.end(), 0);
        const auto value = [&](int row) {
            const float v = logits[static_cast<std::size_t>(column) * rows + row];
            return std::isnan(v) ? -std::numeric_limits<float>::infinity() : v;
        };
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return value(a) > value(b); });
        for (int i = 0; i < k; ++i) {
            const bool real = i < domain;
            expected_ids.push_back(real ? order[static_cast<std::size_t>(i)] : 0);
            expected_values.push_back(real ? value(order[static_cast<std::size_t>(i)])
                                           : -std::numeric_limits<float>::infinity());
        }
    }
    DeviceBuffer logits_d = to_device_bf16(logits);
    GuardedDeviceBuffer ids(static_cast<std::size_t>(k) * columns * sizeof(std::int32_t));
    GuardedDeviceBuffer values(static_cast<std::size_t>(k) * columns * sizeof(float));
    Tensor logits_t(logits_d.p, DType::BF16, {rows, columns});
    Tensor ids_t(ids.data(), DType::I32, {k, columns});
    Tensor values_t(values.data(), DType::FP32, {k, columns});
    ops::dflash_select_top_k(logits_t, domain, ids_t, values_t, nullptr);
    cuda_synchronize();
    const std::string label = "dflash_select_top_k R=" + std::to_string(rows) + " domain=" +
                              std::to_string(domain) + " K=" + std::to_string(k);
    int failures = verify_exact((label + " ids").c_str(),
                                from_device<std::int32_t>(ids.data(), expected_ids.size()), expected_ids);
    failures += verify_exact((label + " values").c_str(),
                             from_device<float>(values.data(), expected_values.size()), expected_values);
    failures += ids.verify_guards((label + " ids guards").c_str());
    failures += values.verify_guards((label + " values guards").c_str());
    return failures;
}

int run_walk(int k, int dims) {
    constexpr int vocab = 300, positions = 4, batch = 3, columns = positions * batch;
    const auto predecessor = bf16_values(static_cast<std::size_t>(vocab) * dims, 5, -1.f, 1.f);
    const auto successor   = bf16_values(static_cast<std::size_t>(vocab) * dims, 6, -1.f, 1.f);
    const auto hidden      = bf16_values(static_cast<std::size_t>(dims) * columns, 7, -1.f, 1.f);
    std::vector<float> values(static_cast<std::size_t>(k) * columns);
    fill_uniform(values, 8, -1.f, 1.f);
    std::vector<int> ids(static_cast<std::size_t>(k) * columns);
    for (std::size_t i = 0; i < ids.size(); ++i) ids[i] = static_cast<int>((i * 37 + 11) % vocab);
    const std::vector<int> anchors{3, 150, 299};

    std::vector<int> expected(static_cast<std::size_t>(columns));
    std::vector<float> expected_conf(static_cast<std::size_t>(columns));
    for (int b = 0; b < batch; ++b) {
        int previous = anchors[static_cast<std::size_t>(b)];
        for (int p = 0; p < positions; ++p) {
            const int column = b * positions + p;
            int best = 0;
            double best_score = -std::numeric_limits<double>::infinity();
            std::vector<double> col_scores(static_cast<std::size_t>(k));
            for (int j = 0; j < k; ++j) {
                const int candidate = ids[static_cast<std::size_t>(column) * k + j];
                double edge = 0.0;
                for (int d = 0; d < dims; ++d) {
                    edge += double(predecessor[static_cast<std::size_t>(previous) * dims + d]) *
                            hidden[static_cast<std::size_t>(column) * dims + d] *
                            successor[static_cast<std::size_t>(candidate) * dims + d];
                }
                const double score = values[static_cast<std::size_t>(column) * k + j] + edge;
                col_scores[static_cast<std::size_t>(j)] = score;
                if (score > best_score) {
                    best_score = score;
                    best = j;
                }
            }
            double z = 0.0;
            for (double s : col_scores) { z += std::exp(s - best_score); }
            expected_conf[static_cast<std::size_t>(column)] = static_cast<float>(1.0 / z);
            previous = ids[static_cast<std::size_t>(column) * k + best];
            expected[static_cast<std::size_t>(column)] = previous;
        }
    }
    DeviceBuffer anchors_d = to_device(anchors), ids_d = to_device(ids), values_d = to_device(values);
    DeviceBuffer hidden_d = to_device_bf16(hidden), predecessor_d = to_device_bf16(predecessor);
    DeviceBuffer successor_d = to_device_bf16(successor);
    GuardedDeviceBuffer drafts(static_cast<std::size_t>(columns) * sizeof(std::int32_t));
    GuardedDeviceBuffer conf(static_cast<std::size_t>(columns) * sizeof(float));
    Tensor anchors_t(anchors_d.p, DType::I32, {batch});
    Tensor ids_t(ids_d.p, DType::I32, {k, columns});
    Tensor values_t(values_d.p, DType::FP32, {k, columns});
    Tensor hidden_t(hidden_d.p, DType::BF16, {dims, columns});
    Tensor predecessor_t(predecessor_d.p, DType::BF16, {dims, vocab});
    Tensor successor_t(successor_d.p, DType::BF16, {dims, vocab});
    Tensor drafts_t(drafts.data(), DType::I32, {columns});
    Tensor conf_t(conf.data(), DType::FP32, {positions, batch});
    ops::dflash_select_walk(anchors_t, ids_t, values_t, hidden_t, predecessor_t, successor_t, positions,
                            drafts_t, nullptr);
    cuda_synchronize();
    const std::string label = "dflash_select_walk K=" + std::to_string(k) + " D=" + std::to_string(dims);
    int failures = verify_exact(label.c_str(), from_device<std::int32_t>(drafts.data(), expected.size()), expected);
    failures += drafts.verify_guards((label + " guards").c_str());

    ops::detail::dflash_select_walk_launch(anchors_t, ids_t, values_t, hidden_t, predecessor_t,
                                           successor_t, positions, drafts_t, nullptr, nullptr,
                                           nullptr, nullptr, nullptr, nullptr, -1.0F, &conf_t);
    cuda_synchronize();
    failures += verify_exact((label + " conf drafts").c_str(),
                             from_device<std::int32_t>(drafts.data(), expected.size()), expected);
    const auto got_conf = from_device<float>(conf.data(), static_cast<std::size_t>(columns));
    for (int col = 0; col < columns; ++col) {
        if (!std::isfinite(got_conf[static_cast<std::size_t>(col)]) ||
            std::abs(got_conf[static_cast<std::size_t>(col)] -
                     expected_conf[static_cast<std::size_t>(col)]) > 5e-4F) {
            std::cerr << label << " conf mismatch col=" << col
                      << " got=" << got_conf[static_cast<std::size_t>(col)]
                      << " expected=" << expected_conf[static_cast<std::size_t>(col)] << '\n';
            ++failures;
        }
    }
    failures += conf.verify_guards((label + " conf guards").c_str());
    return failures;
}

int run_walk_stochastic(int k, int dims) {
    constexpr int vocab = 64, positions = 3, batch = 2, columns = positions * batch;
    std::vector<float> predecessor(static_cast<std::size_t>(vocab) * dims, 0.0F);
    std::vector<float> successor(static_cast<std::size_t>(vocab) * dims, 0.0F);
    std::vector<float> hidden(static_cast<std::size_t>(dims) * columns, 0.0F);
    std::vector<float> values(static_cast<std::size_t>(k) * columns);
    std::vector<int> ids(static_cast<std::size_t>(k) * columns);
    for (int col = 0; col < columns; ++col) {
        for (int j = 0; j < k; ++j) {
            ids[static_cast<std::size_t>(col) * k + j] = (col * 5 + j) % vocab;
            // Logit gap -0.8 at cooled T_draft = 0.6*0.4 = 0.24 yields exp(-3.33)=0.036;
            // old top_p=0.95 pruned candidate 1+ to 0.0, whereas untruncated softmax keeps them > 0.
            values[static_cast<std::size_t>(col) * k + j] = (j == 0) ? 0.0F : (-0.8F - 0.1F * j);
        }
    }
    const std::vector<int> anchors{1, 2};
    const std::vector<int> frontiers{10, 20};
    std::vector<ops::SamplingConfig> configs(batch);
    for (int b = 0; b < batch; ++b) {
        configs[static_cast<std::size_t>(b)].temperature = 0.6F;
        configs[static_cast<std::size_t>(b)].top_k       = 20;
        configs[static_cast<std::size_t>(b)].top_p       = 0.95F;
        configs[static_cast<std::size_t>(b)].min_p       = 0.05F;
        configs[static_cast<std::size_t>(b)].seed        = 42U + static_cast<std::uint32_t>(b);
    }
    DeviceBuffer anchors_d = to_device(anchors), frontiers_d = to_device(frontiers);
    DeviceBuffer ids_d = to_device(ids), values_d = to_device(values);
    DeviceBuffer hidden_d = to_device_bf16(hidden), pred_d = to_device_bf16(predecessor);
    DeviceBuffer succ_d = to_device_bf16(successor);
    DeviceBuffer sampling_d(configs.size() * sizeof(ops::SamplingConfig));
    CUDA_CHECK(cudaMemcpy(sampling_d.p, configs.data(), configs.size() * sizeof(ops::SamplingConfig),
                          cudaMemcpyHostToDevice));
    GuardedDeviceBuffer drafts(static_cast<std::size_t>(columns) * sizeof(std::int32_t));
    GuardedDeviceBuffer dist_ids(static_cast<std::size_t>(k) * columns * sizeof(std::int32_t));
    GuardedDeviceBuffer dist_probs(static_cast<std::size_t>(k) * columns * sizeof(float));
    GuardedDeviceBuffer chosen_prob(static_cast<std::size_t>(columns) * sizeof(float));
    GuardedDeviceBuffer conf(static_cast<std::size_t>(columns) * sizeof(float));

    Tensor anchors_t(anchors_d.p, DType::I32, {batch});
    Tensor frontiers_t(frontiers_d.p, DType::I32, {batch});
    Tensor ids_t(ids_d.p, DType::I32, {k, columns});
    Tensor values_t(values_d.p, DType::FP32, {k, columns});
    Tensor hidden_t(hidden_d.p, DType::BF16, {dims, columns});
    Tensor pred_t(pred_d.p, DType::BF16, {dims, vocab});
    Tensor succ_t(succ_d.p, DType::BF16, {dims, vocab});
    Tensor drafts_t(drafts.data(), DType::I32, {columns});
    Tensor dist_ids_t(dist_ids.data(), DType::I32, {k, positions, batch});
    Tensor dist_probs_t(dist_probs.data(), DType::FP32, {k, positions, batch});
    Tensor chosen_prob_t(chosen_prob.data(), DType::FP32, {positions, batch});
    Tensor conf_t(conf.data(), DType::FP32, {positions, batch});

    ops::dflash_select_walk(anchors_t, ids_t, values_t, hidden_t, pred_t, succ_t, positions,
                            drafts_t, nullptr, &frontiers_t,
                            static_cast<const ops::SamplingConfig*>(sampling_d.p), &dist_ids_t,
                            &dist_probs_t, &chosen_prob_t);
    cuda_synchronize();

    int failures = 0;
    {
        const auto greedy_drafts = from_device<std::int32_t>(drafts.data(), columns);
        const auto greedy_dprobs =
            from_device<float>(dist_probs.data(), static_cast<std::size_t>(k) * columns);
        const auto greedy_cprob = from_device<float>(chosen_prob.data(), columns);
        for (int col = 0; col < columns; ++col) {
            if (greedy_drafts[static_cast<std::size_t>(col)] != ids[static_cast<std::size_t>(col) * k] ||
                greedy_cprob[static_cast<std::size_t>(col)] != 0.0F) {
                std::cerr << "run_walk_stochastic default-greedy mismatch col=" << col << '\n';
                ++failures;
            }
            for (int j = 0; j < k; ++j) {
                if (greedy_dprobs[static_cast<std::size_t>(col) * k + j] != 0.0F) {
                    std::cerr << "run_walk_stochastic expected zero dist_prob col=" << col << '\n';
                    ++failures;
                    break;
                }
            }
        }
    }

    ops::detail::dflash_select_walk_launch(
        anchors_t, ids_t, values_t, hidden_t, pred_t, succ_t, positions, drafts_t, nullptr,
        &frontiers_t, static_cast<const ops::SamplingConfig*>(sampling_d.p), &dist_ids_t,
        &dist_probs_t, &chosen_prob_t, 0.4F, &conf_t);
    cuda_synchronize();

    const auto got_drafts = from_device<std::int32_t>(drafts.data(), columns);
    const auto got_dids   = from_device<std::int32_t>(dist_ids.data(), static_cast<std::size_t>(k) * columns);
    const auto got_dprobs = from_device<float>(dist_probs.data(), static_cast<std::size_t>(k) * columns);
    const auto got_cprob  = from_device<float>(chosen_prob.data(), columns);
    const auto got_conf   = from_device<float>(conf.data(), columns);
    double expected_uncooled_z = 0.0;
    for (int j = 0; j < k; ++j) {
        expected_uncooled_z += std::exp(double(values[static_cast<std::size_t>(j)]));
    }
    const float expected_uncooled_conf = static_cast<float>(1.0 / expected_uncooled_z);
    for (int col = 0; col < columns; ++col) {
        double sum = 0.0;
        int nonzero = 0;
        float match_prob = -1.0F;
        for (int j = 0; j < k; ++j) {
            const float p = got_dprobs[static_cast<std::size_t>(col) * k + j];
            if (!(p >= 0.0F) || !std::isfinite(p)) { ++failures; }
            sum += p;
            if (p > 1e-4F) { ++nonzero; }
            if (got_dids[static_cast<std::size_t>(col) * k + j] == got_drafts[static_cast<std::size_t>(col)]) {
                match_prob = p;
            }
        }
        if (std::abs(sum - 1.0) > 1e-4 || nonzero < 2 ||
            std::abs(match_prob - got_cprob[static_cast<std::size_t>(col)]) > 1e-5F ||
            std::abs(got_conf[static_cast<std::size_t>(col)] - expected_uncooled_conf) > 1e-5F) {
            std::cerr << "run_walk_stochastic col=" << col << " sum=" << sum
                      << " nonzero=" << nonzero << " match=" << match_prob
                      << " chosen=" << got_cprob[static_cast<std::size_t>(col)]
                      << " conf=" << got_conf[static_cast<std::size_t>(col)]
                      << " expected_conf=" << expected_uncooled_conf << '\n';
            ++failures;
        }
    }
    failures += drafts.verify_guards("walk_stochastic drafts");
    failures += dist_ids.verify_guards("walk_stochastic dist_ids");
    failures += dist_probs.verify_guards("walk_stochastic dist_probs");
    failures += chosen_prob.verify_guards("walk_stochastic chosen_prob");
    failures += conf.verify_guards("walk_stochastic conf");
    return failures;
}

int run_fused_topk(int vocab, int n_base, int hidden_dim, int columns, int k, bool use_row_ids,
                   std::uint32_t seed) {
    auto w_src = bf16_values(static_cast<std::size_t>(vocab) * hidden_dim, seed, -0.5F, 0.5F);
    std::vector<std::int32_t> base_ids;
    std::vector<std::int32_t> prompt_extra{vocab - 1, vocab - 2, vocab - 5, vocab - 11};
    std::vector<std::int32_t> step1_extra{vocab - 3};
    std::vector<std::int32_t> step2_extra{vocab - 4};
    if (use_row_ids) {
        base_ids.resize(static_cast<std::size_t>(n_base));
        for (int i = 0; i < n_base; ++i) { base_ids[static_cast<std::size_t>(i)] = (i * 7 + 3) % vocab; }
        // Bias prompt/step context tokens AND base rows so shortlist upload + top-K ranking are both strictly verified.
        w_src[static_cast<std::size_t>(vocab - 1) * hidden_dim] += 2.0F * static_cast<float>(k + 12);
        w_src[static_cast<std::size_t>(vocab - 3) * hidden_dim] += 2.0F * static_cast<float>(k + 11);
        w_src[static_cast<std::size_t>(vocab - 4) * hidden_dim] += 2.0F * static_cast<float>(k + 10);
        for (int i = 0; i < k + 6 && i < n_base; ++i) {
            w_src[static_cast<std::size_t>(base_ids[static_cast<std::size_t>(i)]) * hidden_dim] +=
                2.0F * static_cast<float>(k + 9 - i);
        }
    } else {
        for (int r = 0; r < k + 8 && r < vocab; ++r) {
            w_src[static_cast<std::size_t>(r) * hidden_dim] += 2.0F * static_cast<float>(k + 8 - r);
        }
    }
    auto packed = quantized_weight::pack_w8g32_row_split(w_src, vocab, hidden_dim);
    auto w_ref  = packed.dequant;
    round_to_bf16(w_ref);
    const auto hidden = bf16_values(static_cast<std::size_t>(hidden_dim) * columns, seed + 1U, -0.5F, 0.5F);
    std::vector<float> hidden_unit = hidden;
    for (int c = 0; c < columns; ++c) { hidden_unit[static_cast<std::size_t>(c) * hidden_dim] = 1.0F; }
    round_to_bf16(hidden_unit);

    DeviceBuffer w_dev(packed.payload.size());
    CUDA_CHECK(cudaMemcpy(w_dev.p, packed.payload.data(), packed.payload.size(), cudaMemcpyHostToDevice));
    Weight head = packed.device_weight(w_dev.p);
    struct ShortlistGuard {
        const Weight& head;
        ~ShortlistGuard() { ops::detail::dflash_shortlist_release(head); }
    } shortlist_guard{head};

    DeviceBuffer base_ids_d;
    const Tensor* base_tensor_ptr = nullptr;
    Tensor base_ids_t{};
    std::vector<std::int32_t> active_rows;
    if (use_row_ids) {
        base_ids_d = to_device(base_ids);
        base_ids_t = Tensor(base_ids_d.p, DType::I32, {n_base});
        base_tensor_ptr = &base_ids_t;
        active_rows = base_ids;
        if (!ops::detail::dflash_shortlist_prepare(head, base_tensor_ptr, vocab, columns, k)) {
            std::cerr << "run_fused_topk: dflash_shortlist_prepare failed\n";
            return 1;
        }
        ops::detail::dflash_shortlist_note_tokens(head, prompt_extra.data(), prompt_extra.size(), true);
        ops::detail::dflash_shortlist_sync_and_upload(head, step1_extra.data(), 1, nullptr);
        ops::detail::dflash_shortlist_sync_and_upload(head, step2_extra.data(), 1, nullptr);
        ops::detail::dflash_shortlist_sync_and_upload(head, nullptr, 0, nullptr);
        cuda_synchronize();
        active_rows.insert(active_rows.end(), prompt_extra.begin(), prompt_extra.end());
        active_rows.insert(active_rows.end(), step1_extra.begin(), step1_extra.end());
        active_rows.insert(active_rows.end(), step2_extra.begin(), step2_extra.end());
    } else {
        if (!ops::detail::dflash_shortlist_prepare(head, nullptr, vocab, columns, k)) {
            std::cerr << "run_fused_topk: dflash_shortlist_prepare (full) failed\n";
            return 1;
        }
        active_rows.resize(static_cast<std::size_t>(vocab));
        std::iota(active_rows.begin(), active_rows.end(), 0);
    }
    const Tensor* row_ids_view = nullptr;
    const Tensor* scratch_view = nullptr;
    std::int32_t scored_domain = 0;
    if (!ops::detail::dflash_shortlist_views(head, base_tensor_ptr, row_ids_view, scratch_view, scored_domain)) {
        std::cerr << "run_fused_topk: dflash_shortlist_views failed\n";
        return 1;
    }

    DeviceBuffer hidden_d = to_device_bf16(hidden_unit);
    GuardedDeviceBuffer ids(static_cast<std::size_t>(k) * columns * sizeof(std::int32_t));
    GuardedDeviceBuffer values(static_cast<std::size_t>(k) * columns * sizeof(float));
    Tensor hidden_t(hidden_d.p, DType::BF16, {hidden_dim, columns});
    Tensor ids_t(ids.data(), DType::I32, {k, columns});
    Tensor values_t(values.data(), DType::FP32, {k, columns});
    ops::dflash_select_top_k_fused(hidden_t, head, row_ids_view, scored_domain, ids_t, values_t,
                                   *scratch_view, nullptr);
    cuda_synchronize();

    std::vector<std::int32_t> expected_ids;
    std::vector<float> expected_vals;
    for (int col = 0; col < columns; ++col) {
        std::vector<std::pair<float, int>> scored;
        scored.reserve(active_rows.size());
        for (int row : active_rows) {
            double acc = 0.0;
            for (int d = 0; d < hidden_dim; ++d) {
                acc += static_cast<double>(w_ref[static_cast<std::size_t>(row) * hidden_dim + d]) *
                       static_cast<double>(hidden_unit[static_cast<std::size_t>(col) * hidden_dim + d]);
            }
            scored.emplace_back(static_cast<float>(acc), row);
        }
        std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
            return a.first > b.first || (a.first == b.first && a.second < b.second);
        });
        for (int i = 0; i < k; ++i) {
            expected_ids.push_back(scored[static_cast<std::size_t>(i)].second);
            expected_vals.push_back(scored[static_cast<std::size_t>(i)].first);
        }
    }
    const auto got_ids  = from_device<std::int32_t>(ids.data(), expected_ids.size());
    const auto got_vals = from_device<float>(values.data(), expected_vals.size());
    const std::string label = "fused_topk V=" + std::to_string(vocab) + " H=" +
                              std::to_string(hidden_dim) + " C=" + std::to_string(columns) +
                              " row_ids=" + std::to_string(use_row_ids ? 1 : 0);
    int failures = verify_exact((label + " ids").c_str(), got_ids, expected_ids);
    for (std::size_t i = 0; i < got_vals.size(); ++i) {
        if (!(std::abs(got_vals[i] - expected_vals[i]) <= 8e-2F)) {
            std::cerr << label << " value mismatch at " << i << " got " << got_vals[i]
                      << " expected " << expected_vals[i] << '\n';
            ++failures;
            break;
        }
    }
    failures += ids.verify_guards((label + " ids guards").c_str());
    failures += values.verify_guards((label + " values guards").c_str());
    return failures;
}

int run_shortlist_gpu_decode(std::uint32_t seed) {
    constexpr int vocab      = 1400;
    constexpr int n_base     = 128;
    constexpr int hidden_dim = 1024;
    constexpr int columns    = 7;
    constexpr int k          = 16;
    constexpr int batch      = 2;
    constexpr int width      = 8;

    auto w_src = bf16_values(static_cast<std::size_t>(vocab) * hidden_dim, seed, -0.5F, 0.5F);
    std::vector<std::int32_t> base_ids(n_base);
    for (int i = 0; i < n_base; ++i) { base_ids[static_cast<std::size_t>(i)] = (i * 7 + 3) % vocab; }

    std::vector<std::int32_t> prompt_extra{vocab - 1};
    std::vector<std::int32_t> anchors_h{vocab - 6, base_ids[0]};
    // Row 0 has count 2 (vocab - 7, vocab - 6 [dup]); Row 1 has count 2 (base_ids[1], vocab - 8);
    // vocab - 9 sits beyond licensed_counts and must NOT be inserted into row_ids.
    std::vector<std::int32_t> licensed_h(static_cast<std::size_t>(width) * batch, vocab - 9);
    licensed_h[0]         = vocab - 7;
    licensed_h[1]         = vocab - 6;
    licensed_h[width + 0] = base_ids[1];
    licensed_h[width + 1] = vocab - 8;
    std::vector<std::int32_t> counts_h{2, 2};

    w_src[static_cast<std::size_t>(vocab - 1) * hidden_dim] += 2.0F * static_cast<float>(k + 12);
    w_src[static_cast<std::size_t>(vocab - 6) * hidden_dim] += 2.0F * static_cast<float>(k + 11);
    w_src[static_cast<std::size_t>(vocab - 7) * hidden_dim] += 2.0F * static_cast<float>(k + 10);
    w_src[static_cast<std::size_t>(vocab - 8) * hidden_dim] += 2.0F * static_cast<float>(k + 9);
    w_src[static_cast<std::size_t>(vocab - 9) * hidden_dim] += 2.0F * static_cast<float>(k + 20);
    for (int i = 0; i < k + 4; ++i) {
        w_src[static_cast<std::size_t>(base_ids[static_cast<std::size_t>(i)]) * hidden_dim] +=
            2.0F * static_cast<float>(k + 8 - i);
    }

    auto packed = quantized_weight::pack_w8g32_row_split(w_src, vocab, hidden_dim);
    auto w_ref  = packed.dequant;
    round_to_bf16(w_ref);
    std::vector<float> hidden_unit(static_cast<std::size_t>(hidden_dim) * columns, 0.0F);
    for (int c = 0; c < columns; ++c) { hidden_unit[static_cast<std::size_t>(c) * hidden_dim] = 1.0F; }
    round_to_bf16(hidden_unit);

    DeviceBuffer w_dev(packed.payload.size());
    CUDA_CHECK(cudaMemcpy(w_dev.p, packed.payload.data(), packed.payload.size(), cudaMemcpyHostToDevice));
    Weight head = packed.device_weight(w_dev.p);
    struct ShortlistGuard {
        const Weight& head;
        ~ShortlistGuard() { ops::detail::dflash_shortlist_release(head); }
    } shortlist_guard{head};

    DeviceBuffer base_ids_d = to_device(base_ids);
    Tensor base_ids_t(base_ids_d.p, DType::I32, {n_base});
    if (!ops::detail::dflash_shortlist_prepare(head, &base_ids_t, vocab, columns, k)) {
        std::cerr << "run_shortlist_gpu_decode: dflash_shortlist_prepare failed\n";
        return 1;
    }
    ops::detail::dflash_shortlist_note_tokens(head, prompt_extra.data(), prompt_extra.size(), true);
    ops::detail::dflash_shortlist_sync_and_upload(head, nullptr, 0, nullptr);

    DeviceBuffer anchors_d  = to_device(anchors_h);
    DeviceBuffer licensed_d = to_device(licensed_h);
    DeviceBuffer counts_d   = to_device(counts_h);
    Tensor anchors_t(anchors_d.p, DType::I32, {batch});
    Tensor licensed_t(licensed_d.p, DType::I32, {width, batch});
    Tensor counts_t(counts_d.p, DType::I32, {batch});
    ops::detail::dflash_shortlist_record_decode(head, &base_ids_t, anchors_t, nullptr, nullptr);
    ops::detail::dflash_shortlist_record_decode(head, &base_ids_t, licensed_t, &counts_t, nullptr);
    ops::detail::dflash_shortlist_sync_and_upload(head, nullptr, 0, nullptr);

    const Tensor* row_ids_view = nullptr;
    const Tensor* scratch_view = nullptr;
    std::int32_t scored_domain = 0;
    if (!ops::detail::dflash_shortlist_views(head, &base_ids_t, row_ids_view, scratch_view, scored_domain)) {
        std::cerr << "run_shortlist_gpu_decode: dflash_shortlist_views failed\n";
        return 1;
    }

    DeviceBuffer hidden_d = to_device_bf16(hidden_unit);
    GuardedDeviceBuffer ids(static_cast<std::size_t>(k) * columns * sizeof(std::int32_t));
    GuardedDeviceBuffer values(static_cast<std::size_t>(k) * columns * sizeof(float));
    Tensor hidden_t(hidden_d.p, DType::BF16, {hidden_dim, columns});
    Tensor ids_t(ids.data(), DType::I32, {k, columns});
    Tensor values_t(values.data(), DType::FP32, {k, columns});
    ops::dflash_select_top_k_fused(hidden_t, head, row_ids_view, scored_domain, ids_t, values_t,
                                   *scratch_view, nullptr);
    cuda_synchronize();

    std::vector<std::int32_t> active_rows = base_ids;
    active_rows.push_back(vocab - 1);
    active_rows.push_back(vocab - 6);
    active_rows.push_back(vocab - 7);
    active_rows.push_back(vocab - 8);
    std::vector<std::int32_t> expected_ids;
    for (int col = 0; col < columns; ++col) {
        std::vector<std::pair<float, int>> scored;
        for (int row : active_rows) {
            double acc = 0.0;
            for (int d = 0; d < hidden_dim; ++d) {
                acc += static_cast<double>(w_ref[static_cast<std::size_t>(row) * hidden_dim + d]) *
                       static_cast<double>(hidden_unit[static_cast<std::size_t>(col) * hidden_dim + d]);
            }
            scored.emplace_back(static_cast<float>(acc), row);
        }
        std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
            return a.first > b.first || (a.first == b.first && a.second < b.second);
        });
        for (int i = 0; i < k; ++i) {
            expected_ids.push_back(scored[static_cast<std::size_t>(i)].second);
        }
    }
    const auto got_ids = from_device<std::int32_t>(ids.data(), expected_ids.size());
    int failures = verify_exact("shortlist_gpu_decode ids", got_ids, expected_ids);
    failures += ids.verify_guards("shortlist_gpu_decode ids guards");
    failures += values.verify_guards("shortlist_gpu_decode values guards");

    // Verify note_tokens + sync_and_upload updates a second shortlist entry sharing the same head.
    DeviceBuffer base_ids_2_d = to_device(base_ids);
    Tensor base_ids_2_t(base_ids_2_d.p, DType::I32, {n_base});
    if (!ops::detail::dflash_shortlist_prepare(head, &base_ids_2_t, vocab, columns, k)) {
        std::cerr << "run_shortlist_gpu_decode: second dflash_shortlist_prepare failed\n";
        return failures + 1;
    }
    ops::detail::dflash_shortlist_note_tokens(head, prompt_extra.data(), prompt_extra.size(), true);
    ops::detail::dflash_shortlist_sync_and_upload(head, nullptr, 0, nullptr);
    const Tensor* row_ids_2 = nullptr;
    const Tensor* scratch_2 = nullptr;
    std::int32_t domain_2   = 0;
    if (!ops::detail::dflash_shortlist_views(head, &base_ids_2_t, row_ids_2, scratch_2, domain_2)) {
        std::cerr << "run_shortlist_gpu_decode: second dflash_shortlist_views failed\n";
        return failures + 1;
    }
    ops::dflash_select_top_k_fused(hidden_t, head, row_ids_2, domain_2, ids_t, values_t,
                                   *scratch_2, nullptr);
    cuda_synchronize();
    const auto got_ids_2 = from_device<std::int32_t>(ids.data(), static_cast<std::size_t>(k));
    if (got_ids_2.empty() || got_ids_2[0] != vocab - 1) {
        std::cerr << "run_shortlist_gpu_decode: second entry missing prompt_extra rank 0 (got "
                  << (got_ids_2.empty() ? -1 : got_ids_2[0]) << ")\n";
        ++failures;
    }
    return failures;
}

int run_walk_tree_proposal() {
    constexpr int k       = 32;
    constexpr int positions = 7;
    constexpr int dims    = 64;
    constexpr int vocab   = 128;
    constexpr int max_m   = 16;

    std::vector<float> predecessor(static_cast<std::size_t>(vocab) * dims, 0.0F);
    std::vector<float> successor(static_cast<std::size_t>(vocab) * dims, 0.0F);
    std::vector<float> hidden(static_cast<std::size_t>(dims) * positions, 0.0F);
    std::vector<float> values(static_cast<std::size_t>(k) * positions, -10.0F);
    std::vector<int> ids(static_cast<std::size_t>(k) * positions, 0);

    // Activate feature dim 0 across all positions so bigram codebook steers branch continuations.
    for (int p = 0; p < positions; ++p) {
        hidden[static_cast<std::size_t>(p) * dims + 0] = 1.0F;
        hidden[static_cast<std::size_t>(p) * dims + 1] = 1.0F;
        for (int j = 0; j < k; ++j) {
            const int tok = (p * 13 + j) % vocab;
            ids[static_cast<std::size_t>(p) * k + j] = tok;
            // Flat low-confidence pos 0 so p0 < 0.88 and tree activates cleanly.
            values[static_cast<std::size_t>(p) * k + j] =
                (j == 0) ? 0.4F : ((j == 1) ? 0.1F : ((j == 2) ? -0.2F : ((j == 3) ? -0.5F : -3.0F - 0.1F * j)));
        }
    }
    // At pos 1, make secondary branch root `c1 = ids[0 * k + 1]` (= 1) prefer `ids[1 * k + 5]` (= 18) via strong bigram boost!
    const int c0 = ids[0];
    const int c1 = ids[1];
    const int b1_target = ids[k + 5];
    predecessor[static_cast<std::size_t>(c1) * dims + 1] = 3.0F;
    successor[static_cast<std::size_t>(b1_target) * dims + 1] = 3.0F;
    // Meanwhile along c0, keep `ids[1 * k + 0]` highest via dim 0 baseline scores.
    predecessor[static_cast<std::size_t>(c0) * dims + 0] = 1.0F;

    const std::vector<int> anchors{5};
    const std::vector<int> frontiers{42};
    ops::SamplingConfig cfg_stoch{};
    cfg_stoch.temperature = 1.0F;
    cfg_stoch.top_k       = 20;
    cfg_stoch.top_p       = 0.95F;
    cfg_stoch.seed        = 123U;

    ops::SamplingConfig cfg_greedy{};
    cfg_greedy.temperature = 0.0F;

    DeviceBuffer anchors_d = to_device(anchors), frontiers_d = to_device(frontiers);
    DeviceBuffer ids_d = to_device(ids), values_d = to_device(values);
    DeviceBuffer hidden_d = to_device_bf16(hidden), pred_d = to_device_bf16(predecessor);
    DeviceBuffer succ_d = to_device_bf16(successor);
    DeviceBuffer sampling_stoch_d(sizeof(ops::SamplingConfig));
    DeviceBuffer sampling_greedy_d(sizeof(ops::SamplingConfig));
    CUDA_CHECK(cudaMemcpy(sampling_stoch_d.p, &cfg_stoch, sizeof(cfg_stoch), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(sampling_greedy_d.p, &cfg_greedy, sizeof(cfg_greedy), cudaMemcpyHostToDevice));

    GuardedDeviceBuffer drafts(static_cast<std::size_t>(positions) * sizeof(std::int32_t));
    GuardedDeviceBuffer dist_ids(static_cast<std::size_t>(k) * positions * sizeof(std::int32_t));
    GuardedDeviceBuffer dist_probs(static_cast<std::size_t>(k) * positions * sizeof(float));
    GuardedDeviceBuffer chosen_prob(static_cast<std::size_t>(positions) * sizeof(float));
    GuardedDeviceBuffer conf(static_cast<std::size_t>(positions) * sizeof(float));

    GuardedDeviceBuffer verify_ids(static_cast<std::size_t>(max_m) * sizeof(std::int32_t));
    GuardedDeviceBuffer parents(static_cast<std::size_t>(max_m) * sizeof(std::int8_t));
    GuardedDeviceBuffer depths(static_cast<std::size_t>(max_m) * sizeof(std::int8_t));
    GuardedDeviceBuffer masks(static_cast<std::size_t>(max_m) * sizeof(std::uint32_t));
    GuardedDeviceBuffer tree_active(sizeof(std::int32_t));
    GuardedDeviceBuffer tree_width(sizeof(std::int32_t));
    GuardedDeviceBuffer policy_ext(sizeof(std::int32_t));
    GuardedDeviceBuffer policy_val(sizeof(std::int32_t));
    GuardedDeviceBuffer tree_q_ids(static_cast<std::size_t>(max_m) * k * sizeof(std::int32_t));
    GuardedDeviceBuffer tree_q_probs(static_cast<std::size_t>(max_m) * k * sizeof(float));

    Tensor anchors_t(anchors_d.p, DType::I32, {1});
    Tensor frontiers_t(frontiers_d.p, DType::I32, {1});
    Tensor ids_t(ids_d.p, DType::I32, {k, positions});
    Tensor values_t(values_d.p, DType::FP32, {k, positions});
    Tensor hidden_t(hidden_d.p, DType::BF16, {dims, positions});
    Tensor pred_t(pred_d.p, DType::BF16, {dims, vocab});
    Tensor succ_t(succ_d.p, DType::BF16, {dims, vocab});
    Tensor drafts_t(drafts.data(), DType::I32, {positions});
    Tensor dist_ids_t(dist_ids.data(), DType::I32, {k, positions, 1});
    Tensor dist_probs_t(dist_probs.data(), DType::FP32, {k, positions, 1});
    Tensor chosen_prob_t(chosen_prob.data(), DType::FP32, {positions, 1});
    Tensor conf_t(conf.data(), DType::FP32, {positions, 1});

    ops::detail::DFlashTreeLaunchArgs tree{};
    tree.verify_ids        = static_cast<std::int32_t*>(verify_ids.data());
    tree.parents           = static_cast<std::int8_t*>(parents.data());
    tree.depths            = static_cast<std::int8_t*>(depths.data());
    tree.ancestor_masks    = static_cast<std::uint32_t*>(masks.data());
    tree.active            = static_cast<std::int32_t*>(tree_active.data());
    tree.width_out         = static_cast<std::int32_t*>(tree_width.data());
    tree.policy_extents    = static_cast<std::int32_t*>(policy_ext.data());
    tree.policy_valid_cols = static_cast<std::int32_t*>(policy_val.data());
    tree.q_ids             = static_cast<std::int32_t*>(tree_q_ids.data());
    tree.q_probs           = static_cast<float*>(tree_q_probs.data());
    tree.q_top_k           = k;
    tree.max_nodes         = max_m;
    tree.conf_threshold    = 0.88F;

    int failures = 0;

    // 1. Stochastic low-confidence: must activate 16-node Sequoia DFS tree with bigram-steered branch.
    ops::detail::dflash_select_walk_tree(
        anchors_t, ids_t, values_t, hidden_t, pred_t, succ_t, positions, drafts_t, nullptr,
        &frontiers_t, static_cast<const ops::SamplingConfig*>(sampling_stoch_d.p), &dist_ids_t,
        &dist_probs_t, &chosen_prob_t, 1.0F, &conf_t, tree);
    cuda_synchronize();

    const auto got_active = from_device<std::int32_t>(tree_active.data(), 1);
    const auto got_width  = from_device<std::int32_t>(tree_width.data(), 1);
    const auto got_pext   = from_device<std::int32_t>(policy_ext.data(), 1);
    const auto got_pval   = from_device<std::int32_t>(policy_val.data(), 1);
    const auto got_vids   = from_device<std::int32_t>(verify_ids.data(), max_m);
    const auto got_pars   = from_device<std::int8_t>(parents.data(), max_m);
    const auto got_deps   = from_device<std::int8_t>(depths.data(), max_m);
    const auto got_msks   = from_device<std::uint32_t>(masks.data(), max_m);
    const auto got_qids   = from_device<std::int32_t>(tree_q_ids.data(), max_m * k);
    const auto got_qprobs = from_device<float>(tree_q_probs.data(), max_m * k);

    if (got_active[0] != 1 || got_width[0] != max_m || got_pext[0] != max_m - 1 ||
        got_pval[0] != max_m || got_vids[0] != anchors[0] || got_pars[0] != -1 ||
        got_deps[0] != 0 || got_msks[0] != 1U) {
        std::cerr << "run_walk_tree_proposal invalid root/header: active=" << got_active[0]
                  << " width=" << got_width[0] << '\n';
        ++failures;
    }
    int b1_idx = -1;
    bool found_b1_child = false;
    for (int u = 0; u < got_width[0]; ++u) {
        int child_cnt = 0;
        for (int v = u + 1; v < got_width[0]; ++v) {
            if (got_pars[static_cast<std::size_t>(v)] == u) { ++child_cnt; }
        }
        double qsum = 0.0;
        for (int j = 0; j < k; ++j) {
            qsum += got_qprobs[static_cast<std::size_t>(u) * k + j];
        }
        if (child_cnt > 0 && std::abs(qsum - 1.0) > 1e-4) {
            std::cerr << "run_walk_tree_proposal parent " << u << " qsum=" << qsum << '\n';
            ++failures;
        }
        if (child_cnt == 0 && std::abs(qsum) > 1e-6) {
            std::cerr << "run_walk_tree_proposal leaf " << u << " expected qsum=0 got " << qsum
                      << '\n';
            ++failures;
        }
    }
    for (int i = 1; i < got_width[0]; ++i) {
        const int p = got_pars[static_cast<std::size_t>(i)];
        if (p < 0 || p >= i) {
            std::cerr << "run_walk_tree_proposal invalid parent order at i=" << i << " p=" << p << '\n';
            ++failures;
            break;
        }
        const int exp_d = got_deps[static_cast<std::size_t>(p)] + 1;
        if (got_deps[static_cast<std::size_t>(i)] != exp_d || exp_d < 1 || exp_d > positions) {
            std::cerr << "run_walk_tree_proposal depth mismatch at i=" << i << '\n';
            ++failures;
        }
        const std::uint16_t exp_m = static_cast<std::uint16_t>(
            got_msks[static_cast<std::size_t>(p)] | (1U << i));
        if (got_msks[static_cast<std::size_t>(i)] != exp_m) {
            std::cerr << "run_walk_tree_proposal ancestor mask mismatch at i=" << i << '\n';
            ++failures;
        }
        bool in_parent_q = false;
        for (int j = 0; j < k; ++j) {
            if (got_qids[static_cast<std::size_t>(p) * k + j] == got_vids[static_cast<std::size_t>(i)] &&
                got_qprobs[static_cast<std::size_t>(p) * k + j] > 0.0F) {
                in_parent_q = true;
                break;
            }
        }
        if (!in_parent_q) {
            std::cerr << "run_walk_tree_proposal child " << i << " missing positive q in parent " << p
                      << '\n';
            ++failures;
        }
        for (int j = 1; j < i; ++j) {
            if (got_pars[static_cast<std::size_t>(j)] == p &&
                got_vids[static_cast<std::size_t>(j)] == got_vids[static_cast<std::size_t>(i)]) {
                std::cerr << "run_walk_tree_proposal duplicate child under parent " << p << '\n';
                ++failures;
            }
        }
        if (p == 0 && got_vids[static_cast<std::size_t>(i)] == c1) { b1_idx = i; }
        if (b1_idx > 0 && p == b1_idx && got_vids[static_cast<std::size_t>(i)] == b1_target) {
            found_b1_child = true;
        }
    }
    if (b1_idx > 0 && !found_b1_child) {
        std::cerr << "run_walk_tree_proposal expected bigram-steered child on branch 1\n";
        ++failures;
    }

    // 2. Greedy T=0 must emit linear chain of width positions+1 with zero branching.
    ops::detail::dflash_select_walk_tree(
        anchors_t, ids_t, values_t, hidden_t, pred_t, succ_t, positions, drafts_t, nullptr,
        &frontiers_t, static_cast<const ops::SamplingConfig*>(sampling_greedy_d.p), &dist_ids_t,
        &dist_probs_t, &chosen_prob_t, 0.0F, &conf_t, tree);
    cuda_synchronize();

    const auto lin_active = from_device<std::int32_t>(tree_active.data(), 1);
    const auto lin_width  = from_device<std::int32_t>(tree_width.data(), 1);
    const auto lin_pars   = from_device<std::int8_t>(parents.data(), positions + 1);
    const auto lin_msks   = from_device<std::uint32_t>(masks.data(), positions + 1);
    if (lin_active[0] != 0 || lin_width[0] != positions + 1) {
        std::cerr << "run_walk_tree_proposal greedy linear fallback failed\n";
        ++failures;
    }
    for (int i = 0; i <= positions; ++i) {
        const std::uint32_t want_msk = (i + 1 >= 32) ? 0xFFFFFFFFU : ((std::uint32_t{1U} << static_cast<unsigned>(i + 1)) - 1U);
        if (lin_pars[static_cast<std::size_t>(i)] != i - 1 ||
            lin_msks[static_cast<std::size_t>(i)] != want_msk) {
            std::cerr << "run_walk_tree_proposal linear topology mismatch at i=" << i << '\n';
            ++failures;
        }
    }

    // 3. High confidence p0 >= 0.88 on stochastic T=1.0 must also emit linear chain.
    std::vector<float> hi_values(static_cast<std::size_t>(k) * positions, -10.0F);
    for (int p = 0; p < positions; ++p) { hi_values[static_cast<std::size_t>(p) * k] = 10.0F; }
    DeviceBuffer hi_val_d = to_device(hi_values);
    Tensor hi_val_t(hi_val_d.p, DType::FP32, {k, positions});
    ops::detail::dflash_select_walk_tree(
        anchors_t, ids_t, hi_val_t, hidden_t, pred_t, succ_t, positions, drafts_t, nullptr,
        &frontiers_t, static_cast<const ops::SamplingConfig*>(sampling_stoch_d.p), &dist_ids_t,
        &dist_probs_t, &chosen_prob_t, 1.0F, &conf_t, tree);
    cuda_synchronize();
    const auto hiconf_active = from_device<std::int32_t>(tree_active.data(), 1);
    const auto hiconf_width  = from_device<std::int32_t>(tree_width.data(), 1);
    if (hiconf_active[0] != 0 || hiconf_width[0] != positions + 1) {
        std::cerr << "run_walk_tree_proposal high-confidence linear fallback failed\n";
        ++failures;
    }

    failures += verify_ids.verify_guards("walk_tree verify_ids");
    failures += parents.verify_guards("walk_tree parents");
    failures += depths.verify_guards("walk_tree depths");
    failures += masks.verify_guards("walk_tree masks");
    failures += tree_active.verify_guards("walk_tree active");
    failures += tree_width.verify_guards("walk_tree width");
    return failures;
}


int run_walk_tree_m32_and_calibration() {
    int failures = 0;

    auto check_tree_topology = [&](const std::string& label, const std::vector<std::int8_t>& pars,
                                   const std::vector<std::int8_t>& deps,
                                   const std::vector<std::uint32_t>& msks, int n) {
        int f = 0;
        if (n < 1 || pars[0] != -1 || deps[0] != 0 || msks[0] != 1U) {
            std::cerr << label << ": invalid root n=" << n << "\n";
            return 1;
        }
        for (int i = 1; i < n; ++i) {
            const int p = pars[static_cast<std::size_t>(i)];
            if (p < 0 || p >= i ||
                deps[static_cast<std::size_t>(i)] != deps[static_cast<std::size_t>(p)] + 1) {
                std::cerr << label << ": invalid parent/depth at " << i << " p=" << p << "\n";
                ++f;
            }
            const std::uint32_t bit =
                (i < 32) ? (std::uint32_t{1U} << static_cast<unsigned>(i)) : 0U;
            if (msks[static_cast<std::size_t>(i)] != (msks[static_cast<std::size_t>(p)] | bit)) {
                std::cerr << label << ": mask mismatch at " << i << "\n";
                ++f;
            }
        }
        return f;
    };

    // A. M=32 Parallel Walk (k=16 <= kWalkMaxK): Mode A greedy high-conf expand_greedy + stochastic never aborts + Sequoia M=32
    {
        constexpr int k         = 16;
        constexpr int positions = 15;
        constexpr int dims      = 64;
        constexpr int vocab     = 256;
        constexpr int max_m     = 32;

        std::vector<float> pred(static_cast<std::size_t>(vocab) * dims, 0.0F);
        std::vector<float> succ(static_cast<std::size_t>(vocab) * dims, 0.0F);
        std::vector<float> hidden(static_cast<std::size_t>(dims) * positions, 0.0F);
        std::vector<float> hi_vals(static_cast<std::size_t>(k) * positions, -10.0F);
        std::vector<float> flat_vals(static_cast<std::size_t>(k) * positions, -2.0F);
        std::vector<int> ids(static_cast<std::size_t>(k) * positions, 0);

        for (int p = 0; p < positions; ++p) {
            hidden[static_cast<std::size_t>(p) * dims] = 0.25F;
            for (int j = 0; j < k; ++j) {
                ids[static_cast<std::size_t>(p) * k + j] = (p * 17 + j + 1) % vocab;
            }
            hi_vals[static_cast<std::size_t>(p) * k + 0] = 10.0F;
            hi_vals[static_cast<std::size_t>(p) * k + 1] = 6.0F;
            // Flat root distribution for Sequoia root-degree-5 test (`p_top1 < 0.25` across 6 flat top logits)
            if (p == 0) {
                for (int j = 0; j < 6; ++j) {
                    flat_vals[j] = 1.0F;
                }
            } else {
                flat_vals[static_cast<std::size_t>(p) * k + 0] = 0.5F;
                flat_vals[static_cast<std::size_t>(p) * k + 1] = 0.2F;
                flat_vals[static_cast<std::size_t>(p) * k + 2] = -0.1F;
            }
        }

        const std::vector<int> anchors{5};
        const std::vector<int> frontiers{100};
        ops::SamplingConfig cfg_greedy{};
        cfg_greedy.temperature = 0.0F;

        ops::SamplingConfig cfg_stoch{};
        cfg_stoch.temperature = 1.0F;
        cfg_stoch.top_k       = 16;
        cfg_stoch.top_p       = 0.95F;
        cfg_stoch.min_p       = 0.05F;
        cfg_stoch.seed        = 4242U;

        DeviceBuffer anchors_d = to_device(anchors), frontiers_d = to_device(frontiers);
        DeviceBuffer ids_d = to_device(ids);
        DeviceBuffer hi_vals_d = to_device(hi_vals), flat_vals_d = to_device(flat_vals);
        DeviceBuffer hidden_d = to_device_bf16(hidden);
        DeviceBuffer pred_d = to_device_bf16(pred), succ_d = to_device_bf16(succ);
        DeviceBuffer cfg_greedy_d(sizeof(ops::SamplingConfig));
        DeviceBuffer cfg_stoch_d(sizeof(ops::SamplingConfig));
        CUDA_CHECK(cudaMemcpy(cfg_greedy_d.p, &cfg_greedy, sizeof(cfg_greedy), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(cfg_stoch_d.p, &cfg_stoch, sizeof(cfg_stoch), cudaMemcpyHostToDevice));

        GuardedDeviceBuffer drafts(static_cast<std::size_t>(positions) * sizeof(std::int32_t));
        GuardedDeviceBuffer dist_ids(static_cast<std::size_t>(k) * positions * sizeof(std::int32_t));
        GuardedDeviceBuffer dist_probs(static_cast<std::size_t>(k) * positions * sizeof(float));
        GuardedDeviceBuffer chosen_prob(static_cast<std::size_t>(positions) * sizeof(float));
        GuardedDeviceBuffer conf(static_cast<std::size_t>(positions) * sizeof(float));

        GuardedDeviceBuffer verify_ids(static_cast<std::size_t>(max_m) * sizeof(std::int32_t));
        GuardedDeviceBuffer parents(static_cast<std::size_t>(max_m) * sizeof(std::int8_t));
        GuardedDeviceBuffer depths(static_cast<std::size_t>(max_m) * sizeof(std::int8_t));
        GuardedDeviceBuffer masks(static_cast<std::size_t>(max_m) * sizeof(std::uint32_t));
        GuardedDeviceBuffer tree_active(sizeof(std::int32_t));
        GuardedDeviceBuffer tree_width(sizeof(std::int32_t));
        GuardedDeviceBuffer policy_ext(sizeof(std::int32_t));
        GuardedDeviceBuffer policy_val(sizeof(std::int32_t));
        GuardedDeviceBuffer tree_q_ids(static_cast<std::size_t>(max_m) * k * sizeof(std::int32_t));
        GuardedDeviceBuffer tree_q_probs(static_cast<std::size_t>(max_m) * k * sizeof(float));

        Tensor anchors_t(anchors_d.p, DType::I32, {1});
        Tensor frontiers_t(frontiers_d.p, DType::I32, {1});
        Tensor ids_t(ids_d.p, DType::I32, {k, positions});
        Tensor hi_val_t(hi_vals_d.p, DType::FP32, {k, positions});
        Tensor flat_val_t(flat_vals_d.p, DType::FP32, {k, positions});
        Tensor hidden_t(hidden_d.p, DType::BF16, {dims, positions});
        Tensor pred_t(pred_d.p, DType::BF16, {dims, vocab});
        Tensor succ_t(succ_d.p, DType::BF16, {dims, vocab});
        Tensor drafts_t(drafts.data(), DType::I32, {positions});
        Tensor dist_ids_t(dist_ids.data(), DType::I32, {k, positions});
        Tensor dist_probs_t(dist_probs.data(), DType::FP32, {k, positions});
        Tensor chosen_prob_t(chosen_prob.data(), DType::FP32, {positions});
        Tensor conf_t(conf.data(), DType::FP32, {positions});

        // 1. Mode A Greedy T=0 with cap_m=32 > positions+1=16: spine 0..15 + expand nodes 16..31!
        ops::detail::DFlashTreeLaunchArgs tree_mode_a{};
        tree_mode_a.verify_ids        = static_cast<std::int32_t*>(verify_ids.data());
        tree_mode_a.parents           = static_cast<std::int8_t*>(parents.data());
        tree_mode_a.depths            = static_cast<std::int8_t*>(depths.data());
        tree_mode_a.ancestor_masks    = static_cast<std::uint32_t*>(masks.data());
        tree_mode_a.active            = static_cast<std::int32_t*>(tree_active.data());
        tree_mode_a.width_out         = static_cast<std::int32_t*>(tree_width.data());
        tree_mode_a.policy_extents    = static_cast<std::int32_t*>(policy_ext.data());
        tree_mode_a.policy_valid_cols = static_cast<std::int32_t*>(policy_val.data());
        tree_mode_a.max_nodes         = max_m;
        tree_mode_a.conf_threshold    = 0.88F;

        ops::detail::dflash_select_walk_tree(
            anchors_t, ids_t, hi_val_t, hidden_t, pred_t, succ_t, positions, drafts_t, nullptr,
            &frontiers_t, static_cast<const ops::SamplingConfig*>(cfg_greedy_d.p), nullptr, nullptr,
            nullptr, 0.0F, &conf_t, tree_mode_a);
        cuda_synchronize();

        {
            const auto act  = from_device<std::int32_t>(tree_active.data(), 1);
            const auto w    = from_device<std::int32_t>(tree_width.data(), 1);
            const auto pars = from_device<std::int8_t>(parents.data(), max_m);
            const auto deps = from_device<std::int8_t>(depths.data(), max_m);
            const auto msks = from_device<std::uint32_t>(masks.data(), max_m);
            const auto vids = from_device<std::int32_t>(verify_ids.data(), max_m);
            if (act[0] != 1 || w[0] != max_m) {
                std::cerr << "m32 ModeA greedy high_conf should branch off spine to 32: active="
                          << act[0] << " width=" << w[0] << "\n";
                ++failures;
            }
            for (int i = 0; i <= positions; ++i) {
                if (pars[static_cast<std::size_t>(i)] != i - 1) {
                    std::cerr << "m32 ModeA greedy spine broken at " << i << "\n";
                    ++failures;
                }
                if (i > 0 && vids[static_cast<std::size_t>(i)] != ids[static_cast<std::size_t>(i - 1) * k]) {
                    std::cerr << "m32 ModeA greedy spine token mismatch at " << i << "\n";
                    ++failures;
                }
            }
            failures += check_tree_topology("m32 ModeA greedy", pars, deps, msks, w[0]);
        }

        // 2. Mode A Stochastic T=1.0 (`q_ids == nullptr`) with high-conf raw scores MUST NOT abort to high_conf_chain!
        ops::detail::dflash_select_walk_tree(
            anchors_t, ids_t, hi_val_t, hidden_t, pred_t, succ_t, positions, drafts_t, nullptr,
            &frontiers_t, static_cast<const ops::SamplingConfig*>(cfg_stoch_d.p), &dist_ids_t,
            &dist_probs_t, &chosen_prob_t, 1.40F, &conf_t, tree_mode_a);
        cuda_synchronize();

        {
            const auto act  = from_device<std::int32_t>(tree_active.data(), 1);
            const auto w    = from_device<std::int32_t>(tree_width.data(), 1);
            const auto pars = from_device<std::int8_t>(parents.data(), max_m);
            const auto deps = from_device<std::int8_t>(depths.data(), max_m);
            const auto msks = from_device<std::uint32_t>(masks.data(), max_m);
            int branches = 0;
            for (int i = 1; i < w[0]; ++i) {
                if (pars[static_cast<std::size_t>(i)] != i - 1) { ++branches; }
            }
            if (act[0] != 1 || w[0] != max_m || branches == 0) {
                std::cerr << "m32 ModeA stoch high-conf aborted instead of best-first expansion: active="
                          << act[0] << " w=" << w[0] << " branches=" << branches << "\n";
                ++failures;
            }
            failures += check_tree_topology("m32 ModeA stoch high-conf", pars, deps, msks, w[0]);
        }

        // 3. Sequoia M=32: flat root degree == 5, normalized q_probs, no duplicate siblings
        ops::detail::DFlashTreeLaunchArgs tree_seq = tree_mode_a;
        tree_seq.q_ids   = static_cast<std::int32_t*>(tree_q_ids.data());
        tree_seq.q_probs = static_cast<float*>(tree_q_probs.data());
        tree_seq.q_top_k = k;

        ops::detail::dflash_select_walk_tree(
            anchors_t, ids_t, flat_val_t, hidden_t, pred_t, succ_t, positions, drafts_t, nullptr,
            &frontiers_t, static_cast<const ops::SamplingConfig*>(cfg_stoch_d.p), &dist_ids_t,
            &dist_probs_t, &chosen_prob_t, 1.40F, &conf_t, tree_seq);
        cuda_synchronize();

        {
            const auto act    = from_device<std::int32_t>(tree_active.data(), 1);
            const auto w      = from_device<std::int32_t>(tree_width.data(), 1);
            const auto pars   = from_device<std::int8_t>(parents.data(), max_m);
            const auto deps   = from_device<std::int8_t>(depths.data(), max_m);
            const auto msks   = from_device<std::uint32_t>(masks.data(), max_m);
            const auto vids   = from_device<std::int32_t>(verify_ids.data(), max_m);
            const auto qprobs = from_device<float>(tree_q_probs.data(), max_m * k);
            int root_children = 0;
            for (int i = 1; i < w[0]; ++i) {
                if (pars[static_cast<std::size_t>(i)] == 0) { ++root_children; }
                for (int j = 1; j < i; ++j) {
                    if (pars[static_cast<std::size_t>(j)] == pars[static_cast<std::size_t>(i)] &&
                        vids[static_cast<std::size_t>(j)] == vids[static_cast<std::size_t>(i)]) {
                        std::cerr << "m32 Sequoia duplicate sibling under parent "
                                  << static_cast<int>(pars[static_cast<std::size_t>(i)]) << "\n";
                        ++failures;
                    }
                }
            }
            double root_qsum = 0.0;
            for (int j = 0; j < k; ++j) { root_qsum += qprobs[j]; }
            if (act[0] != 1 || w[0] != max_m || root_children != 5 ||
                std::abs(root_qsum - 1.0) > 1e-4) {
                std::cerr << "m32 Sequoia flat root failed: active=" << act[0] << " w=" << w[0]
                          << " root_children=" << root_children << " root_qsum=" << root_qsum << "\n";
                ++failures;
            }
            failures += check_tree_topology("m32 Sequoia flat", pars, deps, msks, w[0]);
        }

        // 4. Sequoia M=32 with ultra-high confidence `p_top1 >= 0.72` -> linear fallback (width=16, active=0)
        std::vector<float> ultra_hi(static_cast<std::size_t>(k) * positions, -10.0F);
        for (int p = 0; p < positions; ++p) { ultra_hi[static_cast<std::size_t>(p) * k] = 10.0F; }
        DeviceBuffer ultra_hi_d = to_device(ultra_hi);
        Tensor ultra_hi_t(ultra_hi_d.p, DType::FP32, {k, positions});
        ops::detail::dflash_select_walk_tree(
            anchors_t, ids_t, ultra_hi_t, hidden_t, pred_t, succ_t, positions, drafts_t, nullptr,
            &frontiers_t, static_cast<const ops::SamplingConfig*>(cfg_stoch_d.p), &dist_ids_t,
            &dist_probs_t, &chosen_prob_t, 1.40F, &conf_t, tree_seq);
        cuda_synchronize();
        {
            const auto act = from_device<std::int32_t>(tree_active.data(), 1);
            const auto w   = from_device<std::int32_t>(tree_width.data(), 1);
            if (act[0] != 0 || w[0] != positions + 1) {
                std::cerr << "m32 Sequoia high-conf should stay linear: active=" << act[0]
                          << " w=" << w[0] << "\n";
                ++failures;
            }
        }

        // 5. Calibrated filter support test (`draw_temp_scale = 1.40F` and `1.50F`):
        // Gap -1.5 at T=1.0 with min_p=0.25: exp(-1.5/1.0)=0.223 < 0.25 (would truncate uncalibrated),
        // but exp(-1.5/1.40)=0.342 >= 0.25 (must retain >= 2 tokens in BOTH Sequoia q_probs AND linear dist_probs).
        std::vector<float> cal_vals(static_cast<std::size_t>(k) * positions, -12.0F);
        for (int p = 0; p < positions; ++p) {
            cal_vals[static_cast<std::size_t>(p) * k + 0] = 0.0F;
            cal_vals[static_cast<std::size_t>(p) * k + 1] = -1.5F;
        }
        DeviceBuffer cal_vals_d = to_device(cal_vals);
        Tensor cal_vals_t(cal_vals_d.p, DType::FP32, {k, positions});
        ops::SamplingConfig cfg_cal{};
        cfg_cal.temperature = 1.0F;
        cfg_cal.top_k       = 16;
        cfg_cal.top_p       = 0.99F;
        cfg_cal.min_p       = 0.25F;
        cfg_cal.seed        = 777U;
        DeviceBuffer cfg_cal_d(sizeof(ops::SamplingConfig));
        CUDA_CHECK(cudaMemcpy(cfg_cal_d.p, &cfg_cal, sizeof(cfg_cal), cudaMemcpyHostToDevice));

        for (float scale : {1.40F, 1.50F}) {
            ops::detail::dflash_select_walk_tree(
                anchors_t, ids_t, cal_vals_t, hidden_t, pred_t, succ_t, positions, drafts_t, nullptr,
                &frontiers_t, static_cast<const ops::SamplingConfig*>(cfg_cal_d.p), &dist_ids_t,
                &dist_probs_t, &chosen_prob_t, scale, &conf_t, tree_seq);
            cuda_synchronize();
            const auto qp = from_device<float>(tree_q_probs.data(), k);
            int nz_q      = 0;
            double qsum   = 0.0;
            for (int j = 0; j < k; ++j) {
                if (qp[j] > 1e-6F) { ++nz_q; }
                qsum += qp[j];
            }
            if (nz_q < 2 || std::abs(qsum - 1.0) > 1e-4) {
                std::cerr << "Calibrated Sequoia q_probs truncated support at scale=" << scale
                          << " nz_q=" << nz_q << " qsum=" << qsum << "\n";
                ++failures;
            }

            // Linear aligned_walk path at same scale
            ops::detail::dflash_select_walk_launch(
                anchors_t, ids_t, cal_vals_t, hidden_t, pred_t, succ_t, positions, drafts_t, nullptr,
                &frontiers_t, static_cast<const ops::SamplingConfig*>(cfg_cal_d.p), &dist_ids_t,
                &dist_probs_t, &chosen_prob_t, scale, &conf_t, nullptr);
            cuda_synchronize();
            const auto dp = from_device<float>(dist_probs.data(), k);
            int nz_lin    = 0;
            double lsum   = 0.0;
            for (int j = 0; j < k; ++j) {
                if (dp[j] > 1e-6F) { ++nz_lin; }
                lsum += dp[j];
            }
            if (nz_lin < 2 || std::abs(lsum - 1.0) > 1e-4) {
                std::cerr << "Calibrated linear dist_probs truncated support at scale=" << scale
                          << " nz_lin=" << nz_lin << " lsum=" << lsum << "\n";
                ++failures;
            }
        }
    }

    // B. Multi-lane (B=4, M=16) Tree Proposal via dflash_select_walk_launch matches 4 independent B=1 runs
    {
        constexpr int B         = 4;
        constexpr int k         = 16;
        constexpr int positions = 7;
        constexpr int dims      = 64;
        constexpr int vocab     = 256;
        constexpr int max_m     = 16;
        const int cols          = B * positions;

        std::vector<float> pred(static_cast<std::size_t>(vocab) * dims, 0.0F);
        std::vector<float> succ(static_cast<std::size_t>(vocab) * dims, 0.0F);
        for (int v = 0; v < vocab; ++v) {
            pred[static_cast<std::size_t>(v) * dims + (v % dims)] = 0.5F;
            succ[static_cast<std::size_t>(v) * dims + ((v + 3) % dims)] = 0.5F;
        }
        std::vector<float> hidden(static_cast<std::size_t>(dims) * cols, 0.0F);
        std::vector<float> values(static_cast<std::size_t>(k) * cols, -3.0F);
        std::vector<int> ids(static_cast<std::size_t>(k) * cols, 0);
        for (int b = 0; b < B; ++b) {
            for (int p = 0; p < positions; ++p) {
                const int col = b * positions + p;
                hidden[static_cast<std::size_t>(col) * dims + ((b * 7 + p) % dims)] = 0.75F;
                for (int j = 0; j < k; ++j) {
                    ids[static_cast<std::size_t>(col) * k + j] = (b * 37 + p * 11 + j) % vocab;
                    values[static_cast<std::size_t>(col) * k + j] =
                        (j < 4) ? (1.0F - 0.35F * static_cast<float>(j) - 0.05F * b) : -4.0F;
                }
            }
        }
        const std::vector<int> anchors{3, 19, 41, 77};
        const std::vector<int> frontiers{10, 25, 60, 120};
        std::vector<ops::SamplingConfig> cfgs(B);
        cfgs[0].temperature = 0.0F;
        for (int b = 1; b < B; ++b) {
            cfgs[b].temperature = 1.0F;
            cfgs[b].top_k       = 16;
            cfgs[b].top_p       = 0.95F;
            cfgs[b].seed        = static_cast<unsigned long long>(1000 + b * 17);
        }

        DeviceBuffer pred_d = to_device_bf16(pred), succ_d = to_device_bf16(succ);
        Tensor pred_t(pred_d.p, DType::BF16, {dims, vocab});
        Tensor succ_t(succ_d.p, DType::BF16, {dims, vocab});

        DeviceBuffer b_anc_d = to_device(anchors), b_front_d = to_device(frontiers);
        DeviceBuffer b_ids_d = to_device(ids), b_vals_d = to_device(values);
        DeviceBuffer b_hid_d = to_device_bf16(hidden);
        DeviceBuffer b_cfg_d = to_device(cfgs);

        GuardedDeviceBuffer b_drafts(static_cast<std::size_t>(B) * positions * sizeof(std::int32_t));
        GuardedDeviceBuffer b_dids(static_cast<std::size_t>(B) * k * positions * sizeof(std::int32_t));
        GuardedDeviceBuffer b_dprobs(static_cast<std::size_t>(B) * k * positions * sizeof(float));
        GuardedDeviceBuffer b_cprob(static_cast<std::size_t>(B) * positions * sizeof(float));
        GuardedDeviceBuffer b_conf(static_cast<std::size_t>(B) * positions * sizeof(float));
        GuardedDeviceBuffer b_vids(static_cast<std::size_t>(B) * max_m * sizeof(std::int32_t));
        GuardedDeviceBuffer b_pars(static_cast<std::size_t>(B) * max_m * sizeof(std::int8_t));
        GuardedDeviceBuffer b_deps(static_cast<std::size_t>(B) * max_m * sizeof(std::int8_t));
        GuardedDeviceBuffer b_msks(static_cast<std::size_t>(B) * max_m * sizeof(std::uint32_t));
        GuardedDeviceBuffer b_act(static_cast<std::size_t>(B) * sizeof(std::int32_t));
        GuardedDeviceBuffer b_wid(static_cast<std::size_t>(B) * sizeof(std::int32_t));
        GuardedDeviceBuffer b_qids(static_cast<std::size_t>(B) * max_m * k * sizeof(std::int32_t));
        GuardedDeviceBuffer b_qprobs(static_cast<std::size_t>(B) * max_m * k * sizeof(float));

        Tensor t_anc(b_anc_d.p, DType::I32, {B}), t_front(b_front_d.p, DType::I32, {B});
        Tensor t_ids(b_ids_d.p, DType::I32, {k, cols}), t_vals(b_vals_d.p, DType::FP32, {k, cols});
        Tensor t_hid(b_hid_d.p, DType::BF16, {dims, cols});
        Tensor t_drf(b_drafts.data(), DType::I32, {positions, B});
        Tensor t_dids(b_dids.data(), DType::I32, {k, cols});
        Tensor t_dprobs(b_dprobs.data(), DType::FP32, {k, cols});
        Tensor t_cprob(b_cprob.data(), DType::FP32, {positions, B});
        Tensor t_conf(b_conf.data(), DType::FP32, {positions, B});

        ops::detail::DFlashTreeLaunchArgs b_tree{};
        b_tree.verify_ids     = static_cast<std::int32_t*>(b_vids.data());
        b_tree.parents        = static_cast<std::int8_t*>(b_pars.data());
        b_tree.depths         = static_cast<std::int8_t*>(b_deps.data());
        b_tree.ancestor_masks = static_cast<std::uint32_t*>(b_msks.data());
        b_tree.active         = static_cast<std::int32_t*>(b_act.data());
        b_tree.width_out      = static_cast<std::int32_t*>(b_wid.data());
        b_tree.q_ids          = static_cast<std::int32_t*>(b_qids.data());
        b_tree.q_probs        = static_cast<float*>(b_qprobs.data());
        b_tree.q_top_k        = k;
        b_tree.max_nodes      = max_m;
        b_tree.conf_threshold = 0.88F;

        ops::detail::dflash_select_walk_launch(
            t_anc, t_ids, t_vals, t_hid, pred_t, succ_t, positions, t_drf, nullptr, &t_front,
            static_cast<const ops::SamplingConfig*>(b_cfg_d.p), &t_dids, &t_dprobs, &t_cprob,
            1.40F, &t_conf, &b_tree);
        cuda_synchronize();

        const auto got_b_act   = from_device<std::int32_t>(b_act.data(), B);
        const auto got_b_wid   = from_device<std::int32_t>(b_wid.data(), B);
        const auto got_b_vids  = from_device<std::int32_t>(b_vids.data(), B * max_m);
        const auto got_b_pars  = from_device<std::int8_t>(b_pars.data(), B * max_m);
        const auto got_b_msks  = from_device<std::uint32_t>(b_msks.data(), B * max_m);
        const auto got_b_qids  = from_device<std::int32_t>(b_qids.data(), B * max_m * k);
        const auto got_b_qprbs = from_device<float>(b_qprobs.data(), B * max_m * k);

        for (int b = 0; b < B; ++b) {
            DeviceBuffer s_anc = to_device<int>({anchors[b]});
            DeviceBuffer s_fr  = to_device<int>({frontiers[b]});
            DeviceBuffer s_ids = to_device(std::vector<int>(
                ids.begin() + static_cast<std::size_t>(b) * positions * k,
                ids.begin() + static_cast<std::size_t>(b + 1) * positions * k));
            DeviceBuffer s_val = to_device(std::vector<float>(
                values.begin() + static_cast<std::size_t>(b) * positions * k,
                values.begin() + static_cast<std::size_t>(b + 1) * positions * k));
            DeviceBuffer s_hid = to_device_bf16(std::vector<float>(
                hidden.begin() + static_cast<std::size_t>(b) * positions * dims,
                hidden.begin() + static_cast<std::size_t>(b + 1) * positions * dims));
            DeviceBuffer s_cfg = to_device<ops::SamplingConfig>({cfgs[b]});

            DeviceBuffer s_drf(static_cast<std::size_t>(positions) * sizeof(std::int32_t));
            DeviceBuffer s_vids(static_cast<std::size_t>(max_m) * sizeof(std::int32_t));
            DeviceBuffer s_pars(static_cast<std::size_t>(max_m) * sizeof(std::int8_t));
            DeviceBuffer s_deps(static_cast<std::size_t>(max_m) * sizeof(std::int8_t));
            DeviceBuffer s_msks(static_cast<std::size_t>(max_m) * sizeof(std::uint32_t));
            DeviceBuffer s_act(sizeof(std::int32_t)), s_wid(sizeof(std::int32_t));
            DeviceBuffer s_qi(static_cast<std::size_t>(max_m) * k * sizeof(std::int32_t));
            DeviceBuffer s_qp(static_cast<std::size_t>(max_m) * k * sizeof(float));

            Tensor ta(s_anc.p, DType::I32, {1}), tf(s_fr.p, DType::I32, {1});
            Tensor ti(s_ids.p, DType::I32, {k, positions}), tv(s_val.p, DType::FP32, {k, positions});
            Tensor th(s_hid.p, DType::BF16, {dims, positions}), td(s_drf.p, DType::I32, {positions});
            ops::detail::DFlashTreeLaunchArgs st{};
            st.verify_ids     = static_cast<std::int32_t*>(s_vids.p);
            st.parents        = static_cast<std::int8_t*>(s_pars.p);
            st.depths         = static_cast<std::int8_t*>(s_deps.p);
            st.ancestor_masks = static_cast<std::uint32_t*>(s_msks.p);
            st.active         = static_cast<std::int32_t*>(s_act.p);
            st.width_out      = static_cast<std::int32_t*>(s_wid.p);
            st.q_ids          = static_cast<std::int32_t*>(s_qi.p);
            st.q_probs        = static_cast<float*>(s_qp.p);
            st.q_top_k        = k;
            st.max_nodes      = max_m;
            st.conf_threshold = 0.88F;

            ops::detail::dflash_select_walk_launch(
                ta, ti, tv, th, pred_t, succ_t, positions, td, nullptr, &tf,
                static_cast<const ops::SamplingConfig*>(s_cfg.p), nullptr, nullptr, nullptr, 1.40F,
                nullptr, &st);
            cuda_synchronize();

            const auto ref_act  = from_device<std::int32_t>(s_act.p, 1);
            const auto ref_wid  = from_device<std::int32_t>(s_wid.p, 1);
            const auto ref_vids = from_device<std::int32_t>(s_vids.p, max_m);
            const auto ref_pars = from_device<std::int8_t>(s_pars.p, max_m);
            const auto ref_msks = from_device<std::uint32_t>(s_msks.p, max_m);
            const auto ref_qi   = from_device<std::int32_t>(s_qi.p, max_m * k);
            const auto ref_qp   = from_device<float>(s_qp.p, max_m * k);
            if (got_b_act[b] != ref_act[0] || got_b_wid[b] != ref_wid[0]) {
                std::cerr << "B=4 lane " << b << " header mismatch\n";
                ++failures;
            }
            for (int u = 0; u < ref_wid[0]; ++u) {
                const std::size_t off = static_cast<std::size_t>(b) * max_m + u;
                if (got_b_vids[off] != ref_vids[u] || got_b_pars[off] != ref_pars[u] ||
                    got_b_msks[off] != ref_msks[u]) {
                    std::cerr << "B=4 lane " << b << " node " << u << " mismatch\n";
                    ++failures;
                }
            }
            for (int idx = 0; idx < ref_wid[0] * k; ++idx) {
                const std::size_t qoff = static_cast<std::size_t>(b) * max_m * k + idx;
                if (got_b_qids[qoff] != ref_qi[idx] ||
                    std::abs(got_b_qprbs[qoff] - ref_qp[idx]) > 1e-5F) {
                    std::cerr << "B=4 lane " << b << " q mismatch at " << idx << "\n";
                    ++failures;
                    break;
                }
            }
        }
        failures += b_vids.verify_guards("B4 verify_ids");
        failures += b_pars.verify_guards("B4 parents");
        failures += b_deps.verify_guards("B4 depths");
        failures += b_msks.verify_guards("B4 masks");
        failures += b_qids.verify_guards("B4 q_ids");
        failures += b_qprobs.verify_guards("B4 q_probs");
    }

    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "dflash2: SKIP (CUDA unavailable)\n";
        return 77;
    }
    int failures = 0;
    failures += run_conv(0, false);
    failures += run_conv(1, true);
    failures += run_conv_rmsnorm(1);
    failures += run_top_k(1024, 1024, 16, 1);
    failures += run_top_k(1024, 997, 16, 2);
    failures += run_top_k(1003, 1001, 5, 3);
    failures += run_top_k(4096, 4000, 32, 4);
    failures += run_top_k(64, 10, 16, 5);  // fewer rows than candidates: padded with row 0 at -inf
    failures += run_walk(16, 64);
    failures += run_walk(32, 256);
    failures += run_walk(1, 32);
    failures += run_walk_stochastic(16, 64);
    failures += run_walk_tree_proposal();
    failures += run_walk_tree_m32_and_calibration();
    failures += run_fused_topk(1400, 128, 1024, 7, 16, true, 101U);
    failures += run_fused_topk(1400, 128, 2560, 14, 16, true, 102U);
    failures += run_fused_topk(300, 300, 1024, 7, 16, false, 103U);
    failures += run_shortlist_gpu_decode(104U);
    if (failures != 0) {
        std::cerr << "dflash2 failures=" << failures << '\n';
        return 1;
    }
    std::cout << "dflash2: PASS\n";
    return 0;
}
