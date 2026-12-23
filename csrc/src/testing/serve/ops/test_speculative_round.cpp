#include "api/ops/speculative_round.h"
#include "api/ops/gated_delta_net.h"
#include "api/ops/gqa_attention.h"
#include "api/ops/sampling.h"
#include "core/gdn_replay_records.h"
#include "core/layout.h"
#include "core/paged_kv_cache.h"
#include "ops/common/sampling_workspace.h"
#include "ops/nvfp4_device.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using namespace sinfer;
using namespace sinfer::test;

namespace sinfer::ops::detail {
void speculative_round_set_tier_hint(int tier) noexcept;
int speculative_round_get_tier_hint() noexcept;
} // namespace sinfer::ops::detail

namespace {

template <typename T>
void initialize(GuardedDeviceBuffer& buffer, const std::vector<T>& values) {
    buffer.copy_from_host(values.data(), values.size() * sizeof(T));
}

template <typename T>
std::vector<T> read(const GuardedDeviceBuffer& buffer, std::size_t count) {
    return from_device<T>(buffer.data(), count);
}

DeviceBuffer device_config(const ops::SamplingConfig& config) {
    return to_device(std::vector<ops::SamplingConfig>{config});
}

struct VerifyInputsExpected {
    std::vector<std::int32_t> verify_ids;
    std::vector<std::int32_t> positions;
};

VerifyInputsExpected verify_inputs_oracle(std::int32_t token,
                                          const std::vector<std::int32_t>& drafts,
                                          std::int32_t length) {
    VerifyInputsExpected expected{
        .verify_ids = std::vector<std::int32_t>(drafts.size() + 1),
        .positions  = std::vector<std::int32_t>(drafts.size() + 1),
    };
    expected.verify_ids[0] = token;
    for (std::size_t i = 0; i < drafts.size(); ++i) expected.verify_ids[i + 1] = drafts[i];
    for (std::size_t i = 0; i < expected.positions.size(); ++i) {
        expected.positions[i] = length + static_cast<std::int32_t>(i);
    }
    return expected;
}

int prepare_verify_case(int k) {
    const std::int32_t token_value  = 70000 + k;
    const std::int32_t length_value = 1000 - k;
    std::vector<std::int32_t> drafts(static_cast<std::size_t>(k));
    for (int i = 0; i < k; ++i) drafts[static_cast<std::size_t>(i)] = 37 + 7919 * i;
    const auto expected = verify_inputs_oracle(token_value, drafts, length_value);

    DeviceBuffer d_token  = to_device<std::int32_t>({token_value});
    DeviceBuffer d_drafts = to_device(drafts);
    DeviceBuffer d_length = to_device<std::int32_t>({length_value});
    DeviceBuffer d_extent = to_device<std::int32_t>({k});
    GuardedDeviceBuffer d_verify(expected.verify_ids.size() * sizeof(std::int32_t));
    GuardedDeviceBuffer d_positions(expected.positions.size() * sizeof(std::int32_t));
    d_verify.fill(0xcd);
    d_positions.fill(0xef);

    Tensor token(d_token.p, DType::I32, {1});
    Tensor draft_tensor(d_drafts.p, DType::I32, {k});
    Tensor length(d_length.p, DType::I32, {1});
    Tensor extent(d_extent.p, DType::I32, {1});
    Tensor verify(d_verify.data(), DType::I32, {k + 1});
    Tensor positions(d_positions.data(), DType::I32, {k + 1});
    ops::speculative_prepare_verify_inputs(token, draft_tensor, length, extent, verify, positions,
                                           nullptr);
    cuda_synchronize();

    const std::string label = "speculative prepare K=" + std::to_string(k);
    int failures =
        verify_exact((label + " verify ids").c_str(),
                     read<std::int32_t>(d_verify, expected.verify_ids.size()), expected.verify_ids);
    failures += verify_exact((label + " positions").c_str(),
                             read<std::int32_t>(d_positions, expected.positions.size()),
                             expected.positions);
    failures += verify_exact((label + " token unchanged").c_str(),
                             from_device<std::int32_t>(d_token, 1), {token_value});
    failures += verify_exact((label + " drafts unchanged").c_str(),
                             from_device<std::int32_t>(d_drafts, drafts.size()), drafts);
    failures += verify_exact((label + " length unchanged").c_str(),
                             from_device<std::int32_t>(d_length, 1), {length_value});
    failures += d_verify.verify_guards((label + " verify guards").c_str());
    failures += d_positions.verify_guards((label + " positions guards").c_str());
    return failures;
}

// Reply-phase sampler: speculative_prepare_verify_inputs with configs cuts a row in its thought (phase_switch_armed 1)
// before its first drafted close token, and an opening row (armed 2) to no draft; the cut extent is written back, the
// verify ids past it are the anchor; unarmed rows, a close past the extent and no close leave everything as without
// configs. Null configs: the old op exactly.
int phase_cut_case() {
    constexpr int k      = 7;
    constexpr int kClose = 200010;
    // row: armed, extent, index of the close among the drafts (-1: none), expected extent
    struct Row { int armed; int extent; int close_at; int expected; };
    const std::vector<Row> rows = {
        {1, 7, 3, 3},  // close mid-block: drafts 0..2 stay
        {1, 7, 0, 0},  // close is the first draft: no draft stays
        {1, 7, 6, 6},  // close is the last draft
        {1, 2, 4, 2},  // close past the extent: unchanged
        {1, 5, -1, 5}, // no close: unchanged
        {0, 7, 3, 7},  // not armed (option off / already answering): unchanged
        {1, 0, 0, 0},  // nothing proposed
        {1, 7, 2, 2},  // two closes: the first one counts (second at 5)
        {2, 7, -1, 0}, // opening: no draft
    };
    const int batch = static_cast<int>(rows.size());
    std::vector<std::int32_t> drafts(static_cast<std::size_t>(k * batch)), anchors, bases, extents;
    std::vector<ops::SamplingConfig> configs(rows.size());
    for (int b = 0; b < batch; ++b) {
        for (int i = 0; i < k; ++i) drafts[static_cast<std::size_t>(b * k + i)] = 1000 + 13 * b + i;
        if (rows[b].close_at >= 0) drafts[static_cast<std::size_t>(b * k + rows[b].close_at)] = kClose;
        if (b == 7) drafts[static_cast<std::size_t>(b * k + 5)] = kClose;
        anchors.push_back(500 + b);
        bases.push_back(100 * b);
        extents.push_back(rows[b].extent);
        configs[static_cast<std::size_t>(b)].temperature        = 1.0F;
        configs[static_cast<std::size_t>(b)].phase_switch_token = kClose;
        configs[static_cast<std::size_t>(b)].phase_switch_armed = rows[b].armed;
    }
    configs[5] = ops::SamplingConfig{}; // an unarmed default config: the token field is -1 and never read
    int failures = 0;
    for (const bool with_configs : {false, true}) {
        DeviceBuffer d_drafts  = to_device(drafts);
        DeviceBuffer d_anchors = to_device(anchors);
        DeviceBuffer d_bases   = to_device(bases);
        DeviceBuffer d_extents = to_device(extents);
        DeviceBuffer d_configs = to_device(configs);
        GuardedDeviceBuffer d_verify(static_cast<std::size_t>((k + 1) * batch) * sizeof(std::int32_t));
        GuardedDeviceBuffer d_positions(static_cast<std::size_t>((k + 1) * batch) * sizeof(std::int32_t));
        Tensor draft_tensor(d_drafts.p, DType::I32, {k, batch});
        Tensor anchor_tensor(d_anchors.p, DType::I32, {batch});
        Tensor base_tensor(d_bases.p, DType::I32, {batch});
        Tensor extent_tensor(d_extents.p, DType::I32, {batch});
        Tensor verify(d_verify.data(), DType::I32, {k + 1, batch});
        Tensor positions(d_positions.data(), DType::I32, {k + 1, batch});
        ops::speculative_prepare_verify_inputs(anchor_tensor, draft_tensor, base_tensor, extent_tensor, verify, positions,
                                               nullptr,
                                               with_configs ? static_cast<const ops::SamplingConfig*>(d_configs.p)
                                                            : nullptr);
        cuda_synchronize();
        std::vector<std::int32_t> want_extents, want_ids, want_positions;
        for (int b = 0; b < batch; ++b) {
            // The accept's extent is cut; the verify's shape is not: ids up to the cut are the drafts, the anchor
            // after it, and positions run sequentially over the UNCUT extent (the host stages valid columns
            // extent + 1 and RoPE frontier + min(j, extent) from it), so no two valid columns share a cache row.
            const int e = with_configs ? rows[b].expected : rows[b].extent;
            const int uncut = rows[b].extent;
            want_extents.push_back(e);
            for (int j = 0; j <= k; ++j) {
                want_ids.push_back(j == 0 ? anchors[b] : (j <= e ? drafts[static_cast<std::size_t>(b * k + j - 1)] : anchors[b]));
                want_positions.push_back(bases[b] + (j <= uncut ? j : uncut));
            }
            // The MTP verify contract over the valid columns [0, uncut]: positions strictly sequential.
            for (int j = 1; j <= uncut; ++j) {
                if (want_positions[want_positions.size() - static_cast<std::size_t>(k + 1) + static_cast<std::size_t>(j)] !=
                    bases[b] + j) {
                    std::cerr << "phase cut oracle: valid columns are not sequential\n";
                    ++failures;
                }
            }
        }
        const std::string label = with_configs ? "phase cut" : "phase cut, null configs";
        failures += verify_exact((label + " extents").c_str(), from_device<std::int32_t>(d_extents, extents.size()),
                                 want_extents);
        failures += verify_exact((label + " verify ids").c_str(), read<std::int32_t>(d_verify, want_ids.size()), want_ids);
        failures += verify_exact((label + " positions").c_str(), read<std::int32_t>(d_positions, want_positions.size()),
                                 want_positions);
        failures += verify_exact((label + " drafts unchanged").c_str(),
                                 from_device<std::int32_t>(d_drafts, drafts.size()), drafts);
    }
    return failures;
}

struct AcceptExpected {
    std::vector<std::int32_t> sampled;
    std::int32_t num_sampled;
    std::int32_t accepted;
    std::int32_t length;
    std::int32_t token;
};

AcceptExpected accept_state_oracle(const std::vector<std::int32_t>& drafts, std::int32_t accepted,
                                   std::int32_t terminal_token, std::int32_t initial_length) {
    const int k = static_cast<int>(drafts.size());
    AcceptExpected expected{
        .sampled     = std::vector<std::int32_t>(static_cast<std::size_t>(k + 1), 0),
        .num_sampled = accepted + 1,
        .accepted    = accepted,
        .length      = initial_length + accepted + 1,
        .token       = terminal_token,
    };
    for (int i = 0; i < accepted; ++i) {
        expected.sampled[static_cast<std::size_t>(i)] = drafts[static_cast<std::size_t>(i)];
    }
    expected.sampled[static_cast<std::size_t>(accepted)] = terminal_token;
    return expected;
}

int execute_accept_case(const std::string& label, const std::vector<std::int32_t>& target_tokens,
                        const std::vector<std::uint16_t>& logits_bits, int physical_rows,
                        const std::vector<std::int32_t>& drafts, std::int32_t initial_length,
                        int token_domain, ops::SamplingConfig config,
                        const std::vector<std::int32_t>& initial_token_counts,
                        const AcceptExpected& expected) {
    const int k              = static_cast<int>(drafts.size());
    DeviceBuffer d_targets   = to_device(target_tokens);
    DeviceBuffer d_logits    = to_device(logits_bits);
    DeviceBuffer d_drafts = to_device(drafts.empty() ? std::vector<std::int32_t>{0} : drafts);
    DeviceBuffer d_counts    = to_device(initial_token_counts);
    config.token_counts      = static_cast<std::int32_t*>(d_counts.p);
    DeviceBuffer d_config    = device_config(config);
    const auto config_before = from_device<std::uint8_t>(d_config, sizeof(ops::SamplingConfig));

    GuardedDeviceBuffer d_length(sizeof(std::int32_t));
    GuardedDeviceBuffer d_token(sizeof(std::int32_t));
    GuardedDeviceBuffer d_sampled(static_cast<std::size_t>(k + 1) * sizeof(std::int32_t));
    GuardedDeviceBuffer d_num(sizeof(std::int32_t));
    GuardedDeviceBuffer d_accepted(sizeof(std::int32_t));
    DeviceBuffer d_extent = to_device<std::int32_t>({k});
    initialize(d_length, std::vector<std::int32_t>{initial_length});
    initialize(d_token, std::vector<std::int32_t>{-1234567});
    d_sampled.fill(0x9d);
    initialize(d_num, std::vector<std::int32_t>{-11});
    initialize(d_accepted, std::vector<std::int32_t>{-13});

    Tensor targets(d_targets.p, DType::I32, {k + 1});
    Tensor logits(d_logits.p, DType::BF16, {physical_rows, k + 1});
    Tensor draft_tensor(d_drafts.p, DType::I32, {std::max(1, k)});
    Tensor extent(d_extent.p, DType::I32, {1});
    Tensor length(d_length.data(), DType::I32, {1});
    Tensor token(d_token.data(), DType::I32, {1});
    Tensor sampled(d_sampled.data(), DType::I32, {k + 1});
    Tensor num_sampled(d_num.data(), DType::I32, {1});
    Tensor accepted(d_accepted.data(), DType::I32, {1});
    const std::size_t workspace_bytes =
        ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(token_domain, k, k, 1, 1);
    WorkspaceArena workspace(std::max<std::size_t>(256, workspace_bytes));
    ops::speculative_accept_greedy_drafts(targets,
                                          logits,
                                          draft_tensor,
                                          extent,
                                          length,
                                          token,
                                          sampled,
                                          num_sampled,
                                          accepted,
                                          token_domain,
                                          static_cast<const ops::SamplingConfig*>(d_config.p),
                                          workspace,
                                          nullptr,
                                          k == 0);
    cuda_synchronize();

    int failures = verify_exact((label + " sampled").c_str(), read<std::int32_t>(d_sampled, k + 1),
                                expected.sampled);
    failures += verify_exact((label + " num sampled").c_str(), read<std::int32_t>(d_num, 1),
                             {expected.num_sampled});
    failures += verify_exact((label + " accepted").c_str(), read<std::int32_t>(d_accepted, 1),
                             {expected.accepted});
    failures += verify_exact((label + " length").c_str(), read<std::int32_t>(d_length, 1),
                             {expected.length});
    failures +=
        verify_exact((label + " token").c_str(), read<std::int32_t>(d_token, 1), {expected.token});

    failures +=
        verify_exact((label + " target tokens unchanged").c_str(),
                     from_device<std::int32_t>(d_targets, target_tokens.size()), target_tokens);
    failures += verify_exact((label + " logits unchanged").c_str(),
                             from_device<std::uint16_t>(d_logits, logits_bits.size()), logits_bits);
    failures += verify_exact((label + " drafts unchanged").c_str(),
                             from_device<std::int32_t>(d_drafts, drafts.size()), drafts);
    failures += verify_exact((label + " config unchanged").c_str(),
                             from_device<std::uint8_t>(d_config, sizeof(ops::SamplingConfig)),
                             config_before);

    auto expected_counts = initial_token_counts;
    if (config.temperature > 0.0f) {
        for (int i = 0; i < expected.num_sampled; ++i) {
            ++expected_counts[static_cast<std::size_t>(
                expected.sampled[static_cast<std::size_t>(i)])];
        }
    }
    failures +=
        verify_exact((label + " token counts").c_str(),
                     from_device<std::int32_t>(d_counts, expected_counts.size()), expected_counts);

    failures += d_length.verify_guards((label + " length guards").c_str());
    failures += d_token.verify_guards((label + " token guards").c_str());
    failures += d_sampled.verify_guards((label + " sampled guards").c_str());
    failures += d_num.verify_guards((label + " num guards").c_str());
    failures += d_accepted.verify_guards((label + " accepted guards").c_str());
    if (workspace.used() != 0 || workspace.peak_used() != workspace_bytes) {
        std::cerr << label << ": workspace query/execution high-water mismatch\n";
        ++failures;
    }
    return failures;
}

int greedy_accept_case(int k, int accepted_count, int token_domain = 64) {
    std::vector<std::int32_t> targets(static_cast<std::size_t>(k + 1));
    std::vector<std::int32_t> drafts(static_cast<std::size_t>(k));
    for (int i = 0; i <= k; ++i) {
        targets[static_cast<std::size_t>(i)] = 3 + 2 * i;
        if (i < k) drafts[static_cast<std::size_t>(i)] = targets[static_cast<std::size_t>(i)];
    }
    if (accepted_count < k) {
        drafts[static_cast<std::size_t>(accepted_count)] =
            targets[static_cast<std::size_t>(accepted_count)] + 1;
    }
    const std::int32_t initial_length = 200 + k;
    const auto expected               = accept_state_oracle(
        drafts, accepted_count, targets[static_cast<std::size_t>(accepted_count)], initial_length);
    std::vector<std::uint16_t> logits(static_cast<std::size_t>(token_domain) * (k + 1));
    for (std::size_t i = 0; i < logits.size(); ++i) {
        logits[i] = static_cast<std::uint16_t>(0x3f00u + (i % 127u));
    }
    std::vector<std::int32_t> token_counts(token_domain);
    for (int i = 0; i < token_domain; ++i) token_counts[static_cast<std::size_t>(i)] = i % 5;
    return execute_accept_case("speculative greedy K=" + std::to_string(k) +
                                   " A=" + std::to_string(accepted_count),
                               targets, logits, token_domain, drafts, initial_length, token_domain,
                               ops::SamplingConfig{}, token_counts, expected);
}

int deterministic_sampling_case() {
    constexpr int physical_rows = 248320;
    constexpr int token_domain  = 248077;
    constexpr int k             = 5;
    constexpr int accepted      = 2;
    const std::vector<std::int32_t> drafts{17, 7919, 65537, 131071, 200003};
    std::vector<std::int32_t> targets(static_cast<std::size_t>(k + 1));
    for (int i = 0; i <= k; ++i) targets[static_cast<std::size_t>(i)] = 101 + i;
    constexpr std::int32_t correction = 150001;

    std::vector<float> logits(static_cast<std::size_t>(physical_rows) * (k + 1), -20.0f);
    for (int col = 0; col <= k; ++col) {
        const std::size_t base = static_cast<std::size_t>(col) * physical_rows;
        const int winner =
            col < accepted ? drafts[static_cast<std::size_t>(col)] : correction + col - accepted;
        logits[base + static_cast<std::size_t>(winner)] = 20.0f;
        logits[base + token_domain]                     = 100.0f;
        logits[base + physical_rows - 1]                = 200.0f;
    }
    round_to_bf16(logits);
    std::vector<std::uint16_t> logits_bits(logits.size());
    for (std::size_t i = 0; i < logits.size(); ++i) logits_bits[i] = f32_to_bf16(logits[i]);

    const std::int32_t initial_length = 4093;
    const auto expected = accept_state_oracle(drafts, accepted, correction, initial_length);
    std::vector<std::int32_t> token_counts(token_domain, 0);
    token_counts[static_cast<std::size_t>(drafts[0])]  = 3;
    token_counts[static_cast<std::size_t>(drafts[1])]  = 5;
    token_counts[static_cast<std::size_t>(correction)] = 7;

    ops::SamplingConfig config{};
    config.temperature = 1.0f;
    config.top_k       = 1;
    config.top_p       = 0.9f;
    config.min_p       = 0.5f;
    config.seed        = 0x123456789abcdef0ull;
    return execute_accept_case("speculative sampling deterministic support", targets, logits_bits,
                               physical_rows, drafts, initial_length, token_domain, config,
                               token_counts, expected);
}

int constrained_sampling_columns_case(int domain = 257) {
    constexpr int k = 3;
    const int words = (domain + 31) / 32;
    const std::vector<int32_t> drafts{71, 143, 199};
    const std::vector<int32_t> winners{71, 143, 211, 255};
    std::vector<int32_t> masks(words * (k + 1), 0);
    for (int col = 0; col <= k; ++col) {
        masks[col * words + winners[col] / 32] = static_cast<int32_t>(1U << (winners[col] % 32));
    }
    auto d_masks = to_device(masks);
    const std::vector<uint16_t> logits(domain * (k + 1), f32_to_bf16(0.0F));
    int failures = 0;
    for (int top_k : {0, 1, 64}) {
        ops::SamplingConfig config;
        config.temperature = 1.0F;
        config.top_k = top_k;
        config.top_p = 0.8F;
        config.token_bitmask = static_cast<const int32_t*>(d_masks.p);
        config.token_bitmask_stride = words;
        failures += execute_accept_case("speculative per-column mask k=" + std::to_string(top_k),
            winners, logits, domain, drafts, 100, domain, config, std::vector<int32_t>(domain, 0),
            accept_state_oracle(drafts, 2, 211, 100));
    }
    return failures;
}

int batched_sampling_workspace_stride_case(int token_domain = 257, int first_k = 1, int second_k = 1) {
    const int physical_rows = token_domain;
    constexpr int k             = 3;
    constexpr int batch         = 2;
    constexpr int columns       = k + 1;

    const std::vector<std::int32_t> drafts{10, 11, 12, 30, 31, 32};
    const std::vector<std::int32_t> winners{10, 20, 21, 22, 30, 31, 32, 33};
    std::vector<std::uint16_t> logits(static_cast<std::size_t>(physical_rows) * columns * batch,
                                      f32_to_bf16(-20.0f));
    for (int row = 0; row < batch; ++row) {
        for (int col = 0; col < columns; ++col) {
            const std::size_t base =
                (static_cast<std::size_t>(row) * columns + col) * physical_rows;
            logits[base + static_cast<std::size_t>(winners[row * columns + col])] =
                f32_to_bf16(20.0f);
        }
    }

    DeviceBuffer d_targets = to_device(winners);
    DeviceBuffer d_logits  = to_device(logits);
    DeviceBuffer d_drafts  = to_device(drafts);
    DeviceBuffer d_extents = to_device<std::int32_t>({k, k});
    DeviceBuffer d_lengths = to_device<std::int32_t>({100, 200});
    DeviceBuffer d_anchors = to_device<std::int32_t>({-1, -1});
    DeviceBuffer d_licensed(static_cast<std::size_t>(columns) * batch * sizeof(std::int32_t));
    DeviceBuffer d_counts(static_cast<std::size_t>(batch) * sizeof(std::int32_t));
    DeviceBuffer d_accepted(static_cast<std::size_t>(batch) * sizeof(std::int32_t));

    ops::SamplingConfig config{};
    config.temperature = 1.0f;
    config.top_k       = 1;
    std::vector<ops::SamplingConfig> configs{config, config};
    configs[0].top_k = first_k;
    configs[1].top_k = second_k;
    for (auto& item : configs) { item.top_p = 0.8F; item.min_p = 0.5F; }
    DeviceBuffer d_configs = to_device(configs);

    Tensor targets(d_targets.p, DType::I32, {columns, batch});
    Tensor logits_tensor(d_logits.p, DType::BF16, {physical_rows, columns, batch});
    Tensor draft_tensor(d_drafts.p, DType::I32, {k, batch});
    Tensor extents(d_extents.p, DType::I32, {batch});
    Tensor lengths(d_lengths.p, DType::I32, {batch});
    Tensor anchors(d_anchors.p, DType::I32, {batch});
    Tensor licensed(d_licensed.p, DType::I32, {columns, batch});
    Tensor counts(d_counts.p, DType::I32, {batch});
    Tensor accepted(d_accepted.p, DType::I32, {batch});
    const std::size_t workspace_bytes =
        ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(token_domain, k, k, batch,
                                                                       batch);
    WorkspaceArena workspace(workspace_bytes);
    ops::speculative_accept_greedy_drafts(
        targets, logits_tensor, draft_tensor, extents, lengths, anchors, licensed, counts, accepted,
        token_domain, static_cast<const ops::SamplingConfig*>(d_configs.p), workspace, nullptr);
    cuda_synchronize();

    int failures = verify_exact("speculative sampling B=2 licensed",
                                from_device<std::int32_t>(d_licensed, columns * batch),
                                {10, 20, 0, 0, 30, 31, 32, 33});
    failures += verify_exact("speculative sampling B=2 counts",
                             from_device<std::int32_t>(d_counts, batch), {2, 4});
    failures += verify_exact("speculative sampling B=2 accepted",
                             from_device<std::int32_t>(d_accepted, batch), {1, 3});
    failures += verify_exact("speculative sampling B=2 lengths",
                             from_device<std::int32_t>(d_lengths, batch), {102, 204});
    failures += verify_exact("speculative sampling B=2 anchors",
                             from_device<std::int32_t>(d_anchors, batch), {20, 33});
    return failures;
}

int large_chunk_topk_pruning_cases() {
    int failures = 0;
    {
        // Exercises uint4 BF16 path, sub-tile skip, tiny sort, and >512 overflow merge inside 8192 chunks.
        constexpr int domain = 16400; // divisible by 8 -> aligned uint4 loads per column
        constexpr int k      = 3;
        const std::vector<std::int32_t> drafts{12000, 6145, 9999};
        const std::vector<std::int32_t> targets{12000, 6145, 2700, 12345};
        std::vector<float> logits(static_cast<std::size_t>(domain) * (k + 1), -10.0F);
        for (int col = 0; col <= k; ++col) {
            const std::size_t base = static_cast<std::size_t>(col) * domain;
            if (col == 0) {
                for (int i = 4096; i < 4160; ++i) { logits[base + i] = -2.0F; }
                for (int i = 6144; i < 8192; ++i) { logits[base + i] = -20.0F; }
            } else if (col == 2) {
                for (int i = 2048; i < 2648; ++i) { logits[base + i] = 5.0F; }
            }
            logits[base + static_cast<std::size_t>(targets[col])] = 20.0F;
        }
        std::vector<std::uint16_t> logits_bits(logits.size());
        for (std::size_t i = 0; i < logits.size(); ++i) { logits_bits[i] = f32_to_bf16(logits[i]); }
        for (const int top_k : {20, 64}) {
            ops::SamplingConfig config{};
            config.temperature = 0.05F;
            config.top_k       = top_k;
            config.top_p       = 0.95F;
            config.seed        = 0xCAFEBABE1234ULL;
            failures += execute_accept_case(
                "8192-chunk subtile pruning k=" + std::to_string(top_k), targets, logits_bits,
                domain, drafts, 1000, domain, config, std::vector<std::int32_t>(domain, 0),
                accept_state_oracle(drafts, 2, 2700, 1000));
        }
    }
    {
        // Exercises spec_groups > 1 (domain > 32 * 8192 = 262144) multi-group reduction.
        constexpr int domain = 262145;
        constexpr int k      = 2;
        const std::vector<std::int32_t> drafts{262140, 262144};
        const std::vector<std::int32_t> targets{262140, 100, 101};
        std::vector<std::uint16_t> logits_bits(static_cast<std::size_t>(domain) * (k + 1),
                                               f32_to_bf16(-20.0F));
        for (int col = 0; col <= k; ++col) {
            logits_bits[static_cast<std::size_t>(col) * domain +
                        static_cast<std::size_t>(targets[col])] = f32_to_bf16(20.0F);
        }
        ops::SamplingConfig config{};
        config.temperature = 0.05F;
        config.top_k       = 20;
        config.top_p       = 0.95F;
        config.seed        = 0xBEEF0011ULL;
        failures += execute_accept_case(
            "multi-group 8192-chunk spec_groups>1", targets, logits_bits, domain, drafts, 50,
            domain, config, std::vector<std::int32_t>(domain, 0),
            accept_state_oracle(drafts, 1, 100, 50));
    }
    return failures;
}

int wide_speculative_distribution_case() {
    constexpr int domain = 4099, batch = 512, iterations = 32;
    std::vector<uint16_t> host_logits(domain * 2 * batch, f32_to_bf16(0.0F));
    for (int col = 0; col < 2 * batch; ++col) { host_logits[col * domain] = f32_to_bf16(7.0F); }
    auto d_logits = to_device(host_logits);
    auto d_drafts = to_device(std::vector<int32_t>(batch, 0));
    auto d_extents = to_device(std::vector<int32_t>(batch, 1));
    auto d_lengths = to_device(std::vector<int32_t>(batch, 100));
    auto d_anchors = to_device(std::vector<int32_t>(batch, 0));
    auto d_targets = to_device(std::vector<int32_t>(2 * batch, 0));
    DeviceBuffer d_tokens(2 * batch * sizeof(int32_t)), d_counts(batch * sizeof(int32_t)), d_accepted(batch * sizeof(int32_t));
    std::vector<ops::SamplingConfig> configs(batch);
    for (int row = 0; row < batch; ++row) {
        configs[row].temperature = 1.0F;
        configs[row].top_p = 0.75F;
        configs[row].seed = 77123 + row;
    }
    auto d_configs = to_device(configs);
    Tensor logits(d_logits.p, DType::BF16, {domain, 2, batch}), targets(d_targets.p, DType::I32, {2, batch});
    Tensor drafts(d_drafts.p, DType::I32, {1, batch}), extents(d_extents.p, DType::I32, {batch});
    Tensor lengths(d_lengths.p, DType::I32, {batch}), anchors(d_anchors.p, DType::I32, {batch});
    Tensor tokens(d_tokens.p, DType::I32, {2, batch}), counts(d_counts.p, DType::I32, {batch}), accepted(d_accepted.p, DType::I32, {batch});
    WorkspaceArena workspace(ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(domain, 1, 1, batch, batch));
    const double largest = std::exp(7.0);
    const int support = 1 + static_cast<int>(std::ceil(0.75 * (largest + domain - 1) - largest));
    const double normalizer = largest + support - 1;
    int zero_count = 0, tail_count = 0;
    for (int iteration = 0; iteration < iterations; ++iteration) {
        ops::speculative_accept_greedy_drafts(targets, logits, drafts, extents, lengths, anchors,
            tokens, counts, accepted, domain, static_cast<const ops::SamplingConfig*>(d_configs.p), workspace, nullptr);
        cuda_synchronize();
        const auto sampled = from_device<int32_t>(d_tokens, batch * 2);
        const auto accepted_values = from_device<int32_t>(d_accepted, batch);
        const auto count_values = from_device<int32_t>(d_counts, batch);
        for (int row = 0; row < batch; ++row) {
            const int first = sampled[row * 2];
            if (first < 0 || first >= support || accepted_values[row] != int(first == 0) || count_values[row] != 1 + accepted_values[row]) { return 1; }
            zero_count += first == 0;
            tail_count += first >= ops::kSamplerSortTile;
        }
    }
    const double samples = batch * iterations;
    const auto agrees = [&](int observed, double expected) {
        return std::abs(observed / samples - expected) < 7 * std::sqrt(expected * (1 - expected) / samples) + 2 / samples;
    };
    if (!agrees(zero_count, largest / normalizer) ||
        !agrees(tail_count, (support - ops::kSamplerSortTile) / normalizer)) {
        std::cerr << "wide speculative acceptance/residual distribution mismatch\n";
        return 1;
    }
    std::cout << "wide speculative acceptance/residual distribution: PASS\n";
    return 0;
}

int select_hidden_case(int rows, int columns, int accepted_value) {
    std::vector<std::uint16_t> hidden(static_cast<std::size_t>(rows) * columns);
    for (int col = 0; col < columns; ++col) {
        for (int row = 0; row < rows; ++row) {
            hidden[static_cast<std::size_t>(col) * rows + row] =
                static_cast<std::uint16_t>(0x0100u + ((col * 257 + row * 13) & 0x7fffu));
        }
    }
    std::vector<std::uint16_t> expected(static_cast<std::size_t>(rows));
    std::copy_n(hidden.begin() + static_cast<std::ptrdiff_t>(accepted_value) * rows, rows,
                expected.begin());

    DeviceBuffer d_hidden   = to_device(hidden);
    DeviceBuffer d_accepted = to_device<std::int32_t>({accepted_value});
    GuardedDeviceBuffer d_out(static_cast<std::size_t>(rows) * sizeof(std::uint16_t));
    d_out.fill(0xcd);
    Tensor hidden_tensor(d_hidden.p, DType::BF16, {rows, columns});
    Tensor accepted(d_accepted.p, DType::I32, {1});
    Tensor out(d_out.data(), DType::BF16, {rows, 1});
    ops::speculative_select_accepted_hidden(hidden_tensor, accepted, out, nullptr);
    cuda_synchronize();

    const std::string label =
        "speculative select D=" + std::to_string(rows) + " A=" + std::to_string(accepted_value);
    int failures = verify_exact((label + " output").c_str(),
                                read<std::uint16_t>(d_out, expected.size()), expected);
    failures += verify_exact((label + " hidden unchanged").c_str(),
                             from_device<std::uint16_t>(d_hidden, hidden.size()), hidden);
    failures += verify_exact((label + " accepted unchanged").c_str(),
                             from_device<std::int32_t>(d_accepted, 1), {accepted_value});
    failures += d_out.verify_guards((label + " output guards").c_str());
    return failures;
}

int remap_case(int token_count) {
    constexpr int map_size = 131072;
    std::vector<std::int32_t> id_map(map_size);
    for (int i = 0; i < map_size; ++i) {
        const auto value                    = 65537u * static_cast<std::uint32_t>(i) + 17u;
        id_map[static_cast<std::size_t>(i)] = static_cast<std::int32_t>(value & (map_size - 1u));
    }
    std::vector<std::int32_t> proposals(static_cast<std::size_t>(token_count));
    for (int i = 0; i < token_count; ++i) {
        proposals[static_cast<std::size_t>(i)] =
            i == 0 ? 0 : (i == token_count - 1 ? map_size - 1 : (7919 * i) & (map_size - 1));
    }
    std::vector<std::int32_t> expected(proposals.size());
    for (std::size_t i = 0; i < proposals.size(); ++i) {
        expected[i] = id_map[static_cast<std::size_t>(proposals[i])];
    }

    DeviceBuffer d_map = to_device(id_map);
    GuardedDeviceBuffer d_proposals(proposals.size() * sizeof(std::int32_t));
    initialize(d_proposals, proposals);
    Tensor proposal_tensor(d_proposals.data(), DType::I32, {token_count});
    ops::proposal_remap_token_ids(proposal_tensor, static_cast<const std::int32_t*>(d_map.p),
                                  map_size, nullptr);
    cuda_synchronize();

    const std::string label = "proposal remap T=" + std::to_string(token_count);
    int failures            = verify_exact((label + " in-place output").c_str(),
                                           read<std::int32_t>(d_proposals, proposals.size()), expected);
    failures += verify_exact((label + " map unchanged").c_str(),
                             from_device<std::int32_t>(d_map, id_map.size()), id_map);
    failures += d_proposals.verify_guards((label + " guards").c_str());
    return failures;
}

constexpr ReductionCriterion kTreeGdnCriterion{
    /*relative_l2*/ 1.5e-2,
    /*gross_absolute*/ 2.5e-2,
    /*gross_relative_to_max_reference*/ 1.5e-2,
};

constexpr ReductionCriterion kTreeAttnBf16Criterion{
    /*relative_l2*/ 5.0e-3,
    /*gross_absolute*/ 1.0e-2,
    /*gross_relative_to_max_reference*/ 1.0e-2,
};

constexpr ReductionCriterion kTreeAttnQuantCriterion{
    /*relative_l2*/ 5.0e-2,
    /*gross_absolute*/ 3.5e-2,
    /*gross_relative_to_max_reference*/ 3.5e-2,
};

constexpr ReductionCriterion kTreeAttnNvfp4Criterion{
    /*relative_l2*/ 6.0e-2,
    /*gross_absolute*/ 5.0e-2,
    /*gross_relative_to_max_reference*/ 5.0e-2,
};

std::vector<int> extract_tree_path(const std::vector<std::int8_t>& parents, int node) {
    std::vector<int> rev;
    int cur = node;
    while (cur >= 0) {
        rev.push_back(cur);
        cur = static_cast<int>(parents[static_cast<std::size_t>(cur)]);
    }
    std::reverse(rev.begin(), rev.end());
    return rev;
}

std::vector<std::uint32_t> build_ancestor_masks(const std::vector<std::int8_t>& parents) {
    const int n = static_cast<int>(parents.size());
    std::vector<std::uint32_t> masks(static_cast<std::size_t>(n), 0u);
    for (int i = 0; i < n; ++i) {
        std::uint32_t mask = (i < 32) ? (std::uint32_t{1u} << i) : 0u;
        const int p        = static_cast<int>(parents[static_cast<std::size_t>(i)]);
        if (p >= 0) { mask |= masks[static_cast<std::size_t>(p)]; }
        masks[static_cast<std::size_t>(i)] = mask;
    }
    return masks;
}

int verify_coupled_tree_parity(const std::string& label, std::int32_t domain,
                               std::int32_t physical_rows, const std::vector<std::int32_t>& ids,
                               const std::vector<std::int8_t>& parents,
                               const std::vector<std::int8_t>& depths, std::int32_t tree_count_val,
                               std::int32_t initial_length,
                               const std::vector<std::int32_t>& initial_counts,
                               ops::SamplingConfig cfg,
                               const std::vector<std::uint16_t>& logits_bits) {
    const std::int32_t M = static_cast<std::int32_t>(ids.size());
    cfg.speculative_coupled = 1;

    DeviceBuffer d_ids       = to_device(ids);
    DeviceBuffer d_parents   = to_device(parents);
    DeviceBuffer d_depths    = to_device(depths);
    DeviceBuffer d_count     = to_device<std::int32_t>({tree_count_val});
    DeviceBuffer d_win_nodes = to_device(std::vector<std::int32_t>(M, -1));
    DeviceBuffer d_win_leaf  = to_device<std::int32_t>({-1});

    DeviceBuffer d_targets = to_device(std::vector<std::int32_t>(M, 0));
    DeviceBuffer d_logits  = to_device(logits_bits);
    DeviceBuffer d_extents = to_device<std::int32_t>({tree_count_val - 1});
    DeviceBuffer d_lengths = to_device<std::int32_t>({initial_length});
    DeviceBuffer d_anchors = to_device<std::int32_t>({ids[0]});
    DeviceBuffer d_lic     = to_device(std::vector<std::int32_t>(M, -1));
    DeviceBuffer d_lic_cnt = to_device<std::int32_t>({0});
    DeviceBuffer d_acc     = to_device<std::int32_t>({-1});

    DeviceBuffer d_tree_counts = to_device(initial_counts);
    DeviceBuffer d_ref_counts  = to_device(initial_counts);
    ops::SamplingConfig tree_cfg = cfg;
    tree_cfg.token_counts        = initial_counts.empty()
                                       ? nullptr
                                       : static_cast<std::int32_t*>(d_tree_counts.p);
    DeviceBuffer d_tree_cfg      = to_device<ops::SamplingConfig>({tree_cfg});

    ops::SamplingConfig ref_cfg = cfg;
    ref_cfg.speculative_coupled = 0;
    ref_cfg.token_counts        = initial_counts.empty()
                                      ? nullptr
                                      : static_cast<std::int32_t*>(d_ref_counts.p);
    DeviceBuffer d_ref_cfg      = to_device<ops::SamplingConfig>({ref_cfg});

    ops::SpeculativeTreeSpec tree_spec;
    tree_spec.tree_ids      = static_cast<const std::int32_t*>(d_ids.p);
    tree_spec.tree_parents  = static_cast<const std::int8_t*>(d_parents.p);
    tree_spec.tree_depths   = static_cast<const std::int8_t*>(d_depths.p);
    tree_spec.tree_count    = static_cast<const std::int32_t*>(d_count.p);
    tree_spec.max_nodes     = M;
    tree_spec.winning_nodes = static_cast<std::int32_t*>(d_win_nodes.p);
    tree_spec.winning_leaf  = static_cast<std::int32_t*>(d_win_leaf.p);

    const std::size_t ws_bytes = ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(
        domain, M - 1, M - 1, 1, 1, /*split_routes=*/true);
    const std::size_t ref_ws_bytes = ops::sampling_workspace_capacity_bytes(domain, 1, 1);
    WorkspaceArena workspace(std::max<std::size_t>({256, ws_bytes, ref_ws_bytes}));

    Tensor t_targets(d_targets.p, DType::I32, {M, 1});
    Tensor t_logits(d_logits.p, DType::BF16, {physical_rows, M, 1});
    Tensor t_extents(d_extents.p, DType::I32, {1});
    Tensor t_lengths(d_lengths.p, DType::I32, {1});
    Tensor t_anchors(d_anchors.p, DType::I32, {1});
    Tensor t_lic(d_lic.p, DType::I32, {M, 1});
    Tensor t_lic_cnt(d_lic_cnt.p, DType::I32, {1});
    Tensor t_acc(d_acc.p, DType::I32, {1});

    ops::speculative_accept_tree_drafts(
        tree_spec, t_targets, t_logits, t_extents, t_lengths, t_anchors, t_lic, t_lic_cnt, t_acc,
        domain, static_cast<const ops::SamplingConfig*>(d_tree_cfg.p), workspace, nullptr);
    cuda_synchronize();

    const int accepted   = from_device<std::int32_t>(d_acc, 1)[0];
    const int lic_count  = from_device<std::int32_t>(d_lic_cnt, 1)[0];
    const int new_length = from_device<std::int32_t>(d_lengths, 1)[0];
    const int anchor_out = from_device<std::int32_t>(d_anchors, 1)[0];
    const int win_leaf   = from_device<std::int32_t>(d_win_leaf, 1)[0];
    const auto win_nodes = from_device<std::int32_t>(d_win_nodes, M);
    const auto licensed  = from_device<std::int32_t>(d_lic, M);

    int failures = 0;
    if (accepted < 0 || accepted >= tree_count_val || lic_count != accepted + 1 ||
        new_length != initial_length + lic_count || win_nodes[0] != 0 ||
        win_leaf != win_nodes[accepted] || anchor_out != licensed[accepted]) {
        std::cerr << label << ": structural invariant failed acc=" << accepted
                  << " lic=" << lic_count << " leaf=" << win_leaf << '\n';
        return 1;
    }

    DeviceBuffer d_ref_out(sizeof(std::int32_t));
    DeviceBuffer d_ref_pos(sizeof(std::int32_t));
    for (int step = 0; step <= accepted; ++step) {
        const int u = win_nodes[static_cast<std::size_t>(step)];
        if (u < 0 || u >= tree_count_val) {
            std::cerr << label << ": invalid winning node index " << u << '\n';
            return 1;
        }
        if (step > 0 &&
            (parents[static_cast<std::size_t>(u)] !=
                 win_nodes[static_cast<std::size_t>(step - 1)] ||
             ids[static_cast<std::size_t>(u)] != licensed[static_cast<std::size_t>(step - 1)])) {
            std::cerr << label << ": broken tree parent/token link at step " << step << '\n';
            return 1;
        }
        const std::int32_t lpos =
            initial_length + static_cast<std::int32_t>(depths[static_cast<std::size_t>(u)]);
        cuda_check(cudaMemcpy(d_ref_pos.p, &lpos, sizeof(std::int32_t), cudaMemcpyHostToDevice),
                   "copy coupled ref pos");
        const auto* col_ptr = static_cast<const std::uint16_t*>(d_logits.p) +
                              static_cast<std::size_t>(u) * static_cast<std::size_t>(physical_rows);
        Tensor col_logits(const_cast<std::uint16_t*>(col_ptr), DType::BF16, {physical_rows, 1});
        Tensor ref_out(d_ref_out.p, DType::I32, {1});
        Tensor ref_pos(d_ref_pos.p, DType::I32, {1});
        ops::sample(col_logits, ref_out, domain,
                    static_cast<const ops::SamplingConfig*>(d_ref_cfg.p), ref_pos,
                    ops::kSamplePurposeDecode, workspace, nullptr);
        cuda_synchronize();
        const std::int32_t got_ref = from_device<std::int32_t>(d_ref_out, 1)[0];
        if (got_ref != licensed[static_cast<std::size_t>(step)]) {
            std::cerr << label << ": coupled parity mismatch at step=" << step << " node=" << u
                      << " got_tree=" << licensed[static_cast<std::size_t>(step)]
                      << " want_sample=" << got_ref << '\n';
            ++failures;
        }
    }
    if (!initial_counts.empty()) {
        failures += verify_exact(
            (label + " token_counts parity").c_str(),
            from_device<std::int32_t>(d_tree_counts, initial_counts.size()),
            from_device<std::int32_t>(d_ref_counts, initial_counts.size()));
    }
    return failures;
}

int tree_prepare_and_accept_cases() {
    int failures = 0;

    // 1. speculative_prepare_tree_positions
    {
        const std::vector<std::int8_t> depths{0, 1, 2, 3, 1, 2, 1, 2, 1, 2, 3, 4};
        constexpr int M = 12;
        DeviceBuffer d_depths    = to_device(depths);
        DeviceBuffer d_base_c    = to_device<std::int32_t>({100});
        DeviceBuffer d_base_r    = to_device<std::int32_t>({130});
        GuardedDeviceBuffer d_cpos(M * sizeof(std::int32_t));
        GuardedDeviceBuffer d_rpos(M * sizeof(std::int32_t));
        GuardedDeviceBuffer d_comp(M * sizeof(std::int32_t));

        Tensor t_depths(d_depths.p, DType::I8, {M});
        Tensor t_base_c(d_base_c.p, DType::I32, {1});
        Tensor t_base_r(d_base_r.p, DType::I32, {1});
        Tensor t_cpos(d_cpos.data(), DType::I32, {M, 1});
        Tensor t_rpos(d_rpos.data(), DType::I32, {M, 1});
        Tensor t_comp(d_comp.data(), DType::I32, {M, 1});

        ops::speculative_prepare_tree_positions(t_depths, t_base_c, t_cpos, t_rpos, nullptr,
                                                &t_base_r, &t_comp);
        cuda_synchronize();

        std::vector<std::int32_t> want_c(M), want_r(M), want_comp(M);
        for (int i = 0; i < M; ++i) {
            want_c[i]    = 100 + i;
            want_r[i]    = 130 + depths[i];
            want_comp[i] = 130 + i;
        }
        failures += verify_exact("tree_pos cache", read<std::int32_t>(d_cpos, M), want_c);
        failures += verify_exact("tree_pos rope", read<std::int32_t>(d_rpos, M), want_r);
        failures += verify_exact("tree_pos compact", read<std::int32_t>(d_comp, M), want_comp);
        failures += d_cpos.verify_guards("tree_pos cache guards");
        failures += d_rpos.verify_guards("tree_pos rope guards");
        failures += d_comp.verify_guards("tree_pos compact guards");

        ops::speculative_prepare_tree_positions(t_depths, t_base_c, t_cpos, t_rpos, nullptr);
        cuda_synchronize();
        for (int i = 0; i < M; ++i) { want_r[i] = 100 + depths[i]; }
        failures += verify_exact("tree_pos rope default", read<std::int32_t>(d_rpos, M), want_r);
    }

    // 2. Multi-branch deterministic structural accept + dynamic tree_count clamp + TLS context
    {
        constexpr int M      = 10;
        constexpr int domain = 256;
        const std::vector<std::int32_t> ids{50, 10, 11, 12, 20, 21, 30, 31, 32, 33};
        const std::vector<std::int8_t> parents{-1, 0, 1, 2, 0, 4, 0, 6, 7, 8};
        const std::vector<std::int8_t> depths{0, 1, 2, 3, 1, 2, 1, 2, 3, 4};

        auto run_struct = [&](const std::string& label, const std::vector<std::int32_t>& targets,
                              int active_n, int want_acc,
                              const std::vector<std::int32_t>& want_lic,
                              const std::vector<std::int32_t>& want_win_prefix) {
            DeviceBuffer d_ids       = to_device(ids);
            DeviceBuffer d_parents   = to_device(parents);
            DeviceBuffer d_depths    = to_device(depths);
            DeviceBuffer d_cnt       = to_device<std::int32_t>({active_n});
            DeviceBuffer d_win_nodes = to_device(std::vector<std::int32_t>(M, -1));
            DeviceBuffer d_win_leaf  = to_device<std::int32_t>({-1});

            std::vector<std::uint16_t> logits(static_cast<std::size_t>(domain) * M,
                                              f32_to_bf16(-10.0F));
            for (int c = 0; c < M; ++c) {
                logits[static_cast<std::size_t>(c) * domain +
                       static_cast<std::size_t>(targets[c])] = f32_to_bf16(20.0F);
            }
            DeviceBuffer d_targets = to_device(targets);
            DeviceBuffer d_logits  = to_device(logits);
            DeviceBuffer d_extents = to_device<std::int32_t>({M - 1});
            DeviceBuffer d_lengths = to_device<std::int32_t>({500});
            DeviceBuffer d_anchors = to_device<std::int32_t>({ids[0]});
            DeviceBuffer d_lic     = to_device(std::vector<std::int32_t>(M, -1));
            DeviceBuffer d_lic_cnt = to_device<std::int32_t>({0});
            DeviceBuffer d_acc     = to_device<std::int32_t>({-1});
            DeviceBuffer d_cfg     = to_device<ops::SamplingConfig>({ops::SamplingConfig{}});

            ops::SpeculativeTreeSpec spec{
                static_cast<const std::int32_t*>(d_ids.p),
                static_cast<const std::int8_t*>(d_parents.p),
                static_cast<const std::int8_t*>(d_depths.p),
                static_cast<const std::int32_t*>(d_cnt.p),
                M,
                static_cast<std::int32_t*>(d_win_nodes.p),
                static_cast<std::int32_t*>(d_win_leaf.p),
            };
            WorkspaceArena ws(std::max<std::size_t>(
                256, ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(
                         domain, M - 1, M - 1, 1, 1, true)));
            Tensor t_targets(d_targets.p, DType::I32, {M, 1});
            Tensor t_logits(d_logits.p, DType::BF16, {domain, M, 1});
            Tensor t_extents(d_extents.p, DType::I32, {1});
            Tensor t_lengths(d_lengths.p, DType::I32, {1});
            Tensor t_anchors(d_anchors.p, DType::I32, {1});
            Tensor t_lic(d_lic.p, DType::I32, {M, 1});
            Tensor t_lic_cnt(d_lic_cnt.p, DType::I32, {1});
            Tensor t_acc(d_acc.p, DType::I32, {1});

            ops::speculative_accept_tree_drafts(
                spec, t_targets, t_logits, t_extents, t_lengths, t_anchors, t_lic, t_lic_cnt, t_acc,
                domain, static_cast<const ops::SamplingConfig*>(d_cfg.p), ws, nullptr);
            cuda_synchronize();

            int f = 0;
            f += verify_exact((label + " acc").c_str(), from_device<std::int32_t>(d_acc, 1),
                              {want_acc});
            f += verify_exact((label + " lic_cnt").c_str(), from_device<std::int32_t>(d_lic_cnt, 1),
                              {want_acc + 1});
            f += verify_exact((label + " length").c_str(), from_device<std::int32_t>(d_lengths, 1),
                              {500 + want_acc + 1});
            f += verify_exact((label + " anchor").c_str(), from_device<std::int32_t>(d_anchors, 1),
                              {want_lic.back()});
            f += verify_exact((label + " leaf").c_str(), from_device<std::int32_t>(d_win_leaf, 1),
                              {want_win_prefix.back()});
            auto got_lic = from_device<std::int32_t>(d_lic, want_lic.size());
            f += verify_exact((label + " licensed").c_str(), got_lic, want_lic);
            auto got_win = from_device<std::int32_t>(d_win_nodes, want_win_prefix.size());
            f += verify_exact((label + " win_nodes").c_str(), got_win, want_win_prefix);

            // Also verify ScopedSpeculativeTreeContext + speculative_select_accepted_hidden
            constexpr int D = 64;
            std::vector<std::uint16_t> h_hidden(static_cast<std::size_t>(D) * M);
            for (int c = 0; c < M; ++c) {
                for (int r = 0; r < D; ++r) {
                    h_hidden[static_cast<std::size_t>(c) * D + r] =
                        static_cast<std::uint16_t>(0x3c00u + c * 17 + r);
                }
            }
            DeviceBuffer d_hidden = to_device(h_hidden);
            DeviceBuffer d_sel_out(D * sizeof(std::uint16_t));
            DeviceBuffer d_drafts = to_device(std::vector<std::int32_t>(ids.begin() + 1, ids.end()));
            DeviceBuffer d_lengths2 = to_device<std::int32_t>({500});
            DeviceBuffer d_anchors2 = to_device<std::int32_t>({ids[0]});
            DeviceBuffer d_lic2     = to_device(std::vector<std::int32_t>(M, -1));
            DeviceBuffer d_lic_cnt2 = to_device<std::int32_t>({0});
            DeviceBuffer d_acc2     = to_device<std::int32_t>({-1});
            DeviceBuffer d_win2     = to_device(std::vector<std::int32_t>(M, -1));
            DeviceBuffer d_leaf2    = to_device<std::int32_t>({-1});
            spec.winning_nodes      = static_cast<std::int32_t*>(d_win2.p);
            spec.winning_leaf       = static_cast<std::int32_t*>(d_leaf2.p);

            Tensor t_drafts(d_drafts.p, DType::I32, {M - 1, 1});
            Tensor t_len2(d_lengths2.p, DType::I32, {1});
            Tensor t_anc2(d_anchors2.p, DType::I32, {1});
            Tensor t_lic2(d_lic2.p, DType::I32, {M, 1});
            Tensor t_lc2(d_lic_cnt2.p, DType::I32, {1});
            Tensor t_acc2(d_acc2.p, DType::I32, {1});
            Tensor t_hid(d_hidden.p, DType::BF16, {D, M});
            Tensor t_sel_out(d_sel_out.p, DType::BF16, {D, 1});
            {
                ops::ScopedSpeculativeTreeContext tls(&spec, d_hidden.p, d_acc2.p);
                ops::speculative_accept_greedy_drafts(
                    t_targets, t_logits, t_drafts, t_extents, t_len2, t_anc2, t_lic2, t_lc2,
                    t_acc2, domain, static_cast<const ops::SamplingConfig*>(d_cfg.p), ws, nullptr);
                ops::speculative_select_accepted_hidden(t_hid, t_acc2, t_sel_out, nullptr);
            }
            cuda_synchronize();
            const int chosen_col = want_win_prefix.back();
            std::vector<std::uint16_t> want_hid(
                h_hidden.begin() + static_cast<std::ptrdiff_t>(chosen_col) * D,
                h_hidden.begin() + static_cast<std::ptrdiff_t>(chosen_col + 1) * D);
            f += verify_exact((label + " TLS leaf").c_str(), from_device<std::int32_t>(d_leaf2, 1),
                              {chosen_col});
            f += verify_exact((label + " TLS hidden").c_str(),
                              from_device<std::uint16_t>(d_sel_out, D), want_hid);
            return f;
        };

        failures += run_struct("tree spine accept", {10, 11, 12, 99, 0, 0, 0, 0, 0, 0}, M, 3,
                               {10, 11, 12, 99}, {0, 1, 2, 3});
        failures += run_struct("tree secondary branch", {20, 0, 0, 0, 21, 88, 0, 0, 0, 0}, M, 2,
                               {20, 21, 88}, {0, 4, 5});
        failures += run_struct("tree tertiary branch", {30, 0, 0, 0, 0, 0, 31, 32, 33, 77}, M, 4,
                               {30, 31, 32, 33, 77}, {0, 6, 7, 8, 9});
        failures += run_struct("tree root miss", {44, 11, 12, 99, 21, 88, 31, 32, 33, 77}, M, 0,
                               {44}, {0});
        // Clamped active count = 7 -> node 7 (matching 31->32) must NOT be entered.
        failures += run_struct("tree dynamic node_cap", {30, 0, 0, 0, 0, 0, 31, 32, 33, 77}, 7, 1,
                               {30, 31}, {0, 6});
    }

    // 3. Exact coupled stochastic sampling parity across untruncated, filtered & penalty configs
    {
        const std::vector<std::int8_t> parents{-1, 0, 1, 2, 0, 4, 5, 1, 7, 0, 9, 10};
        const std::vector<std::int8_t> depths{0, 1, 2, 3, 1, 2, 3, 2, 3, 1, 2, 3};
        constexpr int M = 12;

        auto make_logits = [](int phys_rows, int dom, int cols,
                              const std::vector<std::int32_t>& ids,
                              const std::vector<std::int8_t>& p, std::uint32_t seed_val) {
            std::vector<std::uint16_t> buf(static_cast<std::size_t>(phys_rows) * cols,
                                           f32_to_bf16(-6.0F));
            std::mt19937 rng(seed_val);
            std::uniform_real_distribution<float> noise(-1.5F, 0.5F);
            for (int c = 0; c < cols; ++c) {
                const std::size_t base = static_cast<std::size_t>(c) * phys_rows;
                for (int v = 0; v < dom; ++v) {
                    buf[base + static_cast<std::size_t>(v)] = f32_to_bf16(noise(rng));
                }
                // Give children of node c elevated probability so both accept & branch switch trigger
                for (int child = c + 1; child < cols; ++child) {
                    if (p[child] == c) {
                        buf[base + static_cast<std::size_t>(ids[child])] = f32_to_bf16(1.6F);
                    }
                }
            }
            return buf;
        };

        const std::vector<std::int32_t> tree_ids{5, 12, 12, 19, 25, 31, 42, 48, 53, 61, 67, 73};
        for (const auto& [dom, phys] : std::vector<std::pair<int, int>>{{257, 257}, {32769, 32896}}) {
            const auto logits_bits = make_logits(phys, dom, M, tree_ids, parents,
                                                 static_cast<std::uint32_t>(dom + 77));
            std::vector<std::int32_t> init_counts(dom, 0);
            init_counts[12] = 1;
            init_counts[31] = 2;

            for (unsigned long long seed : {101ULL, 202ULL, 303ULL}) {
                ops::SamplingConfig c_untrunc{};
                c_untrunc.temperature = 1.0F;
                c_untrunc.seed        = seed;
                failures += verify_coupled_tree_parity(
                    "coupled untrunc dom=" + std::to_string(dom) + " seed=" + std::to_string(seed),
                    dom, phys, tree_ids, parents, depths, M, 128, {}, c_untrunc, logits_bits);
            }

            // Filtered top_k=0, top_p=0.95 & top_k=20, top_p=0.95, min_p=0.05 & path penalties
            ops::SamplingConfig c_nuc{};
            c_nuc.temperature = 1.0F;
            c_nuc.top_p       = 0.95F;
            c_nuc.seed        = 404ULL;
            failures += verify_coupled_tree_parity(
                "coupled nucleus dom=" + std::to_string(dom), dom, phys, tree_ids, parents,
                depths, M - 1, 256, init_counts, c_nuc, logits_bits);

            ops::SamplingConfig c_topk{};
            c_topk.temperature        = 1.0F;
            c_topk.top_k              = 20;
            c_topk.top_p              = 0.95F;
            c_topk.min_p              = 0.05F;
            c_topk.presence_penalty   = 0.35F;
            c_topk.frequency_penalty  = 0.25F;
            c_topk.repetition_penalty = 1.25F;
            c_topk.seed               = 505ULL;
            failures += verify_coupled_tree_parity(
                "coupled topk+penalties dom=" + std::to_string(dom), dom, phys, tree_ids, parents,
                depths, M, 311, init_counts, c_topk, logits_bits);
        }
    }

    return failures;
}

int gdn_tree_mid_chain_case() {
    int failures = 0;
    const std::vector<std::int8_t> parents{-1, 0, 1, 2, 0, 4, 5, 1, 7, 0, 9, 10};
    constexpr int W            = 12;
    constexpr int kHeadDim     = 128;
    constexpr int kHqk         = 16;
    constexpr int kHv          = 32;
    constexpr int kChannels    = (2 * kHqk + kHv) * kHeadDim;
    const float scale          = 1.0F / std::sqrt(static_cast<float>(kHeadDim));
    constexpr float kRmsEps    = 1e-6F;

    auto gen_f32 = [](std::size_t n, float lo, float hi, std::uint32_t seed) {
        std::vector<float> out(n);
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> dist(lo, hi);
        for (auto& x : out) { x = dist(rng); }
        return out;
    };
    auto to_bf16_vec = [](const std::vector<float>& src) {
        std::vector<std::uint16_t> dst(src.size());
        for (std::size_t i = 0; i < src.size(); ++i) { dst[i] = f32_to_bf16(src[i]); }
        return dst;
    };

    const auto conv_w_f  = gen_f32(static_cast<std::size_t>(kChannels) * 4, -0.05F, 0.05F, 3001U);
    const auto norm_w_f  = gen_f32(kHeadDim, 0.5F, 1.5F, 3002U);
    const auto init_c_f  = gen_f32(static_cast<std::size_t>(kChannels) * 3, -0.2F, 0.2F, 3003U);
    const auto init_s_f  =
        gen_f32(static_cast<std::size_t>(kHeadDim) * kHeadDim * kHv, -0.02F, 0.02F, 3004U);
    const auto conv_w_b  = to_bf16_vec(conv_w_f);
    const auto norm_w_b  = to_bf16_vec(norm_w_f);
    const auto init_c_b  = to_bf16_vec(init_c_f);
    const auto init_s_b  = to_bf16_vec(init_s_f);

    DeviceBuffer d_conv_w = to_device(conv_w_b);
    DeviceBuffer d_norm_w = to_device(norm_w_b);
    Tensor t_conv_w(d_conv_w.p, DType::BF16, {kChannels, 4});
    Tensor t_norm_w(d_norm_w.p, DType::BF16, {kHeadDim});

    // Helper: run linear gdn_mid_chain_inplace along single ancestor path `path` of tree row `b`.
    auto run_linear_oracle = [&](int batch_idx, int batch_total, const std::vector<int>& path,
                                 const std::vector<std::uint16_t>& qkv_b,
                                 const std::vector<float>& g_f, const std::vector<float>& beta_f,
                                 const std::vector<std::uint16_t>& z_b, bool normalize_qk,
                                 ops::GatedRmsGate gate, std::vector<std::uint16_t>& out_last_col,
                                 std::vector<std::uint16_t>& out_conv,
                                 std::vector<std::uint16_t>& out_ssm) {
        const int L = static_cast<int>(path.size());
        std::vector<std::uint16_t> p_qkv(static_cast<std::size_t>(kChannels) * L);
        std::vector<float> p_g(static_cast<std::size_t>(kHv) * L);
        std::vector<float> p_beta(static_cast<std::size_t>(kHv) * L);
        std::vector<std::uint16_t> p_z(static_cast<std::size_t>(kHeadDim) * kHv * L);
        (void)batch_total;
        for (int j = 0; j < L; ++j) {
            const int node = path[static_cast<std::size_t>(j)];
            const std::size_t col_off = static_cast<std::size_t>(batch_idx) * W + node;
            std::copy_n(qkv_b.data() + col_off * kChannels, kChannels,
                        p_qkv.data() + static_cast<std::size_t>(j) * kChannels);
            std::copy_n(g_f.data() + col_off * kHv, kHv,
                        p_g.data() + static_cast<std::size_t>(j) * kHv);
            std::copy_n(beta_f.data() + col_off * kHv, kHv,
                        p_beta.data() + static_cast<std::size_t>(j) * kHv);
            std::copy_n(z_b.data() + col_off * kHeadDim * kHv, kHeadDim * kHv,
                        p_z.data() + static_cast<std::size_t>(j) * kHeadDim * kHv);
        }
        DeviceBuffer d_pqkv = to_device(p_qkv), d_pg = to_device(p_g), d_pbeta = to_device(p_beta),
                     d_pz = to_device(p_z);
        DeviceBuffer d_cs = to_device(init_c_b), d_ss = to_device(init_s_b);
        DeviceBuffer d_pout(static_cast<std::size_t>(kHeadDim) * kHv * L * sizeof(std::uint16_t));
        Tensor tp_qkv(d_pqkv.p, DType::BF16, {kChannels, L});
        Tensor tp_g(d_pg.p, DType::FP32, {kHv, L});
        Tensor tp_beta(d_pbeta.p, DType::FP32, {kHv, L});
        Tensor tp_z(d_pz.p, DType::BF16, {kHeadDim, kHv, L});
        Tensor tp_cs(d_cs.p, DType::BF16, {kChannels, 3});
        Tensor tp_ss(d_ss.p, DType::BF16, {kHeadDim, kHeadDim, kHv});
        Tensor tp_out(d_pout.p, DType::BF16, {kHeadDim, kHv, L});
        ops::gdn_mid_chain_inplace(tp_qkv, t_conv_w, tp_cs, tp_cs, tp_g, tp_beta, scale,
                                   normalize_qk, tp_ss, tp_ss, t_norm_w, tp_z, kRmsEps, gate,
                                   Tensor{}, tp_out, nullptr);
        cuda_synchronize();
        const auto full_out = from_device<std::uint16_t>(d_pout, static_cast<std::size_t>(kHeadDim) * kHv * L);
        out_last_col.assign(
            full_out.begin() + static_cast<std::ptrdiff_t>(L - 1) * kHeadDim * kHv,
            full_out.end());
        out_conv = from_device<std::uint16_t>(d_cs, init_c_b.size());
        out_ssm  = from_device<std::uint16_t>(d_ss, init_s_b.size());
    };

    // Subtest A: B=1 record + inplace (with secondary leaf=5 & tertiary leaf=8)
    {
        const auto qkv_b  = to_bf16_vec(gen_f32(static_cast<std::size_t>(kChannels) * W, -0.5F, 0.5F, 3101U));
        const auto g_f    = gen_f32(static_cast<std::size_t>(kHv) * W, -0.08F, -0.005F, 3102U);
        const auto beta_f = gen_f32(static_cast<std::size_t>(kHv) * W, 0.05F, 0.9F, 3103U);
        const auto z_b    = to_bf16_vec(gen_f32(static_cast<std::size_t>(kHeadDim) * kHv * W, -0.8F, 0.8F, 3104U));

        DeviceBuffer d_qkv = to_device(qkv_b), d_g = to_device(g_f), d_beta = to_device(beta_f),
                     d_z = to_device(z_b), d_tp = to_device(parents);
        Tensor t_qkv(d_qkv.p, DType::BF16, {kChannels, W, 1});
        Tensor t_g(d_g.p, DType::FP32, {kHv, W, 1});
        Tensor t_beta(d_beta.p, DType::FP32, {kHv, W, 1});
        Tensor t_z(d_z.p, DType::BF16, {kHeadDim, kHv, W, 1});
        Tensor t_tp(d_tp.p, DType::I8, {W, 1});

        // 1. gdn_mid_chain_record (Silu, normalize_qk=true)
        DeviceBuffer d_cs = to_device(init_c_b), d_ss = to_device(init_s_b);
        DeviceBuffer d_init_slot = to_device<std::int32_t>({0});
        DeviceBuffer d_kr(static_cast<std::size_t>(kHeadDim) * kHqk * W * sizeof(std::uint16_t));
        DeviceBuffer d_vr(static_cast<std::size_t>(kHeadDim) * kHv * W * sizeof(std::uint16_t));
        DeviceBuffer d_gr(static_cast<std::size_t>(2) * kHv * W * sizeof(float));
        DeviceBuffer d_out(static_cast<std::size_t>(kHeadDim) * kHv * W * sizeof(std::uint16_t));
        Tensor t_cs(d_cs.p, DType::BF16, {kChannels, 3, 1});
        Tensor t_ss(d_ss.p, DType::BF16, {kHeadDim, kHeadDim, kHv, 1});
        Tensor t_is(d_init_slot.p, DType::I32, {1});
        Tensor t_kr(d_kr.p, DType::BF16, {kHeadDim, kHqk, W, 1});
        Tensor t_vr(d_vr.p, DType::BF16, {kHeadDim, kHv, W, 1});
        Tensor t_gr(d_gr.p, DType::FP32, {2, kHv, W, 1});
        Tensor t_out(d_out.p, DType::BF16, {kHeadDim, kHv, W, 1});
        ops::gdn_mid_chain_record(t_qkv, t_conv_w, t_cs, t_g, t_beta, scale, true, t_ss, t_norm_w,
                                  t_z, kRmsEps, ops::GatedRmsGate::Silu, Tensor{}, t_is, t_kr,
                                  t_vr, t_gr, {}, t_out, nullptr, t_tp);
        cuda_synchronize();

        const auto got_out = from_device<std::uint16_t>(d_out, static_cast<std::size_t>(kHeadDim) * kHv * W);
        for (int node = 0; node < W; ++node) {
            std::vector<std::uint16_t> oracle_col, oracle_c, oracle_s;
            run_linear_oracle(0, 1, extract_tree_path(parents, node), qkv_b, g_f, beta_f, z_b,
                              true, ops::GatedRmsGate::Silu, oracle_col, oracle_c, oracle_s);
            std::vector<double> g_d(kHeadDim * kHv), w_d(kHeadDim * kHv);
            for (int i = 0; i < kHeadDim * kHv; ++i) {
                g_d[i] = bf16_to_f32(got_out[static_cast<std::size_t>(node) * kHeadDim * kHv + i]);
                w_d[i] = bf16_to_f32(oracle_col[i]);
            }
            failures += verify_reduction(("gdn_record tree node=" + std::to_string(node)).c_str(),
                                         g_d, w_d, kTreeGdnCriterion);
        }

        // 2. gdn_mid_chain_inplace with winning_leaf=5 and winning_leaf=8
        for (int leaf : {5, 8}) {
            DeviceBuffer d_cs_io = to_device(init_c_b), d_ss_io = to_device(init_s_b);
            DeviceBuffer d_leaf = to_device<std::int32_t>({leaf});
            Tensor t_csi(d_cs_io.p, DType::BF16, {kChannels, 3});
            Tensor t_ssi(d_ss_io.p, DType::BF16, {kHeadDim, kHeadDim, kHv});
            Tensor t_lf(d_leaf.p, DType::I32, {1});
            ops::gdn_mid_chain_inplace(t_qkv, t_conv_w, t_csi, t_csi, t_g, t_beta, scale, true,
                                       t_ssi, t_ssi, t_norm_w, t_z, kRmsEps,
                                       ops::GatedRmsGate::Silu, Tensor{}, t_out, nullptr, t_tp,
                                       t_lf);
            cuda_synchronize();

            std::vector<std::uint16_t> oracle_col, oracle_c, oracle_s;
            run_linear_oracle(0, 1, extract_tree_path(parents, leaf), qkv_b, g_f, beta_f, z_b,
                              true, ops::GatedRmsGate::Silu, oracle_col, oracle_c, oracle_s);
            const auto got_c = from_device<std::uint16_t>(d_cs_io, init_c_b.size());
            const auto got_s = from_device<std::uint16_t>(d_ss_io, init_s_b.size());
            failures += verify_exact(("gdn_inplace leaf=" + std::to_string(leaf) + " conv").c_str(),
                                     got_c, oracle_c);
            std::vector<double> gs_d(got_s.size()), ws_d(oracle_s.size());
            for (std::size_t i = 0; i < gs_d.size(); ++i) {
                gs_d[i] = bf16_to_f32(got_s[i]);
                ws_d[i] = bf16_to_f32(oracle_s[i]);
            }
            failures += verify_reduction(
                ("gdn_inplace leaf=" + std::to_string(leaf) + " ssm").c_str(), gs_d, ws_d,
                kTreeGdnCriterion);
        }
    }

    // Subtest B: B=2 gdn_mid_chain_snapshot (Sigmoid, normalize_qk=false, valid_columns={12, 8})
    {
        constexpr int B = 2;
        const std::vector<std::int32_t> valids{12, 8};
        const int slots_total = 2 + B * W; // init slots {0, 1}, snap bases {2, 2 + W}
        const auto qkv_b  = to_bf16_vec(gen_f32(static_cast<std::size_t>(kChannels) * W * B, -0.5F, 0.5F, 3201U));
        const auto g_f    = gen_f32(static_cast<std::size_t>(kHv) * W * B, -0.08F, -0.005F, 3202U);
        const auto beta_f = gen_f32(static_cast<std::size_t>(kHv) * W * B, 0.05F, 0.9F, 3203U);
        const auto z_b    = to_bf16_vec(gen_f32(static_cast<std::size_t>(kHeadDim) * kHv * W * B, -0.8F, 0.8F, 3204U));

        std::vector<std::uint16_t> h_cs(static_cast<std::size_t>(kChannels) * 3 * slots_total, 0);
        std::vector<std::uint16_t> h_ss(
            static_cast<std::size_t>(kHeadDim) * kHeadDim * kHv * slots_total, 0);
        for (int b = 0; b < B; ++b) {
            std::copy(init_c_b.begin(), init_c_b.end(),
                      h_cs.begin() + static_cast<std::ptrdiff_t>(b) * init_c_b.size());
            std::copy(init_s_b.begin(), init_s_b.end(),
                      h_ss.begin() + static_cast<std::ptrdiff_t>(b) * init_s_b.size());
        }

        DeviceBuffer d_qkv = to_device(qkv_b), d_g = to_device(g_f), d_beta = to_device(beta_f),
                     d_z = to_device(z_b), d_cs = to_device(h_cs), d_ss = to_device(h_ss);
        DeviceBuffer d_valids = to_device(valids);
        DeviceBuffer d_is     = to_device<std::int32_t>({0, 1});
        DeviceBuffer d_sb     = to_device<std::int32_t>({2, 2 + W});
        std::vector<std::int8_t> tp_batched;
        tp_batched.insert(tp_batched.end(), parents.begin(), parents.end());
        tp_batched.insert(tp_batched.end(), parents.begin(), parents.end());
        DeviceBuffer d_tp = to_device(tp_batched);
        DeviceBuffer d_out(static_cast<std::size_t>(kHeadDim) * kHv * W * B * sizeof(std::uint16_t));

        Tensor t_qkv(d_qkv.p, DType::BF16, {kChannels, W, B});
        Tensor t_g(d_g.p, DType::FP32, {kHv, W, B});
        Tensor t_beta(d_beta.p, DType::FP32, {kHv, W, B});
        Tensor t_z(d_z.p, DType::BF16, {kHeadDim, kHv, W, B});
        Tensor t_cs(d_cs.p, DType::BF16, {kChannels, 3, slots_total});
        Tensor t_ss(d_ss.p, DType::BF16, {kHeadDim, kHeadDim, kHv, slots_total});
        Tensor t_valids(d_valids.p, DType::I32, {B});
        Tensor t_is(d_is.p, DType::I32, {B});
        Tensor t_sb(d_sb.p, DType::I32, {B});
        Tensor t_tp(d_tp.p, DType::I8, {W, B});
        Tensor t_out(d_out.p, DType::BF16, {kHeadDim, kHv, W, B});

        ops::gdn_mid_chain_snapshot(t_qkv, t_conv_w, t_cs, t_g, t_beta, scale, false, t_ss,
                                    t_norm_w, t_z, kRmsEps, ops::GatedRmsGate::Sigmoid, t_valids,
                                    t_is, t_sb, t_out, nullptr, t_tp);
        cuda_synchronize();

        const auto got_out = from_device<std::uint16_t>(
            d_out, static_cast<std::size_t>(kHeadDim) * kHv * W * B);
        const auto got_cs = from_device<std::uint16_t>(d_cs, h_cs.size());
        const auto got_ss = from_device<std::uint16_t>(d_ss, h_ss.size());
        for (int b = 0; b < B; ++b) {
            const int snap_base = 2 + b * W;
            for (int node = 0; node < W; ++node) {
                const std::size_t out_off =
                    static_cast<std::size_t>(b * W + node) * kHeadDim * kHv;
                if (node >= valids[b]) {
                    std::vector<std::uint16_t> zeros(kHeadDim * kHv, 0);
                    std::vector<std::uint16_t> tail(
                        got_out.begin() + static_cast<std::ptrdiff_t>(out_off),
                        got_out.begin() + static_cast<std::ptrdiff_t>(out_off + kHeadDim * kHv));
                    failures += verify_exact("gdn_snap invalid tail zero", tail, zeros);
                    continue;
                }
                std::vector<std::uint16_t> oracle_col, oracle_c, oracle_s;
                run_linear_oracle(b, B, extract_tree_path(parents, node), qkv_b, g_f, beta_f, z_b,
                                  false, ops::GatedRmsGate::Sigmoid, oracle_col, oracle_c,
                                  oracle_s);
                std::vector<double> g_d(kHeadDim * kHv), w_d(kHeadDim * kHv);
                for (int i = 0; i < kHeadDim * kHv; ++i) {
                    g_d[i] = bf16_to_f32(got_out[out_off + i]);
                    w_d[i] = bf16_to_f32(oracle_col[i]);
                }
                failures += verify_reduction(
                    ("gdn_snap b=" + std::to_string(b) + " node=" + std::to_string(node)).c_str(),
                    g_d, w_d, kTreeGdnCriterion);

                const int sslot = snap_base + node;
                std::vector<std::uint16_t> got_c_slot(
                    got_cs.begin() + static_cast<std::ptrdiff_t>(sslot) * init_c_b.size(),
                    got_cs.begin() + static_cast<std::ptrdiff_t>(sslot + 1) * init_c_b.size());
                failures += verify_exact("gdn_snap conv slot", got_c_slot, oracle_c);
                std::vector<double> gs_d(init_s_b.size()), ws_d(init_s_b.size());
                const std::size_t s_off = static_cast<std::size_t>(sslot) * init_s_b.size();
                for (std::size_t i = 0; i < gs_d.size(); ++i) {
                    gs_d[i] = bf16_to_f32(got_ss[s_off + i]);
                    ws_d[i] = bf16_to_f32(oracle_s[i]);
                }
                failures += verify_reduction("gdn_snap ssm slot", gs_d, ws_d, kTreeGdnCriterion);
            }
        }
    }
    return failures;
}

int gqa_tree_attention_case() {
    int failures = 0;
    const std::vector<std::int8_t> parents{-1, 0, 1, 2, 0, 4, 5, 1, 7, 0, 9, 10};
    const std::vector<std::int8_t> depths{0, 1, 2, 3, 1, 2, 3, 2, 3, 1, 2, 3};
    const auto masks = build_ancestor_masks(parents);
    constexpr int W            = 12;
    constexpr int kHeadDim     = 256;
    constexpr int kQHeads      = 16;
    constexpr int kKvHeads     = 2;
    constexpr int kHistory     = 130; // Unaligned across 64-tok page (128) AND 4-tok QSA block (128)
    constexpr int kLogicalPages = 3;  // 192 slots
    constexpr int kPhysicalPages = 5;
    const float attn_scale     = 1.0F / std::sqrt(static_cast<float>(kHeadDim));
    const std::vector<std::int32_t> block_table{3, 1, 4};

    auto make_bf16 = [](std::size_t n, float lo, float hi, std::uint32_t seed) {
        std::vector<std::uint16_t> out(n);
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> dist(lo, hi);
        for (auto& x : out) { x = f32_to_bf16(dist(rng)); }
        return out;
    };

    const auto h_q_hist = make_bf16(static_cast<std::size_t>(kHeadDim) * kQHeads * kHistory, -0.5F, 0.5F, 4001U);
    const auto h_k_hist = make_bf16(static_cast<std::size_t>(kHeadDim) * kKvHeads * kHistory, -0.5F, 0.5F, 4002U);
    const auto h_v_hist = make_bf16(static_cast<std::size_t>(kHeadDim) * kKvHeads * kHistory, -0.5F, 0.5F, 4003U);
    const auto h_q_tree = make_bf16(static_cast<std::size_t>(kHeadDim) * kQHeads * W, -0.5F, 0.5F, 4004U);
    const auto h_k_tree = make_bf16(static_cast<std::size_t>(kHeadDim) * kKvHeads * W, -0.5F, 0.5F, 4005U);
    const auto h_v_tree = make_bf16(static_cast<std::size_t>(kHeadDim) * kKvHeads * W, -0.5F, 0.5F, 4006U);

    auto run_dtype = [&](const char* label, DType cache_dtype, std::int32_t window,
                         bool sparse_compact_qsa, bool test_cached_only) {
        const bool is_nvfp4 = cache_dtype == DType::NVFP4;
        const bool is_i8    = cache_dtype == DType::I8;
        const std::int32_t code_dim =
            is_nvfp4 ? kHeadDim / 2 : kHeadDim;
        const std::int32_t scale_dim =
            is_nvfp4 ? kHeadDim / 16 : (is_i8 ? kHeadDim / 64 : 0);
        const DType scale_dtype = is_nvfp4 ? DType::FP8_E4M3FN : DType::FP16;
        const std::int32_t qgroup = is_nvfp4 ? 16 : (is_i8 ? 64 : 0);

        auto alloc_cache = [&](WorkspaceArena& a) {
            PagedKVBatchLayerView cv;
            cv.head_dim     = kHeadDim;
            cv.num_kv_heads = kKvHeads;
            cv.dtype        = cache_dtype;
            cv.quant_group  = qgroup;
            cv.k_pages = a.alloc(cache_dtype, {code_dim, kPagedKVPageSize, kKvHeads, kPhysicalPages});
            cv.v_pages = a.alloc(cache_dtype, {code_dim, kPagedKVPageSize, kKvHeads, kPhysicalPages});
            if (scale_dim > 0) {
                cv.k_scale_pages =
                    a.alloc(scale_dtype, {scale_dim, kPagedKVPageSize, kKvHeads, kPhysicalPages});
                cv.v_scale_pages =
                    a.alloc(scale_dtype, {scale_dim, kPagedKVPageSize, kKvHeads, kPhysicalPages});
            }
            cv.block_tables = a.alloc(DType::I32, {kLogicalPages, 1});
            cuda_check(cudaMemcpy(cv.block_tables.data, block_table.data(),
                                  block_table.size() * sizeof(std::int32_t),
                                  cudaMemcpyHostToDevice),
                       "copy block table");
            return cv;
        };

        const ops::GqaExecutionEnvelope env{1, static_cast<std::uint32_t>(kHistory + W), window};
        const std::size_t ws_bytes = ops::gqa_attention_workspace_capacity_bytes(
            kHeadDim, kQHeads, kKvHeads, cache_dtype, env, 1, 1, kHistory + W);
        WorkspaceArena cache_arena(64ULL << 20);
        WorkspaceArena scratch(std::max<std::size_t>(4096, ws_bytes));

        DeviceBuffer d_qh = to_device(h_q_hist), d_kh = to_device(h_k_hist),
                     d_vh = to_device(h_v_hist);
        DeviceBuffer d_qt = to_device(h_q_tree), d_kt = to_device(h_k_tree),
                     d_vt = to_device(h_v_tree);
        std::vector<std::int32_t> h_pos_hist(kHistory);
        std::iota(h_pos_hist.begin(), h_pos_hist.end(), 0);
        std::vector<std::int32_t> h_pos_tree(W);
        std::iota(h_pos_tree.begin(), h_pos_tree.end(), kHistory);
        DeviceBuffer d_pos_h = to_device(h_pos_hist), d_pos_t = to_device(h_pos_tree);
        DeviceBuffer d_row   = to_device<std::int32_t>({0});
        DeviceBuffer d_masks = to_device(masks), d_depths = to_device(depths);

        Tensor t_qh(d_qh.p, DType::BF16, {kHeadDim, kQHeads, kHistory, 1});
        Tensor t_kh(d_kh.p, DType::BF16, {kHeadDim, kKvHeads, kHistory, 1});
        Tensor t_vh(d_vh.p, DType::BF16, {kHeadDim, kKvHeads, kHistory, 1});
        Tensor t_oh = cache_arena.alloc(DType::BF16, {kHeadDim, kQHeads, kHistory, 1});
        Tensor t_ph(d_pos_h.p, DType::I32, {kHistory, 1});
        Tensor t_r(d_row.p, DType::I32, {1});

        PagedKVBatchLayerView cv_tree = alloc_cache(cache_arena);
        ops::gqa_attention(t_qh, t_kh, t_vh, t_ph, Tensor{}, t_r, attn_scale, cv_tree, env, scratch,
                           t_oh, nullptr);

        // Save exact KV cache bytes right after history prefill so each linear branch oracle starts identically!
        const std::size_t kv_bytes = cv_tree.k_pages.bytes();
        const std::size_t sc_bytes = scale_dim > 0 ? cv_tree.k_scale_pages.bytes() : 0;
        std::vector<std::uint8_t> snap_k(kv_bytes), snap_v(kv_bytes), snap_ks(sc_bytes),
            snap_vs(sc_bytes);
        cuda_synchronize();
        cuda_check(cudaMemcpy(snap_k.data(), cv_tree.k_pages.data, kv_bytes, cudaMemcpyDeviceToHost),
                   "snap k");
        cuda_check(cudaMemcpy(snap_v.data(), cv_tree.v_pages.data, kv_bytes, cudaMemcpyDeviceToHost),
                   "snap v");
        if (sc_bytes > 0) {
            cuda_check(cudaMemcpy(snap_ks.data(), cv_tree.k_scale_pages.data, sc_bytes,
                                  cudaMemcpyDeviceToHost),
                       "snap ks");
            cuda_check(cudaMemcpy(snap_vs.data(), cv_tree.v_scale_pages.data, sc_bytes,
                                  cudaMemcpyDeviceToHost),
                       "snap vs");
        }

        // Compact QSA history blocks (covering blocks in 0 .. kHistory-1; block 32 = 128..131 overlaps!)
        constexpr int kCompactStride = 516;
        const std::vector<std::int32_t> qsa_hist_blocks{0, 1, 7, 15, 22, 31, 32};
        std::vector<std::int32_t> h_sel_blocks(static_cast<std::size_t>(W) * kCompactStride, 0);
        std::vector<std::int32_t> h_sel_counts(W, static_cast<std::int32_t>(qsa_hist_blocks.size()));
        if (sparse_compact_qsa) {
            for (int c = 0; c < W; ++c) {
                std::copy(qsa_hist_blocks.begin(), qsa_hist_blocks.end(),
                          h_sel_blocks.begin() + static_cast<std::ptrdiff_t>(c) * kCompactStride);
            }
        }
        DeviceBuffer d_sb = to_device(h_sel_blocks), d_sc = to_device(h_sel_counts);

        ops::GqaBlockMask tree_mask;
        tree_mask.tree_ancestor_mask = static_cast<const std::uint32_t*>(d_masks.p);
        tree_mask.tree_depths        = static_cast<const std::int8_t*>(d_depths.p);
        tree_mask.tree_base_pos      = kHistory;
        if (sparse_compact_qsa) {
            tree_mask.block           = 4;
            tree_mask.selected_blocks = static_cast<const std::int32_t*>(d_sb.p);
            tree_mask.selected_counts = static_cast<const std::int32_t*>(d_sc.p);
            tree_mask.selected_stride = kCompactStride;
        }

        Tensor t_qt(d_qt.p, DType::BF16, {kHeadDim, kQHeads, W, 1});
        Tensor t_kt(d_kt.p, DType::BF16, {kHeadDim, kKvHeads, W, 1});
        Tensor t_vt(d_vt.p, DType::BF16, {kHeadDim, kKvHeads, W, 1});
        Tensor t_pt(d_pos_t.p, DType::I32, {W, 1});
        Tensor t_ot = cache_arena.alloc(DType::BF16, {kHeadDim, kQHeads, W, 1});
        ops::gqa_attention(t_qt, t_kt, t_vt, t_pt, Tensor{}, t_r, attn_scale, cv_tree, env, scratch,
                           t_ot, nullptr, tree_mask);
        cuda_synchronize();

        Tensor t_ot_cached;
        if (test_cached_only) {
            t_ot_cached = cache_arena.alloc(DType::BF16, {kHeadDim, kQHeads, W});
            PagedKVLayerView lv{
                .k_pages       = cv_tree.k_pages,
                .v_pages       = cv_tree.v_pages,
                .k_scale_pages = cv_tree.k_scale_pages,
                .v_scale_pages = cv_tree.v_scale_pages,
                .indexer_pages = {},
                .indexer_tail  = {},
                .block_table   = cv_tree.block_tables.view({kLogicalPages}),
                .head_dim      = kHeadDim,
                .num_kv_heads  = kKvHeads,
                .dtype         = cache_dtype,
                .quant_group   = qgroup,
            };
            Tensor t_qt3 = t_qt.view({kHeadDim, kQHeads, W});
            Tensor t_pt1 = t_pt.view({W});
            ops::gqa_attention_cached(t_qt3, t_pt1, attn_scale, lv, env, scratch, t_ot_cached,
                                      nullptr, tree_mask);
            cuda_synchronize();
        }

        const auto got_tree = from_device<std::uint16_t>(
            t_ot.data, static_cast<std::size_t>(kHeadDim) * kQHeads * W);
        std::vector<std::uint16_t> got_cached;
        if (test_cached_only) {
            got_cached = from_device<std::uint16_t>(t_ot_cached.data, got_tree.size());
        }

        // Verify EVERY tree column against sequential linear gqa_attention along extract_tree_path(node)
        const auto& crit = is_nvfp4 ? kTreeAttnNvfp4Criterion
                                    : (cache_dtype == DType::BF16 ? kTreeAttnBf16Criterion
                                                                  : kTreeAttnQuantCriterion);
        PagedKVBatchLayerView cv_lin = alloc_cache(cache_arena);
        for (int node = 0; node < W; ++node) {
            const auto path = extract_tree_path(parents, node);
            const int L     = static_cast<int>(path.size());
            std::vector<std::uint16_t> lq(static_cast<std::size_t>(kHeadDim) * kQHeads * L);
            std::vector<std::uint16_t> lk(static_cast<std::size_t>(kHeadDim) * kKvHeads * L);
            std::vector<std::uint16_t> lv_vec(static_cast<std::size_t>(kHeadDim) * kKvHeads * L);
            std::vector<std::int32_t> lpos(L);
            for (int j = 0; j < L; ++j) {
                const int nd = path[static_cast<std::size_t>(j)];
                std::copy_n(h_q_tree.data() + static_cast<std::size_t>(nd) * kHeadDim * kQHeads,
                            kHeadDim * kQHeads,
                            lq.data() + static_cast<std::size_t>(j) * kHeadDim * kQHeads);
                std::copy_n(h_k_tree.data() + static_cast<std::size_t>(nd) * kHeadDim * kKvHeads,
                            kHeadDim * kKvHeads,
                            lk.data() + static_cast<std::size_t>(j) * kHeadDim * kKvHeads);
                std::copy_n(h_v_tree.data() + static_cast<std::size_t>(nd) * kHeadDim * kKvHeads,
                            kHeadDim * kKvHeads,
                            lv_vec.data() + static_cast<std::size_t>(j) * kHeadDim * kKvHeads);
                lpos[j] = kHistory + j;
            }
            cuda_check(cudaMemcpy(cv_lin.k_pages.data, snap_k.data(), kv_bytes, cudaMemcpyHostToDevice),
                       "restore lin k");
            cuda_check(cudaMemcpy(cv_lin.v_pages.data, snap_v.data(), kv_bytes, cudaMemcpyHostToDevice),
                       "restore lin v");
            if (sc_bytes > 0) {
                cuda_check(cudaMemcpy(cv_lin.k_scale_pages.data, snap_ks.data(), sc_bytes,
                                      cudaMemcpyHostToDevice),
                           "restore lin ks");
                cuda_check(cudaMemcpy(cv_lin.v_scale_pages.data, snap_vs.data(), sc_bytes,
                                      cudaMemcpyHostToDevice),
                           "restore lin vs");
            }
            DeviceBuffer d_lq = to_device(lq), d_lk = to_device(lk), d_lv = to_device(lv_vec),
                         d_lpos = to_device(lpos);
            DeviceBuffer d_lo(static_cast<std::size_t>(kHeadDim) * kQHeads * L * sizeof(std::uint16_t));
            Tensor t_lq(d_lq.p, DType::BF16, {kHeadDim, kQHeads, L, 1});
            Tensor t_lk(d_lk.p, DType::BF16, {kHeadDim, kKvHeads, L, 1});
            Tensor t_lv(d_lv.p, DType::BF16, {kHeadDim, kKvHeads, L, 1});
            Tensor t_lp(d_lpos.p, DType::I32, {L, 1});
            Tensor t_lo(d_lo.p, DType::BF16, {kHeadDim, kQHeads, L, 1});

            ops::GqaBlockMask lin_mask;
            DeviceBuffer d_lsb, d_lsc;
            if (sparse_compact_qsa) {
                std::vector<std::int32_t> lb(static_cast<std::size_t>(L) * kCompactStride, 0);
                std::vector<std::int32_t> lc(L);
                for (int j = 0; j < L; ++j) {
                    std::set<int> blks(qsa_hist_blocks.begin(), qsa_hist_blocks.end());
                    for (int t = 0; t <= j; ++t) { blks.insert((kHistory + t) / 4); }
                    int k = 0;
                    for (int blk : blks) {
                        lb[static_cast<std::size_t>(j) * kCompactStride + k++] = blk;
                    }
                    lc[j] = k;
                }
                d_lsb = to_device(lb);
                d_lsc = to_device(lc);
                lin_mask.block           = 4;
                lin_mask.selected_blocks = static_cast<const std::int32_t*>(d_lsb.p);
                lin_mask.selected_counts = static_cast<const std::int32_t*>(d_lsc.p);
                lin_mask.selected_stride = kCompactStride;
            }
            ops::gqa_attention(t_lq, t_lk, t_lv, t_lp, Tensor{}, t_r, attn_scale, cv_lin, env,
                               scratch, t_lo, nullptr, lin_mask);
            cuda_synchronize();

            const auto lin_out = from_device<std::uint16_t>(
                d_lo, static_cast<std::size_t>(kHeadDim) * kQHeads * L);
            const std::size_t col_sz = static_cast<std::size_t>(kHeadDim) * kQHeads;
            std::vector<double> g_d(col_sz), w_d(col_sz);
            for (std::size_t i = 0; i < col_sz; ++i) {
                g_d[i] = bf16_to_f32(got_tree[static_cast<std::size_t>(node) * col_sz + i]);
                w_d[i] = bf16_to_f32(lin_out[static_cast<std::size_t>(L - 1) * col_sz + i]);
            }
            failures += verify_reduction(
                (std::string(label) + " node=" + std::to_string(node)).c_str(), g_d, w_d, crit);
            if (test_cached_only) {
                std::vector<double> gc_d(col_sz);
                for (std::size_t i = 0; i < col_sz; ++i) {
                    gc_d[i] = bf16_to_f32(got_cached[static_cast<std::size_t>(node) * col_sz + i]);
                }
                failures += verify_reduction(
                    (std::string(label) + " cached node=" + std::to_string(node)).c_str(), gc_d,
                    w_d, crit);
            }
        }
    };

    run_dtype("gqa_tree BF16 full", DType::BF16, 0, false, true);
    run_dtype("gqa_tree BF16 window=16", DType::BF16, 16, false, true);
    run_dtype("gqa_tree FP8 full", DType::FP8_E4M3FN, 0, false, false);
    run_dtype("gqa_tree I8 full", DType::I8, 0, false, false);
    if (nvfp4_device("gqa_tree NVFP4")) {
        run_dtype("gqa_tree NVFP4 dense", DType::NVFP4, 0, false, true);
        run_dtype("gqa_tree NVFP4 compact QSA", DType::NVFP4, 0, true, false);
    }
    return failures;
}

int tree_compaction_case() {
    int failures = 0;
    constexpr int M               = 12;
    constexpr int kBasePos        = 62; // Crosses 64-tok page boundary cleanly!
    constexpr int kAccepted       = 3;
    const std::vector<std::int32_t> h_winning{0, 3, 7, 8};
    const std::vector<std::int32_t> h_block_table{2, 0}; // Logical pages {0, 1} -> phys {2, 0}

    // 1. Two NVFP4 KV layers
    constexpr int kKvLayers = 2, kKvHeads = 2, kHeadDim = 256, kPhysPages = 3;
    constexpr int kCodeBytesPerCell  = kHeadDim / 2;
    constexpr int kScaleBytesPerCell = kHeadDim / 16;
    const std::size_t cell_total = static_cast<std::size_t>(kPhysPages) * kKvHeads * kPagedKVPageSize;
    std::array<std::vector<std::uint8_t>, kKvLayers> h_k, h_v, h_ks, h_vs;
    std::array<DeviceBuffer, kKvLayers> d_k, d_v, d_ks, d_vs;
    DeviceBuffer d_bt = to_device(h_block_table);

    auto cell_index = [&](int page, int head, int slot) -> std::size_t {
        return (static_cast<std::size_t>(page) * kKvHeads + head) * kPagedKVPageSize + slot;
    };
    for (int l = 0; l < kKvLayers; ++l) {
        h_k[l].resize(cell_total * kCodeBytesPerCell);
        h_v[l].resize(cell_total * kCodeBytesPerCell);
        h_ks[l].resize(cell_total * kScaleBytesPerCell);
        h_vs[l].resize(cell_total * kScaleBytesPerCell);
        for (int p = 0; p < kPhysPages; ++p) {
            for (int h = 0; h < kKvHeads; ++h) {
                for (int s = 0; s < kPagedKVPageSize; ++s) {
                    const std::size_t ci = cell_index(p, h, s);
                    for (int b = 0; b < kCodeBytesPerCell; ++b) {
                        h_k[l][ci * kCodeBytesPerCell + b] =
                            static_cast<std::uint8_t>((l * 73 + p * 37 + h * 19 + s * 7 + b) & 0xff);
                        h_v[l][ci * kCodeBytesPerCell + b] =
                            static_cast<std::uint8_t>((l * 41 + p * 29 + h * 13 + s * 11 + b) & 0xff);
                    }
                    for (int b = 0; b < kScaleBytesPerCell; ++b) {
                        h_ks[l][ci * kScaleBytesPerCell + b] =
                            static_cast<std::uint8_t>((0x30 + l * 17 + p * 7 + h * 5 + s + b) & 0xff);
                        h_vs[l][ci * kScaleBytesPerCell + b] =
                            static_cast<std::uint8_t>((0x50 + l * 19 + p * 11 + h * 3 + s + b) & 0xff);
                    }
                }
            }
        }
        d_k[l]  = to_device(h_k[l]);
        d_v[l]  = to_device(h_v[l]);
        d_ks[l] = to_device(h_ks[l]);
        d_vs[l] = to_device(h_vs[l]);
    }

    std::array<ops::SpeculativeTreeKvLayerCompaction, kKvLayers> kv_layers{};
    for (int l = 0; l < kKvLayers; ++l) {
        kv_layers[l] = {
            .k_pages              = d_k[l].p,
            .v_pages              = d_v[l].p,
            .k_scales             = d_ks[l].p,
            .v_scales             = d_vs[l].p,
            .block_tables         = static_cast<const std::int32_t*>(d_bt.p),
            .table_stride         = static_cast<std::int32_t>(h_block_table.size()),
            .kv_heads             = kKvHeads,
            .head_dim             = kHeadDim,
            .code_bytes_per_cell  = kCodeBytesPerCell,
            .scale_bytes_per_cell = kScaleBytesPerCell,
        };
    }

    // 2. GDN 5-plane compaction
    constexpr int kGdnLayers = 2;
    constexpr std::size_t kConvColB = 64, kKeyColB = 128, kValColB = 256, kGateColB = 32, kBetaColB = 32;
    constexpr std::size_t kSrcMult = M, kDstMult = 8; // Intentionally distinct strides!
    auto fill_bytes = [](std::size_t n, std::uint8_t salt) {
        std::vector<std::uint8_t> v(n);
        for (std::size_t i = 0; i < n; ++i) { v[i] = static_cast<std::uint8_t>((i * 13 + salt) & 0xff); }
        return v;
    };
    const auto h_src_conv = fill_bytes(kGdnLayers * kSrcMult * kConvColB, 11);
    const auto h_src_key  = fill_bytes(kGdnLayers * kSrcMult * kKeyColB, 22);
    const auto h_src_val  = fill_bytes(kGdnLayers * kSrcMult * kValColB, 33);
    const auto h_src_gate = fill_bytes(kGdnLayers * kSrcMult * kGateColB, 44);
    const auto h_src_beta = fill_bytes(kGdnLayers * kSrcMult * kBetaColB, 55);
    DeviceBuffer d_src_conv = to_device(h_src_conv), d_dst_conv(kGdnLayers * kDstMult * kConvColB);
    DeviceBuffer d_src_key  = to_device(h_src_key),  d_dst_key(kGdnLayers * kDstMult * kKeyColB);
    DeviceBuffer d_src_val  = to_device(h_src_val),  d_dst_val(kGdnLayers * kDstMult * kValColB);
    DeviceBuffer d_src_gate = to_device(h_src_gate), d_dst_gate(kGdnLayers * kDstMult * kGateColB);
    DeviceBuffer d_src_beta = to_device(h_src_beta), d_dst_beta(kGdnLayers * kDstMult * kBetaColB);
    ops::SpeculativeTreeGdnCompaction gdn_comp{
        .src_conv = d_src_conv.p, .dst_conv = d_dst_conv.p,
        .src_conv_layer_stride = kSrcMult * kConvColB, .dst_conv_layer_stride = kDstMult * kConvColB,
        .conv_col_bytes = kConvColB,
        .src_key = d_src_key.p, .dst_key = d_dst_key.p,
        .src_key_layer_stride = kSrcMult * kKeyColB, .dst_key_layer_stride = kDstMult * kKeyColB,
        .key_col_bytes = kKeyColB,
        .src_value = d_src_val.p, .dst_value = d_dst_val.p,
        .src_value_layer_stride = kSrcMult * kValColB, .dst_value_layer_stride = kDstMult * kValColB,
        .value_col_bytes = kValColB,
        .src_gate = d_src_gate.p, .dst_gate = d_dst_gate.p,
        .src_gate_layer_stride = kSrcMult * kGateColB, .dst_gate_layer_stride = kDstMult * kGateColB,
        .gate_col_bytes = kGateColB,
        .src_beta = d_src_beta.p, .dst_beta = d_dst_beta.p,
        .src_beta_layer_stride = kSrcMult * kBetaColB, .dst_beta_layer_stride = kDstMult * kBetaColB,
        .beta_col_bytes = kBetaColB,
        .layers = kGdnLayers,
    };

    // 3. DFlash features (lane 1 inside max_concurrency=2)
    constexpr int kFeatRows = 128, kDstW = 16;
    std::vector<std::uint16_t> h_src_feat(static_cast<std::size_t>(kFeatRows) * M);
    for (std::size_t i = 0; i < h_src_feat.size(); ++i) {
        h_src_feat[i] = static_cast<std::uint16_t>(0x3000u + (i & 0x7ffu));
    }
    DeviceBuffer d_src_feat = to_device(h_src_feat);
    DeviceBuffer d_dst_feat =
        to_device(std::vector<std::uint16_t>(static_cast<std::size_t>(kFeatRows) * kDstW * 2, 0xbeefu));
    DeviceBuffer d_dst_lane = to_device<std::int32_t>({1});
    ops::SpeculativeTreeDFlashFeatureCompaction dflash_comp{
        .src_features = d_src_feat.p,
        .dst_features = d_dst_feat.p,
        .feature_rows = kFeatRows,
        .src_width    = M,
        .dst_width    = kDstW,
        .dst_lane     = static_cast<const std::int32_t*>(d_dst_lane.p),
    };

    // 4. QSA raw keys [128, M, 2]
    constexpr int kQsaDim = 128, kQsaLayers = 2;
    std::vector<std::uint16_t> h_qsa(static_cast<std::size_t>(kQsaDim) * M * kQsaLayers);
    for (std::size_t i = 0; i < h_qsa.size(); ++i) {
        h_qsa[i] = static_cast<std::uint16_t>(0x4100u + (i & 0xfffu));
    }
    DeviceBuffer d_qsa = to_device(h_qsa);
    ops::SpeculativeTreeQsaRawKeysCompaction qsa_comp{
        .raw_keys     = d_qsa.p,
        .qsa_head_dim = kQsaDim,
        .width        = M,
        .num_layers   = kQsaLayers,
    };

    // 5. Licensed tokens copy
    std::vector<std::int32_t> h_src_lic(M);
    for (int i = 0; i < M; ++i) { h_src_lic[i] = 900 + i; }
    DeviceBuffer d_src_lic = to_device(h_src_lic);
    DeviceBuffer d_dst_lic = to_device(std::vector<std::int32_t>(kDstW, -1));

    DeviceBuffer d_win  = to_device(h_winning);
    DeviceBuffer d_acc  = to_device<std::int32_t>({kAccepted});
    DeviceBuffer d_base = to_device<std::int32_t>({kBasePos});
    DeviceBuffer d_row  = to_device<std::int32_t>({0});

    ops::speculative_compact_tree_state(
        static_cast<const std::int32_t*>(d_win.p), static_cast<const std::int32_t*>(d_acc.p),
        static_cast<const std::int32_t*>(d_base.p), static_cast<const std::int32_t*>(d_row.p),
        kv_layers.data(), kKvLayers, &gdn_comp, &dflash_comp, &qsa_comp,
        static_cast<const std::int32_t*>(d_src_lic.p), static_cast<std::int32_t*>(d_dst_lic.p),
        kDstW, nullptr);
    cuda_synchronize();

    // Check KV compaction
    for (int l = 0; l < kKvLayers; ++l) {
        const auto gk  = from_device<std::uint8_t>(d_k[l], h_k[l].size());
        const auto gv  = from_device<std::uint8_t>(d_v[l], h_v[l].size());
        const auto gks = from_device<std::uint8_t>(d_ks[l], h_ks[l].size());
        const auto gvs = from_device<std::uint8_t>(d_vs[l], h_vs[l].size());
        auto wk = h_k[l], wv = h_v[l], wks = h_ks[l], wvs = h_vs[l];
        for (int s = 1; s <= kAccepted; ++s) {
            const int src_p = kBasePos + h_winning[s];
            const int dst_p = kBasePos + s;
            const int sp = h_block_table[src_p / kPagedKVPageSize];
            const int dp = h_block_table[dst_p / kPagedKVPageSize];
            for (int h = 0; h < kKvHeads; ++h) {
                const std::size_t sc = cell_index(sp, h, src_p % kPagedKVPageSize);
                const std::size_t dc = cell_index(dp, h, dst_p % kPagedKVPageSize);
                std::copy_n(h_k[l].data() + sc * kCodeBytesPerCell, kCodeBytesPerCell,
                            wk.data() + dc * kCodeBytesPerCell);
                std::copy_n(h_v[l].data() + sc * kCodeBytesPerCell, kCodeBytesPerCell,
                            wv.data() + dc * kCodeBytesPerCell);
                std::copy_n(h_ks[l].data() + sc * kScaleBytesPerCell, kScaleBytesPerCell,
                            wks.data() + dc * kScaleBytesPerCell);
                std::copy_n(h_vs[l].data() + sc * kScaleBytesPerCell, kScaleBytesPerCell,
                            wvs.data() + dc * kScaleBytesPerCell);
            }
        }
        failures += verify_exact("compact kv k_pages", gk, wk);
        failures += verify_exact("compact kv v_pages", gv, wv);
        failures += verify_exact("compact kv k_scales", gks, wks);
        failures += verify_exact("compact kv v_scales", gvs, wvs);
    }

    // Check GDN 5-plane compaction
    auto check_gdn_plane = [&](const char* name, const DeviceBuffer& dst_buf,
                               const std::vector<std::uint8_t>& src_host, std::size_t col_b) {
        const auto got = from_device<std::uint8_t>(dst_buf, kGdnLayers * kDstMult * col_b);
        for (int l = 0; l < kGdnLayers; ++l) {
            for (int s = 0; s <= kAccepted; ++s) {
                const std::size_t s_off =
                    static_cast<std::size_t>(l) * kSrcMult * col_b +
                    static_cast<std::size_t>(h_winning[s]) * col_b;
                const std::size_t d_off =
                    static_cast<std::size_t>(l) * kDstMult * col_b + static_cast<std::size_t>(s) * col_b;
                std::vector<std::uint8_t> g_col(got.begin() + d_off, got.begin() + d_off + col_b);
                std::vector<std::uint8_t> w_col(src_host.begin() + s_off,
                                                src_host.begin() + s_off + col_b);
                failures += verify_exact(name, g_col, w_col);
            }
        }
    };
    check_gdn_plane("compact gdn conv", d_dst_conv, h_src_conv, kConvColB);
    check_gdn_plane("compact gdn key", d_dst_key, h_src_key, kKeyColB);
    check_gdn_plane("compact gdn val", d_dst_val, h_src_val, kValColB);
    check_gdn_plane("compact gdn gate", d_dst_gate, h_src_gate, kGateColB);
    check_gdn_plane("compact gdn beta", d_dst_beta, h_src_beta, kBetaColB);

    // Check DFlash lane-1 compaction + untouched lane 0
    const auto got_feat =
        from_device<std::uint16_t>(d_dst_feat, static_cast<std::size_t>(kFeatRows) * kDstW * 2);
    failures += verify_exact("compact dflash lane0 untouched",
                             std::vector<std::uint16_t>(got_feat.begin(),
                                                        got_feat.begin() + kFeatRows * kDstW),
                             std::vector<std::uint16_t>(kFeatRows * kDstW, 0xbeefu));
    for (int s = 0; s <= kAccepted; ++s) {
        const std::size_t d_off =
            (static_cast<std::size_t>(kDstW) + static_cast<std::size_t>(s)) * kFeatRows;
        const std::size_t s_off = static_cast<std::size_t>(h_winning[s]) * kFeatRows;
        std::vector<std::uint16_t> g_col(got_feat.begin() + d_off, got_feat.begin() + d_off + kFeatRows);
        std::vector<std::uint16_t> w_col(h_src_feat.begin() + s_off,
                                         h_src_feat.begin() + s_off + kFeatRows);
        failures += verify_exact("compact dflash feat", g_col, w_col);
    }

    // Check QSA raw keys compaction
    const auto got_qsa = from_device<std::uint16_t>(d_qsa, h_qsa.size());
    for (int l = 0; l < kQsaLayers; ++l) {
        for (int s = 0; s <= kAccepted; ++s) {
            const std::size_t d_off = (static_cast<std::size_t>(l) * M + s) * kQsaDim;
            const std::size_t s_off = (static_cast<std::size_t>(l) * M + h_winning[s]) * kQsaDim;
            std::vector<std::uint16_t> g_col(got_qsa.begin() + d_off, got_qsa.begin() + d_off + kQsaDim);
            std::vector<std::uint16_t> w_col(h_qsa.begin() + s_off, h_qsa.begin() + s_off + kQsaDim);
            failures += verify_exact("compact qsa raw keys", g_col, w_col);
        }
    }

    // Check licensed tokens
    failures += verify_exact("compact licensed tokens",
                             from_device<std::int32_t>(d_dst_lic, kAccepted + 1),
                             std::vector<std::int32_t>(h_src_lic.begin(),
                                                       h_src_lic.begin() + kAccepted + 1));
    return failures;
}

int tree_sequoia_exactness_case() {
    int failures = 0;
    constexpr int kM      = 8;
    constexpr int kQTopK  = 8;
    constexpr int kSeeds  = 40000;
    constexpr int kLength = 100;
    // Tree topology (DFS pre-order): 0 -> (1 -> (2 -> 3, 4), 5 -> 6, 7)
    const std::vector<std::int8_t> parents{-1, 0, 1, 2, 1, 0, 5, 0};
    const std::vector<std::int8_t> depths{0, 1, 2, 3, 2, 1, 2, 1};
    const std::vector<std::int32_t> q_tokens{0, 2, 4, 6, 10, 11, 12, 13};
    // Mismatched draft distribution q vs target p to stress both residual & outside draws.
    const std::vector<float> q_probs_base{0.08F, 0.14F, 0.22F, 0.24F, 0.12F, 0.09F, 0.06F, 0.05F};
    const std::vector<std::int32_t> p_tokens{0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    const std::vector<float> p_logits_top{2.4F, 2.0F, 1.7F, 1.3F, 0.9F, 0.5F, 0.1F, -0.3F, -0.8F, -1.2F};

    auto make_logits_and_exact_p0 = [&](int phys_rows, int dom, const ops::SamplingConfig& cfg) {
        std::vector<std::uint16_t> bits(static_cast<std::size_t>(phys_rows) * kM,
                                        f32_to_bf16(-18.0F));
        std::vector<double> exact_p0(static_cast<std::size_t>(dom), 0.0);
        std::vector<std::pair<float, int>> items;
        items.reserve(static_cast<std::size_t>(dom));
        for (int v = 0; v < dom; ++v) {
            float raw = -18.0F;
            for (std::size_t j = 0; j < p_tokens.size(); ++j) {
                if (v == p_tokens[j]) { raw = p_logits_top[j]; break; }
            }
            const std::uint16_t b16 = f32_to_bf16(raw);
            for (int c = 0; c < kM; ++c) {
                bits[static_cast<std::size_t>(c) * phys_rows + v] = b16;
            }
            items.emplace_back(bf16_to_f32(b16), v);
        }
        std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) { return a.first > b.first; }
            return a.second < b.second;
        });
        const float max_x    = items[0].first;
        const int max_cand   = (cfg.top_k > 0 && cfg.top_k < dom) ? cfg.top_k : dom;
        const float floor_v  = cfg.min_p > 0.0F ? max_x + cfg.temperature * std::log(cfg.min_p)
                                                : -std::numeric_limits<float>::infinity();
        std::vector<std::pair<int, double>> weights;
        double sum_minp = 0.0;
        for (int i = 0; i < max_cand; ++i) {
            if (items[static_cast<std::size_t>(i)].first < floor_v) { break; }
            const double w = std::exp(
                (static_cast<double>(items[static_cast<std::size_t>(i)].first) - max_x) /
                cfg.temperature);
            weights.emplace_back(items[static_cast<std::size_t>(i)].second, w);
            sum_minp += w;
        }
        double norm           = 0.0;
        int support           = 0;
        const double target_p = cfg.top_p * sum_minp;
        for (std::size_t i = 0; i < weights.size(); ++i) {
            norm += weights[i].second;
            support = static_cast<int>(i) + 1;
            if (cfg.top_p < 1.0F && norm >= target_p) { break; }
        }
        for (int i = 0; i < support; ++i) {
            exact_p0[static_cast<std::size_t>(weights[static_cast<std::size_t>(i)].first)] =
                weights[static_cast<std::size_t>(i)].second / norm;
        }
        return std::make_pair(bits, exact_p0);
    };

    auto sample_wo_replacement_3 = [&](std::mt19937_64& rng) {
        std::array<float, kQTopK> w{};
        for (int j = 0; j < kQTopK; ++j) { w[static_cast<std::size_t>(j)] = q_probs_base[j]; }
        std::array<std::int32_t, 3> out{};
        for (int m = 0; m < 3; ++m) {
            double rem = 0.0;
            for (int j = 0; j < kQTopK; ++j) { rem += w[static_cast<std::size_t>(j)]; }
            std::uniform_real_distribution<double> udist(0.0, rem);
            const double u = udist(rng);
            double acc     = 0.0;
            int pick       = 0;
            for (int j = 0; j < kQTopK; ++j) {
                if (w[static_cast<std::size_t>(j)] <= 0.0F) { continue; }
                acc += w[static_cast<std::size_t>(j)];
                pick = j;
                if (u < acc) { break; }
            }
            out[static_cast<std::size_t>(m)] = q_tokens[static_cast<std::size_t>(pick)];
            w[static_cast<std::size_t>(pick)] = 0.0F;
        }
        return out;
    };

    std::vector<std::int32_t> all_tree_ids(static_cast<std::size_t>(kSeeds) * kM, 0);
    std::mt19937_64 tree_rng(20261215ULL);
    for (int s = 0; s < kSeeds; ++s) {
        const auto c_root = sample_wo_replacement_3(tree_rng);
        const auto c_r0   = sample_wo_replacement_3(tree_rng);
        const auto c_r1   = sample_wo_replacement_3(tree_rng);
        std::int32_t* dst = &all_tree_ids[static_cast<std::size_t>(s) * kM];
        dst[0] = 99;
        dst[1] = c_root[0];
        dst[2] = c_r0[0];
        dst[3] = c_r1[0];
        dst[4] = c_r0[1];
        dst[5] = c_root[1];
        dst[6] = c_r1[0];
        dst[7] = c_root[2];
    }

    std::vector<std::int32_t> h_q_ids(static_cast<std::size_t>(kM) * kQTopK, -1);
    std::vector<float> h_q_probs(static_cast<std::size_t>(kM) * kQTopK, 0.0F);
    for (int u : {0, 1, 2, 5}) {
        for (int j = 0; j < kQTopK; ++j) {
            h_q_ids[static_cast<std::size_t>(u) * kQTopK + j]   = q_tokens[j];
            h_q_probs[static_cast<std::size_t>(u) * kQTopK + j] = q_probs_base[j];
        }
    }

    DeviceBuffer d_all_tids = to_device(all_tree_ids);
    DeviceBuffer d_parents  = to_device(parents);
    DeviceBuffer d_depths   = to_device(depths);
    DeviceBuffer d_count    = to_device<std::int32_t>({kM});
    DeviceBuffer d_extents  = to_device<std::int32_t>({kM - 1});
    DeviceBuffer d_q_ids    = to_device(h_q_ids);
    DeviceBuffer d_q_probs  = to_device(h_q_probs);
    DeviceBuffer d_targets  = to_device(std::vector<std::int32_t>(kM, 0));

    DeviceBuffer d_lens(static_cast<std::size_t>(kSeeds) * sizeof(std::int32_t));
    DeviceBuffer d_ancs(static_cast<std::size_t>(kSeeds) * sizeof(std::int32_t));
    DeviceBuffer d_lic(static_cast<std::size_t>(kSeeds) * kM * sizeof(std::int32_t));
    DeviceBuffer d_lcnt(static_cast<std::size_t>(kSeeds) * sizeof(std::int32_t));
    DeviceBuffer d_acc(static_cast<std::size_t>(kSeeds) * sizeof(std::int32_t));
    DeviceBuffer d_win(static_cast<std::size_t>(kSeeds) * kM * sizeof(std::int32_t));
    DeviceBuffer d_leaf(static_cast<std::size_t>(kSeeds) * sizeof(std::int32_t));

    struct TierCase {
        const char* name;
        int domain;
        int phys_rows;
        int tier_hint;
        int top_k;
        float top_p;
        float min_p;
    };
    const std::vector<TierCase> cases{
        {"sequoia_domain257_topk20", 257, 257, 2, 20, 0.95F, 0.05F},
        {"sequoia_domain257_topk0", 257, 257, 0, 0, 0.95F, 0.0F},
        {"sequoia_domain32769_tier2_topk20", 32769, 32896, 2, 20, 0.95F, 0.05F},
        {"sequoia_domain32769_tier0_histwide", 32769, 32896, 0, 0, 0.95F, 0.0F},
        {"sequoia_domain32769_tier3_exactsplit", 32769, 32896, 3, 0, 1.0F, 0.0F},
    };

    const std::size_t ws_max = ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(
        32769, kM - 1, kM - 1, 1, 1, /*split_routes=*/true);
    WorkspaceArena workspace(std::max<std::size_t>(4096, ws_max));
    const int prev_tier = ops::detail::speculative_round_get_tier_hint();

    for (const auto& tc : cases) {
        ops::SamplingConfig base_cfg{};
        base_cfg.temperature = 1.0F;
        base_cfg.top_k       = tc.top_k;
        base_cfg.top_p       = tc.top_p;
        base_cfg.min_p       = tc.min_p;

        const auto [logits_bits, exact_p0] =
            make_logits_and_exact_p0(tc.phys_rows, tc.domain, base_cfg);
        DeviceBuffer d_logits = to_device(logits_bits);

        std::vector<ops::SamplingConfig> cfgs(static_cast<std::size_t>(kSeeds), base_cfg);
        for (int s = 0; s < kSeeds; ++s) {
            cfgs[static_cast<std::size_t>(s)].seed = static_cast<unsigned long long>(s + 1);
        }
        DeviceBuffer d_cfgs = to_device(cfgs);
        const std::vector<std::int32_t> init_lens(static_cast<std::size_t>(kSeeds), kLength);
        const std::vector<std::int32_t> init_ancs(static_cast<std::size_t>(kSeeds), 99);
        CUDA_CHECK(cudaMemcpy(d_lens.p, init_lens.data(), init_lens.size() * sizeof(std::int32_t),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ancs.p, init_ancs.data(), init_ancs.size() * sizeof(std::int32_t),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_lic.p, 0, static_cast<std::size_t>(kSeeds) * kM * sizeof(std::int32_t)));
        CUDA_CHECK(cudaMemset(d_acc.p, 0, static_cast<std::size_t>(kSeeds) * sizeof(std::int32_t)));

        Tensor t_targets(d_targets.p, DType::I32, {kM, 1});
        Tensor t_logits(d_logits.p, DType::BF16, {tc.phys_rows, kM, 1});
        Tensor t_extents(d_extents.p, DType::I32, {1});

        ops::detail::speculative_round_set_tier_hint(tc.tier_hint);
        for (int s = 0; s < kSeeds; ++s) {
            ops::SpeculativeTreeSpec spec{};
            spec.tree_ids      = static_cast<const std::int32_t*>(d_all_tids.p) + s * kM;
            spec.tree_parents  = static_cast<const std::int8_t*>(d_parents.p);
            spec.tree_depths   = static_cast<const std::int8_t*>(d_depths.p);
            spec.tree_count    = static_cast<const std::int32_t*>(d_count.p);
            spec.max_nodes     = kM;
            spec.winning_nodes = static_cast<std::int32_t*>(d_win.p) + s * kM;
            spec.winning_leaf  = static_cast<std::int32_t*>(d_leaf.p) + s;
            spec.tree_q_ids    = static_cast<const std::int32_t*>(d_q_ids.p);
            spec.tree_q_probs  = static_cast<const float*>(d_q_probs.p);
            spec.tree_q_top_k  = kQTopK;

            Tensor t_len(static_cast<std::int32_t*>(d_lens.p) + s, DType::I32, {1});
            Tensor t_anc(static_cast<std::int32_t*>(d_ancs.p) + s, DType::I32, {1});
            Tensor t_lic(static_cast<std::int32_t*>(d_lic.p) + s * kM, DType::I32, {kM, 1});
            Tensor t_lc(static_cast<std::int32_t*>(d_lcnt.p) + s, DType::I32, {1});
            Tensor t_acc(static_cast<std::int32_t*>(d_acc.p) + s, DType::I32, {1});
            const auto* cfg_ptr = static_cast<const ops::SamplingConfig*>(d_cfgs.p) + s;
            ops::speculative_accept_tree_drafts(spec, t_targets, t_logits, t_extents, t_len, t_anc,
                                                t_lic, t_lc, t_acc, tc.domain, cfg_ptr, workspace,
                                                nullptr);
        }
        cuda_synchronize();

        const auto h_lic =
            from_device<std::int32_t>(d_lic.p, static_cast<std::size_t>(kSeeds) * kM);
        std::vector<double> emp(static_cast<std::size_t>(tc.domain), 0.0);
        for (int s = 0; s < kSeeds; ++s) {
            const int tok0 = h_lic[static_cast<std::size_t>(s) * kM];
            if (tok0 >= 0 && tok0 < tc.domain) { emp[static_cast<std::size_t>(tok0)] += 1.0; }
        }
        double l1 = 0.0;
        for (int v = 0; v < tc.domain; ++v) {
            l1 += std::abs(emp[static_cast<std::size_t>(v)] / static_cast<double>(kSeeds) -
                           exact_p0[static_cast<std::size_t>(v)]);
        }
        if (!(l1 < 0.015)) {
            std::cerr << tc.name << " L1=" << l1 << " exceeds 0.015\n";
            ++failures;
        }
    }

    // 2. Verify E[accept_tree] > E[accept_linear] + 0.25 with aligned low-confidence p0 (~0.33).
    {
        constexpr int dom        = 32769;
        constexpr int phys       = 32896;
        constexpr int kLiftSeeds = 4000;
        ops::SamplingConfig cfg{};
        cfg.temperature = 1.0F;
        cfg.top_k       = 20;
        cfg.top_p       = 0.95F;
        // Build logits where col 0 has diffuse uncertainty (`p_0` ~0.32 max) and col 1..7 have
        // concentrated top-3 uncertainty (`p_c` ~{0.42, 0.28, 0.15}), while `q` covers top-3 well
        // but misses top-1 ~50% per single draw so 3-branch Sequoia recovers strongly over linear.
        auto [logits_lift, exact_p0] = make_logits_and_exact_p0(phys, dom, cfg);
        (void)exact_p0;
        const std::vector<float> col0_logits{2.8F, 2.55F, 2.25F, 1.25F, -18.0F, -18.0F, -18.0F, -18.0F};
        const std::vector<float> colc_logits{3.0F, 2.55F, 2.10F, 1.40F, -18.0F, -18.0F, -18.0F, -18.0F};
        for (int j = 0; j < kQTopK; ++j) {
            logits_lift[p_tokens[j]] = f32_to_bf16(col0_logits[static_cast<std::size_t>(j)]);
        }
        for (int c = 1; c < kM; ++c) {
            for (int j = 0; j < kQTopK; ++j) {
                logits_lift[static_cast<std::size_t>(c) * phys + p_tokens[j]] =
                    f32_to_bf16(colc_logits[static_cast<std::size_t>(j)]);
            }
        }
        const std::vector<float> q_root{0.06F, 0.14F, 0.35F, 0.40F, 0.05F, 0.0F, 0.0F, 0.0F};
        const std::vector<float> q_cont{0.10F, 0.20F, 0.35F, 0.30F, 0.05F, 0.0F, 0.0F, 0.0F};
        std::vector<std::int32_t> q_ids_aligned(kQTopK, 0);
        for (int j = 0; j < kQTopK; ++j) {
            q_ids_aligned[static_cast<std::size_t>(j)] = p_tokens[static_cast<std::size_t>(j)];
        }

        auto sample_wo_p = [&](std::mt19937_64& rng, const std::vector<float>& q_src) {
            std::array<float, kQTopK> w{};
            for (int j = 0; j < kQTopK; ++j) { w[static_cast<std::size_t>(j)] = q_src[j]; }
            std::array<std::int32_t, 3> out{};
            for (int m = 0; m < 3; ++m) {
                double rem = 0.0;
                for (int j = 0; j < kQTopK; ++j) { rem += w[static_cast<std::size_t>(j)]; }
                std::uniform_real_distribution<double> udist(0.0, rem);
                const double u = udist(rng);
                double acc     = 0.0;
                int pick       = 0;
                for (int j = 0; j < kQTopK; ++j) {
                    if (w[static_cast<std::size_t>(j)] <= 0.0F) { continue; }
                    acc += w[static_cast<std::size_t>(j)];
                    pick = j;
                    if (u < acc) { break; }
                }
                out[static_cast<std::size_t>(m)] = q_ids_aligned[static_cast<std::size_t>(pick)];
                w[static_cast<std::size_t>(pick)] = 0.0F;
            }
            return out;
        };

        std::vector<std::int32_t> lift_tids(static_cast<std::size_t>(kLiftSeeds) * kM, 0);
        std::vector<std::int32_t> lin_tids(static_cast<std::size_t>(kLiftSeeds) * kM, 0);
        std::vector<std::int8_t> lin_pars{-1, 0, 1, 2, 3, 4, 5, 6};
        std::vector<std::int8_t> lin_deps{0, 1, 2, 3, 4, 5, 6, 7};
        std::mt19937_64 l_rng(7777ULL);
        for (int s = 0; s < kLiftSeeds; ++s) {
            const auto c_root = sample_wo_p(l_rng, q_root);
            const auto c_r0   = sample_wo_p(l_rng, q_cont);
            const auto c_r0_0 = sample_wo_p(l_rng, q_cont);
            const auto c_r1   = sample_wo_p(l_rng, q_cont);
            std::int32_t* td  = &lift_tids[static_cast<std::size_t>(s) * kM];
            td[0] = 99; td[1] = c_root[0]; td[2] = c_r0[0]; td[3] = c_r0_0[0];
            td[4] = c_r0[1]; td[5] = c_root[1]; td[6] = c_r1[0]; td[7] = c_root[2];

            std::int32_t* ld = &lin_tids[static_cast<std::size_t>(s) * kM];
            ld[0] = 99; ld[1] = c_root[0]; ld[2] = c_r0[0]; ld[3] = c_r0_0[0];
            ld[4] = c_r0[1]; ld[5] = c_r1[0]; ld[6] = c_r0_0[1]; ld[7] = c_r1[1];
        }

        std::vector<std::int32_t> lq_ids(static_cast<std::size_t>(kM) * kQTopK, -1);
        std::vector<float> lq_probs(static_cast<std::size_t>(kM) * kQTopK, 0.0F);
        for (int u = 0; u < kM; ++u) {
            const auto& q_src = (u == 0) ? q_root : q_cont;
            for (int j = 0; j < kQTopK; ++j) {
                lq_ids[static_cast<std::size_t>(u) * kQTopK + j]   = q_ids_aligned[j];
                lq_probs[static_cast<std::size_t>(u) * kQTopK + j] = q_src[j];
            }
        }
        DeviceBuffer dl_logits  = to_device(logits_lift);
        DeviceBuffer dl_q_ids   = to_device(lq_ids);
        DeviceBuffer dl_q_probs = to_device(lq_probs);
        DeviceBuffer dl_tids    = to_device(lift_tids);
        DeviceBuffer dl_ltids   = to_device(lin_tids);
        DeviceBuffer dl_lpars   = to_device(lin_pars);
        DeviceBuffer dl_ldeps   = to_device(lin_deps);

        std::vector<ops::SamplingConfig> lcfgs(kLiftSeeds, cfg);
        for (int s = 0; s < kLiftSeeds; ++s) { lcfgs[s].seed = static_cast<unsigned long long>(s + 1); }
        DeviceBuffer dl_cfgs = to_device(lcfgs);

        auto run_mean_acc = [&](const DeviceBuffer& tids_b, const DeviceBuffer& pars_b,
                                const DeviceBuffer& deps_b) {
            const std::vector<std::int32_t> init_lens(kLiftSeeds, kLength);
            const std::vector<std::int32_t> init_ancs(kLiftSeeds, 99);
            CUDA_CHECK(cudaMemcpy(d_lens.p, init_lens.data(), kLiftSeeds * sizeof(std::int32_t),
                                  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ancs.p, init_ancs.data(), kLiftSeeds * sizeof(std::int32_t),
                                  cudaMemcpyHostToDevice));
            Tensor t_targets(d_targets.p, DType::I32, {kM, 1});
            Tensor t_logits(dl_logits.p, DType::BF16, {phys, kM, 1});
            Tensor t_extents(d_extents.p, DType::I32, {1});
            ops::detail::speculative_round_set_tier_hint(2);
            for (int s = 0; s < kLiftSeeds; ++s) {
                ops::SpeculativeTreeSpec spec{};
                spec.tree_ids      = static_cast<const std::int32_t*>(tids_b.p) + s * kM;
                spec.tree_parents  = static_cast<const std::int8_t*>(pars_b.p);
                spec.tree_depths   = static_cast<const std::int8_t*>(deps_b.p);
                spec.tree_count    = static_cast<const std::int32_t*>(d_count.p);
                spec.max_nodes     = kM;
                spec.winning_nodes = static_cast<std::int32_t*>(d_win.p) + s * kM;
                spec.winning_leaf  = static_cast<std::int32_t*>(d_leaf.p) + s;
                spec.tree_q_ids    = static_cast<const std::int32_t*>(dl_q_ids.p);
                spec.tree_q_probs  = static_cast<const float*>(dl_q_probs.p);
                spec.tree_q_top_k  = kQTopK;

                Tensor t_len(static_cast<std::int32_t*>(d_lens.p) + s, DType::I32, {1});
                Tensor t_anc(static_cast<std::int32_t*>(d_ancs.p) + s, DType::I32, {1});
                Tensor t_lic(static_cast<std::int32_t*>(d_lic.p) + s * kM, DType::I32, {kM, 1});
                Tensor t_lc(static_cast<std::int32_t*>(d_lcnt.p) + s, DType::I32, {1});
                Tensor t_acc(static_cast<std::int32_t*>(d_acc.p) + s, DType::I32, {1});
                ops::speculative_accept_tree_drafts(
                    spec, t_targets, t_logits, t_extents, t_len, t_anc, t_lic, t_lc, t_acc, dom,
                    static_cast<const ops::SamplingConfig*>(dl_cfgs.p) + s, workspace, nullptr);
            }
            cuda_synchronize();
            const auto h_acc = from_device<std::int32_t>(d_acc.p, kLiftSeeds);
            double sum       = 0.0;
            for (int a : h_acc) { sum += static_cast<double>(a); }
            return sum / static_cast<double>(kLiftSeeds);
        };

        const double mean_tree   = run_mean_acc(dl_tids, d_parents, d_depths);
        const double mean_linear = run_mean_acc(dl_ltids, dl_lpars, dl_ldeps);
        if (!(mean_tree > mean_linear + 0.25)) {
            std::cerr << "sequoia acceptance lift insufficient: tree=" << mean_tree
                      << " linear=" << mean_linear << '\n';
            ++failures;
        }
    }

    ops::detail::speculative_round_set_tier_hint(prev_tier);
    return failures;
}


int tree_multi_lane_and_m32_case() {
    int failures = 0;

    // 1. Multi-lane B=4, M=16 speculative_prepare_tree_positions (per-lane depths & shared depths)
    {
        constexpr int B = 4;
        constexpr int M = 16;
        std::vector<std::int8_t> h_deps(static_cast<std::size_t>(B) * M, 0);
        for (int b = 0; b < B; ++b) {
            for (int i = 0; i < M; ++i) {
                h_deps[static_cast<std::size_t>(b) * M + i] = static_cast<std::int8_t>((i + b) % 5);
            }
            h_deps[static_cast<std::size_t>(b) * M] = 0;
        }
        const std::vector<std::int32_t> h_base_c{100, 210, 320, 430};
        const std::vector<std::int32_t> h_base_r{110, 225, 340, 455};
        const std::vector<std::int32_t> h_cnt{16, 12, 8, 15};

        DeviceBuffer d_deps = to_device(h_deps), d_bc = to_device(h_base_c),
                     d_br = to_device(h_base_r), d_cnt = to_device(h_cnt);
        GuardedDeviceBuffer d_cpos(static_cast<std::size_t>(B) * M * sizeof(std::int32_t));
        GuardedDeviceBuffer d_rpos(static_cast<std::size_t>(B) * M * sizeof(std::int32_t));
        GuardedDeviceBuffer d_comp(static_cast<std::size_t>(B) * M * sizeof(std::int32_t));
        GuardedDeviceBuffer d_df_r(static_cast<std::size_t>(B) * M * sizeof(std::int32_t));

        Tensor t_deps(d_deps.p, DType::I8, {M, B});
        Tensor t_bc(d_bc.p, DType::I32, {B}), t_br(d_br.p, DType::I32, {B}),
            t_cnt(d_cnt.p, DType::I32, {B});
        Tensor t_cpos(d_cpos.data(), DType::I32, {M, B});
        Tensor t_rpos(d_rpos.data(), DType::I32, {M, B});
        Tensor t_comp(d_comp.data(), DType::I32, {M, B});
        Tensor t_dfr(d_df_r.data(), DType::I32, {M, B});

        ops::speculative_prepare_tree_positions(t_deps, t_bc, t_cpos, t_rpos, nullptr, &t_br,
                                                &t_comp, &t_cnt, &t_dfr);
        cuda_synchronize();

        std::vector<std::int32_t> want_c(B * M), want_r(B * M), want_comp(B * M), want_dfr(B * M);
        for (int b = 0; b < B; ++b) {
            const int act = h_cnt[b];
            for (int i = 0; i < M; ++i) {
                const std::size_t off = static_cast<std::size_t>(b) * M + i;
                const int di          = (i < act) ? h_deps[off] : 0;
                want_c[off]           = h_base_c[b] + std::min(i, act - 1);
                want_r[off]           = h_base_r[b] + di;
                want_comp[off]        = h_base_r[b] + i;
                want_dfr[off]         = h_base_c[b] + di;
            }
        }
        failures += verify_exact("b4 tree_pos cache", read<std::int32_t>(d_cpos, B * M), want_c);
        failures += verify_exact("b4 tree_pos rope", read<std::int32_t>(d_rpos, B * M), want_r);
        failures += verify_exact("b4 tree_pos compact", read<std::int32_t>(d_comp, B * M), want_comp);
        failures += verify_exact("b4 tree_pos dflash_rope", read<std::int32_t>(d_df_r, B * M), want_dfr);
        failures += d_cpos.verify_guards("b4 tree_pos cache guards");
        failures += d_rpos.verify_guards("b4 tree_pos rope guards");
        failures += d_comp.verify_guards("b4 tree_pos compact guards");
        failures += d_df_r.verify_guards("b4 tree_pos dflash guards");
    }

    // 2. Multi-lane B=4, M=16 Mode A & Sequoia equivalence vs 4 independent B=1 runs
    //    Includes mixed sampling configs (greedy, untruncated, filtered top_p, top_k+penalties),
    //    distinct per-lane tree_count, and ScopedSpeculativeTreeContext + select_accepted_hidden.
    {
        constexpr int B      = 4;
        constexpr int M      = 16;
        constexpr int QTopK  = 8;
        constexpr int D      = 64;
        const int prev_tier  = ops::detail::speculative_round_get_tier_hint();

        const std::vector<std::int8_t> base_par{-1, 0, 1, 2, 0, 4, 5, 1, 7, 0, 9, 10, 2, 12, 4, 14};
        const std::vector<std::int8_t> base_dep{0, 1, 2, 3, 1, 2, 3, 2, 3, 1, 2, 3, 3, 4, 2, 3};
        const std::vector<std::int32_t> h_cnt{16, 11, 14, 7};
        const std::vector<std::int32_t> h_ext{15, 15, 15, 15};
        const std::vector<std::int32_t> h_len_init{64, 128, 256, 512};

        std::vector<std::int32_t> h_tids(B * M, 0), h_anc(B, 0);
        std::vector<std::int8_t> h_pars(B * M, 0), h_deps(B * M, 0);
        for (int b = 0; b < B; ++b) {
            h_anc[b] = 10 + b * 13;
            for (int u = 0; u < M; ++u) {
                h_tids[b * M + u] = (u == 0) ? h_anc[b] : ((b * 17 + u * 7 + 5) % 240);
                h_pars[b * M + u] = base_par[u];
                h_deps[b * M + u] = base_dep[u];
            }
        }

        for (const auto& [dom, phys] : std::vector<std::pair<int, int>>{{257, 257}, {32769, 32896}}) {
            std::vector<std::int32_t> h_counts_flat(static_cast<std::size_t>(B) * dom, 0);
            for (int b = 0; b < B; ++b) {
                h_counts_flat[static_cast<std::size_t>(b) * dom + h_tids[b * M + 1]] = 1;
                h_counts_flat[static_cast<std::size_t>(b) * dom + h_tids[b * M + 4]] = 2;
            }
            DeviceBuffer d_counts_b = to_device(h_counts_flat);

            std::vector<ops::SamplingConfig> cfgs_mixed(B);
            cfgs_mixed[0].temperature = 0.0F;
            cfgs_mixed[1].temperature = 1.0F;
            cfgs_mixed[1].seed        = 1111ULL;
            cfgs_mixed[2].temperature = 0.9F;
            cfgs_mixed[2].top_p       = 0.92F;
            cfgs_mixed[2].min_p       = 0.05F;
            cfgs_mixed[2].seed        = 2222ULL;
            cfgs_mixed[3].temperature        = 1.0F;
            cfgs_mixed[3].top_k              = 16;
            cfgs_mixed[3].top_p              = 0.95F;
            cfgs_mixed[3].min_p              = 0.04F;
            cfgs_mixed[3].presence_penalty   = 0.3F;
            cfgs_mixed[3].frequency_penalty  = 0.2F;
            cfgs_mixed[3].repetition_penalty = 1.15F;
            cfgs_mixed[3].seed               = 3333ULL;
            for (int b = 0; b < B; ++b) {
                cfgs_mixed[b].token_counts =
                    static_cast<std::int32_t*>(d_counts_b.p) + static_cast<std::size_t>(b) * dom;
            }

            std::vector<std::uint16_t> h_logits(static_cast<std::size_t>(B) * M * phys,
                                                f32_to_bf16(-5.0F));
            std::mt19937 rng(static_cast<std::uint32_t>(dom + 9001));
            std::uniform_real_distribution<float> udist(-1.5F, 0.5F);
            std::vector<std::int32_t> h_targets(B * M, 0);
            for (int b = 0; b < B; ++b) {
                for (int c = 0; c < M; ++c) {
                    const std::size_t base =
                        (static_cast<std::size_t>(b) * M + c) * static_cast<std::size_t>(phys);
                    for (int v = 0; v < dom; ++v) {
                        h_logits[base + static_cast<std::size_t>(v)] = f32_to_bf16(udist(rng));
                    }
                    int best_v = 0;
                    float best_x = -1e9F;
                    for (int ch = c + 1; ch < M; ++ch) {
                        if (h_pars[b * M + ch] == c) {
                            const int tok = h_tids[b * M + ch];
                            h_logits[base + static_cast<std::size_t>(tok)] = f32_to_bf16(1.8F);
                            best_v = tok;
                            best_x = 1.8F;
                        }
                    }
                    if (best_x < 0.0F) { best_v = 3; h_logits[base + 3] = f32_to_bf16(1.2F); }
                    h_targets[b * M + c] = best_v;
                }
            }

            std::vector<std::int32_t> h_q_ids(static_cast<std::size_t>(B) * M * QTopK, -1);
            std::vector<float> h_q_probs(static_cast<std::size_t>(B) * M * QTopK, 0.0F);
            for (int b = 0; b < B; ++b) {
                for (int u = 0; u < M; ++u) {
                    std::vector<std::int32_t> cands;
                    for (int v = u + 1; v < M; ++v) {
                        if (h_pars[b * M + v] == u) { cands.push_back(h_tids[b * M + v]); }
                    }
                    for (int j = 0; j < QTopK; ++j) {
                        const std::size_t off =
                            (static_cast<std::size_t>(b) * M + u) * QTopK + j;
                        if (j < static_cast<int>(cands.size())) {
                            h_q_ids[off]   = cands[j];
                            h_q_probs[off] = 0.25F;
                        } else {
                            h_q_ids[off]   = (b * 11 + u * 5 + j * 3 + 1) % dom;
                            h_q_probs[off] = 0.0625F;
                        }
                    }
                }
            }

            std::vector<std::uint16_t> h_hidden(static_cast<std::size_t>(B) * M * D);
            for (std::size_t i = 0; i < h_hidden.size(); ++i) {
                h_hidden[i] = static_cast<std::uint16_t>(0x3c00u + (i % 1024));
            }

            auto run_mode = [&](bool sequoia, int tier) {
                ops::detail::speculative_round_set_tier_hint(tier);
                std::vector<ops::SamplingConfig> cfgs_b = cfgs_mixed;
                DeviceBuffer d_counts_solo = to_device(h_counts_flat);
                DeviceBuffer d_counts_batched = to_device(h_counts_flat);
                std::vector<ops::SamplingConfig> cfgs_batched = cfgs_mixed;
                for (int b = 0; b < B; ++b) {
                    cfgs_b[b].token_counts =
                        static_cast<std::int32_t*>(d_counts_solo.p) + static_cast<std::size_t>(b) * dom;
                    cfgs_batched[b].token_counts =
                        static_cast<std::int32_t*>(d_counts_batched.p) + static_cast<std::size_t>(b) * dom;
                    if (tier == 2) {
                        cfgs_b[b].temperature = cfgs_batched[b].temperature = (b == 0 ? 0.0F : 1.0F);
                        cfgs_b[b].top_k = cfgs_batched[b].top_k = (b == 0 ? 0 : 16);
                        cfgs_b[b].top_p = cfgs_batched[b].top_p = 0.95F;
                    } else if (tier == 3) {
                        cfgs_b[b].temperature = cfgs_batched[b].temperature = (b == 0 ? 0.0F : 1.0F);
                        cfgs_b[b].top_k = cfgs_batched[b].top_k = 0;
                        cfgs_b[b].top_p = cfgs_batched[b].top_p = 1.0F;
                    } else if (tier == 1) {
                        cfgs_b[b].temperature = cfgs_batched[b].temperature = 0.0F;
                    }
                }

                // Batched B=4 call via ScopedSpeculativeTreeContext + select_accepted_hidden
                DeviceBuffer d_tids = to_device(h_tids), d_pars = to_device(h_pars),
                             d_deps = to_device(h_deps), d_cnt = to_device(h_cnt),
                             d_ext = to_device(h_ext), d_tgts = to_device(h_targets),
                             d_log = to_device(h_logits), d_qids = to_device(h_q_ids),
                             d_qprbs = to_device(h_q_probs), d_hid = to_device(h_hidden),
                             d_cfg_b = to_device(cfgs_batched);
                DeviceBuffer d_len_b = to_device(h_len_init), d_anc_b = to_device(h_anc);
                DeviceBuffer d_lic_b(B * M * sizeof(std::int32_t)),
                    d_lcnt_b(B * sizeof(std::int32_t)), d_acc_b(B * sizeof(std::int32_t)),
                    d_win_b(B * M * sizeof(std::int32_t)), d_leaf_b(B * sizeof(std::int32_t)),
                    d_sel_b(B * D * sizeof(std::uint16_t));
                std::vector<std::int32_t> h_drafts_b(B * (M - 1));
                for (int b = 0; b < B; ++b) {
                    for (int j = 0; j < M - 1; ++j) {
                        h_drafts_b[b * (M - 1) + j] = h_tids[b * M + 1 + j];
                    }
                }
                DeviceBuffer d_drf_b = to_device(h_drafts_b);

                WorkspaceArena ws_b(std::max<std::size_t>(
                    4096, ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(
                              dom, M - 1, M - 1, B, B, /*split_routes=*/true)));

                ops::SpeculativeTreeSpec spec_b{};
                spec_b.tree_ids      = static_cast<const std::int32_t*>(d_tids.p);
                spec_b.tree_parents  = static_cast<const std::int8_t*>(d_pars.p);
                spec_b.tree_depths   = static_cast<const std::int8_t*>(d_deps.p);
                spec_b.tree_count    = static_cast<const std::int32_t*>(d_cnt.p);
                spec_b.max_nodes     = M;
                spec_b.winning_nodes = static_cast<std::int32_t*>(d_win_b.p);
                spec_b.winning_leaf  = static_cast<std::int32_t*>(d_leaf_b.p);
                if (sequoia) {
                    spec_b.tree_q_ids   = static_cast<const std::int32_t*>(d_qids.p);
                    spec_b.tree_q_probs = static_cast<const float*>(d_qprbs.p);
                    spec_b.tree_q_top_k = QTopK;
                }

                Tensor t_tgts_b(d_tgts.p, DType::I32, {M, B});
                Tensor t_log_b(d_log.p, DType::BF16, {phys, M, B});
                Tensor t_drf_b(d_drf_b.p, DType::I32, {M - 1, B});
                Tensor t_ext_b(d_ext.p, DType::I32, {B}), t_len_b(d_len_b.p, DType::I32, {B}),
                    t_anc_b(d_anc_b.p, DType::I32, {B}), t_lic_b(d_lic_b.p, DType::I32, {M, B}),
                    t_lcnt_b(d_lcnt_b.p, DType::I32, {B}), t_acc_b(d_acc_b.p, DType::I32, {B});
                Tensor t_hid_b(d_hid.p, DType::BF16, {D, M, B}),
                    t_sel_b(d_sel_b.p, DType::BF16, {D, B});
                {
                    ops::ScopedSpeculativeTreeContext tls(&spec_b, d_hid.p, d_acc_b.p);
                    ops::speculative_accept_greedy_drafts(
                        t_tgts_b, t_log_b, t_drf_b, t_ext_b, t_len_b, t_anc_b, t_lic_b, t_lcnt_b,
                        t_acc_b, dom, static_cast<const ops::SamplingConfig*>(d_cfg_b.p), ws_b,
                        nullptr);
                    ops::speculative_select_accepted_hidden(t_hid_b, t_acc_b, t_sel_b, nullptr);
                }
                cuda_synchronize();

                const auto got_acc  = from_device<std::int32_t>(d_acc_b.p, B);
                const auto got_len  = from_device<std::int32_t>(d_len_b.p, B);
                const auto got_anc  = from_device<std::int32_t>(d_anc_b.p, B);
                const auto got_lcnt = from_device<std::int32_t>(d_lcnt_b.p, B);
                const auto got_lic  = from_device<std::int32_t>(d_lic_b.p, B * M);
                const auto got_win  = from_device<std::int32_t>(d_win_b.p, B * M);
                const auto got_leaf = from_device<std::int32_t>(d_leaf_b.p, B);
                const auto got_hid  = from_device<std::uint16_t>(d_sel_b.p, B * D);
                const auto got_tcnt = from_device<std::int32_t>(d_counts_batched.p, B * dom);

                // Compare against 4 standalone B=1 runs
                WorkspaceArena ws_s(std::max<std::size_t>(
                    4096, ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(
                              dom, M - 1, M - 1, 1, 1, /*split_routes=*/true)));
                for (int b = 0; b < B; ++b) {
                    DeviceBuffer s_tids = to_device(std::vector<std::int32_t>(
                        h_tids.begin() + b * M, h_tids.begin() + (b + 1) * M));
                    DeviceBuffer s_pars = to_device(std::vector<std::int8_t>(
                        h_pars.begin() + b * M, h_pars.begin() + (b + 1) * M));
                    DeviceBuffer s_deps = to_device(std::vector<std::int8_t>(
                        h_deps.begin() + b * M, h_deps.begin() + (b + 1) * M));
                    DeviceBuffer s_cnt  = to_device<std::int32_t>({h_cnt[b]});
                    DeviceBuffer s_ext  = to_device<std::int32_t>({h_ext[b]});
                    DeviceBuffer s_len  = to_device<std::int32_t>({h_len_init[b]});
                    DeviceBuffer s_anc  = to_device<std::int32_t>({h_anc[b]});
                    DeviceBuffer s_tgts = to_device(std::vector<std::int32_t>(
                        h_targets.begin() + b * M, h_targets.begin() + (b + 1) * M));
                    DeviceBuffer s_log  = to_device(std::vector<std::uint16_t>(
                        h_logits.begin() + static_cast<std::size_t>(b) * M * phys,
                        h_logits.begin() + static_cast<std::size_t>(b + 1) * M * phys));
                    DeviceBuffer s_qi   = to_device(std::vector<std::int32_t>(
                        h_q_ids.begin() + static_cast<std::size_t>(b) * M * QTopK,
                        h_q_ids.begin() + static_cast<std::size_t>(b + 1) * M * QTopK));
                    DeviceBuffer s_qp   = to_device(std::vector<float>(
                        h_q_probs.begin() + static_cast<std::size_t>(b) * M * QTopK,
                        h_q_probs.begin() + static_cast<std::size_t>(b + 1) * M * QTopK));
                    DeviceBuffer s_cfg  = to_device<ops::SamplingConfig>({cfgs_b[b]});
                    DeviceBuffer s_lic(M * sizeof(std::int32_t)), s_lcnt(sizeof(std::int32_t)),
                        s_acc(sizeof(std::int32_t)), s_win(M * sizeof(std::int32_t)),
                        s_leaf(sizeof(std::int32_t));

                    ops::SpeculativeTreeSpec s_spec{};
                    s_spec.tree_ids      = static_cast<const std::int32_t*>(s_tids.p);
                    s_spec.tree_parents  = static_cast<const std::int8_t*>(s_pars.p);
                    s_spec.tree_depths   = static_cast<const std::int8_t*>(s_deps.p);
                    s_spec.tree_count    = static_cast<const std::int32_t*>(s_cnt.p);
                    s_spec.max_nodes     = M;
                    s_spec.winning_nodes = static_cast<std::int32_t*>(s_win.p);
                    s_spec.winning_leaf  = static_cast<std::int32_t*>(s_leaf.p);
                    if (sequoia) {
                        s_spec.tree_q_ids   = static_cast<const std::int32_t*>(s_qi.p);
                        s_spec.tree_q_probs = static_cast<const float*>(s_qp.p);
                        s_spec.tree_q_top_k = QTopK;
                    }
                    Tensor ts_tgts(s_tgts.p, DType::I32, {M, 1});
                    Tensor ts_log(s_log.p, DType::BF16, {phys, M, 1});
                    Tensor ts_ext(s_ext.p, DType::I32, {1}), ts_len(s_len.p, DType::I32, {1}),
                        ts_anc(s_anc.p, DType::I32, {1}), ts_lic(s_lic.p, DType::I32, {M, 1}),
                        ts_lc(s_lcnt.p, DType::I32, {1}), ts_acc(s_acc.p, DType::I32, {1});
                    ops::speculative_accept_tree_drafts(
                        s_spec, ts_tgts, ts_log, ts_ext, ts_len, ts_anc, ts_lic, ts_lc, ts_acc, dom,
                        static_cast<const ops::SamplingConfig*>(s_cfg.p), ws_s, nullptr);
                    cuda_synchronize();

                    const auto ref_acc  = from_device<std::int32_t>(s_acc.p, 1)[0];
                    const auto ref_len  = from_device<std::int32_t>(s_len.p, 1)[0];
                    const auto ref_anc  = from_device<std::int32_t>(s_anc.p, 1)[0];
                    const auto ref_lcnt = from_device<std::int32_t>(s_lcnt.p, 1)[0];
                    const auto ref_leaf = from_device<std::int32_t>(s_leaf.p, 1)[0];
                    const auto ref_lic  = from_device<std::int32_t>(s_lic.p, M);
                    const auto ref_win  = from_device<std::int32_t>(s_win.p, M);

                    if (got_acc[b] != ref_acc || got_len[b] != ref_len || got_anc[b] != ref_anc ||
                        got_lcnt[b] != ref_lcnt || got_leaf[b] != ref_leaf) {
                        std::cerr << "B=4 verify mismatch seq=" << sequoia << " dom=" << dom
                                  << " tier=" << tier << " lane=" << b << "\n";
                        ++failures;
                    }
                    for (int u = 0; u < ref_lcnt; ++u) {
                        if (got_lic[b * M + u] != ref_lic[u] || got_win[b * M + u] != ref_win[u]) {
                            std::cerr << "B=4 lic/win mismatch seq=" << sequoia << " tier=" << tier
                                      << " lane=" << b << " u=" << u << "\n";
                            ++failures;
                            break;
                        }
                    }
                    const std::size_t hid_src =
                        (static_cast<std::size_t>(b) * M + ref_leaf) * D;
                    std::vector<std::uint16_t> g_h(got_hid.begin() + b * D,
                                                   got_hid.begin() + (b + 1) * D);
                    std::vector<std::uint16_t> w_h(h_hidden.begin() + hid_src,
                                                   h_hidden.begin() + hid_src + D);
                    failures += verify_exact("B=4 hidden select", g_h, w_h);
                }
                const auto ref_tcnt = from_device<std::int32_t>(d_counts_solo.p, B * dom);
                failures += verify_exact("B=4 token_counts parity", got_tcnt, ref_tcnt);
            };

            for (bool sequoia : {false, true}) {
                for (int tier : {0, 1, 2, 3}) { run_mode(sequoia, tier); }
            }
        }
        ops::detail::speculative_round_set_tier_hint(prev_tier);
    }

    // 3. Multi-lane B=4, M=16 speculative_compact_tree_state (KV + GDN + DFlash + QSA + licensed)
    {
        constexpr int B         = 4;
        constexpr int M         = 16;
        constexpr int kKvLayers = 2, kKvHeads = 2, kHeadDim = 128, kPhysPages = 8;
        constexpr int kCodeB = kHeadDim / 2, kScaleB = kHeadDim / 16;
        const std::vector<std::int32_t> h_accepted{2, 3, 1, 0};
        const std::vector<std::int32_t> h_kv_row{3, 1, 0, 2};
        const std::vector<std::int32_t> h_dflash_lane{2, 0, 3, 1};
        const std::vector<std::int32_t> h_bt{4, 1, 7, 3, 0, 6, 2, 5}; // 4 rows x 2 pages
        std::vector<std::int32_t> h_base_pos(B * M, 0);
        const std::array<int, B> b_base{62, 60, 63, 10};
        for (int b = 0; b < B; ++b) {
            for (int i = 0; i < M; ++i) { h_base_pos[b * M + i] = b_base[b] + i; }
        }
        std::vector<std::int32_t> h_win(B * M, 0);
        const std::vector<std::vector<int>> win_paths{
            {0, 4, 9}, {0, 2, 8, 13}, {0, 6}, {0}};
        for (int b = 0; b < B; ++b) {
            for (std::size_t s = 0; s < win_paths[b].size(); ++s) {
                h_win[b * M + s] = win_paths[b][s];
            }
        }

        const std::size_t cells = static_cast<std::size_t>(kPhysPages) * kKvHeads * kPagedKVPageSize;
        std::array<std::vector<std::uint8_t>, kKvLayers> h_k, h_v, h_ks, h_vs;
        std::array<DeviceBuffer, kKvLayers> d_k, d_v, d_ks, d_vs;
        DeviceBuffer d_bt = to_device(h_bt);
        auto ci = [&](int p, int h, int s) -> std::size_t {
            return (static_cast<std::size_t>(p) * kKvHeads + h) * kPagedKVPageSize + s;
        };
        for (int l = 0; l < kKvLayers; ++l) {
            h_k[l].resize(cells * kCodeB); h_v[l].resize(cells * kCodeB);
            h_ks[l].resize(cells * kScaleB); h_vs[l].resize(cells * kScaleB);
            for (std::size_t i = 0; i < h_k[l].size(); ++i) {
                h_k[l][i] = static_cast<std::uint8_t>((l * 53 + i * 7) & 0xff);
                h_v[l][i] = static_cast<std::uint8_t>((l * 71 + i * 11) & 0xff);
            }
            for (std::size_t i = 0; i < h_ks[l].size(); ++i) {
                h_ks[l][i] = static_cast<std::uint8_t>((l * 19 + i * 5) & 0xff);
                h_vs[l][i] = static_cast<std::uint8_t>((l * 29 + i * 13) & 0xff);
            }
            d_k[l] = to_device(h_k[l]); d_v[l] = to_device(h_v[l]);
            d_ks[l] = to_device(h_ks[l]); d_vs[l] = to_device(h_vs[l]);
        }
        std::array<ops::SpeculativeTreeKvLayerCompaction, kKvLayers> kv_layers{};
        for (int l = 0; l < kKvLayers; ++l) {
            kv_layers[l] = {
                .k_pages = d_k[l].p, .v_pages = d_v[l].p,
                .k_scales = d_ks[l].p, .v_scales = d_vs[l].p,
                .block_tables = static_cast<const std::int32_t*>(d_bt.p),
                .table_stride = 2, .kv_heads = kKvHeads, .head_dim = kHeadDim,
                .code_bytes_per_cell = kCodeB, .scale_bytes_per_cell = kScaleB,
            };
        }

        constexpr int kGdnL = 2, kDstGdnW = 8;
        constexpr std::size_t kConvB = 64, kKeyB = 128, kValB = 128, kGateB = 32, kBetaB = 32;
        auto mk = [](std::size_t n, std::uint8_t s) {
            std::vector<std::uint8_t> v(n);
            for (std::size_t i = 0; i < n; ++i) { v[i] = static_cast<std::uint8_t>((i * 17 + s) & 0xff); }
            return v;
        };
        const auto h_sc = mk(kGdnL * B * M * kConvB, 1), h_sk = mk(kGdnL * B * M * kKeyB, 2),
                   h_sv = mk(kGdnL * B * M * kValB, 3),  h_sg = mk(kGdnL * B * M * kGateB, 4),
                   h_sb = mk(kGdnL * B * M * kBetaB, 5);
        DeviceBuffer d_sc = to_device(h_sc), d_dc(kGdnL * B * kDstGdnW * kConvB),
                     d_sk = to_device(h_sk), d_dk(kGdnL * B * kDstGdnW * kKeyB),
                     d_sv = to_device(h_sv), d_dv(kGdnL * B * kDstGdnW * kValB),
                     d_sg = to_device(h_sg), d_dg(kGdnL * B * kDstGdnW * kGateB),
                     d_sb = to_device(h_sb), d_db(kGdnL * B * kDstGdnW * kBetaB);
        ops::SpeculativeTreeGdnCompaction gdn_c{
            .src_conv = d_sc.p, .dst_conv = d_dc.p,
            .src_conv_layer_stride = static_cast<std::size_t>(B) * M * kConvB,
            .dst_conv_layer_stride = static_cast<std::size_t>(B) * kDstGdnW * kConvB,
            .conv_col_bytes = kConvB,
            .src_key = d_sk.p, .dst_key = d_dk.p,
            .src_key_layer_stride = static_cast<std::size_t>(B) * M * kKeyB,
            .dst_key_layer_stride = static_cast<std::size_t>(B) * kDstGdnW * kKeyB,
            .key_col_bytes = kKeyB,
            .src_value = d_sv.p, .dst_value = d_dv.p,
            .src_value_layer_stride = static_cast<std::size_t>(B) * M * kValB,
            .dst_value_layer_stride = static_cast<std::size_t>(B) * kDstGdnW * kValB,
            .value_col_bytes = kValB,
            .src_gate = d_sg.p, .dst_gate = d_dg.p,
            .src_gate_layer_stride = static_cast<std::size_t>(B) * M * kGateB,
            .dst_gate_layer_stride = static_cast<std::size_t>(B) * kDstGdnW * kGateB,
            .gate_col_bytes = kGateB,
            .src_beta = d_sb.p, .dst_beta = d_db.p,
            .src_beta_layer_stride = static_cast<std::size_t>(B) * M * kBetaB,
            .dst_beta_layer_stride = static_cast<std::size_t>(B) * kDstGdnW * kBetaB,
            .beta_col_bytes = kBetaB,
            .layers = kGdnL, .src_width = M, .dst_width = kDstGdnW,
        };

        constexpr int kFeatR = 128, kDfDstW = 16;
        std::vector<std::uint16_t> h_df_s(static_cast<std::size_t>(kFeatR) * B * M);
        for (std::size_t i = 0; i < h_df_s.size(); ++i) {
            h_df_s[i] = static_cast<std::uint16_t>(0x3800u + (i % 512));
        }
        DeviceBuffer d_df_s = to_device(h_df_s),
                     d_df_d = to_device(std::vector<std::uint16_t>(kFeatR * B * kDfDstW, 0xbeefu)),
                     d_df_lane = to_device(h_dflash_lane);
        ops::SpeculativeTreeDFlashFeatureCompaction df_c{
            .src_features = d_df_s.p, .dst_features = d_df_d.p,
            .feature_rows = kFeatR, .src_width = M, .dst_width = kDfDstW,
            .dst_lane = static_cast<const std::int32_t*>(d_df_lane.p),
        };

        constexpr int kQsaL = 2, kQsaD = 64;
        std::vector<std::uint16_t> h_qsa(static_cast<std::size_t>(B) * kQsaL * M * kQsaD);
        for (std::size_t i = 0; i < h_qsa.size(); ++i) {
            h_qsa[i] = static_cast<std::uint16_t>(0x4000u + (i % 701));
        }
        DeviceBuffer d_qsa = to_device(h_qsa);
        ops::SpeculativeTreeQsaRawKeysCompaction qsa_c{
            .raw_keys = d_qsa.p, .qsa_head_dim = kQsaD, .width = M, .num_layers = kQsaL,
        };

        std::vector<std::int32_t> h_slic(B * M);
        for (int i = 0; i < B * M; ++i) { h_slic[i] = 1000 + i; }
        DeviceBuffer d_slic = to_device(h_slic),
                     d_dlic = to_device(std::vector<std::int32_t>(B * 16, -99));
        DeviceBuffer d_win = to_device(h_win), d_acc = to_device(h_accepted),
                     d_bp = to_device(h_base_pos), d_kvr = to_device(h_kv_row);

        ops::speculative_compact_tree_state(
            static_cast<const std::int32_t*>(d_win.p),
            static_cast<const std::int32_t*>(d_acc.p),
            static_cast<const std::int32_t*>(d_bp.p),
            static_cast<const std::int32_t*>(d_kvr.p),
            kv_layers.data(), kKvLayers, &gdn_c, &df_c, &qsa_c,
            static_cast<const std::int32_t*>(d_slic.p),
            static_cast<std::int32_t*>(d_dlic.p), 16, nullptr, B, M);
        cuda_synchronize();

        for (int l = 0; l < kKvLayers; ++l) {
            auto wk = h_k[l], wv = h_v[l], wks = h_ks[l], wvs = h_vs[l];
            for (int b = 0; b < B; ++b) {
                const int r = h_kv_row[b];
                for (int s = 1; s <= h_accepted[b]; ++s) {
                    const int sp = b_base[b] + h_win[b * M + s];
                    const int dp = b_base[b] + s;
                    const int s_page = h_bt[r * 2 + sp / kPagedKVPageSize];
                    const int d_page = h_bt[r * 2 + dp / kPagedKVPageSize];
                    for (int h = 0; h < kKvHeads; ++h) {
                        const std::size_t sc = ci(s_page, h, sp % kPagedKVPageSize);
                        const std::size_t dc = ci(d_page, h, dp % kPagedKVPageSize);
                        std::copy_n(h_k[l].data() + sc * kCodeB, kCodeB, wk.data() + dc * kCodeB);
                        std::copy_n(h_v[l].data() + sc * kCodeB, kCodeB, wv.data() + dc * kCodeB);
                        std::copy_n(h_ks[l].data() + sc * kScaleB, kScaleB, wks.data() + dc * kScaleB);
                        std::copy_n(h_vs[l].data() + sc * kScaleB, kScaleB, wvs.data() + dc * kScaleB);
                    }
                }
            }
            failures += verify_exact("B=4 compact kv k", from_device<std::uint8_t>(d_k[l], wk.size()), wk);
            failures += verify_exact("B=4 compact kv v", from_device<std::uint8_t>(d_v[l], wv.size()), wv);
            failures += verify_exact("B=4 compact kv ks", from_device<std::uint8_t>(d_ks[l], wks.size()), wks);
            failures += verify_exact("B=4 compact kv vs", from_device<std::uint8_t>(d_vs[l], wvs.size()), wvs);
        }

        const auto got_df = from_device<std::uint16_t>(d_df_d, h_df_s.size());
        for (int b = 0; b < B; ++b) {
            const int dl = h_dflash_lane[b];
            for (int s = 0; s <= h_accepted[b]; ++s) {
                const std::size_t s_off = (static_cast<std::size_t>(b) * M + h_win[b * M + s]) * kFeatR;
                const std::size_t d_off = (static_cast<std::size_t>(dl) * kDfDstW + s) * kFeatR;
                failures += verify_exact(
                    "B=4 compact dflash",
                    std::vector<std::uint16_t>(got_df.begin() + d_off, got_df.begin() + d_off + kFeatR),
                    std::vector<std::uint16_t>(h_df_s.begin() + s_off, h_df_s.begin() + s_off + kFeatR));
            }
        }
        const auto got_qsa = from_device<std::uint16_t>(d_qsa, h_qsa.size());
        for (int b = 0; b < B; ++b) {
            for (int l = 0; l < kQsaL; ++l) {
                for (int s = 1; s <= h_accepted[b]; ++s) {
                    const std::size_t b_off = static_cast<std::size_t>(b) * kQsaL * M;
                    const std::size_t s_off = (b_off + static_cast<std::size_t>(l) * M + h_win[b * M + s]) * kQsaD;
                    const std::size_t d_off = (b_off + static_cast<std::size_t>(l) * M + s) * kQsaD;
                    failures += verify_exact(
                        "B=4 compact qsa",
                        std::vector<std::uint16_t>(got_qsa.begin() + d_off, got_qsa.begin() + d_off + kQsaD),
                        std::vector<std::uint16_t>(h_qsa.begin() + s_off, h_qsa.begin() + s_off + kQsaD));
                }
            }
        }
        const auto got_dlic = from_device<std::int32_t>(d_dlic, B * 16);
        for (int b = 0; b < B; ++b) {
            for (int i = 0; i < 16; ++i) {
                const std::int32_t want = (i <= h_accepted[b]) ? h_slic[b * M + i] : 0;
                if (got_dlic[b * 16 + i] != want) {
                    std::cerr << "B=4 compact lic mismatch b=" << b << " i=" << i << "\n";
                    ++failures;
                }
            }
        }
    }

    // 4. M=32 tree verify parity (B=2 coupled + Sequoia across deep path)
    {
        constexpr int B = 2, M = 32, QTopK = 8, dom = 257;
        const int prev_tier = ops::detail::speculative_round_get_tier_hint();
        std::vector<std::int8_t> pars(B * M, -1), deps(B * M, 0);
        std::vector<std::int32_t> tids(B * M, 0), tgts(B * M, 0);
        std::vector<std::int32_t> q_ids(B * M * QTopK, -1);
        std::vector<float> q_probs(B * M * QTopK, 0.0F);
        std::vector<std::uint16_t> logits(B * M * dom, f32_to_bf16(-8.0F));
        for (int b = 0; b < B; ++b) {
            tids[b * M] = 40 + b;
            for (int i = 1; i < M; ++i) {
                const int p = (i <= 20) ? (i - 1) : (i - 21) % 6;
                pars[b * M + i] = static_cast<std::int8_t>(p);
                deps[b * M + i] = static_cast<std::int8_t>(deps[b * M + p] + 1);
                tids[b * M + i] = (b * 29 + i * 7) % 240;
            }
            for (int u = 0; u < M; ++u) {
                const int tok = (u < 19) ? tids[b * M + u + 1] : 250;
                tgts[b * M + u] = tok;
                logits[(b * M + u) * dom + tok] = f32_to_bf16(12.0F);
                for (int j = 0; j < QTopK; ++j) {
                    q_ids[(b * M + u) * QTopK + j] = (tok + j) % 240;
                    q_probs[(b * M + u) * QTopK + j] = (j == 0) ? 0.86F : 0.02F;
                }
            }
        }
        DeviceBuffer d_tids = to_device(tids), d_pars = to_device(pars), d_deps = to_device(deps),
                     d_tgts = to_device(tgts), d_log = to_device(logits),
                     d_qi = to_device(q_ids), d_qp = to_device(q_probs),
                     d_cnt = to_device<std::int32_t>({M, M}),
                     d_ext = to_device<std::int32_t>({M - 1, M - 1});
        std::vector<ops::SamplingConfig> cfgs(B);
        cfgs[0].temperature = 0.0F;
        cfgs[1].temperature = 1.0F;
        cfgs[1].top_p       = 0.95F;
        cfgs[1].seed        = 888U;
        DeviceBuffer d_cfgs = to_device(cfgs);
        for (bool seq : {false, true}) {
            ops::detail::speculative_round_set_tier_hint(0);
            DeviceBuffer d_len = to_device<std::int32_t>({10, 20}),
                         d_anc = to_device<std::int32_t>({40, 41}),
                         d_lic(B * M * sizeof(std::int32_t)), d_lc(B * sizeof(std::int32_t)),
                         d_acc(B * sizeof(std::int32_t)), d_win(B * M * sizeof(std::int32_t)),
                         d_leaf(B * sizeof(std::int32_t));
            WorkspaceArena ws(std::max<std::size_t>(
                4096, ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(
                          dom, M - 1, M - 1, B, B, true)));
            ops::SpeculativeTreeSpec sp{};
            sp.tree_ids      = static_cast<const std::int32_t*>(d_tids.p);
            sp.tree_parents  = static_cast<const std::int8_t*>(d_pars.p);
            sp.tree_depths   = static_cast<const std::int8_t*>(d_deps.p);
            sp.tree_count    = static_cast<const std::int32_t*>(d_cnt.p);
            sp.max_nodes     = M;
            sp.winning_nodes = static_cast<std::int32_t*>(d_win.p);
            sp.winning_leaf  = static_cast<std::int32_t*>(d_leaf.p);
            if (seq) {
                sp.tree_q_ids   = static_cast<const std::int32_t*>(d_qi.p);
                sp.tree_q_probs = static_cast<const float*>(d_qp.p);
                sp.tree_q_top_k = QTopK;
            }
            Tensor tt(d_tgts.p, DType::I32, {M, B}), tl(d_log.p, DType::BF16, {dom, M, B}),
                te(d_ext.p, DType::I32, {B}), tln(d_len.p, DType::I32, {B}),
                ta(d_anc.p, DType::I32, {B}), tlc(d_lic.p, DType::I32, {M, B}),
                tlcn(d_lc.p, DType::I32, {B}), tac(d_acc.p, DType::I32, {B});
            ops::speculative_accept_tree_drafts(
                sp, tt, tl, te, tln, ta, tlc, tlcn, tac, dom,
                static_cast<const ops::SamplingConfig*>(d_cfgs.p), ws, nullptr);
            cuda_synchronize();
            const auto g_acc  = from_device<std::int32_t>(d_acc.p, B);
            const auto g_leaf = from_device<std::int32_t>(d_leaf.p, B);
            if (g_acc[0] != 19 || g_leaf[0] != 19 || g_acc[1] < 19) {
                std::cerr << "M=32 deep verify unexpected seq=" << seq << " acc=(" << g_acc[0]
                          << "," << g_acc[1] << ") leaf=(" << g_leaf[0] << "," << g_leaf[1] << ")\n";
                ++failures;
            }
        }
        ops::detail::speculative_round_set_tier_hint(prev_tier);
    }

    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "speculative_round: SKIP (CUDA unavailable)\n";
        return 77;
    }

    int failures = 0;
    // The accept pass samples K+1 columns for K drafts, one row per batch lane.
    //
    // These are written against kSamplerMaxColumns rather than restating its
    // value. The cap has moved twice -- 16, then 32, then tied to the ops batch
    // bound -- and the literal 16 that used to stand here went stale silently
    // both times, so this contract check failed on a cap it was not testing.
    // The header that defines it says "Never hardcode it again"; that applies
    // on this side of the contract too.
    constexpr int kCap    = ops::kSamplerMaxColumns;
    const auto accept     = [](std::int32_t lo, std::int32_t hi, std::int32_t batch) {
        return ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(257, lo, hi, 1,
                                                                             batch);
    };
    const auto expect = [&](bool ok, const char* what) {
        if (!ok) {
            std::cerr << "speculative accept workspace: " << what << "\n";
            ++failures;
        }
    };
    const std::size_t k15 = accept(15, 15, 1);
    expect(k15 != 0, "reported no capacity for a 15-draft round");
    expect(k15 == ops::sampling_workspace_capacity_bytes(257, 16, 16),
           "did not close over K+1 sampling columns");
    // A draft count at the cap needs cap+1 columns, which the sampler declines
    // outright -- so the accept pass reports no capacity rather than too little.
    expect(accept(kCap, kCap, 1) == 0, "sized a round whose K+1 exceeds the sampler column cap");
    // Above the cap the interval saturates instead of growing.
    expect(accept(1, kCap + 4, 1) == accept(1, kCap - 1, 1),
           "did not saturate a draft interval that runs past the column cap");
    expect(accept(15, 15, 2) == 2 * k15, "did not scale by the batch bound");
    try {
        (void)ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(257, -1, 15, 1, 1);
        std::cerr << "speculative accept workspace accepted an invalid draft interval\n";
        ++failures;
    } catch (const std::invalid_argument&) {}
    for (const int k : {1, 5, 15}) failures += prepare_verify_case(k);
    failures += phase_cut_case();
    failures += greedy_accept_case(0, 0);
    for (const int domain : {257, 32769}) {
        for (const int top_k : {1, 64, 0}) {
            std::vector<std::uint16_t> logits(domain, f32_to_bf16(-INFINITY));
            logits[5] = f32_to_bf16(0.0F);
            ops::SamplingConfig config{};
            config.temperature = 1;
            config.top_k = top_k;
            failures += execute_accept_case("zero drafts sampled",
                                            {5},
                                            logits,
                                            domain,
                                            {},
                                            123,
                                            domain,
                                            config,
                                            std::vector<std::int32_t>(domain, 0),
                                            {{5}, 1, 0, 124, 5});
        }
    }
    failures += greedy_accept_case(1, 0);
    failures += greedy_accept_case(5, 2);
    failures += greedy_accept_case(5, 5);
    failures += greedy_accept_case(15, 7, 257);
    failures += deterministic_sampling_case();
    failures += constrained_sampling_columns_case();
    failures += constrained_sampling_columns_case(32769);
    failures += batched_sampling_workspace_stride_case();
    failures += batched_sampling_workspace_stride_case(32769, 64, 1);
    failures += batched_sampling_workspace_stride_case(32769, 0, 64);
    failures += large_chunk_topk_pruning_cases();
    failures += wide_speculative_distribution_case();
    failures += select_hidden_case(5120, 6, 0);
    failures += select_hidden_case(5120, 6, 5);
    failures += select_hidden_case(2048, 16, 7);
    failures += remap_case(1);
    failures += remap_case(15);
    failures += remap_case(120);
    failures += tree_prepare_and_accept_cases();
    failures += gdn_tree_mid_chain_case();
    failures += gqa_tree_attention_case();
    failures += tree_compaction_case();
    failures += tree_sequoia_exactness_case();
    failures += tree_multi_lane_and_m32_case();

    if (failures != 0) {
        std::cerr << "speculative_round failures=" << failures << '\n';
        return 1;
    }
    std::cout << "speculative_round: PASS\n";
    return 0;
}
