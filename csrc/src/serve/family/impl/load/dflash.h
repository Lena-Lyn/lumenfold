#pragma once

#include "api/family/model_view.h"
#include "api/ops/dflash2.h"
#include "api/ops/linear.h"
#include "api/family/startup_features.h"
#include "api/family/text_geometry.h"
#include "artifact/typed_binding.h"
#include "ops/linear/marlin/marlin_nvfp4.h"
#include "ops/linear/nvfp4/nvfp4_config.h"

#include <cstdlib>
#include <optional>
#include <variant>
#include <string>
#include <string_view>
#include <vector>

namespace sinfer::family {

struct DFlashLayerPlan {
    artifact::ObjectHandle input_norm;
    std::optional<artifact::LinearBinding> query_key_value;
    std::optional<artifact::LinearBinding> query;
    std::optional<artifact::LinearBinding> key;
    std::optional<artifact::LinearBinding> value;
    artifact::ObjectHandle query_norm;
    artifact::ObjectHandle key_norm;
    artifact::LinearBinding attention_output;
    artifact::ObjectHandle post_attention_norm;
    std::optional<artifact::LinearBinding> gate_up;
    std::optional<artifact::LinearBinding> gate;
    std::optional<artifact::LinearBinding> up;
    artifact::LinearBinding down;
    artifact::ObjectHandle attention_conv_base;
    artifact::LinearBinding attention_conv_projection;
    artifact::ObjectHandle mlp_conv_base;
    artifact::LinearBinding mlp_conv_projection;
};

struct DFlashPlan {
    artifact::LinearBinding feature_projection;
    artifact::ObjectHandle context_norm;
    std::vector<DFlashLayerPlan> layers;
    artifact::ObjectHandle final_norm;
    artifact::LinearBinding selector_projection;
    artifact::ObjectHandle predecessor_codebook;
    artifact::ObjectHandle successor_codebook;
};

inline bool dflash_conv_nvfp4_enabled() noexcept {
    static const bool enabled = [] {
        const char* raw = std::getenv("LUMENFOLD_DFLASH_CONV_NVFP4");
        return raw != nullptr && raw[0] != '\0' && !(raw[0] == '0' && raw[1] == '\0');
    }();
    return enabled;
}

inline DFlashPlan bind_dflash(artifact::Binder& binder, const TextGeometry& g,
                              StartupFeatures features, bool host_codebooks = false) {
    using artifact::NumericFormat;
    DFlashPlan out;
    const bool has_dflash = g.dflash.layers > 0;
    if (has_dflash != binder.has("dflash/feature_projection")) {
        throw artifact::ArtifactError("DFlash metadata disagrees with stored objects");
    }
    if (!has_dflash && features.dflash()) {
        throw std::runtime_error("artifact has no DFlash drafter (converted without "
                                 "--dflash-model); run without --spec dflash");
    }
    const artifact::TensorPlacement dflash_placement =
        features.dflash() ? artifact::TensorPlacement::Device
                          : artifact::TensorPlacement::ValidateOnly;
    const artifact::TensorPlacement codebook_placement =
        features.dflash() ? (host_codebooks ? artifact::TensorPlacement::HostBank
                                            : artifact::TensorPlacement::Device)
                          : artifact::TensorPlacement::ValidateOnly;
    const auto bind_df_tensor = [&](std::string_view name, NumericFormat format,
                                    std::initializer_list<std::uint64_t> shape,
                                    artifact::TensorPlacement place) {
        return artifact::bind_tensor(binder, name, format, shape, place);
    };
    const auto bind_df_linear = [&](std::string_view name, std::int32_t rows, std::int32_t cols) {
        return artifact::bind_linear(binder, name, rows, cols, dflash_placement);
    };
    if (has_dflash) {
        const auto& d = g.dflash;
        out.layers.resize(d.layers);
        out.feature_projection =
            bind_df_linear("dflash/feature_projection", d.hidden, d.feature_rows);
        out.context_norm = bind_df_tensor("dflash/context_norm", NumericFormat::BF16,
                                          {static_cast<std::uint64_t>(g.hidden)}, dflash_placement);
        for (std::size_t layer = 0; layer < d.layers; ++layer) {
            DFlashLayerPlan& target  = out.layers[layer];
            const std::string prefix = "dflash/layers/" + std::to_string(layer) + "/";
            target.input_norm = bind_df_tensor(prefix + "input_norm", NumericFormat::BF16,
                                               {static_cast<std::uint64_t>(g.hidden)},
                                               dflash_placement);
            if (binder.has(prefix + "attention/query_key_value")) {
                target.query_key_value = bind_df_linear(
                    prefix + "attention/query_key_value", d.query_size() + 2 * d.kv_size(), d.hidden);
            } else {
                target.query = bind_df_linear(prefix + "attention/query", d.query_size(), d.hidden);
                target.key   = bind_df_linear(prefix + "attention/key", d.kv_size(), d.hidden);
                target.value = bind_df_linear(prefix + "attention/value", d.kv_size(), d.hidden);
            }
            target.query_norm = bind_df_tensor(prefix + "attention/query_norm", NumericFormat::BF16,
                                               {static_cast<std::uint64_t>(d.head_dim)},
                                               dflash_placement);
            target.key_norm   = bind_df_tensor(prefix + "attention/key_norm", NumericFormat::BF16,
                                               {static_cast<std::uint64_t>(d.head_dim)},
                                               dflash_placement);
            target.attention_output =
                bind_df_linear(prefix + "attention/output", d.hidden, d.query_size());
            target.post_attention_norm = bind_df_tensor(
                prefix + "post_attention_norm", NumericFormat::BF16,
                {static_cast<std::uint64_t>(g.hidden)}, dflash_placement);
            if (binder.has(prefix + "mlp/gate_up")) {
                target.gate_up =
                    bind_df_linear(prefix + "mlp/gate_up", 2 * d.intermediate, d.hidden);
            } else {
                target.gate = bind_df_linear(prefix + "mlp/gate", d.intermediate, d.hidden);
                target.up   = bind_df_linear(prefix + "mlp/up", d.intermediate, d.hidden);
            }
            target.down = bind_df_linear(prefix + "mlp/down", d.hidden, d.intermediate);
            if (d.has_conv()) {
                const auto taps = static_cast<std::uint64_t>(d.conv_kernel);
                const auto conv_placement = [&](std::string_view name) {
                    if (dflash_conv_nvfp4_enabled() && features.dflash() &&
                        ops::detail::dflash_conv_nvfp4_supported() &&
                        d.hidden == g.hidden && (d.conv_rows() % 128) == 0 &&
                        (d.hidden % 256) == 0 && ops::detail::nvfp4_generic_sliced_k(d.hidden) &&
                        ops::detail::is_nvfp4_generic_problem(d.conv_rows(), d.hidden)) {
                        const auto* desc = binder.reader().find(name);
                        if (desc != nullptr) {
                            if (const auto* td = std::get_if<artifact::TensorDescriptor>(desc);
                                td != nullptr && td->format == NumericFormat::BF16) {
                                return artifact::TensorPlacement::HostBank;
                            }
                        }
                    }
                    return dflash_placement;
                };
                target.attention_conv_base = bind_df_tensor(
                    prefix + "attention_conv/base_kernel", NumericFormat::BF16,
                    {2, taps, static_cast<std::uint64_t>(g.hidden)}, dflash_placement);
                const std::string attn_conv_name = prefix + "attention_conv/kernel_projection";
                target.attention_conv_projection = artifact::bind_linear(
                    binder, attn_conv_name, d.conv_rows(), g.hidden,
                    conv_placement(attn_conv_name));
                target.mlp_conv_base = bind_df_tensor(
                    prefix + "mlp_conv/base_kernel", NumericFormat::BF16,
                    {2, taps, static_cast<std::uint64_t>(g.hidden)}, dflash_placement);
                const std::string mlp_conv_name = prefix + "mlp_conv/kernel_projection";
                target.mlp_conv_projection = artifact::bind_linear(
                    binder, mlp_conv_name, d.conv_rows(), g.hidden,
                    conv_placement(mlp_conv_name));
            }
        }
        out.final_norm = bind_df_tensor("dflash/final_norm", NumericFormat::BF16,
                                        {static_cast<std::uint64_t>(d.hidden)}, dflash_placement);
        if (d.has_selector()) {
            const auto rank  = static_cast<std::uint64_t>(d.selector_rank);
            const auto vocab = static_cast<std::uint64_t>(g.output_rows);
            out.selector_projection =
                bind_df_linear("dflash/selector/hidden_projection", d.selector_rank, g.hidden);
            out.predecessor_codebook = bind_df_tensor("dflash/selector/predecessor_codebook",
                                                      NumericFormat::BF16, {vocab, rank},
                                                      codebook_placement);
            out.successor_codebook   = bind_df_tensor("dflash/selector/successor_codebook",
                                                      NumericFormat::BF16, {vocab, rank},
                                                      codebook_placement);
        }
    }

    return out;
}

inline void adopt_dflash_nvfp4(DFlashWeights& target, cudaStream_t stream = nullptr) {
    const auto adopt = [&](Weight& w) {
        if (w.qtype == QType::NVFP4_A16 && w.layout == QuantLayout::BlockScaleK16M128x4) {
            ops::detail::nvfp4_marlin_adopt(w, 1, nullptr, 1, stream);
        }
    };
    adopt(target.feature_projection);
    adopt(target.selector_projection);
    for (auto& layer : target.layers) {
        if (layer.query_key_value.qdata != nullptr) {
            adopt(layer.query_key_value);
        } else {
            adopt(layer.query);
            adopt(layer.key);
            adopt(layer.value);
            layer.context_key   = layer.key;
            layer.context_value = layer.value;
        }
        adopt(layer.attention_output);
        if (layer.gate_up.qdata != nullptr) {
            adopt(layer.gate_up);
        } else {
            adopt(layer.gate);
            adopt(layer.up);
        }
        adopt(layer.down);
        adopt(layer.attention_conv_projection);
        adopt(layer.mlp_conv_projection);
    }
}

inline DFlashWeights materialize_dflash(const DFlashPlan& plan,
                                        const artifact::MaterializedArtifact& backing,
                                        const TextGeometry& g) {
    using artifact::NumericFormat;
    const auto& d = g.dflash;
    DFlashWeights target;
    target.layers.resize(d.layers);
    target.feature_projection =
        artifact::materialized_linear(backing, plan.feature_projection, d.hidden, d.feature_rows);
    target.context_norm =
        artifact::materialized_tensor(backing, plan.context_norm, NumericFormat::BF16, {g.hidden});
    for (std::size_t layer = 0; layer < d.layers; ++layer) {
        const DFlashLayerPlan& source = plan.layers[layer];
        DFlashLayerWeights& weights   = target.layers[layer];
        weights.input_norm            = artifact::materialized_tensor(backing, source.input_norm,
                                                                      NumericFormat::BF16, {g.hidden});
        if (source.query_key_value.has_value()) {
            weights.query_key_value = artifact::materialized_linear(
                backing, *source.query_key_value, d.query_size() + 2 * d.kv_size(), d.hidden);
            weights.context_key =
                ops::weight_rows(weights.query_key_value, d.query_size(), d.kv_size());
            weights.context_value =
                ops::weight_rows(weights.query_key_value, d.query_size() + d.kv_size(), d.kv_size());
        } else {
            weights.query = artifact::materialized_linear(backing, *source.query, d.query_size(), d.hidden);
            weights.key   = artifact::materialized_linear(backing, *source.key, d.kv_size(), d.hidden);
            weights.value = artifact::materialized_linear(backing, *source.value, d.kv_size(), d.hidden);
            weights.context_key   = weights.key;
            weights.context_value = weights.value;
        }
        weights.query_norm       = artifact::materialized_tensor(backing, source.query_norm,
                                                                 NumericFormat::BF16, {d.head_dim});
        weights.key_norm         = artifact::materialized_tensor(backing, source.key_norm,
                                                                 NumericFormat::BF16, {d.head_dim});
        weights.attention_output = artifact::materialized_linear(
            backing, source.attention_output, d.hidden, d.query_size());
        weights.post_attention_norm = artifact::materialized_tensor(
            backing, source.post_attention_norm, NumericFormat::BF16, {g.hidden});
        if (source.gate_up.has_value()) {
            weights.gate_up = artifact::materialized_linear(
                backing, *source.gate_up, 2 * d.intermediate, d.hidden);
        } else {
            weights.gate = artifact::materialized_linear(backing, *source.gate, d.intermediate, d.hidden);
            weights.up   = artifact::materialized_linear(backing, *source.up, d.intermediate, d.hidden);
        }
        weights.down = artifact::materialized_linear(backing, source.down, d.hidden, d.intermediate);
        if (d.has_conv()) {
            weights.attention_conv_base = artifact::materialized_tensor(
                backing, source.attention_conv_base, NumericFormat::BF16,
                {g.hidden, d.conv_kernel, 2});
            weights.attention_conv_projection = artifact::materialized_linear(
                backing, source.attention_conv_projection, d.conv_rows(), d.hidden);
            weights.mlp_conv_base = artifact::materialized_tensor(
                backing, source.mlp_conv_base, NumericFormat::BF16, {g.hidden, d.conv_kernel, 2});
            weights.mlp_conv_projection = artifact::materialized_linear(
                backing, source.mlp_conv_projection, d.conv_rows(), d.hidden);
            if (dflash_conv_nvfp4_enabled()) {
                std::shared_ptr<void> attn_owner;
                if (ops::detail::dflash_quantize_bf16_to_nvfp4_a16(
                        weights.attention_conv_projection, attn_owner) &&
                    attn_owner) {
                    target.owned_device_buffers.push_back(std::move(attn_owner));
                }
                std::shared_ptr<void> mlp_owner;
                if (ops::detail::dflash_quantize_bf16_to_nvfp4_a16(
                        weights.mlp_conv_projection, mlp_owner) &&
                    mlp_owner) {
                    target.owned_device_buffers.push_back(std::move(mlp_owner));
                }
            }
        }
    }
    target.final_norm =
        artifact::materialized_tensor(backing, plan.final_norm, NumericFormat::BF16, {g.hidden});
    if (d.has_selector()) {
        target.selector_projection = artifact::materialized_linear(
            backing, plan.selector_projection, d.selector_rank, d.hidden);
        target.predecessor_codebook = artifact::materialized_tensor(
            backing, plan.predecessor_codebook, NumericFormat::BF16,
            {d.selector_rank, g.output_rows});
        target.successor_codebook = artifact::materialized_tensor(
            backing, plan.successor_codebook, NumericFormat::BF16,
            {d.selector_rank, g.output_rows});
    }
    adopt_dflash_nvfp4(target, nullptr);
    return target;
}

} // namespace sinfer::family
