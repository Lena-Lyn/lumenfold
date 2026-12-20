#include "api/targets/muse_glimmer/package.h"
#include "targets/muse_glimmer/impl/variant.h"
#include "artifact/linear_storage.h"
#include "family/impl/runtime/target_support.h"
#include "ops/linear/bf16/bf16_cublaslt.h"
#include "ops/linear/nvfp4/nvfp4_dispatch.h"

namespace sinfer::targets::muse_glimmer {
namespace {
Package::WeightsProfile inferred_profile(const family::TextGeometry& g) noexcept {
    for (const auto& [name, storage] : g.linear_storage) {
        (void)name;
        for (const QType fmt : storage.formats) {
            if (fmt == QType::NVFP4 || fmt == QType::NVFP4_A16) {
                return Package::WeightsProfile::Nvfp4Mixed;
            }
        }
    }
    return Package::WeightsProfile::GroupwiseInt;
}
} // namespace

family::TextGeometry Package::declared_geometry(const artifact::Reader& reader) {
    auto g = family::TextGeometry::resolved_gemma3(reader.geometry(), reader.layer_types());
    if (!reader.dflash_geometry().empty()) {
        g.dflash = family::DFlashGeometry::resolved(reader.dflash_geometry(), reader.dflash_target_layers(),
            g.hidden, g.layers, g.output_rows);
    }
    artifact::resolve_linear_storage(reader, g);
    return g;
}

ModelSamplingDefaults Package::sampling_defaults(std::string_view) {
    ModelSamplingDefaults out;
    out.thinking     = {.temperature = 1.0F, .top_k = 64, .top_p = 0.95F};
    out.non_thinking = out.thinking;
    return out;
}

Package::WeightsProfile Package::resolve_weights(const artifact::ArtifactIdentity& identity) {
    if (identity.architecture != target_key) {
        throw std::invalid_argument("unsupported Muse-Glimmer artifact architecture: " +
                                    identity.architecture);
    }
    if (identity.weights_id == "nvfp4-mixed") { return WeightsProfile::Nvfp4Mixed; }
    if (identity.weights_id == "groupwise-int") { return WeightsProfile::GroupwiseInt; }
    throw std::invalid_argument("unsupported Muse-Glimmer weights_id: " + identity.weights_id);
}

Package::LoadPlan Package::plan_load(artifact::Binder& binder, const EngineOptions& options,
                                     WeightsProfile weights_profile) {
    return gemma3_270m::Package::plan_load(binder, options, weights_profile);
}

Package::Frontend Package::make_frontend(const LoadedModel& model, const EngineOptions& options) {
    // Materialize fused qkvg W4A4 weight planes before KV capacity auto sizes the device pool
    // (registry.cpp reads free_after_adapter_banks immediately after make_frontend), so neither
    // startup nor elastic KV expansion can collide with lazy allocations.
    const auto& runtime = loaded_data(model).runtime;
    for (const auto& layer : runtime.full_layers) {
        if (layer.input_norm.data == nullptr) { continue; }
        const auto& p = layer.projection;
        if (p.query.qdata != nullptr && p.output_gate.qdata != nullptr &&
            p.key.qdata != nullptr && p.value.qdata != nullptr) {
            const Weight ws[4] = {p.query, p.output_gate, p.key, p.value};
            ops::detail::nvfp4_prewarm_fused_projections(ws, nullptr);
        }
    }
    if (runtime.dflash.has_value()) {
        for (const auto& layer : runtime.dflash->layers) {
            if (layer.query.qdata != nullptr && layer.key.qdata != nullptr &&
                layer.value.qdata != nullptr) {
                const Weight ws[3] = {layer.query, layer.key, layer.value};
                ops::detail::nvfp4_prewarm_fused_projections(ws, nullptr);
            }
            if (layer.context_key.qdata != nullptr && layer.context_value.qdata != nullptr) {
                const Weight ws[2] = {layer.context_key, layer.context_value};
                ops::detail::nvfp4_prewarm_fused_projections(ws, nullptr);
            }
        }
    }
    return gemma3_270m::Package::make_frontend(model, options);
}

Package::SequencePlanner
Package::make_sequence_planner(DeviceContext& device, const EngineOptions& options,
                               WeightsProfile profile, const family::TextGeometry& geometry,
                               const family::VisionGeometry& vision_geometry) {
    return family::make_sequence_planner<detail::Variant>(device, options, profile, geometry,
                                                          vision_geometry);
}

std::unique_ptr<Package::Program>
Package::create_program(const LoadedModel& model, SequencePlan&& plan, DeviceContext& device) {
    ops::detail::bf16_cublaslt_prewarm();
    const auto& runtime = loaded_data(model).runtime;
    return family::create_program<detail::Variant>(
        runtime, inferred_profile(runtime.geometry), std::move(plan), device);
}
} // namespace sinfer::targets::muse_glimmer
