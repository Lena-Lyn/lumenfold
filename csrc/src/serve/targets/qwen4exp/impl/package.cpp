#include "targets/registry.h"
#include <api/targets/qwen4exp/package.h>
#include "api/family/rope_scaling.h"
#include "family/impl/lora_bind.h"
#include "family/impl/moe/expert_cache.h"
#include <api/family/frontend_resources.h>
#include <api/family/prepared_prompt.h>

#include "artifact/binder.h"
#include "artifact/reader.h"
#include "ops/linear/bf16/bf16_cublaslt.h"
#include "ops/linear/fp8/w8_to_fp8_inplace.h"
#include "ops/linear/marlin/marlin_plane.h"
#include "ops/linear/w8/cert_w8_head.h"
#include "ops/linear/w8/w8_q4.h"
#include "ops/linear/w8a8/w4fp4_plane.h"
#include "ops/linear/w8a8/w8fp8_plane.h"
#include "targets/qwen4exp/impl/load/bindings.h"
#include "targets/qwen4exp/impl/variant.h"
#include "core/device.h"
#include "runtime/engine/kv_capacity.h"

#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace sinfer::targets::qwen4exp::detail {

SINFER_TARGET_LOAD_PIMPL();

} // namespace sinfer::targets::qwen4exp::detail

namespace sinfer::targets::qwen4exp {
namespace {

// generation_config.json of Qwen3.8-Flash-Next (thinking and non-thinking presets as the
// Qwen3.5/3.6 family publishes them).
constexpr ModelSamplingDefaults kQwen38FlashNextDefaults{
    .thinking     = {.temperature       = 1.0F,
                     .top_k             = 20,
                     .top_p             = 0.95F,
                     .min_p             = 0.0F,
                     .presence_penalty  = 0.0F,
                     .frequency_penalty = 0.0F},
    .non_thinking = {.temperature       = 0.7F,
                     .top_k             = 20,
                     .top_p             = 0.80F,
                     .min_p             = 0.0F,
                     .presence_penalty  = 0.0F,
                     .frequency_penalty = 0.0F},
};

} // namespace

ModelSamplingDefaults Package::sampling_defaults(std::string_view model) {
    if (model == model_id) { return kQwen38FlashNextDefaults; }
    throw std::runtime_error("model '" + std::string(model) +
                             "' has no sampling defaults in target package '" +
                             std::string(target_key) + "'");
}

std::uint32_t Package::maximum_context() noexcept { return detail::Variant::maximum_context; }

std::size_t Package::extra_derived_residency_bytes(const EngineOptions& options) {
    if (ops::detail::inplace_fp8_enabled()) { return 0; }
    std::size_t bytes = 0;
    if (options.speculative.backend == SpeculativeBackend::DFlash && ops::w8_q4_enabled()) {
        bytes += std::size_t{160} << 20;
    }
    if (ops::cert_w8_head_enabled()) {
        bytes += std::size_t{416} << 20;
    }
    return bytes;
}

std::size_t Package::projected_derived_residency_bytes(const artifact::Binder& binder,
                                                     const artifact::MaterializationPlan& plan) {
    if (ops::detail::inplace_fp8_enabled()) {
        bool saw_hidden = false;
        bool hidden_2048 = false;
        for (const artifact::DeviceMaterialization& object : plan.device_objects) {
            const auto& descriptor = binder.descriptor(object.object);
            const auto* tensor     = std::get_if<artifact::TensorDescriptor>(&descriptor);
            if (tensor == nullptr || tensor->shape.size() != 2) { continue; }
            if (tensor->name == "text/layers/0/attention/query_key_gate_value" ||
                tensor->name == "text/layers/0/gdn/query_key_value_z" ||
                tensor->name == "text/output_head") {
                saw_hidden  = true;
                hidden_2048 = tensor->shape[1] == 2048;
                break;
            }
        }
        if (!saw_hidden || hidden_2048) { return 0; }
    }
    if (!ops::detail::w8fp8_plane_enabled() && !ops::detail::marlin_plane_enabled()) { return 0; }
    const char* raw_a16 = std::getenv("LUMENFOLD_QWEN4_PREFILL_A16");
    if (raw_a16 != nullptr && raw_a16[0] != '\0' && std::strcmp(raw_a16, "0") != 0) { return 0; }
    const bool fp4_mode =
        ops::detail::w8fp8_plane_enabled() &&
        ops::detail::w8_prefill_quant_mode() == ops::detail::PrefillQuantMode::Fp4;
    std::uint64_t trunk_w8_bytes    = 0;
    std::uint64_t fp4_derived_bytes = 0;
    for (const artifact::DeviceMaterialization& object : plan.device_objects) {
        const auto& descriptor = binder.descriptor(object.object);
        const auto* tensor     = std::get_if<artifact::TensorDescriptor>(&descriptor);
        if (tensor == nullptr || tensor->format != artifact::NumericFormat::W8G32_F16S) { continue; }
        const std::string_view name = tensor->name;
        const bool is_layer_linear  = name.starts_with("text/layers/") || name.starts_with("mtp/");
        const bool is_dflash_ctx =
            name.starts_with("dflash/layers/") &&
            (name.ends_with("/context_key") || name.ends_with("/context_value"));
        if (!is_layer_linear && !is_dflash_ctx) { continue; }
        if (fp4_mode && tensor->shape.size() == 2 && tensor->shape[0] > 0 &&
            tensor->shape[1] > 0 && (tensor->shape[1] % 256U) == 0U &&
            tensor->shape[0] <=
                static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()) &&
            tensor->shape[1] <=
                static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
            const std::size_t footprint = ops::detail::w4fp4_plane_footprint_bytes(
                static_cast<std::int32_t>(tensor->shape[0]),
                static_cast<std::int32_t>(tensor->shape[1]));
            if (footprint > 0) {
                fp4_derived_bytes += footprint;
                continue;
            }
        }
        trunk_w8_bytes += object.bytes;
    }
    // Under PrefillQuantMode::Fp4, K%256==0 projections derive W4Fp4Plane (codes + sf +
    // sf_atom + row_scales + alignment padding); fallback/FP8 projections reserve ~1.1x
    // W8 bytes. DFlash W8_Q4 and CertW8 head are booked in extra_derived_residency_bytes.
    return static_cast<std::size_t>(fp4_derived_bytes + trunk_w8_bytes + trunk_w8_bytes / 10U);
}

Package::WeightsProfile Package::resolve_weights(const artifact::ArtifactIdentity& identity) {
    if (identity.architecture == target_key && identity.weights_id == "w8-hc-v1") {
        return WeightsProfile::W8HyperConnection;
    }
    if (identity.architecture == target_key && identity.weights_id == "routed-nvfp4-hc-v1") {
        return WeightsProfile::RoutedNvfp4HyperConnection;
    }
    throw std::runtime_error("artifact identity '" + identity.model_id + "/" + identity.weights_id +
                             "' is not supported by target '" + std::string(target_key) + "'");
}

Package::LoadPlan Package::plan_load(artifact::Binder& binder, const EngineOptions& options,
                                     WeightsProfile weights_profile) {
    binder.set_offload(options.resident_layer_limit(), options.host_moe_layers,
                       static_cast<std::uint32_t>(options.pipeline_stage_first),
                       options.offload_vision, options.offload_embeddings, options.offload_output_head);
    const family::StartupFeatures features = family::startup_features(options);
    if (features.mtp() && !binder.has("mtp/input_projection")) {
        throw std::runtime_error(
            "qwen3.8-flash-next: --spec mtp needs the NextN draft head, which this artifact does "
            "not carry; put the model's mtp-*.gguf beside the shards (or under MTP/) and convert "
            "again");
    }
    // A narrow bank is what this target's single-card rows live on: it halves the bytes every
    // miss moves over PCIe and through host DRAM against W8 planes, and that was 27.3 against
    // 20.2 tok/s (2026-09-04, GGUF-native artifact, GPU 0). Which planes is per object by
    // default, at the narrowest width that loses nothing: Q4G32AM where the file stores a half
    // 4-bit affine (this checkpoint's gate and up experts, Q4_K), Q5G32AM where it is 5-bit
    // affine (its Q5_1 down experts, 43 layers), W8 where it is wider (its Q8_0 down experts,
    // which are already exactly W8). A Q4 bank throughout would requantise the down halves to
    // four bits: `--host-expert-bank q4` asks for that, and `w8` for eight throughout.
    const family::BankPlanes planes =
        options.host_expert_bank == EngineOptions::HostExpertBank::Q4   ? family::BankPlanes::Q4
        : options.host_expert_bank == EngineOptions::HostExpertBank::W8 ? family::BankPlanes::W8
                                                                        : family::BankPlanes::Auto;
    auto plan = detail::bind_artifact(binder, features, options.pipeline_stage_first,
                                      options.pipeline_stage_last, planes, options.load_progress,
                                      options.ablation_file, options.ablation_scale,
                                      options.no_ablation);
    // --rope-scaling reaches every rotation of the model -- its layers, its draft head and its
    // QSA indexer's queries and block keys -- through the bound geometry (ModelConfig::rope_yarn),
    // as it reaches the planner through the registry's.
    family::apply_rope_scaling(plan.bindings.geometry, options);
    // What the runtime will derive from the resident weights once they are on the device: the
    // registry subtracts it from free memory before it resolves the KV capacity, so a pool that
    // sizes itself before that point has to leave it as well.
    // ...and the weights themselves, which at pool-sizing time are still in the artifact: the
    // pool is created before the engine measures free memory, and that measurement happens
    // before materialisation too.
    family::ExpertCache::configure_derived_reserve(
        Package::projected_derived_residency_bytes(binder, plan.materialization) +
        static_cast<std::size_t>(plan.materialization.device_capacity_bytes));
    // What the pool will insist on where experts are banked, for a stage planner deciding how
    // much to offload; zero otherwise, set on every plan.
    family::ExpertCache::configure_pool_floor(
        std::any_of(plan.bindings.host_bank.objects.begin(), plan.bindings.host_bank.objects.end(),
            [](const auto& object) { return object.name.ends_with("/routed_gate_up"); })
            ? family::ExpertCache::pool_floor_bytes(detail::moe_geometry(plan.bindings.geometry),
                                                    plan.bindings.geometry.layers + plan.bindings.geometry.mtp_layers,
                                                    options.expert_slots)
            : 0);
    // ...and what the load holds only while it runs, which is the pool's other neighbour.
    family::ExpertCache::configure_load_staging(
        targets::projected_load_staging_bytes(binder, plan.materialization));
    return LoadPlan(std::make_unique<LoadPlan::Impl>(weights_profile, std::move(plan)));
}

SINFER_TARGET_CONSTRUCT_LOADED_MODEL();

namespace {

void bind_lora(const detail::RuntimeModelView& runtime, const EngineOptions& options) {
    family::bind_lora_moe_hybrid(runtime, options, [&](std::size_t layer) {
        return runtime.geometry.layer_attends(static_cast<int>(layer));
    });
}

} // namespace

Package::Frontend Package::make_frontend(const LoadedModel& model, const EngineOptions& options) {
    if (model.impl_ == nullptr) { throw std::invalid_argument("loaded model is empty"); }
    bind_lora(model.impl_->data.runtime, options);
    return family::make_frontend(model.impl_->data.frontend,
                                  family::FrontendOptions{
                                      .vision_enabled = model.impl_->data.runtime.features.vision,
                                      .max_context    = options.max_context,
                                      .media_cache_bytes        = options.media_cache_bytes,
                                      .media_live_bytes         = options.media_live_bytes,
                                      .media_preprocess_threads = options.media_preprocess_threads,
                                      .chat_template_override = options.chat_template_override,
                                  });
}

Package::SequencePlanner Package::make_sequence_planner(DeviceContext& device,
                                                        const EngineOptions& options,
                                                        WeightsProfile weights_profile,
                                                        const family::TextGeometry& geometry,
                                                        const family::VisionGeometry& vision_geometry) {
    // The expert slot pool is device memory the KV planner must not count as free: create it
    // here, before the engine measures free memory for `--kv-capacity auto`. The planner is
    // built first because its capacity curve says the least the runtime must be left --
    // KV floor, round state, workspaces -- and a pool that sizes itself must leave that,
    // plus the automatic headroom, or the engine refuses to start once it asks for it.
    auto planner = family::make_sequence_planner<detail::Variant>(device, options, weights_profile,
                                                                 geometry, vision_geometry);
    if (options.offload_planning_only) { return planner; }
    // The runtime's floor and the load's staging are never resident together, so the
    // pool leaves room for the larger, on top of the weights.
    const std::size_t runtime_floor =
        family::ExpertCache::derived_reserve() +
        std::max(runtime::minimum_kv_reservation_bytes(options.kv_capacity, planner.capacity_curve()),
                 family::ExpertCache::load_staging());
    family::ExpertCache::configure(options, runtime_floor, geometry.experts);
    {
        int previous = 0;
        CUDA_CHECK(cudaGetDevice(&previous));
        CUDA_CHECK(cudaSetDevice(device.device));
        detail::Variant::prewarm_device_scratch(geometry);
        CUDA_CHECK(cudaSetDevice(previous));
    }
    return planner;
}

family::TextGeometry Package::declared_geometry(const artifact::Reader& reader) {
    return detail::resolved_geometry(reader);
}

std::unique_ptr<Package::Program>
Package::create_program(const LoadedModel& model, SequencePlan&& plan, DeviceContext& device) {
    if (model.impl_ == nullptr) { throw std::invalid_argument("loaded model is empty"); }
    // The program captures its decode graphs at construction; the cuBLASLt route must own its
    // handle and workspace before any capture (plans themselves are host-side).
    ops::detail::bf16_cublaslt_prewarm();
    if (ops::detail::w8_prefill_quant_mode() == ops::detail::PrefillQuantMode::Fp4 &&
        (!ops::detail::inplace_fp8_enabled() ||
         model.impl_->data.runtime.output_head.qtype == QType::W8G32_F16S)) {
        (void)ops::detail::w4fp4_alpha_one();
    }
    detail::Variant::prewarm_device_scratch(model.impl_->data.runtime.geometry);
    // Routed NVFP4 experts run on the vendored TRT-LLM runner, which picks its grouped GEMMs'
    // tactics per round width by measurement. That launches and synchronises, so it happens
    // before the program captures its graphs; every layer shares the geometry, so tuning against
    // one layer's weights tunes them all.
    const auto prepare = [&](const auto& layers) {
        for (const auto& layer : layers) {
            if (layer.post_mixer.op.routed_gate_up.qtype == QType::NVFP4) {
                ops::sparse_moe_prepare(layer.post_mixer.op, ops::kSparseMoeTrtllmPrepareWidth,
                                        device.stream);
                return true;
            }
        }
        return false;
    };
    if (!prepare(model.impl_->data.runtime.gdn_layers)) { prepare(model.impl_->data.runtime.full_layers); }
    if (model.impl_->data.runtime.output_head.qtype == QType::W8G32_F16S) {
        (void)ops::cert_w8_head_prepare(model.impl_->data.runtime.output_head, device.stream);
    }
    if (model.impl_->data.runtime.dflash.has_value() && ops::w8_q4_enabled()) {
        const auto maybe_q4_prepare = [&](const Weight& weight) {
            if (weight.qtype == QType::W8G32_F16S) {
                (void)ops::w8_q4_prepare(weight, device.stream);
            }
        };
        const auto& df = *model.impl_->data.runtime.dflash;
        maybe_q4_prepare(df.feature_projection);
        maybe_q4_prepare(df.selector_projection);
        for (const auto& layer : df.layers) {
            maybe_q4_prepare(layer.query_key_value);
            // context_key and context_value ARE invoked at T <= 64 during DFlash decode rounds
            // (append_context_impl), and share query_key_value's Q4 tiles zero-copy via RowSplit
            // offset lookup in w8_q4; prepare falls back cleanly only if unaligned or distinct.
            maybe_q4_prepare(layer.context_key);
            maybe_q4_prepare(layer.context_value);
            maybe_q4_prepare(layer.attention_output);
            maybe_q4_prepare(layer.gate_up);
            maybe_q4_prepare(layer.down);
            maybe_q4_prepare(layer.attention_conv_projection);
            maybe_q4_prepare(layer.mlp_conv_projection);
        }
    }
    detail::Variant::prepare_expert_split(model.impl_->data.runtime);
    return family::create_program<detail::Variant>(
        model.impl_->data.runtime, model.impl_->weights_profile, std::move(plan), device);
}

} // namespace sinfer::targets::qwen4exp
