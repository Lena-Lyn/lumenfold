#include "targets/muse_glimmer/impl/variant.h"
#include "api/ops/directional_ablate.h"
#include "api/ops/embedding.h"
#include "api/ops/linear.h"
#include "api/ops/qk_norm_rope.h"
#include "api/ops/rmsnorm.h"
#include "api/ops/silu_mul.h"
#include "ops/linear/nvfp4/nvfp4_window_gemm.h"
#include "ops/linear/nvfp4/nvfp4_dispatch.h"
#include "core/layout.h"
#include "family/impl/dflash_profiles.h"
#include "family/impl/lora_hook.h"
#include "family/impl/storage_workspace.h"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>

#define SINFER_FAMILY_VARIANT    ::sinfer::targets::muse_glimmer::detail::Variant
#define SINFER_FAMILY_RUNTIME_NS muse_glimmer_runtime
#include "family/impl/runtime/instantiate.h"

namespace sinfer::targets::muse_glimmer::detail {
using gemma3_270m::detail::WeightsProfile;
namespace {

constexpr ops::LinearPolicy linear_policy_for(QType qtype) noexcept {
    return qtype == QType::NVFP4 ? ops::LinearPolicy::AllowA4 : ops::LinearPolicy::A16Only;
}

bool aligned16(const void* ptr) noexcept {
    return (reinterpret_cast<std::uintptr_t>(ptr) & 15U) == 0U;
}

bool mg_window_swiglu_t32_enabled() noexcept {
    static const bool enabled = [] {
        const char* raw = std::getenv("LUMENFOLD_MG_WINDOW_SWIGLU_T32");
        return !(raw != nullptr && raw[0] == '0' && raw[1] == '\0');
    }();
    return enabled;
}

QType profile_qtype(WeightsProfile weights_profile) {
    switch (weights_profile) {
    case WeightsProfile::GroupwiseInt: return QType::W8G32_F16S;
    case WeightsProfile::Nvfp4Mixed:   return QType::NVFP4_A16;
    }
    throw std::invalid_argument("muse_glimmer: invalid weights profile");
}

void account_linear(WorkspaceLayoutBuilder& layout, QType qtype, std::int32_t output_rows,
                    std::int32_t input_rows, std::int32_t first, std::int32_t last) {
    auto scope = layout.scope();
    (void)layout.alloc_bytes(ops::linear_workspace_capacity_bytes(
        qtype, output_rows, input_rows, linear_policy_for(qtype), first, last));
}

std::size_t attn_proj_ws(const family::TextGeometry& g, QType qtype, std::int32_t first, std::int32_t last) {
    WorkspaceLayoutBuilder layout;
    account_linear(layout, qtype, g.query_size(), g.hidden, first, last);
    account_linear(layout, qtype, g.query_size(), g.hidden, first, last);
    account_linear(layout, qtype, g.kv_size(), g.hidden, first, last);
    account_linear(layout, qtype, g.kv_size(), g.hidden, first, last);
    return layout.peak_bytes(1);
}

std::size_t attn_out_ws(const family::TextGeometry& g, QType qtype, std::int32_t first, std::int32_t last) {
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc(DType::BF16, {g.hidden, last});
    account_linear(layout, qtype, g.hidden, g.query_size(), first, last);
    return layout.peak_bytes(1);
}

std::size_t mlp_ws(const family::TextGeometry& g, QType qtype, std::int32_t first, std::int32_t last) {
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc(DType::BF16, {g.intermediate, last});
    (void)layout.alloc(DType::BF16, {g.intermediate, last});
    (void)layout.alloc(DType::BF16, {g.intermediate, last});
    (void)layout.alloc(DType::BF16, {g.hidden, last});
    account_linear(layout, qtype, g.intermediate, g.hidden, first, last);
    account_linear(layout, qtype, g.intermediate, g.hidden, first, last);
    account_linear(layout, qtype, g.hidden, g.intermediate, first, last);
    return layout.peak_bytes(1);
}

} // namespace

std::vector<Variant::GraphExecutionProfile> Variant::dflash_graph_profiles(std::uint32_t capacity,
    std::uint32_t window, std::uint32_t batch) { return family::dflash_graph_profiles(capacity, window, batch); }

void Variant::embed_residual(const ModelView& model, const Tensor& ids, Tensor& residual,
                             WorkspaceArena& work, cudaStream_t stream) {
    auto scope = work.scope();
    Tensor raw = work.alloc(DType::BF16, {model.geometry.hidden, static_cast<int>(ids.numel())});
    ops::embedding(ids, model.token_embedding, raw, stream);
    ops::rmsnorm_unweighted(raw, model.geometry.rms_epsilon, residual, stream);
}

void Variant::attention_projection(const Tensor& hidden,
                                   const FullAttentionProjectionWeights& weights, Tensor& query,
                                   Tensor& gate, Tensor& key, Tensor& value,
                                   family::TextPhase phase, WorkspaceArena& work,
                                   cudaStream_t stream) {
    (void)phase;
    ops::linear_projections(hidden, {{weights.query, query, linear_policy_for(weights.query.qtype)},
                                     {weights.output_gate, gate, linear_policy_for(weights.output_gate.qtype)},
                                     {weights.key, key, linear_policy_for(weights.key.qtype)},
                                     {weights.value, value, linear_policy_for(weights.value.qtype)}},
                            &work, stream);
    family::apply_lora(weights.query, 0, hidden, query, stream);
    family::apply_lora(weights.key, 1, hidden, key, stream);
    family::apply_lora(weights.value, 2, hidden, value, stream);
    family::apply_lora(weights.output_gate, 7, hidden, gate, stream);
}

bool Variant::attention_projection_fused_qk_norm_rope(
    const Tensor& hidden, const FullAttentionProjectionWeights& weights, const Tensor* q_norm,
    const Tensor* k_norm, const Tensor* rope_positions, std::int32_t rotary_dim,
    std::int32_t active_pairs, float theta, const std::array<int, 3>& sections,
    const ops::RopeYarn* yarn, float rms_eps, bool owns_kv, Tensor& query_out, Tensor& gate_out,
    Tensor& key_out, Tensor& value_out, cudaStream_t stream) {
    if (!ops::fused_qkvg_rope_enabled()) { return false; }
    if (family::lora_bound(weights.query, 0) || family::lora_bound(weights.key, 1) ||
        family::lora_bound(weights.value, 2) || family::lora_bound(weights.output_gate, 7)) {
        return false;
    }
    if (hidden.dtype != DType::BF16 || q_norm == nullptr || (owns_kv && k_norm == nullptr)) {
        return false;
    }
    const std::int32_t tokens   = hidden.ne[1];
    const std::int32_t head_dim = query_out.ne[0];
    if (tokens < 2 || head_dim < 64 || head_dim > 256 || (head_dim % 64) != 0) { return false; }
    if (query_out.ne[2] != tokens || (owns_kv && key_out.ne[2] != tokens)) { return false; }
    if (rotary_dim > 0) {
        if (rope_positions == nullptr || !(theta > 0.0F)) { return false; }
        const int quarter = rotary_dim / 4;
        if ((rotary_dim % 4) != 0 || rotary_dim > head_dim ||
            !(quarter % 32 == 0 || (quarter < 32 && (quarter & (quarter - 1)) == 0))) {
            return false;
        }
    }

    // Look up the prewarmed row-concatenated [Q, Gate, K, V] weight (matching package.cpp order).
    const Weight ws[4] = {weights.query, weights.output_gate, weights.key, weights.value};
    const Weight* fused = ops::detail::nvfp4_fused_projection_weight(ws, stream);
    if (fused == nullptr || !ops::detail::nvfp4_window_fused_split_admits(*fused, tokens)) {
        return false;
    }

    // Stage 1: TMA Split-K GEMM emitting FP32 partials [ks, T, fused->n] (no reduce_ks launch).
    const ops::detail::Nvfp4WindowPartials parts =
        ops::detail::launch_nvfp4_window_fused_split_partials(hidden, *fused, stream);
    if (parts.data == nullptr ||
        (parts.ks != 2 && parts.ks != 3 && parts.ks != 4 && parts.ks != 6)) {
        return false;
    }

    // Stage 2: Single fused kernel reducing partials + Q/K RMSNorm (+ RoPE if rotary_dim > 0)
    // and splitting Gate & V directly to BF16 outputs (offsets match [Q, Gate, K, V] order).
    const std::int32_t q_offset    = 0;
    const std::int32_t gate_offset = weights.query.n;
    const std::int32_t k_offset    = gate_offset + weights.output_gate.n;
    const std::int32_t v_offset    = k_offset + weights.key.n;

    ops::QkNormRopeFromPartials args;
    args.partials     = parts.data;
    args.alpha        = parts.alpha;
    args.ks           = parts.ks;
    args.total_rows   = fused->n;
    args.q_offset     = q_offset;
    args.gate_offset  = gate_offset;
    args.k_offset     = k_offset;
    args.v_offset     = v_offset;
    args.q_norm       = q_norm;
    args.q_out        = &query_out;
    if (owns_kv) {
        args.k_norm  = k_norm;
        args.k_out   = &key_out;
        args.k_heads = key_out.ne[1];
        args.v_out   = &value_out;
    }
    args.gate_out     = &gate_out;
    args.eps          = rms_eps;
    args.unit_offset  = norm_unit_offset;
    args.positions    = rotary_dim > 0 ? rope_positions : nullptr;
    args.rotary_dim   = rotary_dim;
    args.active_pairs = active_pairs;
    args.theta        = theta;
    args.sections     = sections;
    args.yarn         = yarn;
    return ops::qk_norm_rope_from_partials(args, stream);
}

void Variant::attention_output_projection(const Tensor& attention, const Weight& weight,
                                          const FullAttentionProjectionWeights& weights,
                                          Tensor& residual, family::TextPhase phase,
                                          WorkspaceArena& work, cudaStream_t stream) {
    attention_output_projection_fused(attention, nullptr, weight, weights, residual, nullptr,
                                      nullptr, phase, work, stream);
}

void Variant::attention_output_projection_fused(const Tensor& attention, const Tensor* gate,
                                                const Weight& weight,
                                                const FullAttentionProjectionWeights& weights,
                                                Tensor& residual, const Tensor* next_norm,
                                                Tensor* next_hidden, family::TextPhase,
                                                WorkspaceArena& work, cudaStream_t stream) {
    auto scope        = work.scope();
    (void)gate;
    const Tensor* vec = weights.ablation_vector.data != nullptr ? &weights.ablation_vector : nullptr;
    const bool fuse_partials =
        !family::lora_bound(weight, 3) &&
        attention.dtype == DType::BF16 && residual.dtype == DType::BF16 &&
        (next_hidden == nullptr || next_hidden->dtype == DType::BF16) &&
        residual.ne[0] == weight.n && residual.ne[0] <= 8192 &&
        aligned16(residual.data) && aligned16(weights.post_attention_norm.data) &&
        (vec == nullptr || aligned16(vec->data)) &&
        (next_norm == nullptr || aligned16(next_norm->data)) &&
        (next_hidden == nullptr || aligned16(next_hidden->data)) &&
        ops::detail::nvfp4_window_gemm_partials_admits(weight, attention.ne[1]);
    if (fuse_partials) {
        const auto parts =
            ops::detail::launch_nvfp4_window_gemm_partials(attention, weight, stream);
        if (next_norm != nullptr && next_hidden != nullptr) {
            const float next_eps =
                weights.next_rms_epsilon > 0.0F ? weights.next_rms_epsilon : weights.rms_epsilon;
            ops::directional_ablate_reduce_ks_rmsnorm_add_and_norm(
                parts.data, parts.ks, parts.alpha, weights.post_attention_norm, vec,
                weights.ablation_strength, weights.rms_epsilon, false, residual, *next_norm,
                *next_hidden, stream, next_eps);
        } else {
            ops::directional_ablate_reduce_ks_rmsnorm_add(
                parts.data, parts.ks, parts.alpha, weights.post_attention_norm, vec,
                weights.ablation_strength, weights.rms_epsilon, false, residual, stream);
        }
        return;
    }
    Tensor projected = work.alloc(DType::BF16, {residual.ne[0], attention.ne[1]});
    ops::linear(attention, weight, projected, linear_policy_for(weight.qtype), work, stream);
    family::apply_lora(weight, 3, attention, projected, stream);
    if (next_norm != nullptr && next_hidden != nullptr) {
        const float next_eps =
            weights.next_rms_epsilon > 0.0F ? weights.next_rms_epsilon : weights.rms_epsilon;
        ops::directional_ablate_rmsnorm_add_and_norm(
            projected, weights.post_attention_norm, vec, weights.ablation_strength,
            weights.rms_epsilon, false, residual, *next_norm, *next_hidden, stream, next_eps);
    } else {
        ops::directional_ablate_rmsnorm_add(projected, weights.post_attention_norm, vec,
                                            weights.ablation_strength, weights.rms_epsilon, false,
                                            residual, stream);
    }
}

void Variant::post_mixer(const Tensor& hidden, const PostMixerWeights& weights, Tensor& residual,
                         family::TextPhase phase, WorkspaceArena& work, cudaStream_t stream) {
    post_mixer_and_norm(hidden, weights, residual, nullptr, nullptr, phase, work, stream);
}

void Variant::post_mixer_and_norm(const Tensor& hidden, const PostMixerWeights& weights,
                                  Tensor& residual, const Tensor* next_norm, Tensor* next_hidden,
                                  family::TextPhase, WorkspaceArena& work, cudaStream_t stream) {
    if (weights.fused_gate_up.qdata != nullptr) {
        throw std::invalid_argument("muse_glimmer: unexpected fused mlp/gate_up weight; gate and up must stay unfused");
    }
    auto scope        = work.scope();
    const Tensor* vec = weights.ablation_vector.data != nullptr ? &weights.ablation_vector : nullptr;
    const bool use_window_swiglu =
        !family::lora_bound(weights.gate, 5) && !family::lora_bound(weights.up, 6) &&
        ops::detail::nvfp4_window_swiglu_admits(weights.gate, weights.up, hidden.ne[1]) &&
        (mg_window_swiglu_t32_enabled() ||
         !ops::detail::nvfp4_swiglu_down_admits(weights.down, hidden.ne[1]));
    if (use_window_swiglu) {
        Tensor activation = work.alloc(DType::BF16, {weights.gate.n, hidden.ne[1]});
        ops::detail::launch_nvfp4_window_swiglu(hidden, weights.gate, weights.up, activation,
                                                stream);
        const bool fuse_down_partials =
            !family::lora_bound(weights.down, 4) &&
            residual.dtype == DType::BF16 &&
            (next_hidden == nullptr || next_hidden->dtype == DType::BF16) &&
            residual.ne[0] == weights.down.n && residual.ne[0] <= 8192 &&
            aligned16(residual.data) && aligned16(weights.post_feedforward_norm.data) &&
            (vec == nullptr || aligned16(vec->data)) &&
            (next_norm == nullptr || aligned16(next_norm->data)) &&
            (next_hidden == nullptr || aligned16(next_hidden->data)) &&
            ops::detail::nvfp4_window_gemm_partials_admits(weights.down, hidden.ne[1]);
        if (fuse_down_partials) {
            const auto parts =
                ops::detail::launch_nvfp4_window_gemm_partials(activation, weights.down, stream);
            if (next_norm != nullptr && next_hidden != nullptr) {
                const float next_eps =
                    weights.next_rms_epsilon > 0.0F ? weights.next_rms_epsilon : weights.rms_epsilon;
                ops::directional_ablate_reduce_ks_rmsnorm_add_and_norm(
                    parts.data, parts.ks, parts.alpha, weights.post_feedforward_norm, vec,
                    weights.ablation_strength, weights.rms_epsilon, false, residual, *next_norm,
                    *next_hidden, stream, next_eps);
            } else {
                ops::directional_ablate_reduce_ks_rmsnorm_add(
                    parts.data, parts.ks, parts.alpha, weights.post_feedforward_norm, vec,
                    weights.ablation_strength, weights.rms_epsilon, false, residual, stream);
            }
            return;
        }
        Tensor projected = work.alloc(DType::BF16, {residual.ne[0], hidden.ne[1]});
        ops::linear(activation, weights.down, projected, linear_policy_for(weights.down.qtype),
                    work, stream);
        family::apply_lora(weights.down, 4, activation, projected, stream);
        if (next_norm != nullptr && next_hidden != nullptr) {
            const float next_eps =
                weights.next_rms_epsilon > 0.0F ? weights.next_rms_epsilon : weights.rms_epsilon;
            ops::directional_ablate_rmsnorm_add_and_norm(
                projected, weights.post_feedforward_norm, vec, weights.ablation_strength,
                weights.rms_epsilon, false, residual, *next_norm, *next_hidden, stream, next_eps);
        } else {
            ops::directional_ablate_rmsnorm_add(projected, weights.post_feedforward_norm, vec,
                                                weights.ablation_strength, weights.rms_epsilon,
                                                false, residual, stream);
        }
        return;
    }
    Tensor projected = work.alloc(DType::BF16, {residual.ne[0], hidden.ne[1]});
    {
        Tensor gate       = work.alloc(DType::BF16, {weights.gate.n, hidden.ne[1]});
        Tensor up         = work.alloc(DType::BF16, {weights.up.n, hidden.ne[1]});
        Tensor activation = work.alloc(DType::BF16, {weights.gate.n, hidden.ne[1]});
        ops::linear_projections(hidden, {{weights.gate, gate, linear_policy_for(weights.gate.qtype)},
                                         {weights.up, up, linear_policy_for(weights.up.qtype)}},
                                &work, stream);
        family::apply_lora(weights.gate, 5, hidden, gate, stream);
        family::apply_lora(weights.up, 6, hidden, up, stream);
        if (!family::lora_bound(weights.down, family::kDownPort) &&
            ops::detail::nvfp4_swiglu_down_admits(weights.down, hidden.ne[1])) {
            ops::detail::nvfp4_swiglu_down(gate, up, weights.down, projected, &work, stream);
        } else {
            ops::silu_mul(gate, up, activation, stream);
            ops::linear(activation, weights.down, projected, linear_policy_for(weights.down.qtype),
                        work, stream);
            family::apply_lora(weights.down, 4, activation, projected, stream);
        }
    }
    if (next_norm != nullptr && next_hidden != nullptr) {
        const float next_eps =
            weights.next_rms_epsilon > 0.0F ? weights.next_rms_epsilon : weights.rms_epsilon;
        ops::directional_ablate_rmsnorm_add_and_norm(
            projected, weights.post_feedforward_norm, vec, weights.ablation_strength,
            weights.rms_epsilon, false, residual, *next_norm, *next_hidden, stream, next_eps);
    } else {
        ops::directional_ablate_rmsnorm_add(projected, weights.post_feedforward_norm, vec,
                                            weights.ablation_strength, weights.rms_epsilon, false,
                                            residual, stream);
    }
}

std::size_t Variant::attention_projection_workspace_capacity_bytes(
    const family::TextGeometry& geometry, WeightsProfile weights_profile, family::TextPhase,
    std::int32_t first, std::int32_t last) {
    family::validate_token_interval(first, last);
    return std::max({
        attn_proj_ws(geometry, profile_qtype(weights_profile), first, last),
        attn_proj_ws(geometry, QType::Q4_K, first, last),
        family::stored_roles_format_workspace(
            geometry, {"attention/query", "attention/key", "attention/value", "attention/gate"},
            QType::FP8_E4M3FN_BLK128_F32S,
            [&](QType type) { return attn_proj_ws(geometry, type, first, last); }),
        family::stored_roles_format_workspace(
            geometry, {"attention/query", "attention/key", "attention/value", "attention/gate"},
            QType::NVFP4_A16,
            [&](QType type) { return attn_proj_ws(geometry, type, first, last); }),
        family::stored_roles_format_workspace(
            geometry, {"attention/query", "attention/key", "attention/value", "attention/gate"},
            QType::NVFP4,
            [&](QType type) { return attn_proj_ws(geometry, type, first, last); }),
    });
}

std::size_t Variant::attention_output_projection_workspace_capacity_bytes(
    const family::TextGeometry& geometry, WeightsProfile weights_profile, family::TextPhase,
    std::int32_t first, std::int32_t last) {
    family::validate_token_interval(first, last);
    return std::max({
        attn_out_ws(geometry, profile_qtype(weights_profile), first, last),
        attn_out_ws(geometry, QType::Q4_K, first, last),
        family::stored_roles_format_workspace(
            geometry, {"attention/output"}, QType::FP8_E4M3FN_BLK128_F32S,
            [&](QType type) { return attn_out_ws(geometry, type, first, last); }),
        family::stored_roles_format_workspace(
            geometry, {"attention/output"}, QType::NVFP4_A16,
            [&](QType type) { return attn_out_ws(geometry, type, first, last); }),
        family::stored_roles_format_workspace(
            geometry, {"attention/output"}, QType::NVFP4,
            [&](QType type) { return attn_out_ws(geometry, type, first, last); }),
    });
}

std::size_t Variant::post_mixer_workspace_capacity_bytes(
    const family::TextGeometry& geometry, WeightsProfile weights_profile, family::TextPhase,
    std::int32_t first, std::int32_t last) {
    family::validate_token_interval(first, last);
    return std::max({
        mlp_ws(geometry, profile_qtype(weights_profile), first, last),
        mlp_ws(geometry, QType::Q4_K, first, last),
        family::stored_roles_format_workspace(
            geometry, {"mlp/gate", "mlp/up", "mlp/down"}, QType::FP8_E4M3FN_BLK128_F32S,
            [&](QType type) { return mlp_ws(geometry, type, first, last); }),
        family::stored_roles_format_workspace(
            geometry, {"mlp/gate", "mlp/up", "mlp/down"}, QType::NVFP4_A16,
            [&](QType type) { return mlp_ws(geometry, type, first, last); }),
        family::stored_roles_format_workspace(
            geometry, {"mlp/gate", "mlp/up", "mlp/down"}, QType::NVFP4,
            [&](QType type) { return mlp_ws(geometry, type, first, last); }),
    });
}

} // namespace sinfer::targets::muse_glimmer::detail
