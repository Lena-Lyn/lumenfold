#pragma once
#include "api/ops/qk_norm_rope.h"
#include "targets/gemma3/impl/variant.h"

#include <array>

namespace sinfer::targets::muse_glimmer::detail {
struct Variant : gemma3_270m::detail::Variant {
    struct DFlashConfig { static constexpr bool supported = true; };
    static constexpr bool supports_dflash                    = true;
    static constexpr std::uint32_t maximum_dflash_draft_tokens = 15;
    static constexpr bool dflash_causal_local                = false;
    static constexpr bool kv_storage_nvfp4                   = true;
    static constexpr bool attention_output_gate              = true;
    static constexpr bool norm_unit_offset                   = false;
    static constexpr bool one_dimensional_rope               = true;
    static constexpr std::uint32_t maximum_context           = 1048576;

    static constexpr bool weights_profile_needs_sm120(WeightsProfile p) noexcept {
        return p == WeightsProfile::Nvfp4Mixed;
    }

    static std::vector<GraphExecutionProfile> dflash_graph_profiles(std::uint32_t capacity,
        std::uint32_t draft_window, std::uint32_t batch_size = 1);

    static void embed_residual(const ModelView& model, const Tensor& ids, Tensor& residual,
                               WorkspaceArena& workspace, cudaStream_t stream);
    static void attention_projection(const Tensor& hidden,
                                     const FullAttentionProjectionWeights& weights, Tensor& query,
                                     Tensor& gate, Tensor& key, Tensor& value,
                                     family::TextPhase phase, WorkspaceArena& workspace,
                                     cudaStream_t stream);
    /// Fused qkvg Split-K TMA GEMM (partials-only via `nvfp4_fused_projection_weight` +
    /// `launch_nvfp4_window_fused_split_partials`) + single-kernel reduce_ks_split + Q/K RMSNorm
    /// (+ optional RoPE when `rotary_dim > 0`) + direct V/Gate BF16 split across all 52 layers
    /// (39 sliding RoPE + 13 full NoPE). Controlled by `LUMENFOLD_FUSED_QKVG_ROPE` (default ON).
    [[nodiscard]] static bool attention_projection_fused_qk_norm_rope(
        const Tensor& hidden, const FullAttentionProjectionWeights& weights, const Tensor* q_norm,
        const Tensor* k_norm, const Tensor* rope_positions, std::int32_t rotary_dim,
        std::int32_t active_pairs, float theta, const std::array<int, 3>& sections,
        const ops::RopeYarn* yarn, float rms_eps, bool owns_kv, Tensor& query_out, Tensor& gate_out,
        Tensor& key_out, Tensor& value_out, cudaStream_t stream);
    static void attention_output_projection(const Tensor& attention, const Weight& weight,
                                            const FullAttentionProjectionWeights& weights,
                                            Tensor& residual, family::TextPhase phase,
                                            WorkspaceArena& workspace, cudaStream_t stream);
    static void attention_output_projection_fused(const Tensor& attention, const Tensor* gate,
                                                  const Weight& weight,
                                                  const FullAttentionProjectionWeights& weights,
                                                  Tensor& residual, const Tensor* next_norm,
                                                  Tensor* next_hidden, family::TextPhase phase,
                                                  WorkspaceArena& workspace, cudaStream_t stream);
    static void post_mixer(const Tensor& hidden, const PostMixerWeights& weights, Tensor& residual,
                           family::TextPhase phase, WorkspaceArena& workspace, cudaStream_t stream);
    static void post_mixer_and_norm(const Tensor& hidden, const PostMixerWeights& weights,
                                    Tensor& residual, const Tensor* next_norm,
                                    Tensor* next_hidden, family::TextPhase phase,
                                    WorkspaceArena& workspace, cudaStream_t stream);

    [[nodiscard]] static std::size_t
    attention_projection_workspace_capacity_bytes(const family::TextGeometry& geometry,
                                                  WeightsProfile weights_profile,
                                                  family::TextPhase phase, std::int32_t first,
                                                  std::int32_t last);
    [[nodiscard]] static std::size_t
    attention_output_projection_workspace_capacity_bytes(const family::TextGeometry& geometry,
                                                         WeightsProfile weights_profile,
                                                         family::TextPhase phase,
                                                         std::int32_t first, std::int32_t last);
    [[nodiscard]] static std::size_t
    post_mixer_workspace_capacity_bytes(const family::TextGeometry& geometry,
                                        WeightsProfile weights_profile, family::TextPhase phase,
                                        std::int32_t first, std::int32_t last);
};
} // namespace sinfer::targets::muse_glimmer::detail
