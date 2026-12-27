#pragma once

#include "api/ops/sampling.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace sinfer::ops::detail {

void dflash_conv_launch(const Tensor& input, const Tensor& dynamic, const Tensor& base,
                        std::int32_t stage, std::int32_t width, const Tensor* residual, Tensor& out,
                        std::int32_t groups, cudaStream_t stream);

void dflash_conv_rmsnorm_launch(const Tensor& input, const Tensor& dynamic, const Tensor& base,
                                const Tensor& norm_weight, float rms_eps, std::int32_t stage,
                                std::int32_t width, Tensor& residual, Tensor& norm_out,
                                std::int32_t groups, cudaStream_t stream);

void dflash_conv_rmsnorm_launch(const Tensor& input, const Tensor& dynamic, const Tensor& base,
                                const Tensor& norm_weight, float rms_eps, std::int32_t stage,
                                std::int32_t width, Tensor& residual, Tensor& norm_out,
                                std::int32_t groups, cudaStream_t stream,
                                const Tensor* abl_vec, float abl_strength);

/// Runtime toggle for fused DFlash2 Split-K reduction + dynamic conv + residual add + RMSNorm
/// (`LUMENFOLD_DFLASH_FUSED_REDUCE_KS_CONV`, default ON; set to "0" to fall back).
[[nodiscard]] bool dflash_reduce_ks_conv_rmsnorm_enabled() noexcept;

/// Fused NVFP4 Split-K partial reduction (`partials[ks, columns, hidden]` FP32 * `alpha`)
/// + 2-tap dynamic convolution + in-place residual add + next-sublayer RMSNorm in one launch.
/// Supports `ks` in {2, 3, 4, 6}; uses SM90+/SM120 Cluster DSMEM widening for small `columns`
/// (`columns <= 40, hidden <= 8192`) and a 512-thread single-CTA fallback otherwise.
void dflash_reduce_ks_conv_rmsnorm_launch(const float* partials, float alpha, std::int32_t ks,
                                          const Tensor& dynamic, const Tensor& base,
                                          const Tensor& norm_weight, float rms_eps,
                                          std::int32_t stage, std::int32_t width, Tensor& residual,
                                          Tensor& norm_out, std::int32_t groups,
                                          cudaStream_t stream);

void dflash_select_top_k_launch(const Tensor& logits, std::int32_t domain, Tensor& ids,
                                Tensor& values, cudaStream_t stream);

struct DFlashTreeLaunchArgs {
    std::int32_t* verify_ids        = nullptr; // [max_nodes * batch] I32
    std::int8_t* parents            = nullptr; // [max_nodes * batch] I8
    std::int8_t* depths             = nullptr; // [max_nodes * batch] I8
    std::uint32_t* ancestor_masks   = nullptr; // [max_nodes * batch] U32
    std::int32_t* active            = nullptr; // [batch] I32 (0 = linear, 1 = branched tree)
    std::int32_t* width_out         = nullptr; // [batch] I32
    std::int32_t* policy_extents    = nullptr; // optional [batch] I32 (width_out - 1)
    std::int32_t* policy_valid_cols = nullptr; // optional [batch] I32 (width_out)
    const std::int32_t* node_cap    = nullptr; // optional [batch] I32 upper node cap <= max_nodes
    std::int32_t* q_ids             = nullptr; // optional [max_nodes * q_top_k * batch] I32
    float* q_probs                  = nullptr; // optional [max_nodes * q_top_k * batch] FP32
    std::int32_t q_top_k            = 0;       // <= 32, selector top-k for Sequoia exact walk
    std::int32_t max_nodes          = 0;       // <= 32
    float conf_threshold            = 0.88F;
    float edge_scale                = 0.60F;
    const std::int32_t* suffix_branch_tokens = nullptr; // optional [max_nodes * batch] I32
    const std::int32_t* suffix_branch_len    = nullptr; // optional [batch] I32
    bool force_tree                          = false;
};

void dflash_select_walk_launch(const Tensor& anchors, const Tensor& ids, const Tensor& values,
                               const Tensor& hidden, const Tensor& predecessor,
                               const Tensor& successor, std::int32_t positions, Tensor& drafts,
                               cudaStream_t stream,
                               const Tensor* frontiers = nullptr,
                               const SamplingConfig* sampling = nullptr,
                               Tensor* draft_dist_ids = nullptr,
                               Tensor* draft_dist_probs = nullptr,
                               Tensor* draft_chosen_prob = nullptr,
                               float draw_temp_scale = -1.0F,
                               Tensor* draft_conf = nullptr,
                               const DFlashTreeLaunchArgs* tree = nullptr);

void dflash_select_walk_tree(const Tensor& anchors, const Tensor& ids, const Tensor& values,
                             const Tensor& hidden, const Tensor& predecessor,
                             const Tensor& successor, std::int32_t positions, Tensor& drafts,
                             cudaStream_t stream, const Tensor* frontiers,
                             const SamplingConfig* sampling, Tensor* draft_dist_ids,
                             Tensor* draft_dist_probs, Tensor* draft_chosen_prob,
                             float draw_temp_scale, Tensor* draft_conf,
                             const DFlashTreeLaunchArgs& tree);

void dflash_hc_mean_streams_launch(const Tensor& residual, std::int32_t streams,
                                   Tensor& hidden, cudaStream_t stream);

void dflash_prepare_commit_launch(const Tensor& source, const Tensor& lanes,
                                  const Tensor& frontiers, const Tensor& valid_columns,
                                  Tensor& destination, Tensor& positions, Tensor& counts,
                                  cudaStream_t stream);

void dflash_clamp_committed_counts_launch(const Tensor& raw_counts,
                                          const Tensor& accepted_drafts, Tensor& committed_counts,
                                          cudaStream_t stream);

std::size_t dflash_fused_head_top_k_scratch_bytes(std::int64_t rows, std::int32_t max_columns,
                                                  std::int32_t k) noexcept;

void dflash_fused_head_top_k_prepare_attrs() noexcept;

void dflash_fused_head_top_k_launch(const Tensor& hidden, const Weight& head, const Tensor* row_ids,
                                    std::int32_t domain, Tensor& ids, Tensor& values,
                                    const Tensor& scratch, cudaStream_t stream,
                                    const void* q4_base_codes              = nullptr,
                                    const void* q4_base_scales             = nullptr,
                                    std::int32_t q4_base_rows              = 0,
                                    std::int32_t q4_base_padded_k          = 0,
                                    const Weight* packed_nvfp4_head        = nullptr,
                                    const std::int32_t* packed_nvfp4_remap = nullptr);

void dflash_quantize_shortlist_q4_launch(const Weight& w8_head, const std::int32_t* row_ids,
                                         std::int32_t n_rows, void* q4_codes, void* q4_scales,
                                         std::int32_t padded_k, cudaStream_t stream);

void dflash_pack_nvfp4_shortlist_launch(const Weight& src_head, const std::int32_t* row_ids,
                                        std::int32_t packed_rows, void* dst_codes,
                                        void* dst_scales, cudaStream_t stream);

void dflash_shortlist_register_q4_head(const Weight& output_head, const Tensor* base_token_ids,
                                       const Weight& q4_head) noexcept;

void dflash_shortlist_append_launch(const std::int32_t* tokens, const std::int32_t* counts,
                                    std::int32_t row_stride, std::int32_t batch_or_count,
                                    bool use_counts, const std::uint32_t* base_bits,
                                    std::int32_t token_domain, std::int32_t* ring,
                                    std::int32_t ring_cap, std::uint32_t* cursor,
                                    cudaStream_t stream);

void dflash_shortlist_record_decode(const Weight& output_head, const Tensor* base_token_ids,
                                    const Tensor& tokens, const Tensor* counts,
                                    cudaStream_t stream);

void dflash_shortlist_release(const Weight& output_head) noexcept;

inline constexpr int kDFlashSoloCondMaxArms = 5;
inline constexpr int kDFlashSoloPolicyBins  = 9;

struct DFlashSoloPolicyParams {
    std::int32_t orig_extent = 1;
    std::int32_t k_max       = 1;
    std::int32_t num_arms    = 0;
    std::int32_t force_arm   = -1;
    std::int32_t arm_k[kDFlashSoloCondMaxArms]{};
    float arm_cost_ms[kDFlashSoloCondMaxArms]{};
    float c_ok[kDFlashSoloPolicyBins]{};
    float c_n[kDFlashSoloPolicyBins]{};
    unsigned long long cond_handles[kDFlashSoloCondMaxArms]{};
};

void dflash_solo_policy_select_launch(const DFlashSoloPolicyParams* d_policy, const float* d_conf,
                                      std::int32_t* d_proposal_extents,
                                      std::int32_t* d_target_valid_columns,
                                      std::int32_t* d_chosen_t, cudaStream_t stream);

} // namespace sinfer::ops::detail
