#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace sinfer::ops::detail {

struct DFlashIngressCopyLayout {
    std::uint32_t anchors_off           = 0;
    std::uint32_t exec_frontiers_off    = 0;
    std::uint32_t ctx_frontiers_off     = 0;
    std::uint32_t proposal_extents_off  = 0;
    std::uint32_t target_valid_cols_off = 0;
    std::uint32_t target_rope_off       = 0;
    std::uint32_t text_kv_rows_off      = 0;
    std::uint32_t dflash_kv_rows_off    = 0;
    std::uint32_t lanes_off             = 0;
    std::uint32_t lora_slots_off        = 0;
    std::uint32_t sampling_off          = 0;
    std::uint32_t sampling_bytes        = 0;
};

struct DFlashEgressCopyLayout {
    std::uint32_t licensed_tokens_off = 0;
    std::uint32_t licensed_counts_off = 0;
    std::uint32_t accepted_drafts_off = 0;
    std::uint32_t scores_off          = 0;
    std::uint32_t score_bytes         = 0;
};

void dflash_copy_ingress_mapped_launch(void* dst_dev, const void* src_mapped_dev,
                                       DFlashIngressCopyLayout layout, std::int32_t batch_size,
                                       std::int32_t width, cudaStream_t stream);

void dflash_copy_bytes_mapped_launch(void* dst_dev, const void* src_mapped_dev, std::size_t bytes,
                                     cudaStream_t stream);

void dflash_store_mapped_bytes_launch(void* dst_mapped_dev, const void* src_dev, std::size_t bytes,
                                      cudaStream_t stream);

void dflash_store_egress_mapped_launch(void* dst_mapped_dev, const void* src_dev,
                                       DFlashEgressCopyLayout layout, std::int32_t batch_size,
                                       std::int32_t width, bool include_logprobs,
                                       const float* solo_d_conf, float* solo_h_conf_mapped_dev,
                                       std::int32_t solo_k_eff, std::uint64_t* dev_epoch,
                                       std::uint64_t* host_epoch_mapped_dev, cudaStream_t stream);

void dflash_pack_proposal_cols_launch(void* dst_bf16, const void* src_bf16, std::int32_t hidden,
                                      std::int32_t k, std::int32_t batch_size,
                                      cudaStream_t stream);

void dflash_doorbell_set_cond_launch(std::uint64_t* cmd_mapped_dev,
                                     std::uint64_t* ack_mapped_dev,
                                     std::uint64_t* exited_mapped_dev,
                                     std::uint64_t* dev_expected_seq,
                                     unsigned long long cond_handle,
                                     cudaStream_t stream);

void dflash_split_qkv_rows_launch(const void* src_packed_bf16, void* q_bf16, void* k_bf16,
                                  void* v_bf16, std::int32_t q_rows, std::int32_t k_rows,
                                  std::int32_t v_rows, std::int32_t cols, cudaStream_t stream);

} // namespace sinfer::ops::detail
