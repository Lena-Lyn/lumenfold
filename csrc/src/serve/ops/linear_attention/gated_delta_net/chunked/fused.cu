#include "core/pdl.cuh"
#include "ops/kernel/func_attribute.cuh"
#include "ops/linear_attention/gated_delta_net/chunked/fused.cuh"
#include "ops/linear_attention/gated_delta_net/chunked/launch.h"

namespace sinfer::ops::detail::gated_delta_net::chunked {

cudaError_t launch_fused(const fused_config& cfg) {
    stage_validator v{"launch_fused", cfg.H_qk, cfg.H_v, cfg.L};
    SINFER_GATED_DELTA_NET_PROPAGATE(v.check_shape());
    if (cfg.valid_tokens < 0 || cfg.valid_tokens > cfg.L) { return cudaErrorInvalidValue; }
    if (cfg.q == nullptr || cfg.k == nullptr || cfg.v == nullptr || cfg.g == nullptr ||
        cfg.beta == nullptr || cfg.state_in == nullptr || cfg.state_out == nullptr ||
        cfg.out == nullptr) {
        return cudaErrorInvalidValue;
    }
    SINFER_GATED_DELTA_NET_PROPAGATE(v.check_grid(cfg.H_v, fused::kStripes));

    constexpr int smem_bytes = fused::smem_layout::bytes;
    SINFER_GATED_DELTA_NET_PROPAGATE(set_func_attribute_per_device(
        fused::fused_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
    const std::int32_t num_chunks = (cfg.L + BT - 1) / BT;
    return pdl::launch_dependent(
        {dim3(static_cast<unsigned>(cfg.H_v), static_cast<unsigned>(fused::kStripes)),
         dim3(fused::kThreads), static_cast<std::size_t>(smem_bytes), cfg.stream},
        fused::fused_kernel, cfg.q, cfg.k, cfg.v, cfg.g, cfg.beta, cfg.state_in, cfg.state_out,
        cfg.out, head_map::of(cfg.H_qk, cfg.H_v), cfg.scale, num_chunks,
        cfg.valid_tokens ? cfg.valid_tokens : cfg.L, cfg.normalize_qk);
}

} // namespace sinfer::ops::detail::gated_delta_net::chunked
