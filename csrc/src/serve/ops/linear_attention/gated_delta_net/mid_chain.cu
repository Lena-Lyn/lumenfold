#include "ops/linear_attention/gated_delta_net/mid_chain.cuh"

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/kernel/func_attribute.cuh"
#include "ops/linear_attention/gated_delta_net/launch.h"

#include <cuda_bf16.h>

#include <cstdint>
#include <cstdlib>

namespace sinfer::ops::detail::gated_delta_net {
namespace {

template <class Kernel>
bool can_launch_cooperative_grid(Kernel kernel, dim3 grid, dim3 block,
                                 int dynamic_smem_bytes = 0) {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) { return false; }
    int coop_supported = 0;
    if (cudaDeviceGetAttribute(&coop_supported, cudaDevAttrCooperativeLaunch, device) !=
            cudaSuccess ||
        !coop_supported) {
        return false;
    }
    int sm_count = 0;
    if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device) != cudaSuccess ||
        sm_count <= 0) {
        return false;
    }
    if (dynamic_smem_bytes > 0) {
        (void)::sinfer::ops::set_func_attribute_per_device(
            kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, dynamic_smem_bytes);
        (void)cudaGetLastError();
    }
    int max_blocks_per_sm = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &max_blocks_per_sm, kernel, static_cast<int>(block.x * block.y * block.z),
            static_cast<std::size_t>(dynamic_smem_bytes)) != cudaSuccess ||
        max_blocks_per_sm <= 0) {
        return false;
    }
    const std::int64_t total_blocks = static_cast<std::int64_t>(grid.x) * grid.y * grid.z;
    return total_blocks <= static_cast<std::int64_t>(sm_count) * max_blocks_per_sm;
}

template <class Kernel, class Access>
void launch_cooperative(Kernel kernel, dim3 grid, dim3 block, const Access& access,
                        cudaStream_t stream, int dynamic_smem_bytes = 0) {
    if (dynamic_smem_bytes > 0) {
        CUDA_CHECK(::sinfer::ops::set_func_attribute_per_device(
            kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, dynamic_smem_bytes));
    }
    cudaLaunchConfig_t config{};
    config.gridDim          = grid;
    config.blockDim         = block;
    config.dynamicSmemBytes = static_cast<std::size_t>(dynamic_smem_bytes);
    config.stream           = stream;
    cudaLaunchAttribute cooperative{};
    cooperative.id              = cudaLaunchAttributeCooperative;
    cooperative.val.cooperative = 1;
    config.attrs                = &cooperative;
    config.numAttrs             = 1;
    CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, access));
}

bool mid_chain_cluster_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("LUMENFOLD_GDN_MID_CHAIN_CLUSTER");
        return value == nullptr || value[0] != '0';
    }();
    return enabled;
}

template <class Kernel>
bool can_launch_cluster_grid(Kernel kernel, dim3 grid, dim3 block, bool needs_coop,
                             cudaStream_t stream, int dynamic_smem_bytes = 0) {
    if (!mid_chain_cluster_enabled()) { return false; }
    int device = 0, major = 0, minor = 0;
    cudaFuncAttributes fa{};
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess ||
        major * 10 + minor < 90 || cudaFuncGetAttributes(&fa, kernel) != cudaSuccess ||
        fa.ptxVersion < 90 || fa.binaryVersion < 90) {
        (void)cudaGetLastError();
        return false;
    }
    if (needs_coop) {
        int coop_supported = 0;
        if (cudaDeviceGetAttribute(&coop_supported, cudaDevAttrCooperativeLaunch, device) !=
                cudaSuccess ||
            !coop_supported) {
            (void)cudaGetLastError();
            return false;
        }
    }
    if (dynamic_smem_bytes > 0) {
        (void)::sinfer::ops::set_func_attribute_per_device(
            kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, dynamic_smem_bytes);
        (void)cudaGetLastError();
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    (void)cudaStreamIsCapturing(stream, &cap);
    if (cap == cudaStreamCaptureStatusNone) {
        (void)cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        (void)cudaGetLastError();
    }
    cudaLaunchConfig_t occ_cfg{};
    occ_cfg.gridDim          = dim3(kMidClusterStripes, 1, 1);
    occ_cfg.blockDim         = block;
    occ_cfg.dynamicSmemBytes = static_cast<std::size_t>(dynamic_smem_bytes);
    int max_cluster  = 0;
    if (cudaOccupancyMaxPotentialClusterSize(&max_cluster, kernel, &occ_cfg) != cudaSuccess ||
        max_cluster < kMidClusterStripes) {
        (void)cudaGetLastError();
        return false;
    }
    if (needs_coop) {
        cudaLaunchAttribute attr{};
        attr.id               = cudaLaunchAttributeClusterDimension;
        attr.val.clusterDim.x = kMidClusterStripes;
        attr.val.clusterDim.y = 1;
        attr.val.clusterDim.z = 1;
        cudaLaunchConfig_t cluster_cfg{};
        cluster_cfg.gridDim          = grid;
        cluster_cfg.blockDim         = block;
        cluster_cfg.dynamicSmemBytes = static_cast<std::size_t>(dynamic_smem_bytes);
        cluster_cfg.attrs            = &attr;
        cluster_cfg.numAttrs         = 1;
        int max_clusters     = 0;
        if (cudaOccupancyMaxActiveClusters(&max_clusters, kernel, &cluster_cfg) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        const std::int64_t needed =
            static_cast<std::int64_t>(grid.x / kMidClusterStripes) * grid.y * grid.z;
        if (max_clusters < needed) {
            (void)cudaGetLastError();
            return false;
        }
    }
    (void)cudaGetLastError();
    return true;
}

template <class Kernel, class Access>
void launch_cluster(Kernel kernel, dim3 grid, dim3 block, const Access& access, bool needs_coop,
                    cudaStream_t stream, int dynamic_smem_bytes = 0) {
    if (dynamic_smem_bytes > 0) {
        CUDA_CHECK(::sinfer::ops::set_func_attribute_per_device(
            kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, dynamic_smem_bytes));
    }
    cudaLaunchAttribute attrs[2]{};
    attrs[0].id               = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim.x = kMidClusterStripes;
    attrs[0].val.clusterDim.y = 1;
    attrs[0].val.clusterDim.z = 1;
    unsigned int num_attrs    = 1;
    if (needs_coop) {
        attrs[1].id              = cudaLaunchAttributeCooperative;
        attrs[1].val.cooperative = 1;
        num_attrs                = 2;
    } else if (pdl::pdl_supported()) {
        attrs[1].id                                        = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[1].val.programmaticStreamSerializationAllowed = 1;
        num_attrs                                           = 2;
    }
    cudaLaunchConfig_t config{};
    config.gridDim          = grid;
    config.blockDim         = block;
    config.dynamicSmemBytes = static_cast<std::size_t>(dynamic_smem_bytes);
    config.stream           = stream;
    config.attrs            = attrs;
    config.numAttrs         = num_attrs;
    CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, access));
}

template <bool NormalizeQK, int WidthMax>
void launch_inplace_fixed(const Tensor& qkv, const Tensor& conv_weight,
                          const Tensor& conv_state_in, Tensor& conv_state_out, const Tensor& g,
                          const Tensor& beta, float scale, const Tensor& ssm_state_in,
                          Tensor& ssm_state_out, const Tensor& norm_weight, const Tensor& z,
                          float rms_eps, GatedRmsGate gate, const Tensor& valid_columns,
                          Tensor& out, cudaStream_t stream) {
    const std::int32_t value_heads = z.ne[1];
    const std::int32_t width       = qkv.ne[1];
    const std::int32_t qk_heads =
        (qkv.ne[0] / kStateDim - value_heads) / 2;
    const auto heads               = head_map::of(qk_heads, value_heads);
    const std::int64_t channels    = qkv.ne[0];

    const MidChainAccess<MidChainMode::InPlace> access{
        static_cast<const __nv_bfloat16*>(qkv.data),
        static_cast<const __nv_bfloat16*>(conv_weight.data),
        static_cast<std::int64_t>(conv_weight.nb[0] / sizeof(__nv_bfloat16)),
        static_cast<std::int64_t>(conv_weight.nb[1] / sizeof(__nv_bfloat16)),
        static_cast<const __nv_bfloat16*>(conv_state_in.data),
        static_cast<__nv_bfloat16*>(conv_state_out.data),
        static_cast<const float*>(g.data),
        static_cast<const float*>(beta.data),
        static_cast<const GdnStateStorage*>(ssm_state_in.data),
        static_cast<GdnStateStorage*>(ssm_state_out.data),
        static_cast<const __nv_bfloat16*>(norm_weight.data),
        static_cast<const __nv_bfloat16*>(z.data),
        valid_columns.data == nullptr ? nullptr
                                      : static_cast<const std::int32_t*>(valid_columns.data),
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        0,
        0,
        static_cast<__nv_bfloat16*>(out.data),
        heads,
        width,
        1,
        conv_state_in.nb[2] / static_cast<std::int64_t>(sizeof(__nv_bfloat16)),
        static_cast<std::int64_t>(kStateDim) * kStateDim * value_heads,
        scale,
        rms_eps,
        gate == GatedRmsGate::Sigmoid,
        0,
        0,
        0,
    };

    const dim3 cluster_block(kMidWarpSize, kMidClusterWarps, 1);
    const dim3 cluster_grid(static_cast<unsigned>(value_heads * kMidClusterStripes), 1U, 1U);
    const dim3 block(kMidWarpSize, kMidNumWarps, 1);
    const dim3 head_grid(static_cast<unsigned>(value_heads), 1U, 1U);
    if (conv_state_in.data != conv_state_out.data) {
        auto* cl_kernel =
            mid_chain_cluster_kernel<MidChainMode::InPlace, NormalizeQK, WidthMax, false>;
        if (can_launch_cluster_grid(cl_kernel, cluster_grid, cluster_block, false, stream)) {
            launch_cluster(cl_kernel, cluster_grid, cluster_block, access, false, stream);
            return;
        }
        CUDA_CHECK(pdl::launch_dependent(
            {head_grid, block, 0, stream},
            mid_chain_head_kernel<MidChainMode::InPlace, NormalizeQK, WidthMax, false>, access));
        return;
    }
    auto* cl_coop = mid_chain_cluster_kernel<MidChainMode::InPlace, NormalizeQK, WidthMax, true>;
    if (can_launch_cluster_grid(cl_coop, cluster_grid, cluster_block, true, stream)) {
        launch_cluster(cl_coop, cluster_grid, cluster_block, access, true, stream);
        return;
    }
    auto* coop_kernel = mid_chain_head_kernel<MidChainMode::InPlace, NormalizeQK, WidthMax, true>;
    if (can_launch_cooperative_grid(coop_kernel, head_grid, block)) {
        launch_cooperative(coop_kernel, head_grid, block, access, stream);
        return;
    }
    const dim3 grouped_grid(static_cast<unsigned>(qk_heads), 1U, 1U);
    CUDA_CHECK(pdl::launch_dependent(
        {grouped_grid, block, 0, stream},
        mid_chain_grouped_kernel<MidChainMode::InPlace, NormalizeQK, WidthMax>, access));
}

template <bool NormalizeQK, int WidthMax>
void launch_snapshot_fixed(const Tensor& qkv, const Tensor& conv_weight, Tensor& conv_states,
                           const Tensor& g, const Tensor& beta, float scale, Tensor& ssm_states,
                           const Tensor& norm_weight, const Tensor& z, float rms_eps,
                           GatedRmsGate gate, const Tensor& valid_columns,
                           const Tensor& initial_state_slots, const Tensor& snapshot_base_slots,
                           Tensor& out, cudaStream_t stream) {
    const std::int32_t value_heads = z.ne[1];
    const std::int32_t width       = qkv.ne[1];
    const std::int32_t batch       = qkv.ne[2];
    const std::int32_t qk_heads    = (qkv.ne[0] / kStateDim - value_heads) / 2;
    const auto heads               = head_map::of(qk_heads, value_heads);
    const std::int64_t channels    = qkv.ne[0];

    const MidChainAccess<MidChainMode::Snapshot> access{
        static_cast<const __nv_bfloat16*>(qkv.data),
        static_cast<const __nv_bfloat16*>(conv_weight.data),
        static_cast<std::int64_t>(conv_weight.nb[0] / sizeof(__nv_bfloat16)),
        static_cast<std::int64_t>(conv_weight.nb[1] / sizeof(__nv_bfloat16)),
        static_cast<const __nv_bfloat16*>(conv_states.data),
        static_cast<__nv_bfloat16*>(conv_states.data),
        static_cast<const float*>(g.data),
        static_cast<const float*>(beta.data),
        static_cast<const GdnStateStorage*>(ssm_states.data),
        static_cast<GdnStateStorage*>(ssm_states.data),
        static_cast<const __nv_bfloat16*>(norm_weight.data),
        static_cast<const __nv_bfloat16*>(z.data),
        valid_columns.data == nullptr ? nullptr
                                      : static_cast<const std::int32_t*>(valid_columns.data),
        static_cast<const std::int32_t*>(initial_state_slots.data),
        static_cast<const std::int32_t*>(snapshot_base_slots.data),
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        0,
        0,
        static_cast<__nv_bfloat16*>(out.data),
        heads,
        width,
        batch,
        conv_states.nb[2] / static_cast<std::int64_t>(sizeof(__nv_bfloat16)),
        ssm_states.nb[3] / static_cast<std::int64_t>(sizeof(GdnStateStorage)),
        scale,
        rms_eps,
        gate == GatedRmsGate::Sigmoid,
        0,
        0,
        0,
    };

    const dim3 cluster_block(kMidWarpSize, kMidClusterWarps, 1);
    const dim3 cluster_grid(static_cast<unsigned>(value_heads * kMidClusterStripes),
                            static_cast<unsigned>(batch), 1U);
    auto* cl_coop = mid_chain_cluster_kernel<MidChainMode::Snapshot, NormalizeQK, WidthMax, true>;
    if (batch <= 2 && can_launch_cluster_grid(cl_coop, cluster_grid, cluster_block, true, stream)) {
        launch_cluster(cl_coop, cluster_grid, cluster_block, access, true, stream);
        return;
    }
    const dim3 block(kMidWarpSize, kMidNumWarps, 1);
    const dim3 head_grid(static_cast<unsigned>(value_heads), static_cast<unsigned>(batch), 1U);
    auto* coop_kernel = mid_chain_head_kernel<MidChainMode::Snapshot, NormalizeQK, WidthMax, true>;
    if (static_cast<std::int64_t>(batch) * qk_heads <= 64 &&
        can_launch_cooperative_grid(coop_kernel, head_grid, block)) {
        launch_cooperative(coop_kernel, head_grid, block, access, stream);
        return;
    }
    const dim3 grouped_grid(static_cast<unsigned>(qk_heads), static_cast<unsigned>(batch), 1U);
    CUDA_CHECK(pdl::launch_dependent(
        {grouped_grid, block, 0, stream},
        mid_chain_grouped_kernel<MidChainMode::Snapshot, NormalizeQK, WidthMax>, access));
}

template <bool NormalizeQK, int WidthMax>
void launch_record_fixed(const Tensor& qkv, const Tensor& conv_weight, const Tensor& conv_states,
                         const Tensor& g, const Tensor& beta, float scale, const Tensor& ssm_states,
                         const Tensor& norm_weight, const Tensor& z, float rms_eps,
                         GatedRmsGate gate, const Tensor& valid_columns,
                         const Tensor& initial_state_slots, Tensor& key_record,
                         Tensor& value_record, Tensor& gate_record,
                         const GdnPendingFoldLayer& pending, Tensor& out, cudaStream_t stream) {
    const std::int32_t value_heads = z.ne[1];
    const std::int32_t width       = qkv.ne[1];
    const std::int32_t batch       = qkv.ne[2];
    const std::int32_t qk_heads    = (qkv.ne[0] / kStateDim - value_heads) / 2;
    const auto heads               = head_map::of(qk_heads, value_heads);
    const std::int64_t channels    = qkv.ne[0];

    const MidChainAccess<MidChainMode::Record> access{
        static_cast<const __nv_bfloat16*>(qkv.data),
        static_cast<const __nv_bfloat16*>(conv_weight.data),
        static_cast<std::int64_t>(conv_weight.nb[0] / sizeof(__nv_bfloat16)),
        static_cast<std::int64_t>(conv_weight.nb[1] / sizeof(__nv_bfloat16)),
        static_cast<const __nv_bfloat16*>(conv_states.data),
        nullptr,
        static_cast<const float*>(g.data),
        static_cast<const float*>(beta.data),
        static_cast<const GdnStateStorage*>(ssm_states.data),
        nullptr,
        static_cast<const __nv_bfloat16*>(norm_weight.data),
        static_cast<const __nv_bfloat16*>(z.data),
        valid_columns.data == nullptr ? nullptr
                                      : static_cast<const std::int32_t*>(valid_columns.data),
        static_cast<const std::int32_t*>(initial_state_slots.data),
        nullptr,
        static_cast<__nv_bfloat16*>(key_record.data),
        static_cast<__nv_bfloat16*>(value_record.data),
        reinterpret_cast<uint2*>(gate_record.data),
        static_cast<const __nv_bfloat16*>(pending.key.data),
        static_cast<const __nv_bfloat16*>(pending.value.data),
        reinterpret_cast<const uint2*>(pending.gate.data),
        static_cast<const std::int32_t*>(pending.columns.data),
        pending.present() ? pending.columns.ne[0] : 0,
        pending.present() ? pending.key.ne[2] : 0,
        static_cast<__nv_bfloat16*>(out.data),
        heads,
        width,
        batch,
        conv_states.nb[2] / static_cast<std::int64_t>(sizeof(__nv_bfloat16)),
        ssm_states.nb[3] / static_cast<std::int64_t>(sizeof(GdnStateStorage)),
        scale,
        rms_eps,
        gate == GatedRmsGate::Sigmoid,
        pending.present() ? pending.key.nb[3] / static_cast<std::int64_t>(sizeof(__nv_bfloat16)) : 0,
        pending.present() ? pending.value.nb[3] / static_cast<std::int64_t>(sizeof(__nv_bfloat16))
                          : 0,
        pending.present() ? pending.gate.nb[3] / static_cast<std::int64_t>(sizeof(uint2)) : 0,
        key_record.ne[3] > 1 ? key_record.nb[3] / static_cast<std::int64_t>(sizeof(__nv_bfloat16))
                             : 0,
        value_record.ne[3] > 1
            ? value_record.nb[3] / static_cast<std::int64_t>(sizeof(__nv_bfloat16))
            : 0,
        gate_record.ne[3] > 1 ? gate_record.nb[3] / static_cast<std::int64_t>(sizeof(uint2)) : 0,
    };

    const dim3 cluster_block(kMidWarpSize, kMidClusterWarps, 1);
    const dim3 cluster_grid(static_cast<unsigned>(value_heads * kMidClusterStripes),
                            static_cast<unsigned>(batch), 1U);
    auto* cl_kernel = mid_chain_cluster_kernel<MidChainMode::Record, NormalizeQK, WidthMax, false>;
    if (static_cast<std::int64_t>(batch) * value_heads < 160 &&
        can_launch_cluster_grid(cl_kernel, cluster_grid, cluster_block, false, stream)) {
        launch_cluster(cl_kernel, cluster_grid, cluster_block, access, false, stream);
        return;
    }
    const dim3 block(kMidWarpSize, kMidNumWarps, 1);
    const dim3 head_grid(static_cast<unsigned>(value_heads), static_cast<unsigned>(batch), 1U);
    CUDA_CHECK(pdl::launch_dependent(
        {head_grid, block, 0, stream},
        mid_chain_head_kernel<MidChainMode::Record, NormalizeQK, WidthMax, false>, access));
}

template <class DispatchWidth>
void dispatch_norm_and_width(bool normalize_qk, std::int32_t width, DispatchWidth&& fn) {
    if (normalize_qk) {
        if (width == 1) {
            fn(std::integral_constant<bool, true>{}, std::integral_constant<int, 1>{});
        } else if (width <= 8) {
            fn(std::integral_constant<bool, true>{}, std::integral_constant<int, 8>{});
        } else {
            fn(std::integral_constant<bool, true>{}, std::integral_constant<int, 16>{});
        }
    } else {
        if (width == 1) {
            fn(std::integral_constant<bool, false>{}, std::integral_constant<int, 1>{});
        } else if (width <= 8) {
            fn(std::integral_constant<bool, false>{}, std::integral_constant<int, 8>{});
        } else {
            fn(std::integral_constant<bool, false>{}, std::integral_constant<int, 16>{});
        }
    }
}

} // namespace

void launch_mid_chain_inplace(const Tensor& qkv, const Tensor& conv_weight,
                              const Tensor& conv_state_in, Tensor& conv_state_out, const Tensor& g,
                              const Tensor& beta, float scale, bool normalize_qk,
                              const Tensor& ssm_state_in, Tensor& ssm_state_out,
                              const Tensor& norm_weight, const Tensor& z, float rms_eps,
                              GatedRmsGate gate, const Tensor& valid_columns, Tensor& out,
                              cudaStream_t stream) {
    dispatch_norm_and_width(normalize_qk, qkv.ne[1], [&](auto norm_tag, auto width_tag) {
        launch_inplace_fixed<decltype(norm_tag)::value, decltype(width_tag)::value>(
            qkv, conv_weight, conv_state_in, conv_state_out, g, beta, scale, ssm_state_in,
            ssm_state_out, norm_weight, z, rms_eps, gate, valid_columns, out, stream);
    });
}

void launch_mid_chain_snapshot(const Tensor& qkv, const Tensor& conv_weight, Tensor& conv_states,
                               const Tensor& g, const Tensor& beta, float scale, bool normalize_qk,
                               Tensor& ssm_states, const Tensor& norm_weight, const Tensor& z,
                               float rms_eps, GatedRmsGate gate, const Tensor& valid_columns,
                               const Tensor& initial_state_slots,
                               const Tensor& snapshot_base_slots, Tensor& out,
                               cudaStream_t stream) {
    dispatch_norm_and_width(normalize_qk, qkv.ne[1], [&](auto norm_tag, auto width_tag) {
        launch_snapshot_fixed<decltype(norm_tag)::value, decltype(width_tag)::value>(
            qkv, conv_weight, conv_states, g, beta, scale, ssm_states, norm_weight, z, rms_eps,
            gate, valid_columns, initial_state_slots, snapshot_base_slots, out, stream);
    });
}

void launch_mid_chain_record(const Tensor& qkv, const Tensor& conv_weight,
                             const Tensor& conv_states, const Tensor& g, const Tensor& beta,
                             float scale, bool normalize_qk, const Tensor& ssm_states,
                             const Tensor& norm_weight, const Tensor& z, float rms_eps,
                             GatedRmsGate gate, const Tensor& valid_columns,
                             const Tensor& initial_state_slots, Tensor& key_record,
                             Tensor& value_record, Tensor& gate_record,
                             const GdnPendingFoldLayer& pending, Tensor& out, cudaStream_t stream) {
    dispatch_norm_and_width(normalize_qk, qkv.ne[1], [&](auto norm_tag, auto width_tag) {
        launch_record_fixed<decltype(norm_tag)::value, decltype(width_tag)::value>(
            qkv, conv_weight, conv_states, g, beta, scale, ssm_states, norm_weight, z, rms_eps,
            gate, valid_columns, initial_state_slots, key_record, value_record, gate_record,
            pending, out, stream);
    });
}

namespace {

template <class DispatchTreeWidth>
void dispatch_norm_and_tree_width(bool normalize_qk, std::int32_t width, DispatchTreeWidth&& fn) {
    if (normalize_qk) {
        if (width <= 8) {
            fn(std::integral_constant<bool, true>{}, std::integral_constant<int, 8>{});
        } else {
            fn(std::integral_constant<bool, true>{}, std::integral_constant<int, 16>{});
        }
    } else {
        if (width <= 8) {
            fn(std::integral_constant<bool, false>{}, std::integral_constant<int, 8>{});
        } else {
            fn(std::integral_constant<bool, false>{}, std::integral_constant<int, 16>{});
        }
    }
}

template <bool NormalizeQK, int WidthMax>
void launch_inplace_tree_fixed(const Tensor& qkv, const Tensor& conv_weight,
                               const Tensor& conv_state_in, Tensor& conv_state_out,
                               const Tensor& g, const Tensor& beta, float scale,
                               const Tensor& ssm_state_in, Tensor& ssm_state_out,
                               const Tensor& norm_weight, const Tensor& z, float rms_eps,
                               GatedRmsGate gate, const Tensor& valid_columns, Tensor& out,
                               const Tensor& tree_parents, const Tensor& winning_leaf,
                               cudaStream_t stream) {
    const std::int32_t value_heads = z.ne[1];
    const std::int32_t width       = qkv.ne[1];
    const std::int32_t qk_heads    = (qkv.ne[0] / kStateDim - value_heads) / 2;
    const auto heads               = head_map::of(qk_heads, value_heads);

    MidChainAccess<MidChainMode::InPlace> access{
        static_cast<const __nv_bfloat16*>(qkv.data),
        static_cast<const __nv_bfloat16*>(conv_weight.data),
        static_cast<std::int64_t>(conv_weight.nb[0] / sizeof(__nv_bfloat16)),
        static_cast<std::int64_t>(conv_weight.nb[1] / sizeof(__nv_bfloat16)),
        static_cast<const __nv_bfloat16*>(conv_state_in.data),
        static_cast<__nv_bfloat16*>(conv_state_out.data),
        static_cast<const float*>(g.data),
        static_cast<const float*>(beta.data),
        static_cast<const GdnStateStorage*>(ssm_state_in.data),
        static_cast<GdnStateStorage*>(ssm_state_out.data),
        static_cast<const __nv_bfloat16*>(norm_weight.data),
        static_cast<const __nv_bfloat16*>(z.data),
        valid_columns.data == nullptr ? nullptr
                                      : static_cast<const std::int32_t*>(valid_columns.data),
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        0,
        0,
        static_cast<__nv_bfloat16*>(out.data),
        heads,
        width,
        1,
        conv_state_in.nb[2] / static_cast<std::int64_t>(sizeof(__nv_bfloat16)),
        static_cast<std::int64_t>(kStateDim) * kStateDim * value_heads,
        scale,
        rms_eps,
        gate == GatedRmsGate::Sigmoid,
    };
    access.tree_parents            = static_cast<const std::int8_t*>(tree_parents.data);
    access.tree_parents_row_stride = 0;
    access.winning_leaf            = winning_leaf.data == nullptr
                                         ? nullptr
                                         : static_cast<const std::int32_t*>(winning_leaf.data);

    constexpr int kHeadSmem    = mid_chain_head_tree_smem_bytes<WidthMax>();
    constexpr int kClusterSmem = mid_chain_cluster_tree_smem_bytes<WidthMax>();
    const dim3 cluster_block(kMidWarpSize, kMidClusterWarps, 1);
    const dim3 cluster_grid(static_cast<unsigned>(value_heads * kMidClusterStripes), 1U, 1U);
    const dim3 block(kMidWarpSize, kMidNumWarps, 1);
    const dim3 head_grid(static_cast<unsigned>(value_heads), 1U, 1U);

    if (conv_state_in.data != conv_state_out.data) {
        auto* cl_kernel =
            mid_chain_cluster_tree_kernel<MidChainMode::InPlace, NormalizeQK, WidthMax, false>;
        if (can_launch_cluster_grid(cl_kernel, cluster_grid, cluster_block, false, stream,
                                    kClusterSmem)) {
            launch_cluster(cl_kernel, cluster_grid, cluster_block, access, false, stream,
                           kClusterSmem);
            return;
        }
        auto* hk = mid_chain_head_tree_kernel<MidChainMode::InPlace, NormalizeQK, WidthMax, false>;
        CUDA_CHECK(::sinfer::ops::set_func_attribute_per_device(
            hk, cudaFuncAttributeMaxDynamicSharedMemorySize, kHeadSmem));
        CUDA_CHECK(pdl::launch_dependent({head_grid, block, static_cast<std::size_t>(kHeadSmem),
                                          stream},
                                         hk, access));
        return;
    }

    auto* cl_coop =
        mid_chain_cluster_tree_kernel<MidChainMode::InPlace, NormalizeQK, WidthMax, true>;
    if (can_launch_cluster_grid(cl_coop, cluster_grid, cluster_block, true, stream,
                                kClusterSmem)) {
        launch_cluster(cl_coop, cluster_grid, cluster_block, access, true, stream, kClusterSmem);
        return;
    }
    auto* coop_kernel =
        mid_chain_head_tree_kernel<MidChainMode::InPlace, NormalizeQK, WidthMax, true>;
    if (can_launch_cooperative_grid(coop_kernel, head_grid, block, kHeadSmem)) {
        launch_cooperative(coop_kernel, head_grid, block, access, stream, kHeadSmem);
        return;
    }
    const dim3 grouped_grid(static_cast<unsigned>(qk_heads), 1U, 1U);
    auto* gk = mid_chain_grouped_tree_kernel<MidChainMode::InPlace, NormalizeQK, WidthMax>;
    CUDA_CHECK(::sinfer::ops::set_func_attribute_per_device(
        gk, cudaFuncAttributeMaxDynamicSharedMemorySize, kHeadSmem));
    CUDA_CHECK(pdl::launch_dependent(
        {grouped_grid, block, static_cast<std::size_t>(kHeadSmem), stream}, gk, access));
}

template <bool NormalizeQK, int WidthMax>
void launch_snapshot_tree_fixed(const Tensor& qkv, const Tensor& conv_weight, Tensor& conv_states,
                                const Tensor& g, const Tensor& beta, float scale,
                                Tensor& ssm_states, const Tensor& norm_weight, const Tensor& z,
                                float rms_eps, GatedRmsGate gate, const Tensor& valid_columns,
                                const Tensor& initial_state_slots,
                                const Tensor& snapshot_base_slots, Tensor& out,
                                const Tensor& tree_parents, cudaStream_t stream) {
    const std::int32_t value_heads = z.ne[1];
    const std::int32_t width       = qkv.ne[1];
    const std::int32_t batch       = qkv.ne[2];
    const std::int32_t qk_heads    = (qkv.ne[0] / kStateDim - value_heads) / 2;
    const auto heads               = head_map::of(qk_heads, value_heads);

    MidChainAccess<MidChainMode::Snapshot> access{
        static_cast<const __nv_bfloat16*>(qkv.data),
        static_cast<const __nv_bfloat16*>(conv_weight.data),
        static_cast<std::int64_t>(conv_weight.nb[0] / sizeof(__nv_bfloat16)),
        static_cast<std::int64_t>(conv_weight.nb[1] / sizeof(__nv_bfloat16)),
        static_cast<const __nv_bfloat16*>(conv_states.data),
        static_cast<__nv_bfloat16*>(conv_states.data),
        static_cast<const float*>(g.data),
        static_cast<const float*>(beta.data),
        static_cast<const GdnStateStorage*>(ssm_states.data),
        static_cast<GdnStateStorage*>(ssm_states.data),
        static_cast<const __nv_bfloat16*>(norm_weight.data),
        static_cast<const __nv_bfloat16*>(z.data),
        valid_columns.data == nullptr ? nullptr
                                      : static_cast<const std::int32_t*>(valid_columns.data),
        static_cast<const std::int32_t*>(initial_state_slots.data),
        static_cast<const std::int32_t*>(snapshot_base_slots.data),
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        0,
        0,
        static_cast<__nv_bfloat16*>(out.data),
        heads,
        width,
        batch,
        conv_states.nb[2] / static_cast<std::int64_t>(sizeof(__nv_bfloat16)),
        ssm_states.nb[3] / static_cast<std::int64_t>(sizeof(GdnStateStorage)),
        scale,
        rms_eps,
        gate == GatedRmsGate::Sigmoid,
    };
    access.tree_parents = static_cast<const std::int8_t*>(tree_parents.data);
    access.tree_parents_row_stride =
        (tree_parents.ne[1] == batch && batch > 1) ? static_cast<std::int64_t>(width) : 0;

    constexpr int kHeadSmem    = mid_chain_head_tree_smem_bytes<WidthMax>();
    constexpr int kClusterSmem = mid_chain_cluster_tree_smem_bytes<WidthMax>();
    const dim3 cluster_block(kMidWarpSize, kMidClusterWarps, 1);
    const dim3 cluster_grid(static_cast<unsigned>(value_heads * kMidClusterStripes),
                            static_cast<unsigned>(batch), 1U);
    auto* cl_coop =
        mid_chain_cluster_tree_kernel<MidChainMode::Snapshot, NormalizeQK, WidthMax, true>;
    if (batch <= 2 && can_launch_cluster_grid(cl_coop, cluster_grid, cluster_block, true, stream,
                                              kClusterSmem)) {
        launch_cluster(cl_coop, cluster_grid, cluster_block, access, true, stream, kClusterSmem);
        return;
    }
    const dim3 block(kMidWarpSize, kMidNumWarps, 1);
    const dim3 head_grid(static_cast<unsigned>(value_heads), static_cast<unsigned>(batch), 1U);
    auto* coop_kernel =
        mid_chain_head_tree_kernel<MidChainMode::Snapshot, NormalizeQK, WidthMax, true>;
    if (static_cast<std::int64_t>(batch) * qk_heads <= 64 &&
        can_launch_cooperative_grid(coop_kernel, head_grid, block, kHeadSmem)) {
        launch_cooperative(coop_kernel, head_grid, block, access, stream, kHeadSmem);
        return;
    }
    const dim3 grouped_grid(static_cast<unsigned>(qk_heads), static_cast<unsigned>(batch), 1U);
    auto* gk = mid_chain_grouped_tree_kernel<MidChainMode::Snapshot, NormalizeQK, WidthMax>;
    CUDA_CHECK(::sinfer::ops::set_func_attribute_per_device(
        gk, cudaFuncAttributeMaxDynamicSharedMemorySize, kHeadSmem));
    CUDA_CHECK(pdl::launch_dependent(
        {grouped_grid, block, static_cast<std::size_t>(kHeadSmem), stream}, gk, access));
}

template <bool NormalizeQK, int WidthMax>
void launch_record_tree_fixed(const Tensor& qkv, const Tensor& conv_weight,
                              const Tensor& conv_states, const Tensor& g, const Tensor& beta,
                              float scale, const Tensor& ssm_states, const Tensor& norm_weight,
                              const Tensor& z, float rms_eps, GatedRmsGate gate,
                              const Tensor& valid_columns, const Tensor& initial_state_slots,
                              Tensor& key_record, Tensor& value_record, Tensor& gate_record,
                              const GdnPendingFoldLayer& pending, Tensor& out,
                              const Tensor& tree_parents, cudaStream_t stream) {
    const std::int32_t value_heads = z.ne[1];
    const std::int32_t width       = qkv.ne[1];
    const std::int32_t batch       = qkv.ne[2];
    const std::int32_t qk_heads    = (qkv.ne[0] / kStateDim - value_heads) / 2;
    const auto heads               = head_map::of(qk_heads, value_heads);

    MidChainAccess<MidChainMode::Record> access{
        static_cast<const __nv_bfloat16*>(qkv.data),
        static_cast<const __nv_bfloat16*>(conv_weight.data),
        static_cast<std::int64_t>(conv_weight.nb[0] / sizeof(__nv_bfloat16)),
        static_cast<std::int64_t>(conv_weight.nb[1] / sizeof(__nv_bfloat16)),
        static_cast<const __nv_bfloat16*>(conv_states.data),
        nullptr,
        static_cast<const float*>(g.data),
        static_cast<const float*>(beta.data),
        static_cast<const GdnStateStorage*>(ssm_states.data),
        nullptr,
        static_cast<const __nv_bfloat16*>(norm_weight.data),
        static_cast<const __nv_bfloat16*>(z.data),
        valid_columns.data == nullptr ? nullptr
                                      : static_cast<const std::int32_t*>(valid_columns.data),
        static_cast<const std::int32_t*>(initial_state_slots.data),
        nullptr,
        static_cast<__nv_bfloat16*>(key_record.data),
        static_cast<__nv_bfloat16*>(value_record.data),
        reinterpret_cast<uint2*>(gate_record.data),
        pending.present() ? static_cast<const __nv_bfloat16*>(pending.key.data) : nullptr,
        pending.present() ? static_cast<const __nv_bfloat16*>(pending.value.data) : nullptr,
        pending.present() ? reinterpret_cast<const uint2*>(pending.gate.data) : nullptr,
        pending.present() ? static_cast<const std::int32_t*>(pending.columns.data) : nullptr,
        pending.present() ? pending.columns.ne[0] : 0,
        pending.present() ? pending.key.ne[2] : 0,
        static_cast<__nv_bfloat16*>(out.data),
        heads,
        width,
        batch,
        conv_states.nb[2] / static_cast<std::int64_t>(sizeof(__nv_bfloat16)),
        ssm_states.nb[3] / static_cast<std::int64_t>(sizeof(GdnStateStorage)),
        scale,
        rms_eps,
        gate == GatedRmsGate::Sigmoid,
        pending.present() && pending.key.ne[3] > 1
            ? pending.key.nb[3] / static_cast<std::int64_t>(sizeof(__nv_bfloat16))
            : 0,
        pending.present() && pending.value.ne[3] > 1
            ? pending.value.nb[3] / static_cast<std::int64_t>(sizeof(__nv_bfloat16))
            : 0,
        pending.present() && pending.gate.ne[3] > 1
            ? pending.gate.nb[3] / static_cast<std::int64_t>(sizeof(uint2))
            : 0,
        key_record.ne[3] > 1 ? key_record.nb[3] / static_cast<std::int64_t>(sizeof(__nv_bfloat16))
                             : 0,
        value_record.ne[3] > 1
            ? value_record.nb[3] / static_cast<std::int64_t>(sizeof(__nv_bfloat16))
            : 0,
        gate_record.ne[3] > 1 ? gate_record.nb[3] / static_cast<std::int64_t>(sizeof(uint2)) : 0,
    };
    access.tree_parents = static_cast<const std::int8_t*>(tree_parents.data);
    access.tree_parents_row_stride =
        (tree_parents.ne[1] == batch && batch > 1) ? static_cast<std::int64_t>(width) : 0;

    constexpr int kHeadSmem    = mid_chain_head_tree_smem_bytes<WidthMax>();
    constexpr int kClusterSmem = mid_chain_cluster_tree_smem_bytes<WidthMax>();
    const dim3 cluster_block(kMidWarpSize, kMidClusterWarps, 1);
    const dim3 cluster_grid(static_cast<unsigned>(value_heads * kMidClusterStripes),
                            static_cast<unsigned>(batch), 1U);
    auto* cl_kernel =
        mid_chain_cluster_tree_kernel<MidChainMode::Record, NormalizeQK, WidthMax, false>;
    if (static_cast<std::int64_t>(batch) * value_heads < 160 &&
        can_launch_cluster_grid(cl_kernel, cluster_grid, cluster_block, false, stream,
                                kClusterSmem)) {
        launch_cluster(cl_kernel, cluster_grid, cluster_block, access, false, stream,
                       kClusterSmem);
        return;
    }
    const dim3 block(kMidWarpSize, kMidNumWarps, 1);
    const dim3 head_grid(static_cast<unsigned>(value_heads), static_cast<unsigned>(batch), 1U);
    auto* hk = mid_chain_head_tree_kernel<MidChainMode::Record, NormalizeQK, WidthMax, false>;
    CUDA_CHECK(::sinfer::ops::set_func_attribute_per_device(
        hk, cudaFuncAttributeMaxDynamicSharedMemorySize, kHeadSmem));
    CUDA_CHECK(pdl::launch_dependent(
        {head_grid, block, static_cast<std::size_t>(kHeadSmem), stream}, hk, access));
}

} // namespace

void launch_mid_chain_inplace_tree(const Tensor& qkv, const Tensor& conv_weight,
                                   const Tensor& conv_state_in, Tensor& conv_state_out,
                                   const Tensor& g, const Tensor& beta, float scale,
                                   bool normalize_qk, const Tensor& ssm_state_in,
                                   Tensor& ssm_state_out, const Tensor& norm_weight,
                                   const Tensor& z, float rms_eps, GatedRmsGate gate,
                                   const Tensor& valid_columns, Tensor& out,
                                   const Tensor& tree_parents, const Tensor& winning_leaf,
                                   cudaStream_t stream) {
    dispatch_norm_and_tree_width(normalize_qk, qkv.ne[1], [&](auto norm_tag, auto width_tag) {
        launch_inplace_tree_fixed<decltype(norm_tag)::value, decltype(width_tag)::value>(
            qkv, conv_weight, conv_state_in, conv_state_out, g, beta, scale, ssm_state_in,
            ssm_state_out, norm_weight, z, rms_eps, gate, valid_columns, out, tree_parents,
            winning_leaf, stream);
    });
}

void launch_mid_chain_snapshot_tree(const Tensor& qkv, const Tensor& conv_weight,
                                    Tensor& conv_states, const Tensor& g, const Tensor& beta,
                                    float scale, bool normalize_qk, Tensor& ssm_states,
                                    const Tensor& norm_weight, const Tensor& z, float rms_eps,
                                    GatedRmsGate gate, const Tensor& valid_columns,
                                    const Tensor& initial_state_slots,
                                    const Tensor& snapshot_base_slots, Tensor& out,
                                    const Tensor& tree_parents, cudaStream_t stream) {
    dispatch_norm_and_tree_width(normalize_qk, qkv.ne[1], [&](auto norm_tag, auto width_tag) {
        launch_snapshot_tree_fixed<decltype(norm_tag)::value, decltype(width_tag)::value>(
            qkv, conv_weight, conv_states, g, beta, scale, ssm_states, norm_weight, z, rms_eps,
            gate, valid_columns, initial_state_slots, snapshot_base_slots, out, tree_parents,
            stream);
    });
}

void launch_mid_chain_record_tree(const Tensor& qkv, const Tensor& conv_weight,
                                  const Tensor& conv_states, const Tensor& g, const Tensor& beta,
                                  float scale, bool normalize_qk, const Tensor& ssm_states,
                                  const Tensor& norm_weight, const Tensor& z, float rms_eps,
                                  GatedRmsGate gate, const Tensor& valid_columns,
                                  const Tensor& initial_state_slots, Tensor& key_record,
                                  Tensor& value_record, Tensor& gate_record,
                                  const GdnPendingFoldLayer& pending, Tensor& out,
                                  const Tensor& tree_parents, cudaStream_t stream) {
    dispatch_norm_and_tree_width(normalize_qk, qkv.ne[1], [&](auto norm_tag, auto width_tag) {
        launch_record_tree_fixed<decltype(norm_tag)::value, decltype(width_tag)::value>(
            qkv, conv_weight, conv_states, g, beta, scale, ssm_states, norm_weight, z, rms_eps,
            gate, valid_columns, initial_state_slots, key_record, value_record, gate_record,
            pending, out, tree_parents, stream);
    });
}

} // namespace sinfer::ops::detail::gated_delta_net
